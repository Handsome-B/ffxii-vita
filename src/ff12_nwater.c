/* ff12_nwater.c - --nfx bit 512 (water 2026-11-04): the water surface's VU1 program (translated unit 76c395f2f1bf784b,
 * images 5025a86f, f6f53240, 25ae8ed4 ...) done natively, the port's own code, not a translation: the same packets,
 * the same VU1 data memory writes, bit for bit, as the translation (FF12_NFX=check compares every call).
 *
 * What the program draws: a height grid (rows x columns, VU 20 x / y) of the water surface. Per vertex (two a step):
 *   position  x = the row's x (VU 21 x, + VU 21 y a row), z = VU 21 z + k * VU 21 w, y = max(VU 1 w, VU 20 w * h)
 *             (h = the vertex's qword at VU 30 + i, x: its height, z w: its texture offsets)
 *   colour    VU 6 (itof0) x b, b = clamp(1 + h * VU 5 x, VU 5 w .. VU 5 z); alpha VU 6 w, or with VU 4 y bit 0 a
 *             distance fade (VU 16 / 17); RGB clamped to VU 4 w .. VU 4 z
 *   screen    VU 7..10 x position, / w; ST = (screen xy - (VU 2 xy - VU 2 zw)) x (VU 3 xy x VU 3 zw) when VU 4 x
 *             (the frame copy at 1e0: refraction), else the grid's own UV (VU 22); + the vertex's offsets x VU 5 y
 *   ADC       a vertex outside 0 .. VU 1 xyz; the strip's triangles touching one are not drawn
 * The first row is kept at VU 894 + 6 k (ST, RGBA, XYZ for two vertices); each next row makes one strip (old row,
 * new row zig-zag) in the double buffer 0x25e / 0x2ee, kicked with the tag of VU 0 (PRE: ST RGBAQ XYZ2 twice).
 * The state packets at VU 0xb (first) and 0x12 (last) are kicked as they are. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_nfx_vu.h"
#include "ff12_defaults.h"
#include "ff12_gpu_be.h"
#include "ff12_gs.h"
#include "ff12_e4rec.h"

/* --wdirect N (water; FF12_DEF_WDIRECT, host FF12_WDIRECT): 1 the native program's strips go to the GS side as render
   mode 1 native calls (B2 kind 1: VtxN in window coordinates, an identity transform, colour scale 1; the ADC'd
   triangles left out of a triangle list) instead of PACKED strips: no GS-model vertex work. 0: the kicks (exact,
   checked; with --v1rec as E4 records) */
int ff12_wdirect_opt = -1;
static int wdirect(void)
{
    static int s = -1;
    if (s < 0) {
        const char *e = getenv("FF12_WDIRECT");
        s = ff12_wdirect_opt >= 0 ? ff12_wdirect_opt : e ? atoi(e) : FF12_DEF_WDIRECT;
        LOG("NWATER: --wdirect %d: the water surface's strips %s\n", s, s ? "as native render mode 1 calls" : "as their packets");
    }
    return s;
}
static uint64_t wd_st[3];
uint64_t ff12_mono_us(void);   /* (pack_main.c; was the pacing clock) */
static uint64_t wt_us[3], wt_n, wt_v;                  /* (timing: compute, kicks, calls, vertices) */                          /* strips, triangles drawn, triangles left out (ADC) */
/* a strip in the buffer at qw (its tag first: NLOOP x 2 vertices of ST, RGBA, XYZ2) as one triangle list */
static void w_emit(const uint8_t *d, u32 qw)
{
    static VtxN v[3 * 128] __attribute__((aligned(16)));
    const u32 *t = (const u32 *)(d + 16 * (qw & 0x3FF));
    const u32 nloop = t[0] & 0x7FFF, nv = 2 * nloop;
    const uint64_t prim = ((t[1] >> 15) & 0x7FF & ~7u) | 3u;
    if (nv < 3 || nv > 130) return;
    VtxN s[130];
    uint8_t adc[130];
    for (u32 i = 0; i < nv; i++) {
        const u32 *st = (const u32 *)(d + 16 * ((qw + 1 + 3 * i) & 0x3FF)), *c = st + 4, *x = st + 8;
        VtxN *o = &s[i];
        o->x = (float)(x[0] & 0xFFFF) * (1.0f / 16.0f);
        o->y = (float)(x[1] & 0xFFFF) * (1.0f / 16.0f);
        o->z = (float)x[2];
        o->w = 1.0f;
        o->c[0] = (uint8_t)c[0]; o->c[1] = (uint8_t)c[1]; o->c[2] = (uint8_t)c[2]; o->c[3] = (uint8_t)c[3];
        memcpy(&o->s, &st[0], 4); memcpy(&o->t, &st[1], 4); memcpy(&o->q, &st[2], 4);
        adc[i] = (uint8_t)((x[3] >> 15) & 1);
    }
    u32 n = 0;
    for (u32 i = 2; i < nv; i++) {
        if (adc[i]) { wd_st[2]++; continue; }
        v[n++] = s[i - 2]; v[n++] = s[i - 1]; v[n++] = s[i];
    }
    wd_st[0]++; wd_st[1] += n / 3;
    if (!n) return;
    static BeNative u;
    static int init;
    if (!init) {
        init = 1;
        memset(&u, 0, sizeof u);
        u.m[0] = u.m[5] = u.m[10] = u.m[15] = 1.0f;
        u.cs[0] = u.cs[1] = u.cs[2] = u.cs[3] = 1.0f;
        u.par[0] = 255.0f;
    }
    extern void ff12_gsp_mscal(uint64_t img, uint32_t addr);
#ifndef HLE_VITA
    { static int nl; if (nl++ < 6) { uint64_t sh[8]; extern void ff12_b2_shadow(uint64_t out[8]); ff12_b2_shadow(sh);
      LOG("NWATER dbg: b2 zbuf %llx test %llx | gs zbuf %llx %llx test %llx frame %llx\n", (unsigned long long)sh[6], (unsigned long long)sh[2],
          (unsigned long long)gs_regs.zbuf[0], (unsigned long long)gs_regs.zbuf[1], (unsigned long long)gs_regs.test[0], (unsigned long long)gs_regs.frame[0]); } }
#endif
    ff12_to_native_m1(prim, &u, v, (int)n);
}

static inline float wc(const u32 *q, int l) { return nv_c(q[l]); }
static inline u32 wmax(u32 a, u32 b) { return vu0_max(a, b); }
static inline u32 wmin(u32 a, u32 b) { return vu0_mini(a, b); }

typedef struct {                                   /* the call's constants (the registers the program loads once) */
    float m[4][4];                                 /* VF28..31 (rows: x y z w multipliers, lanes) */
    u32 b1[4];                                     /* VF01 */
    float c10[4];                                  /* VF10 = itof0(VU 6) */
    u32 c10b[4];
    u32 c11[4], c14[4];                            /* VF11, VF14 (raw: MINI / MAX operands) */
    float k11x, k11y;
    u32 y16, h19;                                  /* VF16 y (= VF01 w), VF19 y (= VU 20 w) */
    float f17[4], f18[4];                          /* the fade */
    float uvo[2], uvs[2];                          /* VF26 xy, VF27 xy after the set-up */
    int scr, fade;
    u32 adcv;                                      /* VI10 */
} WK;
typedef struct { u32 st[4], col[4], xyz[4]; u32 out; u32 h[4], pos[4], f1, f2, acc[4], q; } WV;   /* (h .. q: the
                                                      registers the vertex leaves: VF15 / VF02, VF24 / VF25, flags, ACC, Q) */   /* a vertex as stored (ST, RGBA, XYZ) and its outside flag */

/* one vertex (the A or B half of a step): pos x / z as the program puts them, its data qword, the ST register it
   carries (in: VF08 / VF09; its w is multiplied by Q every vertex) */
static void w_vert(const WK *k, u32 gx, u32 gz, const u32 *p, u32 st_in[4], u32 grid_uv[2], WV *o, float *acc_unused)
{
    (void)acc_unused;
    float x = nv_c(gx) * 1.0f, z = nv_c(gz) * 1.0f;   /* MULw.xz vfP, vf12, vf00w */
    float y = nv_uf(k->h19) * wc(p, 0);                /* MULx.y vfP, vf19, vfH x */
    o->pos[0] = nv_fb(x); o->pos[1] = nv_fb(y); o->pos[2] = nv_fb(z); o->pos[3] = 0x3F800000u;
    u32 yb = wmax(k->y16, nv_fb(y));                  /* MAXy.y vfP, vf16, vfP y */
    float b = 1.0f + wc(p, 0) * k->k11x;               /* ADDAw.x ACC (= 1), MADDx.x */
    u32 bb = wmax(wmin(nv_fb(b), k->c11[2]), k->c11[3]);
    float du = wc(p, 2) * k->k11y, dv = wc(p, 3) * k->k11y;   /* MULy.zw vfH, vfH, vf11y */
    o->h[0] = bb; o->h[1] = p[1]; o->h[2] = nv_fb(du); o->h[3] = nv_fb(dv);
    u32 col[4];
    for (int l = 0; l < 3; l++) col[l] = nv_fb(k->c10[l] * nv_uf(bb));   /* MULx.xyz vfC, vfC(=vf10), vfH x */
    col[3] = k->c10b[3];
    if (k->fade) {
        float zs = z * k->f18[2], xs = x + 0.0f;
        float d2 = (xs * xs) + (zs * zs);              /* MUL.xyz, MULAx.w ACC (1 x), MADDz.w (+ 1 x) */
        float d = __builtin_sqrtf(nv_uf(nv_fb(d2) & 0x7FFFFFFFu)) * k->f18[3];
        float t = k->f17[3] - d, a;
        if (nv_fb(t) >> 31) a = ((d - k->f17[3]) * k->f18[1]) * (k->f17[2] - k->f17[1]) + k->f17[1];
        else a = (d * k->f18[0]) * (k->f17[1] - k->f17[0]) + k->f17[0];
        u32 w = nv_fb(nv_c(col[3]) * a);
        extern u32 ff12_nwater_i;                  /* (the I register: MINIi.w) */
        w = wmin(w, ff12_nwater_i);
        col[3] = wmax(w, 0);
    }
    for (int l = 0; l < 3; l++) col[l] = wmax(wmin(col[l], k->c14[2]), k->c14[3]);
    for (int l = 0; l < 4; l++) o->col[l] = nv_ftoi1(col[l], 0);
    float pos[4] = {x, nv_c(yb), z, 1.0f}, c[4];
    for (int l = 0; l < 4; l++) {
        float a = k->m[0][l] * pos[0];
        a = a + k->m[1][l] * pos[1];
        a = a + k->m[2][l] * pos[2];
        o->acc[l] = nv_fb(a);
        c[l] = a + k->m[3][l] * pos[3];
    }
    float q = (nv_fb(c[3]) & 0x7FFFFFFFu) == 0 ? nv_uf((nv_fb(c[3]) & 0x80000000u) | 0x7F7FFFFFu) : 1.0f / c[3];
    o->q = nv_fb(q);
    for (int l = 0; l < 4; l++) c[l] = c[l] * q;
    float s0 = nv_c(st_in[0]), t0 = nv_c(st_in[1]);
    st_in[3] = nv_fb(nv_c(st_in[3]) * q);          /* MULq.xyzw vfS (its old value: only w survives) */
    if (k->scr) {
        s0 = (c[0] - k->uvo[0]) * k->uvs[0];
        t0 = (c[1] - k->uvo[1]) * k->uvs[1];
    } else {
        s0 = nv_c(grid_uv[0]) * 1.0f;
        t0 = nv_c(grid_uv[1]) * 1.0f;
    }
    st_in[0] = nv_fb(s0 + du); st_in[1] = nv_fb(t0 + dv); st_in[2] = 0x3F800000u;
    memcpy(o->st, st_in, 16);
    u32 f1 = 0, f2 = 0;                            /* (FMAND 0xe0: the sign flags x 0x80, y 0x40, z 0x20) */
    for (int l = 0; l < 3; l++) {
        f1 |= (nv_fb(nv_c(k->b1[l]) - c[l]) >> 31) << (7 - l);
        f2 |= (nv_fb(c[l] - 0.0f) >> 31) << (7 - l);
    }
    o->f1 = f1; o->f2 = f2;
    u32 out = f1 | f2;
    o->out = out;
    for (int l = 0; l < 3; l++) o->xyz[l] = nv_ftoi1(nv_fb(c[l]), 4);
    o->xyz[3] = out ? (u32)(int32_t)(int16_t)k->adcv : 0u;   /* MULx.w (0), MFIR.w (sign-extended VI10) */
}

u32 ff12_nwater_i;
static inline void w_put(uint8_t *d, u32 qw, const u32 *q) { memcpy(nv_m(d, qw), q, 16); }

/* the program: entry 0 only; -1 = not this program's entry. The registers left: the loop counters, the buffer
   pointers and VF08 / VF09 (their w carries from call to call); the rest as the check reports (see WATER notes). */
int ff12_nwater_run(NfxVu *v, uint8_t *d, u32 pc, void (*kick)(u32))
{
    if (pc != 0) return -1;
    const u32 *vu = (const u32 *)d;
    const u32 rows = nv_ilw(d, 20, 0), cols = nv_ilw(d, 20, 1);
    if (cols < 1 || rows < 1 || cols > 42) {   /* (not modelled: the translation runs) */
        static unsigned nl;
        if (nl++ < 8) LOG("NWATER f%llu: a grid of %u rows x %u columns left to the translation\n", (unsigned long long)hle_frame, rows, cols);
        return -2;
    }
    uint64_t t0 = ff12_mono_us(), k0 = wt_us[1];
    kick(0xb);
    const int direct = wdirect();
    WK k;
    for (int r = 0; r < 4; r++) for (int l = 0; l < 4; l++) k.m[r][l] = wc(vu + 4 * (7 + r), l);
    memcpy(k.b1, vu + 4, 16);
    for (int l = 0; l < 4; l++) { k.c10b[l] = nv_fb((float)(int32_t)vu[24 + l]); k.c10[l] = nv_uf(k.c10b[l]); }
    memcpy(k.c11, vu + 20, 16); memcpy(k.c14, vu + 16, 16);
    k.k11x = wc(k.c11, 0); k.k11y = wc(k.c11, 1);
    k.y16 = nv_fb(0.0f + wc(k.b1, 3));
    k.h19 = nv_fb(0.0f + wc(vu + 80, 3));
    k.scr = (vu[16] & 0xFFFF) != 0;
    k.fade = (vu[17] & 1) != 0;
    k.adcv = vu[3] & 0xFFFF;
    ff12_nwater_i = v->ireg;
    for (int l = 0; l < 4; l++) { k.f17[l] = wc(vu + 64, l); k.f18[l] = wc(vu + 68, l); }
    if (k.fade) {
        k.f18[0] = 1.0f / k.f17[3];
        k.f18[1] = 1.0f / (1.0f - k.f17[3]);
    }
    k.uvo[0] = wc(vu + 8, 0) - wc(vu + 8, 2); k.uvo[1] = wc(vu + 8, 1) - wc(vu + 8, 3);
    k.uvs[0] = wc(vu + 12, 0) * wc(vu + 12, 2); k.uvs[1] = wc(vu + 12, 1) * wc(vu + 12, 3);
    const u32 gx0 = vu[84], gxs = vu[85], gz0 = vu[86], gzs = vu[87];
    u32 uv0[4];
    memcpy(uv0, vu + 88, 16);                      /* VF13 */
    u32 st8[4], st9[4];
    memcpy(st8, v->vf[8], 16); memcpy(st9, v->vf[9], 16);
    u32 gx = gx0, i5 = 0, gu = uv0[0], lgz = gz0, lgy = uv0[1];
    WV a, b;
    /* the first row: into VU 894 + 6 k */
    {
        u32 gz = gz0, gy = uv0[1];
        for (u32 c = 0, i14 = 0; c < cols; c += 2, i14 += 6, i5 += 2) {   /* (odd: the last B is a vertex too many,
                                                      computed and kept as the program does, its data the next row's) */
            u32 za = gz; gz = nv_fb(nv_c(gz) + nv_c(gzs));
            u32 zb = gz; gz = nv_fb(nv_c(gz) + nv_c(gzs));
            u32 ua[2] = {gu, gy}; if (!k.scr) gy = nv_fb(nv_c(gy) + nv_c(uv0[3]));
            u32 ub[2] = {gu, gy}; if (!k.scr) gy = nv_fb(nv_c(gy) + nv_c(uv0[3]));
            w_vert(&k, gx, za, vu + 4 * (30 + i5), st8, ua, &a, NULL);
            w_vert(&k, gx, zb, vu + 4 * (31 + i5), st9, ub, &b, NULL);
            w_put(d, 894 + i14, a.st); w_put(d, 895 + i14, a.col); w_put(d, 896 + i14, a.xyz);
            w_put(d, 897 + i14, b.st); w_put(d, 898 + i14, b.col); w_put(d, 899 + i14, b.xyz);
        }
        lgz = gz; lgy = gy;
        if (cols & 1) i5--;                        /* (the program backs VI05 up one) */
    }
    u32 v01 = 0x25e, l11 = a.f1 | a.f2, l13 = b.f1 | b.f2, lv12 = a.f2, l04 = v->vi[4];
    const u32 adc16 = k.adcv & 0xFFFF;
    for (u32 r = 1; r < rows; r++) {
        gx = nv_fb(nv_c(gx) + nv_c(gxs));
        gu = nv_fb(nv_c(gu) + nv_c(uv0[2]));       /* (ADDz.x vf13: the grid's u a row) */
        u32 gz = gz0, gy = uv0[1];
        u32 v02 = v01 + 1, n03 = 0, v04 = 0;
        for (u32 c = 0, i14 = 0; c < cols; c += 2, i14 += 6, i5 += 2, v02 += 12) {
            u32 *q;
            /* the old row's pair into the strip */
            w_put(d, v02 + 0, nv_m(d, 894 + i14)); w_put(d, v02 + 1, nv_m(d, 895 + i14)); w_put(d, v02 + 2, nv_m(d, 896 + i14));
            w_put(d, v02 + 6, nv_m(d, 897 + i14)); w_put(d, v02 + 7, nv_m(d, 898 + i14)); w_put(d, v02 + 8, nv_m(d, 899 + i14));
            u32 za = gz; gz = nv_fb(nv_c(gz) + nv_c(gzs));
            u32 zb = gz; gz = nv_fb(nv_c(gz) + nv_c(gzs));
            u32 ua[2] = {gu, gy}; if (!k.scr) gy = nv_fb(nv_c(gy) + nv_c(uv0[3]));
            u32 ub[2] = {gu, gy}; if (!k.scr) gy = nv_fb(nv_c(gy) + nv_c(uv0[3]));
            memcpy(st8, nv_m(d, 894 + i14), 16);   /* (VF08 / VF09: the old row's ST, its w times Q) */
            memcpy(st9, nv_m(d, 897 + i14), 16);
            w_vert(&k, gx, za, vu + 4 * (30 + i5), st8, ua, &a, NULL);
            w_vert(&k, gx, zb, vu + 4 * (31 + i5), st9, ub, &b, NULL);
            w_put(d, 894 + i14, a.st); w_put(d, 895 + i14, a.col); w_put(d, 896 + i14, a.xyz);
            w_put(d, 897 + i14, b.st); w_put(d, 898 + i14, b.col); w_put(d, 899 + i14, b.xyz);
            w_put(d, v02 + 3, a.st); w_put(d, v02 + 4, a.col); w_put(d, v02 + 5, a.xyz);
            w_put(d, v02 + 9, b.st); w_put(d, v02 + 10, b.col); w_put(d, v02 + 11, b.xyz);
            /* ADC: a pair's two triangles each side, with the pair before (VI04) */
            u32 fa = (a.out ? 1u : 0u) | (nv_ilw(d, v02 + 2, 3) & 0xFFFF);
            u32 fb = (b.out ? 1u : 0u) | (nv_ilw(d, v02 + 8, 3) & 0xFFFF);
            u32 b0 = fb;
            lv12 = nv_ilw(d, v02 + 2, 3);
            fa = a.f1 | a.f2 | lv12; fb = b.f1 | b.f2 | (nv_ilw(d, v02 + 8, 3) & 0xFFFF); b0 = fb;
            fa |= v04;
            fb |= fa;
            if (fa) { q = nv_m(d, v02 + 2); q[3] = adc16; q = nv_m(d, v02 + 5); q[3] = adc16; }
            v04 = b0;
            n03 += 2;
            if (fb) { q = nv_m(d, v02 + 8); q[3] = adc16; q = nv_m(d, v02 + 11); q[3] = adc16; }
            l11 = fa; l13 = fb; l04 = v04;
        }
        lgz = gz; lgy = gy;
        if (cols & 1) { i5--; n03--; }             /* (odd: the extra vertex pair is left out of NLOOP) */
        nv_m(d, v01 + 3)[3] = adc16;
        nv_m(d, v01 + 6)[3] = adc16;
        u32 *t = nv_m(d, v01);                     /* the tag: NLOOP | EOP (ISW.x), the rest VU 0 y z w */
        t[0] = (n03 + 0x8000u) & 0xFFFF; t[1] = vu[1]; t[2] = vu[2]; t[3] = vu[3];
        uint64_t tk = ff12_mono_us();
        if (direct == 9) {} else if (direct) w_emit(d, v01); else kick(v01);   /* (9: DIAGNOSTIC, the strips dropped: the ceiling) */
        wt_us[1] += ff12_mono_us() - tk;
        v01 = v01 == 0x25e ? 0x2ee : 0x25e;
    }
    if (direct == 1) { extern int ff12_b2_live; extern void ff12_b2_sync(void); if (ff12_b2_live) ff12_b2_sync(); }   /* (the batch out
                                                      before the program's next packets: B2 holds it otherwise) */
    kick(0x12);
    /* the registers as the program leaves them (the fade's temporaries VF22..25 not modelled: FF12_NFX=check shows them
       with VU 4 y bit 0 set) */
    memcpy(v->vf[8], st8, 16); memcpy(v->vf[9], st9, 16);
    memcpy(v->vf[1], vu + 4, 16);
    memcpy(v->vf[2], b.h, 16); memcpy(v->vf[15], a.h, 16);
    memcpy(v->vf[3], a.xyz, 16); memcpy(v->vf[4], b.xyz, 16);
    memcpy(v->vf[5], a.col, 16); memcpy(v->vf[6], b.col, 16);
    memcpy(v->vf[10], k.c10b, 16);
    memcpy(v->vf[11], vu + 20, 16); memcpy(v->vf[14], vu + 16, 16);
    v->vf[16][1] = k.y16;
    memcpy(v->vf[17], vu + 64, 16); memcpy(v->vf[18], vu + 68, 16);
    if (k.fade) { v->vf[18][0] = nv_fb(k.f18[0]); v->vf[18][1] = nv_fb(k.f18[1]); }
    v->vf[19][1] = k.h19; v->vf[19][3] = vu[83];
    if (rows > 1) { memcpy(v->vf[20], vu, 16); memcpy(v->vf[24], a.pos, 16); memcpy(v->vf[25], b.pos, 16); }
    v->vf[26][0] = nv_fb(k.uvo[0]); v->vf[26][1] = nv_fb(k.uvo[1]); v->vf[26][2] = vu[10]; v->vf[26][3] = vu[11];
    v->vf[27][0] = nv_fb(k.uvs[0]); v->vf[27][1] = nv_fb(k.uvs[1]); v->vf[27][2] = vu[14]; v->vf[27][3] = vu[15];
    for (int j = 0; j < 4; j++) memcpy(v->vf[28 + j], vu + 4 * (7 + j), 16);
    v->vf[12][0] = gx; v->vf[12][1] = gxs; v->vf[12][2] = lgz; v->vf[12][3] = gzs;
    v->vf[13][0] = gu; v->vf[13][1] = lgy; v->vf[13][2] = uv0[2]; v->vf[13][3] = uv0[3];
    memcpy(v->acc, b.acc, 16);
    v->q = b.q; v->qset = 1;
    v->mlast[3] = 0; v->mmask = NW; v->mset = 1;
    v->vi[1] = v01; v->vi[2] = v01 + 1; v->vi[3] = 0; v->vi[4] = l04; v->vi[5] = i5; v->vi[6] = 0; v->vi[7] = cols & 1;
    v->vi[8] = vu[16] & 0xFFFF; v->vi[9] = vu[17] & 1; v->vi[10] = k.adcv; v->vi[11] = l11 & 0xFFFF;
    v->vi[12] = lv12 & 0xFFFF; v->vi[13] = l13 & 0xFFFF; v->vi[14] = 6 * ((cols + 1) / 2); v->vi[15] = 0x12;
    wt_n++; wt_v += (uint64_t)rows * cols; wt_us[0] += ff12_mono_us() - t0 - (wt_us[1] - k0);
    {
        static uint64_t lf;
        if (hle_frame >= lf + 600) { lf = hle_frame; LOG("NWATER f%llu: %llu calls, %llu vertices: compute %llu us, kicks %llu us\n", (unsigned long long)hle_frame,
            (unsigned long long)wt_n, (unsigned long long)wt_v, (unsigned long long)wt_us[0], (unsigned long long)wt_us[1]); }
    }
    if (direct && hle_frame % 600 == 0) {
        static uint64_t lf;
        if (hle_frame != lf) { lf = hle_frame; LOG("NWATER f%llu: --wdirect: strips %llu, triangles %llu, left out (ADC) %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)wd_st[0], (unsigned long long)wd_st[1], (unsigned long long)wd_st[2]); }
    }
    return 0x17a;                                  /* (the TPC after the E bit's delay slot) */
}

/* --wflat N (wflat 2026-11-06; FF12_DEF_WFLAT, host FF12_WFLAT; NOT exact by design): the water surface drawn flat - the
   per-vertex wave data (height, brightness, texture offsets: VU 30 + i) taken as 0 - and coarse: the program is not run;
   only the vertices on a block grid (N cells a side; 1 = 8) are computed, each block whose four corners are inside the
   clip box (and in front) drawn as one quad of the call's strip, the others (the screen edges, behind the camera) cell
   by cell with the program's rule (a triangle touching an outside vertex is left out, ADC). The same state packets,
   tag (PRIM, registers), texture, colour, blending and depth formulas as the program: a flat plane's screen-space ST
   (the frame copy), Z and colour are affine on the screen, so the coarse quads draw what the fine grid of a flat
   surface draws, but for the distance fade's alpha (linear between block corners). Only calls that look like the
   water (see wf_is_water) are flattened; the rest run the program as before. 0: off (the program). */
int ff12_wflat_opt = -1;
static int wflat_mode = -1;
int ff12_wflat_on(void)
{
    if (wflat_mode < 0) {
        const char *e = getenv("FF12_WFLAT");
        wflat_mode = ff12_wflat_opt >= 0 ? ff12_wflat_opt : e ? atoi(e) : FF12_DEF_WFLAT;
        if (wflat_mode) LOG("NWATER: --wflat %d: the water surface flat, blocks of %d cells (not exact)\n", wflat_mode,
                            wflat_mode == 1 ? 8 : wflat_mode);
    }
    return wflat_mode;
}
typedef void (*NfxKick)(uint32_t qw);
static uint64_t wf_st[6];                          /* calls flattened, not (another use), blocks whole, blocks by cell, vertices kicked, calls */

#define WF_MAXV 43                                 /* (cols <= 42: rows / columns of the grid, +1) */
/* one grid vertex (row r, column c) of the flat surface */
static void wf_vert(const WK *k, u32 gx, u32 gz, u32 gu, u32 gv, WV *o)
{
    static const u32 zero[4] = {0, 0, 0, 0};
    u32 st[4] = {0, 0, 0x3F800000u, 0x3F800000u}, uv[2] = {gu, gv};
    w_vert(k, gx, gz, zero, st, uv, o, NULL);
}
static inline int wf_bad(const WV *o) { return o->out || (o->q & 0x80000000u) || !(o->q & 0x7FFFFFFFu); }

typedef struct {
    uint8_t *d;
    NfxKick kick;
    u32 buf, tag[4], adc;
    u32 n;                                         /* columns so far in the strip */
    int any;                                       /* a triangle drawn in it */
} WfStrip;
static void wf_flush(WfStrip *s)
{
    if (s->n >= 2 && s->any) {
        u32 *t = nv_m(s->d, s->buf);
        t[0] = (s->n | 0x8000u) & 0xFFFF; t[1] = s->tag[1]; t[2] = s->tag[2]; t[3] = s->tag[3];
        s->kick(s->buf);
        wf_st[4] += 2 * s->n;
        s->buf = s->buf == 0x25e ? 0x2ee : 0x25e;
    }
    s->n = 0; s->any = 0;
}
/* a column of the strip: top vertex (the old row), bottom (the new row); skipa / skipb: the triangle ending at the top /
   bottom vertex left out */
static void wf_col(WfStrip *s, const WV *a, const WV *b, int skipa, int skipb)
{
    if (s->n >= 22) {                              /* (a buffer holds 0x90 qw: a new strip from the last column) */
        u32 *p = nv_m(s->d, s->buf + 1 + 6 * (s->n - 1));
        u32 last[6][4];
        memcpy(last, p, sizeof last);
        wf_flush(s);
        memcpy(nv_m(s->d, s->buf + 1), last, sizeof last);
        s->n = 1; s->any = 0;
    }
    u32 q = s->buf + 1 + 6 * s->n;
    w_put(s->d, q + 0, a->st); w_put(s->d, q + 1, a->col); w_put(s->d, q + 2, a->xyz);
    w_put(s->d, q + 3, b->st); w_put(s->d, q + 4, b->col); w_put(s->d, q + 5, b->xyz);
    const int first = s->n == 0;
    nv_m(s->d, q + 2)[3] = first || skipa ? s->adc : 0u;
    nv_m(s->d, q + 5)[3] = first || skipb ? s->adc : 0u;
    if (!first && (!skipa || !skipb)) s->any = 1;
    s->n++;
}

/* is this call the water? The same program draws the opening's swirling smoke (the "Begin Game" dissolve, image
   d91b0ccd...: a distortion mesh, heights up to ~3.4 with VU 20 w = 1, the distance fade on: VU 4 y bit 0) - kept as it
   is. The Firemane water (images 355e83fd, 5025a86f, 7d78d868, f6f53240, bb429600, 25ae8ed4, e9221510: host survey g9
   f3160-4800) has no fade, VU 20 w = 0.1, heights within +-0.01: the waves are its texture offsets (the refraction). */
static int wf_is_water(const WK *k, const u32 *vu, uint64_t img)
{
    (void)vu; (void)img;
    return !k->fade && nv_uf(k->h19) < 0.5f;
}

int ff12_nwater_flat(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick, uint64_t img)
{
    if (pc != 0) return -1;
    const u32 *vu = (const u32 *)d;
    const u32 rows = nv_ilw(d, 20, 0), cols = nv_ilw(d, 20, 1);
    wf_st[5]++;
    if (cols < 2 || rows < 2 || cols >= WF_MAXV || rows >= WF_MAXV) { wf_st[1]++; return -1; }
    WK k;
    for (int r = 0; r < 4; r++) for (int l = 0; l < 4; l++) k.m[r][l] = wc(vu + 4 * (7 + r), l);
    memcpy(k.b1, vu + 4, 16);
    for (int l = 0; l < 4; l++) { k.c10b[l] = nv_fb((float)(int32_t)vu[24 + l]); k.c10[l] = nv_uf(k.c10b[l]); }
    memcpy(k.c11, vu + 20, 16); memcpy(k.c14, vu + 16, 16);
    k.k11x = wc(k.c11, 0); k.k11y = wc(k.c11, 1);
    k.y16 = nv_fb(0.0f + wc(k.b1, 3));
    k.h19 = nv_fb(0.0f + wc(vu + 80, 3));
    k.scr = (vu[16] & 0xFFFF) != 0;
    k.fade = (vu[17] & 1) != 0;
    k.adcv = vu[3] & 0xFFFF;
    for (int l = 0; l < 4; l++) { k.f17[l] = wc(vu + 64, l); k.f18[l] = wc(vu + 68, l); }
    if (k.fade) {
        k.f18[0] = 1.0f / k.f17[3];
        k.f18[1] = 1.0f / (1.0f - k.f17[3]);
    }
    k.uvo[0] = wc(vu + 8, 0) - wc(vu + 8, 2); k.uvo[1] = wc(vu + 8, 1) - wc(vu + 8, 3);
    k.uvs[0] = wc(vu + 12, 0) * wc(vu + 12, 2); k.uvs[1] = wc(vu + 12, 1) * wc(vu + 12, 3);
#ifndef HLE_VITA
    {   /* (survey: the distinct shapes of the calls) */
        static struct { uint64_t img; u32 t1, t2, t3, rows, cols, scr, fade; } seen[32];
        static int ns;
        int j = 0;
        while (j < ns && !(seen[j].img == img && seen[j].t1 == vu[1] && seen[j].t2 == vu[2] && seen[j].rows == rows && seen[j].cols == cols
                          && seen[j].scr == (u32)k.scr && seen[j].fade == (u32)k.fade)) j++;
        if (j == ns && ns < 32) {
            seen[ns].img = img; seen[ns].t1 = vu[1]; seen[ns].t2 = vu[2]; seen[ns].t3 = vu[3]; seen[ns].rows = rows; seen[ns].cols = cols;
            seen[ns].scr = (u32)k.scr; seen[ns].fade = (u32)k.fade; ns++;
            float h0 = nv_uf(vu[4 * 30]), hmin = h0, hmax = h0, hs = 0;
            for (u32 i = 0; i < rows * cols && 30 + i < 600; i++) { float h = nv_uf(vu[4 * (30 + i)]); if (h < hmin) hmin = h; if (h > hmax) hmax = h; hs += h; }
            LOG("WFLAT survey f%llu img %016llx tag %08x %08x %08x rows %u cols %u scr %d fade %d h19 %g heights %g .. %g mean %g "
                "VU4 %08x %08x %08x %08x VU5 %08x %08x %08x %08x\n", (unsigned long long)hle_frame, (unsigned long long)img, vu[1], vu[2], vu[3],
                rows, cols, k.scr, k.fade, nv_uf(k.h19), hmin, hmax, hs / (float)(rows * cols), vu[16], vu[17], vu[18], vu[19], vu[20], vu[21], vu[22], vu[23]);
        }
    }
#endif
    if (!wf_is_water(&k, vu, img)) { wf_st[1]++; return -1; }
    wf_st[0]++;
    kick(0xb);
    /* the grid's lines as the program steps them (x a row, z a column; the grid's own UV likewise) */
    u32 gx[WF_MAXV], gz[WF_MAXV], gu[WF_MAXV], gv[WF_MAXV];
    gx[0] = vu[84]; gu[0] = vu[88];
    for (u32 r = 1; r < rows; r++) { gx[r] = nv_fb(nv_c(gx[r - 1]) + nv_c(vu[85])); gu[r] = nv_fb(nv_c(gu[r - 1]) + nv_c(vu[90])); }
    gz[0] = vu[86]; gv[0] = vu[89];
    for (u32 c = 1; c < cols; c++) { gz[c] = nv_fb(nv_c(gz[c - 1]) + nv_c(vu[87])); gv[c] = k.scr ? vu[89] : nv_fb(nv_c(gv[c - 1]) + nv_c(vu[91])); }
    const u32 B = wflat_mode == 1 ? 8u : wflat_mode < 2 ? 2u : (u32)wflat_mode;
    /* the block grid's lines: 0, B, 2B ... and the last */
    u32 br[WF_MAXV], bc[WF_MAXV], nbr = 0, nbc = 0;
    for (u32 r = 0; r < rows - 1; r += B) br[nbr++] = r;
    br[nbr] = rows - 1;
    for (u32 c = 0; c < cols - 1; c += B) bc[nbc++] = c;
    bc[nbc] = cols - 1;
    static WV cv[WF_MAXV / 2 + 1][WF_MAXV / 2 + 1];                /* the block corners (VIF1 thread only) */
    for (u32 i = 0; i <= nbr; i++)
        for (u32 j = 0; j <= nbc; j++) wf_vert(&k, gx[br[i]], gz[bc[j]], gu[br[i]], gv[bc[j]], &cv[i][j]);
    WfStrip s = {d, kick, 0x25e, {0, vu[1], vu[2], vu[3]}, k.adcv & 0xFFFF, 0, 0};
    uint8_t part[WF_MAXV / 2 + 1][WF_MAXV / 2 + 1];
    u32 npart = 0;
    for (u32 i = 0; i < nbr; i++) {                /* the whole blocks: one strip a block row */
        for (u32 j = 0; j <= nbc; j++) {
            int skip = 0;
            if (j) {
                skip = wf_bad(&cv[i][j - 1]) || wf_bad(&cv[i][j]) || wf_bad(&cv[i + 1][j - 1]) || wf_bad(&cv[i + 1][j]);
                part[i][j - 1] = (uint8_t)skip;
                npart += (u32)skip;
            }
            wf_col(&s, &cv[i][j], &cv[i + 1][j], skip, skip);
        }
        wf_flush(&s);
    }
    wf_st[2] += (uint64_t)(nbr * nbc - npart);
    wf_st[3] += npart;
    if (npart) {                                   /* the blocks with a corner outside: cell by cell */
        static WV fv[2][WF_MAXV];
        for (u32 i = 0; i < nbr; i++)
            for (u32 j = 0; j < nbc; j++) {
                if (!part[i][j]) continue;
                const u32 c0 = bc[j], c1 = bc[j + 1];
                for (u32 c = c0; c <= c1; c++) wf_vert(&k, gx[br[i]], gz[c], gu[br[i]], gv[c], &fv[0][c - c0]);
                for (u32 r = br[i]; r < br[i + 1]; r++) {
                    WV *a = fv[(r - br[i]) & 1], *b = fv[(r - br[i] + 1) & 1];
                    for (u32 c = c0; c <= c1; c++) wf_vert(&k, gx[r + 1], gz[c], gu[r + 1], gv[c], &b[c - c0]);
                    for (u32 c = c0; c <= c1; c++) {
                        const u32 x = c - c0;   /* (triangles: top-ending a[x-1] b[x-1] a[x], bottom-ending b[x-1] a[x] b[x]) */
                        int sa = x && (wf_bad(&a[x - 1]) || wf_bad(&b[x - 1]) || wf_bad(&a[x]));
                        int sb = x && (wf_bad(&b[x - 1]) || wf_bad(&a[x]) || wf_bad(&b[x]));
                        wf_col(&s, &a[x], &b[x], sa, sb);
                    }
                    wf_flush(&s);
                }
            }
    }
    kick(0x12);
    v->vi[1] = s.buf; v->vi[15] = 0x12;
    if (hle_frame % 600 == 0) {
        static uint64_t lf;
        if (hle_frame != lf) { lf = hle_frame; LOG("WFLAT f%llu: calls %llu flattened %llu (other %llu), blocks whole %llu by cell %llu, vertices kicked %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)wf_st[5], (unsigned long long)wf_st[0], (unsigned long long)wf_st[1],
            (unsigned long long)wf_st[2], (unsigned long long)wf_st[3], (unsigned long long)wf_st[4]); }
    }
    return 0x17a;
}

/* --wgpu N (wgpu 2026-11-26; FF12_DEF_WGPU, host FF12_WGPU; not exact, the effects rule): 1 the water surface's waves on
   the GPU - the program is not run on the CPU: its call's constants (the transform, colour, brightness and clamp rules,
   the screen / grid texture mapping, the clip box) and the grid's wave data (VU 30 + i: height, texture offsets) go to
   the GS side as one record item (E4R_WATER, ff12_e4rec.h), drawn as one native batch by the water vertex shader
   (vs_water, ff12_gpu_shaders.h) with the program's per-vertex maths in float: the same grid, triangles, ADC rule,
   state packets, tag PRIM, texture and blending as the program's strips. Only calls that look like the water
   (wf_is_water) and fit; the rest as before (--wflat, else the program). 0: off */
int ff12_wgpu_opt = -1;
static int wgpu_mode = -1;
int ff12_wgpu_want(void)
{
    if (wgpu_mode < 0) {
        const char *e = getenv("FF12_WGPU");
        wgpu_mode = ff12_wgpu_opt >= 0 ? ff12_wgpu_opt : e ? atoi(e) : FF12_DEF_WGPU;
        if (wgpu_mode) LOG("NWATER: --wgpu %d: the water surface's waves on the GPU (not exact)\n", wgpu_mode);
    }
    return wgpu_mode;
}
/* --wg2 N (lane W2 2026-11-26; FF12_DEF_WG2, host FF12_WG2; with --wgpu): the water calls' GS-side cost cut, bits:
   1 (W2a) the record's wave words drawn as they are (16-byte vertices, static index lists, the grid sums as uniforms:
   vs_water2; ff12_gpu.c kind 7), 2 (W2b) the cull's height range from this side (no scan of the wave words on the GS
   side), 4 (W2c) the off-scissor cull made on this side (from B2's register shadow): a culled call hands on only the
   item's header (no wave words). Exact vs --wgpu 3. 0: off */
int ff12_wg2_opt = -1;
int ff12_wg2_want(void)
{
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("FF12_WG2");
        m = ff12_wg2_opt >= 0 ? ff12_wg2_opt : e ? atoi(e) : FF12_DEF_WG2;
        if (m) LOG("NWATER: --wg2 %d: the water calls' GS-side cost cut (W2: 1 record vertices, 2 height range here, 4 cull here)\n", m);
    }
    return m;
}
int ff12_gpu_water_ok(void);                       /* (ff12_gpu.c: the back-end has the water vertex shader) */
void ff12_to_e4(const void *rec, uint32_t nb);     /* (pack_main.c: the GS side, in the order of everything handed on) */
extern uint16_t ff12_gsp_src;
extern int ff12_b2_live;
void ff12_b2_native_other(uint64_t prim);
#define WG_MAXV 864                                /* (VU 30 .. 893: the wave data below the first row's buffer) */
static uint8_t wg_buf[sizeof(E4RHdr) + sizeof(E4RItem) + sizeof(E4RWater) + 16 * WG_MAXV] __attribute__((aligned(16)));
static uint64_t wg_st[5];                          /* calls drawn on the GPU, not (another use / shape), vertices; --wg2 4:
                                                      calls kept, culled here */
int ff12_b2_cullregs(uint64_t prim, uint64_t *xyoff, uint64_t *scissor);   /* (ff12_b2.c: B2's register shadow) */
/* --wg2 4 (W2c): is the call's grid wholly outside the scissor? ff12_gpu.c's --wgpu 2 test (the same expressions) on
   B2's register shadow of XYOFFSET / SCISSOR (the context the tag's PRIM picks) */
static int wg_off(const float *m, const BeWater *w, int rows, int cols, float hmax, uint64_t xyo, uint64_t sc)
{
    const float y0 = w->w[1][0], y1 = w->w[1][1] * hmax > y0 ? w->w[1][1] * hmax : y0;
    const float xs[2] = {w->w[0][0], w->w[0][0] + (float)(rows - 1) * w->w[0][1]};
    const float zs[2] = {w->w[0][2], w->w[0][2] + (float)(cols - 1) * w->w[0][3]};
    const float ys[2] = {y0, y1};
    const float ox = (float)(xyo & 0xFFFF) / 16.0f, oy = (float)((xyo >> 32) & 0xFFFF) / 16.0f;
    const float sx0 = (float)(sc & 0x7FF), sx1 = (float)((sc >> 16) & 0x7FF) + 1.0f;
    const float sy0 = (float)((sc >> 32) & 0x7FF), sy1 = (float)((sc >> 48) & 0x7FF) + 1.0f;
    float bx0 = 1e30f, by0 = 1e30f, bx1 = -1e30f, by1 = -1e30f;
    for (int q = 0; q < 8; q++) {
        const float x = xs[q & 1], y = ys[(q >> 1) & 1], z = zs[q >> 2];
        const float X = m[0] * x + m[4] * y + m[8] * z + m[12], Y = m[1] * x + m[5] * y + m[9] * z + m[13];
        const float W = m[3] * x + m[7] * y + m[11] * z + m[15];
        if (!(W > 1e-6f)) return 0;
        const float px = X / W - ox, py = Y / W - oy;
        if (px < bx0) bx0 = px;
        if (px > bx1) bx1 = px;
        if (py < by0) by0 = py;
        if (py > by1) by1 = py;
    }
    return bx1 < sx0 - 1.0f || bx0 > sx1 + 1.0f || by1 < sy0 - 1.0f || by0 > sy1 + 1.0f;
}

int ff12_nwater_gpu(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick, uint64_t img)
{
    (void)img;
    if (pc != 0) return -1;
    const u32 *vu = (const u32 *)d;
    const u32 rows = nv_ilw(d, 20, 0), cols = nv_ilw(d, 20, 1);
    if (cols < 2 || rows < 2 || cols > 42 || rows * cols > WG_MAXV) { wg_st[1]++; return -1; }
    if ((vu[17] & 1) || nv_uf(nv_fb(0.0f + wc(vu + 80, 3))) >= 0.5f) { wg_st[1]++; return -1; }   /* (wf_is_water: no
                                                      fade, a small height scale) */
    {   /* the GS side can draw it (asked once: the back-end is made before the first water call) */
        static int ok = -1;
        if (ok < 0) { ok = ff12_gpu_water_ok(); LOG("NWATER: --wgpu: the water vertex shader %s\n", ok ? "ready" : "NOT available (as before)"); }
        if (!ok) { wg_st[1]++; return -1; }
    }
    kick(0xb);
    E4RHdr *h = (E4RHdr *)wg_buf;
    E4RItem *it = (E4RItem *)(h + 1);
    E4RWater *wr = (E4RWater *)(it + 1);
    uint32_t *hq = (uint32_t *)(wr + 1);
    const u32 nv = rows * cols;
    const uint64_t prim = (vu[1] >> 15) & 0x7FF;   /* (the tag's PRIM, PRE) */
    if (ff12_b2_live) ff12_b2_native_other(prim);  /* (B2: the PRIM write and the vertex kicks: a barrier) */
    memset(it, 0, sizeof *it);
    it->type = E4R_WATER; it->prim = (uint32_t)prim;
    memset(wr, 0, sizeof *wr);
    for (int r = 0; r < 4; r++) for (int l = 0; l < 4; l++) wr->u.m[4 * r + l] = wc(vu + 4 * (7 + r), l);
    for (int l = 0; l < 4; l++) wr->w.wc[l] = (float)(int32_t)vu[24 + l];
    const int scr = (vu[16] & 0xFFFF) != 0;
    float *w0 = wr->w.w[0], *w1 = wr->w.w[1], *w2 = wr->w.w[2], *w3 = wr->w.w[3], *w4 = wr->w.w[4];
    w0[0] = nv_c(vu[84]); w0[1] = nv_c(vu[85]); w0[2] = nv_c(vu[86]); w0[3] = nv_c(vu[87]);
    w1[0] = wc(vu + 4, 3); w1[1] = wc(vu + 80, 3); w1[2] = wc(vu + 20, 0); w1[3] = wc(vu + 20, 1);
    w2[0] = wc(vu + 20, 2); w2[1] = wc(vu + 20, 3); w2[2] = wc(vu + 16, 2); w2[3] = wc(vu + 16, 3);
    if (scr) {
        w3[0] = wc(vu + 8, 0) - wc(vu + 8, 2); w3[1] = wc(vu + 8, 1) - wc(vu + 8, 3);
        w3[2] = wc(vu + 12, 0) * wc(vu + 12, 2); w3[3] = wc(vu + 12, 1) * wc(vu + 12, 3);
    } else { w3[0] = nv_c(vu[88]); w3[1] = nv_c(vu[89]); w3[2] = nv_c(vu[90]); w3[3] = nv_c(vu[91]); }
    w4[0] = wc(vu + 4, 0); w4[1] = wc(vu + 4, 1); w4[2] = wc(vu + 4, 2); w4[3] = scr ? 1.0f : 0.0f;
    wr->rows = (uint16_t)rows; wr->cols = (uint16_t)cols;
    const int wg2 = ff12_wg2_want();
    if (wg2 & 6) {                                 /* --wg2 2 / 4 (W2b / W2c): the height range here, the cull here */
        float hmax = -1e30f;                       /* (as the GS side's scan of the wave words: the same floats) */
        for (u32 i = 0; i < nv; i++) { float hh = nv_uf(nv_fb(nv_c(((const u32 *)(d + 16 * ((30 + i) & 0x3FF)))[0]))); if (hh > hmax) hmax = hh; }
        memcpy(&wr->pad[0], &hmax, 4);
        wr->pad[1] = 1;                            /* (pad[0] holds the height maximum) */
        int cul = 0;
        uint64_t xyo, sci;
        if ((wg2 & 4) && (ff12_wgpu_want() & 2) && ff12_b2_cullregs(prim, &xyo, &sci)) {
            cul = wg_off(wr->u.m, &wr->w, (int)rows, (int)cols, hmax, xyo, sci);
            wg_st[3 + cul]++;
#ifndef HLE_VITA
            static int chk = -1;                   /* (host debug FF12_WG2CHK=1: not culled here; the GS side compares) */
            if (chk < 0) chk = getenv("FF12_WG2CHK") != NULL;
            if (chk) { wr->pad[2] = cul ? 1u : 2u; cul = 0; }
#endif
        }
        if (cul) {                                 /* (W2c: only the item - the GS side's PRIM write - no wave words) */
            wr->rows = wr->cols = 0;
            const uint32_t nb = (uint32_t)((uint8_t *)hq - wg_buf);
            h->nb = nb; h->nitem = 1; h->gsp = ff12_gsp_src; h->pad = 0;
            ff12_to_e4(wg_buf, nb);
            kick(0x12);
            v->vi[1] = 0x25e; v->vi[15] = 0x12;
            wg_st[0]++;
            return 0x17a;
        }
    }
    for (u32 r = 0, i = 0; r < rows; r++)
        for (u32 c = 0; c < cols; c++, i++, hq += 4) {
            const u32 *p = (const u32 *)(d + 16 * ((30 + i) & 0x3FF));
            hq[0] = nv_fb(nv_c(p[0])); hq[1] = nv_fb(nv_c(p[2])); hq[2] = nv_fb(nv_c(p[3])); hq[3] = r | c << 8;
        }
#ifndef HLE_VITA
    {   /* (debug: vertex 0 as the program makes it vs this formula) */
        static int nl;
        if (nl < 6 && getenv("FF12_WGPUDBG")) {
            nl++;
            WK k;
            for (int r = 0; r < 4; r++) for (int l = 0; l < 4; l++) k.m[r][l] = wc(vu + 4 * (7 + r), l);
            memcpy(k.b1, vu + 4, 16);
            for (int l = 0; l < 4; l++) { k.c10b[l] = nv_fb((float)(int32_t)vu[24 + l]); k.c10[l] = nv_uf(k.c10b[l]); }
            memcpy(k.c11, vu + 20, 16); memcpy(k.c14, vu + 16, 16);
            k.k11x = wc(k.c11, 0); k.k11y = wc(k.c11, 1);
            k.y16 = nv_fb(0.0f + wc(k.b1, 3)); k.h19 = nv_fb(0.0f + wc(vu + 80, 3));
            k.scr = scr; k.fade = 0; k.adcv = vu[3] & 0xFFFF;
            k.uvo[0] = w3[0]; k.uvo[1] = w3[1]; k.uvs[0] = w3[2]; k.uvs[1] = w3[3];
            WV o; u32 st[4] = {0, 0, 0x3F800000u, 0x3F800000u}, uv[2] = {vu[88], vu[89]};
            w_vert(&k, vu[84], vu[86], vu + 4 * 30, st, uv, &o, NULL);
            float x = nv_c(vu[84]), z = nv_c(vu[86]), h = nv_c(vu[120]), y = h * w1[1] > w1[0] ? h * w1[1] : w1[0], c[4];
            for (int l = 0; l < 4; l++) c[l] = wr->u.m[l] * x + wr->u.m[4 + l] * y + wr->u.m[8 + l] * z + wr->u.m[12 + l];
            LOG("WGPUDBG prog xyz %d %d %u out %u col %u %u %u %u | gpu sv %g %g z16 %g w %g b1 %g %g %g\n", (int)o.xyz[0], (int)o.xyz[1], o.xyz[2], o.out,
                o.col[0], o.col[1], o.col[2], o.col[3], c[0] / c[3], c[1] / c[3], c[2] / c[3], c[3], w4[0], w4[1], w4[2]);
        }
    }
#endif
    const uint32_t nb = (uint32_t)((uint8_t *)hq - wg_buf);
    h->nb = nb; h->nitem = 1; h->gsp = ff12_gsp_src; h->pad = 0;
    ff12_to_e4(wg_buf, nb);
    kick(0x12);
    v->vi[1] = 0x25e; v->vi[15] = 0x12;            /* (as --wflat: the registers the next calls read) */
    wg_st[0]++; wg_st[2] += nv;
    if (hle_frame % 600 == 0) {
        static uint64_t lf;
        if (hle_frame != lf) { lf = hle_frame; LOG("WGPU f%llu: calls on the GPU %llu, not %llu, vertices %llu; --wg2 4: kept %llu, culled here %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)wg_st[0], (unsigned long long)wg_st[1], (unsigned long long)wg_st[2], (unsigned long long)wg_st[3], (unsigned long long)wg_st[4]); }
    }
    return 0x17a;
}
