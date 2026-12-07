/* ff12_nfx.c - --nfx: FF12's effect VU1 programs done natively (the port's own code, not a translation of the
 * microcode; stagefx 2026-11-01).
 *
 * The stage-effect producer (fn_0028a7c8, EFFECTS_CENSUS E7: battle abilities, explosions, fire, sparks, heat haze)
 * and the E4 soft shadows (fn_00383fa0) run translated VU1 programs; the translator's cycle-accurate model makes them
 * the costliest VU work left on the VIF1 thread (work/census2/CENSUS2.md P1a / P4). Here each program is plain C over
 * the same VU1 data memory: the same memory writes, the same XGKICKs (the packets, bit for bit), the same registers
 * left (MAC: the newest FMAC result's flags, as the translation leaves them).
 *
 * A program is keyed by the translated unit its (image, entry) resolves to (ff12_vif1.c vu1_find: the unit's id names
 * the code pieces it requires, so every image that holds the same code - every variant the game uploads - takes the
 * native path).
 *   --nfx N (host FF12_NFX; default: ff12_defaults.h): bits choose programs - 1 the polygon-clipping triangle program
 *          (unit b25ff809, image f8ee1c56: the Remora explosion's particles), ... (the table below); 0 none.
 *   FF12_NFX=check   every call of a native program runs the translation too: the native run on a copy of VU1
 *                    memory and registers is compared with it (kicked packets, data memory, VF / VI / ACC / Q / I /
 *                    clip / MAC). Logged every 50 frames: NFX check ...
 * The VU arithmetic: ff12_nfx_vu.h. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "r5900_rt.h"
#include "ff12_nfx_vu.h"
#include "ff12_e4rec.h"
#include "ff12_b2.h"
#include "ff12_loudfb.h"

typedef void (*NfxKick)(uint32_t qw);
int ff12_nwater_run(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick);   /* ff12_nwater.c (--nfx 512) */
int ff12_nwater_flat(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick, uint64_t img);   /* ff12_nwater.c (--wflat) */
int ff12_wflat_on(void);
int ff12_wgpu_want(void);                          /* ff12_nwater.c (--wgpu) */
int ff12_nwater_gpu(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick, uint64_t img);
int ff12_nrib_run(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick);    /* ff12_nrib.c (--nfx 1024) */
int ff12_nribd_run(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick);   /* ff12_nrib.c (--nfx 2048) */

/* ================================================================== unit b25ff809ba022e22 (image f8ee1c56 ...)
 * Triangles (ST, RGBA, XYZ a vertex) with a per-vertex ADC flag in XYZ.w: each vertex transformed to the screen
 * (matrix 9-12, ST / Q, colour times the scale at 2 clamped to 0..255), its clip-space position (matrix 4-7) tested;
 * a vertex outside sets the ADC flag of itself and the next two; a triangle with a drawing vertex goes through a
 * Sutherland-Hodgman clipper (planes -z +z -x +x -y +y, in ping-pong buffers at 27.x / 28.x) and is kicked as its own
 * packet (tag 17, double-buffered with 38.x / 39.x). The batch: TOP+0 count, TOP+5 its GIF tag (NLOOP | EOP written
 * here; the batch is kicked by another entry), the vertices from TOP+6. Entry 0 resets every register first; entry
 * 0x448 (MSCNT) continues with the next batch. */
/* The fast form (the same results): the call's constants clamped once (matrices 4-7 and 9-12, the colour scale, the
 * ST offset: the program reloads them, nothing writes them); a vertex's clip-space transform made once and kept by
 * the clipper's buffer slot it sits in (the program transforms both ends of every edge on every plane: ~1300
 * transforms a call in the Remora explosion, ~400 here) - the same arithmetic on the same bits gives the same values;
 * the registers written once a vertex / an edge with the values the last instruction writing each leaves. */
static uint64_t b25f_cnt[6];                       /* vertices, triangles clipped, edges, crossings, kicks, empty */
typedef struct { float a[4], c[4]; u32 code, gen; } B25V;   /* ACC before the last MADD, the result, CLIP judgement */
static B25V b25_vc[1024];                          /* by the slot's first qw (the buffers 0x35-0xac) */
static u32 b25_gen = 1;
typedef struct { float mc[4][4], ms[4][4], scl[4], off[2]; u32 s27[4]; } B25K;

static inline u32 b25_code(const float c[4])
{
    u32 x = nv_fb(c[0]), y = nv_fb(c[1]), z = nv_fb(c[2]), w = nv_fb(c[3]);
    u32 a = (w & 0x7F800000u) ? (w & 0x7FFFFFFFu) : 0x007FFFFFu, r = 0;
    if ((x & 0x7FFFFFFFu) > a) r |= (x >> 31) ? 2u : 1u;
    if ((y & 0x7FFFFFFFu) > a) r |= (y >> 31) ? 8u : 4u;
    if ((z & 0x7FFFFFFFu) > a) r |= (z >> 31) ? 32u : 16u;
    return r;
}
static inline void b25_xf(const float m[4][4], const u32 *p, float acc[4], float out[4])   /* MULA MADDA MADDA MADD */
{
    float x = nv_c(p[0]), y = nv_c(p[1]), z = nv_c(p[2]);
    for (int l = 0; l < 4; l++) {
        float a = m[0][l] * x;
        a = a + m[1][l] * y;
        a = a + m[2][l] * z;
        acc[l] = a;
        out[l] = a + m[3][l];
    }
}
static inline void b25_setf(NfxVu *v, int r, const float f[4]) { for (int l = 0; l < 4; l++) v->vf[r][l] = nv_fb(f[l]); }
static inline void b25_setq(NfxVu *v, int r, const u32 *q) { memcpy(v->vf[r], q, 16); }
static inline void b25_mac(NfxVu *v, const float f[4]) { for (int l = 0; l < 4; l++) v->mlast[l] = nv_fb(f[l]); v->mmask = 15; v->mset = 1; }
static inline u32 *b25_q(uint8_t *d, u32 qw) { return nv_m(d, qw); }
static inline void b25_cpy(uint8_t *d, u32 dst, u32 src) { memcpy(b25_q(d, dst), b25_q(d, src), 16); }

static const B25V *b25_vtx(uint8_t *d, const B25K *k, u32 slot)   /* the slot's transform (made when first wanted) */
{
    B25V *e = &b25_vc[slot & 0x3FF];
    if (e->gen != b25_gen) {
        b25_xf(k->mc, b25_q(d, slot + 2), e->a, e->c);
        e->code = b25_code(e->c);
        e->gen = b25_gen;
    }
    return e;
}
/* the crossing (subroutines 0x347 .. 0x3eb): P = 19..22, R = 23..26 (raw, cP / cR their clip-space positions) */
static void b25_isect(NfxVu *v, uint8_t *d, const u32 *P0, const u32 *P1, const u32 *P2, const float cp[4], const u32 *R0,
                      const u32 *R1, const u32 *R2, const float cr[4], int axis, int neg)
{
    b25f_cnt[3]++;
    float d0[4], d1[4], d2[4], o0[4], o1[4], o2[4], p3[4], s[4];
    for (int l = 0; l < 4; l++) {
        d0[l] = nv_c(R0[l]) - nv_c(P0[l]);
        d1[l] = nv_c(R1[l]) - nv_c(P1[l]);
        d2[l] = nv_c(R2[l]) - nv_c(P2[l]);
    }
    float pw = cp[3], rw = cr[3];
    if (neg) { v->ireg = 0xBF800000u; pw = pw * -1.0f; rw = rw * -1.0f; }
    for (int l = 0; l < 3; l++) {
        p3[l] = nv_uf(nv_fb(cp[l] - pw) & 0x7FFFFFFFu);
        s[l] = p3[l] + nv_uf(nv_fb(cr[l] - rw) & 0x7FFFFFFFu);
    }
    p3[3] = nv_uf(nv_fb(pw) & 0x7FFFFFFFu);
    nv_div(v, nv_fb(p3[axis]), nv_fb(s[axis]));
    float t = nv_uf(nv_fb(1.0f * nv_uf(v->q)) & 0x7FFFFFFFu);
    s[3] = t;
    for (int l = 0; l < 4; l++) {
        o0[l] = d0[l] * t + nv_c(P0[l]);
        o1[l] = d1[l] * t + nv_c(P1[l]);
        o2[l] = d2[l] * t + nv_c(P2[l]);
    }
    b25_setq(v, 20, P0); b25_setq(v, 21, P1); b25_setq(v, 22, P2);
    b25_setf(v, 23, p3); b25_setf(v, 24, o0); b25_setf(v, 25, o1); b25_setf(v, 26, o2); b25_setf(v, 27, s);
    b25_mac(v, o2);
    for (int l = 0; l < 4; l++) {
        b25_q(d, 19)[l] = nv_fb(o0[l]);
        b25_q(d, 20)[l] = nv_fb(o1[l]);
        b25_q(d, 21)[l] = nv_fb(o2[l]);
    }
}
static void b25f_clip_tri(NfxVu *v, uint8_t *d, NfxKick kick, const B25K *k)   /* 0x08b: the triangle in 29..37 */
{
    static const struct { u32 both, a, b; int axis, neg; } pl[6] = {
        {0x820, 0x800, 0x20, 2, 1}, {0x410, 0x400, 0x10, 2, 0}, {0x082, 0x080, 0x02, 0, 1},
        {0x041, 0x040, 0x01, 0, 0}, {0x208, 0x200, 0x08, 1, 1}, {0x104, 0x100, 0x04, 1, 0}};
    u32 *vi = v->vi;
    b25f_cnt[1]++;
    if (++b25_gen == 0) { memset(b25_vc, 0, sizeof b25_vc); b25_gen = 1; }
    vi[10] = 3;
    vi[7] = nv_ilw(d, 27, 0);
    vi[9] = nv_ilw(d, 28, 0);
    vi[11] = 0;
    for (u32 j = 0; j < 9; j++) b25_cpy(d, vi[7] + j, 29 + j);
    b25_setq(v, 20, b25_q(d, 35)); b25_setq(v, 21, b25_q(d, 36)); b25_setq(v, 22, b25_q(d, 37));
    for (int j = 0; j < 4; j++) memcpy(v->vf[28 + j], b25_q(d, 4u + (u32)j), 16);
    for (int p = 0; p < 6; p++) {
        do {
            u32 sa = vi[7];
            vi[8] = 1;
            b25f_cnt[2]++;
            if (vi[8] == vi[10]) vi[7] = nv_ilw(d, 27, 0);
            else vi[7] = (vi[7] + 3) & 0xFFFFu;
            u32 sb = vi[7];
            const B25V *A = b25_vtx(d, k, sa), *B = b25_vtx(d, k, sb);
            const u32 *A0 = b25_q(d, sa), *A1 = b25_q(d, sa + 1), *A2 = b25_q(d, sa + 2);
            const u32 *B0 = b25_q(d, sb), *B1 = b25_q(d, sb + 1), *B2 = b25_q(d, sb + 2);
            v->clip = ((((v->clip << 6) | A->code) << 6) | B->code) & 0xFFFFFFu;
            /* the registers the edge's loads and transforms leave */
            b25_setq(v, 20, A0); b25_setq(v, 21, A1); b25_setq(v, 22, A2); b25_setf(v, 23, A->c);
            b25_setq(v, 24, B0); b25_setq(v, 25, B1); b25_setq(v, 26, B2); b25_setf(v, 27, B->c);
            for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(B->a[l]);
            b25_mac(v, B->c);
            vi[1] = (v->clip & pl[p].both) != 0;
            if (!vi[1]) {
                memcpy(b25_q(d, vi[9]), A0, 16);
                memcpy(b25_q(d, vi[9] + 1), A1, 16);
                memcpy(b25_q(d, vi[9] + 2), A2, 16);
                B25V *o = &b25_vc[vi[9] & 0x3FF];
                *o = *A;
                vi[9] = (vi[9] + 3) & 0xFFFFu;
                vi[11] = (vi[11] + 1) & 0xFFFFu;
            } else {
                vi[1] = (v->clip & pl[p].a) != 0;
                vi[8] = vi[1];
                vi[1] = (v->clip & pl[p].b) != 0;
                vi[8] &= vi[1];
                if (!vi[8]) {
                    vi[1] = (v->clip & pl[p].b) != 0;
                    u32 a0[4], a1[4], a2[4], b0[4], b1[4], b2[4];   /* (19..26 are written: copies) */
                    memcpy(a0, A0, 16); memcpy(a1, A1, 16); memcpy(a2, A2, 16);
                    memcpy(b0, B0, 16); memcpy(b1, B1, 16); memcpy(b2, B2, 16);
                    float ca[4], cb[4];
                    memcpy(ca, A->c, 16); memcpy(cb, B->c, 16);
                    if (vi[1]) {                   /* A in, B out: A and the crossing */
                        memcpy(b25_q(d, 19), a0, 16); memcpy(b25_q(d, 20), a1, 16); memcpy(b25_q(d, 21), a2, 16);
                        for (int l = 0; l < 4; l++) b25_q(d, 22)[l] = nv_fb(ca[l]);
                        memcpy(b25_q(d, 23), b0, 16); memcpy(b25_q(d, 24), b1, 16); memcpy(b25_q(d, 25), b2, 16);
                        for (int l = 0; l < 4; l++) b25_q(d, 26)[l] = nv_fb(cb[l]);
                        memcpy(b25_q(d, vi[9]), a0, 16); memcpy(b25_q(d, vi[9] + 1), a1, 16); memcpy(b25_q(d, vi[9] + 2), a2, 16);
                        b25_vc[vi[9] & 0x3FF] = *A;
                        b25_isect(v, d, a0, a1, a2, ca, b0, b1, b2, cb, pl[p].axis, pl[p].neg);
                        b25_cpy(d, vi[9] + 3, 19); b25_cpy(d, vi[9] + 4, 20); b25_cpy(d, vi[9] + 5, 21);
                        b25_setq(v, 20, b25_q(d, 19)); b25_setq(v, 21, b25_q(d, 20)); b25_setq(v, 22, b25_q(d, 21));
                        b25_vc[(vi[9] + 3) & 0x3FF].gen = 0;
                        vi[9] = (vi[9] + 6) & 0xFFFFu;
                        vi[11] = (vi[11] + 2) & 0xFFFFu;
                        vi[15] = (u32)(0xe3 + 0x66 * p);
                    } else {                       /* A out, B in: the crossing */
                        memcpy(b25_q(d, 19), b0, 16); memcpy(b25_q(d, 20), b1, 16); memcpy(b25_q(d, 21), b2, 16);
                        for (int l = 0; l < 4; l++) b25_q(d, 22)[l] = nv_fb(cb[l]);
                        memcpy(b25_q(d, 23), a0, 16); memcpy(b25_q(d, 24), a1, 16); memcpy(b25_q(d, 25), a2, 16);
                        for (int l = 0; l < 4; l++) b25_q(d, 26)[l] = nv_fb(ca[l]);
                        b25_isect(v, d, b0, b1, b2, cb, a0, a1, a2, ca, pl[p].axis, pl[p].neg);
                        b25_cpy(d, vi[9], 19); b25_cpy(d, vi[9] + 1, 20); b25_cpy(d, vi[9] + 2, 21);
                        b25_setq(v, 21, b25_q(d, 19)); b25_setq(v, 22, b25_q(d, 20)); b25_setq(v, 23, b25_q(d, 21));
                        b25_vc[vi[9] & 0x3FF].gen = 0;
                        vi[9] = (vi[9] + 3) & 0xFFFFu;
                        vi[11] = (vi[11] + 1) & 0xFFFFu;
                        vi[15] = (u32)(0xf7 + 0x66 * p);
                    }
                }
            }
            vi[10] = (vi[10] - 1) & 0xFFFFu;
        } while ((int16_t)vi[10] > 0);
        vi[10] = vi[11];
        vi[9] = nv_ilw(d, 27, 0);
        vi[7] = nv_ilw(d, 28, 0);
        nv_isw(d, 27, 0, vi[7]);
        nv_isw(d, 28, 0, vi[9]);
        vi[11] = 0;
        if (vi[10] == 0) { b25f_cnt[5]++; return; }
    }
    /* 0x30a: the polygon to the screen, in place; its tag; kicked when it has 3 vertices or more */
    vi[8] = vi[10];
    for (int j = 0; j < 4; j++) memcpy(v->vf[28 + j], b25_q(d, 9u + (u32)j), 16);
    memcpy(v->vf[27], k->s27, 16);
    v->vf[26][0] = b25_q(d, 3)[0];
    v->vf[26][1] = b25_q(d, 3)[1];
    v->ireg = 0x437F0000u;
    do {
        u32 *P0 = b25_q(d, vi[7]), *P1 = b25_q(d, vi[7] + 1), *P2 = b25_q(d, vi[7] + 2);
        float acc[4], c[4], col[4], sx, sy, sz;
        sx = nv_c(P0[0]) + k->off[0];
        sy = nv_c(P0[1]) + k->off[1];
        b25_xf(k->ms, P2, acc, c);
        nv_div(v, 0x3F800000u, nv_fb(c[3]));
        float q = nv_uf(v->q);
        for (int l = 0; l < 4; l++) c[l] = c[l] * q;
        sx = sx * q; sy = sy * q; sz = nv_c(P0[2]) * q;
        for (int l = 0; l < 4; l++) col[l] = nv_c(P1[l]) * k->scl[l];
        b25_mac(v, col);
        u32 o[4];
        for (int l = 0; l < 4; l++) {
            u32 x = vu0_mini(vu0_max(nv_fb(col[l]), 0u), 0x437F0000u);
            o[l] = nv_ftoi1(x, 0);
        }
        u32 w0 = P0[3];
        P0[0] = nv_fb(sx); P0[1] = nv_fb(sy); P0[2] = nv_fb(sz); P0[3] = w0;
        memcpy(P1, o, 16);
        P2[0] = nv_ftoi1(nv_fb(c[0]), 4); P2[1] = nv_ftoi1(nv_fb(c[1]), 4); P2[2] = nv_ftoi1(nv_fb(c[2]), 4);
        P2[3] = 0x3F800000u;
        b25_setq(v, 20, P0); b25_setq(v, 21, P1); b25_setq(v, 22, P2);
        for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(acc[l]);
        vi[7] = (vi[7] + 3) & 0xFFFFu;
        vi[8] = (vi[8] - 1) & 0xFFFFu;
    } while ((int16_t)vi[8] > 0);
    vi[7] = (nv_ilw(d, 27, 0) - 1) & 0xFFFFu;
    memcpy(v->vf[31], b25_q(d, 17), 16);
    memcpy(b25_q(d, vi[7]), v->vf[31], 16);
    vi[8] = 0x8000u | vi[10];
    nv_isw(d, vi[7], 0, vi[8]);
    vi[10] = (vi[10] - 3) & 0xFFFFu;
    if ((int16_t)vi[10] >= 0) {
        b25f_cnt[4]++;
        kick(vi[7] & 0x3FFu);
        vi[7] = nv_ilw(d, 27, 0);
        vi[8] = nv_ilw(d, 28, 0);
        vi[9] = nv_ilw(d, 38, 0);
        vi[10] = nv_ilw(d, 39, 0);
        nv_isw(d, 27, 0, vi[9]);
        nv_isw(d, 28, 0, vi[10]);
        nv_isw(d, 38, 0, vi[7]);
        nv_isw(d, 39, 0, vi[8]);
    }
}
static int b25f_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    if (pc == 0) {                                 /* 0x000: every register 0, the buffers, the setup packet */
        for (int i = 1; i < 32; i++) memset(v->vf[i], 0, 16);
        memset(v->mlast, 0, 16);
        v->mmask = NXYZW;
        v->mset = 1;
        for (int i = 1; i < 16; i++) vi[i] = 0;
        nv_lq(v, 1, NXYZ, d, 8);
        vi[14] = nv_ilw(d, 1, 3);
        nv_isw(d, 27, 0, 0x35);
        nv_isw(d, 28, 0, 0x53);
        nv_isw(d, 38, 0, 0x71);
        nv_isw(d, 39, 0, 0x8f);
        vi[7] = 0xd; vi[9] = 0x8f;
        kick(vi[7]);
    } else if (pc != 0x89) return -1;
    B25K k;                                        /* 2..12 are read only: the call's constants */
    for (int j = 0; j < 4; j++)
        for (int l = 0; l < 4; l++) {
            k.mc[j][l] = nv_c(b25_q(d, 4u + (u32)j)[l]);
            k.ms[j][l] = nv_c(b25_q(d, 9u + (u32)j)[l]);
        }
    for (int l = 0; l < 4; l++) {
        float f = (float)(int32_t)b25_q(d, 2)[l];
        k.s27[l] = nv_fb(f);
        k.scl[l] = f;
    }
    k.off[0] = nv_c(b25_q(d, 3)[0]);
    k.off[1] = nv_c(b25_q(d, 3)[1]);
    /* 0x02d: the batch */
    vi[4] = rt_vu1_top & 0x3FFu;
    vi[3] = nv_ilw(d, vi[4], 0);
    vi[4] = (vi[4] + 6) & 0xFFFFu;
    nv_isw(d, 27, 3, vi[14]);
    nv_isw(d, 28, 3, vi[14]);
    do {                                           /* 0x032: a vertex */
        b25f_cnt[0]++;
        vi[7] = nv_ilw(d, 28, 3);
        vi[8] = nv_ilw(d, 27, 3);
        nv_isw(d, 28, 3, vi[8]);
        vi[8] = nv_ilw(d, vi[4] + 8, 3);
        nv_isw(d, 27, 3, vi[8]);
        for (u32 j = 0; j < 6; j++) b25_cpy(d, 29 + j, 32 + j);
        u32 *I0 = b25_q(d, vi[4]), *I1 = b25_q(d, vi[4] + 1), *I2 = b25_q(d, vi[4] + 2);
        u32 i0[4], i1[4], i2[4];
        memcpy(i0, I0, 16); memcpy(i1, I1, 16); memcpy(i2, I2, 16);
        u32 *m35 = b25_q(d, 35), *m36 = b25_q(d, 36), *m37 = b25_q(d, 37);
        u32 r2w = m35[3], r4w = m37[3];
        m35[0] = i0[0]; m35[1] = i0[1]; m35[2] = i0[2];
        memcpy(m36, i1, 16);
        m37[0] = i2[0]; m37[1] = i2[1]; m37[2] = i2[2];
        (void)r4w;
        float sx = nv_c(i0[0]) + k.off[0], sy = nv_c(i0[1]) + k.off[1];
        float acc[4], p[4], cacc[4], cp[4], col[4];
        b25_xf(k.ms, i2, acc, p);
        nv_div(v, 0x3F800000u, nv_fb(p[3]));
        float q = nv_uf(v->q);
        for (int l = 0; l < 4; l++) p[l] = p[l] * q;
        sx = sx * q; sy = sy * q;
        float sz = nv_c(i0[2]) * q;
        for (int l = 0; l < 4; l++) col[l] = nv_c(i1[l]) * k.scl[l];
        b25_xf(k.mc, i2, cacc, cp);
        v->clip = ((v->clip << 6) | b25_code(cp)) & 0xFFFFFFu;
        u32 o3[4], o4[4];
        for (int l = 0; l < 4; l++) {
            u32 x = vu0_mini(vu0_max(nv_fb(col[l]), 0u), 0x437F0000u);
            o3[l] = nv_ftoi1(vu0_mini(vu0_max(x, 0u), 0x437F0000u), 0);
        }
        o4[0] = nv_ftoi1(nv_fb(p[0]), 4); o4[1] = nv_ftoi1(nv_fb(p[1]), 4); o4[2] = nv_ftoi1(nv_fb(p[2]), 4); o4[3] = i2[3];
        I0[0] = nv_fb(sx); I0[1] = nv_fb(sy); I0[2] = nv_fb(sz);
        memcpy(I1, o3, 16);
        memcpy(I2, o4, 16);
        /* the registers the vertex leaves */
        v->vf[2][0] = nv_fb(sx); v->vf[2][1] = nv_fb(sy); v->vf[2][2] = nv_fb(sz); v->vf[2][3] = r2w;
        memcpy(v->vf[3], o3, 16);
        memcpy(v->vf[4], o4, 16);
        b25_setf(v, 5, cp);
        v->vf[26][0] = b25_q(d, 3)[0];
        v->vf[26][1] = b25_q(d, 3)[1];
        memcpy(v->vf[27], k.s27, 16);
        for (int j = 0; j < 4; j++) memcpy(v->vf[28 + j], b25_q(d, 4u + (u32)j), 16);
        for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(cacc[l]);
        v->ireg = 0x437F0000u;
        b25_mac(v, cp);
        vi[1] = (v->clip & 0x3f) != 0;
        if (vi[1]) {
            nv_isw(d, vi[4] + 2, 3, vi[14]);
            nv_isw(d, vi[4] + 5, 3, vi[14]);
            nv_isw(d, vi[4] + 8, 3, vi[14]);
        }
        if (vi[7] != vi[14]) b25f_clip_tri(v, d, kick, &k);
        vi[4] = (vi[4] + 3) & 0xFFFFu;           /* 0x079 */
        vi[3] = (vi[3] - 1) & 0xFFFFu;
    } while ((int16_t)vi[3] > 0);
    vi[11] = rt_vu1_top & 0x3FFu;                  /* 0x07e: the batch's tag */
    vi[10] = nv_ilw(d, vi[11], 0);
    vi[7] = 0x8000u | vi[10];
    vi[10] = (vi[11] + 5) & 0xFFFFu;
    nv_isw(d, vi[10], 0, vi[7]);
    vi[2] = (vi[11] + 2) & 0xFFFFu;
    return 0x89;
}
#ifndef HLE_VITA                                   /* the reference: one helper call an instruction (FF12_NFXREF=1) */
static uint64_t b25r_cnt[6];                       /* (debug) vertices, triangles clipped, edges, crossings, kicks, empty */
static void b25r_isect(NfxVu *v, uint8_t *d, int axis, int neg)   /* the subroutines at 0x347 .. 0x3eb */
{
    b25r_cnt[3]++;
    for (int k = 0; k < 8; k++) nv_lq(v, 20 + k, NXYZW, d, 19u + (u32)k);
    nv_fmac(v, NV_SUB, 24, 24, 20, -1, NXYZW);
    nv_fmac(v, NV_SUB, 25, 25, 21, -1, NXYZW);
    nv_fmac(v, NV_SUB, 26, 26, 22, -1, NXYZW);
    if (neg) {
        v->ireg = 0xBF800000u;
        nv_fmac(v, NV_MUL, 23, 23, NV_I, -1, NW);
        nv_fmac(v, NV_MUL, 27, 27, NV_I, -1, NW);
    }
    nv_fmac(v, NV_SUB, 23, 23, 23, 3, NXYZ);
    nv_fmac(v, NV_SUB, 27, 27, 27, 3, NXYZ);
    nv_abs(v, 23, 23, NXYZW);
    nv_abs(v, 27, 27, NXYZW);
    nv_fmac(v, NV_ADD, 27, 23, 27, -1, NXYZ);
    nv_div(v, v->vf[23][axis], v->vf[27][axis]);
    nv_fmac(v, NV_MUL, 27, 0, NV_Q, -1, NW);
    nv_abs(v, 27, 27, NW);
    nv_fmac(v, NV_MUL, 24, 24, 27, 3, NXYZW);
    nv_fmac(v, NV_MUL, 25, 25, 27, 3, NXYZW);
    nv_fmac(v, NV_MUL, 26, 26, 27, 3, NXYZW);
    nv_fmac(v, NV_ADD, 24, 24, 20, -1, NXYZW);
    nv_fmac(v, NV_ADD, 25, 25, 21, -1, NXYZW);
    nv_fmac(v, NV_ADD, 26, 26, 22, -1, NXYZW);
    nv_sq(v, 24, NXYZW, d, 19);
    nv_sq(v, 25, NXYZW, d, 20);
    nv_sq(v, 26, NXYZW, d, 21);
}
static inline void b25r_xf(NfxVu *v, int dst, int src)            /* dst = (vf28..31) * src.xyz1 */
{
    nv_fmac(v, NV_MUL, NV_ACC, 28, src, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 29, src, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 30, src, 2, NXYZW);
    nv_fmac(v, NV_MADD, dst, 31, 0, 3, NXYZW);
}
static void b25r_clip_tri(NfxVu *v, uint8_t *d, NfxKick kick)      /* 0x08b: the triangle in 29..37 */
{
    static const struct { u32 both, a, b; int axis, neg; } pl[6] = {
        {0x820, 0x800, 0x20, 2, 1}, {0x410, 0x400, 0x10, 2, 0}, {0x082, 0x080, 0x02, 0, 1},
        {0x041, 0x040, 0x01, 0, 0}, {0x208, 0x200, 0x08, 1, 1}, {0x104, 0x100, 0x04, 1, 0}};
    u32 *vi = v->vi;
    b25r_cnt[1]++;
    vi[10] = 3;
    for (int k = 0; k < 4; k++) nv_lq(v, 28 + k, NXYZW, d, 4u + (u32)k);
    vi[7] = nv_ilw(d, 27, 0);
    vi[9] = nv_ilw(d, 28, 0);
    vi[11] = 0;
    for (u32 k = 0; k < 3; k++) {
        nv_lq(v, 20, NXYZW, d, 29 + 3 * k);
        nv_lq(v, 21, NXYZW, d, 30 + 3 * k);
        nv_lq(v, 22, NXYZW, d, 31 + 3 * k);
        nv_sq(v, 20, NXYZW, d, vi[7] + 3 * k);
        nv_sq(v, 21, NXYZW, d, vi[7] + 3 * k + 1);
        nv_sq(v, 22, NXYZW, d, vi[7] + 3 * k + 2);
    }
    for (int p = 0; p < 6; p++) {
        do {
            nv_lq(v, 20, NXYZW, d, vi[7]);
            nv_lq(v, 21, NXYZW, d, vi[7] + 1);
            nv_lq(v, 22, NXYZW, d, vi[7] + 2);
            vi[8] = 1;
            b25r_cnt[2]++;
            if (vi[8] == vi[10]) vi[7] = nv_ilw(d, 27, 0);
            else vi[7] = (vi[7] + 3) & 0xFFFFu;
            nv_lq(v, 24, NXYZW, d, vi[7]);
            nv_lq(v, 25, NXYZW, d, vi[7] + 1);
            nv_lq(v, 26, NXYZW, d, vi[7] + 2);
            b25r_xf(v, 23, 22);
            b25r_xf(v, 27, 26);
            nv_clip(v, 23, 23);
            nv_clip(v, 27, 27);
            vi[1] = (v->clip & pl[p].both) != 0;
            if (!vi[1]) {
                nv_sq(v, 20, NXYZW, d, vi[9]);
                nv_sq(v, 21, NXYZW, d, vi[9] + 1);
                nv_sq(v, 22, NXYZW, d, vi[9] + 2);
                vi[9] = (vi[9] + 3) & 0xFFFFu;
                vi[11] = (vi[11] + 1) & 0xFFFFu;
            } else {
                vi[1] = (v->clip & pl[p].a) != 0;
                vi[8] = vi[1];
                vi[1] = (v->clip & pl[p].b) != 0;
                vi[8] &= vi[1];
                if (!vi[8]) {
                    vi[1] = (v->clip & pl[p].b) != 0;
                    nv_sq(v, 20, NXYZW, d, 19);
                    if (vi[1]) {                   /* A in, B out: A and the crossing */
                        for (int k = 1; k < 8; k++) nv_sq(v, 20 + k, NXYZW, d, 19u + (u32)k);
                        nv_sq(v, 20, NXYZW, d, vi[9]);
                        nv_sq(v, 21, NXYZW, d, vi[9] + 1);
                        nv_sq(v, 22, NXYZW, d, vi[9] + 2);
                        b25r_isect(v, d, pl[p].axis, pl[p].neg);
                        nv_lq(v, 20, NXYZW, d, 19);
                        nv_lq(v, 21, NXYZW, d, 20);
                        nv_lq(v, 22, NXYZW, d, 21);
                        nv_sq(v, 20, NXYZW, d, vi[9] + 3);
                        nv_sq(v, 21, NXYZW, d, vi[9] + 4);
                        nv_sq(v, 22, NXYZW, d, vi[9] + 5);
                        vi[9] = (vi[9] + 6) & 0xFFFFu;
                        vi[11] = (vi[11] + 2) & 0xFFFFu;
                        vi[15] = (u32)(0xe3 + 0x66 * p);
                    } else {                       /* A out, B in: the crossing */
                        for (int k = 0; k < 4; k++) nv_sq(v, 20 + k, NXYZW, d, 23u + (u32)k);
                        for (int k = 0; k < 4; k++) nv_sq(v, 24 + k, NXYZW, d, 19u + (u32)k);
                        b25r_isect(v, d, pl[p].axis, pl[p].neg);
                        nv_lq(v, 21, NXYZW, d, 19);
                        nv_lq(v, 22, NXYZW, d, 20);
                        nv_lq(v, 23, NXYZW, d, 21);
                        nv_sq(v, 21, NXYZW, d, vi[9]);
                        nv_sq(v, 22, NXYZW, d, vi[9] + 1);
                        nv_sq(v, 23, NXYZW, d, vi[9] + 2);
                        vi[9] = (vi[9] + 3) & 0xFFFFu;
                        vi[11] = (vi[11] + 1) & 0xFFFFu;
                        vi[15] = (u32)(0xf7 + 0x66 * p);
                    }
                }
            }
            vi[10] = (vi[10] - 1) & 0xFFFFu;
        } while ((int16_t)vi[10] > 0);
        vi[10] = vi[11];
        vi[9] = nv_ilw(d, 27, 0);
        vi[7] = nv_ilw(d, 28, 0);
        nv_isw(d, 27, 0, vi[7]);
        nv_isw(d, 28, 0, vi[9]);
        vi[11] = 0;
        if (vi[10] == 0) { b25r_cnt[5]++; return; }
    }
    /* 0x30a: the polygon to the screen, in place; its tag; kicked when it has 3 vertices or more */
    vi[8] = vi[10];
    for (int k = 0; k < 4; k++) nv_lq(v, 28 + k, NXYZW, d, 9u + (u32)k);
    nv_lq(v, 27, NXYZW, d, 2);
    nv_itof(v, 27, 27, 0, NXYZW);
    nv_lq(v, 26, NXY, d, 3);
    do {
        nv_lq(v, 20, NXYZW, d, vi[7]);
        nv_lq(v, 21, NXYZW, d, vi[7] + 1);
        nv_lq(v, 22, NXYZW, d, vi[7] + 2);
        nv_fmac(v, NV_ADD, 20, 20, 26, -1, NXY);
        b25r_xf(v, 22, 22);
        nv_div(v, v->vf[0][3], v->vf[22][3]);
        nv_fmac(v, NV_MUL, 22, 22, NV_Q, -1, NXYZW);
        nv_fmac(v, NV_MUL, 20, 20, NV_Q, -1, NXYZ);
        nv_fmac(v, NV_MUL, 21, 21, 27, -1, NXYZW);
        nv_ftoi(v, 22, 22, 4, NXYZ);
        nv_minmax(v, 1, 21, 21, 0, 0, NXYZW);
        v->ireg = 0x437F0000u;
        nv_minmax(v, 0, 21, 21, NV_I, -1, NXYZW);
        nv_ftoi(v, 21, 21, 0, NXYZW);
        v->vf[22][3] = 0x3F800000u;
        nv_sq(v, 20, NXYZW, d, vi[7]);
        nv_sq(v, 21, NXYZW, d, vi[7] + 1);
        nv_sq(v, 22, NXYZW, d, vi[7] + 2);
        vi[7] = (vi[7] + 3) & 0xFFFFu;
        vi[8] = (vi[8] - 1) & 0xFFFFu;
    } while ((int16_t)vi[8] > 0);
    vi[7] = (nv_ilw(d, 27, 0) - 1) & 0xFFFFu;
    nv_lq(v, 31, NXYZW, d, 17);
    nv_sq(v, 31, NXYZW, d, vi[7]);
    vi[8] = 0x8000u | vi[10];
    nv_isw(d, vi[7], 0, vi[8]);
    vi[10] = (vi[10] - 3) & 0xFFFFu;
    if ((int16_t)vi[10] >= 0) {
        b25r_cnt[4]++;
        kick(vi[7] & 0x3FFu);
        vi[7] = nv_ilw(d, 27, 0);
        vi[8] = nv_ilw(d, 28, 0);
        vi[9] = nv_ilw(d, 38, 0);
        vi[10] = nv_ilw(d, 39, 0);
        nv_isw(d, 27, 0, vi[9]);
        nv_isw(d, 28, 0, vi[10]);
        nv_isw(d, 38, 0, vi[7]);
        nv_isw(d, 39, 0, vi[8]);
    }
}
static int b25r_run(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    if (pc == 0) {                                 /* 0x000: every register 0, the buffers, the setup packet */
        for (int i = 1; i < 32; i++) memset(v->vf[i], 0, 16);
        memset(v->mlast, 0, 16);
        v->mmask = NXYZW;
        v->mset = 1;
        for (int i = 1; i < 16; i++) vi[i] = 0;
        nv_lq(v, 1, NXYZ, d, 8);
        vi[14] = nv_ilw(d, 1, 3);
        vi[7] = 0x35; vi[9] = 0x53;
        nv_isw(d, 27, 0, vi[7]);
        nv_isw(d, 28, 0, vi[9]);
        vi[7] = 0x71; vi[9] = 0x8f;
        nv_isw(d, 38, 0, vi[7]);
        nv_isw(d, 39, 0, vi[9]);
        vi[7] = 0xd;
        kick(vi[7]);
    } else if (pc != 0x89) return -1;
    /* 0x02d: the batch */
    vi[4] = rt_vu1_top & 0x3FFu;
    vi[3] = nv_ilw(d, vi[4], 0);
    vi[4] = (vi[4] + 6) & 0xFFFFu;
    nv_isw(d, 27, 3, vi[14]);
    nv_isw(d, 28, 3, vi[14]);
    do {                                           /* 0x032: a vertex */
        b25r_cnt[0]++;
        vi[7] = nv_ilw(d, 28, 3);
        vi[8] = nv_ilw(d, 27, 3);
        nv_isw(d, 28, 3, vi[8]);
        vi[8] = nv_ilw(d, vi[4] + 8, 3);
        nv_isw(d, 27, 3, vi[8]);
        for (u32 k = 0; k < 6; k += 3) {
            nv_lq(v, 2, NXYZW, d, 32 + k);
            nv_lq(v, 3, NXYZW, d, 33 + k);
            nv_lq(v, 4, NXYZW, d, 34 + k);
            nv_sq(v, 2, NXYZW, d, 29 + k);
            nv_sq(v, 3, NXYZW, d, 30 + k);
            nv_sq(v, 4, NXYZW, d, 31 + k);
        }
        nv_lq(v, 2, NXYZ, d, vi[4]);
        nv_lq(v, 3, NXYZW, d, vi[4] + 1);
        nv_lq(v, 4, NXYZ, d, vi[4] + 2);
        nv_sq(v, 2, NXYZW, d, 35);
        nv_sq(v, 3, NXYZW, d, 36);
        nv_sq(v, 4, NXYZW, d, 37);
        nv_lq(v, 27, NXYZW, d, 2);
        nv_itof(v, 27, 27, 0, NXYZW);
        nv_lq(v, 26, NXY, d, 3);
        nv_fmac(v, NV_ADD, 2, 2, 26, -1, NXY);
        for (int k = 0; k < 4; k++) nv_lq(v, 28 + k, NXYZW, d, 9u + (u32)k);
        b25r_xf(v, 4, 4);
        nv_div(v, v->vf[0][3], v->vf[4][3]);
        nv_fmac(v, NV_MUL, 4, 4, NV_Q, -1, NXYZW);
        nv_fmac(v, NV_MUL, 2, 2, NV_Q, -1, NXYZ);
        nv_fmac(v, NV_MUL, 3, 3, 27, -1, NXYZW);
        nv_minmax(v, 1, 3, 3, 0, 0, NXYZW);
        v->ireg = 0x437F0000u;
        nv_minmax(v, 0, 3, 3, NV_I, -1, NXYZW);
        nv_lq(v, 4, NW, d, vi[4] + 2);
        for (int k = 0; k < 4; k++) nv_lq(v, 28 + k, NXYZW, d, 4u + (u32)k);
        nv_lq(v, 5, NXYZ, d, vi[4] + 2);
        b25r_xf(v, 5, 5);
        nv_clip(v, 5, 5);
        nv_ftoi(v, 4, 4, 4, NXYZ);
        nv_minmax(v, 1, 3, 3, 0, 0, NXYZW);
        nv_minmax(v, 0, 3, 3, NV_I, -1, NXYZW);
        nv_ftoi(v, 3, 3, 0, NXYZW);
        nv_sq(v, 2, NXYZ, d, vi[4]);
        nv_sq(v, 3, NXYZW, d, vi[4] + 1);
        nv_sq(v, 4, NXYZW, d, vi[4] + 2);
        vi[1] = (v->clip & 0x3f) != 0;
        if (vi[1]) {
            nv_isw(d, vi[4] + 2, 3, vi[14]);
            nv_isw(d, vi[4] + 5, 3, vi[14]);
            nv_isw(d, vi[4] + 8, 3, vi[14]);
        }
        if (vi[7] != vi[14]) b25r_clip_tri(v, d, kick);
        vi[4] = (vi[4] + 3) & 0xFFFFu;           /* 0x079 */
        vi[3] = (vi[3] - 1) & 0xFFFFu;
    } while ((int16_t)vi[3] > 0);
    vi[11] = rt_vu1_top & 0x3FFu;                  /* 0x07e: the batch's tag */
    vi[10] = nv_ilw(d, vi[11], 0);
    vi[7] = 0x8000u | vi[10];
    vi[10] = (vi[11] + 5) & 0xFFFFu;
    nv_isw(d, vi[10], 0, vi[7]);
    vi[2] = (vi[11] + 2) & 0xFFFFu;
    return 0x89;
}

#endif

/* ================================================================== unit ccf50b3f76ea638c (E4: 68da417e, e36a7533,
 * f658131a ...) - the soft shadow of an object (fn_00383fa0): rings of points around a centre (count 3.x, the start
 * angle and step from 2.w / 3.x and 4.y), scaled per ring, drawn as strips between rings (subroutine 0x078: ring 100
 * against ring 200) and as strips across one ring (0x0d3: a disc), each vertex transformed (matrix 11-14, 1/w), its
 * triangle's facing (OPMULA / OPMSUB) and a box test against 2 (a vertex outside the box ends the program: E bits at
 * 0x0c8 / 0x0fc / 0x137, continued by MSCNT at 0x0ca / 0x0fe / 0x139); kicked by 0x13f into a double buffer at
 * 0x12c / 0x258 (tags at 0 / 1). Passes: the outer ring, the disc twice, then per ring step (3.y) a strip pair with the
 * colour of 8 faded by 4.w and the scale stepped by 4.x (x 1.2 a step). */
static void e4_xf(NfxVu *v, int r)                 /* ring point -> screen: x, z scaled by vf15.x, + vf06, M, 1/w */
{
    nv_fmac(v, NV_MUL, r, r, 15, 0, NX | NZ);
    nv_fmac(v, NV_ADD, r, r, 6, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 7, r, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 8, r, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 9, r, 2, NXYZW);
    nv_fmac(v, NV_MADD, r, 10, r, 3, NXYZW);
}
static inline void e4_box(NfxVu *v, int a, int b, u32 *s0, u32 *s1, u32 *s2, u32 *s3)   /* sub.xyz vf00: 4 MACs */
{
    nv_fmac(v, NV_SUB, 0, 1, a, -1, NXYZ); *s0 = nv_mac(v);
    nv_fmac(v, NV_SUB, 0, 1, b, -1, NXYZ); *s1 = nv_mac(v);
    nv_fmac(v, NV_SUB, 0, a, 0, -1, NXYZ); *s2 = nv_mac(v);
    nv_fmac(v, NV_SUB, 0, b, 0, -1, NXYZ); *s3 = nv_mac(v);
}
static inline void e4_sqi(NfxVu *v, uint8_t *d, int fs) { nv_sq(v, fs, NXYZW, d, v->vi[2]); v->vi[2] = (v->vi[2] + 1) & 0xFFFFu; }

/* ================================================================== the shared angle routines (E4's 0x14d / 0x15d,
 * 0c40b5e1's 0x13e / 0x14e, 06426683's 0x044 / 0x054 - the same code), the fast form (the same results) */
static void lib_anorm_f(NfxVu *v)                  /* vf25.x into [-pi, pi) */
{
    u32 *vi = v->vi;
    float x = nv_c(v->vf[25][0]);
    u32 s = nv_fb(x - 0.0f) >> 31;
    vi[12] = 0x80;
    float c21 = 0.0f + nv_uf(0x3E22F983u), c23 = 0.0f + nv_uf(0x40C90FDBu);
    vi[13] = vi[12] & (s << 7);
    u32 I = vi[13] ? 0xC0490FDBu : 0x40490FDBu;
    float fi = nv_uf(I);
    float x24 = x + fi, ax = x + fi;
    float x22 = x24 * c21;
    u32 i22 = nv_ftoi1(nv_fb(x22), 0);
    float f22 = (float)(int32_t)i22;
    float x25 = ax - f22 * c23;
    x25 = x25 - fi;
    v->ireg = I;
    v->vf[21][0] = nv_fb(c21); v->vf[23][0] = nv_fb(c23); v->vf[24][0] = nv_fb(x24);
    v->vf[22][0] = nv_fb(f22); v->vf[25][0] = nv_fb(x25);
    v->acc[0] = nv_fb(ax);
    v->mlast[0] = nv_fb(x25); v->mmask = NX; v->mset = 1;
}
static void lib_sincos_f(NfxVu *v)                 /* (cos, sin) of vf25.x into vf26.xy */
{
    u32 *vi = v->vi;
    float x = nv_c(v->vf[25][0]);
    float y26 = 0.0f + x;
    u32 m15e = nv_fb(x - nv_uf(0xBFC90FD8u)) >> 31, m15f = nv_fb(x - 0.0f) >> 31, m160 = nv_fb(x - nv_uf(0x3FC90FDBu)) >> 31;
    float y24 = y26 * -1.0f, x24 = x * -1.0f, x26 = x + 0.0f;
    vi[12] = 0x80;
    vi[13] = vi[12] & (m15e << 7);
    vi[14] = vi[12] & (m15f << 7);
    vi[12] = vi[12] & (m160 << 7);
    const float pi = nv_uf(0x40490FDBu), hp = nv_uf(0x3FC90FDBu);
    if (vi[13]) { x26 = x24 - pi; y26 = y26 + hp; }
    else if (vi[14]) y26 = y26 + hp;
    else if (vi[12]) y26 = y24 + hp;
    else { y26 = y24 + hp; x26 = x24 + pi; }
    float a[2] = {x26, y26}, p20[2], p24[2], p21[2], ac[2], r[2];
    for (int l = 0; l < 2; l++) {
        p20[l] = a[l] * a[l];
        ac[l] = a[l] * 1.0f;
        p24[l] = p20[l] * a[l];
        p21[l] = p24[l] * p20[l];
        ac[l] = ac[l] + p24[l] * nv_uf(0xBE2AAAA4u);
        p24[l] = p21[l] * p20[l];
        ac[l] = ac[l] + p21[l] * nv_uf(0x3C08873Eu);
        p21[l] = p24[l] * p20[l];
        ac[l] = ac[l] + p24[l] * nv_uf(0xB94FB21Fu);
        r[l] = ac[l] + p21[l] * nv_uf(0x362E9C14u);
    }
    v->ireg = 0x362E9C14u;
    for (int l = 0; l < 2; l++) {
        v->vf[20][l] = nv_fb(p20[l]); v->vf[21][l] = nv_fb(p21[l]); v->vf[24][l] = nv_fb(p24[l]);
        v->vf[26][l] = nv_fb(r[l]); v->acc[l] = nv_fb(ac[l]); v->mlast[l] = nv_fb(r[l]);
    }
    v->mmask = NXY; v->mset = 1;
}

/* the fast form of the strip loops (0x095 and 0x103; the same results): the subroutine's constants clamped once,
   a point's arithmetic on floats, the registers written once an iteration (the values each one's last writer leaves) */
typedef struct { float f15, v6[3], m[4][4], b1[3]; } E4K;
static void e4k_load(const NfxVu *v, E4K *k)
{
    k->f15 = nv_c(v->vf[15][0]);
    for (int l = 0; l < 3; l++) { k->v6[l] = nv_c(v->vf[6][l]); k->b1[l] = nv_c(v->vf[1][l]); }
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) k->m[j][l] = nv_c(v->vf[7 + j][l]);
}
static inline void e4_pt(const E4K *k, const u32 *P, float acc[4], float r[4])   /* MULbc.xz ADD.xyz, MULA..MADD */
{
    float x = nv_c(P[0]) * k->f15, z = nv_c(P[2]) * k->f15;
    x = x + k->v6[0];
    float y = nv_c(P[1]) + k->v6[1];
    z = z + k->v6[2];
    float w = nv_c(P[3]);
    for (int l = 0; l < 4; l++) {
        float a = k->m[0][l] * x;
        a = a + k->m[1][l] * y;
        a = a + k->m[2][l] * z;
        acc[l] = a;
        r[l] = a + k->m[3][l] * w;
    }
}
static inline u32 e4_sgn(float a, float b)         /* the sign bits (0xe0) of SUB.xyz's MAC: lane l -> bit 7 - l */
{
    return (nv_fb(a - b) >> 31);
}
/* one iteration's arithmetic: P, R -> vf29 / vf30 (the screen points), the facing of the strip's last triangle (MAC z
   sign of OPMSUB) and the box test; the registers left as the microcode leaves them after its last FMAC */
static void e4_pair(NfxVu *v, const E4K *k, const u32 *P, const u32 *R, u32 *face, u32 *s0, u32 *s1, u32 *s2, u32 *s3)
{
    float a29[4], r29[4], a30[4], r30[4], p27[4], p28[4], ac[3], o[3];
    e4_pt(k, P, a29, r29);
    nv_div(v, 0x3F800000u, nv_fb(r29[3]));
    float q = nv_uf(v->q);
    e4_pt(k, R, a30, r30);
    for (int l = 0; l < 4; l++) r29[l] = r29[l] * q;
    nv_div(v, 0x3F800000u, nv_fb(r30[3]));
    q = nv_uf(v->q);
    for (int l = 0; l < 4; l++) r30[l] = r30[l] * q;
    for (int l = 0; l < 4; l++) { p27[l] = nv_c(v->vf[27][l]); p28[l] = nv_c(v->vf[28][l]); }
    p27[0] = p27[0] - r29[0]; p27[1] = p27[1] - r29[1];
    p28[0] = r30[0] - r29[0]; p28[1] = r30[1] - r29[1];
    ac[0] = p27[1] * p28[2]; ac[1] = p27[2] * p28[0]; ac[2] = p27[0] * p28[1];
    o[0] = ac[0] - p28[1] * p27[2]; o[1] = ac[1] - p28[2] * p27[0]; o[2] = ac[2] - p28[0] * p27[1];
    (void)o[0]; (void)o[1];
    *face = (nv_fb(o[2]) >> 31) << 5;
    u32 a = 0, b = 0, c = 0, e = 0;
    for (int l = 0; l < 3; l++) {
        a |= e4_sgn(k->b1[l], r29[l]) << (7 - l);
        b |= e4_sgn(k->b1[l], r30[l]) << (7 - l);
        c |= e4_sgn(r29[l], 0.0f) << (7 - l);
        e |= e4_sgn(r30[l], 0.0f) << (7 - l);
    }
    *s0 = a; *s1 = b; *s2 = c; *s3 = e;
    for (int l = 0; l < 4; l++) {
        v->vf[27][l] = nv_fb(r29[l]);
        v->vf[28][l] = nv_fb(r30[l]);
        v->vf[29][l] = nv_ftoi1(nv_fb(r29[l]), 4);
        v->vf[30][l] = nv_ftoi1(nv_fb(r30[l]), 4);
    }
    v->acc[0] = nv_fb(ac[0]); v->acc[1] = nv_fb(ac[1]); v->acc[2] = nv_fb(ac[2]); v->acc[3] = nv_fb(a30[3]);
    for (int l = 0; l < 3; l++) v->mlast[l] = nv_fb(r30[l] - 0.0f);
    v->mmask = NXYZ;
    v->mset = 1;
}
static void e4_it078(NfxVu *v, uint8_t *d, const E4K *k)   /* 0x095 .. 0x0c6 */
{
    u32 *vi = v->vi, face, s0, s1, s2, s3;
    vi[5] = (vi[5] - 1) & 0xFFFFu;
    e4_pair(v, k, nv_m(d, 100 + vi[4]), nv_m(d, 200 + vi[4]), &face, &s0, &s1, &s2, &s3);
    vi[10] = 0x20;
    vi[11] = vi[10] & face;
    vi[10] = 0xe0;
    vi[6] = s0; vi[13] = s1; vi[7] = s2; vi[14] = s3;
    vi[6] = (vi[6] + vi[7]) & 0xFFFFu;
    vi[13] = (vi[13] + vi[14]) & 0xFFFFu;
    vi[6] = (vi[6] + vi[13]) & 0xFFFFu;
    memcpy(nv_m(d, vi[2]), v->vf[14], 16);
    vi[2] = (vi[2] + 1) & 0xFFFFu;
    memcpy(nv_m(d, vi[2]), v->vf[29], 16);
    memcpy(nv_m(d, vi[2] + 1), v->vf[30], 16);
    vi[3] = (vi[3] + 1) & 0xFFFFu;
    if (vi[11] == vi[12]) {
        nv_m(d, vi[2])[3] = v->vf[11][3];
        nv_m(d, vi[2] + 1)[3] = v->vf[11][3];
    }
}
static void e4_it103(NfxVu *v, uint8_t *d, const E4K *k)   /* 0x103 .. 0x135 */
{
    u32 *vi = v->vi, face, s0, s1, s2, s3;
    vi[5] = (vi[5] - 2) & 0xFFFFu;
    vi[3] = (vi[3] + 2) & 0xFFFFu;
    e4_pair(v, k, nv_m(d, vi[4]), nv_m(d, vi[10]), &face, &s0, &s1, &s2, &s3);
    vi[11] = 0x20 & face;
    vi[14] = 0xe0;
    vi[6] = s0; vi[13] = s1; vi[7] = s2; vi[14] = s3;
    vi[6] = (vi[6] + vi[7]) & 0xFFFFu;
    vi[13] = (vi[13] + vi[14]) & 0xFFFFu;
    vi[6] = (vi[6] + vi[13]) & 0xFFFFu;
    memcpy(nv_m(d, vi[2]), v->vf[14], 16);
    memcpy(nv_m(d, vi[2] + 2), v->vf[14], 16);
    memcpy(nv_m(d, vi[2] + 1), v->vf[29], 16);
    memcpy(nv_m(d, vi[2] + 3), v->vf[30], 16);
    if (vi[11] == vi[12]) {
        nv_m(d, vi[2] + 1)[3] = v->vf[11][3];
        nv_m(d, vi[2] + 3)[3] = v->vf[11][3];
    }
}

/* a strip's first pair (0x07b .. 0x090 / 0x0d7 .. 0x0e8, the fast form): P, R to the screen; vf27 / vf28 the points,
   vf29 / vf30 their FTOI4, ACC / Q / MAC as the second point's MULQ leaves them */
static void e4_pair0(NfxVu *v, const E4K *k, const u32 *P, const u32 *R, float o27[4], float o28[4])
{
    float a27[4], a28[4];
    e4_pt(k, P, a27, o27);
    nv_div(v, 0x3F800000u, nv_fb(o27[3]));
    float q = nv_uf(v->q);
    e4_pt(k, R, a28, o28);
    for (int l = 0; l < 4; l++) o27[l] = o27[l] * q;
    nv_div(v, 0x3F800000u, nv_fb(o28[3]));
    q = nv_uf(v->q);
    for (int l = 0; l < 4; l++) o28[l] = o28[l] * q;
    for (int l = 0; l < 4; l++) {
        v->vf[27][l] = nv_fb(o27[l]);
        v->vf[28][l] = nv_fb(o28[l]);
        v->vf[29][l] = nv_ftoi1(nv_fb(o27[l]), 4);
        v->vf[30][l] = nv_ftoi1(nv_fb(o28[l]), 4);
        v->acc[l] = nv_fb(a28[l]);
        v->mlast[l] = nv_fb(o28[l]);
    }
    v->mmask = NXYZW;
    v->mset = 1;
}
static int e4_ref;                                 /* FF12_NFXREF=1: the strip loops one helper an instruction */
static int ccf5_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    u32 s0, s1, s2, s3, mo;
    E4K k;                                         /* (the strip loops' constants) */
    switch (pc) {
    case 0x000: goto L000;
    case 0x078: goto S078;
    case 0x0ca: e4k_load(v, &k); goto L0ca;
    case 0x0fe: e4k_load(v, &k); goto L0fe;
    case 0x139: e4k_load(v, &k); goto L139;
    default: return -1;
    }
L000:
    nv_lq(v, 11, NXYZW, d, 3);
    nv_lq(v, 1, NXYZW, d, 2);
    nv_lq(v, 12, NXYZW, d, 8);
    nv_lq(v, 3, NXYZW, d, 5);
    nv_itof(v, 11, 11, 0, NX); nv_lq(v, 16, NXYZW, d, 0);
    nv_fmac(v, NV_MUL, 29, 0, 0, -1, NY | NZ); nv_lq(v, 8, NXYZW, d, 12);
    nv_fmac(v, NV_ADD, 29, 0, 0, 0, NW); nv_lq(v, 9, NXYZW, d, 13);
    nv_fmac(v, NV_ADD, 29, 0, 3, 0, NX); nv_lq(v, 2, NXYZW, d, 4);
    {   /* 0x008: ITOF and DIV read before either writes */
        u32 s = v->vf[1][3], t = v->vf[11][0];
        nv_itof(v, 12, 12, 0, NXYZW);
        nv_div(v, s, t);
    }
    nv_lq(v, 7, NXYZW, d, 11);
    nv_lq(v, 4, NXYZW, d, 6);
    nv_lq(v, 6, NXYZW, d, 7);
    nv_fmac(v, NV_MUL, 12, 12, 2, 2, NW); nv_lq(v, 10, NXYZW, d, 14);
    nv_lq(v, 13, NXYZW, d, 9);
    nv_lq(v, 5, NXYZW, d, 10);
    v->ireg = 0x437F0000u;
    nv_minmax(v, 0, 12, 12, NV_I, -1, NW);
    nv_fmac(v, NV_ADD, 25, 0, NV_Q, -1, NX);
    vi[5] = nv_ilw(d, 3, 0);
    vi[5] = (vi[5] + 1) & 0xFFFFu;
    vi[15] = 0x16; goto S14d;
L016:
    vi[15] = 0x18; goto S15d;
L018:
    nv_fmac(v, NV_ADD, 27, 0, 26, 1, NX); vi[1] = 0x12c;
    nv_fmac(v, NV_SUB, 27, 0, 26, 0, NZ); vi[2] = (vi[1] + 1) & 0xFFFFu;
    nv_fmac(v, NV_ADD, 28, 0, 26, -1, NX); vi[3] = 0;
    nv_fmac(v, NV_ADD, 28, 0, 26, 1, NZ); vi[4] = 0;
    do {                                           /* 0x01c: the unit ring, 300.. */
        vi[5] = (vi[5] - 1) & 0xFFFFu;
        nv_sq(v, 29, NXYZW, d, 300 + vi[4]);
        nv_fmac(v, NV_MUL, NV_ACC, 27, 29, 0, NX | NZ);
        nv_fmac(v, NV_MADD, 29, 28, 29, 2, NX | NZ);
        vi[4] = (vi[4] + 1) & 0xFFFFu;
    } while ((int16_t)vi[5] > 0);
    nv_fmac(v, NV_ADD, 25, 0, 2, 1, NX);
    vi[15] = 0x25; goto S14d;
L025:
    vi[15] = 0x27; goto S15d;
L027:
    nv_fmac(v, NV_ADD, 27, 0, 26, 1, NX); vi[5] = nv_ilw(d, 3, 0);
    nv_fmac(v, NV_SUB, 27, 0, 26, 0, NZ); vi[5] = (vi[5] + 1) & 0xFFFFu;
    nv_fmac(v, NV_ADD, 28, 0, 26, -1, NX); vi[4] = 0;
    nv_fmac(v, NV_ADD, 28, 0, 26, 1, NZ);
    do {                                           /* 0x02b: rings 100 / 200 */
        nv_lq(v, 29, NXYZW, d, 300 + vi[4]);
        vi[5] = (vi[5] - 1) & 0xFFFFu;
        nv_fmac(v, NV_MUL, 29, 29, 3, 1, NX);
        nv_fmac(v, NV_MUL, 29, 29, 3, 2, NZ);
        nv_fmac(v, NV_SUB, 30, 0, 4, 0, NY);
        nv_fmac(v, NV_ADD, 31, 0, 4, 1, NY);
        nv_fmac(v, NV_MUL, NV_ACC, 27, 29, 0, NX | NZ);
        nv_fmac(v, NV_MADD, 29, 28, 29, 2, NX | NZ);
        nv_fmac(v, NV_ADD, 30, 0, 0, 0, NW);
        nv_fmac(v, NV_ADD, 31, 0, 0, 0, NW);
        nv_fmac(v, NV_MUL, 30, 29, 4, 2, NX | NZ);
        nv_fmac(v, NV_MUL, 31, 29, 4, 3, NX | NZ);
        nv_sq(v, 30, NXYZW, d, 100 + vi[4]);
        nv_sq(v, 31, NXYZW, d, 200 + vi[4]);
        vi[4] = (vi[4] + 1) & 0xFFFFu;
    } while ((int16_t)vi[5] > 0);
    nv_fmac(v, NV_ADD, 15, 0, 0, 3, NX); vi[8] = nv_ilw(d, 3, 1);
    vi[10] = 0xf;
    kick(vi[10] & 0x3FFu);
    vi[12] = 0x20;
    nv_move(v, 14, 13, NXYZW);
    vi[15] = 0x42; goto S078;
L042:
    vi[15] = 0x44; goto S13f;
L044:
    vi[12] = 0x20;
    vi[4] = 0xc8;
    vi[15] = 0x48; goto S0d3;
L048:
    vi[15] = 0x4a; goto S13f;
L04a:
    vi[10] = 0x12;
    kick(vi[10] & 0x3FFu);
    nv_move(v, 14, 5, NXYZW);
    vi[9] = 1;
    vi[12] = 0;
    vi[4] = 0xc8;
    vi[15] = 0x52; goto S0d3;
L052:
    vi[15] = 0x54; goto S13f;
L054:
    vi[12] = 0x20;
    vi[4] = 0x64;
    vi[15] = 0x58; goto S0d3;
L058:
    vi[15] = 0x5a; goto S13f;
L05a:                                              /* the ring steps */
    vi[8] = (vi[8] - 1) & 0xFFFFu;
    vi[10] = 0x12;
    kick(vi[10] & 0x3FFu);
    vi[12] = 0;
    nv_move(v, 14, 5, NXYZW);
    vi[15] = 0x61; goto S078;
L061:
    vi[15] = 0x63; goto S13f;
L063:
    vi[10] = 0x15;
    kick(vi[10] & 0x3FFu);
    vi[12] = 0x20;
    nv_ftoi(v, 14, 12, 0, NXYZW);
    vi[15] = 0x69; goto S078;
L069:
    vi[15] = 0x6b; goto S13f;
L06b:
    vi[12] = 0x20;
    vi[4] = 0xc8;
    vi[15] = 0x6f; goto S0d3;
L06f:
    vi[15] = 0x71; goto S13f;
L071:
    nv_fmac(v, NV_MUL, 12, 12, 2, 3, NW); v->ireg = 0x437F0000u;
    nv_minmax(v, 0, 12, 12, NV_I, -1, NW);
    nv_fmac(v, NV_SUB, 15, 15, 2, 0, NXYZW); v->ireg = 0x3F99999Au;
    if ((int16_t)vi[8] > 0) { nv_fmac(v, NV_MUL, 2, 2, NV_I, -1, NX); goto L05a; }
    nv_fmac(v, NV_MUL, 2, 2, NV_I, -1, NX);
    return 0x78;                                   /* 0x076 E */

S078:                                              /* a strip: ring 100 against ring 200 */
    vi[5] = nv_ilw(d, 3, 0);
    vi[4] = 0;
    vi[9] = 0;
    if (!e4_ref) {
        float o27[4], o28[4];
        e4k_load(v, &k);
        const u32 *P = nv_m(d, 100 + vi[4]), *R = nv_m(d, 200 + vi[4]);
        vi[4] = (vi[4] + 1) & 0xFFFFu;
        vi[3] = (vi[3] + 1) & 0xFFFFu;
        e4_pair0(v, &k, P, R, o27, o28);
        e4_sqi(v, d, 14);
        nv_sq(v, 29, NXYZW, d, vi[2]);
        nv_sq(v, 30, NXYZW, d, vi[2] + 1);
        vi[2] = (vi[2] + 2) & 0xFFFFu;
        goto L095;
    }
    nv_lq(v, 27, NXYZW, d, 100 + vi[4]);
    nv_lq(v, 28, NXYZW, d, 200 + vi[4]);
    vi[4] = (vi[4] + 1) & 0xFFFFu;
    nv_fmac(v, NV_MUL, 27, 27, 15, 0, NX | NZ);
    nv_fmac(v, NV_MUL, 28, 28, 15, 0, NX | NZ);
    nv_fmac(v, NV_ADD, 27, 27, 6, -1, NXYZ);
    nv_fmac(v, NV_ADD, 28, 28, 6, -1, NXYZ);
    vi[3] = (vi[3] + 1) & 0xFFFFu;
    nv_fmac(v, NV_MUL, NV_ACC, 7, 27, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 8, 27, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 9, 27, 2, NXYZW);
    nv_fmac(v, NV_MADD, 27, 10, 27, 3, NXYZW);
    nv_div(v, v->vf[0][3], v->vf[27][3]);
    nv_fmac(v, NV_MUL, NV_ACC, 7, 28, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 8, 28, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 9, 28, 2, NXYZW);
    nv_fmac(v, NV_MADD, 28, 10, 28, 3, NXYZW);
    nv_fmac(v, NV_MUL, 27, 27, NV_Q, -1, NXYZW);
    nv_div(v, v->vf[0][3], v->vf[28][3]);
    nv_fmac(v, NV_MUL, 28, 28, NV_Q, -1, NXYZW);
    nv_ftoi(v, 29, 27, 4, NXYZW);
    nv_ftoi(v, 30, 28, 4, NXYZW);
    e4_sqi(v, d, 14);
    nv_sq(v, 29, NXYZW, d, vi[2]);
    nv_sq(v, 30, NXYZW, d, vi[2] + 1);
    vi[2] = (vi[2] + 2) & 0xFFFFu;
    e4k_load(v, &k);
L095:
    {
        do {                                       /* 0x095 */
            if (e4_ref) goto R095;
            e4_it078(v, d, &k);
            goto E0c6;
R095:
            nv_lq(v, 29, NXYZW, d, 100 + vi[4]);
            nv_lq(v, 30, NXYZW, d, 200 + vi[4]);
            vi[5] = (vi[5] - 1) & 0xFFFFu;
            nv_fmac(v, NV_MUL, 29, 29, 15, 0, NX | NZ);
            nv_fmac(v, NV_MUL, 30, 30, 15, 0, NX | NZ);
            nv_fmac(v, NV_ADD, 29, 29, 6, -1, NXYZ);
            nv_fmac(v, NV_ADD, 30, 30, 6, -1, NXYZ);
            nv_fmac(v, NV_MUL, NV_ACC, 7, 29, 0, NXYZW);
            nv_fmac(v, NV_MADD, NV_ACC, 8, 29, 1, NXYZW);
            nv_fmac(v, NV_MADD, NV_ACC, 9, 29, 2, NXYZW);
            nv_fmac(v, NV_MADD, 29, 10, 29, 3, NXYZW);
            nv_div(v, v->vf[0][3], v->vf[29][3]);
            nv_fmac(v, NV_MUL, NV_ACC, 7, 30, 0, NXYZW);
            nv_fmac(v, NV_MADD, NV_ACC, 8, 30, 1, NXYZW);
            nv_fmac(v, NV_MADD, NV_ACC, 9, 30, 2, NXYZW);
            nv_fmac(v, NV_MADD, 30, 10, 30, 3, NXYZW);
            nv_fmac(v, NV_MUL, 29, 29, NV_Q, -1, NXYZW);
            nv_div(v, v->vf[0][3], v->vf[30][3]);
            nv_fmac(v, NV_MUL, 30, 30, NV_Q, -1, NXYZW);
            nv_fmac(v, NV_SUB, 27, 27, 29, -1, NXY);
            nv_fmac(v, NV_SUB, 28, 30, 29, -1, NXY);
            nv_opm(v, 0, NV_ACC, 27, 28);
            nv_opm(v, 1, 0, 28, 27); mo = nv_mac(v);
            vi[10] = 0x20;
            nv_move(v, 27, 29, NXYZW);
            nv_move(v, 28, 30, NXYZW);
            vi[11] = vi[10] & mo;
            e4_box(v, 29, 30, &s0, &s1, &s2, &s3);
            vi[10] = 0xe0;
            vi[6] = vi[10] & s0;
            vi[13] = vi[10] & s1;
            vi[7] = vi[10] & s2;
            vi[14] = vi[10] & s3;
            nv_ftoi(v, 29, 29, 4, NXYZW); vi[6] = (vi[6] + vi[7]) & 0xFFFFu;
            nv_ftoi(v, 30, 30, 4, NXYZW); vi[13] = (vi[13] + vi[14]) & 0xFFFFu;
            vi[6] = (vi[6] + vi[13]) & 0xFFFFu;
            e4_sqi(v, d, 14);
            nv_sq(v, 29, NXYZW, d, vi[2]);
            nv_sq(v, 30, NXYZW, d, vi[2] + 1);
            vi[3] = (vi[3] + 1) & 0xFFFFu;
            if (vi[11] == vi[12]) {
                nv_sq(v, 11, NW, d, vi[2]);
                nv_sq(v, 11, NW, d, vi[2] + 1);
            }
E0c6:
            if (vi[6] != 0) return 0xca;           /* 0x0c8 E */
L0ca:
            vi[2] = (vi[2] + 2) & 0xFFFFu;
            if ((int16_t)vi[5] <= 0) break;
            vi[4] = (vi[4] + 1) & 0xFFFFu;
        } while (1);
    }
    vi[4] = (vi[4] + 1) & 0xFFFFu;
    nv_lq(v, 29, NXYZW, d, vi[2] - 2);
    nv_lq(v, 30, NXYZW, d, vi[2] - 1);
    nv_sq(v, 29, NXYZW, d, vi[1] + 2);
    nv_sq(v, 30, NXYZW, d, vi[1] + 3);
    goto JR;

S0d3:                                              /* a strip across one ring (vi04): point k against point n-1-k */
    vi[5] = nv_ilw(d, 3, 0);
    vi[10] = (vi[4] + vi[5]) & 0xFFFFu;
    vi[10] = (vi[10] - 1) & 0xFFFFu;
    vi[9] = 1;
    if (!e4_ref) {
        float o27[4], o28[4];
        e4k_load(v, &k);
        e4_pair0(v, &k, nv_m(d, vi[4]), nv_m(d, vi[10]), o27, o28);
        u32 a = 0, b = 0, c = 0, e = 0;
        for (int l = 0; l < 3; l++) {
            a |= e4_sgn(k.b1[l], o27[l]) << (7 - l);
            b |= e4_sgn(k.b1[l], o28[l]) << (7 - l);
            c |= e4_sgn(o27[l], 0.0f) << (7 - l);
            e |= e4_sgn(o28[l], 0.0f) << (7 - l);
            v->mlast[l] = nv_fb(o28[l] - 0.0f);
        }
        v->mmask = NXYZ;
        vi[14] = 0xe0;
        vi[6] = a; vi[13] = b; vi[7] = c; vi[14] = e;
        vi[6] = (vi[6] + vi[7]) & 0xFFFFu;
        vi[13] = (vi[13] + vi[14]) & 0xFFFFu;
        vi[6] = (vi[6] + vi[13]) & 0xFFFFu;
        memcpy(nv_m(d, vi[2]), v->vf[14], 16);
        memcpy(nv_m(d, vi[2] + 2), v->vf[14], 16);
        memcpy(nv_m(d, vi[2] + 1), v->vf[29], 16);
        memcpy(nv_m(d, vi[2] + 3), v->vf[30], 16);
        if (vi[6] != 0) return 0xfe;
        goto L0fe;
    }
    nv_lq(v, 27, NXYZW, d, vi[4]);
    nv_lq(v, 28, NXYZW, d, vi[10]);
    nv_fmac(v, NV_MUL, 27, 27, 15, 0, NX | NZ);
    nv_fmac(v, NV_MUL, 28, 28, 15, 0, NX | NZ);
    nv_fmac(v, NV_ADD, 27, 27, 6, -1, NXYZ);
    nv_fmac(v, NV_ADD, 28, 28, 6, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 7, 27, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 8, 27, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 9, 27, 2, NXYZW);
    nv_fmac(v, NV_MADD, 27, 10, 27, 3, NXYZW);
    nv_div(v, v->vf[0][3], v->vf[27][3]);
    nv_fmac(v, NV_MUL, NV_ACC, 7, 28, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 8, 28, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 9, 28, 2, NXYZW);
    nv_fmac(v, NV_MADD, 28, 10, 28, 3, NXYZW);
    nv_fmac(v, NV_MUL, 27, 27, NV_Q, -1, NXYZW);
    nv_div(v, v->vf[0][3], v->vf[28][3]);
    nv_fmac(v, NV_MUL, 28, 28, NV_Q, -1, NXYZW);
    e4_box(v, 27, 28, &s0, &s1, &s2, &s3);
    vi[14] = 0xe0;
    vi[6] = vi[14] & s0;
    vi[13] = vi[14] & s1;
    vi[7] = vi[14] & s2;
    vi[14] = vi[14] & s3;
    nv_ftoi(v, 29, 27, 4, NXYZW); vi[6] = (vi[6] + vi[7]) & 0xFFFFu;
    nv_ftoi(v, 30, 28, 4, NXYZW); vi[13] = (vi[13] + vi[14]) & 0xFFFFu;
    vi[6] = (vi[6] + vi[13]) & 0xFFFFu;
    nv_sq(v, 14, NXYZW, d, vi[2]);
    nv_sq(v, 14, NXYZW, d, vi[2] + 2);
    nv_sq(v, 29, NXYZW, d, vi[2] + 1);
    nv_sq(v, 30, NXYZW, d, vi[2] + 3);
    if (vi[6] != 0) return 0xfe;                   /* 0x0fc E */
L0fe:
    vi[2] = (vi[2] + 4) & 0xFFFFu;
    vi[3] = (vi[3] + 2) & 0xFFFFu;
    vi[4] = (vi[4] + 1) & 0xFFFFu;
    vi[10] = (vi[10] - 1) & 0xFFFFu;
    vi[5] = (vi[5] - 2) & 0xFFFFu;
    if (e4_ref) e4k_load(v, &k);
    do {                                           /* 0x103 */
        if (e4_ref) goto R103;
        e4_it103(v, d, &k);
        goto L135;
R103:
        vi[5] = (vi[5] - 2) & 0xFFFFu;
        nv_lq(v, 29, NXYZW, d, vi[4]);
        nv_lq(v, 30, NXYZW, d, vi[10]);
        nv_fmac(v, NV_MUL, 29, 29, 15, 0, NX | NZ);
        nv_fmac(v, NV_MUL, 30, 30, 15, 0, NX | NZ);
        nv_fmac(v, NV_ADD, 29, 29, 6, -1, NXYZ);
        nv_fmac(v, NV_ADD, 30, 30, 6, -1, NXYZ);
        vi[3] = (vi[3] + 2) & 0xFFFFu;
        nv_fmac(v, NV_MUL, NV_ACC, 7, 29, 0, NXYZW);
        nv_fmac(v, NV_MADD, NV_ACC, 8, 29, 1, NXYZW);
        nv_fmac(v, NV_MADD, NV_ACC, 9, 29, 2, NXYZW);
        nv_fmac(v, NV_MADD, 29, 10, 29, 3, NXYZW);
        nv_div(v, v->vf[0][3], v->vf[29][3]);
        nv_fmac(v, NV_MUL, NV_ACC, 7, 30, 0, NXYZW);
        nv_fmac(v, NV_MADD, NV_ACC, 8, 30, 1, NXYZW);
        nv_fmac(v, NV_MADD, NV_ACC, 9, 30, 2, NXYZW);
        nv_fmac(v, NV_MADD, 30, 10, 30, 3, NXYZW);
        nv_fmac(v, NV_MUL, 29, 29, NV_Q, -1, NXYZW);
        nv_div(v, v->vf[0][3], v->vf[30][3]);
        nv_fmac(v, NV_MUL, 30, 30, NV_Q, -1, NXYZW);
        nv_fmac(v, NV_SUB, 27, 27, 29, -1, NXY);
        nv_fmac(v, NV_SUB, 28, 30, 29, -1, NXY);
        nv_opm(v, 0, NV_ACC, 27, 28);
        nv_opm(v, 1, 0, 28, 27); mo = nv_mac(v);
        vi[11] = 0x20;
        nv_move(v, 27, 29, NXYZW);
        nv_move(v, 28, 30, NXYZW);
        vi[11] = vi[11] & mo;
        e4_box(v, 29, 30, &s0, &s1, &s2, &s3);
        vi[14] = 0xe0;
        vi[6] = vi[14] & s0;
        vi[13] = vi[14] & s1;
        vi[7] = vi[14] & s2;
        vi[14] = vi[14] & s3;
        nv_ftoi(v, 29, 29, 4, NXYZW); vi[6] = (vi[6] + vi[7]) & 0xFFFFu;
        nv_ftoi(v, 30, 30, 4, NXYZW); vi[13] = (vi[13] + vi[14]) & 0xFFFFu;
        vi[6] = (vi[6] + vi[13]) & 0xFFFFu;
        nv_sq(v, 14, NXYZW, d, vi[2]);
        nv_sq(v, 14, NXYZW, d, vi[2] + 2);
        nv_sq(v, 29, NXYZW, d, vi[2] + 1);
        nv_sq(v, 30, NXYZW, d, vi[2] + 3);
        if (vi[11] != vi[12]) goto L135;
        nv_sq(v, 11, NW, d, vi[2] + 1);
        nv_sq(v, 11, NW, d, vi[2] + 3);
L135:
        if (vi[6] != 0) return 0x139;              /* 0x137 E */
L139:
        vi[2] = (vi[2] + 4) & 0xFFFFu;
        vi[10] = (vi[10] - 1) & 0xFFFFu;
        int more = (int16_t)vi[5] > 0;
        vi[4] = (vi[4] + 1) & 0xFFFFu;
        if (!more) break;
    } while (1);
    goto JR;

S13f:                                              /* the packet's tag (vf20 = tag 0 / 1), kicked; the next buffer */
    nv_lq(v, 20, NXYZW, d, vi[9]);
    vi[2] = (vi[1] - 0x12c) & 0xFFFFu;
    vi[3] = (vi[3] + 0x4000) & 0xFFFFu;
    vi[3] = (vi[3] + 0x4000) & 0xFFFFu;
    nv_isw(d, vi[1], 0, vi[3]);
    vi[3] = 0;
    nv_sq(v, 20, NY | NZ | NW, d, vi[1]);
    {
        int eq = vi[2] == 0;
        vi[2] = 0x258;
        if (!eq) vi[2] = 0x12c;
    }
    kick(vi[1] & 0x3FFu);
    vi[1] = vi[2];
    vi[2] = (vi[1] + 1) & 0xFFFFu;
    goto JR;

S14d:                                              /* vf25.x into [-pi, pi) */
    if (!e4_ref) { lib_anorm_f(v); goto JR; }
    nv_fmac(v, NV_SUB, 0, 25, 0, -1, NX); mo = nv_mac(v); vi[12] = 0x80;
    v->ireg = 0x3E22F983u;
    nv_fmac(v, NV_ADD, 21, 0, NV_I, -1, NX); v->ireg = 0x40C90FDBu;
    nv_fmac(v, NV_ADD, 23, 0, NV_I, -1, NX);
    vi[13] = vi[12] & mo;
    v->ireg = 0x40490FDBu;
    if (vi[13] != 0) v->ireg = 0xC0490FDBu;
    nv_fmac(v, NV_ADD, 24, 25, NV_I, -1, NX);
    nv_fmac(v, NV_ADD, NV_ACC, 25, NV_I, -1, NX);
    nv_fmac(v, NV_MUL, 22, 24, 21, 0, NX);
    nv_ftoi(v, 22, 22, 0, NX);
    nv_itof(v, 22, 22, 0, NX);
    nv_fmac(v, NV_MSUB, 25, 22, 23, 0, NX);
    nv_fmac(v, NV_SUB, 25, 25, NV_I, -1, NX);
    goto JR;

S15d:                                              /* (cos, sin) of vf25.x into vf26.xy */
    if (!e4_ref) { lib_sincos_f(v); goto JR; }
    {
        u32 m15e, m15f, m160;
        nv_fmac(v, NV_ADD, 26, 0, 25, 0, NY); v->ireg = 0xBFC90FD8u;
        nv_fmac(v, NV_SUB, 0, 25, NV_I, -1, NX); m15e = nv_mac(v); v->ireg = 0;
        nv_fmac(v, NV_SUB, 0, 25, NV_I, -1, NX); m15f = nv_mac(v); v->ireg = 0x3FC90FDBu;
        nv_fmac(v, NV_SUB, 0, 25, NV_I, -1, NX); m160 = nv_mac(v); v->ireg = 0xBF800000u;
        nv_fmac(v, NV_MUL, 24, 26, NV_I, -1, NY); vi[12] = 0x80;
        nv_fmac(v, NV_MUL, 24, 25, NV_I, -1, NX); vi[13] = vi[12] & m15e;
        nv_fmac(v, NV_ADD, 26, 25, 0, -1, NX); vi[14] = vi[12] & m15f;
        vi[12] = vi[12] & m160;
        v->ireg = 0x40490FDBu;
        if (vi[13]) {                              /* 0x172 */
            nv_fmac(v, NV_SUB, 26, 24, NV_I, -1, NX); v->ireg = 0x3FC90FDBu;
            nv_fmac(v, NV_ADD, 26, 26, NV_I, -1, NY);
        } else {
            v->ireg = 0x3FC90FDBu;
            if (vi[14]) {                          /* 0x170 */
                nv_fmac(v, NV_ADD, 26, 26, NV_I, -1, NY);
            } else {
                v->ireg = 0x3FC90FDBu;
                if (vi[12]) {                      /* 0x16e */
                    nv_fmac(v, NV_ADD, 26, 24, NV_I, -1, NY);
                } else {                           /* 0x16b */
                    nv_fmac(v, NV_ADD, 26, 24, NV_I, -1, NY); v->ireg = 0x40490FDBu;
                    nv_fmac(v, NV_ADD, 26, 24, NV_I, -1, NX);
                }
            }
        }
        nv_fmac(v, NV_MUL, 20, 26, 26, -1, NXY);
        nv_fmac(v, NV_MUL, NV_ACC, 26, 0, 3, NXY);
        nv_fmac(v, NV_MUL, 24, 20, 26, -1, NXY);
        nv_fmac(v, NV_MUL, 21, 24, 20, -1, NXY); v->ireg = 0xBE2AAAA4u;
        nv_fmac(v, NV_MADD, NV_ACC, 24, NV_I, -1, NXY);
        nv_fmac(v, NV_MUL, 24, 21, 20, -1, NXY); v->ireg = 0x3C08873Eu;
        nv_fmac(v, NV_MADD, NV_ACC, 21, NV_I, -1, NXY);
        nv_fmac(v, NV_MUL, 21, 24, 20, -1, NXY); v->ireg = 0xB94FB21Fu;
        nv_fmac(v, NV_MADD, NV_ACC, 24, NV_I, -1, NXY);
        v->ireg = 0x362E9C14u;
        nv_fmac(v, NV_MADD, 26, 21, NV_I, -1, NXY);
    }
    goto JR;

JR:                                                /* JR vi15 */
    switch (vi[15]) {
    case 0x16: goto L016;
    case 0x18: goto L018;
    case 0x25: goto L025;
    case 0x27: goto L027;
    case 0x42: goto L042;
    case 0x44: goto L044;
    case 0x48: goto L048;
    case 0x4a: goto L04a;
    case 0x52: goto L052;
    case 0x54: goto L054;
    case 0x58: goto L058;
    case 0x5a: goto L05a;
    case 0x61: goto L061;
    case 0x63: goto L063;
    case 0x69: goto L069;
    case 0x6b: goto L06b;
    case 0x6f: goto L06f;
    case 0x71: goto L071;
    default: break;
    }
    LOG("NFX: E4 program: JR to 0x%x (not a return point): ended\n", vi[15]);
    return 0;
}

/* ================================================================== unit 5f299747317033e3 (line sparks: 18fc4111,
 * c328d8b6, 4fe8153e, 9e30e2f8, dff11af9, 6840d976, e92eb0a8 ...) - a particle system: per particle (0.x of them,
 * seeded by R from 1.x) a random direction (RNEXT, normalised), speed and spread from 2 / 10 / 3, then 0.y steps: the
 * colour (5, faded by 6) into the packet ahead, the position moved (speed shrinking by 4.w, gravity 3), transformed
 * (13-16, 1/w) and box-tested against 8; two inside points in a row are drawn as a line of 0.z segments (a thin quad
 * strip: ST-less RGBA + XYZ2 pairs, offset across the line by 7.xy). Packets of 90 vertices in two buffers (0xc8 /
 * 0x264, tag 17), the last one kicked at the end. Entry 0 only. */
static uint64_t p5f_cnt[4];                        /* (debug) particles, steps, lines, segments */
static void p5f_norm(NfxVu *v)                     /* 0x087 / 0x0c9: vf26 scaled to at most 2.w long (by 1.w ... ) */
{
    nv_fmac(v, NV_MUL, 27, 26, 26, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 0, 27, 0, NW);
    nv_fmac(v, NV_MADD, NV_ACC, 0, 27, 1, NW);
    nv_fmac(v, NV_MADD, 27, 0, 27, 2, NW);
    nv_sqrt(v, v->vf[27][3]);
    nv_fmac(v, NV_ADD, 27, 0, NV_Q, -1, NX);
    nv_div(v, v->vf[23][3], v->vf[27][0]);
    nv_fmac(v, NV_ADD, 27, 0, NV_Q, -1, NX);
    nv_minmax(v, 0, 27, 27, 0, 3, NX);
    nv_fmac(v, NV_MUL, 26, 26, 27, 0, NXYZ);
}
static void p5f_pos(NfxVu *v)                      /* 0x091 / 0x0d3 .. 0x0a4: the screen position into vf25 */
{
    nv_fmac(v, NV_ADD, 26, 26, 22, -1, NXYZ);
    nv_fmac(v, NV_MUL, 27, 1, 1, -1, NX);
    nv_fmac(v, NV_MUL, 28, 3, 27, 0, NXYZ);
    nv_fmac(v, NV_ADD, 25, 26, 28, -1, NXYZ);
    nv_fmac(v, NV_ADD, 25, 25, 2, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 9, 25, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 10, 25, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 11, 25, 2, NXYZW);
    nv_fmac(v, NV_MADD, 25, 12, 0, 3, NXYZW);
    nv_div(v, v->vf[0][3], v->vf[25][3]);
    nv_fmac(v, NV_MUL, 25, 25, NV_Q, -1, NXYZ);
}
static inline u32 p5f_inside(NfxVu *v, int r)      /* SUB.xyz vf00 = 0 - p, p - 8; FMAND with 0xe0 twice */
{
    nv_fmac(v, NV_SUB, 0, 0, r, -1, NXYZ);
    u32 m0 = nv_mac(v);
    nv_fmac(v, NV_SUB, 0, r, 6, -1, NXYZ);
    u32 m1 = nv_mac(v);
    return 0xe0 & m0 & m1;
}
/* the fast form of a step (0x0b5 .. 0x0f6) and of the segment loop (0x10c .. 0x120): the same arithmetic on floats,
   the registers written once with the values their last writers leave */
static inline void p5f_setf(NfxVu *v, int r, int mask, const float *f)
{
    for (int l = 0; l < 4; l++) if (mask & (8 >> l)) v->vf[r][l] = nv_fb(f[l]);
}
static inline u32 p5f_sg(float a, float b, int l) { return (nv_fb(a - b) >> 31) << (7 - l); }   /* SUB's MAC sign bit */
static inline void p5f_macf(NfxVu *v, const float *f, int mask)
{
    for (int l = 0; l < 4; l++) if (mask & (8 >> l)) v->mlast[l] = nv_fb(f[l]);
    v->mmask = (u32)mask;
    v->mset = 1;
}
/* 0x0b5 .. 0x0f6 (after the step count): 1 = the step's point and the last are both inside (draw the line) */
static int p5f_step(NfxVu *v, uint8_t *d)
{
    u32 *vi = v->vi;
    u32 c25[4];
    for (int l = 0; l < 4; l++) {
        u32 x = vu0_mini(v->vf[5][l], v->vf[6][3]);
        c25[l] = nv_ftoi1(vu0_max(x, 0u), 0);
    }
    vi[7] = nv_ilw(d, 0, 2);
    vi[8] = vi[2];
    do {
        vi[7] = (vi[7] - 1) & 0xFFFFu;
        memcpy(nv_m(d, vi[8]), c25, 16);
        vi[8] = (vi[8] + 4) & 0xFFFFu;
    } while ((int16_t)vi[7] > 0);
    float f01x = nv_c(v->vf[1][0]) - nv_c(v->vf[4][3]);
    float f5[4];
    for (int l = 0; l < 4; l++) f5[l] = nv_c(v->vf[5][l]) + nv_c(v->vf[7][l]);
    p5f_setf(v, 5, NXYZW, f5);
    u32 b01x = vu0_max(nv_fb(f01x), 0u);
    v->vf[1][0] = b01x;
    f01x = nv_c(b01x);
    float f23[4], f26[4], f27[4], f28[3], f25[4], acc[4];
    for (int l = 0; l < 4; l++) f23[l] = nv_c(v->vf[23][l]);
    for (int l = 0; l < 3; l++) f26[l] = f23[l] * f01x;
    for (int l = 0; l < 4; l++) f27[l] = nv_c(v->vf[27][l]);
    int norm = (nv_ilw(d, 1, 1) & 1) == 1;
    vi[7] = nv_ilw(d, 1, 1) & 1;
    vi[8] = 1;
    if (norm) {                                    /* 0x0c9 */
        for (int l = 0; l < 3; l++) f27[l] = f26[l] * f26[l];
        float aw = 1.0f * f27[0];
        aw = aw + 1.0f * f27[1];
        f27[3] = aw + 1.0f * f27[2];
        nv_sqrt(v, nv_fb(f27[3]));
        f27[0] = 0.0f + nv_uf(v->q);
        nv_div(v, nv_fb(f23[3]), nv_fb(f27[0]));
        f27[0] = 0.0f + nv_uf(v->q);
        f27[0] = nv_uf(vu0_mini(nv_fb(f27[0]), 0x3F800000u));
        for (int l = 0; l < 3; l++) f26[l] = f26[l] * f27[0];
    }
    for (int l = 0; l < 3; l++) f26[l] = f26[l] + nv_c(v->vf[22][l]);
    f27[0] = f01x * f01x;
    for (int l = 0; l < 3; l++) {
        f28[l] = nv_c(v->vf[3][l]) * f27[0];
        f25[l] = f26[l] + f28[l];
        f25[l] = f25[l] + nv_c(v->vf[2][l]);
    }
    for (int l = 0; l < 4; l++) {
        float a = nv_c(v->vf[9][l]) * f25[0];
        a = a + nv_c(v->vf[10][l]) * f25[1];
        a = a + nv_c(v->vf[11][l]) * f25[2];
        acc[l] = a;
    }
    float t25[4];
    for (int l = 0; l < 4; l++) t25[l] = acc[l] + nv_c(v->vf[12][l]);
    nv_div(v, 0x3F800000u, nv_fb(t25[3]));
    float q = nv_uf(v->q);
    for (int l = 0; l < 3; l++) t25[l] = t25[l] * q;
    vi[11] = 0xe0;
    float s1[3];
    u32 m0 = 0, m1 = 0;                            /* the MACs' sign bits: 0 - p (0x0ea), p - 8 (0x0eb) */
    for (int l = 0; l < 3; l++) {
        m0 |= p5f_sg(0.0f, t25[l], l);
        s1[l] = t25[l] - nv_c(v->vf[6][l]);
        m1 |= (nv_fb(s1[l]) >> 31) << (7 - l);
    }
    vi[8] = vi[11] & m0 & m1;
    /* the registers so far */
    p5f_setf(v, 26, NXYZ, f26);
    p5f_setf(v, 27, norm ? NXYZW : NX, f27);
    p5f_setf(v, 28, NXYZ, f28);
    p5f_setf(v, 25, NXYZW, t25);
    for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(acc[l]);
    if (vi[8] != vi[11]) {
        p5f_macf(v, s1, NXYZ);
        vi[4] = 1;
        return 0;
    }
    float n26[3], n24[3];
    for (int l = 0; l < 3; l++) { n26[l] = 0.0f + nv_c(v->vf[24][l]); n24[l] = 0.0f + t25[l]; }
    vi[7] = vi[4];
    vi[4] = 0;
    p5f_setf(v, 26, NXYZ, n26);
    p5f_setf(v, 24, NXYZ, n24);
    p5f_macf(v, n24, NXYZ);
    return vi[7] == 0;
}
static void p5f_segs(NfxVu *v, uint8_t *d)         /* 0x10c .. 0x120 */
{
    u32 *vi = v->vi;
    float p28[3], p29[3], lim[3], d27[2], z[3];
    for (int l = 0; l < 3; l++) { p28[l] = nv_c(v->vf[28][l]); p29[l] = nv_c(v->vf[29][l]); lim[l] = nv_c(v->vf[6][l]); }
    d27[0] = nv_c(v->vf[27][0]);
    d27[1] = nv_c(v->vf[27][1]);
    u32 c25[4], o30[4], o31[4];
    memcpy(c25, v->vf[25], 16);
    o31[3] = 0x3F800000u;
    do {
        vi[7] = (vi[7] - 1) & 0xFFFFu;
        o30[3] = nv_m(d, 1)[3];
        for (int l = 0; l < 3; l++) { o30[l] = nv_ftoi1(nv_fb(p28[l]), 4); o31[l] = nv_ftoi1(nv_fb(p29[l]), 4); }
        p28[0] = p28[0] + d27[0]; p28[1] = p28[1] + d27[1];
        p29[0] = p29[0] + d27[0]; p29[1] = p29[1] + d27[1];
        memcpy(nv_m(d, vi[2] + 2), c25, 16);
        memcpy(nv_m(d, vi[2] + 1), o30, 16);
        memcpy(nv_m(d, vi[2] + 3), o31, 16);
        u32 a = 0, b = 0, c = 0, e = 0;
        for (int l = 0; l < 3; l++) {
            a |= p5f_sg(p28[l], lim[l], l);
            b |= p5f_sg(0.0f, p28[l], l);
            c |= p5f_sg(p29[l], lim[l], l);
            z[l] = 0.0f - p29[l];
            e |= (nv_fb(z[l]) >> 31) << (7 - l);
        }
        vi[11] = 0xe0;
        vi[3] = (vi[3] - 1) & 0xFFFFu;
        vi[2] = (vi[2] + 4) & 0xFFFFu;
        vi[10] = 0xe0 & a & b;
        vi[9] = 0xe0 & c;
        if (vi[10] != vi[11]) break;
        vi[9] &= e;
    } while ((int16_t)vi[7] > 0);
    p5f_setf(v, 28, NXY, p28);
    p5f_setf(v, 29, NXY, p29);
    memcpy(v->vf[30], o30, 16);
    memcpy(v->vf[31], o31, 16);
    p5f_macf(v, z, NXYZ);
}

static inline u32 p5f_rn(u32 r) { return (((r << 1) ^ ((r >> 4) & 1) ^ ((r >> 22) & 1)) & 0x7FFFFFu) | 0x3F800000u; }
static inline u32 p5f_rn5(NfxVu *v) { u32 r = v->r; for (int k = 0; k < 5; k++) r = p5f_rn(r); v->r = r; return r; }
static inline float p5f_len(NfxVu *v, const float a[3], float sq[4])   /* sq = a*a, the ACC.w sum; Q = sqrt; -> 0 + Q */
{
    for (int l = 0; l < 3; l++) sq[l] = a[l] * a[l];
    float w = 1.0f * sq[0];
    w = w + 1.0f * sq[1];
    sq[3] = w + 1.0f * sq[2];
    nv_sqrt(v, nv_fb(sq[3]));
    return 0.0f + nv_uf(v->q);
}
/* 0x034 .. 0x0b0: a particle's set-up (the fast form of the code above, the same results) */
static void p5f_part(NfxVu *v, uint8_t *d)
{
    u32 *vi = v->vi;
    const u32 *m9 = nv_m(d, 9), *m10 = nv_m(d, 10);
    u32 rx = p5f_rn5(v), ry = p5f_rn5(v), rz = p5f_rn5(v);
    float d22[3];
    d22[0] = nv_uf(rx) - nv_c(m9[0]);
    d22[1] = nv_uf(ry) - nv_c(m9[1]);
    d22[2] = nv_uf(rz) - nv_c(m9[2]);
    vi[8] = 2;
    vi[7] = nv_ilw(d, 1, 1) & vi[8];
    if (vi[7] == vi[8]) d22[1] = nv_uf(nv_fb(d22[1]) & 0x7FFFFFFFu);
    float s25[4];
    float l0 = p5f_len(v, d22, s25);
    nv_div(v, 0x3F800000u, nv_fb(l0));
    float q = nv_uf(v->q), f23[4], f22[3], f26[4];
    for (int l = 0; l < 3; l++) f23[l] = d22[l] * q;
    u32 r27 = p5f_rn5(v);
    float z27 = nv_uf(r27) - 1.0f;
    const float c1y = nv_c(v->vf[1][1]), c1z = nv_c(v->vf[1][2]), c1w = nv_c(v->vf[1][3]);
    f26[2] = c1z * z27;
    f26[1] = c1y + f26[2];
    f23[3] = c1w + f26[1];
    for (int l = 0; l < 3; l++) f22[l] = f23[l] * f26[1];
    u32 r25 = p5f_rn5(v);
    float w25 = nv_uf(r25) - 1.0f;
    float y25 = nv_c(m10[1]) * w25;
    float x25 = nv_c(m10[0]) + y25;
    for (int l = 0; l < 3; l++) { f23[l] = f23[l] * x25; f23[l] = f23[l] * nv_c(m10[2]); }
    vi[12] = nv_ilw(d, 0, 1);
    memcpy(v->vf[5], nv_m(d, 5), 16);
    u32 b01x = vu0_max(nv_m(d, 2)[0], 0u);
    float f01x = nv_c(b01x);
    u32 r30 = p5f_rn5(v);
    float z30 = nv_uf(r30) - 1.0f;
    const u32 m3w = nv_m(d, 3)[3], m10w = m10[3];
    float w30 = nv_c(m10w) * z30;
    float w31 = nv_c(m3w) + w30;
    float s25b[4];
    float l1 = p5f_len(v, f23, s25b);
    nv_div(v, nv_fb(w31), nv_fb(l1));
    float w04 = c1w + nv_uf(v->q);
    w04 = w04 * nv_c(v->vf[3][3]);
    for (int l = 0; l < 3; l++) f26[l] = f23[l] * f01x;
    float f27[4];
    for (int l = 0; l < 4; l++) f27[l] = nv_c(v->vf[27][l]);
    f27[2] = z27;
    vi[8] = 1;
    vi[7] = nv_ilw(d, 1, 1) & vi[8];
    int norm = vi[7] == vi[8];
    if (norm) {                                    /* 0x087 */
        f27[0] = p5f_len(v, f26, f27);
        nv_div(v, nv_fb(f23[3]), nv_fb(f27[0]));
        f27[0] = 0.0f + nv_uf(v->q);
        f27[0] = nv_uf(vu0_mini(nv_fb(f27[0]), 0x3F800000u));
        for (int l = 0; l < 3; l++) f26[l] = f26[l] * f27[0];
    }
    float f28[3], f25[4], acc[4];
    for (int l = 0; l < 3; l++) f26[l] = f26[l] + f22[l];
    f27[0] = f01x * f01x;
    for (int l = 0; l < 3; l++) {
        f28[l] = nv_c(v->vf[3][l]) * f27[0];
        f25[l] = f26[l] + f28[l];
        f25[l] = f25[l] + nv_c(v->vf[2][l]);
    }
    vi[4] = 1;
    for (int l = 0; l < 4; l++) {
        float a = nv_c(v->vf[9][l]) * f25[0];
        a = a + nv_c(v->vf[10][l]) * f25[1];
        a = a + nv_c(v->vf[11][l]) * f25[2];
        acc[l] = a;
    }
    float t25[4];
    for (int l = 0; l < 4; l++) t25[l] = acc[l] + nv_c(v->vf[12][l]);
    nv_div(v, 0x3F800000u, nv_fb(t25[3]));
    q = nv_uf(v->q);
    for (int l = 0; l < 3; l++) t25[l] = t25[l] * q;
    vi[11] = 0xe0;
    u32 m0 = 0, m1 = 0;
    float n24[3];
    for (int l = 0; l < 3; l++) {
        m0 |= p5f_sg(0.0f, t25[l], l);
        m1 |= p5f_sg(t25[l], nv_c(v->vf[6][l]), l);
        n24[l] = 0.0f + t25[l];
    }
    vi[8] = vi[11] & m0 & m1;
    if (vi[11] == vi[8]) vi[4] = 0;
    /* the registers it leaves */
    p5f_setf(v, 22, NXYZ, f22);
    p5f_setf(v, 23, NXYZW, f23);
    p5f_setf(v, 24, NXYZ, n24);
    p5f_setf(v, 25, NXYZW, t25);
    p5f_setf(v, 26, NXYZ, f26);
    p5f_setf(v, 27, norm ? NXYZW : (NX | NZ), f27);
    p5f_setf(v, 28, NXYZ, f28);
    v->vf[30][2] = nv_fb(z30); v->vf[30][3] = nv_fb(w30);
    v->vf[31][3] = nv_fb(w31);
    v->vf[4][3] = nv_fb(w04);
    v->vf[1][0] = b01x;
    for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(acc[l]);
    p5f_macf(v, n24, NXYZ);
}

/* 0x0f8 .. 0x10a: the line's across vector and start points (the fast form) */
static void p5f_line(NfxVu *v, uint8_t *d)
{
    float f24[3], f26[3], d28[2], f27[2], s28[2], n28[3], n29[3];
    for (int l = 0; l < 3; l++) { f24[l] = nv_c(v->vf[24][l]); f26[l] = nv_c(v->vf[26][l]); }
    d28[0] = f24[0] - f26[0];
    d28[1] = f24[1] - f26[1];
    f27[0] = 0.0f + d28[1];
    f27[1] = 0.0f + d28[0];
    v->ireg = 0xBF800000u;
    f27[0] = f27[0] * -1.0f;
    s28[0] = f27[0] * f27[0];
    s28[1] = f27[1] * f27[1];
    float aw = 1.0f * s28[0];
    float w28 = aw + 1.0f * s28[1];
    nv_rsqrt(v, 0x3F800000u, nv_fb(w28));
    float q = nv_uf(v->q);
    f27[0] = f27[0] * q;
    f27[1] = f27[1] * q;
    const u32 *m7 = nv_m(d, 7);
    float c7x = nv_c(m7[0]), c7y = nv_c(m7[1]);
    f27[0] = f27[0] * c7x;
    f27[1] = f27[1] * c7x;
    f27[0] = f27[0] * c7y;
    for (int l = 0; l < 4; l++) {
        u32 x = vu0_mini(v->vf[5][l], v->vf[6][3]);
        v->vf[25][l] = nv_ftoi1(vu0_max(x, 0u), 0);
    }
    for (int l = 0; l < 3; l++) { n28[l] = 0.0f + f26[l]; n29[l] = 0.0f + f24[l]; }
    p5f_setf(v, 28, NXYZ, n28);
    v->vf[28][3] = nv_fb(w28);
    p5f_setf(v, 29, NXYZ, n29);
    p5f_setf(v, 27, NXY, f27);
    v->vf[31][0] = m7[0]; v->vf[31][1] = m7[1]; v->vf[31][3] = 0x3F800000u;
    v->acc[3] = nv_fb(aw);
    p5f_macf(v, n29, NXYZ);
    v->vi[7] = nv_ilw(d, 0, 2);
}

static int p5f2_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    if (pc != 0) return -1;
    vi[1] = nv_ilw(d, 0, 0);
    nv_lq(v, 1, NW, d, 2);
    nv_lq(v, 25, NX, d, 2);
    nv_lq(v, 25, NW, d, 4);
    nv_fmac(v, NV_MUL, 25, 25, 25, 3, NX);
    nv_sq(v, 25, NX, d, 2);
    nv_lq(v, 25, NY, d, 0);
    nv_itof(v, 25, 25, 0, NY);
    nv_div(v, v->vf[0][3], v->vf[25][1]);
    nv_fmac(v, NV_ADD, 3, 1, NV_Q, -1, NW);
    nv_lq(v, 5, NXYZW, d, 5);
    nv_lq(v, 7, NXYZW, d, 6);
    nv_itof(v, 7, 7, 0, NXYZW);
    nv_itof(v, 5, 5, 0, NXYZW);
    nv_fmac(v, NV_SUB, 7, 7, 5, -1, NXYZW);
    nv_fmac(v, NV_MUL, 7, 7, 3, 3, NXYZW);
    nv_sq(v, 5, NXYZW, d, 5);
    nv_lq(v, 25, NZ, d, 0);
    nv_itof(v, 25, 25, 0, NZ); v->ireg = 0x41200000u;
    nv_minmax(v, 0, 25, 25, NV_I, -1, NZ);
    nv_ftoi(v, 25, 25, 0, NZ);
    nv_sq(v, 25, NZ, d, 0);
    nv_lq(v, 25, NXYZW, d, 11);
    nv_fmac(v, NV_SUB, 25, 25, 25, 3, NY);
    nv_fmac(v, NV_ADD, 3, 25, 25, -1, NXYZ);
    for (int k = 0; k < 4; k++) nv_lq(v, 9 + k, NXYZW, d, 13u + (u32)k);
    nv_lq(v, 1, NXYZ, d, 2);
    nv_lq(v, 2, NXYZ, d, 3);
    nv_lq(v, 6, NXYZW, d, 8);
    vi[7] = 0x4000;
    vi[7] = (vi[7] + vi[7]) & 0xFFFFu;
    vi[8] = 0x5a;
    vi[7] |= vi[8];
    nv_isw(d, 17, 0, vi[7]);
    nv_lq(v, 25, NXYZW, d, 17);
    nv_sq(v, 25, NXYZW, d, 200);
    nv_sq(v, 25, NXYZW, d, 612);
    vi[2] = 0xc9;
    vi[3] = 0x5a;
    vi[14] = 0;
    nv_lq(v, 25, NX, d, 1);
    nv_rinit(v, v->vf[25][0]);
L031:                                              /* a particle */
    if ((int16_t)vi[1] <= 0) goto L145;
    p5f_cnt[0]++;
    vi[1] = (vi[1] - 1) & 0xFFFFu;
    if (!e4_ref) { p5f_part(v, d); goto L0b1; }
    nv_lq(v, 25, NXYZ, d, 9);
    for (int k = 0; k < 5; k++) nv_rnext(v, 22, NX);
    for (int k = 0; k < 5; k++) nv_rnext(v, 22, NY);
    for (int k = 0; k < 5; k++) nv_rnext(v, 22, NZ);
    nv_fmac(v, NV_SUB, 22, 22, 25, -1, NXYZ);
    vi[7] = nv_ilw(d, 1, 1);
    vi[8] = 2;
    vi[7] &= vi[8];
    if (vi[7] == vi[8]) nv_abs(v, 22, 22, NY);
    nv_fmac(v, NV_MUL, 25, 22, 22, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 0, 25, 0, NW);
    nv_fmac(v, NV_MADD, NV_ACC, 0, 25, 1, NW);
    nv_fmac(v, NV_MADD, 25, 0, 25, 2, NW);
    nv_sqrt(v, v->vf[25][3]);
    nv_fmac(v, NV_ADD, 25, 0, NV_Q, -1, NX);
    nv_div(v, v->vf[0][3], v->vf[25][0]);
    nv_fmac(v, NV_MUL, 23, 22, NV_Q, -1, NXYZ);
    for (int k = 0; k < 5; k++) nv_rnext(v, 27, NZ);
    nv_fmac(v, NV_SUB, 27, 27, 0, 3, NZ);
    nv_fmac(v, NV_MUL, 26, 1, 27, -1, NZ);
    nv_fmac(v, NV_ADD, 26, 1, 26, 2, NY);
    nv_fmac(v, NV_ADD, 23, 1, 26, 1, NW);
    nv_fmac(v, NV_MUL, 22, 23, 26, 1, NXYZ);
    nv_lq(v, 25, NXYZ, d, 10);
    for (int k = 0; k < 5; k++) nv_rnext(v, 25, NW);
    nv_fmac(v, NV_SUB, 25, 25, 0, 3, NW);
    nv_fmac(v, NV_MUL, 25, 25, 25, 3, NY);
    nv_fmac(v, NV_ADD, 25, 25, 25, 1, NX);
    nv_fmac(v, NV_MUL, 23, 23, 25, 0, NXYZ);
    nv_fmac(v, NV_MUL, 23, 23, 25, 2, NXYZ);
    vi[12] = nv_ilw(d, 0, 1);
    nv_lq(v, 5, NXYZW, d, 5);
    nv_lq(v, 1, NX, d, 2);
    nv_minmax(v, 1, 1, 1, 0, -1, NX);
    nv_lq(v, 31, NW, d, 3);
    nv_lq(v, 30, NW, d, 10);
    for (int k = 0; k < 5; k++) nv_rnext(v, 30, NZ);
    nv_fmac(v, NV_SUB, 30, 30, 0, 3, NZ);
    nv_fmac(v, NV_MUL, 30, 30, 30, 2, NW);
    nv_fmac(v, NV_ADD, 31, 31, 30, -1, NW);
    nv_fmac(v, NV_MUL, 25, 23, 23, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 0, 25, 0, NW);
    nv_fmac(v, NV_MADD, NV_ACC, 0, 25, 1, NW);
    nv_fmac(v, NV_MADD, 25, 0, 25, 2, NW);
    nv_sqrt(v, v->vf[25][3]);
    nv_fmac(v, NV_ADD, 25, 0, NV_Q, -1, NX);
    nv_div(v, v->vf[31][3], v->vf[25][0]);
    nv_fmac(v, NV_ADD, 4, 1, NV_Q, -1, NW);
    nv_fmac(v, NV_MUL, 4, 4, 3, -1, NW);
    nv_fmac(v, NV_MUL, 26, 23, 1, 0, NXYZ);
    vi[7] = nv_ilw(d, 1, 1);
    vi[8] = 1;
    vi[7] &= vi[8];
    if (vi[7] == vi[8]) p5f_norm(v);
    p5f_pos(v);
    vi[4] = 1;                                     /* (0x096: with the transform) */
    vi[11] = 0xe0;
    {
        u32 m = p5f_inside(v, 25);
        nv_fmac(v, NV_ADD, 24, 0, 25, -1, NXYZ);
        vi[8] = m;
    }
    if (vi[11] == vi[8]) vi[4] = 0;
L0b1:                                              /* a step */
    if ((int16_t)vi[12] <= 0) goto L031;
    vi[12] = (vi[12] - 1) & 0xFFFFu;
    p5f_cnt[1]++;
    if (!e4_ref) {
        if (!p5f_step(v, d)) goto L0b1;
        goto L0f8;
    }
    nv_minmax(v, 0, 25, 5, 6, 3, NXYZW);
    nv_minmax(v, 1, 25, 25, 0, 0, NXYZW);
    nv_ftoi(v, 25, 25, 0, NXYZW);
    vi[7] = nv_ilw(d, 0, 2);
    vi[8] = vi[2];
    do {
        vi[7] = (vi[7] - 1) & 0xFFFFu;
        nv_sq(v, 25, NXYZW, d, vi[8]);
        vi[8] = (vi[8] + 4) & 0xFFFFu;
    } while ((int16_t)vi[7] > 0);
    nv_fmac(v, NV_SUB, 1, 1, 4, 3, NX);
    nv_fmac(v, NV_ADD, 5, 5, 7, -1, NXYZW);
    nv_minmax(v, 1, 1, 1, 0, -1, NX);
    nv_fmac(v, NV_MUL, 26, 23, 1, 0, NXYZ);
    vi[7] = nv_ilw(d, 1, 1);
    vi[8] = 1;
    vi[7] &= vi[8];
    if (vi[7] == vi[8]) p5f_norm(v);
    p5f_pos(v);
    vi[11] = 0xe0;
    vi[8] = p5f_inside(v, 25);
    if (vi[11] != vi[8]) { vi[4] = 1; goto L0b1; }
    nv_fmac(v, NV_ADD, 26, 0, 24, -1, NXYZ); vi[7] = vi[4];
    nv_fmac(v, NV_ADD, 24, 0, 25, -1, NXYZ); vi[4] = 0;
    if (vi[7] != 0) goto L0b1;
L0f8:                                              /* the line from vf26 to vf24, 0.z segments */
    if (!e4_ref) { p5f_line(v, d); goto L10c; }
    nv_fmac(v, NV_SUB, 28, 24, 26, -1, NXY);
    nv_fmac(v, NV_ADD, 27, 0, 28, 1, NX);
    nv_fmac(v, NV_ADD, 27, 0, 28, 0, NY); v->ireg = 0xBF800000u;
    nv_fmac(v, NV_MUL, 27, 27, NV_I, -1, NX);
    nv_fmac(v, NV_MUL, 28, 27, 27, -1, NXY);
    nv_fmac(v, NV_MUL, NV_ACC, 0, 28, 0, NW);
    nv_fmac(v, NV_MADD, 28, 0, 28, 1, NW);
    nv_rsqrt(v, v->vf[0][3], v->vf[28][3]);
    nv_fmac(v, NV_MUL, 27, 27, NV_Q, -1, NXY);
    nv_lq(v, 31, NXY, d, 7);
    nv_fmac(v, NV_MUL, 27, 27, 31, 0, NXY);
    nv_fmac(v, NV_MUL, 27, 27, 31, 1, NX);
    v->vf[31][3] = 0x3F800000u;
    nv_minmax(v, 0, 25, 5, 6, 3, NXYZW);
    nv_minmax(v, 1, 25, 25, 0, 0, NXYZW);
    nv_ftoi(v, 25, 25, 0, NXYZW);
    nv_fmac(v, NV_ADD, 28, 0, 26, -1, NXYZ);
    nv_fmac(v, NV_ADD, 29, 0, 24, -1, NXYZ);
    vi[7] = nv_ilw(d, 0, 2);
L10c:
    p5f_cnt[2]++;
    p5f_cnt[3] += vi[7];
    if (!e4_ref) p5f_segs(v, d);
    else do {                                      /* 0x10c: a segment */
        vi[7] = (vi[7] - 1) & 0xFFFFu;
        nv_lq(v, 30, NW, d, 1);
        v->vf[31][3] = 0x3F800000u;
        nv_ftoi(v, 30, 28, 4, NXYZ);
        nv_ftoi(v, 31, 29, 4, NXYZ);
        {
            u32 s25[4];                            /* (0x112: the SQ reads vf25 as the ADD.xy issues) */
            memcpy(s25, v->vf[25], 16);
            nv_fmac(v, NV_ADD, 28, 28, 27, -1, NXY);
            nv_fmac(v, NV_ADD, 29, 29, 27, -1, NXY);
            memcpy(nv_m(d, vi[2] + 2), s25, 16);
        }
        nv_sq(v, 30, NXYZW, d, vi[2] + 1);
        nv_sq(v, 31, NXYZW, d, vi[2] + 3);
        u32 m115, m116, m118, m119;
        nv_fmac(v, NV_SUB, 0, 28, 6, -1, NXYZ); m115 = nv_mac(v); vi[11] = 0xe0;
        nv_fmac(v, NV_SUB, 0, 0, 28, -1, NXYZ); m116 = nv_mac(v); vi[3] = (vi[3] - 1) & 0xFFFFu;
        vi[2] = (vi[2] + 4) & 0xFFFFu;
        nv_fmac(v, NV_SUB, 0, 29, 6, -1, NXYZ); m118 = nv_mac(v);
        nv_fmac(v, NV_SUB, 0, 0, 29, -1, NXYZ); m119 = nv_mac(v); vi[10] = vi[11] & m115;
        vi[10] = vi[10] & m116;
        int out = vi[10] != vi[11];
        vi[9] = vi[11] & m118;
        if (out) break;
        vi[9] = vi[9] & m119;
        if (vi[10] != vi[11]) break;
    } while ((int16_t)vi[7] > 0);
    if ((int16_t)vi[3] > 0) goto L0b1;             /* 0x123 */
    vi[8] = 0x4000;                                /* 0x125: a full packet: its tag, kicked, the other buffer */
    vi[8] = (vi[8] + vi[8]) & 0xFFFFu;
    vi[9] = 0x7fff;
    vi[9] |= vi[8];
    vi[9] = (vi[9] - vi[3]) & 0xFFFFu;
    vi[9] = (vi[9] + 0x5b) & 0xFFFFu;
    vi[8] |= vi[9];
    vi[3] = 0x5a;
    vi[7] = 1;
    vi[7] = vi[14] & vi[7];
    if (vi[7] != 0) {
        vi[2] = 0x264;
        nv_isw(d, vi[2], 0, vi[8]);
        kick(vi[2] & 0x3FFu);
        vi[2] = 0xc9;
    } else {
        vi[2] = 0xc8;
        nv_isw(d, vi[2], 0, vi[8]);
        kick(vi[2] & 0x3FFu);
        vi[2] = 0x265;
    }
    vi[14] = (vi[14] + 1) & 0xFFFFu;
    goto L0b1;
L145:                                              /* the last packet */
    vi[7] = 0x5a;
    vi[7] = (vi[7] - vi[3]) & 0xFFFFu;
    {
        int eq = vi[7] == 0;
        vi[8] = 0x4000;
        if (eq) return 0x15f;
    }
    vi[8] = (vi[8] + vi[8]) & 0xFFFFu;
    vi[8] |= vi[7];
    vi[7] = 1;
    vi[7] = vi[14] & vi[7];
    if (vi[7] == 0) vi[2] = 0xc8;
    else vi[2] = 0x264;
    nv_isw(d, vi[2], 0, vi[8]);
    kick(vi[2] & 0x3FFu);
    return 0x15f;
}

/* ================================================================== unit 7429be93ae017716 (47b3544c, cec516fd,
 * e936d597 ...) - a batch of untextured-ST triangle-strip vertices (ST, RGBA, XYZ a vertex; TOP+0 count) transformed
 * four a turn (matrix 9-12, ST by 1/w from ERCPR / DIV, colour times 2 clamped, Z / ADC from 3), the box test against
 * 8 marking a vertex outside and the next two ADC (w := 1.w); the batch's A+D header (13-16) before it, its tag at
 * TOP+5, kicked from TOP+2. The microcode is software-pipelined: this is its order, instruction by instruction (an
 * upper op before the lower op of its pair; no pair reads what the other writes, except DIV / MULQ, done in that order). */
/* the loop's fast form (0x01b .. 0x05a; the same results): the registers in locals for the whole loop, the constants
   clamped once, the arithmetic on floats; written back at the end */
static void p742_loop(NfxVu *restrict v, uint8_t *restrict d)
{
    u32 *vi = v->vi;
    float M[4][4], scl[4], off[2], box[3];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(v->vf[28 + j][l]);
    for (int l = 0; l < 4; l++) scl[l] = nv_c(v->vf[27][l]);
    off[0] = nv_c(v->vf[26][0]); off[1] = nv_c(v->vf[26][1]);
    for (int l = 0; l < 3; l++) box[l] = nv_c(v->vf[1][l]);
    const u32 adcw = nv_ftoi1(v->vf[26][3], 15);   /* FTOI15.w vf26 (vf26 is not written in the loop) */
    u32 R[32][4];                                  /* the registers the loop touches (2..21), raw */
    memcpy(R, v->vf, sizeof R);
    float acc[4];
    u32 q = v->q, p = v->p, mac5a[4] = {0, 0, 0, 0};
#define F(r, l) nv_c(R[r][l])
    for (;;) {
        u32 *g = nv_m(d, vi[4]);                   /* (the group: vi04 + k, k < 24: within the 16 KB) */
        const u32 base = vi[4];
#define GM(k) nv_m(d, base + (k))
        float t2[4], t3[4], x;
        /* 0x01b-0x022: vertex 2 and 3 transformed; P = 1 / T0.w; Q = 1 / T1.w; the colours loaded */
        x = F(14, 3);
        u32 pn = nv_fb(x != 0.0f ? 1.0f / x : 0.0f);
        vi[11] = 0xe0;
        for (int l = 0; l < 4; l++) {
            float a = M[0][l] * F(16, 0); a = a + M[1][l] * F(16, 1); a = a + M[2][l] * F(16, 2);
            t2[l] = a + M[3][l];
        }
        {
            float t = F(15, 3);
            q = (nv_fb(t) & 0x7FFFFFFFu) == 0 ? ((nv_fb(t) & 0x80000000u) ^ 0) | 0x7F7FFFFFu : nv_fb(1.0f / t);
        }
        for (int l = 0; l < 4; l++) {
            float a = M[0][l] * F(17, 0); a = a + M[1][l] * F(17, 1); a = a + M[2][l] * F(17, 2);
            t3[l] = a + M[3][l];
        }
        memcpy(R[3], GM(1), 16); memcpy(R[6], GM(4), 16); memcpy(R[9], GM(7), 16); memcpy(R[12], GM(10), 16);
        for (int l = 0; l < 4; l++) R[10][l] = nv_fb(t2[l]);
        for (int l = 0; l < 4; l++) R[13][l] = nv_fb(t3[l]);
        float c3[4], c6[4], c9[4], c12[4];
        for (int l = 0; l < 4; l++) { c3[l] = F(3, l) * scl[l]; c6[l] = F(6, l) * scl[l]; }
        float q1 = nv_uf(q);
        for (int l = 0; l < 3; l++) R[7][l] = nv_fb(F(15, l) * q1);
        for (int l = 0; l < 3; l++) R[5][l] = nv_fb(F(19, l) * q1);
        {
            float t = t2[3];
            q = (nv_fb(t) & 0x7FFFFFFFu) == 0 ? (nv_fb(t) & 0x80000000u) | 0x7F7FFFFFu : nv_fb(1.0f / t);
        }
        for (int l = 0; l < 4; l++) c9[l] = F(9, l) * scl[l];
        R[14][3] = pn;
        p = pn;
        for (int l = 0; l < 4; l++) c12[l] = F(12, l) * scl[l];
        vi[1] = (vi[1] - 4) & 0xFFFFu;
        u32 b3[4], b6[4], b9[4], b12[4];
        for (int l = 0; l < 4; l++) { b3[l] = vu0_max(nv_fb(c3[l]), 0u); b6[l] = vu0_max(nv_fb(c6[l]), 0u); }
        float nx1[3];
        memcpy(nx1, GM(17), 12);                   /* (raw: next vertex 1's XYZ) */
        u32 r15n[3], r16n[3], r17n[3];
        memcpy(r15n, GM(17), 12);
        float pp = nv_uf(pn);
        for (int l = 0; l < 3; l++) R[4][l] = nv_fb(F(14, l) * pp);
        memcpy(r16n, GM(20), 12);
        for (int l = 0; l < 3; l++) R[2][l] = nv_fb(F(18, l) * pp);
        memcpy(r17n, GM(23), 12);
        float q2 = nv_uf(q);
        for (int l = 0; l < 3; l++) R[10][l] = nv_fb(t2[l] * q2);
        for (int l = 0; l < 3; l++) R[8][l] = nv_fb(F(20, l) * q2);
        {
            float t = t3[3];
            q = (nv_fb(t) & 0x7FFFFFFFu) == 0 ? (nv_fb(t) & 0x80000000u) | 0x7F7FFFFFu : nv_fb(1.0f / t);
        }
        for (int l = 0; l < 4; l++) { b9[l] = vu0_max(nv_fb(c9[l]), 0u); b12[l] = vu0_max(nv_fb(c12[l]), 0u); }
        u32 r14n[3];
        memcpy(r14n, GM(14), 12);
        v->ireg = 0x437F0000u;
        for (int l = 0; l < 4; l++) {
            R[3][l] = vu0_mini(b3[l], 0x437F0000u); R[6][l] = vu0_mini(b6[l], 0x437F0000u);
            R[9][l] = vu0_mini(b9[l], 0x437F0000u); R[12][l] = vu0_mini(b12[l], 0x437F0000u);
        }
        R[4][3] = GM(2)[3]; R[7][3] = GM(5)[3]; R[10][3] = GM(8)[3]; R[13][3] = GM(11)[3];
        float q3 = nv_uf(q);
        for (int l = 0; l < 3; l++) R[13][l] = nv_fb(t3[l] * q3);
        memcpy(GM(0), R[2], 12);
        for (int l = 0; l < 3; l++) R[11][l] = nv_fb(F(21, l) * q3);
        u32 s18[3], s19[3], s20[3], s21[3];
        memcpy(s18, GM(12), 12); memcpy(s19, GM(15), 12); memcpy(s20, GM(18), 12); memcpy(s21, GM(21), 12);
        memcpy(GM(3), R[5], 12);
        /* 0x037-0x042: the box tests (the MACs' sign bits) */
        u32 m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int l = 0; l < 3; l++) {
            m[0] |= (nv_fb(F(4, l) - box[l]) >> 31) << (7 - l);
            m[1] |= (nv_fb(0.0f - F(4, l)) >> 31) << (7 - l);
            m[2] |= (nv_fb(F(7, l) - box[l]) >> 31) << (7 - l);
            m[3] |= (nv_fb(0.0f - F(7, l)) >> 31) << (7 - l);
            m[4] |= (nv_fb(F(10, l) - box[l]) >> 31) << (7 - l);
            m[5] |= (nv_fb(0.0f - F(10, l)) >> 31) << (7 - l);
            m[6] |= (nv_fb(F(13, l) - box[l]) >> 31) << (7 - l);
            m[7] |= (nv_fb(0.0f - F(13, l)) >> 31) << (7 - l);
        }
        vi[7] = vi[11] & m[0] & m[1];
        vi[8] = vi[11] & m[2] & m[3];
        vi[9] = vi[11] & m[4] & m[5];
        vi[10] = vi[11] & m[6] & m[7];
        for (int l = 0; l < 3; l++) {
            R[4][l] = nv_ftoi1(R[4][l], 4); R[7][l] = nv_ftoi1(R[7][l], 4);
            R[10][l] = nv_ftoi1(R[10][l], 4); R[13][l] = nv_ftoi1(R[13][l], 4);
        }
        for (int l = 0; l < 4; l++) R[3][l] = nv_ftoi1(R[3][l], 0);
        /* the next group's vertex 0 transformed through 0x044 .. 0x050 */
        memcpy(R[14], r14n, 12);
        float n0x = F(14, 0), n0y = F(14, 1), n0z = F(14, 2);
        float a0[4];
        for (int l = 0; l < 4; l++) a0[l] = M[0][l] * n0x;
        memcpy(GM(6), R[8], 12);
        if (vi[7] != vi[11]) { R[4][3] = adcw; R[7][3] = nv_m(d, 1)[3]; R[10][3] = nv_m(d, 1)[3]; }
        for (int l = 0; l < 4; l++) R[6][l] = nv_ftoi1(R[6][l], 0);
        for (int l = 0; l < 4; l++) a0[l] = a0[l] + M[1][l] * n0y;
        memcpy(GM(9), R[11], 12);
        if (vi[8] != vi[11]) { R[7][3] = adcw; R[10][3] = nv_m(d, 1)[3]; R[13][3] = nv_m(d, 1)[3]; }
        for (int l = 0; l < 4; l++) R[9][l] = nv_ftoi1(R[9][l], 0);
        for (int l = 0; l < 4; l++) a0[l] = a0[l] + M[2][l] * n0z;
        memcpy(GM(2), R[4], 16);
        if (vi[9] != vi[11]) { R[10][3] = adcw; R[13][3] = nv_m(d, 1)[3]; GM(14)[3] = vi[14]; }
        for (int l = 0; l < 4; l++) R[12][l] = nv_ftoi1(R[12][l], 0);
        for (int l = 0; l < 4; l++) R[14][l] = nv_fb(a0[l] + M[3][l]);
        memcpy(GM(5), R[7], 16);
        if (vi[10] != vi[11]) { R[13][3] = adcw; GM(14)[3] = vi[14]; GM(17)[3] = vi[14]; }
        /* 0x053-0x05a: the next vertex 1 transformed, the stores, the next STs */
        memcpy(R[15], r15n, 12);
        float n1x = F(15, 0), n1y = F(15, 1), n1z = F(15, 2);
        for (int l = 0; l < 4; l++) {
            float a = M[0][l] * n1x; a = a + M[1][l] * n1y; a = a + M[2][l] * n1z;
            acc[l] = a;
            R[15][l] = nv_fb(a + M[3][l]);
        }
        memcpy(GM(8), R[10], 16);
        memcpy(GM(1), R[3], 16);
        memcpy(GM(11), R[13], 16);
        memcpy(GM(4), R[6], 16);
        memcpy(R[16], r16n, 12);
        memcpy(R[17], r17n, 12);
        memcpy(R[18], s18, 12); memcpy(R[19], s19, 12); memcpy(R[20], s20, 12); memcpy(R[21], s21, 12);
        R[18][0] = nv_fb(F(18, 0) + off[0]); R[18][1] = nv_fb(F(18, 1) + off[1]);
        memcpy(GM(7), R[9], 16);
        R[19][0] = nv_fb(F(19, 0) + off[0]); R[19][1] = nv_fb(F(19, 1) + off[1]);
        memcpy(GM(10), R[12], 16);
        R[20][0] = nv_fb(F(20, 0) + off[0]); R[20][1] = nv_fb(F(20, 1) + off[1]);
        int more = (int16_t)vi[1] > 0;
        R[21][0] = nv_fb(F(21, 0) + off[0]); R[21][1] = nv_fb(F(21, 1) + off[1]);
        mac5a[0] = R[21][0]; mac5a[1] = R[21][1];
        vi[4] = (vi[4] + 12) & 0xFFFFu;
        (void)g; (void)nx1;
#undef GM
        if (!more) break;
    }
#undef F
    memcpy(&v->vf[2], &R[2], sizeof(u32) * 4 * 20);
    for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(acc[l]);
    v->q = q; v->qset = 1;
    v->p = p; v->pset = 1;
    v->mlast[0] = mac5a[0]; v->mlast[1] = mac5a[1];
    v->mmask = NXY;
    v->mset = 1;
}

/* --b16v bit 1 (lane B16V, 2026-11-28): p742_loop in a float-local form (the same results, bit for bit: the operations
   in the same order, round-toward-zero + flush-to-zero; an operand clamped only where it came from memory, as
   p742_loop's F() is the identity on computed values). p742_loop keeps the registers as raw words (each read an
   integer -> VFP move and a clamp), which made it slower than the translation on the Cortex-A9 (STAGEFX s5); here the
   computed values stay floats for the whole call and the register file is written once at the end. */
int ff12_b16v;                                     /* --b16v (pack_main.c) */
static inline float p7_rcpq(float t)               /* DIV Q, vf00w / t (0 -> +-FLT_MAX) */
{
    u32 b = nv_fb(t);
    return (b & 0x7FFFFFFFu) == 0 ? nv_uf((b & 0x80000000u) | 0x7F7FFFFFu) : 1.0f / t;
}
static inline u32 p7_ftoi(float x, float sc)       /* FTOI0 / FTOI4 of a computed (finite) value */
{
    float f = x * sc;
    const u32 b = nv_fb(f);
    if ((b & 0x7FFFFFFFu) >= 0x4F000000u) return (b >> 31) ? 0x80000000u : 0x7FFFFFFFu;
    return (u32)(int32_t)f;
}
static inline float p7_col(float c)                /* MAX 0 then MINI 255.0 on the raw bits */
{
    float b = (nv_fb(c) >> 31) ? 0.0f : c;
    return b < 255.0f ? b : 255.0f;
}
static void p742_loop2(NfxVu *restrict v, uint8_t *restrict d)
{
    u32 *vi = v->vi;
    float M[4][4], scl[4], off[2], box[3];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(v->vf[28 + j][l]);
    for (int l = 0; l < 4; l++) scl[l] = nv_c(v->vf[27][l]);
    off[0] = nv_c(v->vf[26][0]); off[1] = nv_c(v->vf[26][1]);
    for (int l = 0; l < 3; l++) box[l] = nv_c(v->vf[1][l]);
    const u32 adcw = nv_ftoi1(v->vf[26][3], 15);
    const u32 d1w = nv_m(d, 1)[3];
    /* the loop-carried registers: P0 / P1 = vf14 / vf15 (transformed), r16 / r17 raw xyz, st[k] = vf18+k (xy offset
       floats, z raw) */
    float P0[4], P1[4], acc[4] = {0, 0, 0, 0};
    for (int l = 0; l < 4; l++) { P0[l] = nv_c(v->vf[14][l]); P1[l] = nv_c(v->vf[15][l]); }
    u32 r16[3], r17[3], stz[4];
    float stx[4], sty[4];
    memcpy(r16, v->vf[16], 12); memcpy(r17, v->vf[17], 12);
    for (int k = 0; k < 4; k++) { stx[k] = nv_c(v->vf[18 + k][0]); sty[k] = nv_c(v->vf[18 + k][1]); stz[k] = v->vf[18 + k][2]; }
    /* the last turn's values (the register file at the end) */
    float o2[3], o5[3], o8[3], o11[3], pnf = 0.0f;
    u32 o3[4], o6[4], o9[4], o12[4], o4[4], o7[4], o10[4], o13[4];
    u32 q = v->q, mac0 = 0, mac1 = 0;
    int turns = 0;
    for (;;) {
        const u32 base = vi[4];
#define GM(k) nv_m(d, base + (k))
        float x = P0[3];
        float pn = x != 0.0f ? 1.0f / x : 0.0f;
        float t2[4], t3[4], a;
        float f16[3] = {nv_c(r16[0]), nv_c(r16[1]), nv_c(r16[2])}, f17[3] = {nv_c(r17[0]), nv_c(r17[1]), nv_c(r17[2])};
        for (int l = 0; l < 4; l++) { a = M[0][l] * f16[0]; a = a + M[1][l] * f16[1]; a = a + M[2][l] * f16[2]; t2[l] = a + M[3][l]; }
        float q1 = p7_rcpq(P1[3]);
        for (int l = 0; l < 4; l++) { a = M[0][l] * f17[0]; a = a + M[1][l] * f17[1]; a = a + M[2][l] * f17[2]; t3[l] = a + M[3][l]; }
        const u32 *g1 = GM(1), *g4 = GM(4), *g7 = GM(7), *g10 = GM(10);
        float c3[4], c6[4], c9[4], c12[4];
        for (int l = 0; l < 4; l++) { c3[l] = nv_c(g1[l]) * scl[l]; c6[l] = nv_c(g4[l]) * scl[l]; }
        float s7[3], s5[3], s4[3], s2[3], s10[3], s8[3], s13[3], s11[3];
        for (int l = 0; l < 3; l++) s7[l] = P1[l] * q1;
        s5[0] = stx[1] * q1; s5[1] = sty[1] * q1; s5[2] = nv_c(stz[1]) * q1;
        float q2 = p7_rcpq(t2[3]);
        for (int l = 0; l < 4; l++) c9[l] = nv_c(g7[l]) * scl[l];
        for (int l = 0; l < 4; l++) c12[l] = nv_c(g10[l]) * scl[l];
        vi[1] = (vi[1] - 4) & 0xFFFFu;
        u32 r15n[3], r16n[3], r17n[3], r14n[3];
        memcpy(r15n, GM(17), 12); memcpy(r16n, GM(20), 12); memcpy(r17n, GM(23), 12); memcpy(r14n, GM(14), 12);
        for (int l = 0; l < 3; l++) s4[l] = P0[l] * pn;
        s2[0] = stx[0] * pn; s2[1] = sty[0] * pn; s2[2] = nv_c(stz[0]) * pn;
        for (int l = 0; l < 3; l++) s10[l] = t2[l] * q2;
        s8[0] = stx[2] * q2; s8[1] = sty[2] * q2; s8[2] = nv_c(stz[2]) * q2;
        float q3 = p7_rcpq(t3[3]);
        u32 w4 = GM(2)[3], w7 = GM(5)[3], w10 = GM(8)[3], w13 = GM(11)[3];
        for (int l = 0; l < 3; l++) s13[l] = t3[l] * q3;
        s11[0] = stx[3] * q3; s11[1] = sty[3] * q3; s11[2] = nv_c(stz[3]) * q3;
        memcpy(GM(0), s2, 12);
        memcpy(GM(3), s5, 12);
        /* the box tests: inside = 0 < v < box in x, y and z (the MACs' sign bits) */
        u32 mk0 = 0, mk1 = 0, mk2 = 0, mk3 = 0;      /* (vi07 .. vi10: the lanes inside, bits 7 .. 5) */
        for (int l = 0; l < 3; l++) {
            mk0 |= ((nv_fb(s4[l] - box[l]) & nv_fb(0.0f - s4[l])) >> 31) << (7 - l);
            mk1 |= ((nv_fb(s7[l] - box[l]) & nv_fb(0.0f - s7[l])) >> 31) << (7 - l);
            mk2 |= ((nv_fb(s10[l] - box[l]) & nv_fb(0.0f - s10[l])) >> 31) << (7 - l);
            mk3 |= ((nv_fb(s13[l] - box[l]) & nv_fb(0.0f - s13[l])) >> 31) << (7 - l);
        }
        const int in0 = mk0 == 0xe0, in1 = mk1 == 0xe0, in2 = mk2 == 0xe0, in3 = mk3 == 0xe0;
        vi[7] = mk0; vi[8] = mk1; vi[9] = mk2; vi[10] = mk3; vi[11] = 0xe0;
        for (int l = 0; l < 3; l++) {
            o4[l] = p7_ftoi(s4[l], 16.0f); o7[l] = p7_ftoi(s7[l], 16.0f);
            o10[l] = p7_ftoi(s10[l], 16.0f); o13[l] = p7_ftoi(s13[l], 16.0f);
        }
        for (int l = 0; l < 4; l++) {
            o3[l] = (u32)(int32_t)p7_col(c3[l]); o6[l] = (u32)(int32_t)p7_col(c6[l]);
            o9[l] = (u32)(int32_t)p7_col(c9[l]); o12[l] = (u32)(int32_t)p7_col(c12[l]);
        }
        o4[3] = w4; o7[3] = w7; o10[3] = w10; o13[3] = w13;
        memcpy(GM(6), s8, 12);
        if (!in0) { o4[3] = adcw; o7[3] = d1w; o10[3] = d1w; }
        memcpy(GM(9), s11, 12);
        if (!in1) { o7[3] = adcw; o10[3] = d1w; o13[3] = d1w; }
        memcpy(GM(2), o4, 16);
        if (!in2) { o10[3] = adcw; o13[3] = d1w; GM(14)[3] = vi[14]; }
        memcpy(GM(5), o7, 16);
        if (!in3) { o13[3] = adcw; GM(14)[3] = vi[14]; GM(17)[3] = vi[14]; }
        /* the next group's vertices 0 and 1 transformed, its STs */
        float n0[3] = {nv_c(r14n[0]), nv_c(r14n[1]), nv_c(r14n[2])}, n1[3] = {nv_c(r15n[0]), nv_c(r15n[1]), nv_c(r15n[2])};
        for (int l = 0; l < 4; l++) { a = M[0][l] * n0[0]; a = a + M[1][l] * n0[1]; a = a + M[2][l] * n0[2]; P0[l] = a + M[3][l]; }
        for (int l = 0; l < 4; l++) { a = M[0][l] * n1[0]; a = a + M[1][l] * n1[1]; a = a + M[2][l] * n1[2]; acc[l] = a; P1[l] = a + M[3][l]; }
        memcpy(GM(8), o10, 16);
        memcpy(GM(1), o3, 16);
        memcpy(GM(11), o13, 16);
        memcpy(GM(4), o6, 16);
        memcpy(r16, r16n, 12); memcpy(r17, r17n, 12);
        for (int k = 0; k < 4; k++) {
            const u32 *s = GM(12 + 3 * k);
            stx[k] = nv_c(s[0]) + off[0]; sty[k] = nv_c(s[1]) + off[1]; stz[k] = s[2];
        }
        memcpy(GM(7), o9, 16);
        memcpy(GM(10), o12, 16);
        mac0 = nv_fb(stx[3]); mac1 = nv_fb(sty[3]);
        q = nv_fb(q3);
        pnf = pn;
        memcpy(o2, s2, 12); memcpy(o5, s5, 12); memcpy(o8, s8, 12); memcpy(o11, s11, 12);
        turns++;
        vi[4] = (vi[4] + 12) & 0xFFFFu;
#undef GM
        if (!((int16_t)vi[1] > 0)) break;
    }
    /* the register file as p742_loop leaves it */
    if (turns) {
        memcpy(v->vf[2], o2, 12); memcpy(v->vf[5], o5, 12); memcpy(v->vf[8], o8, 12); memcpy(v->vf[11], o11, 12);
        memcpy(v->vf[3], o3, 16); memcpy(v->vf[6], o6, 16); memcpy(v->vf[9], o9, 16); memcpy(v->vf[12], o12, 16);
        memcpy(v->vf[4], o4, 16); memcpy(v->vf[7], o7, 16); memcpy(v->vf[10], o10, 16); memcpy(v->vf[13], o13, 16);
    }
    for (int l = 0; l < 4; l++) { v->vf[14][l] = nv_fb(P0[l]); v->vf[15][l] = nv_fb(P1[l]); }
    memcpy(v->vf[16], r16, 12); memcpy(v->vf[17], r17, 12);
    for (int k = 0; k < 4; k++) { v->vf[18 + k][0] = nv_fb(stx[k]); v->vf[18 + k][1] = nv_fb(sty[k]); v->vf[18 + k][2] = stz[k]; }
    for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(acc[l]);
    v->q = q; v->qset = 1;
    v->p = nv_fb(pnf); v->pset = 1;
    v->ireg = 0x437F0000u;
    v->mlast[0] = mac0; v->mlast[1] = mac1;
    v->mmask = NXY;
    v->mset = 1;
}

/* --b16v bit 2 (lane B16V, 2026-11-28; effects rule, not exact): unit 7429 (strip vertices) on the GPU. The program is
   not run: its call's A+D header (VU 13-15: TEX0 / CLAMP ...) is kicked as a packet of its own, and its vertices go to
   the GS side as one render mode 1 native call (ff12_to_native_m1: B2 / the native vertex shader vs_native) - the raw
   inputs (XYZ, ST, the colour times VF27 clamped as the program makes it) with the call's transform (VF28-31) and ST
   offset (VF26 xy) as BeNative: the GPU does the transform, the divide and the perspective ST. Differences: the
   program's box test (a vertex outside 0 < x, y < VU 8, 0 < z < VU 8.z drops the three triangles that use it) becomes
   the GPU's clipping (the visible part is drawn); input ADC (XYZ w bit 15: strip breaks) is kept (those triangles left
   out of a list). Calls of another shape (header not one A+D tag of 2 before the strip tag, a tag other than PACKED
   ST / RGBAQ / XYZF2 with PRE, not a triangle strip, fog on, too many vertices): the program as before */
static uint64_t p7g_st[8];                         /* calls on the GPU, fallbacks (header, strip tag, prim, count),
                                                      vertices, calls with ADC, triangles */
static void p7g_report(void)
{
    static uint64_t lf;
    if (hle_frame - lf < 600) return;
    lf = hle_frame;
    LOG("B16V f%llu: --b16v 2 strip vertices on the GPU: calls %llu (vertices %llu, with ADC %llu, triangles %llu); "
        "as before: header %llu, strip tag %llu, prim %llu, count %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)p7g_st[0], (unsigned long long)p7g_st[5], (unsigned long long)p7g_st[6], (unsigned long long)p7g_st[7],
        (unsigned long long)p7g_st[1], (unsigned long long)p7g_st[2], (unsigned long long)p7g_st[3], (unsigned long long)p7g_st[4]);
}
void ff12_to_native_m1(uint64_t prim, const void *u, const void *v, int nv);
#define P7G_MAXV 340
static int p742_gpu(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    if (pc != 0) return -1;
    const u32 top = rt_vu1_top & 0x3FFu;
    const u32 n = nv_m(d, top)[0] & 0xFFFFu;
    const u32 *h = nv_m(d, 13), *st = nv_m(d, 16);
    /* the header: PACKED, NREG 1, A+D, NLOOP 2, no EOP (then the strip tag at 16) */
    if ((h[0] & 0xFFFFu) != 2 || ((h[1] >> 26) & 3) != 0 || ((h[1] >> 28) & 15) != 1 || (h[2] & 15) != 0xE) { p7g_st[1]++; p7g_report(); return -1; }
    /* the strip tag: PRE, PACKED, NREG 3, ST RGBAQ XYZF2 */
    if (!((st[1] >> 14) & 1) || ((st[1] >> 26) & 3) != 0 || ((st[1] >> 28) & 15) != 3 || (st[2] & 0xFFFu) != 0x412) { p7g_st[2]++; p7g_report(); return -1; }
    const uint64_t prim = (st[1] >> 15) & 0x7FFu;
    if ((prim & 7) != 4 || (prim & 0x20)) { p7g_st[3]++; p7g_report(); return -1; }
    if (n < 3 || n > P7G_MAXV || top + 6 + 3 * n > 0x400) { p7g_st[4]++; p7g_report(); return -1; }
    {
        static int said;
        if (!said++) LOG("B16V: --b16v 2: strip vertices on the GPU (render mode 1 native calls)\n");
    }
    /* the state: the header as a packet of its own (EOP set), where the program's packet starts */
    u32 *k = nv_m(d, top + 2);
    memcpy(k, h, 16); k[0] |= 0x8000u;
    memcpy(nv_m(d, top + 3), nv_m(d, 14), 16);
    memcpy(nv_m(d, top + 4), nv_m(d, 15), 16);
    kick(top + 2);
    static BeNative u;
    memset(&u, 0, sizeof u);
    for (int r = 0; r < 4; r++) for (int l = 0; l < 4; l++) u.m[4 * r + l] = nv_c(nv_m(d, 9 + r)[l]);
    u.cs[0] = u.cs[1] = u.cs[2] = u.cs[3] = 1.0f;
    u.par[0] = 255.0f; u.par[1] = nv_c(nv_m(d, 3)[0]); u.par[2] = nv_c(nv_m(d, 3)[1]);
    float scl[4];
    for (int l = 0; l < 4; l++) scl[l] = (float)(int32_t)nv_m(d, 2)[l];
    static VtxN sv[P7G_MAXV], lv[3 * P7G_MAXV];
    uint8_t adc[P7G_MAXV];
    int nadc = 0;
    for (u32 i = 0; i < n; i++) {
        const u32 b = top + 6 + 3 * i;
        const float *s = (const float *)(const void *)nv_m(d, b), *c = (const float *)(const void *)nv_m(d, b + 1);
        const u32 *x = nv_m(d, b + 2);
        VtxN *o = &sv[i];
        memcpy(&o->x, x, 12); o->w = 1.0f;
        o->s = s[0]; o->t = s[1]; o->q = s[2];
        for (int l = 0; l < 4; l++) {
            float f = c[l] * scl[l];
            f = f > 0.0f ? f : 0.0f;
            f = f < 255.0f ? f : 255.0f;
            o->c[l] = (uint8_t)(int)f;
        }
        adc[i] = (uint8_t)((x[3] >> 15) & 1);
        if (i >= 2) nadc += adc[i];
    }
    p7g_st[0]++; p7g_st[5] += n;
    if (!nadc) {
        ff12_to_native_m1(prim, &u, sv, (int)n);
        p7g_st[7] += n - 2;
    } else {                                       /* (strip breaks: a list of the triangles drawn) */
        u32 m = 0;
        for (u32 i = 2; i < n; i++) {
            if (adc[i]) continue;
            lv[m++] = sv[i - 2]; lv[m++] = sv[i - 1]; lv[m++] = sv[i];
        }
        p7g_st[6]++; p7g_st[7] += m / 3;
        if (m) ff12_to_native_m1((prim & ~7u) | 3u, &u, lv, (int)m);
    }
    p7g_report();
    v->vi[1] = 0; v->vi[4] = (top + 6 + 3 * ((n + 3) & ~3u)) & 0xFFFFu;
    return 0x68;
}

/* --sv7 1 (lane SV7, 2026-11-29; effects rule, not exact): unit 7429 (strip vertices) as the water's kind-7 shape (lane
   W2). The program is not run: its call's A+D header (VU 13-15) is kicked as a packet of its own (as --b16v 2), and the
   call goes to the GS side as one E4R_STRIP7 record item - its constants (the transform VF28-31 = VU 9-12, the colour
   scale VF27 = ITOF0 of VU 2, the ST offset VF26 xy = VU 3, the box VU 8), the raw vertex block memcpy'd as it lies (3 qw
   a vertex) and the triangle list of the input ADC (XYZ w bit 15: integer tests only). The GS side copies the vertices
   into the batch room, one sub-draw a call with these as its uniforms (ff12_gpu.c kind 8); vs_strip7 makes the
   program's per-vertex maths: transform, divide, perspective ST (S T Q / w), colour times the scale clamped and
   truncated, and the box test (a vertex outside 0 < v < box in x, y, z: its triangles not drawn - the program's ADC on
   it and the next two - by the clip distance, as the water's). Window coordinates, W 1 (screen-linear as the GS).
   Calls of another shape: the program (p742_gpu's checks) */
#ifdef HLE_VITA
int ff12_sv7 = 1;   /* Vita default 2026-11-29 (lane SV7: g16 boss fight +3.7, effects rule, shafts max diff 35) */
#else
int ff12_sv7;
#endif
//                                      /* --sv7 (pack_main.c) */
static uint64_t s7_st[8];                          /* calls as records, fallbacks, vertices, triangles, bytes */
int ff12_gpu_strip7_ok(void);                      /* (ff12_gpu.c: the back-end has vs_strip7) */
extern uint16_t ff12_gsp_src;
void *ff12_to_e4_begin(uint32_t nb);               /* (pack_main.c: room for a record in place, in order) */
void ff12_to_e4_end(void);
static int p742_rec(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    if (pc != 0) return -1;
    {
        static int ok = -1;
        if (ok < 0) { ok = ff12_gpu_strip7_ok(); LOG("SV7: --sv7 1: strip vertices as records, the vertex shader %s\n", ok ? "ready" : "NOT available (the program)"); }
        if (!ok) return -1;
    }
    const u32 top = rt_vu1_top & 0x3FFu;
    const u32 n = nv_m(d, top)[0] & 0xFFFFu;
    const u32 *h = nv_m(d, 13), *st = nv_m(d, 16);
    /* the header: PACKED, NREG 1, A+D, NLOOP 2, no EOP; the strip tag: PRE, PACKED, NREG 3, ST RGBAQ XYZF2; a triangle
       strip without fog or FST; the vertices in one piece of VU memory */
    if ((h[0] & 0xFFFFu) != 2 || ((h[1] >> 26) & 3) != 0 || ((h[1] >> 28) & 15) != 1 || (h[2] & 15) != 0xE ||
        !((st[1] >> 14) & 1) || ((st[1] >> 26) & 3) != 0 || ((st[1] >> 28) & 15) != 3 || (st[2] & 0xFFFu) != 0x412) { s7_st[1]++; return -1; }
    const uint64_t prim = (st[1] >> 15) & 0x7FFu;
    if ((prim & 7) != 4 || (prim & 0x120) || n < 3 || n > P7G_MAXV || top + 6 + 3 * n > 0x400) { s7_st[1]++; return -1; }
    /* the triangles the input ADC leaves (the box test is the vertex shader's) */
    uint16_t ix[3 * P7G_MAXV];
    u32 ni = 0;
    const u32 *xw = nv_m(d, top + 8) + 3;          /* (vertex 0's XYZ w; 12 words a vertex) */
    for (u32 i = 2; i < n; i++)
        if (!(xw[12 * i] & 0x8000u)) { ix[ni] = (uint16_t)(i - 2); ix[ni + 1] = (uint16_t)(i - 1); ix[ni + 2] = (uint16_t)i; ni += 3; }
    /* the state: the header as a packet of its own (EOP set), where the program's packet starts */
    u32 *k = nv_m(d, top + 2);
    memcpy(k, h, 16); k[0] |= 0x8000u;
    memcpy(nv_m(d, top + 3), nv_m(d, 14), 16);
    memcpy(nv_m(d, top + 4), nv_m(d, 15), 16);
    kick(top + 2);
    if (ff12_b2_live) ff12_b2_native_other(prim);  /* (B2: the PRIM write and the vertex kicks: a barrier) */
    const u32 vb = E4R_S7_VB * n, ib = (2 * ni + 15) & ~15u;
    const u32 nb = (u32)(sizeof(E4RHdr) + sizeof(E4RItem) + sizeof(E4RStrip7)) + vb + ib;
    uint8_t *b = ff12_to_e4_begin(nb);
    E4RHdr *hd = (E4RHdr *)(void *)b;
    hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
    E4RItem *it = (E4RItem *)(hd + 1);
    it->type = E4R_STRIP7; it->n = (uint16_t)n; it->prim = (uint32_t)prim; it->adc = ni; it->pad = 0;
    E4RStrip7 *c = (E4RStrip7 *)(it + 1);
    for (int r = 0; r < 4; r++) for (int l = 0; l < 4; l++) c->m[4 * r + l] = nv_c(nv_m(d, 9 + r)[l]);
    for (int l = 0; l < 4; l++) c->cs[l] = (float)(int32_t)nv_m(d, 2)[l];
    c->par[0] = nv_c(nv_m(d, 3)[0]); c->par[1] = nv_c(nv_m(d, 3)[1]); c->par[2] = c->par[3] = 0.0f;
    for (int l = 0; l < 3; l++) c->box[l] = nv_c(nv_m(d, 8)[l]);
    c->box[3] = 0.0f;
    c->ext[0] = c->ext[1] = 0.0f; c->ext[2] = c->ext[3] = 1.0f;   /* (all of the texture) */
    c->bb[0] = c->bb[1] = -1e30f; c->bb[2] = c->bb[3] = 1e30f;   /* (not known) */
    uint8_t *o = (uint8_t *)(c + 1);
    memcpy(o, nv_m(d, top + 6), vb);
    memcpy(o + vb, ix, 2 * ni);
    if (ib > 2 * ni) memset(o + vb + 2 * ni, 0, ib - 2 * ni);
    ff12_to_e4_end();
    s7_st[0]++; s7_st[2] += n; s7_st[3] += ni / 3; s7_st[4] += nb;
    {
        static uint64_t lf;
        if (hle_frame >= lf + 600) {
            lf = hle_frame;
            LOG("SV7 f%llu: --sv7 1 strip vertices as records: calls %llu (vertices %llu, triangles %llu, bytes %llu); the program: %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)s7_st[0], (unsigned long long)s7_st[2], (unsigned long long)s7_st[3],
                (unsigned long long)s7_st[4], (unsigned long long)s7_st[1]);
        }
    }
    v->vi[1] = 0; v->vi[4] = (top + 6 + 3 * ((n + 3) & ~3u)) & 0xFFFFu;
    return 0x68;
}

static int p742_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    if (pc != 0) return -1;
    if (ff12_sv7 & 1) { int r = p742_rec(v, d, pc, kick); if (r >= 0) return r; }   /* (--sv7 1) */
    if (ff12_b16v & 2) { int r = p742_gpu(v, d, pc, kick); if (r >= 0) return r; }
    nv_lq(v, 27, NXYZW, d, 2);
    vi[4] = rt_vu1_top & 0x3FFu;
    vi[14] = nv_ilw(d, 1, 3);
    nv_lq(v, 1, NXYZ, d, 8);
    nv_itof(v, 27, 27, 0, NXYZW); nv_lq(v, 26, NX | NY | NW, d, 3);
    vi[1] = nv_ilw(d, vi[4], 0);
    vi[4] = (vi[4] + 6) & 0xFFFFu;
    nv_lq(v, 28, NXYZW, d, 9);
    nv_itof(v, 26, 26, 15, NW); nv_lq(v, 29, NXYZW, d, 10);
    nv_lq(v, 30, NXYZW, d, 11);
    nv_lq(v, 31, NXYZW, d, 12);
    nv_lq(v, 18, NXYZ, d, vi[4]);
    nv_lq(v, 19, NXYZ, d, vi[4] + 3);
    nv_lq(v, 20, NXYZ, d, vi[4] + 6);
    nv_lq(v, 21, NXYZ, d, vi[4] + 9);
    nv_fmac(v, NV_ADD, 18, 18, 26, -1, NXY); nv_lq(v, 14, NXYZ, d, vi[4] + 2);
    nv_fmac(v, NV_ADD, 19, 19, 26, -1, NXY); nv_lq(v, 15, NXYZ, d, vi[4] + 5);
    nv_fmac(v, NV_ADD, 20, 20, 26, -1, NXY); nv_lq(v, 16, NXYZ, d, vi[4] + 8);
    nv_fmac(v, NV_ADD, 21, 21, 26, -1, NXY); nv_lq(v, 17, NXYZ, d, vi[4] + 11);
    nv_fmac(v, NV_MUL, NV_ACC, 28, 14, 0, NXYZW); nv_lq(v, 12, NXYZW, d, 13);
    nv_fmac(v, NV_MADD, NV_ACC, 29, 14, 1, NXYZW); nv_lq(v, 11, NXYZW, d, 14);
    nv_fmac(v, NV_MADD, NV_ACC, 30, 14, 2, NXYZW); nv_lq(v, 10, NXYZW, d, 15);
    nv_fmac(v, NV_MADD, 14, 31, 0, 3, NXYZW); nv_lq(v, 9, NXYZW, d, 16);
    nv_fmac(v, NV_MUL, NV_ACC, 28, 15, 0, NXYZW); nv_sq(v, 12, NXYZW, d, vi[4] - 4);
    nv_fmac(v, NV_MADD, NV_ACC, 29, 15, 1, NXYZW); nv_sq(v, 11, NXYZW, d, vi[4] - 3);
    nv_fmac(v, NV_MADD, NV_ACC, 30, 15, 2, NXYZW); nv_sq(v, 10, NXYZW, d, vi[4] - 2);
    nv_fmac(v, NV_MADD, 15, 31, 0, 3, NXYZW); nv_sq(v, 9, NXYZW, d, vi[4] - 1);
    if (!e4_ref) { if (ff12_b16v & 1) p742_loop2(v, d); else p742_loop(v, d); }
    else do {                                      /* 0x01b: four vertices */
        u32 m37, m38, m39, m3a, m3b, m3c, m3d, m3e;
        u32 pnew;
        nv_fmac(v, NV_MUL, NV_ACC, 28, 16, 0, NXYZW);
        {   /* ERCPR P, vf14w (PCSX2: 0 stays 0) */
            float x = nv_c(v->vf[14][3]);
            pnew = nv_fb(x != 0.0f ? 1.0f / x : 0.0f);
        }
        nv_fmac(v, NV_MADD, NV_ACC, 29, 16, 1, NXYZW); vi[11] = 0xe0;
        nv_fmac(v, NV_MADD, NV_ACC, 30, 16, 2, NXYZW);
        nv_fmac(v, NV_MADD, 10, 31, 0, 3, NXYZW); nv_div(v, v->vf[0][3], v->vf[15][3]);
        nv_fmac(v, NV_MUL, NV_ACC, 28, 17, 0, NXYZW); nv_lq(v, 3, NXYZW, d, vi[4] + 1);
        nv_fmac(v, NV_MADD, NV_ACC, 29, 17, 1, NXYZW); nv_lq(v, 6, NXYZW, d, vi[4] + 4);
        nv_fmac(v, NV_MADD, NV_ACC, 30, 17, 2, NXYZW); nv_lq(v, 9, NXYZW, d, vi[4] + 7);
        nv_fmac(v, NV_MADD, 13, 31, 0, 3, NXYZW); nv_lq(v, 12, NXYZW, d, vi[4] + 10);
        nv_fmac(v, NV_MUL, 3, 3, 27, -1, NXYZW);
        nv_fmac(v, NV_MUL, 6, 6, 27, -1, NXYZW);
        nv_fmac(v, NV_MUL, 7, 15, NV_Q, -1, NXYZ);
        nv_fmac(v, NV_MUL, 5, 19, NV_Q, -1, NXYZ); nv_div(v, v->vf[0][3], v->vf[10][3]);
        nv_fmac(v, NV_MUL, 9, 9, 27, -1, NXYZW); v->vf[14][3] = pnew; v->p = pnew; v->pset = 1;
        nv_fmac(v, NV_MUL, 12, 12, 27, -1, NXYZW); vi[1] = (vi[1] - 4) & 0xFFFFu;
        nv_minmax(v, 1, 3, 3, 0, 0, NXYZW);
        nv_minmax(v, 1, 6, 6, 0, 0, NXYZW); nv_lq(v, 15, NXYZ, d, vi[4] + 17);
        nv_fmac(v, NV_MUL, 4, 14, 14, 3, NXYZ); nv_lq(v, 16, NXYZ, d, vi[4] + 20);
        nv_fmac(v, NV_MUL, 2, 18, 14, 3, NXYZ); nv_lq(v, 17, NXYZ, d, vi[4] + 23);
        nv_fmac(v, NV_MUL, 10, 10, NV_Q, -1, NXYZ);
        nv_fmac(v, NV_MUL, 8, 20, NV_Q, -1, NXYZ); nv_div(v, v->vf[0][3], v->vf[13][3]);
        nv_minmax(v, 1, 9, 9, 0, 0, NXYZW); nv_lq(v, 14, NXYZ, d, vi[4] + 14);
        nv_minmax(v, 1, 12, 12, 0, 0, NXYZW); v->ireg = 0x437F0000u;
        nv_minmax(v, 0, 3, 3, NV_I, -1, NXYZW); nv_lq(v, 4, NW, d, vi[4] + 2);
        nv_minmax(v, 0, 6, 6, NV_I, -1, NXYZW); nv_lq(v, 7, NW, d, vi[4] + 5);
        nv_minmax(v, 0, 9, 9, NV_I, -1, NXYZW); nv_lq(v, 10, NW, d, vi[4] + 8);
        nv_minmax(v, 0, 12, 12, NV_I, -1, NXYZW); nv_lq(v, 13, NW, d, vi[4] + 11);
        nv_fmac(v, NV_MUL, 13, 13, NV_Q, -1, NXYZ); nv_sq(v, 2, NXYZ, d, vi[4]);
        nv_fmac(v, NV_MUL, 11, 21, NV_Q, -1, NXYZ); nv_lq(v, 18, NXYZ, d, vi[4] + 12);
        nv_fmac(v, NV_SUB, 0, 4, 1, -1, NXYZ); m37 = nv_mac(v); nv_lq(v, 19, NXYZ, d, vi[4] + 15);
        nv_fmac(v, NV_SUB, 0, 0, 4, -1, NXYZ); m38 = nv_mac(v); nv_lq(v, 20, NXYZ, d, vi[4] + 18);
        nv_fmac(v, NV_SUB, 0, 7, 1, -1, NXYZ); m39 = nv_mac(v); nv_lq(v, 21, NXYZ, d, vi[4] + 21);
        nv_fmac(v, NV_SUB, 0, 0, 7, -1, NXYZ); m3a = nv_mac(v); nv_sq(v, 5, NXYZ, d, vi[4] + 3);
        nv_fmac(v, NV_SUB, 0, 10, 1, -1, NXYZ); m3b = nv_mac(v); vi[7] = vi[11] & m37;
        nv_fmac(v, NV_SUB, 0, 0, 10, -1, NXYZ); m3c = nv_mac(v); vi[7] = vi[7] & m38;
        nv_fmac(v, NV_SUB, 0, 13, 1, -1, NXYZ); m3d = nv_mac(v); vi[8] = vi[11] & m39;
        nv_fmac(v, NV_SUB, 0, 0, 13, -1, NXYZ); m3e = nv_mac(v); vi[8] = vi[8] & m3a;
        nv_ftoi(v, 4, 4, 4, NXYZ); vi[9] = vi[11] & m3b;
        nv_ftoi(v, 7, 7, 4, NXYZ); vi[9] = vi[9] & m3c;
        nv_ftoi(v, 10, 10, 4, NXYZ); vi[10] = vi[11] & m3d;
        nv_ftoi(v, 13, 13, 4, NXYZ); vi[10] = vi[10] & m3e;
        nv_ftoi(v, 3, 3, 0, NXYZW);
        int in7 = vi[7] == vi[11];
        nv_fmac(v, NV_MUL, NV_ACC, 28, 14, 0, NXYZW); nv_sq(v, 8, NXYZ, d, vi[4] + 6);
        if (!in7) {
            nv_ftoi(v, 4, 26, 15, NW); nv_lq(v, 7, NW, d, 1);
            nv_lq(v, 10, NW, d, 1);
        }
        nv_ftoi(v, 6, 6, 0, NXYZW);
        int in8 = vi[8] == vi[11];
        nv_fmac(v, NV_MADD, NV_ACC, 29, 14, 1, NXYZW); nv_sq(v, 11, NXYZ, d, vi[4] + 9);
        if (!in8) {
            nv_ftoi(v, 7, 26, 15, NW); nv_lq(v, 10, NW, d, 1);
            nv_lq(v, 13, NW, d, 1);
        }
        nv_ftoi(v, 9, 9, 0, NXYZW);
        int in9 = vi[9] == vi[11];
        nv_fmac(v, NV_MADD, NV_ACC, 30, 14, 2, NXYZW); nv_sq(v, 4, NXYZW, d, vi[4] + 2);
        if (!in9) {
            nv_ftoi(v, 10, 26, 15, NW); nv_lq(v, 13, NW, d, 1);
            nv_isw(d, vi[4] + 14, 3, vi[14]);
        }
        nv_ftoi(v, 12, 12, 0, NXYZW);
        int in10 = vi[10] == vi[11];
        nv_fmac(v, NV_MADD, 14, 31, 0, 3, NXYZW); nv_sq(v, 7, NXYZW, d, vi[4] + 5);
        if (!in10) {
            nv_ftoi(v, 13, 26, 15, NW); nv_isw(d, vi[4] + 14, 3, vi[14]);
            nv_isw(d, vi[4] + 17, 3, vi[14]);
        }
        nv_fmac(v, NV_MUL, NV_ACC, 28, 15, 0, NXYZW); nv_sq(v, 10, NXYZW, d, vi[4] + 8);
        nv_fmac(v, NV_MADD, NV_ACC, 29, 15, 1, NXYZW); nv_sq(v, 3, NXYZW, d, vi[4] + 1);
        nv_fmac(v, NV_MADD, NV_ACC, 30, 15, 2, NXYZW); nv_sq(v, 13, NXYZW, d, vi[4] + 11);
        nv_fmac(v, NV_MADD, 15, 31, 0, 3, NXYZW); nv_sq(v, 6, NXYZW, d, vi[4] + 4);
        nv_fmac(v, NV_ADD, 18, 18, 26, -1, NXY); nv_sq(v, 9, NXYZW, d, vi[4] + 7);
        nv_fmac(v, NV_ADD, 19, 19, 26, -1, NXY); nv_sq(v, 12, NXYZW, d, vi[4] + 10);
        nv_fmac(v, NV_ADD, 20, 20, 26, -1, NXY);
        int more = (int16_t)vi[1] > 0;
        nv_fmac(v, NV_ADD, 21, 21, 26, -1, NXY); vi[4] = (vi[4] + 12) & 0xFFFFu;
        if (!more) break;
    } while (1);
    vi[11] = rt_vu1_top & 0x3FFu;
    vi[10] = nv_ilw(d, vi[11], 0);
    vi[7] = 0x4000;
    vi[7] = (vi[7] + vi[7]) & 0xFFFFu;
    vi[7] |= vi[10];
    vi[10] = (vi[11] + 5) & 0xFFFFu;
    nv_isw(d, vi[10], 0, vi[7]);
    vi[2] = (vi[11] + 2) & 0xFFFFu;
    kick(vi[2] & 0x3FFu);
    return 0x68;
}

/* ================================================================== unit 0c40b5e1a08bed5c (6e783959, 5699d93a,
 * 35ab53e7 ...) - up to four rotated sprites a call (records of 15 qw from 2: the centre, half sizes, rotation angle
 * 4.w, colours 5-8, UV rect 6, the GIF header 9-14), each as two triangles clipped in 2D against four screen edges
 * (Sutherland-Hodgman, CLIPw against the edge's bound, the colour interpolated x100 / x0.01), packed after its header
 * with the tag template 1, the last tag's EOP set at the end; kicked from 0x64. The angle helpers at 0x13e / 0x14e
 * are the same routines as E4's (0x14d / 0x15d). */
static void p0c4_anorm(NfxVu *v)                   /* 0x13e: vf25.x into [-pi, pi) */
{
    u32 *vi = v->vi, mo;
    nv_fmac(v, NV_SUB, 0, 25, 0, -1, NX); mo = nv_mac(v); vi[12] = 0x80;
    v->ireg = 0x3E22F983u;
    nv_fmac(v, NV_ADD, 21, 0, NV_I, -1, NX); v->ireg = 0x40C90FDBu;
    nv_fmac(v, NV_ADD, 23, 0, NV_I, -1, NX);
    vi[13] = vi[12] & mo;
    v->ireg = 0x40490FDBu;
    if (vi[13] != 0) v->ireg = 0xC0490FDBu;
    nv_fmac(v, NV_ADD, 24, 25, NV_I, -1, NX);
    nv_fmac(v, NV_ADD, NV_ACC, 25, NV_I, -1, NX);
    nv_fmac(v, NV_MUL, 22, 24, 21, 0, NX);
    nv_ftoi(v, 22, 22, 0, NX);
    nv_itof(v, 22, 22, 0, NX);
    nv_fmac(v, NV_MSUB, 25, 22, 23, 0, NX);
    nv_fmac(v, NV_SUB, 25, 25, NV_I, -1, NX);
}
static void p0c4_sincos(NfxVu *v)                  /* 0x14e: (cos, sin) of vf25.x into vf26.xy */
{
    u32 *vi = v->vi, m15e, m15f, m160;
    nv_fmac(v, NV_ADD, 26, 0, 25, 0, NY); v->ireg = 0xBFC90FD8u;
    nv_fmac(v, NV_SUB, 0, 25, NV_I, -1, NX); m15e = nv_mac(v); v->ireg = 0;
    nv_fmac(v, NV_SUB, 0, 25, NV_I, -1, NX); m15f = nv_mac(v); v->ireg = 0x3FC90FDBu;
    nv_fmac(v, NV_SUB, 0, 25, NV_I, -1, NX); m160 = nv_mac(v); v->ireg = 0xBF800000u;
    nv_fmac(v, NV_MUL, 24, 26, NV_I, -1, NY); vi[12] = 0x80;
    nv_fmac(v, NV_MUL, 24, 25, NV_I, -1, NX); vi[13] = vi[12] & m15e;
    nv_fmac(v, NV_ADD, 26, 25, 0, -1, NX); vi[14] = vi[12] & m15f;
    vi[12] = vi[12] & m160;
    v->ireg = 0x40490FDBu;
    if (vi[13]) {
        nv_fmac(v, NV_SUB, 26, 24, NV_I, -1, NX); v->ireg = 0x3FC90FDBu;
        nv_fmac(v, NV_ADD, 26, 26, NV_I, -1, NY);
    } else {
        v->ireg = 0x3FC90FDBu;
        if (vi[14]) nv_fmac(v, NV_ADD, 26, 26, NV_I, -1, NY);
        else {
            v->ireg = 0x3FC90FDBu;
            if (vi[12]) nv_fmac(v, NV_ADD, 26, 24, NV_I, -1, NY);
            else {
                nv_fmac(v, NV_ADD, 26, 24, NV_I, -1, NY); v->ireg = 0x40490FDBu;
                nv_fmac(v, NV_ADD, 26, 24, NV_I, -1, NX);
            }
        }
    }
    nv_fmac(v, NV_MUL, 20, 26, 26, -1, NXY);
    nv_fmac(v, NV_MUL, NV_ACC, 26, 0, 3, NXY);
    nv_fmac(v, NV_MUL, 24, 20, 26, -1, NXY);
    nv_fmac(v, NV_MUL, 21, 24, 20, -1, NXY); v->ireg = 0xBE2AAAA4u;
    nv_fmac(v, NV_MADD, NV_ACC, 24, NV_I, -1, NXY);
    nv_fmac(v, NV_MUL, 24, 21, 20, -1, NXY); v->ireg = 0x3C08873Eu;
    nv_fmac(v, NV_MADD, NV_ACC, 21, NV_I, -1, NXY);
    nv_fmac(v, NV_MUL, 21, 24, 20, -1, NXY); v->ireg = 0xB94FB21Fu;
    nv_fmac(v, NV_MADD, NV_ACC, 24, NV_I, -1, NXY);
    v->ireg = 0x362E9C14u;
    nv_fmac(v, NV_MADD, 26, 21, NV_I, -1, NXY);
}
static void p0c4_isect(NfxVu *v)                   /* 0x123: A (10-12) towards B (13-15) to the edge (vf20) */
{
    u32 *vi = v->vi;
    v->ireg = 0x42C80000u;
    nv_fmac(v, NV_MUL, 11, 11, NV_I, -1, NXYZW);
    nv_fmac(v, NV_MUL, 14, 14, NV_I, -1, NXYZW);
    if (vi[12] != 0) {                             /* an x edge */
        nv_fmac(v, NV_SUB, 21, 13, 10, -1, NXY);
        nv_fmac(v, NV_SUB, 22, 20, 10, 0, NX);
        nv_fmac(v, NV_SUB, 25, 15, 12, -1, NXYZW);
        nv_fmac(v, NV_SUB, 24, 14, 11, -1, NXYZW);
        nv_div(v, v->vf[22][0], v->vf[21][0]);
    } else {                                       /* 0x130: a y edge */
        nv_fmac(v, NV_SUB, 21, 13, 10, -1, NXY);
        nv_fmac(v, NV_SUB, 22, 20, 10, 1, NY);
        nv_fmac(v, NV_SUB, 25, 15, 12, -1, NXYZW);
        nv_fmac(v, NV_SUB, 24, 14, 11, -1, NXYZW);
        nv_div(v, v->vf[22][1], v->vf[21][1]);
    }
    nv_fmac(v, NV_ADD, NV_ACC, 0, 10, -1, NXY);
    nv_fmac(v, NV_MADD, 10, 21, NV_Q, -1, NXY);
    nv_fmac(v, NV_ADD, NV_ACC, 0, 11, -1, NXYZW);
    nv_fmac(v, NV_MADD, 11, 24, NV_Q, -1, NXYZW);
    nv_fmac(v, NV_ADD, NV_ACC, 0, 12, -1, NXYZW);
    nv_fmac(v, NV_MADD, 12, 25, NV_Q, -1, NXYZW); v->ireg = 0x3C23D70Au;
    nv_fmac(v, NV_MUL, 11, 11, NV_I, -1, NXYZW);
}
static inline void p0c4_sqi3(NfxVu *v, uint8_t *d)   /* SQI vf10..12, (vi13++) */
{
    for (int k = 0; k < 3; k++) { nv_sq(v, 10 + k, NXYZW, d, v->vi[13]); v->vi[13] = (v->vi[13] + 1) & 0xFFFFu; }
}
static int p0c4_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    if (pc != 0) return -1;
    nv_lq(v, 1, NXYZW, d, 0);
    vi[3] = 2; vi[6] = 0x42; vi[5] = 4;
    nv_fmac(v, NV_SUB, 3, 0, 1, 2, NW); vi[1] = 0x64;
    nv_fmac(v, NV_SUB, 4, 0, 1, 3, NW); vi[2] = 0x64;
    nv_fmac(v, NV_ADD, 5, 0, 1, 2, NW); nv_isw(d, 80, 0, 0);
    nv_lq(v, 2, NXYZW, d, 1);
    nv_sq(v, 3, NW, d, vi[6]); vi[6] = (vi[6] + 1) & 0xFFFFu;
    nv_sq(v, 4, NW, d, vi[6]); vi[6] = (vi[6] + 1) & 0xFFFFu;
    nv_sq(v, 5, NW, d, vi[6]); vi[6] = (vi[6] + 1) & 0xFFFFu;
    nv_sq(v, 1, NW, d, vi[6]); vi[6] = (vi[6] + 1) & 0xFFFFu;
    do {                                           /* 0x00c: a sprite */
        vi[10] = nv_ilw(d, vi[3], 0);
        vi[11] = nv_ilw(d, vi[3], 1);
        vi[5] = (vi[5] - 1) & 0xFFFFu;
        int skip = vi[10] == 0;
        nv_lq(v, 3, NXYZW, d, vi[3] + 1);
        if (skip) goto L113;
        nv_lq(v, 4, NXYZW, d, vi[3] + 2);
        nv_lq(v, 5, NXYZW, d, vi[3] + 3);
        nv_lq(v, 6, NXYZW, d, vi[3] + 4);
        nv_fmac(v, NV_SUB, 10, 0, 3, 2, NX); vi[7] = 0x320;
        nv_fmac(v, NV_SUB, 10, 0, 3, 3, NY); vi[8] = 0x384;
        nv_fmac(v, NV_SUB, 11, 0, 3, 2, NX); vi[9] = 4;
        nv_fmac(v, NV_ADD, 11, 0, 3, 3, NY);
        nv_fmac(v, NV_ADD, 12, 0, 3, 2, NX);
        nv_fmac(v, NV_ADD, 12, 0, 3, 3, NY);
        nv_fmac(v, NV_ADD, 13, 0, 3, 2, NX);
        nv_fmac(v, NV_SUB, 13, 0, 3, 3, NY);
        for (int k = 0; k < 4; k++) nv_fmac(v, NV_MUL, 10 + k, 10 + k, 4, -1, NXY);
        nv_fmac(v, NV_ADD, 25, 0, 4, 3, NX);
        vi[15] = 0x23;
        if (e4_ref) p0c4_anorm(v); else lib_anorm_f(v);
        vi[15] = 0x25;
        if (e4_ref) p0c4_sincos(v); else lib_sincos_f(v);
        nv_fmac(v, NV_ADD, 27, 0, 26, 1, NX);
        nv_fmac(v, NV_ADD, 27, 0, 26, 0, NY);
        nv_fmac(v, NV_SUB, 28, 0, 26, -1, NX);
        nv_fmac(v, NV_ADD, 28, 0, 26, -1, NY);
        for (int k = 0; k < 4; k++) {
            nv_fmac(v, NV_MUL, NV_ACC, 27, 10 + k, 0, NXY);
            nv_fmac(v, NV_MADD, 10 + k, 28, 10 + k, 1, NXY);
        }
        for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 10 + k, 3, 10 + k, -1, NXY);
        for (int k = 0; k < 4; k++) nv_lq(v, 14 + k, NXYZW, d, vi[3] + 5 + (u32)k);
        for (int k = 0; k < 4; k++) nv_itof(v, 14 + k, 14 + k, 0, NXYZW);
        for (int k = 0; k < 4; k++) nv_fmac(v, NV_MUL, 14 + k, 14 + k, 4, 2, NW);
        for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 18 + k, 0, 0, 3, NZ);
        nv_fmac(v, NV_SUB, 25, 6, 6, 0, NZ);
        nv_fmac(v, NV_SUB, 25, 6, 6, 1, NW);
        v->ireg = 0x3F000000u;
        nv_fmac(v, NV_MUL, 25, 25, NV_I, -1, NZ | NW);
        nv_fmac(v, NV_SUB, 6, 6, 25, -1, NZ | NW);
        nv_fmac(v, NV_SUB, 6, 6, 25, 2, NX);
        nv_fmac(v, NV_SUB, 6, 6, 25, 3, NY);
        nv_fmac(v, NV_MUL, 6, 6, 5, -1, NXY);
        nv_fmac(v, NV_MUL, 6, 6, 5, 0, NZ);
        nv_fmac(v, NV_MUL, 6, 6, 5, 1, NW);
        nv_fmac(v, NV_ADD, 6, 6, 25, -1, NZ | NW);
        nv_fmac(v, NV_ADD, 6, 6, 25, 2, NX);
        nv_fmac(v, NV_ADD, 6, 6, 25, 3, NY);
        nv_fmac(v, NV_ADD, 18, 0, 6, -1, NXY);
        nv_fmac(v, NV_ADD, 19, 0, 6, 0, NX);
        nv_fmac(v, NV_ADD, 19, 0, 6, 3, NY);
        nv_fmac(v, NV_ADD, 20, 0, 6, 2, NX);
        nv_fmac(v, NV_ADD, 20, 0, 6, 3, NY);
        nv_fmac(v, NV_ADD, 21, 0, 6, 2, NX);
        nv_fmac(v, NV_ADD, 21, 0, 6, 1, NY); vi[10] = 0x2bc;
        {   /* 0x060: the two triangles' vertices into 0x2bc (POS, COLOUR, UV; layout by 0.y) */
            static const int a[2][6] = {{10, 12, 11, 10, 12, 13}, {11, 13, 10, 11, 13, 12}};
            int s = vi[11] == 0;
            nv_sq(v, 10, NXYZW, d, vi[10]);        /* (the delay slot: both layouts) */
            for (int k = s ? 0 : 1; k < 6; k++) nv_sq(v, a[s][k], NXYZW, d, vi[10] + 3 * (u32)k);
            for (int k = 0; k < 6; k++) nv_sq(v, a[s][k] + 4, NXYZW, d, vi[10] + 3 * (u32)k + 1);
            for (int k = 0; k < 6; k++) nv_sq(v, a[s][k] + 8, NXYZW, d, vi[10] + 3 * (u32)k + 2);
        }
        vi[4] = 0x12;
        do {                                       /* 0x088: a triangle */
            vi[4] = (vi[4] - 9) & 0xFFFFu;
            for (int k = 0; k < 3; k++) {
                nv_lq(v, 10, NXYZW, d, 700 + vi[4] + (u32)k);
                nv_lq(v, 11, NXYZW, d, 703 + vi[4] + (u32)k);
                nv_lq(v, 12, NXYZW, d, 706 + vi[4] + (u32)k);
                nv_sq(v, 10, NXYZW, d, vi[7] + (u32)k);
                nv_sq(v, 11, NXYZW, d, vi[7] + 3 + (u32)k);
                nv_sq(v, 12, NXYZW, d, vi[7] + 6 + (u32)k);
                nv_sq(v, 10, NXYZW, d, vi[7] + 9 + (u32)k);
            }
            vi[9] = 3; vi[6] = 0x3e; vi[10] = 4;
            do {                                   /* 0x0a1: an edge of the screen */
                vi[10] = (vi[10] - 1) & 0xFFFFu;
                vi[11] = vi[7]; vi[7] = vi[8]; vi[8] = vi[11]; vi[13] = vi[7];
                nv_lq(v, 20, NW, d, vi[6] + 4);
                vi[15] = nv_ilw(d, vi[6], 0);
                vi[6] = (vi[6] + 1) & 0xFFFFu;
                vi[14] = 0;
                nv_fmac(v, NV_ADD, 20, 0, 20, 3, NXY);
                do {                               /* 0x0ab: a polygon edge */
                    vi[9] = (vi[9] - 1) & 0xFFFFu;
                    for (int k = 0; k < 6; k++) nv_lq(v, 10 + k, NXYZW, d, vi[11] + (u32)k);
                    vi[11] = (vi[11] + 3) & 0xFFFFu;
                    nv_clip(v, 10, 20);
                    vi[12] = v->clip & 0xFFFu;
                    nv_clip(v, 13, 20);
                    vi[1] = v->clip & 0xFFFu;
                    vi[12] &= vi[15];
                    vi[1] &= vi[15];
                    if (vi[12] == 0) {
                        if (vi[1] == 0) {          /* both in */
                            vi[14] = (vi[14] + 1) & 0xFFFFu;
                            p0c4_sqi3(v, d);
                        } else {                   /* 0x0c9: A in, B out */
                            vi[14] = (vi[14] + 1) & 0xFFFFu;
                            p0c4_sqi3(v, d);
                            vi[1] = 3;
                            vi[12] = vi[15] & vi[1];
                            vi[1] = 0xd1;
                            p0c4_isect(v);
                            vi[14] = (vi[14] + 1) & 0xFFFFu;
                            p0c4_sqi3(v, d);
                        }
                    } else if (vi[1] == 0) {       /* 0x0d9: A out, B in */
                        vi[1] = 3;
                        vi[12] = vi[15] & vi[1];
                        vi[1] = 0xdd;
                        p0c4_isect(v);
                        vi[14] = (vi[14] + 1) & 0xFFFFu;
                        p0c4_sqi3(v, d);
                    }
                } while (vi[9] != 0);
                if (vi[14] == 0) goto L10f;
                nv_lq(v, 10, NXYZW, d, vi[7]);
                nv_lq(v, 11, NXYZW, d, vi[7] + 1);
                nv_lq(v, 12, NXYZW, d, vi[7] + 2);
                vi[9] = vi[14];
                nv_sq(v, 10, NXYZW, d, vi[13]);
                nv_sq(v, 11, NXYZW, d, vi[13] + 1);
                nv_sq(v, 12, NXYZW, d, vi[13] + 2);
            } while (vi[10] != 0);
            /* 0x0ee: the header, the tag, the polygon's vertices */
            for (int k = 0; k < 6; k++) nv_lq(v, 20 + k, NXYZW, d, vi[3] + 9 + (u32)k);
            nv_fmac(v, NV_MUL, 10, 0, 0, -1, NW);  /* (with the last LQ) */
            nv_lq(v, 10, NZ, d, vi[3]);
            for (int k = 0; k < 6; k++) { nv_sq(v, 20 + k, NXYZW, d, vi[2]); vi[2] = (vi[2] + 1) & 0xFFFFu; }
            nv_isw(d, 80, 0, vi[2]);
            nv_ftoi(v, 10, 10, 4, NW); vi[1] = vi[2];
            nv_sq(v, 2, NXYZW, d, vi[2]); vi[2] = (vi[2] + 1) & 0xFFFFu;
            vi[10] = vi[9];
            do {                                   /* 0x0ff */
                nv_lq(v, 10, NXY, d, vi[7]); vi[7] = (vi[7] + 1) & 0xFFFFu;
                nv_lq(v, 11, NXYZW, d, vi[7]); vi[7] = (vi[7] + 1) & 0xFFFFu;
                nv_lq(v, 12, NXYZW, d, vi[7]); vi[7] = (vi[7] + 1) & 0xFFFFu;
                nv_fmac(v, NV_ADD, 10, 10, 1, -1, NXY);
                nv_ftoi(v, 11, 11, 0, NXYZW);
                nv_ftoi(v, 10, 10, 4, NXY);
                nv_sq(v, 11, NXYZW, d, vi[2] + 1);
                nv_sq(v, 12, NXYZW, d, vi[2]);
                vi[10] = (vi[10] - 1) & 0xFFFFu;
                nv_sq(v, 10, NXYZW, d, vi[2] + 2);
                vi[2] = (vi[2] + 3) & 0xFFFFu;
            } while (vi[10] != 0);
            nv_isw(d, vi[1], 0, vi[9]);
L10f:       ;
        } while (vi[4] != 0);
L113:
        vi[3] = (vi[3] + 0xf) & 0xFFFFu;
    } while (vi[5] != 0);
    vi[4] = nv_ilw(d, 80, 0);
    vi[9] = nv_ilw(d, vi[4], 0);
    vi[9] = (vi[9] + 0x4000) & 0xFFFFu;
    vi[9] = (vi[9] + 0x4000) & 0xFFFFu;
    nv_isw(d, vi[4], 0, vi[9]);
    vi[1] = 0x64;
    if (vi[4] != 0) kick(vi[1] & 0x3FFu);
    return 0x123;
}

/* ================================================================== unit f42fc409326647a5 (5603bad4, abe7e810,
 * c352fae1, bb26daec, 541e8966, a4d07cfc ...) - a particle program: per particle (0.x of them, R seeded from 2.x) a
 * random direction on a sphere (RNEXT, normalised, scaled by 3.z and 7), a random phase (5, 4.x) along it, a fade by
 * age (4.x / 4.z, mode bits in 0.y), the position transformed (10-13); then a strip of 24.x vertices from tables
 * indexed through 23 / 24 (offset, colour, corner), each projected (14-17), its ST from the screen position (3, 1/512),
 * box-tested against 8 (outside: ADC from 1.w for it and the next); 15 vertices a packet in two buffers (0x39b /
 * 0x3cd, header 18-21), the strip's last two re-sent at a packet break; the last packet's tag NLOOP | 1.w. Entry 0
 * resets every register first. */
/* 0x0af .. 0x0f4: a strip vertex, the fast form (the same results; the two transforms of 0x0c0 and 0x0d5 are the same
   arithmetic on the same input: made once) */
static void pf42_vtx(NfxVu *restrict v, uint8_t *restrict d)
{
    u32 *vi = v->vi;
    vi[1] = (vi[1] - 1) & 0xFFFFu;
    vi[8] = nv_ilw(d, vi[6], 0);
    vi[9] = nv_ilw(d, 23, 1);
    vi[8] = (vi[8] + vi[9]) & 0xFFFFu;
    const u32 *P = nv_m(d, vi[8]);
    float p25[3];
    for (int l = 0; l < 3; l++) p25[l] = nv_c(P[l]) + nv_c(v->vf[24][l]);
    vi[8] = nv_ilw(d, vi[6], 1);
    vi[9] = nv_ilw(d, 23, 2);
    vi[8] = (vi[8] + vi[9]) & 0xFFFFu;
    const u32 *C = nv_m(d, vi[8]);
    const u32 *m6 = nv_m(d, 6);
    float w31 = nv_c(m6[3]) * nv_c(v->vf[5][3]);
    float c26[4];
    for (int l = 0; l < 3; l++) c26[l] = nv_c(C[l]) * nv_c(m6[l]);
    c26[3] = nv_c(C[3]) * w31;
    float M[4][4], t[4], acc[4];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(nv_m(d, 14u + (u32)j)[l]);
    for (int l = 0; l < 4; l++) {
        float a = M[0][l] * p25[0];
        a = a + M[1][l] * p25[1];
        a = a + M[2][l] * p25[2];
        acc[l] = a;
        t[l] = a + M[3][l];
    }
    nv_div(v, 0x3F800000u, nv_fb(t[3]));
    float q = nv_uf(v->q), s27[3];
    for (int l = 0; l < 3; l++) s27[l] = t[l] * q;
    s27[0] = s27[0] - nv_c(v->vf[7][0]);
    s27[1] = s27[1] - nv_c(v->vf[7][1]);
    s27[0] = s27[0] * nv_uf(0x3B000000u);
    s27[1] = s27[1] * nv_uf(0x3B000000u);
    vi[8] = nv_ilw(d, vi[6], 2);
    vi[9] = nv_ilw(d, 23, 3);
    vi[8] = (vi[8] + vi[9]) & 0xFFFFu;
    const u32 *K = nv_m(d, vi[8]);
    u32 r28[4];
    memcpy(r28, K, 16);
    float k28x = nv_c(K[0]) * nv_c(v->vf[7][3]), k28y = nv_c(K[1]) * nv_c(v->vf[7][3]);
    r28[0] = nv_fb(k28x); r28[1] = nv_fb(k28y);
    s27[0] = s27[0] - k28x;
    s27[1] = s27[1] + k28y;
    float z27 = 0.0f + 1.0f;
    float p[3];
    for (int l = 0; l < 3; l++) p[l] = t[l] * q;
    s27[0] = s27[0] * q; s27[1] = s27[1] * q;
    float s27z = z27 * q;
    u32 r25[4];
    r25[3] = nv_m(d, vi[6])[3];
    if (vi[4] != 0) {
        r25[3] = nv_m(d, 1)[3];
        vi[4] = (vi[4] - 1) & 0xFFFFu;
    }
    u32 me2 = 0, me3 = 0;
    float e3[3];
    for (int l = 0; l < 3; l++) {
        me2 |= (nv_fb(0.0f - p[l]) >> 31) << (7 - l);
        e3[l] = p[l] - nv_c(v->vf[6][l]);
        me3 |= (nv_fb(e3[l]) >> 31) << (7 - l);
    }
    vi[11] = 0xe0;
    for (int l = 0; l < 3; l++) r25[l] = nv_ftoi1(nv_fb(p[l]), 4);
    vi[8] = vi[11] & me2 & me3;
    if (vi[8] != vi[11]) {
        vi[4] = 2;
        r25[3] = nv_m(d, 1)[3];
    }
    v->ireg = 0x437F0000u;
    u32 r26[4], r27[4];
    for (int l = 0; l < 4; l++) r26[l] = nv_ftoi1(vu0_mini(vu0_max(nv_fb(c26[l]), 0u), 0x437F0000u), 0);
    r27[0] = nv_fb(s27[0]); r27[1] = nv_fb(s27[1]); r27[2] = nv_fb(s27z); r27[3] = nv_fb(t[3]);
    memcpy(nv_m(d, vi[2]), r27, 16);
    memcpy(nv_m(d, vi[2] + 1), r26, 16);
    memcpy(nv_m(d, vi[2] + 2), r25, 16);
    /* the registers */
    memcpy(v->vf[25], r25, 16);
    memcpy(v->vf[26], r26, 16);
    memcpy(v->vf[27], r27, 16);
    memcpy(v->vf[28], r28, 16);
    memcpy(v->vf[31], m6, 16);
    v->vf[31][3] = nv_fb(w31);
    for (int j = 0; j < 4; j++) memcpy(v->vf[9 + j], nv_m(d, 14u + (u32)j), 16);
    for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(acc[l]);
    for (int l = 0; l < 3; l++) v->mlast[l] = nv_fb(e3[l]);
    v->mmask = NXYZ;
    v->mset = 1;
    vi[2] = (vi[2] + 3) & 0xFFFFu;
    vi[6] = (vi[6] + 1) & 0xFFFFu;
    vi[3] = (vi[3] - 1) & 0xFFFFu;
}

/* 0x057 .. 0x0ac: a particle's set-up, the fast form (the same results) */
static void pf42_part(NfxVu *restrict v, uint8_t *restrict d)
{
    u32 *vi = v->vi;
    u32 rx = p5f_rn5(v), ry = p5f_rn5(v), rz = p5f_rn5(v), rw = p5f_rn5(v);
    v->ireg = 0x3FC00000u;
    float w24 = nv_uf(rw) - 1.0f;
    float x24[3] = {nv_uf(rx) - 1.5f, nv_uf(ry) - 1.5f, nv_uf(rz) - 1.5f};
    float s25[4];
    for (int l = 0; l < 3; l++) s25[l] = x24[l] * x24[l];
    float aw = 1.0f * s25[0];
    aw = aw + 1.0f * s25[1];
    s25[3] = aw + 1.0f * s25[2];
    nv_rsqrt(v, 0x3F800000u, nv_fb(s25[3]));
    float q = nv_uf(v->q);
    const float c7z = nv_c(v->vf[7][2]);
    for (int l = 0; l < 3; l++) {
        x24[l] = x24[l] * q;
        x24[l] = x24[l] * w24;
        x24[l] = x24[l] * c7z;
        x24[l] = x24[l] * nv_c(v->vf[5][l]);
    }
    const u32 *m5 = nv_m(d, 5);
    u32 rw23 = p5f_rn5(v);
    float w23 = nv_uf(rw23) - 1.0f;
    w23 = w23 + nv_c(v->vf[8][0]);
    u32 i22 = nv_ftoi1(nv_fb(w23), 0);
    float f22 = (float)(int32_t)i22;
    w23 = w23 - f22;
    float x23[3];
    for (int l = 0; l < 3; l++) x23[l] = nv_c(m5[l]) * w23;
    float w24b = 1.0f - w23;
    for (int l = 0; l < 3; l++) x24[l] = x24[l] + x23[l];
    x24[0] = x24[0] * w24b;
    x24[2] = x24[2] * w24b;
    float w05 = 1.0f * 1.0f;
    vi[11] = nv_ilw(d, 0, 1);
    vi[12] = 2;
    vi[11] = vi[12] & vi[11];
    int fade = vi[11] == vi[12];
    float w25b = 0, z25 = 0, w26 = 0, z26 = 0;
    int f1 = 0, f2 = 0;
    if (fade) {
        w25b = w23 - nv_c(v->vf[4][0]);
        vi[11] = 0x10;
        vi[8] = vi[11] & ((nv_fb(w25b) >> 31) << 4);
        if (vi[8] != 0) {
            nv_div(v, nv_fb(w25b), v->vf[4][0]);
            w05 = 1.0f * nv_uf(v->q);
            w05 = w05 + 1.0f;
        }
        z25 = nv_c(v->vf[4][2]) - w23;
        vi[11] = 0x20;
        vi[8] = vi[11] & ((nv_fb(z25) >> 31) << 5);
        f1 = 1;
        if (vi[8] != 0) {
            w26 = 1.0f - nv_c(v->vf[4][2]);
            z26 = z25 + w26;
            nv_div(v, nv_fb(z26), nv_fb(w26));
            w05 = 1.0f * nv_uf(v->q);
            f2 = 1;
        }
    }
    float M[4][4], acc[4], t[4];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(nv_m(d, 10u + (u32)j)[l]);
    for (int l = 0; l < 4; l++) {
        float a = M[0][l] * x24[0];
        a = a + M[1][l] * x24[1];
        a = a + M[2][l] * x24[2];
        acc[l] = a;
        t[l] = a + M[3][l];
    }
    /* the registers */
    for (int l = 0; l < 4; l++) v->vf[24][l] = nv_fb(t[l]);
    for (int l = 0; l < 3; l++) v->vf[25][l] = nv_fb(s25[l]);
    v->vf[25][3] = nv_fb(s25[3]);
    if (f1) { v->vf[25][3] = nv_fb(w25b); v->vf[25][2] = nv_fb(z25); }
    if (f2) { v->vf[26][3] = nv_fb(w26); v->vf[26][2] = nv_fb(z26); }
    memcpy(v->vf[23], m5, 12);
    for (int l = 0; l < 3; l++) v->vf[23][l] = nv_fb(x23[l]);
    v->vf[23][3] = nv_fb(w23);
    v->vf[22][3] = nv_fb(f22);
    v->vf[5][3] = nv_fb(w05);
    for (int j = 0; j < 4; j++) memcpy(v->vf[9 + j], nv_m(d, 10u + (u32)j), 16);
    for (int l = 0; l < 4; l++) { v->acc[l] = nv_fb(acc[l]); v->mlast[l] = nv_fb(t[l]); }
    v->mmask = NXYZW;
    v->mset = 1;
    vi[1] = nv_ilw(d, 24, 0);
    vi[6] = nv_ilw(d, 23, 0);
}

#ifndef HLE_VITA
/* host debug FF12_F42CEN=1 (lane SV8 census): the call shapes of unit f42f - particles (0.x), mode (0.y), the strip's
   rows (24.x) and table sizes (24.yzw), the header (18-21), 1.w, the template rows' w words */
static void pf42_cen(uint8_t *d)
{
    static int on = -1;
    if (on < 0) on = getenv("FF12_F42CEN") != NULL;
    if (!on) return;
    static uint64_t calls, parts, verts, hn[9], hl[9], lf;
    static struct { u32 h[16], l, m, w1, tw; uint64_t n; } sh[64];
    static int nsh;
    const u32 n = nv_ilw(d, 0, 0), m = nv_ilw(d, 0, 1), l = nv_ilw(d, 24, 0);
    calls++; parts += n; verts += (uint64_t)n * l;
    int b = 0; while (b < 8 && (1u << b) < n) b++; hn[b]++;
    b = 0; while (b < 8 && (1u << b) < l) b++; hl[b]++;
    u32 tw = 0;
    for (u32 k = 0; k < l && k < 32; k++) if (nv_m(d, 0x1a + k)[3] & 0x8000u) tw |= 1u << k;
    u32 h[16];
    for (int k = 0; k < 4; k++) memcpy(h + 4 * k, nv_m(d, 18 + (u32)k), 16);
    int s = 0;
    while (s < nsh && !(sh[s].l == l && sh[s].m == m && sh[s].tw == tw && sh[s].w1 == nv_m(d, 1)[3] && !memcmp(sh[s].h, h, 64))) s++;
    if (s == nsh && nsh < 64) {
        memcpy(sh[s].h, h, 64); sh[s].l = l; sh[s].m = m; sh[s].tw = tw; sh[s].w1 = nv_m(d, 1)[3]; sh[s].n = 0; nsh++;
        LOG("F42CEN f%llu shape %d: n %u mode %x rows %u tables %u %u %u (24) adc rows %08x 1.w %08x hdr", (unsigned long long)hle_frame,
            s, n, m, l, nv_ilw(d, 24, 1), nv_ilw(d, 24, 2), nv_ilw(d, 24, 3), tw, nv_m(d, 1)[3]);
        for (int k = 0; k < 16; k++) LOG(" %08x", h[k]);
        LOG("\n");
    }
    if (s < nsh) sh[s].n++;
    if (hle_frame >= lf + 1500) {
        lf = hle_frame;
        LOG("F42CEN f%llu calls %llu particles %llu vertices %llu; n<=2^k:", (unsigned long long)hle_frame, (unsigned long long)calls,
            (unsigned long long)parts, (unsigned long long)verts);
        for (int k = 0; k < 9; k++) LOG(" %llu", (unsigned long long)hn[k]);
        LOG("; rows<=2^k:");
        for (int k = 0; k < 9; k++) LOG(" %llu", (unsigned long long)hl[k]);
        LOG("; shapes:");
        for (int k = 0; k < nsh; k++) LOG(" %d:%llu", k, (unsigned long long)sh[k].n);
        LOG("\n");
    }
}
#endif
/* --sv8 1 (lane SV8, 2026-11-29; effects rule, not exact): unit f42f (particle strips) as E4R_STRIP7 records - the
   strip-vertices shape of --sv7 (kind 8, vs_strip7 with --sv8's screen term). The program is not run: its set-up (the
   same as entry 0's, VU 6 / 23 / the two packet headers written as it does) and each particle's (the R sequence seeded
   from 2.x, replayed exactly by pf42_part) on this side; then each strip vertex as (offset row + the particle's position,
   the colour row times VU 6 (w: times the particle's fade), the corner row times 7.w as the ST's per-vertex part) - the
   transform 14-17, divide, ST from the screen position ((x / w - 7.x) / 512, (y / w - 7.y) / 512: u_par), the colour
   clamp and the box test (8) by the vertex shader. The header's A+D state kicked as a packet of its own (as --sv7); the
   strip's triangles by the template rows' ADC (w bit 15) over the call's vertices in order (the program's packet breaks
   re-send the last two: the same triangles), a record every P8_MAXV vertices (the next one re-sends the last two).
   Calls of another shape: the translation (or the native program under --nfx 32) */
#ifdef HLE_VITA
int ff12_sv8 = 12;   /* Vita default (lane SV8 2026-11-29: f42f + cbec as exact STRIPT records, g16 boss fight +0.8, host frames identical) */
#else
int ff12_sv8;
#endif
                                                   /* --sv8 (pack_main.c) */
static uint64_t s8_st[8];                          /* records' calls, fallbacks, vertices, triangles, bytes, records */
#define P8_MAXV 336
#define P8_MAXP 64
#define P8_MAXR 128
#define P8_MAXT 1024                               /* (vertices a call at most: the per-vertex scratch below) */
static int pf42_rec(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    if (pc != 0) return -1;
    {
        static int ok = -1;
        if (ok < 0) { ok = ff12_gpu_strip7_ok(); LOG("SV8: --sv8 1: particle strips as records, the vertex shader %s\n", ok ? "ready" : "NOT available (the program)"); }
        if (!ok) return -1;
    }
    /* the checks first (the set-up below changes VU memory): the header PACKED NREG 1 A+D NLOOP 2 without EOP, the strip
       tag PRE PACKED NREG 3 ST RGBAQ XYZF2, a triangle strip without fog / FST; particles and rows within the tables */
    const u32 *h = nv_m(d, 18), *st = nv_m(d, 21);
    const u32 np = nv_ilw(d, 0, 0), nr = nv_ilw(d, 24, 0);
    if ((h[0] & 0xFFFFu) != 2 || ((h[1] >> 26) & 3) != 0 || ((h[1] >> 28) & 15) != 1 || (h[2] & 15) != 0xE ||
        !((st[1] >> 14) & 1) || ((st[1] >> 26) & 3) != 0 || ((st[1] >> 28) & 15) != 3 || (st[2] & 0xFFFu) != 0x412 ||
        (int16_t)np <= 0 || np > P8_MAXP || nr < 1 || nr > P8_MAXR || np * nr > P8_MAXT) { s8_st[1]++; return -1; }
    const uint64_t prim = (st[1] >> 15) & 0x7FFu;
    if ((prim & 7) != 4 || (prim & 0x120)) { s8_st[1]++; return -1; }
    /* the program's set-up (pf42_run's, the same results) */
    u32 *vi = v->vi;
    for (int i = 1; i < 32; i++) memset(v->vf[i], 0, 16);
    memset(v->mlast, 0, 16);
    v->mmask = NXYZW;
    v->mset = 1;
    for (int i = 1; i < 16; i++) vi[i] = 0;
    nv_lq(v, 6, NXYZW, d, 8);
    nv_lq(v, 7, NXYZW, d, 3);
    nv_lq(v, 8, NXYZW, d, 4);
    nv_fmac(v, NV_MUL, 8, 8, 8, 1, NX);
    for (int k = 0; k < 4; k++) { memcpy(nv_m(d, 0x39b + (u32)k), nv_m(d, 18 + (u32)k), 16); memcpy(nv_m(d, 0x3cd + (u32)k), nv_m(d, 18 + (u32)k), 16); }
    const u32 t23[4] = {0x1a, 0x1a + nr, 0x1a + nr + nv_ilw(d, 24, 1), 0x1a + nr + nv_ilw(d, 24, 1) + nv_ilw(d, 24, 2)};
    for (int l = 0; l < 4; l++) nv_isw(d, 23, l, t23[l]);
    nv_lq(v, 31, NXYZW, d, 6);
    nv_itof(v, 31, 31, 0, NXYZW);
    v->ireg = 0x3B808080u;
    nv_fmac(v, NV_MUL, 31, 31, NV_I, -1, NXYZW);
    nv_sq(v, 31, NXYZW, d, 6);
    nv_lq(v, 25, NX, d, 2);
    nv_rinit(v, v->vf[25][0]);
    nv_lq(v, 5, NXYZ, d, 7);
    nv_lq(v, 4, NX | NZ, d, 9);
    /* the particles: position (VF24 xyz after 10-13) and fade (VF5 w) */
    float pc4[P8_MAXP][4];
    for (u32 j = 0; j < np; j++) {
        pf42_part(v, d);
        for (int l = 0; l < 3; l++) pc4[j][l] = nv_c(v->vf[24][l]);
        pc4[j][3] = nv_c(v->vf[5][3]);
    }
    /* the rows: offset, colour times VU 6 (w apart: times the fade), the corner's ST part, the ADC */
    const u32 *m6 = nv_m(d, 6);
    const float c7w = nv_c(v->vf[7][3]);
    float rp[P8_MAXR][3], rc[P8_MAXR][4], rk[P8_MAXR][2];
    u32 rw[P8_MAXR];
    for (u32 k = 0; k < nr; k++) {
        const u32 *row = nv_m(d, t23[0] + k);
        const u32 *P = nv_m(d, (row[0] + t23[1]) & 0xFFFFu), *C = nv_m(d, (row[1] + t23[2]) & 0xFFFFu), *K = nv_m(d, (row[2] + t23[3]) & 0xFFFFu);
        for (int l = 0; l < 3; l++) rp[k][l] = nv_c(P[l]);
        for (int l = 0; l < 3; l++) rc[k][l] = nv_c(C[l]) * nv_c(m6[l]);
        rc[k][3] = nv_c(C[3]) * nv_c(m6[3]);
        rk[k][0] = -(nv_c(K[0]) * c7w);
        rk[k][1] = nv_c(K[1]) * c7w;
        rw[k] = row[3];
    }
    /* the header's state as a packet of its own (EOP), from the first buffer */
    {
        u32 *k = nv_m(d, 0x39b);
        k[0] |= 0x8000u;
        kick(0x39b);
        k[0] &= ~0x8000u;
    }
    if (ff12_b2_live) ff12_b2_native_other(prim);  /* (B2: the PRIM write and the vertex kicks: a barrier) */
    /* the records */
    const u32 tot = np * nr;
    E4RStrip7 cst;
    for (int r = 0; r < 4; r++) for (int l = 0; l < 4; l++) cst.m[4 * r + l] = nv_c(nv_m(d, 14 + (u32)r)[l]);
    for (int l = 0; l < 4; l++) cst.cs[l] = 1.0f;
    cst.par[0] = -nv_c(v->vf[7][0]) * (1.0f / 512.0f); cst.par[1] = -nv_c(v->vf[7][1]) * (1.0f / 512.0f);
    cst.par[2] = cst.par[3] = 1.0f / 512.0f;
    for (int l = 0; l < 3; l++) cst.box[l] = nv_c(v->vf[6][l]);
    cst.box[3] = 0.0f;
    /* each vertex: its position, and whether it is inside the box (the vertex shader's test, made here too: the
       triangles with a vertex outside are left out of the list, and the S T extents of the inside ones are the GS
       side's texel range - the texture is the frame being drawn: a whole-texture range made a self copy of every call) */
    static float vp[P8_MAXT][3], vst[P8_MAXT][2], vxy[P8_MAXT][2];
    static uint8_t vin[P8_MAXT];
    {
        const float *m = cst.m;
        u32 j = 0, k = 0;
        for (u32 g = 0; g < tot; g++) {
            const float *p = pc4[j];
            const float x = rp[k][0] + p[0], y = rp[k][1] + p[1], z = rp[k][2] + p[2];
            vp[g][0] = x; vp[g][1] = y; vp[g][2] = z;
            const float pw = m[3] * x + m[7] * y + m[11] * z + m[15];
            vin[g] = 0;
            if (pw != 0.0f) {
                const float iw = 1.0f / pw;
                const float sx = (m[0] * x + m[4] * y + m[8] * z + m[12]) * iw;
                const float sy = (m[1] * x + m[5] * y + m[9] * z + m[13]) * iw;
                const float sz = (m[2] * x + m[6] * y + m[10] * z + m[14]) * iw;
                if (sx > 0.0f && sy > 0.0f && sz > 0.0f && sx < cst.box[0] && sy < cst.box[1] && sz < cst.box[2]) {
                    vin[g] = 1;
                    vxy[g][0] = sx; vxy[g][1] = sy;
                    vst[g][0] = rk[k][0] + cst.par[0] + cst.par[2] * sx;
                    vst[g][1] = rk[k][1] + cst.par[1] + cst.par[3] * sy;
                }
            }
            if (++k == nr) { k = 0; j++; }
        }
    }
    uint16_t ix[3 * P8_MAXV];
    for (u32 s = 0; s < tot; ) {
        const u32 g0 = s ? s - 2 : 0;              /* (the first vertex of this record: the last two re-sent) */
        u32 e = g0 + P8_MAXV;
        if (e > tot) e = tot;
        const u32 n = e - g0;
        u32 ni = 0;
        float s0 = 1e30f, t0 = 1e30f, s1 = -1e30f, t1 = -1e30f, x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
        for (u32 g = (s > 2 ? s : 2); g < e; g++)
            if (!(rw[g % nr] & 0x8000u) && vin[g] && vin[g - 1] && vin[g - 2]) {
                const uint16_t i = (uint16_t)(g - g0);
                ix[ni] = (uint16_t)(i - 2); ix[ni + 1] = (uint16_t)(i - 1); ix[ni + 2] = i; ni += 3;
                for (u32 q = g - 2; q <= g; q++) {
                    if (vst[q][0] < s0) s0 = vst[q][0];
                    if (vst[q][0] > s1) s1 = vst[q][0];
                    if (vst[q][1] < t0) t0 = vst[q][1];
                    if (vst[q][1] > t1) t1 = vst[q][1];
                    if (vxy[q][0] < x0) x0 = vxy[q][0];
                    if (vxy[q][0] > x1) x1 = vxy[q][0];
                    if (vxy[q][1] < y0) y0 = vxy[q][1];
                    if (vxy[q][1] > y1) y1 = vxy[q][1];
                }
            }
        s = e;
        if (!ni) continue;
        const u32 vb = E4R_S7_VB * n, ib = (2 * ni + 15) & ~15u;
        const u32 nb = (u32)(sizeof(E4RHdr) + sizeof(E4RItem) + sizeof(E4RStrip7)) + vb + ib;
        uint8_t *b = ff12_to_e4_begin(nb);
        E4RHdr *hd = (E4RHdr *)(void *)b;
        hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
        E4RItem *it = (E4RItem *)(hd + 1);
        it->type = E4R_STRIP7; it->n = (uint16_t)n; it->prim = (uint32_t)prim; it->adc = ni; it->pad = 0;
        E4RStrip7 *c = (E4RStrip7 *)(it + 1);
        *c = cst;
        c->ext[0] = s0; c->ext[1] = t0; c->ext[2] = s1; c->ext[3] = t1;
        c->bb[0] = x0; c->bb[1] = y0; c->bb[2] = x1; c->bb[3] = y1;
        float *o = (float *)(void *)(c + 1);
        u32 j = g0 / nr, k = g0 % nr;
        for (u32 g = g0; g < e; g++, o += 12) {
            o[0] = rk[k][0]; o[1] = rk[k][1]; o[2] = 1.0f; o[3] = 0.0f;
            o[4] = rc[k][0]; o[5] = rc[k][1]; o[6] = rc[k][2]; o[7] = rc[k][3] * pc4[j][3];
            o[8] = vp[g][0]; o[9] = vp[g][1]; o[10] = vp[g][2];
            memcpy(&o[11], &rw[k], 4);
            if (++k == nr) { k = 0; j++; }
        }
        memcpy(o, ix, 2 * ni);
        if (ib > 2 * ni) memset((uint8_t *)o + 2 * ni, 0, ib - 2 * ni);
        ff12_to_e4_end();
        s8_st[2] += n; s8_st[3] += ni / 3; s8_st[4] += nb; s8_st[5]++;
    }
    s8_st[0]++;
    {
        static uint64_t lf;
        if (hle_frame >= lf + 600) {
            lf = hle_frame;
            LOG("SV8 f%llu: --sv8 1 particle strips as records: calls %llu (records %llu, vertices %llu, triangles %llu, bytes %llu); the program: %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)s8_st[0], (unsigned long long)s8_st[5], (unsigned long long)s8_st[2],
                (unsigned long long)s8_st[3], (unsigned long long)s8_st[4], (unsigned long long)s8_st[1]);
        }
    }
    return 0x11d;
}
/* --sv8 2 (lane SV8, 2026-11-29; effects rule, not exact): unit cbec3854 (strip vertices drawn twice) - 7429's shape
   (--sv7) with two passes: the call's raw vertex block (3 qw a vertex at TOP + 7: S T Q, RGBA floats, XYZ + the XYZF2
   w word) drawn with the transform VU 9-12 and the box VU 8, pass 1 with the ST offset VU 4 xy and the colour scale
   ITOF0 of VU 2 under the header VU 13 + 14 16 18 20, pass 2 with VU 5 / VU 3 under VU 13 + 15 17 19 21 - each pass's
   A+D state kicked as a packet of its own, then the vertices as an E4R_STRIP7 record (kind 8, vs_strip7's maths); the
   triangles by the input ADC (XYZ w bit 15), the box test by the vertex shader. Other shapes: the translation */
static uint64_t sc_st[4];                          /* calls, fallbacks, vertices, triangles */
static int pcbec_rec(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    (void)v;
    if (pc != 0) return -1;
    {
        static int ok = -1;
        if (ok < 0) { ok = ff12_gpu_strip7_ok(); LOG("SV8: --sv8 2: unit cbec (strips drawn twice) as records, the vertex shader %s\n", ok ? "ready" : "NOT available (the program)"); }
        if (!ok) return -1;
    }
    const u32 top = rt_vu1_top & 0x3FFu;
    const u32 n = nv_m(d, top)[0] & 0xFFFFu;
    const u32 *h = nv_m(d, 13), *st = nv_m(d, 22);
    if ((h[0] & 0xFFFFu) != 4 || ((h[1] >> 26) & 3) != 0 || ((h[1] >> 28) & 15) != 1 || (h[2] & 15) != 0xE ||
        !((st[1] >> 14) & 1) || ((st[1] >> 26) & 3) != 0 || ((st[1] >> 28) & 15) != 3 || (st[2] & 0xFFFu) != 0x412) { sc_st[1]++; return -1; }
    const uint64_t prim = (st[1] >> 15) & 0x7FFu;
    if ((prim & 7) != 4 || (prim & 0x120) || n < 3 || n > P7G_MAXV || top + 7 + 3 * n > 0x400 || top + 254 > 0x400) { sc_st[1]++; return -1; }
    uint16_t ix[3 * P7G_MAXV];
    u32 ni = 0;
    const u32 *xw = nv_m(d, top + 9) + 3;          /* (vertex 0's XYZ w; 12 words a vertex) */
    for (u32 i = 2; i < n; i++)
        if (!(xw[12 * i] & 0x8000u)) { ix[ni] = (uint16_t)(i - 2); ix[ni + 1] = (uint16_t)(i - 1); ix[ni + 2] = (uint16_t)i; ni += 3; }
    float cs[2][4];
    for (int l = 0; l < 4; l++) { cs[0][l] = (float)(int32_t)nv_m(d, 2)[l]; cs[1][l] = (float)(int32_t)nv_m(d, 3)[l]; }
    memcpy(nv_m(d, 24), cs[0], 16);                /* (the program's ITOF0 copies) */
    memcpy(nv_m(d, 25), cs[1], 16);
    for (int ps = 0; ps < 2; ps++) {
        u32 *k = nv_m(d, ps ? top + 249 : top + 1);    /* (the pass's header where the program puts it) */
        memcpy(k, h, 16); k[0] |= 0x8000u;
        for (u32 r = 0; r < 4; r++) memcpy(nv_m(d, (ps ? top + 249 : top + 1) + 1 + r), nv_m(d, 14 + 2 * r + (u32)ps), 16);
        kick(ps ? top + 249 : top + 1);
        if (ff12_b2_live) ff12_b2_native_other(prim);
        if (!ni) continue;
        const u32 vb = E4R_S7_VB * n, ib = (2 * ni + 15) & ~15u;
        const u32 nb = (u32)(sizeof(E4RHdr) + sizeof(E4RItem) + sizeof(E4RStrip7)) + vb + ib;
        uint8_t *b = ff12_to_e4_begin(nb);
        E4RHdr *hd = (E4RHdr *)(void *)b;
        hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
        E4RItem *it = (E4RItem *)(hd + 1);
        it->type = E4R_STRIP7; it->n = (uint16_t)n; it->prim = (uint32_t)prim; it->adc = ni; it->pad = 0;
        E4RStrip7 *c = (E4RStrip7 *)(it + 1);
        for (int r = 0; r < 4; r++) for (int l = 0; l < 4; l++) c->m[4 * r + l] = nv_c(nv_m(d, 9 + (u32)r)[l]);
        for (int l = 0; l < 4; l++) c->cs[l] = cs[ps][l];
        c->par[0] = nv_c(nv_m(d, 4 + (u32)ps)[0]); c->par[1] = nv_c(nv_m(d, 4 + (u32)ps)[1]); c->par[2] = c->par[3] = 0.0f;
        for (int l = 0; l < 3; l++) c->box[l] = nv_c(nv_m(d, 8)[l]);
        c->box[3] = 0.0f;
        c->ext[0] = c->ext[1] = 0.0f; c->ext[2] = c->ext[3] = 1.0f;   /* (all of the texture) */
    c->bb[0] = c->bb[1] = -1e30f; c->bb[2] = c->bb[3] = 1e30f;   /* (not known) */
        uint8_t *o = (uint8_t *)(c + 1);
        memcpy(o, nv_m(d, top + 7), vb);
        memcpy(o + vb, ix, 2 * ni);
        if (ib > 2 * ni) memset(o + vb + 2 * ni, 0, ib - 2 * ni);
        ff12_to_e4_end();
    }
    sc_st[0]++; sc_st[2] += n; sc_st[3] += ni / 3;
    {
        static uint64_t lf;
        if (hle_frame >= lf + 600) {
            lf = hle_frame;
            LOG("SV8 f%llu: --sv8 2 unit cbec as records: calls %llu (vertices %llu, triangles %llu a pass); the program: %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)sc_st[0], (unsigned long long)sc_st[2], (unsigned long long)sc_st[3],
                (unsigned long long)sc_st[1]);
        }
    }
    return 0xd2;
}
/* --sv8 4 (lane SV8, 2026-11-29): unit f42f (particle strips) as E4R_STRIPT records - the program not run, its outputs
   made here: the set-up and the particles as --sv8 1 (pf42_part, the R sequence replayed exactly), then each strip
   vertex as pf42_vtx makes it (the same arithmetic: transform 14-17, DIV, the screen-position ST, FTOI4 / FTOI0, the
   box test's ADC with 1.w for it and the next two), written as the GS-path record of the vertex the packet would give
   (X Y 12.4, Z, the FOG byte, RGBA, S T Q): the GS side batches them as the program's strips (its key joins, texel
   boxes, the self-sampling classes all as before). The whole call is one strip (the packet breaks re-send the last two:
   the same triangles); an item every P8_MAXV vertices re-sends the last two too. The same triangles as the program's
   packets (host frames: identical expected) */
static int pf42_rec2(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    if (pc != 0) return -1;
    const u32 *h = nv_m(d, 18), *st = nv_m(d, 21);
    const u32 np = nv_ilw(d, 0, 0), nr = nv_ilw(d, 24, 0);
    if ((h[0] & 0xFFFFu) != 2 || ((h[1] >> 26) & 3) != 0 || ((h[1] >> 28) & 15) != 1 || (h[2] & 15) != 0xE ||
        !((st[1] >> 14) & 1) || ((st[1] >> 26) & 3) != 0 || ((st[1] >> 28) & 15) != 3 || (st[2] & 0xFFFu) != 0x412 ||
        (int16_t)np <= 0 || np > P8_MAXP || nr < 1 || nr > P8_MAXR || np * nr > P8_MAXT) { s8_st[1]++; return -1; }
    const uint64_t prim = (st[1] >> 15) & 0x7FFu;
    if ((prim & 7) != 4) { s8_st[1]++; return -1; }
    u32 *vi = v->vi;
    for (int i = 1; i < 32; i++) memset(v->vf[i], 0, 16);
    memset(v->mlast, 0, 16);
    v->mmask = NXYZW;
    v->mset = 1;
    for (int i = 1; i < 16; i++) vi[i] = 0;
    nv_lq(v, 6, NXYZW, d, 8);
    nv_lq(v, 7, NXYZW, d, 3);
    nv_lq(v, 8, NXYZW, d, 4);
    nv_fmac(v, NV_MUL, 8, 8, 8, 1, NX);
    for (int k = 0; k < 4; k++) { memcpy(nv_m(d, 0x39b + (u32)k), nv_m(d, 18 + (u32)k), 16); memcpy(nv_m(d, 0x3cd + (u32)k), nv_m(d, 18 + (u32)k), 16); }
    const u32 t23[4] = {0x1a, 0x1a + nr, 0x1a + nr + nv_ilw(d, 24, 1), 0x1a + nr + nv_ilw(d, 24, 1) + nv_ilw(d, 24, 2)};
    for (int l = 0; l < 4; l++) nv_isw(d, 23, l, t23[l]);
    nv_lq(v, 31, NXYZW, d, 6);
    nv_itof(v, 31, 31, 0, NXYZW);
    v->ireg = 0x3B808080u;
    nv_fmac(v, NV_MUL, 31, 31, NV_I, -1, NXYZW);
    nv_sq(v, 31, NXYZW, d, 6);
    nv_lq(v, 25, NX, d, 2);
    nv_rinit(v, v->vf[25][0]);
    nv_lq(v, 5, NXYZ, d, 7);
    nv_lq(v, 4, NX | NZ, d, 9);
    {   /* the header's state as a packet of its own (EOP) */
        u32 *k = nv_m(d, 0x39b);
        k[0] |= 0x8000u;
        kick(0x39b);
        k[0] &= ~0x8000u;
    }
    if (ff12_b2_live) ff12_b2_native_other(prim);
    const u32 *m6 = nv_m(d, 6), w1 = nv_m(d, 1)[3];
    float M[4][4];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(nv_m(d, 14u + (u32)j)[l]);
    const float c7x = nv_c(v->vf[7][0]), c7y = nv_c(v->vf[7][1]), c7w = nv_c(v->vf[7][3]);
    const float b6[3] = {nv_c(v->vf[6][0]), nv_c(v->vf[6][1]), nv_c(v->vf[6][2])};
    const u32 tot = np * nr;
    static E4RVtxT ov[P8_MAXT];
    u32 vi4 = 0, any = 0, g = 0;
    for (u32 j = 0; j < np; j++) {
        pf42_part(v, d);
        float c24[3];
        for (int l = 0; l < 3; l++) c24[l] = nv_c(v->vf[24][l]);
        const float w31 = nv_c(m6[3]) * nv_c(v->vf[5][3]);
        for (u32 k = 0; k < nr; k++, g++) {
            const u32 *row = nv_m(d, t23[0] + k);
            const u32 *P = nv_m(d, (row[0] + t23[1]) & 0xFFFFu), *C = nv_m(d, (row[1] + t23[2]) & 0xFFFFu), *K = nv_m(d, (row[2] + t23[3]) & 0xFFFFu);
            float p25[3];
            for (int l = 0; l < 3; l++) p25[l] = nv_c(P[l]) + c24[l];
            float c26[4];
            for (int l = 0; l < 3; l++) c26[l] = nv_c(C[l]) * nv_c(m6[l]);
            c26[3] = nv_c(C[3]) * w31;
            float t[4];
            for (int l = 0; l < 4; l++) {
                float a = M[0][l] * p25[0];
                a = a + M[1][l] * p25[1];
                a = a + M[2][l] * p25[2];
                t[l] = a + M[3][l];
            }
            nv_div(v, 0x3F800000u, nv_fb(t[3]));
            const float q = nv_uf(v->q);
            float sx = t[0] * q - c7x, sy = t[1] * q - c7y;
            sx = sx * nv_uf(0x3B000000u); sy = sy * nv_uf(0x3B000000u);
            const float k28x = nv_c(K[0]) * c7w, k28y = nv_c(K[1]) * c7w;
            sx = sx - k28x; sy = sy + k28y;
            float p[3];
            for (int l = 0; l < 3; l++) p[l] = t[l] * q;
            sx = sx * q; sy = sy * q;
            const float sz = (0.0f + 1.0f) * q;
            u32 w = row[3];
            if (vi4 != 0) { w = w1; vi4--; }
            u32 me2 = 0, me3 = 0;
            for (int l = 0; l < 3; l++) {
                me2 |= (nv_fb(0.0f - p[l]) >> 31) << (7 - l);
                me3 |= (nv_fb(p[l] - b6[l]) >> 31) << (7 - l);
            }
            if ((0xe0u & me2 & me3) != 0xe0u) { vi4 = 2; w = w1; }
            const u32 x = nv_ftoi1(nv_fb(p[0]), 4), y = nv_ftoi1(nv_fb(p[1]), 4), z = nv_ftoi1(nv_fb(p[2]), 4);
            u32 cb[4];
            for (int l = 0; l < 4; l++) cb[l] = nv_ftoi1(vu0_mini(vu0_max(nv_fb(c26[l]), 0u), 0x437F0000u), 0);
            E4RVtxT *o = &ov[g];
            const u32 adc = (w >> 15) & 1;
            any |= adc;
            o->xy = (x & 0xFFFF) | (y & 0xFFFF) << 16;
            o->z = (z >> 4) & 0xFFFFFF;
            o->fl = adc | 2 | ((w >> 4) & 0xFF) << 8;
            o->rgba = (cb[0] & 255) | (cb[1] & 255) << 8 | (cb[2] & 255) << 16 | (cb[3] & 255) << 24;
            o->s = sx; o->t = sy; o->q = sz; o->pad = 0;
        }
    }
    for (u32 s = 0; s < tot; ) {
        const u32 g0 = s ? s - 2 : 0;
        u32 e = g0 + P8_MAXV;
        if (e > tot) e = tot;
        const u32 n = e - g0;
        s = e;
        const u32 nb = (u32)(sizeof(E4RHdr) + sizeof(E4RItem)) + (u32)sizeof(E4RVtxT) * n;
        uint8_t *b = ff12_to_e4_begin(nb);
        E4RHdr *hd = (E4RHdr *)(void *)b;
        hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
        E4RItem *it = (E4RItem *)(hd + 1);
        it->type = E4R_STRIPT; it->n = (uint16_t)n; it->prim = (uint32_t)prim; it->adc = any; it->pad = ov[e - 1].rgba;
        memcpy(it + 1, &ov[g0], sizeof(E4RVtxT) * n);
        ff12_to_e4_end();
        s8_st[2] += n; s8_st[4] += nb; s8_st[5]++;
    }
    s8_st[0]++;
    {
        static uint64_t lf;
        if (hle_frame >= lf + 600) {
            lf = hle_frame;
            LOG("SV8 f%llu: --sv8 4 particle strips as STRIPT records: calls %llu (records %llu, vertices %llu, bytes %llu); the program: %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)s8_st[0], (unsigned long long)s8_st[5], (unsigned long long)s8_st[2],
                (unsigned long long)s8_st[4], (unsigned long long)s8_st[1]);
        }
    }
    return 0x11d;
}
/* --sv8 8 (lane SV8, 2026-11-29): unit cbec3854 (strips drawn twice) as E4R_STRIPT records - the program not run, its two
   passes' vertices made here as it makes them (transform VU 9-12 as its MULA / MADDA chain, 1 / w, S T Q (+ the pass's
   offset VU 4 / VU 5 in S T) times 1 / w, XYZ times 1 / w by FTOI4, RGBA times the pass's ITOF0 scale VU 2 / VU 3 MINI
   255 MAX 0 by FTOI0, the box test VU 8: outside -> 1.w for it and the next two) and handed over as the GS-path vertices
   the packets would give, each pass after its A+D state (kicked alone); other shapes: the translation */
static int pcbec_rec2(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    (void)v;
    if (pc != 0) return -1;
    const u32 top = rt_vu1_top & 0x3FFu;
    const u32 n = nv_m(d, top)[0] & 0xFFFFu;
    const u32 *h = nv_m(d, 13), *st = nv_m(d, 22);
    if ((h[0] & 0xFFFFu) != 4 || ((h[1] >> 26) & 3) != 0 || ((h[1] >> 28) & 15) != 1 || (h[2] & 15) != 0xE ||
        !((st[1] >> 14) & 1) || ((st[1] >> 26) & 3) != 0 || ((st[1] >> 28) & 15) != 3 || (st[2] & 0xFFFu) != 0x412) { sc_st[1]++; return -1; }
    const uint64_t prim = (st[1] >> 15) & 0x7FFu;
    if ((prim & 7) != 4 || n < 1 || n > P8_MAXV || top + 7 + 3 * n > 0x400 || top + 254 > 0x400) { sc_st[1]++; return -1; }
    float cs[2][4];
    for (int l = 0; l < 4; l++) { cs[0][l] = (float)(int32_t)nv_m(d, 2)[l]; cs[1][l] = (float)(int32_t)nv_m(d, 3)[l]; }
    memcpy(nv_m(d, 24), cs[0], 16);
    memcpy(nv_m(d, 25), cs[1], 16);
    float M[4][4];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(nv_m(d, 9u + (u32)j)[l]);
    const float bx[3] = {nv_c(nv_m(d, 8)[0]), nv_c(nv_m(d, 8)[1]), nv_c(nv_m(d, 8)[2])};
    const float of[2][2] = {{nv_c(nv_m(d, 4)[0]), nv_c(nv_m(d, 4)[1])}, {nv_c(nv_m(d, 5)[0]), nv_c(nv_m(d, 5)[1])}};
    float csc[2][4];
    for (int ps = 0; ps < 2; ps++) for (int l = 0; l < 4; l++) csc[ps][l] = nv_c(nv_fb(cs[ps][l]));
    const u32 w1 = nv_m(d, 1)[3];
    static E4RVtxT ov[2][P8_MAXV];
    u32 vi4 = 0, any = 0;
    for (u32 i = 0; i < n; i++) {
        const u32 *S = nv_m(d, top + 7 + 3 * i), *C = S + 4, *X = S + 8;
        const float x = nv_c(X[0]), y = nv_c(X[1]), z = nv_c(X[2]);
        float t[4];
        for (int l = 0; l < 4; l++) {
            float a = M[0][l] * x;
            a = a + M[1][l] * y;
            a = a + M[2][l] * z;
            t[l] = a + M[3][l] * 1.0f;
        }
        const float q = (nv_fb(t[3]) & 0x7FFFFFFFu) == 0 ? nv_uf((nv_fb(t[3]) & 0x80000000u) | 0x7F7FFFFFu) : 1.0f / t[3];
        float p[3];
        for (int l = 0; l < 3; l++) p[l] = t[l] * q;
        u32 w = X[3];
        if (vi4 != 0) { w = w1; vi4--; }
        u32 me2 = 0, me3 = 0;
        for (int l = 0; l < 3; l++) {
            me2 |= (nv_fb(0.0f - p[l]) >> 31) << (7 - l);
            me3 |= (nv_fb(p[l] - bx[l]) >> 31) << (7 - l);
        }
        if ((0xe0u & me2 & me3) != 0xe0u) { vi4 = 2; w = w1; }
        const u32 xi = nv_ftoi1(nv_fb(p[0]), 4), yi = nv_ftoi1(nv_fb(p[1]), 4), zi = nv_ftoi1(nv_fb(p[2]), 4);
        const u32 adc = (w >> 15) & 1;
        any |= adc;
        for (int ps = 0; ps < 2; ps++) {
            u32 cb[4];
            for (int l = 0; l < 4; l++) cb[l] = nv_ftoi1(vu0_max(vu0_mini(nv_fb(nv_c(C[l]) * csc[ps][l]), 0x437F0000u), 0u), 0);
            E4RVtxT *o = &ov[ps][i];
            o->xy = (xi & 0xFFFF) | (yi & 0xFFFF) << 16;
            o->z = (zi >> 4) & 0xFFFFFF;
            o->fl = adc | 2 | ((w >> 4) & 0xFF) << 8;
            o->rgba = (cb[0] & 255) | (cb[1] & 255) << 8 | (cb[2] & 255) << 16 | (cb[3] & 255) << 24;
            o->s = (nv_c(S[0]) + of[ps][0]) * q; o->t = (nv_c(S[1]) + of[ps][1]) * q; o->q = nv_c(S[2]) * q; o->pad = 0;
        }
    }
    for (int ps = 0; ps < 2; ps++) {
        u32 *k = nv_m(d, ps ? top + 249 : top + 1);
        memcpy(k, h, 16); k[0] |= 0x8000u;
        for (u32 r = 0; r < 4; r++) memcpy(nv_m(d, (ps ? top + 249 : top + 1) + 1 + r), nv_m(d, 14 + 2 * r + (u32)ps), 16);
        kick(ps ? top + 249 : top + 1);
        if (ff12_b2_live) ff12_b2_native_other(prim);
        const u32 nb = (u32)(sizeof(E4RHdr) + sizeof(E4RItem)) + (u32)sizeof(E4RVtxT) * n;
        uint8_t *b = ff12_to_e4_begin(nb);
        E4RHdr *hd = (E4RHdr *)(void *)b;
        hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
        E4RItem *it = (E4RItem *)(hd + 1);
        it->type = E4R_STRIPT; it->n = (uint16_t)n; it->prim = (uint32_t)prim; it->adc = any; it->pad = ov[ps][n - 1].rgba;
        memcpy(it + 1, ov[ps], sizeof(E4RVtxT) * n);
        ff12_to_e4_end();
    }
    sc_st[0]++; sc_st[2] += n;
    {
        static uint64_t lf;
        if (hle_frame >= lf + 600) {
            lf = hle_frame;
            LOG("SV8 f%llu: --sv8 8 unit cbec as STRIPT records: calls %llu (vertices %llu a pass); the program: %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)sc_st[0], (unsigned long long)sc_st[2], (unsigned long long)sc_st[1]);
        }
    }
    return 0xd2;
}
static int nfx_sv8_own;                            /* (nfx_init: bit 32 is on for --sv8 only - other calls: the translation) */
static int pf42_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi, mo;
    if (pc != 0) return -1;
#ifndef HLE_VITA
    pf42_cen(d);
#endif
    if (ff12_sv8 & 4) { int r = pf42_rec2(v, d, pc, kick); if (r >= 0 || nfx_sv8_own) return r; }   /* (--sv8 4) */
    else if (ff12_sv8 & 1) { int r = pf42_rec(v, d, pc, kick); if (r >= 0 || nfx_sv8_own) return r; }   /* (--sv8 1) */
    for (int i = 1; i < 32; i++) memset(v->vf[i], 0, 16);
    memset(v->mlast, 0, 16);
    v->mmask = NXYZW;
    v->mset = 1;
    for (int i = 1; i < 16; i++) vi[i] = 0;
    nv_lq(v, 6, NXYZW, d, 8);
    nv_lq(v, 7, NXYZW, d, 3);
    nv_lq(v, 8, NXYZW, d, 4);
    nv_fmac(v, NV_MUL, 8, 8, 8, 1, NX);
    for (int k = 0; k < 4; k++) nv_lq(v, 25 + k, NXYZW, d, 18u + (u32)k);
    vi[7] = 0x39b;
    for (int k = 0; k < 4; k++) nv_sq(v, 25 + k, NXYZW, d, vi[7] + (u32)k);
    vi[7] = 0x3cd;
    for (int k = 0; k < 4; k++) nv_sq(v, 25 + k, NXYZW, d, vi[7] + (u32)k);
    vi[2] = 0x39f;
    vi[14] = 0;
    vi[8] = nv_ilw(d, 24, 0);
    vi[9] = nv_ilw(d, 24, 1);
    vi[10] = nv_ilw(d, 24, 2);
    vi[11] = nv_ilw(d, 24, 3);
    vi[7] = 0x1a;
    vi[8] = (vi[8] + vi[7]) & 0xFFFFu;
    vi[9] = (vi[9] + vi[8]) & 0xFFFFu;
    vi[10] = (vi[10] + vi[9]) & 0xFFFFu;
    nv_isw(d, 23, 0, vi[7]);
    nv_isw(d, 23, 1, vi[8]);
    nv_isw(d, 23, 2, vi[9]);
    nv_isw(d, 23, 3, vi[10]);
    nv_lq(v, 31, NXYZW, d, 6);
    nv_itof(v, 31, 31, 0, NXYZW);
    v->ireg = 0x3B808080u;
    nv_fmac(v, NV_MUL, 31, 31, NV_I, -1, NXYZW);
    nv_sq(v, 31, NXYZW, d, 6);
    vi[3] = 0xf;
    vi[4] = 0;
    nv_lq(v, 25, NX, d, 2);
    nv_rinit(v, v->vf[25][0]);
    vi[5] = nv_ilw(d, 0, 0);
    nv_lq(v, 5, NXYZ, d, 7);
    nv_lq(v, 4, NX | NZ, d, 9);
    nv_fmac(v, NV_SUB, 1, 0, 0, 3, NX);
    vi[7] = nv_ilw(d, 0, 1);
    vi[8] = 1;
    vi[7] &= vi[8];
    if (vi[7] != vi[8]) nv_fmac(v, NV_ADD, 1, 0, 0, 3, NX);
L054:                                              /* a particle */
    if ((int16_t)vi[5] <= 0) goto L10b;
    vi[5] = (vi[5] - 1) & 0xFFFFu;
    if (!e4_ref) { pf42_part(v, d); goto L0ad; }
    for (int k = 0; k < 5; k++) nv_rnext(v, 24, NX);
    for (int k = 0; k < 5; k++) nv_rnext(v, 24, NY);
    for (int k = 0; k < 5; k++) nv_rnext(v, 24, NZ);
    for (int k = 0; k < 5; k++) nv_rnext(v, 24, NW);
    v->ireg = 0x3FC00000u;
    nv_fmac(v, NV_SUB, 24, 24, 0, -1, NW);
    nv_fmac(v, NV_SUB, 24, 24, NV_I, -1, NXYZ);
    nv_fmac(v, NV_MUL, 25, 24, 24, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 0, 25, 0, NW);
    nv_fmac(v, NV_MADD, NV_ACC, 0, 25, 1, NW);
    nv_fmac(v, NV_MADD, 25, 0, 25, 2, NW);
    nv_rsqrt(v, v->vf[0][3], v->vf[25][3]);
    nv_fmac(v, NV_MUL, 24, 24, NV_Q, -1, NXYZ);
    nv_fmac(v, NV_MUL, 24, 24, 24, 3, NXYZ);
    nv_fmac(v, NV_MUL, 24, 24, 7, 2, NXYZ);
    nv_fmac(v, NV_MUL, 24, 24, 5, -1, NXYZ);
    nv_lq(v, 23, NXYZ, d, 5);
    for (int k = 0; k < 5; k++) nv_rnext(v, 23, NW);
    nv_fmac(v, NV_SUB, 23, 23, 0, -1, NW);
    nv_fmac(v, NV_ADD, 23, 23, 8, 0, NW);
    nv_ftoi(v, 22, 23, 0, NW);
    nv_itof(v, 22, 22, 0, NW);
    nv_fmac(v, NV_SUB, 23, 23, 22, -1, NW);
    nv_fmac(v, NV_MUL, 23, 23, 23, 3, NXYZ);
    nv_fmac(v, NV_SUB, 24, 0, 23, -1, NW);
    nv_fmac(v, NV_ADD, 24, 24, 23, -1, NXYZ);
    nv_fmac(v, NV_MUL, 24, 24, 24, 3, NX | NZ);
    nv_fmac(v, NV_MUL, 5, 0, 0, -1, NW);
    vi[11] = nv_ilw(d, 0, 1);
    vi[12] = 2;
    vi[11] = vi[12] & vi[11];
    if (vi[11] == vi[12]) {                        /* 0x08e: the fade */
        nv_fmac(v, NV_SUB, 25, 23, 4, 0, NW); mo = nv_mac(v); vi[11] = 0x10;
        vi[8] = vi[11] & mo;
        if (vi[8] != 0) {
            nv_div(v, v->vf[25][3], v->vf[4][0]);
            nv_fmac(v, NV_MUL, 5, 0, NV_Q, -1, NW);
            nv_fmac(v, NV_ADD, 5, 5, 0, -1, NW);
        }
        nv_fmac(v, NV_SUB, 25, 4, 23, 3, NZ); mo = nv_mac(v); vi[11] = 0x20;
        vi[8] = vi[11] & mo;
        if (vi[8] != 0) {
            nv_fmac(v, NV_SUB, 26, 0, 4, 2, NW);
            nv_fmac(v, NV_ADD, 26, 25, 26, 3, NZ);
            nv_div(v, v->vf[26][2], v->vf[26][3]);
            nv_fmac(v, NV_MUL, 5, 0, NV_Q, -1, NW);
        }
    }
    for (int k = 0; k < 4; k++) nv_lq(v, 9 + k, NXYZW, d, 10u + (u32)k);
    nv_fmac(v, NV_MUL, NV_ACC, 9, 24, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 10, 24, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 11, 24, 2, NXYZW);
    nv_fmac(v, NV_MADD, 24, 12, 0, 3, NXYZW);
    vi[1] = nv_ilw(d, 24, 0);
    vi[6] = nv_ilw(d, 23, 0);
L0ad:                                              /* a vertex of the strip */
    if ((int16_t)vi[1] <= 0) goto L054;
    if (!e4_ref) {
        pf42_vtx(v, d);
        goto L0f6;
    }
    vi[1] = (vi[1] - 1) & 0xFFFFu;
    vi[8] = nv_ilw(d, vi[6], 0);
    vi[9] = nv_ilw(d, 23, 1);
    vi[8] = (vi[8] + vi[9]) & 0xFFFFu;
    nv_lq(v, 25, NXYZW, d, vi[8]);
    nv_fmac(v, NV_ADD, 25, 25, 24, -1, NXYZ);
    vi[8] = nv_ilw(d, vi[6], 1);
    vi[9] = nv_ilw(d, 23, 2);
    vi[8] = (vi[8] + vi[9]) & 0xFFFFu;
    nv_lq(v, 26, NXYZW, d, vi[8]);
    nv_lq(v, 31, NXYZW, d, 6);
    nv_fmac(v, NV_MUL, 31, 31, 5, -1, NW);
    nv_fmac(v, NV_MUL, 26, 26, 31, -1, NXYZW);
    for (int k = 0; k < 4; k++) nv_lq(v, 9 + k, NXYZW, d, 14u + (u32)k);
    nv_fmac(v, NV_MUL, NV_ACC, 9, 25, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 10, 25, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 11, 25, 2, NXYZW);
    nv_fmac(v, NV_MADD, 27, 12, 0, 3, NXYZW);
    nv_div(v, v->vf[0][3], v->vf[27][3]);
    nv_fmac(v, NV_MUL, 27, 27, NV_Q, -1, NXYZ);
    nv_fmac(v, NV_SUB, 27, 27, 7, -1, NXY);
    v->ireg = 0x3B000000u;
    nv_fmac(v, NV_MUL, 27, 27, NV_I, -1, NXY);
    nv_fmac(v, NV_ADD, 27, 0, 0, 3, NZ);
    vi[8] = nv_ilw(d, vi[6], 2);
    vi[9] = nv_ilw(d, 23, 3);
    vi[8] = (vi[8] + vi[9]) & 0xFFFFu;
    nv_lq(v, 28, NXYZW, d, vi[8]);
    nv_fmac(v, NV_MUL, 28, 28, 7, 3, NXY);
    nv_fmac(v, NV_SUB, 27, 27, 28, -1, NX);
    nv_fmac(v, NV_ADD, 27, 27, 28, -1, NY);
    for (int k = 0; k < 4; k++) nv_lq(v, 9 + k, NXYZW, d, 14u + (u32)k);
    nv_fmac(v, NV_MUL, NV_ACC, 9, 25, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 10, 25, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 11, 25, 2, NXYZW);
    nv_fmac(v, NV_MADD, 25, 12, 0, 3, NXYZW);
    nv_div(v, v->vf[0][3], v->vf[25][3]);
    nv_fmac(v, NV_MUL, 25, 25, NV_Q, -1, NXYZ);
    nv_fmac(v, NV_ADD, 27, 0, 0, 3, NZ);
    nv_fmac(v, NV_MUL, 27, 27, NV_Q, -1, NXYZ);
    nv_lq(v, 25, NW, d, vi[6]);
    if (vi[4] != 0) {
        nv_lq(v, 25, NW, d, 1);
        vi[4] = (vi[4] - 1) & 0xFFFFu;
    }
    {
        u32 me2, me3;
        nv_fmac(v, NV_SUB, 0, 0, 25, -1, NXYZ); me2 = nv_mac(v); vi[11] = 0xe0;
        nv_fmac(v, NV_SUB, 0, 25, 6, -1, NXYZ); me3 = nv_mac(v);
        nv_ftoi(v, 25, 25, 4, NXYZ);
        vi[8] = vi[11] & me2;
        vi[8] = vi[8] & me3;
    }
    if (vi[8] != vi[11]) {
        vi[4] = 2;
        nv_lq(v, 25, NW, d, 1);
    }
    nv_minmax(v, 1, 26, 26, 0, 0, NXYZW); v->ireg = 0x437F0000u;
    nv_minmax(v, 0, 26, 26, NV_I, -1, NXYZW);
    nv_ftoi(v, 26, 26, 0, NXYZW);
    nv_sq(v, 27, NXYZW, d, vi[2]);
    nv_sq(v, 26, NXYZW, d, vi[2] + 1);
    nv_sq(v, 25, NXYZW, d, vi[2] + 2);
    vi[2] = (vi[2] + 3) & 0xFFFFu;
    vi[6] = (vi[6] + 1) & 0xFFFFu;
    vi[3] = (vi[3] - 1) & 0xFFFFu;
L0f6:
    if ((int16_t)vi[3] > 0) goto L0ad;
    vi[3] = 0xf;                                   /* 0x0f8: a full packet: kicked, the other buffer */
    vi[7] = 1;
    vi[7] = vi[14] & vi[7];
    if (vi[7] != 0) {
        vi[2] = 0x3cd;
        kick(vi[2] & 0x3FFu);
        vi[2] = 0x39f;
    } else {
        vi[2] = 0x39b;
        kick(vi[2] & 0x3FFu);
        vi[2] = 0x3d1;
    }
    vi[14] = (vi[14] + 1) & 0xFFFFu;
    vi[6] = (vi[6] - 2) & 0xFFFFu;
    vi[1] = (vi[1] + 2) & 0xFFFFu;
    goto L0ad;
L10b:                                              /* the last packet */
    vi[7] = 0xf;
    vi[7] = (vi[7] - vi[3]) & 0xFFFFu;
    vi[8] = nv_ilw(d, 1, 3);
    vi[8] = vi[7] | vi[8];
    vi[7] = 1;
    vi[7] = vi[14] & vi[7];
    vi[2] = vi[7] == 0 ? 0x39b : 0x3cd;
    nv_isw(d, vi[2] + 3, 0, vi[8]);
    kick(vi[2] & 0x3FFu);
    return 0x11d;
}

/* ================================================================== unit e1149e2d206fe36f (9c178391, e037e10a,
 * 26439ed8, 4ffb546f, 9663c23b, d8791430 ...) - sprites of a particle system: per particle (0.x, R seeded from 1.x)
 * a random direction (RNEXT x10 a lane, flags in 1.y: flat / upward), speed and spread (2, 10, 9), drift 5, an angle
 * wrapped and turned into (cos, sin) (0x1ee, 0x169), a frame chosen from a key table (0x1a1: 7.xy, 0.y), the four
 * corners from the frame's offsets (50 + 5k) rotated / scaled / projected (17-20) and box-tested against 8 (a corner
 * outside drops the sprite), its colour (5 limited by 8.w), UVs and the frame's tag word (210 + k); 30 sprites a packet
 * in two buffers (25.x / 26.x, header 21-23), the last one's tag at the end. Entry 0 only. */
static void pe11_wrap(NfxVu *v)                    /* 0x1ee: vf25.x into [0, 2pi) */
{
    u32 *vi = v->vi, m1ef, m1f0, m206;
    v->ireg = 0x40C90FDBu;
    nv_fmac(v, NV_SUB, 0, 25, NV_I, -1, NX); m1ef = nv_mac(v); vi[9] = 0x80;
    nv_fmac(v, NV_SUB, 0, 0, 25, -1, NX); m1f0 = nv_mac(v); v->ireg = 0x3E22F983u;
    nv_fmac(v, NV_MUL, 26, 25, NV_I, -1, NX); v->ireg = 0x40C90FDBu;
    vi[7] = vi[9] & m1ef;
    vi[8] = vi[9] & m1f0;
    nv_ftoi(v, 26, 26, 0, NX);
    if (vi[7] == 0) {                              /* 0x1fb: x >= 2pi */
        nv_itof(v, 26, 26, 0, NX); v->ireg = 0x40C90FDBu;
        nv_fmac(v, NV_MUL, 26, 26, NV_I, -1, NX);
        nv_fmac(v, NV_SUB, 25, 25, 26, -1, NX);
        return;
    }
    if (vi[8] != 0) return;                        /* in range */
    nv_fmac(v, NV_ADD, 0, 25, NV_I, -1, NX); m206 = nv_mac(v);   /* 0x206: x <= 0 */
    nv_itof(v, 26, 26, 0, NX); v->ireg = 0x40C90FDBu;
    vi[7] = vi[9] & m206;
    nv_fmac(v, NV_SUB, 26, 26, 0, 3, NX);
    if (vi[7] != vi[9]) {
        nv_fmac(v, NV_ADD, 25, 25, NV_I, -1, NX);
        return;
    }
    nv_fmac(v, NV_MUL, 26, 26, NV_I, -1, NX);
    nv_fmac(v, NV_SUB, 25, 25, 26, -1, NX);
}
static void pe11_sincos(NfxVu *v)                  /* 0x169: (cos, sin) of vf25.x into vf25.xy (by quadrant) */
{
    u32 *vi = v->vi, m16a, m176, m177, m179;
    v->ireg = 0x4096CBE4u;
    nv_fmac(v, NV_SUB, 0, 25, NV_I, -1, NX); m16a = nv_mac(v); vi[10] = 0x80;
    nv_fmac(v, NV_ADD, 26, 0, NV_I, -1, NZ); v->ireg = 0x40C90FDBu;
    nv_fmac(v, NV_ADD, 26, 0, NV_I, -1, NW); v->ireg = 0x3FC90FDBu;
    nv_fmac(v, NV_ADD, 26, 0, NV_I, -1, NX); v->ireg = 0x40490FDBu;
    nv_fmac(v, NV_ADD, 26, 0, NV_I, -1, NY); vi[7] = vi[10] & m16a;
    v->ireg = 0x40C90FDBu;
    nv_fmac(v, NV_SUB, 26, 26, 0, -1, NW);
    if (vi[7] == 0) nv_fmac(v, NV_SUB, 25, 25, NV_I, -1, NX);
    nv_fmac(v, NV_SUB, 0, 25, 0, 0, NX); m176 = nv_mac(v);
    nv_fmac(v, NV_SUB, 0, 25, 26, 0, NX); m177 = nv_mac(v);
    nv_fmac(v, NV_SUB, 0, 25, 26, 1, NX);
    nv_fmac(v, NV_SUB, 0, 25, 26, 2, NX); m179 = nv_mac(v);
    nv_fmac(v, NV_ADD, 27, 0, 25, 0, NXY); vi[7] = vi[10] & m176;
    nv_fmac(v, NV_ADD, 28, 0, 26, 0, NXY); vi[8] = vi[10] & m177;
    nv_fmac(v, NV_SUB, 29, 25, 26, -1, NX);
    vi[9] = vi[10] & m179;                         /* (0x17d: the branch's delay slot) */
    if (vi[7] != 0) nv_fmac(v, NV_ADD, 27, 27, 26, 0, NY);   /* 0x188 */
    else {
        nv_fmac(v, NV_SUB, 29, 27, 26, 2, NY);
        if (vi[8] != 0) nv_fmac(v, NV_SUB, 27, 28, 27, -1, NY);   /* 0x187 */
        else {
            nv_fmac(v, NV_SUB, 27, 26, 29, -1, NX);
            if (vi[9] != 0) nv_fmac(v, NV_SUB, 27, 28, 25, 0, NY);   /* 0x185 */
            else nv_fmac(v, NV_ADD, 27, 0, 29, -1, NY);               /* 0x183 */
        }
    }
    nv_fmac(v, NV_MUL, 29, 27, 27, -1, NXY);
    nv_fmac(v, NV_MUL, NV_ACC, 27, 0, 3, NXY);
    nv_fmac(v, NV_MUL, 25, 29, 27, -1, NXY);
    nv_fmac(v, NV_MUL, 28, 25, 29, -1, NXY); v->ireg = 0xBE2AAAA4u;
    nv_fmac(v, NV_MADD, NV_ACC, 25, NV_I, -1, NXY);
    nv_fmac(v, NV_MUL, 25, 28, 29, -1, NXY); v->ireg = 0x3C08873Eu;
    nv_fmac(v, NV_MADD, NV_ACC, 28, NV_I, -1, NXY);
    nv_fmac(v, NV_MUL, 28, 25, 29, -1, NXY); v->ireg = 0xB94FB21Fu;
    nv_fmac(v, NV_MADD, NV_ACC, 25, NV_I, -1, NXY);
    v->ireg = 0x362E9C14u;
    nv_fmac(v, NV_MADD, 25, 28, NV_I, -1, NXY);
}
static void pe11_key(NfxVu *v, uint8_t *d)         /* 0x1a1: the frame (vi08) from the key table */
{
    u32 *vi = v->vi, m1a1;
    nv_fmac(v, NV_SUB, 0, 25, 25, 1, NX); m1a1 = nv_mac(v); vi[7] = 1;
    vi[11] = 0xe0;
    int one = vi[9] == vi[7];
    v->ireg = 0x3F000000u;
    if (one) { vi[8] = 0; return; }                /* 0x1ec */
    vi[11] = vi[11] & m1a1;
    int z = vi[11] == 0;
    vi[7] = 0xd2;
    if (z) {                                       /* 0x1ca */
        int z10 = vi[10] == 0;
        v->ireg = 0x3F000000u;
        if (!z10) {
            if (vi[8] == 0) { vi[8] = (vi[9] - 1) & 0xFFFFu; return; }   /* 0x1d2 */
            vi[7] = (vi[7] + vi[8]) & 0xFFFFu;
            vi[7] = (vi[7] - 1) & 0xFFFFu;
            vi[8] = nv_ilw(d, vi[7], 0);
            return;
        }
        nv_div(v, v->vf[25][0], v->vf[25][1]);     /* 0x1d4 */
        nv_fmac(v, NV_ADD, 26, 0, NV_Q, -1, NX);
        nv_ftoi(v, 26, 26, 0, NX);
        nv_itof(v, 26, 26, 0, NX);
        nv_fmac(v, NV_MUL, 26, 26, 25, 1, NX);
        nv_fmac(v, NV_SUB, 25, 25, 26, -1, NX);
    }
    if (vi[8] == 0) {                              /* 0x1a8 */
        nv_div(v, v->vf[25][0], v->vf[25][2]);
        nv_fmac(v, NV_ADD, 25, 0, NV_Q, -1, NY);
        nv_ftoi(v, 25, 25, 0, NY);
        vi[8] = v->vf[25][1] & 0xFFFFu;
        return;
    }
    nv_ftoi(v, 25, 25, 0, NX); vi[9] = 0;          /* 0x1ba */
    vi[10] = v->vf[25][0] & 0xFFFFu;
    do {
        vi[9] = nv_ilw(d, vi[7], 1);
        vi[10] = (vi[10] - vi[9]) & 0xFFFFu;
        vi[7] = (vi[7] + 1) & 0xFFFFu;
    } while ((int16_t)vi[10] >= 0);
    vi[7] = (vi[7] - 1) & 0xFFFFu;
    vi[8] = nv_ilw(d, vi[7], 0);
}
/* the fast form of a particle (0x03f .. 0x145; the same results): the arithmetic on floats, each part's registers
   written once with the values their last writers leave */
static inline u32 pe11_rnn(NfxVu *v, int n) { u32 r = v->r; for (int k = 0; k < n; k++) r = p5f_rn(r); v->r = r; return r; }
static inline void pe11_macf(NfxVu *v, int mask, float x, float y, float z, float w)
{
    v->mlast[0] = nv_fb(x); v->mlast[1] = nv_fb(y); v->mlast[2] = nv_fb(z); v->mlast[3] = nv_fb(w);
    v->mmask = (u32)mask;
    v->mset = 1;
}
static void pe11_dir(NfxVu *restrict v, uint8_t *restrict d)   /* 0x03f .. 0x092 */
{
    u32 *vi = v->vi;
    const u32 *m9 = nv_m(d, 9), *m2 = nv_m(d, 2), *m10 = nv_m(d, 10), *m5 = nv_m(d, 5);
    u32 rx = pe11_rnn(v, 10), ry = pe11_rnn(v, 10), rz = pe11_rnn(v, 10);
    float d24[3] = {nv_uf(rx) - nv_c(m9[0]), nv_uf(ry) - nv_c(m9[1]), nv_uf(rz) - nv_c(m9[2])};
    u32 m1y = nv_ilw(d, 1, 1);
    if (m1y & 4) d24[1] = 0.0f + 0.0f;
    vi[7] = m1y;
    vi[8] = m1y & 2;
    if (vi[8]) d24[1] = nv_uf(nv_fb(d24[1]) & 0x7FFFFFFFu);
    float s25[3], aw;
    for (int l = 0; l < 3; l++) s25[l] = d24[l] * d24[l];
    aw = 1.0f * s25[0];
    aw = aw + 1.0f * s25[1];
    float w25 = aw + 1.0f * s25[2];
    nv_sqrt(v, nv_fb(w25));
    float x25 = 0.0f + nv_uf(v->q);
    nv_div(v, 0x3F800000u, nv_fb(x25));
    float q = nv_uf(v->q), v23[3], v24[3], v25[3];
    for (int l = 0; l < 3; l++) v23[l] = d24[l] * q;
    u32 r27 = pe11_rnn(v, 5);
    float z27 = nv_uf(r27) - 1.0f;
    float z26 = nv_c(m2[2]) * z27;
    float y26 = nv_c(m2[1]) + z26;
    for (int l = 0; l < 3; l++) v24[l] = v23[l] * y26;
    u32 r26 = pe11_rnn(v, 5);
    float y26b = nv_uf(r26) - 1.0f;
    float y25 = nv_c(m10[1]) * y26b;
    float x25b = nv_c(m10[0]) + y25;
    float c9w = nv_c(m9[3]), c1x = nv_c(v->vf[1][0]);
    for (int l = 0; l < 3; l++) {
        v23[l] = v23[l] * x25b;
        v23[l] = v23[l] * c9w;
        v25[l] = v23[l] * c1x;
        v24[l] = v24[l] + v25[l];
        v24[l] = v24[l] + nv_c(v->vf[22][l]);
    }
    u32 r26b = pe11_rnn(v, 1);
    float y26c = nv_uf(r26b) - 1.0f;
    float y25b = nv_c(m5[1]) * y26c;
    float x25c = nv_c(m5[0]) + y25b;
    for (int l = 0; l < 3; l++) { v->vf[23][l] = nv_fb(v23[l]); v->vf[24][l] = nv_fb(v24[l]); }
    v->vf[25][0] = nv_fb(x25c); v->vf[25][1] = nv_fb(y25b); v->vf[25][2] = nv_fb(v25[2]); v->vf[25][3] = m9[3];
    v->vf[26][0] = m2[0]; v->vf[26][1] = nv_fb(y26c); v->vf[26][2] = nv_fb(z26); v->vf[26][3] = m2[3];
    v->vf[27][2] = nv_fb(z27);
    v->acc[3] = nv_fb(aw);
    pe11_macf(v, NX, x25c, 0, 0, 0);
}
static void pe11_corners(NfxVu *restrict v, uint8_t *restrict d, int *out)   /* 0x097 .. 0x0a6, 0x0ac .. 0x11e */
{
    /* (0x097 .. 0x0a6 is done by the caller in the generic form; this is 0x0af .. 0x11e) */
    u32 *vi = v->vi;
    float a20[2], a21[2];
    a20[0] = nv_c(v->vf[20][0]); a20[1] = nv_c(v->vf[20][1]);
    a21[0] = nv_c(v->vf[21][0]); a21[1] = nv_c(v->vf[21][1]);
    float f26[3], f27[2];
    f26[0] = 0.0f + a20[0]; f26[1] = 0.0f + a20[1];
    f27[0] = 0.0f + a21[0]; f27[1] = 0.0f + a21[1];
    const u32 *m5 = nv_m(d, 5);
    u32 r31 = pe11_rnn(v, 1);
    float w31 = nv_uf(r31) - 1.0f;
    float w30 = nv_c(m5[3]) * w31;
    f26[2] = nv_c(m5[2]) + w30;
    float p25[3];
    for (int l = 0; l < 3; l++) p25[l] = 0.0f + nv_c(v->vf[24][l]);
    float M[4][4], t25[4], acc[4];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(nv_m(d, 13u + (u32)j)[l]);
    for (int l = 0; l < 4; l++) {
        float a = M[0][l] * p25[0];
        a = a + M[1][l] * p25[1];
        a = a + M[2][l] * p25[2];
        t25[l] = a + M[3][l];
    }
    float c[4][3];
    for (int k = 0; k < 4; k++) {
        const u32 *o = nv_m(d, 50 + vi[7] + (u32)k);
        float ox = nv_c(o[0]), oy = nv_c(o[1]);
        float rx = f26[0] * ox, ry = f26[1] * ox;
        rx = rx + f27[0] * oy;
        ry = ry + f27[1] * oy;
        acc[0] = f26[0] * ox; acc[1] = f26[1] * ox;   /* (ACC.xy after the last corner's MULA) */
        rx = rx * f26[2];
        ry = ry * f26[2];
        c[k][0] = rx + t25[0];
        c[k][1] = ry + t25[1];
        c[k][2] = 0.0f + t25[2];
    }
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(nv_m(d, 17u + (u32)j)[l]);
    vi[11] = 0xe0;
    /* the registers so far */
    v->vf[26][0] = nv_fb(f26[0]); v->vf[26][1] = nv_fb(f26[1]); v->vf[26][2] = nv_fb(f26[2]);
    v->vf[27][0] = nv_fb(f27[0]); v->vf[27][1] = nv_fb(f27[1]);
    v->vf[30][2] = m5[2]; v->vf[30][3] = nv_fb(w30);
    v->vf[31][3] = nv_fb(w31);
    for (int l = 0; l < 4; l++) v->vf[25][l] = nv_fb(t25[l]);
    for (int k = 0; k < 4; k++) {
        v->vf[28 + k][0] = nv_fb(c[k][0]); v->vf[28 + k][1] = nv_fb(c[k][1]); v->vf[28 + k][2] = nv_fb(c[k][2]);
    }
    for (int j = 0; j < 4; j++) memcpy(v->vf[9 + j], nv_m(d, 17u + (u32)j), 16);
    for (int k = 0; k < 4; k++) {
        float t[4];
        for (int l = 0; l < 4; l++) {
            float a = M[0][l] * c[k][0];
            a = a + M[1][l] * c[k][1];
            a = a + M[2][l] * c[k][2];
            acc[l] = a;
            t[l] = a + M[3][l];
        }
        nv_div(v, 0x3F800000u, nv_fb(t[3]));
        float q = nv_uf(v->q);
        for (int l = 0; l < 3; l++) t[l] = t[l] * q;
        u32 m1 = 0, m2 = 0;
        float s2[3];
        for (int l = 0; l < 3; l++) {
            m1 |= (nv_fb(0.0f - t[l]) >> 31) << (7 - l);
            s2[l] = t[l] - nv_c(v->vf[6][l]);
            m2 |= (nv_fb(s2[l]) >> 31) << (7 - l);
        }
        u32 *R = v->vf[28 + k];
        R[0] = nv_ftoi1(nv_fb(t[0]), 4); R[1] = nv_ftoi1(nv_fb(t[1]), 4); R[2] = nv_ftoi1(nv_fb(t[2]), 4);
        R[3] = nv_fb(t[3]);
        for (int l = 0; l < 4; l++) v->acc[l] = nv_fb(acc[l]);
        pe11_macf(v, NXYZ, s2[0], s2[1], s2[2], 0);
        vi[8] = vi[11] & m1;
        vi[8] = vi[8] & m2;
        if (vi[11] != vi[8]) { *out = 1; return; }
    }
    *out = 0;
}

static void pe11_wrap_f(NfxVu *v)                  /* 0x1ee, the fast form */
{
    u32 *vi = v->vi;
    float x = nv_c(v->vf[25][0]);
    const float tp = nv_uf(0x40C90FDBu);
    float s1 = x - tp, s2 = 0.0f - x;
    float m26 = x * nv_uf(0x3E22F983u);
    v->ireg = 0x40C90FDBu;
    vi[9] = 0x80;
    vi[7] = (nv_fb(s1) >> 31) << 7;
    vi[8] = (nv_fb(s2) >> 31) << 7;
    u32 i26 = nv_ftoi1(nv_fb(m26), 0);
    if (vi[7] == 0) {
        float f = (float)(int32_t)i26;
        f = f * tp;
        x = x - f;
        v->vf[26][0] = nv_fb(f); v->vf[25][0] = nv_fb(x);
        pe11_macf(v, NX, x, 0, 0, 0);
        return;
    }
    if (vi[8] != 0) { v->vf[26][0] = i26; pe11_macf(v, NX, m26, 0, 0, 0); return; }
    float s3 = x + tp;
    float f = (float)(int32_t)i26;
    vi[7] = vi[9] & ((nv_fb(s3) >> 31) << 7);
    f = f - 1.0f;
    if (vi[7] != vi[9]) {
        x = x + tp;
        v->vf[26][0] = nv_fb(f); v->vf[25][0] = nv_fb(x);
        pe11_macf(v, NX, x, 0, 0, 0);
        return;
    }
    f = f * tp;
    x = x - f;
    v->vf[26][0] = nv_fb(f); v->vf[25][0] = nv_fb(x);
    pe11_macf(v, NX, x, 0, 0, 0);
}
static void pe11_sincos_f(NfxVu *v)                /* 0x169, the fast form */
{
    u32 *vi = v->vi;
    float x = nv_c(v->vf[25][0]);
    const float k3h = nv_uf(0x4096CBE4u), tp = nv_uf(0x40C90FDBu), hp = nv_uf(0x3FC90FDBu), pi = nv_uf(0x40490FDBu);
    float s = x - k3h;
    vi[10] = 0x80;
    float c26[4];
    c26[2] = 0.0f + k3h;
    c26[3] = 1.0f + tp;                            /* (ADDi.w with VF00: its w is 1) */
    c26[0] = 0.0f + hp;
    c26[1] = 0.0f + pi;
    vi[7] = vi[10] & ((nv_fb(s) >> 31) << 7);
    c26[3] = c26[3] - 1.0f;
    if (vi[7] == 0) x = x - tp;
    u32 m176 = (nv_fb(x - 0.0f) >> 31) << 7, m177 = (nv_fb(x - c26[0]) >> 31) << 7;
    u32 m179 = (nv_fb(x - c26[2]) >> 31) << 7;
    float a27[2] = {0.0f + x, 0.0f + x}, a28[2] = {0.0f + c26[0], 0.0f + c26[0]}, a29[2];
    u32 r29y = v->vf[29][1];
    vi[7] = vi[10] & m176;
    vi[8] = vi[10] & m177;
    a29[0] = x - c26[0];
    vi[9] = vi[10] & m179;
    int y29 = 0;
    if (vi[7] != 0) a27[1] = a27[1] + c26[0];
    else {
        a29[1] = a27[1] - c26[2]; y29 = 1;
        if (vi[8] != 0) a27[1] = a28[1] - a27[1];
        else {
            a27[0] = c26[0] - a29[0];
            if (vi[9] != 0) a27[1] = a28[1] - x;
            else a27[1] = 0.0f + a29[1];
        }
    }
    (void)r29y; (void)y29;
    float p29[2], p25[2], p28[2], ac[2];
    for (int l = 0; l < 2; l++) {
        p29[l] = a27[l] * a27[l];
        ac[l] = a27[l] * 1.0f;
        p25[l] = p29[l] * a27[l];
        p28[l] = p25[l] * p29[l];
        ac[l] = ac[l] + p25[l] * nv_uf(0xBE2AAAA4u);
        p25[l] = p28[l] * p29[l];
        ac[l] = ac[l] + p28[l] * nv_uf(0x3C08873Eu);
        p28[l] = p25[l] * p29[l];
        ac[l] = ac[l] + p25[l] * nv_uf(0xB94FB21Fu);
        p25[l] = ac[l] + p28[l] * nv_uf(0x362E9C14u);
    }
    v->ireg = 0x362E9C14u;
    for (int l = 0; l < 4; l++) v->vf[26][l] = nv_fb(c26[l]);
    for (int l = 0; l < 2; l++) {
        v->vf[27][l] = nv_fb(a27[l]);
        v->vf[28][l] = nv_fb(p28[l]);
        v->vf[29][l] = nv_fb(p29[l]);
        v->vf[25][l] = nv_fb(p25[l]);
        v->acc[l] = nv_fb(ac[l]);
    }
    pe11_macf(v, NXY, p25[0], p25[1], 0, 0);
}
static void pe11_store(NfxVu *restrict v, uint8_t *restrict d)   /* 0x120 .. 0x145, the fast form */
{
    u32 *vi = v->vi;
    const u32 w1 = nv_m(d, 1)[3];
    v->vf[28][3] = w1; v->vf[29][3] = w1; v->vf[30][3] = 0x3F800000u; v->vf[31][3] = 0x3F800000u;
    memcpy(nv_m(d, vi[2] + 3), v->vf[28], 16);
    memcpy(nv_m(d, vi[2] + 5), v->vf[29], 16);
    memcpy(nv_m(d, vi[2] + 7), v->vf[30], 16);
    memcpy(nv_m(d, vi[2] + 9), v->vf[31], 16);
    for (int l = 0; l < 4; l++) v->vf[26][l] = nv_ftoi1(vu0_max(vu0_mini(v->vf[5][l], v->vf[6][3]), 0u), 0);
    memcpy(nv_m(d, vi[2] + 2), v->vf[26], 16);
    static const u32 at[4] = {1, 4, 6, 8};
    for (int k = 0; k < 4; k++) {
        u32 *R = v->vf[28 + k];
        memcpy(R, nv_m(d, 50 + vi[7] + (u32)k), 16);
        float z = nv_c(R[2]), w = nv_c(R[3]);
        R[0] = nv_fb(0.0f + z);
        R[1] = nv_fb(0.0f + w);
        R[2] = nv_fb(0.0f + 1.0f);
    }
    for (int k = 0; k < 4; k++) memcpy(nv_m(d, vi[2] + at[k]), v->vf[28 + k], 16);
    vi[7] = (vi[7] + 4) & 0xFFFFu;
    vi[8] = nv_ilw(d, 50 + vi[7], 0);
    const u32 *T = nv_m(d, 210 + vi[8]);
    v->vf[25][2] = T[2]; v->vf[25][3] = T[3];
    float x = 0.0f + nv_c(T[2]), y = 0.0f + nv_c(T[3]);
    v->vf[25][0] = nv_fb(x); v->vf[25][1] = nv_fb(y);
    memcpy(nv_m(d, vi[2]), v->vf[25], 16);
    pe11_macf(v, NY, 0, y, 0, 0);
}

static int pe11_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    if (pc != 0) return -1;
    vi[1] = nv_ilw(d, 0, 0);
    nv_lq(v, 1, NW, d, 2);
    vi[7] = 0xfd;
    vi[8] = 0x280;
    nv_isw(d, 25, 0, vi[7]);
    nv_isw(d, 26, 0, vi[8]);
    nv_lq(v, 5, NXYZW, d, 6);
    nv_itof(v, 5, 5, 0, NXYZW);
    nv_lq(v, 6, NXYZW, d, 8);
    nv_lq(v, 1, NXYZ, d, 2);
    nv_lq(v, 2, NXYZW, d, 3);
    nv_lq(v, 3, NXYZW, d, 4);
    nv_lq(v, 25, NW, d, 4);
    nv_fmac(v, NV_MUL, 1, 1, 25, 3, NX);
    nv_lq(v, 25, NXYZW, d, 11);
    nv_fmac(v, NV_SUB, 25, 25, 25, 3, NY);
    nv_fmac(v, NV_MUL, 26, 1, 1, -1, NX);
    nv_fmac(v, NV_MUL, 22, 25, 26, 0, NXYZ);
    vi[7] = 0x4000;
    vi[7] = (vi[7] + vi[7]) & 0xFFFFu;
    vi[8] = 0x1e;
    vi[7] |= vi[8];
    nv_isw(d, 23, 0, vi[7]);
    nv_lq(v, 25, NXYZW, d, 21);
    nv_lq(v, 26, NXYZW, d, 22);
    nv_lq(v, 27, NXYZW, d, 23);
    nv_sq(v, 25, NXYZW, d, 250); nv_sq(v, 26, NXYZW, d, 251); nv_sq(v, 27, NXYZW, d, 252);
    nv_sq(v, 25, NXYZW, d, 637); nv_sq(v, 26, NXYZW, d, 638); nv_sq(v, 27, NXYZW, d, 639);
    vi[2] = 0xfd;
    vi[2] = nv_ilw(d, 25, 0);
    vi[3] = 0x1e;
    vi[14] = 0;
    nv_lq(v, 31, NX, d, 1);
    nv_rinit(v, v->vf[31][0]);
    nv_lq(v, 25, NY, d, 4);
    vi[7] = nv_ilw(d, 7, 0);
    nv_fmac(v, NV_ADD, 3, 0, 25, 1, NY);
    nv_lq(v, 25, NY, d, 7);
    if (vi[7] == 0) {
        nv_itof(v, 25, 25, 0, NY); nv_lq(v, 26, NZ, d, 4);
        nv_fmac(v, NV_MUL, 26, 26, 25, 1, NZ);
        nv_fmac(v, NV_ADD, 3, 0, 26, 2, NY);
    }
L03a:                                              /* a particle */
    if ((int16_t)vi[1] <= 0) goto L156;
    vi[1] = (vi[1] - 1) & 0xFFFFu;
    if (!e4_ref) { pe11_dir(v, d); goto L093; }
    nv_lq(v, 25, NXYZ, d, 9);
    for (int k = 0; k < 10; k++) nv_rnext(v, 24, NX);
    for (int k = 0; k < 10; k++) nv_rnext(v, 24, NY);
    for (int k = 0; k < 10; k++) nv_rnext(v, 24, NZ);
    nv_fmac(v, NV_SUB, 24, 24, 25, -1, NXYZ);
    vi[7] = nv_ilw(d, 1, 1);
    vi[8] = 4;
    vi[7] &= vi[8];
    if (vi[7] != 0) nv_fmac(v, NV_ADD, 24, 0, 0, -1, NY);
    vi[7] = nv_ilw(d, 1, 1);
    vi[8] = 2;
    vi[8] = vi[7] & vi[8];
    if (vi[8] != 0) nv_abs(v, 24, 24, NY);
    nv_fmac(v, NV_MUL, 25, 24, 24, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 0, 25, 0, NW);
    nv_fmac(v, NV_MADD, NV_ACC, 0, 25, 1, NW);
    nv_fmac(v, NV_MADD, 25, 0, 25, 2, NW);
    nv_sqrt(v, v->vf[25][3]);
    nv_fmac(v, NV_ADD, 25, 0, NV_Q, -1, NX);
    nv_div(v, v->vf[0][3], v->vf[25][0]);
    nv_fmac(v, NV_MUL, 23, 24, NV_Q, -1, NXYZ);
    nv_lq(v, 26, NXYZW, d, 2);
    for (int k = 0; k < 5; k++) nv_rnext(v, 27, NZ);
    nv_fmac(v, NV_SUB, 27, 27, 0, 3, NZ);
    nv_fmac(v, NV_MUL, 26, 26, 27, -1, NZ);
    nv_fmac(v, NV_ADD, 26, 26, 26, 2, NY);
    nv_fmac(v, NV_MUL, 24, 23, 26, 1, NXYZ);
    nv_lq(v, 25, NXYZW, d, 10);
    for (int k = 0; k < 5; k++) nv_rnext(v, 26, NY);
    nv_fmac(v, NV_SUB, 26, 26, 0, 3, NY);
    nv_fmac(v, NV_MUL, 25, 25, 26, -1, NY);
    nv_fmac(v, NV_ADD, 25, 25, 25, 1, NX);
    nv_fmac(v, NV_MUL, 23, 23, 25, 0, NXYZ);
    nv_lq(v, 25, NW, d, 9);
    nv_fmac(v, NV_MUL, 23, 23, 25, 3, NXYZ);
    nv_fmac(v, NV_MUL, 25, 23, 1, 0, NXYZ);
    nv_fmac(v, NV_ADD, 24, 24, 25, -1, NXYZ);
    nv_fmac(v, NV_ADD, 24, 24, 22, -1, NXYZ);
    nv_lq(v, 25, NXY, d, 5);
    nv_rnext(v, 26, NY);
    nv_fmac(v, NV_SUB, 26, 26, 0, 3, NY);
    nv_fmac(v, NV_MUL, 25, 25, 26, -1, NY);
    nv_fmac(v, NV_ADD, 25, 25, 25, 1, NX);
L093:
    vi[15] = 0x95;
    if (e4_ref) pe11_wrap(v); else pe11_wrap_f(v);
    vi[15] = 0x97;
    if (e4_ref) pe11_sincos(v); else pe11_sincos_f(v);
    nv_fmac(v, NV_ADD, 21, 0, 25, -1, NXY);
    nv_fmac(v, NV_ADD, 20, 0, 25, 1, NX);
    nv_fmac(v, NV_ADD, 20, 0, 25, 0, NY); v->ireg = 0xBF800000u;
    nv_fmac(v, NV_MUL, 21, 21, NV_I, -1, NX);
    nv_lq(v, 25, NW, d, 3);
    nv_lq(v, 25, NX, d, 4);
    for (int k = 0; k < 5; k++) nv_rnext(v, 25, NZ);
    nv_fmac(v, NV_SUB, 25, 25, 0, 3, NZ);
    nv_fmac(v, NV_MUL, 25, 25, 25, 2, NW);
    nv_fmac(v, NV_ADD, 25, 25, 25, 3, NX);
    nv_fmac(v, NV_ADD, 25, 0, 3, -1, NY | NZ);
    vi[8] = nv_ilw(d, 7, 0);
    vi[9] = nv_ilw(d, 7, 1);
    vi[10] = nv_ilw(d, 0, 1);
    vi[15] = 0xac;
    pe11_key(v, d);
    vi[7] = (vi[8] + vi[8]) & 0xFFFFu;
    vi[7] = (vi[7] + vi[7]) & 0xFFFFu;
    vi[7] = (vi[7] + vi[8]) & 0xFFFFu;
    if (!e4_ref) {
        int out;
        pe11_corners(v, d, &out);
        if (out) goto L03a;
        goto L120;
    }
    nv_fmac(v, NV_ADD, 26, 0, 20, -1, NXY);
    nv_fmac(v, NV_ADD, 27, 0, 21, -1, NXY);
    nv_lq(v, 30, NZ | NW, d, 5);
    nv_rnext(v, 31, NW);
    nv_fmac(v, NV_SUB, 31, 31, 0, -1, NW);
    nv_fmac(v, NV_MUL, 30, 30, 31, -1, NW);
    nv_fmac(v, NV_ADD, 26, 30, 30, 3, NZ);
    nv_fmac(v, NV_ADD, 25, 0, 24, -1, NXYZ);
    for (int k = 0; k < 4; k++) nv_lq(v, 9 + k, NXYZW, d, 13u + (u32)k);
    nv_fmac(v, NV_MUL, NV_ACC, 9, 25, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 10, 25, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 11, 25, 2, NXYZW);
    nv_fmac(v, NV_MADD, 25, 12, 0, 3, NXYZW);
    for (int k = 0; k < 4; k++) nv_move(v, 28 + k, 0, NXYZ);
    for (int k = 0; k < 4; k++) nv_lq(v, 28 + k, NXY, d, 50 + vi[7] + (u32)k);
    for (int k = 0; k < 4; k++) {
        nv_fmac(v, NV_MUL, NV_ACC, 26, 28 + k, 0, NXY);
        nv_fmac(v, NV_MADD, 28 + k, 27, 28 + k, 1, NXY);
    }
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_MUL, 28 + k, 28 + k, 26, 2, NXY);
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 28 + k, 28 + k, 25, -1, NXYZ);
    for (int k = 0; k < 4; k++) nv_lq(v, 9 + k, NXYZW, d, 17u + (u32)k);
    vi[11] = 0xe0;
    for (int k = 0; k < 4; k++) {                  /* 0x0dc: the corners to the screen, the box */
        int r = 28 + k;
        u32 m1, m2;
        nv_fmac(v, NV_MUL, NV_ACC, 9, r, 0, NXYZW);
        nv_fmac(v, NV_MADD, NV_ACC, 10, r, 1, NXYZW);
        nv_fmac(v, NV_MADD, NV_ACC, 11, r, 2, NXYZW);
        nv_fmac(v, NV_MADD, r, 12, 0, 3, NXYZW);
        nv_div(v, v->vf[0][3], v->vf[r][3]);
        nv_fmac(v, NV_MUL, r, r, NV_Q, -1, NXYZ);
        nv_fmac(v, NV_SUB, 0, 0, r, -1, NXYZ); m1 = nv_mac(v);
        nv_fmac(v, NV_SUB, 0, r, 6, -1, NXYZ); m2 = nv_mac(v);
        nv_ftoi(v, r, r, 4, NXYZ);
        vi[8] = vi[11] & m1;
        vi[8] = vi[8] & m2;
        if (vi[11] != vi[8]) goto L03a;
    }
L120:
    if (!e4_ref) { pe11_store(v, d); goto L146; }
    nv_lq(v, 28, NW, d, 1);
    nv_lq(v, 29, NW, d, 1);
    v->vf[30][3] = 0x3F800000u;
    v->vf[31][3] = 0x3F800000u;
    nv_sq(v, 28, NXYZW, d, vi[2] + 3);
    nv_sq(v, 29, NXYZW, d, vi[2] + 5);
    nv_sq(v, 30, NXYZW, d, vi[2] + 7);
    nv_sq(v, 31, NXYZW, d, vi[2] + 9);
    nv_minmax(v, 0, 26, 5, 6, 3, NXYZW);
    nv_minmax(v, 1, 26, 26, 0, 0, NXYZW);
    nv_ftoi(v, 26, 26, 0, NXYZW);
    nv_sq(v, 26, NXYZW, d, vi[2] + 2);
    for (int k = 0; k < 4; k++) nv_lq(v, 28 + k, NXYZW, d, 50 + vi[7] + (u32)k);
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 28 + k, 0, 28 + k, 2, NX);
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 28 + k, 0, 28 + k, 3, NY);
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 28 + k, 0, 0, 3, NZ);
    nv_sq(v, 28, NXYZW, d, vi[2] + 1);
    nv_sq(v, 29, NXYZW, d, vi[2] + 4);
    nv_sq(v, 30, NXYZW, d, vi[2] + 6);
    nv_sq(v, 31, NXYZW, d, vi[2] + 8);
    vi[7] = (vi[7] + 4) & 0xFFFFu;
    vi[8] = nv_ilw(d, 50 + vi[7], 0);
    nv_lq(v, 25, NZ | NW, d, 210 + vi[8]);
    nv_fmac(v, NV_ADD, 25, 0, 25, 2, NX);
    nv_fmac(v, NV_ADD, 25, 0, 25, 3, NY);
    nv_sq(v, 25, NXYZW, d, vi[2]);
L146:
    vi[2] = (vi[2] + 10) & 0xFFFFu;
    vi[3] = (vi[3] - 1) & 0xFFFFu;
    if (vi[3] != 0) goto L03a;
    vi[3] = 0x1e;                                  /* 0x14b: a full packet */
    vi[2] = nv_ilw(d, 25, 0);
    vi[2] = (vi[2] - 3) & 0xFFFFu;
    kick(vi[2] & 0x3FFu);
    vi[7] = nv_ilw(d, 25, 0);
    vi[2] = nv_ilw(d, 26, 0);
    nv_isw(d, 25, 0, vi[2]);
    nv_isw(d, 26, 0, vi[7]);
    goto L03a;
L156:                                              /* the last packet */
    vi[7] = 0x1e;
    vi[7] = (vi[7] - vi[3]) & 0xFFFFu;
    {
        int z = vi[7] == 0;
        vi[8] = 0x4000;
        if (z) return 0x169;
    }
    vi[8] = (vi[8] + vi[8]) & 0xFFFFu;
    vi[8] |= vi[7];
    vi[3] = 0x1e;
    vi[2] = nv_ilw(d, 25, 0);
    vi[2] = (vi[2] - 3) & 0xFFFFu;
    vi[3] = (vi[2] + 2) & 0xFFFFu;
    nv_isw(d, vi[3], 0, vi[8]);
    kick(vi[2] & 0x3FFu);
    return 0x169;
}

/* ================================================================== unit 06426683d73ce055 (211b8aa9, 2e86f184,
 * a16670dd ...) - ten 2D vertices a call (offsets 3.., UV 13.., colour alpha 35..) rotated by an angle (30-34: centre,
 * scale, UV rect; the angle helpers are 0x0c40's), each with a sign test (the box test reads the MAC of 0x027: the
 * pipeline's stalls put it there); a vertex failing it ends the program (MSCNT continues at 0x1d0). Packet at 0x200
 * (tag 0, header kicked from 0x2d). */
static int p064_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    if (pc == 0x3a) goto L03a;
    if (pc != 0) return -1;
    vi[10] = 0x2d;
    kick(vi[10] & 0x3FFu);
    nv_lq(v, 25, NXYZW, d, 0);
    nv_lq(v, 1, NXYZW, d, 1);
    nv_lq(v, 2, NXYZW, d, 2);
    nv_sq(v, 25, NXYZW, d, 512);
    vi[1] = 0x200;
    vi[2] = (vi[1] + 1) & 0xFFFFu;
    for (int k = 0; k < 5; k++) nv_lq(v, 10 + k, NXYZW, d, 30u + (u32)k);
    nv_fmac(v, NV_MUL, 11, 11, 12, 0, NZ);
    nv_fmac(v, NV_MUL, 11, 11, 12, 1, NW);
    nv_fmac(v, NV_SUB, 14, 14, 14, 0, NZ);
    nv_fmac(v, NV_SUB, 14, 14, 14, 1, NW);
    nv_fmac(v, NV_MUL, 14, 14, 13, 0, NZ);
    nv_fmac(v, NV_MUL, 14, 14, 13, 1, NW);
    nv_fmac(v, NV_ADD, 25, 0, 12, 3, NX);
    vi[15] = 0x16;
    if (e4_ref) p0c4_anorm(v); else lib_anorm_f(v);
    vi[15] = 0x18;
    if (e4_ref) p0c4_sincos(v); else lib_sincos_f(v);
    nv_fmac(v, NV_ADD, 27, 0, 26, 1, NX);
    nv_fmac(v, NV_ADD, 27, 0, 26, 0, NY);
    nv_fmac(v, NV_SUB, 28, 0, 26, -1, NX);
    nv_fmac(v, NV_ADD, 28, 0, 26, -1, NY);
    vi[5] = 0xa;
    vi[4] = 0;
    do {                                           /* 0x01e: a vertex */
        u32 m27;
        vi[5] = (vi[5] - 1) & 0xFFFFu;
        nv_lq(v, 20, NXYZW, d, 3 + vi[4]);
        nv_lq(v, 21, NXYZW, d, 13 + vi[4]);
        nv_fmac(v, NV_ADD, 20, 20, 10, 0, NZ);
        nv_fmac(v, NV_MUL, 20, 20, 11, 2, NX);
        nv_fmac(v, NV_MUL, 20, 20, 11, 3, NY);
        nv_fmac(v, NV_MUL, NV_ACC, 27, 20, 0, NXY);
        nv_fmac(v, NV_MADD, 20, 28, 20, 1, NXY);
        nv_fmac(v, NV_ADD, 20, 20, 11, -1, NXY);
        nv_fmac(v, NV_ADD, 20, 20, 1, -1, NXY); m27 = nv_mac(v);
        nv_fmac(v, NV_SUB, 0, 1, 20, -1, NXY);
        nv_fmac(v, NV_SUB, 0, 20, 0, -1, NXY); vi[15] = 0xc0;
        vi[12] = vi[15] & m27;
        vi[13] = vi[15] & m27;
        vi[12] = (vi[12] + vi[13]) & 0xFFFFu;
        nv_lq(v, 22, NXYZW, d, 35 + vi[4]);
        nv_itof(v, 22, 22, 0, NW);
        nv_fmac(v, NV_MUL, 22, 22, 12, 2, NW);
        nv_ftoi(v, 22, 22, 0, NW);
        nv_fmac(v, NV_MUL, 21, 21, 14, 2, NX);
        nv_fmac(v, NV_MUL, 21, 21, 14, 3, NY);
        nv_fmac(v, NV_ADD, 21, 21, 14, -1, NXY);
        nv_fmac(v, NV_ADD, 21, 0, 0, 3, NZ);
        nv_ftoi(v, 20, 20, 4, NX | NY | NW);
        if (vi[12] != 0) return 0x3a;              /* 0x038 E */
L03a:
        nv_sq(v, 21, NXYZW, d, vi[2]);
        nv_sq(v, 22, NXYZW, d, vi[2] + 1);
        nv_sq(v, 20, NXYZW, d, vi[2] + 2);
        vi[2] = (vi[2] + 3) & 0xFFFFu;
        int more = vi[5] != 0;
        vi[4] = (vi[4] + 1) & 0xFFFFu;
        if (!more) break;
    } while (1);
    kick(vi[1] & 0x3FFu);
    return 0x44;
}

/* ================================================================== unit a8a7a071ef72f583 (832ea4c9, a078f144 ...)
 * - e1149e2d's particle sprites with frame lists: the frames of 54.. (6 qw a frame, 7.y of them) indexed into a table
 * at 450 (start, count), more than 30 frames ends the program (MSCNT continues at 0x138 / 0x140); per particle the same
 * direction / speed / sin-cos / key table (base 0x1c2) as e1149e2d, then each frame of its list drawn as a sprite (the
 * colour from 55 + 6k times 6, the tag word 0x42 into the UV quadword's z); 25 sprites a packet in two buffers (480.x /
 * 481.x, header 21-24). */
static void pa8a_key(NfxVu *v, uint8_t *d)         /* 0x1d4: e1149e2d's 0x1a1 with the table at 0x1c2 */
{
    u32 *vi = v->vi, m1a1;
    nv_fmac(v, NV_SUB, 0, 25, 25, 1, NX); m1a1 = nv_mac(v); vi[7] = 1;
    vi[11] = 0xe0;
    int one = vi[9] == vi[7];
    v->ireg = 0x3F000000u;
    if (one) { vi[8] = 0; return; }
    vi[11] = vi[11] & m1a1;
    int z = vi[11] == 0;
    vi[7] = 0x1c2;
    if (z) {
        int z10 = vi[10] == 0;
        v->ireg = 0x3F000000u;
        if (!z10) {
            if (vi[8] == 0) { vi[8] = (vi[9] - 1) & 0xFFFFu; return; }
            vi[7] = (vi[7] + vi[8]) & 0xFFFFu;
            vi[7] = (vi[7] - 1) & 0xFFFFu;
            vi[8] = nv_ilw(d, vi[7], 0);
            return;
        }
        nv_div(v, v->vf[25][0], v->vf[25][1]);
        nv_fmac(v, NV_ADD, 26, 0, NV_Q, -1, NX);
        nv_ftoi(v, 26, 26, 0, NX);
        nv_itof(v, 26, 26, 0, NX);
        nv_fmac(v, NV_MUL, 26, 26, 25, 1, NX);
        nv_fmac(v, NV_SUB, 25, 25, 26, -1, NX);
    }
    if (vi[8] == 0) {
        nv_div(v, v->vf[25][0], v->vf[25][2]);
        nv_fmac(v, NV_ADD, 25, 0, NV_Q, -1, NY);
        nv_ftoi(v, 25, 25, 0, NY);
        vi[8] = v->vf[25][1] & 0xFFFFu;
        return;
    }
    nv_ftoi(v, 25, 25, 0, NX); vi[9] = 0;
    vi[10] = v->vf[25][0] & 0xFFFFu;
    do {
        vi[9] = nv_ilw(d, vi[7], 1);
        vi[10] = (vi[10] - vi[9]) & 0xFFFFu;
        vi[7] = (vi[7] + 1) & 0xFFFFu;
    } while ((int16_t)vi[10] >= 0);
    vi[7] = (vi[7] - 1) & 0xFFFFu;
    vi[8] = nv_ilw(d, vi[7], 0);
}
static int pa8a_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    u32 *vi = v->vi;
    if (pc == 0x27 || pc == 0x28) goto L028;
    if (pc != 0) return -1;
    vi[1] = nv_ilw(d, 0, 0);
    nv_lq(v, 1, NW, d, 2);
    nv_lq(v, 5, NXYZW, d, 6);
    nv_itof(v, 5, 5, 0, NXYZW);
    nv_lq(v, 6, NXYZW, d, 8);
    nv_lq(v, 1, NXYZ, d, 2);
    nv_lq(v, 2, NXYZW, d, 3);
    nv_lq(v, 3, NXYZW, d, 4);
    nv_lq(v, 25, NW, d, 4);
    nv_fmac(v, NV_MUL, 1, 1, 25, 3, NX);
    nv_lq(v, 25, NXYZW, d, 11);
    nv_fmac(v, NV_SUB, 25, 25, 25, 3, NY);
    nv_fmac(v, NV_MUL, 26, 1, 1, -1, NX);
    nv_fmac(v, NV_MUL, 22, 25, 26, 0, NXYZ);
    vi[7] = nv_ilw(d, 7, 0);
    vi[7] = nv_ilw(d, 7, 1);
    vi[8] = 0;
    vi[9] = 0;
    do {                                           /* 0x014: the frames that draw */
        vi[10] = (vi[9] + vi[9]) & 0xFFFFu;
        vi[11] = (vi[10] + vi[10]) & 0xFFFFu;
        vi[10] = (vi[10] + vi[11]) & 0xFFFFu;
        vi[11] = nv_ilw(d, 54 + vi[10], 2);
        if (vi[11] != 0) vi[8] = (vi[8] + 1) & 0xFFFFu;
        vi[9] = (vi[9] + 1) & 0xFFFFu;
        vi[10] = (vi[7] - vi[9]) & 0xFFFFu;
    } while ((int16_t)vi[10] > 0);
    vi[10] = (vi[8] - 0x1e) & 0xFFFFu;
    if ((int16_t)vi[10] > 0) return 0x27;          /* 0x025 E */
L028:
    vi[7] = 0x4000;
    vi[7] = (vi[7] + vi[7]) & 0xFFFFu;
    vi[8] = 0x19;
    vi[7] |= vi[8];
    nv_isw(d, 24, 0, vi[7]);
    for (int k = 0; k < 4; k++) nv_lq(v, 25 + k, NXYZW, d, 21u + (u32)k);
    for (int k = 0; k < 4; k++) nv_sq(v, 25 + k, NXYZW, d, 500u + (u32)k);
    for (int k = 0; k < 4; k++) nv_sq(v, 25 + k, NXYZW, d, 762u + (u32)k);
    vi[2] = 0x2fa; nv_isw(d, 481, 0, vi[2]);
    vi[2] = 0x1f4; nv_isw(d, 480, 0, vi[2]);
    vi[2] = 0x1f8;
    vi[3] = 0x19;
    vi[14] = 0;
    vi[7] = nv_ilw(d, 7, 1);
    vi[8] = 0;
    vi[9] = 0xFFFF;
    vi[10] = 0;
    do {                                           /* 0x047: the table at 450 (start, count of each list) */
        vi[11] = (vi[8] + vi[8]) & 0xFFFFu;
        vi[11] = (vi[11] + vi[8]) & 0xFFFFu;
        vi[11] = (vi[11] + vi[11]) & 0xFFFFu;
        vi[10] = (vi[10] + 1) & 0xFFFFu;
        vi[11] = nv_ilw(d, 54 + vi[11], 2);
        if (vi[11] != 0) {
            nv_isw(d, 450 + vi[9], 3, vi[10]);
            vi[11] = (vi[8] + vi[8]) & 0xFFFFu;
            vi[11] = (vi[11] + vi[8]) & 0xFFFFu;
            vi[11] = (vi[11] + vi[11]) & 0xFFFFu;
            nv_isw(d, 451 + vi[9], 2, vi[11]);
            vi[9] = (vi[9] + 1) & 0xFFFFu;
            vi[8] = (vi[8] + 1) & 0xFFFFu;
            vi[10] = 0;
            if (vi[7] != vi[8]) continue;
            break;
        }
        vi[8] = (vi[8] + 1) & 0xFFFFu;
    } while (vi[7] != vi[8]);
    vi[10] = (vi[10] + 1) & 0xFFFFu;
    nv_isw(d, 450 + vi[9], 3, vi[10]);
    nv_lq(v, 25, NXYZW, d, 6);
    nv_itof(v, 25, 25, 0, NXYZW);
    nv_sq(v, 25, NXYZW, d, 6);
    nv_lq(v, 31, NX, d, 1);
    nv_rinit(v, v->vf[31][0]);
    nv_lq(v, 25, NY, d, 4);
    vi[7] = nv_ilw(d, 7, 0);
    nv_fmac(v, NV_ADD, 3, 0, 25, 1, NY);
    nv_lq(v, 25, NY, d, 7);
    if (vi[7] == 0) {
        nv_itof(v, 25, 25, 0, NY); nv_lq(v, 26, NZ, d, 4);
        nv_fmac(v, NV_MUL, 26, 26, 25, 1, NZ);
        nv_fmac(v, NV_ADD, 3, 0, 26, 2, NY);
    }
L077:                                              /* a particle */
    if ((int16_t)vi[1] <= 0) goto L18a;
    vi[1] = (vi[1] - 1) & 0xFFFFu;
    nv_lq(v, 25, NXYZ, d, 9);
    for (int k = 0; k < 5; k++) nv_rnext(v, 24, NX);
    for (int k = 0; k < 5; k++) nv_rnext(v, 24, NY);
    for (int k = 0; k < 5; k++) nv_rnext(v, 24, NZ);
    nv_fmac(v, NV_SUB, 24, 24, 25, -1, NXYZ);
    vi[7] = nv_ilw(d, 1, 1);
    vi[8] = 4;
    vi[7] &= vi[8];
    if (vi[7] != 0) nv_fmac(v, NV_ADD, 24, 0, 0, -1, NY);
    vi[7] = nv_ilw(d, 1, 1);
    vi[8] = 2;
    vi[8] = vi[7] & vi[8];
    if (vi[8] != 0) nv_abs(v, 24, 24, NY);
    nv_fmac(v, NV_MUL, 25, 24, 24, -1, NXYZ);
    nv_fmac(v, NV_MUL, NV_ACC, 0, 25, 0, NW);
    nv_fmac(v, NV_MADD, NV_ACC, 0, 25, 1, NW);
    nv_fmac(v, NV_MADD, 25, 0, 25, 2, NW);
    nv_sqrt(v, v->vf[25][3]);
    nv_fmac(v, NV_ADD, 25, 0, NV_Q, -1, NX);
    nv_div(v, v->vf[0][3], v->vf[25][0]);
    nv_fmac(v, NV_MUL, 23, 24, NV_Q, -1, NXYZ);
    nv_lq(v, 26, NXYZW, d, 2);
    for (int k = 0; k < 5; k++) nv_rnext(v, 27, NZ);
    nv_fmac(v, NV_SUB, 27, 27, 0, 3, NZ);
    nv_fmac(v, NV_MUL, 26, 26, 27, -1, NZ);
    nv_fmac(v, NV_ADD, 26, 26, 26, 2, NY);
    nv_fmac(v, NV_MUL, 24, 23, 26, 1, NXYZ);
    nv_lq(v, 25, NXYZW, d, 10);
    for (int k = 0; k < 5; k++) nv_rnext(v, 26, NY);
    nv_fmac(v, NV_SUB, 26, 26, 0, 3, NY);
    nv_fmac(v, NV_MUL, 25, 25, 26, -1, NY);
    nv_fmac(v, NV_ADD, 25, 25, 25, 1, NX);
    nv_fmac(v, NV_MUL, 23, 23, 25, 0, NXYZ);
    nv_lq(v, 25, NW, d, 9);
    nv_fmac(v, NV_MUL, 23, 23, 25, 3, NXYZ);
    nv_fmac(v, NV_MUL, 25, 23, 1, 0, NXYZ);
    nv_fmac(v, NV_ADD, 24, 24, 25, -1, NXYZ);
    nv_fmac(v, NV_ADD, 24, 24, 22, -1, NXYZ);
    nv_lq(v, 25, NXY, d, 5);
    nv_rnext(v, 26, NY);
    nv_fmac(v, NV_SUB, 26, 26, 0, 3, NY);
    nv_fmac(v, NV_MUL, 25, 25, 26, -1, NY);
    nv_fmac(v, NV_ADD, 25, 25, 25, 1, NX);
    vi[15] = 0xc3;
    if (e4_ref) pe11_sincos(v); else pe11_sincos_f(v);
    nv_fmac(v, NV_ADD, 21, 0, 25, -1, NXY);
    nv_fmac(v, NV_ADD, 20, 0, 25, 1, NX);
    nv_fmac(v, NV_ADD, 20, 0, 25, 0, NY); v->ireg = 0xBF800000u;
    nv_fmac(v, NV_MUL, 21, 21, NV_I, -1, NX);
    nv_lq(v, 25, NW, d, 3);
    nv_lq(v, 25, NX, d, 4);
    for (int k = 0; k < 5; k++) nv_rnext(v, 25, NZ);
    nv_fmac(v, NV_SUB, 25, 25, 0, 3, NZ);
    nv_fmac(v, NV_MUL, 25, 25, 25, 2, NW);
    nv_fmac(v, NV_ADD, 25, 25, 25, 3, NX);
    nv_fmac(v, NV_ADD, 25, 0, 3, -1, NY | NZ);
    vi[8] = nv_ilw(d, 7, 0);
    vi[9] = nv_ilw(d, 7, 1);
    vi[10] = nv_ilw(d, 0, 1);
    vi[15] = 0xd8;
    pa8a_key(v, d);
    vi[12] = nv_ilw(d, 450 + vi[8], 2);
    vi[13] = nv_ilw(d, 450 + vi[8], 3);
    nv_rnext(v, 24, NW);
    nv_fmac(v, NV_SUB, 24, 24, 0, -1, NW);
L0dc:                                              /* a frame of the particle's list */
    vi[7] = vi[12];
    if ((int16_t)vi[13] <= 0) goto L077;
    vi[13] = (vi[13] - 1) & 0xFFFFu;
    nv_fmac(v, NV_ADD, 26, 0, 20, -1, NXY);
    nv_fmac(v, NV_ADD, 27, 0, 21, -1, NXY);
    nv_lq(v, 30, NZ | NW, d, 5);
    nv_fmac(v, NV_MUL, 30, 30, 24, -1, NW);
    nv_fmac(v, NV_ADD, 26, 30, 30, 3, NZ);
    nv_fmac(v, NV_ADD, 25, 2, 24, -1, NXYZ);
    for (int k = 0; k < 4; k++) nv_lq(v, 9 + k, NXYZW, d, 13u + (u32)k);
    nv_fmac(v, NV_MUL, NV_ACC, 9, 25, 0, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 10, 25, 1, NXYZW);
    nv_fmac(v, NV_MADD, NV_ACC, 11, 25, 2, NXYZW);
    nv_fmac(v, NV_MADD, 25, 12, 0, 3, NXYZW);
    for (int k = 0; k < 4; k++) nv_move(v, 28 + k, 0, NXYZ);
    for (int k = 0; k < 4; k++) nv_lq(v, 28 + k, NXY, d, 50 + vi[7] + (u32)k);
    for (int k = 0; k < 4; k++) {
        nv_fmac(v, NV_MUL, NV_ACC, 26, 28 + k, 0, NXY);
        nv_fmac(v, NV_MADD, 28 + k, 27, 28 + k, 1, NXY);
    }
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_MUL, 28 + k, 28 + k, 26, 2, NXY);
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 28 + k, 28 + k, 25, -1, NXYZ);
    for (int k = 0; k < 4; k++) nv_lq(v, 9 + k, NXYZW, d, 17u + (u32)k);
    vi[11] = 0xe0;
    for (int k = 0; k < 4; k++) {
        int r = 28 + k;
        u32 m1, m2;
        nv_fmac(v, NV_MUL, NV_ACC, 9, r, 0, NXYZW);
        nv_fmac(v, NV_MADD, NV_ACC, 10, r, 1, NXYZW);
        nv_fmac(v, NV_MADD, NV_ACC, 11, r, 2, NXYZW);
        nv_fmac(v, NV_MADD, r, 12, 0, 3, NXYZW);
        nv_div(v, v->vf[0][3], v->vf[r][3]);
        nv_fmac(v, NV_MUL, r, r, NV_Q, -1, NXYZ);
        nv_fmac(v, NV_SUB, 0, 0, r, -1, NXYZ); m1 = nv_mac(v);
        nv_fmac(v, NV_SUB, 0, r, 6, -1, NXYZ); m2 = nv_mac(v);
        nv_ftoi(v, r, r, 4, NXYZ);
        vi[8] = vi[11] & m1;
        vi[8] = vi[8] & m2;
        if (vi[11] != vi[8]) goto L0dc;
    }
    nv_lq(v, 28, NW, d, 1);
    nv_lq(v, 29, NW, d, 1);
    v->vf[30][3] = 0x3F800000u;
    v->vf[31][3] = 0x3F800000u;
    nv_sq(v, 28, NXYZW, d, vi[2] + 3);
    nv_sq(v, 29, NXYZW, d, vi[2] + 5);
    nv_sq(v, 30, NXYZW, d, vi[2] + 7);
    nv_sq(v, 31, NXYZW, d, vi[2] + 9);
    nv_lq(v, 26, NXYZW, d, 55 + vi[7]);
    nv_lq(v, 27, NXYZW, d, 6);
    nv_fmac(v, NV_MUL, 26, 26, 27, -1, NXYZW);
    nv_minmax(v, 1, 26, 26, 0, 0, NXYZW); v->ireg = 0x437F0000u;
    nv_minmax(v, 0, 26, 26, NV_I, -1, NXYZW);
    nv_ftoi(v, 26, 26, 0, NXYZW);
    nv_sq(v, 26, NXYZW, d, vi[2] + 2);
    for (int k = 0; k < 4; k++) nv_lq(v, 28 + k, NXYZW, d, 50 + vi[7] + (u32)k);
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 28 + k, 0, 28 + k, 2, NX);
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 28 + k, 0, 28 + k, 3, NY);
    for (int k = 0; k < 4; k++) nv_fmac(v, NV_ADD, 28 + k, 0, 0, 3, NZ);
    nv_sq(v, 28, NXYZW, d, vi[2] + 1);
    nv_sq(v, 29, NXYZW, d, vi[2] + 4);
    nv_sq(v, 30, NXYZW, d, vi[2] + 6);
    nv_sq(v, 31, NXYZW, d, vi[2] + 8);
    nv_lq(v, 31, NXY, d, 54 + vi[7]);
    vi[8] = 0x42;
    v->vf[31][2] = (u32)(int32_t)(int16_t)vi[8];
    nv_sq(v, 31, NXYZW, d, vi[2]);
    vi[2] = (vi[2] + 10) & 0xFFFFu;
    vi[12] = (vi[7] + 6) & 0xFFFFu;
    vi[3] = (vi[3] - 1) & 0xFFFFu;
    if (vi[3] != 0) goto L0dc;
    vi[3] = 0x19;                                  /* 0x17c: a full packet */
    vi[2] = nv_ilw(d, 480, 0);
    kick(vi[2] & 0x3FFu);
    vi[2] = nv_ilw(d, 481, 0);
    vi[2] = (vi[2] + 4) & 0xFFFFu;
    vi[7] = nv_ilw(d, 480, 0);
    vi[8] = nv_ilw(d, 481, 0);
    nv_isw(d, 480, 0, vi[8]);
    nv_isw(d, 481, 0, vi[7]);
    goto L0dc;
L18a:                                              /* the last packet */
    vi[7] = 0x19;
    vi[7] = (vi[7] - vi[3]) & 0xFFFFu;
    {
        int z = vi[7] == 0;
        vi[8] = 0x4000;
        if (z) return 0x19c;
    }
    vi[8] = (vi[8] + vi[8]) & 0xFFFFu;
    vi[8] |= vi[7];
    vi[2] = nv_ilw(d, 480, 0);
    vi[3] = (vi[2] + 3) & 0xFFFFu;
    nv_isw(d, vi[3], 0, vi[8]);
    kick(vi[2] & 0x3FFu);
    return 0x19c;
}

/* ================================================================== unit b78e3c168f8e977c (fd1f72ae, 808dc135) -
 * --mflush (lane MFLUSH 2026-12-04): two-pass lit strips (the Mateus fight's f7500-8000 burst: 47 % of the VIF1 wall,
 * 435 us a call translated). Per call n vertices of 4 qw at TOP+7 (S T Q / RGBA floats / XYZ + the XYZF2 w word / a
 * normal); the transform VU 12-15 (4x4, 1 / w), S T + VU 4 xy (pass 1) or VU 5 xy (pass 2) times 1 / w, Q = the input
 * Q / w; the winding test (the screen cross product of the last three positions; its sign against 1.x bit 1, the MAC
 * of 0x0b1) and the box test VU 8 (0 < p < box, the MACs of 0x0bc / 0x0bd; outside: the ADC word 1.w for it and, by
 * ISW, the next two inputs' w); the normal by VU 9-11, then each pass's alpha factor from |n.z| by mode bits 0.x /
 * 0.y (1: (1 - z)^(k+1), 2: z^(2^k), 4: (1 - z)^(k+1) + VU 4.w / 5.w, 8: z^(k+1) + 4.w / 5.w, else 1; k = 0.z / 0.w)
 * times the input alpha, the colour times ITOF0 VU 2 / VU 3, MAX 0 MINI 255 FTOI0. Outputs 3 qw a vertex at TOP+7 /
 * TOP+0x125, headers (16, 17 19 21 23, 25 / 16, 18 20 22 24, 25) at TOP+1 / TOP+0x11f, two kicks.
 * --mflush 1: the program natively, float-local, exact (VU memory, packets, registers and TPC as the translation's;
 * host check FF12_NFX=check:4096). --mflush 3 (bit 2): each pass's strip handed over as an E4R_STRIPT record of the
 * same vertices (the header kicked alone), as SV8d. Calls outside the shapes it knows: the translation.
 * --mflush 16 (lane MFUSE): both passes as one fused draw (E4R_STRIPF); 128 (lane MFUSE2): also calls whose pass 2 has
 * its own texture (E4R_STRIPF2: Mateus' burst); 256: strips whose triangles overlap fused too (effects rule); 512: an
 * alpha-only pass after each fused batch (frame alpha As2 as the GS leaves it, not As1). Debug
 * bounds: 8 (pass 2 not kicked), 32 / 64 (pass 2 with pass 1's TEX0 / and ALPHA). */
#ifdef HLE_VITA
int ff12_mflush = 401; /* 2026-12-05: 401 = native b78e + two-texture fused passes incl. overlapping strips (lane MFUSE2: Mateus f6000-8000 +2.2, burst f7500-7800 +8.9, 3/3; burst ~3 levels darker in highlights, user OK "rounding error at worst"). Was 1: */   /* Vita default (lane MFLUSH 2026-12-04: Mateus f6000-8000 +10.7, f7400-8100 +20.7, 3/3 rounds; records
                          (3) +8.5 - the GS path's joins beat them; g16 / g9 / g13 / Daedalus flat; exact) */
#else
int ff12_mflush;                                   /* --mflush (pack_main.c) */
#endif
static uint64_t mf_st[5];                          /* calls, records, refused, vertices, native packets */
static inline float mf_alpha(u32 bits, u32 k, float *nz, float *nw, float add)
{
    float a;
    if (bits & 1) {
        *nz = nv_uf(nv_fb(*nz) & 0x7FFFFFFFu);
        *nw = 1.0f - *nz;
        a = *nw + 0.0f;
        if (k) do { k = (k - 1u) & 0xFFFFu; a = a * *nw; } while ((int16_t)k > 0);
    } else if (bits & 2) {
        *nz = nv_uf(nv_fb(*nz) & 0x7FFFFFFFu);
        a = 1.0f * *nz;
        if (k) do { k = (k - 1u) & 0xFFFFu; a = a * a; } while ((int16_t)k > 0);
    } else if (bits & 4) {
        *nz = nv_uf(nv_fb(*nz) & 0x7FFFFFFFu);
        *nw = 1.0f - *nz;
        a = *nw + 0.0f;
        if (k) do { k = (k - 1u) & 0xFFFFu; a = a * *nw; } while ((int16_t)k > 0);
        a = a + add;
    } else if (bits & 8) {
        *nz = nv_uf(nv_fb(*nz) & 0x7FFFFFFFu);
        a = 1.0f * *nz;
        if (k) do { k = (k - 1u) & 0xFFFFu; a = a * *nz; } while ((int16_t)k > 0);
        a = a + add;
    } else a = 1.0f * 1.0f;
    return a;
}
static inline u32 mf_k(u32 bits, u32 k)            /* the backward jumps a mode's loop takes (k iterations) */
{
    if (!(bits & 15) || !k) return 0;
    return (int16_t)k > 0 ? k - 1u : 0xFFFFu;
}
#ifndef HLE_VITA
/* host debug FF12_MFOVL=1 (lane MFLUSH2): do two drawn triangles of one strip overlap on screen (a fused two-pass draw is
   exact only when they do not)? SAT on the 12.4 fixed-point positions, strict (shared edges / touching do not count). */
static int mf_ovl_on = -1;
static int32_t mf_ox[96], mf_oy[96];
static u32 mf_ow[96];
static uint64_t mf_ovl_st[6];                      /* calls, calls with an overlap, drawn tris, overlapping pairs, adjacent-pair overlaps, area */
static int mf_sep(const int64_t *ax, const int64_t *ay, const int64_t *bx, const int64_t *by)
{   /* 1: a separating axis among a's edges (strict: overlap needs positive area) */
    for (int e = 0; e < 3; e++) {
        int64_t ex = ax[(e + 1) % 3] - ax[e], ey = ay[(e + 1) % 3] - ay[e];
        int64_t nx = -ey, ny = ex;
        int64_t amin = INT64_MAX, amax = INT64_MIN, bmin = INT64_MAX, bmax = INT64_MIN;
        for (int k = 0; k < 3; k++) {
            int64_t pa = nx * ax[k] + ny * ay[k], pb = nx * bx[k] + ny * by[k];
            if (pa < amin) amin = pa; if (pa > amax) amax = pa;
            if (pb < bmin) bmin = pb; if (pb > bmax) bmax = pb;
        }
        if (amax <= bmin || bmax <= amin) return 1;
    }
    return 0;
}
static void mf_ovl_census(u32 n)
{
    int tri[96], nt = 0;
    for (u32 i = 2; i < n; i++) {
        if (mf_ow[i] & 0x8000u) continue;          /* ADC: no triangle */
        int64_t a = (int64_t)(mf_ox[i - 1] - mf_ox[i - 2]) * (mf_oy[i] - mf_oy[i - 2]) -
                    (int64_t)(mf_oy[i - 1] - mf_oy[i - 2]) * (mf_ox[i] - mf_ox[i - 2]);
        if (a == 0) continue;                      /* degenerate: draws nothing */
        tri[nt++] = (int)i;
        mf_ovl_st[5] += (uint64_t)(a < 0 ? -a : a);
    }
    int any = 0;
    for (int p = 0; p < nt; p++)
        for (int q = p + 1; q < nt; q++) {
            int64_t ax[3], ay[3], bx[3], by[3];
            for (int k = 0; k < 3; k++) {
                ax[k] = mf_ox[tri[p] - 2 + k]; ay[k] = mf_oy[tri[p] - 2 + k];
                bx[k] = mf_ox[tri[q] - 2 + k]; by[k] = mf_oy[tri[q] - 2 + k];
            }
            if (mf_sep(ax, ay, bx, by) || mf_sep(bx, by, ax, ay)) continue;
            any = 1; mf_ovl_st[3]++;
            if (tri[q] - tri[p] == 1) mf_ovl_st[4]++;
        }
    mf_ovl_st[0]++; mf_ovl_st[1] += (uint64_t)any; mf_ovl_st[2] += (uint64_t)nt;
    static uint64_t lf;
    if (hle_frame >= lf + 300) {
        lf = hle_frame;
        LOG("MFOVL f%llu: b78e calls %llu, with overlapping triangles %llu; drawn triangles %llu, overlapping pairs %llu (adjacent %llu)\n",
            (unsigned long long)hle_frame, (unsigned long long)mf_ovl_st[0], (unsigned long long)mf_ovl_st[1],
            (unsigned long long)mf_ovl_st[2], (unsigned long long)mf_ovl_st[3], (unsigned long long)mf_ovl_st[4]);
    }
}
#endif
/* --mflush 16 (lane MFUSE 2026-12-05; with 1: --mflush 17): a call whose two passes differ only in ALPHA (0x44, then 0x48:
   the same CLAMP / TEST / TEX0, the same strip tag, XYZ, ADC and Q) and whose drawn triangles do not overlap one another
   goes to the GS side as ONE E4R_STRIPF record (both passes' RGBA and S T a vertex) between the two headers kicked alone:
   the GS side draws it as one fused draw, blend ONE / ONE_MINUS_SRC_ALPHA, rgb = Cs1 * As1 + Cs2 * As2, alpha As1
   (ff12_gpu.c ff12_gpu_fuse; consecutive calls join one batch). The GS's d1 = (Cs1 - d) As1 + d, d2 = d1 + Cs2 As2 is
   d (1 - As1) + Cs1 As1 + Cs2 As2 (COLCLAMP 1: pass 1 cannot leave 0..255, pass 2's saturation is the target's), but
   without pass 1's 8-bit rounding of d1 (up to ~1 level), and the frame's alpha left is As1 where the GS leaves As2 (a
   reader census: work/batch22/MFUSE.md). NOT exact (effects rule). Other calls: two passes as before. The VU memory,
   registers and both packets in VU memory stay as the program leaves them. */
extern int ff12_gpu_fuse_ok(void);
extern int ff12_gpu_fuse2_ok(void);
static uint64_t mfu_st[6];                         /* calls fused, refused by the headers, by an overlap, too many triangles;
                                                      two-texture calls refused (no back-end), two-texture calls seen */
static int32_t mfu_x[96], mfu_y[96];
static u32 mfu_w[96];
static int mfu_sep(const int64_t *ax, const int64_t *ay, const int64_t *bx, const int64_t *by)
{   /* 1: a separating axis among a's edges (strict: an overlap needs positive area) */
    for (int e = 0; e < 3; e++) {
        const int64_t nx = -(ay[(e + 1) % 3] - ay[e]), ny = ax[(e + 1) % 3] - ax[e];
        int64_t amin = INT64_MAX, amax = INT64_MIN, bmin = INT64_MAX, bmax = INT64_MIN;
        for (int k = 0; k < 3; k++) {
            const int64_t pa = nx * ax[k] + ny * ay[k], pb = nx * bx[k] + ny * by[k];
            if (pa < amin) amin = pa;
            if (pa > amax) amax = pa;
            if (pb < bmin) bmin = pb;
            if (pb > bmax) bmax = pb;
        }
        if (amax <= bmin || bmax <= amin) return 1;
    }
    return 0;
}
/* 0: no two drawn triangles of the strip overlap on screen (the 12.4 positions; shared edges / touching do not count);
   1: some do; 2: too many triangles to test */
static int mfu_overlap(u32 n)
{
    int tri[96], nt = 0;
    int32_t bb[96][4];
    for (u32 i = 2; i < n; i++) {
        if (mfu_w[i] & 0x8000u) continue;          /* (ADC: no triangle) */
        const int64_t a = (int64_t)(mfu_x[i - 1] - mfu_x[i - 2]) * (mfu_y[i] - mfu_y[i - 2]) -
                          (int64_t)(mfu_y[i - 1] - mfu_y[i - 2]) * (mfu_x[i] - mfu_x[i - 2]);
        if (a == 0) continue;                      /* (no area: nothing drawn) */
        int32_t *b = bb[nt];
        b[0] = b[2] = mfu_x[i]; b[1] = b[3] = mfu_y[i];
        for (u32 k = i - 2; k < i; k++) {
            if (mfu_x[k] < b[0]) b[0] = mfu_x[k];
            if (mfu_x[k] > b[2]) b[2] = mfu_x[k];
            if (mfu_y[k] < b[1]) b[1] = mfu_y[k];
            if (mfu_y[k] > b[3]) b[3] = mfu_y[k];
        }
        tri[nt++] = (int)i;
    }
    if (nt > 48) return 2;
    for (int p = 0; p < nt; p++)
        for (int q = p + 1; q < nt; q++) {
            if (bb[p][2] <= bb[q][0] || bb[q][2] <= bb[p][0] || bb[p][3] <= bb[q][1] || bb[q][3] <= bb[p][1]) continue;
            int64_t ax[3], ay[3], bx[3], by[3];
            for (int k = 0; k < 3; k++) {
                ax[k] = mfu_x[tri[p] - 2 + k]; ay[k] = mfu_y[tri[p] - 2 + k];
                bx[k] = mfu_x[tri[q] - 2 + k]; by[k] = mfu_y[tri[q] - 2 + k];
            }
            if (!mfu_sep(ax, ay, bx, by) && !mfu_sep(bx, by, ax, ay)) return 1;
        }
    return 0;
}
/* the two passes' headers (qw 16: the A+D tag, 17 / 18, 19 / 20, 21 / 22, 23 / 24: pass 1's / pass 2's register writes,
   25: the strip tag) as the fused draw needs them: 1 = fusable; 2 (--mflush 128, lane MFUSE2): fusable with pass 2's own
   texture - TEX0 differs only in TBP / TBW / TW / TH / CBP / CSA / CLD, both CLUT textures (T8 / T4) with the same PSM,
   TCC, TFX, CPSM and CSM 0 (the fused draw samples both through a P8 view of their own palette row); *tb: pass 2's TEX0 */
static int mfu_tex2(uint64_t a, uint64_t b)
{
    const u32 psm = (u32)(a >> 20) & 63u;
    if (psm != 0x13u && psm != 0x14u) return 0;    /* (T8, T4) */
    const uint64_t same = 63ull << 20 | 1ull << 34 | 3ull << 35 | 15ull << 51 | 1ull << 55;   /* PSM TCC TFX CPSM CSM */
    return !((a ^ b) & same) && !((a >> 55) & 1);
}
static int mfu_hdr(const uint8_t *d, uint64_t *tb)
{
    int two = 0;
    const u32 *h = nv_m(d, 16), *st = nv_m(d, 25);
    if ((h[0] & 0xFFFFu) != 4 || ((h[1] >> 26) & 3) != 0 || ((h[1] >> 28) & 15) != 1 || (h[2] & 15) != 0xE ||
        !((st[1] >> 14) & 1) || ((st[1] >> 26) & 3) != 0 || ((st[1] >> 28) & 15) != 3 || (st[2] & 0xFFFu) != 0x412)
        return 0;
    const u32 prim = (st[1] >> 15) & 0x7FFu, ctxt = (prim >> 9) & 1;
    if ((prim & 7) != 4 || !(prim & 0x40) || (prim & 0x20)) return 0;   /* (a strip, blended, no fog) */
    int na = 0, nt = 0;
    for (int k = 0; k < 4; k++) {
        const u32 *a = nv_m(d, 17u + 2u * (u32)k), *b = nv_m(d, 18u + 2u * (u32)k);
        const u32 r = a[2] & 0xFFu;
        if ((b[2] & 0xFFu) != r) return 0;
        if (r == 0x42u + ctxt) {                   /* ALPHA: 0x44 (Cs - Cd) As + Cd, then 0x48 Cs As + Cd */
            if (a[0] != 0x44u || b[0] != 0x48u || a[1] != b[1]) return 0;
            na++;
        } else {
            if ((a[0] != b[0] || a[1] != b[1]) && r == 0x06u + ctxt && (ff12_mflush & 128)) {   /* (TEX0: pass 2's own texture) */
                const uint64_t ta = (uint64_t)a[0] | (uint64_t)a[1] << 32, tv = (uint64_t)b[0] | (uint64_t)b[1] << 32;
                if (!mfu_tex2(ta, tv)) return 0;
                *tb = tv;
                two = 1;
                continue;
            }
            if (a[0] != b[0] || a[1] != b[1]) return 0;
            if (r == 0x47u + ctxt) {               /* TEST: no DATE; the alpha test NEVER + FB_ONLY (b78e's: no depth
                                                      write by either pass, so one draw's depth test is both passes') */
                if (a[0] & 0xC000u) return 0;
                if (!(a[0] & 1) || (a[0] & 0x300Eu) != 0x1000u) return 0;
                nt++;
            }
        }
    }
    return na == 1 && nt == 1 ? 1 + two : 0;
}
static int pb78_run(NfxVu *restrict v, uint8_t *restrict d, u32 pc, NfxKick kick)
{
    if (pc != 0) return -1;
#ifndef HLE_VITA
    if (mf_ovl_on < 0) mf_ovl_on = getenv("FF12_MFOVL") != NULL;
#endif
    u32 *vi = v->vi;
    const u32 top = rt_vu1_top & 0x3FFu;
    const u32 n0 = nv_m(d, top)[0] & 0xFFFFu;
    const u32 *P0 = nv_m(d, 0);
    const u32 bx = P0[0] & 0xFFFFu, by = P0[1] & 0xFFFFu, kx = P0[2] & 0xFFFFu, ky = P0[3] & 0xFFFFu;
    /* the shapes taken: no wrap of the outputs past 0x3FF, the constants (0..28) untouched by the headers / outputs,
       the translation's runaway guard (65536 backward jumps / JR hops) not reached */
    if (n0 < 1 || n0 > 93 || top < 29 || top + 0x125 + 3 * n0 + 3 > 0x400 ||
        (uint64_t)n0 * (4u + mf_k(bx, kx) + mf_k(by, ky)) > 60000u) { mf_st[2]++; return -1; }
    int rec = (ff12_mflush & 2) && n0 <= 70 && n0 <= P8_MAXV;   /* (records: the inputs not overwritten by pass 2) */
    if (rec) {
        const u32 *h = nv_m(d, 16), *st = nv_m(d, 25);
        if ((h[0] & 0xFFFFu) != 4 || ((h[1] >> 26) & 3) != 0 || ((h[1] >> 28) & 15) != 1 || (h[2] & 15) != 0xE ||
            !((st[1] >> 14) & 1) || ((st[1] >> 26) & 3) != 0 || ((st[1] >> 28) & 15) != 3 || (st[2] & 0xFFFu) != 0x412 ||
            (((st[1] >> 15) & 7) != 4)) rec = 0;
    }
    int fu = !rec && (ff12_mflush & 16) && n0 >= 3 && !(ff12_mflush & 8) && ff12_gpu_fuse_ok();   /* (--mflush 16: fused, below) */
    uint64_t fu_tb = 0;                            /* (--mflush 128: pass 2's TEX0 when fu is 2) */
    if (fu) fu = mfu_hdr(d, &fu_tb);
    if (fu == 2 && !ff12_gpu_fuse2_ok()) { fu = 0; mfu_st[4]++; }
    if (fu == 2) mfu_st[5]++;
    if (!fu && (ff12_mflush & 16) && n0 >= 3 && !(ff12_mflush & 8) && !rec && ff12_gpu_fuse_ok()) {
        mfu_st[1]++;
        static int nlog;                           /* (census: the first refused headers, pass 1 / pass 2 register writes) */
        if (nlog < 12 && (nlog < 4 || (mfu_st[1] % 997) == 0)) {
            nlog++;
            char t[400]; int o = 0;
            for (int k = 0; k < 4; k++) {
                const u32 *a = nv_m(d, 17u + 2u * (u32)k), *b = nv_m(d, 18u + 2u * (u32)k);
                o += snprintf(t + o, sizeof t - (size_t)o, " r%02x %08x%08x/r%02x %08x%08x", a[2] & 0xFFu, a[1], a[0], b[2] & 0xFFu, b[1], b[0]);
            }
            const u32 *st = nv_m(d, 25);
            LOG("MFUSE f%llu refused n %u tag %08x%08x:%s\n", (unsigned long long)hle_frame, n0, st[1], st[0], t);
        }
    }
    /* 0x000-0x01f: every register zeroed */
    memset(v->vf[1], 0, 31 * 16);
    memset(v->acc, 0, 16);
    for (int i = 1; i < 16; i++) vi[i] = 0;
    /* 0x020-0x073: the set-up */
    vi[4] = top;
    vi[1] = nv_m(d, vi[4])[0] & 0xFFFFu;
    vi[2] = (vi[4] + 1u) & 0xFFFFu;
    vi[3] = (vi[2] + 0x11eu) & 0xFFFFu;
    vi[4] = (vi[4] + 7u) & 0xFFFFu;
    vi[14] = nv_m(d, 1)[3] & 0xFFFFu;
    vi[7] = nv_m(d, 1)[0] & 0xFFFFu;
    vi[8] = 2;
    vi[7] &= vi[8];
    vi[13] = vi[7] == vi[8] ? 0x80u : 0u;
    static const uint16_t j1[5] = {0xcf, 0xdd, 0xea, 0xf9, 0x107}, j2[5] = {0x10a, 0x118, 0x125, 0x134, 0x142};
    vi[7] = bx;
    int m = 4;
    for (int b = 0; b < 4; b++) { vi[8] = 1u << b; vi[9] = vi[8] & vi[7]; if (vi[9] == vi[8]) { m = b; break; } }
    vi[12] = j1[m];
    vi[7] = by;
    m = 4;
    for (int b = 0; b < 4; b++) { vi[8] = 1u << b; vi[9] = vi[8] & vi[7]; if (vi[9] == vi[8]) { m = b; break; } }
    vi[15] = j2[m];
    /* 0x074-0x093: the colour scales (ITOF0 2 / 3 -> 27 / 28), the two headers, 4.w / 5.w */
    {
        u32 *s27 = nv_m(d, 27), *s28 = nv_m(d, 28);
        u32 a2[4], a3[4];
        memcpy(a2, nv_m(d, 2), 16); memcpy(a3, nv_m(d, 3), 16);
        for (int l = 0; l < 4; l++) { s27[l] = nv_fb((float)(int32_t)a2[l]); s28[l] = nv_fb((float)(int32_t)a3[l]); }
        static const uint8_t r1[6] = {16, 17, 19, 21, 23, 25}, r2[6] = {16, 18, 20, 22, 24, 25};
        for (int k = 0; k < 6; k++) { memcpy(nv_m(d, vi[2]), nv_m(d, r1[k]), 16); vi[2] = (vi[2] + 1u) & 0xFFFFu; }
        for (int k = 0; k < 6; k++) { memcpy(nv_m(d, vi[3]), nv_m(d, r2[k]), 16); vi[3] = (vi[3] + 1u) & 0xFFFFu; }
    }
    u32 pv[3], pv2[3];                             /* VF26 / VF27 xyz: the last two positions (25 / 24 at first) */
    memcpy(pv, nv_m(d, 25), 12);
    memcpy(pv2, nv_m(d, 24), 12);
    const u32 w26 = nv_m(d, 4)[3], w27 = nv_m(d, 5)[3];
    /* the constants the loop reloads (untouched by its stores: the guard above) */
    const float o1x = nv_c(nv_m(d, 4)[0]), o1y = nv_c(nv_m(d, 4)[1]), o2x = nv_c(nv_m(d, 5)[0]), o2y = nv_c(nv_m(d, 5)[1]);
    float M[4][4], R[3][3], cs1[4], cs2[4];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) M[j][l] = nv_c(nv_m(d, 12u + (u32)j)[l]);
    for (int j = 0; j < 3; j++) for (int l = 0; l < 3; l++) R[j][l] = nv_c(nv_m(d, 9u + (u32)j)[l]);
    for (int l = 0; l < 4; l++) { cs1[l] = nv_c(nv_m(d, 27)[l]); cs2[l] = nv_c(nv_m(d, 28)[l]); }
    const float bxv = nv_c(nv_m(d, 8)[0]), byv = nv_c(nv_m(d, 8)[1]), bzv = nv_c(nv_m(d, 8)[2]);
    const float add1 = nv_c(w26), add2 = nv_c(w27);
    const u32 wout = nv_m(d, 1)[3];
    static E4RVtxT ov[2][P8_MAXV];
    static E4RVtxF fv[96];                         /* (--mflush 16) */
    u32 any = 0;
    float nz = 0.0f, nw = 0.0f, n0x = 0.0f, n0y = 0.0f, a1 = 0.0f, a2 = 0.0f, q = 0.0f, ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
    float s1 = 0, t1 = 0, q1 = 0, s2 = 0, t2 = 0, q2 = 0, aa = 0, c2 = 0;
    u32 x1[4] = {0}, rg1[4] = {0}, rg2[4] = {0}, mac[4] = {0};
    u32 i = 0;
    do {                                           /* 0x094: a vertex */
        const u32 *I0 = nv_m(d, vi[4]), *I1 = nv_m(d, vi[4] + 1u), *I2 = nv_m(d, vi[4] + 2u), *I3 = nv_m(d, vi[4] + 3u);
        const float px = nv_c(I2[0]), py = nv_c(I2[1]), pz = nv_c(I2[2]);
        const float in0x = nv_c(I0[0]), in0y = nv_c(I0[1]), in0z = nv_c(I0[2]);
        const float nx = nv_c(I3[0]), ny = nv_c(I3[1]), nzi = nv_c(I3[2]);
        u32 cin[4];
        memcpy(cin, I1, 16);
        s1 = in0x + o1x; t1 = in0y + o1y;
        s2 = in0x + o2x; t2 = in0y + o2y;
        float tv[4];
        for (int l = 0; l < 4; l++) {
            float a = M[0][l] * px;
            a = a + (M[1][l] * py);
            a = a + (M[2][l] * pz);
            if (l == 3) aw = a;
            tv[l] = a + (M[3][l] * 1.0f);
        }
        q = (nv_fb(tv[3]) & 0x7FFFFFFFu) == 0 ? nv_uf((nv_fb(tv[3]) & 0x80000000u) | 0x7F7FFFFFu) : 1.0f / tv[3];
        const float x = tv[0] * q, y = tv[1] * q, z = tv[2] * q;
        s1 = s1 * q; t1 = t1 * q; q1 = in0z * q;
        s2 = s2 * q; t2 = t2 * q; q2 = in0z * q;
        u32 w = I2[3];
        {                                          /* 0x0ab: the winding */
            const float e1 = nv_c(pv[0]) - x;
            c2 = nv_c(pv2[1]) - y;
            const float e3 = nv_c(pv[1]) - y;
            const float e4 = nv_c(pv2[0]) - x;
            aa = e1 * c2;
            const float bb = e3 * e4;
            const float dd = aa - bb;
            vi[11] = 0x80;
            vi[7] = vi[11] & ((nv_fb(dd) >> 31) << 7);
            if (vi[7] != vi[13]) w = wout;
        }
        memcpy(pv2, pv, 12);
        pv[0] = nv_fb(x); pv[1] = nv_fb(y); pv[2] = nv_fb(z);
        {                                          /* 0x0bc: the box */
            const u32 me2 = (nv_fb(x - bxv) >> 31) << 7 | (nv_fb(y - byv) >> 31) << 6 | (nv_fb(z - bzv) >> 31) << 5;
            const u32 me3 = (nv_fb(0.0f - x) >> 31) << 7 | (nv_fb(0.0f - y) >> 31) << 6 | (nv_fb(0.0f - z) >> 31) << 5;
            vi[11] = 0xe0;
            vi[7] = vi[11] & me2;
            vi[7] = vi[7] & me3;
            if (vi[7] != vi[11]) {
                w = wout;
                nv_m(d, vi[4] + 6u)[3] = vi[14];
                nv_m(d, vi[4] + 10u)[3] = vi[14];
            }
        }
        x1[0] = nv_ftoi1(nv_fb(x), 4); x1[1] = nv_ftoi1(nv_fb(y), 4); x1[2] = nv_ftoi1(nv_fb(z), 4); x1[3] = w;
#ifndef HLE_VITA
        if (mf_ovl_on) { mf_ox[i] = (int32_t)x1[0]; mf_oy[i] = (int32_t)x1[1]; mf_ow[i] = w; }
#endif
        {                                          /* 0x0ca: the normal */
            float a0 = R[0][0] * nx, b0 = R[0][1] * nx, e0 = R[0][2] * nx;
            a0 = a0 + (R[1][0] * ny); b0 = b0 + (R[1][1] * ny); e0 = e0 + (R[1][2] * ny);
            ax = a0; ay = b0; az = e0;
            n0x = a0 + (R[2][0] * nzi); n0y = b0 + (R[2][1] * nzi); nz = e0 + (R[2][2] * nzi);
        }
        a1 = mf_alpha(bx, kx, &nz, &nw, add1);
        a2 = mf_alpha(by, ky, &nz, &nw, add2);
        {                                          /* 0x143: the colours */
            float cw = nv_c(cin[3]) * a1;
            float c0 = nv_c(cin[0]) * cs1[0], c1 = nv_c(cin[1]) * cs1[1], cc = nv_c(cin[2]) * cs1[2];
            cw = cw * cs1[3];
            const float f1[4] = {c0, c1, cc, cw};
            for (int l = 0; l < 4; l++) rg1[l] = nv_ftoi1(vu0_mini(vu0_max(nv_fb(f1[l]), 0u), 0x437F0000u), 0);
            float dw = nv_c(cin[3]) * a2;
            float d0 = nv_c(cin[0]) * cs2[0], d1 = nv_c(cin[1]) * cs2[1], dc = nv_c(cin[2]) * cs2[2];
            dw = dw * cs2[3];
            const float f2[4] = {d0, d1, dc, dw};
            for (int l = 0; l < 4; l++) { mac[l] = nv_fb(f2[l]); rg2[l] = nv_ftoi1(vu0_mini(vu0_max(mac[l], 0u), 0x437F0000u), 0); }
        }
        {                                          /* 0x151: the stores */
            u32 *o = nv_m(d, vi[2]);
            o[0] = nv_fb(s1); o[1] = nv_fb(t1); o[2] = nv_fb(q1);
            o = nv_m(d, vi[3]);
            o[0] = nv_fb(s2); o[1] = nv_fb(t2); o[2] = nv_fb(q2);
            memcpy(nv_m(d, vi[2] + 1u), rg1, 16);
            memcpy(nv_m(d, vi[3] + 1u), rg2, 16);
            memcpy(nv_m(d, vi[2] + 2u), x1, 16);
            memcpy(nv_m(d, vi[3] + 2u), x1, 16);
        }
        if (fu) {                                  /* (--mflush 16: both passes' colours and S T a vertex) */
            const u32 adc = (w >> 15) & 1;
            any |= adc;
            mfu_x[i] = (int32_t)x1[0]; mfu_y[i] = (int32_t)x1[1]; mfu_w[i] = w;
            E4RVtxF *o = &fv[i];
            o->xy = (x1[0] & 0xFFFFu) | (x1[1] & 0xFFFFu) << 16; o->z = (x1[2] >> 4) & 0xFFFFFFu;
            o->fl = adc | 2 | ((w >> 4) & 0xFFu) << 8;
            o->rgba1 = (rg1[0] & 255) | (rg1[1] & 255) << 8 | (rg1[2] & 255) << 16 | (rg1[3] & 255) << 24;
            o->rgba2 = (rg2[0] & 255) | (rg2[1] & 255) << 8 | (rg2[2] & 255) << 16 | (rg2[3] & 255) << 24;
            o->s1 = s1; o->t1 = t1; o->q = q1; o->s2 = s2; o->t2 = t2; o->pad[0] = o->pad[1] = 0;
        }
        if (rec) {
            const u32 adc = (w >> 15) & 1, fl = adc | 2 | ((w >> 4) & 0xFFu) << 8;
            const u32 xy = (x1[0] & 0xFFFFu) | (x1[1] & 0xFFFFu) << 16, zz = (x1[2] >> 4) & 0xFFFFFFu;
            any |= adc;
            E4RVtxT *o = &ov[0][i];
            o->xy = xy; o->z = zz; o->fl = fl; o->rgba = (rg1[0] & 255) | (rg1[1] & 255) << 8 | (rg1[2] & 255) << 16 | (rg1[3] & 255) << 24;
            o->s = s1; o->t = t1; o->q = q1; o->pad = 0;
            o = &ov[1][i];
            o->xy = xy; o->z = zz; o->fl = fl; o->rgba = (rg2[0] & 255) | (rg2[1] & 255) << 8 | (rg2[2] & 255) << 16 | (rg2[3] & 255) << 24;
            o->s = s2; o->t = t2; o->q = q2; o->pad = 0;
        }
        i++;
        vi[2] = (vi[2] + 3u) & 0xFFFFu;
        vi[3] = (vi[3] + 3u) & 0xFFFFu;
        vi[4] = (vi[4] + 4u) & 0xFFFFu;
        vi[1] = (vi[1] - 1u) & 0xFFFFu;
    } while ((int16_t)vi[1] > 0);
#ifndef HLE_VITA
    if (mf_ovl_on) mf_ovl_census(n0);
#endif
    if ((ff12_mflush & 16) && !fu) {               /* (census: S/Q T/Q of a few two-pass calls, both passes) */
        static int nst;
        if (nst < 8 && (mfu_st[1] % 1499) == 7) {
            nst++;
            float r[8] = {1e30f, -1e30f, 1e30f, -1e30f, 1e30f, -1e30f, 1e30f, -1e30f};
            for (u32 j = 0; j < n0 && j < 93; j++) {
                const u32 *a = nv_m(d, top + 7u + 0u + 0u), *x;
                (void)a;
                x = nv_m(d, (top + 1u + 6u + 3u * j) & 0x3FFu);          /* pass 1's ST at TOP+7+3j */
                const float q1v = nv_c(x[2]) != 0.0f ? nv_c(x[2]) : 1.0f, s1v = nv_c(x[0]) / q1v, t1v = nv_c(x[1]) / q1v;
                x = nv_m(d, (top + 0x11fu + 6u + 3u * j) & 0x3FFu);       /* pass 2's at TOP+0x125+3j */
                const float q2v = nv_c(x[2]) != 0.0f ? nv_c(x[2]) : 1.0f, s2v = nv_c(x[0]) / q2v, t2v = nv_c(x[1]) / q2v;
                if (s1v < r[0]) r[0] = s1v; if (s1v > r[1]) r[1] = s1v; if (t1v < r[2]) r[2] = t1v; if (t1v > r[3]) r[3] = t1v;
                if (s2v < r[4]) r[4] = s2v; if (s2v > r[5]) r[5] = s2v; if (t2v < r[6]) r[6] = t2v; if (t2v > r[7]) r[7] = t2v;
            }
            LOG("MFUSE f%llu two-pass call n %u: pass 1 s %.3f..%.3f t %.3f..%.3f, pass 2 s %.3f..%.3f t %.3f..%.3f\n",
                (unsigned long long)hle_frame, n0, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        }
    }
    if (fu && !(ff12_mflush & 256)) {              /* (self-overlap: a pixel two triangles of the strip cover gets pass 1
                                                      twice then pass 2 twice on the GS - two passes then; --mflush 256,
                                                      effects rule: fused anyway - the earlier triangle's pass-2 term is
                                                      then dimmed by the later one's pass 1 where they overlap) */
        const int ov = mfu_overlap(n0);
        if (ov) { fu = 0; mfu_st[ov == 1 ? 2 : 3]++; }
    }
    /* 0x15e: the two packets */
    vi[11] = top;
    vi[10] = nv_m(d, vi[11])[0] & 0xFFFFu;
    vi[7] = 0x8000u | vi[10];
    for (int ps = 0; ps < 2; ps++) {
        if (ps) vi[11] = (vi[11] + 0x11eu) & 0xFFFFu;
        vi[10] = (vi[11] + 6u) & 0xFFFFu;
        nv_m(d, vi[10])[0] = vi[7];
        vi[2] = (vi[11] + 1u) & 0xFFFFu;
        if ((ff12_mflush & 8) && ps) continue;     /* (--mflush 9, debug bound, wrong picture: pass 2 not kicked - the
                                                      ceiling of drawing both passes as one draw, lane MFLUSH2) */
        if (fu) {                                  /* --mflush 16: the header alone, then (after pass 1's) the fused record */
            u32 *k = nv_m(d, vi[2]);
            const u32 k0 = k[0];
            k[0] |= 0x8000u;
            kick(vi[2] & 0x3FFu);
            k[0] = k0;
            const uint64_t prim = (nv_m(d, vi[10])[1] >> 15) & 0x7FFu;
            if (ff12_b2_live) ff12_b2_native_other(prim);
            if (ps) continue;
            const u32 xb = fu == 2 ? (u32)sizeof(E4RFu2) : 0u;   /* (--mflush 128: pass 2's TEX0 before the vertices) */
            const u32 nb = (u32)(sizeof(E4RHdr) + sizeof(E4RItem)) + xb + (u32)sizeof(E4RVtxF) * n0;
            uint8_t *b = ff12_to_e4_begin(nb);
            E4RHdr *hd = (E4RHdr *)(void *)b;
            hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
            E4RItem *it = (E4RItem *)(hd + 1);
            it->type = fu == 2 ? E4R_STRIPF2 : E4R_STRIPF; it->n = (uint16_t)n0; it->prim = (uint32_t)prim; it->adc = any; it->pad = fv[n0 - 1].rgba2;
            uint8_t *vp = (uint8_t *)(it + 1);
            if (fu == 2) { E4RFu2 *f2 = (E4RFu2 *)(void *)vp; f2->tex0b = fu_tb; f2->pad[0] = f2->pad[1] = 0; vp += sizeof *f2; }
            memcpy(vp, fv, sizeof(E4RVtxF) * n0);
            ff12_to_e4_end();
            mfu_st[0]++;
            continue;
        }
        if (ps && (ff12_mflush & 96)) {            /* (--mflush 32 / 64, DEBUG bounds, wrong picture: pass 2's packet with
                                                      pass 1's TEX0 - no texture switch / CLUT reload; 64 also pass 1's
                                                      ALPHA - the two passes one key, both drawn) */
            for (u32 j = 1; j <= 4; j++) {
                u32 *b2 = nv_m(d, (vi[2] + j) & 0x3FFu);
                const u32 *b1 = nv_m(d, (top + 1u + j) & 0x3FFu);
                const u32 r = b2[2] & 0xFFu;
                if (r == 0x06u || r == 0x07u) { b2[0] = b1[0]; b2[1] = b1[1]; }
                else if ((ff12_mflush & 64) && (r == 0x42u || r == 0x43u)) { b2[0] = b1[0]; b2[1] = b1[1]; }
            }
        }
        if (!rec) { kick(vi[2] & 0x3FFu); mf_st[4]++; continue; }
        u32 *k = nv_m(d, vi[2]);
        const u32 k0 = k[0];
        k[0] |= 0x8000u;                           /* (the header alone) */
        kick(vi[2] & 0x3FFu);
        k[0] = k0;
        const uint64_t prim = (nv_m(d, vi[10])[1] >> 15) & 0x7FFu;
        if (ff12_b2_live) ff12_b2_native_other(prim);
        const u32 nb = (u32)(sizeof(E4RHdr) + sizeof(E4RItem)) + (u32)sizeof(E4RVtxT) * n0;
        uint8_t *b = ff12_to_e4_begin(nb);
        E4RHdr *hd = (E4RHdr *)(void *)b;
        hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
        E4RItem *it = (E4RItem *)(hd + 1);
        it->type = E4R_STRIPT; it->n = (uint16_t)n0; it->prim = (uint32_t)prim; it->adc = any; it->pad = ov[ps][n0 - 1].rgba;
        memcpy(it + 1, ov[ps], sizeof(E4RVtxT) * n0);
        ff12_to_e4_end();
        mf_st[1]++;
    }
    /* the registers as the program leaves them */
    memcpy(v->vf[1], x1, 16);
    v->vf[2][0] = nv_fb(s1); v->vf[2][1] = nv_fb(t1); v->vf[2][2] = nv_fb(q1); v->vf[2][3] = nv_fb(a1);
    v->vf[3][0] = nv_fb(s2); v->vf[3][1] = nv_fb(t2); v->vf[3][2] = nv_fb(q2); v->vf[3][3] = nv_fb(a2);
    v->vf[4][0] = nv_fb(n0x); v->vf[4][1] = nv_fb(n0y); v->vf[4][2] = nv_fb(nz); v->vf[4][3] = nv_fb(nw);
    memcpy(v->vf[5], rg1, 16);
    memcpy(v->vf[6], rg2, 16);
    memcpy(v->vf[26], pv, 12); v->vf[26][3] = w26;
    memcpy(v->vf[27], pv2, 12); v->vf[27][3] = w27;
    v->vf[28][0] = nv_fb(aa); v->vf[28][1] = nv_fb(c2); v->vf[28][2] = nv_m(d, 12)[2]; v->vf[28][3] = nv_m(d, 12)[3];
    memcpy(v->vf[29], nv_m(d, 9), 16);
    memcpy(v->vf[30], nv_m(d, 10), 16);
    memcpy(v->vf[31], nv_m(d, 28), 16);
    v->acc[0] = nv_fb(ax); v->acc[1] = nv_fb(ay); v->acc[2] = nv_fb(az); v->acc[3] = nv_fb(aw);
    memcpy(v->mlast, mac, 16); v->mmask = 15; v->mset = 1;
    v->q = nv_fb(q); v->qset = 1;
    v->ireg = 0x437F0000u;
    mf_st[0]++; mf_st[3] += i;
    {
        static uint64_t lf;
        if (hle_frame >= lf + 600) {
            lf = hle_frame;
            LOG("MFLUSH f%llu: --mflush %d unit b78e natively: calls %llu (vertices %llu, packets %llu, STRIPT records %llu); the translation: %llu\n",
                (unsigned long long)hle_frame, ff12_mflush, (unsigned long long)mf_st[0], (unsigned long long)mf_st[3],
                (unsigned long long)mf_st[4], (unsigned long long)mf_st[1], (unsigned long long)mf_st[2]);
            if (ff12_mflush & 16)
                LOG("MFUSE f%llu: fused calls %llu (two textures %llu); two passes: headers %llu, triangles overlap %llu, too many triangles %llu, two textures without the back-end %llu\n",
                    (unsigned long long)hle_frame, (unsigned long long)mfu_st[0], (unsigned long long)mfu_st[5],
                    (unsigned long long)mfu_st[1], (unsigned long long)mfu_st[2], (unsigned long long)mfu_st[3],
                    (unsigned long long)mfu_st[4]);
        }
    }
    return 0x16f;
}

/* ================================================================== the table, the option, the check */
typedef struct {
    uint64_t unit;                                 /* the translated unit's id (ff12_vu1.c) */
    int bit;                                       /* its --nfx bit */
    int (*run)(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick);   /* ran: the TPC it leaves (after the E bit's delay
                                                                 slot); -1 = not an entry of this program */
    const char *what;
    int (*ref)(NfxVu *v, uint8_t *d, u32 pc, NfxKick kick);   /* (host: the reference form, FF12_NFXREF=1) */
} NfxProg;
#ifdef HLE_VITA
#define REF(f) NULL
#else
#define REF(f) f
#endif
static const NfxProg progs[] = {
    {0xb25ff809ba022e22ull, 1, b25f_run, "clipped triangles (f8ee1c56: explosion particles)", REF(b25r_run)},
    {0xccf50b3f76ea638cull, 2, ccf5_run, "E4 soft shadow rings (68da417e, e36a7533, f658131a)", NULL},
    {0x5f299747317033e3ull, 4, p5f2_run, "line sparks (18fc4111, 4fe8153e, 9e30e2f8 ...)", NULL},
    {0x7429be93ae017716ull, 8, p742_run, "strip vertices (47b3544c, cec516fd, e936d597 ...)", NULL},
    {0x0c40b5e1a08bed5cull, 16, p0c4_run, "rotated sprites, 2D clipped (6e783959, 5699d93a, 35ab53e7 ...)", NULL},
    {0xf42fc409326647a5ull, 32, pf42_run, "particle strips (5603bad4, 541e8966, a4d07cfc ...)", NULL},
    {0xe1149e2d206fe36full, 64, pe11_run, "rotating sprites (9c178391, e037e10a, d8791430 ...)", NULL},
    {0x06426683d73ce055ull, 128, p064_run, "rotated 2D vertices (211b8aa9 ...)", NULL},
    {0xa8a7a071ef72f583ull, 256, pa8a_run, "framed sprite particles (832ea4c9, a078f144 ...)", NULL},
    {0x76c395f2f1bf784bull, 512, ff12_nwater_run, "water surface grid (5025a86f, f6f53240, 25ae8ed4 ...)", NULL},
    {0x50d371ec11eb1310ull, 1024, ff12_nrib_run, "fire ribbon set-up (44041f49, 87d36fad, f02bd08b ...)", NULL},
    {0x7332513262b3e432ull, 2048, ff12_nribd_run, "fire ribbon strips (44041f49, 87d36fad, f02bd08b ... @628)", NULL},
    {0xb78e3c168f8e977cull, 4096, pb78_run, "two-pass lit strips (fd1f72ae, 808dc135: Mateus f7500-8000)", NULL},
};
#define NPROGS (int)(sizeof progs / sizeof progs[0])
_Static_assert(sizeof progs / sizeof progs[0] <= 16, "the stats arrays hold 16 programs");

int ff12_nfx_opt = -1;                             /* --nfx (pack_main.c) */
static int nfx_mode = -1, nfx_chk, nfx_ref;        /* the bits; FF12_NFX=check; FF12_NFXREF=1 */
static uint64_t st_calls[16];
#ifndef HLE_VITA
static uint64_t st_chk[16], st_bad_pkt, st_bad_mem, st_bad_reg, st_ns_n[16], st_ns_t[16];
static inline uint64_t nfx_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static uint64_t ck_t0;
#endif
static void nfx_init(void)
{
    if (nfx_mode >= 0) return;
    nfx_ref = e4_ref = getenv("FF12_NFXREF") != NULL;
    const char *e = getenv("FF12_NFX");
#ifndef HLE_VITA
    if (e && !strncmp(e, "check", 5)) { nfx_chk = 1; nfx_mode = e[5] == ':' ? atoi(e + 6) : 0xFFFF; return; }
#endif
    nfx_mode = ff12_nfx_opt >= 0 ? ff12_nfx_opt : e ? atoi(e) : FF12_DEF_NFX;
    if ((ff12_b16v & 3) || ff12_sv7) nfx_mode |= 8;              /* (--b16v 1: unit 7429 natively, the float-local loop) */
    { extern int ff12_rib_on(void), ff12_rib_own; if ((ff12_rib_on() & 1) && !(nfx_mode & 2048)) { nfx_mode |= 2048; ff12_rib_own = 1; } }   /* (--rib 1: the ribbon strips' records; the set-up and other calls: the translation) */
    if ((ff12_sv8 & 5) && !(nfx_mode & 32)) { nfx_mode |= 32; nfx_sv8_own = 1; }   /* (--sv8 1: unit f42f's records; other calls translated) */
    if (ff12_mflush && !(nfx_mode & 4096)) nfx_mode |= 4096;   /* (--mflush: unit b78e natively, lane MFLUSH) */
    if (nfx_mode) {
        LOG("NFX: native effect VU1 programs (--nfx %d%s):", nfx_mode, nfx_chk ? ", checked against the translation" : "");
        for (int k = 0; k < NPROGS; k++) if (nfx_mode & progs[k].bit) LOG(" [%s]", progs[k].what);
        LOG("\n");
    }
}

int ff12_nfx_mode(void) { nfx_init(); return nfx_mode; }   /* (pack_main.c CONFIG) */
/* --v1bench (ff12_v1bench.c): a unit's --nfx bit (0: none); its native run whatever --nfx is (-1: none / not its entry) */
int ff12_nfx_unit_bit(uint64_t unit)
{
    for (int k = 0; k < NPROGS; k++) if (progs[k].unit == unit) return progs[k].bit;
    return 0;
}
int ff12_nfx_bench_native(uint64_t unit, NfxVu *v, uint8_t *d, u32 pc, NfxKick kick)
{
    for (int k = 0; k < NPROGS; k++) if (progs[k].unit == unit) return progs[k].run(v, d, pc, kick);
    return -1;
}
static void nfx_noentry(int k, uint32_t addr)       /* an entry of a converted unit the native program does not take */
{
    static int n;
    if (n++ < 16) LOG("NFX: [%s] entry 0x%x not taken natively (f%llu)\n", progs[k].what, addr, (unsigned long long)hle_frame);
}
static const NfxProg *find(uint64_t unit)
{
    for (int k = 0; k < NPROGS; k++) if (progs[k].unit == unit) return (nfx_mode & progs[k].bit) ? &progs[k] : NULL;
    return NULL;
}

#ifndef HLE_VITA                                   /* (the check: host only - its buffers are 1.2 MB) */
/* the check's records: the packets each run kicks (at kick time) */
#define CK_KMAX 64
#define CK_QW 600
typedef struct { u32 at, n; u32 q[CK_QW][4]; } CkKick;
static CkKick ck_n[CK_KMAX], ck_t[CK_KMAX];
static int ck_nn, ck_nt, ck_active;
static uint8_t *ck_data;
static uint8_t ck_mem[16384];
static R5900VU0 ck_regs;
static int ck_idx;
static uint32_t ck_pkt_len(const uint8_t *d, u32 qw)
{
    u32 n = 0;
    for (int guard = 0; guard < 64 && n < CK_QW; guard++) {
        uint64_t t;
        memcpy(&t, d + 16 * ((qw + n) & 0x3FF), 8);
        u32 nloop = (u32)(t & 0x7FFF), eop = (u32)(t >> 15) & 1, flg = (u32)(t >> 58) & 3, nreg = (u32)(t >> 60) & 15;
        if (!nreg) nreg = 16;
        u32 dn = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
        n += 1 + dn;
        if (eop) break;
    }
    return n < CK_QW ? n : CK_QW;
}
static void ck_rec(CkKick *k, int *nk, const uint8_t *d, u32 qw)
{
    if (*nk >= CK_KMAX) { (*nk)++; return; }
    CkKick *p = &k[(*nk)++];
    p->at = qw & 0x3FF;
    p->n = ck_pkt_len(d, qw);
    for (u32 i = 0; i < p->n; i++) memcpy(p->q[i], d + 16 * ((qw + i) & 0x3FF), 16);
}
static void ck_kick_native(uint32_t qw) { ck_rec(ck_n, &ck_nn, ck_mem, qw); }
#endif

static R5900VU0 *nfx_regs(R5900Ctx *c) { return &c->vu0; }
static R5900Ctx *nfx_rt_ctx;                       /* (the retired units' kicks: the context they were called with) */
static void nfx_kick_rt(uint32_t qw) { rt_vu1_xgkick(nfx_rt_ctx, qw); }

void ff12_nfx_stats(void);
#ifndef HLE_VITA
static int klog_n;
static uint8_t *klog_data;
static NfxKick klog_kick;
static void klog_k(uint32_t qw)
{
    if (klog_n > 0) {
        klog_n--;
        u32 n = 0;
        for (int g = 0; g < 8 && n < 40; g++) {
            const u32 *t = nv_m(klog_data, qw + n);
            u32 nloop = t[0] & 0x7FFF, eop = (t[0] >> 15) & 1, flg = (t[1] >> 26) & 3, nreg = (t[1] >> 28) & 15;
            if (!nreg) nreg = 16;
            u32 dn = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
            LOG("NFXKLOG  kick %03x+%u tag %08x %08x %08x %08x (nloop %u eop %u pre %u prim %x flg %u nreg %u)\n", qw, n, t[0], t[1],
                t[2], t[3], nloop, eop, (t[1] >> 14) & 1, (t[1] >> 15) & 0x7FF, flg, nreg);
            for (u32 i = 1; i <= dn && i <= 12; i++) {
                const u32 *w = nv_m(klog_data, qw + n + i);
                LOG("NFXKLOG    %08x %08x %08x %08x\n", w[0], w[1], w[2], w[3]);
            }
            n += 1 + dn;
            if (eop) break;
        }
    }
    klog_kick(qw);
}
#endif
/* before a call: 1 = the native program ran (the translation does not run); 0 = run the translation (and, checked,
   ff12_nfx_post compares) */
static int e4r_run(const NfxProg *p, NfxVu *v, uint8_t *d, u32 pc, NfxKick kick);   /* (--e4rec, below) */
FF12_HOT int ff12_nfx_run(R5900Ctx *c, uint64_t unit, uint64_t img, uint32_t addr, uint8_t *data, void (*kick)(uint32_t qw))
{
    if (nfx_mode < 0) nfx_init();
#ifndef HLE_VITA
    {   /* host debug FF12_NFXMAP=1: each (image, entry) -> translated unit, once; FF12_NFXDUMP=<image prefix>: its micro
           memory to nfx_<image>.bin (work/vu1 has only the images that were captured untranslated) */
        static int on = -1;
        static const char *dump;
        if (on < 0) { on = getenv("FF12_NFXMAP") != NULL; dump = getenv("FF12_NFXDUMP"); }
        static struct { uint64_t img; uint32_t addr; } seen[4096];
        static int ns;
        if (on || dump) {
            int k = 0;
            while (k < ns && !(seen[k].img == img && seen[k].addr == addr)) k++;
            if (k == ns && ns < 4096) {
                seen[ns].img = img; seen[ns++].addr = addr;
                if (on) LOG("NFXMAP image %016llx entry 0x%x -> unit %016llx (f%llu)\n", (unsigned long long)img, addr,
                            (unsigned long long)unit, (unsigned long long)hle_frame);
                char hx[17];
                snprintf(hx, sizeof hx, "%016llx", (unsigned long long)img);
                if (dump && !strncmp(hx, dump, strlen(dump))) {
                    extern uint8_t *rt_vu1_micro_mem(void);
                    char fn[64];
                    snprintf(fn, sizeof fn, "nfx_%s.bin", hx);
                    FILE *f = fopen(fn, "wb");
                    if (f) { fwrite(rt_vu1_micro_mem(), 1, 16384, f); fclose(f); }
                }
            }
        }
    }
#endif
    {   /* lane VFLUSH (ff12_vflush.c): units 9db7 / 7bae - the census, --vfcap, --vflush 1 natively */
        extern int ff12_vf_unit(uint64_t unit), ff12_vflush;
        extern void ff12_vf_pre(const R5900VU0 *r, uint64_t unit, uint32_t addr, const uint8_t *d);
        extern int ff12_vflush_run(NfxVu *v, uint8_t *d, uint32_t pc, void (*kick)(uint32_t qw), uint64_t unit);
#ifndef HLE_VITA
        { static int rp; if (!rp) { rp = 1; extern void ff12_vf_replay(R5900Ctx *c); ff12_vf_replay(c); } }   /* (host FF12_VFREPLAY) */
#endif
        if (ff12_vf_unit(unit)) {
            ff12_vf_pre(&c->vu0, unit, addr, data);
            {   /* --npart (lane NPART): 7bae's kick modes C / E as batched native triangles (ff12_vflush.c) */
                extern int ff12_npart, ff12_npart_call(R5900Ctx *c, uint32_t addr, uint8_t *d);
                if (ff12_npart && unit == 0x7bae602e14424516ull && ff12_npart_call(c, addr, data)) return 1;
            }
            if ((ff12_vflush & 3) == 2) {          /* --vflush 2: the translation, its kicks joined (ff12_vflush.c) */
                extern int ff12_vflush_tr(R5900Ctx *c, uint64_t unit, uint32_t addr, uint8_t *data);
                if (ff12_vflush_tr(c, unit, addr, data)) return 1;
            }
            if (ff12_vflush & 1) {
                NfxVu fv;
                nv_load(&fv, nfx_regs(c));
                int tpc = ff12_vflush_run(&fv, data, addr >> 3, kick, unit);
                if (tpc >= 0) { nv_store(&fv, nfx_regs(c), (u32)tpc); return 1; }
            }
        }
    }
#ifndef HLE_VITA
    if (unit == 0xcbec3854be3b506dull && getenv("FF12_CBCEN")) {   /* host debug FF12_CBCEN=1 (lane SV8): unit cbec's call shapes */
        static struct { u32 h[44]; uint64_t n; } sh[64];
        static int nsh;
        static uint64_t calls, verts, adcin, lf;
        const u32 top = rt_vu1_top & 0x3FFu, n = nv_m(data, top)[0] & 0xFFFFu;
        calls++; verts += n;
        for (u32 i = 0; i < n; i++) if (nv_m(data, top + 7 + 3 * i + 2)[3] & 0x8000u) adcin++;
        u32 h[44];
        for (int k = 0; k < 11; k++) memcpy(h + 4 * k, nv_m(data, 13 + (u32)k), 16);
        int s = 0;
        while (s < nsh && memcmp(sh[s].h, h, sizeof h)) s++;
        if (s == nsh && nsh < 64) {
            memcpy(sh[s].h, h, sizeof h); sh[s].n = 0; nsh++;
            LOG("CBCEN f%llu shape %d: n %u top %03x 1.w %08x addr %x; 13-23:", (unsigned long long)hle_frame, s, n, top, nv_m(data, 1)[3], addr);
            for (int k = 0; k < 44; k++) LOG("%s%08x", (k & 3) ? " " : " | ", h[k]);
            LOG("\n");
        }
        if (s < nsh) sh[s].n++;
        if (hle_frame >= lf + 1500) {
            lf = hle_frame;
            LOG("CBCEN f%llu calls %llu vertices %llu input-ADC %llu; shapes:", (unsigned long long)hle_frame, (unsigned long long)calls,
                (unsigned long long)verts, (unsigned long long)adcin);
            for (int k = 0; k < nsh; k++) LOG(" %d:%llu", k, (unsigned long long)sh[k].n);
            LOG("\n");
        }
    }
#endif
    if (unit == 0xe1149e2d206fe36full) {           /* --nrot (lane NROT, ff12_nrot.c): the rotated sprites as batched native triangles */
        extern int ff12_nrot, ff12_nrot_call(R5900Ctx *c, uint32_t addr, uint8_t *d);
        if ((ff12_nrot & 1) && ff12_nrot_call(c, addr, data)) return 1;
    }
    if (unit == 0xcbec3854be3b506dull && (ff12_sv8 & 10)) {   /* --sv8 2: unit cbec as records (else the translation) */
        NfxVu fv;
        nv_load(&fv, nfx_regs(c));
        int tpc = (ff12_sv8 & 8) ? pcbec_rec2(&fv, data, addr >> 3, kick) : pcbec_rec(&fv, data, addr >> 3, kick);
        if (tpc >= 0) { nv_store(&fv, nfx_regs(c), (u32)tpc); return 1; }
    }
    if (unit == 0x76c395f2f1bf784bull && ff12_wgpu_want() && !(ff12_v1rec_opt > 0 && (ff12_v1rec_opt & 1))) {   /* --wgpu
                                                      (ff12_nwater.c): the water surface's waves on the GPU */
        NfxVu fv;
        nv_load(&fv, nfx_regs(c));
        int tpc = ff12_nwater_gpu(&fv, data, addr >> 3, kick, img);
        if (tpc >= 0) { nv_store(&fv, nfx_regs(c), (u32)tpc); return 1; }   /* (else: as before) */
    }
    if (unit == 0x76c395f2f1bf784bull && ff12_wflat_on()) {   /* --wflat (ff12_nwater.c): the water surface flat and coarse */
        NfxVu fv;
        nv_load(&fv, nfx_regs(c));
        int tpc = ff12_nwater_flat(&fv, data, addr >> 3, kick, img);
        if (tpc >= 0) { nv_store(&fv, nfx_regs(c), (u32)tpc); return 1; }   /* (else not the water: as before) */
    }
    if (!nfx_mode) return 0;
    const NfxProg *p = find(unit);
    if (!p) return 0;
    NfxVu v;
#ifndef HLE_VITA
    if (nfx_chk) {
        memcpy(ck_mem, data, sizeof ck_mem);
        nv_load(&v, nfx_regs(c));
        ck_nn = ck_nt = 0;
        uint64_t t0 = nfx_ns();
        int tpc = (nfx_ref && p->ref ? p->ref : p->run)(&v, ck_mem, addr >> 3, ck_kick_native);
        if (tpc < 0) { nfx_noentry((int)(p - progs), addr); return 0; }
        st_ns_n[p - progs] += nfx_ns() - t0;
        ck_regs = *nfx_regs(c);
        nv_store(&v, &ck_regs, (u32)tpc);
        ck_data = data;
        ck_idx = (int)(p - progs);
        ck_active = 1;
        ck_t0 = nfx_ns();
        return 0;
    }
#endif
    nv_load(&v, nfx_regs(c));
#ifndef HLE_VITA
    {   /* host debug FF12_NFXKLOG=<unit hex prefix>:<from frame>:<kicks>: the packets the native runs kick */
        static int init;
        static char pre[17];
        static long long from;
        if (!init) {
            init = 1;
            const char *e = getenv("FF12_NFXKLOG");
            if (e && sscanf(e, "%16[0-9a-f]:%lld:%d", pre, &from, &klog_n) != 3) klog_n = 0;
        }
        char hx[17];
        snprintf(hx, sizeof hx, "%016llx", (unsigned long long)unit);
        if (klog_n > 0 && (long long)hle_frame >= from && !strncmp(hx, pre, strlen(pre))) {
            klog_data = data;
            klog_kick = kick;
            LOG("NFXKLOG f%llu unit %s entry 0x%x TOP %03x\n", (unsigned long long)hle_frame, hx, addr, rt_vu1_top);
            kick = klog_k;
        }
    }
#endif
    int tpc = p->bit == 2 && ff12_e4rec_on() && !nfx_ref ? e4r_run(p, &v, data, addr >> 3, kick)   /* (--e4rec) */
                                                       : (nfx_ref && p->ref ? p->ref : p->run)(&v, data, addr >> 3, kick);
    if (tpc < 0) { nfx_noentry((int)(p - progs), addr); return 0; }
    nv_store(&v, nfx_regs(c), (u32)tpc);
    st_calls[p - progs]++;
    static uint64_t last;
    if (hle_frame >= last + 600) { last = hle_frame; ff12_nfx_stats(); }
    return 1;
}
#ifndef HLE_VITA
/* an XGKICK of the translation during a checked call */
void ff12_nfx_kick(const uint8_t *data, uint32_t qw)
{
    if (ck_active) ck_rec(ck_t, &ck_nt, data, qw);
}
/* after the translated call (checked) */
void ff12_nfx_post(R5900Ctx *c)
{
    if (!ck_active) return;
    ck_active = 0;
    int k = ck_idx;
    st_ns_t[k] += nfx_ns() - ck_t0;
    st_chk[k]++;
    int bad = ck_nn != ck_nt, kb = -1;
    for (int i = 0; i < ck_nn && i < ck_nt && i < CK_KMAX && !bad; i++)
        if (ck_n[i].at != ck_t[i].at || ck_n[i].n != ck_t[i].n || memcmp(ck_n[i].q, ck_t[i].q, 16 * ck_n[i].n)) { bad = 1; kb = i; }
    if (bad) {
        st_bad_pkt++;
        if (st_bad_pkt <= 10) {
            LOG("NFX check f%llu [%s]: packets differ: native %d kicks, translation %d", (unsigned long long)hle_frame,
                progs[k].what, ck_nn, ck_nt);
            if (kb >= 0) {
                LOG("; kick %d at %03x+%u / %03x+%u", kb, ck_n[kb].at, ck_n[kb].n, ck_t[kb].at, ck_t[kb].n);
                int shown = 0;
                for (u32 i = 0; i < ck_n[kb].n && shown < 4; i++)
                    if (memcmp(ck_n[kb].q[i], ck_t[kb].q[i], 16)) {
                        shown++;
                        LOG(" [+%u t %08x %08x %08x %08x n %08x %08x %08x %08x]", i, ck_t[kb].q[i][0], ck_t[kb].q[i][1],
                            ck_t[kb].q[i][2], ck_t[kb].q[i][3], ck_n[kb].q[i][0], ck_n[kb].q[i][1], ck_n[kb].q[i][2],
                            ck_n[kb].q[i][3]);
                    }
            }
            LOG("\n");
        }
    }
    if (memcmp(ck_mem, ck_data, sizeof ck_mem)) {
        st_bad_mem++;
        if (st_bad_mem <= 10) {
            LOG("NFX check f%llu [%s]: memory differs:", (unsigned long long)hle_frame, progs[k].what);
            int shown = 0;
            for (u32 i = 0; i < 1024 && shown < 6; i++)
                if (memcmp(ck_mem + 16 * i, ck_data + 16 * i, 16)) {
                    const u32 *a = (const u32 *)(ck_data + 16 * i), *b = (const u32 *)(ck_mem + 16 * i);
                    LOG(" [%03x t %08x %08x %08x %08x n %08x %08x %08x %08x]", i, a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
                    shown++;
                }
            LOG("\n");
        }
    }
    const R5900VU0 *r = nfx_regs(c);
    int rb = 0;
    char what[256];
    int wn = 0;
    what[0] = 0;
    for (int i = 1; i < 32; i++)
        if (memcmp(&r->vf[i], &ck_regs.vf[i], 16)) {
            rb = 1;
            if (wn < 200) wn += snprintf(what + wn, sizeof what - wn, " vf%d(t %08x %08x %08x %08x n %08x %08x %08x %08x)", i,
                                          r->vf[i].w[0], r->vf[i].w[1], r->vf[i].w[2], r->vf[i].w[3], ck_regs.vf[i].w[0],
                                          ck_regs.vf[i].w[1], ck_regs.vf[i].w[2], ck_regs.vf[i].w[3]);
        }
    if (memcmp(&r->acc, &ck_regs.acc, 16)) { rb = 1; if (wn < 200) wn += snprintf(what + wn, sizeof what - wn, " acc"); }
    static const int vis[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 21, 22, 26};
    for (unsigned j = 0; j < sizeof vis / sizeof vis[0]; j++)
        if (r->vi[vis[j]] != ck_regs.vi[vis[j]]) {
            rb = 1;
            if (wn < 200) wn += snprintf(what + wn, sizeof what - wn, " vi%d(t %x n %x)", vis[j], r->vi[vis[j]], ck_regs.vi[vis[j]]);
        }
    if (rb) {
        st_bad_reg++;
        if (st_bad_reg <= 10) LOG("NFX check f%llu [%s]: registers differ:%s\n", (unsigned long long)hle_frame, progs[k].what, what);
    }
    static uint64_t bucket;
    if (hle_frame / 50 != bucket) {
        bucket = hle_frame / 50;
        LOG("NFX check f%llu:", (unsigned long long)hle_frame);
        for (int j = 0; j < NPROGS; j++)
            if (st_chk[j]) LOG(" [%s] %llu calls (native %.1f us a call, translation %.1f)", progs[j].what, (unsigned long long)st_chk[j],
                               st_ns_n[j] / 1e3 / st_chk[j], st_ns_t[j] / 1e3 / st_chk[j]);
        LOG("; p5f particles %llu steps %llu lines %llu segments %llu", (unsigned long long)p5f_cnt[0], (unsigned long long)p5f_cnt[1],
            (unsigned long long)p5f_cnt[2], (unsigned long long)p5f_cnt[3]);
        LOG("; b25f vertices %llu, clipped %llu, edges %llu, crossings %llu, kicks %llu, empty %llu", (unsigned long long)b25f_cnt[0],
            (unsigned long long)b25f_cnt[1], (unsigned long long)b25f_cnt[2], (unsigned long long)b25f_cnt[3], (unsigned long long)b25f_cnt[4], (unsigned long long)b25f_cnt[5]);
        LOG("; packets differ %llu, memory differs %llu, registers differ %llu\n", (unsigned long long)st_bad_pkt,
            (unsigned long long)st_bad_mem, (unsigned long long)st_bad_reg);
    }
}
#else
void ff12_nfx_kick(const uint8_t *data, uint32_t qw) { (void)data; (void)qw; }
void ff12_nfx_post(R5900Ctx *c) { (void)c; }
#endif
/* ================================================================== --e4rec (ff12_e4rec.h): unit ccf5's kicks as a
   record for the GS side. The packets are read where they lie in VU1 memory (wrapping at 1024 quadwords, as the GS
   side's PATH1 walk reads them), each one checked whole before any of it is taken. */
void ff12_b2_reg(int r, uint64_t v);               /* (ff12_b2.c: B2's register shadow written as by an A+D write) */
extern uint16_t ff12_gsp_src;
void ff12_to_e4(const void *rec, uint32_t nb);     /* pack_main.c: the GS side, in the order of everything handed on */
int ff12_e4rec = -1;
int ff12_e4rec_on(void)
{
    if (ff12_e4rec < 0) { const char *e = getenv("FF12_E4REC"); ff12_e4rec = e ? atoi(e) : FF12_DEF_E4REC; }
#ifdef HLE_VITA                                    /* (cut the cord: the Vita has no GIF path for E4's kicks) */
    if (ff12_e4rec != 1 && ff12_e4rec != 2 && ff12_e4rec != 3 && ff12_e4rec != 9) {
        LOG("E4REC: --e4rec %d: the Vita draws E4 from its record only (--e4rec %d)\n", ff12_e4rec, FF12_DEF_E4REC);
        ff12_e4rec = FF12_DEF_E4REC;
    }
#endif
    return ff12_e4rec;
}
#define E4R_CAP (32u << 10)
static uint8_t e4r_buf[E4R_CAP] __attribute__((aligned(16)));
static uint32_t e4r_n = sizeof(E4RHdr), e4r_items;
static const uint8_t *e4r_data;                    /* VU1 data memory of the call */
static NfxKick e4r_kick0;                          /* the call's own kick (the host: packets not taken go there) */
static uint64_t e4r_st[8];                         /* records, AD items, strips, vertices, packets not taken, bytes,
                                                      strips dropped (--e4rec 9), calls */
FF12_FB(e4rnt, "e4rec: packet not taken", e4r_st[4])
/* --e4n N (lane RIBE4, 2026-12-01; effects rule, not exact; default 0 = off): the --e4rings filter in the record build.
   E4's soft shadow per object is: mark (ALPHA 48, TEST ATST NEVER / FB_ONLY, vertex alpha >= 0x80, black: dest alpha := 1
   inside the volume), then K pairs [unmark (ALPHA 42, alpha < 0x80), darken (DATE + DATM 1, RGB_ONLY, ALPHA 44, a small
   vertex alpha toward black)] at shrinking scales (K = 4-5). With N > 0 the record keeps the mark and the first N pairs
   of each object; the N-th darken's vertex alpha takes the dropped rings' darkness (1 - (1 - a)^(1 + R), R = K - N, K
   the object's own pair count: a record is one object), so the core keeps its darkness and only the edge gets harder.
   The A+D writes of ALPHA_1 / TEST_1 (and _2) are synchronised lazily: only before a kept strip, and at the record's end,
   so a dropped pass leaves no item. Classified by the registers an A+D item set and the strip's first vertex (as
   ff12_gpu.c e4_class does); a record with an item of another type is passed on whole */
int ff12_e4n = -1;
static uint64_t e4n_st[6];                         /* records filtered, objects, strips dropped, strips kept, darkens compensated, passes through */
static int e4r_filt;                               /* the buffer holds ccf5's items (e4r_run) */
static uint8_t e4n_out[3 * E4R_CAP + 4096] __attribute__((aligned(16)));   /* (at most 2.5 x the input more: 4 synchronised registers a kept strip) */
static uint32_t e4n_tr[4], e4n_em[4] = {~0u, ~0u, ~0u, ~0u};              /* ALPHA_1 TEST_1 ALPHA_2 TEST_2: as the program wrote them; as kept items left them */
static int e4n_reg(uint64_t r) { return r == 0x42 ? 0 : r == 0x47 ? 1 : r == 0x43 ? 2 : r == 0x48 ? 3 : -1; }
static int e4n_class(int ctx, const E4RItem *it, const E4RVtx *v)   /* 1 mark, 2 unmark, 3 darken, 0 other */
{
    if ((it->prim & 64) == 0 || it->n == 0) return 0;
    const uint32_t t = e4n_tr[2 * ctx + 1], a = e4n_tr[2 * ctx] & 0xFF;
    if ((t & 0xF) != 1) return 0;
    const int afail = (int)((t >> 12) & 3), date = (int)((t >> 14) & 1), datm = (int)((t >> 15) & 1);
    if (date) return datm && afail == 3 && a == 0x44 ? 3 : 0;
    if (afail != 1) return 0;
    const uint32_t c = v[0].rgba, al = c >> 24;
    if (a == 0x48 && al >= 0x80 && !(c & 0xFFFFFF)) return 1;
    if (a == 0x42 && al < 0x80 && !(c & 0xFFFFFF)) return 2;
    return 0;
}
/* the record in e4r_buf filtered into e4n_out (hands it on); returns 0 when it was not taken (the caller sends it as it is) */
static int e4n_send(void)
{
    const int N = ff12_e4n;
    uint8_t cls[2048], kk[2048];
    uint16_t ob[2048];
    uint8_t objk[2048];
    uint32_t off = sizeof(E4RHdr), nit = e4r_items;
    if (nit > 2048) return 0;
    /* (lane E4NFIX 2026-12-02) the GS side's ALPHA / TEST are not ours between records: other draws (characters, the
       records of other units, a record of ccf5's sent whole) write them, so what the last kept item left (e4n_em) is
       unknown at a record's start - the first kept strip writes again each of the four the record has written so far (one it
       has not written stays as the GS side holds it, as with the record sent whole). Without this a kept mark / unmark
       strip drew in another draw's state: the black shadow volume from the feet down (Barheim, King Bomb) */
    static int e4n_old = -1;
#ifndef HLE_VITA
    if (e4n_old < 0) e4n_old = getenv("FF12_E4NOLD") ? 1 : 0;   /* (host debug: the bug as it was) */
#else
    e4n_old = 0;
#endif
    if (!e4n_old) memset(e4n_em, 0xFF, sizeof e4n_em);
    /* pass 1: classes, pair numbers, objects (the registers as the items set them) */
    uint32_t tr0[4]; memcpy(tr0, e4n_tr, sizeof tr0);
    int in = 0, r = 0, k = 0, no = 0;
    for (uint32_t i = 0; i < nit; i++) {
        const E4RItem *it = (const E4RItem *)(e4r_buf + off);
        cls[i] = kk[i] = 0; ob[i] = 0;
        if (it->type == E4R_AD) {
            const uint64_t *o = (const uint64_t *)(const void *)(it + 1);
            for (uint32_t j = 0; j < it->n; j++) { int x = e4n_reg(o[2 * j]); if (x >= 0) e4n_tr[x] = (uint32_t)o[2 * j + 1]; }
            off += (uint32_t)sizeof *it + 16u * it->n;
        } else if (it->type == E4R_STRIP) {
            const int c = e4n_class((int)((it->prim >> 9) & 1), it, (const E4RVtx *)(const void *)(it + 1));
            cls[i] = (uint8_t)c;
            if (!c) in = 0;
            else if (c == 1) { if (!in || r != 1) { in = 1; k = 0; if (no < 2047) no++; } r = 1; }
            else if (in) {
                if ((c == 2 && r != 2) || (c == 3 && r == 1)) k++;
                r = c;
            }
            kk[i] = (uint8_t)(in ? (k > 255 ? 255 : k) : 0); ob[i] = (uint16_t)(in ? no : 0);
            if (in) objk[no] = (uint8_t)(k > 255 ? 255 : k);
            off += (uint32_t)sizeof *it + 16u * it->n;
        } else { memcpy(e4n_tr, tr0, sizeof tr0); return 0; }   /* (another item type: untouched) */
    }
#ifndef HLE_VITA
    {   /* host debug FF12_E4NDUMP=1: the first records' items, by class */
        static int dn = -1;
        static long long df = 0;
        if (dn < 0) { const char *e = getenv("FF12_E4NDUMP"); dn = e ? 3 : 0; if (e) df = atoll(e); if (getenv("FF12_E4NDUMPN")) dn = atoi(getenv("FF12_E4NDUMPN")); }
        if (dn > 0 && (long long)hle_frame >= df) {
            dn--;
            LOG("E4NDUMP f%llu record: %u items, N %d\n", (unsigned long long)hle_frame, nit, N);
            uint32_t o2 = sizeof(E4RHdr);
            for (uint32_t i = 0; i < nit; i++) {
                const E4RItem *it = (const E4RItem *)(e4r_buf + o2);
                LOG("  %2u type %d n %u prim %x class %d k %d obj %d", i, it->type, it->n, it->prim, cls[i], kk[i], ob[i]);
                if (it->type == E4R_AD) { const uint64_t *o = (const uint64_t *)(const void *)(it + 1); for (uint32_t j = 0; j < it->n; j++) LOG(" [%llx=%llx]", (unsigned long long)o[2 * j], (unsigned long long)o[2 * j + 1]); }
                else {
                    const E4RVtx *vv = (const E4RVtx *)(const void *)(it + 1);
                    int x0 = 99999, y0 = 99999, x1 = -1, y1 = -1;
                    for (uint32_t j = 0; j < it->n; j++) { int x = (int)(vv[j].xy & 0xFFFF), y = (int)(vv[j].xy >> 16); if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
                    LOG(" v0 rgba %08x box %d,%d-%d,%d", vv[0].rgba, x0 / 16, y0 / 16, x1 / 16, y1 / 16);
                }
                LOG("\n");
                o2 += (uint32_t)sizeof *it + 16u * it->n;
            }
        }
    }
#endif
    /* pass 2: the output (e4n_tr is back to the start's values and runs through the items again) */
    uint32_t fin[4]; memcpy(fin, e4n_tr, sizeof fin);
    memcpy(e4n_tr, tr0, sizeof tr0);
    uint8_t *w = e4n_out + sizeof(E4RHdr);
    uint64_t pend[2 * 64];
    uint32_t np = 0, nout = 0, kept = 0, dropped = 0, wm = e4n_old ? 15u : 0u;   /* wm: the registers this record wrote */
    off = sizeof(E4RHdr);
    for (uint32_t i = 0; i < nit; i++) {
        const E4RItem *it = (const E4RItem *)(e4r_buf + off);
        const uint32_t pl = 16u * it->n;
        if (it->type == E4R_AD) {
            const uint64_t *o = (const uint64_t *)(const void *)(it + 1);
            for (uint32_t j = 0; j < it->n; j++) {
                int x = e4n_reg(o[2 * j]);
                if (x >= 0) { e4n_tr[x] = (uint32_t)o[2 * j + 1]; wm |= 1u << x; }
                else if (np < 64) { pend[2 * np] = o[2 * j]; pend[2 * np + 1] = o[2 * j + 1]; np++; }
                else { memset(e4n_em, 0xFF, sizeof e4n_em); return 0; }   /* (more than the list holds: cannot happen in ccf5's packets) */
            }
        } else {
            int drop = 0, comp = 0;
            const int c = cls[i];
            if (c && ob[i]) {
                if (c != 1 && kk[i] > N) drop = 1;
                else if (c == 3 && kk[i] == N && objk[ob[i]] > N) comp = 1;
            }
            if (drop) { dropped++; }
            else {
                uint64_t reg[2 * 70];
                uint32_t nr = 0;
                for (uint32_t j = 0; j < np; j++) { reg[2 * nr] = pend[2 * j]; reg[2 * nr + 1] = pend[2 * j + 1]; nr++; }
                np = 0;
                static const uint64_t rn[4] = {0x42, 0x47, 0x43, 0x48};
                for (int x = 0; x < 4; x++) if (((wm >> x) & 1) && e4n_tr[x] != e4n_em[x]) { reg[2 * nr] = rn[x]; reg[2 * nr + 1] = e4n_tr[x]; nr++; e4n_em[x] = e4n_tr[x]; }
                if (nr) {
                    E4RItem *a = (E4RItem *)(void *)w;
                    a->type = E4R_AD; a->n = (uint16_t)nr; a->prim = 0; a->adc = 0; a->pad = 0;
                    memcpy(a + 1, reg, 16u * nr);
                    w += sizeof *a + 16u * nr; nout++;
                }
                E4RItem *d = (E4RItem *)(void *)w;
                memcpy(d, it, sizeof *it + pl);
                if (comp) {
                    const uint32_t Rn = (uint32_t)objk[ob[i]] - (uint32_t)N;
                    E4RVtx *v = (E4RVtx *)(void *)(d + 1);
                    for (uint32_t j = 0; j <= it->n; j++) {
                        const uint32_t cc = j < it->n ? v[j].rgba : d->pad;
                        const double f = 1.0 - (double)(cc >> 24) / 128.0;
                        double g = 1.0;
                        for (uint32_t m = 0; m <= Rn; m++) g *= f;
                        int na = (int)(128.0 * (1.0 - g) + 0.5);
                        na = na > 255 ? 255 : na < 0 ? 0 : na;
                        const uint32_t nc = (cc & 0xFFFFFFu) | (uint32_t)na << 24;
                        if (j < it->n) v[j].rgba = nc; else d->pad = nc;
                    }
                    e4n_st[4]++;
                }
                w += sizeof *d + pl; nout++; kept++;
            }
        }
        off += (uint32_t)sizeof *it + pl;
    }
    (void)fin;
    int endsync = np != 0;
    for (int x = 0; x < 4; x++) if (((wm >> x) & 1) && e4n_tr[x] != e4n_em[x]) endsync = 1;
    if (endsync) {   /* the record's end: the registers as the program left them */
        uint64_t reg[2 * 70];
        uint32_t nr = 0;
        for (uint32_t j = 0; j < np; j++) { reg[2 * nr] = pend[2 * j]; reg[2 * nr + 1] = pend[2 * j + 1]; nr++; }
        static const uint64_t rn[4] = {0x42, 0x47, 0x43, 0x48};
        for (int x = 0; x < 4; x++) if (((wm >> x) & 1) && e4n_tr[x] != e4n_em[x]) { reg[2 * nr] = rn[x]; reg[2 * nr + 1] = e4n_tr[x]; nr++; e4n_em[x] = e4n_tr[x]; }
        E4RItem *a = (E4RItem *)(void *)w;
        a->type = E4R_AD; a->n = (uint16_t)nr; a->prim = 0; a->adc = 0; a->pad = 0;
        memcpy(a + 1, reg, 16u * nr);
        w += sizeof *a + 16u * nr; nout++;
    }
    E4RHdr *h = (E4RHdr *)(void *)e4n_out;
    h->nb = (uint32_t)(w - e4n_out); h->nitem = nout; h->gsp = ff12_gsp_src; h->pad = 0;
    e4n_st[0]++; e4n_st[1] += (uint64_t)no; e4n_st[2] += dropped; e4n_st[3] += kept;
    e4r_st[0]++; e4r_st[5] += h->nb;
    ff12_to_e4(e4n_out, h->nb);
    return 1;
}
static void e4r_flush(void)
{
    if (!e4r_items) return;
    if (e4r_filt && ff12_e4n > 0 && ff12_e4rec != 9 && e4n_send()) { e4r_n = sizeof(E4RHdr); e4r_items = 0; return; }
    if (e4r_filt) e4n_st[5]++;
    E4RHdr *h = (E4RHdr *)e4r_buf;
    h->nb = e4r_n; h->nitem = e4r_items; h->gsp = ff12_gsp_src; h->pad = 0;
    e4r_st[0]++; e4r_st[5] += e4r_n;
    ff12_to_e4(e4r_buf, e4r_n);
    e4r_n = sizeof(E4RHdr); e4r_items = 0;
}
static inline const uint32_t *e4r_q(uint32_t qw) { return (const uint32_t *)(e4r_data + 16 * (qw & 0x3FF)); }
static int e4r_reg_ok(uint32_t r)                  /* an A+D register the record may carry: no kick, transfer or CLUT load */
{
    switch (r) {
    case 0x00: case 0x04: case 0x05: case 0x0c: case 0x0d: case 0x06: case 0x07: case 0x16: case 0x17: case 0x1c:
    case 0x53: case 0x54: case 0x60: case 0x61: case 0x62: return 0;
    default: return r < 0x63;
    }
}
static int e4r_st_ok;                              /* (--v1rec: ST too, the strips then STRIPT items) */
static int e4r_has_st(uint64_t regs, uint32_t nreg)
{
    for (uint32_t j = 0; j < nreg; j++) if (((regs >> (4 * j)) & 15) == 2) return 1;
    return 0;
}
/* a packet's shape: 1 every tag is A+D or a PACKED triangle tag with PRE whose registers are RGBAQ / XYZF2 / XYZ2;
   *nq its quadwords */
static int e4r_shape(uint32_t qw, uint32_t *nq)
{
    uint32_t n = 0;
    for (int guard = 0; guard < 64; guard++) {
        const uint32_t *t = e4r_q(qw + n);
        uint32_t nloop = t[0] & 0x7FFF, eop = (t[0] >> 15) & 1, pre = (t[1] >> 14) & 1, prim = (t[1] >> 15) & 0x7FF;
        uint32_t flg = (t[1] >> 26) & 3, nreg = (t[1] >> 28) & 15;
        uint64_t regs = (uint64_t)t[2] | ((uint64_t)t[3] << 32);
        if (!nreg) nreg = 16;
        if (flg != 0) return 0;
        if (nreg == 1 && (regs & 15) == 0xE) {
            for (uint32_t i = 0; i < nloop; i++) if (!e4r_reg_ok(e4r_q(qw + n + 1 + i)[2] & 0xFF)) return 0;
        } else {
            uint32_t nxyz = 0, type = prim & 7;
            if (!pre || type < 3 || type > 5 || nloop * nreg > 1000) return 0;
            if (e4r_st_ok) {                       /* (--v1rec: ST and RGBAQ before the first XYZ: no vertex takes
                                                      a register value from before the record) */
                int st = 0, rg = 0;
                for (uint32_t j = 0; j < nreg; j++) {
                    uint32_t r = (uint32_t)(regs >> (4 * j)) & 15;
                    if (r == 4 || r == 5) { if (!rg || (!st && e4r_has_st(regs, nreg))) return 0; break; }
                    st |= r == 2; rg |= r == 1;
                }
            }
            for (uint32_t j = 0; j < nreg; j++) {
                uint32_t r = (uint32_t)(regs >> (4 * j)) & 15;
                if (r != 1 && r != 4 && r != 5 && !(r == 2 && e4r_st_ok)) return 0;
                nxyz += r == 4 || r == 5;
            }
            if (!nxyz) return 0;
        }
        n += 1 + nloop * nreg;
        if (n > 1024) return 0;
        if (eop) { *nq = n; return 1; }
    }
    return 0;
}
static uint32_t e4r_rgba;                           /* (--v1rec: RGBAQ / ST as the record's earlier strips left them) */
static float e4r_s, e4r_t, e4r_q0 = 1.0f;
static FF12_HOT void e4r_kick(uint32_t qw)
{
    uint32_t nq;
    if (!e4r_shape(qw, &nq)) {
        e4r_flush();
        if (e4r_st[4]++ < 8) {
            const uint32_t *t = e4r_q(qw);
            LOG("E4REC f%llu: packet not taken (tag %08x %08x %08x %08x)%s\n", (unsigned long long)hle_frame, t[0], t[1],
                t[2], t[3],
#ifdef HLE_VITA
                ": dropped"
#else
                ": sent as before"
#endif
            );
        }
#ifndef HLE_VITA
        e4r_kick0(qw);
#endif
        return;
    }
    if (e4r_n + 32 * nq + 16 * 64 > E4R_CAP) e4r_flush();   /* (the items: at most twice the quadwords - STRIPT's 32-byte
                                                      vertices - plus a header a tag) */
    int drop = ff12_e4rec == 9;
    for (uint32_t n = 0; n < nq;) {
        const uint32_t *t = e4r_q(qw + n);
        uint32_t nloop = t[0] & 0x7FFF, nreg = (t[1] >> 28) & 15, prim = (t[1] >> 15) & 0x7FF;
        uint64_t regs = (uint64_t)t[2] | ((uint64_t)t[3] << 32);
        if (!nreg) nreg = 16;
        E4RItem *it = (E4RItem *)(e4r_buf + e4r_n);
        if (nreg == 1 && (regs & 15) == 0xE) {     /* A+D: the passes' state */
            if (!nloop) { n++; continue; }
            uint64_t *o = (uint64_t *)(it + 1);
            for (uint32_t i = 0; i < nloop; i++) {
                const uint32_t *q = e4r_q(qw + n + 1 + i);
                uint64_t v = (uint64_t)q[0] | ((uint64_t)q[1] << 32), r = q[2] & 0xFF;
                o[2 * i] = r; o[2 * i + 1] = v;
                if (ff12_b2_live) ff12_b2_reg((int)r, v);   /* (B2's shadow: as its PATH1 walk would write them) */
            }
            it->type = E4R_AD; it->n = (uint16_t)nloop; it->prim = 0; it->adc = 0; it->pad = 0;
            e4r_n += (uint32_t)sizeof *it + 16 * nloop;
            e4r_items++;
            e4r_st[1]++;
        } else if (drop) {
            e4r_st[6]++;
        } else if (e4r_st_ok && e4r_has_st(regs, nreg)) {   /* (--v1rec) */
            if (ff12_b2_live) ff12_b2_native_other(prim);
            E4RVtxT *o = (E4RVtxT *)(it + 1);
            uint32_t nv = 0, rgba = e4r_rgba, any = 0, base = qw + n + 1;
            float cs = e4r_s, ct = e4r_t, cq = e4r_q0;
            for (uint32_t i = 0; i < nloop; i++)
                for (uint32_t j = 0; j < nreg; j++, base++) {
                    const uint32_t *w = e4r_q(base);
                    uint32_t r = (uint32_t)(regs >> (4 * j)) & 15;
                    if (r == 1) { rgba = (w[0] & 255) | (w[1] & 255) << 8 | (w[2] & 255) << 16 | (w[3] & 255) << 24; continue; }
                    if (r == 2) { memcpy(&cs, &w[0], 4); memcpy(&ct, &w[1], 4); memcpy(&cq, &w[2], 4); continue; }
                    E4RVtxT *x = &o[nv++];
                    x->xy = (w[0] & 0xFFFF) | (w[1] & 0xFFFF) << 16;
                    x->rgba = rgba; x->s = cs; x->t = ct; x->q = cq; x->pad = 0;
                    uint32_t adc = (w[3] >> 15) & 1;
                    any |= adc;
                    if (r == 4) { x->z = (w[2] >> 4) & 0xFFFFFF; x->fl = adc | 2 | ((w[3] >> 4) & 0xFF) << 8; }
                    else { x->z = w[2]; x->fl = adc; }
                }
            e4r_rgba = rgba; e4r_s = cs; e4r_t = ct; e4r_q0 = cq;
            it->type = E4R_STRIPT; it->n = (uint16_t)nv; it->prim = prim; it->adc = any; it->pad = rgba;
            e4r_n += (uint32_t)sizeof *it + (uint32_t)sizeof(E4RVtxT) * nv;
            e4r_items++;
            e4r_st[2]++; e4r_st[3] += nv;
        } else {                                   /* a strip: RGBAQ / XYZF2 / XYZ2 loops */
            if (ff12_b2_live) ff12_b2_native_other(prim);   /* (B2: the PRIM write and the vertex kicks: a barrier) */
            E4RVtx *o = (E4RVtx *)(it + 1);
            uint32_t nv = 0, rgba = 0, any = 0, base = qw + n + 1;
            for (uint32_t i = 0; i < nloop; i++)
                for (uint32_t j = 0; j < nreg; j++, base++) {
                    const uint32_t *w = e4r_q(base);
                    uint32_t r = (uint32_t)(regs >> (4 * j)) & 15;
                    if (r == 1) { rgba = (w[0] & 255) | (w[1] & 255) << 8 | (w[2] & 255) << 16 | (w[3] & 255) << 24; continue; }
                    E4RVtx *x = &o[nv++];
                    x->xy = (w[0] & 0xFFFF) | (w[1] & 0xFFFF) << 16;
                    x->rgba = rgba;
                    uint32_t adc = (w[3] >> 15) & 1;
                    any |= adc;
                    if (r == 4) { x->z = (w[2] >> 4) & 0xFFFFFF; x->fl = adc | 2 | ((w[3] >> 4) & 0xFF) << 8; }
                    else { x->z = w[2]; x->fl = adc; }
                }
            it->type = E4R_STRIP; it->n = (uint16_t)nv; it->prim = prim; it->adc = any; it->pad = rgba;   /* (pad: the last RGBAQ) */
            e4r_n += (uint32_t)sizeof *it + (uint32_t)sizeof(E4RVtx) * nv;
            e4r_items++;
            e4r_st[2]++; e4r_st[3] += nv;
        }
        n += 1 + nloop * nreg;
    }
}
/* the program's call with its kicks taken here (ff12_nfx_run, nfx_unit) */
static int e4r_run(const NfxProg *p, NfxVu *v, uint8_t *d, u32 pc, NfxKick kick)
{
    e4r_data = d;
    e4r_kick0 = kick;
    e4r_st[7]++;
    if (ff12_e4n < 0) {
        const char *e = getenv("FF12_E4N");
        ff12_e4n = e ? atoi(e) : FF12_DEF_E4N;
        if (ff12_e4n > 0) LOG("E4N: --e4n %d: E4 soft shadows with at most %d rings (record build; effects rule)\n", ff12_e4n, ff12_e4n);
    }
    e4r_filt = 1;
    int tpc = p->run(v, d, pc, e4r_kick);
    e4r_flush();
    e4r_filt = 0;
    return tpc;
}
/* --v1rec (ff12_e4rec.h): translated programs' kicks as E4 records */
int ff12_v1rec_opt = -1;
static int v1rec_mode = -1;
static uint64_t v1rec_st[4];                       /* kicks taken, not taken, records, calls */
FF12_FB(v1rnt, "v1rec: packet not taken", v1rec_st[1])
static const struct { uint64_t unit; int bit; } v1rec_units[] = {
    {0x76c395f2f1bf784bull, 1},                    /* the water surface (height grid, samples the frame copy) */
    {0xbda66cf833a25987ull, 2},                    /* the water's ripple ribbons */
};
/* --sv8 16 (lane SV8, 2026-11-29; near-exact): the GIF packets a chosen translated VU1 unit kicks (16: 66fa02c6, the
   trail generator; 32: f42f; 64: cbec) taken on the VIF1 side into one E4 record a packet - its A+D writes as AD items,
   its triangle strips / lists / fans (PACKED ST RGBAQ XYZF2 XYZ2) as STRIP7 items of window-space vertices (X Y / 16, Z,
   W 1 by an identity transform; the triangles by ADC and the strip restarts at PRE), with their texel and pixel boxes:
   the GS side copies them into a kind-8 batch (no GS vertices made). The program itself runs as before. Other packet
   shapes: sent as they are */
extern int ff12_sv8;
static int s8k_cur;
static uint64_t s8k_st[6];                         /* packets taken, refused, vertices, triangles, items, bytes */
static uint8_t s8k_buf[24u << 10] __attribute__((aligned(16)));
static uint16_t s8k_ix[3 * 512];
static int s8k_kick(const uint8_t *data, uint32_t qw)
{
    /* pass 1: the shape */
    uint32_t q = qw & 0x3FF, nq = 0, nvt = 0, nad = 0;
    uint64_t prim = 0;
    int have_prim = 0, eop = 0;
    while (!eop) {
        if (nq >= 0x400) return 0;
        const uint32_t *t = (const uint32_t *)(data + 16 * ((q + nq) & 0x3FF));
        const uint32_t nloop = t[0] & 0x7FFF, nreg0 = (t[1] >> 28) & 15, flg = (t[1] >> 26) & 3;
        const uint32_t nreg = nreg0 ? nreg0 : 16;
        const uint64_t regs = (uint64_t)t[2] | ((uint64_t)t[3] << 32);
        eop = (t[0] >> 15) & 1;
        if (flg != 0) return 0;
        if ((t[1] >> 14) & 1) { prim = (t[1] >> 15) & 0x7FF; have_prim = 1; }
        nq++;
        if (nreg == 1 && (regs & 15) == 0xE) {
            for (uint32_t i = 0; i < nloop; i++) {
                const uint32_t *w = (const uint32_t *)(data + 16 * ((q + nq + i) & 0x3FF));
                if ((w[2] & 0xFF) == 0x00 || (w[2] & 0xFF) >= 0x50) return 0;   /* (PRIM writes, transfers: not taken) */
            }
            nad += nloop; nq += nloop;
            continue;
        }
        int nx = 0;
        for (uint32_t j = 0; j < nreg; j++) {
            const uint32_t r = (uint32_t)(regs >> (4 * j)) & 15;
            if (r == 4 || r == 5) nx++;
            else if (r != 1 && r != 2 && r != 6 && r != 0xF) return 0;   /* (6: TEX0_1 in the vertex data, 66fa's quads) */
        }
        if (nx && (!have_prim || ((prim & 7) != 3 && (prim & 7) != 4 && (prim & 7) != 5) || (prim & 0x120))) return 0;
        nvt += nloop * (uint32_t)nx;
        nq += nloop * nreg;
    }
    if (!nvt || nvt > 1024) return 0;
    {
        static int ok = -1;
        if (ok < 0) { ok = ff12_gpu_strip7_ok(); LOG("SV8: --sv8 16/32/64: kicked packets as kind-8 records, the vertex shader %s\n", ok ? "ready" : "NOT available (the packets)"); }
        if (!ok) return 0;
    }
    if (nq > 0x400) return 0;
    /* pass 2: the record */
    uint8_t *b = s8k_buf;
    E4RHdr *hd = (E4RHdr *)(void *)b;
    uint32_t o = sizeof *hd, nit = 0;
    E4RItem *cur = NULL;                           /* (the open strip item) */
    E4RStrip7 *cc = NULL;
    float *vo = NULL;
    uint32_t nv = 0, ni = 0, sn = 0;               /* (the item's vertices, indices; vertices since the strip began) */
    float s = 0, tt = 0, qq = 1.0f;
    uint32_t rgba = 0;
    float s0 = 1e30f, t0 = 1e30f, s1 = -1e30f, t1 = -1e30f, x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    uint64_t iprim = 0, ltex = ~0ull;
    uint32_t s8k_rs = 0;                           /* (vertices to re-send at the next item's start) */
    float lastv[2][12];
#define S8K_FLUSH() do { if (nit) { hd->nb = o; hd->nitem = nit; hd->gsp = ff12_gsp_src; hd->pad = 0; \
        uint8_t *dst_ = ff12_to_e4_begin(o); memcpy(dst_, b, o); ff12_to_e4_end(); s8k_st[4] += nit; s8k_st[5] += o; \
        o = sizeof *hd; nit = 0; } } while (0)
#define S8K_CLOSE() do { if (cur) { \
        cc->ext[0] = s0; cc->ext[1] = t0; cc->ext[2] = s1; cc->ext[3] = t1; cc->bb[0] = x0; cc->bb[1] = y0; cc->bb[2] = x1; cc->bb[3] = y1; \
        cur->n = (uint16_t)nv; cur->adc = ni; \
        uint32_t ib = (2 * ni + 15) & ~15u; memcpy(b + o + 48u * nv, s8k_ix, 2 * ni); if (ib > 2 * ni) memset(b + o + 48u * nv + 2 * ni, 0, ib - 2 * ni); \
        o += 48u * nv + ib; s8k_st[3] += ni / 3; \
        if (!ni) { o -= 48u * nv + ib + (uint32_t)(sizeof(E4RItem) + sizeof(E4RStrip7)); nit--; } \
        cur = NULL; if (o > (8u << 10)) S8K_FLUSH(); } } while (0)
    eop = 0;
    uint32_t k = 0;
    while (!eop) {
        const uint32_t *t = (const uint32_t *)(data + 16 * ((q + k) & 0x3FF));
        const uint32_t nloop = t[0] & 0x7FFF, nreg0 = (t[1] >> 28) & 15, nreg = nreg0 ? nreg0 : 16;
        const uint64_t regs = (uint64_t)t[2] | ((uint64_t)t[3] << 32);
        eop = (t[0] >> 15) & 1;
        const int pre = (t[1] >> 14) & 1;
        k++;
        if (nreg == 1 && (regs & 15) == 0xE) {
            if (!nloop) continue;
            S8K_CLOSE();
            E4RItem *it = (E4RItem *)(void *)(b + o);
            uint64_t *ad = (uint64_t *)(it + 1);
            for (uint32_t i = 0; i < nloop; i++) {
                const uint32_t *w = (const uint32_t *)(data + 16 * ((q + k + i) & 0x3FF));
                const uint64_t v = (uint64_t)w[0] | ((uint64_t)w[1] << 32), r = w[2] & 0xFF;
                ad[2 * i] = r; ad[2 * i + 1] = v;
                if (ff12_b2_live) ff12_b2_reg((int)r, v);
            }
            it->type = E4R_AD; it->n = (uint16_t)nloop; it->prim = 0; it->adc = 0; it->pad = 0;
            o += (uint32_t)sizeof *it + 16 * nloop;
            nit++;
            k += nloop;
            continue;
        }
        if (pre) {
            const uint64_t np = (t[1] >> 15) & 0x7FF;
            if (cur && np != iprim) S8K_CLOSE();
            iprim = np; sn = 0; s8k_rs = 0;
            if (ff12_b2_live) ff12_b2_native_other(np);
        }
        for (uint32_t i = 0; i < nloop; i++)
            for (uint32_t j = 0; j < nreg; j++, k++) {
                const uint32_t r = (uint32_t)(regs >> (4 * j)) & 15;
                const uint32_t *w = (const uint32_t *)(data + 16 * ((q + k) & 0x3FF));
                if (r == 2) { memcpy(&s, &w[0], 4); memcpy(&tt, &w[1], 4); memcpy(&qq, &w[2], 4); continue; }
                if (r == 1) { rgba = (w[0] & 255) | (w[1] & 255) << 8 | (w[2] & 255) << 16 | (w[3] & 255) << 24; continue; }
                if (r == 6) {                      /* (TEX0_1 in the data: an AD item when it changes; the strip goes on) */
                    const uint64_t tv = (uint64_t)w[0] | ((uint64_t)w[1] << 32);
                    if (tv == ltex) continue;
                    ltex = tv;
                    const uint32_t keep = sn;
                    S8K_CLOSE();
                    E4RItem *it = (E4RItem *)(void *)(b + o);
                    uint64_t *ad = (uint64_t *)(it + 1);
                    ad[0] = 6; ad[1] = tv;
                    if (ff12_b2_live) ff12_b2_reg(6, tv);
                    it->type = E4R_AD; it->n = 1; it->prim = 0; it->adc = 0; it->pad = 0;
                    o += (uint32_t)sizeof *it + 16;
                    nit++;
                    s8k_rs = keep > 2 ? 2 : keep;  /* (the next item re-sends the strip's last two: the same triangles) */
                    continue;
                }
                if (r != 4 && r != 5) continue;
                if (!cur) {
                    cur = (E4RItem *)(void *)(b + o);
                    cur->type = E4R_STRIP7; cur->prim = (uint32_t)iprim; cur->pad = 0;
                    cc = (E4RStrip7 *)(cur + 1);
                    memset(cc, 0, sizeof *cc);
                    cc->m[0] = 1.0f; cc->m[5] = 1.0f; cc->m[10] = 1.0f;
                    cc->m[12] = 1.0f / 4096.0f; cc->m[13] = 1.0f / 4096.0f; cc->m[14] = 0.5f; cc->m[15] = 1.0f;
                    for (int l = 0; l < 4; l++) cc->cs[l] = 1.0f;
                    cc->box[0] = cc->box[1] = cc->box[2] = 1e30f;
                    o += (uint32_t)(sizeof(E4RItem) + sizeof(E4RStrip7));
                    vo = (float *)(void *)(b + o);
                    nv = ni = 0;
                    s0 = t0 = x0 = y0 = 1e30f; s1 = t1 = x1 = y1 = -1e30f;
                    nit++;
                    if (s8k_rs) {                  /* (the strip's last two, again: they make no triangle here) */
                        memcpy(vo, lastv[2 - s8k_rs], 48u * s8k_rs);
                        nv = sn = s8k_rs;
                        s8k_rs = 0;
                    }
                }
                const uint32_t X = w[0] & 0xFFFF, Y = w[1] & 0xFFFF, adc = (w[3] >> 15) & 1;
                const uint32_t Z = r == 4 ? (w[2] >> 4) & 0xFFFFFF : w[2];
                float *v = vo + 12 * nv;
                v[0] = s; v[1] = tt; v[2] = qq; v[3] = 0.0f;
                v[4] = (float)(rgba & 255); v[5] = (float)((rgba >> 8) & 255); v[6] = (float)((rgba >> 16) & 255); v[7] = (float)(rgba >> 24);
                v[8] = (float)X * (1.0f / 16.0f); v[9] = (float)Y * (1.0f / 16.0f); v[10] = (float)Z; v[11] = 0.0f;
                if (v[8] < x0) x0 = v[8];
                if (v[8] > x1) x1 = v[8];
                if (v[9] < y0) y0 = v[9];
                if (v[9] > y1) y1 = v[9];
                if (qq > 0.0f) {
                    const float ss = s / qq, ts = tt / qq;
                    if (ss < s0) s0 = ss;
                    if (ss > s1) s1 = ss;
                    if (ts < t0) t0 = ts;
                    if (ts > t1) t1 = ts;
                } else { s0 = t0 = 0.0f; s1 = t1 = 1.0f; }
                const uint32_t ty = (uint32_t)iprim & 7;
                sn++;
                if (!adc) {
                    if (ty == 4 && sn >= 3) { s8k_ix[ni] = (uint16_t)(nv - 2); s8k_ix[ni + 1] = (uint16_t)(nv - 1); s8k_ix[ni + 2] = (uint16_t)nv; ni += 3; }
                    else if (ty == 3 && sn % 3 == 0) { s8k_ix[ni] = (uint16_t)(nv - 2); s8k_ix[ni + 1] = (uint16_t)(nv - 1); s8k_ix[ni + 2] = (uint16_t)nv; ni += 3; }
                    else if (ty == 5 && sn >= 3) { s8k_ix[ni] = (uint16_t)(nv - (sn - 1)); s8k_ix[ni + 1] = (uint16_t)(nv - 1); s8k_ix[ni + 2] = (uint16_t)nv; ni += 3; }
                }
                memcpy(lastv[0], lastv[1], 48); memcpy(lastv[1], v, 48);
                nv++;
                if (nv >= 240) { s8k_rs = sn > 2 ? 2 : sn; S8K_CLOSE(); }   /* (an item's size: the next re-sends the last two) */
            }
    }
    S8K_CLOSE();
    S8K_FLUSH();
#undef S8K_CLOSE
#undef S8K_FLUSH
    s8k_st[0]++; s8k_st[2] += nvt;
    {
        static uint64_t lf;
        if (hle_frame >= lf + 600) {
            lf = hle_frame;
            LOG("SV8 f%llu: --sv8 16/32/64 packets as kind-8 records: %llu (vertices %llu, triangles %llu, items %llu, bytes %llu); refused %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)s8k_st[0], (unsigned long long)s8k_st[2], (unsigned long long)s8k_st[3],
                (unsigned long long)s8k_st[4], (unsigned long long)s8k_st[5], (unsigned long long)s8k_st[1]);
        }
    }
    return 1;
}
int ff12_v1rec_unit(uint64_t unit)
{
    s8k_cur = (unit == 0x66fa02c6e8e24dfdull && (ff12_sv8 & 16)) || (unit == 0xf42fc409326647a5ull && (ff12_sv8 & 32)) ||
              (unit == 0xcbec3854be3b506dull && (ff12_sv8 & 64));   /* (--sv8 16/32/64: this call's packets as kind-8 records) */
    if (s8k_cur) return 1;
    if (v1rec_mode < 0) {
        const char *e = getenv("FF12_V1REC");
        v1rec_mode = ff12_v1rec_opt >= 0 ? ff12_v1rec_opt : e ? atoi(e) : FF12_DEF_V1REC;
        LOG("V1REC: --v1rec %d: kicks of translated programs as E4 records (bits: 1 water surface, 2 water ripples)\n", v1rec_mode);
    }
    if (!v1rec_mode) return 0;
    for (unsigned k = 0; k < sizeof v1rec_units / sizeof v1rec_units[0]; k++)
        if (v1rec_units[k].unit == unit) { if (!(v1rec_mode & v1rec_units[k].bit)) return 0; v1rec_st[3]++; return 1; }
    return 0;
}
FF12_HOT int ff12_v1rec_kick(const uint8_t *data, uint32_t qw)
{
    if (s8k_cur) {
        if (s8k_kick(data, qw)) return 1;
        s8k_st[1]++;
#ifndef HLE_VITA
        static int nlog;                           /* (host: the first refused packets' tags) */
        if (nlog < 6) {
            nlog++;
            LOG("SV8 refused packet f%llu at %03x:", (unsigned long long)hle_frame, qw & 0x3FF);
            uint32_t qq = qw & 0x3FF;
            for (int n = 0; n < 6 && qq < 0x400; n++) {
                const uint32_t *t = (const uint32_t *)(data + 16 * qq);
                uint32_t nl = t[0] & 0x7FFF, nr = (t[1] >> 28) & 15;
                LOG(" [%08x %08x %08x %08x]", t[0], t[1], t[2], t[3]);
                if ((t[0] >> 15) & 1) break;
                qq += 1 + nl * (nr ? nr : 16);
            }
            LOG("\n");
        }
#endif
        return 0;
    }
    e4r_data = data;
    e4r_st_ok = 1;
    uint32_t nq;
    if (!e4r_shape(qw, &nq)) {                     /* (another shape: sent as a packet, after the record so far) */
        e4r_st_ok = 0;
        e4r_flush();
        v1rec_st[1]++;
        return 0;
    }
    /* (A+D packets: only when the shape check took them - TEX0, CLUT loads and transfers make it refuse) */
    e4r_kick(qw);
    e4r_st_ok = 0;
    v1rec_st[0]++;
    return 1;
}
void ff12_v1rec_end(void)
{
    if (s8k_cur) { s8k_cur = 0; return; }
    if (e4r_items) v1rec_st[2]++;
    e4r_flush();
    e4r_rgba = 0; e4r_s = e4r_t = 0.0f; e4r_q0 = 1.0f;
    static uint64_t last;
    if (v1rec_st[3] && hle_frame >= last + 600) {
        last = hle_frame;
        LOG("V1REC f%llu: calls %llu, kicks taken %llu, not taken %llu, records %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)v1rec_st[3], (unsigned long long)v1rec_st[0], (unsigned long long)v1rec_st[1], (unsigned long long)v1rec_st[2]);
    }
}
void ff12_e4rec_stats(void)
{
    if (!e4r_st[7]) return;
    LOG("E4REC f%llu (--e4rec %d): calls %llu, records %llu (%.1f KB), state items %llu, strips %llu, vertices %llu, "
        "strips dropped %llu, packets not taken %llu\n", (unsigned long long)hle_frame, ff12_e4rec,
        (unsigned long long)e4r_st[7], (unsigned long long)e4r_st[0], e4r_st[5] / 1024.0, (unsigned long long)e4r_st[1],
        (unsigned long long)e4r_st[2], (unsigned long long)e4r_st[3], (unsigned long long)e4r_st[6], (unsigned long long)e4r_st[4]);
    if (ff12_e4n > 0)
        LOG("E4N f%llu (--e4n %d): records %llu, objects %llu, strips kept %llu dropped %llu, darkens compensated %llu, records untouched %llu\n",
            (unsigned long long)hle_frame, ff12_e4n, (unsigned long long)e4n_st[0], (unsigned long long)e4n_st[1],
            (unsigned long long)e4n_st[3], (unsigned long long)e4n_st[2], (unsigned long long)e4n_st[4], (unsigned long long)e4n_st[5]);
}

/* the retired units (the Vita: pack.toml [build] vita_ldflags --defsym's each converted unit's symbol to its wrapper
   here and --gc-sections drops the translated code): the unit table's entry runs the native program - the same
   contract as a translated unit (0 ended, 1 not an entry), so the Vita has no translated path for these programs
   whatever --nfx says */
static int nfx_unit(R5900Ctx *c, int k, uint32_t addr)
{
    NfxVu v;
    nv_load(&v, &c->vu0);
    nfx_rt_ctx = c;
    int tpc = progs[k].bit == 2 && ff12_e4rec_on() ? e4r_run(&progs[k], &v, rt_vu1_mem, addr >> 3, nfx_kick_rt)   /* (--e4rec) */
                                                  : progs[k].run(&v, rt_vu1_mem, addr >> 3, nfx_kick_rt);
    if (tpc < 0) { nfx_noentry(k, addr); return 1; }
    nv_store(&v, &c->vu0, (u32)tpc);
    st_calls[k]++;
    return 0;
}
int ff12_nfx_unit_b25f(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 0, addr); }
int ff12_nfx_unit_ccf5(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 1, addr); }
int ff12_nfx_unit_5f29(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 2, addr); }
int ff12_nfx_unit_7429(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 3, addr); }
int ff12_nfx_unit_0c40(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 4, addr); }
int ff12_nfx_unit_f42f(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 5, addr); }
int ff12_nfx_unit_e114(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 6, addr); }
int ff12_nfx_unit_0642(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 7, addr); }
int ff12_nfx_unit_a8a7(R5900Ctx *c, uint32_t addr) { return nfx_unit(c, 8, addr); }

void ff12_nfx_stats(void)
{
    ff12_e4rec_stats();
    if (nfx_mode <= 0 || nfx_chk) return;
    LOG("NFX f%llu:", (unsigned long long)hle_frame);
    for (int j = 0; j < NPROGS; j++) if (st_calls[j]) LOG(" [%s] %llu calls", progs[j].what, (unsigned long long)st_calls[j]);
    LOG("\n");
}
