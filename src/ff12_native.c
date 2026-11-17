/* ff12_native.c - FF12's VU1 render modes done natively (the port's own code, not a translation of the microcode).
 *
 * FF12's VU1 images are built from a module library: a short entry routine per render mode calls a header module, a
 * transform loop and the clipper. The first mode here: image entry 0x23 (MSCAL 0x118) = header 0x114, the plain
 * transform loop 0x118 (4x4 matrix, 1/w, colour * VF11 clamped to I, 12-bit ST + VF24 times Q, XYZF with the
 * guard-band ADC) and the clipper 0x4d1 (the flagged triangles, clipped). The mode is recognised by FNV-1a 64 hashes
 * of its modules' code (no microcode in this file).
 *
 * Batch layout (VU1 data, T = TOP + 2): T + k = the GIF tag of strip k (NLOOP vertices; T.w = the vertices in all),
 * colour (integers) at T + 8 + j, position (floats) at T + 40 + j, ST (12-bit fixed point) at T + 104 + j for the
 * batch's vertex j. The loop writes per strip the tag, then per vertex ST, RGBA, XYZF2 at T + 0x88 on.
 *
 * Render mode 1 runs natively by default (FF12_NATIVE=off: the microcode always); FF12_NATIVE=check: the microcode
 * runs and its kicked packet is compared with the native result on every such call (logged). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "r5900_rt.h"
#include "ff12_gs.h"
#include "ff12_gpu.h"
#include "ff12_cenv.h"
#include "ff12_loudfb.h"
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

static uint64_t fnv(const uint8_t *p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t k = 0; k < n; k++) h = (h ^ p[k]) * 0x100000001B3ull;
    return h;
}

/* the modules of render mode 1 (instruction index ranges and their hashes) */
#define M1_LOOP_A 0x114
#define M1_LOOP_B 0x17e
#define M1_CHAIN_A 0x021
#define M1_CHAIN_B 0x029
#define M1_INIT_A 0x0ff
#define M1_INIT_B 0x110
#define M1_CLIP_A 0x4d1
#define M1_CLIP_B 0x700
static const uint64_t M1_LOOP = 0xb5e2256a46db48fbull, M1_CHAIN = 0x85e32e088b7e416eull,
                      M1_INIT = 0x4965cc7736aebd70ull, M1_CLIP = 0xcc0309c1452d8ee0ull;

/* is the image's render mode 1 present (cached per image hash) */
static int mode1_image(const uint8_t *micro, uint64_t img)
{
    static uint64_t last = 0;
    static int ok;
    if (img == last) return ok;
    last = img;
    ok = fnv(micro + 8 * M1_LOOP_A, 8 * (M1_LOOP_B - M1_LOOP_A)) == M1_LOOP &&
         fnv(micro + 8 * M1_CHAIN_A, 8 * (M1_CHAIN_B - M1_CHAIN_A)) == M1_CHAIN &&
         fnv(micro + 8 * M1_INIT_A, 8 * (M1_INIT_B - M1_INIT_A)) == M1_INIT &&
         fnv(micro + 8 * M1_CLIP_A, 8 * (M1_CLIP_B - M1_CLIP_A)) == M1_CLIP;
    return ok;
}

static float flt(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static const uint32_t *vq(const uint8_t *data, uint32_t qw) { return (const uint32_t *)(data + 16 * (qw & 0x3FF)); }

/* ------------------------------------------------------------------ the check */
typedef struct { uint32_t w[4]; } Qw;
static Qw ref[1024];
static uint8_t refkind[1024];                      /* 0 GIF tag, 1 ST, 2 RGBA, 3 XYZF2 */
static int nref, chk_on = -1;
static uint32_t ref_at;
static Qw kicked[1024];                            /* the call's first XGKICK (what the GS gets from the loop) */
static int chk_active, kick_seen;
static uint32_t kick_at;
static uint64_t chk_calls, chk_bad, chk_vtx, chk_adc_v, chk_adc_calls;

/* one vertex as the transform loop makes it: ST, RGBA, XYZF (no ADC bit); 1 = outside the guard band (the loop
   flags its triangles for the clipper) */
static int vertex(const R5900VU0 *r, const uint8_t *data, uint32_t T, int j, Qw out[3])
{
    const uint32_t *pc = vq(data, T + 8 + j), *pp = vq(data, T + 40 + j), *ps = vq(data, T + 104 + j);
    float p[4];
    for (int i = 0; i < 4; i++)
        p[i] = flt(r->vf[1].w[i]) * flt(pp[0]) + flt(r->vf[2].w[i]) * flt(pp[1]) + flt(r->vf[3].w[i]) * flt(pp[2]) +
               flt(r->vf[4].w[i]) * flt(pp[3]);
    float q = 1.0f / p[3], I = flt(r->vi[21]);
    for (int i = 0; i < 4; i++) {                  /* RGBA */
        float c = flt(r->vf[11].w[i]) * (float)(int32_t)pc[i];
        c = c < 0.0f ? 0.0f : c > I ? I : c;
        out[1].w[i] = (uint32_t)(int32_t)c;
    }
    float st[3];
    for (int i = 0; i < 3; i++) st[i] = (float)(int32_t)ps[i] / 4096.0f;
    st[0] += flt(r->vf[24].w[0]);
    st[1] += flt(r->vf[24].w[1]);
    for (int i = 0; i < 3; i++) { float v = st[i] * q; memcpy(&out[0].w[i], &v, 4); }
    out[0].w[3] = 0;
    float fog = (flt(r->vf[13].w[3]) - p[3]) * flt(r->vf[13].w[2]);
    if (fog < flt(r->vf[13].w[0])) fog = flt(r->vf[13].w[0]);
    if (fog > I) fog = I;
    out[2].w[0] = (uint32_t)(int32_t)(p[0] * q * 16.0f);
    out[2].w[1] = (uint32_t)(int32_t)(p[1] * q * 16.0f);
    out[2].w[2] = (uint32_t)(int32_t)(p[2] * q * 16.0f);
    out[2].w[3] = (uint32_t)(int32_t)(fog * 16.0f) & 0xFFFFu;
    int outside = 0;                               /* CLIPw.xyz of (xyz - VF30) * VF31 against 1 */
    for (int i = 0; i < 3; i++) {
        float c = (p[i] * q - flt(r->vf[30].w[i])) * flt(r->vf[31].w[i]);
        if (!(fabsf(c) <= 1.0f)) outside = 1;
    }
    return outside;
}

/* one vertex in clip space (for the GPU to clip): the transform's x y z w, the colour as the loop makes it, S T Q
   times w (the loop's ST before it multiplies by Q) */
static void vertex_h(const R5900VU0 *r, const uint8_t *data, uint32_t T, int j, GsHVertex *h)
{
    const uint32_t *pc = vq(data, T + 8 + j), *pp = vq(data, T + 40 + j), *ps = vq(data, T + 104 + j);
    float p[4];
    for (int i = 0; i < 4; i++)
        p[i] = flt(r->vf[1].w[i]) * flt(pp[0]) + flt(r->vf[2].w[i]) * flt(pp[1]) + flt(r->vf[3].w[i]) * flt(pp[2]) +
               flt(r->vf[4].w[i]) * flt(pp[3]);
    float I = flt(r->vi[21]);
    uint8_t c8[4];
    for (int i = 0; i < 4; i++) {
        float c = flt(r->vf[11].w[i]) * (float)(int32_t)pc[i];
        c = c < 0.0f ? 0.0f : c > I ? I : c;
        c8[i] = (uint8_t)(int32_t)c;
    }
    h->x = p[0]; h->y = p[1]; h->z = p[2]; h->w = p[3];
    h->r = c8[0]; h->g = c8[1]; h->b = c8[2]; h->a = c8[3];
    h->s = (float)(int32_t)ps[0] / 4096.0f + flt(r->vf[24].w[0]);
    h->t = (float)(int32_t)ps[1] / 4096.0f + flt(r->vf[24].w[1]);
    h->q = (float)(int32_t)ps[2] / 4096.0f;
}

/* ------------------------------------------------------------------ the native run */
static int run_on = -1, direct, clip_on = -1, vs_on = -1;
int ff12_native_vs_opt = -1;                       /* --nativevs (pack_main.c); -1: FF12_NATIVE_VS */
static uint64_t run_vs_calls, run_degenerate;

/* every vertex of the call on one screen point (FF12 draws nothing visible so; in clip space the GPU's clipper could
   make huge slivers of it where w crosses 0): three of its vertices transformed, within a tenth of a pixel */
static int degenerate(const R5900VU0 *r, const uint8_t *data, uint32_t T, uint32_t n)
{
    if (n < 2) return 0;
    uint32_t pick[3];
    if (T + 40 + n <= 1024) cenv_picks(data + 16 * (T + 40), 16, n, pick);
    else {                                         /* (the positions wrap around VU1 memory) */
        static float pos[1024][4];
        uint32_t m = n > 1024 ? 1024 : n;
        for (uint32_t j = 0; j < m; j++) memcpy(pos[j], vq(data, T + 40 + j), 16);
        cenv_picks(pos, 16, m, pick);
    }
    float sx[3], sy[3];
    for (int i = 0; i < 3; i++) {
        const uint32_t *pp = vq(data, T + 40 + pick[i]);
        float p[4];
        for (int q = 0; q < 4; q++)
            p[q] = flt(r->vf[1].w[q]) * flt(pp[0]) + flt(r->vf[2].w[q]) * flt(pp[1]) + flt(r->vf[3].w[q]) * flt(pp[2]) +
                   flt(r->vf[4].w[q]) * flt(pp[3]);
        if (!(fabsf(p[3]) > 1e-20f)) return 0;
        sx[i] = p[0] / p[3];
        sy[i] = p[1] / p[3];
    }
    for (int i = 1; i < 3; i++)
        if (!(fabsf(sx[i] - sx[0]) < 0.1f && fabsf(sy[i] - sy[0]) < 0.1f)) return 0;
    return 1;
}

/* --fog: render mode 1's fog parameters (BeNative.fog): VF13 x, z, w as the loop reads them (its init loads VF13 from
   VU1 qw 8; vertex() above has the per-vertex formula); y 1 = known */
void ff12_native_m1_fog(const R5900VU0 *r, float *fog)
{
    fog[0] = flt(r->vf[13].w[0]);
    fog[1] = 1.0f;
    fog[2] = flt(r->vf[13].w[2]);
    fog[3] = flt(r->vf[13].w[3]);
}

/* render mode 1 for the native vertex shader: the inputs as they are, the maths on the GPU (and its clipping) */
static int run_vs(R5900VU0 *r, const uint8_t *data, uint32_t top)
{
    uint32_t T = top + 2, n = vq(data, T)[3] & 0xFFFF, k = 0, j = 0;
    for (uint32_t jj = 0, kk = 0; jj < n; kk++) {  /* the strip tags as the mode writes them, first */
        const uint32_t *tag = vq(data, T + kk);
        uint32_t nloop = tag[0] & 0x7FFF;
        if (!nloop || nloop > 1000 || kk > 255 || !((tag[1] >> 14) & 1) || ((tag[1] >> 26) & 3) != 0 ||
            (tag[1] >> 28) != 3 || (tag[2] & 0xFFF) != 0x412)
            return 0;
        jj += nloop;
    }
    r->vi[1] = M1_LOOP_A;
    run_vs_calls++;
    if ((run_vs_calls & 0x1FFFF) == 0)
        LOG("NATIVE: render mode 1 on the GPU's vertex shader: %llu calls (%llu with a degenerate transform, not drawn)\n",
            (unsigned long long)run_vs_calls, (unsigned long long)run_degenerate);
    if (degenerate(r, data, T, n)) { run_degenerate++; return 1; }
    BeNative u;
    for (int i = 0; i < 4; i++)
        for (int q = 0; q < 4; q++) u.m[4 * i + q] = flt(r->vf[i + 1].w[q]);
    for (int q = 0; q < 4; q++) u.cs[q] = flt(r->vf[11].w[q]);
    u.par[0] = flt(r->vi[21]);
    u.par[1] = flt(r->vf[24].w[0]);
    u.par[2] = flt(r->vf[24].w[1]);
    u.par[3] = 0.0f;
    memset(u.xf, 0, sizeof u.xf);
    ff12_native_m1_fog(r, u.fog);
    static VtxN vv[1024] __attribute__((aligned(16)));
    extern int ff12_n2neon_mode(int *chk);         /* --n2neon (ff12_native2.c): the vertices by NEON (exact) */
    static int nn = -1, nnchk;
    static uint64_t nn_v, nn_bad;
    if (nn < 0) nn = ff12_n2neon_mode(&nnchk) > 0;
    while (j < n) {
        const uint32_t *tag = vq(data, T + k);
        uint32_t nloop = tag[0] & 0x7FFF;
        uint64_t prim = (tag[1] >> 15) & 0x7FF;
        for (uint32_t v = 0; v < nloop && j < n; v++, j++) {
            const uint32_t *pc = vq(data, T + 8 + j), *pp = vq(data, T + 40 + j), *ps = vq(data, T + 104 + j);
            VtxN *o = &vv[v];
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            /* the position as it is; the colour saturated to 0..255 (s32 -> u16 -> u8); S T Q as 20.12 fixed point
               (exact for |x| <= 2^24, as the scalar conversion; else the scalar form) */
            if (nn && (uint32_t)(ps[0] + 0x1000000u) <= 0x2000000u && (uint32_t)(ps[1] + 0x1000000u) <= 0x2000000u &&
                (uint32_t)(ps[2] + 0x1000000u) <= 0x2000000u) {
                uint8x8_t c8 = vqmovn_u16(vcombine_u16(vqmovun_s32(vld1q_s32((const int32_t *)pc)), vdup_n_u16(0)));
                float32x4_t st = vcvtq_n_f32_s32(vld1q_s32((const int32_t *)ps), 12);
                vst1q_f32(&o->x, vld1q_f32((const float *)pp));
                vst1q_f32((float *)(void *)o->c, vextq_f32(vreinterpretq_f32_u32(vdupq_lane_u32(vreinterpret_u32_u8(c8), 0)), st, 3));
                if (!nnchk) continue;
                VtxN e;                            /* (--n2neonchk: the scalar form compared) */
                e.x = flt(pp[0]); e.y = flt(pp[1]); e.z = flt(pp[2]); e.w = flt(pp[3]);
                for (int q = 0; q < 4; q++) {
                    int32_t cc = (int32_t)pc[q];
                    e.c[q] = (uint8_t)(cc < 0 ? 0 : cc > 255 ? 255 : cc);
                }
                e.s = (float)(int32_t)ps[0] / 4096.0f;
                e.t = (float)(int32_t)ps[1] / 4096.0f;
                e.q = (float)(int32_t)ps[2] / 4096.0f;
                nn_v++;
                nn_bad += (uint64_t)(memcmp(&e, o, sizeof e) != 0);
                if ((nn_v & 0xFFFFF) == 0)
                    LOG("N2NEON check: render mode 1 vertices %llu, differ %llu\n", (unsigned long long)nn_v,
                        (unsigned long long)nn_bad);
                continue;
            }
#endif
            o->x = flt(pp[0]); o->y = flt(pp[1]); o->z = flt(pp[2]); o->w = flt(pp[3]);
            for (int q = 0; q < 4; q++) {
                int32_t cc = (int32_t)pc[q];
                o->c[q] = (uint8_t)(cc < 0 ? 0 : cc > 255 ? 255 : cc);
            }
            o->s = (float)(int32_t)ps[0] / 4096.0f;
            o->t = (float)(int32_t)ps[1] / 4096.0f;
            o->q = (float)(int32_t)ps[2] / 4096.0f;
        }
        {   /* debug: FF12_VSDBG=<from frame>: the first strips' vertex 0, the shader's maths on the CPU vs the loop's */
            static long long from = -2;
            static int lim = 6;
            if (from == -2) { const char *e = getenv("FF12_VSDBG"); from = e ? atoll(e) : -1; }
            if (from >= 0 && (long long)hle_frame >= from && lim > 0 && nloop) {
                lim--;
                Qw ex[3];
                vertex(r, data, T, (int)(j - nloop), ex);
                const VtxN *o = &vv[0];
                float p[4];
                for (int q = 0; q < 4; q++) p[q] = u.m[q] * o->x + u.m[4 + q] * o->y + u.m[8 + q] * o->z + u.m[12 + q] * o->w;
                LOG("VSDBG f%llu prim %llx: pos %g %g %g %g col %d %d %d %d st %g %g %g | p/w %g %g %g (w %g) | exact xyz %g %g %u rgba %u %u %u %u stq %g %g %g\n",
                    (unsigned long long)hle_frame, (unsigned long long)prim, (double)o->x, (double)o->y, (double)o->z,
                    (double)o->w, o->c[0], o->c[1], o->c[2], o->c[3], (double)o->s, (double)o->t, (double)o->q,
                    (double)(p[0] / p[3]), (double)(p[1] / p[3]), (double)(p[2] / p[3]), (double)p[3],
                    (int32_t)ex[2].w[0] / 16.0, (int32_t)ex[2].w[1] / 16.0, ex[2].w[2] >> 4, ex[1].w[0], ex[1].w[1], ex[1].w[2],
                    ex[1].w[3], (double)flt(ex[0].w[0]), (double)flt(ex[0].w[1]), (double)flt(ex[0].w[2]));
            }
        }
        ff12_to_native_m1(prim, &u, vv, (int)nloop);
        k++;
    }
    return 1;
}
static uint64_t run_native, run_fallback, run_clipped;
FF12_FB(m1, "native m1: microcode ran", run_fallback)
static Qw pkt[1024];

/* render mode 1 without the microcode when no vertex needs the clipper (the same GS packet, kicked from where the
   loop puts it; VI01 as the mode's last instruction leaves it); 0 = run the microcode. On unless FF12_NATIVE is set
   to something else (off, check) */
FF12_HOT int ff12_native_run(R5900VU0 *r, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr, uint32_t top,
                    void (*kick)(uint32_t qw))
{
    if (run_on < 0) {
        const char *e = getenv("FF12_NATIVE");
        run_on = !e || !strcmp(e, "on") || !strcmp(e, "packet");
        direct = !e || strcmp(e, "packet") != 0;   /* FF12_NATIVE=packet: kick the GS packet instead */
    }
    {   /* debug: FF12_NATDBG: why calls at 0x118 are not taken (first 10) */
        static int lim = -1;
        if (lim < 0) lim = getenv("FF12_NATDBG") ? 10 : 0;
        if (lim > 0 && addr == 0x118 && (!run_on || (r->vi[1] & 0xFFFF) != M1_LOOP_A || !mode1_image(micro, img))) {
            lim--;
            LOG("NATDBG f%llu: img %016llx run_on %d vi1 %x mode1 %d\n", (unsigned long long)hle_frame,
                (unsigned long long)img, run_on, r->vi[1] & 0xFFFF, mode1_image(micro, img));
        }
    }
    if (!run_on || addr != 0x118 || (r->vi[1] & 0xFFFF) != M1_LOOP_A || !mode1_image(micro, img)) return 0;
    if (clip_on < 0) { const char *e = getenv("FF12_NATIVE_CLIP"); clip_on = !e || strcmp(e, "0") != 0; }
    /* FF12_NATIVE_VS=1: the GPU's vertex shader instead of the C transform (not validated yet: so far every call of the
       mode has a degenerate transform - FF12's environment, see the sine-constants bug) */
    if (vs_on < 0) {
        const char *e = getenv("FF12_NATIVE_VS");
        vs_on = ff12_native_vs_opt >= 0 ? ff12_native_vs_opt != 0 : e ? strcmp(e, "1") == 0 : FF12_DEF_NATIVEVS;
    }
    if (vs_on && direct && ff12_gpu_on && ff12_gpu_native_ok() && run_vs(r, data, top)) return 1;
    {   /* every vertex on one screen point: nothing is drawn (the GS draws no pixel of such triangles) */
        uint32_t T0 = top + 2, n0 = vq(data, T0)[3] & 0xFFFF;
        if (direct && degenerate(r, data, T0, n0)) {
            r->vi[1] = M1_LOOP_A;
            run_native++;
            run_degenerate++;
            if ((run_native + run_fallback) % 100000 == 0)
                LOG("NATIVE: render mode 1 native %llu (%llu degenerate, not drawn), microcode %llu\n",
                    (unsigned long long)run_native, (unsigned long long)run_degenerate, (unsigned long long)run_fallback);
            return 1;
        }
    }
    if (ff12_gs_fwd) { run_fallback++; FF12_PINK_NOW(); return 0; }   /* (--gsthread 2: GS state is the GS thread's) */
    uint32_t T = top + 2, n = vq(data, T)[3] & 0xFFFF, k = 0, j = 0;
    int np = 0, ns = 0, any_out = 0;
    static uint8_t sout[256];                      /* per strip: a vertex outside the guard band */
    static uint32_t sfirst[256];                   /* per strip: its first vertex in the batch */
    while (j < n) {
        const uint32_t *tag = vq(data, T + k);
        uint32_t nloop = tag[0] & 0x7FFF;
        /* a strip tag as the mode writes them: PRE, packed, ST RGBAQ XYZF2 */
        if (!nloop || np + 1 + 3 * (int)nloop > 1000 || !((tag[1] >> 14) & 1) || ((tag[1] >> 26) & 3) != 0 ||
            (tag[1] >> 28) != 3 || (tag[2] & 0xFFF) != 0x412) {
            run_fallback++;
            FF12_PINK_NOW();
            return 0;
        }
        if (ns == 256) { run_fallback++; FF12_PINK_NOW(); return 0; }
        sout[ns] = 0;
        sfirst[ns] = j;
        memcpy(&pkt[np++], tag, 16);
        for (uint32_t v = 0; v < nloop && j < n; v++, j++, np += 3)
            if (vertex(r, data, T, (int)j, &pkt[np])) sout[ns] = 1;
        any_out |= sout[ns];
        ns++;
        k++;
    }
    /* a strip that crosses the guard band: the PS2's clipper (the microcode) or, natively, the GPU in clip space */
    if (any_out && (!direct || !clip_on || !ff12_gpu_on)) { run_fallback++; FF12_PINK_NOW(); return 0; }
    if (direct) {                                  /* each strip straight to the GS's primitive intake */
        static GsVertex gv[1024];
        static GsHVertex hv[1024];
        int si = 0;
        for (int i = 0; i < np; si++) {
            const uint32_t *tag = pkt[i].w;
            uint32_t nloop = tag[0] & 0x7FFF;
            uint64_t prim = (tag[1] >> 15) & 0x7FF;
            int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
            int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
            i++;
            if (sout[si]) {                        /* in clip space: the GPU clips it */
                for (uint32_t v = 0; v < nloop; v++) vertex_h(r, data, T, (int)(sfirst[si] + v), &hv[v]);
                {   /* debug: FF12_HDBG=<from frame>: the first clip-space strips (vertices, the exact path's too) */
                    static long long from = -2;
                    static int lim = 6;
                    if (from == -2) { const char *e = getenv("FF12_HDBG"); from = e ? atoll(e) : -1; }
                    if (from >= 0 && (long long)hle_frame >= from && lim > 0) {
                        lim--;
                        LOG("HDBG f%llu: prim %llx, %u vertices; XYOFFSET %llx, FRAME %llx ZBUF %llx TEST %llx TEX0 %llx\n",
                            (unsigned long long)hle_frame, (unsigned long long)prim, nloop,
                            (unsigned long long)gs_regs.xyoffset[0], (unsigned long long)gs_regs.frame[0],
                            (unsigned long long)gs_regs.zbuf[0], (unsigned long long)gs_regs.test[0],
                            (unsigned long long)gs_regs.tex0[0]);
                        if (lim == 5)
                            for (uint32_t q = 40; q < 64; q++) {
                                const uint32_t *m = vq(data, q);
                                LOG("HDBG   mem %2u: %g %g %g %g\n", q, (double)flt(m[0]), (double)flt(m[1]), (double)flt(m[2]),
                                    (double)flt(m[3]));
                            }
                        for (int col = 0; col < 4; col++) {   /* vf1..4 (columns) against B * A from VU memory 40..47 */
                            float ba[4] = {0, 0, 0, 0};
                            const uint32_t *ac = vq(data, 40 + (uint32_t)col);
                            for (int kk = 0; kk < 4; kk++) {
                                const uint32_t *bc = vq(data, 44 + (uint32_t)kk);
                                for (int rr = 0; rr < 4; rr++) ba[rr] += flt(bc[rr]) * flt(ac[kk]);
                            }
                            LOG("HDBG   M col %d: vf%d %g %g %g %g | B*A %g %g %g %g\n", col, col + 1,
                                (double)flt(r->vf[col + 1].w[0]), (double)flt(r->vf[col + 1].w[1]),
                                (double)flt(r->vf[col + 1].w[2]), (double)flt(r->vf[col + 1].w[3]),
                                (double)ba[0], (double)ba[1], (double)ba[2], (double)ba[3]);
                        }
                        for (uint32_t v = 0; v < nloop && v < 6; v++) {
                            const uint32_t *xyz = pkt[i + 3 * (int)v + 2].w, *st = pkt[i + 3 * (int)v].w;
                            LOG("HDBG   v%u: x %g y %g z %g w %g -> screen %g %g z %g | exact xyz %d %d %u st %g %g %g | rgba %d %d %d %d stq %g %g %g\n",
                                v, (double)hv[v].x, (double)hv[v].y, (double)hv[v].z, (double)hv[v].w,
                                (double)(hv[v].x / hv[v].w), (double)(hv[v].y / hv[v].w), (double)(hv[v].z / hv[v].w),
                                (int)(xyz[0] & 0xFFFF), (int)(xyz[1] & 0xFFFF), (xyz[2] >> 4) & 0xFFFFFF,
                                (double)flt(st[0]), (double)flt(st[1]), (double)flt(st[2]),
                                hv[v].r, hv[v].g, hv[v].b, hv[v].a, (double)hv[v].s, (double)hv[v].t, (double)hv[v].q);
                        }
                    }
                }
                gs_native_tris_h(prim, hv, (int)nloop);
                i += 3 * (int)nloop;
                continue;
            }
            for (uint32_t v = 0; v < nloop; v++, i += 3) {
                const uint32_t *st = pkt[i].w, *c = pkt[i + 1].w, *xyz = pkt[i + 2].w;
                GsVertex *g = &gv[v];
                memcpy(&g->s, &st[0], 4);
                memcpy(&g->t, &st[1], 4);
                memcpy(&g->q, &st[2], 4);
                g->r = (uint8_t)c[0]; g->g = (uint8_t)c[1]; g->b = (uint8_t)c[2]; g->a = (uint8_t)c[3];
                g->x = (int32_t)(xyz[0] & 0xFFFF) - ox;
                g->y = (int32_t)(xyz[1] & 0xFFFF) - oy;
                g->z = (xyz[2] >> 4) & 0xFFFFFF;
                g->f = (uint8_t)(xyz[3] >> 4);
                g->u = (uint16_t)(gs_regs.uv & 0x3FFF);
                g->v = (uint16_t)((gs_regs.uv >> 16) & 0x3FFF);
            }
            gs_native_tris(prim, 1, gv, (int)nloop, NULL);
        }
    } else {                                       /* the packet, kicked as the loop would */
        uint32_t at = T + 0x88;
        for (int i = 0; i < np; i++) memcpy(data + 16 * ((at + (uint32_t)i) & 0x3FF), &pkt[i], 16);
        kick(at);
    }
    r->vi[1] = M1_LOOP_A;
    run_native++;
    run_clipped += (uint64_t)any_out;
    if ((run_native + run_fallback) % 100000 == 0)
        LOG("NATIVE: render mode 1 native %llu (%llu with strips the GPU clips), microcode %llu\n",
            (unsigned long long)run_native, (unsigned long long)run_clipped, (unsigned long long)run_fallback);
    return 1;
}

/* --cenv (ff12_cenv.h, ff12_vif1.c): would a batch's MSCNT at addr now be drawn by run_vs (the vertex shader path)?
   The same tests as ff12_native_run's before it calls run_vs (the strip tags were checked when the mesh was decoded) */
int ff12_native_m1_vs_ok(const R5900VU0 *r, const uint8_t *micro, uint64_t img, uint32_t addr)
{
    if (run_on < 0) {
        const char *e = getenv("FF12_NATIVE");
        run_on = !e || !strcmp(e, "on") || !strcmp(e, "packet");
        direct = !e || strcmp(e, "packet") != 0;
    }
    if (vs_on < 0) {
        const char *e = getenv("FF12_NATIVE_VS");
        vs_on = ff12_native_vs_opt >= 0 ? ff12_native_vs_opt != 0 : e ? strcmp(e, "1") == 0 : FF12_DEF_NATIVEVS;
    }
    return run_on && addr == 0x118 && (r->vi[1] & 0xFFFF) == M1_LOOP_A && mode1_image(micro, img) && vs_on && direct &&
           ff12_gpu_on && ff12_gpu_native_ok();
}
/* run_vs's degenerate test on a batch of n vertices given its three positions (cenv_picks; the same arithmetic) */
int ff12_native_m1_degenerate(const R5900VU0 *r, const float pick[3][4], uint32_t n)
{
    if (n < 2) return 0;
    float sx[3], sy[3];
    for (int i = 0; i < 3; i++) {
        uint32_t pp[4];
        memcpy(pp, pick[i], 16);
        float p[4];
        for (int q = 0; q < 4; q++)
            p[q] = flt(r->vf[1].w[q]) * flt(pp[0]) + flt(r->vf[2].w[q]) * flt(pp[1]) + flt(r->vf[3].w[q]) * flt(pp[2]) +
                   flt(r->vf[4].w[q]) * flt(pp[3]);
        if (!(fabsf(p[3]) > 1e-20f)) return 0;
        sx[i] = p[0] / p[3];
        sy[i] = p[1] / p[3];
    }
    for (int i = 1; i < 3; i++)
        if (!(fabsf(sx[i] - sx[0]) < 0.1f && fabsf(sy[i] - sy[0]) < 0.1f)) return 0;
    return 1;
}
/* run_vs's uniforms (xf left 0: B2 / the GS side fill it) */
void ff12_native_m1_uniforms(const R5900VU0 *r, BeNative *u)
{
    for (int i = 0; i < 4; i++)
        for (int q = 0; q < 4; q++) u->m[4 * i + q] = flt(r->vf[i + 1].w[q]);
    for (int q = 0; q < 4; q++) u->cs[q] = flt(r->vf[11].w[q]);
    u->par[0] = flt(r->vi[21]);
    u->par[1] = flt(r->vf[24].w[0]);
    u->par[2] = flt(r->vf[24].w[1]);
    u->par[3] = 0.0f;
    memset(u->xf, 0, sizeof u->xf);
    ff12_native_m1_fog(r, u->fog);
}

/* before the call: the native result (when the call is render mode 1); 1 = checking this call */
FF12_HOT int ff12_native_pre(const R5900VU0 *r, const uint8_t *micro, const uint8_t *data, uint64_t img, uint32_t addr,
                    uint32_t top)
{
    if (chk_on < 0) { const char *e = getenv("FF12_NATIVE"); chk_on = e && !strcmp(e, "check"); }
    if (!chk_on || addr != 0x118 || (r->vi[1] & 0xFFFF) != M1_LOOP_A || !mode1_image(micro, img)) return 0;
    uint32_t T = top + 2, n = vq(data, T)[3] & 0xFFFF, k = 0, j = 0;
    nref = 0;
    ref_at = T + 0x88;
    chk_active = 1;
    kick_seen = 0;
    while (j < n && nref < 1000) {
        const uint32_t *tag = vq(data, T + k);
        uint32_t nloop = tag[0] & 0x7FFF;
        refkind[nref] = 0;
        memcpy(&ref[nref++], tag, 16);
        for (uint32_t v = 0; v < nloop && j < n && nref + 3 <= 1000; v++, j++) {
            vertex(r, data, T, (int)j, (Qw *)&ref[nref]);
            refkind[nref] = 1; refkind[nref + 1] = 2; refkind[nref + 2] = 3;
            nref += 3;
        }
        k++;
        if (!nloop) break;
    }
    return 1;
}

static int near_f(uint32_t a, uint32_t b)
{
    float x = flt(a), y = flt(b);
    return fabsf(x - y) <= 1e-4f * (fabsf(x) + fabsf(y)) + 1e-12f;
}

/* an XGKICK during a checked call: the first one is the loop's packet */
void ff12_native_kick(const uint8_t *data, uint32_t qw)
{
    if (!chk_active || kick_seen) return;
    kick_seen = 1;
    kick_at = qw;
    for (int i = 0; i < nref; i++) memcpy(&kicked[i], vq(data, qw + (uint32_t)i), 16);
}

/* after the call: the microcode's output against the native result */
void ff12_native_post(const uint8_t *data)
{
    chk_calls++;
    chk_active = 0;
    int bad = -1, adc_call = 0;
    static uint64_t no_kick, other_at;
    if (!kick_seen) { if (!no_kick++) LOG("NATIVE check f%llu: no XGKICK\n", (unsigned long long)hle_frame); return; }
    if (kick_at != ref_at && !other_at++)
        LOG("NATIVE check f%llu: kicked at %03x, the loop writes at %03x\n", (unsigned long long)hle_frame, kick_at, ref_at);
    (void)data;
    for (int i = 0; i < nref && bad < 0; i++) {
        const uint32_t *o = kicked[i].w;
        const uint32_t *e = ref[i].w;
        int ok = 1;
        switch (refkind[i]) {
        case 0:                                    /* a tag: exact */
            ok = !memcmp(o, e, 16);
            break;
        case 1:                                    /* ST */
            ok = near_f(o[0], e[0]) && near_f(o[1], e[1]) && near_f(o[2], e[2]);
            break;
        case 2:                                    /* RGBA */
            for (int c = 0; c < 4; c++) ok &= abs((int32_t)o[c] - (int32_t)e[c]) <= 1;
            break;
        default:                                   /* XYZF: 1/8 pixel; F without the ADC bit */
            for (int c = 0; c < 3; c++) ok &= abs((int32_t)o[c] - (int32_t)e[c]) <= 2;
            ok &= abs((int32_t)(o[3] & 0x7FFF) - (int32_t)(e[3] & 0x7FFF)) <= 2;
            chk_vtx++;
            if (o[3] & 0x8000u) { chk_adc_v++; adc_call = 1; }
        }
        if (!ok) bad = i;
    }
    if (bad >= 0) {
        chk_bad++;
        if (chk_bad <= 8) {
            LOG("NATIVE check f%llu: qword %d of %d differs\n", (unsigned long long)hle_frame, bad, nref);
            for (int i = bad - 2 < 0 ? 0 : bad - 2; i < nref && i <= bad + 2; i++) {
                const uint32_t *o = kicked[i].w;
                LOG("  %c%3d vu %08x %08x %08x %08x  native %08x %08x %08x %08x\n", i == bad ? '>' : ' ', i, o[0], o[1],
                    o[2], o[3], ref[i].w[0], ref[i].w[1], ref[i].w[2], ref[i].w[3]);
            }
        }
    }
    chk_adc_calls += (uint64_t)adc_call;
    if (chk_calls % 20000 == 0)
        LOG("NATIVE check: %llu calls, %llu differ, %llu vertices compared; ADC (the clipper's) %llu vertices in %llu "
            "calls\n", (unsigned long long)chk_calls, (unsigned long long)chk_bad, (unsigned long long)chk_vtx,
            (unsigned long long)chk_adc_v, (unsigned long long)chk_adc_calls);
}
