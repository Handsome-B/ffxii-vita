/* ff12_native6e8.c - FF12's shadow projection (the VU1 call at MSCAL 0x6e8 of the image that holds render mode 1) done
 * natively (the port's own code, not a translation of the microcode).
 *
 * The call draws a batch of terrain once more, textured with a light mask through projective coordinates: the
 * character shadows on the ground. Its modules (recognised by FNV-1a 64 hashes of their code; no microcode here):
 *   0x110 / 0x112  header: VF18.xy = +1 / -1 (the cull sense; the call before leaves VI01 pointing at one of them)
 *   0x3cc-0x442    the transform loop, software-pipelined (a vertex out per turn, the next two on their way): the
 *                  camera transform VF01..04 (screen x y z w, 1/w by DIV), the light transform VF08..11 (the texture's
 *                  S T Q: light x y z times 1/w), a constant colour (VF12, integers) whose alpha is scaled by the input
 *                  position's w, fog F = I; the ADC word: 0xC000 for a triangle whose light-space x y winding
 *                  (alternating along the strip, times VF18.y) is negative (culled), 0x8000 for one with a vertex outside
 *                  the guard band (VF30 / VF31, CLIPw against 1) - for the clipper. In place: the position's w := 1.0,
 *                  the colour slot := the RGBA integers, the ST slot := the light coordinates + the ADC word. The packet
 *                  (strip tags, then ST RGBA XYZF2 a vertex) at T + 0x88 is kicked.
 *   0x4d1-0x6b9    render mode 1's clipper: VF01..08 and VF24 saved at 0xf7..0xff, clip matrices from 40..47; the
 *                  flagged triangles (0x8000 without 0x4000) clipped into a second packet at the first one + 0x7b;
 *                  always kicked (an EOP tag at least); VF01..08 / VF24 restored, VF18 := mem[5].
 * Batch layout (VU1 data, T = TOP + 2): T + k = strip tag k (T.w = vertices in all), colour T + 8 + j, position
 * T + 40 + j, ST T + 104 + j for vertex j (at most 32).
 *
 * --native6e8 N (host also FF12_NATIVE6E8=N|check), default 0 (the microcode):
 *   1 packet  the header and the loop natively, the same arithmetic in the same order as the core's translator models
 *             the VU (operands from memory or from the caller clamped, IEEE single in the FPU's round-toward-zero +
 *             flush-to-zero mode, products rounded before they are added; DIV's Q, the MAC and clip flags where the
 *             translator's pipeline model gives them - for this code always the newest) and the same memory writes in
 *             the same order: the same packets, VU1 memory and registers. The clipper natively when no triangle needs
 *             it (it then only saves, scans and restores), else the translated microcode from 0x4d1 on the loop's
 *             state.
 *   2 GPU     as 1 (the same arithmetic, memory and registers) but the packet not kicked: the camera transform on
 *             the GPU (render mode 1's native vertex shader: VF01..04; S T Q = the light x y z), the triangles not
 *             culled as one list a call. A call that needs the clipper is kicked and clipped as in 1 (the loop
 *             not run twice). The clipper's EOP-tag kick is kept. Frames: float-level differences in the shadow pixels.
 *   3 GPU, clipping too  as 2, and a call that needs the clipper is drawn the same way (the GPU clips its triangles);
 *             the clipper's own packet is not made (its memory keeps what it held), the VI registers its scan leaves
 *             are not the microcode's.
 *   FF12_NATIVE6E8=check  the microcode runs; the native form 1 first, on a copy of VU1 memory and the registers (the
 *             clipper, when needed, translated on the copy, its kicks recorded instead of sent); kicks (count,
 *             address, every quadword), the 16 KB of data memory and the registers compared on every call. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "r5900_rt.h"
#include "ff12_gs.h"
#include "ff12_gpu.h"
#include "ff12_gpu_be.h"
#include "ff12_loudfb.h"
#include "ff12_gsp.h"

typedef uint32_t u32;

static uint64_t fnv(const uint8_t *p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t k = 0; k < n; k++) h = (h ^ p[k]) * 0x100000001B3ull;
    return h;
}

/* the modules (instruction index ranges) and their hashes */
static const struct { u32 a, b; uint64_t h; } mods[4] = {
    {0x0db, 0x0e7, 0xf4b60f3deed04aacull},         /* the entry chain: header, loop, clipper, end */
    {0x110, 0x114, 0x03a9f9d3c2d6e539ull},         /* the two headers */
    {0x3cc, 0x443, 0x2f5d55821af5f98bull},         /* the loop */
    {0x4d1, 0x700, 0xcc0309c1452d8ee0ull}};        /* the clipper (render mode 1's) */
static int x6_image(const uint8_t *micro, uint64_t img)
{
    static uint64_t last;
    static int ok;
    if (img == last && img) return ok;
    last = img;
    ok = 1;
    for (int i = 0; i < 4 && ok; i++) ok = fnv(micro + 8 * mods[i].a, 8 * (mods[i].b - mods[i].a)) == mods[i].h;
    return ok;
}

/* ------------------------------------------------------------------ VU arithmetic as the translator models it */
static inline u32 *qa(uint8_t *d, u32 qw) { return (u32 *)(d + 16 * (qw & 0x3FF)); }
static inline float uf(u32 u) { float f; memcpy(&f, &u, 4); return f; }
static inline u32 fb(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static inline float cf(u32 u) { return uf(vu0_clamp(u)); }   /* a value from memory or the caller as an operand */
static inline u32 ld16(uint8_t *d, u32 qw, int lane) { return qa(d, qw)[lane] & 0xFFFFu; }
static inline u32 ftoi_(float v, float scale)      /* toward zero, saturating; exponent 255 = +-FLT_MAX */
{
    u32 x = fb(v);
    if ((x & 0x7F800000u) == 0x7F800000u) x = (x & 0x80000000u) | 0x7F7FFFFFu;
    float f = uf(x) * scale;
    if (f >= 2147483648.0f) return 0x7FFFFFFFu;
    if (f <= -2147483648.0f) return 0x80000000u;
    return (u32)(int32_t)f;
}
static inline float qdiv(float w)                  /* DIV Q, 1.0, w */
{
    if ((fb(w) & 0x7FFFFFFFu) == 0) return uf((fb(w) & 0x80000000u) | 0x7F7FFFFFu);
    return 1.0f / w;
}
static inline u32 clipj(const float v[3])          /* CLIPw.xyz against w = 1.0 */
{
    const u32 a = 0x3F800000u;
    u32 r = 0, bx = fb(v[0]), by = fb(v[1]), bz = fb(v[2]);
    if ((bx & 0x7FFFFFFFu) > a) r |= (bx >> 31) ? 2u : 1u;
    if ((by & 0x7FFFFFFFu) > a) r |= (by >> 31) ? 8u : 4u;
    if ((bz & 0x7FFFFFFFu) > a) r |= (bz >> 31) ? 32u : 16u;
    return r;
}
static inline u32 macl(float v, int lane)          /* MAC flags of a lane: zero (bit 3 - lane), sign (bit 7 - lane) */
{
    u32 r = fb(v), sh = 3u - (u32)lane;
    return (((r & 0x7FFFFFFFu) == 0) << sh) | ((r >> 31) << (4 + sh));
}
#define ONE 0x3F800000u

/* ------------------------------------------------------------------ the loop */
#define XV_MAX 256
typedef struct {                                   /* what the GPU form takes from the loop */
    int n, ns;                                     /* vertices, strips */
    VtxN v[XV_MAX];                                /* position (w 1), colour, light x y z */
    uint8_t cull[XV_MAX];                          /* the triangle ending at the vertex is culled (ADC 0x4000) */
    u32 tag[16][4];
    int sfirst[16], slen[16];
} Gpu6;

typedef struct {                                   /* the registers as the loop leaves them */
    float a[4], v17[4], v18x, v18z, v19x, v19y, v20x, v20y, v21x, v21y, v23[4], v24[3], v25[4], v29[4], Q;
    u32 g22[4], v26[4], v16r[4], v15[4];
    u32 vi1, vi2, vi3, vi4, vi5, vi7, vi8, vi9, vi10, vi11, vi12, clip, mac;
} St;

/* the loop's control flow alone: 1 = it ends within a bound (checked before anything is written) */
static int loop_ends(uint8_t *d, u32 top)
{
    u32 vi10 = ((top & 0x3FF) + 2) & 0xFFFF, vi8 = (ld16(d, vi10, 3) - 2) & 0xFFFF, vi9 = 0;
    for (int guard = 0, strip = 1; guard < 2048; guard++) {
        if (strip) { vi9 = ld16(d, vi10, 0) & 0x7FFF; vi10 = (vi10 + 1) & 0xFFFF; strip = 0; }
        vi9 = (vi9 - 1) & 0xFFFF;
        vi8 = (vi8 - 1) & 0xFFFF;
        if ((int16_t)vi9 <= 0) { strip = 1; continue; }
        if ((int16_t)vi8 <= 0) return 1;
    }
    return 0;
}

/* the transform loop 0x3cc-0x442 (header applied: h = VF18.xy) on the registers r and memory d: every in-place write;
   the packet's writes when pk; g (GPU form) gets the vertices */
static void x6_loop(const R5900VU0 *r, uint8_t *d, u32 top, float h, int pk, St *s, Gpu6 *g)
{
    float M[4][4], L[4][4];                        /* VF01..04, VF08..11 (columns), clamped */
    for (int c = 0; c < 4; c++)
        for (int l = 0; l < 4; l++) { M[c][l] = cf(r->vf[1 + c].w[l]); L[c][l] = cf(r->vf[8 + c].w[l]); }
    u32 c12[4];
    memcpy(c12, r->vf[12].w, 16);
    float c30[4], c31[4];
    for (int l = 0; l < 4; l++) { c30[l] = cf(r->vf[30].w[l]); c31[l] = cf(r->vf[31].w[l]); }
    const float cI = cf(r->vi[21]), c18z = cf(r->vf[18].w[2]), c19z = cf(r->vf[19].w[2]), c20z = cf(r->vf[20].w[2]);
    const u32 v24w = r->vf[24].w[3];
    float a[4], p[4];
    u32 vi1, vi2 = 0, vi3, vi4 = r->vi[4] & 0xFFFF, vi5 = r->vi[5] & 0xFFFF, vi7, vi8, vi9, vi10, vi11, vi12, clip;
    float v18x, v18z = c18z, v19x, v19y, v20x, v20y, v21x, v21y, Q, m0, m1, m2;
    float v17[4], v22[4], v23[4], v24[3], v25[4], v29[4];
    u32 g22[4] = {0, 0, 0, 0}, v26[4], v15[4];
    int gv = 0;                                    /* (GPU form) the vertex whose position p holds */
#define LOAD16(at) do { u32 *q_ = qa(d, (at)); memcpy(s->v16r, q_, 16); for (int l = 0; l < 4; l++) p[l] = cf(q_[l]); \
                        if (g && gv < XV_MAX) { VtxN *o_ = &g->v[gv]; o_->x = p[0]; o_->y = p[1]; o_->z = p[2]; o_->w = 1.0f; } } while (0)
#define MUL3(C) do { for (int l = 0; l < 4; l++) a[l] = C[0][l] * p[0]; for (int l = 0; l < 4; l++) a[l] = a[l] + C[1][l] * p[1]; \
                     for (int l = 0; l < 4; l++) a[l] = a[l] + C[2][l] * p[2]; } while (0)
#define FIN(dst, C) do { for (int l = 0; l < 4; l++) dst[l] = a[l] + C[3][l] * 1.0f; } while (0)
#define ST4(at, w4) memcpy(qa(d, (at)), (w4), 16)
#define ST3F(at, f3) do { u32 *q_ = qa(d, (at)); q_[0] = fb((f3)[0]); q_[1] = fb((f3)[1]); q_[2] = fb((f3)[2]); } while (0)
#define STV24(at) do { u32 *q_ = qa(d, (at)); q_[0] = fb(v24[0]); q_[1] = fb(v24[1]); q_[2] = fb(v24[2]); q_[3] = v24w; } while (0)
    /* (GPU form) vertex ix's light coordinates and colour, and whether the triangle ending at the vertex out is culled
       (vi1 = the winding test's MAC sign bit) */
#define GV_LC(ix, lc, col) do { if (g && (ix) >= 0 && (ix) < XV_MAX) { VtxN *o_ = &g->v[(ix)]; o_->s = (lc)[0]; o_->t = (lc)[1]; \
                                o_->q = (lc)[2]; for (int l = 0; l < 4; l++) o_->c[l] = (uint8_t)(col)[l]; } } while (0)
#define GV_CULL(ix) do { if (g && (ix) >= 0 && (ix) < XV_MAX) g->cull[(ix)] = (uint8_t)(((vi1 + 0x3FE0u) & vi5 & 0xFFFFu) != 0); } while (0)
    /* 3cc-3d7 */
    vi10 = top & 0x3FF;
    for (int l = 0; l < 4; l++) v25[l] = (float)(int32_t)c12[l];
    vi10 = (vi10 + 2) & 0xFFFF;
    v18x = h * c18z;
    vi8 = ld16(d, vi10, 3);
    vi7 = (vi10 + 8) & 0xFFFF; vi11 = (vi7 + 0x80) & 0xFFFF; vi7 = (vi7 + 1) & 0xFFFF;
    v19x = cf(r->vf[20].w[0]) * v18x; v19y = cf(r->vf[20].w[1]) * v18x;
    vi8 = (vi8 - 2) & 0xFFFF;
    LOAD16(vi7 + 31);
    vi7 = (vi7 + 1) & 0xFFFF;
    vi12 = vi11;
    qa(d, vi7 + 30)[3] = ONE;
    /* 3d8-3df: vertex 0's light coordinates, alpha, camera transform */
    MUL3(L); FIN(v23, L);
    v25[3] = v25[3] * p[3];
    if (g) { u32 c0[4]; for (int l = 0; l < 4; l++) c0[l] = ftoi_(v25[l], 1.0f); GV_LC(0, v23, c0); }
    MUL3(M);
    ST3F(vi7 + 94, v23);
    /* 3e0-3e5 */
    FIN(v17, M);
    gv++;
    LOAD16(vi7 + 31);
    v20x = v23[0] - cf(r->vf[21].w[0]); v20y = v23[1] - cf(r->vf[21].w[1]);
    for (int l = 0; l < 4; l++) v26[l] = ftoi_(v25[l], 1.0f);
    v21x = v23[0]; v21y = v23[1];
    for (int l = 0; l < 4; l++) v25[l] = (float)(int32_t)c12[l];
    Q = qdiv(v17[3]);
    v25[3] = v25[3] * p[3];
    /* 3e6-3f0 */
    MUL3(M);
    for (int l = 0; l < 4; l++) v22[l] = v17[l] * Q;
    FIN(v17, M);
    for (int l = 0; l < 3; l++) v24[l] = v23[l] * Q;
    for (int l = 0; l < 4; l++) a[l] = L[0][l] * p[0];
    for (int l = 0; l < 4; l++) v29[l] = v22[l] - c30[l];
    for (int l = 0; l < 4; l++) a[l] = a[l] + L[1][l] * p[1];
    for (int l = 0; l < 4; l++) a[l] = a[l] + L[2][l] * p[2];
    FIN(v23, L);
    int start = 1;                                 /* the prologue falls into the strip start */
    for (;;) {
        if (start) {                               /* 3f1-3f9: a strip starts */
            v18x = 0.0f - h;
            memcpy(v15, qa(d, vi10), 16);
            v18z = 0.0f - 1.0f;
            vi9 = ld16(d, vi10, 0);
            clip = 0;
            vi1 = 0x7FFF;
            if (pk) ST4(vi11, v15);
            vi11 = (vi11 + 1) & 0xFFFF;
            vi4 = 0x20;
            vi5 = 0x4000;
            vi9 &= vi1;
            vi10 = (vi10 + 1) & 0xFFFF;
            if (g) {
                if (g->ns < 16) {
                    memcpy(g->tag[g->ns], v15, 16);
                    g->sfirst[g->ns] = gv - 1;     /* (the vertex the next turn puts out) */
                    g->slen[g->ns] = (int)(v15[0] & 0x7FFF);
                }
                g->ns++;
            }
            start = 0;
        }
        /* 3fa-3fc */
        v22[3] = 1.0f * cI;
        vi7 = (vi7 + 1) & 0xFFFF;
        for (int l = 0; l < 4; l++) v29[l] = v29[l] * c31[l];
        gv++;
        LOAD16(vi7 + 31);
        v18x = v18x * v18z;
        Q = qdiv(v17[3]);
        /* 3fd-3ff: the winding test (OPMULA / OPMSUB), the vertex out's ST and RGBA */
        { float x = v19y * c20z, y = c19z * v20x, z = v19x * v20y;
          if (pk) STV24(vi11);
          a[0] = x; a[1] = y; a[2] = z; }
        for (int l = 0; l < 4; l++) g22[l] = ftoi_(v22[l], 16.0f);
        if (pk) ST4(vi11 + 1, v26);
        m0 = a[0] - v20y * c19z; m1 = a[1] - c20z * v19x; m2 = a[2] - v20x * v19y;
        u32 mac3ff = macl(m0, 0) | macl(m1, 1) | macl(m2, 2);
        ST4(vi7 - 3, v26);
        /* 400-403 */
        clip = ((clip << 6) | clipj(v29)) & 0xFFFFFFu;
        qa(d, vi7 + 30)[3] = ONE;
        v19x = v20x * v18x; v19y = v20y * v18x;
        ST3F(vi7 + 94, v23);
        v20x = v23[0] - v21x; v20y = v23[1] - v21y;
        vi2 = g22[3] & 0xFFFF;
        for (int l = 0; l < 3; l++) v24[l] = v23[l] * Q;
        vi1 = vi4 & mac3ff;
        GV_CULL(gv - 2);
        /* 404-409 */
        for (int l = 0; l < 4; l++) v26[l] = ftoi_(v25[l], 1.0f);
        GV_LC(gv - 1, v23, v26);                   /* (vertex gv - 1: its light coordinates and colour) */
        vi1 = (vi1 + 0x3FE0) & 0xFFFF;
        for (int l = 0; l < 4; l++) v25[l] = (float)(int32_t)c12[l];
        vi1 &= vi5;
        vi3 = (vi1 + vi1) & 0xFFFF;
        vi3 = (vi3 + vi1) & 0xFFFF;
        vi1 = (clip & 0x3FFFFu) != 0;
        v25[3] = v25[3] * p[3];
        vi1 = ld16(d, vi1 + 9, 0);
        /* 40a-40f */
        for (int l = 0; l < 4; l++) a[l] = M[0][l] * p[0];
        vi2 = (vi2 | vi3) & 0xFFFF;
        for (int l = 0; l < 4; l++) a[l] = a[l] + M[1][l] * p[1];
        if (pk) ST4(vi11 + 2, g22);
        for (int l = 0; l < 4; l++) a[l] = a[l] + M[2][l] * p[2];
        v21x = v23[0]; v21y = v23[1];
        for (int l = 0; l < 4; l++) v22[l] = v17[l] * Q;
        vi2 = (vi2 | vi1) & 0xFFFF;
        FIN(v17, M);
        if (pk) qa(d, vi11 + 2)[3] = vi2;
        qa(d, vi7 + 93)[3] = vi2;
        /* 410-415 */
        for (int l = 0; l < 4; l++) a[l] = L[0][l] * p[0];
        vi9 = (vi9 - 1) & 0xFFFF;
        for (int l = 0; l < 4; l++) v29[l] = v22[l] - c30[l];
        vi11 = (vi11 + 3) & 0xFFFF;
        for (int l = 0; l < 4; l++) a[l] = a[l] + L[1][l] * p[1];
        vi8 = (vi8 - 1) & 0xFFFF;
        for (int l = 0; l < 4; l++) a[l] = a[l] + L[2][l] * p[2];
        FIN(v23, L);
        if ((int16_t)vi9 <= 0) { start = 1; continue; }
        if ((int16_t)vi8 > 0) continue;
        break;
    }
    /* 417-42c: the second-last vertex out */
    v22[3] = 1.0f * cI;
    vi7 = (vi7 + 1) & 0xFFFF;
    v18x = v18x * v18z;
    Q = qdiv(v17[3]);
    for (int l = 0; l < 4; l++) v29[l] = v29[l] * c31[l];
    if (pk) STV24(vi11);
    { float x = v19y * c20z, y = c19z * v20x, z = v19x * v20y;
      if (pk) ST4(vi11 + 1, v26);
      a[0] = x; a[1] = y; a[2] = z; }
    for (int l = 0; l < 4; l++) g22[l] = ftoi_(v22[l], 16.0f);
    ST4(vi7 - 3, v26);
    m0 = a[0] - v20y * c19z; m1 = a[1] - c20z * v19x; m2 = a[2] - v20x * v19y;
    u32 mac41c = macl(m0, 0) | macl(m1, 1) | macl(m2, 2);
    qa(d, vi7 + 30)[3] = ONE;
    v19x = v20x * v18x; v19y = v20y * v18x;
    ST3F(vi7 + 94, v23);
    v20x = v23[0] - v21x; v20y = v23[1] - v21y;
    clip = ((clip << 6) | clipj(v29)) & 0xFFFFFFu;
    vi2 = g22[3] & 0xFFFF;
    for (int l = 0; l < 3; l++) v24[l] = v23[l] * Q;
    vi1 = vi4 & mac41c;
    GV_CULL(gv - 1);
    for (int l = 0; l < 4; l++) v26[l] = ftoi_(v25[l], 1.0f);
    GV_LC(gv, v23, v26);                           /* (the last vertex) */
    vi1 = (vi1 + 0x3FE0) & 0xFFFF;
    vi1 &= vi5;
    vi3 = (vi1 + vi1) & 0xFFFF;
    if (pk) ST4(vi11 + 2, g22);
    for (int l = 0; l < 4; l++) v22[l] = v17[l] * Q;
    vi3 = (vi3 + vi1) & 0xFFFF;
    vi1 = (clip & 0x3FFFFu) != 0;
    vi1 = ld16(d, vi1 + 9, 0);
    vi2 = (vi2 | vi3) & 0xFFFF;
    for (int l = 0; l < 4; l++) v29[l] = v22[l] - c30[l];
    v21x = v23[0]; v21y = v23[1];
    v22[3] = 1.0f * cI;
    vi2 = (vi2 | vi1) & 0xFFFF;
    if (pk) qa(d, vi11 + 2)[3] = vi2;
    /* 42d-440: the last vertex out */
    for (int l = 0; l < 4; l++) v29[l] = v29[l] * c31[l];
    qa(d, vi7 + 93)[3] = vi2;
    u32 mac42d = macl(v29[3], 3);
    for (int l = 0; l < 4; l++) g22[l] = ftoi_(v22[l], 16.0f);
    vi11 = (vi11 + 3) & 0xFFFF;
    vi7 = (vi7 + 1) & 0xFFFF;
    { float x = v19y * c20z, y = c19z * v20x, z = v19x * v20y;
      if (pk) STV24(vi11);
      a[0] = x; a[1] = y; a[2] = z; }
    clip = ((clip << 6) | clipj(v29)) & 0xFFFFFFu;
    if (pk) ST4(vi11 + 1, v26);
    m0 = a[0] - v20y * c19z; m1 = a[1] - c20z * v19x; m2 = a[2] - v20x * v19y;
    u32 mac432 = macl(m0, 0) | macl(m1, 1) | macl(m2, 2) | (mac42d & 0x1111u);
    vi2 = g22[3] & 0xFFFF;
    if (pk) ST4(vi11 + 2, g22);
    ST4(vi7 - 3, v26);
    vi1 = vi4 & mac432;
    GV_CULL(gv);
    vi1 = (vi1 + 0x3FE0) & 0xFFFF;
    vi1 &= vi5;
    vi3 = (vi1 + vi1) & 0xFFFF;
    vi3 = (vi3 + vi1) & 0xFFFF;
    vi1 = (clip & 0x3FFFFu) != 0;
    vi1 = ld16(d, vi1 + 9, 0);
    vi2 = (vi2 | vi3) & 0xFFFF;
    vi2 = (vi2 | vi1) & 0xFFFF;
    if (pk) qa(d, vi11 + 2)[3] = vi2;
    qa(d, vi7 + 93)[3] = vi2;
    if (g) g->n = gv + 1;
    memcpy(s->a, a, sizeof a);
    memcpy(s->v17, v17, sizeof v17); memcpy(s->v23, v23, sizeof v23); memcpy(s->v24, v24, sizeof v24);
    memcpy(s->v25, v25, sizeof v25); memcpy(s->v29, v29, sizeof v29); memcpy(s->g22, g22, sizeof g22);
    memcpy(s->v26, v26, sizeof v26); memcpy(s->v15, v15, sizeof v15);
    s->v18x = v18x; s->v18z = v18z; s->v19x = v19x; s->v19y = v19y; s->v20x = v20x; s->v20y = v20y; s->v21x = v21x;
    s->v21y = v21y; s->Q = Q;
    s->vi1 = vi1; s->vi2 = vi2; s->vi3 = vi3; s->vi4 = vi4; s->vi5 = vi5; s->vi7 = vi7; s->vi8 = vi8; s->vi9 = vi9;
    s->vi10 = vi10; s->vi11 = vi11; s->vi12 = vi12; s->clip = clip; s->mac = mac432;
#undef LOAD16
#undef MUL3
#undef FIN
#undef ST4
#undef ST3F
#undef STV24
#undef GV_LC
#undef GV_CULL
}

/* the loop's state into the registers (as the translated loop leaves them; the header's VF18.y = h) */
static void st_regs(R5900VU0 *r, const St *s, float h)
{
    memcpy(r->vf[15].w, s->v15, 16);
    memcpy(r->vf[16].w, s->v16r, 16);
    for (int l = 0; l < 4; l++) {
        r->vf[17].w[l] = fb(s->v17[l]);
        r->vf[22].w[l] = s->g22[l];
        r->vf[23].w[l] = fb(s->v23[l]);
        r->vf[25].w[l] = fb(s->v25[l]);
        r->vf[26].w[l] = s->v26[l];
        r->vf[29].w[l] = fb(s->v29[l]);
        r->acc.w[l] = fb(s->a[l]);
    }
    r->vf[18].w[0] = fb(s->v18x); r->vf[18].w[1] = fb(h); r->vf[18].w[2] = fb(s->v18z);
    r->vf[19].w[0] = fb(s->v19x); r->vf[19].w[1] = fb(s->v19y);
    r->vf[20].w[0] = fb(s->v20x); r->vf[20].w[1] = fb(s->v20y);
    r->vf[21].w[0] = fb(s->v21x); r->vf[21].w[1] = fb(s->v21y);
    for (int l = 0; l < 3; l++) r->vf[24].w[l] = fb(s->v24[l]);
    r->vi[1] = s->vi1; r->vi[2] = s->vi2; r->vi[3] = s->vi3; r->vi[4] = s->vi4; r->vi[5] = s->vi5; r->vi[7] = s->vi7;
    r->vi[8] = s->vi8; r->vi[9] = s->vi9; r->vi[10] = s->vi10; r->vi[11] = s->vi11; r->vi[12] = s->vi12;
    r->vi[17] = s->mac;
    r->vi[18] = s->clip;
    r->vi[22] = fb(s->Q);
}

/* the clipper's first part without its writes: 1 = a triangle needs clipping (0x8000 without 0x4000 in the ADC word
   of a strip's third vertex on); else the VI registers its no-clip path leaves */
typedef struct { u32 vi2, vi6, vi7, vi8, vi9, vi10; } Scan;
static int clip_scan(uint8_t *d, u32 top, u32 vi13, Scan *o)
{
    u32 c10 = ((top & 0x3FF) + 2) & 0xFFFF, c8 = ld16(d, c10, 3), c7 = (c10 + 8) & 0xFFFF, c9, c6, c1, c2;
    int guard = 0;
    for (;;) {
        /* 4ed-4f8 */
        c9 = ld16(d, c10, 0) & 0x7FFF;
        c6 = ld16(d, c10, 1);
        c1 = ld16(d, c7 + 98, 3);
        c10 = (c10 + 1) & 0xFFFF;
        c7 = (c7 + 2) & 0xFFFF;
        c9 = (c9 - 2) & 0xFFFF;
        c2 = c1 & 0x4000;
        c1 &= vi13;
        c8 = (c8 - 2) & 0xFFFF;
        for (;;) {
            if (c1 != 0 && c2 == 0) return 1;      /* 4fa-4fd */
            c1 = ld16(d, c7 + 97, 3);              /* 63e-647 */
            c9 = (c9 - 1) & 0xFFFF;
            c8 = (c8 - 1) & 0xFFFF;
            c2 = c1 & 0x4000;
            c1 &= vi13;
            int more = (int16_t)c9 > 0;
            c7 = (c7 + 1) & 0xFFFF;
            if (++guard > 4096) return 1;
            if (!more) break;
        }
        if ((int16_t)c8 <= 0) break;
    }
    o->vi2 = c2; o->vi6 = c6; o->vi7 = c7; o->vi8 = c8; o->vi9 = c9; o->vi10 = c10;
    return 0;
}

/* the clipper when no triangle needs it, and the call's end (0x4d1-0x4fd, 0x63e-0x654, 0x0e5, 0x0db-0x0dc) */
static void clip_none(R5900VU0 *r, uint8_t *d, u32 top, const St *s, const Scan *sc, void (*kick)(uint32_t qw))
{
    memcpy(r->vf[28].w, qa(d, (top & 0x3FF) + 1), 16);
    u32 vi11 = (s->vi12 + 0x7B) & 0xFFFF;
    for (int k = 0; k < 8; k++) memcpy(qa(d, 0xFF - (u32)k), r->vf[1 + k].w, 16);   /* VF01..08, VF24 saved */
    memcpy(qa(d, 0xF7), r->vf[24].w, 16);
    memcpy(r->vf[29].w, qa(d, 8), 16);
    qa(d, vi11)[0] = r->vi[13] & 0xFFFF;           /* the second packet: its EOP tag */
    r->vf[26].w[0] = r->vf[26].w[1] = r->vf[26].w[2] = 0;
    r->vf[26].w[3] = ONE;
    for (int k = 0; k < 8; k++) memcpy(r->vf[1 + k].w, qa(d, 0xFF - (u32)k), 16);   /* ... restored */
    memcpy(r->vf[24].w, qa(d, 0xF7), 16);
    memcpy(r->vf[18].w, qa(d, 5), 16);
    kick(vi11);
    r->vi[1] = 0x112;
    r->vi[2] = sc->vi2;
    r->vi[3] = s->vi12;
    r->vi[6] = sc->vi6;
    r->vi[7] = sc->vi7;
    r->vi[8] = sc->vi8;
    r->vi[9] = sc->vi9;
    r->vi[10] = sc->vi10;
    r->vi[11] = vi11;
    r->vi[12] = vi11;
    r->vi[14] = 0x100;
    r->vi[15] = 0xE7;
    r->vi[17] = 0xE;                               /* the MAC flags of 0x648's MUL: x y z zero, w positive */
    r->vi[26] = 0xDD;
}

/* ------------------------------------------------------------------ options, counters */
int ff12_native6e8_opt = FF12_DEF_NATIVE6E8;       /* --native6e8 (pack_main.c); FF12_NATIVE6E8 first */
static int mode = -1;                              /* 0 off, 1 packet, 2 GPU, 3 GPU incl. clipping, 9 check */
static void mode_init(void)
{
    if (mode >= 0) return;
    const char *e = getenv("FF12_NATIVE6E8");
    if (e && !strcmp(e, "check")) mode = 9;
    else if (e) mode = atoi(e);
    else mode = ff12_native6e8_opt > 0 ? ff12_native6e8_opt : 0;
    if (mode) LOG("NATIVE6E8: the shadow projection (MSCAL 0x6e8) %s\n", mode == 9 ? "checked against the microcode" :
                                                                     mode == 1 ? "native (packets)" :
                                                                     mode == 2 ? "native (the GPU's vertex shader)" :
                                                                     "native (the GPU's vertex shader, clipping too)");
}
static uint64_t n_calls, n_clip, n_other_hdr, n_bad, n_gpu, n_gpu_tris, n_gpu_drawn, n_gpu_fall, n_gpu_clip;
FF12_FB(hdr, "native6e8: not taken (header)", n_other_hdr)
FF12_FB(bad, "native6e8: not taken (shape)", n_bad)
FF12_FB(fall, "native6e8: GPU form fell back to packets", n_gpu_fall)

static int taken(R5900VU0 *r, uint8_t *d, u32 top)
{
    u32 hdr = r->vi[1] & 0xFFFF;
    if (hdr != 0x110 && hdr != 0x112) { n_other_hdr++; FF12_PINK_NOW(); return 0; }
    /* (the clipper's save area 0xf7..0xff away from the batch: the scan here reads the batch before those writes) */
    u32 t1 = (top & 0x3FF) + 1;
    if ((t1 <= 0xFF && t1 + 0x88 >= 0xF7) || !loop_ends(d, top)) { n_bad++; FF12_PINK_NOW(); return 0; }
    return 1;
}

/* the call natively (form 1) on context c (registers c->vu0, memory d = rt_vu1_mem); prog runs the translated image
   (the clipper when a triangle needs it); 1 = done */
/* after the loop (packet written): its kick, the registers, the clipper (natively when no triangle needs it, else
   translated from 0x4d1 on the loop's state) */
static void x6_tail(R5900Ctx *c, uint8_t *d, u32 top, const St *s, float h, void (*kick)(uint32_t qw),
                    int (*prog)(R5900Ctx *, uint32_t))
{
    R5900VU0 *r = &c->vu0;
    kick(s->vi12);
    st_regs(r, s, h);
    Scan sc;
    if (clip_scan(d, top, r->vi[13] & 0xFFFF, &sc)) {
        n_clip++;
        r->vi[1] = 0x4D1;
        r->vi[15] = 0xE5;
        if (!prog || prog(c, 0x4D1 * 8) != 0) LOG("NATIVE6E8: the clipper did not run (f%llu)\n", (unsigned long long)hle_frame);
        return;
    }
    clip_none(r, d, top, s, &sc, kick);
}
static int x6_call(R5900Ctx *c, uint8_t *d, u32 top, void (*kick)(uint32_t qw), int (*prog)(R5900Ctx *, uint32_t))
{
    R5900VU0 *r = &c->vu0;
    if (!taken(r, d, top)) return 0;
    float h = (r->vi[1] & 0xFFFF) == 0x110 ? 1.0f : -1.0f;
    St s;
    x6_loop(r, d, top, h, 1, &s, NULL);
    x6_tail(c, d, top, &s, h, kick, prog);
    return 1;
}

/* --x6kick 0 (shadow, default 0 = skip; 1 = as before): the GPU form's end-of-call kick - the clipper's second packet,
   an EOP GIF tag with NLOOP 0 and no PRE when nothing needed clipping - is not handed to the GS side: it draws and
   writes nothing there (a ring record and a GIF parse per call saved, ~80 calls a presented frame in the boss fight).
   Any other packet at that address (PRE set, NLOOP > 0) is kicked as before. */
int ff12_x6kick_opt = FF12_DEF_X6KICK;
static uint64_t n_kick_skip;
static uint8_t *x6_d;
static void (*x6_kick_fwd)(uint32_t qw);
static void x6_kick_gpu(uint32_t qw)
{
    const u32 *t = qa(x6_d, qw);
    if ((t[0] & 0x7FFFu) == 0 && (t[0] & 0x8000u) && !(t[1] & (1u << 14))) { n_kick_skip++; return; }
    x6_kick_fwd(qw);
}
/* --x6cull 1 (shadow, default 1; with --c3 2): a projection call whose vertices all lie beyond one edge of the light
   mask's square in light space (S/Q < -m, > 1 + m, T/Q likewise; Q > 0; m = 1/1024) draws nothing --c3 keeps (it drops
   every triangle with its three vertices beyond one edge), so the call is not run: no transform loop, no triangles to
   the GS side. The light coordinates are VF08..11 times the position (VU memory, TOP + 2 + 40 + k), as the loop makes
   them. The VU1 state is then the clipper's end (as --native6e8 3 leaves it: VI01 = 0x112, VF01..08 / VF24 saved and
   restored, VF18 / VF28 / VF29 from memory, the end tag) without the loop's in-place writes and with its registers
   as they were (nothing reads them: the next call's header and loop set what they use; the game never reads VU1). */
int ff12_x6cull_opt = FF12_DEF_X6CULL;
static uint64_t n_x6cull;
static uint64_t n_x6tri;                           /* triangles not handed on (each beyond one edge of the square) */
/* 1: the call's strips (one PRIM) sample a light mask --c3 2 takes, with S T Q (not FST): its footprint rule applies */
static int x6_c3mask(uint8_t *d, u32 T, int ntag)
{
    int ff12_b2_attr_tex0(uint64_t prim, uint64_t *attr, uint64_t *tex0);
    int ff12_gpu_c3_masktex(uint64_t tex0);
    uint64_t sp = ((uint64_t)qa(d, T)[1] >> 15) & 0x7FF, attr, tex0;
    for (int k = 1; k < ntag; k++) if ((((uint64_t)qa(d, T + (u32)k)[1] >> 15) & 0x7FF) != sp) return 0;
    return ff12_b2_attr_tex0(sp, &attr, &tex0) && (attr & 16) && !(attr & 256) && ff12_gpu_c3_masktex(tex0);
}
/* (as c3_add, ff12_gpu.c: the same arithmetic on the same values) 1: the triangle lies beyond one edge of the square */
static inline int x6_out(const VtxN *a, const VtxN *b, const VtxN *c)
{
    const VtxN *tv[3] = {a, b, c};
    int lo_s = 0, hi_s = 0, lo_t = 0, hi_t = 0;
    for (int i = 0; i < 3; i++) {
        float q = tv[i]->q;
        if (!(q > 0.0f)) return 0;
        float s = (tv[i]->s + 0.0f) / q, t = (tv[i]->t + 0.0f) / q;
        lo_s += s < 0.0f; hi_s += s > 1.0f; lo_t += t < 0.0f; hi_t += t > 1.0f;
    }
    return lo_s == 3 || hi_s == 3 || lo_t == 3 || hi_t == 3;
}
static inline int x6_outh(const VtxN *a, const VtxN *b, const VtxN *c)   /* (--x6lean 1: x6_out without the divisions) */
{
    const VtxN *tv[3] = {a, b, c};
    int lo_s = 0, hi_s = 0, lo_t = 0, hi_t = 0;
    for (int i = 0; i < 3; i++) {
        const float q = tv[i]->q;
        if ((int32_t)fb(q) <= 0) return 0;         /* (!(q > 0)) */
        lo_s += (int32_t)fb(tv[i]->s) < 0 && (fb(tv[i]->s) & 0x7FFFFFFFu); hi_s += tv[i]->s > q;
        lo_t += (int32_t)fb(tv[i]->t) < 0 && (fb(tv[i]->t) & 0x7FFFFFFFu); hi_t += tv[i]->t > q;
    }
    return lo_s == 3 || hi_s == 3 || lo_t == 3 || hi_t == 3;
}
static int x6_reject(R5900VU0 *r, uint8_t *d, u32 T, u32 n, int ntag)
{
    if (!x6_c3mask(d, T, ntag)) return 0;
    float L[4][3];
    for (int c = 0; c < 4; c++) for (int l = 0; l < 3; l++) L[c][l] = cf(r->vf[8 + c].w[l]);
    const float m = 1.0f / 1024.0f;
    int ls = 1, hs = 1, lt = 1, ht = 1;
    for (u32 k = 0; k < n; k++) {
        const u32 *q = qa(d, T + 40 + k);
        float x = cf(q[0]), y = cf(q[1]), z = cf(q[2]);
        float S = L[0][0] * x + L[1][0] * y + L[2][0] * z + L[3][0];
        float Tt = L[0][1] * x + L[1][1] * y + L[2][1] * z + L[3][1];
        float Q = L[0][2] * x + L[1][2] * y + L[2][2] * z + L[3][2];
        if (!(Q > 0.0f)) return 0;
        ls &= S < -m * Q; hs &= S > (1.0f + m) * Q; lt &= Tt < -m * Q; ht &= Tt > (1.0f + m) * Q;
        if (!(ls | hs | lt | ht)) return 0;
    }
    return 1;
}
/* --x6lean N (lane WROTH 2026-12-07; with --c3, effects rule): bit 1, the GPU form's vertices without the transform loop - per vertex only
   what the GPU form hands on: the position (w 1), the light coordinates (VF08..11 times it, the loop's order), the colour
   (VF12, alpha times the position's w) and the winding cull of the triangle it ends (light-space x y, alternating along
   the strip, times VF18.y); no VU memory written, no packet, no camera transform / DIV / FTOI / clip flags (the GPU
   clips; nothing reads the loop's registers: as --x6cull's rejected calls, the call ends with clip_none). The footprint
   test (--x6cull) on the homogeneous coordinates (no divisions). Bit 2: the GS side's c3_add footprint test without the
   divisions (ff12_gpu.c). Exact GS-side trims (ff12_gpu.c): bit 4, a native list's texel extents without the division
   for Q = 1 vertices; bit 8, c3_add compares a call's key / uniforms with the open segment once, not once a triangle. Bit 64 (host check): the loop runs too, its vertices / culls compared. */
#ifdef HLE_VITA
int ff12_x6lean = 15;                              /* (2026-12-07 Vita default, lane WROTH) */
#else
int ff12_x6lean;
#endif
static uint64_t xl_st[6];                          /* lean calls, vertices; check: calls, vertex words differing, culls differing, calls */
static void x6_lean(R5900VU0 *r, uint8_t *d, u32 T, u32 n, int ntag, float h, Gpu6 *g)
{
    float L[4][4];
    for (int c = 0; c < 4; c++) for (int l = 0; l < 4; l++) L[c][l] = cf(r->vf[8 + c].w[l]);
    u32 c12[4];
    memcpy(c12, r->vf[12].w, 16);
    uint8_t col[4];
    for (int l = 0; l < 3; l++) col[l] = (uint8_t)ftoi_((float)(int32_t)c12[l], 1.0f);
    const float a3 = (float)(int32_t)c12[3];
    g->n = (int)n; g->ns = ntag;
    int f = 0;
    for (int k = 0; k < ntag; k++) {
        const u32 *t = qa(d, T + (u32)k);
        memcpy(g->tag[k], t, 16);
        g->sfirst[k] = f; g->slen[k] = (int)(t[0] & 0x7FFF);
        const int e = f + g->slen[k];
        for (int j = f; j < e; j++) {
            const u32 *q = qa(d, T + 40 + (u32)j);
            const float x = cf(q[0]), y = cf(q[1]), z = cf(q[2]), w = cf(q[3]);
            VtxN *o = &g->v[j];
            float a[3];
            for (int l = 0; l < 3; l++) a[l] = L[0][l] * x;
            for (int l = 0; l < 3; l++) a[l] = a[l] + L[1][l] * y;
            for (int l = 0; l < 3; l++) a[l] = a[l] + L[2][l] * z;
            o->x = x; o->y = y; o->z = z; o->w = 1.0f;
            o->s = a[0] + L[3][0] * 1.0f; o->t = a[1] + L[3][1] * 1.0f; o->q = a[2] + L[3][2] * 1.0f;
            o->c[0] = col[0]; o->c[1] = col[1]; o->c[2] = col[2]; o->c[3] = (uint8_t)ftoi_(a3 * w, 1.0f);
            g->cull[j] = 0;
            if (j - f >= 2) {                      /* (the loop's OPMULA / OPMSUB z lane: e1 = previous edge times +-h) */
                const VtxN *p2 = &g->v[j - 2], *p1 = &g->v[j - 1];
                const float sg = ((j - f) & 1) ? h : 0.0f - h;
                const float e1x = (p1->s - p2->s) * sg, e1y = (p1->t - p2->t) * sg, e2x = o->s - p1->s, e2y = o->t - p1->t;
                const float m2 = e1x * e2y - e2x * e1y;
                g->cull[j] = (uint8_t)(fb(m2) >> 31);
            }
        }
        f = e;
    }
    xl_st[0]++; xl_st[1] += n;
}
/* the GPU form: 1 = done; 0 = not taken (nothing changed) */
static int x6_gpu(R5900Ctx *c, uint8_t *d, u32 top, void (*kick)(uint32_t qw), int (*prog)(R5900Ctx *, uint32_t))
{
    R5900VU0 *r = &c->vu0;
    if (!taken(r, d, top)) return 0;
    u32 T = ((top & 0x3FF) + 2) & 0x3FF, n = ld16(d, T, 3);
    if (n < 3 || n > 64 || T + 0x88 > 0x400) return 0;
    int ntag;
    {   /* strips and fans whose vertex counts add up to the total */
        u32 sum = 0, k = 0;
        while (sum < n && k < 16) {
            const u32 *t = qa(d, T + k);
            u32 nl = t[0] & 0x7FFF, ty = (t[1] >> 15) & 7;
            if (nl < 3 || (ty != 4 && ty != 5)) return 0;
            sum += nl;
            k++;
        }
        if (sum != n) return 0;
        ntag = (int)k;
    }
    if (ff12_x6cull_opt > 0 && x6_reject(r, d, T, n, ntag)) {   /* (--x6cull: nothing of it would be kept) */
        St s0;
        memset(&s0, 0, sizeof s0);
        s0.vi12 = (T + 0x88) & 0xFFFF;             /* (the loop's packet start: vi7 + 0x80 with vi7 = TOP + 2 + 8) */
        Scan sc0;
        memset(&sc0, 0, sizeof sc0);
        n_x6cull++;
        n_gpu++;
        if (ff12_x6kick_opt == 0) { x6_d = d; x6_kick_fwd = kick; clip_none(r, d, top, &s0, &sc0, x6_kick_gpu); }
        else clip_none(r, d, top, &s0, &sc0, kick);
        return 1;
    }
    static Gpu6 g;
    g.n = 0; g.ns = 0;
    float h = (r->vi[1] & 0xFFFF) == 0x110 ? 1.0f : -1.0f;
    St s;
    const int lean = (ff12_x6lean & 1) && ff12_gpu_c3_on() && n <= XV_MAX;
    Scan sc;
    int ok, need;
    if (lean) {                                    /* (--x6lean 1: the vertices without the loop; the GPU clips) */
        x6_lean(r, d, T, n, ntag, h, &g);
#ifndef HLE_VITA
        if (ff12_x6lean & 64) {                     /* (host check: the loop on a copy of VU memory, its vertices compared) */
            static uint8_t cm[16384];
            static Gpu6 ge;
            static R5900VU0 cr;
            memcpy(cm, d, sizeof cm); cr = *r;
            ge.n = 0; ge.ns = 0;
            St s2;
            x6_loop(&cr, cm, top, h, 1, &s2, &ge);
            xl_st[2]++;
            int bad = 0;
            if (ge.n != g.n) bad = 1;
            for (int j = 0; j < g.n && j < ge.n; j++) {
                if (memcmp(&ge.v[j], &g.v[j], sizeof g.v[j])) { xl_st[3]++; bad = 1;
                    if (xl_st[3] <= 6) LOG("X6LEAN f%llu v%d: loop %g %g %g %g c %02x%02x%02x%02x stq %g %g %g lean %g %g %g %g c %02x%02x%02x%02x stq %g %g %g\n",
                        (unsigned long long)hle_frame, j, ge.v[j].x, ge.v[j].y, ge.v[j].z, ge.v[j].w, ge.v[j].c[0], ge.v[j].c[1], ge.v[j].c[2], ge.v[j].c[3],
                        ge.v[j].s, ge.v[j].t, ge.v[j].q, g.v[j].x, g.v[j].y, g.v[j].z, g.v[j].w, g.v[j].c[0], g.v[j].c[1], g.v[j].c[2], g.v[j].c[3],
                        g.v[j].s, g.v[j].t, g.v[j].q); }
            }
            for (int k = 0; k < g.ns && k < ge.ns; k++)
                for (int j = g.sfirst[k] + 2; j < g.sfirst[k] + g.slen[k] && j < ge.n; j++)
                    if (ge.cull[j] != g.cull[j]) { xl_st[4]++; bad = 1; }
            xl_st[5] += (uint64_t)bad;
            if ((xl_st[2] & 8191) == 0)
                LOG("X6LEAN f%llu: checked calls %llu (differing %llu): vertices differing %llu, culls differing %llu\n", (unsigned long long)hle_frame,
                    (unsigned long long)xl_st[2], (unsigned long long)xl_st[5], (unsigned long long)xl_st[3], (unsigned long long)xl_st[4]);
        }
#endif
        ok = 1; need = 0;
        memset(&sc, 0, sizeof sc);
        memset(&s, 0, sizeof s);
        s.vi12 = (T + 0x88) & 0xFFFF;              /* (as the rejected calls: the end kick's address) */
    } else {
    x6_loop(r, d, top, h, 1, &s, &g);              /* (the packet written too: a call the GPU form does not take is
                                                      then form 1's, without running the loop again) */
    ok = g.ns == ntag && g.n == (int)n; need = ok ? clip_scan(d, top, r->vi[13] & 0xFFFF, &sc) : 1;
    }
    if (need && (mode == 3 || ff12_gpu_c3_on()) && ok) {   /* --native6e8 3 (or --c3 1): the GPU clips them too */
        memset(&sc, 0, sizeof sc);                 /* (the scan's VI registers: not as the microcode leaves them) */
        n_gpu_clip++;
        need = 0;
    }
    if (need) {
        n_gpu_fall++;
        FF12_PINK_NOW();
        x6_tail(c, d, top, &s, h, kick, prog);
        return 1;
    }
    if (!lean) st_regs(r, &s, h);
    BeNative u;
    for (int i = 0; i < 4; i++)
        for (int q = 0; q < 4; q++) u.m[4 * i + q] = cf(r->vf[i + 1].w[q]);
    for (int q = 0; q < 4; q++) u.cs[q] = 1.0f;
    u.par[0] = 255.0f; u.par[1] = 0.0f; u.par[2] = 0.0f;
    memset(u.fog, 0, sizeof u.fog);                /* (--fog: not render mode 1's) */
    u.par[3] = ff12_gpu_c3_on() ? 3.0f : 0.0f;     /* --c3 1: a light-mask projection, deferred by the GS side (ff12_gpu.c) */
    if (ff12_gsp_on && u.par[3] == 3.0f) {        /* (--gsprog: the GS side's deferred projections get a source of their own) */
        extern uint16_t ff12_gsp_c3slot;
        if (!ff12_gsp_c3slot) ff12_gsp_c3slot = ff12_gsp_prog(0x433350524f4aull, 3);
    }
    memset(u.xf, 0, sizeof u.xf);
    static VtxN tl[3 * XV_MAX];
    int nt = 0;
    const int c3m = ff12_x6cull_opt > 0 && u.par[3] == 3.0f && x6_c3mask(d, T, ntag);   /* (--x6cull: c3_add's footprint rule
                                                      here: the triangles it would drop are not handed on) */
    uint64_t prim = 0;
    for (int k = 0; k < g.ns; k++) {               /* each strip's triangles that are not culled, in order */
        uint64_t sp = ((uint64_t)g.tag[k][1] >> 15) & 0x7FF;
        if (k && sp != prim && nt) { ff12_to_native_vs((prim & ~7ull) | 3, &u, tl, 3 * nt); nt = 0; }
        prim = sp;
        int f = g.sfirst[k], e = f + g.slen[k];
        if (f < 0 || e > g.n) continue;
        for (int v = f + 2; v < e; v++) {
            n_gpu_tris++;
            if (g.cull[v]) continue;
            tl[3 * nt] = (sp & 7) == 5 ? g.v[f] : g.v[v - 2];
            tl[3 * nt + 1] = g.v[v - 1];
            tl[3 * nt + 2] = g.v[v];
            if (c3m && (lean ? x6_outh(&tl[3 * nt], &tl[3 * nt + 1], &tl[3 * nt + 2]) : x6_out(&tl[3 * nt], &tl[3 * nt + 1], &tl[3 * nt + 2]))) { n_x6tri++; continue; }   /* (--x6cull) */
            nt++;
        }
    }
    n_gpu_drawn += (uint64_t)nt;
    if (nt) ff12_to_native_vs((prim & ~7ull) | 3, &u, tl, 3 * nt);
    if (ff12_x6kick_opt == 0) { x6_d = d; x6_kick_fwd = kick; clip_none(r, d, top, &s, &sc, x6_kick_gpu); }
    else clip_none(r, d, top, &s, &sc, kick);
    n_gpu++;
    return 1;
}

/* ------------------------------------------------------------------ the check */
typedef struct { u32 at, n; } Kick;
#define KMAX 8
#define KQW 1100
static Kick nk[KMAX], vk[KMAX];
static u32 nkq[KMAX][KQW][4], vkq[KMAX][KQW][4];
static int nnk, nvk, chk_active, chk_clip;
static uint8_t chk_mem[16384];
static R5900Ctx chk_ctx;
static R5900VU0 chk_in;                            /* (debug: the registers before the call) */
static uint64_t chk_calls, chk_bad_pkt, chk_bad_mem, chk_bad_regs, chk_clip_calls, chk_vtx, chk_regmask[64];

static u32 pkt_len(const uint8_t *d, u32 qw)
{
    u32 n = 0;
    for (int guard = 0; guard < 64 && n < KQW; guard++) {
        uint64_t t;
        memcpy(&t, d + 16 * ((qw + n) & 0x3FF), 8);
        u32 nloop = (u32)(t & 0x7FFF), eop = (u32)(t >> 15) & 1, flg = (u32)(t >> 58) & 3, nreg = (u32)(t >> 60) & 15;
        if (!nreg) nreg = 16;
        u32 dn = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
        n += 1 + dn;
        if (eop) break;
    }
    return n < KQW ? n : KQW;
}
static void rec_kick(Kick *k, u32 (*q)[KQW][4], int *nk_, const uint8_t *d, u32 qw)
{
    if (*nk_ >= KMAX) return;
    Kick *p = &k[*nk_];
    p->at = qw & 0x3FF;
    p->n = pkt_len(d, qw);
    for (u32 i = 0; i < p->n; i++) memcpy(q[*nk_][i], d + 16 * ((qw + i) & 0x3FF), 16);
    (*nk_)++;
}
static void native_rec(uint32_t qw) { rec_kick(nk, nkq, &nnk, chk_mem, qw); }
extern void (*ff12_vu1_kick_hook)(uint32_t qw);    /* ff12_vif1.c: kicks recorded instead of sent */

/* before the call: 1 = this call is checked (the native result made on a copy) */
FF12_HOT int ff12_native6e8_pre(R5900Ctx *c, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr, uint32_t top,
                       int (*prog)(R5900Ctx *, uint32_t))
{
    mode_init();
    if (mode != 9 || addr != 0x6E8 || !x6_image(micro, img)) return 0;
    memcpy(chk_mem, data, sizeof chk_mem);
    chk_ctx = *c;
    chk_in = c->vu0;
    nnk = nvk = 0;
    uint8_t *save = rt_vu1_mem;
    rt_vu1_mem = chk_mem;
    ff12_vu1_kick_hook = native_rec;
    uint64_t clip0 = n_clip;
    int ok = x6_call(&chk_ctx, chk_mem, top, native_rec, prog);
    ff12_vu1_kick_hook = NULL;
    rt_vu1_mem = save;
    if (!ok) return 0;
    chk_clip = n_clip != clip0;
    chk_active = 1;
    return 1;
}

/* an XGKICK of the microcode during a checked call */
void ff12_native6e8_kick(const uint8_t *data, uint32_t qw)
{
    if (chk_active) rec_kick(vk, vkq, &nvk, data, qw);
}

/* after the call: the microcode's results against the native ones */
void ff12_native6e8_post(const R5900VU0 *r, const uint8_t *data)
{
    if (!chk_active) return;
    chk_active = 0;
    chk_calls++;
    chk_clip_calls += (uint64_t)chk_clip;
    int bad = nnk != nvk, kb = -1;
    for (int k = 0; k < nnk && k < nvk && !bad; k++) {
        if (nk[k].at != vk[k].at || nk[k].n != vk[k].n) { bad = 1; kb = k; break; }
        if (memcmp(nkq[k], vkq[k], 16 * nk[k].n)) { bad = 1; kb = k; }
        if (!k) chk_vtx += nk[k].n / 3;
    }
    if (bad) {
        chk_bad_pkt++;
        if (chk_bad_pkt <= 10) {
            LOG("NATIVE6E8 check f%llu: packets differ: native %d kicks, microcode %d", (unsigned long long)hle_frame, nnk, nvk);
            for (int k = 0; k < nnk; k++) LOG(" n%03x+%u", nk[k].at, nk[k].n);
            for (int k = 0; k < nvk; k++) LOG(" v%03x+%u", vk[k].at, vk[k].n);
            LOG("\n");
            if (kb >= 0) {
                int shown = 0;
                for (u32 i = 0; i < nk[kb].n && shown < 6; i++)
                    if (memcmp(nkq[kb][i], vkq[kb][i], 16)) {
                        shown++;
                        LOG("  kick %d qw %u: vu %08x %08x %08x %08x  native %08x %08x %08x %08x\n", kb, i, vkq[kb][i][0],
                            vkq[kb][i][1], vkq[kb][i][2], vkq[kb][i][3], nkq[kb][i][0], nkq[kb][i][1], nkq[kb][i][2],
                            nkq[kb][i][3]);
                    }
            }
        }
    }
    if (memcmp(chk_mem, data, sizeof chk_mem)) {
        chk_bad_mem++;
        if (chk_bad_mem <= 10) {
            int shown = 0;
            LOG("NATIVE6E8 check f%llu: memory differs:", (unsigned long long)hle_frame);
            for (u32 i = 0; i < 1024 && shown < 8; i++)
                if (memcmp(chk_mem + 16 * i, data + 16 * i, 16)) {
                    const u32 *a = (const u32 *)(data + 16 * i), *b = (const u32 *)(chk_mem + 16 * i);
                    LOG(" [%03x vu %08x %08x %08x %08x n %08x %08x %08x %08x]", i, a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
                    shown++;
                }
            LOG("\n");
        }
    }
    int rb = 0;
    const R5900VU0 *n = &chk_ctx.vu0;
    for (int i = 1; i < 32; i++) if (memcmp(&r->vf[i], &n->vf[i], 16)) { chk_regmask[i]++; rb = 1; }
    if (memcmp(&r->acc, &n->acc, 16)) { chk_regmask[32]++; rb = 1; }
    for (int i = 1; i < 32; i++) if (r->vi[i] != n->vi[i]) { chk_regmask[32 + i]++; rb = 1; }
    if (rb && chk_bad_regs < 6) {
        LOG("NATIVE6E8 check f%llu: registers differ (clipper %d; before: vi1 %x vf19 %08x %08x %08x vf20 %08x %08x %08x):",
            (unsigned long long)hle_frame, chk_clip, chk_in.vi[1], chk_in.vf[19].w[0], chk_in.vf[19].w[1], chk_in.vf[19].w[2],
            chk_in.vf[20].w[0], chk_in.vf[20].w[1], chk_in.vf[20].w[2]);
        for (int i = 1; i < 32; i++)
            if (memcmp(&r->vf[i], &n->vf[i], 16))
                LOG(" vf%d vu %08x %08x %08x %08x n %08x %08x %08x %08x", i, r->vf[i].w[0], r->vf[i].w[1], r->vf[i].w[2],
                    r->vf[i].w[3], n->vf[i].w[0], n->vf[i].w[1], n->vf[i].w[2], n->vf[i].w[3]);
        if (memcmp(&r->acc, &n->acc, 16))
            LOG(" acc vu %08x %08x %08x %08x n %08x %08x %08x %08x", r->acc.w[0], r->acc.w[1], r->acc.w[2], r->acc.w[3],
                n->acc.w[0], n->acc.w[1], n->acc.w[2], n->acc.w[3]);
        for (int i = 1; i < 32; i++) if (r->vi[i] != n->vi[i]) LOG(" vi%d vu %x n %x", i, r->vi[i], n->vi[i]);
        LOG("\n");
    }
    chk_bad_regs += (uint64_t)rb;
    static uint64_t bucket;
    if (chk_calls % 20000 == 0 || hle_frame / 50 != bucket) {
        bucket = hle_frame / 50;
        LOG("NATIVE6E8 check f%llu: %llu calls (%llu with the clipper), packets differ %llu, memory differs %llu, "
            "registers differ %llu; vertices %llu; not taken: header %llu, shape %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)chk_calls, (unsigned long long)chk_clip_calls, (unsigned long long)chk_bad_pkt,
            (unsigned long long)chk_bad_mem, (unsigned long long)chk_bad_regs, (unsigned long long)chk_vtx,
            (unsigned long long)n_other_hdr, (unsigned long long)n_bad);
        if (chk_bad_regs) {
            LOG("NATIVE6E8 check: registers differing (calls):");
            for (int i = 1; i < 64; i++)
                if (chk_regmask[i]) LOG(" %s%d %llu", i < 32 ? "vf" : i == 32 ? "acc" : "vi", i < 32 ? i : i == 32 ? 0 : i - 32,
                                        (unsigned long long)chk_regmask[i]);
            LOG("\n");
        }
    }
}

/* the native run: 1 = done (the microcode does not run) */
FF12_HOT int ff12_native6e8_run(R5900Ctx *c, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr, uint32_t top,
                       void (*kick)(uint32_t qw), int (*prog)(R5900Ctx *, uint32_t))
{
    mode_init();
    if (addr != 0x6E8) return 0;
    {   /* --shadows 0: the projection skipped (its masks are not drawn); VI01 as the call leaves it (FF12_X6SKIP) */
        extern int ff12_shadows_off(void);
        extern uint64_t ff12_shadow_skip_proj;
        if (ff12_shadows_off() && x6_image(micro, img)) { c->vu0.vi[1] = 0x112; ff12_shadow_skip_proj++; return 1; }
    }
    if ((mode < 1 || mode > 3) || !x6_image(micro, img)) return 0;
    {   /* debug: FF12_X6SKIP=1: the call does nothing (what the projection contributes to a frame) */
        static int skip = -1;
        if (skip < 0) skip = getenv("FF12_X6SKIP") != NULL;
        if (skip) { c->vu0.vi[1] = 0x112; return 1; }
    }
    int done = (mode >= 2 || ff12_gpu_c3_on()) && ff12_gpu_on && ff12_gpu_native_ok() ? x6_gpu(c, data, top, kick, prog)
                                                                 : x6_call(c, data, top, kick, prog);
    if (!done) return 0;
    {   /* debug: FF12_X6DBG=<from frame>: the GS state after the first calls (host: the GS on this thread) */
        static long long from = -2;
        static int lim = 24;
        if (from == -2) { const char *e = getenv("FF12_X6DBG"); from = e ? atoll(e) : -1; }
        if (from >= 0 && (long long)hle_frame >= from && lim > 0 && !ff12_gs_fwd) {
            lim--;
            const u32 *t = qa(data, ((top & 0x3FF) + 2) & 0x3FF);
            LOG("X6DBG f%llu top %03x n %u tag %08x %08x PRIM %llx FRAME %llx %llx TEX0 %llx %llx TEST %llx ALPHA %llx ZBUF %llx\n",
                (unsigned long long)hle_frame, top, t[3] & 0xFFFF, t[0], t[1], (unsigned long long)gs_regs.prim,
                (unsigned long long)gs_regs.frame[0], (unsigned long long)gs_regs.frame[1],
                (unsigned long long)gs_regs.tex0[0], (unsigned long long)gs_regs.tex0[1],
                (unsigned long long)gs_regs.test[0], (unsigned long long)gs_regs.alpha[0], (unsigned long long)gs_regs.zbuf[0]);
        }
    }
    n_calls++;
    if (n_calls % 50000 == 0)
        LOG("NATIVE6E8: %llu calls (%llu with the clipper; GPU form %llu calls (%llu clipped by the GPU), %llu triangles, "
            "%llu drawn, %llu as packets); not taken: header %llu, shape %llu; empty end kicks not sent %llu; calls outside the mask %llu, triangles %llu\n", (unsigned long long)n_calls,
            (unsigned long long)n_clip, (unsigned long long)n_gpu, (unsigned long long)n_gpu_clip, (unsigned long long)n_gpu_tris, (unsigned long long)n_gpu_drawn,
            (unsigned long long)n_gpu_fall, (unsigned long long)n_other_hdr, (unsigned long long)n_bad, (unsigned long long)n_kick_skip, (unsigned long long)n_x6cull, (unsigned long long)n_x6tri);
    return 1;
}
