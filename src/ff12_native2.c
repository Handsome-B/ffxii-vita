/* ff12_native2.c - FF12's VU1 "render mode 2" done natively (the port's own code, not a translation of the microcode).
 *
 * Render mode 2 draws FF12's lit, skinned models. The VU1 images that hold it (14 seen in gameplay, about 60% of all
 * PATH1 vertices) are built from the same modules at the same addresses and entered at MSCAL 0:
 *   0x000-0x089  setup: depth offsets, the colour and UV tables converted in place, then the skinning pass (0x100);
 *   0x100-       skinning, one of three modules: rigid (one matrix a vertex), two or three weighted matrices; the
 *                model's positions and normals into an output area (2 quadwords a vertex);
 *   0x280-0x386  the strip loop (4 vertices a turn, from an index table): transform, 1/w, a screen-box test (a
 *                vertex outside: its triangles get the ADC bit), two 4-direction light matrices, 6 light colours and
 *                an ambient, times the vertex colour, clamped (and, by a flag, at least the vertex colour); the packet
 *                TEX0 (A+D) + one strip tag + ST RGBA XYZ2 a vertex, kicked; then, when mem[0].x > 0, a second pass
 *                with x negated, the next set of matrices, its own depth offset and lighting flag, after the GIF
 *                packet at quadword 0x22.
 * A variant of the strip loop with back-face culling (0x280-0x484, 2 images) is not done here. The mode is recognised by
 * FNV-1a 64 hashes of the modules' code (no microcode in this file). Data layout and maths: work/NATIVE_MODE2.md.
 *
 * The native run reproduces the microcode's arithmetic exactly (the VU model of the translator: operands from memory
 * clamped, IEEE single in the FPU's round-toward-zero + flush-to-zero mode, products rounded before they are added)
 * and makes the same memory writes, so the packets are the same bits:
 *   --native2 1 (FF12_NATIVE2=1)  the packets in VU1 memory, kicked as the microcode kicks them;
 *   --native2 2 (FF12_NATIVE2=2)  the same memory, the strips straight to the GS's primitive intake (no GIF parse);
 *   FF12_NATIVE2=check            the microcode runs; the native run on a copy of the VU1 state is compared with it
 *                                 on every call: the kicked packets bit for bit, VU1 data memory, the registers. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_gs.h"
#include "ff12_gpu.h"

typedef uint32_t u32;

static uint64_t fnv(const uint8_t *p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t k = 0; k < n; k++) h = (h ^ p[k]) * 0x100000001B3ull;
    return h;
}

/* the modules (instruction index ranges) and their hashes */
#define SETUP_A 0x000
#define SETUP_B 0x08a
#define SKIN_A 0x100
#define LIT_A 0x280
#define LIT_B 0x387
static const uint64_t H_SETUP = 0xe9239b37486fe7cbull, H_LIT = 0x0f7806cce0f2ba1cull;
static const struct { u32 end; uint64_t hash; } skin_mod[3] = {
    {0x13a, 0xeba3a609dd830754ull},                /* rigid: one matrix a vertex */
    {0x14b, 0x2e8a01fb83ea7d01ull},                /* two weighted matrices */
    {0x161, 0xbb7872ec4f749fc3ull}};               /* three */

/* render mode 2 in this image: the skinning module's matrices a vertex (1..3), 0 = not the mode (cached per image) */
static int mode2_image(const uint8_t *micro, uint64_t img)
{
    static struct { uint64_t img; int v; } cache[64];
    static int next;
    for (int i = 0; i < 64; i++) if (cache[i].img == img && img) return cache[i].v;
    int v = 0;
    if (fnv(micro + 8 * SETUP_A, 8 * (SETUP_B - SETUP_A)) == H_SETUP && fnv(micro + 8 * LIT_A, 8 * (LIT_B - LIT_A)) == H_LIT)
        for (int k = 0; k < 3; k++)
            if (fnv(micro + 8 * SKIN_A, 8 * (skin_mod[k].end - SKIN_A)) == skin_mod[k].hash) { v = k + 1; break; }
    cache[next].img = img;
    cache[next].v = v;
    next = (next + 1) & 63;
    return v;
}

/* ------------------------------------------------------------------ VU arithmetic as the translator models it */
static inline u32 *qa(uint8_t *d, u32 qw) { return (u32 *)(d + 16 * (qw & 0x3FF)); }
static inline float uf(u32 u) { float f; memcpy(&f, &u, 4); return f; }
static inline u32 fb(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static inline float cf(u32 u) { return uf(vu0_clamp(u)); }            /* a value from memory as an FMAC operand */
static inline u32 ilw(uint8_t *d, u32 qw, int lane) { return qa(d, qw)[lane] & 0xFFFFu; }
static inline float itof(u32 x, int n) { return uf(vu0_itof(x, n)); }
static inline float rcp_div(float w)               /* DIV Q, 1.0, w */
{
    if ((fb(w) & 0x7FFFFFFFu) == 0) return uf((fb(w) & 0x80000000u) | 0x7F7FFFFFu);
    return 1.0f / w;
}
static inline float rcp_efu(float w) { return w != 0.0f ? 1.0f / w : 0.0f; }   /* ERCPR */
#define ONE 0x3F800000u

/* ------------------------------------------------------------------ setup (0x000-0x089) */
static void m2_setup(uint8_t *d)
{
    u32 *m0 = qa(d, 0), *m1 = qa(d, 1), *m2 = qa(d, 2);
    const float i100 = uf(0x3c23d70au), i255 = uf(0x3b808083u);   /* 0.01, 1/255 */
    m0[1] = 0x80;
    {
        u32 *s = qa(d, 66);
        float x = itof(s[0], 0) * i100, y = itof(s[1], 0) * i100;
        m2[0] = fb(x);
        m2[1] = fb(y);
    }
    m2[2] = 0;
    m0[2] = 0;
    m0[3] = 0;
    if ((int16_t)ilw(d, 65, 1) > 0) {              /* depth offsets: z of two points along mem[33] from mem[61] */
        float A[4][4], Bm[4][4], M[4][4];
        for (int c = 0; c < 4; c++)
            for (int i = 0; i < 4; i++) { A[c][i] = cf(qa(d, 20 + c)[i]); Bm[c][i] = cf(qa(d, 24 + c)[i]); }
        for (int c = 0; c < 4; c++)
            for (int i = 0; i < 4; i++)
                M[c][i] = ((A[0][i] * Bm[c][0] + A[1][i] * Bm[c][1]) + A[2][i] * Bm[c][2]) + A[3][i] * Bm[c][3];
        u32 *s = qa(d, 65);
        float sz = itof(s[2], 0) * i100, sw = itof(s[3], 0) * i100;
        float o[3], t[3], pz[3], pw[3];
        for (int i = 0; i < 3; i++) {
            o[i] = cf(qa(d, 61)[i]);
            t[i] = cf(qa(d, 33)[i]);
            pw[i] = t[i] * sw + o[i];
            pz[i] = t[i] * sz + o[i];
        }
        float zr[3];
        const float *pp[3] = {pw, pz, o};
        for (int k = 0; k < 3; k++) {
            const float *p = pp[k];
            float z = ((M[0][2] * p[0] + M[1][2] * p[1]) + M[2][2] * p[2]) + M[3][2] * 1.0f;
            float w = ((M[0][3] * p[0] + M[1][3] * p[1]) + M[2][3] * p[2]) + M[3][3] * 1.0f;
            zr[k] = z * rcp_div(w);
        }
        m0[2] = fb(zr[1] - zr[2]);
        m0[3] = fb(zr[0] - zr[2]);
    }
    {
        u32 *s = qa(d, 66);
        u32 z = s[2], w = s[3];
        m1[2] = z;
        m1[3] = w;
    }
    u32 cb = ilw(d, 75, 1), cn = ilw(d, 76, 1);    /* the colour table: integers -> floats / 255 */
    do {
        u32 v[4][4];
        for (int k = 0; k < 4; k++) memcpy(v[k], qa(d, cb + (u32)k), 16);
        m1[0] = ONE;
        m0[0] = ilw(d, 65, 0);
        for (int k = 0; k < 4; k++) {
            u32 *o = qa(d, cb + (u32)k);
            for (int i = 0; i < 4; i++) o[i] = fb(itof(v[k][i], 0) * i255);
        }
        cb = (cb + 4) & 0xFFFF;
        cn = (cn - 4) & 0xFFFF;
    } while ((int16_t)cn > 0);
    u32 ub = ilw(d, 75, 2), un = ilw(d, 76, 2);    /* the UV table: 12-bit fixed point -> floats, z = 1 */
    do {
        u32 *q = qa(d, ub);
        u32 x = q[0], y = q[1], w = q[3];
        q[0] = vu0_itof(x, 12);
        q[1] = vu0_itof(y, 12);
        q[2] = ONE;
        q[3] = vu0_itof(w, 12);
        ub = (ub + 1) & 0xFFFF;
        un = (un - 1) & 0xFFFF;
    } while ((int16_t)un > 0);
}

/* ------------------------------------------------------------------ skinning (0x100) */
/* input vertex j at mem[75].x + 4j: position (floats), normal (integers, 1.15), matrix offsets (x [, y, z]), weights;
   output at mem[77].x + 2j: position, normal (xyz); matrices (4 columns) at mem[77].z + offset */
static void m2_skin(uint8_t *d, int bones)
{
    u32 n = ilw(d, 76, 0), in = ilw(d, 75, 0), mb = ilw(d, 77, 2), out = ilw(d, 77, 0);
    float s = cf(qa(d, 1)[0]);                      /* x scale: 1, -1 (the second pass) */
    int per = bones == 1 ? 3 : 2;
    u32 i = n;
    do {
        for (int k = per; k > 0; k--) {
            u32 j = (i - (u32)k) & 0xFFFF;
            u32 *P = qa(d, in + 4 * j), *N = qa(d, in + 4 * j + 1), *X = qa(d, in + 4 * j + 2), *W = qa(d, in + 4 * j + 3);
            float px = cf(P[0]) * s, py = cf(P[1]), pz = cf(P[2]);
            float nx = itof(N[0], 15) * s, ny = itof(N[1], 15), nz = itof(N[2], 15);
            float po[3], no[3];
            for (int b = 0; b < bones; b++) {
                u32 a = (mb + (X[b] & 0xFFFF)) & 0xFFFF;
                const u32 *c0 = qa(d, a), *c1 = qa(d, a + 1), *c2 = qa(d, a + 2), *c3 = qa(d, a + 3);
                float wb = bones == 1 ? 1.0f : cf(W[b]);
                for (int l = 0; l < 3; l++) {
                    float p = ((cf(c0[l]) * px + cf(c1[l]) * py) + cf(c2[l]) * pz) + cf(c3[l]);
                    float q = (cf(c0[l]) * nx + cf(c1[l]) * ny) + cf(c2[l]) * nz;
                    if (bones > 1) { p = p * wb; q = q * wb; }
                    if (b == 0) { po[l] = p; no[l] = q; }
                    else { po[l] = po[l] + p; no[l] = no[l] + q; }
                }
            }
            u32 *o = qa(d, out + 2 * j), *on = qa(d, out + 2 * j + 1);
            for (int l = 0; l < 3; l++) o[l] = fb(po[l]);
            for (int l = 0; l < 3; l++) on[l] = fb(no[l]);
        }
        i = (i - (u32)per) & 0xFFFF;
    } while ((int16_t)i > 0);
}

/* ------------------------------------------------------------------ the strip loop (0x280-0x386) */
typedef struct {
    GsVertex *gv;                                  /* the direct form: the strip's vertices, ADC flags (NULL: none) */
    uint8_t *adc;
} Direct;

/* the strip (the packet at mem[77].y - 2: A+D TEX0, the strip tag, 3 quadwords a vertex); returns mem[71].x as the
   microcode leaves it in VF01.x (the second pass copies it) */
static u32 m2_lit(uint8_t *d, Direct *dv)
{
    u32 n = ilw(d, 76, 3), ib = (ilw(d, 75, 3) + n) & 0xFFFF;
    u32 pb = ilw(d, 77, 0), cb = ilw(d, 75, 1), ub = ilw(d, 75, 2);
    u32 o = (ilw(d, 77, 1) + 3 * n + 1) & 0xFFFF;  /* the end of the group (the vertices from the last group down) */
    float zoff = cf(qa(d, 0)[3]);
    float M[4][4], L[6][4], K[7][4], mx[3];
    for (int c = 0; c < 4; c++) for (int l = 0; l < 4; l++) M[c][l] = cf(qa(d, 57 + c)[l]);
    for (int c = 0; c < 6; c++) for (int l = 0; l < 4; l++) L[c][l] = cf(qa(d, 44 + c)[l]);
    for (int c = 0; c < 7; c++) for (int l = 0; l < 4; l++) K[c][l] = cf(qa(d, 50 + c)[l]);
    for (int l = 0; l < 3; l++) mx[l] = cf(qa(d, 28)[l]);
    u32 adcw = qa(d, 33)[3];
    float aw = cf(qa(d, 56)[3]);
    int keep = (int16_t)ilw(d, 1, 2) > 0;          /* > 0: no max with the vertex colour */
    u32 left = n;
    do {
        u32 st[4][3], rgba[4][4], xyz[4][4];
        int out[4];
        for (int k = 0; k < 4; k++) {
            const u32 *e = qa(d, ib - 4 + (u32)k);
            u32 pa = (pb + (e[0] & 0xFFFF)) & 0xFFFF;
            const u32 *P = qa(d, pa), *Nr = qa(d, pa + 1), *Cr = qa(d, cb + (e[1] & 0xFFFF)), *U = qa(d, ub + (e[2] & 0xFFFF));
            float px = cf(P[0]), py = cf(P[1]), pz = cf(P[2]), p[4];
            for (int l = 0; l < 4; l++) p[l] = ((M[0][l] * px + M[1][l] * py) + M[2][l] * pz) + M[3][l] * 1.0f;
            float r = k == 0 ? rcp_efu(p[3]) : rcp_div(p[3]);
            float x = p[0] * r, y = p[1] * r, z = p[2] * r;
            z = z + zoff;
            for (int l = 0; l < 3; l++) st[k][l] = fb(cf(U[l]) * r);
            float v[3] = {x, y, z};
            int in = 1;
            for (int l = 0; l < 3; l++)
                if (!((fb(0.0f - v[l]) >> 31) && (fb(v[l] - mx[l]) >> 31))) in = 0;
            out[k] = !in;
            xyz[k][0] = vu0_ftoi(fb(x), 4);
            xyz[k][1] = vu0_ftoi(fb(y), 4);
            xyz[k][2] = vu0_ftoi(fb(z), 0);
            xyz[k][3] = e[3];
            /* lighting */
            float nx = cf(Nr[0]), ny = cf(Nr[1]), nz = cf(Nr[2]), a[4], b[4];
            for (int l = 0; l < 4; l++) {
                a[l] = uf(vu0_max(fb((L[0][l] * nx + L[1][l] * ny) + L[2][l] * nz), 0));
                b[l] = uf(vu0_max(fb((L[3][l] * nx + L[4][l] * ny) + L[5][l] * nz), 0));
            }
            float lit[4];
            for (int l = 0; l < 3; l++)
                lit[l] = (((((K[0][l] * a[0] + K[1][l] * a[1]) + K[2][l] * a[2]) + K[3][l] * b[0]) + K[4][l] * b[1]) +
                          K[5][l] * b[2]) + K[6][l] * 1.0f;
            lit[3] = aw;
            for (int l = 0; l < 4; l++) {
                u32 c = fb(cf(Cr[l]) * lit[l]);
                c = vu0_mini(vu0_max(c, 0), ONE);
                if (!keep && l < 3) c = vu0_max(c, Cr[l]);
                rgba[k][l] = vu0_ftoi(fb(cf(c) * 255.0f), 0);
            }
        }
        /* the ADC word: a vertex outside, or one of the two before it in the group: mem[33].w; the two after a
           group's c / d (the group stored before this one): 0x8000 */
        if (out[0]) { xyz[0][3] = adcw; xyz[1][3] = adcw; xyz[2][3] = adcw; }
        if (out[1]) { xyz[1][3] = adcw; xyz[2][3] = adcw; xyz[3][3] = adcw; }
        if (out[2]) { xyz[2][3] = adcw; xyz[3][3] = adcw; }
        if (out[3]) xyz[3][3] = adcw;
        u32 *q;
        q = qa(d, o - 9); q[0] = st[1][0]; q[1] = st[1][1]; q[2] = st[1][2];
        q = qa(d, o - 12); q[0] = st[0][0]; q[1] = st[0][1]; q[2] = st[0][2];
        q = qa(d, o - 6); q[0] = st[2][0]; q[1] = st[2][1]; q[2] = st[2][2];
        q = qa(d, o - 3); q[0] = st[3][0]; q[1] = st[3][1]; q[2] = st[3][2];
        memcpy(qa(d, o - 10), xyz[0], 16);
        memcpy(qa(d, o - 7), xyz[1], 16);
        if (out[2]) qa(d, o + 2)[3] = 0x8000;
        memcpy(qa(d, o - 4), xyz[2], 16);
        if (out[3]) { qa(d, o + 2)[3] = 0x8000; qa(d, o + 5)[3] = 0x8000; }
        memcpy(qa(d, o - 1), xyz[3], 16);
        memcpy(qa(d, o - 11), rgba[0], 16);
        memcpy(qa(d, o - 8), rgba[1], 16);
        memcpy(qa(d, o - 5), rgba[2], 16);
        memcpy(qa(d, o - 2), rgba[3], 16);
        ib = (ib - 4) & 0xFFFF;
        left = (left - 4) & 0xFFFF;
        o = (o - 12) & 0xFFFF;
    } while ((int16_t)left > 0);
    (void)dv;
    /* the packet's head: A+D (TEX0_1 = mem[71].xy), the strip tag (mem[31], NLOOP = the vertices, EOP) */
    u32 h = ilw(d, 77, 1);
    memcpy(qa(d, h - 2), qa(d, 30), 16);
    u32 *ad = qa(d, h - 1);
    ad[0] = 0; ad[1] = 0; ad[2] = 0; ad[3] = ONE;
    ad[2] = 6;
    u32 t71[4];
    memcpy(t71, qa(d, 71), 16);
    ad[0] = t71[0]; ad[1] = t71[1];
    u32 nv = ilw(d, 76, 3);
    memcpy(qa(d, h), qa(d, 31), 16);
    qa(d, h)[0] = 0x8000 | nv;
    return t71[0];
}

/* ------------------------------------------------------------------ a call */
typedef void (*KickFn)(uint8_t *d, u32 qw);

/* the whole program from MSCAL 0 (bones: the skinning module) */
static void m2_exec(uint8_t *d, int bones, KickFn kick, Direct *dv)
{
    m2_setup(d);
    for (int pass = 0;; pass++) {
        m2_skin(d, bones);
        if (pass) kick(d, 0x22);
        u32 v1x = m2_lit(d, dv);
        kick(d, (ilw(d, 77, 1) - 2) & 0xFFFF);
        if ((int16_t)ilw(d, 0, 0) <= 0 || pass > 8) break;
        /* the second pass: mem[0].x = 0, depth offset mem[0].z, lighting flag mem[1].w, x negated, the next matrices */
        u32 *m0 = qa(d, 0), *m1 = qa(d, 1);
        m0[0] = 0;
        m0[3] = fb(1.0f * cf(m0[2]));
        u32 w = m1[3];
        m1[2] = w;
        m1[3] = v1x;
        u32 *m77 = qa(d, 77);
        m77[2] = (ilw(d, 77, 2) + 4 * ilw(d, 77, 3)) & 0xFFFF;
        m1[0] = fb(-1.0f);
    }
}

/* ------------------------------------------------------------------ options, the check */
int ff12_native2_opt = -1;                         /* --native2 (pack_main.c); -1: FF12_NATIVE2 */
static int mode = -1;                              /* 0 off, 1 packet, 2 direct, 9 check */
static void mode_init(void)
{
    if (mode >= 0) return;
    const char *e = getenv("FF12_NATIVE2");
    if (e && !strcmp(e, "check")) mode = 9;
    else if (e) mode = atoi(e);
    else mode = ff12_native2_opt > 0 ? ff12_native2_opt : 0;
    if (mode) LOG("NATIVE2: render mode 2 %s\n", mode == 9 ? "checked against the microcode" : mode == 1 ? "native (packets)" :
                                                              "native (direct to the GS)");
}

typedef struct { u32 at, n; } Kick;
#define KMAX 8
#define KQW 1100
static Kick nk[KMAX], vk[KMAX];
static u32 nkq[KMAX][KQW][4], vkq[KMAX][KQW][4];
static int nnk, nvk, chk_active;
static uint8_t chk_mem[16384], chk_in[16384];
static int chk_bones;
static R5900VU0 chk_regs;
static uint64_t chk_calls, chk_bad_pkt, chk_bad_mem, chk_bad_regs, chk_kick_bad, chk_vtx, chk_by_bones[4];
static uint64_t chk_regmask[64];                   /* registers differing: VF 0-31, ACC 32, VI 33-48, others */

/* a GIF packet's length in quadwords (tags until EOP), at most KQW */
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
static void native_rec(uint8_t *d, u32 qw) { rec_kick(nk, nkq, &nnk, d, qw); }

/* before the call: 1 = this call is checked (the native result made on a copy) */
int ff12_native2_pre(const R5900VU0 *r, const uint8_t *micro, const uint8_t *data, uint64_t img, uint32_t addr)
{
    mode_init();
    if (mode != 9 || addr != 0) return 0;
    int bones = mode2_image(micro, img);
    if (!bones) return 0;
    memcpy(chk_mem, data, sizeof chk_mem);
    memcpy(chk_in, data, sizeof chk_in);
    chk_bones = bones;
    chk_regs = *r;
    nnk = nvk = 0;
    m2_exec(chk_mem, bones, native_rec, NULL);
    chk_by_bones[bones]++;
    chk_active = 1;
    return 1;
}

/* an XGKICK of the microcode during a checked call */
void ff12_native2_kick(const uint8_t *data, uint32_t qw)
{
    if (chk_active) rec_kick(vk, vkq, &nvk, data, qw);
}

/* after the call: the microcode's results against the native ones */
void ff12_native2_post(const R5900VU0 *r, const uint8_t *data)
{
    if (!chk_active) return;
    chk_active = 0;
    chk_calls++;
    int bad = nnk != nvk, kb = -1;
    for (int k = 0; k < nnk && k < nvk && !bad; k++) {
        if (nk[k].at != vk[k].at || nk[k].n != vk[k].n) { bad = 1; kb = k; break; }
        if (memcmp(nkq[k], vkq[k], 16 * nk[k].n)) { bad = 1; kb = k; }
        chk_vtx += nk[k].n / 3;
    }
    if (bad) {
        chk_bad_pkt++;
        if (chk_bad_pkt <= 10) {
            LOG("NATIVE2 check f%llu: packets differ: native %d kicks, microcode %d", (unsigned long long)hle_frame, nnk, nvk);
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
            uint8_t *d0 = chk_in;
            LOG("NATIVE2 check f%llu: memory differs (bones %d; 75 %x %x %x %x 76 %x %x %x %x 77 %x %x %x %x):",
                (unsigned long long)hle_frame, chk_bones, ilw(d0, 75, 0), ilw(d0, 75, 1), ilw(d0, 75, 2), ilw(d0, 75, 3),
                ilw(d0, 76, 0), ilw(d0, 76, 1), ilw(d0, 76, 2), ilw(d0, 76, 3), ilw(d0, 77, 0), ilw(d0, 77, 1),
                ilw(d0, 77, 2), ilw(d0, 77, 3));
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
    for (int i = 1; i < 32; i++) if (memcmp(&r->vf[i], &chk_regs.vf[i], 16)) { chk_regmask[i]++; rb = 1; }
    if (memcmp(&r->acc, &chk_regs.acc, 16)) { chk_regmask[32]++; rb = 1; }
    for (int i = 1; i < 32; i++) if (r->vi[i] != chk_regs.vi[i]) { chk_regmask[32 + i]++; rb = 1; }
    chk_bad_regs += (uint64_t)rb;
    if (chk_calls % 20000 == 0) {
        LOG("NATIVE2 check: %llu calls (rigid %llu, 2 matrices %llu, 3 %llu), packets differ %llu, memory differs %llu, "
            "registers differ %llu; vertices %llu\n", (unsigned long long)chk_calls, (unsigned long long)chk_by_bones[1],
            (unsigned long long)chk_by_bones[2], (unsigned long long)chk_by_bones[3], (unsigned long long)chk_bad_pkt,
            (unsigned long long)chk_bad_mem, (unsigned long long)chk_bad_regs, (unsigned long long)chk_vtx);
        LOG("NATIVE2 check: registers differing (calls):");
        for (int i = 1; i < 64; i++)
            if (chk_regmask[i]) LOG(" %s%d %llu", i < 32 ? "vf" : i == 32 ? "acc" : "vi", i < 32 ? i : i == 32 ? 0 : i - 32,
                                    (unsigned long long)chk_regmask[i]);
        LOG("\n");
    }
}

/* the native run: 1 = done (the microcode does not run) */
static uint64_t run_calls, run_by_bones[4];
static uint8_t *run_data;
static void (*run_kick)(uint32_t qw);
static void kick_packet(uint8_t *d, u32 qw) { (void)d; run_kick(qw); }

int ff12_native2_run(R5900VU0 *r, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr,
                     void (*kick)(uint32_t qw))
{
    mode_init();
    if (mode != 1 && mode != 2) return 0;
    if (addr != 0) return 0;
    int bones = mode2_image(micro, img);
    if (!bones) return 0;
    (void)r;
    {   /* debug: FF12_N2DBG=<from frame>: the parameter quadwords of the first calls */
        static long long from = -2;
        static int lim = 8;
        if (from == -2) { const char *e = getenv("FF12_N2DBG"); from = e ? atoll(e) : -1; }
        if (from >= 0 && (long long)hle_frame >= from && lim > 0) {
            lim--;
            static const int qs[] = {0, 1, 2, 28, 30, 31, 33, 34, 0x22, 0x23, 0x24, 56, 57, 58, 59, 60, 61, 65, 66, 71, 75, 76, 77};
            LOG("N2DBG f%llu img %016llx bones %d\n", (unsigned long long)hle_frame, (unsigned long long)img, bones);
            for (unsigned i = 0; i < sizeof qs / sizeof qs[0]; i++) {
                const u32 *q = qa(data, (u32)qs[i]);
                LOG("N2DBG  %03x: %08x %08x %08x %08x  (%g %g %g %g)\n", qs[i], q[0], q[1], q[2], q[3], (double)uf(q[0]),
                    (double)uf(q[1]), (double)uf(q[2]), (double)uf(q[3]));
            }
        }
    }
    run_data = data;
    run_kick = kick;
    m2_exec(data, bones, kick_packet, NULL);
    run_calls++;
    run_by_bones[bones]++;
    if (run_calls % 100000 == 0)
        LOG("NATIVE2: render mode 2 native %llu calls (rigid %llu, 2 matrices %llu, 3 %llu)\n", (unsigned long long)run_calls,
            (unsigned long long)run_by_bones[1], (unsigned long long)run_by_bones[2], (unsigned long long)run_by_bones[3]);
    return 1;
}
