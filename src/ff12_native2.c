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
 *   0x280-0x484  (2 images) the strip loop with back-face culling instead: the same per vertex, not pipelined, all
 *                1/w by DIV, and each triangle's 2D cross product against mem[0].y (0x80; 0 in the mirrored pass).
 * The mode is recognised by FNV-1a 64 hashes of the modules' code (no microcode in this file). Data layout and maths:
 * work/NATIVE_MODE2.md.
 *
 * The native run reproduces the microcode's arithmetic exactly (the VU model of the translator: operands from memory
 * clamped, IEEE single in the FPU's round-toward-zero + flush-to-zero mode, products rounded before they are added)
 * and makes the same memory writes in the same order (the pipelined loops' loads between the stores included), so the
 * packets and VU1 memory are the same bits:
 *   --native2 1 (FF12_NATIVE2=1)  the packets in VU1 memory, kicked as the microcode kicks them;
 *   --native2 2 (FF12_NATIVE2=2)  the same memory, the strips straight to the GS's primitive intake (no GIF parse;
 *                                 with --gsthread 2 the packets, as 1);
 *   --native2 3 (FF12_NATIVE2=3)  the GPU form: the skinning and the lighting here (exact), the transform on the GPU
 *                                 (the native vertex shader of render mode 1, its uniforms), the drawn triangles as a
 *                                 list; no packet (frames: float-level differences in the models' pixels);
 *   --native2 4 (FF12_NATIVE2=4)  the GPU form with render mode 2's own vertex shader: the lighting on the GPU too
 *                                 (BeNative2 / VtxN2; without that shader, 3);
 *   FF12_NATIVE2=check            the microcode runs; the native run on a copy of the VU1 state is compared with it
 *                                 on every call: the kicked packets bit for bit, VU1 data memory, the registers.
 * The registers are not left as the microcode leaves them (FF12_N2POISON=1 sets them to junk after each native call:
 * no later program was seen to read them). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "r5900_rt.h"
#include "ff12_gs.h"
#include "ff12_gpu.h"
#include "ff12_v1p.h"
#include "ff12_cchar.h"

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
#define LIT2_B 0x485                               /* the strip loop with back-face culling */
static const uint64_t H_SETUP = 0xe9239b37486fe7cbull, H_LIT = 0x0f7806cce0f2ba1cull, H_LIT2 = 0xfa17721f2f92bcbcull;
static const struct { u32 end; uint64_t hash; } skin_mod[3] = {
    {0x13a, 0xeba3a609dd830754ull},                /* rigid: one matrix a vertex */
    {0x14b, 0x2e8a01fb83ea7d01ull},                /* two weighted matrices */
    {0x161, 0xbb7872ec4f749fc3ull}};               /* three */

/* --n2rn N (host FF12_N2RN; default 0; --native2 4 with its shader): render mode 2's images whose skinning module
   renormalises the skinned normal (rsqrt / ERLENG after the weighted sum; rigid ends 0x16d, two matrices 0x18c, three
   0x1b6 - the light masks' silhouette images fe30910e / 5f735e6e / 353017b2 / 360412c8 / 9c6b5cca and ~30 visible-model
   images, e.g. df8db540 / 9a4431c8 at golden 3) taken as render mode 2: positions are skinned exactly as the plain
   modules (same inputs, same weighted sum), so the plain skinning runs (m2_skin / nn_skin) and the vertex shader
   normalises the normal before the lighting (BeNative2 par.y = 1; the character shader too, so --cchar takes them as
   kind-4 records). Lighting differs from the VU by float rounding (the shader's rsqrt against RSQRT / ERLENG). The CPU
   forms (--native2 1-3) and the check keep the translated program for them. */
int ff12_n2rn_opt = -1;
static int n2rn_state = -1;
#ifndef FF12_NCREC_ONLY
static int n2rn_on(void)
{
    if (n2rn_state >= 0) return n2rn_state;
    const char *e = getenv("FF12_N2RN");
    int v = ff12_n2rn_opt >= 0 ? ff12_n2rn_opt : e ? atoi(e) : FF12_DEF_N2RN;
    n2rn_state = v > 0;
    if (n2rn_state) LOG("NATIVE2: --n2rn 1: the renormalising skinning images as render mode 2 (normals normalised by the vertex shader)\n");
    return n2rn_state;
}
#endif
static const struct { u32 end; uint64_t hash; } skinr_mod[3] = {   /* the renormalising skinning modules */
    {0x16d, 0x585953646e0fefe5ull}, {0x18c, 0xa5c59f0b789aa84dull}, {0x1b6, 0x5db0bbdd49946e48ull}};
static uint64_t rn_calls, rn_fb;                   /* --n2rn: calls taken; not taken (no GPU form) */
static int cur_rn;                                 /* the call in progress renormalises (lit_uniforms: par.y) */

/* --n2b4 N (host FF12_N2B4; default 0; vu1fx 2026-10-31): render mode 2's images whose skinning module weighs FOUR
   matrices a vertex (the setup and the strip loop are the 14 images' own; offsets in the input's 3rd quadword x y z w,
   weights in the 4th). They were the heaviest translated VU1 programs of golden 5's effect windows (~0.9-1.1 ms a
   call against ~0.15 ms for a native mode-2 call): the Remora (eda404b0 / c45d914c, plain) and the crash / burning and
   hallway-cutscene models (99db2a78 / 3ab9629e / 53525d67 / a6cacc8f, renormalising). Bits:
     1  the plain module [0x100, 0x177) (23 L1 + 2 L2 images seen): every form, exact (m2_skin4 keeps the microcode's
        order of loads, stores and sums - its 4th matrix adds column 3 second: ((C0 x + C3) + C1 y) + C2 z);
     2  the renormalising module [0x100, 0x1d7) (normals normalised by ERLENG / RSQRT after the sum; 4 L1 images):
        as --n2rn (needs it), the GPU form with its own shader only; positions in the plain order;
     4  the culling strip loop (L2) with a renormalising module (rigid / 2 / 3 matrices, and 4 with bit 2; 14 images
        seen, e.g. 1987de72 / 15d36a4e / 647d6677 / e71d6a6f): as --n2rn, the GPU form only (the back-face test is
        made on the CPU from the skinned positions, as for the plain L2 images);
     8  the image tables of mode2_image / silh_image 4096 entries instead of 512 (golden 5 meets more than 448 images:
        each call of an image not in the full table hashed the modules again; NATIVE2 "image table misses").
   Four-matrix calls are not handed to --cchar (its records have up to 3 matrices): they run m2_exec. */
#define SKIN4_B 0x177
#define SKIN4R_B 0x1d7
static const uint64_t H_SKIN4 = 0x748558697945dfeeull, H_SKIN4R = 0x44119e16cc8df372ull;
int ff12_n2b4_opt = -1;
#ifndef FF12_NCREC_ONLY
static int n2b4_state = -1;
#endif
#ifndef FF12_NCREC_ONLY
static uint64_t b4_calls[3];                       /* --n2b4: calls taken (4 plain, 4 renormalising, L2 renormalising) */
static int n2b4_on(void)
{
    if (n2b4_state >= 0) return n2b4_state;
    const char *e = getenv("FF12_N2B4");
    int v = ff12_n2b4_opt >= 0 ? ff12_n2b4_opt : e ? atoi(e) : FF12_DEF_N2B4;
    n2b4_state = v > 0 ? v & 15 : 0;
    if (n2b4_state) LOG("NATIVE2: --n2b4 %d: four-matrix skinning images%s%s%s as render mode 2%s\n", n2b4_state,
                        n2b4_state & 1 ? "" : " (none)", n2b4_state & 2 ? " (renormalising too)" : "",
                        n2b4_state & 4 ? ", culling renormalising images" : "", n2b4_state & 8 ? "; image tables 4096" : "");
    return n2b4_state;
}

#endif
/* render mode 2 in this image: the skinning module's matrices a vertex (1..3) | 16 for the culling strip loop | 32 for
   a renormalising module (--n2rn); 0 = not the mode (cached per image: every image seen, one probe a call) */
#ifndef FF12_NCREC_ONLY
static uint64_t img_miss;                          /* calls that hashed the modules (image not in the table) */
static int img_tabsz(void)                         /* the image tables' size: 512, 4096 with --n2b4 bit 8 */
{
    return n2b4_on() & 8 ? 4096 : 512;
}
#endif
/* --ncut 2 (work/ncut/NCUT.md): render mode 2's images whose skinning module weighs FOUR matrices a vertex (the
   setup and strip loop are the 14 images' own; offsets in the input's 3rd quadword, weights in the 4th; module hashes:
   --n2b4's): drawn by --cchar's GPU form (4 slots a vertex, the 4th weight 1 - the others); when
   --cchar does not take a call (bound, culling image, ...) --n2b4's native path runs it if on, else the microcode
   (128: --cchar first) */
int ff12_ncut_opt(void);
static uint64_t b4_taken, b4_left;
void ff12_native2_b4(uint64_t *t, uint64_t *l) { *t = b4_taken; *l = b4_left; }
#ifndef FF12_NCREC_ONLY
static int mode2_image(const uint8_t *micro, uint64_t img)
{
    static struct { uint64_t img; int v; } tab[4096];
    static int ntab;
    const int tsz = img_tabsz(), tmask = tsz - 1;
    u32 h = (u32)(img ^ (img >> 31)) & (u32)tmask;
    for (int j = 0; j < tsz && tab[h].img; j++, h = (h + 1) & (u32)tmask) if (tab[h].img == img) return tab[h].v;
    img_miss++;
    int v = 0, lit = 0;
    if (fnv(micro + 8 * SETUP_A, 8 * (SETUP_B - SETUP_A)) == H_SETUP) {
        if (fnv(micro + 8 * LIT_A, 8 * (LIT_B - LIT_A)) == H_LIT) lit = 1;
        else if (fnv(micro + 8 * LIT_A, 8 * (LIT2_B - LIT_A)) == H_LIT2) lit = 2;
    }
    if (lit)
        for (int k = 0; k < 3; k++)
            if (fnv(micro + 8 * SKIN_A, 8 * (skin_mod[k].end - SKIN_A)) == skin_mod[k].hash) { v = (k + 1) | (lit == 2 ? 16 : 0); break; }
    if (lit == 1 && !v && n2rn_on())
        for (int k = 0; k < 3; k++)
            if (fnv(micro + 8 * SKIN_A, 8 * (skinr_mod[k].end - SKIN_A)) == skinr_mod[k].hash) { v = (k + 1) | 32; break; }
    int b4 = n2b4_on();
    if (lit && !v && b4) {                         /* --n2b4 */
        if ((b4 & 1) && fnv(micro + 8 * SKIN_A, 8 * (SKIN4_B - SKIN_A)) == H_SKIN4) v = 4 | (lit == 2 ? 16 : 0);
        else if ((b4 & 2) && lit == 1 && n2rn_on() && fnv(micro + 8 * SKIN_A, 8 * (SKIN4R_B - SKIN_A)) == H_SKIN4R) v = 4 | 32;
        else if ((b4 & 4) && lit == 2 && n2rn_on()) {
            for (int k = 0; k < 3; k++)
                if (fnv(micro + 8 * SKIN_A, 8 * (skinr_mod[k].end - SKIN_A)) == skinr_mod[k].hash) { v = (k + 1) | 16 | 32; break; }
            if (!v && (b4 & 2) && fnv(micro + 8 * SKIN_A, 8 * (SKIN4R_B - SKIN_A)) == H_SKIN4R) v = 4 | 16 | 32;
        }
        if (v) v |= 64;                            /* (64: an --n2b4 image - not for --cchar) */
        static int nlog;
        if (v && nlog < 64 && ++nlog) LOG("NATIVE2: --n2b4: image %016llx taken as render mode 2 (%d matrices%s%s)\n", (unsigned long long)img,
                   v & 15, v & 16 ? ", culling strip loop" : "", v & 32 ? ", renormalising" : "");
    }
    if (lit && (ff12_ncut_opt() & 2)) {           /* --ncut 2: four matrices to --cchar first */
        if ((v & 64) && (v & 15) == 4 && !(v & 16)) v |= 128;
        else if (!v) {
            if (fnv(micro + 8 * SKIN_A, 8 * (SKIN4_B - SKIN_A)) == H_SKIN4) v = 4 | (lit == 2 ? 16 : 0) | 128;
            else if (lit == 1 && fnv(micro + 8 * SKIN_A, 8 * (SKIN4R_B - SKIN_A)) == H_SKIN4R) v = 4 | 32 | 128;
        }
    }
    if (img && !tab[h].img && ntab < tsz * 7 / 8) { tab[h].img = img; tab[h].v = v; ntab++; }
    return v;
}

#endif
/* --nchar 3 (ff12_cchar.h): render mode 2's modules in a micro memory - every skinning module this file knows, in
   mode2_image's order, whatever the switches: bones | 16 the culling strip loop | 32 renormalising; 0 not the mode */
int ff12_native2_setup_ok(const uint8_t *micro) { return fnv(micro + 8 * SETUP_A, 8 * (SETUP_B - SETUP_A)) == H_SETUP; }
int ff12_ncunk_on(void);                           /* ff12_cchar.c (--ncunk) */
int ff12_native2_kind(const uint8_t *micro, int setup)
{
    if (setup && fnv(micro + 8 * SETUP_A, 8 * (SETUP_B - SETUP_A)) != H_SETUP) return 0;
    int lit = 0;
    if (fnv(micro + 8 * LIT_A, 8 * (LIT_B - LIT_A)) == H_LIT) lit = 1;
    else if (fnv(micro + 8 * LIT_A, 8 * (LIT2_B - LIT_A)) == H_LIT2) lit = 2;
    else if (fnv(micro + 8 * LIT_A, 8 * (0x583 - LIT_A)) == 0x7a408c0f686feeecull) lit = 3;   /* the env-mapped strip loop */
    else if (fnv(micro + 8 * LIT_A, 8 * (0x5c2 - LIT_A)) == 0x8b92263400fd8573ull) lit = 4;   /* (with the back-face test) */
    else if (ff12_ncunk_on() && fnv(micro + 8 * LIT_A, 8 * (0x3fa - LIT_A)) == 0xc6631424e35abc40ull) lit = 5;   /* --ncunk:
                                                      the root-flag strip loop (the plain loop and an extra pass) */
    if (!lit) return 0;
    int c = (lit == 2 || lit == 4 ? 16 : 0) | (lit == 3 || lit == 4 ? 64 : 0) | (lit == 5 ? 128 : 0);
    for (int k = 0; k < 3; k++)
        if (fnv(micro + 8 * SKIN_A, 8 * (skin_mod[k].end - SKIN_A)) == skin_mod[k].hash) return (k + 1) | c;
    for (int k = 0; k < 3; k++)
        if (fnv(micro + 8 * SKIN_A, 8 * (skinr_mod[k].end - SKIN_A)) == skinr_mod[k].hash) return (k + 1) | c | 32;
    if (fnv(micro + 8 * SKIN_A, 8 * (SKIN4_B - SKIN_A)) == H_SKIN4) return 4 | c;
    if (fnv(micro + 8 * SKIN_A, 8 * (SKIN4R_B - SKIN_A)) == H_SKIN4R) return 4 | c | 32;
    return 0;
}

/* --silh N (host FF12_SILH; default 0; needs --cchar 1, --native2 4, --b2 2): the shadow system's caster silhouettes
   (EFFECTS_CENSUS E1b; fn_00380710 -> fn_0037f5f8 -> the character builder fn_0019e198) drawn from the --cchar arena.
   The 128 x 128 and 256 x 256 light masks re-run each caster's mesh chunks through render mode 2 images that differ
   from the 14 above only in the skinning module: the normals renormalised after the skinning (rsqrt), rigid / two /
   three matrices (fe30910e, 5f735e6e, 353017b2, 360412c8, 9c6b5cca at golden 3 f7600; translated, ~10 % of the GS
   thread there). Positions are skinned as the plain modules do (the matrices' weighted sum, x times mem[31].x), so a
   call whose target is a silhouette scratch (ff12_b2_silh_target: FRAME 1fc / 1f0 / 1c0, DATE with DATM 0, FBA 1,
   untextured - its colour is overwritten by the mask's DATE sprite, only the coverage stays) is drawn as --cchar's
   kind-4 record: the chunk (decoded once, usually the caster's own main-draw chunk) and the pass's palette, skinned on
   the GPU; the VU1 run and the strips through the GS model are skipped. The colours differ (no renormalisation, the
   plain lighting): invisible. Other calls of these images (visible models), a chunk --cchar does not take, the bound
   (a vertex possibly outside the screen box: the microcode would drop its triangles) - the translated program, as
   before (counted: SILH line every 600 vblanks). */
int ff12_silh_opt = -1;
static int silh_state = -1;
static uint64_t silh_cnt[5];                       /* calls of the variant images, drawn, not a mask target, declined
                                                      by --cchar, no GPU form */
#ifndef FF12_NCREC_ONLY
static int silh_on(void)
{
    if (silh_state >= 0) return silh_state;
    const char *e = getenv("FF12_SILH");
    int v = ff12_silh_opt >= 0 ? ff12_silh_opt : e ? atoi(e) : FF12_DEF_SILH;
    silh_state = v > 0 ? 1 : 0;
    if (silh_state)
        LOG("SILH: --silh 1: the light masks' caster silhouettes drawn from the --cchar arena (%s)\n",
            ff12_cchar_mode() == 1 ? "on" : "needs --cchar 1: off");
    if (ff12_cchar_mode() != 1) silh_state = 0;
    return silh_state;
}
#endif
#ifndef FF12_NCREC_ONLY
static const struct { u32 end; uint64_t hash; } skinn_mod[3] = {   /* the renormalising skinning modules */
    {0x16d, 0x585953646e0fefe5ull},                /* rigid */
    {0x18c, 0xa5c59f0b789aa84dull},                /* two weighted matrices */
    {0x1b6, 0x5db0bbdd49946e48ull}};               /* three */
static int silh_image(const uint8_t *micro, uint64_t img)   /* 1..3: the variant's matrices a vertex; 0 not one */
{
    static struct { uint64_t img; int v; } tab[4096];  /* (every image seen: one probe a call) */
    static int ntab;
    const int tsz = img_tabsz(), tmask = tsz - 1;
    u32 h = (u32)(img ^ (img >> 31)) & (u32)tmask;
    for (int j = 0; j < tsz && tab[h].img; j++, h = (h + 1) & (u32)tmask) if (tab[h].img == img) return tab[h].v;
    int v = 0;
    if (fnv(micro + 8 * SETUP_A, 8 * (SETUP_B - SETUP_A)) == H_SETUP && fnv(micro + 8 * LIT_A, 8 * (LIT_B - LIT_A)) == H_LIT)
        for (int k = 0; k < 3; k++)
            if (fnv(micro + 8 * SKIN_A, 8 * (skinn_mod[k].end - SKIN_A)) == skinn_mod[k].hash) { v = k + 1; break; }
    if (img && !tab[h].img && ntab < tsz * 7 / 8) { tab[h].img = img; tab[h].v = v; ntab++; }
    return v;
}
#endif
void ff12_n2rn_stats(void)
{
    if (n2rn_state > 0)
        LOG("NATIVE2 f%llu: --n2rn: renormalising-image calls taken %llu, translated (no GPU form) %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)rn_calls, (unsigned long long)rn_fb);
}
void ff12_silh_stats(void)
{
    if (silh_state <= 0) return;
    LOG("SILH f%llu: variant-image calls %llu: drawn from the arena %llu; translated: not a mask target %llu, --cchar "
        "declined %llu, no GPU form %llu\n", (unsigned long long)hle_frame, (unsigned long long)silh_cnt[0],
        (unsigned long long)silh_cnt[1], (unsigned long long)silh_cnt[2], (unsigned long long)silh_cnt[3],
        (unsigned long long)silh_cnt[4]);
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
static void m2_setup_hd(uint8_t *d);
#ifndef FF12_NCREC_ONLY
static void m2_setup(uint8_t *d)
{
    m2_setup_hd(d);
    u32 *m0 = qa(d, 0), *m1 = qa(d, 1);
    const float i255 = uf(0x3b808083u);            /* 1/255 */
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
#endif
/* setup before its table loops: mem 0-2 (the depth offsets, the lighting flags) */
static void m2_setup_hd(uint8_t *d)
{
    u32 *m0 = qa(d, 0), *m1 = qa(d, 1), *m2 = qa(d, 2);
    const float i100 = uf(0x3c23d70au);            /* 0.01 */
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
}
/* --cchar (ff12_cchar.h): setup without the tables, as its loops leave mem 0 / 1 (x: the pass flag, 1.0) */
void ff12_native2_setup_head(uint8_t *d)
{
    m2_setup_hd(d);
    qa(d, 1)[0] = ONE;
    qa(d, 0)[0] = ilw(d, 65, 0);
}

#ifndef FF12_NCREC_ONLY
/* ------------------------------------------------------------------ skinning (0x100) */
/* input vertex j at mem[75].x + 4j: position (floats), normal (integers, 1.15), matrix offsets (x [, y, z]), weights;
   output at mem[77].x + 2j: position, normal (xyz); matrices (4 columns) at mem[77].z + offset */
/* the matrix palette's columns, clamped, cached for a pass when its quadwords are not among the pass's outputs */
static float pal_c[64][16];
static uint8_t pal_ok[64];
static int pal_on;
static u32 pal_mb, pal_n;
static void pal_init(u32 mb, u32 cnt, u32 out, u32 n, int per)
{
    int16_t sn = (int16_t)n;
    int iters = sn > 0 ? (sn + per - 1) / per : 1;
    int jmin = sn - per * iters;
    int olo = (int)(out & 0x3FF) + 2 * jmin, ohi = (int)(out & 0x3FF) + 2 * sn;   /* outputs [olo, ohi) */
    int plo = (int)(mb & 0x3FF), phi = plo + 4 * (int)cnt;                       /* palette [plo, phi) */
    pal_on = cnt > 0 && cnt <= 64 && olo >= 0 && ohi <= 1024 && phi <= 1024 && (phi <= olo || plo >= ohi);
    pal_mb = mb & 0x3FF;
    pal_n = cnt;
    if (pal_on) memset(pal_ok, 0, cnt);
}
/* the 4 columns at the palette offset (16 floats, clamped) */
static inline const float *pal_get(const uint8_t *d0, u32 off, float tmp[16])
{
    uint8_t *d = (uint8_t *)d0;
    if (pal_on && !(off & 3) && (off >> 2) < pal_n) {
        float *c = pal_c[off >> 2];
        if (!pal_ok[off >> 2]) {
            for (int i = 0; i < 16; i++) c[i] = cf(qa(d, pal_mb + off + (u32)(i >> 2))[i & 3]);
            pal_ok[off >> 2] = 1;
        }
        return c;
    }
    for (int i = 0; i < 16; i++) tmp[i] = cf(qa(d, pal_mb + off + (u32)(i >> 2))[i & 3]);
    return tmp;
}

/* the loops' order of loads and stores, kept: the extra vertices before the input (a count that is not a multiple of
   the loop's 3 or 2) read words there as matrix offsets, and a matrix there can overlap outputs - the microcode's
   software-pipelined loops load the next turn's inputs (and the two-matrix loops the next turn's first matrix)
   between the current turn's stores. VF18 / VF19 as the loops leave them go to the culling strip loop (cull_a / b). */
static float cull_a[2], cull_b[2];                 /* VF18 / VF19 x y (the culling strip loop) */
typedef struct { u32 w[4]; } Q4;
static inline Q4 ldq(uint8_t *d, u32 qw) { Q4 q; memcpy(q.w, qa(d, qw), 16); return q; }
static inline void lcol(uint8_t *d, u32 a, int c, float *dst)   /* column c of the matrix at a, clamped */
{
    const u32 *q = qa(d, a + (u32)c);
    for (int l = 0; l < 4; l++) dst[l] = cf(q[l]);
}
static inline void lmat(uint8_t *d, u32 off, float *m)            /* the 4 columns at the palette offset */
{
    if (pal_on && !(off & 3) && (off >> 2) < pal_n) { memcpy(m, pal_get(d, off, m), 64); return; }
    for (int c = 0; c < 4; c++) lcol(d, pal_mb + off, c, m + 4 * c);
}
static inline void sq3(uint8_t *d, u32 qw, const float v[3]) { u32 *o = qa(d, qw); o[0] = fb(v[0]); o[1] = fb(v[1]); o[2] = fb(v[2]); }
/* p' = M (p, 1) and n' = M n (xyz), times the weight w unless rigid */
static inline void xform(const float *m, const float p[3], const float n[3], float w, int weighted, float po[3], float no[3])
{
    for (int l = 0; l < 3; l++) {
        float a = ((m[l] * p[0] + m[4 + l] * p[1]) + m[8 + l] * p[2]) + m[12 + l];
        float b = (m[l] * n[0] + m[4 + l] * n[1]) + m[8 + l] * n[2];
        if (weighted) { a = a * w; b = b * w; }
        po[l] = a;
        no[l] = b;
    }
}

/* four weighted matrices (--n2b4): the module at 0x100-0x176, 2 vertices a turn (A at -8, B at -4: P, N, offsets x y z
   w, weights x y z w), from the end down. Per turn, in the microcode's order: B's 1st, A's 2nd, B's 2nd, A's 3rd and
   4th matrices, the next A's offsets, B's 3rd matrix, the next A's normal, B's 4th matrix (columns 3 and 0), store
   A's position, B's 4th column 1, the next A's weights, column 2, store A's normal, the next A's 1st matrix, the next
   B's position, offsets, normal, the next A's position, the next B's weights, store B's position, then B's normal.
   Each vertex: ((t0 + t1) + t2) + t3, t_b = (M_b (p, 1)) * w_b and the normal alike; the 4th matrix's position adds
   column 3 second (plain module: ((C0 x + C3) + C1 y) + C2 z; std = 1: the renormalising module's order, column 3
   last). VF18 (B's normal) / VF19 (B's 4th matrix, column 0) as left for the culling strip loop. */
static inline void xf4(const float *m, const float p[3], const float n[3], float w, int c3second, float po[3], float no[3])
{
    for (int l = 0; l < 3; l++) {
        float a = c3second ? ((m[l] * p[0] + m[12 + l]) + m[4 + l] * p[1]) + m[8 + l] * p[2]
                           : ((m[l] * p[0] + m[4 + l] * p[1]) + m[8 + l] * p[2]) + m[12 + l];
        float b = (m[l] * n[0] + m[4 + l] * n[1]) + m[8 + l] * n[2];
        po[l] = a * w;
        no[l] = b * w;
    }
}
static void m2_skin4(uint8_t *d, int std)
{
    u32 n = ilw(d, 76, 0), in = ilw(d, 75, 0), mb = ilw(d, 77, 2), out = ilw(d, 77, 0);
    float s = cf(qa(d, 1)[0]);
    pal_init(mb, ilw(d, 77, 3), out, n, 2);
    pal_mb = mb;
    u32 i = n, v2 = (in + 4 * n) & 0xFFFF, v4 = (out + 2 * n) & 0xFFFF;
    Q4 NA = ldq(d, v2 - 7), NB = ldq(d, v2 - 3), PA = ldq(d, v2 - 8), PB = ldq(d, v2 - 4);
    Q4 XA = ldq(d, v2 - 6), WA = ldq(d, v2 - 5), XB = ldq(d, v2 - 2), WB = ldq(d, v2 - 1);
    float MA0[16];
    lmat(d, XA.w[0] & 0xFFFF, MA0);
    do {
        float pa[3] = {cf(PA.w[0]) * s, cf(PA.w[1]), cf(PA.w[2])}, pb[3] = {cf(PB.w[0]) * s, cf(PB.w[1]), cf(PB.w[2])};
        float na[3] = {itof(NA.w[0], 15) * s, itof(NA.w[1], 15), itof(NA.w[2], 15)};
        float nb[3] = {itof(NB.w[0], 15) * s, itof(NB.w[1], 15), itof(NB.w[2], 15)};
        v2 = (v2 - 8) & 0xFFFF;
        float MB0[16], MA1[16], MB1[16], MA2[16], MA3[16], MB2[16], MB3[16], nMA0[16];
        lmat(d, XB.w[0] & 0xFFFF, MB0);
        lmat(d, XA.w[1] & 0xFFFF, MA1);
        lmat(d, XB.w[1] & 0xFFFF, MB1);
        lmat(d, XA.w[2] & 0xFFFF, MA2);
        lmat(d, XA.w[3] & 0xFFFF, MA3);
        Q4 nXA = ldq(d, v2 - 6);
        lmat(d, XB.w[2] & 0xFFFF, MB2);
        Q4 nNA = ldq(d, v2 - 7);
        float t[3], u[3], PAo[3], NAo[3], PBo[3], NBo[3];
        const float *ma[4] = {MA0, MA1, MA2, MA3}, *mbm[4] = {MB0, MB1, MB2, MB3};
        for (int b = 0; b < 4; b++) {
            xf4(ma[b], pa, na, cf(WA.w[b]), b == 3 && !std, t, u);
            for (int l = 0; l < 3; l++) {
                PAo[l] = b ? PAo[l] + t[l] : t[l];
                NAo[l] = b ? NAo[l] + u[l] : u[l];
            }
        }
        u32 ob3 = XB.w[3] & 0xFFFF, a3 = pal_mb + ob3;   /* B's 4th matrix: columns 1 2 after A's position store */
        int cb3 = pal_on && !(ob3 & 3) && (ob3 >> 2) < pal_n;
        if (cb3) lmat(d, ob3, MB3);
        else { lcol(d, a3, 3, MB3 + 12); lcol(d, a3, 0, MB3); }
        sq3(d, v4 - 4, PAo);
        if (!cb3) lcol(d, a3, 1, MB3 + 4);
        Q4 nWA = ldq(d, v2 - 5);
        if (!cb3) lcol(d, a3, 2, MB3 + 8);
        sq3(d, v4 - 3, NAo);
        lmat(d, nXA.w[0] & 0xFFFF, nMA0);          /* (after both stores: the cache or the load as the loop makes it) */
        Q4 nPB = ldq(d, v2 - 4), nXB = ldq(d, v2 - 2), nNB = ldq(d, v2 - 3), nPA = ldq(d, v2 - 8), nWB = ldq(d, v2 - 1);
        for (int b = 0; b < 4; b++) {
            xf4(mbm[b], pb, nb, cf(WB.w[b]), b == 3 && !std, t, u);
            for (int l = 0; l < 3; l++) {
                PBo[l] = b ? PBo[l] + t[l] : t[l];
                NBo[l] = b ? NBo[l] + u[l] : u[l];
            }
        }
        cull_a[0] = NBo[0]; cull_a[1] = NBo[1];    /* VF18: B's normal; VF19: B's 4th matrix, column 0 */
        cull_b[0] = MB3[0]; cull_b[1] = MB3[1];
        sq3(d, v4 - 2, PBo);
        sq3(d, v4 - 1, NBo);
        memcpy(MA0, nMA0, sizeof MA0);
        XA = nXA; NA = nNA; WA = nWA; PB = nPB; XB = nXB; NB = nNB; PA = nPA; WB = nWB;
        v4 = (v4 - 4) & 0xFFFF;
        i = (i - 2) & 0xFFFF;
    } while ((int16_t)i > 0);
}

static void m2_skin(uint8_t *d, int bones)
{
    if (bones == 4) { m2_skin4(d, cur_rn); return; }
    u32 n = ilw(d, 76, 0), in = ilw(d, 75, 0), mb = ilw(d, 77, 2), out = ilw(d, 77, 0);
    float s = cf(qa(d, 1)[0]);                      /* x scale: 1, -1 (the second pass) */
    int per = bones == 1 ? 3 : 2;
    pal_init(mb, ilw(d, 77, 3), out, n, per);
    pal_mb = mb;                                   /* (the palette base for every offset, cached or not) */
    u32 i = n, v2 = (in + 4 * n) & 0xFFFF, v4 = (out + 2 * n) & 0xFFFF;
    if (bones == 1) {                              /* rigid: 3 a turn (vertex 1 2 3 at -12 -8 -4: P, N, offset) */
        Q4 N1 = ldq(d, v2 - 11), N2 = ldq(d, v2 - 7), N3 = ldq(d, v2 - 3);
        u32 x1 = ilw(d, v2 - 10, 0), x2 = ilw(d, v2 - 6, 0), x3 = ilw(d, v2 - 2, 0);
        Q4 P1 = ldq(d, v2 - 12), P2 = ldq(d, v2 - 8), P3 = ldq(d, v2 - 4);
        do {
            float p[3][3], nn[3][3];
            const Q4 *PP[3] = {&P1, &P2, &P3}, *NN[3] = {&N1, &N2, &N3};
            for (int k = 0; k < 3; k++) {
                p[k][0] = cf(PP[k]->w[0]) * s; p[k][1] = cf(PP[k]->w[1]) * 1.0f; p[k][2] = cf(PP[k]->w[2]) * 1.0f;
                nn[k][0] = itof(NN[k]->w[0], 15) * s; nn[k][1] = itof(NN[k]->w[1], 15) * 1.0f; nn[k][2] = itof(NN[k]->w[2], 15) * 1.0f;
            }
            float M1[16], M2[16], M3[16], po[3], no[3];
            lmat(d, x1, M1);
            lmat(d, x2, M2);
            int c3 = !(pal_on && !(x3 & 3) && (x3 >> 2) < pal_n);   /* M3's column 3: after the first store */
            if (!c3) lmat(d, x3, M3);
            else for (int c = 0; c < 3; c++) lcol(d, pal_mb + x3, c, M3 + 4 * c);
            xform(M1, p[0], nn[0], 1.0f, 0, po, no);
            sq3(d, v4 - 6, po);
            {
                const u32 *q = qa(d, pal_mb + x3 + 3);
                cull_a[0] = cf(q[0]); cull_a[1] = cf(q[1]);   /* VF18 = that column */
                if (c3) for (int l = 0; l < 4; l++) M3[12 + l] = cf(q[l]);
            }
            v2 = (v2 - 12) & 0xFFFF;
            N3 = ldq(d, v2 - 3);
            sq3(d, v4 - 5, no);
            N1 = ldq(d, v2 - 11);
            P1 = ldq(d, v2 - 12);
            xform(M2, p[1], nn[1], 1.0f, 0, po, no);
            sq3(d, v4 - 4, po);
            P2 = ldq(d, v2 - 8);
            x1 = ilw(d, v2 - 10, 0);
            x2 = ilw(d, v2 - 6, 0);
            sq3(d, v4 - 3, no);
            N2 = ldq(d, v2 - 7);
            xform(M3, p[2], nn[2], 1.0f, 0, po, no);
            sq3(d, v4 - 2, po);
            P3 = ldq(d, v2 - 4);
            sq3(d, v4 - 1, no);
            x3 = ilw(d, v2 - 2, 0);
            v4 = (v4 - 6) & 0xFFFF;
            i = (i - 3) & 0xFFFF;
        } while ((int16_t)i > 0);
        return;
    }
    /* two or three weighted matrices: 2 a turn (vertex 1 2 at -8 -4: P, N, offsets, weights) */
    Q4 N1 = ldq(d, v2 - 7), N2 = ldq(d, v2 - 3), P1 = ldq(d, v2 - 8), P2 = ldq(d, v2 - 4);
    Q4 X1 = ldq(d, v2 - 6), W1 = ldq(d, v2 - 5), X2 = ldq(d, v2 - 2), W2 = ldq(d, v2 - 1);
    float M10[16];
    lmat(d, X1.w[0] & 0xFFFF, M10);
    do {
        float p1[3] = {cf(P1.w[0]) * s, cf(P1.w[1]), cf(P1.w[2])}, p2[3] = {cf(P2.w[0]) * s, cf(P2.w[1]), cf(P2.w[2])};
        float n1[3] = {itof(N1.w[0], 15) * s, itof(N1.w[1], 15), itof(N1.w[2], 15)};
        float n2[3] = {itof(N2.w[0], 15) * s, itof(N2.w[1], 15), itof(N2.w[2], 15)};
        v2 = (v2 - 8) & 0xFFFF;
        float M20[16], M11[16], M21[16], M12[16], M22[16], nM10[16];
        Q4 nX1, nX2;
        lmat(d, X2.w[0] & 0xFFFF, M20);
        lmat(d, X1.w[1] & 0xFFFF, M11);
        if (bones == 2) {
            nX1 = ldq(d, v2 - 6);
            lmat(d, X2.w[1] & 0xFFFF, M21);
            nX2 = ldq(d, v2 - 2);
        } else {
            lmat(d, X2.w[1] & 0xFFFF, M21);
            lmat(d, X1.w[2] & 0xFFFF, M12);
            nX1 = ldq(d, v2 - 6);
            lmat(d, X2.w[2] & 0xFFFF, M22);
            nX2 = ldq(d, v2 - 2);
        }
        /* VF19: the last matrix of vertex 2, its column 0 */
        {
            const float *m = bones == 2 ? M21 : M22;
            cull_b[0] = m[0]; cull_b[1] = m[1];
        }
        float t[3][3], u[3][3], P1o[3], N1o[3], P2o[3], N2o[3];
        const float *m1[3] = {M10, M11, M12}, *m2[3] = {M20, M21, M22};
        for (int b = 0; b < bones; b++) {
            xform(m1[b], p1, n1, cf(W1.w[b]), 1, t[b], u[b]);
        }
        for (int l = 0; l < 3; l++) {
            P1o[l] = t[0][l] + t[1][l];
            N1o[l] = u[0][l] + u[1][l];
            if (bones == 3) { P1o[l] = P1o[l] + t[2][l]; N1o[l] = N1o[l] + u[2][l]; }
        }
        for (int b = 0; b < bones; b++) xform(m2[b], p2, n2, cf(W2.w[b]), 1, t[b], u[b]);
        for (int l = 0; l < 3; l++) {
            P2o[l] = t[0][l] + t[1][l];
            N2o[l] = u[0][l] + u[1][l];
            if (bones == 3) { P2o[l] = P2o[l] + t[2][l]; N2o[l] = N2o[l] + u[2][l]; }
        }
        u32 a10 = pal_mb + (nX1.w[0] & 0xFFFF);
        int cache10 = pal_on && !((nX1.w[0] & 0xFFFF) & 3) && ((nX1.w[0] & 0xFFFF) >> 2) < pal_n;
        if (cache10) lmat(d, nX1.w[0] & 0xFFFF, nM10);
        Q4 nW1, nN1, nP1, nN2, nP2, nW2;
        if (bones == 2) {
            nW1 = ldq(d, v2 - 5);
            nN1 = ldq(d, v2 - 7);
            sq3(d, v4 - 4, P1o);
            nP1 = ldq(d, v2 - 8);
            if (!cache10) lcol(d, a10, 0, nM10);
            sq3(d, v4 - 3, N1o);
            if (!cache10) lcol(d, a10, 1, nM10 + 4);
            nN2 = ldq(d, v2 - 3);
            nP2 = ldq(d, v2 - 4);
            if (!cache10) lcol(d, a10, 2, nM10 + 8);
            nW2 = ldq(d, v2 - 1);
            if (!cache10) lcol(d, a10, 3, nM10 + 12);
            sq3(d, v4 - 2, P2o);
            sq3(d, v4 - 1, N2o);
        } else {
            if (!cache10) lcol(d, a10, 0, nM10);
            nW1 = ldq(d, v2 - 5);
            if (!cache10) lcol(d, a10, 1, nM10 + 4);
            sq3(d, v4 - 4, P1o);
            nN1 = ldq(d, v2 - 7);
            nP1 = ldq(d, v2 - 8);
            if (!cache10) { lcol(d, a10, 2, nM10 + 8); lcol(d, a10, 3, nM10 + 12); }
            sq3(d, v4 - 3, N1o);
            nN2 = ldq(d, v2 - 3);
            nP2 = ldq(d, v2 - 4);
            nW2 = ldq(d, v2 - 1);
            sq3(d, v4 - 2, P2o);
            sq3(d, v4 - 1, N2o);
        }
        cull_a[0] = N2o[0]; cull_a[1] = N2o[1];    /* VF18: vertex 2's normal */
        memcpy(M10, nM10, sizeof M10);
        X1 = nX1; X2 = nX2; W1 = nW1; W2 = nW2; N1 = nN1; P1 = nP1; N2 = nN2; P2 = nP2;
        v4 = (v4 - 4) & 0xFFFF;
        i = (i - 2) & 0xFFFF;
    } while ((int16_t)i > 0);
}

/* debug: FF12_N2PROF=<from frame>:<frames>: per image the calls, passes, skinned / strip vertices, thread CPU time
   in setup, skinning, the strip loop and the GPU submission, logged at the window's end (castskin diag) */
#include <time.h>
#ifndef CLOCK_THREAD_CPUTIME_ID                     /* (Vita: no thread clock; the debug profiles time by the wall) */
#define CLOCK_THREAD_CPUTIME_ID CLOCK_MONOTONIC
#endif
static int np_state = -1;
static long long np_from, np_n;
static uint64_t np_img;
typedef struct { uint64_t img; uint64_t calls, passes, sv, lv, ns[6], bones[5]; } Np;
static Np np[32];
static int nnp;
static Np *np_cur;
static inline uint64_t np_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static Np *np_get(void)
{
    if (np_state < 0) {
        extern const char *ff12_n2prof_arg;       /* (--n2prof: the Vita has no environment) */
        const char *e = getenv("FF12_N2PROF");
        if (!e) e = ff12_n2prof_arg;
        np_state = e != NULL;
        if (e) { np_from = atoll(e); const char *c = strchr(e, ':'); np_n = c ? atoll(c + 1) : 100; }
    }
    if (np_state != 1 || (long long)hle_frame < np_from) return NULL;
    if ((long long)hle_frame >= np_from + np_n) {
        np_state = 2;
        for (int i = 0; i < nnp; i++) {
            Np *k = &np[i];
            double c = k->calls ? (double)k->calls : 1;
            LOG("N2PROF %016llx: calls %llu passes/call %.2f skinned verts/pass %.1f strip verts/pass %.1f bones %llu/%llu/%llu "
                "us/call setup %.1f skin %.1f lit %.1f submit %.1f kick22 %.1f tex0 %.1f\n", (unsigned long long)k->img,
                (unsigned long long)k->calls, k->passes / c, k->passes ? (double)k->sv / k->passes : 0,
                k->passes ? (double)k->lv / k->passes : 0, (unsigned long long)k->bones[1], (unsigned long long)k->bones[2],
                (unsigned long long)k->bones[3], k->ns[0] / c / 1e3, k->ns[1] / c / 1e3, (k->ns[2] - k->ns[3] - k->ns[4] - k->ns[5]) / c / 1e3,
                k->ns[3] / c / 1e3, k->ns[4] / c / 1e3, k->ns[5] / c / 1e3);
        }
        return NULL;
    }
    for (int i = 0; i < nnp; i++) if (np[i].img == np_img) return &np[i];
    if (nnp == 32) return NULL;
    memset(&np[nnp], 0, sizeof np[nnp]);
    np[nnp].img = np_img;
    return &np[nnp++];
}

#endif
/* ------------------------------------------------------------------ the strip loop (0x280-0x386) */
#ifndef FF12_NCREC_ONLY
#define DV_MAX 1024
typedef struct {                                   /* the direct form: the strip as GS vertices */
    GsVertex gv[DV_MAX];
    uint8_t adc[DV_MAX];                           /* per vertex: its kick draws nothing */
    int n, ok, any_adc;
    uint64_t prim;
} Direct;

#endif
/* the strip loop's inputs: the index table (an entry a vertex: x position / normal, y colour, z UV, w the ADC word),
   the tables, the transform (mem[57..60]), the depth offset (mem[0].w), the box (mem[28]), the light directions
   (mem[44..49]), colours and ambient (mem[50..56]), the lighting flag (mem[1].z) */
typedef struct {
    u32 n, ib, pb, cb, ub, adcw;
    float zoff, M[4][4], L[6][4], K[7][4], mx[3], aw;
    int keep;                                      /* mem[1].z > 0: no max with the vertex colour */
} Lit;
static void lit_init(uint8_t *d, Lit *c)
{
    c->n = ilw(d, 76, 3);
    c->ib = ilw(d, 75, 3);
    c->pb = ilw(d, 77, 0);
    c->cb = ilw(d, 75, 1);
    c->ub = ilw(d, 75, 2);
    c->zoff = cf(qa(d, 0)[3]);
    for (int i = 0; i < 4; i++) for (int l = 0; l < 4; l++) c->M[i][l] = cf(qa(d, 57 + (u32)i)[l]);
    for (int i = 0; i < 6; i++) for (int l = 0; l < 4; l++) c->L[i][l] = cf(qa(d, 44 + (u32)i)[l]);
    for (int i = 0; i < 7; i++) for (int l = 0; l < 4; l++) c->K[i][l] = cf(qa(d, 50 + (u32)i)[l]);
    for (int l = 0; l < 3; l++) c->mx[l] = cf(qa(d, 28)[l]);
    c->adcw = qa(d, 33)[3];
    c->aw = cf(qa(d, 56)[3]);
    c->keep = (int16_t)ilw(d, 1, 2) > 0;
}
#ifndef FF12_NCREC_ONLY
/* a vertex's screen position (x y z, the 1/w r; efu: ERCPR's reciprocal - the group's first vertex - else DIV's);
   1 = outside the box (0, mem[28]) in x, y or z */
static inline int lit_xyz(const Lit *c, const u32 *P, int efu, float v[3], float *rr)
{
    float px = cf(P[0]), py = cf(P[1]), pz = cf(P[2]), p[4];
    for (int l = 0; l < 4; l++) p[l] = ((c->M[0][l] * px + c->M[1][l] * py) + c->M[2][l] * pz) + c->M[3][l] * 1.0f;
    float r = efu ? rcp_efu(p[3]) : rcp_div(p[3]);
    v[0] = p[0] * r;
    v[1] = p[1] * r;
    v[2] = p[2] * r;
    v[2] = v[2] + c->zoff;
    *rr = r;
    int in = 1;
    for (int l = 0; l < 3; l++)
        if (!((fb(0.0f - v[l]) >> 31) && (fb(v[l] - c->mx[l]) >> 31))) in = 0;
    return !in;
}
/* the culling strip loop's test of the triangle (X, Y, Z) (screen x y): the sign of its 2D cross product against
   mem[0].y (0x80; 0 in the mirrored pass); 1 = culled (the ADC word of Z) */
static inline int cull_test(const float X[2], const float Y[2], const float Z[2], u32 sense)
{
    float t1 = X[0] - Z[0], t2 = Y[1] - Z[1], t3 = X[1] - Z[1], t4 = Y[0] - Z[0];
    float a = t1 * t2, b = t3 * t4, t = a - b;
    return ((fb(t) >> 31) ? 0x80u : 0u) != sense;
}

/* a vertex's colour: normal Nr, vertex colour Cr */
static inline void lit_rgba(const Lit *c, const u32 *Nr, const u32 *Cr, u32 rgba[4])
{
    float nx = cf(Nr[0]), ny = cf(Nr[1]), nz = cf(Nr[2]), a[4], b[4];
    for (int l = 0; l < 4; l++) {
        a[l] = uf(vu0_max(fb((c->L[0][l] * nx + c->L[1][l] * ny) + c->L[2][l] * nz), 0));
        b[l] = uf(vu0_max(fb((c->L[3][l] * nx + c->L[4][l] * ny) + c->L[5][l] * nz), 0));
    }
    float lit[4];
    for (int l = 0; l < 3; l++)
        lit[l] = (((((c->K[0][l] * a[0] + c->K[1][l] * a[1]) + c->K[2][l] * a[2]) + c->K[3][l] * b[0]) + c->K[4][l] * b[1]) +
                  c->K[5][l] * b[2]) + c->K[6][l] * 1.0f;
    lit[3] = c->aw;
    for (int l = 0; l < 4; l++) {
        u32 x = fb(cf(Cr[l]) * lit[l]);
        x = vu0_mini(vu0_max(x, 0), ONE);
        if (!c->keep && l < 3) x = vu0_max(x, Cr[l]);
        rgba[l] = vu0_ftoi(fb(cf(x) * 255.0f), 0);
    }
}

/* the strip (the packet at mem[77].y - 2: A+D TEX0, the strip tag, 3 quadwords a vertex); returns mem[71].x as the
   microcode leaves it in VF01.x (the second pass copies it) */
static u32 m2_lit(uint8_t *d, Direct *dv, int cull)
{
    Lit lc;
    lit_init(d, &lc);
    u32 sense = ilw(d, 0, 1);
    u32 n = lc.n, ib = (lc.ib + n) & 0xFFFF, pb = lc.pb, cb = lc.cb, ub = lc.ub, adcw = lc.adcw;
    u32 o = (ilw(d, 77, 1) + 3 * n + 1) & 0xFFFF;  /* the end of the group (the vertices from the last group down) */
    int32_t ox = 0, oy = 0;
    uint16_t gu = 0, gvv = 0;
    uint8_t gf = 0;
    if (dv) {                                      /* the GS state the strip's vertices take (as the GIF parse) */
        const u32 *t = qa(d, 31);
        uint64_t prim = (t[1] >> 15) & 0x7FF;
        int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
        ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF);
        oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
        gu = (uint16_t)(gs_regs.uv & 0x3FFF);
        gvv = (uint16_t)((gs_regs.uv >> 16) & 0x3FFF);
        gf = (uint8_t)gs_regs.fog;
        dv->prim = prim;
        dv->n = (int)n;
        dv->ok = n >= 1 && n <= DV_MAX && (prim & 7) >= 3 && (prim & 7) <= 5;
        dv->any_adc = 0;
    }
    u32 left = n;
    do {
        u32 st[4][3], rgba[4][4], xyz[4][4];
        int out[4];
        float sxy[4][2];
        for (int k = 0; k < 4; k++) {
            const u32 *e = qa(d, ib - 4 + (u32)k);
            u32 pa = (pb + (e[0] & 0xFFFF)) & 0xFFFF;
            const u32 *P = qa(d, pa), *Nr = qa(d, pa + 1), *Cr = qa(d, cb + (e[1] & 0xFFFF)), *U = qa(d, ub + (e[2] & 0xFFFF));
            float v[3], r;
            out[k] = lit_xyz(&lc, P, k == 0 && !cull, v, &r);
            sxy[k][0] = v[0];
            sxy[k][1] = v[1];
            for (int l = 0; l < 3; l++) st[k][l] = fb(cf(U[l]) * r);
            xyz[k][0] = vu0_ftoi(fb(v[0]), 4);
            xyz[k][1] = vu0_ftoi(fb(v[1]), 4);
            xyz[k][2] = vu0_ftoi(fb(v[2]), 0);
            xyz[k][3] = e[3];
            lit_rgba(&lc, Nr, Cr, rgba[k]);
        }
        /* culling (L2): the triangles (d, A, B), (c, d, A) of this group's last two and the next group's first two
           (A B: VF18 VF19) - ADC 0x8000 at A / B -, (b, c, d) and (a, b, c): mem[33].w as d's / c's word */
        int cdab = 0, ccda = 0;
        if (cull) {
            cdab = cull_test(sxy[3], cull_a, cull_b, sense);
            ccda = cull_test(sxy[2], sxy[3], cull_a, sense);
            if (cull_test(sxy[1], sxy[2], sxy[3], sense)) xyz[3][3] = adcw;
            if (cull_test(sxy[0], sxy[1], sxy[2], sense)) xyz[2][3] = adcw;
            cull_a[0] = sxy[0][0]; cull_a[1] = sxy[0][1];
            cull_b[0] = sxy[1][0]; cull_b[1] = sxy[1][1];
        }
        /* the ADC word: a vertex outside, or one of the two before it in the group: mem[33].w; the two after a
           group's c / d (the group stored before this one): 0x8000 */
        if (out[0]) { xyz[0][3] = adcw; xyz[1][3] = adcw; xyz[2][3] = adcw; }
        if (out[1]) { xyz[1][3] = adcw; xyz[2][3] = adcw; xyz[3][3] = adcw; }
        if (out[2]) { xyz[2][3] = adcw; xyz[3][3] = adcw; }
        if (out[3]) xyz[3][3] = adcw;
        u32 *q;
        if (cull) {                                /* (the store order of each loop) */
            q = qa(d, o - 12); q[0] = st[0][0]; q[1] = st[0][1]; q[2] = st[0][2];
            q = qa(d, o - 9); q[0] = st[1][0]; q[1] = st[1][1]; q[2] = st[1][2];
        } else {
            q = qa(d, o - 9); q[0] = st[1][0]; q[1] = st[1][1]; q[2] = st[1][2];
            q = qa(d, o - 12); q[0] = st[0][0]; q[1] = st[0][1]; q[2] = st[0][2];
        }
        q = qa(d, o - 6); q[0] = st[2][0]; q[1] = st[2][1]; q[2] = st[2][2];
        q = qa(d, o - 3); q[0] = st[3][0]; q[1] = st[3][1]; q[2] = st[3][2];
        if (cdab) qa(d, o + 5)[3] = 0x8000;
        if (ccda) qa(d, o + 2)[3] = 0x8000;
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
        if (dv && dv->ok) {                        /* the strip's vertices (strip order: the group's from left - 4) */
            int v0 = (int16_t)left - 4;
            for (int k = 0; k < 4; k++) {
                int vi = v0 + k;
                if (vi < 0 || vi >= (int)n) continue;
                GsVertex *g = &dv->gv[vi];
                g->x = (int32_t)(xyz[k][0] & 0xFFFF) - ox;
                g->y = (int32_t)(xyz[k][1] & 0xFFFF) - oy;
                g->z = xyz[k][2];
                g->r = (uint8_t)rgba[k][0]; g->g = (uint8_t)rgba[k][1]; g->b = (uint8_t)rgba[k][2]; g->a = (uint8_t)rgba[k][3];
                memcpy(&g->s, &st[k][0], 4);
                memcpy(&g->t, &st[k][1], 4);
                memcpy(&g->q, &st[k][2], 4);
                g->u = gu; g->v = gvv; g->f = gf;
                dv->adc[vi] = (uint8_t)((xyz[k][3] >> 15) & 1);
                dv->any_adc |= dv->adc[vi];
            }
            if ((out[2] || out[3] || ccda) && v0 + 4 >= 0 && v0 + 4 < (int)n) { dv->adc[v0 + 4] = 1; dv->any_adc = 1; }
            if ((out[3] || cdab) && v0 + 5 >= 0 && v0 + 5 < (int)n) { dv->adc[v0 + 5] = 1; dv->any_adc = 1; }
        }
        ib = (ib - 4) & 0xFFFF;
        left = (left - 4) & 0xFFFF;
        o = (o - 12) & 0xFFFF;
    } while ((int16_t)left > 0);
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

#endif
#ifndef FF12_NCREC_ONLY
/* ------------------------------------------------------------------ the GPU form */
/* the strip for the native vertex shader: the colours as the microcode makes them (the lighting here, exact), the
   positions (the skinned ones) and S T 1 as they are, the transform (and the depth offset) as the shader's uniforms;
   the triangles the microcode's ADC words leave out (a vertex outside the box, the index table's strip starts) are
   not drawn, nor those with a vertex at w <= 0 (the GS would draw them projected through the eye; counted). The
   packet is not written. */
static uint64_t vs_tris, vs_drawn, vs_behind, vs_runs;   /* (vs_runs: the batches) */
static uint64_t n2_entries, n2_uniq;                 /* debug: FF12_N2STAT */
static void m2_lit_vs(uint8_t *d, int cull)
{
    static VtxN vv[DV_MAX];
    static uint8_t outv[DV_MAX], adc[DV_MAX], beh[DV_MAX];
    static float sxy[DV_MAX][2];
    Lit lc;
    lit_init(d, &lc);
    u32 sense = ilw(d, 0, 1);
    u32 n = lc.n;
    const u32 *tag = qa(d, 31);
    uint64_t prim = (tag[1] >> 15) & 0x7FF;
    /* the A+D quadword (TEX0_1 = mem[71].xy) as the packet's head gives it */
    uint8_t ad[32];
    memcpy(ad, qa(d, 30), 16);
    u32 adq[4] = {qa(d, 71)[0], qa(d, 71)[1], 6, ONE};
    memcpy(ad + 16, adq, 16);
    {
        uint64_t g0 = np_cur ? np_ns() : 0;
        ff12_to_gif(1, ad, 2);
        if (np_cur) np_cur->ns[5] += np_ns() - g0;
    }
    if (n < 3 || n > DV_MAX) return;
    BeNative u;
    for (int i = 0; i < 4; i++)
        for (int q = 0; q < 4; q++) u.m[4 * i + q] = lc.M[i][q];
    for (int i = 0; i < 4; i++) u.m[4 * i + 2] += lc.zoff * lc.M[i][3];   /* z / w + the offset */
    for (int q = 0; q < 4; q++) u.cs[q] = 1.0f;
    u.par[0] = 255.0f; u.par[1] = 0.0f; u.par[2] = 0.0f; u.par[3] = 0.0f;
    memset(u.xf, 0, sizeof u.xf);
    memset(u.fog, 0, sizeof u.fog);                /* (--fog: F is the FOG register's here, not per vertex) */
    for (u32 v = 0; v < n; v++) {
        const u32 *e = qa(d, lc.ib + v);
        u32 pa = (lc.pb + (e[0] & 0xFFFF)) & 0xFFFF;
        const u32 *P = qa(d, pa), *Nr = qa(d, pa + 1), *Cr = qa(d, lc.cb + (e[1] & 0xFFFF)), *U = qa(d, lc.ub + (e[2] & 0xFFFF));
        int k = (int)((v - n) & 3);                /* its place in the microcode's group of 4 (groups from the end) */
        float sv[3], r;
        outv[v] = (uint8_t)lit_xyz(&lc, P, k == 0 && !cull, sv, &r);
        sxy[v][0] = sv[0];
        sxy[v][1] = sv[1];
        int cl = cull && v >= 2 && cull_test(sxy[v - 2], sxy[v - 1], sxy[v], sense);
        {
            float w = ((lc.M[0][3] * cf(P[0]) + lc.M[1][3] * cf(P[1])) + lc.M[2][3] * cf(P[2])) + lc.M[3][3];
            beh[v] = !(w > 0.0f);
        }
        u32 rgba[4];
        lit_rgba(&lc, Nr, Cr, rgba);
        VtxN *o = &vv[v];
        o->x = cf(P[0]); o->y = cf(P[1]); o->z = cf(P[2]); o->w = 1.0f;
        for (int l = 0; l < 4; l++) o->c[l] = (uint8_t)rgba[l];
        o->s = cf(U[0]); o->t = cf(U[1]); o->q = cf(U[2]);
        /* the ADC word as the microcode leaves it: 0x8000 from the group before for the first two of a group, the
           box word (mem[33].w) when it or one of the two before it in its group is outside, else the table's */
        int cross = v >= 2 && ((k == 0 && (outv[v - 1] || outv[v - 2] || cl)) || (k == 1 && (outv[v - 2] || cl)));
        int within = outv[v] || (k >= 1 && v >= 1 && outv[v - 1]) || (k >= 2 && v >= 2 && (outv[v - 2] || cl));
        u32 w = cross ? 0x8000u : within ? lc.adcw : e[3];
        adc[v] = (uint8_t)((w >> 15) & 1);
    }
    /* the triangles drawn, as a list (the strips are short: one batch a pass) */
    static VtxN tl[3 * DV_MAX];
    int nt = 0;
    for (u32 v = 2; v < n; v++) {
        vs_tris++;
        if (adc[v]) continue;
        if (beh[v] || beh[v - 1] || beh[v - 2]) { vs_behind++; continue; }
        tl[3 * nt] = vv[v - 2];
        tl[3 * nt + 1] = vv[v - 1];
        tl[3 * nt + 2] = vv[v];
        nt++;
    }
    vs_drawn += (uint64_t)nt;
    if (nt) { ff12_to_native_vs((prim & ~7ull) | 3, &u, tl, 3 * nt); vs_runs++; }
}

/* the strip for render mode 2's own vertex shader (--native2 4): as m2_lit_vs, but the lighting on the GPU too (the
   vertices carry the skinned normal and the vertex colour, the light matrices are uniforms): the CPU keeps the
   skinning and the box test (the transform and 1/w of each vertex, exact, for the ADC words); the strip's vertices
   once, the drawn triangles as indices */
/* per skinned vertex (its VU1 quadword), within one pass: a strip uses its vertices ~1.8 times (FF12_N2STAT: 7.44M
   entries, 4.12M distinct, frames to 5400) - the clamped position and normal, w > 0, and the box test and screen x y
   by each reciprocal, computed once (the same inputs: the same results) */
typedef struct { uint32_t stamp; uint8_t have, beh, out[2]; float p[3], n[3], sxy[2][2]; } Xc;
static Xc xc[1024];
static uint32_t xc_cur;
/* the strip's vertices and drawn triangles (indices) for render mode 2's own vertex shader, the scalar form: returns
   the indices made; cnt[0] the triangles, cnt[1] those dropped with a vertex at w <= 0 */
static int m2_vs2_build(uint8_t *d, const Lit *lc, int cull, u32 sense, VtxN2 *vv, uint16_t *ix, uint64_t cnt[2])
{
    static uint8_t outv[DV_MAX], beh[DV_MAX];
    static float sxy[DV_MAX][2];
    u32 n = lc->n;
    int ni = 0;
    if (++xc_cur == 0) { memset(xc, 0, sizeof xc); xc_cur = 1; }
    for (u32 v = 0; v < n; v++) {
        const u32 *e = qa(d, lc->ib + v);
        u32 pa = (lc->pb + (e[0] & 0xFFFF)) & 0xFFFF;
        const u32 *P = qa(d, pa), *Nr = qa(d, pa + 1), *Cr = qa(d, lc->cb + (e[1] & 0xFFFF)), *U = qa(d, lc->ub + (e[2] & 0xFFFF));
        int k = (int)((v - n) & 3), efu = k == 0 && !cull;
        Xc *x = &xc[pa & 0x3FF];                   /* the vertex's own results, once a pass (the same memory) */
        if (x->stamp != xc_cur) {
            x->stamp = xc_cur;
            x->have = 0;
            x->p[0] = cf(P[0]); x->p[1] = cf(P[1]); x->p[2] = cf(P[2]);
            x->n[0] = cf(Nr[0]); x->n[1] = cf(Nr[1]); x->n[2] = cf(Nr[2]);
            float w = ((lc->M[0][3] * x->p[0] + lc->M[1][3] * x->p[1]) + lc->M[2][3] * x->p[2]) + lc->M[3][3];
            x->beh = !(w > 0.0f);
        }
        if (!(x->have & (1 << efu))) {             /* the screen position: by ERCPR (a group's first) or DIV */
            float sv[3], r;
            x->out[efu] = (uint8_t)lit_xyz(lc, P, efu, sv, &r);
            x->sxy[efu][0] = sv[0];
            x->sxy[efu][1] = sv[1];
            x->have |= (uint8_t)(1 << efu);
        }
        outv[v] = x->out[efu];
        sxy[v][0] = x->sxy[efu][0];
        sxy[v][1] = x->sxy[efu][1];
        int cl = cull && v >= 2 && cull_test(sxy[v - 2], sxy[v - 1], sxy[v], sense);
        beh[v] = x->beh;
        VtxN2 *o = &vv[v];
        o->x = x->p[0]; o->y = x->p[1]; o->z = x->p[2];
        o->nx = x->n[0]; o->ny = x->n[1]; o->nz = x->n[2];
        for (int l = 0; l < 4; l++) o->c[l] = cf(Cr[l]);
        o->s = cf(U[0]); o->t = cf(U[1]);
        int cross = v >= 2 && ((k == 0 && (outv[v - 1] || outv[v - 2] || cl)) || (k == 1 && (outv[v - 2] || cl)));
        int within = outv[v] || (k >= 1 && v >= 1 && outv[v - 1]) || (k >= 2 && v >= 2 && (outv[v - 2] || cl));
        u32 aw = cross ? 0x8000u : within ? lc->adcw : e[3];
        if (v >= 2) {
            cnt[0]++;
            if ((aw >> 15) & 1) continue;
            if (beh[v] || beh[v - 1] || beh[v - 2]) { cnt[1]++; continue; }
            ix[ni] = (uint16_t)(v - 2); ix[ni + 1] = (uint16_t)(v - 1); ix[ni + 2] = (uint16_t)v;
            ni += 3;
        }
    }
    return ni;
}

#endif
/* ------------------------------------------------------------------ --n2neon: the skinning and the strip loop
   restructured (the GPU form with render mode 2's own vertex shader, --native2 4, only)
 *   --n2neon 1 (FF12_N2NEON=1)  exact: the scalar loops' arithmetic in their order (the same bits): the matrix palette
 *                               clamped once a pass (NEON), no per-vertex cache, the strip loop in phases - the
 *                               vertices (the shader's vertex by NEON loads, clamps and shuffles; the transform, 1/w
 *                               and the screen position in VFP), the box / w tests on NEON 4 vertices at a time, then
 *                               the ADC words and the triangles on the integer side (no float compare there);
 *   --n2neon 2 (FF12_N2NEON=2)  fast: as 1, the float arithmetic on NEON (round to nearest, not fused): the skinning a
 *                               vertex at a time, the strip's transform 4 vertices at a time (structure of arrays), 1/w
 *                               by VRECPE + 2 VRECPS steps: the low bits of the skinned positions / normals and of the
 *                               screen positions differ from 1's, so the box, w and back-face tests may differ at their
 *                               edges; the host runs the model of this arithmetic (scalar, round to nearest, VRECPE's
 *                               table) - the device runs NEON;
 *   --n2neonchk N (FF12_N2NEONCHK=N)  debug: 1 the scalar loops run too (the skinning on a copy of VU1 memory) and are
 *                               compared: skinned words that differ (the largest distance in ulps), other words that
 *                               differ, strips whose triangles or vertices differ; 2 (with --n2neon 2) the NEON results
 *                               against the host's model of them run on the device (VFP set to round to nearest) - 0
 *                               differences: the host's qc frames are the device's; logged every 600 frames.
 * The skinning falls back to the scalar loop when its inputs, outputs and palette overlap or a matrix offset is outside
 * the palette (counted); a strip vertex at w = 0 or |w| >= 2^126 takes the scalar box test (counted).
 * --n2neon 1 or 2 also takes render mode 1's vertices for the native vertex shader (ff12_native.c run_vs, image entry
 * 0x118) by NEON: copies, the colour saturated, S T Q converted - exact (compared by --n2neonchk too). */
int ff12_n2neon_opt = FF12_DEF_N2NEON, ff12_n2neonchk_opt = -1; /* --n2neon / --n2neonchk (pack_main.c); FF12_N2NEON(CHK) first */
static int nn_mode = -1, nn_chk;
#ifndef FF12_NCREC_ONLY
static int nn_cur;                                 /* this call's mode (0: the scalar loops) */
#endif
static void nn_init(void)
{
    if (nn_mode >= 0) return;
    const char *e = getenv("FF12_N2NEON");
    nn_mode = e ? atoi(e) : ff12_n2neon_opt > 0 ? ff12_n2neon_opt : 0;
    if (nn_mode < 0 || nn_mode > 2) nn_mode = 0;
    e = getenv("FF12_N2NEONCHK");
    nn_chk = e ? atoi(e) : ff12_n2neonchk_opt > 0 ? ff12_n2neonchk_opt : 0;
    if (nn_chk == 2 && nn_mode != 2) nn_chk = 1;
    if (nn_mode)
        LOG("N2NEON: render mode 2's skinning and strip loop restructured, %s%s\n",
            nn_mode == 1 ? "exact (VFP arithmetic)" : "NEON arithmetic (round to nearest)",
            nn_chk == 1 ? "; checked against the scalar loops" : nn_chk == 2 ? "; NEON checked against its model" : "");
}

int ff12_n2neon_mode(int *chk) { nn_init(); *chk = nn_chk; return nn_mode; }   /* (ff12_native.c: render mode 1) */

#ifndef FF12_NCREC_ONLY
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define NN_NEON 1
/* vu0_clamp on 4 lanes: exponent 255 -> +-0x7F7FFFFF, exponent 0 -> +-0 */
static inline float32x4_t nn_clamp(uint32x4_t x)
{
    int32x4_t m = vreinterpretq_s32_u32(vandq_u32(x, vdupq_n_u32(0x7FFFFFFFu)));
    m = vminq_s32(m, vdupq_n_s32(0x7F7FFFFF));
    uint32x4_t keep = vcgtq_s32(m, vdupq_n_s32(0x007FFFFF));
    return vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_s32(m), keep), vandq_u32(x, vdupq_n_u32(0x80000000u))));
}
static inline float32x4_t nn_ldc(const uint8_t *d, u32 qw) { return nn_clamp(vld1q_u32(qa((uint8_t *)d, qw))); }
/* the vertex for the shader: P xyz, N xyz, C, U xy */
static inline void nn_vtx4(VtxN2 *o, float32x4_t P, float32x4_t N, float32x4_t C, float32x4_t U)
{
    float *f = &o->x;
    vst1_f32(f, vget_low_f32(P));
    vst1_f32(f + 2, vzip_f32(vget_high_f32(P), vget_low_f32(N)).val[0]);
    vst1_f32(f + 4, vext_f32(vget_low_f32(N), vget_high_f32(N), 1));
    vst1q_f32(f + 6, C);
    vst1_f32(f + 10, vget_low_f32(U));
}
static inline void nn_vtx(uint8_t *d, VtxN2 *o, u32 pa, u32 ca, u32 ua)
{
    nn_vtx4(o, nn_ldc(d, pa), nn_ldc(d, pa + 1), nn_ldc(d, ca), nn_ldc(d, ua));
}
static inline void nn_palq(uint8_t *d, u32 qw, float *o) { vst1q_f32(o, nn_ldc(d, qw)); }
#else
#define NN_NEON 0
static inline void nn_vtx(uint8_t *d, VtxN2 *o, u32 pa, u32 ca, u32 ua)
{
    const u32 *P = qa(d, pa), *N = qa(d, pa + 1), *C = qa(d, ca), *U = qa(d, ua);
    o->x = cf(P[0]); o->y = cf(P[1]); o->z = cf(P[2]);
    o->nx = cf(N[0]); o->ny = cf(N[1]); o->nz = cf(N[2]);
    for (int l = 0; l < 4; l++) o->c[l] = cf(C[l]);
    o->s = cf(U[0]); o->t = cf(U[1]);
}
static inline void nn_palq(uint8_t *d, u32 qw, float *o) { for (int l = 0; l < 4; l++) o[l] = cf(qa(d, qw)[l]); }
#endif
/* round to nearest + flush-to-zero (NEON's) for the model: VFP's RMode 0 (FZ kept) / the host's MXCSR; restored after */
#if defined(__arm__)
static unsigned nn_rn_on(void)
{
    unsigned c, n;
    __asm__ volatile("vmrs %0, fpscr" : "=r"(c));
    n = c & ~(3u << 22);
    __asm__ volatile("vmsr fpscr, %0" : : "r"(n) : "memory");
    return c;
}
static void nn_rn_off(unsigned c) { __asm__ volatile("vmsr fpscr, %0" : : "r"(c) : "memory"); }
#elif defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
static unsigned nn_rn_on(void) { unsigned c = _mm_getcsr(); _mm_setcsr((c & ~0x6000u) | 0x8040u); return c; }
static void nn_rn_off(unsigned c) { _mm_setcsr(c); }
#else
static unsigned nn_rn_on(void) { return 0; }
static void nn_rn_off(unsigned c) { (void)c; }
#endif

/* NEON's reciprocal: VRECPE.F32 (ARMv7 FPRecipEstimate, flush-to-zero: 8 bits from the table rule) and two VRECPS
   steps (2 - w x, rounded; then x times it), as the fast strip loop makes it */
static inline float nn_recpe(float w)
{
    u32 b = fb(w), e = (b >> 23) & 0xFF, s = b & 0x80000000u;
    if (e == 0) return uf(s | 0x7F800000u);
    if (e == 255) return uf((b & 0x7FFFFFu) ? 0x7FC00000u : s);
    if (e >= 253) return uf(s);
    u32 D = 2 * (256 + ((b >> 15) & 0xFF)) + 1;
    u32 est = (2 * 262144 + D) / (2 * D);         /* 256..511: round(2^18 / D) */
    return uf(s | ((253 - e) << 23) | ((est - 256) << 15));
}
static inline float nn_recip(float w)
{
    float x = nn_recpe(w);
    x = x * (2.0f - w * x);
    x = x * (2.0f - w * x);
    return x;
}

static float nn_palf[256][4] __attribute__((aligned(16)));   /* the palette's quadwords, clamped (64 matrices) */
static uint64_t nn_passes, nn_skin_fb, nn_slow, nn_used;
static uint32_t nn_xoff[3][4];                    /* the extra vertices' matrix offsets (vertex j - jmin, matrix) */
static uint8_t nn_xdir[3][4];                      /* 1: outside the palette, loaded where it points (nn_xm) */
static float nn_xm[3][4][16] __attribute__((aligned(16)));
static const float *nn_xmp[3][4];                  /* the extra vertices' matrices */
static uint64_t nn_fbr[6];                         /* fallbacks: count, range, in/out overlap, palette/out overlap,
                                                      offset (a vertex), offset (an extra vertex before the input) */   /* nn_used: the pass's matrices (bit k: palette matrix k) */
/* the skinning can run in any order: the inputs (the extra vertices before them included), the outputs and the
   palette apart, every matrix offset inside the palette (nn_used: those used); *jmin: the first vertex (negative: the
   extra ones) */
static int nn_skin_ok(uint8_t *d, int bones, int *jmin_)
{
    u32 n = ilw(d, 76, 0), in = ilw(d, 75, 0), mb = ilw(d, 77, 2), out = ilw(d, 77, 0), cnt = ilw(d, 77, 3);
    int per = bones == 1 ? 3 : 2, sn = (int16_t)n;
    if (sn <= 0 || sn > 1024 || cnt == 0 || cnt > 64) { nn_fbr[0]++; return 0; }
    int jmin = sn - per * ((sn + per - 1) / per);
    int ilo = (int)in + 4 * jmin, ihi = (int)in + 4 * sn, olo = (int)out + 2 * jmin, ohi = (int)out + 2 * sn;
    int plo = (int)mb, phi = plo + 4 * (int)cnt;
    if (ilo < 0 || ihi > 1024 || olo < 0 || ohi > 1024 || phi > 1024) { nn_fbr[1]++; return 0; }
    if (!(ohi <= ilo || olo >= ihi)) { nn_fbr[2]++; return 0; }
    if (!(ohi <= plo || olo >= phi)) { nn_fbr[3]++; return 0; }
    uint64_t used = 0;
    for (int j = jmin; j < sn; j++) {
        const u32 *x = qa(d, (u32)((int)in + 4 * j + 2));
        for (int b = 0; b < bones; b++) {
            u32 o = x[b] & 0xFFFF;
            int pal = !(o & 3) && (o >> 2) < cnt;
            if (j < 0) {                           /* an extra vertex: its matrix where the offset points */
                nn_xoff[j - jmin][b] = o;
                nn_xdir[j - jmin][b] = (uint8_t)!pal;
                if (!pal)
                    for (u32 c = 0; c < 4; c++) {  /* (not among the outputs: any order reads it as the loop) */
                        int q = (int)((mb + o + c) & 0x3FF);
                        if (q >= olo && q < ohi) { nn_fbr[5]++; return 0; }
                    }
            } else if (!pal) { nn_fbr[4]++; return 0; }
            if (pal) used |= 1ull << (o >> 2);
        }
    }
    nn_used = used;
    *jmin_ = jmin;
    return 1;
}
/* the skinning, scalar (mode 1: exact; the model of mode 2 under round to nearest): vertex j's input at in + 4j, its
   output at out + 2j, the scalar loop's arithmetic */
static __attribute__((noinline)) void nn_skin_scalar(uint8_t *d, int bones, int jmin)
{
    u32 n = ilw(d, 76, 0), in = ilw(d, 75, 0), out = ilw(d, 77, 0);
    int sn = (int16_t)n;
    float s = cf(qa(d, 1)[0]);
    int c3s = bones == 4 && nn_cur == 1 && !cur_rn;   /* the plain 4-matrix module's order (mode 2 / NEON: column 3 last) */
    for (int j = jmin; j < sn; j++) {
        const u32 *I = qa(d, (u32)((int)in + 4 * j));
        float p0 = cf(I[0]) * s, p1 = cf(I[1]), p2 = cf(I[2]);
        float n0 = itof(I[4], 15) * s, n1 = itof(I[5], 15), n2 = itof(I[6], 15);
        float a[3], b[3];
        for (int k = 0; k < bones; k++) {
            const float *m = j < 0 ? nn_xmp[j - jmin][k] : nn_palf[I[8 + k] & 0xFFFF];
            float w = bones > 1 ? cf(I[12 + k]) : 1.0f;
            for (int l = 0; l < 3; l++) {
                float x = k == 3 && c3s ? ((m[l] * p0 + m[12 + l]) + m[4 + l] * p1) + m[8 + l] * p2   /* (--n2b4 plain, exact) */
                                        : ((m[l] * p0 + m[4 + l] * p1) + m[8 + l] * p2) + m[12 + l];
                float y = (m[l] * n0 + m[4 + l] * n1) + m[8 + l] * n2;
                if (bones > 1) { x = x * w; y = y * w; }
                if (k) { x = a[l] + x; y = b[l] + y; }
                a[l] = x;
                b[l] = y;
            }
        }
        float *o = (float *)qa(d, (u32)((int)out + 2 * j));
        o[0] = a[0]; o[1] = a[1]; o[2] = a[2];
        o[4] = b[0]; o[5] = b[1]; o[6] = b[2];
    }
}
#if NN_NEON
/* the skinning on NEON (mode 2), a vertex at a time: columns times the position's / normal's lanes */
static __attribute__((noinline)) void nn_skin_neon(uint8_t *d, int bones, int jmin)
{
    u32 n = ilw(d, 76, 0), in = ilw(d, 75, 0), out = ilw(d, 77, 0);
    int sn = (int16_t)n;
    float s = cf(qa(d, 1)[0]);
    const float sv4[4] = {s, 1.0f, 1.0f, 1.0f};
    const float32x4_t sv = vld1q_f32(sv4);
    for (int j = jmin; j < sn; j++) {
        const u32 *I = qa(d, (u32)((int)in + 4 * j));
        float32x4_t P = vmulq_f32(nn_clamp(vld1q_u32(I)), sv);
        float32x4_t N = vmulq_f32(vcvtq_n_f32_s32(vld1q_s32((const int32_t *)I + 4), 15), sv);
        float32x2_t Pl = vget_low_f32(P), Ph = vget_high_f32(P), Nl = vget_low_f32(N), Nh = vget_high_f32(N);
        float32x4_t po = vdupq_n_f32(0.0f), no = po;
        float32x4_t W = bones > 1 ? nn_clamp(vld1q_u32(I + 12)) : po;
        for (int k = 0; k < bones; k++) {
            const float *m = j < 0 ? nn_xmp[j - jmin][k] : nn_palf[I[8 + k] & 0xFFFF];
            float32x4_t m0 = vld1q_f32(m), m1 = vld1q_f32(m + 4), m2 = vld1q_f32(m + 8), m3 = vld1q_f32(m + 12);
            float32x4_t x = vaddq_f32(vmlaq_lane_f32(vmlaq_lane_f32(vmulq_lane_f32(m0, Pl, 0), m1, Pl, 1), m2, Ph, 0), m3);
            float32x4_t y = vmlaq_lane_f32(vmlaq_lane_f32(vmulq_lane_f32(m0, Nl, 0), m1, Nl, 1), m2, Nh, 0);
            if (bones > 1) {
                if (k == 0) { x = vmulq_lane_f32(x, vget_low_f32(W), 0); y = vmulq_lane_f32(y, vget_low_f32(W), 0); }
                else if (k == 1) { x = vmulq_lane_f32(x, vget_low_f32(W), 1); y = vmulq_lane_f32(y, vget_low_f32(W), 1); }
                else if (k == 2) { x = vmulq_lane_f32(x, vget_high_f32(W), 0); y = vmulq_lane_f32(y, vget_high_f32(W), 0); }
                else { x = vmulq_lane_f32(x, vget_high_f32(W), 1); y = vmulq_lane_f32(y, vget_high_f32(W), 1); }
            }
            if (k) { x = vaddq_f32(po, x); y = vaddq_f32(no, y); }
            po = x;
            no = y;
        }
        float *o = (float *)qa(d, (u32)((int)out + 2 * j));
        vst1_f32(o, vget_low_f32(po));
        vst1q_lane_f32(o + 2, po, 2);
        vst1_f32(o + 4, vget_low_f32(no));
        vst1q_lane_f32(o + 6, no, 2);
    }
}
#endif

/* the strip loop, phase 1: per strip vertex the shader's vertex, the screen position (x y z by 1/w) and w (nn_q), the
   box test (bit 31: inside), w > 0, the scalar test wanted (w = 0, |w| >= 2^126) */
#define NN_N (DV_MAX + 4)
static float nn_q[NN_N][4] __attribute__((aligned(16)));
static float nn_sxy[NN_N][2] __attribute__((aligned(16)));
static uint32_t nn_inm[NN_N], nn_wgt[NN_N], nn_wsl[NN_N];
static uint8_t nn_out[NN_N];
/* the vertices, scalar (mode 1: exact - lit_xyz's arithmetic; the model of mode 2 under round to nearest, 1/w by
   nn_recip); the tests to follow (nn_tests) */
static __attribute__((noinline)) void nn_vs2_scalar(uint8_t *d, const Lit *lc, VtxN2 *vv, int fast)
{
    float m[16];
    for (int i = 0; i < 4; i++) for (int l = 0; l < 4; l++) m[4 * i + l] = lc->M[i][l];
    const float zoff = lc->zoff;
    u32 n = lc->n, ib = lc->ib, pb = lc->pb, cb = lc->cb, ub = lc->ub;
    for (u32 v = 0; v < n; v++) {
        const u32 *e = qa(d, ib + v);
        u32 pa = (pb + (e[0] & 0xFFFF)) & 0xFFFF;
        nn_vtx(d, &vv[v], pa, cb + (e[1] & 0xFFFF), ub + (e[2] & 0xFFFF));
        const u32 *P = qa(d, pa);
        float px = cf(P[0]), py = cf(P[1]), pz = cf(P[2]), p[4];
        for (int l = 0; l < 4; l++) p[l] = ((m[l] * px + m[4 + l] * py) + m[8 + l] * pz) + m[12 + l];
        float r = fast ? nn_recip(p[3]) : 1.0f / p[3];   /* (w = 0: phase 2 redoes the vertex) */
        float *q = nn_q[v];
        q[0] = p[0] * r;
        q[1] = p[1] * r;
        q[2] = p[2] * r + zoff;
        q[3] = p[3];
    }
}
/* the tests of nn_q's vertices [0, n): inside the box (0, mx) in x y z, w > 0, w for the scalar test */
static void nn_tests(const Lit *lc)
{
    u32 n = lc->n;
#if NN_NEON
    const float32x4_t z = vdupq_n_f32(0.0f), m0 = vdupq_n_f32(lc->mx[0]), m1 = vdupq_n_f32(lc->mx[1]), m2 = vdupq_n_f32(lc->mx[2]);
    for (u32 v = 0; v < n; v += 4) {
        float32x4x4_t q = vld4q_f32(nn_q[v]);
        uint32x4_t in = vandq_u32(vreinterpretq_u32_f32(vsubq_f32(z, q.val[0])), vreinterpretq_u32_f32(vsubq_f32(q.val[0], m0)));
        in = vandq_u32(in, vandq_u32(vreinterpretq_u32_f32(vsubq_f32(z, q.val[1])), vreinterpretq_u32_f32(vsubq_f32(q.val[1], m1))));
        in = vandq_u32(in, vandq_u32(vreinterpretq_u32_f32(vsubq_f32(z, q.val[2])), vreinterpretq_u32_f32(vsubq_f32(q.val[2], m2))));
        vst1q_u32(&nn_inm[v], in);
        uint32x4_t w = vreinterpretq_u32_f32(q.val[3]);
        vst1q_u32(&nn_wgt[v], vcgtq_s32(vreinterpretq_s32_u32(w), vdupq_n_s32(0)));
        vst1q_u32(&nn_wsl[v], vcgeq_u32(vsubq_u32(vandq_u32(w, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(1)), vdupq_n_u32((253u << 23) - 1)));
        float32x4x2_t s = {{q.val[0], q.val[1]}};
        vst2q_f32(nn_sxy[v], s);
    }
#else
    for (u32 v = 0; v < n; v++) {
        const float *q = nn_q[v];
        u32 in = 0x80000000u;
        for (int l = 0; l < 3; l++) in &= fb(0.0f - q[l]) & fb(q[l] - lc->mx[l]);
        nn_inm[v] = in;
        u32 w = fb(q[3]);
        nn_wgt[v] = (int32_t)w > 0 ? ~0u : 0;
        nn_wsl[v] = (w & 0x7FFFFFFFu) - 1 >= (253u << 23) - 1 ? ~0u : 0;
        nn_sxy[v][0] = q[0];
        nn_sxy[v][1] = q[1];
    }
#endif
}
#if NN_NEON
/* the vertices on NEON (mode 2), 4 at a time: the 4 positions transposed (x y z of 4), the transform's rows, 1/w by
   VRECPE + 2 VRECPS steps, the tests (as nn_tests) */
static __attribute__((noinline)) void nn_vs2_neon(uint8_t *d, const Lit *lc, VtxN2 *vv)
{
    const float32x4_t M0 = vld1q_f32(lc->M[0]), M1 = vld1q_f32(lc->M[1]), M2 = vld1q_f32(lc->M[2]);
    const float32x4_t D0 = vdupq_n_f32(lc->M[3][0]), D1 = vdupq_n_f32(lc->M[3][1]), D2 = vdupq_n_f32(lc->M[3][2]),
                      D3 = vdupq_n_f32(lc->M[3][3]);
    const float32x4_t zo = vdupq_n_f32(lc->zoff), z = vdupq_n_f32(0.0f);
    const float32x4_t m0 = vdupq_n_f32(lc->mx[0]), m1 = vdupq_n_f32(lc->mx[1]), m2 = vdupq_n_f32(lc->mx[2]);
    u32 n = lc->n, ib = lc->ib, pb = lc->pb, cb = lc->cb, ub = lc->ub;
    for (u32 v = 0; v < n; v += 4) {
        float32x4_t P[4];
        for (int k = 0; k < 4; k++) {
            const u32 *e = qa(d, ib + v + (u32)k);
            u32 pa = (pb + (e[0] & 0xFFFF)) & 0xFFFF;
            P[k] = nn_ldc(d, pa);
            nn_vtx4(&vv[v + (u32)k], P[k], nn_ldc(d, pa + 1), nn_ldc(d, cb + (e[1] & 0xFFFF)), nn_ldc(d, ub + (e[2] & 0xFFFF)));
        }
        float32x4x2_t a = vtrnq_f32(P[0], P[1]), b = vtrnq_f32(P[2], P[3]);
        float32x4_t X = vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0]));
        float32x4_t Y = vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1]));
        float32x4_t Z = vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0]));
#define NN_ROW(h, i, D) vaddq_f32(vmlaq_lane_f32(vmlaq_lane_f32(vmulq_lane_f32(X, h(M0), i), Y, h(M1), i), Z, h(M2), i), D)
        float32x4_t Q0 = NN_ROW(vget_low_f32, 0, D0), Q1 = NN_ROW(vget_low_f32, 1, D1);
        float32x4_t Q2 = NN_ROW(vget_high_f32, 0, D2), W = NN_ROW(vget_high_f32, 1, D3);
#undef NN_ROW
        float32x4_t R = vrecpeq_f32(W);
        R = vmulq_f32(R, vrecpsq_f32(W, R));
        R = vmulq_f32(R, vrecpsq_f32(W, R));
        float32x4_t SX = vmulq_f32(Q0, R), SY = vmulq_f32(Q1, R), SZ = vaddq_f32(vmulq_f32(Q2, R), zo);
        uint32x4_t in = vandq_u32(vreinterpretq_u32_f32(vsubq_f32(z, SX)), vreinterpretq_u32_f32(vsubq_f32(SX, m0)));
        in = vandq_u32(in, vandq_u32(vreinterpretq_u32_f32(vsubq_f32(z, SY)), vreinterpretq_u32_f32(vsubq_f32(SY, m1))));
        in = vandq_u32(in, vandq_u32(vreinterpretq_u32_f32(vsubq_f32(z, SZ)), vreinterpretq_u32_f32(vsubq_f32(SZ, m2))));
        vst1q_u32(&nn_inm[v], in);
        uint32x4_t w = vreinterpretq_u32_f32(W);
        vst1q_u32(&nn_wgt[v], vcgtq_s32(vreinterpretq_s32_u32(w), vdupq_n_s32(0)));
        vst1q_u32(&nn_wsl[v], vcgeq_u32(vsubq_u32(vandq_u32(w, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(1)), vdupq_n_u32((253u << 23) - 1)));
        float32x4x2_t s = {{SX, SY}};
        vst2q_f32(nn_sxy[v], s);
    }
}
#endif
/* the vertices and the tests by this call's mode; the model of mode 2 when model (the check) */
static void nn_vs2_vertices(uint8_t *d, const Lit *lc, VtxN2 *vv, int model)
{
    if (nn_cur == 2) {
#if NN_NEON
        if (!model) { nn_vs2_neon(d, lc, vv); return; }
#endif
        unsigned c = nn_rn_on();
        nn_vs2_scalar(d, lc, vv, 1);
        nn_rn_off(c);
    } else nn_vs2_scalar(d, lc, vv, 0);
    nn_tests(lc);
}
/* phase 2: the ADC words and the drawn triangles (as m2_vs2_build); integer only but for a vertex the scalar test takes */
static int nn_vs2_tris(uint8_t *d, const Lit *lc, int cull, u32 sense, uint16_t *ix, uint64_t cnt[2])
{
    u32 n = lc->n;
    int ni = 0;
    const uint8_t *o = nn_out;
    for (u32 v = 0; v < n; v++) {
        int k = (int)((v - n) & 3);
        const u32 *e = qa(d, lc->ib + v);
        if (nn_wsl[v]) {                           /* w = 0 (or huge): the reciprocal by the slot's ERCPR or DIV */
            float sv[3], r;
            u32 pa = (lc->pb + (e[0] & 0xFFFF)) & 0xFFFF;
            nn_out[v] = (uint8_t)lit_xyz(lc, qa(d, pa), k == 0 && !cull, sv, &r);
            nn_sxy[v][0] = sv[0];
            nn_sxy[v][1] = sv[1];
            nn_slow++;
        } else nn_out[v] = (uint8_t)(~nn_inm[v] >> 31);
        if (v < 2) continue;
        int cl = cull && cull_test(nn_sxy[v - 2], nn_sxy[v - 1], nn_sxy[v], sense);
        int cross = (k == 0 && (o[v - 1] || o[v - 2] || cl)) || (k == 1 && (o[v - 2] || cl));
        int within = o[v] || (k >= 1 && o[v - 1]) || (k >= 2 && (o[v - 2] || cl));
        u32 aw = cross ? 0x8000u : within ? lc->adcw : e[3];
        cnt[0]++;
        if ((aw >> 15) & 1) continue;
        if (!(nn_wgt[v] & nn_wgt[v - 1] & nn_wgt[v - 2])) { cnt[1]++; continue; }
        ix[ni] = (uint16_t)(v - 2); ix[ni + 1] = (uint16_t)(v - 1); ix[ni + 2] = (uint16_t)v;
        ni += 3;
    }
    return ni;
}

/* --n2neonchk: the counts */
static uint8_t nn_ck[16384] __attribute__((aligned(16)));
static uint64_t nn_ck_skin, nn_ck_skin_bad, nn_ck_words, nn_ck_other, nn_ck_strip, nn_ck_strip_bad, nn_ck_tris, nn_ck_vwords;
static uint64_t nn_ck_tests;                       /* (2) phase-1 results (tests, screen x y) differing */
static uint32_t nn_ck_ulp;
static void nn_log(void)
{
    static uint64_t bucket = ~0ull;
    if (hle_frame / 600 == bucket) return;
    bucket = hle_frame / 600;
    LOG("N2NEON f%llu: %llu passes, skinning by the scalar loop %llu, strip vertices by the scalar test %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)nn_passes, (unsigned long long)nn_skin_fb,
        (unsigned long long)nn_slow);
    if (nn_skin_fb)
        LOG("N2NEON fallbacks: count %llu range %llu in/out %llu palette/out %llu offset %llu extra-vertex offset %llu\n",
            (unsigned long long)nn_fbr[0], (unsigned long long)nn_fbr[1], (unsigned long long)nn_fbr[2],
            (unsigned long long)nn_fbr[3], (unsigned long long)nn_fbr[4], (unsigned long long)nn_fbr[5]);
    if (nn_chk)
        LOG("N2NEON check (%s) f%llu: skinning %llu passes, %llu differ (%llu skinned words, max %u ulp; %llu other words); "
            "strips %llu, %llu differ (triangle lists; %llu triangles apart), vertex words differ %llu, phase-1 words "
            "differ %llu\n", nn_chk == 2 ? "NEON vs its model" : "vs the scalar loops", (unsigned long long)hle_frame,
            (unsigned long long)nn_ck_skin, (unsigned long long)nn_ck_skin_bad, (unsigned long long)nn_ck_words, nn_ck_ulp,
            (unsigned long long)nn_ck_other, (unsigned long long)nn_ck_strip, (unsigned long long)nn_ck_strip_bad,
            (unsigned long long)nn_ck_tris, (unsigned long long)nn_ck_vwords, (unsigned long long)nn_ck_tests);
}
static inline uint32_t nn_ulp(uint32_t a, uint32_t b)
{
    if ((a ^ b) >> 31) return (a & 0x7FFFFFFFu) + (b & 0x7FFFFFFFu);
    return a > b ? a - b : b - a;
}
/* this call's skinning on d (mode 1: scalar exact; mode 2: NEON - or its model) */
static void nn_skin_run(uint8_t *d, int bones, int jmin, int model)
{
    u32 mb = ilw(d, 77, 2);
    for (uint64_t u = nn_used; u; u &= u - 1) {    /* the matrices the pass uses, clamped */
        u32 k = 4 * (u32)__builtin_ctzll(u);
        for (u32 c = 0; c < 4; c++) nn_palq(d, mb + k + c, nn_palf[k + c]);
    }
    for (int jj = 0; jj < -jmin; jj++)             /* the extra vertices' matrices */
        for (int b = 0; b < bones; b++) {
            u32 o = nn_xoff[jj][b];
            if (nn_xdir[jj][b]) {
                for (u32 c = 0; c < 4; c++) nn_palq(d, mb + o + c, nn_xm[jj][b] + 4 * c);
                nn_xmp[jj][b] = nn_xm[jj][b];
            } else nn_xmp[jj][b] = nn_palf[o];
        }
    if (nn_cur == 2) {
#if NN_NEON
        if (!model) { nn_skin_neon(d, bones, jmin); return; }
#endif
        unsigned c = nn_rn_on();
        nn_skin_scalar(d, bones, jmin);
        nn_rn_off(c);
    } else nn_skin_scalar(d, bones, jmin);
    (void)model;
}
/* the skinning pass: 1 = done here (else the scalar loop must run) */
static int nn_skin(uint8_t *d, int bones)
{
    int jmin;
    nn_passes++;
    nn_log();
    if (!nn_skin_ok(d, bones, &jmin)) { nn_skin_fb++; return 0; }
    if (nn_chk) {
        memcpy(nn_ck, d, sizeof nn_ck);
        if (nn_chk == 2) nn_skin_run(nn_ck, bones, jmin, 1);
        else m2_skin(nn_ck, bones);
    }
    nn_skin_run(d, bones, jmin, 0);
    if (nn_chk) {
        u32 out = ilw(d, 77, 0);
        int lo = (int)out + 2 * jmin, hi = (int)out + 2 * (int16_t)ilw(d, 76, 0), bad = 0;
        const u32 *a = (const u32 *)d, *b = (const u32 *)nn_ck;
        for (int i = 0; i < 4096; i++)
            if (a[i] != b[i]) {
                bad = 1;
                if (i / 4 >= lo && i / 4 < hi) {
                    nn_ck_words++;
                    uint32_t u = nn_ulp(a[i], b[i]);
                    if (u > nn_ck_ulp) nn_ck_ulp = u;
                } else nn_ck_other++;
            }
        nn_ck_skin++;
        nn_ck_skin_bad += (uint64_t)bad;
    }
    return 1;
}
/* the strip by this call's mode: returns the indices made */
static int nn_vs2_build(uint8_t *d, const Lit *lc, int cull, u32 sense, VtxN2 *vv, uint16_t *ix, uint64_t cnt[2])
{
    static VtxN2 cv[NN_N] __attribute__((aligned(16)));
    static uint16_t cx[3 * DV_MAX];
    static uint32_t ci[NN_N], cg[NN_N], cs[NN_N];
    static float cq[NN_N][2];
    u32 n = lc->n;
    if (nn_chk == 2) {                             /* the model first, kept, then NEON's */
        nn_vs2_vertices(d, lc, cv, 1);
        memcpy(ci, nn_inm, 4 * n); memcpy(cg, nn_wgt, 4 * n); memcpy(cs, nn_wsl, 4 * n); memcpy(cq, nn_sxy, 8 * n);
    }
    nn_vs2_vertices(d, lc, vv, 0);
    int ni = nn_vs2_tris(d, lc, cull, sense, ix, cnt);
    if (nn_chk) {
        int cn;
        if (nn_chk == 2) {
            for (u32 v = 0; v < n; v++)
                nn_ck_tests += (uint64_t)(((ci[v] ^ nn_inm[v]) >> 31) + (cg[v] != nn_wgt[v]) + (cs[v] != nn_wsl[v]) +
                                          (fb(cq[v][0]) != fb(nn_sxy[v][0]) && !cs[v]) + (fb(cq[v][1]) != fb(nn_sxy[v][1]) && !cs[v]));
            memcpy(nn_inm, ci, 4 * n); memcpy(nn_wgt, cg, 4 * n); memcpy(nn_wsl, cs, 4 * n); memcpy(nn_sxy, cq, 8 * n);
            uint64_t c2[2] = {0, 0};
            cn = nn_vs2_tris(d, lc, cull, sense, cx, c2);
        } else {
            uint64_t c2[2] = {0, 0};
            cn = m2_vs2_build(d, lc, cull, sense, cv, cx, c2);
        }
        nn_ck_strip++;
        if (cn != ni || memcmp(cx, ix, 2 * (size_t)ni)) {
            nn_ck_strip_bad++;
            int a = cn / 3, b = ni / 3;
            nn_ck_tris += (uint64_t)(a > b ? a - b : b - a);
            if (a == b)
                for (int t = 0; t < a; t++) nn_ck_tris += (uint64_t)(memcmp(cx + 3 * t, ix + 3 * t, 6) != 0);
        }
        const u32 *p = (const u32 *)vv, *q = (const u32 *)cv;
        for (u32 i = 0; i < 12 * n; i++) nn_ck_vwords += (uint64_t)(p[i] != q[i]);
    }
    return ni;
}

#endif
/* the pass's packet head (A+D TEX0_1 = mem[71].xy) to the GIF, as the strip loop kicks it first */
void ff12_native2_pass_head(uint8_t *d)
{
    uint8_t ad[32];
    memcpy(ad, qa(d, 30), 16);
    u32 adq[4] = {qa(d, 71)[0], qa(d, 71)[1], 6, ONE};
    memcpy(ad + 16, adq, 16);
#ifndef FF12_NCREC_ONLY
    uint64_t g0 = np_cur ? np_ns() : 0;
    ff12_to_gif(1, ad, 2);
    if (np_cur) np_cur->ns[5] += np_ns() - g0;
#else
    ff12_to_gif(1, ad, 2);
#endif
}
/* the mode-2 vertex shader's uniforms of the pass (the transform with the depth offset in z, the lights, the flag) */
static void lit_uniforms(const Lit *lc, BeNative2 *u)
{
    for (int i = 0; i < 4; i++)
        for (int q = 0; q < 4; q++) u->m[4 * i + q] = lc->M[i][q];
    for (int i = 0; i < 4; i++) u->m[4 * i + 2] += lc->zoff * lc->M[i][3];
    for (int i = 0; i < 6; i++) for (int q = 0; q < 4; q++) u->l[4 * i + q] = lc->L[i][q];
    for (int i = 0; i < 7; i++) for (int q = 0; q < 4; q++) u->k[4 * i + q] = lc->K[i][q];
    u->par[0] = lc->keep ? 1.0f : 0.0f; u->par[1] = cur_rn ? 1.0f : 0.0f; u->par[2] = u->par[3] = 0.0f;
    memset(u->xf, 0, sizeof u->xf);
    memset(u->env, 0, sizeof u->env);
}
void ff12_native2_uniforms(uint8_t *d, BeNative2 *u)
{
    Lit lc;
    lit_init(d, &lc);
    lit_uniforms(&lc, u);
}
#ifndef FF12_NCREC_ONLY
static int cc_chk;                                 /* --cchar 2: this call's passes are compared */
static void m2_lit_vs2(uint8_t *d, int cull)
{
    static VtxN2 vv[NN_N] __attribute__((aligned(16)));   /* (NN_N: --n2neon 2 writes 4 at a time) */
    static uint16_t ix[3 * DV_MAX];
    Lit lc;
    lit_init(d, &lc);
    u32 sense = ilw(d, 0, 1);
    u32 n = lc.n;
    const u32 *tag = qa(d, 31);
    uint64_t prim = (tag[1] >> 15) & 0x7FF;
    ff12_native2_pass_head(d);
    if (n < 3 || n > DV_MAX) return;
    BeNative2 u;
    lit_uniforms(&lc, &u);
    uint64_t cnt[2] = {0, 0};
    int ni;
    if (nn_cur) ni = nn_vs2_build(d, &lc, cull, sense, vv, ix, cnt);
    else ni = m2_vs2_build(d, &lc, cull, sense, vv, ix, cnt);
    vs_tris += cnt[0];
    vs_behind += cnt[1];
    vs_drawn += (uint64_t)(ni / 3);
    if (cc_chk) ff12_cchar_chk_pass(d, vv, (int)n, ix, ni);   /* (--cchar 2: against its prediction) */
    {   /* debug: FF12_N2STAT=1: strip entries against the distinct vertices they use (logged with the call count) */
        static int on = -1;
        static uint32_t stamp[1024], cur;
        if (on < 0) on = getenv("FF12_N2STAT") != NULL;
        if (on) {
            cur++;
            for (u32 v = 0; v < n; v++) {
                u32 pa = (lc.pb + (qa(d, lc.ib + v)[0] & 0xFFFF)) & 0x3FF;
                if (stamp[pa] != cur) { stamp[pa] = cur; n2_uniq++; }
            }
            n2_entries += n;
        }
    }
    if (ni) {
        uint64_t s0 = np_cur ? np_ns() : 0;
        ff12_to_native_vs2((prim & ~7ull) | 3, &u, vv, (int)n, ix, ni); vs_runs++;
        if (np_cur) np_cur->ns[3] += np_ns() - s0;
    }
}

/* ------------------------------------------------------------------ a call */
typedef void (*KickFn)(uint8_t *d, u32 qw);
static void (*run_kick)(uint32_t qw);

/* the direct form's kick of the strip packet: the A+D quadword through the GIF model, the strip straight to the GS's
   primitive intake (as the PATH1 fast path takes such a tag); another shape: the packet kicked */
static void direct_kick(uint8_t *d, u32 at, Direct *dv)
{
    const u32 *t0 = qa(d, at), *t1 = qa(d, at + 2);
    uint64_t lo0 = t0[0] | (uint64_t)t0[1] << 32, hi0 = t0[2] | (uint64_t)t0[3] << 32;
    uint64_t lo1 = t1[0] | (uint64_t)t1[1] << 32, hi1 = t1[2] | (uint64_t)t1[3] << 32;
    if (!dv->ok || (lo0 & 0xFFFF) != 1 || ((lo0 >> 46) & 1) || ((lo0 >> 58) & 3) || (lo0 >> 60) != 1 || (hi0 & 15) != 14 ||
        (lo1 & 0x7FFF) != (uint64_t)dv->n || !((lo1 >> 15) & 1) || !((lo1 >> 46) & 1) || ((lo1 >> 47) & 0x7FF) != dv->prim ||
        ((lo1 >> 58) & 3) || (lo1 >> 60) != 3 || (hi1 & 0xFFF) != 0x512) {
        run_kick(at);
        return;
    }
    uint8_t ad[32];
    memcpy(ad, t0, 16);
    memcpy(ad + 16, qa(d, at + 1), 16);
    gs_gif(1, ad, 2);
    gs_stats[1]++;
    gs_native_tris(dv->prim, 1, dv->gv, dv->n, dv->any_adc ? dv->adc : NULL);
}

/* the whole program from MSCAL 0 (bones: the skinning module) */
static void m2_exec(uint8_t *d, int kind, const R5900VU0 *r, KickFn kick, Direct *dv, int vs)
{
    int bones = kind & 15, cull = kind >> 4;
    Np *P = np_state ? np_get() : NULL;
    np_cur = P;
    uint64_t t0 = P ? np_ns() : 0, t1;
    if (P) { P->calls++; P->bones[bones]++; }
    V1P_SCOPE(V1P_N2SETUP);                        /* (--vif1prof: the phases switch this zone) */
    if (cull) {                                    /* VF18 / VF19 as the caller leaves them */
        for (int l = 0; l < 2; l++) { cull_a[l] = cf(r->vf[18].w[l]); cull_b[l] = cf(r->vf[19].w[l]); }
    }
    nn_init();
    nn_cur = vs == 2 ? nn_mode : 0;                /* (--n2neon: the GPU form with its own shader only) */
    m2_setup(d);
    if (P) { t1 = np_ns(); P->ns[0] += t1 - t0; t0 = t1; }
    for (int pass = 0;; pass++) {
        if (P) { P->passes++; P->sv += ilw(d, 76, 0); P->lv += ilw(d, 76, 3); }
        if (ff12_v1p_act) ff12_v1p_switch(V1P_N2SKIN);
        if (!nn_cur || !nn_skin(d, bones)) m2_skin(d, bones);
        if (P) { t1 = np_ns(); P->ns[1] += t1 - t0; t0 = t1; }
        if (ff12_v1p_act) ff12_v1p_switch(V1P_N2STRIP);
        if (pass) {
            uint64_t k0 = P ? np_ns() : 0;
            kick(d, 0x22);
            if (P) P->ns[4] += np_ns() - k0;
        }
        u32 v1x;
        if (vs) {                                  /* the GPU forms: no packet */
            if (vs == 2) m2_lit_vs2(d, cull);
            else m2_lit_vs(d, cull);
            v1x = qa(d, 71)[0];
        } else {
            v1x = m2_lit(d, dv, cull);
            if (dv) direct_kick(d, (ilw(d, 77, 1) - 2) & 0xFFFF, dv);
            else kick(d, (ilw(d, 77, 1) - 2) & 0xFFFF);
        }
        if (P) { t1 = np_ns(); P->ns[2] += t1 - t0; t0 = t1; }
        if ((int16_t)ilw(d, 0, 0) <= 0 || pass > 8) break;
        /* the second pass: mem[0].x = 0, depth offset mem[0].z, lighting flag mem[1].w, x negated, the next matrices */
        u32 *m0 = qa(d, 0), *m1 = qa(d, 1);
        if (cull) m0[1] = 0;                       /* (the culling loop: the mirrored pass culls the other side) */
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

#endif
/* ------------------------------------------------------------------ options, the check */
int ff12_native2_opt = FF12_DEF_NATIVE2;           /* --native2 (pack_main.c); FF12_NATIVE2 first */
static int mode = -1;                              /* 0 off, 1 packet, 2 direct, 9 check */
static void mode_init(void);
#ifndef FF12_NCREC_ONLY
/* --ncharskip (ff12_cchar.c): for an MSCAL 0 on this image, the bones a vertex if it goes to --cchar's GPU form with
   no culling loop (| 32: the renormalising form), else 0 */
int ff12_native2_cchar_image(const uint8_t *micro, uint64_t img)
{
    mode_init();
    if (mode != 4 || !ff12_gpu_on || !ff12_gpu_native2_ok()) return 0;
    int b = mode2_image(micro, img);
    if (!b || (b & 16) || ((b & 64) && !(b & 128))) return 0;   /* (--n2b4 images: only those --ncut 2 hands to --cchar) */
    if ((b & 32) && !n2rn_on()) return 0;
    return b;
}
#else
int ff12_native2_cchar_image(const uint8_t *micro, uint64_t img) { (void)micro; (void)img; return 0; }
#endif
static void mode_init(void)
{
    if (mode >= 0) return;
    const char *e = getenv("FF12_NATIVE2");
    if (e && !strcmp(e, "check")) mode = 9;
    else if (e) mode = atoi(e);
    else mode = ff12_native2_opt > 0 ? ff12_native2_opt : 0;
    if (mode) LOG("NATIVE2: render mode 2 %s\n", mode == 9 ? "checked against the microcode" : mode == 1 ? "native (packets)" :
                                                              mode == 2 ? "native (direct to the GS)" :
                                                              mode == 3 ? "native (the GPU's vertex shader)" :
                                                              "native (lit and transformed by its own vertex shader)");
}

#ifndef FF12_NCREC_ONLY
typedef struct { u32 at, n; } Kick;
#define KMAX 8
#define KQW 1100
static Kick nk[KMAX], vk[KMAX];
static u32 nkq[KMAX][KQW][4], vkq[KMAX][KQW][4];
static int nnk, nvk, chk_active;
static uint8_t chk_mem[16384], chk_in[16384];
static int chk_bones;
static R5900VU0 chk_regs;
static uint64_t chk_by_cull;
static uint64_t chk_calls, chk_bad_pkt, chk_bad_mem, chk_bad_regs, chk_kick_bad, chk_vtx, chk_by_bones[5];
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
FF12_HOT int ff12_native2_pre(const R5900VU0 *r, const uint8_t *micro, const uint8_t *data, uint64_t img, uint32_t addr)
{
    mode_init();
    if (mode != 9 || addr != 0) return 0;
    int bones = mode2_image(micro, img) & ~64;
    if (!bones || (bones & 32)) return 0;          /* (--n2rn: not checked; the microcode runs) */
    memcpy(chk_mem, data, sizeof chk_mem);
    memcpy(chk_in, data, sizeof chk_in);
    chk_bones = bones;
    chk_regs = *r;
    nnk = nvk = 0;
    m2_exec(chk_mem, bones, &chk_regs, native_rec, NULL, 0);
    chk_by_bones[bones & 15]++;
    chk_by_cull += (uint64_t)(bones >> 4);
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
    static uint64_t bucket;                        /* the totals every 50 frames too (windows of the run) */
    if (chk_calls % 20000 == 0 || hle_frame / 50 != bucket) {
        bucket = hle_frame / 50;
        LOG("NATIVE2 check f%llu: %llu calls (rigid %llu, 2 matrices %llu, 3 %llu, 4 %llu), packets differ %llu, memory differs %llu, "
            "registers differ %llu; vertices %llu\n", (unsigned long long)hle_frame, (unsigned long long)chk_calls,
            (unsigned long long)chk_by_bones[1],
            (unsigned long long)chk_by_bones[2], (unsigned long long)chk_by_bones[3], (unsigned long long)chk_by_bones[4],
            (unsigned long long)chk_bad_pkt,
            (unsigned long long)chk_bad_mem, (unsigned long long)chk_bad_regs, (unsigned long long)chk_vtx);
        LOG("NATIVE2 check: registers differing (calls):");
        for (int i = 1; i < 64; i++)
            if (chk_regmask[i]) LOG(" %s%d %llu", i < 32 ? "vf" : i == 32 ? "acc" : "vi", i < 32 ? i : i == 32 ? 0 : i - 32,
                                    (unsigned long long)chk_regmask[i]);
        LOG("\n");
    }
}

/* the native run: 1 = done (the microcode does not run) */
static uint64_t run_calls, run_by_bones[5];
static uint8_t *run_data;
static Direct run_dv;
static void kick_packet(uint8_t *d, u32 qw) { (void)d; run_kick(qw); }

FF12_HOT int ff12_native2_run(R5900VU0 *r, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr,
                     void (*kick)(uint32_t qw))
{
    mode_init();
    if (mode < 1 || mode > 4) return 0;
    if (addr != 0) return 0;
    int bones = mode2_image(micro, img);
    if (!bones) {
        if (silh_state == 0 || !silh_on()) return 0;
        int sb = silh_image(micro, img);           /* --silh: a light mask's silhouette from the --cchar arena */
        if (!sb) return 0;
        silh_cnt[0]++;
        if (!(mode == 4 && ff12_gpu_on && ff12_gpu_native2_ok())) { silh_cnt[4]++; return 0; }
        const u32 *tag = qa(data, 31);
        if (!ff12_b2_silh_target((tag[1] >> 15) & 0x7FF)) { silh_cnt[2]++; return 0; }
        if (!ff12_cchar_run(data, sb, 0, kick)) { silh_cnt[3]++; return 0; }
        silh_cnt[1]++;
        return 1;
    }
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
    np_img = img;
    int vs = mode == 4 && ff12_gpu_on && ff12_gpu_native2_ok() ? 2 : (mode == 3 || mode == 4) && ff12_gpu_on && ff12_gpu_native_ok();
    if (bones & 128) {                             /* --ncut 2: four matrices - --cchar's GPU form, else the microcode */
        int b = bones & 63;
        int ok = 0;
        if (vs == 2 && (!(b & 32) || n2rn_on())) {
            cur_rn = (b & 32) != 0;
            ok = ff12_cchar_run(data, b & 15, (b & 31) >> 4, kick);
            cur_rn = 0;
        }
        if (ok) { b4_taken++; run_calls++; return 1; }
        b4_left++;
        if (!(bones & 64)) return 0;               /* (no --n2b4: the microcode) */
        bones &= ~128;                             /* (--n2b4's native path) */
    }
    int b4 = bones & 64;                           /* --n2b4: not handed to --cchar */
    bones &= ~64;
    if (b4) b4_calls[(bones & 15) != 4 ? 2 : (bones & 32) ? 1 : 0]++;
    if (bones & 32) {                              /* --n2rn: the GPU form with its own shader only */
        if (vs != 2) { rn_fb++; if (b4) b4_calls[(bones & 15) != 4 ? 2 : 1]--; return 0; }
        rn_calls++;
        bones &= 31;
        cur_rn = 1;
        if (!b4 && ff12_cchar_run(data, bones & 15, bones >> 4, kick)) { cur_rn = 0; run_calls++; run_by_bones[bones & 15]++; return 1; }
        m2_exec(data, bones, r, kick_packet, NULL, vs);
        cur_rn = 0;
        run_calls++;
        run_by_bones[bones & 15]++;
        return 1;
    }
    if (vs == 2 && !b4 && ff12_cchar_run(data, bones & 15, bones >> 4, kick)) {   /* --cchar: drawn from the character arena */
        run_calls++;
        run_by_bones[bones & 15]++;
        return 1;
    }
    cc_chk = vs == 2 && !b4 && ff12_cchar_mode() == 2;
    m2_exec(data, bones, r, kick_packet, mode == 2 && !ff12_gs_fwd ? &run_dv : NULL, vs);   /* (--gsthread 2: packets) */
    cc_chk = 0;
    {   /* debug: FF12_N2POISON=1: the registers the microcode would leave (VF01-31, ACC, VI01-15, MAC, Q, P) set to
           junk - a run whose frames stay the same shows that no later program reads them */
        static int poison = -1;
        if (poison < 0) poison = getenv("FF12_N2POISON") != NULL;
        if (poison) {
            for (int i = 1; i < 32; i++) for (int l = 0; l < 4; l++) r->vf[i].w[l] = 0x7F7FBADDu ^ (u32)(i << 8 | l);
            for (int l = 0; l < 4; l++) r->acc.w[l] = 0xFF7FBADDu;
            for (int i = 1; i < 16; i++) r->vi[i] = 0x3BAD ^ (u32)i;
            r->vi[17] = 0xFF; r->vi[22] = 0x7F7FBADDu; r->vi[23] = 0x7F7FBADDu;
        }
    }
    run_calls++;
    run_by_bones[bones & 15]++;
    if (run_calls % 100000 == 0)
        LOG("NATIVE2: render mode 2 native %llu calls (rigid %llu, 2 matrices %llu, 3 %llu, 4 %llu; --n2b4 images: 4 plain %llu, "
            "4 renormalising %llu, culling renormalising %llu); vertex shader: %llu triangles, "
            "%llu drawn, %llu dropped with a vertex at w <= 0, %llu runs\n", (unsigned long long)run_calls,
            (unsigned long long)run_by_bones[1], (unsigned long long)run_by_bones[2], (unsigned long long)run_by_bones[3],
            (unsigned long long)run_by_bones[4], (unsigned long long)b4_calls[0], (unsigned long long)b4_calls[1],
            (unsigned long long)b4_calls[2],
            (unsigned long long)vs_tris, (unsigned long long)vs_drawn, (unsigned long long)vs_behind,
            (unsigned long long)vs_runs);
    if (run_calls % 100000 == 0)
        LOG("NATIVE2: image table misses (module hashes computed) %llu\n", (unsigned long long)img_miss);
    if (run_calls % 100000 == 0 && n2_entries)
        LOG("NATIVE2: strip entries %llu, distinct vertices %llu (FF12_N2STAT)\n", (unsigned long long)n2_entries,
            (unsigned long long)n2_uniq);
    return 1;
}
#else
/* (the Vita: render mode 2 is drawn from the character records, ff12_cchar.c; an MSCAL of one of its images runs the
   translated program) */
FF12_HOT int ff12_native2_pre(const R5900VU0 *r, const uint8_t *micro, const uint8_t *data, uint64_t img, uint32_t addr)
{ (void)r; (void)micro; (void)data; (void)img; (void)addr; mode_init(); return 0; }
void ff12_native2_kick(const uint8_t *data, uint32_t qw) { (void)data; (void)qw; }
void ff12_native2_post(const R5900VU0 *r, const uint8_t *data) { (void)r; (void)data; }
FF12_HOT int ff12_native2_run(R5900VU0 *r, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr,
                     void (*kick)(uint32_t qw))
{ (void)r; (void)micro; (void)data; (void)img; (void)addr; (void)kick; return 0; }
#endif
