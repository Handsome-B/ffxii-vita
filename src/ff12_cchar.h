/* ff12_cchar.h - option C, stage C4 M1 (--cchar N, default 0): the characters' mesh chunks (render mode 2, the 14 VU1
 * images entered at MSCAL 0; work/NATIVE_MODE2.md) decoded once into a GPU arena and skinned on the GPU
 * (src/ff12_cchar.c; RENDERER_C.md section 3, C4).
 *
 * The character builder (fn_0019e198) still runs and its packets still reach the VIF1 side: per chunk the batch's
 * VU 75-77, the bone matrices REF'd to the palette, then the chunk's vertex block REF'd from the model's @FDM (STCYCL 4/1,
 * UNPACKs of positions, normals, bone slots, weights; STCYCL 1/1, the colour, UV and index tables) and MSCALF 0. With
 * --cchar 1 the VIF1 side still unpacks the chunk (M1), but at the MSCAL the native2 GPU form's work - setup's tables,
 * the skinning, the box / culling tests and the vertices to the GS side - is replaced:
 *   - the chunk is named by the REF that brought it (ff12_gfx_do notes each VIF1 REF tag; its data must start with
 *     STCYCL 4/1 + an UNPACK V3/V4-32, arrive whole, and nothing may unpack or start a program between it and the
 *     MSCAL), its quadwords, a 16-quadword sample hash of its data, the VIF MASK, and VU 75 / 76;
 *   - decoded once from VU1 memory (before setup: the inputs native2 reads) into VtxC vertices - unwelded per index
 *     entry's (position, colour, UV) - and triangles (v - 2, v - 1, v) where the entry's ADC bit 15 is clear, put in a
 *     GPU arena (a CR_CDEF record to the GS side; ids dropped together by CR_CRESET when the arena or the ids are full);
 *   - per pass a B2 record of kind 4 (the key from B2's register shadow, native2's BeNative2 uniforms, and the sub-draw:
 *     chunk id, the pass's palette - the matrices at VU 77.z (+ 4 * 77.w in the mirrored pass), clamped - the x scale
 *     1 / -1 and the matrices a vertex); the GS side draws it from the arena with the character vertex shader
 *     (render mode 2's with the skinning in front), u32 indices, a palette uniform per sub-draw.
 * Exactness of the triangles: native2 leaves out triangles with a vertex outside the screen box (mem 28) or at w <= 0;
 * the GPU would clip them instead. Per pass a conservative bound - for each bone slot the 7 linear tests (0 < x < box,
 * 0 < y < box, 0 < z < box, w > 0, with margins) over the model-space box of the vertices that use the slot, through
 * the slot's matrix and the transform; weights checked at decode to be a convex combination - proves no vertex is
 * outside; else the whole call takes native2's CPU path (counted). The images with back-face culling (L2) take it too.
 * The vertices: positions, normals, S T as the VU reads them; colours 0..255 (the GPU's c / 255 against the VU's
 * itof * 1/255: float-level differences, as native2 --native2 4 has against 3).
 * VU1 memory afterwards: setup's scalar writes (mem 0-2) and the mirrored pass's (mem 0, 1, 77.z) are made; the colour
 * and UV tables are left unconverted and the skinned outputs are not written (each call unpacks its own chunk).
 * Fallbacks (counted, the call goes on as native2's): no chunk key, a chunk this path cannot decode (index offsets out
 * of range, more than 8 matrices (12 with --ncut 2), weights not convex, ...), the bound, L2 images, no B2 (--b2 2) / no character shader.
 *
 * --cchar 2 (host, check): everything is decoded and bounded, native2's CPU path runs and each pass's drawn triangles
 * and vertices are compared with the prediction (the triangles as unwelded vertex triples: equal when the bound held;
 * the vertices skinned on the CPU in float against native2's: position, normal, colour, S T).
 * --ccharmb N: the arena (default 2 MB).
 * --ncut 1 (default 0; host FF12_NCUT=1; branch ncut, work/ncut/NCUT.md): a pass whose bound fails is tested the other way
 * too - when for one of the 7 planes the largest value over the chunk (the same slot boxes) is below 0, every vertex is
 * at w <= 0 or outside the box, native2 drops every triangle, and the pass draws nothing (its packet head still goes to
 * the GIF; --ncharskip skips its unpack). Cutscenes build characters far off screen every frame (golden 5 hallway: 142
 * of 336 chunk calls a frame); they took native2's CPU skinning and strip loop to draw nothing. --cchar 2 checks it
 * ("all-out passes native2 drew nothing / DREW").
 * --ncut 2 (bit): render mode 2's FOUR-matrix skinning images (the high-detail cutscene models; module hashes from
 * branch vu1fx) drawn here too: VtxC keeps 4 slots (bi[3]) and 3 weights, the shader weighs the 4th by 1 - the others;
 * calls this path does not take run the microcode translated, as before. Bit 2 also lets a chunk name up to 12
 * palette matrices (BE_CHAR_MAXMAT, the shader's u_bpal[48]; was 8). --ncut 3 = both. */
#ifndef FF12_CCHAR_H
#define FF12_CCHAR_H

#include <stdint.h>
#include "ff12_gpu_be.h"

extern int ff12_cchar_opt;                         /* --cchar N (pack_main.c); -1: host FF12_CCHAR */
extern int ff12_cchar_mb;                          /* --ccharmb N */
int ff12_cchar_mode(void);                         /* 0 off, 1 on, 2 check */

#define CCHAR_MAX_ID 2048                          /* chunk ids between two resets (golden 5: 958 at most) */

/* the VIF1 side */
void ff12_cchar_tag(const uint8_t *tag);           /* ff12_gfx_do: a VIF1 DMA tag (after its VIF codes ran) */
void ff12_cchar_data_pre(const uint8_t *data, uint32_t n);   /* ff12_gfx_do: VIF1 data, before / after it ran */
void ff12_cchar_data_post(void);
int ff12_cchar_data_wants(const uint8_t *data, uint32_t n);   /* --cchar3b: data_pre would read the VIF state */
/* --vif1cut 32 (ff12_cchar3.h): the calls made only when they do something - data_pre with a REF pending (else it
   only clears the candidate), data_post with a candidate (else it returns), data_wants with a REF pending */
extern int ff12_cchar_rp, ff12_cchar_rc;           /* (ff12_cchar.c's r_pend, r_cand) */
static inline void ff12_cchar_data_pre_g(int g, const uint8_t *data, uint32_t n)
{
    if (!g || ff12_cchar_rp) ff12_cchar_data_pre(data, n); else ff12_cchar_rc = 0;
}
static inline void ff12_cchar_data_post_g(int g) { if (!g || ff12_cchar_rc) ff12_cchar_data_post(); }
static inline int ff12_cchar_data_wants_g(int g, const uint8_t *data, uint32_t n)
{
    return (!g || ff12_cchar_rp) ? ff12_cchar_data_wants(data, n) : 0;
}
/* ff12_native2.c, render mode 2's MSCAL 0 in the GPU form with its own shader: 1 = drawn here (the call is done) */
int ff12_cchar_run(uint8_t *d, int bones, int cull, void (*kick)(uint32_t qw));
/* --cchar 2: native2's pass (its strip vertices vv[n], drawn triangles ix[ni]) against the prediction */
void ff12_cchar_chk_pass(const uint8_t *d, const VtxN2 *vv, int n, const uint16_t *ix, int ni);
void ff12_cchar_stats(void);                       /* a line every 600 vblanks */
/* ff12_native2.c's pieces of its GPU form (the same uniforms and packet head as native2's own pass) */
void ff12_native2_setup_head(uint8_t *d);          /* setup without the tables (mem 0-2) */
void ff12_native2_pass_head(uint8_t *d);           /* the packet head's A+D (TEX0_1 = mem 71) to the GIF */
void ff12_native2_uniforms(uint8_t *d, BeNative2 *u);
uint32_t ff12_vif1_mask(int *mode);                /* ff12_vif1.c: MASK (and MODE) */

/* records to the GS side (through ff12_gsq_cenv / ff12_gpu_cenv_rec, kinds after ff12_cenv.h's) */
enum { CR_CDEF = 16, CR_CRESET };
typedef struct {
    uint32_t kind, id, voff, nv, ni, pad[3];       /* CR_CDEF: then VtxC[nv], uint16_t idx[ni] (chunk-local), padded */
} CcGsDef;
static inline uint32_t cc_def_bytes(uint32_t nv, uint32_t ni)
{
    return (uint32_t)((sizeof(CcGsDef) + nv * sizeof(VtxC) + 2u * ni + 15u) & ~15u);
}
void ff12_gpu_cchar_rec(const void *rec);          /* ff12_gpu.c */
int ff12_gpu_char_ok(void);                        /* ff12_gpu.c: the GPU path and the character shader are there */

/* a B2 record of kind 4 (ff12_b2.c -> ff12_gpu.c): B2Hdr (u2: the uniforms; pad[0] sub-draws, pad[1] palette floats),
   then CcSub[pad[0]], float pal[pad[1]] */
typedef struct { uint32_t id, nmat, pal, ni; float skin[4], clip[4]; } CcSub;   /* pal: its first float in the record's; clip:
                                                                                   BeCharSub.clip */
int ff12_b2_silh_target(uint64_t prim);           /* ff12_b2.c (--silh): the call draws a light mask's silhouette */
void ff12_silh_stats(void);                        /* ff12_native2.c (--silh) */
extern int ff12_n2rn_opt;                          /* --n2rn N (pack_main.c); -1: host FF12_N2RN */
extern int ff12_silh_opt;                          /* --silh N (pack_main.c); -1: host FF12_SILH */
int ff12_b2_char_ok(void);                         /* ff12_b2.c: kind 4 can be made (--b2 2, the GPU, the shader) */
void ff12_b2_char(uint64_t prim, const BeNative2 *u, uint32_t id, const float *pal, int nmat, const float skin[4],
                  uint32_t nv, uint32_t ni, const float ext[4], uint32_t ntex, const float clip[4]);   /* clip: BeCharSub.clip
                                                                                                         (NULL: off) */

/* --nchar 3 (agent chars, work/chars/CHARS.md): the character builder's output as a draw record per object, no VIF
 * replay. The native builder (ff12_nchar.c) emits CR_NCOBJ instead of the chain: the object's state as VIF words (the
 * lights / constants packet, texture uploads not made native, the skin group and material headers: run as a stream,
 * so VU1 and GS state stay exact) and per batch an NI_BAT - VU 75-77, the mesh chunk (EE address, quadwords, the game
 * thread's fingerprint of its bytes), the skin / strip microcode chains, the bone matrices as indices into the record's
 * palette (NI_PAL). The VIF1 side (ff12_cchar.c) writes VU 75-77, uploads the chains into micro memory only when it
 * does not hold them, makes the MSCAL's VIF bookkeeping, and draws the chunk from the GPU arena (decoded once from its
 * bytes: an NI_DEF the first time the game thread sees them) with the record's palette: no UNPACK, no MPG compare, no
 * VIF parsing of the batch, no store replay. Every pass is skinned on the GPU (agent ncgpu, work/ncgpu/NCGPU.md): up to
 * BE_CHAR_MAXMAT (24) palette matrices a chunk, render mode 2's strip-loop drop rule (a triangle with a corner outside
 * the screen box or at w <= 0) in the shader when the bound cannot rule such a vertex out (BeCharSub.clip), the culling
 * loop's back faces by the sub-draw's cull; there is no CPU skinning path. */
enum { CR_NCOBJ = 74, CR_NDEF = 75 };   /* (CR_NDEF: lane NREC's placeholder of a deferred CR_NCOBJ build, ff12_nchar.c) */
/* FF12_NCREC_ONLY (the Vita): characters go as these records only - the builder's chain (--nchar 1), --cchar3b's kick
   compaction and record, --cchar3's store / replay for the builder, M1's chunk REF hooks and native2's render mode 2
   CPU paths are not built; the host keeps them (the exact reference, the check modes) */
#include "ff12_defaults.h"                          /* (FF12_NCREC_ONLY is defined there) */
typedef struct { uint32_t kind, nb, nit, flags; } NcHdr;
typedef struct { uint32_t t, n, a, b; } NcIt;      /* an item: then its payload, padded to 16 bytes */
enum { NI_WORDS = 1, NI_NTEX, NI_PAL, NI_DEF, NI_BAT, NI_MPG, NI_VU, NI_AD };
/* NI_WORDS n VIF words, a: their EE source (0: none) - run as one stream with the words around them
   NI_NTEX  n NtPair (16 bytes: TEX0, id + 1) - the object's native textures (--nchartex)
   NI_PAL   n matrices (64 bytes each) appended to the record's palette
   NI_DEF   a mesh chunk's bytes: n quadwords, a its EE address, b its fingerprint
   NI_BAT   NcBat, then n uint16 palette indices (np x nm, padded)
   NI_MPG   a REF of static microcode (only NOP / MPG codes: the setup module the builder sends first): a its EE
            address, n quadwords; uploaded when micro memory does not hold it already
   NI_VU    STCYCL a (CL | WL << 8, CL == WL) + UNPACK V4-32 n quadwords to VU address b (no mask, no TOPS): the n
            quadwords - the skin group / material headers' VU 65-66 / 70-71
   NI_AD    DIRECT n quadwords (a PACKED A+D GIF packet: TEST, ALPHA, CLAMP, TEXFLUSH): the n quadwords to the GIF */
typedef struct {
    uint32_t vu[12];                               /* VU 75, 76, 77 */
    uint32_t addr, qwc, fp, ver;                   /* the mesh chunk's REF; its fingerprint (sampled lines) and version */
    uint32_t sk, stp, msc, kind;                   /* the skin / strip chains (8-byte DMA tags in RAM, 0: none); MSCALF
                                                      0 sent; the game thread's render-mode-2 kind of (sk, stp) */
} NcBat;
/* a mesh chunk's fingerprint (both threads): four 64-byte lines spread over its bytes, and its size */
static inline uint32_t nc_fp(const uint8_t *p, uint32_t qwc)
{
    uint32_t nb = 16u * qwc, step = nb > 64 ? ((nb - 64) / 3) & ~63u : 0;
    uint64_t h = 0xCBF29CE484222325ull ^ qwc;
    for (int k = 0; k < 4; k++) {
        const uint8_t *l = p + (uint32_t)k * step;
        for (int i = 0; i < 64 && (uint32_t)k * step + (uint32_t)i + 8 <= nb; i += 8) {
            uint64_t v;
            __builtin_memcpy(&v, l + i, 8);
            h = (h ^ v) * 0x100000001B3ull;
            h ^= h >> 29;
        }
    }
    return (uint32_t)(h ^ (h >> 32));
}
int ff12_ncobj_rec(const void *rec, uint32_t nb, uint64_t frame);   /* ff12_cchar.c, the VIF1 side: 1 = one of these */
extern volatile uint32_t ff12_ncobj_vep;           /* the VIF1 side's arena resets (the game thread's table follows) */
int ff12_native2_kind(const uint8_t *micro, int setup);   /* ff12_native2.c: render mode 2's modules in this micro memory:
                                                      bones | 16 culling | 32 renormalising; 0 none (setup: check the
                                                      setup module too) */
void ff12_ncobj_stats(void);

#endif
