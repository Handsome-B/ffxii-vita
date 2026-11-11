/* ff12_b2.h - path B, step B2 (src/ff12_b2.c): render mode 1 (f66ab@0x118, --nativevs 1) drawn from the VIF1 side's
 * own records, not through the GS model's per-call intake. Off unless --b2 N (host FF12_B2=N); 0 is today's path.
 *
 * The VIF1 side keeps a register shadow of every GIF packet it hands on (PATH1 kicks, DIRECT, PATH3: the GS model's
 * GIF semantics, as B1's B side) and batches render mode 1's calls itself: the batch key from the shadow (key_of /
 * key_norm), the native uniforms (XYOFFSET / Z scale from the shadow), the batch's vertices and indices, the S/T
 * extents and the soft boundaries of a two-pass batch (raw key changes under an equal normalised key) - everything
 * ff12_gpu_native_tris would have built on the GS side. A batch is one record to the GS side (B2Hdr below), drawn there
 * by ff12_gpu_b2_native as the GS model takes a native call: it joins the queued batch where the GS model's per-call
 * test would let it (key, uniforms, room), else that batch is drawn first; it stays queued like any batch (the GS
 * model's own flushes - CLUT loads, uploads, other draws - end it).
 * A batch ends where the GS model's would (key, uniforms, room) and at a barrier: GS traffic that draws, transfers,
 * loads a CLUT the batch may use, writes PRIM or a register outside the pure state set, a native call that is not
 * render mode 1, the vblank block, the present. Register-only packets between the calls go on to the GS model at once
 * (the record carries its own state). */
#ifndef FF12_B2_H
#define FF12_B2_H

#include <stdint.h>
#include "ff12_gpu_be.h"

extern int ff12_b2_opt;                            /* --b2 N (pack_main.c); -1: host FF12_B2 */
extern int ff12_fog;                               /* --fog N (ff12_b2.c; FF12_DEF_FOG): GS fogging (PRIM.FGE) drawn */
extern int ff12_b2_live;                           /* 1: the hooks below are on (the VIF1 side) */
int ff12_b2_init(void);                            /* reads the option once; 1: on */

/* the VIF1 side (pack_main.c's ff12_to_*, before the GS model / the GS thread gets the same traffic) */
void ff12_b2_gif(int path, const uint8_t *d, uint32_t nq);
void ff12_b2_path1(const uint8_t *vu1mem, uint32_t qw);
void ff12_b2_native_other(uint64_t prim);          /* a native call that is not render mode 1's: a barrier */
void ff12_b2_sync(void);                           /* the queued batch to the GS side now (vblank, present, ...) */
/* render mode 1's strip (ff12_native.c run_vs): 1 = taken (batched here), 0 = the caller hands it on as before */
int ff12_b2_m1(uint64_t prim, const BeNative *u, const VtxN *v, int nv);
int ff12_b2_m1_ix(uint64_t prim, const BeNative *u, const VtxN *v, int nv, const uint16_t *ix, int ni, const float ext[4]);   /* (--litfast 2) */
/* render mode 2's pass (ff12_native2.c's vertex shader form, --native2 4; --b2 2): 1 = taken, 0 = hand it on */
int ff12_b2_m2(uint64_t prim, const BeNative2 *u, const VtxN2 *v, int nv, const uint16_t *idx, int ni);
void ff12_b2_report(void);

/* a batch record: B2Hdr, nsoft B2Soft, nv VtxN, ni uint16_t indices (the whole padded to 16 bytes) */
typedef struct {
    uint64_t frame, zbuf, test, alpha, scissor, fba, pabe, colclamp, tex0, clamp, texa;   /* the last call's context */
    uint64_t r0[11];                               /* the first call's (the same fields; differs only across soft
                                                      boundaries: raw key changes under an equal normalised key) */
    uint64_t last_prim;                            /* PRIM as the last call wrote it (gs_regs.prim after the batch) */
    uint32_t prim_bits;                            /* the calls' TME / ABE / FST (attr & (16 | 64 | 256)); FGE (32) with --fog */
    uint32_t nv, ni, ntri, nsoft, ncalls;
    float ext[4];                                  /* the last segment's S/Q T/Q extents (s0 s1 t0 t1; TME only) */
    uint32_t kind, pad[3];                         /* 1 render mode 1 (u, VtxN), 2 render mode 2 (u2, VtxN2) */
    uint32_t tf, tf0, tpad[2];                     /* --texfilt: the last / first call's TEX1 class (ff12_tf_class);
                                                      tpad: --fog's FOGCOL (RGB) and FOG register (F) when prim_bits has FGE */
    BeNative u;                                    /* the uniforms, XYOFFSET / Z scale filled */
    BeNative2 u2;
} B2Hdr;
typedef struct { uint32_t v, i; float ext[4]; } B2Soft;   /* a soft boundary: the segment before it ends at vertex v,
                                                              index i; that segment's extents */
static inline uint32_t b2_vtx_bytes(uint32_t kind) { return kind == 2 ? (uint32_t)sizeof(VtxN2) : (uint32_t)sizeof(VtxN); }
static inline uint32_t b2_rec_bytes(uint32_t kind, uint32_t nsoft, uint32_t nv, uint32_t ni)
{
    return (uint32_t)((sizeof(B2Hdr) + nsoft * sizeof(B2Soft) + nv * b2_vtx_bytes(kind) + 2u * ni + 15u) & ~15u);
}

/* the GS side */
extern uint32_t ff12_gs_ev;                        /* ff12_gpu.c: bumped by every GS-side entry but B2 records */
void gs_b2_native(const void *rec);                /* ff12_gs.c: PRIM / vertex queue as the calls leave them, then: */
void ff12_gpu_b2_native(const B2Hdr *h, const B2Soft *s, const void *v, const uint16_t *idx);   /* ff12_gpu.c */
void ff12_gsq_b2(const void *rec, uint32_t nb) __attribute__((weak));   /* vita/ff12_gfxq.c (--gsthread 2) */
/* --vif1fast: room for a record of nb bytes in the GS ring, written there by the caller, then ff12_gsq_b2_end (nothing
   else goes into the ring in between) */
void *ff12_gsq_b2_begin(uint32_t nb) __attribute__((weak));
void ff12_gsq_b2_end(void) __attribute__((weak));

#endif
