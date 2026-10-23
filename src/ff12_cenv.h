/* ff12_cenv.h - option C, stage C2-lite (--cenv N, default 0): the environment's plain meshes drawn from geometry
 * cached once per area (src/ff12_cenv.c; RENDERER_C.md section 3, "C2-lite").
 *
 * The environment's draw (fn_002694f8, the map object's +0xf8) still builds its packets: the game's cull, pass lists,
 * texture binds, GS state and VU constants are its own (and its side effects and back-edges stay as they are). What
 * changes is the mesh: a plain item (mesh +0x30 = 0, VU1 entry 0xf0 = the render mode 1 header f66ab@118) ends with a
 * DMA REF of its mesh record's VIF stream (STCYCL, UNPACKs of the batch header / colour / position / ST, MSCNT per
 * batch). With --cenv 1 the game's thread (hle_pack_gfx, inside the env draw) keeps that REF and its data from the
 * graphics threads: it decodes the mesh once (an id, vertex room in a GPU-resident arena), sends a DEFINE record the
 * first time, then per item a DRAW record. The VIF1 side takes the record where the REF's VIF codes would have run:
 * the native vertex shader's uniforms are the VU1 registers the header left (exactly what ff12_native.c's run_vs reads
 * at each batch's MSCNT), the batches whose transform is degenerate are left out as run_vs leaves them, the VIF / VU
 * state the MSCNTs leave is set (STCYCL, TOP / TOPS / DBF, VI01), and the item goes to B2's batching as a record of
 * kind 3 (the B2 key and XYOFFSET / Z scale from the register shadow) that names cached batches instead of carrying
 * vertices. The GS side draws it from the arena (u32 indices) in the same open scene, in chain order.
 * Anything else stays as it was (the REF goes on): special meshes, other VU1 entries, a mesh this path cannot decode.
 * Fallbacks on the VIF1 side (counted): the native path not taken (FF12_NATIVE / --nativevs / GPU), VIF MODE set,
 * --b2 off (the batches' strips go to ff12_to_native_m1 one by one, as run_vs sends them), a CTXT / TME / ABE / FST
 * that differs between strips under PRMODECONT 1 (likewise).
 *
 * --cenv 2 (host, check; the L1 gate): the records are made and predicted on the VIF1 side, but the REF goes on as
 * before; each predicted strip (PRIM, uniforms, vertices) is compared with the call run_vs makes, and the VIF / VU
 * state after the mesh with the prediction (counted, the first differences logged).
 * --cenvmb N: the arena (default 4 MB; the same room for the VIF1 side's copies). Full: every id is dropped (RESET).
 * A map load (fn_0026a920, or the map object's tables changing) and any mesh found changed by the rotating whole-data
 * check also drop every id: a new area is loaded over the old one's addresses. The Vita draws the arena with u32
 * indices through a vertex program whose stream is indexed by 32 bits (INDEX_16BIT keeps the low 16 bits only). */
#ifndef FF12_CENV_H
#define FF12_CENV_H

#include <stdint.h>
#include "ff12_gpu_be.h"

extern int ff12_cenv_opt;                          /* --cenv N (pack_main.c); -1: host FF12_CENV */
extern int ff12_cenv_mb;                           /* --cenvmb N */
int ff12_cenv_mode(void);                          /* 0 off, 1 on, 2 check */

#define CENV_MAX_ID 8192                           /* ids between two RESETs */
#define CENV_MAX_BATCH 256                         /* VU1 batches (MSCNTs) of one mesh */

/* records: the game's thread -> the VIF1 side (in the DMA order: a ring-1 record on the Vita's threads) */
enum { CR_DEFINE = 1, CR_DRAW, CR_RESET };
typedef struct {
    uint32_t kind, id;
    uint32_t addr, qwc;                            /* the mesh's VIF stream (the REF's address and quadwords) */
    uint32_t voff, nv, ni, nb, ns;                 /* DEFINE: arena vertex offset, vertices, indices, batches, strips */
    uint32_t flags;                                /* CF_* */
    uint16_t cl, wl;                               /* the STCYCL the stream leaves */
    uint32_t pad;
} CenvRec;                                         /* 48 bytes; DEFINE: then CenvBatch[nb], CenvStrip[ns], VtxN[nv],
                                                      uint16_t idx[ni] (mesh-local vertex numbers), padded to 16 */
enum { CF_ATTR_SAME = 1 };                         /* every strip has the same CTXT / FST / ABE / TME */
typedef struct {
    uint32_t i0, ni;                               /* its triangles: indices [i0, i0 + ni) of the mesh's */
    uint16_t v0, nv, s0, ns;                       /* its vertices [v0, v0 + nv), strips [s0, s0 + ns) */
    float pick[3][4];                              /* positions 0, n / 2, n - 1 (run_vs's degenerate test) */
    float ext[4];                                  /* S min, S max, T min, T max (Q = 1 everywhere) */
} CenvBatch;                                       /* 80 bytes */
typedef struct { uint16_t nloop, prim; } CenvStrip;
static inline uint32_t cenv_def_bytes(uint32_t nb, uint32_t ns, uint32_t nv, uint32_t ni)
{
    return (uint32_t)((sizeof(CenvRec) + nb * sizeof(CenvBatch) + ns * sizeof(CenvStrip) + nv * sizeof(VtxN) + 2u * ni +
                       15u) & ~15u);
}

/* the game's thread (pack_main.c) */
void ff12_cenv_enter(uint32_t obj, uint32_t pass); /* the env draw begins (its pass list read) */
void ff12_cenv_leave(void);
void ff12_cenv_mapload(uint32_t obj);              /* fn_0026a920 ran (a map loaded): every id dropped */
int ff12_cenv_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n);   /* hle_pack_gfx: 1 = taken */
void ff12_cenv_emit(const void *rec, uint32_t nb);   /* pack_main.c: to the VIF1 side, in order */
int ff12_gfxq_cenv(const void *rec, uint32_t nb) __attribute__((weak));   /* vita/ff12_gfxq.c: ring 1 */

/* the VIF1 side */
void ff12_cenv_do(const void *rec, uint32_t nb, uint64_t frame);   /* pack_main.c: a record (the vblank checked) */
void ff12_vif1_cenv(const CenvRec *r);             /* ff12_vif1.c: DRAW with the VIF / VU state; else ff12_cenv_vif */
void ff12_cenv_vif(const CenvRec *r);              /* ff12_cenv.c: DEFINE / RESET (kept, handed on to the GS side) */
typedef struct {                                   /* a mesh as the VIF1 side keeps it */
    uint32_t addr, qwc, nv, ni, nb, ns, flags;
    uint16_t cl, wl;
    const CenvBatch *b;
    const CenvStrip *s;
    const VtxN *v;
} CenvMesh;
const CenvMesh *ff12_cenv_mesh(uint32_t id);
/* the item's batches as runs of batches drawn (degenerate ones left out) */
typedef struct { uint16_t id, b0, nb, pad; } CenvRef;
int ff12_b2_cenv(const BeNative *u, const CenvRef *ref, int nref, uint32_t nv, uint32_t ni, uint64_t prim,
                 uint64_t last_prim, const float ext[4]);   /* ff12_b2.c: 1 = batched (kind 3) */
int ff12_b2_prmodecont(void);                      /* ff12_b2.c: the shadow's PRMODECONT */
/* --cenv 2: the predicted strips, compared in ff12_to_native_m1 (pack_main.c) */
extern int ff12_cenv_chk_n;
void ff12_cenv_chk_m1(uint64_t prim, const BeNative *u, const VtxN *v, int nv);
void ff12_cenv_chk_gfx(const uint8_t *tag, uint32_t n);   /* ff12_gfx_do after a VIF1 tag / data: the mesh's end */
void ff12_vif1_cenv_chk_end(void);                 /* ff12_vif1.c: the VIF / VU state now against the prediction */
void ff12_cenv_stats(void);                        /* a line every 600 vblanks (the VIF1 side's counters) */
extern uint64_t ff12_cenv_cnt[16];                 /* the VIF1 side's counters (CC_*) */
enum { CC_DRAW, CC_ITEMS_B2, CC_ITEMS_STRIP, CC_BATCH, CC_DEGEN, CC_FB_NATIVE, CC_FB_MODE, CC_FB_ATTR, CC_FB_B2,
       CC_NOMESH, CC_DEFINE, CC_RESET, CC_CHK_OK, CC_CHK_BAD, CC_CHK_MISS, CC_CHK_STATE_BAD };

/* the GS side (ff12_gpu.c): a DEFINE / RESET record made by the VIF1 side (CenvGsDef below) */
typedef struct {
    uint32_t kind, id, voff, nv, ni, nb, pad[2];   /* CR_DEFINE: then uint32_t range[nb][2] (i0, ni), VtxN[nv],
                                                      uint16_t idx[ni] (mesh-local), padded to 16 */
} CenvGsDef;
void ff12_gpu_cenv_rec(const void *rec);
void ff12_gsq_cenv(const void *rec, uint32_t nb) __attribute__((weak));   /* vita/ff12_gfxq.c: ring 2 */

#endif
