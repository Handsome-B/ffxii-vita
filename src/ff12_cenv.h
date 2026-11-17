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
extern int ff12_dmaoff;                            /* --dmaoff N (pack_main.c; 1: the game thread's DMA-kick work cheaper) */
int ff12_cenv_mode(void);                          /* 0 off, 1 on, 2 check */

#define CENV_MAX_ID 8192                           /* ids between two RESETs */
#define CENV_MAX_BATCH 256                         /* VU1 batches (MSCNTs) of one mesh */

/* --cenvn N (default 0; host FF12_CENVN; needs --cenv 1): the environment's textures native. Each drawn item's texture
 * (the descriptor the builder picks: texture table [obj + 0x110] + 96 * (item +0x04, or its animation frame), the
 * variant item +0x1d selecting the CLUT) is decoded once per area from its EE descriptor (PSM / size / pixels / CLUT,
 * fn_0026c7b0's reading of it) into a GPU texture (a CR_TEXDEF record; a CLUT that changes - the animated ones - is
 * sent again alone). The item's DRAW record names it (pad = id + 1); B2's kind 3 carries it in its key and the GS side
 * binds it instead of looking the GS model's texture up. With 1 the bind fn_0026c7b0 still runs and its packets stay in
 * the chain (its GS slot allocator, its TEX0 / TEX1 block, every side effect, the packet use, the kicks and the DMA
 * lengths as they were: a replay stays in step), but hle_pack_gfx drops them on the way to the VIF1 side - the pixel and
 * CLUT IMAGE uploads (the builder writes its chunk in the scratchpad and the kick copies it to a RAM buffer, so they are
 * known by their content, in order) - for every (descriptor, variant) whose items in this env draw are all native.
 * Anything else keeps its upload and the GS model's texture (counted): special meshes, other VU1 entries, meshes this
 * path cannot decode, PSMs other than CT32 / CT24 / CT16 / T8 / T4, a texture whose uploaded size is not TEX0's (a T4
 * 256 x 257 of 256 x 512 samples past its rows with REPEAT: GS memory's other data). 2 (host, check): the textures are
 * defined and named, nothing is cut, and the GS side compares each one (once per area and CLUT) with what the GS model
 * decodes for the same draw (texels and palette). */
extern int ff12_cenvn_opt;                         /* --cenvn N (pack_main.c); -1: host FF12_CENVN */
int ff12_cenvn_mode(void);                         /* 0 off, 1 on, 2 check */
#define CENV_MAX_TEX 4096                          /* texture ids between two RESETs */
#define CENV_NTEX_CHECK 0x80000000u                /* DRAW pad / B2 ntex: --cenvn 2 (compare, draw the GS model's) */
int ff12_cenv_bind_begin(uint32_t desc, uint32_t var, uint32_t ctx, uint32_t *wp);   /* the bind hook: 1 = cut */
void ff12_cenv_bind_end(uint32_t ctx, uint32_t wp);

/* records: the game's thread -> the VIF1 side (in the DMA order: a ring-1 record on the Vita's threads) */
enum { CR_DEFINE = 1, CR_DRAW, CR_RESET, CR_TEXDEF };
typedef struct {                                   /* CR_TEXDEF (both sides): then pixels[pbytes], clut[cbytes], pad 16 */
    uint32_t kind, id, psm, cpsm, w, h, tw, th, pbytes, cbytes, flags, pad;
} CenvTexDef;                                      /* 48 bytes; w x h the data (linear, the IMAGE transfer's), tw x th
                                                      = 1 << TEX0.TW / TH; T8 CLUT 16 x 16, T4 8 x 2 (CT32 or CT16) */
enum { CTF_CLUT = 1 };                             /* only the CLUT (pbytes 0): the texture keeps its texels */
static inline uint32_t cenv_tex_bytes(uint32_t pb, uint32_t cb) { return (uint32_t)((sizeof(CenvTexDef) + pb + cb + 15u) & ~15u); }
typedef struct {
    uint32_t kind, id;
    uint32_t addr, qwc;                            /* the mesh's VIF stream (the REF's address and quadwords) */
    uint32_t voff, nv, ni, nb, ns;                 /* DEFINE: arena vertex offset, vertices, indices, batches, strips */
    uint32_t flags;                                /* CF_* */
    uint16_t cl, wl;                               /* the STCYCL the stream leaves */
    uint32_t pad;                                  /* DRAW: --cenvn's texture id + 1 (0: the GS model's texture) */
} CenvRec;                                        /* 48 bytes; DEFINE: then CenvBatch[nb], CenvStrip[ns], VtxN[nv],
                                                      uint16_t idx[ni] (mesh-local vertex numbers), padded to 16 */
enum { CF_ATTR_SAME = 1 };                         /* every strip has the same CTXT / FST / ABE / TME */
typedef struct {
    uint32_t i0, ni;                               /* its triangles: indices [i0, i0 + ni) of the mesh's */
    uint16_t v0, nv, s0, ns;                       /* its vertices [v0, v0 + nv), strips [s0, s0 + ns) */
    float pick[3][4];                              /* three positions for run_vs's degenerate test (cenv_picks) */
    float ext[4];                                  /* S min, S max, T min, T max (Q = 1 everywhere) */
} CenvBatch;                                       /* 80 bytes */
typedef struct { uint16_t nloop, prim; } CenvStrip;
/* the three vertices a batch's degenerate test (run_vs, ff12_native_m1_degenerate) projects: vertex 0, the vertex
   farthest from it and the vertex farthest from the line through those two - three non-collinear positions whenever
   the batch has them, so only a transform that puts the whole batch on one screen point passes the test. (It was
   vertices 0, n / 2 and n - 1: env meshes whose strips start and end on a shared vertex have those three equal, and
   whole batches of a rock wall were left out as degenerate - wallhole, 2026-11-16.) The positions: n of them, x y z
   as floats at base + j * stride bytes. */
static inline void cenv_picks(const void *base, size_t stride, uint32_t n, uint32_t pk[3])
{
    const unsigned char *b = (const unsigned char *)base;
    float a[3], c[3], d[3], best = 0.0f;
    pk[0] = pk[1] = pk[2] = 0;
    if (n < 2) return;
    __builtin_memcpy(a, b, 12);
    for (uint32_t j = 1; j < n; j++) {             /* the farthest from vertex 0 */
        float v[3];
        __builtin_memcpy(v, b + j * stride, 12);
        float dx = v[0] - a[0], dy = v[1] - a[1], dz = v[2] - a[2], q = dx * dx + dy * dy + dz * dz;
        if (q > best) { best = q; pk[1] = j; }
    }
    pk[2] = pk[1];
    if (!(best > 0.0f)) return;
    __builtin_memcpy(c, b + pk[1] * stride, 12);
    d[0] = c[0] - a[0]; d[1] = c[1] - a[1]; d[2] = c[2] - a[2];
    best = 0.0f;
    for (uint32_t j = 1; j < n; j++) {             /* the farthest from that line: |d x (v - a)| */
        float v[3];
        __builtin_memcpy(v, b + j * stride, 12);
        float ex = v[0] - a[0], ey = v[1] - a[1], ez = v[2] - a[2];
        float cx = d[1] * ez - d[2] * ey, cy = d[2] * ex - d[0] * ez, cz = d[0] * ey - d[1] * ex;
        float q = cx * cx + cy * cy + cz * cz;
        if (q > best) { best = q; pk[2] = j; }
    }
}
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
/* --envsub 2: a kind-3 record's uniform runs (B2Hdr.pad[2] of them after its refs): from ref ref0 on, the uniforms u
   (the record's own h->u for the refs before the first) */
typedef struct { uint32_t ref0, pad[3]; BeNative u; } CenvRun;
#define CENV_MAX_RUN 63
int ff12_gpu_envsub(void);                         /* ff12_gpu.c: --envsub's level */
int ff12_b2_cenv(const BeNative *u, const CenvRef *ref, int nref, uint32_t nv, uint32_t ni, uint64_t prim,
                 uint64_t last_prim, const float ext[4], uint32_t ntex);   /* ff12_b2.c: 1 = batched (kind 3) */
int ff12_b2_prmodecont(void);                      /* ff12_b2.c: the shadow's PRMODECONT */
/* --cenv 2: the predicted strips, compared in ff12_to_native_m1 (pack_main.c) */
extern int ff12_cenv_chk_n;
int ff12_cenv_quiet(void);                          /* --cchar3b: hle_pack_gfx's --cenv part idle */
void ff12_cenv_chk_m1(uint64_t prim, const BeNative *u, const VtxN *v, int nv);
extern int ff12_cenv_chkw;                         /* (--cenv 2 waits for a mesh's end: ff12_cenv_chk_gfx acts) */
void ff12_cenv_chk_gfx(const uint8_t *tag, uint32_t n);   /* ff12_gfx_do after a VIF1 tag / data: the mesh's end */
void ff12_vif1_cenv_chk_end(void);                 /* ff12_vif1.c: the VIF / VU state now against the prediction */
void ff12_cenv_stats(void);                        /* a line every 600 vblanks (the VIF1 side's counters) */
enum { CC_DRAW, CC_ITEMS_B2, CC_ITEMS_STRIP, CC_BATCH, CC_DEGEN, CC_FB_NATIVE, CC_FB_MODE, CC_FB_ATTR, CC_FB_B2,
       CC_NOMESH, CC_DEFINE, CC_RESET, CC_CHK_OK, CC_CHK_BAD, CC_CHK_MISS, CC_CHK_STATE_BAD,
       CC_NTEX_B2, CC_NTEX_LOST, CC_TEXDEF, CC_N };   /* --cenvn: items drawn with their native texture, items whose
                                                      native texture was lost (drawn strip by strip: the GS model's
                                                      texture, its upload cut), texture records */
extern uint64_t ff12_cenv_cnt[CC_N];               /* the VIF1 side's counters (CC_*) */

/* the GS side (ff12_gpu.c): a DEFINE / RESET record made by the VIF1 side (CenvGsDef below) */
typedef struct {
    uint32_t kind, id, voff, nv, ni, nb, pad[2];   /* CR_DEFINE: then uint32_t range[nb][2] (i0, ni), VtxN[nv],
                                                      uint16_t idx[ni] (mesh-local), padded to 16 */
} CenvGsDef;
/* --envgpu (ff12_nenv.c draw_lit, envgpu2 2026-11-12): the lit env items' kept meshes on the GS side, by the same road:
   CR_LDEF (a CenvGsDef: then uint32_t range[nb][2] (i0, ni), VtxL[nv], uint16_t idx[ni] mesh-local, padded to 16; voff in
   VtxL units of the lit arena) and CR_LRESET (every lit mesh dropped, the arena's memory waited for). A lit item is a B2
   record of kind 5: B2Hdr, CenvRef[pad[0]] (the mesh's drawn batches), CenvRunL[pad[2]] (its items' uniforms and light:
   from ref ref0 on); pad[1] the native texture */
enum { CR_LDEF = 80, CR_LRESET = 81 };
#define CENV_LIT_IDS 1024                          /* (= NENV_LIT_IDS) */
typedef struct { uint32_t ref0, pad[3]; BeNative u; BeLit l; } CenvRunL;
int ff12_b2_lit(const BeNative *u, const BeLit *l, const CenvRef *ref, int nref, uint32_t nv, uint32_t ni, uint64_t prim,
                uint64_t last_prim, const float ext[4], uint32_t ntex);   /* ff12_b2.c: 1 = batched (kind 5) */
int ff12_gpu_lit_ok(void);                         /* ff12_gpu.c: the GS side can draw kind 5 (the lit shader, its arena) */
extern int ff12_envgpu_mb;                         /* --envgpumb N: the lit arena (MB) */
void ff12_gpu_cenv_rec(const void *rec);
void ff12_gsq_cenv(const void *rec, uint32_t nb) __attribute__((weak));   /* vita/ff12_gfxq.c: ring 2 */

#endif
