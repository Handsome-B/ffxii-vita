/* ff12_nenv.h - --nenv N (default 0): option C proper for the environment. The env pass (the map object's draw method
 * fn_002694f8, ENGINE_MAP 3.5) is not run: the game's thread reads the pass list the cull made and the map object's
 * items, instances, materials and texture descriptors, and sends one record per pass to the VIF1 side with what each
 * drawn item needs (the mesh and texture ids of ff12_cenv.c's caches, its GS state, its colour, UV scroll and the three
 * matrices of the render mode 1 header). No packet is built, kicked, DMA-modelled or unpacked for it; the VIF1 side
 * computes the vertex shader's uniforms (the header f66ab@0x3438's arithmetic, VU-exact) and hands each item to B2 as
 * the kind-3 call --cenv makes; the GS side draws it from the arena with its native texture, as before.
 *
 * Kept (what the game can read back): the GS slot allocator's reset (fn_0026e188), the bind cache's reset (obj+0x184),
 * the LOD TEX1 template (fn_0026d298); the GS registers the pass leaves (ZBUF, FOGCOL, COLCLAMP, PRMODECONT, TEST_1 and
 * the last item's PRMODE / ALPHA_1 / CLAMP_1) go to the GS model as an A+D packet. Dropped: the packets, the DMA kicks,
 * the bind cache's entries, the 0x00576240 bind block and fn_002677e0's state cache 0x00576268.. (read only by the env
 * draw itself), the VU1 constants. Virtual time: the pass's guest cost is charged as back-edges by a fit measured in
 * --nenv 2 (NENV_VT_* below), so timed replays stay in step.
 *
 * A pass with a drawn item this path does not take (a special mesh, VU1 entries other than 0xf0, a mesh the cache
 * cannot decode, a texture --cenvn cannot make) runs the original (counted).
 *
 * --nenv 2 (check): the original runs (with --cenv / --cenvn as before), and each pass's record is sent ahead of it:
 * the VIF1 side compares every predicted item with the DRAW --cenv makes from the VU1 registers (mesh, uniforms, the
 * register shadow's key) and logs the differences; the pass's virtual time and back-edges are measured. */
#ifndef FF12_NENV_H
#define FF12_NENV_H

#include <stdint.h>
#include "ff12_cenv.h"

extern int ff12_nenv_opt;                          /* --nenv N (pack_main.c) */
int ff12_nenv_mode(void);                          /* 0 off, 1 on, 2 check */

enum { CR_NENV = 40 };                             /* a CenvRec kind (cenv 1-4, cchar 16-17, cchar3 48-58) */
typedef struct {
    uint32_t kind, n, nmat, flags;                 /* items, matrix sets; NF_* */
    uint64_t zbuf, fogcol;                         /* ZBUF as the pass restores it; FOGCOL (NF_FOG) */
    uint32_t pass, serial, tbp, nmtl;              /* the env pass; the call's serial; TEX0's TBP / CBP stand-in; materials */
    uint32_t ndyn, pad2[3];                        /* the dynamic section's bytes */
    float fog[4];                                  /* --fog: the pass's VU VF13 as fn_0025ea68 makes it (BeNative.fog) */
} NenvHdr;                                         /* 80 bytes; then NenvItem[n], NenvMat[nmat], NenvMtl[nmtl], ndyn bytes of
                                                      NenvDyn (each item's with id NENV_DYN at offset addr) */
enum { NF_CHECK = 1, NF_ZMSK = 2, NF_FOG = 4 };
typedef struct {
    uint32_t id, ntex, addr, qwc;                  /* the cenv mesh id; --cenvn texture id + 1 (0 untextured); its REF */
    uint32_t mat, prmode, test, clamp;             /* the matrix set (NenvMat index); the GS registers */
    uint64_t alpha, tex0;
    float cs[4];                                   /* VU 3 (VF11): the colour scale */
    float uv[2];                                   /* VU 11 x / y (VF24): the UV scroll */
    uint32_t idx, pad;                             /* the item index (logs) */
} NenvItem;                                        /* 96 bytes */
#define NENV_DYN 0xFFFFFFFEu                       /* NenvItem.id: per-draw vertices (a morph mesh), NenvDyn at addr */
#define NENV_LIT 0xFFFFFFFDu                       /* NenvItem.id: a lit (flag bit 7, VU1 entry 0x300) item, NenvLit at addr:
                                                      lit by the VIF1 side (glow1) */
typedef struct {                                   /* LF_DEFINE: then CenvBatch[nb], CenvStrip[ns], NenvLitV[nv]
                                                      (16-aligned), kept by the VIF1 side as mesh id until redefined */
    uint32_t nb, ns, nv, id, flags, mode, pad[2];   /* (nb ns nv: LF_DEFINE only); mode: 0 module 0x21b (bit 7, glow1),
                                                      1 module 0x443 (entry 0x798: a type-5 point light, water) */
    float l[4][4];                                 /* VF08..VF11: VU 0..2 and the item's colour (VU 3) */
    float n[3][4];                                 /* VF05..VF07 (the header 0x3438's VU 56..58 x world rows) */
    float lp[4];                                   /* mode 1: VF18 = VU 5, the light's position */
} NenvLit;
enum { LF_DEFINE = 1, LF_RESET = 2 };              /* LF_RESET: every kept mesh dropped first (a cache reset / map load) */
#define NENV_LIT_IDS 1024                         /* (water: golden 9's fight room lights ~400 meshes; 256 filled) */
#define NENV_LIT_GSP 0x00004c49544e5631ull          /* (--gsprog / --gspskip: the lit items' records, tag "LITNV1"@798) */
typedef struct { float x, y, z, w; int16_t n[4], c[4]; float s, t, q, pad; } NenvLitV;   /* 48 bytes: the module's
                                                      inputs (normal 1.15, vertex colour as unpacked, S T Q / 4096) */
typedef struct { uint32_t nb, ns, nv, id, flags, bytes, pad[2]; } NenvDyn;   /* MF_DEFINE / MF_DIRECT: then CenvBatch[nb],
                                                      CenvStrip[ns], VtxN[nv] (bytes: all of it, this header too, 16-aligned);
                                                      MF_DEFINE: kept by the VIF1 side as morph id `id` until redefined; no
                                                      flag: the kept id `id` drawn (barheim, 2026-11-10) */
enum { MF_DEFINE = 1, MF_RESET = 2, MF_DIRECT = 4 };   /* MF_RESET: every kept morph mesh dropped first (a cache reset) */
#define NENV_MORPH_SETS 512                        /* the kept morph meshes: 4-way sets by (mesh, keyframe, weights) */
#define NENV_MORPH_IDS (4 * NENV_MORPH_SETS)
#define NENV_MORPH_AGE 300u                        /* (passes a kept morph mesh may go undrawn before both sides drop it) */
#define NENV_MORPH_BUDGET (4u << 20)               /* (bytes of kept morph meshes; past it new ones are sent whole each draw) */
typedef struct { float w[16]; uint32_t mtl, pad[3]; } NenvMat;   /* VU 48..51 (the world matrix) and its NenvMtl */
typedef struct { float m44[16], m60[16]; } NenvMtl;   /* VU 44..47 (row 3 z adjusted by the item's product), 60..63 */

/* the game's thread: 1 = the pass was drawn here (the original must not run) */
struct R5900Ctx;
int ff12_nenv_draw(struct R5900Ctx *c, uint32_t obj, uint32_t pass);   /* 2: drawn but for items left to the
                                                      original (run it, then ff12_nenv_restore) */
void ff12_nenv_restore(void);
int ff12_nenv_nseg(void);                          /* 3 (--hybord): the pass's segments in list order; ff12_nenv_seg(k) 1: */
int ff12_nenv_seg(int k);                          /* run the original for segment k, then ff12_nenv_restore */
extern int ff12_hybord_opt;                        /* --hybord N (pack_main.c) */
void ff12_nenv_before_guest(void);
void ff12_nenv_after_guest(struct R5900Ctx *c, uint64_t vt0, uint64_t be0);   /* --nenv 2: the original's cost */

/* the VIF1 side */
void ff12_nenv_vif(const NenvHdr *h);
extern int ff12_nenv_chk_n;                        /* --nenv 2: predicted items waiting for --cenv's DRAWs */
void ff12_nenv_chk_draw(const CenvRec *r, const BeNative *u);   /* ff12_vif1.c, at a --cenv DRAW (check) */

/* ff12_b2.c */
void ff12_b2_reg(int r, uint64_t v);               /* the register shadow, as an A+D write of r */
void ff12_b2_shadow(uint64_t out[8]);              /* PRMODE, PRMODECONT, TEST_1, ALPHA_1, CLAMP_1, TEX0_1, ZBUF_1, COLCLAMP */

/* ff12_cenv.c */
uint64_t ff12_cenv_resets(void);
void ff12_cenv_nenv_begin(uint32_t obj);
uint32_t ff12_cenv_mesh_id(uint32_t addr, uint32_t qwc, int textured);
uint32_t ff12_cenv_item_tex(uint32_t obj, uint32_t item, uint32_t inst, uint32_t *desc);

#endif
