/* ff12_e4rec.h - --e4rec N: the E4 soft shadows (EFFECTS_CENSUS E4, the native VU1 program of unit ccf5 in
 * ff12_nfx.c) handed to the GS side as a compact record instead of GIF packets.
 *
 * VIF1 side (ff12_nfx.c): the native program's XGKICKs of unit ccf5 are not sent as PATH1 packets. Each kicked packet is
 * read once where it lies in VU1 memory: an A+D packet (the passes' state: ALPHA_1 / TEST_1) becomes an AD item, a
 * PACKED packet of RGBAQ / XYZF2 / XYZ2 loops with PRE (the strips: one colour, the ring points as FTOI4, ADC for the
 * triangles the facing test drops) a STRIP item; one record per program call (more if large), sent to the GS side in
 * the place the packets had (the GS ring, R_E4; the host: at once). B2's register shadow gets the same register writes
 * and barriers the packets gave it.
 * GS side (ff12_gs.c gs_e4_rec, ff12_gpu.c ff12_gpu_e4): the registers set as the packets would set them (A+D writes,
 * PRIM, the vertex queue, RGBAQ / XYZ / FOG as the last vertex leaves them); consecutive strips of one state drawn at
 * once. A pass in one of E4's three states (mark / unmark / darken, e4_class) is drawn with the BeDraw the last full
 * flush of that state made (kept per state while no GS-side work came between: ff12_gs_ev unchanged, as B2's fast
 * flush) - no GIF parse, no GS-model vertex kicks, no key building or flush per pass; the first pass of a run and
 * any other state go through the generic GPU batch path (ff12_gpu_tris) once.
 * --e4rec 0: off (the GIF path). 1: the record. 2: the record, and the passes on the depth buffer's stencil (mark: 1,
 * unmark: 0, darken: stencil == 1) without clears (each object's mark covers every pixel its darkens can reach, so the
 * stencil's earlier contents never show). 3: as 2, two kinds of pass a draw (two-sided stencil: one kind's triangles
 * turned to the front, the other's to the back; ff12_gpu.c e4p_*). 9 (diagnostic): E4's kicks dropped (no shadows: the ceiling).
 * Any packet of another shape: LOUDFB "e4rec: packet not taken" (the host: sent as before; the Vita: dropped). */
#ifndef FF12_E4REC_H
#define FF12_E4REC_H
#include <stdint.h>
#include "ff12_gs.h"
#include "ff12_gpu_be.h"

extern int ff12_e4rec;                             /* --e4rec N (pack_main.c; -1: FF12_E4REC / FF12_DEF_E4REC) */
int ff12_e4rec_on(void);                           /* the mode (0 off) */

enum { E4R_AD = 1, E4R_STRIP = 2, E4R_STRIPT = 3, E4R_WATER = 4, E4R_STRIP7 = 5, E4R_STRIPF = 6, E4R_STRIPF2 = 7 };   /* STRIPT (water 2026-11-04, --v1rec): a strip with
                                                      ST per vertex; WATER (--wgpu 1, ff12_nwater.c): a water surface call
                                                      for the GPU (E4RWater, then rows x cols vertices of 4 words) */
typedef struct { uint32_t nb, nitem, gsp, pad; } E4RHdr;                 /* nb: the whole record, 16-byte aligned */
typedef struct { uint16_t type, n; uint32_t prim, adc, pad; } E4RItem;   /* AD: n (reg, value) pairs of 8 + 8 bytes;
                                                                            STRIP: n vertices (E4RVtx); prim the
                                                                            tag's PRIM (PRE), adc 1 if any vertex has it,
                                                                            pad the last RGBA RGBAQ wrote */
typedef struct { uint32_t xy, z, rgba, fl; } E4RVtx;   /* X | Y << 16 (12.4, before XYOFFSET), Z, RGBA as RGBAQ wrote it,
                                                          fl: bit 0 ADC, bit 1 XYZF2 (Z 24 bits, FOG in bits 8..15) */
typedef struct { uint32_t xy, z, rgba, fl; float s, t, q; uint32_t pad; } E4RVtxT;   /* STRIPT: as E4RVtx, and S T Q as the
                                                          vertex's last PACKED ST wrote them (Q: its third word) */

/* STRIPF (--mflush 16, lane MFUSE 2026-12-05, ff12_nfx.c pb78_run): the two passes of one call of VU1 unit b78e (ALPHA
   0x44 then 0x48, the same XYZ / ADC / Q / TEX0 / CLAMP / TEST) as ONE strip - each vertex with both passes' RGBA and S T
   (the item's prim: the strip tag's PRIM, adc 1 if any vertex has it, pad pass 2's last RGBA). The GS side draws it as one
   fused draw (ff12_gpu.c ff12_gpu_fuse) with pass 1's state and leaves the registers as pass 2 leaves them */
typedef struct { uint32_t xy, z, fl, rgba1, rgba2; float s1, t1, q, s2, t2; uint32_t pad[2]; } E4RVtxF;   /* (48 bytes) */
/* STRIPF2 (--mflush 128, lane MFUSE2 2026-12-05): as STRIPF, but pass 2 samples its own texture: the item is followed by
   E4RFu2 (pass 2's TEX0, whose CLUT load the GS side does before the draw, as pass 2's header would right after it),
   then the vertices. The GS side draws pass 1's texture and palette and pass 2's in one fused draw (ff12_gpu_fuse2) */
typedef struct { uint64_t tex0b; uint32_t pad[2]; } E4RFu2;   /* (16 bytes) */
typedef struct { BeNative u; BeWater w; uint16_t rows, cols; uint32_t pad[3]; } E4RWater;   /* (WATER: the item's
                                                      prim is the strips' tag PRIM; u: the transform, w: vs_water's) */
/* STRIP7 (--sv7 1, lane SV7 2026-11-29, ff12_nfx.c p742_rec; effects rule): one call of VU1 unit 7429be93 (strip
   vertices) for the GPU - the item's n = the call's vertices, adc = its triangle indices (u16, call-local), prim the strip
   tag's PRIM; then E4RStrip7 (the call's constants), the raw vertex block as VU memory holds it (3 qw a vertex: ST (S T,
   Q in the third word), RGBA floats, XYZ floats + the XYZF2 w word), then the indices (padded to 16 bytes) */
typedef struct { float m[16], cs[4], par[4], box[4], ext[4], bb[4]; } E4RStrip7;   /* ext (--sv8): the S T the drawn
                                                      triangles sample, s0 t0 s1 t1 (0 0 1 1: all of the texture); bb: their
                                                      window x0 y0 x1 y1 (-1e30 -1e30 1e30 1e30: not known) */
   /* m: VF28-31 (4 columns), cs: VF27 (the colour scale,
                                                      ITOF0 of VU 2), par: VF26 x y (the ST offset), box: VU 8 x y z */
#define E4R_S7_VB 48                               /* (bytes a raw vertex) */

/* --v1rec N (water 2026-11-04; FF12_DEF_V1REC, host FF12_V1REC): the XGKICKs of chosen translated VU1 programs taken as
   E4 records (above) instead of GIF packets when they have the record's shape (A+D state without kicks / transfers /
   CLUT loads; PACKED strips with PRE of ST / RGBAQ / XYZ2 / XYZF2): the GS side draws the strips without the GIF walk
   or the GS model's vertex queue. Exact (the same register writes and vertices). Bits: 1 the water surface (unit
   76c395f2: a height grid sampling the frame copy), 2 the water's ripple ribbons (unit bda66cf8); 0 off. */
extern int ff12_v1rec_opt;
int ff12_v1rec_unit(uint64_t unit);                /* the VIF1 side: 1 = this unit's kicks go to ff12_v1rec_kick */
int ff12_v1rec_kick(const uint8_t *data, uint32_t qw);   /* 1 = taken into the open record */
void ff12_v1rec_end(void);                         /* the program's call ended: the open record to the GS side */

/* --fxbox N (batch 11 lane EB; ff12_gs.c's switch table, default 0): bit 1 E4's fast passes leaner (ff12_gpu.c
   ff12_gpu_e4: key by registers, the strips by index from the back-end's memory); bit 16 census (FXBOX line, sub-zones) */
extern int ff12_fxbox;
extern uint64_t ff12_fxbox_gs[4];
/* --fxbox 2 (EB1b, with 1): a strip's GS vertices made only when a path needs them - ff12_gpu_e4's fast pass converts
   the record's vertices straight to the back-end's (one conversion, not two). While ff12_gpu_e4 runs from gs_e4_rec in
   this mode ff12_e4_rs[s] describes strip s (its E4RVtx and the registers its GsVertex conversion reads) and
   ff12_e4_mat() fills the GsVertex / ADC arrays the call was given (once); otherwise ff12_e4_rs is NULL */
typedef struct { const void *v; int32_t ox, oy; uint32_t s0, t0, qr; uint16_t uu, uv; uint8_t fog, adc; } E4RStrip;
extern const E4RStrip *ff12_e4_rs;
extern void (*ff12_e4_mat)(void);                  /* (census: records, groups, A+D items, of them with other registers) */

/* the GS side */
void gs_e4_rec(const void *rec);                   /* ff12_gs.c */
void ff12_gpu_e4(uint32_t prim, int ctxt, int ns, const GsVertex *const *sv, const int *snv, const uint8_t *const *sadc);   /* ff12_gpu.c */
void ff12_gsq_e4(const void *rec, uint32_t nb) __attribute__((weak));   /* vita/ff12_gfxq.c (--gsthread 2) */
void ff12_gpu_fuse(uint32_t prim, int ctxt, const E4RVtxF *v, int nv);   /* ff12_gpu.c (--mflush 16) */
int ff12_gpu_fuse_ok(void);                        /* ff12_gpu.c: the back-end can draw them (read by the VIF1 side) */
int ff12_gpu_fuse2_ok(void);                       /* ff12_gpu.c: two-texture fused draws possible (--mflush 128) */
int ff12_gpu_fuse2_row(uint64_t tex0, int *gen);   /* ff12_gpu.c: the palette-atlas row of the CLUT buffer now as that
                                                      texture looks it up (-1: none); gen: the row's generation */
void ff12_gpu_fuse2(uint32_t prim, int ctxt, const E4RVtxF *v, int nv, uint64_t tex0b, int row1, int gen1, int row2, int gen2);
void ff12_gpu_e4_end(void);                        /* ff12_gpu.c: the record's end (--e4rec 3: its pending draw) */
void ff12_gpu_e4_report(void);                     /* ff12_gpu.c: the stats line */

#endif
