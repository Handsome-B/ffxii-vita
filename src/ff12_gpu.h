/* ff12_gpu.h - the GPU back-end of the GS model (above ff12_gpu_be.h: OpenGL ES 2 or sceGxm).
 *
 * The front end (ff12_gs.c) keeps GS registers, local memory and primitive assembly; with the back-end on, primitives go
 * here instead of the software rasteriser. Frame buffers become render-target textures; GS memory stays the home of
 * uploaded data (textures, CLUTs, IMAGE transfers). Each 8 KB page of GS memory is owned by memory or by a render
 * target: uploads make memory the owner, drawing makes the GPU the owner, and the other side syncs when it needs it. */
#ifndef FF12_GPU_H
#define FF12_GPU_H

#include <stddef.h>
#include <stdint.h>
#include "ff12_gs.h"
#include "ff12_gpu_be.h"

extern int ff12_gpu_on;
/* --c3gt (lane LMASK3): the game thread's shadow-call markers, in stream order (ff12_gpu.c ff12_gpu_c3gt) */
#define C3GT_BEGIN 0x10000u                         /* a shadow call (fn_00380710) begins */
#define C3GT_KEEP  0x20000u                         /* | size: a chain kept (its caster and blur / sweep not run) */
void ff12_gpu_c3gt(uint32_t a);
int ff12_gpu_c3gt_size_ok(int sz);                 /* (the atlas takes that mask size: --c3l) */
/* how a render target takes GS memory's newer pages (args.txt --rtsync N): 0 drawn in through a scratch texture,
   1 glFinish + glTexSubImage2D + the texture attached again, 2 the same without glFinish */
extern int ff12_gpu_rtsync;
extern int ff12_gpu_disable;                       /* --gpu 0: the software rasteriser */
extern int ff12_gpu_null;                          /* --gpunull 1: draws set up but not issued (a GPU-load test) */
extern int ff12_gpu_rtmem;                         /* --rtmem 1: render targets in main memory (sceGxm; default CDRAM) */

int ff12_gpu_init(void);                           /* 0 = no GPU context (the software path stays) */
/* one primitive: prim = the PRIM attributes in effect, ctxt 0 / 1; nv = 1 (point), 2 (line, sprite), 3 (triangle) */
void ff12_gpu_draw(uint32_t prim, int ctxt, const GsVertex *v, int nv);
/* GS memory written by the CPU side (IMAGE upload, local copy) in this rectangle of a buffer: memory owns those pages */
void ff12_gpu_mem_written(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h);
/* the CPU side is about to read GS memory there (texture decode, CLUT load, local copy source): pages drawn by the GPU
   are read back first */
void ff12_gpu_mem_read(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h);
/* a host -> local transfer completed: its data, linear (rows of w pixels in that format) */
int ff12_gpu_copy(uint32_t sbp, uint32_t sbw, int spsm, int sx, int sy, uint32_t dbp, uint32_t dbw, int dpsm, int dx,
                  int dy, int w, int h);
void ff12_gpu_trx_done(void);
void ff12_gpu_tris(uint32_t prim, int ctxt, const GsVertex *v, int nv, const uint8_t *adc);
/* --gspath N (gspath 2026-11-05; ff12_gs.c gif_pk_triples): a PACKED tag's vertex triples (ST RGBAQ XYZF2 / XYZ2, nv
   of them from quadword base of mem, wrapping at 1024) go straight into the GPU run - no GsVertex between: the same Vtx,
   key, batch and profile as ff12_gpu_tris over the GsVertex run gs_native_tris would make (bits: ff12_gs.c). 1 = taken
   (*ndraw: its triangles drawn); 0 = not (before anything is done: its key would read its vertices (TME + FST), or
   --e4rings, --uicull's UI kicks, --gspskip, a debug log wants GsVertex): the caller's GsVertex path */
extern int ff12_gspath;
/* --ring2 (ring2 2026-11-06): cv set - the tag's vertices compact (ff12_gs.c gs_p1c_pack: 24 bytes each - S T Q floats,
   R G B A bytes, X | Y << 16, Z (XYZ2) or Z24 | F << 24 (XYZF2)), cadc their ADC bits (a byte each); mem / base unused */
typedef struct { const uint8_t *mem; uint32_t base; int nv, xyz2; int32_t ox, oy; float fs, ft, ff; const uint8_t *cv, *cadc; } FF12PkIn;
int ff12_gpu_pk_run(uint32_t prim, int ctxt, const FF12PkIn *in, int *ndraw);
/* --p1cbulk 1 (batch 11 PK1, ff12_gs.c): as ff12_gpu_pk_run with the last run's key kept (no GS-side entry since, the
   key's state unchanged); 0: not taken, nothing done. Stats: continued, refused, check compared, MISMATCHES, refused */
int ff12_gpu_pk_cont(uint32_t prim, int ctxt, const FF12PkIn *in, int *ndraw);
void ff12_gpu_pk_stats(uint64_t v[6]);
/* a GS Z as the GPU's depth (zpsm: ZBUF's PSM | 0x30: 49 Z24, 50 Z16, 58 Z16S, else Z32) */
static inline float ff12_gpu_zf(uint32_t z, int zpsm)
{
    switch (zpsm) {
    case 49: return (float)(z > 0xFFFFFFu ? 0xFFFFFFu : z) / 16777216.0f;
    case 50: case 58: return (float)(z > 0xFFFFu ? 0xFFFFu : z) / 65536.0f;
    default: return (float)((double)z / 4294967296.0);
    }
}
void ff12_gpu_tris_h(uint32_t prim, int ctxt, const GsHVertex *v, int nv);
void ff12_gpu_native_tris(uint32_t prim, int ctxt, const BeNative *u, const VtxN *v, int nv);
int ff12_gpu_water_ok(void);                       /* --wgpu: the back-end has the water vertex shader */
void ff12_gpu_water(uint32_t prim, int ctxt, const BeNative *u, const BeWater *w, const uint32_t *hq, int rows, int cols,
                    const float *hmax);            /* (hmax: --wg2 2's height maximum, NULL: scanned here) */
/* --sv7 1 (ff12_nfx.c p742_rec, ff12_e4rec.h E4R_STRIP7): one call of unit 7429 (strip vertices): its constants (c: an
   E4RStrip7), raw vertices (48 bytes each), triangle indices (call-local) - a sub-draw of a kind-8 native batch */
void ff12_gpu_strip7(uint32_t prim, int ctxt, const void *c, const void *v, int nv, const uint16_t *idx, int ni);
int ff12_gpu_strip7_ok(void);
int ff12_gpu_native_ok(void);
void ff12_gpu_native2_tris(uint32_t prim, int ctxt, const BeNative2 *u, const VtxN2 *v, int nv, const uint16_t *idx, int ni);
int ff12_gpu_native2_ok(void);
int ff12_gpu_char_ok(void);                        /* --cchar: the character vertex shader (ff12_cchar.h) */
void ff12_gpu_image(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, const uint8_t *data, size_t len);
void ff12_gpu_flush(void);                         /* pending primitives to the GPU */
void ff12_gpu_stats(void);                         /* the cost counters to the log, every 600 frames */
/* the display buffer as the back-end's texture (be_rt_handle: a GL texture name, a SceGxmTexture *) and the texture
   rectangle (u0, v0, u1, v1); 0 when memory has the newer picture (the caller decodes GS memory) */
int ff12_gpu_display_tex(uint64_t dispfb, int w, int h, uintptr_t *tex, float uv[4]);
/* the display buffer read back as RGB (host dumps); 0 = not a GPU buffer */
int ff12_gpu_display_rgb(uint64_t dispfb, uint8_t *rgb, int w, int h);

/* --c3 1 (host FF12_C3=1, default 0): the light masks' ground projection deferred and drawn approximately; 2: the masks in one atlas too (ff12_gpu.c) */
extern int ff12_c3;
int ff12_gpu_c3_on(void);
/* --postn 1 (host FF12_POSTN=1, default 0): pending target writes flushed target by target, merged (exact; ff12_gpu.c) */
int ff12_gpu_postn_on(void);
/* --fxmemo N (host FF12_FXMEMO=N, default 0): a batch whose result does not depend on its target's pixels drawn once,
   kept and drawn back while its inputs stay the same (exact; 2: host check mode; ff12_gpu.c) */
int ff12_gpu_fxmemo_on(void);
int ff12_gpu_rbdefer_on(void);
extern int ff12_dofrt;                             /* --dofrt (ff12_gpu.c) */
int ff12_gpu_dofrt_on(void);
extern int ff12_c3l, ff12_dstencil;              /* --c3l, --dstencil (ff12_gpu.c) */
int ff12_gpu_c3l_on(void);
int ff12_gpu_dstencil_on(void);
extern int ff12_lazyup;                            /* --lazyup (ff12_gpu.c) */
int ff12_gpu_lazyup_on(void);
extern int ff12_twopass2;                          /* --twopass2 (ff12_gpu.c; not exact: an experiment) */
int ff12_gpu_twopass2_on(void);
/* --texfilt N (host FF12_TEXFILT=N, default 0; ff12_gpu.c): the GS's TEX1 filter honoured (bit 1: bilinear where TEX1's
   MMAG / MMIN ask for it; bit 2: also on scaled UI sprites the game draws nearest - polish, not the PS2; bit 4: always
   the shader's 4 taps, never the sampler's bilinear - diagnostic). ff12_tf_class: a TEX1 value's class for the batch
   key (Key.kpad / B2's BKey.pad: 0 texfilt off or no texture, else TF_ON | TF_LIN ...) */
extern int ff12_texfilt;
int ff12_gpu_texfilt_on(void);
#define TF_ON 1u                                   /* (texfilt on: the class is set) */
#define TF_LIN 2u                                  /* bilinear (TEX1 as PCSX2 reads it: LCM 0 either filter linear,
                                                      LCM 1 MMAG where K <= 0 else MMIN) */
uint32_t ff12_tf_class(uint64_t tex1);

/* the GL back-end's context (the host: src/host/ff12_gpu_egl.c) */
int ff12_gpu_context(void);

#endif
