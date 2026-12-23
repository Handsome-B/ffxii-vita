/* ff12_gpu_be.h - the graphics API under the GPU back-end of the GS model. ff12_gpu.c keeps everything about the GS
 * (page ownership, the texture cache, batching by GS state, the shader's uniforms); a back-end only makes textures,
 * render targets and depth buffers and draws batches of triangles: ff12_gpu_gl.c (OpenGL ES 2: EGL + Mesa on the host,
 * vitaGL on the Vita), src/vita/ff12_gpu_gxm.c (sceGxm).
 *
 * Conventions: (x, y) = GS pixel (x, y), row 0 first, no flips. Pixels are RGBA8 in memory order R G B A; a render
 * target keeps alpha in the "alpha / 128" domain (0x80 -> 255). Rectangles of pixels are packed rows (stride = w). */
#ifndef FF12_GPU_BE_H
#define FF12_GPU_BE_H

#include <stddef.h>
#include <stdint.h>

typedef struct { float x, y, z; uint8_t c[4]; float s, t, q, w; } Vtx;   /* the shader's vertex (32 bytes): x y z s t q
                                                                           pre-multiplied by w (1: window coordinates).
                                                                           BeDraw.rv: q and w hold 4 x uint16 instead
                                                                           (MINU MAXU MINV MAXV), q = w = 1 */

/* a native render mode's vertex (32 bytes): the VU program's inputs - position, colour (0..255), S T Q (Q: the
   loop's third ST lane) - transformed by the native vertex shader (BeNative) */
typedef struct { float x, y, z, w; uint8_t c[4]; float s, t, q; } VtxN;
typedef struct {                                   /* the native vertex shader's uniforms */
    float m[16];                                   /* the transform: 4 columns (VU VF01..VF04): GS screen x y z w */
    float cs[4];                                   /* colour scale (VF11) */
    float par[4];                                  /* colour maximum (I), S offset, T offset, 0 */
    float xf[4];                                   /* XYOFFSET x, y (pixels), the pixel-centre bias, Z scale */
    float fog[4];                                  /* --fog: render mode 1's fog (VU VF13, loaded from VU1 qw 8): the
                                                      vertex's F = min(max((fog.w - w) * fog.z, fog.x), I) (the loop's
                                                      XYZF2 F, w its transform's w); fog.y 1 = these are set (VF13.y
                                                      itself is unused by the loop), 0 = not known (no fog drawn) */
} BeNative;

/* --envgpu (ff12_nenv.c, envgpu2 2026-11-12): a lit env item's vertex (48 bytes, NenvLitV): the lit modules' inputs -
   position, normal (1.15 fixed as unpacked; w the module's fourth lane), the vertex colour as unpacked (int16), S T Q
   (/ 4096) - kept in the back-end's lit arena and lit and transformed by the lit vertex shader (BeNative and BeLit) */
typedef struct { float x, y, z, w; int16_t n[4], c[4]; float s, t, q, pad; } VtxL;
typedef struct {                                   /* the lit vertex shader's light (with BeNative's uniforms) */
    float n[3][4];                                 /* VF05..VF07: the normal's products (n_q = sum_r n[r][q] normal_r) */
    float l[4][4];                                 /* VF08..VF11: the colour rows (c_q = sum_r l[r][q] light_r) */
    float lp[4];                                   /* the point light's position (mode 1); w the mode: 0 module 0x21b (the
                                                      bit-7 glows), 1 module 0x443 (a type-5 point light) */
} BeLit;

/* --wgpu 1 (ff12_nwater.c): the water surface's uniforms for its vertex shader (vs_water, ff12_gpu_shaders.h; with
   BeNative's m and xf) */
typedef struct { float wc[4], w[5][4]; } BeWater;

/* render mode 2's vertex (48 bytes): the skinned position and normal, the vertex colour (the colour table's 0..1
   floats), S T - lit and transformed by the mode-2 vertex shader (BeNative2) */
typedef struct { float x, y, z, nx, ny, nz, c[4], s, t; } VtxN2;
typedef struct {                                   /* the mode-2 vertex shader's uniforms */
    float m[16];                                   /* the transform: 4 columns, GS screen x y z w (depth offset in z) */
    float l[24];                                   /* the light directions: 6 columns (two 4-light matrices of 3) */
    float k[28];                                   /* 6 light colours, the ambient (its w: the alpha factor) */
    float par[4];                                  /* 1: no max with the vertex colour; renormalise the normal; (the
                                                      character shader, --nchar 3's env-mapped images) z: S T from the
                                                      UV table 0, the sphere map 1 (r.y + 1: x z) or 2 (r.z + 1: 1 - x y);
                                                      w: the lighting pulled towards 1 by w */
    float xf[4];                                   /* XYOFFSET x, y (pixels), the pixel-centre bias, Z scale */
    float env[4];                                  /* (character shader) the sphere map's view direction (VU 33) */
} BeNative2;

/* --cchar (ff12_cchar.h): a character mesh chunk's vertex (48 bytes), decoded once into a static arena and skinned by
   the character vertex shader: the model-space position, the normal (1.15 fixed: n / 32768), the vertex colour (0..255),
   S T, the bone slots (matrices of the draw's palette) and their weights (render mode 2's skinning modules' inputs) */
typedef struct { float x, y, z; int16_t nx, ny, nz, pad; uint8_t c[4]; float s, t; uint8_t bi[4]; float w[3]; } VtxC;
#define BE_CHAR_MAXMAT 24                          /* palette matrices a sub-draw (the shader's u_bpal: 4 columns each; was 12:
                                                      chunks of 13-17 were skinned on the CPU) */
#define BE_CHAR_PALAVG 12                          /* (palette room of the batch buffers: this many a sub-draw on average) */
typedef struct {                                   /* one chunk's pass inside a character batch */
    uint32_t i0, ni;                               /* its indices in the batch's index list */
    int nmat;                                      /* palette matrices (4 columns of 4 floats each, column-major) */
    float skin[4];                                 /* x: the model's x scale (1, -1: the mirrored pass), y: matrices a
                                                      vertex (1 rigid, 2, 3), z / w: 0 */
    const float *pal;
    int cull;                                      /* --nchar 3 (render mode 2's culling strip loop on the GPU): 0 none, 1
                                                      the triangles whose area in GS coordinates (x right, y down; the
                                                      shoelace over the index order) is >= 0 not drawn, 2 those < 0 */
    float clip[4];                                 /* --nchar 3, render mode 2's drop rule (a pass that may have a vertex
                                                      outside): w 1 = a triangle with a corner at w <= 0 or outside the box
                                                      (0, x) (0, y) (0, z) in GS screen coordinates (x / w, y / w, z / w + the
                                                      depth offset) is not drawn (the GPU clips it to nothing: Vita CLP0,
                                                      OpenGL ES a discard); w 0 = all drawn */
    const uint32_t *gi;                            /* --charbatch 1: the chunk's indices (absolute arena vertex numbers, ni
                                                      of them) in the character memory (be_char_mem: the GPU reads them
                                                      there, no copy; i0 unused); NULL: in the batch's index list at i0 */
} BeCharSub;

typedef struct BeTex BeTex;                        /* a sampled texture */
typedef struct BeRt BeRt;                          /* a render target: RGBA8 colour, sampled as a texture too */
typedef struct BeZb BeZb;                          /* a depth buffer */

enum { BE_RGBA8, BE_L8, BE_P8 };                   /* texture formats (L8: CLUT indices, the palette is a texture; P8:
                                                      CLUT indices with the GPU's own palette, be_tex_pal - sceGxm
                                                      --hwpal 1 only) */
enum { BF_ZERO, BF_ONE, BF_SRC_ALPHA, BF_INV_SRC_ALPHA, BF_DST_ALPHA, BF_INV_DST_ALPHA, BF_DST_COLOR };
enum { BE_ADD, BE_REVSUB };                        /* blend equations: src * S + dst * D, dst * D - src * S */
enum { DT_OFF, DT_NEVER, DT_ALWAYS, DT_GEQUAL, DT_GREATER, DT_EQUAL };   /* (DT_EQUAL: --cutz colour passes) */

typedef struct {
    BeRt *rt;
    BeZb *zb;                                      /* NULL: no depth buffer */
    int depth, zwrite;                             /* DT_*, depth writes */
    int blend, beq, bsrc, bdst;                    /* blend on, BE_ADD / BE_REVSUB, BF_* (alpha: written as is) */
    int cmask;                                     /* colour channels written: 1 R, 2 G, 4 B, 8 A */
    int sx, sy, sw, sh;                            /* scissor rectangle */
    BeTex *tex;                                    /* the texture sampled, or */
    BeRt *tex_rt;                                  /* a render target sampled (== rt: a copy of it before the draw) */
    BeTex *pal;                                    /* the palette (palon) */
    /* palon 2 (--gpureint 1, a CLUT on the GPU): entry i's texel in pal_rt where pidx's entry i has alpha 255 (R: x low
       8 bits, G: x >> 8 | (y >> 8) << 4, B: y low 8 bits); its alpha in the target's / 128 domain. prtsz: pal_rt's
       width, height */
    BeTex *pidx;
    BeRt *pal_rt;
    float prtsz[4];
    /* the fragment shader's uniforms (see the shaders in ff12_gpu_shaders.h) */
    float tsize[4], toff[4], mode[4], clampr[4], atest[4], afix, palon;
    int pass2;                                     /* the alpha test's failing pixels drawn again: 0 no, 1 without
                                                      colour, 2 without depth, 3 without depth and alpha */
    int onepass;                                   /* pass2 done in the same pass (be_onepass_ok said so) */
    /* pass2 without onepass: the triangles in nrun runs (nrun > 1; run[k]: run k's last index + 1, the last one the
       draw's count), each drawn with both passes before the next (a later run's may overlap an earlier one's) */
    int nrun;
    const int *run;
    const BeNative *runu;                          /* --envsub: run k's native uniforms (nrun of them, drawn as runs even
                                                      in one pass); NULL: u for every run */
    const BeLit *runl;                             /* --envgpu: run k's light (with runu; NULL: the draw's own) */
    int date;                                      /* the destination alpha test (TEST.DATE): 0 off, 1 drawn only where
                                                      the target's alpha MSB is 0 (DATM 0), 2 only where it is 1 (DATM
                                                      1); MSB 1 = the target's alpha >= 0x80, stored as 255 */
    int shuf;                                      /* 1: the channel shuffle in place, no texture: B = the target's R,
                                                      A = its G (as a CT32 alpha: G / 128, clamped), R G kept
                                                      (be_shuffle_ok) */
    int rv;                                        /* --glyphbatch: GS vertices with texel coordinates (FST) whose
                                                      clamp rectangle is per vertex (Vtx.q / .w: MINU MAXU MINV MAXV as
                                                      uint16; Q = W = 1); mode[3]'s wrap 2 (REGION_CLAMP) on both axes
                                                      clamps to the vertex's rectangle, not clampr (be_rv_ok) */
    int atl;                                       /* --clutatlas: GS vertices with W = 1 whose Vtx.w holds the row of
                                                      the palette atlas (pal: CA_ROWS rows of 256 entries) the vertex's
                                                      CLUT is in; palon 1 looks the index up in that row (be_atl_ok) */
    int env;                                       /* an environment batch from --cenv's arena (kind 3): the sceGxm
                                                      back-end's env census and --envdiag (diagnostics) apply */
    int mip;                                       /* --envmip: sample tex's mip chain (be_tex_new_mip; the sceGxm
                                                      back-end; never with wrap 3, REGION_REPEAT) */
    int scin;                                      /* --envsc: every pixel the batch can cover is inside the scissor
                                                      (proven from its vertices' box): no scissor test needed */
    int hrep;                                      /* --hrep: a REPEAT axis (wrap 0) may be wrapped by the sampler
                                                      instead of the shader (the sceGxm back-end checks the texture:
                                                      a power of two, its own size, no offset) */
    int sten;                                      /* --dstencil: the depth buffer's stencil (zb set, be_stencil_ok):
                                                      0 untouched, no test; 1 := 1 where the depth test passes; 2 := 0
                                                      there; 3 drawn only where it is 1 (not written) */
    int sten2;                                     /* --e4rec 3: two-sided - sten for the back-end's front faces, sten2
                                                      (the same codes) for its back faces (0: one-sided, sten for all) */
    /* --dofrt 2 (be_dof_ok; ff12_gpu.c dof2_*): the depth of field's own fragment shader, the texture (tex_rt) sampled
       BILINEAR. 1 the downsample: the GS's S / Q T / Q mapping (tsize, toff, mode[2] FST) clamped to dofu[0] (u0 v0 u1
       v1, texel units), the texel written as it is. 2 the composite, one quad for the GS's 4 tap layers: Vtx.s / .t =
       the GS pixel x / y; tap k (0..3) samples texel ((x, y) - dofu[4k..4k+1]) * dofu[32..33], normalised by dofu[34..35],
       where (x, y) is inside dofu[16 + 4k ..] (x0 y0 x1 y1, end exclusive); the colour out is the 4 lerps' sum S (by the
       texels' alpha, / 128 domain) and the alpha the product P of the (1 - alpha)s: blended ONE, SRC_ALPHA it is the
       GS's 4 ALPHA (Cs - Cd) * As + Cd steps in one */
    int dof;
    const float *dofu;                             /* (36 floats) */
    /* --texfilt (ff12_gpu.c): 1 the texture sampled bilinear as the GS's TEX1 asks (texel centres at + 0.5; each tap
       wrapped / clamped as the GS's CLAMP says: CLAMP and REGION_CLAMP keep both taps inside, so no texel outside the
       region is read). The back-end chooses how: the sampler's bilinear where that is the same (direct colour, or a
       palette the GPU applies before it filters - sceGxm P8 - with CLAMP / REGION_CLAMP, or REPEAT the sampler wraps),
       else 4 point taps in the shader, each through the palette, then weighted (the GS filters after the CLUT). 2 (glyph
       batches, BeDraw.rv): per vertex - MINV's bit 15 in Vtx.q / .w set: that draw bilinear, else point */
    int filt;
    int prow;                                      /* --texfilt with --clutatlas: the batch's one atlas row + 1 (0: not
                                                      one row) - sampled through a P8 view of that row, not the taps */
    int pink;                                      /* --pinkfb: the draw went through a fallback - tinted magenta (0: not) */
    int nprow, prows[4];                           /* --tfrows: 2..4 atlas rows (prow 0) - a P8 view each, the vertex's row
                                                      choosing (the GL back-end ignores it: the taps, exact) */
    /* --fog (GS fogging, PRIM.FGE): after the texture function and before the alpha test, RGB = FOGCOL + ((RGB - FOGCOL)
       * F >> 8) (alpha untouched). 0 none; 1 F per vertex (the native vertex shader's, from BeNative.fog; screen-linear
       as the GS interpolates it); 2 F = fogc[3] for the whole draw (the FOG register: render mode 2's XYZ2 vertices).
       fogc: FOGCOL's R G B (0..255) */
    int fog;
    float fogc[4];
    int fxp;                                       /* --fxp (lane FXP, ff12_fxp.h): the VU1 particle class 1..5 (0: none) */
    int q1;                                        /* --ustq 1 (lane USTQ): every vertex's Q is exactly 1.0 (a native batch:
                                                      VtxN.q; the GPU's perspective interpolation of a constant 1 is 1, so
                                                      S / Q is S: no per-pixel division needed) */
    uint64_t nevm;                                 /* --cutz census (host): runs 0..63 whose alpha test can never pass */
} BeDraw;
extern int ff12_envdiag;                           /* --envdiag N (DIAGNOSTIC, default 0; changes the picture): one cost
                                                      removed from the env draws only (ff12_gpu.c) */
#define CA_ROWS 512                                /* --clutatlas: the palette atlas's rows (256 x CA_ROWS RGBA8) */
#define CA_ROWS_S "512.0"                          /* (the same, in the shaders) */

int be_init(void);                                 /* 0: no back-end (the software rasteriser stays) */
const char *be_name(void);                         /* for the log */
int be_fogw_ok(void);                              /* --fog 3: the back-end can draw GS vertices with F in Vtx.w (BeDraw.fog 3) */

BeTex *be_tex_new(int w, int h, int fmt, const void *px);   /* px NULL: undefined contents */
void be_tex_write(BeTex *t, int x, int y, int w, int h, const void *px);
void be_tex_free(BeTex *t);
/* --envmip: a texture with its mip chain (lv[l]: level l, max(w >> l, 1) x max(h >> l, 1) texels, tight rows); sampled
   at level 0 alone unless a draw's BeDraw.mip; not written again (be_tex_write ignores it). GL: level 0 only */
BeTex *be_tex_new_mip(int w, int h, int fmt, int levels, const void *const *lv);
int be_tex_ok(const BeTex *t);                     /* it has its memory (sceGxm: not when the heap was full) */
/* --hwpal 1 (sceGxm): a BE_P8 texture's palette, 256 entries R G B A in memory order as a BE_RGBA8 palette texture holds
   them; sampled, the texture gives the entry (no lookup in the shader: palon 0). 0: not done (no memory) */
int be_tex_pal(BeTex *t, const uint32_t *pal);
int be_hwpal_on(void);                             /* --hwpal 1 and the back-end has hardware palettes */

BeRt *be_rt_new(int w, int h);
void be_rt_free(BeRt *r);
/* GS memory's pixels into a target: begin, rectangles, end (the GPU's drawing into it before them is kept) */
void be_rt_write_begin(BeRt *r);
void be_rt_write(BeRt *r, int x, int y, int w, int h, const uint32_t *px);
void be_rt_write_end(BeRt *r);
void be_rt_read(BeRt *r, int x, int y, int w, int h, uint32_t *px);   /* waits for the GPU */
int be_rt_busy(BeRt *r);                           /* 1: be_rt_read would wait for the GPU now */
uint32_t be_rt_submit(BeRt *r);                    /* --qkgs 2: r's drawing to the GPU now; the epoch to wait for */
int be_rt_read_ep(BeRt *r, uint32_t ep, int x, int y, int w, int h, uint32_t *px, int wait_us);   /* any thread: waits
                                                      for epoch ep only (at most wait_us), then reads; 0: not read */
uintptr_t be_rt_handle(BeRt *r);                   /* the platform layer's handle of its colour (display) */

BeZb *be_zb_new(int w, int h);

void be_draw(const BeDraw *d, const Vtx *v, int n);   /* n vertices, triangles */
void be_draw_i(const BeDraw *d, const Vtx *v, int nv, const uint16_t *idx, int ni);   /* triangles: ni indices into v */
/* triangles of native vertices (indices into v, 3 per triangle), transformed by the native vertex shader */
void be_draw_native(const BeDraw *d, const BeNative *u, const VtxN *v, int nv, const uint16_t *idx, int ni);
/* --npart 1024 (ff12_gpu.c): the next native draw is unit 7bae's frame-sampling C calls of class cls (1: --fxfb / --tsself's
   previous-frame classes, 2: the rest), calls of them; (0, 0) after it. The GL back-end ignores it */
void be_np_hint(uint32_t cls, uint32_t calls);
int be_native_ok(void);                            /* the native vertex shader is there */
/* a batch's vertices written in place: be_batch_mem gives room for `bytes` of vertex data (Vtx, or VtxN for the native
   vertex shader) in the back-end's own memory, the caller fills it and draws it with be_draw_batch, which takes it
   without a copy (sceGxm: memory the GPU reads; GL: the back-end's buffer). The room is the caller's until that draw
   (other draws may come between); then the next batch asks again. NULL: no room (use be_draw / be_draw_i). */
void *be_batch_mem(size_t bytes);
/* the batch in be_batch_mem's room: nv vertices; triangles as ni indices into them (idx NULL: 0, 1, 2, ..., ni = nv);
   u set: native vertices for the native vertex shader */
void be_draw_batch(const BeDraw *d, const void *v, int nv, const uint16_t *idx, int ni, const BeNative *u);
/* --uinat2 bit 6 (a composite batch's runs in one room): be_batch_claim claims be_batch_mem's room for nv GS vertices
   (as be_draw_batch's claim; 0: not that room, the runs are drawn by copy); be_draw_run draws a run placed inside the
   claimed room (no copy; outside it: be_draw_i) */
int be_batch_claim(const void *v, int nv);
void be_draw_run(const BeDraw *d, const void *v, int nv, const uint16_t *idx, int ni);
/* --k2place: a kind-2 batch (VtxN2, 48 bytes a vertex; room for BATCH_V of them in be_batch_mem's) the same way */
void be_draw_batch2(const BeDraw *d, const VtxN2 *v, int nv, const uint16_t *idx, int ni, const BeNative2 *u);
/* the alpha test's second pass (BeDraw.pass2 1..3) can be drawn in the first one, given whether the draw writes depth
   and its colour mask (sceGxm with --onepass 1: the fragment program reads the target's pixel) */
int be_onepass_ok(int pass2, int zwrite, int cmask);
/* triangles of render mode 2's vertices (indices into v), lit and transformed by its vertex shader */
void be_draw_native2(const BeDraw *d, const BeNative2 *u, const VtxN2 *v, int nv, const uint16_t *idx, int ni);
int be_native2_ok(void);                           /* the mode-2 vertex shader is there */
/* --wgpu 1: the water surface's triangles (VtxN as vs_water reads them; indices into v) by its vertex shader */
void be_draw_water(const BeDraw *d, const BeNative *u, const BeWater *w, const VtxN *v, int nv, const uint16_t *idx, int ni);
int be_water_ok(void);                             /* the water vertex shader is there */
/* --wg2 bit 1 (W2a, lane W2 2026-11-26): the water calls' own wave words as the vertices (16 bytes: height, the two
   texture offsets, row | column << 8 - the E4R_WATER record's, copied as they are), one sub-draw a call: its grid
   (rows x cols, the triangles from a static index list per column count in the back-end) and the grid sums (g[i]:
   x of row i, z of column i - the program's sums, as kind 6 put them in the vertices) as uniforms (vs_water2) */
#define BE_WG_MAX 64
#define BE_WSUB_MAX 32                             /* a batch's sub-draws at most */
typedef struct { uint32_t v0; uint16_t rows, cols; float g[BE_WG_MAX][4]; } BeWaterSub;   /* v0: its first vertex */
void be_draw_water2(const BeDraw *d, const BeNative *u, const BeWater *w, const void *v, int nv, const BeWaterSub *s, int ns);
int be_water2_ok(void);                            /* vs_water2 is there (0: kind 6 as before) */
/* --sv7 1 (lane SV7 2026-11-29): unit 7429's calls (strip vertices) as their raw vertex blocks (48 bytes a vertex: ST (S
   T Q), RGBA floats, XYZ floats + a word), one sub-draw a call: its vertices from v0, its triangles (indices into its
   vertices, i0.. in the batch's list), its uniforms (the transform, colour scale, ST offset, box) for vs_strip7; the
   batch's BeNative gives xf only */
#define BE_S7SUB_MAX 64
typedef struct { uint32_t v0, i0, ni, nv; float m[16], cs[4], par[4], box[4], ext[4], bb[4]; } BeS7Sub;   /* ext: S T
                                                      sampled (normalised); bb: the target pixels drawn (--sv8; huge: all) */
void be_draw_strip7(const BeDraw *d, const BeNative *u, const void *v, int nv, const uint16_t *idx, int ni, const BeS7Sub *s, int ns);
int be_strip7_ok(void);                            /* vs_strip7 is there (0: the program) */
/* --mflush 16 (lane MFUSE, ff12_gpu.c ff12_gpu_fuse): a kind-9 batch - VU1 unit b78e's two passes (ALPHA 0x44 then 0x48)
   as one strip a call: VtxF (48 bytes) = the window position and depth as the GS path's Vtx (W 1), pass 1's RGBA and
   S T Q, pass 2's RGBA and S T (the same Q); u: unused but for the native draw path (no uniforms of its own). d is the batch's state with pass 1's ALPHA made ONE / ONE_MINUS_SRC_ALPHA (no alpha test, no depth
   write: b78e's NEVER + FB_ONLY); the back-end draws rgb = Cs1 * As1 + Cs2 * As2, alpha As1 (vs_fuse + the fused
   fragment variant). cend[k]: call k's last index + 1 (the host twin draws each call's two passes in order: exact) */
typedef struct { float x, y, z; uint8_t c[4]; float s, t, q; uint8_t c2[4]; float s2, t2, pad[2]; } VtxF;
void be_draw_fuse(const BeDraw *d, const BeNative *u, const VtxF *v, int nv, const uint16_t *idx, int ni, const int *cend, int nc);
int be_fuse_ok(void);                              /* the program is there (0: two passes) */
/* --mflush 128 (lane MFUSE2): a kind-9 batch whose pass 2 samples its own texture - tex2 (the whole texture, its declared
   size tsize2: VtxF.pad holds it too), each texture through a P8 view of its palette row of d->pal (the --clutatlas
   atlas; row1 pass 1's, row2 pass 2's); d's texture, extents and state are pass 1's */
typedef struct { BeTex *tex2; int row1, row2; float tsize2[4]; } BeFu2;
void be_draw_fuse2(const BeDraw *d, const BeNative *u, const VtxF *v, int nv, const uint16_t *idx, int ni, const int *cend,
                   int nc, const BeFu2 *f2);
int be_fuse2_ok(void);                             /* the two-texture program is there */
int be_tex_dims_ok(const BeTex *t, int w, int h);  /* t is w x h */
int ff12_wg2_want(void);                           /* ff12_nwater.c: --wg2 N */
int ff12_wgpu_want(void);                          /* ff12_nwater.c: --wgpu asked (the back-ends make its program then) */
/* --cenv (ff12_cenv.h): a static geometry arena - be_static_mem gives `bytes` of memory the GPU reads (kept; the caller
   places native vertices in it), be_static_reset waits until no draw the GPU has not finished reads it (before the caller
   writes over vertices drawn before), be_draw_native_s draws native triangles from it: v the arena, idx ni absolute
   vertex numbers (u32) */
void *be_static_mem(size_t bytes);
void be_static_reset(void);
void be_draw_native_s(const BeDraw *d, const BeNative *u, const VtxN *v, int nv, const uint32_t *idx, int ni);
/* --envgpu: the lit arena (as the static one: be_lit_mem once, be_lit_reset before writing over vertices drawn before)
   and its draws: v the arena, idx ni absolute vertex numbers (u32); u / l the first run's uniforms (BeDraw.runu / runl
   per run with nrun); 0 from be_lit_ok: no lit vertex shader */
int be_lit_ok(void);
void *be_lit_mem(size_t bytes);
void be_lit_reset(void);
void be_draw_lit_s(const BeDraw *d, const BeNative *u, const BeLit *l, const VtxL *v, int nv, const uint32_t *idx, int ni);
/* --cchar (ff12_cchar.h): the character arena (as the static one: be_char_mem once, be_char_reset before writing over
   vertices drawn before) and its draws: the batch's BeDraw and render mode 2 uniforms for all sub-draws, each with its
   palette and skin parameters; idx: absolute arena vertex numbers (u32), the sub-draws' ranges in it (a sub-draw with
   gi: its own indices in the character memory, none in idx); ni: the sub-draws' indices in all */
void *be_char_mem(size_t bytes);
void be_char_reset(void);
void be_draw_char(const BeDraw *d, const BeNative2 *u, const VtxC *arena, const uint32_t *idx, int ni, const BeCharSub *sub,
                  int nsub);
int be_char_ok(void);                              /* the character vertex shader is there */
int be_shuffle_ok(void);
int be_dof_ok(void);                               /* BeDraw.dof works (--dofrt 2: its shader compiled) */
int be_stencil_ok(void);                           /* depth buffers have a stencil (--dstencil asked; BeDraw.sten) */
int be_atl_ok(void);                               /* BeDraw.atl works (the palette atlas shaders compiled) */
int be_rv_ok(void);                                /* BeDraw.rv works (the per-vertex clamp shaders compiled) */
int be_rvatl_ok(void);                             /* BeDraw.rv and .atl together work (--glyphbatch 2: Vtx.q's MINU /
                                                      MAXU carry the atlas row in their bits 10..15 / 10..12) */                           /* BeDraw.shuf works (sceGxm: a fragment program reading the target) */
void be_stats(void);                               /* the back-end's own counters, to the log */

#endif
