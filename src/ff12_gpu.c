/* ff12_gpu.c - the GPU back-end of the GS model, above a graphics API (ff12_gpu_be.h: OpenGL ES 2 or sceGxm). See
 * ff12_gpu.h for the ownership of GS memory pages.
 *
 * Render targets: one RGBA8 target per FRAME base page (width FBW * 64, height 512), GS (x, y) at pixel (x, y); depth:
 * one depth buffer per ZBUF base page, used when a draw tests or writes depth. Colour channels are stored
 * as the GS's 0..255; alpha in the "alpha / 128" domain (0x80 = 1.0, larger values clamp) so that GL's blend factors
 * read it directly - decoded textures carry their alpha as 0..255 and a uniform tells the shader which it is.
 * Primitives are batched by GS state (a key of the registers that matter) and flushed on a change of state.
 * Textures: decoded on the CPU from GS memory (CLUT and TEXA applied) into a cache keyed by TEX0 + CLUT version and
 * checked against the version stamps of the pages they cover; a CT32 texture that is a render target is bound
 * directly. The GS texture functions, the alpha test and the coordinate wrap run in the fragment shader. */
#include <math.h>
#ifndef HLE_VITA
#include <execinfo.h>
#endif
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_defaults.h"
#include "hle_prof.h"
#include "ff12_gz.h"
#include "ff12_gpu.h"
#include "ff12_gpu_be.h"
#include "ff12_fxp.h"
#include "ff12_intake.h"
#include "ff12_b2.h"
#include "ff12_cenv.h"
#include "ff12_cchar.h"
#include "ff12_gsp.h"
#include "ff12_prod.h"
#include "ff12_bt.h"
#ifndef HLE_VITA
void ch0_ev_site(int line);                        /* (CH0 census: which GS-side entries bumped ff12_gs_ev) */
#define CH0_EV() do { ff12_gs_ev++; ch0_ev_site(__LINE__); } while (0)
#else
#define CH0_EV() do { ff12_gs_ev++; } while (0)
#endif
#ifndef HLE_VITA
#include "ff12_b1.h"                               /* host debug: path B's checker (FF12_B1CHECK) */
#endif

/* host FF12_ICOUNT: the back-end's own instructions (the GL driver's work on this thread: vertex shading, state,
   texture uploads), counted apart from the GS side's (the Vita's sceGxm back-end costs differently) */
#include "ff12_icount.h"
#include "ff12_loudfb.h"
#include "ff12_e4rec.h"
#ifndef HLE_VITA
static uint64_t icb_t;
static inline void icb_begin(void) { if (ff12_ic_on == 1) icb_t = ff12_ic_read(); if (ff12_gz_ic) ff12_gz_be(1); }
static inline void icb_end(void) { if (ff12_gz_ic) ff12_gz_be(0); if (ff12_ic_on == 1) { ff12_ic_be += ff12_ic_read() - icb_t - ff12_ic_pair; ff12_ic_n_be++; } }
#endif
/* debug (host): FF12_TEXCHECK=<frame>[:<frames>]: a CPU copy of every GPU texture's contents; each CLUT-texture batch
   in the window compares the texels it samples with GS memory's (stale texture contents logged with how they came) */
#ifndef HLE_VITA
static int tc_state = -1;
static long long tc_from, tc_n = 1;
static int tc_on(void)
{
    if (tc_state < 0) {
        const char *ev = getenv("FF12_TEXCHECK");
        tc_state = ev != NULL;
        if (ev) { tc_from = atoll(ev); const char *c = strchr(ev, ':'); if (c) tc_n = atoll(c + 1); }
    }
    return tc_state;
}
typedef struct { BeTex *t; int w, h, bpp; uint8_t *px; } TcSh;
#define TC_N 8192
static TcSh tc_sh[TC_N];
static TcSh *tc_find(BeTex *t, int make)
{
    if (!t) return NULL;
    uint32_t h = (uint32_t)(((uintptr_t)t >> 4) * 2654435761u) & (TC_N - 1);
    for (int i = 0; i < TC_N; i++, h = (h + 1) & (TC_N - 1)) {
        if (tc_sh[h].t == t) return &tc_sh[h];
        if (!tc_sh[h].t) { if (!make) return NULL; tc_sh[h].t = t; return &tc_sh[h]; }
    }
    return NULL;
}
static BeTex *tc_tex_new(int w, int h, int fmt, const void *px)
{
    icb_begin();
    BeTex *t = be_tex_new(w, h, fmt, px);
    icb_end();
    if (t && tc_on()) {
        TcSh *c = tc_find(t, 1);
        if (c) {
            free(c->px);
            c->w = w; c->h = h; c->bpp = fmt == BE_L8 ? 1 : 4;
            c->px = calloc((size_t)w * h, (size_t)c->bpp);
            if (c->px && px) memcpy(c->px, px, (size_t)w * h * c->bpp);
        }
    }
    return t;
}
static void tc_tex_write(BeTex *t, int x, int y, int w, int h, const void *px)
{
    icb_begin();
    be_tex_write(t, x, y, w, h, px);
    icb_end();
    TcSh *c = tc_on() ? tc_find(t, 0) : NULL;
    if (!c || !c->px) return;
    for (int yy = 0; yy < h; yy++)
        if (y + yy < c->h && x < c->w)
            memcpy(c->px + ((size_t)(y + yy) * c->w + x) * c->bpp, (const uint8_t *)px + (size_t)yy * w * c->bpp,
                   (size_t)(x + w <= c->w ? w : c->w - x) * c->bpp);
}
static void tc_tex_free(BeTex *t)
{
    TcSh *c = tc_on() ? tc_find(t, 0) : NULL;
    if (c) {   /* (deleted the simple way: the slot keeps a tombstone pointer that is never a live texture again) */
        free(c->px); c->px = NULL; c->w = c->h = 0;
    }
    icb_begin();
    be_tex_free(t);
    icb_end();
}
#define be_tex_new tc_tex_new
#define be_tex_write tc_tex_write
#define be_tex_free tc_tex_free
#endif

/* --shuffle N: FF12's channel-shuffle sweeps (CT16 8 x 8 self-copies, gpu_shuffle) collected and drawn as one draw
   when anything else touches the GPU (SHUF_SYNC before every back-end call here; ff12_gpu_flush) */
static int shuf_n;
static int nbv, nnv;                               /* (the batch: its GS / native vertices, below) */
static void shuf_flush(void);
static void gsp_flushed(int why, uint64_t draws, uint64_t verts);   /* (--gsprog, below) */
extern int ff12_gpdbg;                            /* (--gpdbg, below) */
static uint16_t gsp_btag_now(void);
#define SHUF_SYNC() (shuf_n ? shuf_flush() : (void)0)
static int dst_run;                                /* (--dstencil, below) */
static int c3_nseg, c3_in, c3_other = 1;           /* --c3 (ff12_gpu_c3_on, below); c3_other: drawn since */
static inline void c3_before(uint64_t frame, uint64_t tex0);
static inline void c3_before_page(uint32_t bp);
static inline void c3_before_all(void);
static struct BeRt *c3_ov;                         /* the flush's texture instead of TEX0's (a light mask's snapshot) */
static int c3_ovw, c3_ovh;
static float c3_bb[4];                             /* its triangles' box (window pixels): the pages marked drawn */
static int c3_bbv;
/* --c3 2 (below): the flush's target instead of FRAME's (a mask atlas), the shift of its vertices into a slot, the
   scissor's limit there (inclusive) or the whole atlas (c3x_full); c3_ov's offset in its target, its texture size the
   whole atlas (c3_ovfull) */
static struct BeRt *c3x_rt;
static int c3x_dx, c3x_dy, c3x_box[4], c3x_full, c3_ox, c3_oy, c3_ovfull;
static int c3b_take(void);                         /* 1: the batch taken (a 1fe draw kept for later), 0: draw it */
static inline void c3b_note(uint64_t frame);
static void c3b_miss(const void *k);
static int c3b_shuf_copy(uint32_t bp);             /* 1: a shuffle copy of 1fe, noted */
extern int ff12_shuffast;                          /* (--shuffast, below) */
extern uint64_t ff12_shuffast_n;
static inline int c3b_kind(uint64_t frame);        /* (--c3 2: a light-mask chain target, below) */
#ifndef HLE_VITA
/* debug (host): FF12_SCENETRACE=<file>:<first frame>:<frames>: a model of the sceGxm back-end's scenes (one open scene;
   a draw into another target, a depth buffer change, a draw sampling its own target, a CPU read of a busy target, the
   present every 2nd vblank end it) run on the back-end calls made here, and in that window every call written to
   <file>: draws (target, depth, what is sampled, program, box), read-backs, scene ends with their reason. The model's
   scene counts per presented frame are logged every 300 frames (SCENEMODEL lines) to check it against the device. */
static void sct_draw(const BeDraw *d, int native, int nv);
static void sct_rt_write(BeRt *r, int x, int y, int w, int h);
static void sct_rt_read(BeRt *r, int x, int y, int w, int h);
static void sct_rt_free(BeRt *r);
static void sct_key(const void *k);               /* the batch's Key (flush) */
static void sct_vbox(const BeDraw *d, const void *v, int nv);
#define be_draw(d, v, n) (SHUF_SYNC(), sct_vbox((d), (v), (n)), sct_draw((d), 0, (n)), icb_begin(), be_draw((d), (v), (n)), icb_end())
#define be_draw_i(d, v, nv, idx, ni) (SHUF_SYNC(), sct_vbox((d), (v), (nv)), sct_draw((d), 0, (ni)), icb_begin(), be_draw_i((d), (v), (nv), (idx), (ni)), icb_end())
#define be_draw_native(d, u, v, nv, idx, ni) (SHUF_SYNC(), sct_draw((d), 1, (ni)), icb_begin(), be_draw_native((d), (u), (v), (nv), (idx), (ni)), icb_end())
/* (indexed GS batches are the model's draws too: 8f77514's model did not count them - the shadow projection's) */
#define be_draw_batch(d, v, nv, idx, ni, u)                                                                               (SHUF_SYNC(), ((u) ? (void)0 : sct_vbox((d), (v), (nv))), sct_draw((d), (u) != NULL, (u) || (idx) ? (ni) : (nv)), icb_begin(), be_draw_batch((d), (v), (nv), (idx), (ni), (u)), icb_end())
#define be_draw_native2(d, u, v, nv, idx, ni) (SHUF_SYNC(), sct_draw((d), 1, (ni)), icb_begin(), be_draw_native2((d), (u), (v), (nv), (idx), (ni)), icb_end())
#define be_draw_native_s(d, u, v, nv, idx, ni) (SHUF_SYNC(), sct_draw((d), 1, (ni)), icb_begin(), be_draw_native_s((d), (u), (v), (nv), (idx), (ni)), icb_end())
#define be_draw_char(d, u, v, idx, ni, sb, ns) (SHUF_SYNC(), sct_draw((d), 1, (ni)), icb_begin(), be_draw_char((d), (u), (v), (idx), (ni), (sb), (ns)), icb_end())
#define be_rt_write_begin(r) (SHUF_SYNC(), be_rt_write_begin(r))
#define be_rt_write(r, x, y, w, h, px) (SHUF_SYNC(), sct_rt_write((r), (x), (y), (w), (h)), icb_begin(), be_rt_write((r), (x), (y), (w), (h), (px)), icb_end())
#define be_rt_read(r, x, y, w, h, px) (SHUF_SYNC(), sct_rt_read((r), (x), (y), (w), (h)), icb_begin(), be_rt_read((r), (x), (y), (w), (h), (px)), icb_end())
#define be_rt_free(r) (SHUF_SYNC(), sct_rt_free(r), be_rt_free(r))
#define be_rt_handle(r) (SHUF_SYNC(), be_rt_handle(r))
static int sct_skip;                               /* the next draw is not the model's (--shuffle 2 without a reading
                                                      fragment program: sceGxm would draw no snapshot) */
static BeRt *sct_rt_new(BeRt *r, int w, int h);
#define be_rt_new(w, h) sct_rt_new(be_rt_new((w), (h)), (w), (h))
static const char *sct_kind = "?";                /* what the next be_draw is: gs, nat, shuf, shufsnap, cpysnap */
static int sct_box[4];                             /* its pixels (flush: box within the scissor) */
static int sct_box_ok;
static void sct_frame(void);
#else
#define sct_frame() ((void)0)
#define be_draw(d, v, n) (SHUF_SYNC(), be_draw((d), (v), (n)))
#define be_draw_i(d, v, nv, idx, ni) (SHUF_SYNC(), be_draw_i((d), (v), (nv), (idx), (ni)))
#define be_draw_native(d, u, v, nv, idx, ni) (SHUF_SYNC(), be_draw_native((d), (u), (v), (nv), (idx), (ni)))
#define be_draw_batch(d, v, nv, idx, ni, u) (SHUF_SYNC(), be_draw_batch((d), (v), (nv), (idx), (ni), (u)))
#define be_draw_native2(d, u, v, nv, idx, ni) (SHUF_SYNC(), be_draw_native2((d), (u), (v), (nv), (idx), (ni)))
#define be_draw_native_s(d, u, v, nv, idx, ni) (SHUF_SYNC(), be_draw_native_s((d), (u), (v), (nv), (idx), (ni)))
#define be_draw_char(d, u, v, idx, ni, sb, ns) (SHUF_SYNC(), be_draw_char((d), (u), (v), (idx), (ni), (sb), (ns)))
#define be_rt_write_begin(r) (SHUF_SYNC(), be_rt_write_begin(r))
#define be_rt_write(r, x, y, w, h, px) (SHUF_SYNC(), be_rt_write((r), (x), (y), (w), (h), (px)))
#define be_rt_read(r, x, y, w, h, px) (SHUF_SYNC(), be_rt_read((r), (x), (y), (w), (h), (px)))
#define be_rt_free(r) (SHUF_SYNC(), be_rt_free(r))
#define be_rt_handle(r) (SHUF_SYNC(), be_rt_handle(r))
#endif

int ff12_gpu_on;
int ff12_gpu_rtsync = FF12_DEF_RTSYNC, ff12_gpu_disable, ff12_gpu_rtmem, ff12_gpu_null, ff12_gpu_fsvar = 1, ff12_gpu_fbprobe;
int ff12_gpu_busy_opt = FF12_DEF_GPUBUSY;          /* --gpubusy (sceGxm) */
int ff12_gpu_onepass = FF12_DEF_ONEPASS;           /* --onepass 1: two-pass alpha tests in one pass where they can be */
int ff12_gpu_twopass = FF12_DEF_TWOPASS;           /* --twopass N: how second passes are drawn (key_p2_none, back-ends) */
/* --envdiag N (DIAGNOSTIC, default 0; every value changes the picture): one GPU cost removed from the environment's
   native draws (--cenv arena, kind 3; BeDraw.env) only, to measure it on the device with --gpuprof: 1 the env textures
   replaced by a 1x1 texture (texture bandwidth / cache), 2 no alpha test and no second pass (discard / two-pass cost),
   3 a minimal fragment shader (vertex colour only: no texture, no discard, no scissor test), 4 the env drawn into a 1x1
   pixel viewport (vertex + setup only, no fill), 5 the env textures sampled from a half-size copy (texture footprint),
   6 no scissor test in the env's fragment shader (its discard; the env may then draw outside the scissor). 1-4 and 6
   are the sceGxm back-end's (ff12_gpu_gxm.c), 5 is here (ct_half) */
int ff12_envdiag;
/* --envmip N (default 0): the env's native textures (--cenvn) with mip chains, made when they are defined (ct_mips), and
   the env draws sample them at the nearest level (point; the sceGxm back-end's V_MIP): minified env textures read
   texels close together instead of thrashing the texture cache. Level 0 (magnified and 1:1 surfaces) is the texture as
   before; smaller levels differ from the GS's point sampling of the full texture only in which texel a minified pixel
   picks (image quality: less shimmer). 1: each level's texel the level above's (2x, 2y) - CLUT indices and alphas stay
   the texture's own (alpha tests unchanged in kind); 2: as 1, but direct-colour (RGBA8) levels the 2x2 average. Not
   for REGION_REPEAT (wrap 3) draws (level 0 there) */
int ff12_envmip;
/* --envtri 1 (default 0, sceGxm back-end): the --envmip chains' sampler blends between the two nearest levels
   (SCE_GXM_TEXTURE_MIP_FILTER_ENABLED; min/mag stay point) instead of switching level at a hard edge (a visible line
   across long receding floors). Not for shader-palette (L8) chains: blended indices would pick wrong palette rows */
int ff12_envtri = FF12_DEF_ENVTRI;   /* --envtri (Vita default 1: ff12_defaults.h) */
/* --envate 1 (default 0): an env batch's alpha test left out where it cannot fail (exact): the alpha the shader tests
   (env_ate_free: the texture function of the texel alpha and the vertex alpha) has a range from the texture's alphas
   (CsTex.amin / amax: the palette entries its texels use, or its RGBA8 texels, as converted with this TEXA) and the
   batch's vertex alphas (CsMesh.arng per mesh batch, through the colour scale and clamp of the native vertex shader),
   and every value in it passes ATST / AREF: then the first pass draws without the test (no discard) and the second
   pass (AFAIL) draws nothing, so it is left out too.
   --envsc 1 (default 0): an env batch whose pixels all lie inside the scissor (env_sc_inside: the box of its vertices'
   positions, CsMesh.box per mesh batch, projected by the batch's transform: every corner in front, the projected box
   inside the scissor with 1/16 pixel to spare) is drawn without the shader's scissor test (BeDraw.scin; exact).
   --hrep N (default 0, sceGxm): REPEAT-wrapped axes wrapped by the sampler, not the shader (BeDraw.hrep; exact for a
   power-of-two texture of its own size): 1 the env batches, 2 every draw the back-end finds eligible */
int ff12_envate = FF12_DEF_ENVATE, ff12_envsc, ff12_hrep = FF12_DEF_HREP;
int ff12_cutz = FF12_DEF_CUTZ;                     /* --cutz N (lane CUTZ, default 0): env cut-out depth pre-pass drawn front to
                                                      back (ff12_gpu_gl.c / vita/ff12_gpu_gxm.c cz_*) */
static uint64_t cnt_eate_free, cnt_eate_kept, cnt_esc_in, cnt_esc_out;
/* --keynorm 1 (host FF12_KEYNORM=1, default 0): the batch key holds only the GS state the draw uses (see key_norm), and
   a REGION_CLAMP whose primitive samples inside its region is a plain CLAMP (glyphs: one batch, not one per glyph) */
int ff12_gpu_keynorm = -1;
/* --flushwhy 1 (host FF12_FLUSHWHY=1, default 0): batch-key changes by register field in the stats (the flushes by
   reason are counted always) */
int ff12_gpu_flushwhy = -1;
static int keynorm_on(void)
{
    if (ff12_gpu_keynorm < 0) { const char *e = getenv("FF12_KEYNORM"); ff12_gpu_keynorm = e ? *e == '1' : FF12_DEF_KEYNORM; }
    return ff12_gpu_keynorm;
}
int ff12_gpu_keynorm_on(void) { return keynorm_on(); }   /* (B2's VIF1 side: the same key) */
/* --glyphbatch 1 (host FF12_GLYPHBATCH=1, default 0; with --keynorm 1, where the back-end has be_rv_ok): a draw with
   UVs whose CLAMP is REGION_CLAMP on an axis (the other REGION_CLAMP or CLAMP) carries its clamp rectangle per vertex
   (Vtx.q / Vtx.w as 4 x uint16: MINU MAXU MINV MAXV; a CLAMP axis 0 .. size - 1, as the shader clamps it) and its key
   the mark CLAMP_RV instead of the rectangle; the fragment shader clamps floor(u), floor(v) to the vertex's rectangle
   (the same maths as the uniform's). So a string's glyphs (each its own REGION_CLAMP) are one batch, not a flush each.
   A draw whose key is CLAMP / CLAMP (or a REGION_CLAMP clamp_inside made one) joins a queued per-vertex batch of the
   same state with its own rectangle. The batch's texels (tex_get's rectangle): the union of its draws' (rvb).
   --glyphbatch 2 (exact; with --clutatlas N, where the back-end has be_rvatl_ok): such a draw takes its palette from
   the atlas too (ca_key), the row in the rectangle's high bits (MINU bits 10..15 its low 6 bits, MAXU bits 10..12 its
   high 3; the shader splits them, the rectangle's values being 10-bit) - so a CSA / CLUT change between per-vertex
   clamp draws does not end the batch, nor does a change between a REGION_CLAMP draw and a CLAMP one that took the
   atlas (the battle HUD, EFFECTS_CENSUS E9: each element its own palette slot and clip region) */
int ff12_gpu_glyphbatch = -1;
static int gb_state = -1;
int ff12_gpu_gb_asked(void)                        /* (the back-ends: make the per-vertex clamp shaders) */
{
    if (ff12_gpu_glyphbatch < 0) { const char *e = getenv("FF12_GLYPHBATCH"); ff12_gpu_glyphbatch = e ? atoi(e) : FF12_DEF_GLYPHBATCH; }
    return ff12_gpu_glyphbatch > 0;
}
static int gb_on(void)
{
    if (gb_state >= 0) return gb_state;
    ff12_gpu_gb_asked();
    gb_state = ff12_gpu_glyphbatch > 0 && keynorm_on() && be_rv_ok();
    if (ff12_gpu_glyphbatch > 0)
        LOG("GPU: --glyphbatch %d: %s\n", ff12_gpu_glyphbatch,
            gb_state ? "on (REGION_CLAMP per vertex)" : "OFF (needs --keynorm 1 and the back-end's per-vertex clamp shaders)");
    return gb_state;
}
#define CLAMP_RV (1ull << 63)                      /* (a key's CLAMP: the rectangle per vertex; WMS = WMT = 2) */
static int rva_state = -1;                         /* --glyphbatch 2 on (the back-end's shaders there) */
static uint64_t cnt_rva_draws, cnt_rva_join;
static int rva_on(void)
{
    if (rva_state >= 0) return rva_state;
    rva_state = ff12_gpu_glyphbatch >= 2 && be_rvatl_ok();
    if (ff12_gpu_glyphbatch >= 2)
        LOG("GPU: --glyphbatch %d: %s\n", ff12_gpu_glyphbatch, rva_state ? "per-vertex clamp batches take atlas palettes"
            : "OFF for the atlas palettes (needs --clutatlas and the back-end's shaders)");
    return rva_state;
}
static int rv_cur;                                 /* the draw being put has its rectangle per vertex (rv_pk) */
static uint16_t rv_pk[4];                          /* MINU MAXU MINV MAXV (Vtx.q, Vtx.w) */
static int rv_ur[4];                               /* the texels the draw samples at most: columns, rows (first, last) */
static int rvb[4] = {1 << 30, -1, 1 << 30, -1};    /* the queued batch's: the union of its draws' rv_ur */
/* the texture pages its draws sample (bit py * pgx + qx of the texture's page grid; rvb_pm_ok 0: not kept - a grid of
   more than 512 pages, or a draw whose pages were not marked): tex_get takes only those (tfr_pm), not every page of
   the union's rectangle (a string's glyphs lie apart in the atlas) */
static uint64_t rvb_pm[8];
static int rvb_pm_ok = 1, rv_pg[4];                /* rv_pg: the draw's pages (first column, last, first row, last) */
static int rv_pgx;                                 /* (-1: the draw's grid is too large to mark) */
static uint64_t cnt_rv_draws, cnt_rv_join, cnt_rv_batches;
static void rv_note(void)
{
    if (rv_ur[0] < rvb[0]) rvb[0] = rv_ur[0];
    if (rv_ur[1] > rvb[1]) rvb[1] = rv_ur[1];
    if (rv_ur[2] < rvb[2]) rvb[2] = rv_ur[2];
    if (rv_ur[3] > rvb[3]) rvb[3] = rv_ur[3];
    if (rv_pgx < 0) { rvb_pm_ok = 0; return; }
    for (int py = rv_pg[2]; py <= rv_pg[3]; py++)
        for (int qx = rv_pg[0]; qx <= rv_pg[1]; qx++) {
            int i = py * rv_pgx + qx;
            rvb_pm[i >> 6] |= 1ull << (i & 63);
        }
}
static void rvb_reset(void)
{
    rvb[0] = rvb[2] = 1 << 30; rvb[1] = rvb[3] = -1;
    memset(rvb_pm, 0, sizeof rvb_pm);
    rvb_pm_ok = 1;
}
/* tex_get's sampled pages beyond the rectangle (--glyphbatch: a per-vertex clamp batch's, while its texture is found) */
static uint64_t tfr_pm[8];
static int tfr_pm_on;
static inline int tfr_pg(int i) { return !tfr_pm_on || (i < 512 && ((tfr_pm[i >> 6] >> (i & 63)) & 1)); }
/* --clutrun 1 (host FF12_CLUTRUN=1, default 0): a queued native batch with a two-pass alpha test stays queued over a CLUT
   load that changes nothing, the primitives after it in a new run (both passes of each run in order: the draws the
   flush there made, without the flush) */
int ff12_gpu_clutrun = -1;
static int clutrun_on(void)
{
    if (ff12_gpu_clutrun < 0) { const char *e = getenv("FF12_CLUTRUN"); ff12_gpu_clutrun = e ? *e == '1' : FF12_DEF_CLUTRUN; }
    return ff12_gpu_clutrun;
}
static int flushwhy_on(void)
{
    if (ff12_gpu_flushwhy < 0) { const char *e = getenv("FF12_FLUSHWHY"); ff12_gpu_flushwhy = e && *e == '1'; }
    return ff12_gpu_flushwhy;
}
enum { FR_OTHER, FR_KEY, FR_FULL, FR_G2N, FR_N2G, FR_NKIND, FR_NUNI, FR_SBSPLIT, FR_CLUT_PRE, FR_CLUT_CHG, FR_MEMW,
       FR_RB, FR_CPY, FR_COPY, FR_SHUF, FR_DISPLAY, FR_B2, FR_B2PRE, FR_N };
/* --b2tex: ff12_gs.c's deferred transfers (below: b2t_tex) */
extern int gs_b2t_ndef, gs_b2t_state, ff12_b2t_noflush;
extern uint64_t gs_b2t_st[16], gs_b2t_by[8];
void gs_b2t_need(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, int why);
void gs_b2t_need_all(int why);
void gs_b2t_need_pm(const uint64_t *pm, int why);
int gs_b2t_query(uint32_t tbp, uint32_t tbw, int psm, int tw, int th, int c0, int c1, int r0, int r1, uint64_t *key, int *C,
                 uint64_t *cid);
void gs_b2t_decode(int psm, uint32_t tbp, uint32_t tbw, const int *C, uint8_t *out, int stride);
int gs_b2t_check(void);
int gs_b2t_fastq(void);
static int fr_cur;                                 /* the next flush's reason (set just before the call) */
int ff12_gpu_zalways_opt = FF12_DEF_ZALWAYS;       /* --zalways 1: ZTST ALWAYS + ZMSK draws without a depth buffer */

uint32_t gs_rd_pix(int psm, uint32_t bp, uint32_t bw, int x, int y);
void gs_decode_rgba(int psm, uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, uint64_t ta, uint32_t *out,
                    int stride);
void gs_decode_index(int psm, uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, uint8_t *out, int stride);
void gs_clut_rgba(int psm, uint64_t ta, uint32_t *out);
void gs_clut_rgba_n(int psm, uint64_t ta, uint32_t *out, int n);
void gs_wr_pix(int psm, uint32_t bp, uint32_t bw, int x, int y, uint32_t v);
void gs_put_rect32(uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, const uint32_t *px, int stride, uint32_t skip,
                   const uint8_t *amap);
extern uint32_t gs_clut_ver;
extern uint64_t gs_clut_sname[16];                 /* (--clutatlas 2: the CLUT buffer's slices' names) */
extern uint32_t gs_clut[256];
extern uint8_t gs_clut16[256];

enum { CT32 = 0, CT24 = 1, CT16 = 2, CT16S = 10, T8 = 19, T4 = 20, T8H = 27, T4HL = 36, T4HH = 44,
       Z32 = 48, Z24 = 49, Z16 = 50, Z16S = 58 };

/* ------------------------------------------------------------------ pages: ownership and versions */
static uint32_t page_ver[512];                     /* stamp of the last CPU-side write */
static uint32_t pv_gen;                            /* bumped whenever page_ver changes (a flush's target check) */
/* --mkdefer 1 (rthreads, default 0; exact): B2's fast flush leaves its page marks (mk_begin / for_pages / mk_end over the
   scissor box) pending; the next fast flush with the same box, target and page list adds its rounds to them (mk_end(a)
   then mk_end(b) over one list = mk_end(a + b)). Every function that reads or writes the page state (page_rt, page_tag,
   pg_ep, pg_chg, us_pgen, page_mblk, page_pblk and their counters) applies the pending marks first (MK_SYNC), so they
   all see the state the marks one by one leave */
#ifndef FF12_DEF_MKDEFER
#define FF12_DEF_MKDEFER 0
#endif
int ff12_mkdefer = FF12_DEF_MKDEFER;
static struct { int on; uint32_t fbp, fbw, reps; int fpsm, x0, y0, x1, y1; const void *rt;
               int gs; uint32_t gbwp; int gpy0, gpy1, gpx0, gpx1; uint64_t bm[8]; } mkp;   /* (gs: --mkgs's pending marks, keyed by their page ranges) */
static uint64_t cnt_mkd[3];                        /* fast-flush marks: deferred, joined to the pending ones, applied */
/* batch 1, lane A switches (default 0, each read once; args.txt or the host env FF12_<NAME>):
   --mkgs 1 (A3): the GS-model flush's page marks (one box, no runs) left pending like --mkdefer's, joined when the next
     flush marks the same pages of the same target
   --tgwalk0 1 (A1): tex_get without its debug find_dirty page walk (it only fed one LOG line, 24 textures)
   --tgmemo 1 (A2): tex_get's last-hits memo, each entry valid while no input of the hit can have changed; 2: check mode
     (the full lookup always runs and its result is compared with the memo's: TGMEMO lines, mismatches must stay 0)
   --putfast 1 (A5), --rtvfast 1 (A4), --statint N (A7: the periodic stats every N frames, default 600) */
static int b1a_mkgs = -1, b1a_tgwalk0 = -1, b1a_tgmemo = -1, b1a_putfast = -1, b1a_rtvfast = -1, b1a_statint = -1;
/* batch 7 lane MT: --tgver 1 (default 0; args.txt or the host env FF12_TGVER): --tgmemo's entries are not dropped by a
   write to their pages (TGM_TOUCH, tgm_u kept 0) but checked at each use against the pages' current state, as the full
   lookup's plain hit checks them: no page a target's (page_rt: the read-back), the pages' largest version recomputed
   (acc_max_ver's) and the entry's texture stamp against it; the other checks as before. A failed check is a miss (the
   entry stays, and the full lookup's next plain hit of the key takes its slot again). 2: as 1, and the "no new or
   re-keyed texture entry" check, when its set's tix_set count moved, made again by asking the index (tix_find): the
   entry is still the key's first candidate (host g13 with 1: 54 % of lookups failed that count; a 12-bit per-key
   count did no better - the keys' own entries are set again). 3: as 2, and a plain hit on candidate j <= 4 is memoised
   too when the j candidates before it have no per-page stamps (pst): at use each must still be the key's and have its
   stamp below the pages' largest version (so the full lookup passes over it, as it did) */
static int b7_tgver = -1;
/* batch 2, lane G switches (default 0, read once; args.txt or the host env FF12_<NAME>):
   --kickmemo 1 (C4): a GS-model draw (gpu_draw_) whose key cache did not change since the last one, with the same PRIM,
     where that one's key took none of the vertex- or state-dependent forms (clamp_inside, --glyphbatch's rectangle, the
     palette atlas) and the batch it joins needs no flush: its key and flush checks are skipped (km_*). 2: check mode -
     both paths run, the slow path's results compared with the memo's (KICKMEMO lines, LOUD on a mismatch)
   --rkvif 1 (R1): B2 records' raw / normalised keys built on the VIF1 side into the record (ff12_b2.c), the GS side
     only fills the CLUT version; 2: check mode (both, LOUD on a mismatch) */
static int b2g_km = -1;
int ff12_rkvif = -1;
/* batch 3, lane G switches (default 0, read once; args.txt or the host env FF12_<NAME>); each 2 = check mode (both paths, LOUD):
   --uskqm 1 (G1): ff12_gpu_upskip_ok's queued-batch page mask cached by the batch's (frame, zbuf, scissor)
   --memrdpg 1 (G2): mem_read_ returns at once when no page of the texture's rectangle belongs to a render target
   --usmark 1 (G3): us_mark takes the blocks of the any_blocks call just made for the transfer, not blk_at again
   --cidmemo 1 (G4): texpool_image's tex_cid by (tbp, tbw, psm, tw, th) memo, valid while the pages' block names are unchanged
   --triskey 1 (G5): tris_key's Key built once and compared once against bkey (a changed flag) */
/* batch 4, lane MQ switches (default 0 unless noted, each read once; args.txt or the host env FF12_<NAME>):
   --histoff 1 (M1): hist_add returns at once unless FF12_GPU_HIST is set (its output is printed only then)
   --palcache N (M2): the palette texture of ff12_gpu_flush kept in N slots by name (see the code)
   --t4pal16 1 (M3): T4 palettes converted for 16 entries
   --k4slot 1 (M4): kind-4 flushes build their k4c entries in place
   --unxlazy 1 (M5): the unx / un2x copies made only where they are used
   --tfcensus 0 (M6): the --texfilt split census at the flush head left out (default 1: as before) */
/* batch 5, lane B switches (default 0, each read once; args.txt or the host env FF12_<NAME>):
   --bigcen 1 (B0, a census; draws nothing differently; --bigcen F > 1: from frame F on): the big host -> local transfers (w x h >= 64 K px) - per transfer
     its data's hash against the last four at that destination, upskip's verdict, the direct-update outcome of each
     texture of its layout and the time split (ff12_gpu_mem_written / between / ff12_gpu_image / be_tex_write); a log
     line per transfer (the first 2000) and a summary with the GPU stats */
static int b5b_bigcen = -1;
/* --atlasame 1 (batch 6 K2; default 0; exact): a big host -> local transfer (w x h >= 64 K px: the font atlas, 640 x 226 and
   640 x 262 T4 at 2a00, sent every second frame in g9 / g13) takes --lazyup 1's rule - no flush of the queued batch when it
   draws (frame, depth, texture) none of the pages the transfer writes (lzu_keep) - without the switch for all transfers.
   The census (--bigcen, FF12_LZDIAG) says why --upskip refuses these: memory never holds the atlas when it comes (the
   game rewrites 16 of its blocks with two 64 x 64 T8 uploads at the same base between sends, and 14 rows of the seam
   with a 424 x 28 patch), so the write is real; only the flush is a choice, and in half the sends it is made for a batch
   that touches none of those pages. 0: as before */
static int k6_ame = -1;
static uint64_t cnt_k6_ame;
/* --uicamemo 1 (batch 6 K1; default 0; exact): tris_key's memo of the palette-atlas key for consecutive ui_kick runs (--kickmemo's
   atlas case: km.ok == 2). The last run took an atlas key (ca_key: a row, forced by --uinative's owed load or looked up) and read
   no vertex (clamp_inside's conditions are false for kc; rv_key_ reads vertices only when it returns 1, and it returned 0, which
   depends on kc, bkey (unchanged: no flush), a queued batch of this model (the last run joined one) and gs_hud: the same); a run with the same PRIM and kc
   (kc_seq, the key cache's own hit test), the same forced row (or the lookup's cached row), no GS-side entry between (ff12_gs_ev,
   gs_b3_rec) and no flush (ca_bser) takes the key the steps would make: the last run's final key, with its --tfrows tag
   recomputed (it must be the same), keq 1 (the batch's key is that key). 2: check mode - the steps run, then compared (UICAMEMO) */
static int k6_ucm = -1;
/* --bigsame 1 (B1): a direct update that writes a texture whole (at 0,0, its full size, every row: the texture's
     contents are then a function of the transfer's data alone) and whose block names leave some blocks unnamed (a target
     owns one of its pages: memory's blocks there stay unnamed, so tex_cid never repeats) is named by its data instead -
     the data hash with the format and size. The pool then finds the texture that holds that data already (or the entry
     the texture is attached to has that name: no write). Everything that writes a pooled texture in place renames it
     (tp_dir, the decodes), so a name made this way stays true; decode lookups (tex_cid of memory's block names) never
     meet it. The board's 512x512 T8 (the same data each frame, one page shared with a target) was written whole each
     vblank. Exact given the 64-bit hash (the --upskip assumption) */
static int b5b_bigsame = -1;
static uint64_t cnt_bigsame[3];                    /* named by data, of them held already / found pooled */
static int bigsame_on(void)
{
    if (b5b_bigsame < 0) { const char *e = getenv("FF12_BIGSAME"); b5b_bigsame = e ? atoi(e) : FF12_DEF_BIGSAME; }
    return b5b_bigsame > 0;
}
/* batch 6, lane WF switches (default 0, read once; args.txt or the host env FF12_<NAME>):
   --tfcen 1 (F0, a census; draws nothing differently): the flush's texture stage by path - per textured flush the
     env-texture / movie / target lookups (tex_from_rt_ by path: not a CT32 / CT24 page-aligned texture, no target, refused,
     the first page's target, found by the list scan, found and uploaded) and tex_get by outcome (memo hit, hit, hit-pages,
     ctag, pool, lazyrd, pages, pages-part, whole, other; --b2tex's own) plus the memo entries refused for a target's page;
     GZ zones ft_tfr / ft_tget around the two calls (--rtprof / --gsprof). A TFCEN line with the GPU stats
   --prlog N (W0, Vita, a census): every N vblanks a PRLOG line - the presents' time by part (B2 sync, c3, the display flush,
     display_rt, the pack's rest, the core's GXM present) per present, and its slowest present; GZ sub-zones pr_* inside
     rec_present are on with any --rtprof / --gsprof (no switch: zones only) */
int b6w_prlog = -1;
static int b6f_tfcen = -1;
static uint64_t cnt_tfc[32];                       /* --tfcen: [0] textured flushes [1] env texture hits [2] movie hits; tex_from_rt_
                                                      [3] quick no [4] no target [5] refused [6] first page's target [7] found
                                                      [8] found + upload; tex_get [9] memo hit [10] hit [11] hit-pages [12] ctag
                                                      [13] pool [14] lazyrd [15] pages [16] pages-part [17] whole [18] other
                                                      [19] --b2tex's; [20] memo entries refused (a target's page) [21] tex_get calls */
static int tfc_path;                               /* (--tfcen: tex_from_rt_'s path, 3..8) */
uint64_t ff12_pr_us[8];                            /* (--prlog, us since its last line: [0] B2 sync [1] c3 [2] the display flush
                                                      [3] display_rt [4] the pack's whole display_tex (hle_pack_display_tex) */
static int b4q_k2place = -1;                        /* --k2place 1 (Q4): kind-2 batches built in the batch room (be_draw_batch2) */
static int b4m_histoff = -1, b4m_palcache = -1, b4m_t4pal16 = -1, b4m_k4slot = -1, b4m_unxlazy = -1, b4m_tfcensus = -1;
static int b3g_uskqm = -1, b3g_memrdpg = -1, b3g_usmark = -1, b3g_cidmemo = -1, b3g_triskey = -1;
static uint64_t cnt_b3g[16];                       /* counters: [0] uskqm hits [1] mismatches, [2] usmark list used [3] mismatches, [4] memrdpg early exits
                                                      [5] mismatches, [6] triskey one-compare runs [7] mismatches, [8] cid hits [9] misses [10] mismatches,
                                                      [11] lzu_keep mask hits [12] mismatches */
#ifdef HLE_VITA
#define B1A_DEF_TGWALK0 FF12_DEF_TGWALK0
#define B1A_DEF_TGMEMO FF12_DEF_TGMEMO
#define B1A_DEF_RTVFAST FF12_DEF_RTVFAST
#define B1A_DEF_STATINT FF12_DEF_STATINT
#else
#define B1A_DEF_TGWALK0 0
#define B1A_DEF_TGMEMO 0
#define B1A_DEF_RTVFAST 0
#define B1A_DEF_STATINT 600
#endif
static int b1a_env(const char *n, int def) { const char *e = getenv(n); return e ? atoi(e) : def; }
static void b1a_init(void)
{
    if (b1a_mkgs < 0) b1a_mkgs = b1a_env("FF12_MKGS", 0);
    if (b1a_tgwalk0 < 0) b1a_tgwalk0 = b1a_env("FF12_TGWALK0", B1A_DEF_TGWALK0);
    if (b1a_tgmemo < 0) b1a_tgmemo = b1a_env("FF12_TGMEMO", B1A_DEF_TGMEMO);
    if (b7_tgver < 0) b7_tgver = b1a_env("FF12_TGVER", FF12_DEF_TGVER);
    if (b1a_putfast < 0) b1a_putfast = b1a_env("FF12_PUTFAST", 0);
    if (b1a_rtvfast < 0) b1a_rtvfast = b1a_env("FF12_RTVFAST", B1A_DEF_RTVFAST);
    if (b1a_statint < 0) b1a_statint = b1a_env("FF12_STATINT", B1A_DEF_STATINT);
    if (b1a_statint < 1) b1a_statint = 600;
    if (b2g_km < 0) b2g_km = b1a_env("FF12_KICKMEMO", FF12_DEF_KICKMEMO);
    if (ff12_rkvif < 0) ff12_rkvif = b1a_env("FF12_RKVIF", 0);
    if (b3g_uskqm < 0) b3g_uskqm = b1a_env("FF12_USKQM", FF12_DEF_USKQM);
    if (b3g_memrdpg < 0) b3g_memrdpg = b1a_env("FF12_MEMRDPG", FF12_DEF_MEMRDPG);
    if (b3g_usmark < 0) b3g_usmark = b1a_env("FF12_USMARK", 0);
    if (b3g_cidmemo < 0) b3g_cidmemo = b1a_env("FF12_CIDMEMO", 0);
    if (b3g_triskey < 0) b3g_triskey = b1a_env("FF12_TRISKEY", FF12_DEF_TRISKEY);
    if (b4m_histoff < 0) b4m_histoff = b1a_env("FF12_HISTOFF", FF12_DEF_HISTOFF) && !getenv("FF12_GPU_HIST");
    else if (b4m_histoff > 0 && getenv("FF12_GPU_HIST")) b4m_histoff = 0;
    if (b4q_k2place < 0) b4q_k2place = b1a_env("FF12_K2PLACE", FF12_DEF_K2PLACE);
    if (b4m_palcache < 0) b4m_palcache = b1a_env("FF12_PALCACHE", 0);
    if (b4m_t4pal16 < 0) b4m_t4pal16 = b1a_env("FF12_T4PAL16", FF12_DEF_T4PAL16);
    if (b4m_k4slot < 0) b4m_k4slot = b1a_env("FF12_K4SLOT", FF12_DEF_K4SLOT);
    if (b4m_unxlazy < 0) b4m_unxlazy = b1a_env("FF12_UNXLAZY", FF12_DEF_UNXLAZY);
    if (b4m_tfcensus < 0) b4m_tfcensus = b1a_env("FF12_TFCENSUS", FF12_DEF_TFCENSUS);
    if (k6_ame < 0) k6_ame = b1a_env("FF12_ATLASAME", 0);   /* (batch 6 K2) */
    if (k6_ucm < 0) k6_ucm = b1a_env("FF12_UICAMEMO", 0);   /* (batch 6 K1) */
    if (b6f_tfcen < 0) b6f_tfcen = b1a_env("FF12_TFCEN", 0);
    if (b6w_prlog < 0) b6w_prlog = b1a_env("FF12_PRLOG", 0);
}
/* pack_main.c's argument chain: 1 when it took the switch (v = its value) */
int ff12_gpu_b1a_arg(const char *a, const char *v)
{
    if (!strcmp(a, "--mkgs")) b1a_mkgs = atoi(v);
    else if (!strcmp(a, "--tgwalk0")) b1a_tgwalk0 = atoi(v);
    else if (!strcmp(a, "--tgmemo")) b1a_tgmemo = atoi(v);
    else if (!strcmp(a, "--tgver")) b7_tgver = atoi(v);   /* (batch 7 lane MT) */
    else if (!strcmp(a, "--putfast")) b1a_putfast = atoi(v);
    else if (!strcmp(a, "--rtvfast")) b1a_rtvfast = atoi(v);
    else if (!strcmp(a, "--statint")) { b1a_statint = atoi(v); if (b1a_statint < 1) b1a_statint = 600; }
    else if (!strcmp(a, "--kickmemo")) b2g_km = atoi(v);
    else if (!strcmp(a, "--rkvif")) ff12_rkvif = atoi(v);
    else if (!strcmp(a, "--uskqm")) b3g_uskqm = atoi(v);
    else if (!strcmp(a, "--memrdpg")) b3g_memrdpg = atoi(v);
    else if (!strcmp(a, "--usmark")) b3g_usmark = atoi(v);
    else if (!strcmp(a, "--cidmemo")) b3g_cidmemo = atoi(v);
    else if (!strcmp(a, "--triskey")) b3g_triskey = atoi(v);
    else if (!strcmp(a, "--histoff")) b4m_histoff = atoi(v);
    else if (!strcmp(a, "--k2place")) b4q_k2place = atoi(v);
    else if (!strcmp(a, "--palcache")) b4m_palcache = atoi(v);
    else if (!strcmp(a, "--t4pal16")) b4m_t4pal16 = atoi(v);
    else if (!strcmp(a, "--k4slot")) b4m_k4slot = atoi(v);
    else if (!strcmp(a, "--unxlazy")) b4m_unxlazy = atoi(v);
    else if (!strcmp(a, "--tfcensus")) b4m_tfcensus = atoi(v);
    else if (!strcmp(a, "--atlasame")) k6_ame = atoi(v);   /* (batch 6 K2) */
    else if (!strcmp(a, "--uicamemo")) k6_ucm = atoi(v);   /* (batch 6 K1) */
    else if (!strcmp(a, "--rvrows")) { extern int ff12_rvrows; ff12_rvrows = atoi(v); }   /* (lane MENU MN3) */
    else if (!strcmp(a, "--bigcen")) b5b_bigcen = atoi(v);
    else if (!strcmp(a, "--bigsame")) b5b_bigsame = atoi(v);
    else if (!strcmp(a, "--tfcen")) b6f_tfcen = atoi(v);
    else if (!strcmp(a, "--prlog")) b6w_prlog = atoi(v);
    else if (!strcmp(a, "--ptskip")) { extern int ff12_ptskip; ff12_ptskip = atoi(v); }   /* (batch 8 FX0 b) */
    else if (!strcmp(a, "--fxp")) ff12_fxp = atoi(v);   /* (lane FXP, ff12_fxp.h) */
    else if (!strcmp(a, "--fxpdbg")) ff12_fxpdbg = atoi(v);
    else if (!strcmp(a, "--ptcen")) { extern int ff12_gpu_ptcen_arg(const char *); ff12_gpu_ptcen_arg(v); }   /* (batch 8 FX0) */
#ifdef HLE_VITA
    else { extern int ff12_b4q_arg(const char *, const char *); return ff12_b4q_arg(a, v); }   /* (lane Q, vita/ff12_gpu_gxm.c) */
#else
    else return 0;
#endif
    return 1;
}
/* A7: a periodic stats block's interval in frames (base: its usual one, for --statint 600) */
static inline uint64_t b1a_iv(uint64_t base) { if (__builtin_expect(b1a_statint < 0, 0)) b1a_init(); return base * (uint64_t)b1a_statint / 600u; }
static uint64_t cnt_mkg[3];                        /* --mkgs: deferred, joined, (applied: cnt_mkd[2]) */
static void mk_sync_(const char *who);
#define MK_SYNC() do { if (__builtin_expect(mkp.on, 0)) mk_sync_(__func__); } while (0)
static int16_t page_rt[512];                       /* render target (index + 1) whose drawing memory lacks; 0 = none */
/* --tgmemo (A2): tex_get's last hits. An entry is a texture lookup that was a plain hit (no read-back, no decode) with
   every input of that result unchanged since: its key (TEX0's TBP TBW PSM TW TH, TEXA where used; not the sampled extent
   - tfr_cols / rows - which only sets how much of the texture the read-back looks at: no page of an entry's texture is a
   target's, so any extent reads back nothing); the pages' versions and owners (a bit per page of the texture; any write of page_ver[p], and any page_rt[p] set
   to a target, on a page of an entry drops it: TGM_TOUCH); no new or re-keyed texture entry (tgm_sgen: tix_set - the entry
   is the first candidate, so only a new entry of its key at a lower index could come before it); its entry's own key, GPU
   texture and stamp compared at each use (the stamp against the pages' largest version, as the full lookup does); no
   pending copy, deferred transfer or colour-segment draw (checked at each use) */
#define TGM_SETS 64                                /* 4-way sets by the key's hash (a lookup sequence of more than a few textures */
#define TGM_WAYS 4                                 /* thrashed a table of 8: 112 k of 132 k entries replaced before their next use) */
#define TGM_N (TGM_SETS * TGM_WAYS)
typedef struct { int valid; uint64_t key, kta; int ti; uint32_t maxv, tgen, age; const void *bt; uint64_t pg[8]; int nlo, lo[4]; } TgMemo;   /* (nlo / lo: --tgver 3) */
static TgMemo tgm[TGM_N];
static uint16_t tgm_u[512];                         /* per page: how many valid entries hold it */
static uint32_t tgm_sgen[TGM_SETS], tgm_clock;        /* tix_set's count by set (a key's entries all hash to its set) */
static inline unsigned tgm_set(uint64_t key, uint64_t kta) { return (unsigned)(((key ^ (kta * 0x9E3779B97F4A7C15ull)) * 0xD6E8FEB86659FD93ull) >> 58) & (TGM_SETS - 1); }
static void tgm_drop(TgMemo *e)
{
    e->valid = 0;
    if (b7_tgver > 0) return;                      /* (--tgver: tgm_u stays 0) */
    for (int w = 0; w < 8; w++)
        for (uint64_t m = e->pg[w]; m; m &= m - 1) tgm_u[w * 64 + __builtin_ctzll(m)]--;
}
static uint64_t cnt_tgm[16];                       /* [0] lookups, [1] memo hits, [2] entries made, [3] dropped by a page, [4] check
                                                      mismatches, [5] not quiet, [6] key found but tix_set since, [7] its entry
                                                      changed, [8] entries replaced, [9] a pending copy writes its pages;
                                                      --tgver: [10] hits on pages written since the entry was made, [11]
                                                      missed: a page a target's, [12] missed: the stamp below the pages'
                                                      versions now, [13] entries of the key taken again, [14] (2) still the first candidate after a tix_set,
                                                      [15] (3) a candidate before it good now */
/* P3: tex_get_'s outcome by the texture's format class (0 CT32, 1 T8, 2 T4, 3 other) and reason: [0] hit, [1] not quiet, [2] no entry
   of the key, [3] a copy pending, [4] tix_set since, [5] entry changed (texture / stamp), [6] full lookup made no entry (not a
   plain hit, or a target's page), [7] entry made */
static uint64_t cnt_tgr[4][8];
static inline int tgr_cls(int psm) { return psm == CT32 ? 0 : psm == T8 ? 1 : psm == T4 ? 2 : 3; }
static void tgm_inval_page(int p)
{
    for (int i = 0; i < TGM_N; i++) {
        TgMemo *e = &tgm[i];
        if (e->valid && (e->pg[p >> 6] >> (p & 63) & 1)) { tgm_drop(e); cnt_tgm[3]++; }
    }
}
#define TGM_TOUCH(p) do { if (__builtin_expect(tgm_u[p] != 0, 0)) tgm_inval_page(p); } while (0)
/* in a page a target drew: the blocks a later small CT32 upload wrote into both memory and the target (FF12 keeps
   CLUTs in the corner of a 256x224 work buffer), which memory holds current; bit n = block n */
static uint32_t page_mblk[512];
/* --uppart 1 (host FF12_UPPART=1, default 0): a CT32 transfer that writes blocks of a CT32 target's page in part (FF12's
   16-colour CLUTs, 8 x 2, into its effect targets: a read-back each, a GPU wait, before) writes its pixels through to
   the target as well (on the GPU, in order with the drawing) and the page stays the target's; memory holds those pixels
   current (page_pblk: the blocks, not in page_mblk, where it holds some; page_pxm: which, bit ly * 64 + lx of the
   page's 64 x 32, allocated on first use). A CT32 read of only such pixels (the CLUT load) needs no read-back; a
   read-back of the page keeps memory's there. clut_load reads a 16-entry CLUT's 8 x 2 (not 16 x 16) then. */
int ff12_gpu_uppart = -1;
/* --selfcopy 1 (sceGxm): a draw sampling its own target gets the target's copy drawn by the GPU into a scratch target
   in the command stream (no wait for the GPU); 0: the GPU finished, then a transfer copy (as before) */
int ff12_gpu_selfcopy = FF12_DEF_SELFCOPY;
int ff12_gpu_scshare = FF12_DEF_SCSHARE;           /* --scshare (sceGxm: vita/ff12_gpu_gxm.c self_copy) */
static uint64_t sc_cnt;                            /* draws sampling their own target (all back-ends) */
static uint32_t page_pblk[512];
static uint8_t *page_pxm[512];
static uint64_t cnt_upp_wr, cnt_upp_px, cnt_upp_rd, cnt_upp_keep;
static int upp_on(void)
{
    if (ff12_gpu_uppart < 0) { const char *e = getenv("FF12_UPPART"); ff12_gpu_uppart = e ? *e == '1' : FF12_DEF_UPPART; }
    return ff12_gpu_uppart > 0;
}
int ff12_gpu_uppart_on(void) { return ff12_gpu_on && upp_on(); }
/* what a page holds, as a name: the transfers that wrote it since it was last written whole (their data hashed), or a
   fresh number after the GPU drew there. FF12 sends its textures again every frame, several into the same memory in
   turn (the storybook's backgrounds, the glyph page): a texture whose pages carry the same names as an earlier decode
   is that decode, and is not decoded again */
static uint64_t page_tag[512], tag_fresh = 1;
static uint64_t tag_mix(uint64_t a, uint64_t b) { a ^= b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2); return a * 0xFF51AFD7ED558CCDull; }
static uint32_t stamp;
/* cost counters (FF12_GPU_STATS / the periodic log): read-backs, render-target uploads, texture decodes */
static const char *rb_why = "?";                  /* who asked for the read-back in progress */
static uint64_t rb_by[4];                          /* read-backs by reason: upload, texture, CLUT, other */
/* debug: FF12_RBHIST=<first frame>: read-back pages by (reason, what asked, the target), the most at each stats line */
static uint64_t rb_key;                            /* what asked: TEX0 bits, an upload's rectangle, a CLUT's address */
static int tfr_cols, tfr_rows;                     /* the texels a batch samples (0: all of the declared size) */
static int tfr_c0, tfr_r0;                         /* ... from this column / row (with tfr_cols / tfr_rows) */
static struct { const char *why; uint64_t key; uint32_t fbp, n; } rbh[96];
static int nrbh, rbh_on = -1;
static uint64_t rbh_from;
static void rbh_note(uint32_t fbp)
{
    if (rbh_on < 0) { const char *e = getenv("FF12_RBHIST"); rbh_on = e != NULL; rbh_from = e ? strtoull(e, NULL, 0) : 0; }
    if (!rbh_on || hle_frame < rbh_from) return;
    int k = 0;
    while (k < nrbh && !(rbh[k].why == rb_why && rbh[k].key == rb_key && rbh[k].fbp == fbp)) k++;
    if (k == nrbh) {
        if (nrbh == 96) return;
        rbh[nrbh].why = rb_why; rbh[nrbh].key = rb_key; rbh[nrbh].fbp = fbp; rbh[nrbh].n = 0;
        nrbh++;
    }
    rbh[k].n++;
}
static uint64_t cnt_readback, px_readback, cnt_rtup, px_rtup, cnt_texdec, px_texdec, cnt_texhit, cnt_flush, cnt_wt;
/* debug: FF12_RBINV=<first frame>[:<last frame>]: one line per read-back (RBI) and per copy put into memory (RBM):
   frame, reason, what asked (rb_key), the target, pages and pixels (work/readback/inv.py sums them) */
static int rbi_on = -1;
static uint64_t rbi_from, rbi_to;
static int rbi_win(void)
{
    if (rbi_on < 0) {
        const char *e = getenv("FF12_RBINV");
        rbi_on = e != NULL;
        if (e) { char *q; rbi_from = strtoull(e, &q, 0); rbi_to = *q == ':' ? strtoull(q + 1, NULL, 0) : ~0ull; }
    }
    return rbi_on && hle_frame >= rbi_from && hle_frame <= rbi_to;
}
/* RT syncs (memory -> target, rt_upload) by caller: create, read-back, shuffle, copy, texture from a target, draw,
   display, CLUT (--gpureint); calls and pixels */
static int rtup_by = 5;
static uint64_t rtup_n[8], rtup_px[8];

static void psm_page(int psm, int *pw, int *ph)
{
    switch (psm) {
    case CT16: case CT16S: case Z16: case Z16S: *pw = 64; *ph = 64; break;
    case T8: *pw = 128; *ph = 64; break;
    case T4: *pw = 128; *ph = 128; break;
    default: *pw = 64; *ph = 32; break;            /* 32-bit layouts, incl. T8H / T4HL / T4HH */
    }
}
/* calls fn(page) for every page a rectangle of a buffer touches (conservative: a base not on a page boundary adds the
   next page of each row). Inlined at each call: fn is a constant there and is inlined too (no indirect call a page:
   a batch's flush marks every page under it and checks every page of its target) */
static inline __attribute__((always_inline)) void for_pages(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, void (*fn)(int))
{
    if (w <= 0 || h <= 0) return;
    int pw, ph;
    psm_page(psm, &pw, &ph);
    uint32_t bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
    uint32_t p0 = bp >> 5, extra = (bp & 31) != 0;
    for (int py = y / ph; py <= (y + h - 1) / ph; py++)
        for (int px = x / pw; px <= (x + w - 1) / pw + (int)extra; px++)
            fn((int)((p0 + (uint32_t)py * bwp + (uint32_t)px) & 511));
}

/* PSMCT32: the block number of each 8x8 block of a page (8 across, 4 down), and the blocks a rectangle touches and
   covers entirely, page by page (blk_touch / blk_full, bit n = block n; blk_list the pages, blk_n of them) */
static const uint8_t blk32[4][8] = { { 0, 1, 4, 5, 16, 17, 20, 21 }, { 2, 3, 6, 7, 18, 19, 22, 23 },
                                     { 8, 9, 12, 13, 24, 25, 28, 29 }, { 10, 11, 14, 15, 26, 27, 30, 31 } };
static uint32_t blk_touch[512], blk_full[512];
static int16_t blk_list[512];
static int blk_n;
static uint32_t blk_gen;                           /* (--usmark: bumped by each any_blocks call: is blk_list still one transfer's) */
/* the same for the other layouts: a block is 256 bytes in each (CT32 8x8, CT16 16x8, T8 16x16, T4 32x16); 0 if the
   format has no table here (the caller then works by pages) */
static const uint8_t blk16[8][4] = { { 0, 2, 8, 10 }, { 1, 3, 9, 11 }, { 4, 6, 12, 14 }, { 5, 7, 13, 15 },
                                     { 16, 18, 24, 26 }, { 17, 19, 25, 27 }, { 20, 22, 28, 30 }, { 21, 23, 29, 31 } };
static const uint8_t blk16s[8][4] = { { 0, 2, 16, 18 }, { 1, 3, 17, 19 }, { 8, 10, 24, 26 }, { 9, 11, 25, 27 },
                                      { 4, 6, 20, 22 }, { 5, 7, 21, 23 }, { 12, 14, 28, 30 }, { 13, 15, 29, 31 } };
static int any_blocks(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    blk_gen++;
    for (int k = 0; k < blk_n; k++) blk_touch[blk_list[k]] = blk_full[blk_list[k]] = 0;
    blk_n = 0;
    int bxs, bys, wide;                            /* block width, height (log2); 32-bit-style table (8 x 4 blocks) */
    uint32_t pw;                                   /* pages a row */
    switch (psm) {
    case CT32: case CT24: case Z32: case Z24: case T8H: case T4HL: case T4HH: bxs = 3; bys = 3; wide = 1; pw = bw; break;
    case T8: bxs = 4; bys = 4; wide = 1; pw = bw >> 1; break;
    case T4: bxs = 5; bys = 4; wide = 0; pw = bw >> 1; break;
    case CT16: case Z16: case CT16S: case Z16S: bxs = 4; bys = 3; wide = 0; pw = bw; break;
    default: return 0;
    }
    if (w <= 0 || h <= 0) return 1;
    if (!pw) pw = 1;
    const int s16 = psm == CT16S || psm == Z16S;
    for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
        for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) {
            uint32_t a = wide ? bp + ((uint32_t)(by >> 2) * pw + (uint32_t)(bx >> 3)) * 32u + blk32[by & 3][bx & 7]
                              : bp + ((uint32_t)(by >> 3) * pw + (uint32_t)(bx >> 2)) * 32u +
                                    (s16 ? blk16s : blk16)[by & 7][bx & 3];
            int p = (int)((a >> 5) & 511);
            uint32_t bit = 1u << (a & 31);
            if (!blk_touch[p]) blk_list[blk_n++] = (int16_t)p;
            blk_touch[p] |= bit;
            if (x <= (bx << bxs) && x + w >= ((bx + 1) << bxs) && y <= (by << bys) && y + h >= ((by + 1) << bys))
                blk_full[p] |= bit;
        }
    return 1;
}
static void ct32_blocks(uint32_t bp, uint32_t bw, int x, int y, int w, int h) { any_blocks(bp, bw, CT32, x, y, w, h); }

/* ------------------------------------------------------------------ texture cache entries */
#define MAX_TEX 384
typedef struct {
    uint64_t tex0;                                 /* TBP TBW PSM TW TH */
    uint64_t texa;
    uint32_t clut_ver, stamp, used;
    BeTex *tex;
    int idx;                                       /* a CLUT format: 8-bit indices (the palette is a texture) */
    int direct;                                    /* valid before the transfer in progress: it updates it directly */
    int tw, th;                                    /* the size of tex */
    uint64_t ctag;                                 /* its pages' tags when decoded (0: unknown) */
    uint32_t *pst;                                 /* page-aligned: each page's stamp when decoded (NULL: stamp for all) */
    int ndw;                                       /* the direct updates it holds since its last decode: rectangle and */
    int16_t dwr[4][4];                             /* data hash (FF12 sends the same data to the same slot every frame: */
    uint64_t dwh[4];                               /* an identical one is not written again) */
    int pi;                                        /* --texpool: its pool entry + 1 (the pool owns tex); 0: owns tex */
    int npst;                                      /* --fontcache: pages in pst with a snapshot serial each after the
                                                      stamps (0: none) */
} Tex;

/* ------------------------------------------------------------------ --fontcache 1 (host FF12_FONTCACHE=1; default 0):
   a page of a page-aligned texture whose version moved is decoded again only if GS memory's page differs, byte for
   byte, from what it held when that page of the texture was last decoded. FF12's font atlas (T4 at 2a00 / 2aa0, TBW
   10) shares its GS pages with other textures: each frame CLUTs and T8 / T4 images are sent into 2a00-2bff, then the
   atlas is sent again (four transfers, the same data every frame) before the text is drawn. Each transfer moved the
   pages' versions, so the atlas's sampled pages were decoded again every frame although memory held the same bytes
   by then (the GS thread's largest texture cost). Memory's page as it was at a decode is kept (a snapshot, 8 KB, at most FC_MAXPG pages); its serial changes
   whenever the snapshot is taken with other bytes. A texture page decoded from memory equal to snapshot serial s holds
   the decode of those bytes for as long as nothing else writes that texture (a direct update or a pool texture swap
   drops its serials: fc_inval). */
int ff12_gpu_fontcache = -1;
static int fc_state = -1;
static int fc_on(void)
{
    if (fc_state >= 0) return fc_state;
    if (ff12_gpu_fontcache < 0) { const char *e = getenv("FF12_FONTCACHE"); ff12_gpu_fontcache = e ? atoi(e) : FF12_DEF_FONTCACHE; }
    fc_state = ff12_gpu_fontcache > 0;
    return fc_state;
}
#define FC_MAXPG 256                               /* 2 MB of snapshots */
static uint8_t *fc_snap[512];
static uint32_t fc_ser[512], fc_serctr;
static int fc_npg;
static uint64_t cnt_fc_same, px_fc_same, cnt_fc_snap, cnt_fc_nosnap;
/* --fontcache 2: a snapshot's bytes as a function of pending transfers (gs_page_sig). fc_sig[p] (n > 0): snapshot p is
   the page those transfers make (it was taken, or found equal, from memory with them put in, all of p made by them). A
   page whose version moved, whose texture page holds snapshot p's decode, and whose pending transfers are fc_sig[p]
   again is that snapshot's page without being put into memory: not swizzled, compared or decoded */
static GsSig fc_sig[512];
static uint64_t cnt_fc_sig, px_fc_sig, cnt_fc_signo, cnt_fc_sigset;
static int fc2_on(void) { return fc_on() && ff12_gpu_fontcache >= 2; }
static void fc_sig_clear(int p) { fc_sig[p].n = 0; }
static void fc_sig_set(int p, const GsSig *s) { fc_sig[p] = *s; cnt_fc_sigset++; }
static int fc_sig_eq(const GsSig *a, const GsSig *b)
{
    if (a->n != b->n || !a->n) return 0;
    for (int i = 0; i < a->n; i++) {
        const GsSigEnt *x = &a->e[i], *y = &b->e[i];
        if (x->bb != y->bb || x->pos != y->pos || x->rg != y->rg || x->len != y->len || x->ver != y->ver) return 0;
    }
    return 1;
}
/* page p was just decoded from memory: its snapshot serial (0: no snapshot) */
static uint32_t fc_take(int p)
{
    const uint8_t *m = (const uint8_t *)(gs_mem + (size_t)p * 2048);
    if (!fc_snap[p]) {
        if (fc_npg >= FC_MAXPG || !(fc_snap[p] = malloc(8192))) { fc_snap[p] = NULL; cnt_fc_nosnap++; return 0; }
        fc_npg++;
    } else if (fc_ser[p] && !memcmp(fc_snap[p], m, 8192)) return fc_ser[p];
    memcpy(fc_snap[p], m, 8192);
    cnt_fc_snap++;
    if (fc_sig[p].n) fc_sig_clear(p);              /* (--fontcache 2: another snapshot) */
    if (!++fc_serctr) ++fc_serctr;
    return fc_ser[p] = fc_serctr;
}
/* --fcname N (fontx 2026-11-13; host FF12_FCNAME=N; default 0): a --fontcache 2 texture page whose version moved keeps
   its snapshot's decode when GS page p's content name now (pg_name: the --texpool names of its 32 blocks, which name
   what memory holds there with the pending transfers in, the same name the same bytes) is the name it had when that
   snapshot was taken or found equal (fc_pnm[p], for serial fc_pns[p]): then the page holds the snapshot's bytes and
   is neither signed, put into memory, compared nor decoded (its pending transfers stay pending). FF12's battle text
   atlas (T4 2a00, TBW 10) shares its pages with ~30 CT32 HUD images sent there each frame before the atlas is sent
   again in five parts that leave gaps: the --fontcache 2 signature refuses those pages (others under the gaps, a
   block written since) and --texsnap's sequences differ (the HUD images' draws put some of them into memory first).
   1: on; 2 (host check): the decision only - the page goes the old way and must come out the same (FCNAME line: BAD
   must stay 0). Needs --texpool (the names). */
int ff12_fcname = -1;
static uint64_t fc_pnm[512];
static uint32_t fc_pns[512];
static uint64_t cnt_fcn[6];                        /* [0] skipped (1) / would skip (2), [1] check agreed, [2] check BAD,
                                                      [3] refused: name differs, [4] refused: no name for the serial,
                                                      [5] names recorded */
static int texpool_on(void);
static int fcn_on(void)
{
    if (ff12_fcname < 0) { const char *e = getenv("FF12_FCNAME"); ff12_fcname = e ? atoi(e) : FF12_DEF_FCNAME; }
    return ff12_fcname > 0 && texpool_on();
}
static uint64_t pg_name(int p);
static void fcn_note(int p)                        /* page p's memory (with its pending transfers) is snapshot fc_ser[p] */
{
    if (!fc_ser[p]) return;
    fc_pnm[p] = pg_name(p); fc_pns[p] = fc_ser[p]; cnt_fcn[5]++;
#ifndef HLE_VITA
    extern uint64_t fcn_dbg_names[512][32]; extern uint64_t bt_eff_ext(uint32_t a);
    for (int b = 0; b < 32; b++) fcn_dbg_names[p][b] = bt_eff_ext((uint32_t)p * 32 + (uint32_t)b);
#endif
}
/* ------------------------------------------------------------------ --texsnap (hudgs)
   --texsnap 1 (host FF12_TEXSNAP=1; default 0; exact): a --fontcache 2 texture page whose pending transfers do not make
   all of it (fc2's signature refused: FF12's UI sheets are re-uploaded each frame in parts and in other formats) keeps
   its snapshot when (a) GS memory's page is the snapshot byte for byte (nothing wrote it since but what was compared)
   and (b) its whole pending sequence (gs_ts_sig: every transfer still owing a block of it, any format, by registers
   and bytes) equals the sequence that was put into memory just before the snapshot was taken or last found equal.
   Then memory after the sequence = the snapshot: the sequence writes the same bytes where it writes (the snapshot holds
   them: it was taken after the same sequence), and leaves the rest as memory has it (= the snapshot). So the page is
   neither swizzled nor compared nor decoded; its blocks count as written (gs_ts_settle). Bytes by reference (--texmgr
   2) compare by the cache copy and place, the copy held (ff12_tm_ref) so that it stays immutable and is not reused;
   other bytes by sig_ver. --texsnap 2 (host check): the shortcut's decision only - the page goes the old way and must
   come out the same (TEXSNAP line: check / bad; bad must stay 0). */
int ff12_texsnap = -1;
static int ts_on(void)
{
    if (ff12_texsnap < 0) { const char *e = getenv("FF12_TEXSNAP"); ff12_texsnap = e ? atoi(e) : FF12_DEF_TEXSNAP; }
    return ff12_texsnap > 0;
}
static GsTs *ts_snap[512];                         /* the sequence behind snapshot p (NULL: none) */
static uint32_t ts_ser[512];                       /* ... of that snapshot serial */
static uint64_t ts_held;                           /* bytes of the cache copies held (counted per holder) */
static uint64_t cnt_ts[8];                         /* skipped (pages), recorded, refused: no snapshot sequence, sequence
                                                      differs, memory differs; check: agreed, bad; cleared for room */
static void ts_hold(GsTs *s, int d)
{
    for (int i = 0; i < s->n; i++)
        if (s->e[i].ref) {
            if (d > 0) { ff12_tm_ref((TmBuf *)(uintptr_t)s->e[i].ref); ts_held += s->e[i].len; }
            else { ff12_tm_unref((TmBuf *)(uintptr_t)s->e[i].ref); ts_held -= s->e[i].len; }
        }
}
static void ts_clear(int p) { if (ts_snap[p]) { ts_hold(ts_snap[p], -1); free(ts_snap[p]); ts_snap[p] = NULL; } }
static void ts_record(int p, const GsTs *s, uint32_t ser)   /* p's snapshot (serial ser) is memory after sequence s */
{
    ts_clear(p);
    if (!s || !ser || ser != fc_ser[p]) return;
    if (ts_held > (16u << 20)) { for (int i = 0; i < 512; i++) ts_clear(i); cnt_ts[7]++; }   /* (copies held: bounded) */
    if (!(ts_snap[p] = malloc(sizeof *s))) return;
    *ts_snap[p] = *s;
    ts_hold(ts_snap[p], 1);
    ts_ser[p] = ser;
    cnt_ts[1]++;
}
static int ts_eq(const GsTs *a, const GsTs *b)
{
    if (a->n != b->n) return 0;
    for (int i = 0; i < a->n; i++) {
        const GsTsEnt *x = &a->e[i], *y = &b->e[i];
        if (x->bb != y->bb || x->pos != y->pos || x->rg != y->rg || x->len != y->len || x->ref != y->ref ||
            x->data != y->data || x->ver != y->ver) return 0;
    }
    return 1;
}
/* debug: FF12_FONTLOG=<frame>: for that frame and the next two, the transfers into pages that a page-wise texture
   decode read (fc_watch) and those decodes (500 lines) */
static uint8_t fc_watch[512];
static long long fc_log_from = -2;
static int fc_log_lim = 500, fc_hit;
static int fc_log_on(void)
{
    if (fc_log_from == -2) { const char *e = getenv("FF12_FONTLOG"); fc_log_from = e ? atoll(e) : -1; }
    return fc_log_from >= 0 && fc_log_lim > 0 && (long long)hle_frame >= fc_log_from && (long long)hle_frame <= fc_log_from + 2;
}
static void fc_acc(int p) { if (fc_watch[p]) fc_hit = 1; }
static void fc_log_image(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, const uint8_t *data, size_t len)
{
    fc_hit = 0;
    for_pages(bp, bw, psm, x, y, w, h, fc_acc);
    if (!fc_hit) return;
    uint64_t hh = 0xCBF29CE484222325ull;
    for (size_t i = 0; data && i < len; i++) hh = (hh ^ data[i]) * 0x100000001B3ull;
    fc_log_lim--;
    LOG("FONTLOG f%llu image bp %04x bw %u psm %d %d,%d %dx%d len %lu hash %016llx\n", (unsigned long long)hle_frame, bp,
        bw, psm, x, y, w, h, (unsigned long)len, (unsigned long long)hh);
}
/* e's texture was written (or replaced) other than by its page decodes: its pages' serials no longer describe it */
static void fc_inval(Tex *e)
{
    if (e->pst && e->npst) memset(e->pst + e->npst, 0, (size_t)e->npst * sizeof *e->pst);
}

/* ------------------------------------------------------------------ texture pool (--texpool N, host FF12_TEXPOOL=N; 0
   off, 1 on with 24 MB, N > 1: N MB). GPU textures named by their content, wherever in GS memory it lies: FF12 cycles
   several textures through the same GS slots every frame (each bind sends the texture again), so a slot's texture was
   rewritten (direct update) or decoded again each time. With the pool, a texture entry points at a pooled GPU texture;
   when what a slot holds after an upload, or what a texture decode would read, has the content name of a pooled
   texture, the entry points at that one: nothing is decoded, swizzled or written.
   Content names: per 256-byte block of GS memory (16384 blocks), what it holds. A host -> local transfer that writes a
   block whole names it by the transfer (layout without its base, data hash) and the block's offset from the transfer's
   base; every other write of memory (a block written in part, a 24-bit or high-bits format, a copy, a read-back, the GPU
   drawing the page) gives it a name never used before (a page "epoch": all 32 blocks at once). A texture's content
   name is the names of the blocks it covers, in order, with its PSM, TBW and size (and TEXA where the format uses it).
   GS block addresses are linear in the base pointer, so the same transfer at another base gives the same names. */
int ff12_texpool = -1;
static void pool_init(void);
static int tp_state = -1;
static int texpool_on(void)
{
    if (tp_state >= 0) return tp_state;
    if (ff12_texpool < 0) { const char *e = getenv("FF12_TEXPOOL"); ff12_texpool = e ? atoi(e) : FF12_DEF_TEXPOOL; }
    tp_state = ff12_texpool > 0;
    if (tp_state) pool_init();
    return tp_state;
}
static uint64_t bt_tag[16384];                     /* block names, valid while bt_ep[a] == pg_ep[its page] */
static uint64_t bt_prev[16384];                    /* the transfer in progress: each block's name before it */
/* a block's last write in part (its signature: transfer name and offset) and the name it gave: the same write again,
   with nothing else in between, leaves the block as it is (FF12 sends the same small images to the same places) */
static uint64_t bt_psig[16384], bt_pres[16384];
static uint32_t bt_ep[16384], pg_ep[512], ep_ctr;
static uint32_t pg_chg[512], chg_ctr;               /* when a block name on the page last changed (tex_cid's cache) */
/* --upskip (ff12_gs.c): write generations - us_pgen[page]: the last page-wide event that may change memory there (a
   read-back, a draw marking it the target's, a lazy copy landing); us_bgen[block]: the ff12_gpu_mem_written that last
   wrote the block (us_G at its end) */
static uint32_t us_ctr = 1, us_G, us_pgen[512], us_bgen[16384];
static uint32_t mw_pgen[512];                      /* --clutfast: the last write of memory there other than a transfer's
                                                      (a read-back, a copy landing: us_ctr then; transfers: us_bgen) */
static void page_fresh(int p) { MK_SYNC(); pg_ep[p & 511] = ++ep_ctr; pg_chg[p & 511] = ++chg_ctr; }
static inline uint64_t bt_eff(uint32_t a)
{ MK_SYNC();
    a &= 16383;
    uint32_t e = pg_ep[a >> 5];
    return bt_ep[a] == e ? bt_tag[a] : tag_mix(0xB10C0000ull + ((uint64_t)e << 16), a) | 1ull << 63;   /* bit 63: no name */
}
#ifndef HLE_VITA
uint64_t fcn_dbg_names[512][32];
uint64_t bt_eff_ext(uint32_t a);
#endif
/* --btlist 1 (fontx 2026-11-13; host FF12_BTLIST=1; default 0): a block a transfer writes in part is named by the list of
   such writes since its last other name (bl_base: a whole write's, a fresh one, ...), in order: a write the list holds
   already, with no later one in it overlapping its rectangle, leaves the block's bytes as they are (it writes the same
   values where it wrote them, nothing wrote them since) - the name stays; a listed write whose rectangle the new one
   covers no longer shows (its pixels all rewritten) and leaves the list. One format a list (the rectangles are pixels
   of the block; the formats that keep bits of a pixel stay with the plain rule). The plain rule (one write's memo)
   cannot see two writes in part that alternate: FF12 sends its text atlas in parts that meet inside blocks (rows
   224..255 of the field's atlas: three writes there each frame), so those blocks got a new name every frame. */
#define BTL_K 4
typedef struct { uint64_t base, res, nm[BTL_K]; uint8_t r[BTL_K][4]; uint8_t n, psm; } BtList;
static BtList *btl;
int ff12_btlist = -1;
static uint64_t cnt_btl[4];                        /* [0] writes in part named by a list, [1] of them no change, [2]
                                                      lists begun, [3] full lists begun again */
static int btl_on(void)
{
    if (ff12_btlist < 0) { const char *e = getenv("FF12_BTLIST"); ff12_btlist = e ? atoi(e) : 0; }
    if (ff12_btlist > 0 && !btl && !(btl = calloc(16384, sizeof *btl))) ff12_btlist = 0;
    return ff12_btlist > 0;
}
static uint64_t btl_name(const BtList *l)
{
    uint64_t h = tag_mix(l->base, 0xB71157ull + l->n);
    for (int i = 0; i < l->n; i++) h = tag_mix(h, l->nm[i]);
    return (h & ~(1ull << 63)) | (l->base & 1ull << 63);   /* (bit 63 from the base: no name of a transfer under it) */
}
static uint64_t btl_write(uint32_t a, uint64_t prev, uint64_t nm, int psm, int x0, int y0, int x1, int y1)
{
    BtList *l = &btl[a & 16383];
    cnt_btl[0]++;
    if (!l->n || l->res != prev || l->psm != (uint8_t)psm) {   /* (another name since: a new list from it) */
        l->base = prev; l->n = 0; l->psm = (uint8_t)psm; cnt_btl[2]++;
    } else {
        for (int i = l->n - 1; i >= 0; i--) {
            const uint8_t *q = l->r[i];
            if (l->nm[i] == nm) { cnt_btl[1]++; return prev; }   /* (the same write, nothing over it since: no change) */
            if (q[0] < x1 && x0 < q[2] && q[1] < y1 && y0 < q[3]) break;   /* (a later write over it) */
        }
        int k = 0;                                 /* (writes all of whose pixels this one rewrites: gone) */
        for (int i = 0; i < l->n; i++) {
            const uint8_t *q = l->r[i];
            if (x0 <= q[0] && y0 <= q[1] && q[2] <= x1 && q[3] <= y1) continue;
            if (k != i) { l->nm[k] = l->nm[i]; memcpy(l->r[k], l->r[i], 4); }
            k++;
        }
        l->n = (uint8_t)k;
        if (l->n == BTL_K) { l->base = btl_name(l); l->n = 0; cnt_btl[3]++; }
    }
    l->nm[l->n] = nm; l->r[l->n][0] = (uint8_t)x0; l->r[l->n][1] = (uint8_t)y0; l->r[l->n][2] = (uint8_t)x1; l->r[l->n][3] = (uint8_t)y1;
    l->n++;
    return l->res = btl_name(l);
}
static uint64_t pg_name(int p)                     /* --fcname: GS page p's content name (its blocks' names) */
{
    uint64_t h = 0x50A6E000ull + (uint64_t)(p & 511);
    for (uint32_t a = (uint32_t)(p & 511) * 32; a < (uint32_t)(p & 511) * 32 + 32; a++) h = tag_mix(h, bt_eff(a));
    return h;
}
#ifndef HLE_VITA
uint64_t bt_eff_ext(uint32_t a) { return bt_eff(a); }
#endif
static inline void bt_set(uint32_t a, uint64_t v)
{ MK_SYNC();
    a &= 16383;
    if (bt_tag[a] == v && bt_ep[a] == pg_ep[a >> 5]) return;
    bt_tag[a] = v;
    bt_ep[a] = pg_ep[a >> 5];
    pg_chg[a >> 5] = ++chg_ctr;
}
/* block geometry of a format: block width / height (log2), 32-bit-style table, pages a row, CT16S/Z16S table; 0: none */
static int blk_geom(int psm, uint32_t bw, int *bxs, int *bys, int *wide, uint32_t *pw, int *s16)
{
    *s16 = psm == CT16S || psm == Z16S;
    switch (psm) {
    case CT32: case CT24: case Z32: case Z24: case T8H: case T4HL: case T4HH: *bxs = 3; *bys = 3; *wide = 1; *pw = bw; break;
    case T8: *bxs = 4; *bys = 4; *wide = 1; *pw = bw >> 1; break;
    case T4: *bxs = 5; *bys = 4; *wide = 0; *pw = bw >> 1; break;
    case CT16: case Z16: case CT16S: case Z16S: *bxs = 4; *bys = 3; *wide = 0; *pw = bw; break;
    default: return 0;
    }
    if (!*pw) *pw = 1;
    return 1;
}
static inline uint32_t blk_at(uint32_t bp, int bx, int by, int wide, uint32_t pw, int s16)
{
    return wide ? bp + ((uint32_t)(by >> 2) * pw + (uint32_t)(bx >> 3)) * 32u + blk32[by & 3][bx & 7]
                : bp + ((uint32_t)(by >> 3) * pw + (uint32_t)(bx >> 2)) * 32u + (s16 ? blk16s : blk16)[by & 7][bx & 3];
}
/* the content name of a texture (0: not known - a format without a block table); cid_unnamed: its blocks with no
   name of a transfer (debug counters) */
static int cid_unnamed;
/* names computed before, kept while no block name on their pages changed (a 1024 x 1024 T4 texture: 2048 blocks to
   name, 64 pages to check) */
#define CID_CACHE 1024
#define CID_PAGES 64
typedef struct {
    uint32_t tbp, tbw, tw, th, at;                 /* at: chg_ctr when named */
    int psm, unnamed, npg;                         /* npg 0: empty */
    uint64_t kta, cid;
    uint16_t pg[CID_PAGES];
    uint64_t *ph;                                  /* --cidmemo: per page (as pg[]): the hash of its blocks' names, and */
    uint16_t *pu;                                  /* the count of those with no name (both allocated on first use) */
} CidC;
static CidC cidc[CID_CACHE];
static uint64_t cnt_cid_hit, cnt_cid_miss;
static uint64_t cnt_cid_pgs, cnt_cid_blks, cnt_cid_inc;   /* --cidmemo: pages named, blocks named, entries redone in part */
/* --cidmemo 1 (G4): the name as the chain of per-page hashes (a different value from the plain chain's, the same equality: a
   function of the same block names in the same geometry) and a stale cache entry redone only on the pages whose block names
   changed since (pg_chg > at): a small upload into a large texture names two pages of it, not all of its blocks. A texture
   of more than CID_PAGES pages keeps the plain chain. 2: check mode - every answer also made from scratch and compared.
   mode 0: from scratch, stored into c; 1: c's pages redone where changed, stored; 2: from scratch, not stored.
   Returns 0 when the texture has more pages than an entry holds (or c's pages do not fit: the caller names it plain). */
static uint64_t cid_pages_(CidC *c, uint32_t tbp, uint32_t tbw, int psm, uint64_t kta, int tw, int th, int bxs, int bys, int wide,
                           uint32_t pw, int s16, int mode, int *unnamed)
{
    static int16_t slot[512];                      /* page -> its index (-1: none) */
    static int init;
    if (!init) { for (int i = 0; i < 512; i++) slot[i] = -1; init = 1; }
    uint64_t php[CID_PAGES];
    uint16_t pup[CID_PAGES], pgl[CID_PAGES];
    uint8_t dirty[CID_PAGES];
    int npg = 0, bad = 0;
    if (mode == 1) {
        npg = c->npg;
        for (int k = 0; k < npg; k++) {
            pgl[k] = c->pg[k];
            slot[pgl[k]] = (int16_t)k;
            dirty[k] = pg_chg[pgl[k]] > c->at;
            if (dirty[k]) { php[k] = 0x9A6E5000ull + pgl[k]; pup[k] = 0; cnt_cid_pgs++; }
            else { php[k] = c->ph[k]; pup[k] = c->pu[k]; }
        }
    }
    for (int by = 0; by <= (th - 1) >> bys && !bad; by++)
        for (int bx = 0; bx <= (tw - 1) >> bxs; bx++) {
            uint32_t a = blk_at(tbp, bx, by, wide, pw, s16) & 16383;
            uint32_t pg = a >> 5;
            int k = slot[pg];
            if (k < 0) {
                if (mode == 1 || npg == CID_PAGES) { bad = 1; break; }   /* (mode 1: the geometry's pages are known: cannot happen) */
                k = npg++;
                pgl[k] = (uint16_t)pg; slot[pg] = (int16_t)k;
                dirty[k] = 1; php[k] = 0x9A6E5000ull + pg; pup[k] = 0; cnt_cid_pgs++;
            }
            if (!dirty[k]) continue;
            uint64_t t = bt_eff(a);
            pup[k] = (uint16_t)(pup[k] + (uint16_t)(t >> 63));
            php[k] = tag_mix(php[k], t);
            cnt_cid_blks++;
        }
    for (int k = 0; k < npg; k++) slot[pgl[k]] = -1;
    if (bad) return 0;
    uint64_t h = tag_mix((uint64_t)psm | (uint64_t)tbw << 8 | (uint64_t)tw << 16 | (uint64_t)th << 32, kta);
    int un = 0;
    for (int k = 0; k < npg; k++) { h = tag_mix(h, php[k]); un += pup[k]; }
    h = h ? h : 1;
    *unnamed = un;
    if (mode == 2) return h;
    if (!c->ph && !(c->ph = malloc(CID_PAGES * sizeof *c->ph))) return 0;
    if (!c->pu && !(c->pu = malloc(CID_PAGES * sizeof *c->pu))) return 0;
    memcpy(c->ph, php, (size_t)npg * sizeof php[0]);
    memcpy(c->pu, pup, (size_t)npg * sizeof pup[0]);
    memcpy(c->pg, pgl, (size_t)npg * sizeof pgl[0]);
    c->npg = npg;
    c->tbp = tbp; c->tbw = tbw; c->psm = psm; c->tw = (uint32_t)tw; c->th = (uint32_t)th; c->kta = kta;
    c->cid = h; c->unnamed = un; c->at = chg_ctr;
    return h;
}
static uint64_t tex_cid(uint32_t tbp, uint32_t tbw, int psm, int tw, int th, uint64_t kta)
{ MK_SYNC();
    int bxs, bys, wide, s16;
    uint32_t pw;
    cid_unnamed = 0;
    if (!blk_geom(psm, tbw, &bxs, &bys, &wide, &pw, &s16)) return 0;
    uint64_t key = tag_mix((uint64_t)psm | (uint64_t)tbw << 8 | (uint64_t)tw << 16 | (uint64_t)th << 32 |
                           (uint64_t)tbp << 46, kta);
    CidC *c = &cidc[(key >> 32) & (CID_CACHE - 1)];
    if (b3g_cidmemo > 0) {                         /* --cidmemo: per-page hashes (cid_pages_) */
        uint64_t h;
        int un = 0, mode = 0;
        if (c->ph && c->npg && c->tbp == tbp && c->tbw == tbw && c->psm == psm && c->tw == (uint32_t)tw && c->th == (uint32_t)th &&
            c->kta == kta) {
            int i = 0;
            while (i < c->npg && pg_chg[c->pg[i]] <= c->at) i++;
            if (i == c->npg) {
                cid_unnamed = c->unnamed; cnt_cid_hit++; cnt_b3g[8]++;
                if (b3g_cidmemo >= 2) {
                    uint64_t f = cid_pages_(c, tbp, tbw, psm, kta, tw, th, bxs, bys, wide, pw, s16, 2, &un);
                    if (f != c->cid || un != c->unnamed) { cnt_b3g[10]++; LOG("CIDMEMO MISMATCH f%llu (a cached name)\n", (unsigned long long)hle_frame); }
                }
                return c->cid;
            }
            mode = 1; cnt_cid_inc++;
        }
        cnt_cid_miss++; cnt_b3g[9]++;
        h = cid_pages_(c, tbp, tbw, psm, kta, tw, th, bxs, bys, wide, pw, s16, mode, &un);
        if (h) {
            if (b3g_cidmemo >= 2 && mode == 1) {
                int un2 = 0;
                uint64_t f = cid_pages_(c, tbp, tbw, psm, kta, tw, th, bxs, bys, wide, pw, s16, 2, &un2);
                if (f != h || un2 != un) { cnt_b3g[10]++; LOG("CIDMEMO MISMATCH f%llu (a name made in part)\n", (unsigned long long)hle_frame); }
            }
            cid_unnamed = un;
            return h;
        }
        if (mode == 1) {                           /* (cannot happen; from scratch, then) */
            h = cid_pages_(c, tbp, tbw, psm, kta, tw, th, bxs, bys, wide, pw, s16, 0, &un);
            if (h) { cid_unnamed = un; return h; }
        }
        c->npg = 0;                                /* (more pages than an entry holds: the plain chain below) */
    }
    if (c->npg && c->tbp == tbp && c->tbw == tbw && c->psm == psm && c->tw == (uint32_t)tw && c->th == (uint32_t)th &&
        c->kta == kta && !c->ph) {
        int i = 0;
        while (i < c->npg && pg_chg[c->pg[i]] <= c->at) i++;
        if (i == c->npg) { cid_unnamed = c->unnamed; cnt_cid_hit++; return c->cid; }
    }
    cnt_cid_miss++;
    if (c->ph) { free(c->ph); free(c->pu); c->ph = NULL; c->pu = NULL; }   /* (--cidmemo: this entry holds a plain name now) */
    static uint8_t seen[512];
    uint16_t pgs[CID_PAGES];
    int npg = 0;
    uint64_t h = tag_mix((uint64_t)psm | (uint64_t)tbw << 8 | (uint64_t)tw << 16 | (uint64_t)th << 32, kta);
    for (int by = 0; by <= (th - 1) >> bys; by++)
        for (int bx = 0; bx <= (tw - 1) >> bxs; bx++) {
            uint32_t a = blk_at(tbp, bx, by, wide, pw, s16) & 16383;
            uint64_t t = bt_eff(a);
            cid_unnamed += (int)(t >> 63);
            h = tag_mix(h, t);
            uint32_t pg = a >> 5;
            if (!seen[pg]) {
                seen[pg] = 1;
                if (npg < CID_PAGES) pgs[npg] = (uint16_t)pg;
                npg++;
            }
        }
    for (int i = 0; i < npg && i < CID_PAGES; i++) seen[pgs[i]] = 0;
    if (npg > CID_PAGES) {                         /* (too many pages to keep: the marks cleared the slow way) */
        memset(seen, 0, sizeof seen);
        npg = 0;
    }
    h = h ? h : 1;
    c->npg = npg;
    if (npg) {
        c->tbp = tbp; c->tbw = tbw; c->psm = psm; c->tw = (uint32_t)tw; c->th = (uint32_t)th; c->kta = kta;
        c->cid = h; c->unnamed = cid_unnamed; c->at = chg_ctr;
        memcpy(c->pg, pgs, (size_t)npg * sizeof pgs[0]);
    }
    return h;
}
/* --texpool: the content name of w x h at the origin of a buffer (0: not known - the pool off, a format without a block
   table); the same name, the same contents of GS memory there (the CPU side's, pending transfers included) */
uint64_t ff12_gpu_mem_name(uint32_t bp, uint32_t bw, int psm, int w, int h)
{
    if (!texpool_on()) return 0;
    if (gs_b2t_ndef) gs_b2t_need(bp, bw, psm, 0, 0, w, h, 7);   /* (--b2tex: deferred transfers there first) */
    return tex_cid(bp, bw, psm, w, h, 0xC1D7ull);
}
int ff12_gpu_mem_unnamed(void) { return cid_unnamed; }   /* (the last ff12_gpu_mem_name's blocks without a name) */
uint32_t ff12_gpu_name_gen(void) { MK_SYNC(); return chg_ctr; }    /* (bumped by every change of a block's name: names since equal) */
/* the transfer in progress (named in ff12_gpu_image when its data comes, if no page changed epoch meanwhile) */
static int tp_on;
static uint32_t tp_bp, tp_bw, tp_ep;
static int tp_psm, tp_x, tp_y, tp_w, tp_h;

/* pooled GPU textures: refs = texture entries pointing at it; an unreferenced one with a content name stays (least
   recently used first out) until the budget needs its memory */
#define MAX_POOL 2048
#define POOL_HB 4096
typedef struct {
    BeTex *tex;
    uint64_t cid;                                  /* its content's name (0: unknown - not findable) */
    int idx, tw, th, refs, live;
    int hnext;                                     /* chain of its hash bucket */
    int lprev, lnext;                              /* the idle (refs 0) list, oldest first */
    size_t bytes;
    int nm_line;                                   /* debug (FF12_TEXCHECK): where and when it was named */
    int b2t;                                       /* --b2tex: decoded from deferred transfers (1 by the pool's name, 2 by
                                                      its own) */
    unsigned long long nm_frame;
} PoolE;
static PoolE pool[MAX_POOL];
static int pool_hb[POOL_HB], pool_free_head = -1, pool_n, pool_inited;
static int idle_head = -1, idle_tail = -1;
static size_t pool_bytes, pool_budget;
static uint64_t cnt_pdir_hit, px_pdir_hit, cnt_pdir_same, px_pdir_same, cnt_pdir_new, cnt_pdir_shared, cnt_pdec_hit,
    px_pdec_hit, cnt_pdec_miss, cnt_pmiss_unnamed, cnt_pmiss_gone, cnt_pmiss_first, cnt_pool_evict, cnt_pool_nomem, cnt_pool_new, cnt_pool_reuse, cnt_pool_name, by_hash_skipped;
static void pool_init(void)
{
    if (pool_inited) return;
    pool_inited = 1;
    for (int i = 0; i < POOL_HB; i++) pool_hb[i] = -1;
    pool_budget = (size_t)(ff12_texpool > 1 ? ff12_texpool : 24) << 20;
    LOG("GPU: texture pool on, %u MB (--texpool)\n", (unsigned)(pool_budget >> 20));
}
static void pool_unhash(int i)
{
    PoolE *q = &pool[i];
    if (!q->cid) return;
    int *pp = &pool_hb[q->cid & (POOL_HB - 1)];
    while (*pp >= 0 && *pp != i) pp = &pool[*pp].hnext;
    if (*pp == i) *pp = q->hnext;
    q->cid = 0;
}
static void pool_name_(int i, uint64_t cid, int line)   /* its content is now `cid` (0: unknown) */
{
    pool[i].nm_line = line; pool[i].nm_frame = (unsigned long long)hle_frame;
    if (pool[i].cid == cid) return;
    pool_unhash(i);
    if (!cid) return;
    pool[i].cid = cid;
    pool[i].hnext = pool_hb[cid & (POOL_HB - 1)];
    pool_hb[cid & (POOL_HB - 1)] = i;
    cnt_pool_name++;
}
#define pool_name(i, c) pool_name_(i, c, __LINE__)
static int pool_find(uint64_t cid, int idx, int tw, int th)
{
    if (!cid) return -1;
    for (int i = pool_hb[cid & (POOL_HB - 1)]; i >= 0; i = pool[i].hnext)
        if (pool[i].cid == cid && pool[i].idx == idx && pool[i].tw == tw && pool[i].th == th) return i;
    return -1;
}
static void idle_unlink(int i)
{
    PoolE *q = &pool[i];
    if (q->lprev >= 0) pool[q->lprev].lnext = q->lnext; else idle_head = q->lnext;
    if (q->lnext >= 0) pool[q->lnext].lprev = q->lprev; else idle_tail = q->lprev;
    q->lprev = q->lnext = -1;
}
static void pool_kill(int i, int keep_tex)         /* out of the pool (its GPU texture freed unless kept) */
{
    PoolE *q = &pool[i];
    if (gs_b2t_state > 0) CH0_EV();            /* (--b2tex: an idle one B2's fast flush may hold) */
    pool_unhash(i);
    if (!keep_tex) be_tex_free(q->tex);
    q->tex = NULL;
    pool_bytes -= q->bytes;
    q->live = 0;
    q->hnext = pool_free_head;
    pool_free_head = i;
}
static void pool_unref(int i)
{
    PoolE *q = &pool[i];
    if (--q->refs > 0) return;
    if (!q->cid) { pool_kill(i, 0); return; }      /* nothing would find it */
    q->lprev = idle_tail; q->lnext = -1;            /* idle: newest at the tail */
    if (idle_tail >= 0) pool[idle_tail].lnext = i; else idle_head = i;
    idle_tail = i;
}
static int pool_new(int idx, int tw, int th)       /* a new entry (refs 1, no name), contents undefined */
{
    size_t sz = (size_t)tw * th * (idx ? 1 : 4);
    BeTex *reuse = NULL;
    while (idle_head >= 0 && (pool_bytes + sz > pool_budget || (pool_free_head < 0 && pool_n >= MAX_POOL))) {
        int v = idle_head;
        idle_unlink(v);
        int same = !reuse && pool[v].idx == idx && pool[v].tw == tw && pool[v].th == th;
        if (same) reuse = pool[v].tex;
        pool_kill(v, same);
        cnt_pool_evict++;
    }
    int i;
    if (pool_free_head >= 0) { i = pool_free_head; pool_free_head = pool[i].hnext; }
    else if (pool_n < MAX_POOL) i = pool_n++;
    else { be_tex_free(reuse); return -1; }         /* every entry referenced: never with MAX_TEX < MAX_POOL */
    PoolE *q = &pool[i];
    memset(q, 0, sizeof *q);
    q->hnext = q->lprev = q->lnext = -1;
    q->idx = idx; q->tw = tw; q->th = th; q->refs = 1; q->live = 1; q->bytes = sz;
    if (reuse) { q->tex = reuse; cnt_pool_reuse++; }
    else {
        q->tex = be_tex_new(tw, th, idx ? BE_L8 : BE_RGBA8, NULL);
        while (!be_tex_ok(q->tex) && idle_head >= 0) {   /* no memory for it (sceGxm's heap): idle ones out, again */
            be_tex_free(q->tex);
            int v = idle_head;
            idle_unlink(v);
            pool_kill(v, 0);
            cnt_pool_evict++;
            cnt_pool_nomem++;
            q->tex = be_tex_new(tw, th, idx ? BE_L8 : BE_RGBA8, NULL);
        }
        if (q->tex && !be_tex_ok(q->tex)) { be_tex_free(q->tex); q->tex = NULL; }
        cnt_pool_new++;
    }
    pool_bytes += sz;
    if (!q->tex) { pool_kill(i, 1); return -1; }   /* no texture memory: the caller makes one of its own */
    return i;
}
/* the back-end is short of texture memory: up to n idle pooled textures freed (the oldest first); how many */
int ff12_gpu_tex_evict(int n)
{
    CH0_EV();                                  /* (B2: GS-side work) */
    int k = 0;
    while (k < n && idle_head >= 0) {
        int v = idle_head;
        idle_unlink(v);
        pool_kill(v, 0);
        cnt_pool_evict++;
        cnt_pool_nomem++;
        k++;
    }
    return k;
}
/* a texture entry lets go of its GPU texture */
static void tex_drop(Tex *e)
{
    if (e->pi) pool_unref(e->pi - 1);
    else be_tex_free(e->tex);
    e->tex = NULL;
    e->pi = 0;
}
static void tex_attach(Tex *e, int i)              /* e's texture becomes pool entry i */
{
    if (e->pi == i + 1) return;
    tex_drop(e);
    if (pool[i].refs++ == 0) idle_unlink(i);
    e->pi = i + 1;
    e->tex = pool[i].tex;
}
/* e's texture may be written in place: its own (a pool entry referenced by e alone; the writer renames it) */
static int tex_owned(Tex *e)
{
    if (!e->pi) return 1;
    if (pool[e->pi - 1].refs != 1) return 0;
    return 1;
}
/* e gets a texture of its own of this format and size (new: contents undefined), keeping any pooled one it had in the
   pool for whoever comes back to that content */
static void tex_fresh(Tex *e, int idx, int tw, int th)
{
    if (e->pi) {
        PoolE *q = &pool[e->pi - 1];
        if (q->refs == 1 && !q->cid && q->idx == idx && q->tw == tw && q->th == th) return;   /* nameless: reused */
        tex_drop(e);
    } else if (e->tex) { be_tex_free(e->tex); e->tex = NULL; }
    int i = pool_new(idx, tw, th);
    if (i < 0) { e->tex = be_tex_new(tw, th, idx ? BE_L8 : BE_RGBA8, NULL); return; }
    e->pi = i + 1;
    e->tex = pool[i].tex;
}
static uint64_t cnt_direct, px_direct, cnt_ctag, px_ctag, cnt_dskip, px_dskip, cnt_texlin;
/* debug histograms: decoded pixels by texture layout, uploaded pixels by transfer layout (top entries logged) */
typedef struct { uint64_t key, px, n; } Hist;
static Hist hdec[64], hup[64];
static void hist_add(Hist *h, uint64_t key, uint64_t px)
{
    if (b4m_histoff > 0) return;
    int k = 0;
    while (k < 64 && h[k].n && h[k].key != key) k++;
    if (k == 64) return;
    h[k].key = key; h[k].px += px; h[k].n++;
}
static Tex texs[MAX_TEX];
static int ntex;
/* --lazyup 2: the entries a transfer may update directly (Tex.direct set), in array order; every entry with direct set
   is in it (direct is set only in ff12_gpu_mem_written) */
static int dir_l[MAX_TEX], dir_n;
/* tex_get's candidates by key (TEX0's TBP TBW PSM TW TH, TEXA where used, CLUT version): a hash index over texs[]
   instead of a scan of all of it per textured batch. The candidates come back in array order, as the scan met them, so
   every choice is the same. FF12_TEXIDX=0: the scan; FF12_TEXIDX=check: both, compared (mismatches counted). */
#define TIX_B 512
static int16_t tix_head[TIX_B];                    /* bucket: first entry + 1 (0: empty) */
static int16_t tix_next[MAX_TEX], tix_in[MAX_TEX]; /* chain; the bucket an entry is in + 1 (0: none) */
static int tix_mode = -1;                          /* 0 scan, 1 index, 2 both (check) */
static uint64_t cnt_tix_q, cnt_tix_cand, cnt_tix_bad;
static unsigned tix_hash(uint64_t key, uint64_t kta, uint32_t cv)
{
    uint64_t h = (key ^ (kta * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)cv << 40)) * 0xD6E8FEB86659FD93ull;
    return (unsigned)(h >> 55) & (TIX_B - 1);
}
/* --lazyup 2: the entries by layout (TEX0's TBP TBW PSM: what a transfer's direct updates match), another chain */
static int16_t lix_head[TIX_B], lix_next[MAX_TEX], lix_in[MAX_TEX];
static unsigned lix_hash(uint64_t t0) { return (unsigned)(((t0 & 0x3FFFFFFull) * 0x9E3779B97F4A7C15ull) >> 55) & (TIX_B - 1); }
static void lix_set(int i)
{
    if (lix_in[i]) {
        int16_t *pp = &lix_head[lix_in[i] - 1];
        while (*pp && *pp != i + 1) pp = &lix_next[*pp - 1];
        if (*pp) *pp = lix_next[i];
        lix_in[i] = 0;
    }
    unsigned b = lix_hash(texs[i].tex0);
    lix_next[i] = lix_head[b];
    lix_head[b] = (int16_t)(i + 1);
    lix_in[i] = (int16_t)(b + 1);
}
/* the entries of layout bp / bw / psm, in array order */
static int lix_find(uint32_t bp, uint32_t bw, int psm, int *out)
{
    uint64_t lay = (uint64_t)bp | (uint64_t)bw << 14 | (uint64_t)psm << 20;
    int m = 0;
    for (int j = lix_head[lix_hash(lay)]; j; j = lix_next[j - 1]) {
        if ((texs[j - 1].tex0 & 0x3FFFFFFull) != lay || texs[j - 1].tex0 == ~0ull) continue;
        int k = j - 1, q = m++;
        while (q > 0 && out[q - 1] > k) { out[q] = out[q - 1]; q--; }
        out[q] = k;
    }
    return m;
}
/* e's key was set: its place in the index */
static void tix_set(Tex *e)
{
    tgm_sgen[tgm_set(e->tex0, e->texa)]++;         /* (--tgmemo: a new or re-keyed entry of this key's set) */
    int i = (int)(e - texs);
    lix_set(i);
    if (tix_in[i]) {
        int16_t *pp = &tix_head[tix_in[i] - 1];
        while (*pp && *pp != i + 1) pp = &tix_next[*pp - 1];
        if (*pp) *pp = tix_next[i];
        tix_in[i] = 0;
    }
    unsigned b = tix_hash(e->tex0, e->texa, e->clut_ver);
    tix_next[i] = tix_head[b];
    tix_head[b] = (int16_t)(i + 1);
    tix_in[i] = (int16_t)(b + 1);
}
/* the entries with this key, in array order */
static int tix_find(uint64_t key, uint64_t kta, uint32_t cv, int *out)
{
    if (tix_mode < 0) {
        const char *ev = getenv("FF12_TEXIDX");
        tix_mode = !ev ? 1 : !strcmp(ev, "check") ? 2 : atoi(ev) ? 1 : 0;
    }
    int n = 0;
    cnt_tix_q++;
    if (tix_mode != 1) {
        for (int k = 0; k < ntex; k++)
            if (texs[k].tex0 == key && texs[k].texa == kta && texs[k].clut_ver == cv) out[n++] = k;
        if (tix_mode == 0) { cnt_tix_cand += (uint64_t)n; return n; }
    }
    static int alt[MAX_TEX];
    int *o = tix_mode == 2 ? alt : out, m = 0;
    for (int j = tix_head[tix_hash(key, kta, cv)]; j; j = tix_next[j - 1]) {
        const Tex *c = &texs[j - 1];
        if (c->tex0 != key || c->texa != kta || c->clut_ver != cv) continue;
        int k = j - 1, q = m++;
        while (q > 0 && o[q - 1] > k) { o[q] = o[q - 1]; q--; }   /* (array order) */
        o[q] = k;
    }
    cnt_tix_cand += (uint64_t)m;
    if (tix_mode == 2) {
        if (m != n || memcmp(alt, out, (size_t)n * sizeof *out)) cnt_tix_bad++;
        return n;
    }
    return m;
}

/* ------------------------------------------------------------------ render targets */
#define MAX_RT 32
#define RT_H 512
typedef struct {
    uint32_t fbp, fbw;                             /* base page, width in 64-pixel units */
    int psm, w, h;
    BeRt *be;
    uint32_t synced;                               /* stamp of the memory contents last uploaded into it */
    uint32_t used;
    uint32_t chk_gen, chk_synced;                  /* a flush found no page newer than synced at pv_gen chk_gen + 1 */
    int cov, cov_n;                                /* --rtcover: rows [0, cov) synced (whole page rows), grows */
    uint32_t vmax;                                 /* --rtvfast: at least the largest page_ver of its pages (rt_newer) */
    uint32_t vp0, vspan;                           /* its pages: vp0 .. vp0 + vspan - 1 (mod 512), as rt_pages walks */
} Rt;
static Rt rts[MAX_RT];
static int nrt;
static uint32_t use_clock;
typedef struct { uint32_t zbp; int w, h; BeZb *zb; } Zb;
static Zb zbs[16];
static int nzb;


/* ------------------------------------------------------------------ lazy target writes (FF12_LAZYWT=1, host env; the
   Vita: --lazywt 1 once wired). GS memory's pixels written into a target (rt_upload's pages, wt_apply's blocks written
   through) are kept pending per target and drawn in only when the GPU next uses that target: a draw into it (its
   scene then), a draw sampling it, the display, a CPU read. On GXM each such write is a draw into the target, i.e. a
   scene of its own between the main target's (FF12 writes CLUTs into the corner of a 256-wide work buffer while it
   draws the frame). A read-back of a CT32 target's page leaves the blocks memory holds current (page_mblk) as they
   are, so it needs no pending write of that page. */
int ff12_gpu_lazywt = -1;
typedef struct LzW { BeRt *r; int x, y, w, h; uint32_t *px; struct LzW *next; } LzW;
static LzW *lz_head, *lz_tail;
static int lz_n;
static uint64_t cnt_lz_q, cnt_lz_flush, cnt_lz_drop;
static void gcl_guard(BeRt *r, int x0, int y0, int x1, int y1);   /* --gpureint: a target's texels about to change */
static int gbox[4], gbox_on;                       /* the next draw's pixels (lz_pre's guard; else its scissor) */
static int lz_on(void)
{
    if (ff12_gpu_lazywt < 0) { const char *e = getenv("FF12_LAZYWT"); ff12_gpu_lazywt = e ? *e == '1' : FF12_DEF_LAZYWT; }
    return ff12_gpu_lazywt;
}
/* the pending writes' count by target: a flush of a target that has none returns at once instead of walking the list
   (which holds other targets' writes: ~190 of them all the time in gameplay, walked twice a batch); the walk would find
   nothing. LZC_MAX targets with writes at most, else (lzc_ovf) the counts are not kept and every flush walks, as
   before, until the list is empty again */
#define LZC_MAX 64
static struct { BeRt *r; int n; } lzc[LZC_MAX];
static int lzc_n, lzc_ovf;
static int lzc_find(BeRt *r) { for (int i = 0; i < lzc_n; i++) if (lzc[i].r == r) return i; return -1; }
static void lzc_add(BeRt *r)
{
    if (lzc_ovf) return;
    int i = lzc_find(r);
    if (i < 0) {
        if (lzc_n == LZC_MAX) { lzc_ovf = 1; return; }
        i = lzc_n++;
        lzc[i].r = r; lzc[i].n = 0;
    }
    lzc[i].n++;
}
static void lzc_none(BeRt *r)                      /* r has no pending write now */
{
    if (!lz_head) { lzc_n = 0; lzc_ovf = 0; return; }
    if (lzc_ovf) return;
    int i = lzc_find(r);
    if (i >= 0) lzc[i] = lzc[--lzc_n];
}
/* --lmask 2 (ff12_gs.c ff12_lmask): a target's pending writes drawn in as few rectangles: composed in order into a
   canvas over their box (each pixel the last write's), then the box at once if they cover all of it, else each 64 x 32
   cell (a CT32 page) they cover whole - runs of them along a row, and rows of the same runs, as one rectangle - and the
   writes outside those cells from the canvas. Exact: the writes overwrite (no blending) and all of them land before
   anything draws into or samples the target, so only the final pixels count. The light masks' targets (1fc / 1fe) and
   the shadow casters' (1c0, 1e0) take ~250 such writes a frame (8 x 8 blocks of the game's uploads) */
extern int ff12_lmask;
static uint64_t cnt_lzm_in, cnt_lzm_out, cnt_lzm_calls;
static uint32_t *lzm_cv, *lzm_tmp;
static uint8_t *lzm_cov;
static size_t lzm_cap;
static void lzm_put(BeRt *r, int bx0, int by0, int bw, int x, int y, int w, int h)
{
    for (int k = 0; k < h; k++) memcpy(lzm_tmp + (size_t)k * w, lzm_cv + (size_t)(y - by0 + k) * bw + (x - bx0), (size_t)w * 4);
    be_rt_write(r, x, y, w, h, lzm_tmp);
    cnt_lzm_out++;
}
static int lz_merge(BeRt *r)                       /* 1: r's pending writes drawn in (and taken off the list) */
{
    int bx0 = 1 << 30, by0 = 1 << 30, bx1 = -1, by1 = -1, n = 0;
    for (LzW *e = lz_head; e; e = e->next) {
        if (e->r != r) continue;
        n++;
        if (e->x < bx0) bx0 = e->x;
        if (e->y < by0) by0 = e->y;
        if (e->x + e->w > bx1) bx1 = e->x + e->w;
        if (e->y + e->h > by1) by1 = e->y + e->h;
    }
    if (n < 3 || bx1 <= bx0 || by1 <= by0) return 0;
    int bw = bx1 - bx0, bh = by1 - by0;
    size_t np = (size_t)bw * bh;
    if (np > ((size_t)1 << 20)) return 0;
    if (np > lzm_cap) {
        uint32_t *a = realloc(lzm_cv, np * 4);
        if (a) lzm_cv = a;
        uint32_t *t = a ? realloc(lzm_tmp, np * 4) : NULL;
        if (t) lzm_tmp = t;
        uint8_t *c = t ? realloc(lzm_cov, np) : NULL;
        if (c) lzm_cov = c;
        if (!a || !t || !c) return 0;
        lzm_cap = np;
    }
    memset(lzm_cov, 0, np);
    for (LzW *e = lz_head; e; e = e->next) {       /* in order: the last write of a pixel wins */
        if (e->r != r) continue;
        for (int k = 0; k < e->h; k++) {
            memcpy(lzm_cv + (size_t)(e->y - by0 + k) * bw + (e->x - bx0), e->px + (size_t)k * e->w, (size_t)e->w * 4);
            memset(lzm_cov + (size_t)(e->y - by0 + k) * bw + (e->x - bx0), 1, (size_t)e->w);
        }
    }
    cnt_lzm_calls++;
    cnt_lzm_in += (uint64_t)n;
    be_rt_write_begin(r);
    if (np <= 65536 && !memchr(lzm_cov, 0, np)) lzm_put(r, bx0, by0, bw, bx0, by0, bw, bh);   /* all of the box */
    else {
        /* 64 x 32 cells wholly inside the box and covered (done), drawn as rectangles of them (32 cells,
           256 KB, at most: the Vita's vertex memory takes one write in a chunk) */
        int cx0 = (bx0 + 63) / 64, cx1 = bx1 / 64, cy0 = (by0 + 31) / 32, cy1 = by1 / 32;   /* [c0, c1) */
        int ncx = cx1 - cx0, ncy = cy1 - cy0;
        static uint8_t done[32 * 16], used[32 * 16];
        if (ncx > 0 && ncy > 0 && ncx <= 32 && ncy <= 16) {
            memset(done, 0, sizeof done);
            memset(used, 0, sizeof used);
            for (int cy = 0; cy < ncy; cy++)
                for (int cx = 0; cx < ncx; cx++) {
                    int full = 1, x = (cx0 + cx) * 64 - bx0, y = (cy0 + cy) * 32 - by0;
                    for (int k = 0; k < 32 && full; k++) full = !memchr(lzm_cov + (size_t)(y + k) * bw + x, 0, 64);
                    done[cy * 32 + cx] = (uint8_t)full;
                }
            for (int cy = 0; cy < ncy; cy++)
                for (int cx = 0; cx < ncx; cx++) {
                    if (!done[cy * 32 + cx] || used[cy * 32 + cx]) continue;
                    int ex = cx;                   /* the run along the row */
                    while (ex + 1 < ncx && ex + 1 - cx < 32 && done[cy * 32 + ex + 1] && !used[cy * 32 + ex + 1]) ex++;
                    int ey = cy;                   /* the rows below with the same cells */
                    for (;;) {
                        int ok = ey + 1 < ncy && (ey + 2 - cy) * (ex - cx + 1) <= 32;
                        for (int q = cx; q <= ex && ok; q++) ok = done[(ey + 1) * 32 + q] && !used[(ey + 1) * 32 + q];
                        if (!ok) break;
                        ey++;
                    }
                    for (int yy = cy; yy <= ey; yy++) for (int q = cx; q <= ex; q++) used[yy * 32 + q] = 1;
                    lzm_put(r, bx0, by0, bw, (cx0 + cx) * 64, (cy0 + cy) * 32, (ex - cx + 1) * 64, (ey - cy + 1) * 32);
                }
        } else ncx = ncy = 0;
        if (ff12_gpu_postn_on() > 0) {             /* --postn 1: the pixels left, each once, as rectangles of rows
                                                      with the same covered runs (a write per 8 x 8 block - and per
                                                      write of the same block again - before) */
            for (int cy = 0; cy < ncy; cy++)
                for (int cx = 0; cx < ncx; cx++)
                    if (done[cy * 32 + cx])
                        for (int k = 0; k < 32; k++)
                            memset(lzm_cov + (size_t)((cy0 + cy) * 32 - by0 + k) * bw + ((cx0 + cx) * 64 - bx0), 0, 64);
            typedef struct { int x0, x1, y0; } PnRun;
            static PnRun op[64], nr[64];
            int nop = 0;
            for (int y = 0; y <= bh; y++) {
                int nn = 0;
                for (int x = 0; y < bh && x < bw;) {
                    const uint8_t *cr = lzm_cov + (size_t)y * bw;
                    if (!cr[x]) { x++; continue; }
                    int x1 = x;
                    while (x1 < bw && cr[x1]) x1++;
                    int k = 0;
                    while (k < nop && !(op[k].x0 == x && op[k].x1 == x1)) k++;
                    if (k < nop && (y + 1 - op[k].y0) * (x1 - x) <= 65536 && nn < 64) { nr[nn++] = op[k]; op[k].x1 = -1; }
                    else if (nn < 64) { nr[nn].x0 = x; nr[nn].x1 = x1; nr[nn].y0 = y; nn++; }
                    else lzm_put(r, bx0, by0, bw, bx0 + x, by0 + y, x1 - x, 1);
                    x = x1;
                }
                for (int k = 0; k < nop; k++)      /* the runs that end above this row */
                    if (op[k].x1 >= 0) lzm_put(r, bx0, by0, bw, bx0 + op[k].x0, by0 + op[k].y0, op[k].x1 - op[k].x0, y - op[k].y0);
                memcpy(op, nr, (size_t)nn * sizeof *op);
                nop = nn;
            }
        } else
        for (LzW *e = lz_head; e; e = e->next) {   /* the writes not inside those cells, from the canvas */
            if (e->r != r) continue;
            int in = ncx > 0 && e->x >= cx0 * 64 && e->y >= cy0 * 32;
            if (in) {
                int qx0 = e->x / 64 - cx0, qx1 = (e->x + e->w - 1) / 64 - cx0;
                int qy0 = e->y / 32 - cy0, qy1 = (e->y + e->h - 1) / 32 - cy0;
                in = qx1 < ncx && qy1 < ncy;
                for (int qy = qy0; qy <= qy1 && in; qy++) for (int qx = qx0; qx <= qx1 && in; qx++) in = done[qy * 32 + qx];
            }
            if (!in) lzm_put(r, bx0, by0, bw, e->x, e->y, e->w, e->h);
        }
    }
    be_rt_write_end(r);
    LzW **pp = &lz_head, *prev = NULL;             /* off the list */
    while (*pp) {
        LzW *e = *pp;
        if (e->r != r) { prev = e; pp = &e->next; continue; }
        *pp = e->next;
        if (lz_tail == e) lz_tail = prev;
        free(e->px);
        free(e);
        lz_n--;
        cnt_lz_flush++;
    }
    lzc_none(r);
    return 1;
}
/* --postn 1 (host FF12_POSTN=1): the pending target writes drawn in per target, each merged (lz_merge), also at the
   memory bound - which drew them all in global order before: the menus / license board upload textures (8 x 8 blocks,
   ~512 a frame) into the pages of the post-copy targets 1b8 and 1e0 (256 x 512 each, overlapping), so the bound's
   flush alternated between the two (~70 target switches and 4096 draws every ~8 frames; device f30250: 5485 scenes /
   142864 draws a stats window). Exact: writes into different targets commute, the merge keeps each pixel's last */
int ff12_postn = -1;
static uint64_t cnt_pn_bound, cnt_pn_tgts;
int ff12_gpu_postn_on(void)
{
    if (ff12_postn < 0) { const char *e = getenv("FF12_POSTN"); ff12_postn = e ? atoi(e) : FF12_DEF_POSTN; }
    return ff12_postn;
}
static void lz_flush(BeRt *r)                      /* r's pending writes into it, in order (r NULL: all) */
{
    if (!lz_head) return;
    if (r && !lzc_ovf && lzc_find(r) < 0) return;  /* none of r's (exact: see lzc) */
    if (ff12_lmask < 0) { const char *e = getenv("FF12_LMASK"); ff12_lmask = e ? atoi(e) : FF12_DEF_LMASK; }
    if (r && (ff12_lmask >= 2 || ff12_gpu_postn_on() > 0) && lz_merge(r)) return;
    LzW **pp = &lz_head, *prev = NULL;
    int begun = 0;
    BeRt *cur = NULL;
    while (*pp) {
        LzW *e = *pp;
        if (r && e->r != r) { prev = e; pp = &e->next; continue; }
        if (!begun || cur != e->r) { if (begun) be_rt_write_end(cur); be_rt_write_begin(e->r); begun = 1; cur = e->r; }
        be_rt_write(e->r, e->x, e->y, e->w, e->h, e->px);
        *pp = e->next;
        if (lz_tail == e) lz_tail = prev;
        free(e->px);
        free(e);
        lz_n--;
        cnt_lz_flush++;
    }
    if (begun) be_rt_write_end(cur);
    lzc_none(r);                                   /* (r NULL: the list is empty) */
}
static int lz_has(BeRt *r) { for (LzW *e = lz_head; e; e = e->next) if (e->r == r) return 1; return 0; }
static void lz_drop(BeRt *r)
{
    LzW **pp = &lz_head, *prev = NULL;
    while (*pp) {
        LzW *e = *pp;
        if (e->r != r) { prev = e; pp = &e->next; continue; }
        *pp = e->next;
        if (lz_tail == e) lz_tail = prev;
        free(e->px); free(e); lz_n--; cnt_lz_drop++;
    }
    lzc_none(r);
}
static void lz_rt_write(BeRt *r, int x, int y, int w, int h, const uint32_t *px)
{
    gcl_guard(r, x, y, x + w, y + h);
    if (!lz_on()) { be_rt_write(r, x, y, w, h, px); return; }
    LzW *e = malloc(sizeof *e);
    uint32_t *c = e ? malloc((size_t)w * h * 4) : NULL;
    if (!c) { free(e); lz_flush(r); be_rt_write(r, x, y, w, h, px); return; }
    memcpy(c, px, (size_t)w * h * 4);
    e->r = r; e->x = x; e->y = y; e->w = w; e->h = h; e->px = c; e->next = NULL;
    if (lz_tail) lz_tail->next = e; else lz_head = e;
    lz_tail = e;
    lz_n++;
    lzc_add(r);
    cnt_lz_q++;
    if (lz_n > 4096) {                             /* a bound on the memory held */
        if (ff12_gpu_postn_on() > 0) {             /* --postn 1: target by target (above) */
            cnt_pn_bound++;
            while (lz_head) { lz_flush(lz_head->r); cnt_pn_tgts++; }
        } else lz_flush(NULL);
    }
}
static void lz_pre(const BeDraw *d)                /* before a draw: what it samples, then what it draws into */
{
    if (gbox_on) gcl_guard(d->rt, gbox[0], gbox[1], gbox[2], gbox[3]);
    else gcl_guard(d->rt, d->sx, d->sy, d->sx + d->sw, d->sy + d->sh);
    gbox_on = 0;
    if (!lz_head) return;
    if (d->tex_rt && d->tex_rt != d->rt) lz_flush(d->tex_rt);
    lz_flush(d->rt);
}

static void rt_pages(const Rt *r, void (*fn)(int)) { for_pages(r->fbp * 32, r->fbw, r->psm, 0, 0, r->w, r->h, fn); }
/* --b2tex: deferred transfers in a target's area into the GS model before its pages' versions are read (it syncs, is
   drawn, sampled, shown or copied) */
static uint64_t rt_pm[MAX_RT][8];
static uint8_t rt_pm_ok[MAX_RT];
/* inside ff12_gpu_mem_written / ff12_gpu_mem_read (their page lists and read-back wishes are static): nothing is
   materialised there - their callers' hooks took what those targets hold first (ff12_gpu_b2t_rtpm) */
static int b2t_nest;
static void rt_pm_make(int k)
{
    const Rt *r = &rts[k];
    if (!rt_pm_ok[k]) {
        memset(rt_pm[k], 0, sizeof rt_pm[k]);
        int pw, ph;
        psm_page(r->psm, &pw, &ph);
        uint32_t fw = r->fbw ? r->fbw : 1;
        for (int py = 0; py < (r->h + ph - 1) / ph; py++)
            for (uint32_t px = 0; px < fw; px++) {
                uint32_t p = (r->fbp + (uint32_t)py * fw + px) & 511;
                rt_pm[k][p >> 6] |= 1ull << (p & 63);
            }
        rt_pm_ok[k] = 1;
    }
}
static void rt_b2t(const Rt *r)
{
    if (!gs_b2t_ndef || b2t_nest) return;
    int k = (int)(r - rts);
    rt_pm_make(k);
    gs_b2t_need_pm(rt_pm[k], 4);
}
/* the pages of a hook's rectangle, with the areas of the targets that own any of them (a read-back of a target syncs it
   from memory first: rt_upload) */
void ff12_gpu_b2t_rtpm(uint64_t *pm)
{ MK_SYNC();
    uint64_t add[8] = {0};
    for (int i = 0; i < 8; i++)
        for (uint64_t m = pm[i]; m; m &= m - 1) {
            int p = i * 64 + __builtin_ctzll(m);
            if (!page_rt[p]) continue;
            int k = page_rt[p] - 1;
            rt_pm_make(k);
            for (int j = 0; j < 8; j++) add[j] |= rt_pm[k][j];
        }
    for (int j = 0; j < 8; j++) pm[j] |= add[j];
}

static uint32_t max_ver_acc;
static void acc_max_ver(int p) { if (page_ver[p] > max_ver_acc) max_ver_acc = page_ver[p]; }
/* --rtvfast (A4, gsfast a398d9a): each target's vmax: at least the largest page_ver of its pages (every page_ver write goes
   through pv_note; a new target's is taken from its pages, rt_find) - while it is at most r->synced no page of it is newer
   than its sync, and a target's version check needs no walk of its pages (rt_newer) */
static void pv_note(int p, uint32_t v)
{
    if (b1a_rtvfast <= 0) return;
    for (int k = 0; k < nrt; k++)
        if (v > rts[k].vmax && (((uint32_t)p - rts[k].vp0) & 511) < rts[k].vspan) rts[k].vmax = v;
}
static void rt_b2t(const Rt *r);
static void rt_pages(const Rt *r, void (*fn)(int));
/* max_ver_acc > r->synced after max_ver_acc = 0, rt_b2t(r), rt_pages(r, acc_max_ver): the same answer (max_ver_acc is a
   scratch value each user resets) */
static inline int rt_newer(const Rt *r)
{
    max_ver_acc = 0;
    rt_b2t(r);
    if (b1a_rtvfast > 0) {
#ifndef HLE_VITA
        static int chk = -1;                       /* host debug FF12_MKCHECK=1: the walk made anyway, compared */
        if (chk < 0) { const char *e = getenv("FF12_MKCHECK"); chk = e && atoi(e) > 0; }
        if (chk && r->vmax <= r->synced) {
            static uint64_t n, bad;
            rt_pages(r, acc_max_ver);
            n++;
            bad += max_ver_acc > r->vmax;
            if (n % 20000 == 0) LOG("MKCHECK rt_newer: %llu skipped walks checked, %llu mismatches\n", (unsigned long long)n,
                                    (unsigned long long)bad);
            max_ver_acc = 0;
        }
#endif
        if (r->vmax <= r->synced) return 0;
    }
    rt_pages(r, acc_max_ver);
    return max_ver_acc > r->synced;
}

/* the pages of a render target, one rectangle each (the targets' widths are whole pages) */
static int rt_page_dims(const Rt *r, int *pw, int *ph) { psm_page(r->psm, pw, ph); return 0; }
#define RT_FOR_PAGES(r, p, px0, py0, pw, ph)                                                                          \
    for (int py0 = 0; py0 < (r)->h; py0 += (ph))                                                                      \
        for (int px0 = 0, p = (int)(((r)->fbp + (uint32_t)(py0 / (ph)) * (r)->fbw) & 511); px0 < (r)->w;            \
             px0 += (pw), p = (p + 1) & 511)

static int rt_is16(const Rt *r) { return r->psm == CT16 || r->psm == CT16S; }

/* GS memory -> render target texture: the pages memory wrote after the last sync (all of them when `all`) */
static uint64_t rt_serial;                         /* render-target content changes (gpu_shuffle's snapshot) */
static uint64_t cnt_date, cnt_fba, cnt_fba_skip;   /* draws with DATE, with FBA (its MSB not set: skip) */
/* --rtcover 1 (host FF12_RTCOVER=1; default 0): a target syncs only the page rows [0, cov) that something has drawn
   into or taken from it so far (draws: their scissor; textures from it: the rows sampled; copies, shuffles, the
   display: their rectangles). FF12's targets are RT_H = 512 rows but its frames 448: the rows below hold textures
   whose every upload made the target take the page again at its next sync. An access below cov first grows cov
   (rt_cover: the new rows taken from memory then, as a sync would have; counted). Exact: nothing reads a target's
   rows below cov (every reader covers its rows first); a page the target drew is never below cov (the draw covered
   it; cnt_rtc_late counts the contrary) */
int ff12_gpu_rtcover = -1;
static uint64_t cnt_rtc_skip, cnt_rtc_grow, cnt_rtc_growpg, cnt_rtc_late, cnt_rtc_first;
static int rtc_on(void)
{
    if (ff12_gpu_rtcover < 0) { const char *e = getenv("FF12_RTCOVER"); ff12_gpu_rtcover = e ? atoi(e) : FF12_DEF_RTCOVER; }
    return ff12_gpu_rtcover > 0;
}
static uint8_t rtup_a128[256];                     /* alpha -> the alpha / 128 domain */
extern int ff12_rbd_live;
static int debt_sync(Rt *r, int p, int x0, int y0, uint32_t *px);
static void debt_unpage(int p);
static void rt_up_page(Rt *r, int p, int x0, int y0, int pw, int ph, int all, uint32_t *px)
{
    int psm = rt_is16(r) ? r->psm : CT32;
    if (ff12_rbd_live && psm == CT32 && debt_sync(r, p, x0, y0, px)) {   /* (--rbdefer 3: done there) */
        rt_serial++;
        cnt_rtup++; px_rtup += (uint64_t)pw * ph;
        GSP_ADD(rtup, 1); GSP_ADD(rtup_px, (uint64_t)pw * ph);
        rtup_n[rtup_by & 7]++; rtup_px[rtup_by & 7] += (uint64_t)pw * ph;
        return;
    }
    {   /* debug: FF12_RTUPLOG=<first>:<last frame>: each page a target takes from memory (target, page, why) */
            static int on = -1;
            static uint64_t f0, f1;
            if (on < 0) {
                const char *e = getenv("FF12_RTUPLOG");
                on = e != NULL;
                if (e) { char *q; f0 = strtoull(e, &q, 0); f1 = *q == ':' ? strtoull(q + 1, NULL, 0) : ~0ull; }
            }
            if (on && hle_frame >= f0 && hle_frame <= f1)
                LOG("RTUP f%llu rt %03x.%u page %03x by %d all %d ver %u synced %u stamp %u\n", (unsigned long long)hle_frame,
                    r->fbp, r->fbw, p, rtup_by, all, (unsigned)page_ver[p], (unsigned)r->synced, (unsigned)stamp);
        }
        gs_need_why = 2;
        gs_mem_need(r->fbp * 32, r->fbw, psm, x0, y0, pw, ph);
        gs_need_why = 0;
        /* block-wise; a 16-bit target's alpha bit reads as 0x80 / 0 (TEXA 0x80 / 0) */
        gs_decode_rgba(psm, r->fbp * 32, r->fbw, x0, y0, pw, ph, 0x8000000000ull, px, pw);
        for (int i = 0; i < pw * ph; i++) px[i] = (px[i] & 0xFFFFFFu) | (uint32_t)rtup_a128[px[i] >> 24] << 24;
        lz_rt_write(r->be, x0, y0, pw, ph, px);
        rt_serial++;
        cnt_rtup++; px_rtup += (uint64_t)pw * ph;
        GSP_ADD(rtup, 1); GSP_ADD(rtup_px, (uint64_t)pw * ph);
        rtup_n[rtup_by & 7]++; rtup_px[rtup_by & 7] += (uint64_t)pw * ph;
}
static void rt_upload(Rt *r, int all)
{ MK_SYNC();
    PZ_SCOPE(gpurtup);
    int pw, ph;
    rt_page_dims(r, &pw, &ph);
    uint32_t *px = malloc((size_t)pw * ph * 4);
    if (!px) return;
    if (!rtup_a128[1]) for (int a = 0; a < 256; a++) rtup_a128[a] = (uint8_t)(a >= 0x80 ? 255 : a * 255 / 128);
    int rtc = rtc_on();
    be_rt_write_begin(r->be);
    RT_FOR_PAGES(r, p, x0, y0, pw, ph) {
        if (!all && (page_rt[p] || page_ver[p] <= r->synced)) continue;
        if (rtc && y0 >= r->cov) { cnt_rtc_skip += !page_rt[p]; continue; }   /* --rtcover: not synced (yet) */
        rt_up_page(r, p, x0, y0, pw, ph, all, px);
    }
    free(px);
    be_rt_write_end(r->be);
    r->synced = stamp;
    rtup_by = 5;                                   /* (the draw's, unless a caller says otherwise) */
}
/* --rtcover: rows [0, y1) of r about to be drawn into or read: the rows below cov taken from memory first (all their
   pages, as at the target's creation; but a page r drew keeps its pixels - none should be there: cnt_rtc_late) */
static void rt_b2t(const Rt *r);
static void rt_cover(Rt *r, int y1)
{ MK_SYNC();
    if (!r || !rtc_on()) return;
    if (y1 > r->h) y1 = r->h;
    if (y1 <= r->cov) return;
    int pw, ph, me = (int)(r - rts) + 1, by = rtup_by;
    rt_page_dims(r, &pw, &ph);
    int rows = (y1 + ph - 1) / ph * ph;
    if (rows > r->h) rows = r->h;
    if (r->cov_n++) cnt_rtc_grow++; else cnt_rtc_first++;
    {
        static int lim = 64;
        if (lim > 0) {
            lim--;
            LOG("GPU RT cover f%llu: rt %03x.%u psm %d rows %d -> %d (asked %d, by %d)\n", (unsigned long long)hle_frame,
                r->fbp, r->fbw, r->psm, r->cov, rows, y1, by);
        }
    }
    uint32_t *px = malloc((size_t)pw * ph * 4);
    if (!px) return;
    if (!rtup_a128[1]) for (int a = 0; a < 256; a++) rtup_a128[a] = (uint8_t)(a >= 0x80 ? 255 : a * 255 / 128);
    rt_b2t(r);
    be_rt_write_begin(r->be);
    RT_FOR_PAGES(r, p, x0, y0, pw, ph) {
        if (y0 < r->cov || y0 >= rows) continue;
        if (page_rt[p] == me) { cnt_rtc_late++; continue; }
        if (r->cov_n > 1) cnt_rtc_growpg++;
        rtup_by = by;
        rt_up_page(r, p, x0, y0, pw, ph, 1, px);
    }
    free(px);
    be_rt_write_end(r->be);
    r->cov = rows;
    rtup_by = by;
}

static Rt *rt_find(uint32_t fbp, uint32_t fbw, int psm, int create)
{
    if (b1a_mkgs <= 0) MK_SYNC();                  /* (--mkgs: only a lookup that makes or replaces a target applies the pending marks) */
    for (int k = 0; k < nrt; k++)
        if (rts[k].fbp == fbp && rts[k].fbw == fbw) { rts[k].used = ++use_clock; return &rts[k]; }
    if (!create) return NULL;
    MK_SYNC();
    Rt *r;
    if (nrt < MAX_RT) r = &rts[nrt++];
    else {                                         /* the least recently used one */
        r = &rts[0];
        for (int k = 1; k < MAX_RT; k++) if (rts[k].used < r->used) r = &rts[k];
        if (r->be) gcl_guard(r->be, 0, 0, r->w, r->h);   /* --gpureint: GPU CLUT entries there into the snapshot */
        for (int p = 0; p < 512; p++) if (page_rt[p] == (int16_t)(r - rts + 1)) us_pgen[p] = ++us_ctr;   /* (--upskip 2) */
        lz_drop(r->be);
        be_rt_free(r->be);
    }
    memset(r, 0, sizeof *r);
    r->fbp = fbp; r->fbw = fbw; r->psm = psm; r->w = (int)(fbw ? fbw : 1) * 64; r->h = RT_H;
    if (b1a_rtvfast > 0) {   /* rt_newer: its pages (rt_pages' walk: rows of bwp pages from fbp) and their largest version now */
        int pw, ph;
        psm_page(psm, &pw, &ph);
        uint32_t bwp = (psm == T8 || psm == T4) ? (r->fbw >> 1 ? r->fbw >> 1 : 1) : (r->fbw ? r->fbw : 1);
        uint32_t rows = (uint32_t)((r->h - 1) / ph + 1), cols = (uint32_t)((r->w - 1) / pw + 1);
        r->vp0 = fbp & 511;
        r->vspan = cols <= bwp && rows * bwp < 512 ? rows * bwp : 512;
        max_ver_acc = 0;
        rt_pages(r, acc_max_ver);
        r->vmax = max_ver_acc;
    }
    r->be = be_rt_new(r->w, r->h);
    rt_pm_ok[r - rts] = 0;                         /* (--b2tex: its area, and deferred transfers there first) */
    if (gs_b2t_ndef) gs_b2t_need(fbp * 32, r->fbw, psm, 0, 0, r->w, r->h, 4);
    rtup_by = 0; rt_upload(r, 1);                               /* starts as what GS memory holds there */
    r->used = ++use_clock;
    LOG("GPU: render target %d: page %03x, %dx%d, psm %d\n", (int)(r - rts), fbp, r->w, r->h, psm);
    return r;
}

static BeZb *zb_get(uint32_t zbp, int w, int h)
{
    for (int k = 0; k < nzb; k++)
        if (zbs[k].zbp == zbp && zbs[k].w == w && zbs[k].h == h) return zbs[k].zb;
    if (nzb == 16) return NULL;
    Zb *z = &zbs[nzb++];
    z->zbp = zbp; z->w = w; z->h = h;
    z->zb = be_zb_new(w, h);
    return z->zb;
}

/* render target -> GS memory: the pages it drew that memory lacks (the CPU side is about to read them). The target
   first takes the pages memory has newer, so that afterwards both agree everywhere. */
static uint8_t want[512];                          /* pages a read-back is for */
static void rbd_page_written(int p, uint32_t skip);
static void debt_page(int p, int why);
uint64_t ff12_rb_ns[5];                            /* (ff12_gs.h: the STOREIMG line's split) */
uint32_t ff12_rb_pages, ff12_rb_calls;
uint64_t ff12_split_now(void);
static void rt_readback(Rt *r)
{ MK_SYNC();
    PZ_SCOPE(gpurb);
    uint64_t tq0 = ff12_split_now(), tq1;
    ff12_rb_calls++;
    fr_cur = FR_RB;
    ff12_gpu_flush();
    tq1 = ff12_split_now();
    ff12_rb_ns[0] += tq1 - tq0;
    rt_b2t(r);                                     /* (none inside ff12_gpu_mem_written / _read: done before) */
    rtup_by = 1; rt_upload(r, 0);
    tq0 = ff12_split_now();
    ff12_rb_ns[1] += tq0 - tq1;
    int pw, ph, me = (int)(r - rts) + 1;
    rt_page_dims(r, &pw, &ph);
    /* any wanted page of this target (the first read waits for the GPU) */
    int bx0 = 1 << 30, by0 = 1 << 30, bx1 = -1, by1 = -1;
    RT_FOR_PAGES(r, p, x0, y0, pw, ph) {
        if (page_rt[p] != me || !want[p]) continue;
        if (x0 < bx0) bx0 = x0;
        if (y0 < by0) by0 = y0;
        if (x0 + pw > bx1) bx1 = x0 + pw;
        if (y0 + ph > by1) by1 = y0 + ph;
    }
    if (bx1 < 0) { stamp++; r->synced = stamp; return; }
    uint32_t *px = malloc((size_t)pw * ph * 4);
    if (!px) return;
    int rbi_pages = 0, rbi_p0 = -1;
    RT_FOR_PAGES(r, p, x0, y0, pw, ph) {           /* page by page: CPU reads of GPU memory are slow (only the wanted) */
        if (page_rt[p] != me || !want[p]) continue;
        if (!rbi_pages++) rbi_p0 = p;
        debt_page(p, 7);                           /* (--rbdefer: none should be there) */
        int skipm = lz_on() && r->psm == CT32;      /* memory's current blocks (page_mblk) are left as they are */
        tq0 = ff12_split_now();
        if (!skipm) lz_flush(r->be);
        be_rt_read(r->be, x0, y0, pw, ph, px);
        tq1 = ff12_split_now();
        ff12_rb_ns[rbi_pages == 1 ? 2 : 3] += tq1 - tq0;
        ff12_rb_pages++;
        cnt_readback++; px_readback += (uint64_t)pw * ph;
        GSP_ADD(rb, 1); GSP_ADD(rb_px, (uint64_t)pw * ph); GSP_ADD(rb_clut, rb_why[0] == 'c');
        rb_by[rb_why[0] == 'u' ? 0 : rb_why[0] == 't' ? 1 : rb_why[0] == 'c' ? 2 : 3]++;
        rbh_note(r->fbp);
        {
            static int shown;
            static int other;
            if (shown < 12 || (rb_why[0] != 'u' && rb_why[0] != 't' && other < 40)) {
                if (shown < 12) shown++; else other++;
                LOG("GPU read-back (%s) f%llu: RT page %03x fbw %u, page %03x\n", rb_why, (unsigned long long)hle_frame,
                    r->fbp, r->fbw, p);
#ifndef HLE_VITA
                if (rb_why[0] == '?' && other < 3) {
                    void *bt[10];
                    int nb = backtrace(bt, 10);
                    for (int i = 0; i < nb; i++) LOG("    bt %p (rt_readback %p)\n", bt[i], (void *)rt_readback);
                }
#endif
            }
        }
        /* --uppart: memory's current pixels in the page's blocks it holds in part (page_pxm) stay memory's */
        uint32_t keepb = page_pblk[p] & ~(skipm ? page_mblk[p] : 0u);
        static uint32_t keepv[2048];
        if (keepb && page_pxm[p] && !rt_is16(r))
            for (int ly = 0; ly < 32; ly++)
                for (int lx = 0; lx < 64; lx++)
                    if ((keepb >> blk32[ly >> 3][lx >> 3] & 1) && (page_pxm[p][ly * 8 + (lx >> 3)] >> (lx & 7) & 1))
                        keepv[ly * 64 + lx] = gs_rd_pix(CT32, r->fbp * 32, r->fbw, x0 + lx, y0 + ly);
        if (rt_is16(r)) {
            for (int y = 0; y < ph; y++)
                for (int x = 0; x < pw; x++) {
                    uint32_t c = px[y * pw + x], a = ((c >> 24) * 128 + 127) / 255;   /* back to 0..0x80 */
                    gs_wr_pix(r->psm, r->fbp * 32, r->fbw, x0 + x, y0 + y, ((c & 0xFF) >> 3) | (((c >> 11) & 31) << 5) |
                              (((c >> 19) & 31) << 10) | (a >= 0x40 ? 0x8000u : 0u));
                }
            rbd_page_written(p, 0);                /* (--rbdefer 2) */
        } else {                                   /* CT32: the alpha back to 0..0x80, then block by block (memory's
                                                      current blocks, page_mblk, left as they are) */
            static uint8_t a80[256];
            if (!a80[255]) for (int a = 0; a < 256; a++) a80[a] = (uint8_t)((a * 128 + 127) / 255);
            gs_put_rect32(r->fbp * 32, r->fbw, x0, y0, pw, ph, px, pw, skipm ? (uint32_t)page_mblk[p] : 0u, a80);
            rbd_page_written(p, (skipm ? (uint32_t)page_mblk[p] : 0u) | (page_pxm[p] ? keepb : 0u));   /* (--rbdefer 2) */
            if (keepb && page_pxm[p]) {
                for (int ly = 0; ly < 32; ly++)
                    for (int lx = 0; lx < 64; lx++)
                        if ((keepb >> blk32[ly >> 3][lx >> 3] & 1) && (page_pxm[p][ly * 8 + (lx >> 3)] >> (lx & 7) & 1)) {
                            gs_wr_pix(CT32, r->fbp * 32, r->fbw, x0 + lx, y0 + ly, keepv[ly * 64 + lx]);
                            cnt_upp_keep++;
                        }
            }
        }
        page_pblk[p] = 0;
        ff12_rb_ns[4] += ff12_split_now() - tq1;
        TGM_TOUCH(p);
        page_rt[p] = 0;
        page_ver[p] = stamp + 1;                   /* memory changed there: textures decoded from it redo */
        pv_note(p, stamp + 1);
        pv_gen++;
        us_pgen[p] = ++us_ctr;
        mw_pgen[p] = us_ctr;
        page_tag[p] = ++tag_fresh;
        page_fresh(p);
    }
    free(px);
    stamp++;
    r->synced = stamp;                             /* it had memory's newer pages already (rt_upload above) */
    if (rbi_win())
        LOG("RBI f%llu %s key %011llx rt %03x fbw %u psm %d pages %d first %03x px %d\n", (unsigned long long)hle_frame,
            rb_why, (unsigned long long)rb_key, r->fbp, r->fbw, r->psm, rbi_pages, rbi_p0, rbi_pages * pw * ph);
}

static Rt *cur_rt_for_pages;
static void mark_gpu(int p) { MK_SYNC(); TGM_TOUCH(p); if (ff12_rbd_live) debt_unpage(p); page_rt[p] = (int16_t)(cur_rt_for_pages - rts + 1); page_mblk[p] = 0; page_pblk[p] = 0; page_tag[p] = ++tag_fresh; page_fresh(p); us_pgen[p] = ++us_ctr; }
/* mark_gpu over several boxes (a two-pass batch's runs, which overlap): the marks noted in order (mk_note), then each
   page set once as its last mark left it - the same page state and counters as the marks one by one (each mark takes
   the next value of tag_fresh, ep_ctr, chg_ctr and us_ctr, one each). mk_end(reps): the noted marks made reps times
   over (the same box again: each page as the last round's mark left it) */
static uint32_t mk_last[512], mk_seen[512], mk_ser, mk_idx;
static int16_t mk_list[512];
static int mk_n;
/* for_pages(bp, bw, psm, x, y, w, h, mark_gpu), the counters kept in registers (the same marks in the same order) */
static void mark_gpu_rect(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{ MK_SYNC();
    if (w <= 0 || h <= 0) return;
    int pw, ph;
    psm_page(psm, &pw, &ph);
    uint32_t bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
    uint32_t p0 = bp >> 5, extra = (bp & 31) != 0;
    const int16_t id = (int16_t)(cur_rt_for_pages - rts + 1);
    uint64_t tf = tag_fresh;
    uint32_t ec = ep_ctr, cc = chg_ctr, uc = us_ctr;
    for (int py = y / ph; py <= (y + h - 1) / ph; py++)
        for (int px = x / pw; px <= (x + w - 1) / pw + (int)extra; px++) {
            int p = (int)((p0 + (uint32_t)py * bwp + (uint32_t)px) & 511);
            TGM_TOUCH(p);
            if (ff12_rbd_live) debt_unpage(p);    /* (--rbdefer: the page the target's again) */
            page_rt[p] = id; page_mblk[p] = 0; page_pblk[p] = 0; page_tag[p] = ++tf;
            pg_ep[p] = ++ec; pg_chg[p] = ++cc; us_pgen[p] = ++uc;
        }
    tag_fresh = tf; ep_ctr = ec; chg_ctr = cc; us_ctr = uc;
}
static void mk_begin(void)
{
    MK_SYNC();
    if (++mk_ser == 0) { memset(mk_seen, 0, sizeof mk_seen); mk_ser = 1; }
    mk_n = 0;
    mk_idx = 0;
}
#ifndef HLE_VITA
static int mk_chk = -1;                            /* host debug FF12_MKCHECK=1: each mk_end compared with the marks one
                                                      by one (MKCHECK line every 600 frames; mismatches must stay 0) */
static int16_t mk_seq[8192];
static uint64_t mk_cnt[2];
#endif
static void mk_note(int p)
{
    if (mk_seen[p] != mk_ser) { mk_seen[p] = mk_ser; mk_list[mk_n++] = (int16_t)p; }
#ifndef HLE_VITA
    if (mk_chk && mk_idx < 8192) mk_seq[mk_idx] = (int16_t)p;
#endif
    mk_last[p] = ++mk_idx;
}
static void mk_end(uint32_t reps)
{
    if (!mk_idx) return;
#ifndef HLE_VITA
    if (mk_chk < 0) { const char *e = getenv("FF12_MKCHECK"); mk_chk = e && atoi(e) > 0; }
    static int16_t c_rt[512];
    static uint32_t c_mblk[512], c_pblk[512], c_ep[512], c_chg[512], c_us[512];
    static uint64_t c_tag[512];
    uint64_t c_tf = tag_fresh;
    uint32_t c_ec = ep_ctr, c_cc = chg_ctr, c_uc = us_ctr;
    const int chk = mk_chk > 0 && mk_idx <= 8192;
    if (chk) {                                     /* the marks one by one, on copies */
        memcpy(c_rt, page_rt, sizeof c_rt); memcpy(c_mblk, page_mblk, sizeof c_mblk); memcpy(c_pblk, page_pblk, sizeof c_pblk);
        memcpy(c_ep, pg_ep, sizeof c_ep); memcpy(c_chg, pg_chg, sizeof c_chg); memcpy(c_us, us_pgen, sizeof c_us);
        memcpy(c_tag, page_tag, sizeof c_tag);
        for (uint32_t rr = 0; rr < reps; rr++)
            for (uint32_t i = 0; i < mk_idx; i++) {
                int p = mk_seq[i];
                c_rt[p] = (int16_t)(cur_rt_for_pages - rts + 1); c_mblk[p] = 0; c_pblk[p] = 0; c_tag[p] = ++c_tf;
                c_ep[p] = ++c_ec; c_chg[p] = ++c_cc; c_us[p] = ++c_uc;
            }
    }
#endif
    const uint32_t r0 = (reps - 1) * mk_idx;
    const int16_t id = (int16_t)(cur_rt_for_pages - rts + 1);
    const uint64_t t0 = tag_fresh;
    const uint32_t e0 = ep_ctr, c0 = chg_ctr, u0 = us_ctr;
    for (int i = 0; i < mk_n; i++) {
        int p = mk_list[i];
        uint32_t k = r0 + mk_last[p];
        TGM_TOUCH(p);
        if (ff12_rbd_live) debt_unpage(p);        /* (--rbdefer: the page the target's again) */
        page_rt[p] = id; page_mblk[p] = 0; page_pblk[p] = 0; page_tag[p] = t0 + k;
        pg_ep[p] = e0 + k; pg_chg[p] = c0 + k; us_pgen[p] = u0 + k;
    }
    const uint32_t all = reps * mk_idx;
    tag_fresh = t0 + all; ep_ctr = e0 + all; chg_ctr = c0 + all; us_ctr = u0 + all;
#ifndef HLE_VITA
    if (chk) {
        mk_cnt[0]++;
        mk_cnt[1] += memcmp(c_rt, page_rt, sizeof c_rt) || memcmp(c_mblk, page_mblk, sizeof c_mblk) ||
                     memcmp(c_pblk, page_pblk, sizeof c_pblk) || memcmp(c_ep, pg_ep, sizeof c_ep) ||
                     memcmp(c_chg, pg_chg, sizeof c_chg) || memcmp(c_us, us_pgen, sizeof c_us) ||
                     memcmp(c_tag, page_tag, sizeof c_tag) || c_tf != tag_fresh || c_ec != ep_ctr || c_cc != chg_ctr ||
                     c_uc != us_ctr;
        static uint64_t said;
        if (hle_frame / 600 != said) {
            said = hle_frame / 600;
            LOG("MKCHECK f%llu: page marks set once checked %llu, mismatches %llu\n", (unsigned long long)hle_frame,
                (unsigned long long)mk_cnt[0], (unsigned long long)mk_cnt[1]);
        }
    }
#endif
}
static struct { const char *who; uint64_t n; } mkw[48];   /* (--mkgs diagnostic: who applied the pending marks) */
static void mk_sync_(const char *who)
{
    if (b1a_mkgs > 1) {
        int i = 0;
        while (i < 47 && mkw[i].who && mkw[i].who != who) i++;
        mkw[i].who = who; mkw[i].n++;
    }
    Rt *keep = cur_rt_for_pages;
    mkp.on = 0;
    cur_rt_for_pages = (Rt *)mkp.rt;               /* (mk_end names the pages' target by it) */
    mk_end(mkp.reps);
    cur_rt_for_pages = keep;
    cnt_mkd[2]++;
}
/* --mkgs: the marks of one box (mark_gpu_rect's) pending. The page list is the box's (same fbp / bwp / page ranges = the
   same pages in the same order: mk_end(a) then mk_end(b) over one list = mk_end(a + b)) */
static void mk_gs_defer(Rt *r, uint32_t fbp, uint32_t fbw, int fpsm, int x0, int y0, int x1, int y1)
{
    int pw, ph;
    psm_page(fpsm, &pw, &ph);
    const uint32_t bwp = (fpsm == T8 || fpsm == T4) ? (fbw >> 1 ? fbw >> 1 : 1) : (fbw ? fbw : 1);
    const int py0 = y0 / ph, py1 = y1 / ph, px0 = x0 / pw, px1 = x1 / pw;
    {   /* (how often the key of the previous flush's marks came again, whatever applied them in between) */
        static struct { const Rt *r; uint32_t fbp, bwp; int a, b, c, d; } last;
        cnt_mkg[2] += last.r == r && last.fbp == fbp && last.bwp == bwp && last.a == py0 && last.b == py1 && last.c == px0 && last.d == px1;
        last.r = r; last.fbp = fbp; last.bwp = bwp; last.a = py0; last.b = py1; last.c = px0; last.d = px1;
    }
    if (mkp.on && mkp.gs && mkp.rt == (const void *)r && mkp.fbp == fbp && mkp.gbwp == bwp && mkp.gpy0 == py0 &&
        mkp.gpy1 == py1 && mkp.gpx0 == px0 && mkp.gpx1 == px1) {
        mkp.reps++;
        cnt_mkg[1]++;
        return;
    }
    mk_begin();                                    /* (applies the pending ones first) */
    for_pages(fbp * 32, fbw, fpsm, x0, y0, x1 - x0 + 1, y1 - y0 + 1, mk_note);
    if (!mk_idx) return;
    mkp.fbp = fbp; mkp.gbwp = bwp; mkp.gpy0 = py0; mkp.gpy1 = py1; mkp.gpx0 = px0; mkp.gpx1 = px1;
    mkp.rt = r; mkp.reps = 1; mkp.gs = 1; mkp.on = 1;
    memset(mkp.bm, 0, sizeof mkp.bm);              /* (the pages pending: tex_get's memo reads only the others without applying them) */
    for (int i = 0; i < mk_n; i++) mkp.bm[mk_list[i] >> 6] |= 1ull << (mk_list[i] & 63);
    cnt_mkg[0]++;
}
static void mark_mem(int p) { MK_SYNC(); TGM_TOUCH(p); page_rt[p] = 0; page_ver[p] = stamp; pv_note(p, stamp); pv_gen++; }
static int dirty_rt_acc;
static void find_dirty(int p) { MK_SYNC(); if (page_rt[p] && !dirty_rt_acc) dirty_rt_acc = page_rt[p]; }
static int other_rt;                               /* find_other: a page drawn by a target other than this one */
static void find_other(int p) { MK_SYNC(); if (page_rt[p] && page_rt[p] != other_rt && !dirty_rt_acc) dirty_rt_acc = page_rt[p]; }
static void set_want(int p) { want[p] = 1; }
static void clear_rt_pages(int p) { MK_SYNC(); if (page_rt[p] == dirty_rt_acc) page_rt[p] = 0; }
static void bump_ver(int p) { TGM_TOUCH(p); page_ver[p] = stamp; pv_note(p, stamp); pv_gen++; }

/* ------------------------------------------------------------------ lazy local copies
   A local -> local copy (CT32) out of a render target is taken on the GPU (a snapshot of the source rectangle, in order
   with the drawing, no wait) and goes into GS memory only when something needs those pages: a read of memory (a
   texture, a CLUT, the display, another copy), a draw there, or a transfer that writes them in part. A transfer that
   overwrites every block it wrote first drops it unread (the title screen copies two strips of the frame into a
   picture it sends again before drawing it: a read-back each, every other frame, before). */
#define MAX_CPY 8
typedef struct {
    int live;
    uint32_t dbp, dbw;
    int dx, dy, w, h;
    BeRt *snap;                                    /* w x h (rounded up), the source pixels at copy time */
    int sw, sh;
    uint32_t dead[512];                            /* its blocks written whole since by transfers: never go in */
} Cpy;
static Cpy cpys[MAX_CPY];
static uint8_t page_cpy[512];                      /* pending copies that write the page */
static int ncpy_live;
static uint64_t cnt_cpy_gpu, cnt_cpy_mat, cnt_cpy_drop;

static void cpy_unmark(Cpy *c)
{
    ct32_blocks(c->dbp, c->dbw, c->dx, c->dy, c->w, c->h);
    for (int k = 0; k < blk_n; k++) if (page_cpy[blk_list[k]]) page_cpy[blk_list[k]]--;
    c->live = 0;
    ncpy_live--;
}
/* into GS memory now (waits for the GPU) */
static void cpy_materialize(Cpy *c)
{ MK_SYNC();
    PZ_SCOPE(gpurb);
    fr_cur = FR_CPY;
    ff12_gpu_flush();
    if (rbi_win())
        LOG("RBM f%llu %s key %011llx copy to %04x bw %u %d,%d %dx%d\n", (unsigned long long)hle_frame, rb_why,
            (unsigned long long)rb_key, c->dbp, c->dbw, c->dx, c->dy, c->w, c->h);
    uint32_t *px = malloc((size_t)c->sw * c->sh * 4);
    if (px) {
        be_rt_read(c->snap, 0, 0, c->sw, c->sh, px);
        stamp++;
        uint32_t bw1 = c->dbw ? c->dbw : 1;
        for (int y = 0; y < c->h; y++)
            for (int x = 0; x < c->w; x++) {
                int X = c->dx + x, Y = c->dy + y;
                uint32_t a8 = c->dbp + ((uint32_t)(Y >> 5) * bw1 + (uint32_t)(X >> 6)) * 32u + blk32[(Y >> 3) & 3][(X >> 3) & 7];
                if (c->dead[(a8 >> 5) & 511] >> (a8 & 31) & 1) continue;
                uint32_t v = px[(size_t)y * c->sw + x], a = ((v >> 24) * 128 + 127) / 255;
                gs_wr_pix(CT32, c->dbp, c->dbw, X, Y, (v & 0xFFFFFFu) | (a << 24));
            }
        free(px);
    }
    /* the copy's blocks: memory's now (the save of the blocks' pages around them was taken by the copy's caller) */
    uint32_t dbp = c->dbp, dbw = c->dbw;
    int dx = c->dx, dy = c->dy, w = c->w, h = c->h;
    cpy_unmark(c);
    ct32_blocks(dbp, dbw, dx, dy, w, h);
    for (int k = 0; k < blk_n; k++) {
        int p = blk_list[k];
        TGM_TOUCH(p);
        page_ver[p] = stamp;
        pv_note(p, stamp);
        page_tag[p] = ++tag_fresh;
        page_fresh(p);
        us_pgen[p] = ++us_ctr;
        mw_pgen[p] = us_ctr;
    }
    pv_gen++;
    cnt_cpy_mat++;
}
/* the pending copies that write any page of a rectangle of a buffer go into memory first */
static int cpy_hit;
static void cpy_acc(int p) { if (page_cpy[p]) cpy_hit = 1; }
static void cpy_need(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (!ncpy_live || w <= 0 || h <= 0) return;
    cpy_hit = 0;
    for_pages(bp, bw, psm, x, y, w, h, cpy_acc);
    if (!cpy_hit) return;
    static uint32_t mine[512];                     /* the blocks asked for (CT32: exact; else whole pages) */
    memset(mine, 0, sizeof mine);
    if (psm == CT32) {
        ct32_blocks(bp, bw, x, y, w, h);
        for (int i = 0; i < blk_n; i++) mine[blk_list[i]] = blk_touch[blk_list[i]];
    } else {
        int pw, ph;
        psm_page(psm, &pw, &ph);
        uint32_t bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
        for (int py = y / ph; py <= (y + h - 1) / ph; py++)
            for (int px = x / pw; px <= (x + w - 1) / pw + ((bp & 31) != 0); px++)
                mine[((bp >> 5) + (uint32_t)py * bwp + (uint32_t)px) & 511] = 0xFFFFFFFFu;
    }
    for (int k = 0; k < MAX_CPY; k++) {
        Cpy *c = &cpys[k];
        if (!c->live) continue;
        ct32_blocks(c->dbp, c->dbw, c->dx, c->dy, c->w, c->h);
        int touch = 0;
        for (int i = 0; i < blk_n && !touch; i++)
            touch = (mine[blk_list[i]] & blk_touch[blk_list[i]] & ~c->dead[blk_list[i]]) != 0;
        if (touch) {
            static int lim = -1;                   /* debug: FF12_CPYLOG: who needs a copy in memory (40 lines) */
            if (lim < 0) lim = getenv("FF12_CPYLOG") ? 40 : 0;
            if (lim > 0) {
                lim--;
                LOG("CPYLOG f%llu: copy to %04x bw %u (%d,%d) %dx%d needed by %04x bw %u psm %d (%d,%d) %dx%d (%s)\n",
                    (unsigned long long)hle_frame, c->dbp, c->dbw, c->dx, c->dy, c->w, c->h, bp, bw, psm, x, y, w, h, rb_why);
            }
            cpy_materialize(c);
        }
    }
}
static void cpy_need_rt(const Rt *r) { if (ncpy_live) cpy_need(r->fbp * 32, r->fbw, r->psm, 0, 0, r->w, r->h); }
/* a CT32 write about to happen: the copies' blocks it writes whole die (a copy all dead is dropped); one whose block
   it writes in part goes into memory first */
/* --bui N (lane BUI 2026-12-07; default 0; exact): bit 0 - a CT32 transfer none of whose pages a pending copy writes
   (page_cpy, kept by cpy_mark / cpy_unmark over each copy's blocks' pages; for_pages names a superset of ct32_blocks'
   pages) touches no copy's block: the per-copy block walks below change nothing then and are left out (cpy_need has
   the same test). Garuda f5100-7800 +2.1 (3/3), ~0.76 ms/vb of GS work.
   Bits 1-3 (lane BUI2, default off, exact by construction; ff12_gs.c, need --pendix's page index): bit 1 (2) pend_add's
   index candidates handled by pointer, pend[]'s index searched only for one dropped; bit 2 (4) gsm_flush (a reader's
   owed blocks) takes the pending transfers on the owed pages from the page index, oldest first, instead of reading
   every pending transfer; bit 3 (8) gs_pending_rect takes the newest transfer on its pages from the index */
#ifdef HLE_VITA
int ff12_bui = 7;   /* 2026-12-07 Vita default 7 (bits 0-2; bit 3 left off: --bui 15 changed g9/g13/Garuda shots by <=2 levels while every pair and triple incl. 7 was byte-identical - coordinator bisect). BUI2 bits 1-2: Garuda +3.3 with 15, gsm_flush 1388->708 ms. Lane BUI: page check before the CT32 copy-range walk; Garuda +2.1 3/3; exact: qc 26/26, 16 shot pairs identical) */
#else
int ff12_bui;
#endif
static void cpy_written_ct32(uint32_t bp, uint32_t bw, int x, int y, int w, int h)
{
    if (!ncpy_live || w <= 0 || h <= 0) return;
    if (ff12_bui & 1) {
        cpy_hit = 0;
        for_pages(bp, bw, CT32, x, y, w, h, cpy_acc);
        if (!cpy_hit) return;
    }
    static uint32_t full[512], touch[512];
    ct32_blocks(bp, bw, x, y, w, h);
    memset(full, 0, sizeof full);
    memset(touch, 0, sizeof touch);
    for (int k = 0; k < blk_n; k++) { full[blk_list[k]] = blk_full[blk_list[k]]; touch[blk_list[k]] = blk_touch[blk_list[k]]; }
    for (int k = 0; k < MAX_CPY; k++) {
        Cpy *c = &cpys[k];
        if (!c->live) continue;
        ct32_blocks(c->dbp, c->dbw, c->dx, c->dy, c->w, c->h);
        int partial = 0, alive = 0;
        for (int i = 0; i < blk_n; i++) {
            int p = blk_list[i];
            uint32_t hit = blk_touch[p] & ~c->dead[p] & touch[p];
            if (hit & ~full[p]) partial = 1;
            c->dead[p] |= hit & full[p];
            if (blk_touch[p] & ~c->dead[p]) alive = 1;
        }
        if (partial) cpy_materialize(c);
        else if (!alive) { cpy_unmark(c); cnt_cpy_drop++; }
    }
}

/* a local -> local copy: on the GPU when its source is a render target's, CT32 to CT32 in whole blocks; 1 if done */
static Rt *rt_of_page(int p) { MK_SYNC(); return page_rt[p] ? &rts[page_rt[p] - 1] : NULL; }
extern int ff12_rbd_live;
static void rbd_written(int psm, uint32_t bp, uint32_t bw, int x, int y, int w, int h);
static const char *rbd_wsrc = "transfer";
/* the textured quad of a block copy on the GPU: target pixels (x0, y0) + w x h from source texels (s0, t0) */
static void quad_copy(BeRt *dst, int dw, int dh, int x0, int y0, BeRt *src, int tw, int th, int s0, int t0, int w, int h,
                      int cmask, float afix)
{
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = dst; d.cmask = cmask; d.sx = x0; d.sy = y0; d.sw = w; d.sh = h; d.tex_rt = src;
    (void)dw; (void)dh;
    d.tsize[0] = d.tsize[2] = (float)tw; d.tsize[1] = d.tsize[3] = (float)th;
    d.toff[2] = 128.0f; d.toff[3] = 1.0f;
    d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;     /* DECAL + alpha, texel coords, clamp */
    d.afix = afix;
    float X0 = (float)x0, Y0 = (float)y0, X1 = (float)(x0 + w), Y1 = (float)(y0 + h);
    float S0 = (float)s0, T0 = (float)t0, S1 = (float)(s0 + w), T1 = (float)(t0 + h);
    Vtx q[6] = {{X0, Y0, 0, {255, 255, 255, 128}, S0, T0, 1, 1.0f}, {X1, Y0, 0, {255, 255, 255, 128}, S1, T0, 1, 1.0f},
                {X0, Y1, 0, {255, 255, 255, 128}, S0, T1, 1, 1.0f}, {X1, Y0, 0, {255, 255, 255, 128}, S1, T0, 1, 1.0f},
                {X1, Y1, 0, {255, 255, 255, 128}, S1, T1, 1, 1.0f}, {X0, Y1, 0, {255, 255, 255, 128}, S0, T1, 1, 1.0f}};
#ifndef HLE_VITA
    sct_kind = cmask == 15 ? "shufsnap" : "shuf";
#endif
    lz_pre(&d);
    be_draw(&d, q, 6);
}

/* FF12's channel shuffle (the Nalbina floor's light mask, TBP 3fc0): per 256-byte block of a CT32 render target, a CT16
   self-copy (0,0)-(7,7) -> (8,0) inside the block, which in CT32 terms is B = R, A = G for the block's 8 x 8 pixels
   (derived from the swizzle tables). Done on the GPU: a snapshot of the whole target (taken again only when something
   else has written a render target since: the shuffle writes B and A only, so the snapshot's R and G stay right), then
   each block drawn back with B and A from R and G (the alpha as the target keeps it: values over 0x80 clamp). The
   blocks follow each other into the same target (on GXM a target switch is a scene). 1 if done. FF12_NO_GPUSHUF: off. */
static const uint8_t bt32i[32][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}, {3, 0}, {2, 1}, {3, 1}, {0, 2}, {1, 2},
                                     {0, 3}, {1, 3}, {2, 2}, {3, 2}, {2, 3}, {3, 3}, {4, 0}, {5, 0}, {4, 1}, {5, 1},
                                     {6, 0}, {7, 0}, {6, 1}, {7, 1}, {4, 2}, {5, 2}, {4, 3}, {5, 3}, {6, 2}, {7, 2},
                                     {6, 3}, {7, 3}};   /* block -> (x, y) in 8 x 8 units in its CT32 page */
/* --uppart: a CT32 buffer's 8 x 8 block (bx, by): its page, block number and place (lx0, ly0) in the page */
static inline void ct32_blk_at(uint32_t bp, uint32_t bw, int bx, int by, int *p, int *b, int *lx0, int *ly0)
{
    uint32_t a = bp + ((uint32_t)(by >> 2) * (bw ? bw : 1) + (uint32_t)(bx >> 3)) * 32u + blk32[by & 3][bx & 7];
    *p = (int)((a >> 5) & 511); *b = (int)(a & 31);
    *lx0 = bt32i[*b][0] * 8; *ly0 = bt32i[*b][1] * 8;
}
static inline int pxm_get(int p, int lx, int ly) { return page_pxm[p] && (page_pxm[p][ly * 8 + (lx >> 3)] >> (lx & 7) & 1); }
/* the pixels of a CT32 rectangle in the blocks part[p] names: memory's (page_pxm); 0 if there is no memory for it */
static int pxm_mark(uint32_t bp, uint32_t bw, int x, int y, int w, int h, const uint32_t *part)
{ MK_SYNC();
    for (int by = y >> 3; by <= (y + h - 1) >> 3; by++)
        for (int bx = x >> 3; bx <= (x + w - 1) >> 3; bx++) {
            int p, b, lx0, ly0;
            ct32_blk_at(bp, bw, bx, by, &p, &b, &lx0, &ly0);
            if (!(part[p] >> b & 1)) continue;
            if (!page_pxm[p] && !(page_pxm[p] = calloc(256, 1))) return 0;
            if (!(page_pblk[p] >> b & 1)) for (int j = 0; j < 8; j++) page_pxm[p][(ly0 + j) * 8 + (lx0 >> 3)] = 0;
            int x0 = x > bx * 8 ? x : bx * 8, x1 = x + w < bx * 8 + 8 ? x + w : bx * 8 + 8;
            int y0 = y > by * 8 ? y : by * 8, y1 = y + h < by * 8 + 8 ? y + h : by * 8 + 8;
            for (int yy = y0; yy < y1; yy++)
                for (int xx = x0; xx < x1; xx++) {
                    int lx = lx0 + (xx & 7), ly = ly0 + (yy & 7);
                    page_pxm[p][ly * 8 + (lx >> 3)] |= (uint8_t)(1u << (lx & 7));
                }
            page_pblk[p] |= 1u << b;
            cnt_upp_px += (uint64_t)(x1 - x0) * (y1 - y0);
        }
    return 1;
}
/* of the blocks `mask` of page p, those a CT32 read of the rectangle reads where memory's pixels (page_pxm) do not cover it */
static uint32_t pxm_short(uint32_t bp, uint32_t bw, int x, int y, int w, int h, int p, uint32_t mask)
{
    uint32_t sh = 0;
    for (int by = y >> 3; by <= (y + h - 1) >> 3; by++)
        for (int bx = x >> 3; bx <= (x + w - 1) >> 3; bx++) {
            int q, b, lx0, ly0;
            ct32_blk_at(bp, bw, bx, by, &q, &b, &lx0, &ly0);
            if (q != p || !(mask >> b & 1) || (sh >> b & 1)) continue;
            if (!page_pxm[p]) { sh |= 1u << b; continue; }
            int x0 = x > bx * 8 ? x : bx * 8, x1 = x + w < bx * 8 + 8 ? x + w : bx * 8 + 8;
            int y0 = y > by * 8 ? y : by * 8, y1 = y + h < by * 8 + 8 ? y + h : by * 8 + 8;
            for (int yy = y0; yy < y1 && !(sh >> b & 1); yy++)
                for (int xx = x0; xx < x1; xx++)
                    if (!pxm_get(p, lx0 + (xx & 7), ly0 + (yy & 7))) { sh |= 1u << b; break; }
        }
    return sh;
}
static uint64_t cnt_shuf, cnt_shuf_snap, cnt_shuf_draws, cnt_shuf_ip;
static BeRt *snap, *snap_of;                       /* the shuffle's snapshot of a target */
static int snap_w, snap_h;
static uint64_t snap_serial;
static int shuf_snapshot(Rt *rs, int model_skip)   /* the snapshot of rs, taken again if anything drew since */
{
    if (!snap || snap_of != rs->be || snap_serial != rt_serial || snap_w != rs->w || snap_h != rs->h) {
        if (!snap || snap_w != rs->w || snap_h != rs->h) {
            be_rt_free(snap);
            snap = be_rt_new(rs->w, rs->h);
            snap_w = rs->w; snap_h = rs->h;
        }
        if (!snap) return 0;
#ifndef HLE_VITA
        sct_skip = model_skip;                     /* (the scene model: sceGxm would draw it in place) */
#else
        (void)model_skip;
#endif
        quad_copy(snap, rs->w, rs->h, 0, 0, rs->be, rs->w, rs->h, 0, 0, rs->w, rs->h, 15, -1.0f);
        snap_of = rs->be; snap_serial = rt_serial;
        cnt_shuf_snap++;
    }
    return 1;
}
/* --shuffle N (host FF12_SHUFFLE=N): 0 a draw per block (above); 1 the blocks of a sweep collected (the target's page
   bookkeeping at once, as before) and drawn as one draw when anything else touches the GPU - from the snapshot; 2 as 1,
   in place where the back-end has a fragment program reading the target (sceGxm; no snapshot, so no scene of its own),
   else as 1 (the host's scene model then counts it as sceGxm would) */
int ff12_gpu_shuffle_opt = FF12_DEF_SHUFFLE;
static int shuf_mode = -1;
static Rt *shuf_rt;
#define SHUF_MAX 1024
/* --shufsweep N (host FF12_SHUFSWEEP=N; default 0): 1 a target of up to SHUF_CAP blocks is collected too (the ground
   shadow's 256 x 256 mask lives in a 256 x 512 target, 2048 blocks: before, each of its ~1024 copies a sweep was a draw
   of its own, sampling a snapshot), its memory-newer check redone at a block only when a page version or the target's
   sync changed since (as the per-block path would see it), and a sweep drawn as row runs of blocks (the same pixels:
   one quad a run instead of one a block) */
#define SHUF_CAP 4096
int ff12_gpu_shufsweep = -1;
static int shs_by0, shs_by1;                       /* the rows of blocks collected */
static uint32_t shs_gen, shs_synced;               /* pv_gen, the target's synced at the last memory-newer check */
static uint64_t cnt_shs_blk, cnt_shs_sweeps, cnt_shs_quads, cnt_shs_resync, cnt_shs_chk;
int ff12_gpu_shufsweep_on(void)
{
    if (ff12_gpu_shufsweep < 0) {
        const char *e = getenv("FF12_SHUFSWEEP");
        ff12_gpu_shufsweep = e ? atoi(e) : FF12_DEF_SHUFSWEEP;
    }
    return ff12_gpu_shufsweep;
}
static uint16_t shuf_xy[SHUF_CAP][2];
static uint64_t shuf_bits[SHUF_CAP / 64];          /* blocks collected (index y / 8 * w / 8 + x / 8) */
static void shuf_draw(Rt *rs, int ip, const Vtx *q, int nv);
static void shuf_flush(void)
{
    int n = shuf_n;
    Rt *rs = shuf_rt;
    shuf_n = 0;
    static Vtx q[6 * SHUF_MAX];
    int ip = n && rs && rs->be && shuf_mode == 2 && be_shuffle_ok();
    if (!n || !rs || !rs->be || (!ip && !shuf_snapshot(rs, shuf_mode == 2))) {
        if (ff12_gpu_shufsweep > 0 && rs)          /* (the row runs below read the bits: none left behind) */
            for (int i = 0; i < n; i++) {
                int bi = (shuf_xy[i][1] >> 3) * (rs->w >> 3) + (shuf_xy[i][0] >> 3);
                shuf_bits[bi >> 6] &= ~(1ull << (bi & 63));
            }
        return;
    }
    if (ff12_gpu_shufsweep > 0) {                 /* --shufsweep: row runs of the collected blocks, SHUF_MAX quads a draw */
        int bw = rs->w >> 3, nq = 0;
        for (int by = shs_by0; by <= shs_by1; by++)
            for (int bx = 0, b0 = by * bw; bx < bw;) {
                int bi = b0 + bx;
                if (!(shuf_bits[bi >> 6] >> (bi & 63) & 1)) { bx++; continue; }
                int e = bx;
                for (; e < bw && (shuf_bits[(b0 + e) >> 6] >> ((b0 + e) & 63) & 1); e++)
                    shuf_bits[(b0 + e) >> 6] &= ~(1ull << ((b0 + e) & 63));
                float X0 = (float)(bx * 8), Y0 = (float)(by * 8), X1 = (float)(e * 8), Y1 = (float)(by * 8 + 8);
                const float c[6][2] = {{X0, Y0}, {X1, Y0}, {X0, Y1}, {X1, Y0}, {X1, Y1}, {X0, Y1}};
                for (int k = 0; k < 6; k++) {
                    Vtx v = {c[k][0], c[k][1], 0, {255, 255, 255, 128}, c[k][0], c[k][1], 1, 1.0f};
                    q[6 * nq + k] = v;
                }
                cnt_shs_quads++;
                if (++nq == SHUF_MAX) { shuf_draw(rs, ip, q, 6 * nq); nq = 0; }
                bx = e;
            }
        if (nq) shuf_draw(rs, ip, q, 6 * nq);
        cnt_shs_sweeps++;
        return;
    }
    for (int i = 0; i < n; i++) {
        int x = shuf_xy[i][0], y = shuf_xy[i][1], bi = (y >> 3) * (rs->w >> 3) + (x >> 3);
        shuf_bits[bi >> 6] &= ~(1ull << (bi & 63));
        float X0 = (float)x, Y0 = (float)y, X1 = (float)(x + 8), Y1 = (float)(y + 8);
        Vtx *o = &q[6 * i];
        const float c[6][2] = {{X0, Y0}, {X1, Y0}, {X0, Y1}, {X1, Y0}, {X1, Y1}, {X0, Y1}};
        for (int k = 0; k < 6; k++) {
            Vtx v = {c[k][0], c[k][1], 0, {255, 255, 255, 128}, c[k][0], c[k][1], 1, 1.0f};
            o[k] = v;
        }
    }
    shuf_draw(rs, ip, q, 6 * n);
}
static void shuf_draw(Rt *rs, int ip, const Vtx *q, int nv)
{
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = rs->be; d.cmask = 4 | 8; d.sx = 0; d.sy = 0; d.sw = rs->w; d.sh = rs->h;
    if (ip) d.shuf = 1;
    else {
        d.tex_rt = snap;
        d.tsize[0] = d.tsize[2] = (float)rs->w; d.tsize[1] = d.tsize[3] = (float)rs->h;
        d.toff[2] = 128.0f; d.toff[3] = 1.0f;
        d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;   /* DECAL + alpha, texel coords, clamp */
        d.afix = -500.0f;
    }
#ifndef HLE_VITA
    sct_kind = "shuf";
#endif
    lz_pre(&d);
    be_draw(&d, q, nv);
    cnt_shuf_draws++;
    cnt_shuf_ip += (uint64_t)ip;
}
static int gpu_shuffle(uint32_t bp)
{
    static int off = -1;
    static const uint8_t bt32i[32][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}, {3, 0}, {2, 1}, {3, 1}, {0, 2}, {1, 2},
                                         {0, 3}, {1, 3}, {2, 2}, {3, 2}, {2, 3}, {3, 3}, {4, 0}, {5, 0}, {4, 1}, {5, 1},
                                         {6, 0}, {7, 0}, {6, 1}, {7, 1}, {4, 2}, {5, 2}, {4, 3}, {5, 3}, {6, 2}, {7, 2},
                                         {6, 3}, {7, 3}};   /* block -> (x, y) in 8 x 8 units in its CT32 page */
    if (off < 0) off = getenv("FF12_NO_GPUSHUF") != NULL;
    if (off) return 0;
    if (shuf_mode < 0) {
        const char *e = getenv("FF12_SHUFFLE");
        shuf_mode = e ? atoi(e) : ff12_gpu_shuffle_opt > 0 ? ff12_gpu_shuffle_opt : 0;
        if (shuf_mode) LOG("GPU: --shuffle %d: a channel-shuffle sweep as one draw%s\n", shuf_mode,
                           shuf_mode == 2 ? " (in place where the back-end can)" : "");
        if (ff12_gpu_shufsweep_on() > 0)
            LOG("GPU: --shufsweep %d: large targets' sweeps collected too, drawn as row runs\n", ff12_gpu_shufsweep);
    }
    Rt *rs = rt_of_page((int)((bp >> 5) & 511));
    if (!rs || rs->psm != CT32 || !rs->fbw) return 0;
    int pg = (int)((bp >> 5) - rs->fbp);
    if (pg < 0) return 0;
    int x = (pg % (int)rs->fbw) * 64 + bt32i[bp & 31][0] * 8, y = (pg / (int)rs->fbw) * 32 + bt32i[bp & 31][1] * 8;
    if (x + 8 > rs->w || y + 8 > rs->h) return 0;
    rtup_by = 2; rt_cover(rs, y + 8); rtup_by = 5; /* (--rtcover: the block's rows) */
    int nblk = (rs->w >> 3) * ((rs->h + 7) >> 3), big = nblk > SHUF_MAX, cap = big ? SHUF_CAP : SHUF_MAX;
    if (shuf_mode > 0 && (!big || ff12_gpu_shufsweep_on() > 0) && nblk <= SHUF_CAP) {
        if (shuf_n && (shuf_rt != rs || shuf_n == cap)) shuf_flush();
        if (nbv || nnv) { fr_cur = FR_SHUF; ff12_gpu_flush(); }   /* a batch before it (the collected blocks before that) */
        if (!shuf_n) {
            max_ver_acc = 0;                       /* memory newer than the target: the target first */
            rt_b2t(rs), rt_pages(rs, acc_max_ver);
            if (max_ver_acc > rs->synced) { rtup_by = 2; rt_upload(rs, 0); }
            shs_gen = pv_gen; shs_synced = rs->synced;
            shs_by0 = shs_by1 = y >> 3;
        } else if (big) {                          /* (--shufsweep) as a draw a block checks it at each block */
            rt_b2t(rs);
            if (pv_gen != shs_gen || rs->synced != shs_synced) {
                max_ver_acc = 0;
                rt_pages(rs, acc_max_ver);
                cnt_shs_chk++;
                if (max_ver_acc > rs->synced) { shuf_flush(); rtup_by = 2; rt_upload(rs, 0); cnt_shs_resync++; }
                shs_gen = pv_gen; shs_synced = rs->synced;
            }
        }
        if (y >> 3 < shs_by0) shs_by0 = y >> 3;
        if (y >> 3 > shs_by1) shs_by1 = y >> 3;
        if (big) cnt_shs_blk++;
        int bi = (y >> 3) * (rs->w >> 3) + (x >> 3);
        if (!((shuf_bits[bi >> 6] >> (bi & 63)) & 1)) {   /* (twice the same block: the same result - B, A from R, G) */
            shuf_bits[bi >> 6] |= 1ull << (bi & 63);
            shuf_xy[shuf_n][0] = (uint16_t)x;
            shuf_xy[shuf_n][1] = (uint16_t)y;
            shuf_n++;
        }
        shuf_rt = rs;
        cur_rt_for_pages = rs;                     /* memory lacks this now */
        for_pages(rs->fbp * 32, rs->fbw, CT32, x, y, 8, 8, mark_gpu);
        cnt_shuf++;
        return 1;
    }
    fr_cur = FR_SHUF;
    ff12_gpu_flush();
    max_ver_acc = 0;                               /* memory newer than the target: the target first */
    rt_b2t(rs), rt_pages(rs, acc_max_ver);
    if (max_ver_acc > rs->synced) { rtup_by = 2; rt_upload(rs, 0); }
    if (!shuf_snapshot(rs, 0)) return 0;
    quad_copy(rs->be, rs->w, rs->h, x, y, snap, rs->w, rs->h, x, y, 8, 8, 4 | 8, -500.0f);
    cur_rt_for_pages = rs;                         /* memory lacks this now */
    for_pages(rs->fbp * 32, rs->fbw, CT32, x, y, 8, 8, mark_gpu);
    cnt_shuf++;
    cnt_shuf_draws++;
    return 1;
}

int ff12_cpycen;                                   /* --cpycen F (MN census, lane MENU; debug): local -> local copies
                                                      from frame F logged (CPYCEN lines, the first 300) */
int ff12_gpu_copy(uint32_t sbp, uint32_t sbw, int spsm, int sx, int sy, uint32_t dbp, uint32_t dbw, int dpsm, int dx,
                  int dy, int w, int h)
{ MK_SYNC();
    if (__builtin_expect(ff12_cpycen > 0, 0) && hle_frame >= (uint64_t)ff12_cpycen) {
        static int lim = 300;
        if (lim > 0) {
            lim--;
            LOG("CPYCEN f%llu: src %04x bw %u psm %d (%d,%d) -> dst %04x bw %u psm %d (%d,%d) %dx%d; src target %d, dst target %d\n",
                (unsigned long long)hle_frame, sbp, sbw, spsm, sx, sy, dbp, dbw, dpsm, dx, dy, w, h,
                page_rt[(sbp >> 5) & 511], page_rt[(dbp >> 5) & 511]);
        }
    }
    CH0_EV();                                  /* (B2: GS-side work) */
    c3_before_page(sbp); c3_before_page(dbp);     /* (--c3) */
    if (ff12_c3 == 2 && spsm == CT16 && dpsm == CT16 && sbp == dbp && c3b_shuf_copy(dbp)) return 1;   /* (--c3 2) */
    static int off = -1;
    if (off < 0) off = getenv("FF12_NO_GPUCOPY") != NULL;
    if (ff12_gpu_on && !off && spsm == CT16 && dpsm == CT16 && sbp == dbp && !sx && !sy && dx == 8 && !dy && w == 8 &&
        h == 8 && gpu_shuffle(sbp))
        return 1;
    if (!ff12_gpu_on || off || spsm != CT32 || dpsm != CT32 || w <= 0 || h <= 0 || ((dx | dy | w | h) & 7) || (sbp & 31))
        return 0;
    Rt *rs = rt_of_page((int)((sbp >> 5) & 511));
    if (!rs || rs->fbp != (sbp >> 5) || rs->fbw != sbw || rs->psm != CT32 || sx + w > rs->w || sy + h > rs->h) return 0;
    int slot = -1;
    for (int k = 0; k < MAX_CPY; k++) if (!cpys[k].live) { slot = k; break; }
    if (slot < 0) return 0;
    fr_cur = FR_COPY;
    ff12_gpu_flush();
    cpy_need(sbp, sbw, spsm, sx, sy, w, h);        /* its source: pending copies there first */
    cpy_written_ct32(dbp, dbw, dx, dy, w, h);      /* an older copy to the same place: overwritten */
    if (rt_of_page((int)((sbp >> 5) & 511)) != rs) return 0;
    rtup_by = 3; rt_cover(rs, sy + h); rtup_by = 5;   /* (--rtcover: the source rectangle's rows) */
    max_ver_acc = 0;                               /* the source as memory has it newer */
    rt_b2t(rs), rt_pages(rs, acc_max_ver);
    if (max_ver_acc > rs->synced) { rtup_by = 3; rt_upload(rs, 0); }
    /* the destination's pages: whole blocks only, none of them a render target's */
    ct32_blocks(dbp, dbw, dx, dy, w, h);
    for (int k = 0; k < blk_n; k++) if (page_rt[blk_list[k]] || blk_touch[blk_list[k]] != blk_full[blk_list[k]]) return 0;
    Cpy *c = &cpys[slot];
    int sw = (w + 7) & ~7, sh = (h + 7) & ~7;
    if (!c->snap || c->sw != sw || c->sh != sh) { be_rt_free(c->snap); c->snap = be_rt_new(sw, sh); c->sw = sw; c->sh = sh; }
    if (!c->snap) return 0;
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = c->snap; d.cmask = 15; d.sw = sw; d.sh = sh; d.tex_rt = rs->be;
    d.tsize[0] = d.tsize[2] = (float)rs->w; d.tsize[1] = d.tsize[3] = (float)rs->h;
    d.toff[2] = 128.0f; d.toff[3] = 1.0f;
    d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;     /* DECAL + alpha, texel coords, clamp */
    d.afix = -1.0f;
    float X1 = (float)w, Y1 = (float)h, S0 = (float)sx, T0 = (float)sy, S1 = (float)(sx + w), T1 = (float)(sy + h);
    Vtx q[6] = {{0, 0, 0, {255, 255, 255, 128}, S0, T0, 1, 1.0f}, {X1, 0, 0, {255, 255, 255, 128}, S1, T0, 1, 1.0f},
                {0, Y1, 0, {255, 255, 255, 128}, S0, T1, 1, 1.0f}, {X1, 0, 0, {255, 255, 255, 128}, S1, T0, 1, 1.0f},
                {X1, Y1, 0, {255, 255, 255, 128}, S1, T1, 1, 1.0f}, {0, Y1, 0, {255, 255, 255, 128}, S0, T1, 1, 1.0f}};
#ifndef HLE_VITA
    sct_kind = "cpysnap";
#endif
    lz_pre(&d);
    be_draw(&d, q, 6);
    if (ff12_rbd_live) { rbd_wsrc = "gpu copy"; rbd_written(CT32, dbp, dbw, dx, dy, w, h); rbd_wsrc = "transfer"; }   /* (--rbdefer: written, in this order) */
    c->live = 1; c->dbp = dbp; c->dbw = dbw; c->dx = dx; c->dy = dy; c->w = w; c->h = h;
    memset(c->dead, 0, sizeof c->dead);
    ncpy_live++;
    for (int k = 0; k < blk_n; k++) page_cpy[blk_list[k]]++;
    cnt_cpy_gpu++;
    return 1;
}

/* ------------------------------------------------------------------ GPU CLUTs (--gpureint 1, host FF12_GPUREINT=1)
   A CLUT load (CT32 / CT24 entries, CSM1 or CSM2) whose entries lie in blocks only a CT32 render target holds (the GPU
   drew them, memory lacks them) does not read the target back. Each entry is a pixel of the CLUT (CSM1 T8: 16 x 16
   with index bits 3 and 4 swapped, T4: 8 x 2 at entry CSA * 16; CSM2: a row of the buffer from TEXCLUT), addressed as
   the CPU load reads it (rd_pix CT32, width 1): its block's page in the target and its place in the page (bt32i) give
   its texel. Entries in blocks memory has are read from memory as before; the others are looked up on the GPU: the
   batch's palette gets a per-entry table (pidx_tex: the entry's texel) and the shader samples the target there
   (u_palon 2). The GS latched the CLUT at the load: before anything writes those texels of the target (a draw over
   them, a write into the target there, its eviction) they are copied on the GPU into a 16 x 16 snapshot (entry e at
   (e & 15, e >> 4), gcl_snap) and looked up there. No CPU wait, no CPU decode, and the target need not first take
   memory's newer pages (the read-back's RT sync); the cost is a small GPU copy when the target changes there. */
int ff12_gpu_reint = -1;
static int reint_on(void)
{
    if (ff12_gpu_reint < 0) {
        const char *e = getenv("FF12_GPUREINT");
        ff12_gpu_reint = e ? atoi(e) : FF12_DEF_GPUREINT;
    }
    return ff12_gpu_reint > 0;
}
int ff12_gpu_reint_on(void) { return reint_on(); }
static BeRt *gcl_src;                              /* the texture the GPU entries are in: gcl_rt's, or gcl_snap */
static Rt *gcl_rt;                                 /* (NULL: the snapshot) */
static uint8_t gcl_on[256];                        /* the CLUT buffer's entries looked up on the GPU */
static int16_t gcl_x[256], gcl_y[256];             /* their texels in gcl_src */
static int gcl_n;                                  /* how many */
static int gcl_bx0, gcl_by0, gcl_bx1, gcl_by1;     /* their texels' box (a quick test for the guard) */
static BeRt *gcl_snap;                             /* 16 x 16 */
static uint32_t gcl_gen = 1;                       /* bumped when gcl_* change (the batch's pidx_tex follows) */
static Rt *gpr_rt;                                 /* the last probe's answer: its target, entries, texels */
static uint8_t gpr_on[256];
static int16_t gpr_x[256], gpr_y[256];
static int gpr_n;
/* loads with GPU entries, entries, snapshots, CPU fallbacks (no snapshot memory), probes refused: target not CT32,
   two targets, outside the target, a pending copy there */
static uint64_t cnt_gcl[8];
static void gcl_box(void)
{
    gcl_bx0 = gcl_by0 = 1 << 30; gcl_bx1 = gcl_by1 = -1;
    for (int e = 0; e < 256; e++) {
        if (!gcl_on[e]) continue;
        if (gcl_x[e] < gcl_bx0) gcl_bx0 = gcl_x[e];
        if (gcl_y[e] < gcl_by0) gcl_by0 = gcl_y[e];
        if (gcl_x[e] + 1 > gcl_bx1) gcl_bx1 = gcl_x[e] + 1;
        if (gcl_y[e] + 1 > gcl_by1) gcl_by1 = gcl_y[e] + 1;
    }
}
/* w x 1 texels of src (sw x sh) from (x, y) into the snapshot at (X, Y) (a GPU copy; the source's pending lazy writes
   are not needed: GPU-only blocks have none) */
static void gcl_run(BeRt *src, int sw, int sh, int X, int Y, int x, int y, int w)
{
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = gcl_snap; d.cmask = 15; d.sx = X; d.sy = Y; d.sw = w; d.sh = 1; d.tex_rt = src;
    d.tsize[0] = d.tsize[2] = (float)sw; d.tsize[1] = d.tsize[3] = (float)sh;
    d.toff[2] = 128.0f; d.toff[3] = 1.0f;
    d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;     /* DECAL + alpha, texel coords, clamp */
    d.afix = -1.0f;
    float X0 = (float)X, Y0 = (float)Y, X1 = (float)(X + w), Y1 = (float)(Y + 1);
    float S0 = (float)x, T0 = (float)y, S1 = (float)(x + w), T1 = (float)(y + 1);
    Vtx q[6] = {{X0, Y0, 0, {255, 255, 255, 128}, S0, T0, 1, 1.0f}, {X1, Y0, 0, {255, 255, 255, 128}, S1, T0, 1, 1.0f},
                {X0, Y1, 0, {255, 255, 255, 128}, S0, T1, 1, 1.0f}, {X1, Y0, 0, {255, 255, 255, 128}, S1, T0, 1, 1.0f},
                {X1, Y1, 0, {255, 255, 255, 128}, S1, T1, 1, 1.0f}, {X0, Y1, 0, {255, 255, 255, 128}, S0, T1, 1, 1.0f}};
#ifndef HLE_VITA
    sct_kind = "gclsnap";
#endif
    be_draw(&d, q, 6);
}
/* entries (on[e]) at texels (x[e], y[e]) of src into the snapshot: runs of consecutive texels per row of 16 */
static void gcl_copy(BeRt *src, int sw, int sh, const uint8_t *on, int16_t *x, int16_t *y)
{
    for (int row = 0; row < 16; row++)
        for (int i = 0; i < 16;) {
            int e = row * 16 + i;
            if (!on[e]) { i++; continue; }
            int j = i + 1;
            while (j < 16 && on[row * 16 + j] && x[row * 16 + j] == x[e] + (j - i) && y[row * 16 + j] == y[e]) j++;
            gcl_run(src, sw, sh, i, row, x[e], y[e], j - i);
            for (int k = i; k < j; k++) { x[row * 16 + k] = (int16_t)k; y[row * 16 + k] = (int16_t)row; }
            i = j;
        }
}
/* no snapshot memory: the GPU entries read back into the CLUT buffer (the old way: waits for the GPU) */
static void gcl_to_cpu(void)
{
    for (int e = 0; e < 256; e++) {
        if (!gcl_on[e]) continue;
        uint32_t c;
        be_rt_read(gcl_src, gcl_x[e], gcl_y[e], 1, 1, &c);
        uint32_t a = ((c >> 24) * 128 + 127) / 255;
        gs_clut[e] = (c & 0xFFFFFFu) | a << 24;
        gs_clut16[e] = 0;
        gcl_on[e] = 0;
        gs_clut_sname[e >> 4] = 0;                 /* (--clutatlas 2: unnamed) */
    }
    gcl_n = 0; gcl_src = NULL; gcl_rt = NULL; gcl_gen++;
    gs_clut_ver++;
    cnt_gcl[3]++;
}
/* the GPU entries into the snapshot (their texels in the target are about to change, or a second source joins) */
static void gcl_to_snap(void)
{
    if (!gcl_n || !gcl_rt) return;
    if (!gcl_snap) gcl_snap = be_rt_new(16, 16);
    if (!gcl_snap) { gcl_to_cpu(); return; }
    gcl_copy(gcl_src, gcl_rt->w, gcl_rt->h, gcl_on, gcl_x, gcl_y);
    gcl_src = gcl_snap; gcl_rt = NULL; gcl_gen++;
    gcl_box();
    cnt_gcl[2]++;
}
/* r's texels [x0, x1) x [y0, y1) are about to change */
static void gcl_guard(BeRt *r, int x0, int y0, int x1, int y1)
{
    if (!gcl_n || !gcl_rt || r != gcl_src) return;
    if (gcl_bx0 >= x1 || gcl_bx1 <= x0 || gcl_by0 >= y1 || gcl_by1 <= y0) return;
    for (int e = 0; e < 256; e++)
        if (gcl_on[e] && gcl_x[e] >= x0 && gcl_x[e] < x1 && gcl_y[e] >= y0 && gcl_y[e] < y1) { gcl_to_snap(); return; }
}
/* a CLUT load (ff12_gs.c clut_load: cbp, cpsm, CSM, n entries into the buffer from entry base; CSM2: from (cx, cy) of a
   row): the number of entries the GPU gives (gpr_*), 0 when the load needs only memory or cannot go to the GPU (then
   it reads as before) */
int ff12_gpu_clut_probe(uint32_t cbp, int cpsm, int csm, int n, int base, int cx, int cy)
{ MK_SYNC();
    CH0_EV();                                  /* (B2: GS-side work) */
    gpr_n = 0; gpr_rt = NULL;
    if (!ff12_gpu_on || !reint_on() || (cpsm != CT32 && cpsm != CT24) || n <= 0 || n > 256) return 0;
    Rt *r = NULL;
    memset(gpr_on, 0, sizeof gpr_on);
    if (!csm && (n == 256 || n == 16)) {           /* CSM1: its blocks first (cbp + 0 .. 3, or cbp alone - every pixel
                                                      of a block meets the same page and block tests below): none with a
                                                      pending copy and none a target's that memory lacks, so every pixel
                                                      takes the loop's first `continue`, as the loop finds */
        int all = 1;
        for (int k = 0; k < (n == 256 ? 4 : 1) && all; k++) {
            uint32_t a = (cbp + (uint32_t)k) & 0x3FFFu;
            int p = (int)(a >> 5), b = (int)(a & 31);
            all = !(ncpy_live && page_cpy[p]) && (!page_rt[p] || (page_mblk[p] >> b & 1));
        }
        if (all) return 0;                         /* (gpr_rt NULL, gpr_n 0, gpr_on clear: as the loop leaves them) */
    }
    for (int i = 0; i < n; i++) {
        int x, y;                                  /* the CLUT pixel, as clut_load reads it (CT32, width 1) */
        if (!csm) {
            if (n == 256) { int p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1); x = p & 15; y = p >> 4; }
            else { x = i & 7; y = i >> 3; }
        } else { x = cx + i; y = cy; }
        uint32_t a = (cbp + ((uint32_t)(y >> 5) + (uint32_t)(x >> 6)) * 32u + blk32[(y >> 3) & 3][(x >> 3) & 7]) & 0x3FFFu;
        int p = (int)(a >> 5), b = (int)(a & 31);
        if (ncpy_live && page_cpy[p]) { cnt_gcl[7]++; return 0; }   /* a pending copy writes there: as before */
        if (!page_rt[p] || (page_mblk[p] >> b & 1)) continue;        /* memory has this block */
        if ((page_pblk[p] >> b & 1) && pxm_get(p, bt32i[b][0] * 8 + (x & 7), bt32i[b][1] * 8 + (y & 7))) continue;   /* pixel */
        Rt *q = &rts[page_rt[p] - 1];
        if (q->psm != CT32 || !q->fbw) { cnt_gcl[4]++; return 0; }
        if (r && q != r) { cnt_gcl[5]++; return 0; }
        r = q;
        uint32_t rel = ((uint32_t)p - r->fbp) & 511;
        int tx = (int)(rel % r->fbw) * 64 + bt32i[b][0] * 8 + (x & 7), ty = (int)(rel / r->fbw) * 32 + bt32i[b][1] * 8 + (y & 7);
        if (tx >= r->w || ty >= r->h) { cnt_gcl[6]++; return 0; }
        int e = (base + i) & 255;
        gpr_on[e] = 1; gpr_x[e] = (int16_t)tx; gpr_y[e] = (int16_t)ty;
        gpr_n++;
    }
    gpr_rt = r;
    return gpr_n;
}
/* --clutfast 1 (ff12_gs.c): a CSM1 load's blocks a[0 .. nb - 1] as a load at generation G (ff12_gpu_gen_now after it)
   found them: no pending copy there, each memory's now (no target owns its page, or memory holds the block: the load
   reads memory there - no read-back - and the probe finds no target), and nothing wrote memory there since - no
   transfer (us_bgen: ff12_gpu_mem_written; a transfer --upskip skips writes the bytes memory has), no read-back, no
   copy landing (mw_pgen). A draw there in between makes the blocks the target's (mark_gpu) but writes no memory: they
   are memory's again only by a transfer (us_bgen) or a skipped one (the same bytes). Then a load there reads what that
   load read */
uint32_t ff12_gpu_gen_now(void) { MK_SYNC(); return us_ctr; }
int ff12_gpu_clut_loc_ok(const uint32_t *a, int nb, uint32_t G)
{ MK_SYNC();
    for (int k = 0; k < nb; k++) {
        uint32_t x = a[k] & 16383u, p = x >> 5, b = x & 31;
        if ((ncpy_live && page_cpy[p]) || (page_rt[p] && !(page_mblk[p] >> b & 1))) return 0;
        if (us_bgen[x] > G || mw_pgen[p] > G) return 0;
    }
    return 1;
}
/* the GPU entries now (the CLUT buffer's other entries are the CPU's) */
int ff12_gpu_clut_gpu(int e) { return gcl_on[e & 255]; }
int ff12_gpu_clut_gpu_any(int base, int n) { for (int i = 0; i < n; i++) if (gcl_on[(base + i) & 255]) return 1; return 0; }   /* (--clutfast2) */
int ff12_gpu_clut_gpu_n(void) { return gcl_n; }            /* how many (0: ff12_gpu_clut_gpu is 0 for all) */
/* the load is in the CLUT buffer now (after the flush of the draws queued with the old one): its entries (n from base)
   are memory's values, or (gpu: the probe's answer is for this load) the GPU's where the probe said */
void ff12_gpu_clut_commit(int n, int base, int gpu)
{
    CH0_EV();                                  /* (B2: GS-side work) */
    if (!ff12_gpu_on) return;
    int had = 0;
    for (int i = 0; i < n && i < 256; i++) {       /* the entries this load wrote: no longer the old GPU ones */
        int e = (base + i) & 255;
        if (gcl_on[e]) { gcl_on[e] = 0; gcl_n--; had = 1; }
    }
    if (!gpu || !gpr_rt || !gpr_n) {
        if (had) { gcl_gen++; if (!gcl_n) { gcl_src = NULL; gcl_rt = NULL; } else gcl_box(); }
        return;
    }
    cnt_gcl[0]++;
    cnt_gcl[1] += (uint64_t)gpr_n;
    if (gcl_n && gcl_src != gpr_rt->be) {          /* two sources: the older entries into the snapshot, these too */
        gcl_to_snap();
        if (gcl_n && gcl_src == gcl_snap) {
            int16_t x[256], y[256];
            memcpy(x, gpr_x, sizeof x); memcpy(y, gpr_y, sizeof y);
            gcl_copy(gpr_rt->be, gpr_rt->w, gpr_rt->h, gpr_on, x, y);
            for (int e = 0; e < 256; e++)
                if (gpr_on[e]) { gcl_on[e] = 1; gcl_x[e] = x[e]; gcl_y[e] = y[e]; gcl_n++; }
            gcl_gen++;
            gcl_box();
            return;
        }
    }
    if (!gcl_n) { gcl_src = gpr_rt->be; gcl_rt = gpr_rt; }
    for (int e = 0; e < 256; e++)
        if (gpr_on[e]) { gcl_on[e] = 1; gcl_x[e] = gpr_x[e]; gcl_y[e] = gpr_y[e]; gcl_n++; }
    gcl_gen++;
    gcl_box();
}

/* the transfer in progress writes these blocks through to their target (ff12_gpu_image, once memory has them) */
static int16_t wt_page[512], wt_rt[512];
static uint32_t wt_mask[512];
static uint32_t wt_full[512];                      /* (wt_mask: the blocks it writes; wt_full: of those, whole - --uppart) */
static uint32_t upp_part[512];                     /* --uppart: the transfer's blocks written in part, by page */
static uint32_t wtr_bp, wtr_bw;                    /* the transfer's rectangle (wt_apply from memory: blocks in part) */
static int wtr_x, wtr_y, wtr_w, wtr_h;
static int wt_n, wt_viamem;
static void wt_apply(const uint8_t *data, uint32_t bp, uint32_t bw, int x, int y, int w, int h);
/* the transfer in progress: the pages it writes, whole or not, and their tags before it (named in ff12_gpu_image) */
static int16_t up_page[512];
static uint8_t up_whole[512];
static uint64_t up_tag[512];
static int up_n;
static uint32_t up_bp, up_bw;
static int up_psm, up_x, up_y, up_w, up_h;
static int up_pw_, up_ph_, up_aligned, up_blocks;
static uint32_t up_bwp;
static void up_note(int p)
{ MK_SYNC();
    for (int k = 0; k < up_n; k++) if (up_page[k] == p) return;
    if (up_n == 512) return;
    int whole = 0;
    if (up_blocks) whole = blk_full[p] == 0xFFFFFFFFu;
    else if (up_aligned) {                         /* the page's place in the buffer: whole if the rectangle covers it */
        uint32_t rel = ((uint32_t)p - (up_bp >> 5)) & 511;
        int qx = (int)(rel % up_bwp), qy = (int)(rel / up_bwp);
        whole = up_x <= qx * up_pw_ && up_x + up_w >= (qx + 1) * up_pw_ && up_y <= qy * up_ph_ && up_y + up_h >= (qy + 1) * up_ph_;
    }
    up_page[up_n] = (int16_t)p; up_whole[up_n] = (uint8_t)whole; up_tag[up_n++] = page_tag[p];
    page_tag[p] = ++tag_fresh;                     /* until the data is known (ff12_gpu_image) */
}

/* ---- --upskip 1 (ff12_gs.c): a host -> local transfer whose bytes the destination holds already is skipped whole.
   A record per destination (BITBLTBUF's destination half, TRXPOS's, TRXREG -> the data's hash and the us_G of the
   ff12_gpu_mem_written that wrote it); it holds while every block it wrote still has that generation, no page-wide
   event came after it, no target owns the pages and the queued batch does not draw (or write depth) there.
   --upskip 2 (and 3, its check): as 1, and
   - a page a target owns holds too, where the transfer writes whole blocks of a CT32 target's page (not all of the
     page: that one becomes memory's), which it writes through into the target and memory, and no page-wide event
     came after the record (a draw there - mark_gpu -, a read-back, a lazy copy landing, the target dropped: us_pgen).
     Then the record's transfer wrote those blocks through as well (a page becomes a target's by a draw only), the
     target's pixels there are the ones the write-through made of these bytes (every write of a target's pixels is one
     of those events, or a transfer - us_bgen -, or a sync from memory, which has these bytes there) and memory's are
     these bytes: the transfer again leaves both as they are. The skip does its bookkeeping (ff12_gpu_upskip_apply:
     the blocks memory's too, page_mblk; none held in part, page_pblk); no page version bump (textures decoded there
     stay valid - they hold these bytes), no fresh block names;
   - the records are 4-way set-associative (512 sets; the oldest replaced): destinations that share a slot in 1's
     direct-mapped table evict each other's record every frame (golden 2 f7200-7600: 1861 transfers, 7%). */
typedef struct { uint64_t bb, pos, rg, H; uint32_t G; } UsRec;
#define US_N 2048
static UsRec us_rec[US_N];
extern int ff12_upskip;
uint64_t ff12_usk_gst[4];                          /* checks: [0] the same, [1] no / another record, [2] written since,
                                                      [3] busy (a lazy copy, write-through, shuffle, no block grid) */
static uint64_t us_qm[8];
static uint64_t us_qk[3];                           /* --uskqm: the key us_qm holds the mask of */
static int us_qk_ok;
#define US_TP 16
static int us_tpn;                                 /* --upskip 2: the last check's target pages and its blocks there */
static int16_t us_tpp[US_TP];
static uint32_t us_tpb[US_TP];
static void us_page(int p) { MK_SYNC(); us_pgen[p] = ++us_ctr; }
static void us_qpage(int p) { us_qm[(p >> 6) & 7] |= 1ull << (p & 63); }
static uint32_t us_blkgen;                         /* --usmark: blk_gen right after mem_written's any_blocks (0: not usable) */
#ifndef HLE_VITA
/* K0 (host debug FF12_K2DIAG=1): who wrote a block last (us_mark's transfer: frame, destination, size), so a refused big upload says
   which transfer wrote its blocks since its record */
static struct { uint64_t fr; uint32_t bp, bw; int psm, x, y, w, h; } k2_wr[1024];
static uint16_t k2_wi[16384];
static uint32_t k2_wn;
static int k2_diag = -1;
static void k2_mark(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (k2_diag < 0) { const char *e = getenv("FF12_K2DIAG"); k2_diag = e ? atoi(e) : 0; }
    if (!k2_diag || w <= 0 || h <= 0) return;
    int bxs, bys, wide, s16;
    uint32_t bpw;
    uint16_t id = (uint16_t)(1 + k2_wn++ % 1023);
    k2_wr[id].fr = hle_frame; k2_wr[id].bp = bp; k2_wr[id].bw = bw; k2_wr[id].psm = psm; k2_wr[id].x = x; k2_wr[id].y = y; k2_wr[id].w = w; k2_wr[id].h = h;
    if (!blk_geom(psm, bw, &bxs, &bys, &wide, &bpw, &s16)) return;
    for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
        for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) k2_wi[blk_at(bp, bx, by, wide, bpw, s16) & 16383] = id;
}
#endif
static void us_mark(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{ MK_SYNC();
    us_G = ++us_ctr;
#ifndef HLE_VITA
    k2_mark(bp, bw, psm, x, y, w, h);
#endif
    if (w <= 0 || h <= 0) return;
    int bxs, bys, wide, s16;
    uint32_t bpw;
    if (!blk_geom(psm, bw, &bxs, &bys, &wide, &bpw, &s16)) { for_pages(bp, bw, psm, x, y, w, h, us_page); return; }
    if (b3g_usmark > 0 && us_blkgen && us_blkgen == blk_gen) {   /* --usmark: the blocks any_blocks listed for this very transfer (the same
                                                                    rectangle and layout: the same blocks) */
        for (int k = 0; k < blk_n; k++)
            for (uint32_t m = blk_touch[blk_list[k]], b = 0; m; b++, m >>= 1)
                if (m & 1) us_bgen[(uint32_t)blk_list[k] * 32u + b] = us_G;
        cnt_b3g[2]++;
        if (b3g_usmark < 2) return;
        /* 2: the list's blocks all written above; the old walk follows and its blocks must each be in the list, and as many */
        uint32_t nl = 0;
        for (int k = 0; k < blk_n; k++) nl += (uint32_t)__builtin_popcount(blk_touch[blk_list[k]]);
        static uint8_t seen[16384 / 8];
        memset(seen, 0, sizeof seen);
        uint32_t nw = 0;
        for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
            for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) {
                uint32_t a = blk_at(bp, bx, by, wide, bpw, s16) & 16383;
                if (!(blk_touch[a >> 5] >> (a & 31) & 1)) { cnt_b3g[3]++; LOG("USMARK MISMATCH f%llu: block %x not listed\n", (unsigned long long)hle_frame, a); }
                if (!(seen[a >> 3] >> (a & 7) & 1)) { seen[a >> 3] |= (uint8_t)(1u << (a & 7)); nw++; }
            }
        if (nw != nl) { cnt_b3g[3]++; LOG("USMARK MISMATCH f%llu: %u blocks walked, %u listed\n", (unsigned long long)hle_frame, nw, nl); }
        return;
    }
    for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
        for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) us_bgen[blk_at(bp, bx, by, wide, bpw, s16) & 16383] = us_G;
}
uint32_t ff12_gpu_upskip_gen(void) { return us_G; }
static UsRec *us_slot(uint64_t bb, uint64_t pos, uint64_t rg)
{
    uint64_t k = tag_mix(tag_mix(bb >> 32, pos >> 32), rg);
    UsRec *r = &us_rec[(k ^ (k >> 29)) & (US_N - 1)];
    if (ff12_upskip < 2) return r;
    UsRec *s = us_rec + ((r - us_rec) & ~3), *old = s;   /* --upskip 2: the set's entry of this destination, else the
                                                            oldest (for a note; a check then finds another record) */
    for (int i = 0; i < 4; i++) {
        if (s[i].G && s[i].bb == bb >> 32 && s[i].pos == pos >> 32 && s[i].rg == rg) return &s[i];
        if (s[i].G < old->G) old = &s[i];
    }
    return old;
}
void ff12_gpu_upskip_note(uint64_t bb, uint64_t pos, uint64_t rg, uint64_t H, uint32_t G)
{
    if (!G) return;
    UsRec *r = us_slot(bb, pos, rg);
    r->bb = bb >> 32; r->pos = pos >> 32; r->rg = rg; r->H = H; r->G = G;
}
/* ---- --rbdefer (host FF12_RBDEFER; default 0): read-backs deferred until something reads what they would give.
   A transfer (an upload, a copy's destination) that writes a CT32 render target's page in part made the target's pages
   come back to memory first (rt_readback: the GPU waited, mid-frame) - FF12 uses VRAM as per-frame scratch: an effect
   drawn into a buffer, consumed, then the buffer's memory overwritten by an upload (the font atlas, 640 x 226 and
   640 x 262 T4 every second frame over a downsampled effect target). 1: instead
   - the target's pages it would read back are copied on the GPU into a snapshot target (a "debt": in order with the
     drawing, no wait) and leave the target exactly as a read-back leaves them (memory's, the same page bookkeeping);
   - what the read-back would have put into memory is owed, element by element (owe_pg: per page, per word, the bits
     still owed): the blocks a read-back would write, less what the transfer then writes (and every later write);
   - whatever reads GS memory (gs_mem_need: textures, CLUTs, render-target syncs, copies, store-image, display, the
     write-through) and would read an owed element first gets the debt into memory (debt_mat: the snapshot read - the
     GPU wait now, if the GPU has not passed the snapshot yet - converted as rt_readback converts, into the owed bits
     only); a debt whose bits all get written is dropped unread.
   Memory then always reads as it would have after the read-back: exact by construction. Not deferred (read back as
   before): a 16-bit target, a page holding memory's pixels in part (--uppart) or a pending GPU copy, no free debt.
   2 (host check; behaves as 0): the read-backs are made; the bytes a plain detach (no debt) would leave different are
   kept (rbd_diff) and the reads of them counted - the map of where 1's debts get read. */
int ff12_gpu_rbdefer = -1;
int ff12_rbd_live;                                 /* (gs_mem_need: 1 = its hook has work: owed words, or 2's diffs) */
int gs_need_dst;                                   /* (ff12_gs.c: a gs_mem_need for a destination about to be written) */
static int rbd_mode(void)
{
    if (ff12_gpu_rbdefer < 0) {
        const char *e = getenv("FF12_RBDEFER");
        ff12_gpu_rbdefer = e ? atoi(e) : FF12_DEF_RBDEFER;
    }
    return ff12_gpu_rbdefer;
}
int ff12_gpu_rbdefer_on(void) { return rbd_mode(); }
/* the word and the bits of it the element (x, y) of a psm buffer is */
extern uint32_t gs_addr16s(uint32_t bp, uint32_t bw, int x, int y);
static uint32_t rbd_elem(int psm, uint32_t bp, uint32_t bw, int x, int y, uint32_t *m)
{
    uint32_t a;
    switch (psm) {
    case T4: a = gs_addr4(bp, bw, x, y); *m = 0xFu << ((a & 7) * 4); return (a >> 3) & 0xFFFFFu;
    case T8: a = gs_addr8(bp, bw, x, y); *m = 0xFFu << ((a & 3) * 8); return (a >> 2) & 0xFFFFFu;
    case CT16: case Z16: a = gs_addr16(bp, bw, x, y); *m = 0xFFFFu << ((a & 1) * 16); return (a >> 1) & 0xFFFFFu;
    case CT16S: case Z16S: a = gs_addr16s(bp, bw, x, y); *m = 0xFFFFu << ((a & 1) * 16); return (a >> 1) & 0xFFFFFu;
    case CT24: case Z24: *m = 0xFFFFFFu; break;
    case T8H: *m = 0xFF000000u; break;
    case T4HL: *m = 0x0F000000u; break;
    case T4HH: *m = 0xF0000000u; break;
    default: *m = ~0u; break;
    }
    return gs_addr32(bp, bw, x, y) & 0xFFFFFu;
}

/* -- 1: the debts */
#define MAX_DEBT 8
typedef struct {
    int live;
    BeRt *snap;                                    /* the target's rectangle (x0, y0) + sw x sh at the debt's time */
    int sw, sh, x0, y0;
    uint32_t fbp, fbw;                             /* the target (its CT32 layout: where each page's words are) */
    uint32_t owed;                                 /* words with bits still owed */
    int blk0;                                      /* blocks owed when made (stats) */
    uint32_t made_ev;                              /* (stats: ff12_gs_ev when made, hle_frame) */
    BeRt *be;                                      /* the target's (--rbdefer 3: its own syncs keep its pixels) */
    uint64_t made_f;
} Debt;
static Debt debts[MAX_DEBT];
static int ndebt;
static uint32_t *owe_pg[512];                      /* per page with a debt: per word, the bits owed */
static int8_t owe_debt[512] = { [0 ... 511] = -1 };   /* its debt (index), -1 none */
static uint8_t owe_bc[16384];                      /* per block: words with bits owed */
/* counters: deferrals (debts made), pages, blocks owed when made; debts read (materialised) and their blocks then
   owed, of those the snapshot still busy (a GPU wait); debts dropped unread (all written) and their blocks; deferrals
   refused (by reason: 16-bit target, memory's pixels in part, pending copy, no free debt, no snapshot) */
static uint64_t cnt_dfr, cnt_dfr_pg, cnt_dfr_blk, cnt_dmat, cnt_dmat_blk, cnt_dmat_busy, cnt_ddrop, cnt_ddrop_blk,
    cnt_dref[5], cnt_dmat_why[10], cnt_dmat_samef, cnt_dmat_safety;
/* 3: the target's own syncs of a page it owes (pages, pixels kept), refused (owed in part, not 8-pixel aligned); pages
   given back to a target by a draw (their owed bits no longer owed); host: kept pixels not as the snapshot (must be 0) */
static uint64_t cnt_keep_pg, cnt_keep_px, cnt_keep_ref, cnt_unpage, cnt_keep_bad;
static int rbd_skip_pg = -1;                       /* (a read of this page is the sync's own: no debt into memory) */
/* the map, by target (fbp | fbw << 16): deferrals, blocks owed, debts read, blocks read, debts dropped */
#define DMAP_N 16
static struct { uint32_t key; uint64_t n, blk, mat, mat_blk, drop; } dmap[DMAP_N];
static int dmap_at(uint32_t key)
{
    for (int k = 0; k < DMAP_N; k++) if (dmap[k].key == key && dmap[k].n) return k;
    for (int k = 0; k < DMAP_N; k++) if (!dmap[k].n) { dmap[k].key = key; return k; }
    return DMAP_N - 1;
}
static int debt_blocks(int d)                      /* blocks with bits owed */
{
    int n = 0;
    for (int p = 0; p < 512; p++)
        if (owe_debt[p] == d) for (int b = 0; b < 32; b++) n += owe_bc[p * 32 + b] != 0;
    return n;
}
static void debt_free(int d)
{
    Debt *t = &debts[d];
    for (int p = 0; p < 512; p++)
        if (owe_debt[p] == d) {
            for (int b = 0; b < 32; b++) owe_bc[p * 32 + b] = 0;
            free(owe_pg[p]);
            owe_pg[p] = NULL;
            owe_debt[p] = -1;
        }
    if (t->snap) be_rt_free(t->snap);
    t->snap = NULL;
    t->live = 0;
    ndebt--;
}
static void rbd_live_set(void);
static uint32_t dl_bp, dl_bw;
static int dl_psm, dl_x, dl_y, dl_w, dl_h;             /* (the reader last asked: debug log) */
static int dlog = -1;                              /* debug FF12_RBDEFER_LOG=<n>: the first n debts made, read, dropped */
static int dlog_on(void) { if (dlog < 0) { const char *e = getenv("FF12_RBDEFER_LOG"); dlog = e ? atoi(e) : 0; } return dlog > 0; }
/* the debt into memory: the snapshot's pixels, converted as rt_readback converts them, into the bits still owed */
static void debt_mat(int d, int why)
{
    Debt *t = &debts[d];
    if (!t->live) return;
    PZ_SCOPE(gpurb);
    int blk = debt_blocks(d);
    if (dlog_on()) {
        dlog--;
        LOG("RBDEFER f%llu: debt %d (rt %03x, made f%llu) read by why %d rtup_by %d, %d blocks owed; reader %04x bw %u psm %d %d,%d %dx%d (%s)\n",
            (unsigned long long)hle_frame, d, t->fbp, (unsigned long long)t->made_f, why, rtup_by, blk, dl_bp, dl_bw, dl_psm,
            dl_x, dl_y, dl_w, dl_h, rb_why);
    }
    cnt_dmat++; cnt_dmat_blk += (uint64_t)blk;
    cnt_dmat_why[why % 10]++;
    cnt_dmat_samef += t->made_f == hle_frame;
    cnt_dmat_busy += be_rt_busy(t->snap) != 0;
    int m = dmap_at(t->fbp | t->fbw << 16);
    dmap[m].mat++; dmap[m].mat_blk += (uint64_t)blk;
    {   /* the snapshot's rows of the owed blocks only (per block row of a page: its owed block columns' span) */
        static uint8_t a80[256];
        static uint32_t px[64 * 8];
        if (!a80[255]) for (int a = 0; a < 256; a++) a80[a] = (uint8_t)((a * 128 + 127) / 255);
        uint32_t bw1 = t->fbw ? t->fbw : 1;
        uint64_t npx = 0;
        for (int p = 0; p < 512; p++) {
            if (owe_debt[p] != d) continue;
            uint32_t rel = ((uint32_t)p - t->fbp) & 511;
            int qx = (int)(rel % bw1) * 64 - t->x0, qy = (int)(rel / bw1) * 32 - t->y0;
            const uint32_t *ow = owe_pg[p];
            for (int br = 0; br < 4; br++) {
                int c0 = 8, c1 = -1;
                for (int c = 0; c < 8; c++)
                    if (owe_bc[p * 32 + blk32[br][c]]) { if (c < c0) c0 = c; c1 = c; }
                if (c1 < 0) continue;
                int w = (c1 - c0 + 1) * 8;
                be_rt_read(t->snap, qx + c0 * 8, qy + br * 8, w, 8, px);
                npx += (uint64_t)w * 8;
                for (int ly = 0; ly < 8; ly++)
                    for (int lx = 0; lx < w; lx++) {
                        uint32_t wd = gs_addr32(t->fbp * 32, t->fbw, t->x0 + qx + c0 * 8 + lx, t->y0 + qy + br * 8 + ly);
                        uint32_t o = ow[wd & 2047];
                        if (!o) continue;
                        uint32_t v = px[ly * w + lx];
                        v = (v & 0xFFFFFFu) | (uint32_t)a80[v >> 24] << 24;
                        gs_mem[wd] = (gs_mem[wd] & ~o) | (v & o);
                    }
            }
        }
        cnt_readback++; px_readback += npx;
        GSP_ADD(rb, 1); GSP_ADD(rb_px, npx);
    }
    debt_free(d);
    rbd_live_set();
}
/* page p is a target's again (a draw there): memory lacks all of it now, its owed bits are owed no more (whatever
   gives the page back to memory - a read-back, a debt, a transfer over it - writes them) */
static void debt_unpage(int p)
{
    int d = owe_debt[p];
    if (d < 0) return;
    Debt *t = &debts[d];
    const uint32_t *ow = owe_pg[p];
    uint32_t n = 0;
    for (int i = 0; i < 2048; i++) n += ow[i] != 0;
    for (int b = 0; b < 32; b++) owe_bc[p * 32 + b] = 0;
    free(owe_pg[p]);
    owe_pg[p] = NULL;
    owe_debt[p] = -1;
    cnt_unpage++;
    t->owed -= n;
    if (!t->owed) {
        int k = dmap_at(t->fbp | t->fbw << 16);
        dmap[k].drop++;
        cnt_ddrop++;
        cnt_ddrop_blk += (uint64_t)t->blk0;
        debt_free(d);
        rbd_live_set();
    }
}
/* --rbdefer 3: target r takes page p from memory (rt_up_page) and owes pixels there - its own, from its snapshot: the
   pixels memory has are written into r, the owed ones kept as r holds them. Exact where the sync would write back what
   the target holds: memory's value there would be the read-back's (rb: alpha a -> (a * 128 + 127) / 255) and the sync
   writes it through the shader (sceGxm: alpha k / 128 to unorm8); every alpha the GPU writes is such a k / 128, and
   for those the round trip is the identity (checked for k = 0..128), RGB is copied. The host's sync writes memory's
   value directly instead (glTexSubImage, alpha k * 255 / 128 rounded down): the host writes the snapshot's pixels
   converted as the sync would (exact for the host) and checks that the target still holds the snapshot's pixels there
   (cnt_keep_bad). Only pixels owed whole (a word owed in part: memory's bits needed) and in 8-pixel groups all kept or
   all written; else 0 (the sync as before: the debt into memory). 1: done. */
static int debt_sync(Rt *r, int p, int x0, int y0, uint32_t *px)
{
    if (rbd_mode() != 3) return 0;
    int d = owe_debt[p];
    if (d < 0) return 0;
    Debt *t = &debts[d];
    if (t->be != r->be || t->fbp != r->fbp || t->fbw != r->fbw) return 0;
    const uint32_t *ow = owe_pg[p];
    static uint8_t keep[32][8];                    /* per row, per 8-pixel group: 1 kept, 0 written */
    int nk = 0;
    for (int ly = 0; ly < 32; ly++)
        for (int g = 0; g < 8; g++) {
            int k = 0, n = 0;
            for (int i = 0; i < 8; i++) {
                uint32_t o = ow[gs_addr32(r->fbp * 32, r->fbw, x0 + g * 8 + i, y0 + ly) & 2047];
                if (o && o != ~0u) { cnt_keep_ref++; return 0; }
                k += o != 0; n++;
            }
            if (k && k != n) { cnt_keep_ref++; return 0; }
            keep[ly][g] = k != 0;
            nk += k;
        }
    rbd_skip_pg = p;                               /* (memory's pixels: the owed ones are not read) */
    gs_need_why = 2;
    gs_mem_need(r->fbp * 32, r->fbw, CT32, x0, y0, 64, 32);
    gs_need_why = 0;
    rbd_skip_pg = -1;
    gs_decode_rgba(CT32, r->fbp * 32, r->fbw, x0, y0, 64, 32, 0x8000000000ull, px, 64);
    for (int i = 0; i < 64 * 32; i++) px[i] = (px[i] & 0xFFFFFFu) | (uint32_t)rtup_a128[px[i] >> 24] << 24;
    uint32_t bw1 = t->fbw ? t->fbw : 1;
    uint32_t rel = ((uint32_t)p - t->fbp) & 511;
    int sx = (int)(rel % bw1) * 64 - t->x0, sy = (int)(rel / bw1) * 32 - t->y0;   /* the page in the snapshot */
    (void)sx; (void)sy;
#ifndef HLE_VITA
    {   /* host: the kept pixels as the sync would write them (memory's value: the read-back's), and the check */
        static uint32_t sp[64 * 32], tp[64 * 32];
        static uint8_t a80[256];
        if (!a80[255]) for (int a = 0; a < 256; a++) a80[a] = (uint8_t)((a * 128 + 127) / 255);
        be_rt_read(t->snap, sx, sy, 64, 32, sp);
        be_rt_read(r->be, x0, y0, 64, 32, tp);
        for (int ly = 0; ly < 32; ly++)
            for (int lx = 0; lx < 64; lx++) {
                if (!keep[ly][lx >> 3]) continue;
                uint32_t v = sp[ly * 64 + lx];
                cnt_keep_bad += tp[ly * 64 + lx] != v;
                px[ly * 64 + lx] = (v & 0xFFFFFFu) | (uint32_t)rtup_a128[a80[v >> 24]] << 24;
            }
        lz_rt_write(r->be, x0, y0, 64, 32, px);
    }
#else
    if (!nk) lz_rt_write(r->be, x0, y0, 64, 32, px);
    else {                                         /* the written groups: per group column, runs of rows */
        static uint32_t run[8 * 32];
        for (int g = 0; g < 8; g++)
            for (int ly = 0; ly < 32;) {
                if (keep[ly][g]) { ly++; continue; }
                int l1 = ly;
                while (l1 < 32 && !keep[l1][g]) l1++;
                for (int yy = ly; yy < l1; yy++) memcpy(run + (yy - ly) * 8, px + yy * 64 + g * 8, 32);
                lz_rt_write(r->be, x0 + g * 8, y0 + ly, 8, l1 - ly, run);
                ly = l1;
            }
    }
#endif
    cnt_keep_pg++;
    cnt_keep_px += (uint64_t)nk * 8;
    return 1;
}
/* a write of these elements (op 0: their owed bits cleared) or a read of them (op 1: a debt owed there into memory) */
static void debt_rect(int op, int psm, uint32_t bp, uint32_t bw, int x, int y, int w, int h, int why)
{
    int bxs, bys, wide, s16;
    uint32_t pw;
    if (w <= 0 || h <= 0) return;
    if (!blk_geom(psm, bw, &bxs, &bys, &wide, &pw, &s16)) {   /* no block table: by pages */
        int ppw, pph;
        psm_page(psm, &ppw, &pph);
        uint32_t bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
        for (int py = y / pph; py <= (y + h - 1) / pph; py++)
            for (int qx = x / ppw; qx <= (x + w - 1) / ppw + ((bp & 31) != 0); qx++) {
                int p = (int)(((bp >> 5) + (uint32_t)py * bwp + (uint32_t)qx) & 511);
                if (owe_debt[p] >= 0) debt_mat(owe_debt[p], why);
            }
        return;
    }
    for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
        for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) {
            uint32_t b = blk_at(bp, bx, by, wide, pw, s16) & 16383;
            if (!owe_bc[b]) continue;
            int p = (int)(b >> 5), d = owe_debt[p];
            if (op && p == rbd_skip_pg) continue;
            if (d < 0 || !owe_pg[p]) continue;
            int x0 = bx << bxs, x1 = (bx + 1) << bxs, y0 = by << bys, y1 = (by + 1) << bys;
            if (x0 < x) x0 = x;
            if (y0 < y) y0 = y;
            if (x1 > x + w) x1 = x + w;
            if (y1 > y + h) y1 = y + h;
            for (int yy = y0; yy < y1 && owe_bc[b]; yy++)
                for (int xx = x0; xx < x1; xx++) {
                    uint32_t m, wd = rbd_elem(psm, bp, bw, xx, yy, &m);
                    uint32_t *o = &owe_pg[p][wd & 2047];
                    if (!(*o & m)) continue;
                    if (op) { debt_mat(d, why); goto next_block; }
                    *o &= ~m;
                    if (!*o) {
                        owe_bc[b]--;
                        if (!--debts[d].owed) {    /* all of it written: dropped unread */
                            int k = dmap_at(debts[d].fbp | debts[d].fbw << 16);
                            dmap[k].drop++;
                            cnt_ddrop++;
                            cnt_ddrop_blk += (uint64_t)debts[d].blk0;
                            debt_free(d);
                            rbd_live_set();
                            goto next_block;
                        }
                        if (!owe_bc[b]) break;
                    }
                }
        next_block:;
        }
}
/* all debts that owe anything on page p into memory (a writer that is not a transfer is about to write it) */
static void debt_page(int p, int why) { if (owe_debt[p & 511] >= 0) { cnt_dmat_safety++; debt_mat(owe_debt[p & 511], why); } }
void ff12_gpu_debt_all(void) { for (int d = 0; d < MAX_DEBT; d++) if (debts[d].live) debt_mat(d, 9); }
/* the read-backs of the wanted pages of target r as a debt instead (1 if made: those pages no longer wanted) */
static int debt_make(Rt *r)
{ MK_SYNC();
    int me = (int)(r - rts) + 1;
    if (r->psm != CT32) { cnt_dref[0]++; return 0; }
    int bx0 = 1 << 30, by0 = 1 << 30, bx1 = -1, by1 = -1;
    RT_FOR_PAGES(r, p, x0, y0, 64, 32) {
        if (page_rt[p] != me || !want[p]) continue;
        if (page_pblk[p] && page_pxm[p]) { cnt_dref[1]++; return 0; }
        if (page_cpy[p]) { cnt_dref[2]++; return 0; }
        if (x0 < bx0) bx0 = x0;
        if (y0 < by0) by0 = y0;
        if (x0 + 64 > bx1) bx1 = x0 + 64;
        if (y0 + 32 > by1) by1 = y0 + 32;
    }
    if (bx1 < 0) return 0;
    int d = -1;
    for (int k = 0; k < MAX_DEBT && d < 0; k++) if (!debts[k].live) d = k;
    if (d < 0) { cnt_dref[3]++; return 0; }
    Debt *t = &debts[d];
    static uint32_t *ows[512];                     /* (the pages' masks, made first: all or none) */
    int no = 0, ok = 1;
    RT_FOR_PAGES(r, p, x0, y0, 64, 32)
        if (page_rt[p] == me && want[p] && ok) ok = (ows[no++] = calloc(2048, 4)) != NULL;
    t->sw = bx1 - bx0; t->sh = by1 - by0;
    t->snap = ok ? be_rt_new(t->sw, t->sh) : NULL;
    if (!t->snap) {
        for (int i = 0; i < no; i++) free(ows[i]);
        cnt_dref[4]++;
        return 0;
    }
    RT_FOR_PAGES(r, p, x0, y0, 64, 32)             /* (older debts on these pages: none should be - into memory) */
        if (page_rt[p] == me && want[p]) debt_page(p, 8);
    t->live = 1; ndebt++;
    t->x0 = bx0; t->y0 = by0; t->fbp = r->fbp; t->fbw = r->fbw; t->owed = 0;
    t->made_ev = ff12_gs_ev; t->made_f = hle_frame; t->be = r->be;
    lz_flush(r->be);                               /* (the target's pending writes in first) */
    quad_copy(t->snap, t->sw, t->sh, 0, 0, r->be, r->w, r->h, bx0, by0, t->sw, t->sh, 15, -0.5f);   /* (-0.5: exact, see the shader) */
#ifndef HLE_VITA
    {   /* host debug FF12_RBDEFER_SNAPCHK=1: the snapshot against the target read directly (GPU waits) */
        static int chk = -1;
        static uint64_t nchk, nbad;
        if (chk < 0) chk = getenv("FF12_RBDEFER_SNAPCHK") != NULL;
        if (chk) {
            uint32_t *a = malloc((size_t)t->sw * t->sh * 4), *b = malloc((size_t)t->sw * t->sh * 4);
            if (a && b) {
                be_rt_read(r->be, bx0, by0, t->sw, t->sh, a);
                be_rt_read(t->snap, 0, 0, t->sw, t->sh, b);
                for (int i = 0; i < t->sw * t->sh; i++) {
                    nchk++;
                    if (a[i] == b[i]) continue;
                    if (nbad++ < 10)
                        LOG("RBDEFER snapchk f%llu: rt %03x (%d,%d): target %08x snapshot %08x\n",
                            (unsigned long long)hle_frame, r->fbp, bx0 + i % t->sw, by0 + i / t->sw, a[i], b[i]);
                }
                if (cnt_dfr % 500 == 0)
                    LOG("RBDEFER snapchk: pixels %llu, differing %llu\n", (unsigned long long)nchk, (unsigned long long)nbad);
            }
            free(a); free(b);
        }
    }
#endif
    const int skipm = lz_on();                     /* (rt_readback leaves memory's current blocks as they are) */
    int n = 0, blk = 0;
    RT_FOR_PAGES(r, p, x0, y0, 64, 32) {
        if (page_rt[p] != me || !want[p]) continue;
        uint32_t skip = skipm ? page_mblk[p] : 0u;
        uint32_t *ow = ows[n];
        for (int b = 0; b < 32; b++) {
            if (skip >> b & 1) continue;
            for (int i = 0; i < 64; i++) ow[b * 64 + i] = ~0u;
            owe_bc[p * 32 + b] = 64;
            t->owed += 64;
            blk++;
        }
        owe_pg[p] = ow;
        owe_debt[p] = (int8_t)d;
        /* as rt_readback leaves the page */
        page_pblk[p] = 0;
        TGM_TOUCH(p);
        page_rt[p] = 0;
        page_ver[p] = stamp + 1;
        pv_note(p, stamp + 1);
        pv_gen++;
        us_pgen[p] = ++us_ctr;
        mw_pgen[p] = us_ctr;
        page_tag[p] = ++tag_fresh;
        page_fresh(p);
        want[p] = 0;
        n++;
    }
    stamp++;
    t->blk0 = blk;
    cnt_dfr++; cnt_dfr_pg += (uint64_t)n; cnt_dfr_blk += (uint64_t)blk;
    if (dlog_on()) {
        dlog--;
        LOG("RBDEFER f%llu: debt %d made: rt %03x, (%d,%d) %dx%d, %d pages, %d blocks owed\n", (unsigned long long)hle_frame,
            d, r->fbp, bx0, by0, t->sw, t->sh, n, blk);
    }
    int k = dmap_at(t->fbp | t->fbw << 16);
    dmap[k].n++; dmap[k].blk += (uint64_t)blk;
    if (!t->owed) debt_free(d);
    rbd_live_set();
    return 1;
}

/* -- 2: the host check (the read-backs made; what a plain detach would leave different, and its readers) */
#ifndef HLE_VITA
static uint32_t *rbd_diff;                         /* exact memory XOR what a detach would hold, by word */
static uint8_t rbd_bcnt[16384];                    /* ... its differing words, by block */
static int rbd_ndiff;
static uint64_t rbd_det_ev, rbd_det_w, rbd_rd[10], rbd_rdel[10], rbd_sync_same, rbd_nofmt;
static void rbd_set(uint32_t wd, uint32_t v)
{
    uint32_t o = rbd_diff[wd];
    rbd_diff[wd] = v;
    if (!o == !v) return;
    if (v) { rbd_bcnt[wd >> 6]++; rbd_ndiff++; } else { rbd_bcnt[wd >> 6]--; rbd_ndiff--; }
}
/* the elements of a rectangle in the blocks that hold differing words: op 0 written (cleared), 1 read (differing
   elements counted), 2 read by a CT32 target's sync (counted if they differ after its conversion) */
static uint64_t rbd_rect(int op, int psm, uint32_t bp, uint32_t bw, int x, int y, int w, int h)
{
    int bxs, bys, wide, s16;
    uint32_t pw;
    if (w <= 0 || h <= 0) return 0;
    if (!blk_geom(psm, bw, &bxs, &bys, &wide, &pw, &s16)) { if (op) rbd_nofmt++; return 0; }
    uint64_t n = 0;
    for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
        for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) {
            if (!rbd_bcnt[blk_at(bp, bx, by, wide, pw, s16) & 16383]) continue;
            int x0 = bx << bxs, x1 = (bx + 1) << bxs, y0 = by << bys, y1 = (by + 1) << bys;
            if (x0 < x) x0 = x;
            if (y0 < y) y0 = y;
            if (x1 > x + w) x1 = x + w;
            if (y1 > y + h) y1 = y + h;
            for (int yy = y0; yy < y1; yy++)
                for (int xx = x0; xx < x1; xx++) {
                    uint32_t m, wd = rbd_elem(psm, bp, bw, xx, yy, &m), d = rbd_diff[wd] & m;
                    if (!d) continue;
                    if (op == 0) { rbd_set(wd, rbd_diff[wd] & ~m); continue; }
                    if (op == 2) {
                        uint32_t e = gs_mem[wd], a = e ^ rbd_diff[wd];
                        if ((e & 0xFFFFFFu) == (a & 0xFFFFFFu) && rtup_a128[e >> 24] == rtup_a128[a >> 24]) {
                            rbd_sync_same++;
                            continue;
                        }
                    }
                    n++;
                }
        }
    return n;
}
static void rbd_page_written(int p, uint32_t skip)   /* rt_readback put page p into memory (not the blocks in skip) */
{
    if (!rbd_diff) return;
    for (int b = 0; b < 32; b++) {
        if (skip >> b & 1) continue;
        uint32_t w0 = ((uint32_t)p * 32 + (uint32_t)b) * 64;
        if (rbd_bcnt[w0 >> 6]) for (int i = 0; i < 64; i++) rbd_set(w0 + (uint32_t)i, 0);
    }
    rbd_live_set();
}
static uint32_t *rbd_pre;
static void rbd_snap(void)
{ MK_SYNC();
    if (!rbd_diff) { rbd_diff = calloc(1u << 20, 4); if (!rbd_diff) return; }
    if (!rbd_pre) rbd_pre = malloc(512u * 2048u * 4u);
    if (!rbd_pre) return;
    int n = 0;
    for (int p = 0; p < 512; p++)
        if (want[p] && page_rt[p]) memcpy(rbd_pre + (size_t)n++ * 2048, gs_mem + (size_t)p * 2048, 2048 * 4);
}
static void rbd_after(const uint8_t *was, uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (!rbd_diff || !rbd_pre) return;
    int k = 0;
    for (int p = 0; p < 512; p++) {
        if (!was[p]) continue;
        const uint32_t *pre = rbd_pre + (size_t)k++ * 2048, *now = gs_mem + (size_t)p * 2048;
        for (int i = 0; i < 2048; i++)
            if (pre[i] != now[i]) rbd_set((uint32_t)p * 2048 + (uint32_t)i, rbd_diff[p * 2048 + i] ^ pre[i] ^ now[i]);
    }
    rbd_rect(0, psm, bp, bw, x, y, w, h);          /* (the upload writes these) */
    uint64_t left = 0;
    for (int p = 0; p < 512; p++)
        if (was[p]) for (int b = 0; b < 32; b++) left += rbd_bcnt[p * 32 + b];
    rbd_det_ev++;
    rbd_det_w += left;
    rbd_live_set();
}
#else
static void rbd_page_written(int p, uint32_t skip) { (void)p; (void)skip; }
#endif
static void rbd_live_set(void)
{
    MK_SYNC();                                     /* (--mkdefer: the pending marks as rbd_live was when made) */
    ff12_rbd_live = ndebt > 0;
#ifndef HLE_VITA
    if (rbd_ndiff > 0) ff12_rbd_live = 1;
#endif
}
/* gs_mem_need's hook: a reader of GS memory (destinations about to be written are not reads) */
void ff12_gpu_rbd_need(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, int why)
{
    if (gs_need_dst || why == 6) return;
    if (ndebt) { dl_bp = bp; dl_bw = bw; dl_psm = psm; dl_x = x; dl_y = y; dl_w = w; dl_h = h; debt_rect(1, psm, bp, bw, x, y, w, h, why); }
#ifndef HLE_VITA
    if (!rbd_ndiff) return;
    uint64_t n = rbd_rect(why == 2 && psm == CT32 ? 2 : 1, psm, bp, bw, x, y, w, h);
    if (!n) return;
    rbd_rd[why % 10]++;
    rbd_rdel[why % 10] += n;
    static int lim = 40;
    if (lim > 0) {
        lim--;
        LOG("RBDEFER check f%llu: a read (why %d, rtup_by %d) of %llu elements a detach would leave different: bp "
            "%04x bw %u psm %d %d,%d %dx%d\n", (unsigned long long)hle_frame, why, rtup_by, (unsigned long long)n, bp,
            bw, psm, x, y, w, h);
    }
#endif
}
/* a transfer writes these elements (after its read-backs / debts) */
static void rbd_written(int psm, uint32_t bp, uint32_t bw, int x, int y, int w, int h)
{
    if (ndebt && dlog_on()) {
        int was = ndebt;
        debt_rect(0, psm, bp, bw, x, y, w, h, 0);
        if (ndebt < was && dlog > 0) {
            dlog--;
            LOG("RBDEFER f%llu: debt dropped by a write (%s) bp %04x bw %u psm %d %d,%d %dx%d\n", (unsigned long long)hle_frame, rbd_wsrc,
                bp, bw, psm, x, y, w, h);
        }
    } else if (ndebt) debt_rect(0, psm, bp, bw, x, y, w, h, 0);
#ifndef HLE_VITA
    if (rbd_ndiff) rbd_rect(0, psm, bp, bw, x, y, w, h);
    rbd_live_set();
#endif
}

static void lzd_pre(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h);
static void lzd_post(void);
static int lzu_keep(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h);
static int crun_n;                                 /* (--uinat2 bit 6: the composite batch's runs kept, below) */
/* --bigcen (B0): the census of big direct updates (see b5b_bigcen) */
#define BC_MINPX 65536
#define BC_DST 16
static int bc_on(void)
{
    if (b5b_bigcen < 0) b5b_bigcen = b1a_env("FF12_BIGCEN", 0);
    return b5b_bigcen > 0;
}
static struct {
    int pend;                                      /* 1: a big transfer begun (ff12_gpu_mem_written), 2: in its ff12_gpu_image */
    uint32_t bp, bw;
    int psm, x, y, w, h, why0, rtpg, out[8], unn, nd, cls;   /* (K0: cls - the queued batch at the transfer: 0 none, 1 no page of it, 2 its frame / depth, 3 its texture's pages; FF12_LZDIAG=1) */
    uint32_t wG0;
    uint64_t rb0, fl0, t0, t1, t2, bew, hsh, H;
    int hk;
} bc;
static struct { uint64_t key, H[4], f; uint32_t n; } bc_dst[BC_DST];
static uint64_t bc_st[24], bc_why[10];
static int bc_rtn;
static void bc_rtp(int p) { bc_rtn += page_rt[p] != 0; }
static uint64_t bc_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}
static void bc_begin(uint64_t t0, uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    memset(&bc, 0, sizeof bc);
    bc.pend = 1; bc.t0 = t0;
    bc.bp = bp; bc.bw = bw; bc.psm = psm; bc.x = x; bc.y = y; bc.w = w; bc.h = h;
    extern int ff12_usk_why;
    extern uint32_t ff12_usk_wG;
    bc.why0 = ff12_usk_why; bc.wG0 = ff12_usk_wG;
    bc_rtn = 0;
    for_pages(bp, bw, psm, x, y, w, h, bc_rtp);
    bc.rtpg = bc_rtn;
    bc.rb0 = cnt_readback; bc.fl0 = cnt_flush;
}
static void bc_report(void);
/* the transfer's data has been seen (ff12_gpu_image done): its record */
static void bc_end(const uint8_t *data, size_t len)
{
    uint64_t t3 = bc_now();
    if (b5b_bigcen > 1 && hle_frame < (uint64_t)b5b_bigcen) { bc.pend = 0; return; }   /* (--bigcen F, F > 1: from frame F) */
    if (!bc.hk) { uint64_t a = bc_now(); bc.H = ff12_img_hash(data, len); bc.hsh += bc_now() - a; }
    uint64_t key = tag_mix((uint64_t)bc.bp | (uint64_t)bc.bw << 14 | (uint64_t)bc.psm << 20,
                           (uint64_t)bc.x | (uint64_t)bc.y << 16 | (uint64_t)bc.w << 32 | (uint64_t)bc.h << 48);
    int i = 0, rep = -1;
    while (i < BC_DST && bc_dst[i].n && bc_dst[i].key != key) i++;
    if (i == BC_DST) { i = BC_DST - 1; memset(&bc_dst[i], 0, sizeof bc_dst[i]); }
    if (!bc_dst[i].n) { bc_dst[i].key = key; bc_st[4]++; }
    else for (int j = 0; j < 4 && rep < 0; j++) if (j < (int)bc_dst[i].n && bc_dst[i].H[j] == bc.H) rep = j;
    uint64_t age = bc_dst[i].n ? hle_frame - bc_dst[i].f : 0;
    bc_st[0]++;
    if (bc_dst[i].n) bc_st[rep == 0 ? 1 : rep > 0 ? 2 : 3]++;
    memmove(&bc_dst[i].H[1], &bc_dst[i].H[0], 3 * sizeof bc_dst[i].H[0]);
    bc_dst[i].H[0] = bc.H; bc_dst[i].f = hle_frame; bc_dst[i].n++;
    for (int k = 0; k < 8; k++) bc_st[5 + k] += (uint64_t)bc.out[k];
    bc_st[13] += bc.t1 - bc.t0; bc_st[14] += bc.t2 - bc.t1; bc_st[15] += t3 - bc.t2; bc_st[16] += bc.bew; bc_st[17] += bc.hsh;
    bc_st[18] += (uint64_t)bc.rtpg; bc_st[19] += cnt_readback - bc.rb0; bc_st[20] += cnt_flush - bc.fl0; bc_st[21] += (uint64_t)bc.unn;
    bc_why[bc.why0 >= 0 && bc.why0 < 10 ? bc.why0 : 9]++;
    static int lim = 2000;
    if (b5b_bigcen > 1 && bc_st[0] % 50 == 0) bc_report();
    if (lim > 0) {
        lim--;
        LOG("BIGCEN f%llu: bp %04x bw %u psm %d %d,%d %dx%d hash %016llx %s (dest #%u, last %llu frames ago); upskip why %d "
            "(%08x), target pages %d, read-backs %llu, flushes %llu; textures %d: same %d pooled %d shared %d none %d new %d "
            "written %d other %d, unnamed blocks %d, queued batch class %d; us: mem_written %llu, between %llu, image %llu (be_tex_write %llu, hash %llu)\n",
            (unsigned long long)hle_frame, bc.bp, bc.bw, bc.psm, bc.x, bc.y, bc.w, bc.h, (unsigned long long)bc.H,
            bc_dst[i].n == 1 ? "first" : rep == 0 ? "SAME as last" : rep > 0 ? "same as an older one" : "new",
            bc_dst[i].n, (unsigned long long)age, bc.why0, bc.wG0, bc.rtpg, (unsigned long long)(cnt_readback - bc.rb0),
            (unsigned long long)(cnt_flush - bc.fl0), bc.nd, bc.out[0], bc.out[1], bc.out[2], bc.out[3], bc.out[4], bc.out[5],
            bc.out[6], bc.unn, bc.cls, (unsigned long long)(bc.t1 - bc.t0), (unsigned long long)(bc.t2 - bc.t1),
            (unsigned long long)(t3 - bc.t2), (unsigned long long)bc.bew, (unsigned long long)bc.hsh);
    }
    bc.pend = 0;
}
static void bc_report(void)
{
    if (!bc_on()) return;
    LOG("GPU --bigcen @frame %llu: big transfers %llu (skipped by upskip %llu), first at their destination %llu, same data as "
        "the last there %llu, as an older one %llu, new %llu; textures: same %llu pooled %llu shared %llu none %llu new %llu "
        "written %llu other %llu; target pages %llu, read-backs %llu, flushes %llu, unnamed blocks %llu; ms: mem_written %.2f, "
        "between %.2f, image %.2f (be_tex_write %.2f, hash %.2f); upskip verdicts 0-9:",
        (unsigned long long)hle_frame, (unsigned long long)bc_st[0], (unsigned long long)bc_st[22],
        (unsigned long long)bc_st[4], (unsigned long long)bc_st[1], (unsigned long long)bc_st[2], (unsigned long long)bc_st[3],
        (unsigned long long)bc_st[5], (unsigned long long)bc_st[6], (unsigned long long)bc_st[7], (unsigned long long)bc_st[8],
        (unsigned long long)bc_st[9], (unsigned long long)bc_st[10], (unsigned long long)bc_st[11],
        (unsigned long long)bc_st[18], (unsigned long long)bc_st[19], (unsigned long long)bc_st[20], (unsigned long long)bc_st[21],
        bc_st[13] / 1000.0, bc_st[14] / 1000.0, bc_st[15] / 1000.0, bc_st[16] / 1000.0, bc_st[17] / 1000.0);
    for (int k = 0; k < 10; k++) LOG(" %llu", (unsigned long long)bc_why[k]);
    LOG("\n");
    if (b5b_bigsame > 0) LOG("BIGCEN --bigsame: named by data %llu, held already %llu, found pooled %llu\n",
                             (unsigned long long)cnt_bigsame[0], (unsigned long long)cnt_bigsame[1], (unsigned long long)cnt_bigsame[2]);
}
void ff12_gpu_mem_written(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{ MK_SYNC();
    const uint64_t bc_t0 = bc_on() && (int64_t)w * h >= BC_MINPX ? bc_now() : 0;   /* (--bigcen) */
    GZ_SCOPE(gpumemw);
    if (ff12_lazyup < 0) ff12_gpu_lazyup_on();     /* (--lazyup: resolved before its first use) */
    c3_before_page(bp);                            /* (--c3) */
    CH0_EV();                                  /* (B2: GS-side work) */
    if (!ff12_gpu_on) return;
    if (bc_t0) bc_begin(bc_t0, bp, bw, psm, x, y, w, h);
    /* pages the GPU drew that the write covers only in part (a CLUT, a small texture next to a frame buffer) come
       back to memory first, since memory then owns the whole page; pages it overwrites entirely need nothing */
    if (!ff12_b2t_noflush && !lzu_keep(bp, bw, psm, x, y, w, h)) {   /* (--b2tex materialising: made when the transfer
                                                                           came; --lazyup 1: the batch reads none of it) */
#ifndef HLE_VITA
        lzd_pre(bp, bw, psm, x, y, w, h);          /* (debug FF12_LZDIAG) */
#endif
        fr_cur = FR_MEMW;
        ff12_gpu_flush();
    }
    b2t_nest++;
    if (wt_n) wt_apply(NULL, 0, 0, 0, 0, 0, 0);
    if (ncpy_live && w > 0 && h > 0) {
        if (psm == CT32) cpy_written_ct32(bp, bw, x, y, w, h);
        else cpy_need(bp, bw, psm, x, y, w, h);
    }
    /* block-exact where the format's blocks are known (ct32: named for the first one) */
    int ct32 = w > 0 && h > 0 && any_blocks(bp, bw, psm, x, y, w, h);
    const uint32_t blk_gen_mw = blk_gen;           /* (--usmark) */
    wt_viamem = psm != CT32;
    int upp_any = 0;
    { GZ_SCOPE(mw_rb);
    wtr_bp = bp; wtr_bw = bw; wtr_x = x; wtr_y = y; wtr_w = w; wtr_h = h;
    if (w > 0 && h > 0) {
        int pw, ph;
        psm_page(psm, &pw, &ph);
        uint32_t bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
        int aligned = (bp & 31) == 0, any = 0;
        memset(want, 0, sizeof want);
        if (ct32) {
            /* Whole blocks of a transfer into a CT32 target's page go to both and the page stays the target's: from
               the transfer's data (CT32, ff12_gpu_image) or, another format, from memory once it has them
               (ff12_gpu_trx_done: the blocks read as CT32) */
            const int upp = psm == CT32 && upp_on();
            for (int k = 0; k < blk_n; k++) {
                int p = blk_list[k];
                if (!page_rt[p] || blk_full[p] == 0xFFFFFFFFu) continue;
                if (blk_touch[p] == blk_full[p] && rts[page_rt[p] - 1].psm == CT32) {
                    wt_page[wt_n] = (int16_t)p; wt_rt[wt_n] = page_rt[p]; wt_full[wt_n] = blk_full[p]; wt_mask[wt_n++] = blk_full[p];
                } else if (upp && rts[page_rt[p] - 1].psm == CT32) {
                    /* --uppart: the blocks it writes in part as well (their pixels only); memory's there (page_pxm) */
                    wt_page[wt_n] = (int16_t)p; wt_rt[wt_n] = page_rt[p]; wt_full[wt_n] = blk_full[p];
                    wt_mask[wt_n++] = blk_touch[p];
                    upp_part[p] = blk_touch[p] & ~blk_full[p] & ~page_mblk[p];
                    upp_any = 1;
                    cnt_upp_wr++;
                } else { want[p] = 1; any = 1; }
            }
        } else
        for (int py = y / ph; py <= (y + h - 1) / ph; py++)
            for (int px = x / pw; px <= (x + w - 1) / pw + !aligned; px++) {
                int p = (int)(((bp >> 5) + (uint32_t)py * bwp + (uint32_t)px) & 511);
                int full = aligned && x <= px * pw && x + w >= (px + 1) * pw && y <= py * ph && y + h >= (py + 1) * ph;
                if (page_rt[p] && !full) { want[p] = 1; any = 1; }
            }
        if (any) {
            {   /* debug: FF12_RBLOG=<first frame>: the uploads that make read-backs (40 lines) */
                static int lim = -1;
                static uint64_t from;
                if (lim < 0) { const char *e = getenv("FF12_RBLOG"); lim = e ? 40 : 0; from = e ? strtoull(e, NULL, 0) : 0; }
                if (lim > 0 && hle_frame >= from) {
                    lim--;
                    LOG("RBLOG frame %llu: upload bp %04x bw %u psm %d %d,%d %dx%d over RT pages",
                        (unsigned long long)hle_frame, bp, bw, psm, x, y, w, h);
                    for (int p = 0; p < 512; p++) if (want[p]) LOG(" %03x(rt%d)", p, page_rt[p] - 1);
                    LOG("\n");
                }
            }
            const int rbd = rbd_mode();
            if (rbd == 1 || rbd == 3)              /* --rbdefer 1: each target's pages as a debt instead */
                for (int k = 0; k < nrt; k++) {
                    int has = 0;
                    for (int p = 0; p < 512 && !has; p++) has = want[p] && page_rt[p] == k + 1;
                    if (has) debt_make(&rts[k]);
                }
            {
#ifndef HLE_VITA
            static uint8_t was[512];               /* (--rbdefer 2: the pages read back) */
            if (rbd == 2) { for (int p = 0; p < 512; p++) was[p] = want[p] && page_rt[p]; rbd_snap(); }
#endif
            rb_why = "upload";
            rb_key = bp | (uint64_t)bw << 14 | (uint64_t)psm << 20 | (uint64_t)(w & 4095) << 26 | (uint64_t)(h & 4095) << 38;
            for (int guard = 0; guard < MAX_RT; guard++) {
                int rt = 0;
                for (int p = 0; p < 512 && !rt; p++) if (want[p] && page_rt[p]) rt = page_rt[p];
                if (!rt) break;
                rt_readback(&rts[rt - 1]);
            }
            rb_why = "?";
#ifndef HLE_VITA
            if (rbd == 2) rbd_after(was, bp, bw, psm, x, y, w, h);
#endif
            }
        }
    }
    }
#ifndef HLE_VITA
    if (ff12_rbd_live) rbd_written(psm, bp, bw, x, y, w, h);   /* (--rbdefer: these elements written) */
#endif
    { GZ_SCOPE(mw_up);
    up_n = 0;                                      /* after the read-backs: memory as the transfer finds it */
    if (w > 0 && h > 0) {
        up_bp = bp; up_bw = bw; up_psm = psm; up_x = x; up_y = y; up_w = w; up_h = h;
        psm_page(psm, &up_pw_, &up_ph_);
        up_bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
        up_aligned = (bp & 31) == 0;
        up_blocks = ct32;
        if (ct32) for (int k = 0; k < blk_n; k++) up_note(blk_list[k]);
        else for_pages(bp, bw, psm, x, y, w, h, up_note);
    }
    hist_add(hup, (uint64_t)bp | ((uint64_t)bw << 14) | ((uint64_t)psm << 20) | ((uint64_t)w << 32) | ((uint64_t)h << 44),
             (uint64_t)w * h);
    }
    { GZ_SCOPE(mw_tex);
    if (ff12_lazyup > 0 && (ff12_lazyup & 2)) {    /* --lazyup 2: the same, by the layout index */
        for (int i = 0; i < dir_n; i++) texs[dir_l[i]].direct = 0;
        dir_n = 0;
        static int cand[MAX_TEX];
        int nc = psm == T8 || psm == T4 || psm == CT32 ? lix_find(bp, bw, psm, cand) : 0;
        for (int c = 0; c < nc; c++) {
            Tex *e = &texs[cand[c]];
            int tw = 1 << ((e->tex0 >> 26) & 15), th = 1 << ((e->tex0 >> 30) & 15);
            max_ver_acc = 0;
            for_pages(bp, bw, psm, 0, 0, tw > 1024 ? 1024 : tw, th > 1024 ? 1024 : th, acc_max_ver);
            e->direct = e->stamp >= max_ver_acc || (x == 0 && y == 0 && w >= (tw > 1024 ? 1024 : tw) && h >= (th > 1024 ? 1024 : th));
            for (int i = 0; i < dir_n && e->direct; i++)   /* (the earlier ones of this pass: all that have direct set) */
                if (texs[dir_l[i]].tex0 == e->tex0 && texs[dir_l[i]].texa == e->texa) e->direct = 0;
            if (e->direct) dir_l[dir_n++] = cand[c];
        }
    } else
    for (int k = 0; k < ntex; k++) {           /* textures of exactly this layout, valid now: updated directly */
        Tex *e = &texs[k];
        e->direct = 0;
        if ((uint32_t)(e->tex0 & 0x3FFF) != bp || (uint32_t)((e->tex0 >> 14) & 63) != bw || (int)((e->tex0 >> 20) & 63) != psm)
            continue;
        if (psm != T8 && psm != T4 && psm != CT32) continue;
        int tw = 1 << ((e->tex0 >> 26) & 15), th = 1 << ((e->tex0 >> 30) & 15);
        max_ver_acc = 0;
        for_pages(bp, bw, psm, 0, 0, tw > 1024 ? 1024 : tw, th > 1024 ? 1024 : th, acc_max_ver);
        /* valid before this transfer, or entirely rewritten by it (FF12 reuses texture slots with other formats) */
        e->direct = e->stamp >= max_ver_acc || (x == 0 && y == 0 && w >= (tw > 1024 ? 1024 : tw) && h >= (th > 1024 ? 1024 : th));
        for (int j = 0; j < k && e->direct; j++)   /* one copy of a layout follows the data */
            if (texs[j].direct && texs[j].tex0 == e->tex0 && texs[j].texa == e->texa) e->direct = 0;
    }
    }
    stamp++;
    tp_on = 0;
    { GZ_SCOPE(mw_tp);
    if (texpool_on() && w > 0 && h > 0) {          /* the blocks it writes: unnamed until its data comes */
        uint64_t f = tag_mix(++tag_fresh, 0xB10Cull);
        if (ct32)
            for (int k = 0; k < blk_n; k++) {
                uint32_t p = (uint32_t)blk_list[k], m = blk_touch[p];
                for (int b = 0; m; b++, m >>= 1)
                    if (m & 1) {
                        uint32_t a = p * 32 + (uint32_t)b;
                        bt_prev[a] = bt_eff(a);
                        bt_set(a, tag_mix(f, a) | 1ull << 63);   /* bit 63: no name (yet) */
                    }
            }
        else for_pages(bp, bw, psm, x, y, w, h, page_fresh);
        if (ct32) {                                /* named by its data (ff12_gpu_image) */
            tp_on = 1; tp_bp = bp; tp_bw = bw; tp_psm = psm; tp_x = x; tp_y = y; tp_w = w; tp_h = h; tp_ep = ep_ctr;
        }
    }
    }
    { GZ_SCOPE(mw_mark);
    if (ct32) {
        for (int k = 0; k < blk_n; k++) mark_mem(blk_list[k]);
        for (int k = 0; k < wt_n; k++) {           /* still the target's; memory has these blocks too */
            TGM_TOUCH(wt_page[k]);
            page_rt[wt_page[k]] = wt_rt[k];
            page_mblk[wt_page[k]] |= wt_full[k];
            page_pblk[wt_page[k]] &= ~wt_full[k];
        }
        if (upp_any) {                             /* --uppart: and these pixels of the blocks it writes in part */
            if (!pxm_mark(bp, bw, x, y, w, h, upp_part))
                for (int k = 0; k < wt_n; k++) page_pblk[wt_page[k]] = 0;   /* (no memory for the masks: none kept) */
            for (int k = 0; k < wt_n; k++) upp_part[wt_page[k]] = 0;
        }
    } else for_pages(bp, bw, psm, x, y, w, h, mark_mem);
    us_blkgen = ct32 ? blk_gen_mw : 0;
    us_mark(bp, bw, psm, x, y, w, h);
    }
    b2t_nest--;
    if (bc_t0) bc.t1 = bc_now();
}

/* the blocks the transfer writes through into their targets: from its linear data (CT32, w x h at x, y of a buffer
   at bp, bw), or (data NULL) from memory, which has them then */
static void wt_apply(const uint8_t *data, uint32_t bp, uint32_t bw, int x, int y, int w, int h)
{ MK_SYNC();
    static uint8_t a128[256];
    if (!a128[1]) for (int a = 0; a < 256; a++) a128[a] = (uint8_t)(a >= 0x80 ? 255 : a * 255 / 128);
    static uint32_t *buf;
    static size_t bufn;
    for (int k = 0; k < wt_n; k++) {
        int p = wt_page[k];
        if (page_rt[p] != wt_rt[k]) continue;
        Rt *r = &rts[wt_rt[k] - 1];
        uint32_t off = ((uint32_t)p - r->fbp) & 511, fw = r->fbw ? r->fbw : 1;
        int px0 = (int)(off % fw) * 64, py0 = (int)(off / fw) * 32;
        be_rt_write_begin(r->be);
        if (data && (bp & 31) == 0) {
            /* a page-aligned buffer: the page's pixels are in the same places whatever the width; the transfer's part
               of this page is one rectangle (cell qx, qy of the buffer) */
            uint32_t bw1 = bw ? bw : 1, rel = ((uint32_t)p - (bp >> 5)) & 511;
            int qx = (int)(rel % bw1), qy = (int)(rel / bw1);
            int x0 = x > qx * 64 ? x : qx * 64, y0 = y > qy * 32 ? y : qy * 32;
            int x1 = x + w < (qx + 1) * 64 ? x + w : (qx + 1) * 64, y1 = y + h < (qy + 1) * 32 ? y + h : (qy + 1) * 32;
            if (x1 > x0 && y1 > y0) {
                int cw = x1 - x0, ch = y1 - y0;
                if (bufn < (size_t)cw * ch) { free(buf); bufn = (size_t)cw * ch; buf = malloc(bufn * 4); }
                if (buf) {
                    for (int j = 0; j < ch; j++) {
                        const uint8_t *s = data + ((size_t)(y0 + j - y) * w + (size_t)(x0 - x)) * 4;
                        for (int i = 0; i < cw; i++) {
                            uint32_t v;
                            memcpy(&v, s + 4 * i, 4);
                            buf[(size_t)j * cw + i] = (v & 0xFFFFFFu) | (uint32_t)a128[v >> 24] << 24;
                        }
                    }
                    lz_rt_write(r->be, px0 + (x0 - qx * 64), py0 + (y0 - qy * 32), cw, ch, buf);
                    rt_serial++;
                    cnt_wt += (uint64_t)(cw / 8) * (ch / 8);
                }
            }
        } else if (data) {                         /* a base inside a page: block by block */
            static int8_t inv[32][2];              /* block number -> its column and row in the page */
            static int inv_ok;
            if (!inv_ok) {
                for (int by = 0; by < 4; by++)
                    for (int bx = 0; bx < 8; bx++) { inv[blk32[by][bx]][0] = (int8_t)bx; inv[blk32[by][bx]][1] = (int8_t)by; }
                inv_ok = 1;
            }
            uint32_t bw1 = bw ? bw : 1;
            for (int by = y >> 3; by <= (y + h - 1) >> 3; by++)
                for (int bx = x >> 3; bx <= (x + w - 1) >> 3; bx++) {
                    uint32_t a = bp + ((uint32_t)(by >> 2) * bw1 + (uint32_t)(bx >> 3)) * 32u + blk32[by & 3][bx & 7];
                    if ((int)((a >> 5) & 511) != p || !(wt_mask[k] >> (a & 31) & 1)) continue;
                    /* the block's part the transfer writes (all of it but for --uppart's blocks in part) */
                    int ix0 = x > bx * 8 ? x : bx * 8, ix1 = x + w < bx * 8 + 8 ? x + w : bx * 8 + 8;
                    int iy0 = y > by * 8 ? y : by * 8, iy1 = y + h < by * 8 + 8 ? y + h : by * 8 + 8;
                    int cw = ix1 - ix0, ch = iy1 - iy0;
                    uint32_t b[64];
                    for (int j = 0; j < ch; j++)
                        for (int i = 0; i < cw; i++) {
                            uint32_t v;
                            memcpy(&v, data + ((size_t)(iy0 + j - y) * w + (size_t)(ix0 + i - x)) * 4, 4);
                            b[j * cw + i] = (v & 0xFFFFFFu) | (uint32_t)a128[v >> 24] << 24;
                        }
                    lz_rt_write(r->be, px0 + inv[a & 31][0] * 8 + (ix0 & 7), py0 + inv[a & 31][1] * 8 + (iy0 & 7), cw, ch, b);
                    rt_serial++;
                    cnt_wt++;
                }
        } else {
            if (wt_mask[k] & ~wt_full[k]) {        /* --uppart: blocks in part, from memory (the transfer's pixels) */
                for (int by = wtr_y >> 3; by <= (wtr_y + wtr_h - 1) >> 3; by++)
                    for (int bx = wtr_x >> 3; bx <= (wtr_x + wtr_w - 1) >> 3; bx++) {
                        int q, bn, lx0, ly0;
                        ct32_blk_at(wtr_bp, wtr_bw, bx, by, &q, &bn, &lx0, &ly0);
                        if (q != p || !((wt_mask[k] & ~wt_full[k]) >> bn & 1)) continue;
                        int ix0 = wtr_x > bx * 8 ? wtr_x : bx * 8, ix1 = wtr_x + wtr_w < bx * 8 + 8 ? wtr_x + wtr_w : bx * 8 + 8;
                        int iy0 = wtr_y > by * 8 ? wtr_y : by * 8, iy1 = wtr_y + wtr_h < by * 8 + 8 ? wtr_y + wtr_h : by * 8 + 8;
                        uint32_t b[64];
                        gs_need_why = 8;
                        gs_mem_need(wtr_bp, wtr_bw, CT32, ix0, iy0, ix1 - ix0, iy1 - iy0);
                        gs_need_why = 0;
                        gs_decode_rgba(CT32, wtr_bp, wtr_bw, ix0, iy0, ix1 - ix0, iy1 - iy0, 0x8000000000ull, b, ix1 - ix0);
                        for (int i = 0; i < (ix1 - ix0) * (iy1 - iy0); i++) b[i] = (b[i] & 0xFFFFFFu) | (uint32_t)a128[b[i] >> 24] << 24;
                        lz_rt_write(r->be, px0 + lx0 + (ix0 & 7), py0 + ly0 + (iy0 & 7), ix1 - ix0, iy1 - iy0, b);
                        rt_serial++;
                        cnt_wt++;
                    }
            }
            for (int by = 0; by < 4; by++)
                for (int bx = 0; bx < 8; bx++) {
                    if (!(wt_full[k] >> blk32[by][bx] & 1)) continue;
                    uint32_t b[64];
                    gs_need_why = 8;
                    gs_mem_need(r->fbp * 32, r->fbw, CT32, px0 + bx * 8, py0 + by * 8, 8, 8);
                    gs_need_why = 0;
                    gs_decode_rgba(CT32, r->fbp * 32, r->fbw, px0 + bx * 8, py0 + by * 8, 8, 8, 0x8000000000ull, b, 8);
                    for (int i = 0; i < 64; i++) b[i] = (b[i] & 0xFFFFFFu) | (uint32_t)a128[b[i] >> 24] << 24;
                    lz_rt_write(r->be, px0 + bx * 8, py0 + by * 8, 8, 8, b);
                    rt_serial++;
                    cnt_wt++;
                }
        }
        be_rt_write_end(r->be);
    }
    wt_n = 0;
}

/* a host -> local transfer is complete (in memory or pending there) */
void ff12_gpu_trx_done(void)
{
    lzd_post();                                    /* (debug FF12_LZDIAG) */
    CH0_EV();                                  /* (B2: GS-side work) */
    if (ff12_gpu_on && wt_n) wt_apply(NULL, 0, 0, 0, 0, 0, 0);
}

/* --texpool: a transfer's data (ff12_gpu_image): hashed once, its pages and whole blocks named, and the textures of
   its layout updated directly - by pointing at a pooled texture that holds the result already, else written */
static void texpool_image(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, const uint8_t *data, size_t len)
{ MK_SYNC();
    GZ_SCOPE(gputpimg);
    extern int ff12_img_hint_ok;                   /* --intake: the producer side hashed these bytes */
    extern uint64_t ff12_img_hint;
    uint64_t H;
    if (ff12_img_hint_ok) {
        H = ff12_img_hint;
        static int chk = -1;                       /* debug: FF12_INTAKE_CHECK=1: hashed here too and compared */
        if (chk < 0) chk = getenv("FF12_INTAKE_CHECK") != NULL;
        if (chk && ff12_img_hash(data, len) != H && ff12_in_trx[5]++ < 20)
            LOG("INTAKE hash mismatch: bp %04x bw %u psm %d %d,%d %dx%d len %lu\n", bp, bw, psm, x, y, w, h, (unsigned long)len);
    } else {
        GZ_SCOPE(imghash);
        const uint64_t bct = bc.pend == 2 ? bc_now() : 0;   /* (--bigcen) */
#ifndef HLE_VITA
        int ic = ff12_icount_begin(1);             /* (host debug FF12_INTAKE_ICOUNT=1) */
        H = ff12_img_hash(data, len);
        if (ic) ff12_icount_end(1);
#else
        H = ff12_img_hash(data, len);
#endif
        if (bct) bc.hsh += bc_now() - bct;
        ff12_in_trx[2] += len;
    }
    if (bc.pend == 2) { bc.H = H; bc.hk = 1; }
    if (up_n && up_bp == bp && up_bw == bw && up_psm == psm && up_x == x && up_y == y && up_w == w && up_h == h) {
        GZ_SCOPE(tp_pgtag);
        uint64_t hsh = tag_mix(tag_mix((uint64_t)bp | (uint64_t)bw << 14 | (uint64_t)psm << 20, (uint64_t)x | (uint64_t)y << 16 |
                                       (uint64_t)w << 32 | (uint64_t)h << 48), H);
        for (int k = 0; k < up_n; k++) {
            int p = up_page[k];
            if (page_rt[p]) continue;
            page_tag[p] = tag_mix(up_whole[k] ? 0x5EEDull : up_tag[k], hsh);
        }
    }
    up_n = 0;
    int bxs, bys, wide, s16;
    uint32_t bpw;
    if (tp_on && tp_ep == ep_ctr && tp_bp == bp && tp_bw == bw && tp_psm == psm && tp_x == x && tp_y == y && tp_w == w &&
        tp_h == h && blk_geom(psm, bw, &bxs, &bys, &wide, &bpw, &s16)) {
        GZ_SCOPE(tp_names);
        /* its blocks: named by the transfer without its base and their offset from the base; a block it writes in
           part (or a format that keeps some bits: 24-bit, the high-bit formats) with the name it had before as well */
        uint64_t hb = tag_mix(tag_mix((uint64_t)bw | (uint64_t)psm << 8 | (uint64_t)x << 16 | (uint64_t)y << 32,
                                      (uint64_t)w | (uint64_t)h << 16), H);
        int bwid = 1 << bxs, bhgt = 1 << bys;
        int keeps = psm == CT24 || psm == Z24 || psm == T8H || psm == T4HL || psm == T4HH;
        for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
            for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) {
                uint32_t a = blk_at(bp, bx, by, wide, bpw, s16) & 16383;
                if (page_rt[a >> 5]) continue;     /* a target's page: memory's blocks there stay unnamed */
                int whole = !keeps && x <= bx * bwid && x + w >= (bx + 1) * bwid && y <= by * bhgt && y + h >= (by + 1) * bhgt;
                uint64_t nm = tag_mix(hb, (a - bp) & 16383);
                if (__builtin_expect(ff12_p2cnt, 0) && whole) { ff12_p2[P2_M10_ALL]++; ff12_p2[P2_M10_EQ] += (bt_prev[a] & ~(1ull << 63)) == (nm & ~(1ull << 63)); }   /* (P2) */
                if (whole) bt_set(a, nm & ~(1ull << 63));
                else if (!keeps && btl_on()) {     /* --btlist: by the block's list of writes in part */
                    int X0 = x > bx * bwid ? x - bx * bwid : 0, Y0 = y > by * bhgt ? y - by * bhgt : 0;
                    int X1 = x + w < (bx + 1) * bwid ? x + w - bx * bwid : bwid, Y1 = y + h < (by + 1) * bhgt ? y + h - by * bhgt : bhgt;
                    bt_set(a, btl_write(a, bt_prev[a], nm, psm, X0, Y0, X1, Y1));
                }
                else if (bt_psig[a] == nm && bt_pres[a] == bt_prev[a]) bt_set(a, bt_prev[a]);   /* no change */
                else {
                    uint64_t r = (tag_mix(bt_prev[a], nm) & ~(1ull << 63)) | (bt_prev[a] & 1ull << 63);
                    bt_set(a, r);
                    bt_psig[a] = nm; bt_pres[a] = r;
                }
            }
    }
    tp_on = 0;
    GZ_SCOPE(tp_dir);
    const int dl = ff12_lazyup > 0 && (ff12_lazyup & 2), dn = dl ? dir_n : ntex;   /* (--lazyup 2: the direct list) */
    dir_n = 0;
    for (int q = 0; q < dn; q++) {
        int k = dl ? dir_l[q] : q;
        Tex *e = &texs[k];
        if (!e->direct) continue;
        e->direct = 0;
        fc_inval(e);                               /* (its texture may be written below) */
        int tw = 1 << ((e->tex0 >> 26) & 15), th = 1 << ((e->tex0 >> 30) & 15);
        if (tw > 1024) tw = 1024;
        if (th > 1024) th = 1024;
        int cw = x + w > tw ? tw - x : w, ch = y + h > th ? th - y : h;
        if (bc.pend == 2) bc.nd++;
        if (cw <= 0 || ch <= 0) { if (bc.pend == 2) bc.out[6]++; continue; }
        if (!((psm == CT32 && cw == w) || (psm == T8 && e->idx && cw == w) || (psm == T4 && e->idx))) { if (bc.pend == 2) bc.out[6]++; continue; }
        by_hash_skipped += len;                    /* (without the pool: a second hash of the data) */
        uint64_t cid;                              /* what it holds after this transfer */
        { GZ_SCOPE(tp_cid); cid = tex_cid(bp, bw, psm, tw, th, 0); }   /* (P3: its own zone, debug-only) */
        if (bc.pend == 2) bc.unn += cid_unnamed;
        int bsd = 0;                               /* --bigsame: named by its data */
        if (cid_unnamed && x == 0 && y == 0 && cw == tw && ch == th && cw == w && ch == h && bigsame_on()) {
            cid = tag_mix(tag_mix(0xB165A3E0ull | (uint64_t)psm << 32 | (uint64_t)(e->idx != 0) << 40,
                                  (uint64_t)tw | (uint64_t)th << 16 | (uint64_t)len << 32), H);
            if (!cid) cid = 1;
            bsd = 1;
            cnt_bigsame[0]++;
        }
        if (e->pi && pool[e->pi - 1].cid == cid) { /* that already */
            if (bc.pend == 2) bc.out[0]++;
            cnt_bigsame[1] += bsd;
            e->stamp = stamp; e->ctag = 0;
            cnt_pdir_same++; px_pdir_same += (uint64_t)cw * ch;
            continue;
        }
        int i = pool_find(cid, e->idx, tw, th);
        if (i >= 0) {                              /* a pooled texture holds it: no write */
            if (bc.pend == 2) bc.out[1]++;
            cnt_bigsame[2] += bsd;
            tex_attach(e, i);
            e->stamp = stamp; e->ctag = 0; e->ndw = 0;
            cnt_pdir_hit++; px_pdir_hit += (uint64_t)cw * ch;
            continue;
        }
        int bcn = 0;                               /* (--bigcen: a new texture) */
        if (x == 0 && y == 0 && cw == tw && ch == th) { tex_fresh(e, e->idx, tw, th); cnt_pdir_new++; bcn = 1; }   /* the old one stays pooled */
        else if (!tex_owned(e)) { cnt_pdir_shared++; if (bc.pend == 2) bc.out[2]++; continue; }   /* shared: decoded again when next used */
        if (!e->tex) { if (bc.pend == 2) bc.out[3]++; continue; }   /* no texture memory: stays stale */
        const uint64_t bct = bc.pend == 2 ? bc_now() : 0;
        if (bc.pend == 2) bc.out[bcn ? 4 : 5]++;
        if (psm == CT32 || psm == T8) { GZ_SCOPE(tp_bew); be_tex_write(e->tex, x, y, cw, ch, data); }
        else {                                     /* T4: two pixels a byte, the first in the low nibble */
            uint8_t *b = malloc((size_t)cw * ch);
            if (!b) { e->stamp = 0; if (e->pi) pool_name(e->pi - 1, 0); continue; }
            for (int yy = 0; yy < ch; yy++)
                for (int xx = 0; xx < cw; xx++) {
                    size_t j = (size_t)yy * w + xx;
                    b[(size_t)yy * cw + xx] = (uint8_t)((data[j >> 1] >> ((j & 1) * 4)) & 15);
                }
            { GZ_SCOPE(tp_bew); be_tex_write(e->tex, x, y, cw, ch, b); }
            free(b);
        }
        if (bct) bc.bew += bc_now() - bct;
        if (e->pi) pool_name(e->pi - 1, cid);
        e->ndw = 0;
        e->stamp = stamp;
        e->ctag = 0;
        cnt_direct++;
        px_direct += (uint64_t)cw * ch;
        GSP_ADD(direct, 1); GSP_ADD(direct_px, (uint64_t)cw * ch);
    }
}

void ff12_gpu_image(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, const uint8_t *data, size_t len)
{ MK_SYNC();
    c3_before_page(bp);                            /* (--c3) */
    CH0_EV();                                  /* (B2: GS-side work) */
    PZ_SCOPE(gpuimg);
    if (!ff12_gpu_on) return;
    if (fc_log_on()) fc_log_image(bp, bw, psm, x, y, w, h, data, len);
    {   /* debug: FF12_TEXLOG window: every transfer and the textures it updates directly */
        static long long tlf = -2, tln = 1;
        if (tlf == -2) { const char *ev = getenv("FF12_TEXLOG"); tlf = -1; if (ev) { tlf = atoll(ev); const char *c = strchr(ev, ':'); if (c) tln = atoll(c + 1); } }
        if (tlf >= 0 && (long long)hle_frame >= tlf && (long long)hle_frame < tlf + tln) {
            uint64_t hh = 0xCBF29CE484222325ull;
            for (size_t i = 0; data && i < len; i++) hh = (hh ^ data[i]) * 0x100000001B3ull;
            char dl[256]; int o = 0; dl[0] = 0;
            for (int k = 0; k < ntex && o < 200; k++) if (texs[k].direct) o += snprintf(dl + o, sizeof dl - o, " %09llx(pi%d own%d)", (unsigned long long)texs[k].tex0, texs[k].pi, tex_owned(&texs[k]));
            LOG("TEXLOG f%llu: image bp %04x bw %u psm %d %d,%d %dx%d %s hash %016llx direct:%s\n", (unsigned long long)hle_frame,
                bp, bw, psm, x, y, w, h, data ? "data" : "copy", (unsigned long long)hh, dl);
        }
    }
    const int bcx = data && bc.pend == 1 && bc.bp == bp && bc.bw == bw && bc.psm == psm && bc.x == x && bc.y == y &&
                    bc.w == w && bc.h == h;    /* (--bigcen: the big transfer begun last) */
    if (bcx) { bc.pend = 2; bc.t2 = bc_now(); }
    if (wt_n && (!data || !wt_viamem)) wt_apply(data, bp, bw, x, y, w, h);
    if (!data) { up_n = 0; tp_on = 0; return; }
    if (texpool_on()) { texpool_image(bp, bw, psm, x, y, w, h, data, len); if (bcx) bc_end(data, len); return; }
    if (up_n && up_bp == bp && up_bw == bw && up_psm == psm && up_x == x && up_y == y && up_w == w && up_h == h) {
        uint64_t hsh = tag_mix((uint64_t)bp | (uint64_t)bw << 14 | (uint64_t)psm << 20, (uint64_t)x | (uint64_t)y << 16 |
                               (uint64_t)w << 32 | (uint64_t)h << 48);
        size_t i = 0;
        for (; i + 8 <= len; i += 8) { uint64_t v; memcpy(&v, data + i, 8); hsh = (hsh ^ v) * 0x100000001B3ull; }
        for (; i < len; i++) hsh = (hsh ^ data[i]) * 0x100000001B3ull;
        for (int k = 0; k < up_n; k++) {
            int p = up_page[k];
            if (page_rt[p]) continue;              /* a target's still (blocks written through): stays fresh */
            page_tag[p] = tag_mix(up_whole[k] ? 0x5EEDull : up_tag[k], hsh);
        }
    }
    up_n = 0;
    static int noskip = -1;                        /* FF12_NO_DSKIP: every direct update written */
    if (noskip < 0) noskip = getenv("FF12_NO_DSKIP") != NULL;
    uint64_t dh = 0;
    int have_dh = 0;
    const int dl = ff12_lazyup > 0 && (ff12_lazyup & 2), dn = dl ? dir_n : ntex;   /* (--lazyup 2: the direct list) */
    dir_n = 0;
    for (int q = 0; q < dn; q++) {
        int k = dl ? dir_l[q] : q;
        Tex *e = &texs[k];
        if (!e->direct) continue;
        e->direct = 0;
        fc_inval(e);
        int tw = 1 << ((e->tex0 >> 26) & 15), th = 1 << ((e->tex0 >> 30) & 15);
        if (tw > 1024) tw = 1024;
        if (th > 1024) th = 1024;
        int cw = x + w > tw ? tw - x : w, ch = y + h > th ? th - y : h;
        if (cw <= 0 || ch <= 0) continue;
        if (!have_dh) {                            /* the data's hash, 8 bytes a step */
            uint64_t hh = 0xCBF29CE484222325ull ^ (uint64_t)psm;
            size_t i = 0;
            for (; i + 8 <= len; i += 8) { uint64_t v; memcpy(&v, data + i, 8); hh = (hh ^ v) * 0x100000001B3ull; hh ^= hh >> 31; }
            for (; i < len; i++) hh = (hh ^ data[i]) * 0x100000001B3ull;
            dh = hh; have_dh = 1;
        }
        int same = 0;
        for (int j = 0; j < e->ndw && !noskip; j++)
            if (e->dwh[j] == dh && e->dwr[j][0] == x && e->dwr[j][1] == y && e->dwr[j][2] == cw && e->dwr[j][3] == ch) same = 1;
        if (same) {                                /* it holds exactly this already */
            e->stamp = stamp;
            e->ctag = 0;
            cnt_dskip++;
            px_dskip += (uint64_t)cw * ch;
            continue;
        }
        if (psm == CT32 && cw == w) {
            be_tex_write(e->tex, x, y, cw, ch, data);
        } else if (psm == T8 && e->idx && cw == w) {
            be_tex_write(e->tex, x, y, cw, ch, data);
        } else if (psm == T4 && e->idx) {          /* two pixels a byte, the first in the low nibble */
            uint8_t *b = malloc((size_t)cw * ch);
            if (!b) continue;
            for (int yy = 0; yy < ch; yy++)
                for (int xx = 0; xx < cw; xx++) {
                    size_t i = (size_t)yy * w + xx;
                    b[(size_t)yy * cw + xx] = (uint8_t)((data[i >> 1] >> ((i & 1) * 4)) & 15);
                }
            be_tex_write(e->tex, x, y, cw, ch, b);
            free(b);
        } else continue;                           /* clipped rows of a wider transfer: decoded the usual way */
        {   /* the updates it holds: this one replaces those it overlaps */
            int n = 0;
            for (int j = 0; j < e->ndw; j++) {
                int16_t *r = e->dwr[j];
                if (r[0] < x + cw && x < r[0] + r[2] && r[1] < y + ch && y < r[1] + r[3]) continue;
                if (n != j) { memcpy(e->dwr[n], r, sizeof e->dwr[n]); e->dwh[n] = e->dwh[j]; }
                n++;
            }
            if (n == 4) { memmove(e->dwr[0], e->dwr[1], 3 * sizeof e->dwr[0]); memmove(e->dwh, e->dwh + 1, 3 * sizeof e->dwh[0]); n = 3; }
            e->dwr[n][0] = (int16_t)x; e->dwr[n][1] = (int16_t)y; e->dwr[n][2] = (int16_t)cw; e->dwr[n][3] = (int16_t)ch;
            e->dwh[n] = dh;
            e->ndw = n + 1;
        }
        e->stamp = stamp;
        e->ctag = 0;                               /* named on its next use */
        cnt_direct++;
        px_direct += (uint64_t)cw * ch;
        GSP_ADD(direct, 1); GSP_ADD(direct_px, (uint64_t)cw * ch);
    }
    if (bcx) bc_end(data, len);
}

static void mem_read_(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h);
void ff12_gpu_mem_read(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    c3_before_page(bp);                            /* (--c3) */
    CH0_EV();                                  /* (B2: GS-side work) */
    if (!ff12_gpu_on) return;
    if (gs_b2t_ndef) gs_b2t_need(bp, bw, psm, x, y, w, h, 7);   /* (--b2tex: deferred transfers there first) */
    b2t_nest++;
    mem_read_(bp, bw, psm, x, y, w, h);
    b2t_nest--;
}
static int mr_rt;
static void mr_chk(int p) { mr_rt |= page_rt[p] != 0; }
static void mem_read_body_(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h);
static void mem_read_(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{ MK_SYNC();
    cpy_need(bp, bw, psm, x, y, w, h);
    uint64_t mr_rb0 = 0;
    uint32_t mr_rbc0 = ff12_rb_calls;
    int mr_pred = 0;
    if (b3g_memrdpg > 0 && w > 0 && h > 0 && (psm == CT32 || psm == CT24 || psm == Z32 || psm == Z24 || psm == T8H || psm == T4HL ||
                                              psm == T4HH || psm == T8 || psm == T4 || psm == CT16 || psm == Z16 || psm == CT16S ||
                                              psm == Z16S)) {
        /* --memrdpg: the pages the rectangle's blocks are on are among for_pages' (a superset): none a target's, and the block walk
           below finds no page with anything to take back (need is 0 without page_rt) and returns - nothing else of it is read later
           (every blk_list user calls any_blocks first; a format with a block grid never reaches the dirty-page walk) */
        mr_rt = 0;
        for_pages(bp, bw, psm, x, y, w, h, mr_chk);
        if (!mr_rt) {
            cnt_b3g[4]++;
            if (b3g_memrdpg < 2) return;
            mr_pred = 1; mr_rb0 = cnt_readback;
        }
    }
    mem_read_body_(bp, bw, psm, x, y, w, h);
    if (mr_pred && (cnt_readback != mr_rb0 || ff12_rb_calls != mr_rbc0)) {
        cnt_b3g[5]++;
        LOG("MEMRDPG MISMATCH f%llu: bp %04x bw %u psm %d %dx%d at %d,%d: a read-back came\n", (unsigned long long)hle_frame, bp, bw, psm, w, h, x, y);
    }
}
static void mem_read_body_(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (w > 0 && h > 0 && any_blocks(bp, bw, psm, x, y, w, h)) {   /* block-exact: blocks memory has need nothing */
        memset(want, 0, sizeof want);
        for (int guard = 0; guard < MAX_RT; guard++) {
            int rt = 0;
            for (int k = 0; k < blk_n; k++) {
                int p = blk_list[k];
                uint32_t need = page_rt[p] ? blk_touch[p] & ~page_mblk[p] : 0;
                if ((need & page_pblk[p]) && (psm == CT32 || psm == CT24)) {   /* --uppart: memory's pixels there */
                    uint32_t sh = pxm_short(bp, bw, x, y, w, h, p, need & page_pblk[p]);
                    if ((need & ~page_pblk[p]) == 0 && !sh) cnt_upp_rd++;
                    need = (need & ~page_pblk[p]) | sh;
                }
                if (need) { want[p] = 1; if (!rt) rt = page_rt[p]; }
            }
            if (!rt) return;
            rt_readback(&rts[rt - 1]);
        }
        return;
    }
    for (int guard = 0; guard < MAX_RT; guard++) {
        dirty_rt_acc = 0;
        for_pages(bp, bw, psm, x, y, w, h, find_dirty);
        if (!dirty_rt_acc) return;
        memset(want, 0, sizeof want);
        for_pages(bp, bw, psm, x, y, w, h, set_want);   /* only the pages asked for */
        rt_readback(&rts[dirty_rt_acc - 1]);
    }
}

/* ------------------------------------------------------------------ texture cache */

static uint32_t texel_rgba(int psm, uint32_t tbp, uint32_t tbw, int x, int y, uint64_t ta)
{
    uint32_t c = gs_rd_pix(psm, tbp, tbw, x, y);
    /* a CLUT entry's format is the load's, not guessed from its value: a CT32 entry 8000xxxx (alpha 0x80, blue 0) is
       a colour of its own (the storybook's dark tones read as 16-bit were lime green) */
    if (psm == T8 || psm == T8H) { c &= 255; return gs_clut16[c] ? gs_c16_rgba(gs_clut[c], ta) : gs_clut[c]; }
    if (psm == T4 || psm == T4HL || psm == T4HH) {
        c = (gs_clut_off + c) & 255;
        return gs_clut16[c] ? gs_c16_rgba(gs_clut[c], ta) : gs_clut[c];
    }
    if (psm == CT16 || psm == CT16S) return gs_c16_rgba(c, ta);
    if (psm == CT24) c = (c & 0xFFFFFFu) | ((uint32_t)(ta & 255) << 24);
    return c;
}

static uint64_t cnt_u6[8];                         /* (--ui6: [0] U2 lookups without the pool, [1] of them named after all - lazyrd) */
int ff12_ui6_on(void);
static uint64_t ctag_acc;
static void acc_tag(int p) { MK_SYNC(); ctag_acc = tag_mix(ctag_acc, page_tag[p]); }
static uint64_t tex_ctag(uint32_t tbp, uint32_t tbw, int psm, int tw, int th)
{
    ctag_acc = tag_mix((uint64_t)tbp, (uint64_t)tbw << 8 | (uint64_t)psm);
    for_pages(tbp, tbw, psm, 0, 0, tw, th, acc_tag);
    return ctag_acc ? ctag_acc : 1;
}

/* tex_get's decode buffer: kept and grown, not taken from the heap per decode (a 1-4 MB malloc fails on the Vita's
   fragmented heap; an entry then kept its key without a texture) */
static uint32_t *dec_px;
static size_t dec_cap;
static uint32_t *dec_buf(size_t bytes)
{
    if (bytes > dec_cap) {
        free(dec_px);
        dec_px = malloc(bytes);
        dec_cap = dec_px ? bytes : 0;
        if (!dec_px) LOG("GPU: no memory for a %u KB texture decode buffer\n", (unsigned)(bytes >> 10));
    }
    return dec_px;
}
/* ------------------------------------------------------------------ --b2tex (ff12_gs.c's deferred transfers) */
/* may a transfer to these pages be deferred: no target owns them (drawn, not in memory), no copy or write-through is
   pending */
int ff12_gpu_b2t_ok(const uint64_t *pm)
{ MK_SYNC();
    if (ncpy_live || wt_n) return 0;
    for (int i = 0; i < 8; i++) {
        for (uint64_t m = pm[i]; m; m &= m - 1)
            if (page_rt[i * 64 + __builtin_ctzll(m)]) return 0;
    }
    return 1;
}
/* a deferred transfer begins: what ff12_gpu_mem_written does first (the queued draws drawn, a write-through applied) */
void ff12_gpu_b2t_begin(void)
{
    CH0_EV();
    if (!ff12_gpu_on) return;
    fr_cur = FR_MEMW;
    ff12_gpu_flush();
    if (wt_n) wt_apply(NULL, 0, 0, 0, 0, 0, 0);
}
/* GPU textures of deferred transfers' data, by their identity, in the --texpool pool (its budget, least recently used
   out): a texture whose blocks all come from deferred transfers carries the pool's own content name (tex_cid's, the
   same as the GS model would give it - so either side finds the other's), else a name of its own (the identity of the
   rectangle decoded: only this path finds it). L8 indices, decoded once from the transfers' data. */
int ff12_b2tex_mb = -1;                            /* (unused: the pool's budget) */
/* [0] batches looked up, [1] none deferred there, [2] some only (the GS model's path), [3] hits, [4] decodes, [5] their
   texels, [6] hits by the pool's name, [7] no texture (the GS model's path), [8] check: compared, [9] check: texels
   differing, [10] check: batches differing */
static uint64_t cnt_b2t[12];
static int b2t_hit;
/* *tw_out / *th_out the declared size; *bw x *bh the texture's own size and (*ox, *oy) the offset of a declared texel in it
   (a part of a texture - rectangle C - is a texture of C's size) */
static BeTex *b2t_tex(uint64_t t0, int *tw_out, int *th_out, int *ox, int *oy, int *bwo, int *bho)
{
    int psm = (int)((t0 >> 20) & 63), tw = 1 << ((t0 >> 26) & 15), th = 1 << ((t0 >> 30) & 15);
    uint32_t tbp = (uint32_t)(t0 & 0x3FFF), tbw = (uint32_t)((t0 >> 14) & 63);
    if (tw > 1024) tw = 1024;
    if (th > 1024) th = 1024;
    int c0 = tfr_c0, c1 = tfr_cols > 0 && tfr_cols < tw ? tfr_cols : tw, r0 = tfr_r0, r1 = tfr_rows > 0 && tfr_rows < th ? tfr_rows : th;
    if (c0 >= c1) { c0 = 0; c1 = tw; }
    if (r0 >= r1) { r0 = 0; r1 = th; }
    cnt_b2t[0]++;
    uint64_t key, cid;
    int C[4];
    int q = gs_b2t_query(tbp, tbw, psm, tw, th, c0, c1, r0, r1, &key, C, &cid);
    extern int gs_b2t_dbg;
    if (q > 0 && (gs_b2t_dbg & 1)) q = -1;
    if (q <= 0) { cnt_b2t[q ? 2 : 1]++; return NULL; }
    if (!texpool_on()) { cnt_b2t[7]++; return NULL; }
    if (gs_b2t_dbg & 8) cid = 0;
    uint64_t nm = cid ? cid : (key | 1);
    if (cid) {                                     /* the GS model's own entries of this TEX0 that hold other contents
                                                      let their pooled textures go (as a direct update would have
                                                      replaced them): no stale copy keeps pool memory */
        static int cand[MAX_TEX];
        int nc = tix_find(t0 & 0x3FFFFFFFFull, 0, 0, cand);
        for (int j = 0; j < nc; j++) {
            Tex *e = &texs[cand[j]];
            if (e->pi && pool[e->pi - 1].cid == nm) continue;
            tex_drop(e);
            free(e->pst);
            e->pst = NULL;
            e->tex0 = ~0ull;                       /* (TEX_NONE: found by nothing) */
            tix_set(e);
            CH0_EV();                          /* (B2's fast flush may hold its texture) */
            cnt_b2t[11]++;
        }
    }
    int xw = cid ? tw : C[2] - C[0], xh = cid ? th : C[3] - C[1];   /* its texture's size */
    int i = (gs_b2t_dbg & 32) ? -1 : pool_find(nm, 1, xw, xh);
    b2t_hit = i >= 0;
    if (i >= 0) {                                  /* the pool has it: the most recently used now */
        PoolE *pe = &pool[i];
        if (pe->refs == 0) {
            idle_unlink(i);
            pe->lprev = idle_tail; pe->lnext = -1;
            if (idle_tail >= 0) pool[idle_tail].lnext = i; else idle_head = i;
            idle_tail = i;
        }
        cnt_b2t[3]++;
        if (cid) cnt_b2t[6]++;
    } else {                                       /* decoded from the transfers' data */
        i = pool_new(1, xw, xh);
        if (i < 0) { cnt_b2t[7]++; return NULL; }
        int cw = C[2] - C[0], ch = C[3] - C[1];
        uint8_t *px = (uint8_t *)dec_buf((size_t)cw * ch);
        if (!px) { pool_kill(i, 0); cnt_b2t[7]++; return NULL; }
        gs_b2t_decode(psm, tbp, tbw, C, px, cw);
        if (getenv("FF12_B2TEX_CHECK") && atoi(getenv("FF12_B2TEX_CHECK")) == 2) {
            extern uint64_t gs_b2t_selfcheck(int psm, uint32_t tbp, uint32_t tbw, const int *C, const uint8_t *out, int stride);
            uint64_t bad = gs_b2t_selfcheck(psm, tbp, tbw, C, px, cw);
            cnt_b2t[8]++;
            cnt_b2t[9] += bad;
            if (bad && cnt_b2t[10]++ < 30)
                LOG("B2TEX SELFCHECK f%llu: TEX0 %09llx C %d,%d-%d,%d (asked %d,%d-%d,%d) fast %d: %llu differ\n",
                    (unsigned long long)hle_frame, (unsigned long long)(t0 & 0x3FFFFFFFFull), C[0], C[1], C[2], C[3], c0, r0,
                    c1, r1, gs_b2t_fastq(), (unsigned long long)bad);
        }
        be_tex_write(pool[i].tex, cid ? C[0] : 0, cid ? C[1] : 0, cw, ch, px);
        pool_name(i, nm);
        pool[i].b2t = cid ? 1 : 2;
        pool_unref(i);                             /* (idle, findable by its name) */
        cnt_b2t[4]++;
        cnt_b2t[5] += (uint64_t)cw * ch;
    }
    BeTex *t = pool[i].tex;
    {
        static long long lf = -2;
        if (lf == -2) { const char *ev = getenv("FF12_B2TEXLOG"); lf = ev ? atoll(ev) : -1; }
        if (lf >= 0 && (long long)hle_frame == lf) {
            extern void gs_b2t_describe(uint32_t tbp, uint32_t tbw, int psm, const int *C);
            LOG("B2TEXLOG f%llu: TEX0 %09llx asked %d,%d-%d,%d C %d,%d-%d,%d fast %d cid %d hit %d key %016llx\n",
                (unsigned long long)hle_frame, (unsigned long long)(t0 & 0x3FFFFFFFFull), c0, r0, c1, r1, C[0], C[1], C[2],
                C[3], gs_b2t_fastq(), cid != 0, b2t_hit, (unsigned long long)nm);
            gs_b2t_describe(tbp, tbw, psm, C);
        }
    }
    if (gs_b2t_check() && atoi(getenv("FF12_B2TEX_CHECK")) == 1) {   /* debug: its texels from the transfers' data against GS memory's,
                                                      everything taken into the GS model first */
        int w = c1 - c0, h = r1 - r0;
        uint8_t *a = malloc((size_t)(C[2] - C[0]) * (C[3] - C[1])), *m = malloc((size_t)w * h);
        if (a && m) {
            int cw = C[2] - C[0], fq = gs_b2t_fastq();
            gs_b2t_decode(psm, tbp, tbw, C, a, cw);
            gs_b2t_need_all(5);
            gs_need_why = 1;
            gs_mem_need(tbp, tbw, psm, c0, r0, w, h);
            gs_need_why = 0;
            gs_decode_index(psm, tbp, tbw, c0, r0, w, h, m, w);
            uint64_t bad = 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    bad += m[(size_t)y * w + x] != a[(size_t)(r0 + y - C[1]) * cw + (size_t)(c0 + x - C[0])];
#ifndef HLE_VITA
            if (tc_on()) {                         /* the GPU texture itself (the host's shadow of it) */
                TcSh *sh = tc_find(t, 0);
                if (sh && sh->px && sh->bpp == 1)
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < w; x++)
                            bad += m[(size_t)y * w + x] != sh->px[(size_t)(r0 + y - (cid ? 0 : C[1])) * sh->w + (size_t)(c0 + x - (cid ? 0 : C[0]))];
            }
#endif
            cnt_b2t[8]++;
            cnt_b2t[9] += bad;
            if (bad && cnt_b2t[10]++ < 20)
                LOG("B2TEX CHECK f%llu: TEX0 %09llx texels %d,%d-%d,%d (C %d,%d-%d,%d fast %d cid %d hit %d): %llu differ from GS memory's\n",
                    (unsigned long long)hle_frame, (unsigned long long)(t0 & 0x3FFFFFFFFull), c0, r0, c1, r1,
                    C[0], C[1], C[2], C[3], fq, cid != 0, b2t_hit, (unsigned long long)bad);
        }
        free(a);
        free(m);
    }
    *tw_out = tw;
    *th_out = th;
    *ox = cid ? 0 : -C[0];
    *oy = cid ? 0 : -C[1];
    *bwo = xw;
    *bho = xh;
    return t;
}
static void b2t_stats(void)
{
    if (!cnt_b2t[0] && !gs_b2t_st[0]) return;
    LOG("GS b2tex: transfers deferred %llu (%llu KB), dropped (written again) %llu, materialised %llu (%llu KB; by: memory "
        "reader %llu, transfer / copy %llu, texture lookup %llu, CLUT %llu, render target %llu, all %llu, cap %llu, "
        "read / name %llu), taken whole after all %llu; not deferred: pages %llu, format %llu; CLUT loads from their data "
        "%llu; most %llu, own copies %llu KB; hashed here %llu KB\n",
        (unsigned long long)gs_b2t_st[0], (unsigned long long)(gs_b2t_st[1] >> 10), (unsigned long long)gs_b2t_st[2],
        (unsigned long long)gs_b2t_st[3], (unsigned long long)(gs_b2t_st[4] >> 10), (unsigned long long)gs_b2t_by[0],
        (unsigned long long)gs_b2t_by[1], (unsigned long long)gs_b2t_by[2], (unsigned long long)gs_b2t_by[3],
        (unsigned long long)gs_b2t_by[4], (unsigned long long)gs_b2t_by[5], (unsigned long long)gs_b2t_by[6],
        (unsigned long long)gs_b2t_by[7], (unsigned long long)gs_b2t_st[5], (unsigned long long)gs_b2t_st[6],
        (unsigned long long)gs_b2t_st[7], (unsigned long long)gs_b2t_st[8], (unsigned long long)gs_b2t_st[11],
        (unsigned long long)(gs_b2t_st[12] >> 10), (unsigned long long)(gs_b2t_st[9] >> 10));
    {
        extern uint64_t gs_b2t_ad[6];
        LOG("GS b2tex adapting: paused %llu / %llu / %llu times (T8 T4 / CLUTs / CT images); not deferred while paused %llu / "
            "%llu / %llu\n", (unsigned long long)gs_b2t_ad[0], (unsigned long long)gs_b2t_ad[1], (unsigned long long)gs_b2t_ad[2],
            (unsigned long long)gs_b2t_ad[3], (unsigned long long)gs_b2t_ad[4], (unsigned long long)gs_b2t_ad[5]);
    }
    LOG("GPU b2tex textures: batches %llu: none deferred %llu, some only %llu (GS model), by identity %llu (pool hits "
        "%llu, of them by the GS model's name %llu; decoded %llu, %llu Ktexels), no texture %llu; query memo %llu / %llu; "
        "GS-model entries of other contents let go %llu\n",
        (unsigned long long)cnt_b2t[0], (unsigned long long)cnt_b2t[1], (unsigned long long)cnt_b2t[2],
        (unsigned long long)(cnt_b2t[3] + cnt_b2t[4]), (unsigned long long)cnt_b2t[3], (unsigned long long)cnt_b2t[6],
        (unsigned long long)cnt_b2t[4], (unsigned long long)(cnt_b2t[5] >> 10), (unsigned long long)cnt_b2t[7],
        (unsigned long long)gs_b2t_st[13], (unsigned long long)(gs_b2t_st[13] + gs_b2t_st[14]), (unsigned long long)cnt_b2t[11]);
    {   /* the pool's memory: entries in use / idle, and of them decoded from deferred transfers */
        size_t by[3][2] = {{0}};
        int nb[3][2] = {{0}};
        for (int q = 0; q < pool_n; q++) {
            if (!pool[q].live) continue;
            int c = pool[q].b2t > 2 ? 0 : pool[q].b2t, u = pool[q].refs > 0;
            by[c][u] += pool[q].bytes; nb[c][u]++;
        }
        LOG("GPU b2tex pool: GS model's %d / %d entries (%u / %u KB used / idle), by name %d / %d (%u / %u KB), own %d / %d "
            "(%u / %u KB)\n", nb[0][1], nb[0][0], (unsigned)(by[0][1] >> 10), (unsigned)(by[0][0] >> 10), nb[1][1], nb[1][0],
            (unsigned)(by[1][1] >> 10), (unsigned)(by[1][0] >> 10), nb[2][1], nb[2][0], (unsigned)(by[2][1] >> 10),
            (unsigned)(by[2][0] >> 10));
    }
    if (gs_b2t_check())
        LOG("B2TEX CHECK: %llu batches compared with GS memory, %llu texels differ, %llu batches differ or not comparable\n",
            (unsigned long long)cnt_b2t[8], (unsigned long long)cnt_b2t[9], (unsigned long long)cnt_b2t[10]);
}

#define TEX_NONE (~0ull)                           /* an entry's key when it has no texture: found by nothing */
static const char *tl_how = "-";                   /* debug (FF12_TEXLOG): how tex_get found the texture */
static int tl_npg;
static BeTex *tex_get_(uint64_t t0, uint64_t texa, int *tw_out, int *th_out);
/* --tgskip <TEX0 hex> (hudnat 2026-11-13; debug bound, default off): that texture's lookups after the first return the
   copy the first one returned, unchecked (stale pages possible: a visual check / speed bound only) */
uint64_t ff12_tgskip;
static uint64_t tg_cp[8];                          /* (--bt: tex_get's checkpoints, this call) */
uint64_t tg_sub[4], tg_subn[4], tg5_sub[8];       /* (tg5_sub, ui6 S0: CP5..6 - ctag, ctag loop, pick, cid, pool_find, miss log, flush, pending rect) */
                                        /* (--bt, fontx: in the pending-transfer step: fc2 signatures, texsnap,
                                                      gs_mem_need (us; n: its bytes swizzled), --fcname names) */
#define TG_CP(k) do { if (ff12_bt_in) tg_cp[k] = ff12_bt_now(); } while (0)
static BeTex *tex_get(uint64_t t0, uint64_t texa, int *tw_out, int *th_out)
{
    static BeTex *last; static int lw, lh;
    if (ff12_tgskip && (t0 & 0x3FFFFFFFFull) == ff12_tgskip && last) { *tw_out = lw; *th_out = lh; tl_how = "tgskip"; return last; }
    if (ff12_bt_in) { memset(tg_cp, 0, sizeof tg_cp); tg_cp[0] = ff12_bt_now(); }
    BeTex *r = tex_get_(t0, texa, tw_out, th_out);
    if (ff12_bt_in) {                              /* (--bt: a slow call's parts) */
        uint64_t t1 = ff12_bt_now();
        if (t1 - tg_cp[0] >= 50) {
            extern void ff12_bt_tgpart(int k, uint64_t us);
            uint64_t prev = tg_cp[0];
            for (int k = 1; k < 8; k++) if (tg_cp[k]) { ff12_bt_tgpart(k, tg_cp[k] - prev); prev = tg_cp[k]; }
            ff12_bt_tgpart(0, t1 - prev);
        }
    }
    if (ff12_tgskip && (t0 & 0x3FFFFFFFFull) == ff12_tgskip) { last = r; lw = *tw_out; lh = *th_out; }
    return r;
}
static int tgm_hit_idx = -1;                       /* tex_get_full_: the entry of a plain first-candidate hit, else -1 */
static int tgm_hit_nlo, tgm_hit_lo[4];             /* (--tgver 3: a plain hit on candidate j <= 4: the j candidates before it,
                                                      each without per-page stamps - so not good only by its stamp) */
static BeTex *tex_get_full_(uint64_t t0, uint64_t texa, int *tw_out, int *th_out);
static void tgm_make(uint64_t key, uint64_t kta, int ti, uint32_t maxv, const BeTex *bt,
                     uint32_t tbp, uint32_t tbw, int psm, int tw, int th);
static uint64_t tgm_tmp[8];
static int tgm_bad;
static int c3_page_in(uint32_t page);
static void tgm_pg(int p) { tgm_tmp[p >> 6] |= 1ull << (p & 63); if (page_rt[p] || page_cpy[p]) tgm_bad = 1; }
/* --tgmemo: the lookup of a texture whose last lookup was a plain hit on the same first candidate, nothing it depends on
   changed (see TgMemo): the same result with no page walk and no index lookup; the full lookup's side effects done
   by hand (the GS event count, the use clock, the hit count, the label) */
static BeTex *tex_get_(uint64_t t0, uint64_t texa, int *tw_out, int *th_out)
{
    if (b1a_tgmemo <= 0) return tex_get_full_(t0, texa, tw_out, th_out);
    const int psm = (int)((t0 >> 20) & 63), tw = (1 << ((t0 >> 26) & 15)) > 1024 ? 1024 : 1 << ((t0 >> 26) & 15),
              th = (1 << ((t0 >> 30) & 15)) > 1024 ? 1024 : 1 << ((t0 >> 30) & 15);
    const uint32_t tbp = (uint32_t)(t0 & 0x3FFF), tbw = (uint32_t)((t0 >> 14) & 63);
    const uint64_t key = t0 & 0x3FFFFFFFFull;
    const uint64_t kta = (psm == CT24 || psm == CT16 || psm == CT16S) ? texa : 0;
    /* what the full lookup's read-back step does first: ff12_gpu_mem_read's c3_before_page(tbp) (draws the waiting --c3
       projections when TBP's page is in their frame), the deferred transfers (--b2tex), cpy_need (the pending copies that
       write a page of the texture: below, per entry) */
    const int quiet = !gs_b2t_ndef && !(c3_nseg && !c3_in && c3_page_in(tbp >> 5));
    cnt_tgm[5] += !quiet;
    TgMemo *me = NULL;
    int why = quiet ? 2 : 1;                       /* (P3: cnt_tgr's reason) */
    cnt_tgm[0]++;
    if (quiet) {
        TgMemo *const set = &tgm[tgm_set(key, kta) * TGM_WAYS];
        for (int i = 0; i < TGM_WAYS; i++) {
            TgMemo *e = &set[i];
            if (!e->valid || e->key != key || e->kta != kta) continue;
            if (mkp.on) {                          /* pending marks: applied only if they touch this texture's pages (they are
                                                      read here, and the memo's own pages are the only state it reads) */
                int hit = !mkp.gs;
                for (int w = 0; w < 8 && !hit; w++) hit = (mkp.bm[w] & e->pg[w]) != 0;
                if (hit) { MK_SYNC(); if (!e->valid) continue; }
            }
            if (ncpy_live) {                       /* a pending copy writing a page of the texture: cpy_need would take it into memory */
                int cp = 0;
                for (int w = 0; w < 8 && !cp; w++)
                    for (uint64_t m = e->pg[w]; m && !cp; m &= m - 1) cp = page_cpy[w * 64 + __builtin_ctzll(m)] != 0;
                if (cp) { cnt_tgm[9]++; why = 3; continue; }
            }
            if (e->tgen != tgm_sgen[tgm_set(key, kta)]) {
                static int tvc[MAX_TEX];           /* (--tgver 2: still the key's first candidate - the index asked again; 3:
                                                      still candidate nlo, the ones before it noted again) */
                int nc = b7_tgver >= 2 ? tix_find(key, kta, 0, tvc) : 0;
                if (nc <= e->nlo || tvc[e->nlo] != e->ti) { cnt_tgm[6]++; why = 4; continue; }
                for (int i = 0; i < e->nlo; i++) e->lo[i] = tvc[i];
                e->tgen = tgm_sgen[tgm_set(key, kta)];
                cnt_tgm[14]++;
            }
            const Tex *c = &texs[e->ti];
            if (b7_tgver > 0) {                    /* --tgver: the pages as the full lookup reads them now */
                uint32_t mv = 0;
                int rt = 0;
                for (int w = 0; w < 8 && !rt; w++)
                    for (uint64_t m = e->pg[w]; m; m &= m - 1) {
                        const int p = w * 64 + __builtin_ctzll(m);
                        if (page_rt[p]) { rt = 1; break; }
                        if (page_ver[p] > mv) mv = page_ver[p];
                    }
                if (rt) { cnt_tgm[11]++; why = 5; continue; }
                if (c->tex0 != key || c->texa != kta || c->clut_ver != 0 || c->tex != e->bt) { cnt_tgm[7]++; why = 5; continue; }
                if (c->stamp < mv) { cnt_tgm[12]++; why = 5; continue; }
                int lok = 1;                       /* (--tgver 3: the candidates before it still not good: no per-page
                                                      stamps, the stamp below the pages' versions) */
                for (int i = 0; i < e->nlo && lok; i++) {
                    const Tex *l = &texs[e->lo[i]];
                    lok = l->tex0 == key && l->texa == kta && l->clut_ver == 0 && !l->pst && l->stamp < mv;
                }
                if (!lok) { cnt_tgm[15]++; why = 5; continue; }
                cnt_tgm[10] += mv != e->maxv;
                e->maxv = mv;
                me = e;
                break;
            }
            if (c->tex0 != key || c->texa != kta || c->clut_ver != 0 || c->tex != e->bt || c->stamp < e->maxv) { cnt_tgm[7]++; why = 5; continue; }
            me = e;
            break;
        }
    }
    cnt_tgr[tgr_cls(psm)][me ? 0 : why]++;
    if (me && b1a_tgmemo == 1) {
        Tex *c = &texs[me->ti];
        *tw_out = tw; *th_out = th;
        CH0_EV();                              /* (ff12_gpu_mem_read's) */
        me->age = ++tgm_clock;
        rb_why = "?"; rb_key = key; dirty_rt_acc = 0;
        max_ver_acc = me->maxv;
        tl_how = "hit"; tl_npg = 0;
        c->used = ++use_clock; cnt_texhit++;
        if (!c->ctag) c->ctag = tex_ctag(tbp, tbw, psm, tw, th);   /* (the full lookup's: all of it current) */
        cnt_tgm[1]++;
        return c->tex;
    }
    const void *want_bt = me ? me->bt : NULL;
    const int want_ti = me ? me->ti : -1;
    tgm_hit_idx = -1;
    BeTex *r = tex_get_full_(t0, texa, tw_out, th_out);
    if (me && b1a_tgmemo == 2) {                   /* check mode: the memo's answer against the full lookup's */
        cnt_tgm[1]++;
        if (r != want_bt || tgm_hit_idx != want_ti) {
            cnt_tgm[4]++;
            LOG("TGMEMO MISMATCH f%llu: TEX0 %09llx memo says texs[%d] %p, the lookup says texs[%d] %p (%s)\n",
                 (unsigned long long)hle_frame, (unsigned long long)key, want_ti, want_bt, tgm_hit_idx, (const void *)r, tl_how);
        }
    }
    if (tgm_hit_idx >= 0 && quiet && !me)
        tgm_make(key, kta, tgm_hit_idx, max_ver_acc, r, tbp, tbw, psm, tw, th);   /* (--tgver 3: tgm_hit_nlo / lo too) */
    else if (!me) cnt_tgr[tgr_cls(psm)][6]++;
    return r;
}
static void tgm_make(uint64_t key, uint64_t kta, int ti, uint32_t maxv, const BeTex *bt,
                     uint32_t tbp, uint32_t tbw, int psm, int tw, int th)
{
    MK_SYNC();
    memset(tgm_tmp, 0, sizeof tgm_tmp);
    tgm_bad = 0;
    for_pages(tbp, tbw, psm, 0, 0, tw, th, tgm_pg);
    if (tgm_bad) { cnt_tfc[20]++; return; }       /* a page a target owns: the full lookup reads it back */
    TgMemo *e = NULL, *const set = &tgm[tgm_set(key, kta) * TGM_WAYS];
    if (b7_tgver > 0)                              /* (--tgver: an entry of the key kept after a failed check: its slot) */
        for (int i = 0; i < TGM_WAYS; i++) if (set[i].valid && set[i].key == key && set[i].kta == kta) { e = &set[i]; e->valid = 0; cnt_tgm[13]++; break; }
    if (!e) for (int i = 0; i < TGM_WAYS; i++) if (!set[i].valid) { e = &set[i]; break; }
    if (!e) {                                      /* the way unused the longest */
        e = &set[0];
        for (int i = 1; i < TGM_WAYS; i++) if ((int32_t)(set[i].age - e->age) < 0) e = &set[i];
        tgm_drop(e);
        cnt_tgm[8]++;
    }
    cnt_tgr[tgr_cls(psm)][7]++;
    e->age = ++tgm_clock;
    e->valid = 1; e->key = key; e->kta = kta; e->ti = ti; e->maxv = maxv; e->tgen = tgm_sgen[tgm_set(key, kta)];
    e->bt = bt;
    e->nlo = tgm_hit_nlo;
    for (int i = 0; i < tgm_hit_nlo; i++) e->lo[i] = tgm_hit_lo[i];
    memcpy(e->pg, tgm_tmp, sizeof e->pg);
    if (b7_tgver <= 0)                             /* (--tgver: tgm_u stays 0 - no drops by a page) */
        for (int w = 0; w < 8; w++)
            for (uint64_t m = e->pg[w]; m; m &= m - 1) tgm_u[w * 64 + __builtin_ctzll(m)]++;
    cnt_tgm[2]++;
}
static BeTex *tex_get_full_(uint64_t t0, uint64_t texa, int *tw_out, int *th_out)
{
    tl_how = "?"; tl_npg = 0;
    PZ_SCOPE(gputex);
    int psm = (int)((t0 >> 20) & 63), tw = 1 << ((t0 >> 26) & 15), th = 1 << ((t0 >> 30) & 15);
    uint32_t tbp = (uint32_t)(t0 & 0x3FFF), tbw = (uint32_t)((t0 >> 14) & 63);
    if (tw > 1024) tw = 1024;
    if (th > 1024) th = 1024;
    *tw_out = tw; *th_out = th;
    if (gs_b2t_ndef) {                             /* --b2tex: deferred transfers on the pages it samples first (those of a
                                                      page-aligned texture's sampled part: the rest is not read - its
                                                      versions, tags and names there only make a copy look older, and a
                                                      whole decode asks for all of it through gs_mem_need) */
        int qpw, qph;
        psm_page(psm, &qpw, &qph);
        int qgx = (tw + qpw - 1) / qpw, qgy = (th + qph - 1) / qph;
        if ((tbp & 31) == 0 && qgx * qgy <= 512 && (tfr_cols > 0 || tfr_rows > 0)) {
            int x0 = tfr_cols > 0 ? tfr_c0 / qpw * qpw : 0, y0 = tfr_rows > 0 ? tfr_r0 / qph * qph : 0;
            int x1 = tfr_cols > 0 && tfr_cols < tw ? tfr_cols : tw, y1 = tfr_rows > 0 && tfr_rows < th ? tfr_rows : th;
            gs_b2t_need(tbp, tbw, psm, x0, y0, x1 - x0, y1 - y0, 2);
        } else gs_b2t_need(tbp, tbw, psm, 0, 0, tw, th, 2);
    }
    int clutted = psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH;
    uint64_t key = t0 & 0x3FFFFFFFFull;          /* TBP TBW PSM TW TH; a CLUT format's palette is a texture of its own */
    uint64_t kta = (psm == CT24 || psm == CT16 || psm == CT16S) ? texa : 0;
    uint32_t cv = 0;
    TG_CP(1);
    rb_why = "texture";
    rb_key = t0 & 0x3FFFFFFFFull;
    if (b1a_tgwalk0 <= 0) {   /* debug: the textures that make read-backs (first 24 distinct TEX0 values; --tgwalk0 1: not looked for) */
        GZ_SCOPE(tg_dirty);
        static uint64_t seen[24];
        static int nseen;
        dirty_rt_acc = 0;
        for_pages(tbp, tbw, psm, 0, 0, tw, th, find_dirty);
        if (dirty_rt_acc) {
            int k = 0;
            while (k < nseen && seen[k] != (t0 & 0x3FFFFFFFFull)) k++;
            if (k == nseen && nseen < 24) {
                seen[nseen++] = t0 & 0x3FFFFFFFFull;
                Rt *dr = &rts[dirty_rt_acc - 1];
                LOG("GPU texture read-back: TEX0 %016llx (tbp %04x tbw %u psm %d %dx%d) over RT page %03x fbw %u psm %d\n",
                    (unsigned long long)t0, tbp, tbw, psm, tw, th, dr->fbp, dr->fbw, dr->psm);
            }
        }
    }
    /* the GPU drew there: memory first, where the batch samples (the rest stays the target's: a later batch that
       samples it reads it back then, and the texture is decoded again) */
    TG_CP(2);
    { GZ_SCOPE(tg_memrd);
    ff12_gpu_mem_read(tbp, tbw, psm, 0, 0, tfr_cols > 0 && tfr_cols < tw ? tfr_cols : tw,
                      tfr_rows > 0 && tfr_rows < th ? tfr_rows : th); }
    TG_CP(3);
    rb_why = "?";
    max_ver_acc = 0;
    { GZ_SCOPE(tg_ver); for_pages(tbp, tbw, psm, 0, 0, tw, th, acc_max_ver); }
    /* page-aligned: the pages the batch samples (a copy is good when those are up to date) */
    TG_CP(4);
    int ppw, pph;
    psm_page(psm, &ppw, &pph);
    int pgx = (tw + ppw - 1) / ppw, pgy = (th + pph - 1) / pph;
    uint32_t pbwp = (psm == T8 || psm == T4) ? (tbw >> 1 ? tbw >> 1 : 1) : (tbw ? tbw : 1);
    int aligned = (tbp & 31) == 0 && pgx * pgy <= 512;
    int sx0 = 0, sy0 = 0, sx1 = pgx - 1, sy1 = pgy - 1;   /* sampled pages (inclusive) */
    if (aligned && tfr_cols > 0) { sx0 = tfr_c0 / ppw; sx1 = (tfr_cols - 1) / ppw; if (sx1 >= pgx) sx1 = pgx - 1; }
    if (aligned && tfr_rows > 0) { sy0 = tfr_r0 / pph; sy1 = (tfr_rows - 1) / pph; if (sy1 >= pgy) sy1 = pgy - 1; }
    int part = aligned && (sx0 > 0 || sy0 > 0 || sx1 < pgx - 1 || sy1 < pgy - 1);
    if (!aligned) tfr_pm_on = 0;
    if (tfr_pm_on && !part)                        /* (--glyphbatch: a page of the rectangle not sampled: a part too) */
        for (int py = sy0; py <= sy1 && !part; py++)
            for (int qx = sx0; qx <= sx1; qx++) if (!tfr_pg(py * pgx + qx)) { part = 1; break; }
    Tex *e = NULL;
    int ndup = 0;
    static int cand[MAX_TEX];
    int ncand = tix_find(key, kta, cv, cand);
    for (int j = 0; j < ncand; j++) {
        Tex *c = &texs[cand[j]];
        int good = c->stamp >= max_ver_acc;
        if (!good && part && c->pst) {             /* the sampled pages up to date in this copy */
            good = 1;
            for (int py = sy0; py <= sy1 && good; py++)
                for (int qx = sx0; qx <= sx1; qx++)
                    if (tfr_pg(py * pgx + qx) &&
                        page_ver[((tbp >> 5) + (uint32_t)py * pbwp + (uint32_t)qx) & 511] > c->pst[py * pgx + qx]) { good = 0; break; }
        }
        if (good) {
            if (j == 0 && c->stamp >= max_ver_acc) { tgm_hit_idx = cand[j]; tgm_hit_nlo = 0; }   /* (--tgmemo: a plain hit on the first candidate) */
            else if (b7_tgver >= 3 && j <= 4 && c->stamp >= max_ver_acc) {   /* (--tgver 3: on candidate j, the ones before
                                                      it not good by their stamps alone) */
                int ok = 1;
                for (int i = 0; i < j && ok; i++) ok = texs[cand[i]].pst == NULL;
                if (ok) { tgm_hit_idx = cand[j]; tgm_hit_nlo = j; for (int i = 0; i < j; i++) tgm_hit_lo[i] = cand[i]; }
            }
            c->used = ++use_clock; cnt_texhit++; tl_how = c->stamp >= max_ver_acc ? "hit" : "hit-pages";
            if (!c->ctag && c->stamp >= max_ver_acc) { GZ_SCOPE(tg_ctag1); c->ctag = tex_ctag(tbp, tbw, psm, tw, th); }   /* all of it current */
            return c->tex;
        }
        ndup++;
        if (!e || c->used > e->used) e = c;        /* the most recent copy */
    }
    TG_CP(5);
    uint64_t ct;
    uint64_t t5 = ff12_bt_in ? ff12_bt_now() : 0;  /* (--bt, ui6 S0: CP5..6's parts, tg5_sub) */
    #define TG5(k) do { if (ff12_bt_in) { uint64_t t_ = ff12_bt_now(); tg5_sub[k] += t_ - t5; t5 = t_; } } while (0)
    { GZ_SCOPE(tg_ctag); ct = tex_ctag(tbp, tbw, psm, tw, th); }
    TG5(0);
    for (int j = 0; j < ncand; j++) {              /* a copy decoded from what memory holds now */
        Tex *c = &texs[cand[j]];
        if (c->ctag != ct) continue;
        c->stamp = stamp; c->used = ++use_clock;
        if (c->pst) for (int i = 0; i < pgx * pgy; i++) c->pst[i] = stamp;
        cnt_ctag++; px_ctag += (uint64_t)tw * th; tl_how = "ctag";
        return c->tex;
    }
    /* decoded anew: into a copy of its own while there are few (memory may hold one of them again), else over the
       oldest copy, the pages that changed */
    TG5(1);
    if (ndup < 4) e = NULL;
    else {
        for (int j = 0; j < ncand; j++) {
            Tex *c = &texs[cand[j]];
            if (c->used < e->used) e = c;
        }
    }
    uint64_t cid = 0;
    /* --ui6 bit 1 (U2): a lookup of part of a texture with a copy of its own that the page-wise decode below brings up to
       date (the font atlas, every frame): no pool lookup - its content name walks every block of the whole texture,
       and a pooled copy of that content would give the same texels where the batch samples */
    const int u2_nopool = (ff12_ui6_on() & 2) && part && e && aligned && e->tex && tex_owned(e);
    if (u2_nopool) cnt_u6[0]++;
    if (texpool_on() && !u2_nopool) {              /* --texpool: a pooled texture with this content */
        TG5(2);
        { GZ_SCOPE(tg_cid); cid = tex_cid(tbp, tbw, psm, tw, th, kta); }
        TG5(3);
        int i = pool_find(cid, clutted, tw, th);
        TG5(4);
        if (i >= 0) {
            if (!e) {
                if (ntex < MAX_TEX) e = &texs[ntex++];
                else {
                    e = &texs[0];
                    for (int k = 1; k < MAX_TEX; k++) if (texs[k].used < e->used) e = &texs[k];
                }
                tex_drop(e);
                free(e->pst);
                memset(e, 0, sizeof *e);
            }
            free(e->pst);
            e->pst = NULL;
            tex_attach(e, i);
            e->tex0 = key; e->texa = kta; e->clut_ver = cv; e->stamp = stamp; e->used = ++use_clock; e->idx = clutted;
            e->tw = tw; e->th = th; e->ctag = ct; e->ndw = 0; e->direct = 0;
            tix_set(e);
            cnt_pdec_hit++; px_pdec_hit += (uint64_t)tw * th; tl_how = "pool";
            return e->tex;
        }
        cnt_pdec_miss++;
        {   /* why: blocks without a transfer's name, or a content not (or no longer) pooled; FF12_TEXPOOL_LOG=<frame> */
            static uint64_t seen[4096];
            static long long from = -2;
            static int lim = 80;
            if (from == -2) { const char *ev = getenv("FF12_TEXPOOL_LOG"); from = ev ? atoll(ev) : -1; }
            int was = seen[cid & 4095] == cid;
            if (cid_unnamed) cnt_pmiss_unnamed++; else if (was) cnt_pmiss_gone++; else cnt_pmiss_first++;
            if (from >= 0 && (long long)hle_frame >= from && lim > 0) {
                lim--;
                LOG("TEXPOOL f%llu miss: TEX0 %09llx tbp %04x tbw %u psm %d %dx%d: %d blocks without a name%s, %d copies\n",
                    (unsigned long long)hle_frame, (unsigned long long)key, tbp, tbw, psm, tw, th, cid_unnamed,
                    was ? " (named so before)" : " (new name)", ndup);
            }
            seen[cid & 4095] = cid;
        }
    }
    TG5(5);
    ff12_gpu_flush();                              /* the texture object changes: queued draws first */
    TG5(6);
    int lst = 0;
    const uint8_t *lin = (psm == T8 || psm == T4 || psm == CT32) ? gs_pending_rect(tbp, tbw, psm, tw, th, &lst) : NULL;
    TG5(7);
    #undef TG5
    if (lin && u2_nopool && texpool_on()) { cid = tex_cid(tbp, tbw, psm, tw, th, kta); cnt_u6[1]++; }   /* (--ui6 bit 1: its name after all) */
    if (lin) {                                     /* --lazyrd: decoded from the transfer, nothing swizzled */
        cnt_texdec++; px_texdec += (uint64_t)tw * th; cnt_texlin++; tl_how = "lazyrd";
        GSP_ADD(texdec, 1); GSP_ADD(texdec_px, (uint64_t)tw * th);
        hist_add(hdec, t0 & 0x3FFFFFFFFull, (uint64_t)tw * th);
        if (!e) {
            if (ntex < MAX_TEX) e = &texs[ntex++];
            else {
                e = &texs[0];
                for (int k = 1; k < MAX_TEX; k++) if (texs[k].used < e->used) e = &texs[k];
            }
            tex_drop(e);
            free(e->pst);
            memset(e, 0, sizeof *e);
        } else if (e->idx != clutted || e->tw != tw || e->th != th) {
            tex_drop(e);
        }
        free(e->pst);
        e->pst = NULL;
        e->tex0 = key; e->texa = kta; e->clut_ver = cv; e->stamp = stamp; e->used = ++use_clock; e->idx = clutted;
        e->tw = tw; e->th = th; e->ctag = ct; e->ndw = 0;
        tix_set(e);
        uint32_t *px = dec_buf((size_t)tw * th * 4);
        if (px) {
            if (psm == T8) for (int y = 0; y < th; y++) memcpy((uint8_t *)px + (size_t)y * tw, lin + (size_t)y * lst, (size_t)tw);
            else if (psm == T4) {
                uint8_t *o = (uint8_t *)px;
                for (int y = 0; y < th; y++)
                    for (int x = 0; x < tw; x++) {
                        size_t i = (size_t)y * lst + x;
                        o[(size_t)y * tw + x] = (uint8_t)((lin[i >> 1] >> ((i & 1) * 4)) & 15);
                    }
            } else for (int y = 0; y < th; y++) memcpy(px + (size_t)y * tw, lin + (size_t)y * lst * 4, (size_t)tw * 4);
            if (cid) tex_fresh(e, clutted, tw, th);
            if (e->tex) be_tex_write(e->tex, 0, 0, tw, th, px);
            else e->tex = be_tex_new(tw, th, clutted ? BE_L8 : BE_RGBA8, px);
            if (e->pi) pool_name(e->pi - 1, cid);
        }
        if (!e->tex) { e->tex0 = TEX_NONE; tix_set(e); }
        return e->tex;
    }
    TG_CP(6);
    gs_need_why = 1;
    const int need_part = e && part;               /* (only the page-wise decode below may stop at the sampled part) */
    /* --fontcache 2: the sampled pages whose version moved, before anything is put into memory: their pending
       transfers' signature (fc2_ok, fc2_sig), and whether that is the signature of the snapshot the texture page holds
       (fc2_skip: nothing to put into memory, compare or decode there); the other pages go into memory one by one.
       By the texture's page (i), not GS page: a texture wider than its buffer has a GS page at two places */
    static GsSig fc2_sig[512];
    static uint8_t fc2_ok[512], fc2_skip[512];
    static uint8_t fcn_skip[512], fcn_would[512];  /* --fcname: kept by the page's name / (2) would be */
    const int fcn = fcn_on();
    const int fc2 = need_part && fc2_on() && aligned && e->tex && tex_owned(e) && e->pst && e->npst == pgx * pgy &&
                    pgx * pgy <= 512;
    /* --texsnap: each changed page's whole pending sequence (before it goes into memory), by texture page */
    static GsTs ts_cur[64];
    static int16_t ts_slot[512];
    static uint8_t ts_skip[512], ts_would[512];
    static int ts_init, ts_nslot;
    if (!ts_init) { memset(ts_slot, -1, sizeof ts_slot); ts_init = 1; }
    for (int k = 0; k < 512 && ts_nslot; k++) ts_slot[k] = -1;   /* (a previous call's) */
    ts_nslot = 0;
    const int tson = fc2 && ts_on();
    if (fc2) {
        const uint32_t *ser = e->pst + pgx * pgy;
        for (int py = sy0; py <= sy1; py++)
            for (int qx = sx0; qx <= sx1; qx++) {
                int p = (int)(((tbp >> 5) + (uint32_t)py * pbwp + (uint32_t)qx) & 511), i = py * pgx + qx;
                fc2_ok[i] = fc2_skip[i] = 0;
                ts_skip[i] = ts_would[i] = 0;
                fcn_skip[i] = fcn_would[i] = 0;
                if (!tfr_pg(i)) continue;              /* (--glyphbatch: a page no draw samples) */
                if (fcn && page_ver[p] > e->pst[i] && ser[i] && ser[i] == fc_ser[p]) {   /* --fcname */
                    uint64_t tn0 = ff12_bt_in ? ff12_bt_now() : 0;
                    if (fc_pns[p] != fc_ser[p]) cnt_fcn[4]++;
                    else if (pg_name(p) != fc_pnm[p]) {
                        cnt_fcn[3]++;
#ifndef HLE_VITA
                        static long long lf = -2, lt; static int lim = 60;   /* debug (host): FF12_FCNLOG=<from>:<frames> */
                        if (lf == -2) { const char *ev = getenv("FF12_FCNLOG"); lf = ev ? atoll(ev) : -1; lt = ev && strchr(ev, ':') ? atoll(strchr(ev, ':') + 1) : 1; }
                        if (lf >= 0 && (long long)hle_frame >= lf && (long long)hle_frame < lf + lt && lim > 0) {
                            lim--;
                            extern uint64_t fcn_dbg_names[512][32];
                            char bl[200]; int o = 0; bl[0] = 0;
                            for (int b = 0; b < 32 && o < 180; b++) {
                                uint64_t t = bt_eff((uint32_t)p * 32 + (uint32_t)b);
                                if (t != fcn_dbg_names[p][b]) o += snprintf(bl + o, sizeof bl - o, " %d%s", b, t >> 63 ? "u" : "");
                            }
                            LOG("FCNLOG f%llu TEX0 %09llx page %d,%d = %03x: name differs; blocks changed:%s\n", (unsigned long long)hle_frame,
                                (unsigned long long)key, i % pgx, i / pgx, p, bl);
                        }
#endif
                    }
                    else {
                        cnt_fcn[0]++;
                        if (ff12_fcname == 2) fcn_would[i] = 1;
                        else { fc2_skip[i] = 1; fcn_skip[i] = 1; }
                    }
                    if (ff12_bt_in) tg_sub[3] += ff12_bt_now() - tn0;
                    if (fcn_skip[i]) continue;
                }
                uint64_t ts0 = ff12_bt_in ? ff12_bt_now() : 0;
                if (page_ver[p] > e->pst[i]) {
                    GZ_SCOPE(tg_sig);
                    fc2_ok[i] = (uint8_t)gs_page_sig(tbp, tbw, psm, p, &fc2_sig[i]);
                    fc2_skip[i] = fc2_ok[i] && ser[i] && ser[i] == fc_ser[p] && fc_sig_eq(&fc2_sig[i], &fc_sig[p]);
                }
                if (ff12_bt_in) { uint64_t t = ff12_bt_now(); tg_sub[0] += t - ts0; ts0 = t; }
                if (tson && page_ver[p] > e->pst[i] && !fc2_skip[i] && ts_nslot < 64) {   /* --texsnap */
                    GZ_SCOPE(tg_ts);
                    GsTs *c = &ts_cur[ts_nslot];
                    if (gs_ts_sig(p, c)) {
                        ts_slot[i] = (int16_t)ts_nslot++;
                        if (!ts_snap[p] || ts_ser[p] != fc_ser[p] || !ser[i] || ser[i] != fc_ser[p]) cnt_ts[2]++;
                        else if (!ts_eq(c, ts_snap[p])) {
                            cnt_ts[3]++;
#ifndef HLE_VITA
                            static long long lf = -2;   /* debug (host): FF12_TSLOG=<frame>: that frame's differing sequences */
                            if (lf == -2) { const char *ev = getenv("FF12_TSLOG"); lf = ev ? atoll(ev) : -1; }
                            if (lf >= 0 && (long long)hle_frame == lf) {
                                const GsTs *q[2] = {ts_snap[p], c};
                                for (int w = 0; w < 2; w++) {
                                    LOG("TSLOG f%llu page %03x %s: %d\n", (unsigned long long)hle_frame, p, w ? "now" : "snap", q[w]->n);
                                    for (int j = 0; j < q[w]->n; j++)
                                        LOG("TSLOG    bb %016llx pos %llx rg %llx len %u ver %u ref %p data %p\n",
                                            (unsigned long long)q[w]->e[j].bb, (unsigned long long)q[w]->e[j].pos,
                                            (unsigned long long)q[w]->e[j].rg, q[w]->e[j].len, q[w]->e[j].ver, q[w]->e[j].ref,
                                            (const void *)q[w]->e[j].data);
                                }
                            }
#endif
                        }
                        else {
                            if (ff12_rbd_live)     /* (--rbdefer: owed words there first, as gs_mem_need does) */
                                ff12_gpu_rbd_need(tbp, tbw, psm, qx * ppw, py * pph, ppw, pph, 1);
                            if (memcmp(fc_snap[p], gs_mem + (size_t)p * 2048, 8192)) cnt_ts[4]++;
                            else if (ff12_texsnap == 2) ts_would[i] = 1;
                            else {                 /* memory after the sequence = the snapshot: nothing to put in */
                                gs_ts_settle(p);
                                fc2_skip[i] = 1; ts_skip[i] = 1;
                                cnt_ts[0]++;
                            }
                        }
                    }
                }
                if (ff12_bt_in) { uint64_t t = ff12_bt_now(); tg_sub[1] += t - ts0; ts0 = t; }
                if (!fc2_skip[i]) {                /* (all of the GS page: fc_sig_set needs all of it current) */
                    extern uint64_t gs_need_bytes[10];
                    uint64_t nb0 = gs_need_bytes[1];
                    gs_mem_need(tbp, tbw, psm, qx * ppw, py * pph, ppw, pph);
                    if (ff12_bt_in) { tg_sub[2] += ff12_bt_now() - ts0; tg_subn[2] += gs_need_bytes[1] - nb0; }
                }
            }
    } else if (need_part && tfr_pm_on) {           /* (--glyphbatch: the sampled pages, one by one) */
        for (int py = sy0; py <= sy1; py++)
            for (int qx = sx0; qx <= sx1; qx++)
                if (tfr_pg(py * pgx + qx)) gs_mem_need(tbp, tbw, psm, qx * ppw, py * pph, ppw, pph);
    } else if (need_part)                          /* pending transfers there go into memory now (the sampled part) */
        gs_mem_need(tbp, tbw, psm, sx0 * ppw, sy0 * pph, (sx1 + 1 - sx0) * ppw, (sy1 + 1 - sy0) * pph);
    else gs_mem_need(tbp, tbw, psm, 0, 0, tw, th);
    TG_CP(7);
    gs_need_why = 0;
    if (e && aligned && e->tex && tex_owned(e)) {   /* known texture, page-aligned: only the (sampled) pages that changed */
        int pw = ppw, ph = pph;
        uint32_t bwp = pbwp;
        const int fc = fc_on();
        if (!e->pst && (e->pst = malloc((size_t)pgx * pgy * (fc ? 2 : 1) * sizeof *e->pst)) != NULL) {
            for (int i = 0; i < pgx * pgy; i++) e->pst[i] = e->stamp;
            e->npst = fc ? pgx * pgy : 0;          /* --fontcache: each page's snapshot serial after the stamps */
            if (fc) memset(e->pst + pgx * pgy, 0, (size_t)pgx * pgy * sizeof *e->pst);
        }
        uint32_t *px = e->pst ? dec_buf((size_t)pw * ph * 4) : NULL;
        if (px) {
            uint32_t *ser = e->npst == pgx * pgy ? e->pst + pgx * pgy : NULL;
            for (int py = sy0; py <= sy1; py++)
                for (int qx = sx0; qx <= sx1; qx++) {
                    int p = (int)(((tbp >> 5) + (uint32_t)py * bwp + (uint32_t)qx) & 511);
                    if (!tfr_pg(py * pgx + qx)) continue;   /* (--glyphbatch: a page no draw samples) */
                    if (page_ver[p] <= e->pst[py * pgx + qx]) continue;
                    e->pst[py * pgx + qx] = stamp;
                    fc_watch[p] = 1;
                    if (fc_log_on()) {
                        fc_log_lim--;
                        LOG("FONTLOG f%llu page decode TEX0 %09llx page %d,%d = %03x: serial %u now %u, memory %s\n",
                            (unsigned long long)hle_frame, (unsigned long long)key, qx, py, p, ser ? ser[py * pgx + qx] : 0,
                            fc_ser[p], fc_snap[p] ? (memcmp(fc_snap[p], gs_mem + (size_t)p * 2048, 8192) ? "differs" : "same")
                                                  : "no snapshot");
                    }
                    /* --fontcache 2: the pending transfers make the snapshot's page again (not put into memory) */
                    if (fc2 && fc2_skip[py * pgx + qx]) {
                        if (fcn_skip[py * pgx + qx]) {}
                        else if (!ts_skip[py * pgx + qx]) cnt_fc_sig++;
                        if (fcn && !fcn_skip[py * pgx + qx]) fcn_note(p);   /* (--fcname: proved the snapshot) */
                        if (fcn_would[py * pgx + qx]) cnt_fcn[1]++;
                        px_fc_sig += (uint64_t)(pw < tw - qx * pw ? pw : tw - qx * pw) * (ph < th - py * ph ? ph : th - py * ph);
                        e->ndw = 0;
                        continue;
                    }
                    if (fc2) cnt_fc_signo++;
                    /* --fontcache: memory's page byte for byte as when this page of the texture was last decoded (its
                       snapshot unchanged since): the same texels, nothing to decode or write */
                    int same;
                    { GZ_SCOPE(tg_cmp); same = ser && ser[py * pgx + qx] && ser[py * pgx + qx] == fc_ser[p] &&
                                               !memcmp(fc_snap[p], gs_mem + (size_t)p * 2048, 8192); }
                    if (same) {
                        cnt_fc_same++;
                        if (tson) {                /* --texsnap: the snapshot = memory after this sequence */
                            int sl = ts_slot[py * pgx + qx];
                            if (ts_would[py * pgx + qx]) cnt_ts[5]++;
                            if (sl >= 0) ts_record(p, &ts_cur[sl], fc_ser[p]);
                            else ts_clear(p);
                        }
                        px_fc_same += (uint64_t)(pw < tw - qx * pw ? pw : tw - qx * pw) * (ph < th - py * ph ? ph : th - py * ph);
                        e->ndw = 0;
                        if (fc2 && fc2_ok[py * pgx + qx]) fc_sig_set(p, &fc2_sig[py * pgx + qx]);   /* (memory = the snapshot = their page) */
                        if (fc2 && fcn) { fcn_note(p); if (fcn_would[py * pgx + qx]) cnt_fcn[1]++; }   /* (--fcname) */
                        continue;
                    }
                    GZ_SCOPE(tg_dec);
                    int rw = pw < tw - qx * pw ? pw : tw - qx * pw, rh = ph < th - py * ph ? ph : th - py * ph;
                    if (e->idx) {
                        gs_decode_index(psm, tbp, tbw, qx * pw, py * ph, rw, rh, (uint8_t *)px, rw);
                    } else {
                        gs_decode_rgba(psm, tbp, tbw, qx * pw, py * ph, rw, rh, texa, px, rw);
                    }
                    be_tex_write(e->tex, qx * pw, py * ph, rw, rh, px);
                    e->ndw = 0;
                    cnt_texdec++; px_texdec += (uint64_t)rw * rh; tl_npg++;
                    if (ff12_gspbe & 2) { GSP_ADD(pgdec_n, 1); GSP_ADD(pgdec_px, (uint64_t)rw * rh); }   /* (--gspbe 2) */
                    GSP_ADD(texdec, 1); GSP_ADD(texdec_px, (uint64_t)rw * rh);
                    hist_add(hdec, (t0 & 0x3FFFFFFFFull) | (1ull << 63), (uint64_t)rw * rh);
                    if (fc2 && fcn_would[py * pgx + qx] && cnt_fcn[2]++ < 20)   /* --fcname 2: the name said the same */
                        LOG("FCNAME f%llu BAD: TEX0 %09llx page %d,%d = %03x kept by its name but decoded anew\n",
                            (unsigned long long)hle_frame, (unsigned long long)key, qx, py, p);
                    if (ser) ser[py * pgx + qx] = fc_take(p);
                    if (fc2 && fcn && ser && ser[py * pgx + qx]) fcn_note(p);   /* (--fcname: memory = the new snapshot) */
                    if (tson) {                    /* --texsnap: the new snapshot = memory after this sequence */
                        int sl = ts_slot[py * pgx + qx];
                        if (ts_would[py * pgx + qx]) {
                            cnt_ts[6]++;
                            static int lim = 20;
                            if (lim > 0) { lim--; LOG("TEXSNAP f%llu BAD: TEX0 %09llx page %03x would have been kept but decodes anew\n",
                                                      (unsigned long long)hle_frame, (unsigned long long)key, p); }
                        }
                        if (sl >= 0 && ser) ts_record(p, &ts_cur[sl], ser[py * pgx + qx]);
                        else ts_clear(p);
                    }
                    if (fc2 && fc2_ok[py * pgx + qx] && ser && ser[py * pgx + qx]) fc_sig_set(p, &fc2_sig[py * pgx + qx]);   /* (the snapshot: their page) */
                }
            tl_how = part ? "pages-part" : "pages";
            if (!part) e->stamp = stamp;           /* all of it is current (else the pages' stamps tell) */
            e->used = ++use_clock;
            e->ctag = part ? 0 : ct;
            if (e->pi) pool_name(e->pi - 1, part ? 0 : cid);
            return e->tex;
        }
    }
    if (need_part) {                               /* decoded whole (a shared pooled texture, no page stamps): all of
                                                      it from memory, pending transfers outside the sampled part too */
        gs_need_why = 1;
        gs_mem_need(tbp, tbw, psm, 0, 0, tw, th);
        gs_need_why = 0;
    }
    cnt_texdec++; px_texdec += (uint64_t)tw * th; tl_how = "whole";
    GSP_ADD(texdec, 1); GSP_ADD(texdec_px, (uint64_t)tw * th);
    hist_add(hdec, t0 & 0x3FFFFFFFFull, (uint64_t)tw * th);
    if (!e) {
        if (ntex < MAX_TEX) e = &texs[ntex++];
        else {
            e = &texs[0];
            for (int k = 1; k < MAX_TEX; k++) if (texs[k].used < e->used) e = &texs[k];
        }
        tex_drop(e);
        free(e->pst);
        memset(e, 0, sizeof *e);
    } else if (e->idx != clutted || e->tw != tw || e->th != th) {   /* the same key: same size and format */
        tex_drop(e);
    }
    free(e->pst);                                  /* decoded whole below: one stamp for all */
    e->pst = NULL;
    e->tex0 = key; e->texa = kta; e->clut_ver = cv; e->stamp = stamp; e->used = ++use_clock; e->idx = clutted;
    e->tw = tw; e->th = th; e->ctag = ct; e->ndw = 0;
    tix_set(e);
    uint32_t *px = dec_buf((size_t)tw * th * 4);
    if (px) {
        if (clutted) gs_decode_index(psm, tbp, tbw, 0, 0, tw, th, (uint8_t *)px, tw);
        else gs_decode_rgba(psm, tbp, tbw, 0, 0, tw, th, texa, px, tw);
        if (texpool_on()) tex_fresh(e, clutted, tw, th);
        if (e->tex) be_tex_write(e->tex, 0, 0, tw, th, px);
        else e->tex = be_tex_new(tw, th, clutted ? BE_L8 : BE_RGBA8, px);
        if (e->pi) pool_name(e->pi - 1, cid);
    }
    if (!e->tex) { e->tex0 = TEX_NONE; tix_set(e); }
    return e->tex;
}

/* a CT32 / CT24 texture that lies in a render target's area with its width: that target's texture and the offset */
static Rt *tex_from_rt_(uint64_t t0, int *offx, int *offy, const char **why);
static float tfr_dbg[4];                           /* debug (TFRLOG): its s and t extents, CLAMP, vertices */
static uint64_t tfr_clamp;
static int tfr_n;
/* debug: FF12_TFRLOG=<first frame>: why a CT32/CT24 texture is not taken from a target (first 40) */
static Rt *tex_from_rt(uint64_t t0, int *offx, int *offy)
{ MK_SYNC();
    const char *why = "";
    Rt *r = tex_from_rt_(t0, offx, offy, &why);
    static int lim = -1;
    static uint64_t from;
    if (lim < 0) { const char *e = getenv("FF12_TFRLOG"); lim = e ? 40 : 0; from = e ? strtoull(e, NULL, 0) : 0; }
    if (!r && *why && lim > 0 && hle_frame >= from) {
        uint32_t pg = (uint32_t)(t0 & 0x3FFF) >> 5;
        lim--;
        LOG("TFRLOG f%llu: TEX0 %09llx not from a target: %s (page %03x owner rt%d), sampled %dx%d (s %g..%g t %g..%g CLAMP %llx, %d verts)\n",
            (unsigned long long)hle_frame, (unsigned long long)(t0 & 0x3FFFFFFFFull), why, pg & 511, page_rt[pg & 511] - 1,
            tfr_cols, tfr_rows, (double)tfr_dbg[0], (double)tfr_dbg[1], (double)tfr_dbg[2], (double)tfr_dbg[3],
            (unsigned long long)tfr_clamp, tfr_n);
        if (lim == 39 || lim == 20)
            for (int k = 0; k < nrt; k++)
                LOG("    rt%d page %03x fbw %u psm %d %dx%d\n", k, rts[k].fbp, rts[k].fbw, rts[k].psm, rts[k].w, rts[k].h);
        if (lim == 39 || lim == 20) {               /* the owners of the pages from the texture's base on (rt index, . = memory) */
            char line[16 * 9 + 1];
            for (int row = 0; row < 16; row++) {
                int o = 0;
                for (int c = 0; c < 16; c++) {
                    int q = page_rt[(pg + (uint32_t)(row * 16 + c)) & 511] - 1;
                    o += snprintf(line + o, sizeof line - (size_t)o, "%c", q < 0 ? '.' : (char)('0' + q));
                }
                LOG("    pages %03x: %s\n", (pg + (uint32_t)row * 16) & 511, line);
            }
        }
    }
    return r;
}
static Rt *tex_from_rt_(uint64_t t0, int *offx, int *offy, const char **why)
{ MK_SYNC();
    int psm = (int)((t0 >> 20) & 63);
    uint32_t tbp = (uint32_t)(t0 & 0x3FFF), tbw = (uint32_t)((t0 >> 14) & 63);
    tfc_path = 3;
    if ((psm != CT32 && psm != CT24) || (tbp & 31)) return NULL;
    uint32_t pg = tbp >> 5;
    Rt *r = NULL;
    int found = 0;                                 /* memory owns the first page: a target of that width over it */
    if (page_rt[pg & 511]) r = &rts[page_rt[pg & 511] - 1];
    else
        for (int k = 0; k < nrt && !r; k++)
            if (rts[k].fbw == tbw && pg >= rts[k].fbp && pg < rts[k].fbp + rts[k].fbw * (uint32_t)(rts[k].h / 32))
                r = &rts[k], found = 1;
    if (!r || r->fbw != tbw || (r->psm != CT32 && r->psm != CT24) || pg < r->fbp) {
        *why = !r ? "" : r->fbw != tbw ? "the page's target has another width" : pg < r->fbp ? "below the target"
                                                                                  : "the target's format";
        tfc_path = r ? 5 : 4;
        return NULL;
    }
    uint32_t rel = pg - r->fbp;
    *offx = (int)(rel % r->fbw) * 64;
    *offy = (int)(rel / r->fbw) * 32;
    if (*offy >= r->h) { *why = "below the target's height"; tfc_path = 5; return NULL; }
    if (rtc_on()) {                                /* --rtcover: the rows sampled (as below: tfr_rows, else declared) */
        int th0 = 1 << ((t0 >> 30) & 15);
        if (tfr_rows > 0 && th0 > tfr_rows) th0 = tfr_rows;
        rtup_by = 4; rt_cover(r, *offy + th0); rtup_by = 5;
    }
    if (!found) { tfc_path = 6; return r; }        /* the target drew the first page: as before, no further checks */
    /* the texture's part inside the target (FF12 declares 1024 x 1024 over its frame buffers): every page this
       target's, or memory's (the target takes memory's newer pages first) */
    int tw = 1 << ((t0 >> 26) & 15), th = 1 << ((t0 >> 30) & 15);
    if (tfr_cols > 0 && tw > tfr_cols) tw = tfr_cols;   /* only what the batch samples (FF12 double-buffers 512 x 448 */
    if (tfr_rows > 0 && th > tfr_rows) th = tfr_rows;   /* frames and samples one as 512 x 512) */
    if (tw > r->w - *offx) tw = r->w - *offx;
    if (th > r->h - *offy) th = r->h - *offy;
    other_rt = (int)(r - rts) + 1;
    dirty_rt_acc = 0;
    for_pages(tbp, tbw, psm, 0, 0, tw, th, find_other);
    if (dirty_rt_acc) { *why = "another target's pages inside"; tfc_path = 5; return NULL; }
    max_ver_acc = 0;
    rt_b2t(r), rt_pages(r, acc_max_ver);
    tfc_path = 7;
    if (max_ver_acc > r->synced) { rtup_by = 4; rt_upload(r, 0); tfc_path = 8; }
    return r;
}

/* ------------------------------------------------------------------ batches */
typedef struct {                                   /* everything a draw's look depends on */
    uint64_t frame, zbuf, test, alpha, tex0, clamp, scissor, texa, fba, pabe, colclamp;
    uint32_t prim_bits, clut_ver;                  /* TME FST ABE (+ IIP handled per vertex) */
    uint32_t ntex, kpad;                           /* --cenvn (kind 3): the native texture (id + 1; | CENV_NTEX_CHECK);
                                                      kpad: --texfilt's TEX1 class (ff12_tf_class; 0 when off) */
    uint32_t fogc, fogf;                           /* --fog, a draw with FGE (prim_bits 32): FOGCOL's RGB, the FOG register */
} Key;
#define BATCH_V 6144
/* --pinkfb (ff12_loudfb.h): the batch's marked state. The draws now arriving (ff12_pink_cur: set by the VIF1 / GS thread
   for the record being handled) end the batch when they differ from it, so one batch is all marked or all not; the
   flush gives the BeDraw's pink. FF12_PINK_BATCH marks the next flush alone. Off: PK_SYNC is a load and a branch */
static uint8_t pk_bat;
static void pk_sync_(void) { uint8_t c = ff12_pink_cur; if (c != pk_bat) { ff12_gpu_flush(); pk_bat = c; } }
#define PK_SYNC() do { if (ff12_pinkfb) pk_sync_(); } while (0)
static uint64_t pk_cnt[2];                         /* batches marked: by FF12_PINK_BATCH, by the record's mark (pk_bat) */
static void pk_note(const BeDraw *d, int fl, int bat)
{
    pk_cnt[0] += (uint64_t)fl; pk_cnt[1] += (uint64_t)bat;
    static int lim = 40;
    if (d->pink && lim > 0) { lim--; LOG("PINKFB f%llu: a batch drawn marked (%s)\n", (unsigned long long)hle_frame, fl ? "GPU layer: FF12_PINK_BATCH" : "VIF1 side / transfer mark"); }
}
/* --fxp (lane FXP, ff12_fxp.h): the batch's VU1 particle class, kept as --pinkfb keeps its mark - the draws now arriving
   (ff12_fxp_cur) end the batch when their class differs, the flush gives BeDraw.fxp. Off: a load and a branch */
#ifdef HLE_VITA
int ff12_fxp = 770;   /* 2026-12-05: 770 (FXP2 wider lean, with --ustq 18: Undying +2.4; user "indistinguishable"). Was: */   /* Vita default (lane FXP 2026-12-02: fan particle class lean; g9 effects 64.0 -> 79.6, g2 f12525 93.2 -> 97.9; user QA "fans indistinguishable") */
#else
int ff12_fxp;
#endif
int ff12_fxpdbg;
volatile uint8_t ff12_fxp_v, ff12_fxp_cur;
static uint8_t fx_bat;
static void fx_sync_(void) { uint8_t c = ff12_fxp_cur; if (c != fx_bat) { ff12_gpu_flush(); fx_bat = c; } }
#define FX_SYNC() do { if (__builtin_expect(ff12_fxp, 0)) fx_sync_(); } while (0)
#define FX_D(d) do { (d).fxp = fx_bat; } while (0)
#define PK_D(d) do { if (ff12_pinkfb) { int fl_ = ff12_pink_fl, bat_ = (ff12_pinkfb & (PK_ORIG | PK_TEST)) ? pk_bat : 0; (d).pink = bat_ | fl_; ff12_pink_fl = 0; pk_note(&(d), fl_, bat_); } } while (0)
/* the batch's vertices: in the back-end's memory (be_batch_mem: written in place, drawn without a copy), or here
   (bv_own, nvb_own: the back-end copies them; debug FF12_BATCHMEM=0). Written only: read back as little as possible
   (on the Vita it is uncached memory) */
#define BATCH_ROOM (2 * BATCH_V)                   /* a batch's room: runs (sb_split) of up to BATCH_V indices each */
static Vtx bv_own[BATCH_ROOM], *bv = bv_own;
static int nbv, bv_placed;
static int bk_hud;                                 /* (--hudcut 3 / 4) the batch began with an H draw (ff12_ui.c) */
/* the batch's triangles as indices into bv (BATCH_V of them at most: as many triangles a batch as before); bseq: they
   are 0, 1, 2, ... (each triangle its own three vertices), else strips and fans share vertices */
static uint16_t bi[BATCH_ROOM];
/* a two-pass batch's runs: where a primitive after a soft boundary overlaps those before it, the batch is not drawn
   then (as before) but goes on in a new run; each run is drawn with both passes before the next (the same draws as
   flushes there, without a flush's work). sg_end[k]: run k's last index + 1, sg_box[k]: its box (pages marked drawn);
   sg_nbi: the current run's first index (a run holds BATCH_V indices at most, as a batch did). Debug: FF12_SBRUNS=0
   flushes there (as before) */
#define MAX_RUN 64
static int sg_n, sg_nbi, sg_end[MAX_RUN];
static float sg_box[MAX_RUN][4];
static int nbi, bseq = 1;
static uint64_t cnt_nrun;                          /* --clutrun / --keynorm: native runs at soft boundaries */
static uint64_t cnt_ksoft;                         /* --keynorm: soft boundaries at raw key changes */
static uint64_t cnt_bv, cnt_bi;                    /* GS vertices / indices drawn */
/* a native batch (the native vertex shader; one at a time, never beside GS vertices): vertices, triangle indices,
   their uniforms, the S/Q T/Q extents (the texels sampled) */
static VtxN nvb_own[BATCH_V], *nvb = nvb_own;      /* the same memory as bv when placed (never both in use) */
static uint16_t nib[3 * BATCH_V];
static int nnv, nni;
static BeNative nun;
static float ns0 = 1e30f, ns1 = -1e30f, nt0 = 1e30f, nt1 = -1e30f;
static uint32_t nnp_cls, nnp_calls;                /* (--npart 1024: the queued kind-1 batch's frame-sampling class, its calls) */
static int nkind = 1;                              /* the native batch's shader: 1 render mode 1's, 2 render mode 2's,
                                                      3 render mode 1's from --cenv's cached meshes (nib32), 4 the
                                                      characters from --cchar's arena (nib32, sub-draws ccs), 6 the
                                                      water surface (--wgpu: nwat's uniforms, vs_water) */
static BeWater nwat;
#define WSUB_MAX BE_WSUB_MAX                       /* --wg2 1: a kind-7 batch's sub-draws (one a water call) at most */
static BeWaterSub *nws;                            /* (heap, made when --wg2 1 is on) */
static int nnws;
static BeS7Sub *nss;                               /* --sv7 1: a kind-8 batch's sub-draws (heap, made when it is on) */
#define FU_MAXC 1024                               /* --mflush 16: a kind-9 batch's calls at most */
static int fu_end[FU_MAXC], nnfu;                  /* each call's last index + 1 (the host twin's two passes a call) */
static uint64_t cnt_fu[3];                         /* calls, batches drawn, vertices */
/* --mflush 128 (lane MFUSE2): the queued kind-9 batch takes two textures (fu_two): pass 2's TEX0 and both palette rows
   (rows of the --clutatlas atlas, fixed for the batch: each texture is sampled through a P8 view of its row) */
static int fu_two, fu_r1, fu_r2;
static uint64_t fu_tb;
static uint64_t cnt_fu2[8];                        /* calls, batches drawn, refused (no row), rows lost before the draw,
                                                      texture 2 not found, joins (calls into an open batch), texture 2 not its
                                                      declared size, palette lookups */
static int nnss;
/* --cchar (ff12_cchar.h): the character arena (be_char_mem), each chunk's triangles as absolute arena vertex numbers;
   a kind-4 batch: its indices in nib32, its sub-draws (a chunk's pass each: index range, palette, skin) */
typedef struct { uint32_t ni; uint32_t *idx, *gi; } CcMeshG;   /* gi: --charbatch 1, the same indices in the character
                                                      memory's index part (NULL: no room there) */
static CcMeshG cc_mesh[CCHAR_MAX_ID];
static uint8_t *cc_base;
static size_t cc_bytes;
/* --charbatch N (agent charbatch; ff12_gpu_be.h BeCharSub.gi, the sceGxm back-end's own uniform blocks): 1 each chunk's
   indices also written once into the character memory after the vertices (cc_ibytes, filled from the bottom, emptied
   at the arena's reset as the vertices are), and the sub-draws drawn from there - no copy of a batch's indices into
   nib32 and then into the GPU's ring each draw; 0 the copies (the A/B switch) */
int ff12_charbatch = FF12_DEF_CHARBATCH;
int ff12_envbatch = FF12_DEF_ENVBATCH;
static size_t cc_ibytes, cc_itop;
static uint64_t cnt_cc_gi, cnt_cc_noroom;
#define CC_SUB 256
static BeCharSub ccs[CC_SUB];
static float ccs_pal[CC_SUB * BE_CHAR_PALAVG * 16];   /* (room checked per record) */
static int nccs, nccs_pal, nbi_char;                /* (nbi_char: the batch's sub-draw indices, nib32's or not) */
/* CH2a --chdirect 4 (lane CH): the queued kind-4 batch as runs of records - a record whose key differs from the last
   run's only in its named texture (TEX0, CLAMP, TEXA, the texture id, CLUT version, filter class) or whose uniforms
   differ is a new run of the batch instead of a flush; the batch's state is resolved once at its flush and each later
   run's BeDraw is that state with its texture part made as the full flush makes it for a named texture (ch2_tex);
   each run is drawn with its own uniforms and sub-draws, in order. Only while no GS-side work comes between
   (ff12_gs_ev), both keys textured by a named texture or both untextured */
#define CHR_MAX 64
typedef struct { Key key; BeNative2 u; int sub0; } ChRun;
static ChRun chr[CHR_MAX];
static int chr_n;                                  /* runs in the queued kind-4 batch (0/1: none of its own) */
static uint32_t chr_ev;
static uint64_t cnt_cc_def, cnt_cc_reset, cnt_cc_rec, cnt_cc_sub, cnt_cc_miss, cnt_cc_full, cnt_cc_flush;
/* --cenv (ff12_cenv.h): the environment's cached meshes - their vertices in the back-end's static arena (be_static_mem),
   their triangles' indices here (absolute arena vertex numbers, per batch); a kind-3 batch's indices go to nib32 */
static uint32_t nib32[3 * BATCH_V];
typedef struct { uint32_t nb; uint32_t (*rng)[2]; uint32_t *idx; uint8_t (*arng)[2]; float (*box)[8];
                 int wok; uint8_t wa[2]; float wbox[8];
                 int pok; uint32_t pb0, pnb; uint8_t pa[2]; float pbox[8]; uint8_t qn1; } CsMesh;   /* (qn1: --ustq, a vertex
                                                      with Q != 1.0) */   /* (--partbox: pa / pbox = the aggregate
                                                      over batches pb0 .. pb0 + pnb - 1, the last part-mesh ref's) */
static uint64_t cnt_pbox[3];                       /* --partbox: part-mesh refs from the memo, aggregates made, (2) MISMATCHES */   /* (wok: wa / wbox = the aggregate over all batches, made at the first whole-mesh ref) */
/* (arng: per mesh batch its vertices' alpha min, max; box: their x y z w minima, then maxima - --envate / --envsc) */
static CsMesh cs_mesh[CENV_MAX_ID];
static uint8_t *cs_base;
static size_t cs_bytes;
static uint64_t cnt_cs_def, cnt_cs_reset, cnt_cs_rec, cnt_cs_miss, cnt_cs_full;
/* --envate / --envsc: the queued kind-3 batch's vertex alpha range and position box (x y z w minima, maxima; an
   unknown mesh batch: alpha 0..255, the box infinite) */
static int na0 = 256, na1 = -1;
/* --ustq 2 / 4 (lane USTQ): the sceGxm back-end's lean MODULATE combine (V_LENV) for the env's / the other STQ draws.
   --ustq 1 (lane USTQ, batch 20; default 0; measured 0: --fsdiag 1 bound <= 0): the queued kind-3 batch has a vertex whose Q is not exactly 1.0 (its meshes'
   CsMesh.qn1); 0: BeDraw.q1 - the env's S / Q per pixel is S (V_NOQ in the sceGxm back-end) */
#ifdef HLE_VITA
int ff12_ustq = 18;   /* 2026-12-05 Vita default (lane USTQ lean env STQ combine, +1 level; with --fxp 770 Undying +2.4, f21000-22500 +7.1; user "indistinguishable") */
#else
int ff12_ustq;
#endif
static int nqn1;
static uint64_t cnt_ustq[2];                       /* kind-3 batches flushed with every Q 1 / with some other Q */
static float nbox[8] = {INFINITY, INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
/* --envsub: a kind-3 batch's runs, each with its own uniforms (env items differing from the queued batch only in their
   uniforms - mostly the object matrix: 70 % of golden 6's env records - join it as a run instead of flushing it):
   run k's uniforms, its vertex alpha range and box (the --envate / --envsc proofs are made per run, all must hold) */
static BeNative sg_u[MAX_RUN];
static int sg_ea[MAX_RUN][2], sg_ue;               /* sg_ue: the queued batch has runs with their own uniforms */
static float sg_eb[MAX_RUN][8];
static int rna0 = 256, rna1 = -1;                  /* the current run's (na0 / na1 / nbox are the whole batch's) */
static float rnbox[8] = {INFINITY, INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
static uint64_t cnt_esub, cnt_esub_full, cnt_esub_ate, cnt_esub_sc;
int ff12_envsub = -1;
static int envsub_on(void)
{
    if (ff12_envsub < 0) { const char *e = getenv("FF12_ENVSUB"); ff12_envsub = e ? atoi(e) : FF12_DEF_ENVSUB; }
    return ff12_envsub > 0;
}
int ff12_gpu_envsub(void) { envsub_on(); return ff12_envsub; }   /* (the VIF1 side's --envsub 2 runs, ff12_b2.c) */
static uint64_t cnt_esub_rec, cnt_esub_recfl;     /* --envsub 2: uniform runs in records taken as runs / flushed */
FF12_FB(esfull, "envsub: run table full (flush)", cnt_esub_full)
FF12_FB(esrecfl, "envsub: record run drawn apart (flush)", cnt_esub_recfl)
FF12_FB(csmiss, "cenv: kind-3 ref missing (not drawn)", cnt_cs_miss)
FF12_FB(csfull, "cenv: arena full (not stored)", cnt_cs_full)
/* --envgpu (ff12_cenv.h, envgpu2 2026-11-12): the lit env items' kept meshes - their vertices (VtxL) in the back-end's
   lit arena, each batch's triangles here (absolute arena vertex numbers); a kind-5 batch's indices go to nib32 as kind
   3's, its runs' uniforms to sg_u and their lights to sg_l (the current run's: nun, nlit) */
typedef struct { uint32_t nb; uint32_t (*rng)[2]; uint32_t *idx; int16_t (*la)[3]; } LmMesh;   /* (la: --cutz 256, each batch's
                                                      vertex alpha min / max and normal w max) */
static LmMesh lm_mesh[CENV_LIT_IDS];
static uint8_t *lm_base;
static size_t lm_bytes;
static volatile int lm_dead;                       /* the arena could not be made: the VIF1 side stops naming lit meshes */
static uint64_t cnt_lm_def, cnt_lm_reset, cnt_lm_rec, cnt_lm_miss, cnt_lm_full;
static BeLit nlit, sg_l[MAX_RUN], fl_rl[MAX_RUN];
static int rla[3] = {32767, -32768, -32768}, sg_la[MAX_RUN][3], fl_la[MAX_RUN][3];   /* (--cutz 256: kind 5's run alpha min / max, nw max) */
FF12_FB(lmmiss, "envgpu: kind-5 ref missing (not drawn)", cnt_lm_miss)
FF12_FB(lmfull, "envgpu: lit arena full or not made (not stored)", cnt_lm_full)
int ff12_envgpu_mb = FF12_DEF_ENVGPUMB;
int ff12_gpu_lit_ok(void) { return ff12_gpu_on && be_lit_ok() && !lm_dead; }
static void nrange_reset(void)
{
    nqn1 = 0;
    na0 = 256; na1 = -1;
    for (int i = 0; i < 4; i++) { nbox[i] = INFINITY; nbox[4 + i] = -INFINITY; }
    rna0 = 256; rna1 = -1;
    for (int i = 0; i < 4; i++) { rnbox[i] = INFINITY; rnbox[4 + i] = -INFINITY; }
    rla[0] = 32767; rla[1] = rla[2] = -32768;
}
/* --envsub (kind 3): the queued run ends here (its env ranges kept); the next one begins with the current uniforms */
static void env_run_cut(void)
{
    sg_end[sg_n] = nni;
    sg_box[sg_n][0] = sg_box[sg_n][1] = -1e9f;     /* (marked within the scissor, as the native batch) */
    sg_box[sg_n][2] = sg_box[sg_n][3] = 1e9f;
    sg_ea[sg_n][0] = rna0; sg_ea[sg_n][1] = rna1;
    memcpy(sg_eb[sg_n], rnbox, sizeof rnbox);
    sg_n++;
    sg_nbi = nni;
    cnt_nrun++;
    sg_u[sg_n] = nun;
    sg_l[sg_n] = nlit;                             /* (--envgpu: kind 5's runs keep their light too) */
    sg_la[sg_n - 1][0] = rla[0]; sg_la[sg_n - 1][1] = rla[1]; sg_la[sg_n - 1][2] = rla[2];
    rla[0] = 32767; rla[1] = rla[2] = -32768;
    rna0 = 256; rna1 = -1;
    for (int i = 0; i < 4; i++) { rnbox[i] = INFINITY; rnbox[4 + i] = -INFINITY; }
}
/* the runs' uniforms and env ranges of the batch being flushed (static: the GS thread's alone) */
static BeNative fl_ru[MAX_RUN];
static int fl_ea[MAX_RUN][2];
static float fl_eb[MAX_RUN][8];
static int env_runs_take(int nrun)                 /* 1: the batch has runs with their own uniforms (fl_* hold them) */
{
    int ue = sg_ue && nrun > 0;
    sg_ue = 0;
    if (!ue) return 0;
    memcpy(fl_ru, sg_u, (size_t)(nrun + 1) * sizeof *fl_ru);
    if (nkind == 5) {                              /* (--envgpu) */
        memcpy(fl_rl, sg_l, (size_t)(nrun + 1) * sizeof *fl_rl);
        memcpy(fl_la, sg_la, (size_t)nrun * sizeof *fl_la);
        fl_la[nrun][0] = rla[0]; fl_la[nrun][1] = rla[1]; fl_la[nrun][2] = rla[2];
    }
    memcpy(fl_ea, sg_ea, (size_t)nrun * sizeof *fl_ea);
    memcpy(fl_eb, sg_eb, (size_t)nrun * sizeof *fl_eb);
    fl_ea[nrun][0] = rna0; fl_ea[nrun][1] = rna1;
    memcpy(fl_eb[nrun], rnbox, sizeof rnbox);
    return 1;
}
/* --cenvn (ff12_cenv.h): the environment's textures from their descriptors. T8 / T4: the indices as an L8 texture of
   TEX0's size and the texture's own palette (the CLUT de-swizzled as the GS's CSM1 load reads it: a T8 entry i is the
   upload's entry i with bits 3 and 4 swapped; T4 8 x 2 in order), converted as gs_clut_rgba does (CT16 entries with
   TEXA's alphas); CT32 / CT24 / CT16: RGBA8 as texel_conv makes it (TEXA for CT24 / CT16). The texels outside the
   uploaded w x h are 0. --hwpal 1 (sceGxm): T8 / T4 as a BE_P8 texture with the palette the GPU's own (be_tex_pal;
   T4's 16 entries in a 256-entry palette), drawn without the shader's lookup (palon 0); pal stays NULL. */
typedef struct {
    BeTex *tex, *pal;
    int hw;                                        /* --hwpal: tex is BE_P8 */
    uint8_t *px;                                   /* T8 / T4: the indices (tw x th); else the raw texels (w x h) */
    uint32_t clut[256];                            /* raw entries (CT32, or CT16 in the low half) */
    int psm, cpsm, w, h, tw, th, ncl;
    uint64_t texa;                                 /* the TEXA its RGBA / palette was converted with */
    int conv;                                      /* converted (0: again at the next use) */
    uint32_t ver, chk_ver;                         /* bumped by a CLUT record; --cenvn 2: the version compared */
    BeTex *half;                                   /* --envdiag 5: a half-size copy (every other texel; 0: made again) */
    int half_ok;
    uint8_t used[32];                              /* T8 / T4: the indices its texels use (padding: 0 included) */
    int amin, amax;                                /* --envate: its texels' alphas as converted (0..255) */
} CsTex;
static CsTex *cs_tex[CENV_MAX_TEX];
static uint64_t cnt_ct_def, cnt_ct_clut, cnt_ct_draw, cnt_ct_miss, cnt_ct_chk, cnt_ct_chk_bad, cnt_ct_chk_texels,
    cnt_ct_chk_pal, cnt_ct_chk_psm;
static void ct_free_all(void)
{
    for (uint32_t k = 0; k < CENV_MAX_TEX; k++) {
        CsTex *t = cs_tex[k];
        if (!t) continue;
        if (t->tex) be_tex_free(t->tex);
        if (t->pal) be_tex_free(t->pal);
        if (t->half) be_tex_free(t->half);
        free(t->px);
        free(t);
        cs_tex[k] = NULL;
    }
}
static uint32_t ct_raw(const CsTex *t, int i)       /* direct texture: texel i's raw value */
{
    const uint8_t *p = t->px;
    if (t->psm == CT32) { uint32_t v; memcpy(&v, p + 4 * (size_t)i, 4); return v; }
    if (t->psm == CT24) return p[3 * (size_t)i] | (uint32_t)p[3 * (size_t)i + 1] << 8 | (uint32_t)p[3 * (size_t)i + 2] << 16;
    uint16_t v;
    memcpy(&v, p + 2 * (size_t)i, 2);
    return v;
}
static uint32_t ct_conv(int psm, uint32_t c, uint64_t ta)   /* as texel_conv (ff12_gs.c) for the direct formats */
{
    if (psm == CT16) return gs_c16_rgba(c, ta);
    if (psm == CT24) return (c & 0xFFFFFFu) | ((uint32_t)(ta & 255) << 24);
    return c;
}
static void ct_pal_rgba(const CsTex *t, uint64_t ta, uint32_t *pal)
{
    memset(pal, 0, 256 * 4);
    for (int i = 0; i < t->ncl; i++) pal[i] = t->cpsm == CT16 ? gs_c16_rgba(t->clut[i], ta) : t->clut[i];
}
/* the texture ready for a draw with this TEXA (its RGBA / palette converted again when TEXA matters and changed) */
static BeTex *ct_tex_mip(int w, int h, int fmt, const void *px);   /* (--envmip, below) */
static CsTex *ct_use(uint32_t id, uint64_t ta)
{
    CsTex *t = id < CENV_MAX_TEX ? cs_tex[id] : NULL;
    if (!t) return NULL;
    int clutted = t->psm == T8 || t->psm == T4;
    int dep = clutted ? t->cpsm == CT16 : t->psm != CT32;   /* (TEXA read) */
    if (t->conv && (!dep || t->texa == ta)) return t;
    if (clutted) {
        uint32_t pal[256];
        ct_pal_rgba(t, ta, pal);
        t->amin = 255; t->amax = 0;                /* (--envate: the entries used) */
        for (int i = 0; i < 256; i++)
            if (t->used[i >> 3] & (1u << (i & 7))) {
                int a = (int)(pal[i] >> 24);
                if (a < t->amin) t->amin = a;
                if (a > t->amax) t->amax = a;
            }
        if (t->amin > t->amax) { t->amin = 0; t->amax = 255; }
#ifdef HLE_VITA
        int pal_ok = !t->hw || be_tex_pal(t->tex, pal);
        if (!pal_ok && !t->px) {                   /* (no copy to make an L8 from: drawn as it is) */
            static unsigned n;
            if (n++ < 10) LOG("CENVN f%llu: no palette memory for a native env texture: its old palette stays\n",
                              (unsigned long long)hle_frame);
        } else if (!pal_ok) {                      /* (no palette memory: back to L8 and the shader's lookup) */
            be_tex_free(t->tex);
            t->hw = 0;
            t->tex = ff12_envmip > 0 ? ct_tex_mip(t->tw, t->th, BE_L8, t->px) : be_tex_new(t->tw, t->th, BE_L8, t->px);
        }
        if (t->hw) {
        } else
#endif
        if (!t->pal) t->pal = be_tex_new(256, 1, BE_RGBA8, pal);
        else be_tex_write(t->pal, 0, 0, 256, 1, pal);
    } else {
        uint32_t *rgba = calloc((size_t)t->tw * t->th, 4);
        if (!rgba) return NULL;
        for (int y = 0; y < t->h; y++)
            for (int x = 0; x < t->w; x++) rgba[(size_t)y * t->tw + x] = ct_conv(t->psm, ct_raw(t, y * t->w + x), ta);
        t->amin = 255; t->amax = 0;                /* (--envate: every texel, the padding's 0 too) */
        for (size_t i = 0; i < (size_t)t->tw * t->th; i++) {
            int a = (int)(rgba[i] >> 24);
            if (a < t->amin) t->amin = a;
            if (a > t->amax) t->amax = a;
        }
        if (ff12_envmip > 0) {                     /* (--envmip: made anew with its levels) */
            if (t->tex) be_tex_free(t->tex);
            t->tex = ct_tex_mip(t->tw, t->th, BE_RGBA8, rgba);
        } else if (!t->tex) t->tex = be_tex_new(t->tw, t->th, BE_RGBA8, rgba);
        else be_tex_write(t->tex, 0, 0, t->tw, t->th, rgba);
        free(rgba);
    }
    t->texa = ta;
    t->conv = 1;
    t->half_ok = 0;
    return t;
}
/* --envmip: level 0's mip chain (lv[0] = px; lv[1..] malloc'd, the caller frees them): each level's texel x, y the
   level above's 2x, 2y, or (box, 4 bytes a texel) the 2x2 average of each byte; levels down to 1 x 1, maxl at most */
static int ct_mips(const void *px, int w, int h, int bpp, int box, const void **lv, int maxl)
{
    int n = 1, lw = w, lh = h;
    lv[0] = px;
    while ((lw > 1 || lh > 1) && n < maxl) {
        int nw = lw > 1 ? lw / 2 : 1, nh = lh > 1 ? lh / 2 : 1;
        uint8_t *d = malloc((size_t)nw * nh * bpp);
        if (!d) break;
        const uint8_t *s = lv[n - 1];
        for (int y = 0; y < nh; y++)
            for (int x = 0; x < nw; x++) {
                int x0 = 2 * x < lw ? 2 * x : lw - 1, y0 = 2 * y < lh ? 2 * y : lh - 1;
                uint8_t *o = d + ((size_t)y * nw + x) * bpp;
                if (!box || bpp != 4) { memcpy(o, s + ((size_t)y0 * lw + x0) * bpp, (size_t)bpp); continue; }
                int x1 = x0 + 1 < lw ? x0 + 1 : x0, y1 = y0 + 1 < lh ? y0 + 1 : y0;
                const uint8_t *a = s + ((size_t)y0 * lw + x0) * 4, *b = s + ((size_t)y0 * lw + x1) * 4,
                              *c = s + ((size_t)y1 * lw + x0) * 4, *e = s + ((size_t)y1 * lw + x1) * 4;
                for (int k = 0; k < 4; k++) o[k] = (uint8_t)((a[k] + b[k] + c[k] + e[k] + 2) >> 2);
            }
        lv[n++] = d;
        lw = nw; lh = nh;
    }
    return n;
}
static BeTex *ct_tex_mip(int w, int h, int fmt, const void *px)
{
    const void *lv[16];
    int n = ct_mips(px, w, h, fmt == BE_RGBA8 ? 4 : 1, ff12_envmip == 2, lv, 16);
    BeTex *t = be_tex_new_mip(w, h, fmt, n, lv);
    for (int i = 1; i < n; i++) free((void *)lv[i]);
    return t;
}
/* --envdiag 5 (diagnostic): the texture as a half-size copy (texel x, y = the full one's 2x, 2y; the same format and
   palette), sampled with the same normalized coordinates (BeDraw.tsize's zw stay the full size) */
static BeTex *ct_half(CsTex *t)
{
    if (t->half && t->half_ok) return t->half;
    int hw = t->tw > 1 ? t->tw / 2 : 1, hh = t->th > 1 ? t->th / 2 : 1;
    int clutted = t->psm == T8 || t->psm == T4;
    void *px = malloc((size_t)hw * hh * (clutted ? 1 : 4));
    if (!px) return NULL;
    for (int y = 0; y < hh; y++)
        for (int x = 0; x < hw; x++) {
            int sx = 2 * x < t->tw ? 2 * x : t->tw - 1, sy = 2 * y < t->th ? 2 * y : t->th - 1;
            if (clutted) ((uint8_t *)px)[(size_t)y * hw + x] = t->px[(size_t)sy * t->tw + sx];
            else ((uint32_t *)px)[(size_t)y * hw + x] = sx < t->w && sy < t->h ? ct_conv(t->psm, ct_raw(t, sy * t->w + sx), t->texa) : 0;
        }
    if (t->half) be_tex_free(t->half);
#ifdef HLE_VITA
    t->half = be_tex_new(hw, hh, clutted ? (t->hw ? BE_P8 : BE_L8) : BE_RGBA8, px);
    if (t->half && clutted && t->hw) {
        uint32_t pal[256];
        ct_pal_rgba(t, t->texa, pal);
        if (!be_tex_pal(t->half, pal)) { be_tex_free(t->half); t->half = NULL; }
    }
#else
    t->half = be_tex_new(hw, hh, clutted ? BE_L8 : BE_RGBA8, px);
#endif
    free(px);
    t->half_ok = t->half != NULL;
    return t->half;
}
/* --cenvn 2: the native texture against what the GS model decodes for this draw (TEX0 / TEXA; once per version) */
static void ct_check(uint64_t tex0, uint64_t ta, uint32_t id)
{
    CsTex *t = id < CENV_MAX_TEX ? cs_tex[id] : NULL;
    if (!t || t->chk_ver == t->ver + 1) return;
    t->chk_ver = t->ver + 1;
    cnt_ct_chk++;
    uint32_t tb = (uint32_t)(tex0 & 0x3FFF), tbw = (uint32_t)((tex0 >> 14) & 63);
    int psm = (int)((tex0 >> 20) & 63), w = t->w, h = t->h, bad = 0, fx = -1, fy = -1, pbad = 0, pi = -1;
    static unsigned nlog;
    if (psm != t->psm || (1 << ((tex0 >> 26) & 15)) != t->tw || (1 << ((tex0 >> 30) & 15)) != t->th) {
        cnt_ct_chk_psm++;
        cnt_ct_chk_bad++;
        if (nlog++ < 40) LOG("CENVN check f%llu: texture %u: TEX0 %016llx (PSM %02x, %dx%d) but the descriptor says PSM %02x %dx%d\n",
                             (unsigned long long)hle_frame, id, (unsigned long long)tex0, psm, 1 << ((tex0 >> 26) & 15),
                             1 << ((tex0 >> 30) & 15), t->psm, t->tw, t->th);
        return;
    }
    gs_mem_need(tb, tbw, psm, 0, 0, w, h);
    if (psm == T8 || psm == T4) {
        uint8_t *ix = malloc((size_t)w * h);
        if (!ix) return;
        gs_decode_index(psm, tb, tbw, 0, 0, w, h, ix, w);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (ix[(size_t)y * w + x] != t->px[(size_t)y * t->tw + x] && !bad++) { fx = x; fy = y; }
        free(ix);
        uint32_t a[256], b[256];
        int off = psm == T4 ? (int)((tex0 >> 56) & 31) * 16 : 0;
        gs_clut_off = off;
        gs_clut_rgba(psm == T4 ? T4 : T8, ta, a);
        gs_clut_off = 0;
        ct_pal_rgba(t, ta, b);
        for (int i = 0; i < t->ncl; i++) if (a[i] != b[i] && !pbad++) pi = i;
    } else {
        uint32_t *px = malloc((size_t)w * h * 4);
        if (!px) return;
        gs_decode_rgba(psm, tb, tbw, 0, 0, w, h, ta, px, w);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (px[(size_t)y * w + x] != ct_conv(psm, ct_raw(t, y * w + x), ta) && !bad++) { fx = x; fy = y; }
        free(px);
    }
    if (bad) cnt_ct_chk_texels++;
    if (pbad) cnt_ct_chk_pal++;
    if (bad || pbad) {
        cnt_ct_chk_bad++;
        if (nlog++ < 40)
            LOG("CENVN check f%llu: texture %u (PSM %02x CPSM %02x %dx%d of %dx%d, TEX0 %016llx): %d texels differ (first %d,%d), "
                "%d palette entries differ (first %d)\n", (unsigned long long)hle_frame, id, t->psm, t->cpsm, w, h, t->tw,
                t->th, (unsigned long long)tex0, bad, fx, fy, pbad, pi);
    }
}
static void ct_def(const CenvTexDef *g)
{
    if (g->id >= CENV_MAX_TEX) return;
    const uint8_t *p = (const uint8_t *)(g + 1), *cl = p + g->pbytes;
    CsTex *t = cs_tex[g->id];
    int clutted = g->psm == T8 || g->psm == T4;
    if (g->flags & CTF_CLUT) {                     /* only the CLUT: the same texels */
        if (!t) return;
        cnt_ct_clut++;
    } else {
        if (t) { if (t->tex) be_tex_free(t->tex); if (t->pal) be_tex_free(t->pal); if (t->half) be_tex_free(t->half); free(t->px); free(t); }
        t = cs_tex[g->id] = calloc(1, sizeof *t);
        if (!t) return;
        t->psm = (int)g->psm; t->cpsm = (int)g->cpsm; t->w = (int)g->w; t->h = (int)g->h; t->tw = (int)g->tw; t->th = (int)g->th;
        if (clutted) {
            t->px = calloc((size_t)t->tw * t->th, 1);
            if (!t->px) { free(t); cs_tex[g->id] = NULL; return; }
            for (int y = 0; y < t->h; y++)
                for (int x = 0; x < t->w; x++) {
                    size_t i = (size_t)y * t->w + x;
                    t->px[(size_t)y * t->tw + x] = g->psm == T8 ? p[i] : (uint8_t)((p[i >> 1] >> ((i & 1) * 4)) & 15);
                }
            for (size_t i = 0; i < (size_t)t->tw * t->th; i++) t->used[t->px[i] >> 3] |= (uint8_t)(1u << (t->px[i] & 7));
#ifdef HLE_VITA
            t->hw = be_hwpal_on();
            t->tex = ff12_envmip > 0 ? ct_tex_mip(t->tw, t->th, t->hw ? BE_P8 : BE_L8, t->px)
                                     : be_tex_new(t->tw, t->th, t->hw ? BE_P8 : BE_L8, t->px);
            /* heap 2026-11-01: a P8 texture holds the indices itself, its palette is set by be_tex_pal: the CPU copy
               is kept only for the diagnostics that read it (--envdiag 5, --cenvn 2) */
            if (t->hw && be_tex_ok(t->tex) && ff12_envdiag != 5 && ff12_cenvn_mode() != 2) { free(t->px); t->px = NULL; }
#else
            t->tex = be_tex_new(t->tw, t->th, BE_L8, t->px);
#endif
        } else {
            t->px = malloc(g->pbytes ? g->pbytes : 1);
            if (!t->px) { free(t); cs_tex[g->id] = NULL; return; }
            memcpy(t->px, p, g->pbytes);
        }
        cnt_ct_def++;
    }
    if (clutted) {
        t->ncl = g->psm == T8 ? 256 : 16;
        for (int i = 0; i < t->ncl; i++) {
            int j = g->psm == T8 ? ((i & ~0x18) | ((i & 8) << 1) | ((i & 16) >> 1)) : i;
            if (g->cpsm == CT16) { uint16_t v; memcpy(&v, cl + 2 * j, 2); t->clut[i] = v; }
            else memcpy(&t->clut[i], cl + 4 * j, 4);
        }
    }
    t->conv = 0;
    t->ver++;
}
static VtxN2 nvb2_own[BATCH_V], *nvb2 = nvb2_own;  /* (2: its vertices and uniforms; --k2place: the batch room's memory when placed) */
static BeNative2 nun2;
static Key bkey;
static int bkey_ok;
static float bb_x0 = 1e9f, bb_y0 = 1e9f, bb_x1 = -1e9f, bb_y1 = -1e9f;   /* the batch's bounding box (pixels) */
/* a soft boundary in a two-pass (alpha test AFAIL) batch: a CLUT load that changed nothing left it queued; the
   primitives after it join the batch only where they cannot overlap those before it (sb box), else the batch is
   drawn first: the second pass of the earlier ones must not draw over the later ones */
/* the batch's texture coordinate extents as the flush measures them (S, T; or S/Q, T/Q unless FST), kept as the
   vertices are added (debug: FF12_EXTCHECK=1 checks them against the vertices at each flush) */
static float ex_s0 = INFINITY, ex_s1 = -INFINITY, ex_t0 = INFINITY, ex_t1 = -INFINITY;
static void ext_add(const Vtx *v, int n, int fst)
{
    float s0 = ex_s0, s1 = ex_s1, t0 = ex_t0, t1 = ex_t1;
    for (int i = 0; i < n; i++) {
        float s = v[i].s, t = v[i].t;
        if (!fst) { float q = v[i].q != 0.0f ? v[i].q : 1.0f; s = s / q; t = t / q; }
        if (s < s0) s0 = s;
        if (t < t0) t0 = t;
        if (s > s1) s1 = s;
        if (t > t1) t1 = t;
    }
    ex_s0 = s0; ex_s1 = s1; ex_t0 = t0; ex_t1 = t1;
}
static int sb_on, sb_nbv, sb_nbi;                  /* sb_nbv / sb_nbi: the vertices / indices before the boundary */
static float sb_x0, sb_y0, sb_x1, sb_y1, sb_ex[4];   /* sb_ex: the extents before the boundary */
static BeTex *pal_tex;
static void ca_init(void);                         /* (--clutatlas, below) */
static BeTex *pidx_tex;                           /* --gpureint: the GPU CLUT entries' texels (palon 2) */
static uint32_t pidx_gen;
static int pidx_off, pidx_n;
static uint64_t cnt_gcl_draws;
static uint32_t pal_ver = ~0u;
static uint64_t pal_texa;
static int pal_psm = -1, pal_off = -1;
/* --palcache N (M2, N 1-32; 2 checks are LOUD via the PALCACHE line only with FF12_PALCACHE_CHECK=1): the palette textures by
   the names of the CLUT slices they were converted from (gs_clut_sname, as --clutatlas 2's names: name = contents), TEXA,
   format and slice. A palette that comes back (material A, B, A) is one texture bound again, not converted and written
   again. Slots replaced in clock order; a slot rewritten while the GPU may read it is be_tex_write's business (as pal_tex).
   Unnamed slices, entries held by a target (gcl_n): the single pal_tex as before */
#define PC_N 32
static struct { BeTex *tex; uint64_t key; uint32_t *cpu; } pc_slot[PC_N];
static int pc_clock;
static BeTex *pal_cur;                             /* the texture holding the palette pal_ver stands for */
static uint64_t cnt_pc[4];                         /* hits, misses (converted into a slot), unnamed / refused, check mismatches */
static int pc_check = -1;

/* --msvown (batch 6 V1, vita/ff12_gpu_gxm.c): msv_hold - the room is placed (bv_placed) but the GS batch being built
   goes into bv_own (cached): msv_pick at a GS batch's start (bk_raw, with bkey; and after each flush for the batch that
   goes on with that key) holds it when the key draws without a depth buffer (no ZTE, or --zalways' case: the flush's
   own rule) into a target whose open scene is multisampled (be_msv_open: the HUD case --msaavp 4 compensates). The room
   stays the back-end's untaken (be_batch_mem's room is taken only by be_draw_batch), native batches still use it (nvb);
   a wrong guess either way only picks the slower memory: the draw is the same */
static int msv_hold;
#ifdef HLE_VITA
extern int ff12_msvown;
int be_msv_open(const BeRt *r);
uint64_t ff12_msv_cnt[4];                          /* (census: batches begun in bv_own, flushes drawn from it, rooms back) */
#endif
static void msv_pick(const Key *k)
{
#ifdef HLE_VITA
    if (ff12_msvown <= 0 || nbv) return;
    int want = 0;
    if (bv_placed) {
        int zte = (int)((k->test >> 16) & 1), ztst = (int)((k->test >> 17) & 3), zmsk = (int)((k->zbuf >> 32) & 1);
        static int zal = -1;                       /* (as ff12_gpu_flush's) */
        if (zal < 0) { const char *e = getenv("FF12_ZALWAYS"); zal = e ? atoi(e) : ff12_gpu_zalways_opt > 0; }
        if (!zte || (zal && ztst == 1 && zmsk)) {
            uint32_t fbp = (uint32_t)(k->frame & 511), fbw = (uint32_t)((k->frame >> 16) & 63);
            for (int i = 0; i < nrt; i++)          /* (rt_find's match without its side effects: no LRU stamp, no marks) */
                if (rts[i].fbp == fbp && rts[i].fbw == fbw) { want = rts[i].be && be_msv_open(rts[i].be); break; }
        }
    }
    if (want == msv_hold) return;
    msv_hold = want;
    bv = want ? bv_own : (Vtx *)(void *)nvb;       /* (placed: nvb is the room) */
    ff12_msv_cnt[want ? 0 : 2]++;
#else
    (void)k;
#endif
}
static void msv_drop(void)                         /* (back to the room: a batch begun without msv_pick - C3's replays) */
{
    msv_hold = 0;
    bv = bv_placed ? (Vtx *)(void *)nvb : bv_own;
#ifdef HLE_VITA
    ff12_msv_cnt[2]++;
#endif
}

/* the next batch's vertex memory */
static void batch_mem(void)
{
    static int off = -1;
    if (off < 0) { const char *e = getenv("FF12_BATCHMEM"); off = e && !strcmp(e, "0"); }
    _Static_assert(sizeof(Vtx) == sizeof(VtxN), "one room for both kinds of batch");
    void *m = off ? NULL : be_batch_mem((size_t)BATCH_ROOM * sizeof(Vtx));
    bv_placed = m != NULL;
    bv = m ? (Vtx *)m : bv_own;
    nvb = m ? (VtxN *)m : nvb_own;
    _Static_assert(BATCH_V * sizeof(VtxN2) <= BATCH_ROOM * sizeof(Vtx), "a kind-2 batch fits the room");
    nvb2 = m && b4q_k2place > 0 ? (VtxN2 *)m : nvb2_own;
    if (msv_hold) { if (m) bv = bv_own; else msv_hold = 0; }   /* (--msvown: the GS batch stays in bv_own) */
}

volatile int ff12_gpu_state;                       /* for the status line: 0 not started, 1 starting, 2 on, -1 failed */
int ff12_gpu_init(void)
{
    if (ff12_gpu_disable) { LOG("GPU: off (--gpu 0)\n"); ff12_gpu_state = -1; return 0; }
    ff12_gpu_state = 1;
    b1a_init();
    if (b2g_km > 0 || ff12_rkvif > 0) LOG("GPU batch2-G: --kickmemo %d --rkvif %d\n", b2g_km, ff12_rkvif);
    if (b1a_mkgs > 0 || b1a_tgwalk0 > 0 || b1a_tgmemo > 0 || b1a_putfast > 0 || b1a_rtvfast > 0 || b1a_statint != 600)
        LOG("GPU batch1-A: --mkgs %d --tgwalk0 %d --tgmemo %d --putfast %d --rtvfast %d --statint %d\n", b1a_mkgs, b1a_tgwalk0,
            b1a_tgmemo, b1a_putfast, b1a_rtvfast, b1a_statint);
    if (b6f_tfcen > 0 || b6w_prlog > 0) LOG("GPU batch6-WF: --tfcen %d --prlog %d\n", b6f_tfcen, b6w_prlog);
    LOG("GPU: render-target sync method %d (--rtsync)\n", ff12_gpu_rtsync);
    if (!be_init()) { ff12_gpu_state = -1; return 0; }
    pal_tex = be_tex_new(256, 1, BE_RGBA8, NULL);
    if (ff12_gpu_texfilt_on()) LOG("GPU: --texfilt %d (TEX1's bilinear honoured)\n", ff12_texfilt);
    ca_init();                                     /* (--clutatlas) */
    if (reint_on()) {
        pidx_tex = be_tex_new(256, 1, BE_RGBA8, NULL);
        LOG("GPU: --gpureint %d (CLUTs in render targets looked up on the GPU, not read back)\n", ff12_gpu_reint);
    }
    batch_mem();
    ff12_gpu_on = 1;
    ff12_gpu_state = 2;
    LOG("GPU: back-end on (%s)\n", be_name());
#ifdef HLE_VITA
    { extern int ff12_tfbench; extern void be_tfbench(void); if (ff12_tfbench) be_tfbench(); }   /* (--tfbench: texfilt) */
    { extern void be_tf_selftest(void); if (ff12_texfilt > 0) be_tf_selftest(); }   /* (--texfilt: does P8 filter right) */
#endif
    return 1;
}

static uint64_t stat_draws, stat_batches, stat_tris;
static uint64_t cnt_onepass[5], cnt_onepass_approx;   /* (approx: --onepass 2's FB_ONLY with depth writes) */
static uint64_t cnt_p2[4][2];                      /* batches drawn in two passes: by pass2, depth writes */
static uint64_t cnt_runs_drawn;                    /* runs after the first of two-pass batches drawn */                    /* two-pass alpha tests drawn: as two, as one (key_onepass) */

/* the GS blend (A - B) * C + D as a blend equation; C = FIX: the shader writes FIX as its alpha, the factor is source
   alpha */
static void blend_setup(BeDraw *d, uint64_t al)
{
    int A = (int)(al & 3), B = (int)((al >> 2) & 3), C = (int)((al >> 4) & 3), D = (int)((al >> 6) & 3);
    int cf = C == 1 ? BF_DST_ALPHA : BF_SRC_ALPHA, icf = C == 1 ? BF_INV_DST_ALPHA : BF_INV_SRC_ALPHA;
    d->afix = C == 2 ? (float)((al >> 32) & 255) : -1.0f;
    int eq = BE_ADD, s = BF_ONE, t = BF_ZERO;
    if (A == 0 && B == 1 && D == 1) { s = cf; t = icf; }                   /* (Cs - Cd) * C + Cd */
    else if (A == 0 && B == 2 && D == 1) { s = cf; t = BF_ONE; }           /* Cs * C + Cd */
    else if (A == 0 && B == 2 && D == 2) { s = cf; t = BF_ZERO; }          /* Cs * C */
    else if (A == 2 && B == 0 && D == 1) { eq = BE_REVSUB; s = cf; t = BF_ONE; }   /* Cd - Cs * C */
    else if (A == 2 && B == 1 && D == 1) { s = BF_ZERO; t = icf; }         /* Cd - Cd * C = Cd * (1 - C) */
    else if (A == 2 && B == 1 && D == 2) { s = BF_ZERO; t = BF_ZERO; }     /* -Cd * C, clamped: 0 */
    else if (A == 1 && B == 0 && D == 0) { s = icf; t = cf; }              /* (Cd - Cs) * C + Cs */
    else if (A == 1 && B == 2 && D == 0) { s = BF_ONE; t = cf; }           /* Cd * C + Cs */
    else if (A == 1 && B == 2 && D == 1 && C != 1) {                       /* Cd * C + Cd: the shader's colour is C */
        s = BF_DST_COLOR; t = BF_ONE;
        d->afix = C == 2 ? -1000.0f - (float)((al >> 32) & 255) : -2.0f;
    }
    else if (A == B) { s = D == 0 ? BF_ONE : BF_ZERO; t = D == 1 ? BF_ONE : BF_ZERO; }   /* D only */
    else {
        static int warned;
        if (warned++ < 8) LOG("GPU: blend A%d B%d C%d D%d approximated as (Cs - Cd) * C + Cd\n", A, B, C, D);
        s = cf; t = icf;
    }
    d->blend = 1; d->beq = eq; d->bsrc = s; d->bdst = t;
}

/* a key's alpha test: 0 one pass (none, KEEP, ATST ALWAYS), else BeDraw.pass2: its failing pixels drawn again
   (1 without colour: ZB_ONLY, 2 without depth: FB_ONLY, 3 without depth and alpha: RGB_ONLY) */
static int key_pass2(const Key *k)
{
    int ate = (int)(k->test & 1), afail = (int)((k->test >> 12) & 3);
    if (!ate || afail == 0 || ((k->test >> 1) & 7) == 1) return 0;
    return afail == 2 ? 1 : afail == 3 ? 3 : 2;
}
/* --onepass 1: how a two-pass alpha test (pass2) is drawn as one pass, so its batch needs no split where its
   primitives overlap: 0 it is not (two passes), 1 with no test (both passes write the same channels of their pixels),
   2 the first pass alone (the second writes nothing), 3 the back-end's one pass (be_onepass_ok) */
/* --twopass 2 / 3: a pass that provably writes nothing (exact): 1 the test never fails (ATST GEQUAL with AREF 0: no
   test), 2 the second pass writes nothing (the first pass alone), 4 the first pass writes nothing (ATST NEVER: every
   pixel fails, so the second pass alone - no test, its depth writes and colour mask), else 0. The fragment's alpha is an integer
   >= 0 in every shader (floor, clamp), so with GREATER 0, GEQUAL 1 or NOTEQUAL 0 the failing pixels have alpha 0: the
   source alpha the blend reads is 0 (no FIX, no colour-from-alpha form), and Cs * 0 + Cd, Cd * 1 +- Cs * 0 (blend
   (Cs - Cd) * As + Cd, Cs * As + Cd, Cd - Cs * As) or a D-only blend leave the colour as it was; FB_ONLY must not
   write the alpha (it would write 0), RGB_ONLY never does. ZB_ONLY writes depth: never. */
static uint64_t cnt_tp_none[5];                    /* --twopass 2: drawn as before, by key_p2_none's result */
static int key_p2_none(const Key *k, int pass2)
{
    if (!(ff12_gpu_twopass & 2) || ff12_gpu_twopass > 3 || !pass2) return 0;
    int atst = (int)((k->test >> 1) & 7), aref = (int)((k->test >> 4) & 255);
    if (atst == 0) return 4;
    if (pass2 != 2 && pass2 != 3) return 0;
    if (atst == 5 && aref == 0) return 1;
    if (!((atst == 6 && aref == 0) || (atst == 5 && aref == 1) || (atst == 7 && aref == 0))) return 0;
    uint32_t fbmsk = (uint32_t)(k->frame >> 32);
    int rgb = (fbmsk & 0xFFFFFF) != 0xFFFFFF, aw = (fbmsk & 0xFF000000u) != 0xFF000000u;
    if (pass2 == 2 && aw) return 0;
    if (!rgb) return 2;
    if (!(k->prim_bits & 64)) return 0;            /* no blend: the failing pixels' colour is written */
    uint64_t al = k->alpha;
    int A = (int)(al & 3), B = (int)((al >> 2) & 3), C = (int)((al >> 4) & 3), D = (int)((al >> 6) & 3);
    if (A == B && D == 1) return 2;                /* Cd */
    if (C != 0 || D != 1) return 0;
    return (A == 0 && (B == 1 || B == 2)) || (A == 2 && B == 0) ? 2 : 0;
}
static int key_onepass_(const Key *k, int pass2);
static int key_onepass(const Key *k, int pass2)
{
    if (!pass2) return 0;
    int r = key_onepass_(k, pass2), none = key_p2_none(k, pass2);
    if (r == 1 || none == 1) return 1;             /* no test: the best */
    if (none == 4) return 4;                       /* no test either (rather than --onepass's reading one pass) */
    return r ? r : none;                           /* (--onepass's one pass reads the target: no discard) */
}
static int key_onepass_(const Key *k, int pass2)
{
    if (!ff12_gpu_onepass) return 0;
    int zw = (int)((k->test >> 16) & 1) && !((k->zbuf >> 32) & 1);
    uint32_t fbmsk = (uint32_t)(k->frame >> 32);
    int cmask = ((fbmsk & 0xFF) != 0xFF) | ((fbmsk & 0xFF00) != 0xFF00) << 1 | ((fbmsk & 0xFF0000) != 0xFF0000) << 2 |
                ((fbmsk & 0xFF000000u) != 0xFF000000u) << 3;
    if ((pass2 == 2 && !zw) || (pass2 == 3 && !zw && !(cmask & 8)) || (pass2 == 1 && !cmask)) return 1;
    if (pass2 == 1 && !zw) return 2;
    /* --onepass 2 (a quality lever, not exact): FB_ONLY with depth writes drawn once with no test - its failing pixels
       write depth too (a see-through fringe then hides what is drawn behind it later) */
    if (ff12_gpu_onepass >= 2 && pass2 == 2 && zw) return 1;
    return be_onepass_ok(pass2, zw, cmask) ? 3 : 0;
}
/* debug: FF12_P2HIST=<from frame>: the two-pass draws by their pass-2 state (pass2, depth writes, depth test, alpha
   test and reference, blend, alpha fix, colour mask, native kind, texture kind, TFX/TCC), with batches, runs and
   triangles, the most triangles first (every 300 frames) */
typedef struct { uint64_t key, n, runs, tris; } P2h;
static void p2hist(const BeDraw *d, int nat, int nrun, int ni)
{
    static long long from = -2;
    static P2h h[256];
    static uint64_t last;
    if (from == -2) { const char *e = getenv("FF12_P2HIST"); from = e ? atoll(e) : -1; }
    if (from < 0 || (long long)hle_frame < from) return;
    int af = d->afix < -400.0f && d->afix > -600.0f ? 3 : d->afix < -1.5f ? 1 : d->afix >= 0.0f ? 2 : 0;
    int tk = d->tex_rt ? 3 : d->palon > 1.5f ? 4 : d->palon > 0.5f ? 2 : d->tex ? 1 : 0;
    uint64_t key = (uint64_t)d->pass2 | (uint64_t)(d->zwrite != 0) << 2 | (uint64_t)d->depth << 3 |
                   (uint64_t)((int)d->atest[1] & 7) << 6 | (uint64_t)((int)d->atest[2] & 255) << 9 |
                   (uint64_t)(d->blend != 0) << 17 | (uint64_t)(d->beq & 1) << 18 | (uint64_t)(d->bsrc & 7) << 19 |
                   (uint64_t)(d->bdst & 7) << 22 | (uint64_t)af << 25 | (uint64_t)(d->cmask & 15) << 27 |
                   (uint64_t)nat << 31 | (uint64_t)tk << 33 | (uint64_t)((int)d->mode[0] & 3) << 36 |
                   (uint64_t)(d->mode[1] > 0.5f) << 38 | (uint64_t)(d->date & 3) << 39;
    unsigned s = (unsigned)((key * 0x9E3779B97F4A7C15ull) >> 56);
    for (int i = 0; i < 256; i++, s = (s + 1) & 255)
        if (!h[s].n || h[s].key == key) {
            h[s].key = key; h[s].n++; h[s].runs += (uint64_t)(nrun + 1); h[s].tris += (uint64_t)ni / 3;
            break;
        }
    if (hle_frame < last + 300) return;
    last = hle_frame;
    for (int out = 0; out < 24; out++) {
        int b = -1;
        for (int i = 0; i < 256; i++) if (h[i].n && (b < 0 || h[i].tris > h[b].tris)) b = i;
        if (b < 0) break;
        uint64_t k = h[b].key;
        LOG("P2HIST f%llu: pass2 %d zw %d ztst %d atst %d aref %3d blend %d eq %d s %d d %d afix %d cmask %x nat %d tex %d "
            "tfx %d tcc %d date %d: %llu batches %llu runs %llu tris\n", (unsigned long long)hle_frame, (int)(k & 3),
            (int)(k >> 2 & 1), (int)(k >> 3 & 7), (int)(k >> 6 & 7), (int)(k >> 9 & 255), (int)(k >> 17 & 1),
            (int)(k >> 18 & 1), (int)(k >> 19 & 7), (int)(k >> 22 & 7), (int)(k >> 25 & 3), (int)(k >> 27 & 15),
            (int)(k >> 31 & 3), (int)(k >> 33 & 7), (int)(k >> 36 & 3), (int)(k >> 38 & 1), (int)(k >> 39 & 3),
            (unsigned long long)h[b].n, (unsigned long long)h[b].runs, (unsigned long long)h[b].tris);
        h[b].n = 0;
    }
    memset(h, 0, sizeof h);
}

/* the batch's primitives must not overlap across a soft boundary: a second pass over them all follows */
static int two_pass(const Key *k)
{
    int p2 = key_pass2(k);
    return p2 && !key_onepass(k, p2);
}
/* --twopass2 N (host FF12_TWOPASS2=N, default 0): faster orderings of the two-pass alpha tests, NOT exact (they change
   pixels only where a draw's own primitives overlap, or where a failing pixel lies exactly at the depth already in the
   buffer; an experiment for the user's visual judgement). Bits:
   1 (back-ends): the second pass's depth test strict where the first pass wrote depth - GEQUAL as GREATER, ALWAYS as
     NOTEQUAL (GREATER already is): the pixels the first pass drew hold the fragment's own depth, so the second pass
     rejects them in the depth test before shading (today it shades them again and then discards / keeps them). Exact
     for ZB_ONLY (an equal depth written again is the same depth); FB_ONLY / RGB_ONLY lose a failing pixel exactly
     coplanar with what is there.
   2 (front end): a two-pass batch is not split into runs (nor flushed) at soft boundaries (CLUT loads that change
     nothing, key normalisation): its later primitives join the run, so the back-end draws the first pass of all of
     them, then the second pass of all (the --cchar path's order). Where a later primitive overlaps an earlier one's
     failing pixels the later one now wins over them (the fringe order). */
int ff12_twopass2 = -1;
int ff12_gpu_twopass2_on(void)
{
    if (ff12_twopass2 < 0) { const char *e = getenv("FF12_TWOPASS2"); ff12_twopass2 = e ? atoi(e) : FF12_DEF_TWOPASS2; }
    return ff12_twopass2 > 0;
}
static uint64_t cnt_tp2_soft;                      /* --twopass2 2: soft boundaries a two-pass batch went on over */
/* a two-pass batch that has to keep its primitives' order at soft boundaries (runs / flushes): not with --twopass2 2 */
static int two_pass_ord(const Key *k)
{
    if (!two_pass(k)) return 0;
    if (ff12_twopass2 < 0) ff12_gpu_twopass2_on();
    if (ff12_twopass2 & 2) { cnt_tp2_soft++; return 0; }
    return 1;
}

/* ---- why batches end (flushes by reason; the reason is set just before the flush call) */
static const char *const fr_name[FR_N] = {"other", "key", "full", "GS->native", "native->GS", "native kind",
    "native uniforms", "soft-boundary split", "CLUT load (CSM2/overlap)", "CLUT changed", "memory written",
    "read-back", "copy materialised", "GPU copy", "block shuffle", "display", "B2 record", "B2: the queued batch first"};
static uint64_t fr_cnt[FR_N], fr_draws;            /* flushes by reason; back-end draws (passes x runs) */
/* key changes by field (--flushwhy): bit masks of the fields that differ */
enum { KF_FB, KF_FBMSK, KF_ZBUF, KF_TEST, KF_ALPHA, KF_TEX, KF_TFX, KF_CLUTF, KF_CLAMP, KF_SCISSOR, KF_TEXA, KF_CLUTV,
       KF_PRIM, KF_MISC, KF_N };
static const char *const kf_name[KF_N] = {"FRAME target", "FBMSK", "ZBUF", "TEST", "ALPHA", "TEX0 texture",
    "TEX0 TCC/TFX", "TEX0 CLUT fields", "CLAMP", "SCISSOR", "TEXA", "CLUT contents", "PRIM TME/ABE/FST", "FBA/PABE/COLCLAMP"};
static uint32_t kf_mask[1 << KF_N];
static uint64_t kf_aba, kf_norm_same, kf_clamp_rc;  /* back to the key 2 batches ago; same once normalised; REGION_CLAMP */
static uint64_t nu_cnt[2][8];                      /* native uniform changes: [kind - 1][part] */
static Key kf_prev;                                /* the batch key before bkey */
static unsigned kf_hold[16];                       /* (the stats' top list) */
static uint32_t kf_holdn[16];
static void key_norm(Key *k);
static void fr_keydiff(const Key *a, const Key *b)  /* a: the new key, b: the batch's */
{
    unsigned m = 0;
    if ((a->frame ^ b->frame) & 0xFFFFFFFFull) m |= 1u << KF_FB;
    if ((a->frame ^ b->frame) >> 32) m |= 1u << KF_FBMSK;
    if (a->zbuf != b->zbuf) m |= 1u << KF_ZBUF;
    if (a->test != b->test) m |= 1u << KF_TEST;
    if (a->alpha != b->alpha) m |= 1u << KF_ALPHA;
    if ((a->tex0 ^ b->tex0) & 0x3FFFFFFFFull) m |= 1u << KF_TEX;
    if ((a->tex0 ^ b->tex0) & 0x1C00000000ull) m |= 1u << KF_TFX;
    if ((a->tex0 ^ b->tex0) >> 37) m |= 1u << KF_CLUTF;
    if (a->clamp != b->clamp) m |= 1u << KF_CLAMP;
    if (a->scissor != b->scissor) m |= 1u << KF_SCISSOR;
    if (a->texa != b->texa) m |= 1u << KF_TEXA;
    if (a->clut_ver != b->clut_ver) m |= 1u << KF_CLUTV;
    if (a->prim_bits != b->prim_bits) m |= 1u << KF_PRIM;
    if (a->fba != b->fba || a->pabe != b->pabe || a->colclamp != b->colclamp) m |= 1u << KF_MISC;
    kf_mask[m]++;
    if (!memcmp(a, &kf_prev, sizeof *a)) kf_aba++;
    Key x = *a, y = *b;
    key_norm(&x); key_norm(&y);
    if (!memcmp(&x, &y, sizeof x)) kf_norm_same++;
    if (((a->clamp & 3) == 2 || ((a->clamp >> 2) & 3) == 2) && (m & (1u << KF_CLAMP))) kf_clamp_rc++;
}
/* --ptcen F[:N] (batch 8 FX0, default 0; host FF12_PTCEN=F[:N]; a census, no behaviour change): the particle class's
   batches over frames [F, F+N) (N default 500), logged as PTCEN lines when the window closes. The class (pt_class):
   textured with the CLUT (T8 / T4), blended, depth-tested GEQUAL / GREATER and writing no depth (ZMSK, or the alpha
   test NEVER with AFAIL FB_ONLY) - the spells' flame particles (BATCH8 fact 1: TEST 0x51001, ALPHA 0x44 / 0x48).
   Counted: the class's batches and vertices, why each ended (flush reasons; for key changes the fields that differed,
   TEX1's class / --tfrows tag included, and whether the next key was the class too or the one 2 batches ago), its
   ALPHA values, the atlas rows a batch held, CLUT changes met while such a batch was queued; and for FX2 the readers
   of a target's destination alpha after the class drew into it in the same frame (DATE, a blend with C = Ad, the
   target sampled as a CT32 texture with TCC) */
static long long ptc_f0 = -2, ptc_f1;
static int ptc_done;
static uint64_t ptc_b, ptc_v, ptc_why[FR_N], ptc_kf[1 << 15], ptc_cc, ptc_aba, ptc_ccl, ptc_ccl_kept, ptc_alpha[4],
    ptc_rows[6], ptc_rd[4], ptc_rdf, ptc_frames, ptc_b2b, ptc_lin, ptc_fge;
static uint64_t ptc_fr = ~0ull;                    /* (the frame whose class targets are noted) */
static uint32_t ptc_fbp[2];                        /* (this frame's class targets: FBP + 1, 0 none) */
static int ptc_frd;
static int ptc_on(void)
{
    if (__builtin_expect(ptc_f0 == -2, 0)) {
        const char *e = getenv("FF12_PTCEN");
        ptc_f0 = -1;
        if (e) { long long n = 500; ptc_f0 = atoll(e); const char *c = strchr(e, ':'); if (c) n = atoll(c + 1); ptc_f1 = ptc_f0 + n; }
    }
    return ptc_f0 >= 0 && (long long)hle_frame >= ptc_f0 && !ptc_done;
}
int ff12_gpu_ptcen_arg(const char *v)               /* (--ptcen F[:N]) */
{
    long long n = 500;
    ptc_f0 = atoll(v);
    const char *c = strchr(v, ':');
    if (c) n = atoll(c + 1);
    ptc_f1 = ptc_f0 + n;
    return 1;
}
static int pt_class(const Key *k)
{
    if ((k->prim_bits & (16 | 64)) != (16 | 64)) return 0;
    int psm = (int)((k->tex0 >> 20) & 63);
    if (!(psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH)) return 0;
    uint32_t t = (uint32_t)k->test;
    int ztst = (int)((t >> 17) & 3);
    if (!(t & 0x10000) || (ztst != 2 && ztst != 3)) return 0;   /* (ZTE, GEQUAL / GREATER) */
    int nozw = (int)((k->zbuf >> 32) & 1) || ((t & 1) && ((t >> 1) & 7) == 0 && ((t >> 12) & 3) == 1);
    return nozw;
}
static unsigned ptc_mask(const Key *a, const Key *b)   /* fr_keydiff's fields, + bit 14: TEX1's class / --tfrows tag */
{
    unsigned m = 0;
    if ((a->frame ^ b->frame) & 0xFFFFFFFFull) m |= 1u << KF_FB;
    if ((a->frame ^ b->frame) >> 32) m |= 1u << KF_FBMSK;
    if (a->zbuf != b->zbuf) m |= 1u << KF_ZBUF;
    if (a->test != b->test) m |= 1u << KF_TEST;
    if (a->alpha != b->alpha) m |= 1u << KF_ALPHA;
    if ((a->tex0 ^ b->tex0) & 0x3FFFFFFFFull) m |= 1u << KF_TEX;
    if ((a->tex0 ^ b->tex0) & 0x1C00000000ull) m |= 1u << KF_TFX;
    if ((a->tex0 ^ b->tex0) >> 37) m |= 1u << KF_CLUTF;
    if (a->clamp != b->clamp) m |= 1u << KF_CLAMP;
    if (a->scissor != b->scissor) m |= 1u << KF_SCISSOR;
    if (a->texa != b->texa) m |= 1u << KF_TEXA;
    if (a->clut_ver != b->clut_ver) m |= 1u << KF_CLUTV;
    if (a->prim_bits != b->prim_bits) m |= 1u << KF_PRIM;
    if (a->fba != b->fba || a->pabe != b->pabe || a->colclamp != b->colclamp || a->ntex != b->ntex || a->fogc != b->fogc ||
        a->fogf != b->fogf) m |= 1u << KF_MISC;
    if (a->kpad != b->kpad) m |= 1u << 14;
    return m;
}
static Key ptc_prev;                               /* (the class batch's key before the queued one) */
static void ptc_key(const Key *k)                  /* a key change ends the queued batch (fr_gs / fr_nat) */
{
    if (!ptc_on() || !pt_class(&bkey)) return;
    ptc_kf[ptc_mask(k, &bkey) & 0x7FFF]++;
    ptc_cc += pt_class(k);
    ptc_aba += !memcmp(k, &ptc_prev, sizeof *k);
}
static void ptc_report(void);
static void ptc_flush(int why, int rows)           /* (ff12_gpu_flush: the queued batch, before it is drawn) */
{
    if (!ptc_on()) return;
    if ((long long)hle_frame >= ptc_f1) { ptc_report(); ptc_done = 1; return; }
    if (!bkey_ok || nnv) return;
    if (hle_frame != ptc_fr) { ptc_fr = hle_frame; ptc_fbp[0] = ptc_fbp[1] = 0; ptc_rdf += ptc_frd; ptc_frd = 0; }
    uint32_t fbp = (uint32_t)(bkey.frame & 511) + 1;
    if (pt_class(&bkey)) {
        if (!ptc_fbp[0] && !ptc_fbp[1]) ptc_frames++;
        if (ptc_fbp[0] != fbp && ptc_fbp[1] != fbp) ptc_fbp[ptc_fbp[0] ? 1 : 0] = fbp;
        ptc_b++; ptc_v += (uint64_t)nbv; ptc_why[why]++;
        uint32_t a = (uint32_t)bkey.alpha & 0xFF;
        ptc_alpha[a == 0x44 ? 0 : a == 0x48 ? 1 : a == 0x42 ? 2 : 3]++;
        ptc_rows[rows < 0 ? 0 : rows > 5 ? 5 : rows]++;
        ptc_lin += (bkey.kpad & TF_LIN) != 0; ptc_fge += (bkey.prim_bits & 32) != 0;
        ptc_prev = bkey;
        return;
    }
    if (!ptc_fbp[0] && !ptc_fbp[1]) return;
    int on = fbp == ptc_fbp[0] || fbp == ptc_fbp[1], r = 0;
    uint32_t t = (uint32_t)bkey.test, a = (uint32_t)bkey.alpha;
    if (on && (t & 0x4000)) { ptc_rd[0]++; r = 1; }                         /* DATE */
    if (on && (bkey.prim_bits & 64) && ((a >> 4) & 3) == 1) { ptc_rd[1]++; r = 1; }   /* C = Ad */
    if (bkey.prim_bits & 16) {                     /* a class target sampled with its alpha */
        uint32_t tbp = (uint32_t)(bkey.tex0 & 0x3FFF), tp = (uint32_t)((bkey.tex0 >> 20) & 63);
        for (int i = 0; i < 2; i++)
            if (ptc_fbp[i] && tbp == (ptc_fbp[i] - 1) * 32 && tp == CT32 && ((bkey.tex0 >> 34) & 1)) { ptc_rd[2]++; r = 1; }
    }
    if (r) {
        ptc_frd = 1;
        static int lim = 12;
        if (lim > 0) {
            lim--;
            char nm[96] = "";
#ifndef HLE_VITA
            extern const char *ff12_gsp_tag_name(uint16_t tag, char *b, size_t n);
            ff12_gsp_tag_name(gsp_btag_now(), nm, sizeof nm);
#endif
            LOG("PTCEN reader f%llu %s: FRAME %llx TEST %llx ALPHA %llx TEX0 %llx prim %x nv %d box %.0f,%.0f-%.0f,%.0f\n",
                (unsigned long long)hle_frame, nm, (unsigned long long)bkey.frame, (unsigned long long)bkey.test,
                (unsigned long long)bkey.alpha, (unsigned long long)bkey.tex0, bkey.prim_bits, nbv, bb_x0, bb_y0, bb_x1, bb_y1);
        }
    }
    ptc_b2b++;
}
static void ptc_clut(int kept)                     /* a CLUT change met while a class batch was queued */
{
    if (!ptc_on() || !bkey_ok || nnv || !pt_class(&bkey)) return;
    ptc_ccl++; ptc_ccl_kept += kept;
}
static void ptc_report(void)
{
    char line[1200];
    uint64_t nk = 0;
    for (unsigned m = 0; m < (1u << 15); m++) nk += ptc_kf[m];
    int o = snprintf(line, sizeof line, "PTCEN f%lld-%lld: class batches %llu (%llu verts, %.1f a batch) in %llu frames; ended by:",
                     ptc_f0, ptc_f1, (unsigned long long)ptc_b, (unsigned long long)ptc_v, ptc_b ? (double)ptc_v / ptc_b : 0.0,
                     (unsigned long long)ptc_frames);
    for (int i = 0; i < FR_N && o < (int)sizeof line - 64; i++)
        if (ptc_why[i]) o += snprintf(line + o, sizeof line - (size_t)o, " %s %llu,", fr_name[i], (unsigned long long)ptc_why[i]);
    LOG("%s\n", line);
    LOG("PTCEN key changes %llu: the next key the class too %llu, the key 2 class batches ago %llu; ALPHA 44 %llu 48 %llu 42 %llu "
        "other %llu; atlas rows a batch (tfrows count 0..4, 5 more) %llu %llu %llu %llu %llu %llu; CLUT changes met %llu (kept "
        "by the atlas %llu)\n", (unsigned long long)nk, (unsigned long long)ptc_cc, (unsigned long long)ptc_aba,
        (unsigned long long)ptc_alpha[0], (unsigned long long)ptc_alpha[1], (unsigned long long)ptc_alpha[2],
        (unsigned long long)ptc_alpha[3], (unsigned long long)ptc_rows[0], (unsigned long long)ptc_rows[1],
        (unsigned long long)ptc_rows[2], (unsigned long long)ptc_rows[3], (unsigned long long)ptc_rows[4],
        (unsigned long long)ptc_rows[5], (unsigned long long)ptc_ccl, (unsigned long long)ptc_ccl_kept);
    LOG("PTCEN FX2 dest-alpha readers after the class in a frame: DATE %llu, blend C = Ad %llu, target sampled CT32 + TCC %llu; "
        "frames with any %llu of %llu; other batches after the class %llu; class batches bilinear %llu, FGE %llu\n", (unsigned long long)ptc_rd[0],
        (unsigned long long)ptc_rd[1], (unsigned long long)ptc_rd[2], (unsigned long long)(ptc_rdf + ptc_frd),
        (unsigned long long)ptc_frames, (unsigned long long)ptc_b2b, (unsigned long long)ptc_lin, (unsigned long long)ptc_fge);
    static const char *const kn15 = "TEX1 class / tfrows tag";
    for (int r = 0; r < 12; r++) {
        unsigned best = 0;
        for (unsigned m = 1; m < (1u << 15); m++) if (ptc_kf[m] > ptc_kf[best]) best = m;
        if (!best || !ptc_kf[best]) break;
        o = snprintf(line, sizeof line, "PTCEN   KEYDIFF %8llu:", (unsigned long long)ptc_kf[best]);
        for (int b = 0; b < 15; b++)
            if (best & (1u << b)) o += snprintf(line + o, sizeof line - (size_t)o, " %s;", b < KF_N ? kf_name[b] : kn15);
        LOG("%s\n", line);
        ptc_kf[best] = 0;
    }
}
/* --ptskip N (batch 8 FX0 b, default 0; a DEBUG bound, the picture is wrong): the particle class (pt_class) - bits:
   1 its batches get no back-end draw (all GS-side work kept: keys, flushes, textures, palettes, vertices); 2 only its
   ALPHA 0x48 (additive) batches, 4 only its 0x44 (over) ones; 8 a class draw meeting a queued class batch takes that
   batch's ALPHA (no ALPHA break: the bound of one blend state, FX2); 16 also its texture (TEX0's TBP / TBW / size,
   CLAMP, TEX1's class: the bound of a texture atlas). Read with the switches; device plain runs, HB speed */
int ff12_ptskip;
#ifdef HLE_VITA
extern int ff12_pt_cur, ff12_ptdbg, ff12_ptlayer;   /* (batch 8 FX3: vita/ff12_gpu_gxm.c --ptdbg / --ptlayer) */
#endif
/* --fblean (batch 10 GL1b; vita/ff12_gpu_gxm.c): the full-screen feedback class's state - textured and blended, the
   texture the frame target itself (TBP = FBP's, CT32 / CT24), no depth test (ZTE 0 or ZTST ALWAYS) */
extern int ff12_fblean, ff12_fb_cur;
static inline int fb_class(const Key *k)
{
    if ((k->prim_bits & (16 | 64)) != (16 | 64)) return 0;
    int psm = (int)((k->tex0 >> 20) & 63);
    if (psm != CT32 && psm != CT24) return 0;
    if ((uint32_t)(k->tex0 & 0x3FFF) != (uint32_t)(k->frame & 511) * 32u) return 0;
    uint32_t t = (uint32_t)k->test;
    return !(t & 0x10000) || ((t >> 17) & 3) == 1;
}
static inline int pt_skipdraw(const Key *k)
{
    if (__builtin_expect(!(ff12_ptskip & 7), 1) || !pt_class(k)) return 0;
    uint32_t a = (uint32_t)k->alpha & 0xFF;
    return (ff12_ptskip & 1) || ((ff12_ptskip & 2) && a == 0x48) || ((ff12_ptskip & 4) && a == 0x44);
}
static void pt_merge(Key *k)                       /* (ca_key, an atlas key: bits 8 / 16) */
{
    if (!bkey_ok || nnv || !nbv || !pt_class(&bkey) || !pt_class(k)) return;
    k->alpha = bkey.alpha;
    if (ff12_ptskip & 16) {
        k->tex0 = (k->tex0 & ~0x3FFFFFFFFull) | (bkey.tex0 & 0x3FFFFFFFFull);
        k->clamp = bkey.clamp;
        k->kpad = bkey.kpad;
    }
}
/* --texfilt: batches ended by a key that differs from the queued batch's only in TEX1's class */
static uint64_t tf_splits, tf_b2diff, tf_splits2[8];   /* (tf_splits2: by native kind, 0 GS) */
static void tf_split_note(const Key *a)
{
    if (ff12_texfilt <= 0 || !bkey_ok || a->kpad == bkey.kpad) return;
    Key x = *a;
    x.kpad = bkey.kpad;
    if (!memcmp(&x, &bkey, sizeof x)) tf_splits++;
}
/* a GS draw ends the batch (before its flush): why */
static void fr_gs(const Key *k, int full)
{
    if (!nbv && !nnv) return;
    if (nnv) fr_cur = FR_N2G;
    else if (!bkey_ok) fr_cur = FR_OTHER;
    else if (memcmp(k, &bkey, sizeof *k)) { fr_cur = FR_KEY; tf_split_note(k); if (flushwhy_on()) fr_keydiff(k, &bkey); ptc_key(k); }
    else fr_cur = full ? FR_FULL : FR_OTHER;
}
static void fr_newkey(void)                        /* (before bkey is replaced) */
{
    if (flushwhy_on()) kf_prev = bkey;
    if (msv_hold && !nbv) msv_drop();              /* (--msvown: a new key's batch in the room unless bk_raw picks again) */
}
/* a native draw ends the batch: why (kind 1 or 2; part: which uniforms differ, else -1) */
static void fr_nat(const Key *k, int kind, int full, int part)
{
    if (!nbv && !nnv) return;
    if (nbv) fr_cur = FR_G2N;
    else if (!bkey_ok) fr_cur = FR_OTHER;
    else if (memcmp(k, &bkey, sizeof *k)) { fr_cur = FR_KEY; tf_split_note(k); if (flushwhy_on()) fr_keydiff(k, &bkey); ptc_key(k); }
    else if (nkind != kind) fr_cur = FR_NKIND;
    else if (full) fr_cur = FR_FULL;
    else { fr_cur = FR_NUNI; if (part >= 0) nu_cnt[kind - 1][part & 7]++; }
}
extern uint64_t po_why[6];
/* B2's fast flush (ff12_gpu_b2_native; host FF12_B2FAST=0: off): a B2 record that comes right after the last one's
   flush - no GS-side work between (ff12_gs_ev: bumped by every GS-side entry but B2 records) - with the same key is
   drawn with that flush's BeDraw: the same target, depth buffer, blend, texture and palette (its sampled texels
   inside the last flush's), without their lookups; the page marking and the lazy writes as the flush does them */
uint32_t ff12_gs_ev;
typedef struct { int ok; uint32_t ev; Key key; BeDraw d; Rt *r; int tfr[4]; int eta[2]; } B2C;
static void ch_put(const B2C *c);                  /* (CH1, below) */
static B2C b2c;
/* --charrec 1 (charrec 2026-11-11; host FF12_CHARREC; default 0): B2's fast flush for character (kind 4) batches from the
   last K4C_N full flushes' states instead of the last one only, also for a batch that samples a render target. Golden
   9's Firemane draws its chunks as pairs - a pass on its texture, then a pass sampling the frame (tex_rt) - so the
   single kept state never matched (the last flush was always the pair's other half, or sampled a target: refused):
   ~13 % of kind-4 flushes went fast, with a 2-entry cache ~85 % would (host K4SIM, f5500-13000). The states are the
   full flush's for the same key with no GS-side work since (ff12_gs_ev, as b2c) and only kind-4 flushes since (any
   other flush, fast or full, empties the cache: it could draw into a target an entry samples); a target sampled is
   the back-end's to copy (self copies decided per draw from the BeDraw), the GS side keeps nothing else for it.
   Exact: the same BeDraw the full flush makes (host FF12_CHARREC_CHECK=1: each hit compared with the full flush's).
   Bit 8 (debug, a bound): kind-4 batches taken and flushed but not drawn by the back-end (be_draw_char skipped) */
int ff12_charrec = -1;
#define K4C_N 4
static B2C k4c[K4C_N];                             /* most recent first */
static int k4c_n;
static const B2C *k4c_chk;                         /* (FF12_CHARREC_CHECK: the hit to compare with the full flush) */
static uint64_t cnt_k4c[7];                        /* hits, hits sampling a target, misses, cache emptied, checked, check mismatches,
                                                      checked with another texel range */
static int charrec_on(void)
{
    if (ff12_charrec < 0) { const char *e = getenv("FF12_CHARREC"); ff12_charrec = e ? atoi(e) : FF12_DEF_CHARREC; }
    return ff12_charrec > 0;
}
#ifndef HLE_VITA
static int k4c_check(void) { static int c = -1; if (c < 0) { const char *e = getenv("FF12_CHARREC_CHECK"); c = e && atoi(e) > 0; } return c; }
#else
static inline int k4c_check(void) { return 0; }
#endif
static void k4c_put(const B2C *c)
{
    int i = 0;
    while (i < k4c_n && memcmp(&k4c[i].key, &c->key, sizeof c->key)) i++;
    if (i == k4c_n) i = k4c_n < K4C_N ? k4c_n++ : K4C_N - 1;
    if (i) memmove(&k4c[1], &k4c[0], (size_t)i * sizeof k4c[0]);
    k4c[0] = *c;
}
static void k4c_clear(void) { if (k4c_n) { k4c_n = 0; cnt_k4c[3]++; } }
#ifndef HLE_VITA
/* CH0 census (host FF12_CHCEN=1, lane CH stage 0): for each kind-4 batch that takes the full flush, why B2's fast flush
   refused it (ch0_why: 1 no kept state with its key, 2 kept but GS-side work since, 3 texels outside, 4 not ok / other)
   and whether the full flush's state equals the last full flush's state for the same key kept in a 64-entry table that
   neither GS-side work nor other flushes clear (what a resolve-once char path could reuse), by BeDraw field */
static int ch0_cen = -1, ch0_why;
#define CH0_NS 48
static int ch0_sl[CH0_NS], ch0_nsl;                /* the sites' lines; ch0_sc: bumps by site, ch0_ofl: other-kind flushes */
static uint32_t ch0_sc[CH0_NS + 2];
static uint64_t ch0_sh[CH0_NS + 2], ch0_sh0, ch0_shn;
void ch0_ev_site(int line)
{
    int i = 0;
    while (i < ch0_nsl && ch0_sl[i] != line) i++;
    if (i == ch0_nsl && ch0_nsl < CH0_NS) ch0_sl[ch0_nsl++] = line;
    if (i < CH0_NS) ch0_sc[i]++;
}
static struct { Key key; BeDraw d; Rt *r; uint64_t ser; uint32_t sc[CH0_NS + 2]; uint32_t ev; } ch0_tab[64];
static int ch0_tn;
static uint64_t ch0_c[5][4], ch0_df[8], ch0_ser, ch0_side[4];
static int ch0_cen_on(void) { if (ch0_cen < 0) { const char *e = getenv("FF12_CHCEN"); ch0_cen = e && atoi(e); } return ch0_cen; }
static void ch0_cen_state(const Key *k, const BeDraw *d, Rt *r)
{
    int w = ch0_why < 0 || ch0_why > 4 ? 0 : ch0_why;
    ch0_why = 0;
    int i = 0;
    while (i < ch0_tn && memcmp(&ch0_tab[i].key, k, sizeof *k)) i++;
    if (i == ch0_tn) {
        ch0_c[w][0]++;
        if (ch0_tn < 64) i = ch0_tn++;
        else { i = 0; for (int j = 1; j < 64; j++) if (ch0_tab[j].ser < ch0_tab[i].ser) i = j; }
    } else {
        BeDraw a = *d, b = ch0_tab[i].d;
        if (!memcmp(&a, &b, sizeof a) && r == ch0_tab[i].r) {
            ch0_c[w][1]++;
            if (w == 1 || w == 2) {                /* (what came between: by site; [CH0_NS] other-kind flushes) */
                int any = 0;
                ch0_sc[CH0_NS + 1] = ff12_gs_ev;
                for (int q = 0; q <= CH0_NS; q++) if (ch0_sc[q] != ch0_tab[i].sc[q]) { ch0_sh[q]++; any = 1; }
                if (!any) ch0_sh0 += ff12_gs_ev == ch0_tab[i].ev ? 1 : 0;
                if (!any && ff12_gs_ev != ch0_tab[i].ev) ch0_sh[CH0_NS + 1]++;   /* (another file's bump) */
                ch0_shn++;
            }
        }
        else {
            ch0_c[w][2]++;
            if (r != ch0_tab[i].r || a.rt != b.rt) ch0_df[0]++;
            if (a.zb != b.zb) ch0_df[1]++;
            if (a.tex != b.tex) ch0_df[2]++;
            if (a.pal != b.pal || a.palon != b.palon) ch0_df[3]++;
            a.rt = b.rt; a.zb = b.zb; a.tex = b.tex; a.pal = b.pal; a.palon = b.palon;
            if (memcmp(&a, &b, sizeof a)) ch0_df[4]++;
        }
    }
    ch0_tab[i].key = *k; ch0_tab[i].d = *d; ch0_tab[i].r = r; ch0_tab[i].ser = ++ch0_ser;
    memcpy(ch0_tab[i].sc, ch0_sc, sizeof ch0_sc); ch0_tab[i].ev = ff12_gs_ev;
    static uint64_t said;
    if (hle_frame / 600 != said) {
        said = hle_frame / 600;
        static const char *const wn[5] = {"?", "no kept state", "GS work since", "texels", "other"};
        for (int x = 0; x < 5; x++)
            if (ch0_c[x][0] + ch0_c[x][1] + ch0_c[x][2])
                LOG("CHCEN f%llu char full flushes, fast refused by %s: key new to the 64 table %llu, state equal to its last %llu, "
                    "differing %llu\n", (unsigned long long)hle_frame, wn[x], (unsigned long long)ch0_c[x][0],
                    (unsigned long long)ch0_c[x][1], (unsigned long long)ch0_c[x][2]);
        LOG("CHCEN f%llu differing fields: target %llu, depth %llu, texture %llu, palette %llu, other %llu; side work in char full "
            "flushes: target upload %llu, copies live %llu, GPU CLUT guard %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)ch0_df[0], (unsigned long long)ch0_df[1], (unsigned long long)ch0_df[2],
            (unsigned long long)ch0_df[3], (unsigned long long)ch0_df[4], (unsigned long long)ch0_side[0],
            (unsigned long long)ch0_side[1], (unsigned long long)ch0_side[2]);
        {
            char o[1200]; int w2 = 0;
            for (int q = 0; q < ch0_nsl && w2 < 1100; q++) if (ch0_sh[q]) w2 += snprintf(o + w2, sizeof o - (size_t)w2, " l%d %llu", ch0_sl[q], (unsigned long long)ch0_sh[q]);
            LOG("CHCEN f%llu equal-state reuses after a miss %llu: nothing between %llu, other-kind flushes %llu, other files' bumps only %llu; "
                "bumps by line:%s\n", (unsigned long long)hle_frame, (unsigned long long)ch0_shn, (unsigned long long)ch0_sh0,
                (unsigned long long)ch0_sh[CH0_NS], (unsigned long long)ch0_sh[CH0_NS + 1], o);
            memset(ch0_sh, 0, sizeof ch0_sh); ch0_sh0 = ch0_shn = 0;
        }
        memset(ch0_c, 0, sizeof ch0_c); memset(ch0_df, 0, sizeof ch0_df); memset(ch0_side, 0, sizeof ch0_side);
    }
}
#define CH0_WHY(x) do { if (nkind == 4) ch0_why = (x); } while (0)
#define CH0_SIDE(i) do { if (ch0_cen > 0 && native && nkind == 4) ch0_side[i]++; } while (0)
#else
#define CH0_WHY(x) do { } while (0)
#define CH0_SIDE(i) do { } while (0)
#endif
/* --k4slot 1 (M4): the entries stay in their slots, k4c_ord lists the slots most recent first (a permutation of 0..K4C_N-1);
   a new state is built in its slot with one copy of b2c, not three copies and a memmove */
static uint8_t k4c_ord[K4C_N] = {0, 1, 2, 3};
#define K4C(i) (&k4c[b4m_k4slot > 0 ? k4c_ord[i] : (i)])
static B2C *k4c_slot(const Key *key)
{
    int i = 0;
    while (i < k4c_n && memcmp(&k4c[k4c_ord[i]].key, key, sizeof *key)) i++;
    if (i == k4c_n) i = k4c_n < K4C_N ? k4c_n++ : K4C_N - 1;
    uint8_t sl = k4c_ord[i];
    for (int j = i; j > 0; j--) k4c_ord[j] = k4c_ord[j - 1];
    k4c_ord[0] = sl;
    return &k4c[sl];
}
/* --b2cpy 1 (gsfight; host FF12_B2CPY; default 0): B2's fast flush also while lazy GPU copies are live (golden 2's
   fight: the post copies B -> 1e0 / 1b8 stay live all frame, so ~80 % of the env's batches took the full flush). Exact:
   a copy is made only by a GS-side transfer, which bumps ff12_gs_ev, and the fast flush needs ff12_gs_ev unchanged since
   the full flush whose state it reuses; that flush ran cpy_need for its target and texture (the same key's), so no
   live copy writes a page this batch draws on or samples (copies only end since: materialised or dropped) */
int ff12_b2cpy = -1;
static int b2cpy_on(void)
{
    if (ff12_b2cpy < 0) { const char *e = getenv("FF12_B2CPY"); ff12_b2cpy = e ? atoi(e) : FF12_DEF_B2CPY; }
    return ff12_b2cpy > 0;
}
/* --b2swap 1 (gsfight; host FF12_B2SWAP; default 0): B2's fast flush also for a batch whose key differs from the last
   full flush's only in its named env texture (--cenvn: TEX0's address / size / format / CLUT fields, CLAMP, the texture
   id; not TFX / TCC, not TEXA, not the CLUT's contents, both keys named textures): the env draws material after
   material into the same target with the same state, so ~half of its batches took the full flush for a texture
   change. The texture's part of the BeDraw is made as the full flush makes it for a named texture (b2_swap_apply:
   ct_use, the palette, sizes, offsets, modes, clamp rectangle, mip; its alpha range for env_proofs); everything else
   is the last full flush's, as for the same key. Exact: a named texture is drawn from its own GPU copy (no GS memory,
   no texel range), and the rest of the key is the same; refused (full flush) where a live lazy copy writes a page of
   the new TEX0 (the full flush would put it in memory first) */
int ff12_b2swap = -1;
static uint64_t cnt_b2_swap;
static int b2swap_on(void)
{
    if (ff12_b2swap < 0) { const char *e = getenv("FF12_B2SWAP"); ff12_b2swap = e ? atoi(e) : FF12_DEF_B2SWAP; }
    return ff12_b2swap > 0;
}
static int ct_use_ok_cpy;                          /* (b2_swap_tex: a live copy writes the texture's pages) */
static void b2s_acc(int p) { if (page_cpy[p]) ct_use_ok_cpy = 1; }
static CsTex *b2_swap_tex(const Key *a, const Key *b)   /* a: the last full flush's key, b: the batch's */
{
    if (!b2swap_on() || !(a->prim_bits & 16) || !(b->prim_bits & 16) || ff12_envdiag == 5) return NULL;
    if (!a->ntex || !b->ntex || ((a->ntex | b->ntex) & CENV_NTEX_CHECK) || ((a->clamp | b->clamp) & CLAMP_RV)) return NULL;
    Key x = *b;
    x.tex0 = (x.tex0 & 0x1C00000000ull) | (a->tex0 & ~0x1C00000000ull);   /* (TFX / TCC must be the same) */
    x.clamp = a->clamp; x.ntex = a->ntex;
    if (memcmp(&x, a, sizeof x)) return NULL;
    if (ncpy_live) {                               /* (as the full flush's cpy_need for its texture) */
        int ttw = 1 << ((b->tex0 >> 26) & 15), tth = 1 << ((b->tex0 >> 30) & 15);
        ct_use_ok_cpy = 0;
        for_pages((uint32_t)(b->tex0 & 0x3FFF), (uint32_t)((b->tex0 >> 14) & 63), (int)((b->tex0 >> 20) & 63), 0, 0,
                  ttw > 1024 ? 1024 : ttw, tth > 1024 ? 1024 : tth, b2s_acc);
        if (ct_use_ok_cpy) return NULL;
    }
    CsTex *nt = ct_use(b->ntex - 1, b->texa);
    return nt && nt->tex ? nt : NULL;
}
static void b2_swap_apply(BeDraw *d, const Key *k, const CsTex *nt)   /* (the full flush's texture part, nt's branch) */
{
    int tw = nt->tw, th = nt->th;
    d->tex = nt->tex;
    d->pal = nt->pal ? nt->pal : NULL;
    d->palon = nt->pal ? 1.0f : 0.0f;
    d->tsize[0] = (float)tw; d->tsize[1] = (float)th; d->tsize[2] = (float)tw; d->tsize[3] = (float)th;
    d->toff[0] = 0.0f; d->toff[1] = 0.0f; d->toff[2] = 255.0f; d->toff[3] = 1.0f;
    int wms = (int)(k->clamp & 3), wmt = (int)((k->clamp >> 2) & 3);
    d->mode[0] = (float)((k->tex0 >> 35) & 3); d->mode[1] = (float)((k->tex0 >> 34) & 1);
    d->mode[2] = (k->prim_bits & 256) ? 1.0f : 0.0f; d->mode[3] = (float)(wms + 4 * wmt);
    d->mip = ff12_envmip > 0 && wms != 3 && wmt != 3;
    d->clampr[0] = (float)((k->clamp >> 4) & 1023); d->clampr[1] = (float)((k->clamp >> 14) & 1023);
    d->clampr[2] = (float)((k->clamp >> 24) & 1023); d->clampr[3] = (float)((k->clamp >> 34) & 1023);
}
#ifndef HLE_VITA
static int b2c_nok;                                /* (host FF12_B2WHY: why b2c is not ok) */
#endif
static int b2_tfr[4];
static uint64_t cnt_b2_fast;
static int b2_q;                                   /* the queued native batch holds B2 records */
static int b2_fast(int why);
/* --upskip's refusals by cause (stats): busy - a lazy copy writing a page of it, write-through pending, shuffle queued, no block grid;
   written since - a target owns the page, the block written since, a page-wide event since, the queued batch draws there */
static uint64_t us_why[8];
int ff12_usk_why;                                  /* (debug FF12_USKLOG) the last check's verdict: 0 the same, 1 busy,
                                                      2 no record, 3 another record, 4 another hash, 5 a target owns the
                                                      page, 6 the block written since, 7 a page event since, 8 the queued
                                                      batch draws there; ff12_usk_wG: the block's generation (6) */
uint32_t ff12_usk_wG, ff12_usk_rG;
uint64_t ff12_usk_rH;                              /* the record's hash (--upskip 3) */
uint64_t ff12_usk_tgt;                             /* --upskip 2: checks passed with a page a target owns */
/* --upskip: may this transfer be skipped (its destination holds these bytes: see us_mark) */
int ff12_gpu_upskip_ok(uint64_t bb, uint64_t pos, uint64_t rg, uint64_t H, int hk)   /* hk: H is known */
{ MK_SYNC();
    if (!ff12_gpu_on) return 0;
    uint32_t bp = (uint32_t)((bb >> 32) & 0x3FFF), bw = (uint32_t)((bb >> 48) & 63);
    int psm = (int)((bb >> 56) & 63), x = (int)((pos >> 32) & 2047), y = (int)((pos >> 48) & 2047);
    int w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
    c3_before_page(bp);                            /* (--c3: as ff12_gpu_mem_written) */
    int bxs, bys, wide, s16;
    uint32_t bpw;
    /* a lazy copy alive refuses only where it writes a page this transfer writes (page_cpy, below): the transfer's
       path changes a copy only there (cpy_written_ct32 / cpy_need: the copies writing its pages; a copy's source is
       its GPU snapshot, not memory), so a skip elsewhere leaves every copy as the transfer would have */
    if (wt_n || shuf_n || w <= 0 || h <= 0 || !blk_geom(psm, bw, &bxs, &bys, &wide, &bpw, &s16)) {
        ff12_usk_gst[3]++;
        us_why[wt_n ? 1 : shuf_n ? 2 : 3]++;
        ff12_usk_why = 1;
        return 0;
    }
    UsRec *r = us_slot(bb, pos, rg);
    ff12_usk_rG = r->G;
    ff12_usk_rH = r->H;
    int anyt = 0;
    if (!r->G || r->bb != bb >> 32 || r->pos != pos >> 32 || r->rg != rg || (hk && r->H != H)) {
        ff12_usk_gst[1]++;
        ff12_usk_why = !r->G ? 2 : r->bb != bb >> 32 || r->pos != pos >> 32 || r->rg != rg ? 3 : 4;
        return 0;
    }
    int q = nbv || nnv;
    if (q) {                                       /* the queued batch's pages: its frame and depth under the scissor */
        if (!bkey_ok) { ff12_usk_gst[3]++; ff12_usk_why = 1; return 0; }
        const Key *k = &bkey;
        const int qh = b3g_uskqm > 0 && us_qk_ok && us_qk[0] == k->frame && us_qk[1] == k->zbuf && us_qk[2] == k->scissor;
        uint64_t qchk[8];
        if (qh) { cnt_b3g[0]++; if (b3g_uskqm >= 2) memcpy(qchk, us_qm, sizeof qchk); }
        if (!qh || b3g_uskqm >= 2) {               /* (--uskqm: the mask is a function of the key's frame, zbuf and scissor alone) */
            memset(us_qm, 0, sizeof us_qm);
            uint64_t sc = k->scissor;
            int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
            uint32_t fbw = (uint32_t)((k->frame >> 16) & 63);
            for_pages((uint32_t)(k->frame & 511) * 32, fbw, (int)((k->frame >> 24) & 63), sx0, sy0, sx1 - sx0 + 1, sy1 - sy0 + 1, us_qpage);
            for_pages((uint32_t)(k->zbuf & 511) * 32, fbw, (int)((k->zbuf >> 24) & 15) | 0x30, sx0, sy0, sx1 - sx0 + 1,
                      sy1 - sy0 + 1, us_qpage);
            if (qh && memcmp(qchk, us_qm, sizeof qchk)) { cnt_b3g[1]++; LOG("USKQM MISMATCH f%llu\n", (unsigned long long)hle_frame); }
            if (b3g_uskqm > 0) { us_qk[0] = k->frame; us_qk[1] = k->zbuf; us_qk[2] = k->scissor; us_qk_ok = 1; }
        }
    }
    int keeps = psm == CT24 || psm == Z24 || psm == T8H || psm == T4HL || psm == T4HH;
    us_tpn = 0;
    for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
        for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) {
            uint32_t a = blk_at(bp, bx, by, wide, bpw, s16) & 16383, p = a >> 5;
            if (ncpy_live && page_cpy[p]) {        /* a pending copy writes this page */
                ff12_usk_gst[3]++;
                us_why[0]++;
                ff12_usk_why = 1;
                return 0;
            }
            int tgt = page_rt[p] != 0;
            if (tgt && ff12_upskip >= 2) {         /* 2: a block the transfer writes whole, written through into a
                                                      CT32 target as it would be (us_tpb: its blocks there) */
                int whole = !keeps && x <= bx << bxs && x + w >= (bx + 1) << bxs && y <= by << bys && y + h >= (by + 1) << bys;
                int k = 0;
                while (k < us_tpn && us_tpp[k] != (int16_t)p) k++;
                if (k == us_tpn && k < US_TP) { us_tpp[k] = (int16_t)p; us_tpb[k] = 0; us_tpn++; }
                tgt = !whole || k == US_TP || rts[page_rt[p] - 1].psm != CT32;
                if (!tgt) us_tpb[k] |= 1u << (a & 31);
            }
            anyt |= page_rt[p] != 0;
            if (tgt || us_bgen[a] != r->G || us_pgen[p] > r->G || (q && (us_qm[p >> 6] >> (p & 63) & 1))) {
#ifndef HLE_VITA
                if (k2_diag > 0 && (int64_t)w * h >= 65536) {
                    static int lim = 60;
                    uint16_t id = k2_wi[a];
                    if (lim > 0 && !tgt && us_bgen[a] != r->G) {
                        lim--;
                        LOG("K2DIAG f%llu: upload bp %x bw %u psm %d %d,%d %dx%d block %x (blk %d,%d): gen %u vs record %u; last writer f%llu bp %x bw %u psm %d %d,%d %dx%d\n",
                            (unsigned long long)hle_frame, bp, bw, psm, x, y, w, h, a, bx, by, us_bgen[a], r->G,
                            (unsigned long long)k2_wr[id].fr, k2_wr[id].bp, k2_wr[id].bw, k2_wr[id].psm, k2_wr[id].x, k2_wr[id].y, k2_wr[id].w, k2_wr[id].h);
                    }
                }
#endif
                ff12_usk_gst[2]++;
                us_why[tgt ? 4 : us_bgen[a] != r->G ? 5 : us_pgen[p] > r->G ? 6 : 7]++;
                ff12_usk_why = tgt ? 5 : us_bgen[a] != r->G ? 6 : us_pgen[p] > r->G ? 7 : 8;
                ff12_usk_wG = tgt ? (uint32_t)rts[page_rt[p] - 1].fbp << 20 | rts[page_rt[p] - 1].fbw << 14 | p << 2 |
                                    (us_pgen[p] > r->G) << 1 | (us_bgen[a] != r->G) : us_bgen[a];   /* (5: the target, the page) */
                return 0;
            }
        }
    for (int k = 0; k < us_tpn; k++)
        if (us_tpb[k] == 0xFFFFFFFFu) {            /* (a target's page written whole: the transfer makes it memory's) */
            ff12_usk_gst[2]++;
            us_why[4]++;
            ff12_usk_why = 5;
            ff12_usk_wG = 0;
            return 0;
        }
    ff12_usk_why = 0;
    if (!hk) return 1;                             /* (at the TRXDIR without the hash: checked again at the end) */
    CH0_EV();                                  /* (B2: GS-side work, as before) */
    ff12_usk_gst[0]++;
    if (bc_on() && (int64_t)w * h >= BC_MINPX && (b5b_bigcen <= 1 || hle_frame >= (uint64_t)b5b_bigcen)) bc_st[22]++;   /* (--bigcen) */
    ff12_usk_tgt += anyt;
    return 1;
}
/* --upskip 2: a skip's bookkeeping, as the transfer's write-through leaves it - the blocks it writes on a target's pages
   are memory's too (page_mblk), not held in part (page_pblk); from the check that let it be skipped */
/* debug (host FF12_LZDIAG=1): the "mem written" flushes of a queued batch by what the transfer touches - [0] none of
   the batch's pages, [1] its texture's pages (not its frame / depth), [2] its frame / depth pages; of [1]: [3] the
   texture's content name the same after the transfer, [4] another, [5] not known (blocks without a name); [6..10] [1]
   by batch kind 0..4; [11] [0] untextured */
uint64_t ff12_lzd[16];
static uint64_t lzd_wm[8], lzd_fm[8], lzd_tm[8];
static void lzd_w(int p) { lzd_wm[(p >> 6) & 7] |= 1ull << (p & 63); }
static void lzd_f(int p) { lzd_fm[(p >> 6) & 7] |= 1ull << (p & 63); }
static void lzd_t(int p) { lzd_tm[(p >> 6) & 7] |= 1ull << (p & 63); }
static int lzd_pend, lzd_tw, lzd_th;
static uint64_t lzd_t0, lzd_cid;
static int lzd_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("FF12_LZDIAG"); on = e && *e == '1'; }
    return on;
}
static void lzd_pre(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (!lzd_on() || !(nbv || nnv) || !bkey_ok || w <= 0 || h <= 0) return;
    bc.cls = 1;
    memset(lzd_wm, 0, sizeof lzd_wm); memset(lzd_fm, 0, sizeof lzd_fm); memset(lzd_tm, 0, sizeof lzd_tm);
    for_pages(bp, bw, psm, x, y, w, h, lzd_w);
    const Key *k = &bkey;
    uint64_t sc = k->scissor;
    int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
    uint32_t fbw = (uint32_t)((k->frame >> 16) & 63);
    for_pages((uint32_t)(k->frame & 511) * 32, fbw, (int)((k->frame >> 24) & 63), sx0, sy0, sx1 - sx0 + 1, sy1 - sy0 + 1, lzd_f);
    for_pages((uint32_t)(k->zbuf & 511) * 32, fbw, (int)((k->zbuf >> 24) & 15) | 0x30, sx0, sy0, sx1 - sx0 + 1, sy1 - sy0 + 1, lzd_f);
    int tme = (k->prim_bits & 16) != 0, tw = 0, th = 0;
    if (tme) {
        tw = 1 << ((k->tex0 >> 26) & 15); th = 1 << ((k->tex0 >> 30) & 15);
        if (tw > 1024) tw = 1024;
        if (th > 1024) th = 1024;
        for_pages((uint32_t)(k->tex0 & 0x3FFF), (uint32_t)((k->tex0 >> 14) & 63), (int)((k->tex0 >> 20) & 63), 0, 0, tw, th, lzd_t);
    }
    int hf = 0, ht = 0;
    for (int i = 0; i < 8; i++) { hf |= (lzd_wm[i] & lzd_fm[i]) != 0; ht |= (lzd_wm[i] & lzd_tm[i]) != 0; }
    if (hf) { ff12_lzd[2]++; bc.cls = 2; return; }
    if (!ht) { ff12_lzd[0]++; ff12_lzd[11] += !tme; return; }
    ff12_lzd[1]++;
    bc.cls = 3;
    ff12_lzd[6 + (nnv ? (nkind > 0 && nkind <= 4 ? nkind : 0) : 0)]++;
    lzd_t0 = k->tex0; lzd_tw = tw; lzd_th = th;
    lzd_cid = tex_cid((uint32_t)(lzd_t0 & 0x3FFF), (uint32_t)((lzd_t0 >> 14) & 63), (int)((lzd_t0 >> 20) & 63), tw, th, 0);
    if (!lzd_cid || cid_unnamed) { ff12_lzd[5]++; return; }
    lzd_pend = 1;
}
static void lzd_post(void)
{
    if (!lzd_pend) return;
    lzd_pend = 0;
    uint64_t c = tex_cid((uint32_t)(lzd_t0 & 0x3FFF), (uint32_t)((lzd_t0 >> 14) & 63), (int)((lzd_t0 >> 20) & 63), lzd_tw, lzd_th, 0);
    ff12_lzd[!c || cid_unnamed ? 5 : c == lzd_cid ? 3 : 4]++;
}
/* ---- --lazyup N (host FF12_LAZYUP=N; default 0; bits, both exact): the GPU back-end's work per host -> local transfer.
   Bit 2 (--lazyup 2): the texture entries a transfer may update directly (the same layout: TBP TBW PSM) are found by a
   layout index (lix_*, kept with the key index tix_*) and kept in a list (dir_l), instead of two to three scans of all
   384 entries per transfer (ff12_gpu_mem_written, ff12_gpu_image / texpool_image): the same entries, in the same
   order, so every choice is the same.
   Bit 1 (--lazyup 1): a host -> local transfer (or a copy) flushes the queued batch only
   when the transfer writes a page the batch's flush reads or draws on. The flush exists because the batch is not drawn
   yet: its texture is looked up from GS memory (pending transfers, page versions, content names) and its target synced
   from memory only when it is flushed, so a write before that would be seen by draws made before it. A batch reads at
   its flush (ff12_gpu_flush): its texture's pages (TEX0 base, width, format; the declared size up to 1024 x 1024: the
   lookup never reads past it), its frame and depth buffers' pages (the target's whole area: rt_find / zb_get make or
   sync RT_H rows), and the CLUT buffer (gs_clut, loaded at the CLUT load, not from memory now). A write that touches
   none of these pages, owns no target page (no read-back, write-through or debt there), with no lazy copy, shuffle,
   write-through or --b2tex deferral pending and no --c3 / --dstencil state in flight, leaves every input of that flush
   as it was: the batch draws the same whether flushed before the write or later. The write's own bookkeeping (page
   versions, names, the texture entries of its layout, upskip records) concerns only its pages. LZDIAG (host,
   FF12_LZDIAG=1) measured the mem-written flushes of a queued batch: ~80 % touch none of its pages; of those that touch
   its texture, the content name after the transfer was never the same (golden 2 to f13800: 0 of 10123), so a name-
   aware rule for those buys nothing. */
int ff12_lazyup = -1;
static uint64_t cnt_lzu_keep, cnt_lzu_flush;       /* flushes left out, made (a queued batch there) */
static uint64_t lzu_wm[8], lzu_bm[8];
static uint64_t lzu_bk[3];                          /* --uskqm: the key lzu_bm holds the mask of */
static int lzu_bk_ok;
static void lzu_w(int p) { lzu_wm[(p >> 6) & 7] |= 1ull << (p & 63); }
static void lzu_b(int p) { lzu_bm[(p >> 6) & 7] |= 1ull << (p & 63); }
int ff12_gpu_lazyup_on(void)
{
    if (ff12_lazyup < 0) { const char *e = getenv("FF12_LAZYUP"); ff12_lazyup = e ? atoi(e) : FF12_DEF_LAZYUP; }
    return ff12_lazyup > 0;
}
/* 1: the write leaves the queued batch's flush as it was (no flush now) */
static int lzu_keep(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (crun_n) return 0;                          /* (--uinat2 bit 6: a composite batch's runs - all drawn first) */ MK_SYNC();
    if (!(nbv || nnv)) return 0;
    const int big = k6_ame > 0 && (int64_t)w * h >= 65536;   /* (--atlasame: the rule for big transfers alone) */
    if (!big && (ff12_lazyup == 0 || !ff12_gpu_lazyup_on() || !(ff12_lazyup & 1))) return 0;
    if (w <= 0 || h <= 0 || !bkey_ok || wt_n || shuf_n || ncpy_live || gs_b2t_ndef || c3_nseg || c3_in || c3x_rt ||
        c3_ov || dst_run || b2t_nest)
        goto flush;
    memset(lzu_wm, 0, sizeof lzu_wm);
    for_pages(bp, bw, psm, x, y, w, h, lzu_w);
    for (int i = 0; i < 8; i++)
        for (uint64_t m = lzu_wm[i]; m; m &= m - 1)
            if (page_rt[i * 64 + __builtin_ctzll(m)]) goto flush;   /* a target's page: read-backs, write-through */
    const Key *k = &bkey;
    /* the batch's pages (frame and depth over the whole target, and its texture): a function of the key's frame, zbuf, TME and
       TEX0 alone (--uskqm: kept while those are the same) */
    const uint64_t kt = (k->prim_bits & 16) ? k->tex0 : 0;
    const int bh = b3g_uskqm > 0 && lzu_bk_ok && lzu_bk[0] == k->frame && lzu_bk[1] == k->zbuf && lzu_bk[2] == kt;
    uint64_t bchk[8];
    if (bh) { cnt_b3g[11]++; if (b3g_uskqm >= 2) memcpy(bchk, lzu_bm, sizeof bchk); }
    if (!bh || b3g_uskqm >= 2) {
        memset(lzu_bm, 0, sizeof lzu_bm);
        uint32_t fbw = (uint32_t)((k->frame >> 16) & 63);
        int fw = (int)(fbw ? fbw : 1) * 64;
        for_pages((uint32_t)(k->frame & 511) * 32, fbw, (int)((k->frame >> 24) & 63), 0, 0, fw, RT_H, lzu_b);
        for_pages((uint32_t)(k->zbuf & 511) * 32, fbw, (int)((k->zbuf >> 24) & 15) | 0x30, 0, 0, fw, RT_H, lzu_b);
        if (k->prim_bits & 16) {
            int tw = 1 << ((k->tex0 >> 26) & 15), th = 1 << ((k->tex0 >> 30) & 15);
            for_pages((uint32_t)(k->tex0 & 0x3FFF), (uint32_t)((k->tex0 >> 14) & 63), (int)((k->tex0 >> 20) & 63), 0, 0,
                      tw > 1024 ? 1024 : tw, th > 1024 ? 1024 : th, lzu_b);
        }
        if (bh && memcmp(bchk, lzu_bm, sizeof bchk)) { cnt_b3g[12]++; LOG("USKQM MISMATCH f%llu (lzu_keep's mask)\n", (unsigned long long)hle_frame); }
        if (b3g_uskqm > 0) { lzu_bk[0] = k->frame; lzu_bk[1] = k->zbuf; lzu_bk[2] = kt; lzu_bk_ok = 1; }
    }
    for (int i = 0; i < 8; i++) if (lzu_wm[i] & lzu_bm[i]) goto flush;
    cnt_lzu_keep++;
    cnt_k6_ame += big && !(ff12_lazyup > 0 && (ff12_lazyup & 1));
    return 1;
flush:
    cnt_lzu_flush++;
    return 0;
}
void ff12_gpu_upskip_apply(void)
{ MK_SYNC();
    for (int k = 0; k < us_tpn; k++) {
        page_mblk[us_tpp[k]] |= us_tpb[k];
        page_pblk[us_tpp[k]] &= ~us_tpb[k];
    }
}
/* --upskip 3 (the check of 2): what a transfer's result is compared by, before and after it is taken - memory's blocks
   it writes (its pending data swizzled first: gs_mem_need), and each page it writes that a target owns, whole, as the
   target holds it (the queued batch and the lazy target writes first); into px, up to max words; the count (-1: more) */
int ff12_gpu_usk_snap(uint64_t bb, uint64_t pos, uint64_t rg, uint32_t *px, int max, int pre)
{ MK_SYNC();
    uint32_t bp = (uint32_t)((bb >> 32) & 0x3FFF), bw = (uint32_t)((bb >> 48) & 63);
    int psm = (int)((bb >> 56) & 63), x = (int)((pos >> 32) & 2047), y = (int)((pos >> 48) & 2047);
    int w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
    int bxs, bys, wide, s16, n = 0;
    uint32_t bpw;
    extern uint32_t *gs_mem;
    if (!ff12_gpu_on || w <= 0 || h <= 0 || !blk_geom(psm, bw, &bxs, &bys, &wide, &bpw, &s16)) return -1;
    gs_mem_need(bp, bw, psm, x, y, w, h);
    memset(us_qm, 0, sizeof us_qm);
    us_qk_ok = 0;                                  /* (--uskqm: us_qm is this snapshot's now) */
    for (int by = y >> bys; by <= (y + h - 1) >> bys; by++)
        for (int bx = x >> bxs; bx <= (x + w - 1) >> bxs; bx++) {
            uint32_t a = blk_at(bp, bx, by, wide, bpw, s16) & 16383;
            if (n + 64 > max) return -1;
            memcpy(px + n, gs_mem + (size_t)a * 64, 256);
            n += 64;
            us_qpage((int)(a >> 5));
        }
    fr_cur = FR_MEMW;
    ff12_gpu_flush();
    int nrtp = 0;
    for (int k = 0; k < nrt; k++) {
        Rt *r = &rts[k];
        int pw, ph;
        rt_page_dims(r, &pw, &ph);
        RT_FOR_PAGES(r, p, x0, y0, pw, ph) {
            if (page_rt[p] != k + 1 || !(us_qm[p >> 6] >> (p & 63) & 1)) continue;
            if (n + pw * ph + 1 > max) return -1;
            nrtp++;
            px[n++] = 0xA0000000u | (uint32_t)(k << 9) | (uint32_t)p;   /* (which target, which page) */
            lz_flush(r->be);
            be_rt_read(r->be, x0, y0, pw, ph, px + n);
            n += pw * ph;
        }
    }
    for (int p = 0; p < 512; p++) {                /* each page's owner and memory's blocks: before, as the skip leaves
                                                      them (ff12_gpu_upskip_apply); after, as the transfer did */
        if (!(us_qm[p >> 6] >> (p & 63) & 1)) continue;
        if (n + 4 > max) return -1;
        uint32_t mb = page_mblk[p], pb = page_pblk[p];
        for (int k = 0; k < us_tpn && pre; k++)
            if (us_tpp[k] == p) { mb |= us_tpb[k]; pb &= ~us_tpb[k]; }
        px[n++] = 0xB0000000u | (uint32_t)p;
        px[n++] = (uint32_t)(uint16_t)page_rt[p];
        px[n++] = mb;
        px[n++] = pb;
    }
    if (pre && nrtp) ff12_usk_tgt++;               /* (3: the checks on a page a target owns) */
    return n;
}

/* --rtcover: before a batch draws into r - (1) r covers the rows the batch can reach (its box within the scissor, as
   the pages marked drawn after it; a native batch: the scissor); (2) the CT32 pages wholly inside an opaque
   axis-aligned rectangle of two triangles (no blend, alpha test - but FB_ONLY -, destination alpha test, depth test, colour mask;
   its texture not there) are r's before the sync: every pixel of them is written, so memory's newer pages there need not
   be taken first (counted). Exact: the draw follows (no early exit in ff12_gpu_flush) and writes them all. */
static uint64_t cnt_rtc_claim, cnt_rtc_claimb;
static void rtc_draw(Rt *r, const Key *k, int native, int n, int ni, int seq, int nrun, float (*run_box)[4])
{ MK_SYNC();
    uint64_t sc = k->scissor;
    int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
    if (native || bb_x0 > 1e8f || bb_x0 < -1e8f) { rt_cover(r, sy1 + 1); return; }
    int my1 = -1;
    for (int ru = 0; ru <= nrun; ru++) {
        const float *b = ru < nrun ? run_box[ru] : NULL;
        int y1 = (int)ceilf((b ? b[3] : bb_y1) - 0.5f) - 1;
        if (y1 > my1) my1 = y1;
    }
    if (my1 > sy1) my1 = sy1;
    if (my1 < 0) return;                           /* (nothing drawn: no page marked) */
    rt_cover(r, my1 + 1);
    /* (2) the opaque rectangle */
    uint32_t fbmsk = (uint32_t)(k->frame >> 32);
    int nt = seq ? n / 3 : ni / 3;
    if (nrun || nt != 2 || (seq ? n : ni) != 6 || r->psm != CT32 || fbmsk || (k->prim_bits & 64) ||
        ((k->test & 1) && ((k->test >> 1) & 7) != 1 && ((k->test >> 12) & 3) != 1) || ((k->test >> 14) & 1) ||
        (((k->test >> 16) & 1) && ((k->test >> 17) & 3) != 1) || (gcl_n && gcl_rt == r))
        return;
    float X0 = bb_x0, X1 = bb_x1, Y0 = bb_y0, Y1 = bb_y1;
    if (!(X1 > X0) || !(Y1 > Y0)) return;
    int miss[2];
    for (int t = 0; t < 2; t++) {
        int seen = 0;
        for (int j = 0; j < 3; j++) {
            const Vtx *v = &bv[seq ? 3 * t + j : bi[3 * t + j]];
            if (v->w != 1.0f || (v->x != X0 && v->x != X1) || (v->y != Y0 && v->y != Y1)) return;
            seen |= 1 << ((v->x == X1) + 2 * (v->y == Y1));
        }
        if (__builtin_popcount(seen) != 3) return;
        miss[t] = __builtin_ctz(~seen & 15);
    }
    if ((miss[0] ^ miss[1]) != 3) return;          /* the two halves of one diagonal */
    int mx0 = (int)ceilf(X0 - 0.5f), my0 = (int)ceilf(Y0 - 0.5f);
    int mx1 = (int)ceilf(X1 - 0.5f) - 1, my1b = (int)ceilf(Y1 - 0.5f) - 1;
    if (mx0 < sx0) mx0 = sx0;
    if (my0 < sy0) my0 = sy0;
    if (mx1 > sx1) mx1 = sx1;
    if (my1b > sy1) my1b = sy1;
    if (mx1 > r->w - 1) mx1 = r->w - 1;
    if (my1b > r->h - 1) my1b = r->h - 1;
    int cx0 = (mx0 + 63) / 64, cx1 = (mx1 + 1) / 64, cy0 = (my0 + 31) / 32, cy1 = (my1b + 1) / 32;   /* [c0, c1) */
    if (mx0 < 0 || my0 < 0 || cx1 <= cx0 || cy1 <= cy0) return;
    uint32_t fw = r->fbw ? r->fbw : 1;
    if (k->prim_bits & 16) {                       /* its texture's pages (conservative: 32-row pages) not among them */
        uint32_t tp = (uint32_t)(k->tex0 & 0x3FFF) >> 5, tbw = (uint32_t)((k->tex0 >> 14) & 63), th = 1u << ((k->tex0 >> 30) & 15);
        if (th > 1024) th = 1024;
        uint32_t tn = (tbw ? tbw : 1) * ((th + 31) / 32 + 1), c0 = (r->fbp + (uint32_t)cy0 * fw) & 511;
        uint32_t cn = (uint32_t)(cy1 - cy0) * fw;
        if (((c0 - tp) & 511) < tn || ((tp - c0) & 511) < cn) return;
    }
    Rt *keep = cur_rt_for_pages;
    cur_rt_for_pages = r;
    for (int cy = cy0; cy < cy1; cy++)
        for (int cx = cx0; cx < cx1; cx++) {
            int p = (int)((r->fbp + (uint32_t)cy * fw + (uint32_t)cx) & 511);
            if (page_rt[p] != (int16_t)(r - rts + 1)) { mark_gpu(p); cnt_rtc_claim++; }
        }
    cur_rt_for_pages = keep;
    cnt_rtc_claimb++;
}
/* ------------------------------------------------------------------ --clutatlas 1 (host FF12_CLUTATLAS=1, default 0)
   A GS draw (ff12_gpu_draw / ff12_gpu_tris, --keynorm 1) that samples a T8 / T4 texture with the CLUT buffer's palette
   takes its palette when it is drawn, not at the batch's flush: the 256 entries as the flush would convert them
   (gs_clut_rgba with the draw's TEXA and, for T4, CSA's slice; T4: the 16 entries, the rest 0) go into a row of a
   256 x CA_ROWS palette atlas found by its contents (a hash, then the entries compared), and the draw's vertices carry
   that row in Vtx.w (their W is 1: the atlas shaders draw with W = 1). The key then holds the mark CA_MARK instead of
   the CLUT version (and no CSA): a CLUT change does not end the batch (ff12_gpu_pending_clut), nor does a key that
   differs from the batch's only there; the batch ends on a real state change (texture, blend, test, target, ...).
   Exact: each vertex looks up its own draw's palette, the same entries the flush at the CLUT change would have
   written into the 256 x 1 palette texture. Not for: --gpureint entries looked up in a target (palon 2), --glyphbatch's
   per-vertex clamp (Vtx.w holds the rectangle), a two-pass alpha test (its soft boundaries), --c3 2's light masks
   (their 1fe draws are kept for later), ff12_gpu_tris_h (homogeneous W). Rows: the CPU copy (ca_pal) is the truth;
   rows written since the last atlas batch go to the atlas texture just before the next one draws (one write a flush
   at most); a row is replaced in clock order (a row found again is skipped once), never one the queued batch uses
   (that batch is drawn first). The GPU's reads of a row replaced later: OpenGL orders the write after them, sceGxm
   gives the atlas new memory when the GPU may still read it (be_tex_write). */
int ff12_gpu_clutatlas = -1;
int ff12_gpu_ca_asked(void)                        /* (the back-ends: make the atlas shaders) */
{
    if (ff12_gpu_clutatlas < 0) { const char *e = getenv("FF12_CLUTATLAS"); ff12_gpu_clutatlas = e ? atoi(e) : FF12_DEF_CLUTATLAS; }
    return ff12_gpu_clutatlas > 0;
}
#define CA_MARK 0xCA7A5000u                        /* a key's clut_ver: the palette per vertex (never a CLUT version
                                                      that matters: an atlas key and a CLUT-version key never meet) */
static BeTex *ca_tex;
static int ca_state = -1;
static uint32_t (*ca_pal)[256];                    /* [CA_ROWS]: each row's entries (the atlas's contents) */
static uint64_t ca_h[CA_ROWS];                     /* its contents' hash (0: empty) */
static uint16_t ca_ne[CA_ROWS];                    /* its entries: 16 (T4) or 256 (T8) */
static int16_t ca_next[CA_ROWS], ca_head[1024];    /* hash chains (-1: end) */
static uint32_t ca_stamp[CA_ROWS];                 /* the batch (ca_bser) whose draw used it last */
static uint8_t ca_used[CA_ROWS];                   /* found again since the clock passed it */
static int ca_clock, ca_dlo = CA_ROWS, ca_dhi = -1;   /* the clock; rows not yet written to ca_tex */
static uint32_t ca_bser = 1;                       /* the queued batch's serial (bumped by each flush) */
static int ca_brow0 = CA_ROWS, ca_brow1 = -1;      /* --texfilt: the queued batch's lowest / highest row */
/* --tfrows N (licboard, default 0; 2..4): a bilinear atlas batch may hold up to N palette rows, the back-end sampling
   them through N P8 views (one per row, chosen by the vertex's row) instead of 4 shader taps; 0: one row per bilinear
   atlas batch (63bda08's rule: the license board's tiles alternate two palettes, so every tile was its own flush -
   device menu replay f2420: 289 flushes, 74 ms of GS work per present). The queued batch's distinct rows (tr_n > 4:
   more than tracked); a bilinear draw whose row is new while the batch has N ends it (the key's row tag flips) */
int ff12_tfrows = -1;
static int tr_n, tr_rows[4], tr_tag, tr_ptag = -1;
static uint64_t cnt_tr_multi, cnt_tr_split, cnt_tr_over;
static int tfrows_on(void)
{
    if (ff12_tfrows < 0) { const char *e = getenv("FF12_TFROWS"); ff12_tfrows = e ? atoi(e) : FF12_DEF_TFROWS; }
    if (ff12_tfrows > 4) ff12_tfrows = 4;
    return ff12_tfrows >= 2 ? ff12_tfrows : 0;
}
/* --rvrows 1 (MN3, lane MENU; default 0): glyph / rectangle batches (CLAMP_RV keys, kpad TF_ON alone: each draw's filter
   in its vertices) are held to --tfrows' N palette rows as bilinear atlas batches are (a new row past N ends the
   batch), so the back-end samples them through N P8 views (sampler bilinear) instead of the 4 shader taps through the
   palette atlas it takes for a batch of more rows (census: board f2460 38f0 glyph batches, 132 of 594 draws). The
   P8-view path is the one these batches already take with 1..N rows */
#ifdef HLE_VITA
int ff12_rvrows = 1;   /* Vita default 2026-11-28 (lane MENU MN3: board f2460 +23.4, menu +1.5; user QA acceptable) */
#else
int ff12_rvrows;
#endif
static inline int tr_keyed(const Key *k)
{
    return ((k->kpad & TF_LIN) || (ff12_rvrows > 0 && (k->clamp & CLAMP_RV))) && tfrows_on();
}
static int tr_has(int row) { for (int i = 0; i < tr_n && i < 4; i++) if (tr_rows[i] == row) return 1; return 0; }
/* the draw being put (ca_key): uses the atlas, its row (as Vtx.w); the row of the last lookup and its CLUT state */
static int ca_cur;
static float ca_w;
static uint32_t ca_lver = ~0u;
static uint64_t ca_ltexa;
static int ca_lpsm = -1, ca_loff = -1, ca_lrow = -1, ca_lok;
/* --clutatlas 2 (lboard): a palette's row found by the names of the CLUT slices it reads (gs_clut_sname: the loads'
   memo keys) with TEXA and the format, before ca_row converts and hashes the entries: the board draws each tile after
   its own T8 CLUT load, ~500 lookups a frame of 256 entries each. A name hit is a row that holds those entries as
   converted then (ca_rgen: the row not replaced since); exact as ca_row's own find. --clutatlas 3: every name hit
   also converted and compared with the row (CLUT atlas line: name mismatches must stay 0) */
#define CA_NM 1024
static struct { uint64_t k; int16_t row; uint32_t gen; } ca_nm[CA_NM];
static uint32_t ca_rgen[CA_ROWS];
static uint64_t cnt_ca_nhit, cnt_ca_nmiss, cnt_ca_nchk, cnt_ca_nbad;
static uint64_t cnt_ca_draws, cnt_ca_look, cnt_ca_hit, cnt_ca_new, cnt_ca_full, cnt_ca_kept, cnt_ca_wr, cnt_ca_wrrows,
    cnt_ca_batches, cnt_ca_gcl;
static int ca_on(void)
{
    if (ca_state >= 0) return ca_state;
    ca_state = ff12_gpu_ca_asked() && keynorm_on() && be_atl_ok() && ca_tex && ca_pal;
    if (ff12_gpu_clutatlas > 0)
        LOG("GPU: --clutatlas %d: %s (atlas 256 x %d)\n", ff12_gpu_clutatlas, ca_state ? "on (palettes per vertex)"
            : "OFF (needs --keynorm 1, the back-end's atlas shaders and the atlas's memory)", CA_ROWS);
    return ca_state;
}
static void ca_init(void)                          /* (ff12_gpu_init) */
{
    if (!ff12_gpu_ca_asked()) return;
    ca_pal = calloc(CA_ROWS, sizeof *ca_pal);
    ca_tex = ca_pal ? be_tex_new(256, CA_ROWS, BE_RGBA8, NULL) : NULL;
    if (ca_tex && !be_tex_ok(ca_tex)) { be_tex_free(ca_tex); ca_tex = NULL; }
    memset(ca_head, 0xFF, sizeof ca_head);
    memset(ca_next, 0xFF, sizeof ca_next);
}
static void ca_upload(void)                        /* the rows written since: into the atlas texture */
{
    if (ca_dhi < ca_dlo) return;
    be_tex_write(ca_tex, 0, ca_dlo, 256, ca_dhi - ca_dlo + 1, ca_pal[ca_dlo]);
    cnt_ca_wr++;
    cnt_ca_wrrows += (uint64_t)(ca_dhi - ca_dlo + 1);
    ca_dlo = CA_ROWS; ca_dhi = -1;
}
/* the row holding the palette a draw looks up now (ppsm T8 / T4, TEXA, the T4 slice's first entry) */
static int ca_row(int ppsm, uint64_t texa, int off)
{
    uint32_t pal[256];
    int ne = ppsm == T4 ? 16 : 256;
    gs_clut_off = off;
    if (b4m_t4pal16 > 0) gs_clut_rgba_n(ppsm, texa, pal, ne);   /* (--t4pal16: 16 entries converted, the rest 0) */
    else {
        gs_clut_rgba(ppsm, texa, pal);
        if (ne < 256) memset(pal + ne, 0, (size_t)(256 - ne) * sizeof pal[0]);
    }
    gs_clut_off = 0;
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)ne;
    for (int i = 0; i < ne; i++) { h ^= pal[i]; h *= 0x100000001B3ull; h ^= h >> 29; }
    if (!h) h = 1;
    cnt_ca_look++;
    int b = (int)((h ^ (h >> 32)) & 1023);
    for (int r = ca_head[b]; r >= 0; r = ca_next[r])
        if (ca_h[r] == h && ca_ne[r] == ne && !memcmp(ca_pal[r], pal, (size_t)ne * sizeof pal[0])) {
            ca_used[r] = 1;
            cnt_ca_hit++;
            return r;
        }
    int v = ca_clock;                              /* the clock: a row found again since it passed is skipped once */
    for (int n = 0; n < CA_ROWS && ca_used[v]; n++) { ca_used[v] = 0; v = (v + 1) % CA_ROWS; }
    ca_clock = (v + 1) % CA_ROWS;
    if (ca_stamp[v] == ca_bser && (nbv || nnv)) {  /* the queued batch uses it: that batch is drawn first */
        cnt_ca_full++;
        fr_cur = FR_CLUT_CHG;
        ff12_gpu_flush();
    }
    if (ca_h[v]) {                                 /* out of its chain */
        int ob = (int)((ca_h[v] ^ (ca_h[v] >> 32)) & 1023);
        int16_t *pp = &ca_head[ob];
        while (*pp >= 0 && *pp != v) pp = &ca_next[*pp];
        if (*pp == v) *pp = ca_next[v];
    }
    memcpy(ca_pal[v], pal, sizeof pal);
    ca_rgen[v]++;                                  /* (--clutatlas 2: names of its old contents no longer find it) */
    ca_h[v] = h; ca_ne[v] = (uint16_t)ne; ca_used[v] = 0;
    ca_next[v] = ca_head[b]; ca_head[b] = (int16_t)v;
    if (v < ca_dlo) ca_dlo = v;
    if (v > ca_dhi) ca_dhi = v;
    cnt_ca_new++;
    return v;
}
/* ------------------------------------------------------------------ --dstencil: E4's soft shadows on the stencil
   The destination-alpha "stencil" soft shadows (EFFECTS_CENSUS E4: VU1 68da417e from fn_00383fa0; gameplay and
   cutscenes). Per object, onto the frame, untextured, Z GEQUAL against the scene, the alpha test NEVER (no Z writes):
   - mark: ALPHA 48 (Cs * As + Cd) with RGB 0 and alpha 255, TEST ATST NEVER / AFAIL FB_ONLY: RGB kept, dest alpha := 255
     where the volume's mesh passes Z;
   - then per nested scale (3): unmark, a second mesh, ALPHA 42 (Cd - Cs * As) with RGB 0, alpha 0: dest alpha := 0 where
     it passes; darken, TEST DATE + DATM 1 (only where the dest alpha MSB is 1), AFAIL RGB_ONLY, ALPHA 44 toward black
     with alpha 16 / 17 / 19: the soft shadow's three rings.
   With --dstencil the mark sets the depth buffer's stencil to 1, the unmark to 0, and the darken tests stencil == 1
   instead of reading the target's alpha (sceGxm: a fragment program reading the target; GL: a copy of it per draw).
   Recognised by GS state and the batch's colours (RGB 0 and every alpha MSB alike: a draw that changes only the alpha
   MSB), not by program. The stencil is cleared to 0 at a run's first mark (a run: these draws with no other flush
   between); a darken outside a run keeps DATE. Where a darken covers a pixel the run's marks never reached, the stencil
   says 0 and the frame's alpha (the scene's) might say 1: the nested meshes make that an edge case (host frames).
   1: the mark / unmark draw no colour at all (the frame's alpha keeps the scene's values where they drew; the census
   draw logs show no later reader of the frame's alpha but these darkens and the DOF, whose first band rewrites all of
   it); 2: they write the alpha as before (exact frame alpha). Default 0, host FF12_DSTENCIL. */
int ff12_dstencil = -1;
int ff12_gpu_dstencil_on(void)
{
    if (ff12_dstencil < 0) {                      /* (not given) */
        const char *e = getenv("FF12_DSTENCIL");
        ff12_dstencil = e ? atoi(e) : FF12_DEF_DSTENCIL;
#ifdef HLE_VITA
        extern int ff12_gpu_msaa;                 /* --msaa (also its default): a multisampled scene cannot read */
        if (!e && ff12_gpu_msaa >= 2) ff12_dstencil = 2;   /* the target - the DATE darkens on the stencil */
#endif
    }
    return ff12_dstencil > 0;
}
/* --e4rec (ff12_e4rec.h, ff12_gpu_e4 below): per E4 state (1 mark, 2 unmark, 3 darken) the BeDraw a full flush of a
   batch of that state made, its key, target and the GS-side event count then (valid while ff12_gs_ev is unchanged:
   no GS-side work since but B2 / E4 records, as B2's fast flush) */
/* --fxbox 1 (batch 11 EB1): the GS registers key_of reads for an E4 pass (TME is never set in E4's states), kept with
   the BeDraw: the same registers give the same key, so the fast path's key build and compare are skipped */
typedef struct { uint64_t frame, zbuf, test, alpha, scissor, fba, pabe, colclamp, fogcol; uint32_t pb; int ctxt; } E4Raw;
typedef struct { int ok; uint32_t ev; Key key; BeDraw d; Rt *r; E4Raw raw; } E4C;
static E4C e4c[4];
static int e4_cap;                                 /* the next flush is E4's of this state: keep its BeDraw */
static Key e4_capk;                                /* (its key, as ff12_gpu_e4 made it) */
static E4Raw e4_capraw;                            /* (--fxbox: the registers it was made from) */
static uint64_t e4r_gst[12];                         /* groups drawn fast, groups by the full path, groups in another state,
                                                      triangles fast, BeDraws kept, refused (why: 5 no target / guard /
                                                      DOF / runs ..., 6 key), stencil passes (--e4rec 2), fast refusals: 8
                                                      GS work since, 9 key, 10 guard / c3 / copies */
FF12_FB(e4oth, "e4rec: pass in another state", e4r_gst[2])
static int dst_run;                                /* the last flush was one of these (a run goes on) */
static uint64_t dst_st[6];                         /* marks, unmarks, darkens (on the stencil), runs (clears), darkens
                                                      outside a run (DATE), look-alikes refused (colours) */
/* a flush's class: 1 mark, 2 unmark, 3 darken, 0 none (vertices v[0..n): the batch's) */
static int dst_class(const Key *k, int fpsm, const Vtx *v, int n)
{
    if ((k->prim_bits & (16 | 64)) != 64 || fpsm != CT32 || (uint32_t)(k->frame >> 32)) return 0;
    uint32_t t = (uint32_t)k->test;
    if ((t & 0xF) != 1) return 0;                  /* (ATE, ATST NEVER: FB_ONLY / RGB_ONLY write no Z) */
    int afail = (int)((t >> 12) & 3), date = (int)((t >> 14) & 1), datm = (int)((t >> 15) & 1);
    if (date) return datm && afail == 3 ? 3 : 0;
    uint32_t a = (uint32_t)k->alpha & 0xFF;
    if (afail != 1 || (k->fba & 1) || (a != 0x48 && a != 0x42) || n <= 0) return 0;
    int hi = 0, lo = 0, rgb = 0;
    for (int i = 0; i < n; i++) {
        rgb |= v[i].c[0] | v[i].c[1] | v[i].c[2];
        if (v[i].c[3] & 0x80) hi++; else lo++;
    }
    if (rgb || (hi && lo)) {
        static int lim = 6;
        if (lim > 0) {
            lim--;
            LOG("DSTENCIL f%llu: a look-alike drawn as before: TEST %llx ALPHA %llx, %d vertices, first rgba %u %u %u %u, alpha "
                "MSB set %d / clear %d\n", (unsigned long long)hle_frame, (unsigned long long)k->test,
                (unsigned long long)k->alpha, n, v[0].c[0], v[0].c[1], v[0].c[2], v[0].c[3], hi, lo);
        }
        dst_st[5]++;
        return 0;
    }
    return hi ? 1 : 2;
}
/* the stencil of d's depth buffer := 0 over the whole target (no colour, no depth test) */
static void dst_clear(const BeDraw *d0, int w, int h)
{
    BeDraw d = *d0;
    d.depth = DT_OFF; d.zwrite = 0; d.cmask = 0; d.blend = 0; d.date = 0; d.sten = 2; d.pass2 = 0; d.onepass = 0;
    d.nrun = 0; d.run = NULL; d.atest[0] = 0.0f;
    d.sx = 0; d.sy = 0; d.sw = w; d.sh = h;
    float W = (float)w, H = (float)h;
    Vtx q[6] = {{0, 0, 0, {0, 0, 0, 0}, 0, 0, 1, 1.0f}, {W, 0, 0, {0, 0, 0, 0}, 0, 0, 1, 1.0f},
                {0, H, 0, {0, 0, 0, 0}, 0, 0, 1, 1.0f}, {W, 0, 0, {0, 0, 0, 0}, 0, 0, 1, 1.0f},
                {W, H, 0, {0, 0, 0, 0}, 0, 0, 1, 1.0f}, {0, H, 0, {0, 0, 0, 0}, 0, 0, 1, 1.0f}};
#ifndef HLE_VITA
    sct_kind = "sten";
#endif
    be_draw(&d, q, 6);
}

/* a GS draw's normalised key k (after --glyphbatch's rv_key): made an atlas key if the draw can take its palette now
   (sets ca_cur, ca_w); 1: k changed */
/* --uinative (ff12_gs.c ui_pal): the row the next draws take - an owed CLUT load's entries by their name - instead of
   the CLUT buffer's (-1: none); ca_last_row: the row the last draw took (ca_done; -1 none) */
int ff12_gpu_ui_row = -1;
static int ca_last_row = -1;
int ff12_gpu_ui_chk = -1;                          /* --uinative 2: the named row the draw's own lookup must equal */
uint64_t ff12_gpu_ui_chk_key, ff12_gpu_ui_chk_t0;
uint64_t ff12_gpu_ui_cnt[8];                       /* draws with a forced row, forced rows refused (must stay 0), rows
                                                      noted, looked up, found */
#define cnt_ui_forced ff12_gpu_ui_cnt[0]
#define cnt_ui_bad ff12_gpu_ui_cnt[1]
#define cnt_ui_note ff12_gpu_ui_cnt[2]
#define cnt_ui_get ff12_gpu_ui_cnt[3]
#define cnt_ui_hit ff12_gpu_ui_cnt[4]
static int ca_pre(const Key *k)                    /* ca_key's conditions before the palette */
{
    if (!(k->prim_bits & 16) || !ca_on() || (rv_cur && !rva_on()) || k->ntex || c3_in) return 0;
    int psm = (int)((k->tex0 >> 20) & 63);
    if (!(psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH)) return 0;
    if (ff12_c3 == 2 && (((k->frame >> 16) & 63) == 1 || c3b_kind(k->frame))) return 0;   /* (--c3 2: c3b_take keeps those batches' vertices) */
    if (two_pass(k)) return 0;
    return 1;
}
static int gf_ok(void);                           /* (--fog 3, below) */
int ff12_gpu_uiz;                                  /* (K0: U0's flag and counters, defined with them below) */
static uint64_t uz_cnt[32];
/* the palette row of the CLUT buffer now as a texture of format ppsm (T8 / T4), TEXA texa and T4 slice off looks it up:
   ca_lrow / ca_lok (ca_key's lookup; also --mflush 128's, ff12_gpu_fuse2_row) */
static void ca_find(int ppsm, uint64_t texa, int off)
{
    int ne = ppsm == T4 ? 16 : 256, gpu = 0;
    if (gcl_n) for (int i = 0; i < ne && !gpu; i++) gpu = gcl_on[(off + i) & 255];
    ca_lok = !gpu;                             /* (--gpureint entries from a target: palon 2, flushed as before) */
    if (gpu) cnt_ca_gcl++;
    else if (ff12_gpu_clutatlas >= 2) {        /* --clutatlas 2: by the slices' names first */
    uint64_t nk = tag_mix((uint64_t)ppsm << 8 | (uint64_t)off, texa);
    for (int s = off >> 4, e = (off + ne - 1) >> 4; s <= e && nk; s++) nk = gs_clut_sname[s] ? tag_mix(nk, gs_clut_sname[s]) : 0;
    int slot = nk ? (int)((nk ^ (nk >> 29) ^ (nk >> 47)) & (CA_NM - 1)) : -1;
    if (slot >= 0 && ca_nm[slot].k == nk && ca_h[ca_nm[slot].row] && ca_rgen[ca_nm[slot].row] == ca_nm[slot].gen) {
        ca_lrow = ca_nm[slot].row;
        ca_used[ca_lrow] = 1;
        cnt_ca_nhit++;
        if (ff12_gpu_uiz) uz_cnt[21]++;
        if (ff12_gpu_clutatlas == 3) {     /* (the check: converted as ca_row would) */
            uint32_t pal[256];
            gs_clut_off = off;
            gs_clut_rgba(ppsm, texa, pal);
            gs_clut_off = 0;
            if (ne < 256) memset(pal + ne, 0, (size_t)(256 - ne) * sizeof pal[0]);
            cnt_ca_nchk++;
            if (ca_ne[ca_lrow] != ne || memcmp(pal, ca_pal[ca_lrow], sizeof pal)) cnt_ca_nbad++;
        }
    } else {
        ca_lrow = ca_row(ppsm, texa, off);
        cnt_ca_nmiss++;
        if (ff12_gpu_uiz) uz_cnt[22]++;
        if (slot >= 0) { ca_nm[slot].k = nk; ca_nm[slot].row = (int16_t)ca_lrow; ca_nm[slot].gen = ca_rgen[ca_lrow]; }
    }
    } else ca_lrow = ca_row(ppsm, texa, off);
    ca_lver = gs_clut_ver; ca_ltexa = texa; ca_lpsm = ppsm; ca_loff = off;
}
static int ca_key(Key *k)
{
    ca_cur = 0;
    ca_last_row = -1;
    if ((k->prim_bits & 32) && ff12_gpu_ui_row < 0 && gf_ok()) return 0;   /* (--fog: an FGE draw's Vtx.w carries its F, not a row) */
    if (!ca_pre(k)) { if (ff12_gpu_ui_row >= 0) cnt_ui_bad++; return 0; }
    int psm = (int)((k->tex0 >> 20) & 63);
    int ppsm = (psm == T4 || psm == T4HL || psm == T4HH) ? T4 : T8;
    int off = ppsm == T4 ? (int)((k->tex0 >> 56) & 31) * 16 : 0;
    if (__builtin_expect(ff12_gpu_uiz, 0)) {       /* (K0: how the row was found) */
        uz_cnt[19] += ff12_gpu_ui_row < 0 && (ca_lver != gs_clut_ver || ca_ltexa != k->texa || ca_lpsm != ppsm || ca_loff != off);
        uz_cnt[20] += ff12_gpu_ui_row >= 0;
    }
    if (ff12_gpu_ui_row >= 0) {                    /* --uinative: an owed load's row (its entries, not the buffer's) */
        ca_lrow = ff12_gpu_ui_row;
        ca_used[ca_lrow] = 1;
        ca_lok = 1;
        ca_lver = ~0u;                             /* (the next lookup by the buffer made anew) */
        cnt_ui_forced++;
    } else if (ca_lver != gs_clut_ver || ca_ltexa != k->texa || ca_lpsm != ppsm || ca_loff != off) {
        ca_find(ppsm, k->texa, off);
    }
    if (ff12_gpu_ui_chk >= 0) {                    /* --uinative 2: the named row against the buffer's */
        int bad = !ca_lok || ca_ne[ca_lrow] != ca_ne[ff12_gpu_ui_chk] ||
                  memcmp(ca_pal[ca_lrow], ca_pal[ff12_gpu_ui_chk], sizeof ca_pal[0]);
        ff12_gpu_ui_cnt[5]++;
        if (bad) {
            ff12_gpu_ui_cnt[6]++;
            static int lim = 30;
            if (lim > 0) {
                lim--;
                LOG("UICHK f%llu: named row %d differs from the buffer's row %d (lok %d, ne %d/%d) key %016llx TEX0 %016llx "
                    "draw TEX0 %016llx TEXA %llx\n", (unsigned long long)hle_frame, ff12_gpu_ui_chk, ca_lrow, ca_lok,
                    ca_ne[ff12_gpu_ui_chk], ca_ne[ca_lrow], (unsigned long long)ff12_gpu_ui_chk_key,
                    (unsigned long long)ff12_gpu_ui_chk_t0, (unsigned long long)k->tex0, (unsigned long long)k->texa);
            }
        }
        ff12_gpu_ui_chk = -1;
    }
    if (!ca_lok) return 0;
    k->clut_ver = CA_MARK;
    tr_ptag = -1;
    if (tr_keyed(k)) {                             /* --tfrows: up to N rows; a new row past them flips the tag */
        int tag = tr_tag;
        if (!tr_has(ca_lrow) && tr_n >= ff12_tfrows) { tag ^= 1; cnt_tr_split++; }
        tr_ptag = tag;
        k->kpad = (k->kpad & 0xFFu) | (uint32_t)(0x800 + tag) << 8;
    } else if (k->kpad & TF_LIN) k->kpad = (k->kpad & 0xFFu) | (uint32_t)(ca_lrow + 1) << 8;   /* (--texfilt: a bilinear atlas
                                                      batch keeps one row - the back-end's P8 view of it - not the 4 taps
                                                      of several: device g5 f9000-14500, a 64 x 64 T4 effect over the
                                                      screen in many rows cost 3-9 %) */
    if (ppsm == T4) k->tex0 &= ~(31ull << 56);
    if (__builtin_expect(ff12_ptskip & 24, 0)) pt_merge(k);   /* (--ptskip 8 / 16: debug bounds) */
    ca_cur = 1;
    ca_w = (float)ca_lrow;
    if (rv_cur) {                                  /* --glyphbatch 2: the row in the rectangle's high bits */
        rv_pk[0] = (uint16_t)((rv_pk[0] & 1023u) | (unsigned)(ca_lrow & 63) << 10);
        rv_pk[1] = (uint16_t)((rv_pk[1] & 1023u) | (unsigned)(ca_lrow >> 6) << 10);
        cnt_rva_draws++;
    }
    return 1;
}
static inline void ca_done(void)                   /* after a draw's vertices: its row is the queued batch's */
{
    if (!ca_cur) return;
    ca_stamp[ca_lrow] = ca_bser;
    if (ca_lrow < ca_brow0) ca_brow0 = ca_lrow;    /* (--texfilt: the queued batch's rows) */
    if (ca_lrow > ca_brow1) ca_brow1 = ca_lrow;
    if (tr_ptag >= 0) tr_tag = tr_ptag;            /* (--tfrows: the batch's tag) */
    if (!tr_has(ca_lrow)) { if (tr_n < 4) tr_rows[tr_n] = ca_lrow; if (tr_n < 5) tr_n++; }
    cnt_ca_draws++;
    ca_cur = 0;
    ca_last_row = ca_lrow;
}
/* --uinative: atlas rows by an owed CLUT load's name (ff12_gs.c ui_pal: the content name of its entries, CPSM, size,
   CSA, TEXA); a row stays found while it holds what it held then (ca_rgen) */
#define UIR_N 1024
static struct { uint64_t k; int16_t row; uint32_t gen; } uir[UIR_N];
int ff12_gpu_ui_row_get(uint64_t k)
{
    unsigned s = (unsigned)((k ^ (k >> 29) ^ (k >> 47)) & (UIR_N - 1));
    cnt_ui_get++;
    if (uir[s].k != k || !ca_h[uir[s].row] || ca_rgen[uir[s].row] != uir[s].gen) return -1;
    cnt_ui_hit++;
    return uir[s].row;
}
void ff12_gpu_ui_row_mark(void) { ca_last_row = -1; }   /* (before such a run: no row taken yet) */
void ff12_gpu_ui_row_note(uint64_t k)              /* after a run drawn with that name's entries in the buffer */
{
    if (ca_last_row < 0) return;
    unsigned s = (unsigned)((k ^ (k >> 29) ^ (k >> 47)) & (UIR_N - 1));
    uir[s].k = k; uir[s].row = (int16_t)ca_last_row; uir[s].gen = ca_rgen[ca_last_row];
    cnt_ui_note++;
}
/* a draw of attribute attr in context ctxt with the GS state now would take its palette from the atlas (ca_key's
   conditions; --glyphbatch's per-vertex rectangle only with its atlas form) */
static void key_of(Key *k, uint32_t prim, int ctxt);
int ff12_gpu_ui_can(uint32_t attr, int ctxt)
{
    if (gb_on() && !rva_on()) return 0;
    static struct { uint64_t f, z, t, a; uint32_t bits; int ctxt, psm, c3, ok; } uc = {.ctxt = -1};   /* (the last answer:
                                                      ca_pre reads PRIM's bits, TEX0's PSM, FRAME, ZBUF, TEST, ALPHA) */
    uint32_t bits = attr & (16 | 64 | 256);
    int psm = (int)((gs_regs.tex0[ctxt] >> 20) & 63);
    if (uc.ctxt == ctxt && uc.bits == bits && uc.psm == psm && uc.c3 == c3_in && uc.f == gs_regs.frame[ctxt] &&
        uc.z == gs_regs.zbuf[ctxt] && uc.t == gs_regs.test[ctxt] && uc.a == gs_regs.alpha[ctxt]) return uc.ok;
    uc.ctxt = ctxt; uc.bits = bits; uc.psm = psm; uc.c3 = c3_in; uc.f = gs_regs.frame[ctxt]; uc.z = gs_regs.zbuf[ctxt];
    uc.t = gs_regs.test[ctxt]; uc.a = gs_regs.alpha[ctxt];
    Key k;
    key_of(&k, attr, ctxt);
    if (!keynorm_on()) return 0;
    key_norm(&k);
    int was = rv_cur;
    rv_cur = 0;
    int ok = ca_pre(&k);
    rv_cur = was;
    return uc.ok = ok;
}
void ff12_gpu_flush_r(int why)                     /* ff12_gs.c's: 1 CLUT load (overlap), 2 CLUT changed, 3 CSM2 */
{
    CH0_EV();                                  /* (B2: GS-side work) */
    fr_cur = why == 2 ? FR_CLUT_CHG : FR_CLUT_PRE;
    if (why == 3 && (nbv || nnv)) po_why[5]++;
    ff12_gpu_flush();
}
/* --clutnat 1 (host FF12_CLUTNAT=1, default 0; exact): a queued --cenvn batch (kind 3 whose key names its native
   texture: texels and palette from the env descriptor, ct_use - never GS memory's texture or the CLUT buffer) is not
   drawn first at a GS CLUT load. Its key's TBP is 0 (key_norm drops it), so ff12_gpu_pending_overlaps took it as
   "samples its target" on FBP 0 and drew it at every load, and ff12_gpu_pending_clut drew it at every CLUT change as
   any T8 / T4 batch; the env draw method (fn_002694f8) loads each material's GS CLUT before its draw (EFFECTS_CENSUS
   E8: ~40 loads a frame, about half of them a flush each way). A two-pass batch gets a soft boundary there instead (a
   new run: the draws the flush made). Not for --cenvn 2 (the check draws the GS model's texture) nor a texture not
   defined (the flush's fallback is the GS model's) */
int ff12_gpu_clutnat = -1;
void ff12_gpu_soft_boundary(void);
static uint64_t cnt_cn_ovl, cnt_cn_chg, cnt_cn_soft;
static int clutnat_on(void)
{
    if (ff12_gpu_clutnat < 0) {
        const char *e = getenv("FF12_CLUTNAT");
        ff12_gpu_clutnat = e ? atoi(e) : FF12_DEF_CLUTNAT;
        if (ff12_gpu_clutnat > 0) LOG("GPU: --clutnat %d: native env batches stay queued over GS CLUT loads\n", ff12_gpu_clutnat);
    }
    return ff12_gpu_clutnat > 0;
}
static int bkey_nat_tex(void)                      /* the queued batch samples a --cenvn texture (its own palette) */
{
    if (!nnv || nkind != 3 || !bkey_ok || !bkey.ntex || (bkey.ntex & CENV_NTEX_CHECK) || !clutnat_on()) return 0;
    uint32_t id = bkey.ntex - 1;
    return id < CENV_MAX_TEX && cs_tex[id] && cs_tex[id]->tex;
}
/* a CLUT whose contents change: does the queued batch use it (its palette is made at its flush)? --keynorm 1: only a
   batch that samples a CLUT texture (the key of one without holds no CLUT version), else any; --clutatlas: not one
   whose draws took their palettes; --clutnat: not a native env batch */
int ff12_gpu_pending_clut(void)
{
    if (!nbv && !nnv) return 0;
    if (bkey_nat_tex()) {                          /* --clutnat: its palette is its own */
        if (two_pass_ord(&bkey)) {
            if (!(clutrun_on() || keynorm_on())) return 1;
            cnt_cn_soft++;
            ff12_gpu_soft_boundary();
        }
        cnt_cn_chg++;
        return 0;
    }
    if (!keynorm_on() || !bkey_ok || two_pass_ord(&bkey)) return 1;   /* (a two-pass batch: flushed as before) */
    if (!(bkey.prim_bits & 16)) return 0;
    if (__builtin_expect(ptc_f0 != -1, 0)) ptc_clut(bkey.clut_ver == CA_MARK);   /* (--ptcen) */
    if (bkey.clut_ver == CA_MARK) { cnt_ca_kept++; return 0; }
    int psm = (int)((bkey.tex0 >> 20) & 63);
    return psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH;
}

/* --fxmemo N (host FF12_FXMEMO=N; default 0; menufx 2026-10-26): a batch whose result does not depend on what its
   target held is drawn once, kept, and drawn back as one copy while its inputs stay the same. The menu's background:
   the blurred capture (a T8 texture sent every frame) drawn as ~13 full-screen layers plus a radial streak (VU1
   801ea871 and the next program) in one batch, the same every frame the menu stays open: ~20 ms of the Vita GPU a
   frame. A batch qualifies when its first two triangles are an axis-aligned rectangle (opposite corners left out)
   that writes every pixel it covers whatever was there - no blend, or ALPHA 0x44 with As = 1.0 (TCC 0, vertex alpha
   128) - and nothing of it leaves that rectangle; no depth writes or tests other than ALWAYS, no alpha test left, no
   DATE, no texture from a target, no GPU CLUT (palon 2), no runs. Its name: the BeDraw as the back-end gets it
   (pointers out), the vertices / indices, the texture's pages' names (page_tag: content names for uploads, fresh
   numbers for anything the GPU drew) and the palette's entries. Seen twice: drawn, then the rectangle copied into a
   kept target; from then on drawn back from it (the colour channels the batch writes). Exact by construction;
   --fxmemo 2 (host) draws the batch and compares the target with the kept copy (FXMEMO CHECK lines). */
int ff12_fxmemo = -1;
static int fxm_on(void)
{
    if (ff12_fxmemo < 0) { const char *e = getenv("FF12_FXMEMO"); ff12_fxmemo = e ? atoi(e) : FF12_DEF_FXMEMO; }
    return ff12_fxmemo;
}
int ff12_gpu_fxmemo_on(void) { return fxm_on(); }
#define FXM_N 2                                    /* kept results */
#define FXM_SEEN 8                                 /* names seen once (not kept yet) */
typedef struct { uint64_t h, last; BeRt *res; int w, hh, cmask; } FxEnt;
static FxEnt fxm_ent[FXM_N];
static uint64_t fxm_seen[FXM_SEEN];
static int fxm_seen_i, fxm_cur = -1, fxm_x, fxm_y, fxm_w, fxm_h;
static uint64_t cnt_fxm_try, cnt_fxm_ok, cnt_fxm_hit, cnt_fxm_snap, cnt_fxm_px, cnt_fxm_chk, cnt_fxm_bad;
static uint64_t cnt_fxm_why[24];                  /* (fxm_try's refusals by reason: FXR) */
static uint64_t fxm_hash(uint64_t h, const void *p, size_t n)
{
    const uint8_t *b = p;
    while (n >= 8) { uint64_t w; memcpy(&w, b, 8); h = tag_mix(h, w); b += 8; n -= 8; }
    if (n) { uint64_t w = 0; memcpy(&w, b, n); h = tag_mix(h, w ^ ((uint64_t)n << 56)); }
    return h;
}
/* the corners of triangle t of the batch */
static int fxm_tri(const Vtx *v, int n, const uint16_t *idx, int ni, int t, const Vtx **o)
{
    for (int c = 0; c < 3; c++) {
        int i = idx ? (3 * t + c < ni ? (int)idx[3 * t + c] : -1) : 3 * t + c;
        if (i < 0 || i >= n) return 0;
        o[c] = &v[i];
    }
    return 1;
}
/* 0: draw as usual; 1: drawn back from the kept copy; 2: draw, then keep (fxm_cur); 3: draw, then compare */
static int fxm_try(const BeDraw *d, const Key *k, const Rt *r, const Vtx *v, int n, const uint16_t *idx, int ni,
                   int sx0, int sy0, int sx1, int sy1)
{
    fxm_cur = -1;
    static uint64_t xchk;                          /* kept copies unused for ~30 s freed (the menu closed) */
    if (hle_frame >= xchk + 600) {
        xchk = hle_frame;
        for (int e = 0; e < FXM_N; e++)
            if (fxm_ent[e].res && hle_frame > fxm_ent[e].last + 1800) { be_rt_free(fxm_ent[e].res); memset(&fxm_ent[e], 0, sizeof fxm_ent[e]); }
    }
    /* (the refusals by reason, for the stats line: FXR) */
#define FXR(i) do { cnt_fxm_why[i]++; return 0; } while (0)
    if (!r || !d->rt || d->rt != r->be) FXR(0);
    if (d->tex_rt) FXR(1);
    if (d->palon == 2.0f) FXR(2);
    if (d->zwrite || d->date || d->pass2) FXR(3);
    if (d->nrun || d->shuf || d->rv) FXR(4);
    if (d->atest[0] != 0.0f) FXR(5);
    if (d->zb && d->depth != DT_ALWAYS) FXR(6);
    if (!(d->cmask & 7) || (d->cmask & 8)) FXR(7);   /* (alpha: a target keeps it / 128, a copy of it is not exact) */
    if (gs_b2t_ndef || k->ntex || n < 4) FXR(8);
    cnt_fxm_try++;
    const Vtx *t0[3], *t1[3];
    if (!fxm_tri(v, n, idx, ni, 0, t0) || !fxm_tri(v, n, idx, ni, 1, t1)) FXR(9);
    float X0 = t0[0]->x, X1 = X0, Y0 = t0[0]->y, Y1 = Y0;
    for (int c = 0; c < 3; c++) {
        const Vtx *a[2] = {t0[c], t1[c]};
        for (int j = 0; j < 2; j++) {
            if (!d->atl && a[j]->w != 1.0f) FXR(10);   /* (--clutatlas: w is the palette's row, W is 1) */
            if (a[j]->x < X0) X0 = a[j]->x;
            if (a[j]->x > X1) X1 = a[j]->x;
            if (a[j]->y < Y0) Y0 = a[j]->y;
            if (a[j]->y > Y1) Y1 = a[j]->y;
        }
    }
    if (X1 <= X0 || Y1 <= Y0) FXR(11);
    int miss0 = 15, miss1 = 15;                    /* corners each triangle leaves out: bit (x1 ? 1 : 0) | (y1 ? 2 : 0) */
    for (int c = 0; c < 3; c++) {
        const Vtx *a[2] = {t0[c], t1[c]};
        for (int j = 0; j < 2; j++) {
            if ((a[j]->x != X0 && a[j]->x != X1) || (a[j]->y != Y0 && a[j]->y != Y1)) FXR(12);
            int cn = (a[j]->x == X1) | (a[j]->y == Y1) << 1;
            if (d->blend && a[j]->c[3] != 128) FXR(13);   /* (As = 1.0: the destination's weight 0) */
            if (j == 0) miss0 &= ~(1 << cn); else miss1 &= ~(1 << cn);
        }
    }
    if (__builtin_popcount(miss0) != 1 || __builtin_popcount(miss1) != 1) FXR(14);
    if ((__builtin_ctz(miss0) ^ __builtin_ctz(miss1)) != 3) FXR(15);   /* opposite corners: the rectangle's halves */
    if (d->blend) {                                /* (Cs - Cd) * As + Cd, As the vertex alpha (TCC 0) */
        if ((k->alpha & 0xFF) != 0x44 || ((k->prim_bits & 16) && ((k->tex0 >> 34) & 1)) || d->afix >= 0.0f) FXR(16);
        if (k->pabe & 1) FXR(17);
    }
    /* the pixels the rectangle covers (centres inside, as the batch's marking counts them); nothing of the batch
       outside them; within the scissor and the target */
    int x0 = (int)ceilf(X0 - 0.5f), y0 = (int)ceilf(Y0 - 0.5f), x1 = (int)ceilf(X1 - 0.5f) - 1, y1 = (int)ceilf(Y1 - 0.5f) - 1;
    if ((int)ceilf(bb_x0 - 0.5f) < x0 || (int)ceilf(bb_y0 - 0.5f) < y0 || (int)ceilf(bb_x1 - 0.5f) - 1 > x1 ||
        (int)ceilf(bb_y1 - 0.5f) - 1 > y1)
        FXR(18);
    if (x0 < sx0) x0 = sx0;
    if (y0 < sy0) y0 = sy0;
    if (x1 > sx1) x1 = sx1;
    if (y1 > sy1) y1 = sy1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > r->w - 1) x1 = r->w - 1;
    if (y1 > r->h - 1) y1 = r->h - 1;
    if (x1 < x0 || y1 < y0) FXR(19);
    /* worth it: layers over the rectangle (the triangles' area at least ~4 times its own; a copy costs one layer) */
    {
        float area = 0.0f;
        int nt = (idx ? ni : n) / 3;
        for (int t = 0; t < nt; t++) {
            const Vtx *q[3];
            if (!fxm_tri(v, n, idx, ni, t, q)) break;
            float a2 = (q[1]->x - q[0]->x) * (q[2]->y - q[0]->y) - (q[2]->x - q[0]->x) * (q[1]->y - q[0]->y);
            area += 0.5f * (a2 < 0.0f ? -a2 : a2);
        }
        {   /* debug (host): FF12_FXMEMO_LOG=1: the batches that qualify but are not worth it (first 30) */
            static int lg = -1, nl;
            if (lg < 0) lg = getenv("FF12_FXMEMO_LOG") != NULL;
            if (lg && nl < 30 && area < 4.0f * (float)(x1 - x0 + 1) * (float)(y1 - y0 + 1))
                LOG("FXMEMO f%llu: %d triangles, area %.0f over %dx%d at %d,%d (TEX0 %llx ALPHA %llx): not kept\n",
                    (unsigned long long)hle_frame, nt, (double)area, x1 - x0 + 1, y1 - y0 + 1, x0, y0,
                    (unsigned long long)k->tex0, (unsigned long long)k->alpha), nl++;
        }
        if (area < 4.0f * (float)(x1 - x0 + 1) * (float)(y1 - y0 + 1)) FXR(20);
    }
    cnt_fxm_ok++;
    BeDraw c = *d;                                 /* the name */
    c.rt = NULL; c.zb = NULL; c.tex = NULL; c.pal = NULL; c.pidx = NULL; c.pal_rt = NULL; c.run = NULL;
    uint64_t h = fxm_hash(0xF0E1D2C3B4A59687ull, &c, sizeof c);
    h = tag_mix(h, (uint64_t)r->w | (uint64_t)r->h << 16 | (uint64_t)(d->tex != NULL) << 32 | (uint64_t)(d->zb != NULL) << 33);
    h = tag_mix(h, (uint64_t)x0 | (uint64_t)y0 << 16 | (uint64_t)x1 << 32 | (uint64_t)y1 << 48);
    h = fxm_hash(h, v, (size_t)n * sizeof *v);
    if (idx) h = fxm_hash(h, idx, (size_t)ni * sizeof *idx);
    if (d->tex) {                                  /* the texture: TEX0, TEXA, CLAMP and its pages' names */
        int tps = (int)((k->tex0 >> 20) & 63), tw = 1 << ((k->tex0 >> 26) & 15), th = 1 << ((k->tex0 >> 30) & 15);
        h = tag_mix(h, k->tex0 & 0x3FFFFFFFFFull);
        h = tag_mix(h, k->texa);
        h = tag_mix(h, k->clamp);
        ctag_acc = 0x7E57ull;
        for_pages((uint32_t)(k->tex0 & 0x3FFF), (uint32_t)((k->tex0 >> 14) & 63), tps, 0, 0, tw > 1024 ? 1024 : tw,
                  th > 1024 ? 1024 : th, acc_tag);
        h = tag_mix(h, ctag_acc);
    }
    if (d->atl) {                                  /* --clutatlas: the entries of each row its vertices use (ca_pal, the
                                                      atlas's truth; the row numbers are in the vertices' names) */
        int rows[8], nr = 0;
        for (int i = 0; i < n; i++) {
            int row = (int)v[i].w, s = 0;
            if (row < 0 || row >= CA_ROWS || (float)row != v[i].w) FXR(21);
            while (s < nr && rows[s] != row) s++;
            if (s < nr) continue;
            if (nr == 8) FXR(22);                 /* (many palettes: not the menu's layers) */
            rows[nr++] = row;
            h = tag_mix(h, (uint64_t)row << 16 | ca_ne[row]);
            h = fxm_hash(h, ca_pal[row], (size_t)ca_ne[row] * sizeof ca_pal[row][0]);
        }
    } else if (d->palon == 1.0f) {                 /* the palette's entries as the GS looks them up now */
        int tps = (int)((k->tex0 >> 20) & 63);
        int ppsm = (tps == T4 || tps == T4HL || tps == T4HH) ? T4 : T8;
        int off = ppsm == T4 ? (int)((k->tex0 >> 56) & 31) * 16 : 0;
        uint32_t pal[256];
        gs_clut_off = off;
        gs_clut_rgba(ppsm, k->texa, pal);
        gs_clut_off = 0;
        h = fxm_hash(h, pal, sizeof pal);
    }
    fxm_x = x0; fxm_y = y0; fxm_w = x1 - x0 + 1; fxm_h = y1 - y0 + 1;
    for (int e = 0; e < FXM_N; e++)
        if (fxm_ent[e].res && fxm_ent[e].h == h && fxm_ent[e].w == fxm_w && fxm_ent[e].hh == fxm_h) {
            fxm_ent[e].last = hle_frame;
            fxm_cur = e;
            fxm_ent[e].cmask = d->cmask;
            if (fxm_on() >= 2) return 3;
            cnt_fxm_hit++;
            cnt_fxm_px += (uint64_t)fxm_w * (uint64_t)fxm_h;
#ifndef HLE_VITA
            sct_kind = "fxmemo";
#endif
            quad_copy(r->be, r->w, r->h, x0, y0, fxm_ent[e].res, fxm_w, fxm_h, 0, 0, fxm_w, fxm_h, d->cmask, -0.5f);
            fxm_cur = -1;
            return 1;
        }
    int seen = 0;
    for (int i = 0; i < FXM_SEEN; i++) if (fxm_seen[i] == h) seen = 1;
    if (!seen) { fxm_seen[fxm_seen_i] = h; fxm_seen_i = (fxm_seen_i + 1) % FXM_SEEN; return 0; }
    int e = 0;                                     /* seen before: kept, in the slot used least lately */
    for (int i = 1; i < FXM_N && fxm_ent[e].res; i++) if (!fxm_ent[i].res || fxm_ent[i].last < fxm_ent[e].last) e = i;
    if (fxm_ent[e].res && (fxm_ent[e].w != fxm_w || fxm_ent[e].hh != fxm_h)) { be_rt_free(fxm_ent[e].res); fxm_ent[e].res = NULL; }
    if (!fxm_ent[e].res) fxm_ent[e].res = be_rt_new(fxm_w, fxm_h);
    if (!fxm_ent[e].res) return 0;
    fxm_ent[e].h = h; fxm_ent[e].w = fxm_w; fxm_ent[e].hh = fxm_h; fxm_ent[e].last = hle_frame; fxm_ent[e].cmask = d->cmask;
    fxm_cur = e;
    return 2;
}
#undef FXR
/* after the batch was drawn: keep its rectangle (2), or compare the target with the kept copy (3) */
static void fxm_after(int how, const Rt *r)
{
    if (fxm_cur < 0 || !r) return;
    FxEnt *e = &fxm_ent[fxm_cur];
    fxm_cur = -1;
    if (how == 2) {
        cnt_fxm_snap++;
#ifndef HLE_VITA
        sct_kind = "fxkeep";
#endif
        quad_copy(e->res, fxm_w, fxm_h, 0, 0, r->be, r->w, r->h, fxm_x, fxm_y, fxm_w, fxm_h, 15, -0.5f);
        if (fxm_on() < 2) return;                  /* (check: the copy itself compared as well) */
    }
    size_t np = (size_t)fxm_w * (size_t)fxm_h;
    uint32_t *a = malloc(np * 4), *b = malloc(np * 4);
    if (a && b) {
        be_rt_read(r->be, fxm_x, fxm_y, fxm_w, fxm_h, a);
        be_rt_read(e->res, 0, 0, fxm_w, fxm_h, b);
        uint32_t m = 0;                            /* the channels the batch writes */
        for (int c = 0; c < 4; c++) if (e->cmask >> c & 1) m |= 0xFFu << (8 * c);
        uint64_t bad = 0;
        int fx = -1, fy = -1, md = 0;
        uint32_t fa = 0, fb = 0;
        for (size_t i = 0; i < np; i++)
            if ((a[i] ^ b[i]) & m) {
                if (!bad++) { fx = (int)(i % (size_t)fxm_w) + fxm_x; fy = (int)(i / (size_t)fxm_w) + fxm_y; fa = a[i]; fb = b[i]; }
                for (int c = 0; c < 4; c++) {
                    int dc = (int)((a[i] >> (8 * c)) & 255) - (int)((b[i] >> (8 * c)) & 255);
                    if ((m >> (8 * c)) & 255 && (dc < 0 ? -dc : dc) > md) md = dc < 0 ? -dc : dc;
                }
            }
        cnt_fxm_chk++;
        cnt_fxm_bad += bad;
        static int nl;
        if ((bad && nl < 40) || nl < 4) {
            nl++;
            LOG("FXMEMO CHECK f%llu: %dx%d at %d,%d, channels %x: %llu pixels differ (first %d,%d: drawn %08x kept %08x; "
                "most %d)\n", (unsigned long long)hle_frame, fxm_w, fxm_h, fxm_x, fxm_y, e->cmask, (unsigned long long)bad,
                fx, fy, fa, fb, md);
        }
    }
    free(a);
    free(b);
}
static void fxm_stats(void)
{
    if (fxm_on() <= 0) return;
    LOG("GPU --fxmemo %d @frame %llu: batches looked at %llu, qualified %llu, drawn from the kept copy %llu (%llu Kpx), "
        "kept %llu; checks %llu, pixels differing %llu\n", fxm_on(), (unsigned long long)hle_frame,
        (unsigned long long)cnt_fxm_try, (unsigned long long)cnt_fxm_ok, (unsigned long long)cnt_fxm_hit,
        (unsigned long long)(cnt_fxm_px >> 10), (unsigned long long)cnt_fxm_snap, (unsigned long long)cnt_fxm_chk,
        (unsigned long long)cnt_fxm_bad);
    char wb[256];                                  /* the refusals: reason:count (FXR numbers in fxm_try) */
    int o = 0;
    for (int w = 0; w < 24 && o < 220; w++)
        if (cnt_fxm_why[w]) o += snprintf(wb + o, sizeof wb - o, " %d:%llu", w, (unsigned long long)cnt_fxm_why[w]);
    wb[o] = 0;
    LOG("GPU --fxmemo refusals by reason:%s\n", o ? wb : " none");
}

/* --envate: the alpha the shader tests (ff12_gpu_gxm.c variant_src: c.a after the texture function, clamped 0..255)
   passes ATST / AREF for every texel alpha in ta0..ta1 (-1: untextured) and vertex alpha va0..va1 (the native vertex
   shader's input; its output floor(clamp(cs.w * a, 0, par.x)), taken a little wider for the GPU's rounding). 1: it
   cannot fail */
static int env_ate_inv;
static uint64_t cnt_nev[4];                        /* (--cutz census: batches never passing, runs never passing, runs) */
static int env_ate_free(const Key *k, const BeNative *u, int ta0, int ta1, int va0, int va1)
{
    if (!(k->test & 1)) return 0;
    if (env_ate_inv && ((k->test >> 1) & 7) <= 1) return 0;
    if (va0 > va1 || va0 < 0 || va1 > 255) return 0;
    int atst = (int)((k->test >> 1) & 7), aref = (int)((k->test >> 4) & 255);
    if (atst == 0) return 0;
    if (atst == 1) return 1;
    float s = u->cs[3], mx = u->par[0], lo = s * (float)va0, hi = s * (float)va1;
    if (lo > hi) { float x = lo; lo = hi; hi = x; }
    if (lo < 0.0f) lo = 0.0f;
    if (hi < 0.0f) hi = 0.0f;
    if (lo > mx) lo = mx;
    if (hi > mx) hi = mx;
    int vlo = (int)floorf(lo - 1.0f / 256.0f), vhi = (int)floorf(hi + 1.0f / 256.0f);
    if (vlo < 0) vlo = 0;
    if (vhi > 255) vhi = 255;
    int clo = vlo, chi = vhi;
    if (k->prim_bits & 16) {
        if (ta0 < 0 || ta1 < ta0) return 0;
        int tfx = (int)((k->tex0 >> 35) & 3), tcc = (int)((k->tex0 >> 34) & 1);
        if (tcc) {
            if (tfx == 0) { clo = ta0 * vlo / 128; chi = ta1 * vhi / 128; }
            else if (tfx == 2) { clo = ta0 + vlo; chi = ta1 + vhi; }
            else { clo = ta0; chi = ta1; }
        }
    }
    if (clo > 255) clo = 255;
    if (chi > 255) chi = 255;
    if (env_ate_inv) { clo = clo > 0 ? clo - 1 : 0; chi = chi < 255 ? chi + 1 : 255; }   /* (a level to spare) */
    if (env_ate_inv) switch (atst) {                /* (--cutz 128: the test can never PASS) */
    case 2: return clo >= aref;
    case 3: return clo > aref;
    case 4: return chi < aref || clo > aref;
    case 5: return chi < aref;
    case 6: return chi <= aref;
    case 7: return clo == chi && clo == aref;
    }
    else switch (atst) {
    case 2: return chi < aref;
    case 3: return chi <= aref;
    case 4: return clo == chi && clo == aref;
    case 5: return clo >= aref;
    case 6: return clo > aref;
    case 7: return chi < aref || clo > aref;
    }
    return 0;
}
/* --envsc: every pixel of a batch whose vertices lie in box (x y z w minima, maxima) is inside the scissor: its 16
   corners transformed as the native vertex shader does (all with w > 0: the window position of any point of the box,
   and so of any fragment, is a positive-weighted mean of theirs), the window box inside the scissor's pixels with
   1/16 pixel to spare (the shader's own test reads the interpolated position) */
static int env_sc_inside(const Key *k, const BeNative *u, const float *box)
{
    if (!(box[0] <= box[4] && box[1] <= box[5] && box[2] <= box[6] && box[3] <= box[7])) return 0;
    if (!isfinite(box[0]) || !isfinite(box[4]) || !isfinite(box[1]) || !isfinite(box[5]) || !isfinite(box[2]) ||
        !isfinite(box[6]) || !isfinite(box[3]) || !isfinite(box[7])) return 0;
    uint64_t sc = k->scissor;
    float sx0 = (float)(sc & 2047), sx1 = (float)((sc >> 16) & 2047) + 1.0f;
    float sy0 = (float)((sc >> 32) & 2047), sy1 = (float)((sc >> 48) & 2047) + 1.0f;
    const float *m = u->m, mg = 1.0f / 16.0f;
    float ox = u->xf[2] - u->xf[0], oy = u->xf[2] - u->xf[1];
    for (int c = 0; c < 16; c++) {
        float x = box[(c & 1) ? 4 : 0], y = box[(c & 2) ? 5 : 1], z = box[(c & 4) ? 6 : 2], w = box[(c & 8) ? 7 : 3];
        float px = m[0] * x + m[4] * y + m[8] * z + m[12] * w;
        float py = m[1] * x + m[5] * y + m[9] * z + m[13] * w;
        float pw = m[3] * x + m[7] * y + m[11] * z + m[15] * w;
        if (!(pw > 1e-6f)) return 0;
        float X = px / pw + ox, Y = py / pw + oy;
        if (!(X >= sx0 + mg && X <= sx1 - mg && Y >= sy0 + mg && Y <= sy1 - mg)) return 0;
    }
    return 1;
}
/* an env batch's BeDraw with --envate / --envsc applied (its alpha test, second pass, scissor test as made from the
   key: d->atest[0], pass2, onepass as the flush set them) */
static void env_proofs(BeDraw *d, const Key *k, const BeNative *u, int ta0, int ta1, int va0, int va1, const float *box)
{
    d->nevm = 0;
    if (ff12_envate > 0 && d->atest[0] > 0.5f) {
        if (env_ate_free(k, u, ta0, ta1, va0, va1)) { d->atest[0] = 0.0f; d->pass2 = 0; d->onepass = 0; cnt_eate_free++; }
        else {
            cnt_eate_kept++;
            if (ff12_cutz) { env_ate_inv = 1; d->nevm = env_ate_free(k, u, ta0, ta1, va0, va1) ? ~0ull : 0; env_ate_inv = 0; cnt_nev[0] += d->nevm != 0; }
        }
    }
    d->scin = 0;
    if (ff12_envsc > 0 && !c3x_rt) {
        d->scin = env_sc_inside(k, u, box);
        if (d->scin) cnt_esc_in++; else cnt_esc_out++;
    }
}
/* --envsub: the same for a batch in runs with their own uniforms (fl_ru, fl_ea, fl_eb): a proof holds if it holds for
   every run (cnt_esub_ate / _sc: proofs some runs had but the batch lost by the join) */
/* --cutz 256 (lane CUTZ2, exact): kind 5's (--envgpu lit env items) runs whose alpha test can never pass. The lit vertex
   shader's alpha is floor(clamp((l0.w lt.x + l1.w lt.y + l2.w lt.z + l3.w lw) a, 0, 255)) (VS_LIT_*): with l0..l2's w
   exactly 0 and the vertex alphas a >= 0, it is at most floor(l3.w lw_max a_max), lw = nw (n[3] / 32768 < 1) for the
   point light, (nw |nl.x|)^2 <= (nw (|n0.x| + |n1.x| + |n2.x|))^2 for the other module; that bound goes into
   env_ate_free's inverse as the vertex alpha (the native shaders' a). -1: not provable */
static int lit_vmax(const BeLit *l, const int *la)
{
    if (la[0] < 0 || la[1] < 0 || la[2] < -32767) return -1;
    if (l->l[0][3] != 0.0f || l->l[1][3] != 0.0f || l->l[2][3] != 0.0f || !isfinite(l->l[3][3])) return -1;
    if (l->l[3][3] <= 0.0f || la[2] <= 0 || la[1] == 0) return 0;
    float nw = (float)la[2] * (1.0f / 32768.0f), lw;
    if (l->lp[3] > 0.5f) lw = nw;
    else {
        float sx = fabsf(l->n[0][0]) + fabsf(l->n[1][0]) + fabsf(l->n[2][0]);
        if (!isfinite(sx)) return -1;
        lw = nw * sx; lw = lw * lw;
    }
    float x = l->l[3][3] * lw * (float)la[1];
    if (!(x < 1e6f)) return -1;
    int v = (int)floorf(x * 1.0001f + 0.01f);
    return v > 255 ? 255 : v;
}
static uint64_t cnt_lnev[3];                        /* lit two-pass / KEEP batches looked at, runs never, runs */
static void lit_proofs(BeDraw *d, const Key *k, int ue, int nr, const BeNative *u, const BeLit *l, int ta0, int ta1)
{
    d->nevm = 0;
    if (!(ff12_cutz & 256) || d->atest[0] <= 0.5f) return;
    cnt_lnev[0]++;
    env_ate_inv = 1;
    if (!ue) {
        int vm = lit_vmax(l, rla);
        cnt_lnev[2]++;
        if (vm >= 0 && env_ate_free(k, u, ta0, ta1, 0, vm)) { d->nevm = ~0ull; cnt_lnev[1]++; }
    } else {
        for (int r = 0; r < nr && r < 64; r++) {
            int vm = lit_vmax(&fl_rl[r], fl_la[r]);
            cnt_lnev[2]++;
            if (vm >= 0 && env_ate_free(k, &fl_ru[r], ta0, ta1, 0, vm)) { d->nevm |= 1ull << r; cnt_lnev[1]++; }
        }
    }
    env_ate_inv = 0;
}
static void env_proofs_runs(BeDraw *d, const Key *k, int nr, int ta0, int ta1)
{
    d->nevm = 0;
    if (ff12_envate > 0 && d->atest[0] > 0.5f) {
        int nf = 0;
        for (int r = 0; r < nr; r++) nf += env_ate_free(k, &fl_ru[r], ta0, ta1, fl_ea[r][0], fl_ea[r][1]);
        if (nf == nr) { d->atest[0] = 0.0f; d->pass2 = 0; d->onepass = 0; cnt_eate_free++; }
        else {
            cnt_eate_kept++; if (nf) cnt_esub_ate++;
            if (ff12_cutz) {                       /* (census: runs whose test can never pass - pass 1 draws nothing) */
                env_ate_inv = 1; d->nevm = 0;
                int nn = 0;
                for (int r = 0; r < nr; r++) if (env_ate_free(k, &fl_ru[r], ta0, ta1, fl_ea[r][0], fl_ea[r][1])) { nn++; if (r < 64) d->nevm |= 1ull << r; }
                env_ate_inv = 0;
                cnt_nev[0] += nn == nr; cnt_nev[1] += (uint64_t)nn; cnt_nev[2] += (uint64_t)nr;
            }
        }
    }
    d->scin = 0;
    if (ff12_envsc > 0 && !c3x_rt) {
        int ni = 0;
        for (int r = 0; r < nr; r++) ni += env_sc_inside(k, &fl_ru[r], fl_eb[r]);
        d->scin = ni == nr;
        if (d->scin) cnt_esc_in++; else { cnt_esc_out++; if (ni) cnt_esub_sc++; }
    }
}

/* FF12_NEVCEN=f0:f1 (host census, lane CUTZ2, default off): the env blended two-pass / KEEP batches' triangles whose
   alpha test provably can never PASS (per-triangle texel box of S/Q T/Q one texel wider for the bilinear taps, wrapped /
   clamped as CLAMP says, through env_ate_free's inverse with the triangle's vertex alphas), weighted by the triangle's
   window area (scissor-clamped corners, no occlusion). Splits: runs --cutz 128 skips already (run-level proof), and in
   the other runs the never-pass triangles; extra draws = never / other changes in index order inside those runs. */
static long long nc_f0 = -2, nc_f1;
static double nc_area[2][3];                       /* class: [0] all, [1] in runs already skipped, [2] never triangles elsewhere */
static uint64_t nc_cnt[2][6];                      /* runs, runs skipped, runs mixed, triangles never elsewhere, extra draws, triangles */
static uint64_t nc_skip[4];
static const CsTex *nc_t;
static uint64_t nc_ta;
static uint32_t nc_ver;
static uint8_t *nc_a;
static int nc_alpha_plane(const CsTex *t, uint64_t ta)
{
    if (t == nc_t && ta == nc_ta && t->ver == nc_ver && nc_a) return 1;
    free(nc_a); nc_a = NULL; nc_t = NULL;
    if (!t->px || t->tw <= 0 || t->th <= 0) return 0;
    nc_a = calloc((size_t)t->tw * t->th, 1);
    if (!nc_a) return 0;
    if (t->psm == T8 || t->psm == T4) {
        uint32_t pal[256];
        ct_pal_rgba(t, ta, pal);
        for (size_t i = 0; i < (size_t)t->tw * t->th; i++) nc_a[i] = (uint8_t)(pal[t->px[i]] >> 24);
    } else {
        for (int y = 0; y < t->h && y < t->th; y++)
            for (int x = 0; x < t->w && x < t->tw; x++) nc_a[(size_t)y * t->tw + x] = (uint8_t)(ct_conv(t->psm, ct_raw(t, y * t->w + x), ta) >> 24);
    }
    nc_t = t; nc_ta = ta; nc_ver = t->ver;
    return 1;
}
static void nc_report(void)
{
    for (int c = 0; c < 2; c++) {
        double a = nc_area[c][0];
        LOG("NEVCEN f%lld-%lld %s: window px %.0f; in runs --cutz 128 skips %.0f (%.1f %%); never-pass triangles in other runs %.0f (%.1f %%); "
            "runs %llu, skipped %llu, mixed %llu; triangles %llu, never elsewhere %llu; extra draws for a split %llu\n", nc_f0, nc_f1,
            c ? "opaque cut-outs" : "blended two-pass", a, nc_area[c][1], a > 0 ? 100.0 * nc_area[c][1] / a : 0.0, nc_area[c][2],
            a > 0 ? 100.0 * nc_area[c][2] / a : 0.0, (unsigned long long)nc_cnt[c][0], (unsigned long long)nc_cnt[c][1],
            (unsigned long long)nc_cnt[c][2], (unsigned long long)nc_cnt[c][5], (unsigned long long)nc_cnt[c][3], (unsigned long long)nc_cnt[c][4]);
    }
    LOG("NEVCEN skipped: FST batches %llu, triangles with w <= 0 %llu, batches without texture data %llu, region-wrap batches %llu\n",
        (unsigned long long)nc_skip[0], (unsigned long long)nc_skip[1], (unsigned long long)nc_skip[2], (unsigned long long)nc_skip[3]);
}
static void nev_census(const BeDraw *d, const Key *k, const BeNative *u, const VtxN *vb, const uint32_t *ix, int ni)
{
    if (nc_f0 == -2) {
        const char *e = getenv("FF12_NEVCEN");
        nc_f0 = -1;
        if (e) { nc_f0 = atoll(e); const char *c = strchr(e, ':'); nc_f1 = c ? atoll(c + 1) : nc_f0 + 600; }
    }
    if (nc_f0 < 0 || !d->env || d->atest[0] <= 0.5f || !d->zwrite || !vb) return;
    long long f = (long long)hle_frame;
    if (f < nc_f0) return;
    if (f >= nc_f1) { nc_report(); nc_f0 = -1; return; }
    int c = d->blend && d->pass2 ? 0 : (!d->blend && !d->pass2) ? 1 : -1;
    if (c < 0) return;
    if (k->prim_bits & 256) { nc_skip[0]++; return; }
    const CsTex *t = k->ntex > 0 && k->ntex - 1 < CENV_MAX_TEX ? cs_tex[k->ntex - 1] : NULL;
    if (!t || !nc_alpha_plane(t, k->texa)) { nc_skip[2]++; return; }
    int wms = (int)(k->clamp & 3), wmt = (int)((k->clamp >> 2) & 3);
    if (wms >= 2 || wmt >= 2) { nc_skip[3]++; return; }
    const int TW = 1 << ((k->tex0 >> 26) & 15), TH = 1 << ((k->tex0 >> 30) & 15), tw = t->tw, th = t->th;
    float sx0 = (float)d->sx, sy0 = (float)d->sy, sx1 = (float)(d->sx + d->sw), sy1 = (float)(d->sy + d->sh);
    const int nr = d->nrun > 1 && d->run ? d->nrun : 1;
    for (int r = 0; r < nr; r++) {
        const int i0 = r ? d->run[r - 1] : 0, i1 = r < nr - 1 ? d->run[r] : ni;
        const BeNative *uk = d->runu ? &d->runu[r] : u;
        const int skipped = nr > 1 ? r < 64 && (d->nevm >> r & 1) : d->nrun <= 1 ? (int)(d->nevm & 1) : d->nevm == ~0ull;
        const float *m = uk->m, ox = uk->xf[2] - uk->xf[0], oy = uk->xf[2] - uk->xf[1];
        int prev = -1, nnev = 0, nall = 0;
        nc_cnt[c][0]++;
        if (skipped) nc_cnt[c][1]++;
        for (int i = i0; i + 2 < i1 && i + 2 < ni; i += 3) {
            float X[3], Y[3], U[3], V[3];
            int va0 = 255, va1 = 0, bad = 0;
            for (int j = 0; j < 3; j++) {
                const VtxN *p = &vb[ix[i + j]];
                float px = m[0] * p->x + m[4] * p->y + m[8] * p->z + m[12] * p->w;
                float py = m[1] * p->x + m[5] * p->y + m[9] * p->z + m[13] * p->w;
                float pw = m[3] * p->x + m[7] * p->y + m[11] * p->z + m[15] * p->w;
                if (!(pw > 1e-6f) || !(p->q != 0.0f)) { bad = 1; break; }
                X[j] = fminf(fmaxf(px / pw + ox, sx0), sx1); Y[j] = fminf(fmaxf(py / pw + oy, sy0), sy1);
                U[j] = (p->s + uk->par[1]) / p->q * (float)TW; V[j] = (p->t + uk->par[2]) / p->q * (float)TH;
                if (p->c[3] < va0) va0 = p->c[3];
                if (p->c[3] > va1) va1 = p->c[3];
            }
            if (bad) { nc_skip[1]++; prev = 0; continue; }
            double area = 0.5 * fabs((double)(X[1] - X[0]) * (Y[2] - Y[0]) - (double)(X[2] - X[0]) * (Y[1] - Y[0]));
            nc_area[c][0] += area;
            nc_cnt[c][5]++;
            if (skipped) { nc_area[c][1] += area; continue; }
            float u0 = fminf(U[0], fminf(U[1], U[2])), u1 = fmaxf(U[0], fmaxf(U[1], U[2]));
            float v0 = fminf(V[0], fminf(V[1], V[2])), v1 = fmaxf(V[0], fmaxf(V[1], V[2]));
            long long x0 = (long long)floorf(u0 - 0.5f), x1 = (long long)floorf(u1 - 0.5f) + 1;
            long long y0 = (long long)floorf(v0 - 0.5f), y1 = (long long)floorf(v1 - 0.5f) + 1;
            if (wms == 1) { if (x0 < 0) x0 = 0; if (x1 > tw - 1) x1 = tw - 1; if (x0 > x1) x0 = x1; }
            else if (x1 - x0 + 1 >= tw) { x0 = 0; x1 = tw - 1; }
            if (wmt == 1) { if (y0 < 0) y0 = 0; if (y1 > th - 1) y1 = th - 1; if (y0 > y1) y0 = y1; }
            else if (y1 - y0 + 1 >= th) { y0 = 0; y1 = th - 1; }
            int amin = 255, amax = 0;
            for (long long y = y0; y <= y1 && amax < 255; y++) {
                int yy = (int)(((y % th) + th) % th);
                for (long long x = x0; x <= x1; x++) {
                    int a = nc_a[(size_t)yy * tw + (int)(((x % tw) + tw) % tw)];
                    if (a < amin) amin = a;
                    if (a > amax) amax = a;
                }
            }
            env_ate_inv = 1;
            int nv = env_ate_free(k, uk, amin, amax, va0, va1);
            env_ate_inv = 0;
            if (nv) { nc_area[c][2] += area; nc_cnt[c][3]++; nnev++; }
            nall++;
            if (prev >= 0 && nv != prev) nc_cnt[c][4]++;
            prev = nv;
        }
        if (nnev && nnev < nall) nc_cnt[c][2]++;
    }
}

/* ------------------------------------------------------------------ --dofrt: the depth of field's target, private
   --dofrt N (host FF12_DOFRT=N; default 0). The cutscene depth of field (EFFECTS_CENSUS.md E1; fn_0025dc00 at render
   stage 15) draws, every frame it is on: depth bands into the frame's alpha (untextured, FBMSK 0x00ffffff, Z tested,
   no Z write), a bilinear 2:1 downsample of the frame into FBP 150 FBW 4 CT32 (256 x 256 = TBP 2a00 .. 2e00), and 4
   taps x 16 sprites sampling TEX0 2a00 TBW 4 CT32 back onto the frame. FBP 150 is texture memory the game restores
   each frame (character textures before the DOF, the font atlas right after it): as a GS target its pages were read
   back for the font upload and synced up again before the next downsample (golden 3 f7504-7804: 1574 read-backs,
   7689 RT uploads, all of them this effect). --dofrt 1: the downsample is drawn into a private target that owns no GS
   memory (as --c3 2's atlases), and the composite samples it (the same size, offsets and sampler as the GS target's:
   the same pixels). GS memory there keeps what the CPU side last wrote, so the restoring uploads meet no GPU-owned
   page: no read-backs, no RT syncs, and same-content re-sends --upskip can skip.
   Recognised by GS state, in order: (1) the bands: an untextured batch into a 512-wide CT32 target with FBMSK
   0x00ffffff, Z test on, ZMSK; then, right after (no other batch between), (2) the downsample: textured (CT32, TBW 8:
   the frame), no blend, no FST, FBMSK 0, CT32 target at most 512 wide - redirected; then (3) a batch sampling CT32 at
   that target's base with its width while it is valid - served from the private target. Valid until a transfer
   (taken or skipped) or another draw writes its pages (counted; before a composite: a conflict - the PS2 would sample
   the mix). Exact while nothing reads those pages' DOF pixels from GS memory before the game overwrites them: the
   host check FF12_DOFRT_CHECK=1 (ff12_gs.c) proves it per run (DOFCHK line: reads meeting DOF pixels 0). */
int ff12_dofrt = -1;
int ff12_gpu_dofrt_on(void)
{
    if (ff12_dofrt < 0) { const char *e = getenv("FF12_DOFRT"); ff12_dofrt = e ? atoi(e) : FF12_DEF_DOFRT; }
    return ff12_dofrt > 0;
}

/* --texfilt N (host FF12_TEXFILT=N; default 0: every texture point-sampled, as before): TEX1's filter honoured
   (ff12_gpu.h). The class goes into the batch key (a change of filter ends the batch), BeDraw.filt says it to the
   back-end. The texels a filtered batch samples reach half a texel further (the second tap): its decoded extent is
   widened by that, unless REGION_CLAMP holds the taps inside (texfilt_widen) */
int ff12_texfilt = -1;
static uint64_t tf_cls_mix, tf_cls_mip;            /* keys made from a TEX1 whose MMAG / MMIN differ, that asks for mips */
int ff12_gpu_texfilt_on(void)
{
    if (ff12_texfilt < 0) { const char *e = getenv("FF12_TEXFILT"); ff12_texfilt = e ? atoi(e) : FF12_DEF_TEXFILT; }
    return ff12_texfilt > 0;
}
/* --tf4 N (host FF12_TF4=N; tf4tap): bits in ff12_tf4.h (1: REPEAT / REGION_REPEAT axes proven not to wrap clamped,
   the sampler's bilinear instead of the 4 taps); both back-ends apply it (GL: the same taps, exact) */
int ff12_tf4 = -1;
/* --ui6 N (lane UI6, 2026-11-26; default 0, host FF12_UI6): the UI's remaining GS-side cost, exact cuts. Bit 0 (U1):
   --tf4's period proof stops walking a draw's triangles once its range already spans two periods (ff12_tf4.h) */
int ff12_ui6 = -1;
int ff12_ui6_on(void)
{
    if (ff12_ui6 < 0) { const char *e = getenv("FF12_UI6"); ff12_ui6 = e ? atoi(e) : FF12_DEF_UI6; if (ff12_ui6) LOG("UI6: --ui6 %d\n", ff12_ui6); }
    return ff12_ui6;
}
int ff12_tf4_on(void)
{
    if (ff12_tf4 < 0) { const char *e = getenv("FF12_TF4"); ff12_tf4 = e ? atoi(e) : FF12_DEF_TF4; }
    return ff12_tf4 > 0 ? ff12_tf4 : 0;
}
uint32_t ff12_tf_class(uint64_t tex1)
{
    int lcm = (int)(tex1 & 1), mxl = (int)((tex1 >> 2) & 7), mag = (int)((tex1 >> 5) & 1), mmin = (int)((tex1 >> 6) & 7);
    int minlin = mmin == 1 || (mmin & 4) != 0;
    int k = (int)((tex1 >> 32) & 0xFFF);
    if (k & 0x800) k -= 0x1000;                    /* (K: signed 7.4 fixed point) */
    int lin = !lcm ? (mag || minlin) : k <= 0 ? mag : minlin;
    { static int nk = -1; if (nk < 0) { const char *e = getenv("FF12_TFKEY"); nk = e && *e == '0'; } if (nk) lin = 0; }   /* (debug: class ignored) */
    if (mag != minlin) tf_cls_mix++;               /* (counted per key made: the batch key keeps TF_ON / TF_LIN only, so */
    if (mxl > 0 && mmin >= 2) tf_cls_mip++;        /* that nothing else of TEX1 ends a batch) */
    return TF_ON | (lin ? TF_LIN : 0);
}
/* the stats: batches / indices by how they were sampled: [0] point (TEX1 nearest), [1] bilinear, [2] bilinear wanted but
   kept point (a texture the back-end cannot filter: none here yet); by source [0] GS-memory texture, [1] render
   target, [2] --cenvn env texture, [3] other; LOD-dependent (MMAG != MMIN) and mip-asking batches */
static uint64_t tf_b[3][4], tf_i[3][4], tf_wid, tf_polish, tf_nowid_rt, tf_clamped;
static int tf_clampx;                              /* (the batch being flushed: filtered, extent not widened) */
static uint64_t tf_why[7];                         /* filtered indices: clutatlas, gpureint, REGION_REPEAT, REPEAT not at
                                                      the texture's own size / offset (4 taps), REPEAT the sampler can
                                                      wrap, CLAMP / REGION_CLAMP only */
/* a filtered batch's extent widened by half a texel (the second tap) only when that brings in no page the point
   extent did not have: a new page costs a decode, a target's page a read-back (~80 us a page on the Vita), and the
   wider page set makes later transfers into those pages end batches and decode again (device g5 2026-10-31: +2 %
   flushes, GS thread +3 %). Otherwise the taps are clamped to the point extent instead (texfilt_clamp: the back-end
   sees REGION_CLAMP to it), so no undecoded texel is read; the edge's last half texel repeats the edge texel */
static uint8_t tfw_pg[64];                         /* (pages of the extent as point sampling has it) */
static int tfw_hit;
static void tfw_mark(int p) { tfw_pg[p >> 3] |= (uint8_t)(1u << (p & 7)); }
static void tfw_test(int p) { if (!(tfw_pg[p >> 3] >> (p & 7) & 1)) tfw_hit = 1; }
static void tf_rect(int wm, float lo, float hi, float n, int *a, int *b)   /* (as the flush: first texel, end; 0 0 all) */
{
    *b = (wm == 1 || (wm == 0 && lo >= 0.0f && hi <= n)) ? (int)ceilf(hi) : 0;
    *a = lo > 0.0f ? (int)floorf(lo) : 0;
    if (*b <= 0 || *a >= *b) { *a = 0; *b = (int)n; }
    if (*b > (int)n) *b = (int)n;
}
static int tf_widen_ok(uint64_t tex0, int wms, int wmt, float ftw, float fth, float s0, float s1, float t0, float t1)
{
    if (wms == 2 && wmt == 2) return 1;            /* (REGION_CLAMP: the extent is MINU..MAXU either way) */
    uint32_t tbp = (uint32_t)(tex0 & 0x3FFF), tbw = (uint32_t)((tex0 >> 14) & 63);
    int psm = (int)((tex0 >> 20) & 63);
    if (ftw > 1024.0f) ftw = 1024.0f;
    if (fth > 1024.0f) fth = 1024.0f;
    int a0, a1, b0, b1, c0, c1, d0, d1;
    tf_rect(wms == 2 ? 1 : wms, s0, s1, ftw, &a0, &a1); tf_rect(wmt == 2 ? 1 : wmt, t0, t1, fth, &b0, &b1);
    tf_rect(wms == 2 ? 1 : wms, s0 - 0.5f, s1 + 0.5f, ftw, &c0, &c1); tf_rect(wmt == 2 ? 1 : wmt, t0 - 0.5f, t1 + 0.5f, fth, &d0, &d1);
    if (a0 == c0 && a1 == c1 && b0 == d0 && b1 == d1) return 1;
    memset(tfw_pg, 0, sizeof tfw_pg);
    tfw_hit = 0;
    for_pages(tbp, tbw, psm, a0, b0, a1 - a0, b1 - b0, tfw_mark);
    for_pages(tbp, tbw, psm, c0, d0, c1 - c0, d1 - d0, tfw_test);
    if (tfw_hit) tf_nowid_rt++;
    return !tfw_hit;
}
static BeRt *dof_rt;
static int dof_w, dof_ph, dof_valid, dof_used, dof_hit;   /* dof_ph: 1 the last batch was the bands, 2 a downsample */
static uint32_t dof_fbp, dof_fbw;
static uint64_t dof_st[8];                         /* downsample batches, composite batches, invalidated by a transfer,
                                                      by a draw, conflicts (before a composite), no target, downsample
                                                      looks without the bands */
static void dof_acc(int p) { if ((((uint32_t)p - dof_fbp) & 511) < dof_fbw * (uint32_t)(RT_H / 32)) dof_hit = 1; }
static void dof_invalidate(int by)
{
    dof_valid = 0;
    dof_st[by]++;
    if (!dof_used) dof_st[4]++;
}
/* a transfer's destination (ff12_gs.c trx_start: every TRXDIR 0 / 2, taken, deferred or skipped) */
void ff12_gpu_dof_trx(uint64_t bb, uint64_t pos, uint64_t rg)
{
    if (!dof_valid) return;
    dof_hit = 0;
    for_pages((uint32_t)((bb >> 32) & 0x3FFF), (uint32_t)((bb >> 48) & 63), (int)((bb >> 56) & 63), (int)((pos >> 32) & 2047),
              (int)((pos >> 48) & 2047), (int)(rg & 4095), (int)((rg >> 32) & 4095), dof_acc);
    if (!dof_hit) return;
    fr_cur = FR_OTHER;
    ff12_gpu_flush();                              /* (the queued batch first: a composite before the write samples
                                                      the DOF's pixels) */
    if (dof_valid) dof_invalidate(2);
}
/* the batch: 1 the DOF's downsample (drawn into dof_rt), 2 its composite (sampling dof_rt), 0 neither */
static int dof_class(const Key *k, int native, uint32_t fbp, uint32_t fbw, int fpsm)
{
    int ph = dof_ph;
    dof_ph = 0;
    if (native) return 0;
    uint32_t fbmsk = (uint32_t)(k->frame >> 32);
    int tme = (k->prim_bits & 16) != 0;
    if (!tme && fbw == 8 && fpsm == CT32 && fbmsk == 0x00FFFFFFu && ((k->test >> 16) & 1) && ((k->zbuf >> 32) & 1)) {
        dof_ph = 1;                                /* (1) the depth bands */
        return 0;
    }
    if (!tme) return 0;
    int tpsm = (int)((k->tex0 >> 20) & 63);
    uint32_t tbp = (uint32_t)(k->tex0 & 0x3FFF), tbw = (uint32_t)((k->tex0 >> 14) & 63);
    if (tpsm == CT32 && tbw == 8 && fpsm == CT32 && fbmsk == 0 && fbw && fbw <= 8 && !(k->prim_bits & (64 | 256)) &&
        (fbp << 5) != tbp) {                       /* (2) the downsample */
        if (!ph) { dof_st[6]++; return 0; }
        int w = (int)fbw * 64;
        if (dof_rt && dof_w != w) { lz_drop(dof_rt); be_rt_free(dof_rt); dof_rt = NULL; }
        if (!dof_rt) { dof_rt = be_rt_new(w, RT_H); dof_w = w; }
        if (!dof_rt) { dof_st[5]++; return 0; }
        if (ph == 1) dof_used = 0;                 /* (a new downsample) */
        dof_fbp = fbp; dof_fbw = fbw; dof_valid = 1;
        dof_ph = 2;
        dof_st[0]++;
        return 1;
    }
    if (dof_valid && tpsm == CT32 && tbp == dof_fbp << 5 && tbw == dof_fbw && fbp != dof_fbp) {
        dof_used = 1;                              /* (3) the composite */
        dof_st[1]++;
        return 2;
    }
    return 0;
}

/* ------------------------------------------------------------------ --dofrt 2: the depth of field drawn natively
   On --dofrt 1's private target (the same recognition, dof_class), two of the effect's three phases get the GPU's own
   drawing (be_dof_ok: the shaders compiled; else --dofrt 1's): the downsample's 8 sprites with a bilinear sampler (the
   GS's TEX1 61; the GS-path shader samples point), and the composite's 4 tap layers x 16 sprites (4 blended full-screen
   layers) as ONE quad whose shader takes the 4 taps (BeDraw.dof 2: blend ONE, SRC_ALPHA; the GS's 4 ALPHA 44 steps in
   one, no per-step rounding). The taps come from the batch's own sprites (each sprite's S T -> pixel mapping; grouped by
   offset), so the game's parameters (focus, bands, radius) need no porting; the depth bands stay the game's sprites
   (exact: they are depth tested). The frame's alpha keeps the bands' (the GS writes the last tap's texel alpha there;
   nothing reads it before the next frame's clear: draw log g5 f19400, the UI after it has no DATE / destination-alpha
   blend). Not exact: bilinear vs the GS-path's point sampling, one rounding instead of four. */
static float dof2_u[2][36];                        /* the uniforms (BeDraw.dofu) of the downsample, the composite */
static uint64_t dof2_st[8];                        /* native downsamples, composites; fallbacks: not sprites, taps
                                                      (more than 4 / scale), colour / blend / TFX, coverage, no shader */
static int ff12_gpu_dof2_on(void)
{
    static int ok = -1;
    if (ff12_dofrt != 2) return 0;
    if (ok < 0) ok = be_dof_ok();
    if (!ok) dof2_st[7]++;
    return ok;
}
/* dofx 1: the downsample - set d up for the bilinear shader (drawn as the batch). dofx 2: the composite - drawn here as
   one quad (1; 0: not taken, the batch is drawn as before) */
static int dof2_draw(BeDraw *d, const Key *k, int dofx, const Vtx *v, int n, const uint16_t *idx, int ni, int sx0, int sy0,
                     int sx1, int sy1, int rw, int rh)
{
    if (!ff12_gpu_dof2_on() || !d->tex_rt || d->tex_rt == d->rt) return 0;
    int tfx = (int)((k->tex0 >> 35) & 3), fst = (k->prim_bits & 256) != 0, cnt = idx ? ni : n;
    float tw = d->tsize[0], th = d->tsize[1];
    const float eps = 1.0f / 64.0f;
    if (tfx > 1 || cnt < 6 || cnt % 6) { dof2_st[3]++; return 0; }
    for (int i = 0; i < cnt; i++) {               /* modulate by 128 (or decal): the texel as it is */
        const Vtx *a = &v[idx ? idx[i] : i];
        if (tfx == 0 && (a->c[0] != 128 || a->c[1] != 128 || a->c[2] != 128 || a->c[3] != 128)) { dof2_st[4]++; return 0; }
    }
    if (dofx == 1) {
        float *u = dof2_u[0];
        int wms = (int)(k->clamp & 3), wmt = (int)((k->clamp >> 2) & 3);
        u[0] = wms == 2 ? (float)((k->clamp >> 4) & 1023) + 0.5f : wms == 1 ? 0.5f : -1e9f;
        u[2] = wms == 2 ? (float)((k->clamp >> 14) & 1023) + 0.5f : wms == 1 ? tw - 0.5f : 1e9f;
        u[1] = wmt == 2 ? (float)((k->clamp >> 24) & 1023) + 0.5f : wmt == 1 ? 0.5f : -1e9f;
        u[3] = wmt == 2 ? (float)((k->clamp >> 34) & 1023) + 0.5f : wmt == 1 ? th - 0.5f : 1e9f;
        d->dof = 1; d->dofu = u;
        d->atest[0] = 0.0f; d->pass2 = 0; d->onepass = 0; d->nrun = 0; d->date = 0; d->rv = 0; d->atl = 0;
        d->palon = 0.0f;
        dof2_st[0]++;
        return 0;
    }
    if ((k->alpha & 0xFF) != 0x44 || !(k->prim_bits & 64) || !((k->tex0 >> 34) & 1)) { dof2_st[4]++; return 0; }
    /* the taps: per sprite (2 triangles: (x0 y0) (x1 y0) (x0 y1) | (x1 y0) (x1 y1) (x0 y1)) its pixel -> texel map */
    float go[4][2], gr[4][4], gk[2] = {0.0f, 0.0f}, garea[4];
    int ng = 0;
    for (int i = 0; i < cnt; i += 6) {
        const Vtx *a = &v[idx ? idx[i] : i], *b = &v[idx ? idx[i + 4] : i + 4];
        const Vtx *a1 = &v[idx ? idx[i + 1] : i + 1], *a2 = &v[idx ? idx[i + 2] : i + 2];
        if (a1->y != a->y || a1->x != b->x || a2->x != a->x || a2->y != b->y) { dof2_st[2]++; return 0; }
        float X0 = a->x - 0.5f + eps, Y0 = a->y - 0.5f + eps, X1 = b->x - 0.5f + eps, Y1 = b->y - 0.5f + eps;
        float qa = fst || a->q == 0.0f ? 1.0f : a->q, qb = fst || b->q == 0.0f ? 1.0f : b->q;
        float u0 = fst ? a->s : a->s / qa * tw, v0 = fst ? a->t : a->t / qa * th;
        float u1 = fst ? b->s : b->s / qb * tw, v1 = fst ? b->t : b->t / qb * th;
        if (u1 == u0 || v1 == v0 || X1 <= X0 || Y1 <= Y0) { dof2_st[2]++; return 0; }
        float kx = (X1 - X0) / (u1 - u0), ky = (Y1 - Y0) / (v1 - v0);
        if (!gk[0]) { gk[0] = kx; gk[1] = ky; }
        else if (fabsf(kx - gk[0]) > 1e-3f * fabsf(gk[0]) || fabsf(ky - gk[1]) > 1e-3f * fabsf(gk[1])) { dof2_st[3]++; return 0; }
        float ox = X0 - u0 * kx, oy = Y0 - v0 * ky;
        int g = 0;
        while (g < ng && (fabsf(go[g][0] - ox) > 1.0f / 32 || fabsf(go[g][1] - oy) > 1.0f / 32)) g++;
        if (g == ng) {
            if (ng == 4) { dof2_st[3]++; return 0; }
            go[g][0] = ox; go[g][1] = oy;
            gr[g][0] = X0; gr[g][1] = Y0; gr[g][2] = X1; gr[g][3] = Y1;
            garea[g] = 0.0f;
            ng++;
        }
        if (X0 < gr[g][0]) gr[g][0] = X0;
        if (Y0 < gr[g][1]) gr[g][1] = Y0;
        if (X1 > gr[g][2]) gr[g][2] = X1;
        if (Y1 > gr[g][3]) gr[g][3] = Y1;
        garea[g] += (X1 - X0) * (Y1 - Y0);
    }
    float *u = dof2_u[1];
    memset(u, 0, 36 * sizeof *u);
    int qx0 = 1 << 30, qy0 = 1 << 30, qx1 = -(1 << 30), qy1 = -(1 << 30);
    for (int g = 0; g < 4; g++) {
        if (g >= ng) { u[16 + 4 * g] = u[17 + 4 * g] = 1e9f; u[18 + 4 * g] = u[19 + 4 * g] = -1e9f; continue; }
        float area = (gr[g][2] - gr[g][0]) * (gr[g][3] - gr[g][1]);
        if (fabsf(area - garea[g]) > 1.0f) { dof2_st[5]++; return 0; }   /* (the layer's sprites tile its box) */
        /* (the toff offset folded in: texel = (p - o) / k + toff) */
        u[4 * g] = go[g][0] - d->toff[0] * gk[0]; u[4 * g + 1] = go[g][1] - d->toff[1] * gk[1];
        /* the pixels the GS draws: x with X0 <= x < X1 (sprites own their top and left edges) */
        float r0 = ceilf(gr[g][0]), r1 = ceilf(gr[g][1]), r2 = ceilf(gr[g][2]), r3 = ceilf(gr[g][3]);
        u[16 + 4 * g] = r0; u[17 + 4 * g] = r1; u[18 + 4 * g] = r2; u[19 + 4 * g] = r3;
        if ((int)r0 < qx0) qx0 = (int)r0;
        if ((int)r1 < qy0) qy0 = (int)r1;
        if ((int)r2 > qx1) qx1 = (int)r2;
        if ((int)r3 > qy1) qy1 = (int)r3;
    }
    u[32] = 1.0f / gk[0]; u[33] = 1.0f / gk[1]; u[34] = 1.0f / d->tsize[2]; u[35] = 1.0f / d->tsize[3];
    if (qx0 < sx0) qx0 = sx0;                      /* the quad: the layers' union inside the scissor */
    if (qy0 < sy0) qy0 = sy0;
    if (qx1 > sx1 + 1) qx1 = sx1 + 1;
    if (qy1 > sy1 + 1) qy1 = sy1 + 1;
    if (qx0 < 0) qx0 = 0;
    if (qy0 < 0) qy0 = 0;
    if (qx1 > rw) qx1 = rw;
    if (qy1 > rh) qy1 = rh;
    dof2_st[1]++;
    if (qx1 <= qx0 || qy1 <= qy0) return 1;
    BeDraw e = *d;
    e.dof = 2; e.dofu = u;
    e.blend = 1; e.beq = BE_ADD; e.bsrc = BF_ONE; e.bdst = BF_SRC_ALPHA;
    e.cmask &= 7;                                  /* (the frame's alpha keeps the bands') */
    e.zb = NULL; e.depth = DT_OFF; e.zwrite = 0; e.sten = 0;
    e.atest[0] = 0.0f; e.pass2 = 0; e.onepass = 0; e.nrun = 0; e.run = NULL; e.date = 0; e.rv = 0; e.atl = 0;
    e.palon = 0.0f; e.pal = NULL; e.afix = -1.0f;
    float X0 = (float)qx0, Y0 = (float)qy0, X1 = (float)qx1, Y1 = (float)qy1;
    Vtx q[6] = {{X0, Y0, 0, {128, 128, 128, 128}, X0 - 0.5f, Y0 - 0.5f, 1, 1.0f},
                {X1, Y0, 0, {128, 128, 128, 128}, X1 - 0.5f, Y0 - 0.5f, 1, 1.0f},
                {X0, Y1, 0, {128, 128, 128, 128}, X0 - 0.5f, Y1 - 0.5f, 1, 1.0f},
                {X1, Y0, 0, {128, 128, 128, 128}, X1 - 0.5f, Y0 - 0.5f, 1, 1.0f},
                {X1, Y1, 0, {128, 128, 128, 128}, X1 - 0.5f, Y1 - 0.5f, 1, 1.0f},
                {X0, Y1, 0, {128, 128, 128, 128}, X0 - 0.5f, Y1 - 0.5f, 1, 1.0f}};
    be_draw(&e, q, 6);
    return 1;
}

/* (--gsprof 1, gsfight) the flush's parts as zones of their own, one after another (fl_*): FZ_NEXT ends the part
   open and begins the next; the function's exit ends the last */
/* --e3skip N (gsfight; host FF12_E3SKIP; default 0): EFFECTS_CENSUS E3's post copies are not drawn - the frame copied
   2:1 into FBP 1e0 / 1b8 (FBW 4, 256 x 224: one sprite, TME + FST, no blend, the source CT24 TBW 8 at TBP 0000 /
   0e00, the two frame buffers), by fn_0027ff70 at render stages 11 and 14, every frame. Each costs two scene switches
   (the frame -> the copy's target -> the frame) and a draw, and its pages overlap the light-mask targets (RT syncs).
   1: the copies into 1b8 only (host goldens 2-5, qc: frames and GS memory identical); 2: both; 3: 1e0 only - the 1e0
   copy is read after all (its pages 1e0..1fb hold the 128 / 64 masks: golden 4's Estersand cliffs and save crystal
   differ without it), so 2 and 3 are not exact. */
int ff12_e3skip = -1;
static uint64_t cnt_e3skip;
static int e3_skip(const Key *k, uint32_t fbp, uint32_t fbw, int fpsm, int n)
{
    if (ff12_e3skip < 0) { const char *e = getenv("FF12_E3SKIP"); ff12_e3skip = e ? atoi(e) : FF12_DEF_E3SKIP; }
    if (ff12_e3skip <= 0 || (k->prim_bits & (16 | 64 | 256)) != (16 | 256) || (fbp != 0x1e0 && fbp != 0x1b8) || fbw != 4 ||
        (ff12_e3skip == 1 && fbp != 0x1b8) || (ff12_e3skip == 3 && fbp != 0x1e0) ||
        fpsm != CT32 || (uint32_t)(k->frame >> 32) || n != 6)
        return 0;
    uint32_t tbp = (uint32_t)(k->tex0 & 0x3FFF);
    if ((tbp != 0 && tbp != 0xe00) || ((k->tex0 >> 14) & 63) != 8 || ((k->tex0 >> 20) & 63) != CT24) return 0;
    if (bb_x0 > 0.5f || bb_y0 > 0.5f || bb_x1 < 255.5f || bb_y1 < 223.5f || bb_x1 > 256.5f || bb_y1 > 224.5f) return 0;
    cnt_e3skip++;
    return 1;
}
/* ---- --fmv: the game's movie picture from its decoded source, in the game's own draw (fmvui, 2026-11-03).
   The movie code (003b3598) uploads each picture sceMpegGetPicture made as 16 x 16 CT32 macroblocks (PATH3 IMAGE; golden
   5's title movie: base 0, width 512, rows 1378..1729) and draws it with a sprite sampling a CT32 texture over that area
   (TEX0 2a00, its rows 34..385), before the frame's other draws (the title menu, fades). So: the GS side collects each
   frame's macroblock uploads into one rectangle (ff12_gpu_mov_upload, from trx_start; published at the display), and a
   draw whose CT32 texture holds that rectangle samples the decoded picture instead (BeDraw.toff: the rectangle's place
   in the texture; alpha fixed at 0x80, as uploaded). Layering, position, scaling and filtering stay the game's.
   The source: vita/ff12_fmv.c (sceAvPlayer's newest frame, a YUV texture); host debug FF12_FMVTEST=1: a test pattern.
   ff12_mov_live: a source is up (uploads are collected only then). Display only: nothing of the guest changes. */
int ff12_mov_live;
uint64_t ff12_mov_draws;                           /* draws given the decoded picture */
BeTex *(*ff12_mov_src)(int *w, int *h);            /* the source's newest picture (NULL: none yet) */
static struct { uint32_t dbp, dbw; int x0, y0, x1, y1, n; } mvu;   /* this frame's macroblock uploads */
static struct { int ok; uint32_t dbp, dbw; int x, y, w, h; } mvr; /* the last whole picture's rectangle */
static uint64_t cnt_mov_pub, cnt_mov_nomatch;
int ff12_fmv_skipup = 1;                           /* --fmvskipup N: 1 the movie's macroblock uploads are not written to GS
                                                      memory while a decoded picture stands in for them (ff12_gs.c) */
uint64_t ff12_mov_skipped;                         /* (macroblock uploads not written) */
/* returns 1: a macroblock of the last whole picture's rectangle, and a decoded picture is there to stand in for it: the
   upload need not reach GS memory (--fmvskipup; the draws sample the decoded picture) */
int ff12_gpu_mov_upload(uint64_t bb, int x, int y, uint64_t rg)
{
    int w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
    uint32_t dbp = (uint32_t)((bb >> 32) & 0x3FFF), dbw = (uint32_t)((bb >> 48) & 63);
    if (((bb >> 56) & 63) != 0 || w != 16 || h != 16 || (x & 15)) return 0;   /* (CT32 macroblocks only) */
    if (mvu.n && (mvu.dbp != dbp || mvu.dbw != dbw)) mvu.n = 0;
    if (!mvu.n) { mvu.dbp = dbp; mvu.dbw = dbw; mvu.x0 = x; mvu.y0 = y; mvu.x1 = x + 16; mvu.y1 = y + 16; }
    if (x < mvu.x0) mvu.x0 = x;
    if (y < mvu.y0) mvu.y0 = y;
    if (x + 16 > mvu.x1) mvu.x1 = x + 16;
    if (y + 16 > mvu.y1) mvu.y1 = y + 16;
    mvu.n++;
    int sw, sh;
    if (ff12_fmv_skipup > 0 && mvr.ok && dbp == mvr.dbp && dbw == mvr.dbw && x >= mvr.x && y >= mvr.y &&
        x + 16 <= mvr.x + mvr.w && y + 16 <= mvr.y + mvr.h && ff12_mov_src && ff12_mov_src(&sw, &sh) &&
        sw == mvr.w && sh == mvr.h) {
        ff12_mov_skipped++;
        return 1;
    }
    return 0;
}
static void mov_promote(void)                      /* this frame's uploads, if a whole picture's: its rectangle */
{
    if (mvu.n >= 64 && mvu.n * 256 == (mvu.x1 - mvu.x0) * (mvu.y1 - mvu.y0)) {   /* (a full grid of macroblocks) */
        if (!mvr.ok || mvr.dbp != mvu.dbp || mvr.x != mvu.x0 || mvr.y != mvu.y0 || mvr.w != mvu.x1 - mvu.x0 ||
            mvr.h != mvu.y1 - mvu.y0)
            LOG("FMV: picture uploads at base %04x width %u: %dx%d at (%d,%d), %d macroblocks (f%llu)\n",
                (unsigned)mvu.dbp, (unsigned)mvu.dbw * 64, mvu.x1 - mvu.x0, mvu.y1 - mvu.y0, mvu.x0, mvu.y0, mvu.n,
                (unsigned long long)hle_frame);
        mvr.ok = 1; mvr.dbp = mvu.dbp; mvr.dbw = mvu.dbw;
        mvr.x = mvu.x0; mvr.y = mvu.y0; mvr.w = mvu.x1 - mvu.x0; mvr.h = mvu.y1 - mvu.y0;
        cnt_mov_pub++;
    }
}
void ff12_gpu_mov_vblank(void)                     /* (each vblank, GS side: ff12_frame_block) */
{
    if (!ff12_mov_live) { mvr.ok = 0; mvu.n = 0; return; }
    mov_promote();
    mvu.n = 0;
}
/* the decoded picture for a draw sampling tex0, if that CT32 texture holds the picture's rectangle: *x *y its place in
   the texture, *w *h the picture's size */
static BeTex *mov_tex_for(uint64_t tex0, int *x, int *y, int *w, int *h)
{
    if (mvu.n >= 64) mov_promote();                /* (the picture uploaded in this vblank, before its draw) */
    if (!mvr.ok || !ff12_mov_src || ((tex0 >> 20) & 63) != 0) return NULL;
    uint32_t tbp = (uint32_t)(tex0 & 0x3FFF), tbw = (uint32_t)((tex0 >> 14) & 63);
    if (tbw != mvr.dbw || tbw == 0 || tbp < mvr.dbp || ((tbp - mvr.dbp) & 31)) return NULL;
    uint32_t pages = (tbp - mvr.dbp) >> 5;         /* (CT32: a page is 64 x 32 pixels, 32 blocks) */
    int tx = (int)(pages % tbw) * 64, ty = (int)(pages / tbw) * 32;
    int mx = mvr.x - tx, my = mvr.y - ty, tw = 1 << ((tex0 >> 26) & 15), th = 1 << ((tex0 >> 30) & 15);
    if (mx < 0 || my < 0 || mx + mvr.w > tw || my + mvr.h > th) return NULL;
    int sw = 0, sh = 0;
    BeTex *t = ff12_mov_src(&sw, &sh);
    if (!t) return NULL;
    if (sw != mvr.w || sh != mvr.h) {              /* (a conversion of another size: not placed - loud in ff12_fmv.c) */
        if (cnt_mov_nomatch++ < 4)
            LOG("FMV: decoded picture %dx%d is not the uploaded %dx%d: the game's picture stays\n", sw, sh, mvr.w, mvr.h);
        return NULL;
    }
    *x = mx; *y = my; *w = sw; *h = sh;
    return t;
}
#ifndef HLE_VITA
/* host debug FF12_FMVTEST=1: a test pattern (gradient, a 32-pixel grid, a white border) as the decoded picture, to check
   the place, scaling and layering on the host's frames */
static BeTex *mov_test_src(int *w, int *h)
{
    static BeTex *t;
    static int tw_, th_;
    if (!mvr.ok) return NULL;
    if (!t || tw_ != mvr.w || th_ != mvr.h) {
        uint32_t *px = malloc((size_t)mvr.w * mvr.h * 4);
        if (!px) return NULL;
        for (int yy = 0; yy < mvr.h; yy++)
            for (int xx = 0; xx < mvr.w; xx++) {
                int edge = xx < 2 || yy < 2 || xx >= mvr.w - 2 || yy >= mvr.h - 2, grid = !(xx & 31) || !(yy & 31);
                uint32_t r = (uint32_t)(xx * 255 / mvr.w), g = (uint32_t)(yy * 255 / mvr.h), b = 160;
                px[(size_t)yy * mvr.w + xx] = edge ? 0xFFFFFFFFu : grid ? 0xFF000000u : (0xFFu << 24 | b << 16 | g << 8 | r);
            }
        if (t) be_tex_free(t);
        t = be_tex_new(mvr.w, mvr.h, BE_RGBA8, px);
        free(px);
        tw_ = mvr.w; th_ = mvr.h;
    }
    *w = tw_; *h = th_;
    return t;
}
static void __attribute__((constructor)) mov_test_init(void)
{
    if (getenv("FF12_FMVTEST")) { ff12_mov_live = 1; ff12_mov_src = mov_test_src; }
}
#endif
void ff12_gpu_mov_report(void)
{
    LOG("FMV GPU: pictures placed %llu, draws given the decoded picture %llu, size mismatches %llu; --fmvskipup %d: "
        "macroblock uploads not written %llu\n", (unsigned long long)cnt_mov_pub, (unsigned long long)ff12_mov_draws,
        (unsigned long long)cnt_mov_nomatch, ff12_fmv_skipup, (unsigned long long)ff12_mov_skipped);
}
typedef struct { int prev, on; } Fz;
enum { bt_prev_fl_head = BT_F_HEAD, bt_prev_fl_rt = BT_F_HEAD, bt_prev_fl_zb = BT_F_RT, bt_prev_fl_tex = BT_F_ZB,
       bt_prev_fl_state = BT_F_TEX, bt_prev_fl_be = BT_F_STATE, bt_prev_fl_mark = BT_F_BE };   /* (--bt) */
static inline void fz_done(Fz *z) { if (z->on) { ff12_gz_end(&z->prev); z->on = 0; } }
#define FZ_NEXT(z, id)                                                                                               \
    do {                                                                                                             \
        ff12_bt_mark(bt_prev_##id);                /* (--bt: the part before this one) */                           \
        fz_done(&(z));                                                                                               \
        static int fz_s_##id = -1;                                                                                   \
        (z).prev = ff12_gz_enter(&fz_s_##id, #id);                                                                   \
        (z).on = (z).prev >= 0;                                                                                      \
    } while (0)
/* --fog: an FGE batch's fogging (BeDraw.fog). Render mode 1's batches (native kinds 1 and 3) take F per vertex from
   their uniforms (BeNative.fog, when known), render mode 2's (kinds 2 and 4: XYZ2 vertices) the FOG register's F for
   the whole batch, the GS path's (gpu_draw_ / gpu_tris_: the translated VU1 programs' XYZF2, e.g. the waterway's
   point-lit env items) F per vertex in Vtx.w (gf_cur; fog 3); anything else with FGE is drawn without (counted) */
static uint64_t cnt_fog[4], cnt_fog_h;             /* batches: per vertex (native), constant, left without, per vertex (GS) */
FF12_FB(fog, "fog: FGE batch drawn without fog", cnt_fog[2])
FF12_FB(fogh, "fog: FGE clip-space strips drawn without fog", cnt_fog_h)
static void fog_setup(BeDraw *d, const Key *k, int native)
{
    d->fogc[0] = (float)(k->fogc & 0xFF);
    d->fogc[1] = (float)((k->fogc >> 8) & 0xFF);
    d->fogc[2] = (float)((k->fogc >> 16) & 0xFF);
    d->fogc[3] = (float)(k->fogf & 0xFF);
    if (native && (nkind == 1 || nkind == 3 || nkind == 5) && nun.fog[1] > 0.5f) { d->fog = 1; cnt_fog[0]++; }
    else if (native && (nkind == 2 || nkind == 4)) { d->fog = 2; cnt_fog[1]++; }
    else if (!native && !(k->clamp & CLAMP_RV) && k->clut_ver != CA_MARK && gf_ok()) { d->fog = 3; cnt_fog[3]++; }   /* (gf_cur's) */
    else cnt_fog[2]++;
}

/* --uinat2 bit 6 (uinat3 S3, the composite batch): where a GS-model batch would be flushed only because the next run's
   key differs in TEX0 / CLAMP / SCISSOR / TEST / CLUT version / filter class (the rest of the key - target, depth,
   ALPHA, PRIM bits ... - equal), the batch is cut instead: the run so far is kept (its key, vertex and index range,
   box, extents, rectangle union, atlas rows) with the state reset as a flush leaves it, and the batch goes on with the
   new key. The flush then draws the runs in order, each as the flush of its own batch would (flush_body on the run's
   state; the room is handed back after the last). Not cut (a plain flush): two-pass keys, soft boundaries, a CLUT
   palette made at the flush (only atlas or no-CLUT keys), a key sampling its own target, --dstencil runs, E4 capture,
   light masks (--c3), --gpureint entries, B2, native batches, more than CRUN_MAX runs. Events that a queued batch must
   be drawn before see every run: the CLUT-overlap test takes the runs' boxes (ff12_gpu_pending_overlaps_box), a GS
   memory write flushes them all (lzu_keep), the rest flush as before. */
#define CRUN_MAX 32
typedef struct { Key k; float bb[4], ex[4]; int rvb[4]; uint64_t rvb_pm[8]; int rvb_pm_ok, cab0, cab1, trn, trr[4], hud, v1, i0, i1; } CRun;
static CRun crun[96];                              /* (CRUN_MAX for composite runs; --puff runs up to PF_RUNS) */
static int crun_i0, crun_on = -1, crun_mid, crun_room, crun_rt_ok;
static Rt *crun_rt;                                /* (the composite batch's target, found by its first run's flush) */
#ifndef HLE_VITA
static int crun_cen_on = -1, crun_cen_ok;           /* (host census FF12_CRUNCEN=1: which consecutive runs' draws differ only in the texture) */
static BeDraw crun_cen_d;
#endif   /* (crun_n above) runs kept, the current run's first index, the switch, inside a run's flush */
static uint64_t crun_st[4];                        /* cuts, batches drawn as runs, their runs, flushes refused a cut (census) */
uint64_t *ff12_gpu_crun_st(void) { return crun_st; }
static int crun_key_ok(const Key *k)               /* a run's key: no CLUT palette made at its flush, not sampling its target */
{
    if (two_pass(k)) return 0;
    if (!(k->prim_bits & 16)) return 1;
    if (k->clut_ver != 0 && k->clut_ver != CA_MARK) return 0;
    uint32_t fbp = (uint32_t)(k->frame & 511), fbw = (uint32_t)((k->frame >> 16) & 63), span = (fbw ? fbw : 1) * (RT_H / 32);
    return !(((((uint32_t)(k->tex0 & 0x3FFF) >> 5) - fbp) & 511) < span);
}
static int crun_mergeable(const Key *a, const Key *b)
{
    Key x = *a, y = *b;
    x.tex0 = y.tex0 = 0; x.clamp = y.clamp = 0; x.scissor = y.scissor = 0; x.test = y.test = 0; x.clut_ver = y.clut_ver = 0; x.kpad = y.kpad = 0;
    return !memcmp(&x, &y, sizeof x);
}
static void flush_body(void);
static void ch0_report(void);
static int ch2_key_ok(const Key *k)                /* (a key a run may have: untextured or a named texture) */
{
    return !(k->prim_bits & 16) || (k->ntex && !(k->ntex & CENV_NTEX_CHECK) && !(k->clamp & CLAMP_RV));
}
static int ch2_joinable(const Key *a, const Key *b)   /* (a and b differ only in the texture part) */
{
    if (!ch2_key_ok(a) || !ch2_key_ok(b)) return 0;
    Key x = *a, y = *b;
    x.tex0 = y.tex0 = 0; x.clamp = y.clamp = 0; x.texa = y.texa = 0; x.ntex = y.ntex = 0; x.clut_ver = y.clut_ver = 0; x.kpad = y.kpad = 0;
    return !memcmp(&x, &y, sizeof x);
}
/* the texture part of a native kind-4 batch's BeDraw as the full flush makes it (fl_tex, a named texture or none);
   0: it cannot (the full flush would take another branch) */
static int ch2_tex(BeDraw *d, const Key *k)
{
    if (!(k->prim_bits & 16)) return d->tex == NULL && !d->tex_rt;
    if (ff12_envdiag == 5 || c3_ov || ff12_mov_live) return 0;
    CsTex *nt = ct_use(k->ntex - 1, k->texa);
    if (!nt || !nt->tex) return 0;
    int tw = nt->tw, th = nt->th, wms = (int)(k->clamp & 3), wmt = (int)((k->clamp >> 2) & 3);
    d->tex = nt->tex;
    d->tsize[0] = (float)tw; d->tsize[1] = (float)th; d->tsize[2] = (float)tw; d->tsize[3] = (float)th;
    d->toff[0] = 0.0f; d->toff[1] = 0.0f; d->toff[2] = 255.0f; d->toff[3] = 1.0f;
    d->mode[0] = (float)((k->tex0 >> 35) & 3); d->mode[1] = (float)((k->tex0 >> 34) & 1);
    d->mode[2] = (k->prim_bits & 256) ? 1.0f : 0.0f; d->mode[3] = (float)(wms + 4 * wmt);
    d->mip = ff12_envmip > 0 && wms != 3 && wmt != 3;
    d->clampr[0] = (float)((k->clamp >> 4) & 1023); d->clampr[1] = (float)((k->clamp >> 14) & 1023);
    d->clampr[2] = (float)((k->clamp >> 24) & 1023); d->clampr[3] = (float)((k->clamp >> 34) & 1023);
    d->filt = k->kpad ? (k->kpad & TF_LIN) != 0 : 0;
    d->pal = nt->pal ? nt->pal : NULL;
    d->palon = nt->pal ? 1.0f : 0.0f;
    return 1;
}
#ifndef HLE_VITA
static int ch2_chk = -1;                           /* host FF12_CH2A_CHECK=1: no runs; each char flush's BeDraw compared with
                                                      the one ch2_tex makes from the previous record's, where it would join */
static struct { int ok; Key key; BeDraw d; uint32_t ev; } ch2_prev;
static uint64_t ch2_cc[8];                         /* compared, equal, differing; fields: tex, tsize/toff, mode/clampr, filt/mip, pal */
static void ch2_check(const BeDraw *d)
{
    if (ch2_chk < 0) { const char *e = getenv("FF12_CH2A_CHECK"); ch2_chk = e && atoi(e) > 0; }
    if (!ch2_chk) return;
    if (ch2_prev.ok && ch2_prev.ev == ff12_gs_ev && ch2_joinable(&ch2_prev.key, &bkey)) {
        BeDraw x = ch2_prev.d;
        if (ch2_tex(&x, &bkey)) {
            ch2_cc[0]++;
            BeDraw a = x, b = *d;
            a.nrun = b.nrun = 0; a.run = b.run = NULL; a.runu = b.runu = NULL; a.runl = b.runl = NULL;
            if (!memcmp(&a, &b, sizeof a)) ch2_cc[1]++;
            else {
                ch2_cc[2]++;
                if (a.tex != b.tex) ch2_cc[3]++;
                if (memcmp(a.tsize, b.tsize, sizeof a.tsize) || memcmp(a.toff, b.toff, sizeof a.toff)) ch2_cc[4]++;
                if (memcmp(a.mode, b.mode, sizeof a.mode) || memcmp(a.clampr, b.clampr, sizeof a.clampr)) ch2_cc[5]++;
                if (a.filt != b.filt || a.mip != b.mip) ch2_cc[6]++;
                if (a.pal != b.pal || a.palon != b.palon) ch2_cc[7]++;
                static int nl;
                if (nl++ < 10) {
                    const uint8_t *pa = (const uint8_t *)&a, *pb = (const uint8_t *)&b;
                    size_t o = 0; while (o < sizeof a && pa[o] == pb[o]) o++;
                    LOG("CH2A check f%llu: derived state differs (first byte %zu of %zu)\n", (unsigned long long)hle_frame, o, sizeof a);
                }
            }
        }
    }
    ch2_prev.ok = 1; ch2_prev.key = bkey; ch2_prev.d = *d; ch2_prev.ev = ff12_gs_ev;
    static uint64_t said;
    if (hle_frame / 600 != said) {
        said = hle_frame / 600;
        LOG("CH2A check f%llu: joinable records compared %llu, equal %llu, differing %llu (tex %llu, size/offset %llu, mode/clamp %llu, "
            "filter/mip %llu, palette %llu)\n", (unsigned long long)hle_frame, (unsigned long long)ch2_cc[0], (unsigned long long)ch2_cc[1],
            (unsigned long long)ch2_cc[2], (unsigned long long)ch2_cc[3], (unsigned long long)ch2_cc[4], (unsigned long long)ch2_cc[5],
            (unsigned long long)ch2_cc[6], (unsigned long long)ch2_cc[7]);
    }
}
#else
static inline void ch2_check(const BeDraw *d) { (void)d; }
#endif
static uint64_t cnt_chr[4];                        /* batches with runs, runs drawn after the first, runs refused (no state) */
/* a kind-4 batch's back-end draw: as one (be_draw_char), or run by run (CH2a) */
static void ch2_draw(BeDraw *d, const BeNative2 *u, int nn_c, int n_ccs)
{
    if (chr_n <= 1) {
        ch2_check(d);
        be_draw_char(d, u, (const VtxC *)cc_base, nib32, nn_c, ccs, n_ccs);
        chr_n = 0;
        return;
    }
    cnt_chr[0]++;
    for (int i = 0; i < chr_n; i++) {
        int s0 = chr[i].sub0, s1 = i + 1 < chr_n ? chr[i + 1].sub0 : n_ccs;
        if (s1 <= s0) continue;
        if (!i) { be_draw_char(d, u, (const VtxC *)cc_base, nib32, nn_c, ccs, s1); continue; }
        BeDraw x = *d;
        if (!ch2_tex(&x, &chr[i].key)) { cnt_chr[2]++; continue; }   /* (never: the join tested the key) */
        lz_pre(&x);
        be_draw_char(&x, &chr[i].u, (const VtxC *)cc_base, nib32, nn_c, ccs + s0, s1 - s0);
        cnt_chr[1]++;
    }
    chr_n = 0;
}
static uint64_t cht_t[5], cht_tn;                  /* (CH1: ch_hit's --bt timers, below) */
static uint64_t cnt_ch2[8];                        /* (CH2: [0] char full flushes marked as the fast flush does) */
static uint64_t ch0_ip[4], ch0_isp[4], ch0_imax;   /* (CH0: intake parts - before gpu_b2_char, its compares + key set-up
                                                      (the flush excluded), the sub-draw loop, after; records > 1 ms by part) */
static uint64_t ch0_ie;                            /* (the record's entry time) */
static uint64_t ch0_t_rec, ch0_t_fl, ch0_n_rec, ch0_n_fl, ch0_n_sub, ch0_n_skip, ch0_t_c3, ch0_n_c3, ch0_t_sub;   /* (CH0) */
static int chdirect(void);                         /* (CH1, below) */
static int pf_cut(const Key *kp);
static int crun_puff;                              /* (--puff, below: the kept runs are a puff run) */
#ifdef HLE_VITA
int ff12_puff = 1;   /* Vita default (lane PUFF 2026-12-01: g16 intro +4.3 pt 3/3; effects rule, user OK on the ice-pillar tint) */
#else
int ff12_puff;
#endif
static int crun_cut(const Key *kp)                 /* 1: the batch cut for kp's run (the caller goes on as after a flush) */
{
    if (ff12_puff) { if (pf_cut(kp)) return 1; if (crun_puff) return 0; }   /* (--puff: a puff run's cut) */
    if (crun_on < 0) { extern int ff12_uinat2(void); crun_on = (ff12_uinat2() & 64) != 0; }
    if (!crun_on) return 0;
    /* (the flushes happen in the order and with the state they had: only front-end work between the runs that reads what
       a flush changes is refused here - light-mask chains (--c3 2's atlas state), --gpureint entries, --dstencil runs,
       E4 capture) */
    if (!bkey_ok || nnv || !nbv || sb_on || sg_n || crun_n >= CRUN_MAX - 1 || dst_run || e4_cap || c3x_rt || c3_ov || c3_in ||
        (ff12_c3 == 2 && c3b_kind(bkey.frame)) || gcl_n || b2_q || nbi == crun_i0) { crun_st[3]++; return 0; }
    if (!crun_mergeable(&bkey, kp) || !crun_key_ok(&bkey) || !crun_key_ok(kp)) { crun_st[3]++; return 0; }
    CRun *c = &crun[crun_n++];
    c->k = bkey; c->hud = bk_hud;
    c->bb[0] = bb_x0; c->bb[1] = bb_y0; c->bb[2] = bb_x1; c->bb[3] = bb_y1;
    c->ex[0] = ex_s0; c->ex[1] = ex_s1; c->ex[2] = ex_t0; c->ex[3] = ex_t1;
    memcpy(c->rvb, rvb, sizeof c->rvb); memcpy(c->rvb_pm, rvb_pm, sizeof c->rvb_pm); c->rvb_pm_ok = rvb_pm_ok;
    c->cab0 = ca_brow0; c->cab1 = ca_brow1; c->trn = tr_n; memcpy(c->trr, tr_rows, sizeof c->trr);
    c->v1 = nbv; c->i0 = crun_i0; c->i1 = nbi;
    crun_i0 = nbi;
    bb_x0 = bb_y0 = 1e9f; bb_x1 = bb_y1 = -1e9f;   /* (the state as a flush leaves it) */
    ex_s0 = ex_t0 = INFINITY; ex_s1 = ex_t1 = -INFINITY;
    rvb_reset();
    ca_brow0 = CA_ROWS; ca_brow1 = -1;
    tr_n = 0;
    bk_hud = 0;
    crun_st[0]++;
    return 1;
}
/* --puff N (lane PUFF 2026-12-01, default 0; NOT exact where puffs overlap: effects rule). Golden 16's boss-intro smoke
   draws ~300 puffs a present as a cycle of 2-3 small GS draws each (T8 cloud pass, ALPHA 0x44, and its additive twin
   0x48 on the same texture through the CLUT atlas; a pass sampling the frame target in texture space, 0x44, the
   --tsself class), every draw its own batch: ~130 us of GS work apiece on the device. bit 1: such a cycle is kept as
   runs (the --uinat2 bit 6 machinery: crun) and the flush draws the runs grouped by pass key - all the runs of the first
   key, then of the second, ... - one back-end draw a key instead of one a puff. Grouping changes the blend order where
   puffs of a run overlap (the additive pass commutes, the 0x44 passes do not); the frame-sampling pass samples the
   display epoch's copy under --tsself 1 anyway, so the group takes that class as its runs would have one by one
   (ff12_puff_grp: tss_src skips its union-box tests). The run's keys: GS-model, textured, ABE with ALPHA 0x44 / 0x48,
   no depth write (ZMSK), not two-pass; a CLUT-atlas or no-CLUT texture, or the target itself (then each run must be in
   the --tsself class by its own box: drawn box <= 1/4 of the target, sampled box not around it); FRAME / ZBUF / TEST /
   SCISSOR / FBA / PABE / COLCLAMP / PRIM bits / fog equal; at most PF_G distinct keys (the atlas-row tag of --tfrows
   left out). While the batch is cut into such runs it is built in cached memory (bv_own; the room copy of the first run
   is read back once); each group's vertices are gathered contiguous at the flush (the back-end's boxes and copies see
   only the group's own) and drawn by copy; a run starts only where the cycle reaches its frame-sampling key (so the
   class stays this one: --tsself's draws are 0 in goldens 13 / 9 and the calm shots); an atlas group of more rows than 4 is drawn in parts of <= 4 rows (P8 views).
   Events a queued batch must be drawn before see every run (as crun's); a CLUT load does not draw a frame-sampling run
   first only because it samples its target (the CLUT pages under any run's box still do). "PUFF" line every 600 frames.
   bit 2 (debug): runs kept and drawn in order (no grouping) - the cost of the machinery alone. bit 4 (exact): a run
   joins only if no kept run it would be moved past overlaps its box (additive pairs commute) - golden 16: 27,754 groups
   of 27,770 runs, i.e. the puffs overlap their predecessors and nothing groups. bit 8: the frame-sampling group(s) drawn
   first (their pieces of the frame under the clouds, not over the later puffs' clouds as with bit 1 alone) */
#define PF_G 6
#define PF_RUNS 96                                 /* (<= crun[]'s size) */
static Key pf_k[PF_G];                             /* its distinct pass keys (tag left out), first appearance order */
static int pf_ng;
static int8_t pf_rg[PF_RUNS + 1];                  /* each run's group */
static uint8_t pf_ss[PF_RUNS + 1];                 /* each run's key samples its target */
static Vtx *pf_v;                                  /* (heap, when on: a group's gathered vertices) */
static uint16_t *pf_bi;                            /* (heap: the batch's indices while the groups are gathered) */
static int16_t *pf_map;                            /* (heap: old vertex -> the group's) */
int ff12_puff_grp;                                 /* (vita/ff12_gpu_gxm.c tss_src: a group of --tsself-class runs) */
static uint64_t pf_st[16];                         /* 0 cuts, 1 puff flushes, 2 groups drawn, 3 runs, 4 refused: key, 5 refused: no
                                                      tss class, 6 refused: too many keys / runs, 7 refused: state, 8 room
                                                      read back, 9 parts (rows), 10 vertices gathered, 11 rows > 4 groups */
static uint64_t pf_why[FR_N];                      /* (puff flushes by reason) */
static inline Key pf_norm(const Key *k)
{
    Key x = *k;
    if (x.clut_ver == CA_MARK) x.kpad &= 0xFFu;    /* (the atlas row tag / row: the group's rows are its runs') */
    return x;
}
static int pf_samples_rt(const Key *k)
{
    uint32_t fbp = (uint32_t)(k->frame & 511), fbw = (uint32_t)((k->frame >> 16) & 63), span = (fbw ? fbw : 1) * (RT_H / 32);
    return (k->prim_bits & 16) && ((((uint32_t)(k->tex0 & 0x3FFF) >> 5) - fbp) & 511) < span;
}
static int pf_key_ok(const Key *k)
{
    if ((k->prim_bits & (16 | 64)) != (16 | 64)) return 0;
    uint32_t a = (uint32_t)k->alpha & 0xFFu;
    if (a != 0x44 && a != 0x48) return 0;
    {   /* no depth write (the order between passes keeps the depth): ZMSK, or the alpha test NEVER with FB_ONLY / RGB_ONLY */
        uint32_t t = (uint32_t)k->test, af = (t >> 12) & 3;
        if (!((k->zbuf >> 32) & 1) && !((t & 1) && ((t >> 1) & 7) == 0 && (af == 1 || af == 3))) return 0;
    }
    if (two_pass(k)) return 0;
    if (pf_samples_rt(k)) {
        int psm = (int)((k->tex0 >> 20) & 63);
        return k->clut_ver == 0 && (psm == CT32 || psm == CT24);
    }
    return k->clut_ver == 0 || k->clut_ver == CA_MARK;
}
static int pf_same_state(const Key *a, const Key *b)
{
    return a->frame == b->frame && a->zbuf == b->zbuf && a->test == b->test && a->scissor == b->scissor && a->fba == b->fba &&
           a->pabe == b->pabe && a->colclamp == b->colclamp && a->prim_bits == b->prim_bits && a->fogc == b->fogc &&
           a->fogf == b->fogf;
}
static int pf_group(const Key *k)                  /* its group (a new one when room), -1: none */
{
    Key x = pf_norm(k);
    for (int g = 0; g < pf_ng; g++) if (!memcmp(&x, &pf_k[g], sizeof x)) return g;
    if (pf_ng >= PF_G) return -1;
    pf_k[pf_ng] = x;
    return pf_ng++;
}
/* the queued run (bkey's, bb / ex now) in --tsself 1's class by its own boxes (as tss_src: target W x RT_H) */
static int pf_tss_ok(void)
{
    if (!(bb_x0 < bb_x1) || !(ex_s0 <= ex_s1) || !(ex_t0 <= ex_t1) || (bkey.prim_bits & 256)) return 0;
    float W = (float)((((bkey.frame >> 16) & 63) ? ((bkey.frame >> 16) & 63) : 1) * 64), H = (float)RT_H;
    float x0 = bb_x0 < 0.0f ? 0.0f : bb_x0, y0 = bb_y0 < 0.0f ? 0.0f : bb_y0;
    float x1 = bb_x1 > W ? W : bb_x1, y1 = bb_y1 > H ? H : bb_y1;
    if (x1 > x0 && y1 > y0 && (x1 - x0) * (y1 - y0) > 0.25f * W * H) return 0;
    float tw = (float)(1 << ((bkey.tex0 >> 26) & 15)), th = (float)(1 << ((bkey.tex0 >> 30) & 15));
    float s0 = ex_s0 * tw, s1 = ex_s1 * tw, t0 = ex_t0 * th, t1 = ex_t1 * th;
    return s0 < bb_x0 - 48.0f || t0 < bb_y0 - 48.0f || s1 > bb_x1 + 48.0f || t1 > bb_y1 + 48.0f;
}
static void puff_report(void);
/* --puff bit 4 (exact): run s (group gs, box b, additive add) may be drawn at its group's place only if no kept run of a
   later group (drawn after it now, before it then) overlaps its box - pairs of additive (0x48) runs commute */
static int pf_conflict(int gs, const float *b, int add, int nr)
{
    for (int r = 0; r < nr; r++) {
        if (pf_rg[r] <= gs) continue;
        const CRun *c = &crun[r];
        if (add && ((uint32_t)c->k.alpha & 0xFFu) == 0x48) continue;
        if (c->bb[0] < b[2] && b[0] < c->bb[2] && c->bb[1] < b[3] && b[1] < c->bb[3]) return 1;
    }
    return 0;
}
static int pf_cut(const Key *kp)                   /* 1: the batch cut for kp's run (a puff run) */
{
    if (!ff12_puff || (crun_n && !crun_puff)) return 0;
    pf_st[13]++;
    puff_report();
    if (!bkey_ok || nnv || !nbv || sb_on || sg_n || dst_run || e4_cap || c3x_rt || c3_ov || c3_in || gcl_n || b2_q ||
        nbi == crun_i0 || (ff12_c3 == 2 && c3b_kind(bkey.frame))) { pf_st[7]++; return 0; }
    if (!pf_key_ok(&bkey) || !pf_key_ok(kp) || !pf_same_state(&bkey, kp)) {
        pf_st[4]++;
#ifndef HLE_VITA
        static int lg = -1; if (lg < 0) { const char *e = getenv("FF12_PUFFLOG"); lg = e ? atoi(e) : 0; }
        if (lg > 0 && crun_puff && hle_frame >= 30200) { lg--;
            LOG("PUFFLOG f%llu: run of %d ends: ok %d/%d same %d; new FRAME %llx ZBUF %llx TEST %llx ALPHA %llx TEX0 %llx CLAMP %llx SCISSOR %llx prim %x cv %x fba %llx pabe %llx; old TEST %llx ALPHA %llx ZBUF %llx SCISSOR %llx prim %x\n",
                (unsigned long long)hle_frame, crun_n, pf_key_ok(&bkey), pf_key_ok(kp), pf_same_state(&bkey, kp), (unsigned long long)kp->frame,
                (unsigned long long)kp->zbuf, (unsigned long long)kp->test, (unsigned long long)kp->alpha, (unsigned long long)kp->tex0,
                (unsigned long long)kp->clamp, (unsigned long long)kp->scissor, kp->prim_bits, kp->clut_ver, (unsigned long long)kp->fba,
                (unsigned long long)kp->pabe, (unsigned long long)bkey.test, (unsigned long long)bkey.alpha, (unsigned long long)bkey.zbuf,
                (unsigned long long)bkey.scissor, bkey.prim_bits); }
#endif
        return 0;
    }
    if (!crun_n && !pf_samples_rt(&bkey) && !pf_samples_rt(kp)) { pf_st[14]++; return 0; }   /* (a run starts at a frame-sampling key) */
    if (crun_n >= PF_RUNS - 1) { pf_st[6]++; return 0; }
    const int ss = pf_samples_rt(&bkey);
    if (ss && !pf_tss_ok()) { pf_st[5]++; return 0; }
    if (!crun_n) pf_ng = 0;
    const int ng0 = pf_ng;
    int g = pf_group(&bkey), g2 = g >= 0 ? pf_group(kp) : -1;
    if (g < 0 || g2 < 0) { pf_ng = ng0; pf_st[6]++; return 0; }
    if (ff12_puff & 4) {                           /* (exact: the closing run moved past nothing it overlaps) */
        const float b[4] = {bb_x0, bb_y0, bb_x1, bb_y1};
        if (pf_conflict(g, b, ((uint32_t)bkey.alpha & 0xFFu) == 0x48, crun_n)) { pf_ng = ng0; pf_st[15]++; return 0; }
    }
    if (!pf_v) {
        pf_v = malloc((size_t)BATCH_ROOM * sizeof *pf_v); pf_bi = malloc((size_t)BATCH_ROOM * sizeof *pf_bi);
        pf_map = malloc((size_t)BATCH_ROOM * sizeof *pf_map);
        if (!pf_v || !pf_bi || !pf_map) { free(pf_v); free(pf_bi); free(pf_map); pf_v = NULL; pf_bi = NULL; pf_map = NULL;
                                           ff12_puff = 0; LOG("PUFF: no memory: off\n"); return 0; }
        memset(pf_map, 0xFF, (size_t)BATCH_ROOM * sizeof *pf_map);
    }
    if (!crun_n && bv != bv_own) {                 /* (the first run: out of the room into cached memory) */
        memcpy(bv_own, bv, (size_t)nbv * sizeof *bv);
        bv = bv_own;
        pf_st[8]++;
    }
    pf_rg[crun_n] = (int8_t)g; pf_ss[crun_n] = (uint8_t)ss;
    CRun *c = &crun[crun_n++];
    c->k = bkey; c->hud = bk_hud;
    c->bb[0] = bb_x0; c->bb[1] = bb_y0; c->bb[2] = bb_x1; c->bb[3] = bb_y1;
    c->ex[0] = ex_s0; c->ex[1] = ex_s1; c->ex[2] = ex_t0; c->ex[3] = ex_t1;
    memcpy(c->rvb, rvb, sizeof c->rvb); memcpy(c->rvb_pm, rvb_pm, sizeof c->rvb_pm); c->rvb_pm_ok = rvb_pm_ok;
    c->cab0 = ca_brow0; c->cab1 = ca_brow1; c->trn = tr_n; memcpy(c->trr, tr_rows, sizeof c->trr);
    c->v1 = nbv; c->i0 = crun_i0; c->i1 = nbi;
    crun_i0 = nbi;
    crun_puff = 1;
    bb_x0 = bb_y0 = 1e9f; bb_x1 = bb_y1 = -1e9f;
    ex_s0 = ex_t0 = INFINITY; ex_s1 = ex_t1 = -INFINITY;
    rvb_reset();
    ca_brow0 = CA_ROWS; ca_brow1 = -1;
    tr_n = 0;
    bk_hud = 0;
    pf_st[0]++;
    return 1;
}
static void puff_report(void)
{
    static uint64_t said;
    if (!ff12_puff || hle_frame / 600 == said) return;
    said = hle_frame / 600;
    LOG("PUFF f%llu: --puff %d: cuts %llu, flushes %llu (runs %llu), groups drawn %llu (parts by rows %llu, groups of > 4 rows %llu), "
        "vertices gathered %llu, room read back %llu; refused: key %llu, not --tsself class %llu, keys / runs %llu, state %llu; asked %llu, no frame-sampling start %llu, CLUT loads by box %llu, overlap (bit 4) %llu\n",
        (unsigned long long)hle_frame, ff12_puff, (unsigned long long)pf_st[0], (unsigned long long)pf_st[1],
        (unsigned long long)pf_st[3], (unsigned long long)pf_st[2], (unsigned long long)pf_st[9], (unsigned long long)pf_st[11],
        (unsigned long long)pf_st[10], (unsigned long long)pf_st[8], (unsigned long long)pf_st[4], (unsigned long long)pf_st[5],
        (unsigned long long)pf_st[6], (unsigned long long)pf_st[7], (unsigned long long)pf_st[13], (unsigned long long)pf_st[14], (unsigned long long)pf_st[12], (unsigned long long)pf_st[15]);
    char line[512]; int o = snprintf(line, sizeof line, "PUFF f%llu: puff flushes by reason:", (unsigned long long)hle_frame);
    for (int i = 0; i < FR_N && o < (int)sizeof line - 64; i++)
        if (pf_why[i]) o += snprintf(line + o, sizeof line - (size_t)o, " %s %llu,", fr_name[i], (unsigned long long)pf_why[i]);
    LOG("%s\n", line);
}
static int pf_rows4;                               /* (flush_body: a puff part's rows, up to 4 P8 views) */
static void pf_part(const CRun *const *rs, int nrs, int why, int ss, int last)
{
    int nv = 0, ni = 0;
    float b[4] = {1e9f, 1e9f, -1e9f, -1e9f}, e[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY};
    int rv[4] = {1 << 30, -1, 1 << 30, -1}, rvok = 1, cab0 = CA_ROWS, cab1 = -1, trn = 0, trr[4] = {0, 0, 0, 0}, hud = 0;
    uint64_t rvpm[8] = {0};
    for (int q = 0; q < nrs; q++) {
        const CRun *c = rs[q];
        for (int i = c->i0; i < c->i1; i++) {
            int ov = pf_bi[i];
            if (pf_map[ov] < 0) { pf_map[ov] = (int16_t)nv; pf_v[nv++] = bv_own[ov]; }
            bi[ni++] = (uint16_t)pf_map[ov];
        }
        if (c->bb[0] < b[0]) b[0] = c->bb[0];
        if (c->bb[1] < b[1]) b[1] = c->bb[1];
        if (c->bb[2] > b[2]) b[2] = c->bb[2];
        if (c->bb[3] > b[3]) b[3] = c->bb[3];
        if (c->ex[0] < e[0]) e[0] = c->ex[0];
        if (c->ex[1] > e[1]) e[1] = c->ex[1];
        if (c->ex[2] < e[2]) e[2] = c->ex[2];
        if (c->ex[3] > e[3]) e[3] = c->ex[3];
        if (c->rvb[0] < rv[0]) rv[0] = c->rvb[0];
        if (c->rvb[1] > rv[1]) rv[1] = c->rvb[1];
        if (c->rvb[2] < rv[2]) rv[2] = c->rvb[2];
        if (c->rvb[3] > rv[3]) rv[3] = c->rvb[3];
        for (int w = 0; w < 8; w++) rvpm[w] |= c->rvb_pm[w];
        rvok &= c->rvb_pm_ok;
        if (c->cab0 < cab0) cab0 = c->cab0;
        if (c->cab1 > cab1) cab1 = c->cab1;
        if (c->trn > 4) trn = 5;
        else for (int j = 0; j < c->trn && trn <= 4; j++) {
            int h = 0;
            for (int m = 0; m < trn && m < 4; m++) h |= trr[m] == c->trr[j];
            if (!h) { if (trn < 4) trr[trn] = c->trr[j]; trn++; }
        }
        hud |= c->hud;
    }
    for (int q = 0; q < nrs; q++)                  /* (the map back to -1 for the next part) */
        for (int i = rs[q]->i0; i < rs[q]->i1; i++) pf_map[pf_bi[i]] = -1;
    if (!ni) return;
    bv = pf_v; nbv = nv; nbi = ni; bseq = 0;
    bkey = rs[0]->k; bkey_ok = 1; bk_hud = hud;
    bb_x0 = b[0]; bb_y0 = b[1]; bb_x1 = b[2]; bb_y1 = b[3];
    ex_s0 = e[0]; ex_s1 = e[1]; ex_t0 = e[2]; ex_t1 = e[3];
    memcpy(rvb, rv, sizeof rvb); memcpy(rvb_pm, rvpm, sizeof rvb_pm); rvb_pm_ok = rvok;
    ca_brow0 = cab0; ca_brow1 = cab1;
    tr_n = trn > 5 ? 5 : trn; memcpy(tr_rows, trr, sizeof tr_rows);
    fr_cur = why;
    crun_mid = !last && !(ff12_puff & 16);         /* (bit 16, debug: each part finds its target itself) */
    ff12_puff_grp = ss && !(ff12_puff & 32);       /* (bit 32, debug: the back-end's own --tsself tests) */
    pf_rows4 = 1;
    pf_st[2]++; pf_st[10] += (uint64_t)nv;
    flush_body();
    pf_rows4 = 0;
    ff12_puff_grp = 0;
}
static void puff_flush(void)
{
    const int why = fr_cur;
    pf_why[why < FR_N ? why : 0]++;
    const int nr = crun_n;
    /* the current run as run nr */
    CRun *cur = &crun[nr];
    cur->k = bkey; cur->hud = bk_hud;
    cur->bb[0] = bb_x0; cur->bb[1] = bb_y0; cur->bb[2] = bb_x1; cur->bb[3] = bb_y1;
    cur->ex[0] = ex_s0; cur->ex[1] = ex_s1; cur->ex[2] = ex_t0; cur->ex[3] = ex_t1;
    memcpy(cur->rvb, rvb, sizeof cur->rvb); memcpy(cur->rvb_pm, rvb_pm, sizeof cur->rvb_pm); cur->rvb_pm_ok = rvb_pm_ok;
    cur->cab0 = ca_brow0; cur->cab1 = ca_brow1; cur->trn = tr_n; memcpy(cur->trr, tr_rows, sizeof cur->trr);
    cur->v1 = nbv; cur->i0 = crun_i0; cur->i1 = nbi;
    int cg = -1;                                   /* the current run's group; -1: drawn alone, last */
    if (nbi > crun_i0 && bkey_ok && pf_key_ok(&bkey) && pf_same_state(&bkey, &crun[0].k) && (!pf_samples_rt(&bkey) || pf_tss_ok()))
        cg = pf_group(&bkey);
    if (cg >= 0 && (ff12_puff & 4)) {
        const float b[4] = {bb_x0, bb_y0, bb_x1, bb_y1};
        if (pf_conflict(cg, b, ((uint32_t)bkey.alpha & 0xFFu) == 0x48, nr)) { cg = -1; pf_st[15]++; }
    }
    pf_rg[nr] = (int8_t)cg; pf_ss[nr] = (uint8_t)pf_samples_rt(&bkey);
    memcpy(pf_bi, bi, (size_t)nbi * sizeof *pf_bi);
    crun_n = 0; crun_i0 = 0; crun_puff = 0;
    pf_st[1]++; pf_st[3] += (uint64_t)nr + 1;
    const int ord = ff12_puff & 2;                 /* (debug: the runs in order, one part each) */
    const CRun *rs[PF_RUNS + 1];
    const int alone = nbi > crun[nr].i0 && cg < 0;
    if (ord) {
        for (int r = 0; r <= nr; r++) { rs[0] = &crun[r]; pf_part(rs, 1, why, pf_ss[r] && (r < nr || cg >= 0), r == nr); }
    } else {
        int gord[PF_G], no = 0;                    /* (bit 8: the frame-sampling groups first) */
        for (int pass = (ff12_puff & 8) ? 0 : 1; pass < 2; pass++)
            for (int g = 0; g < pf_ng; g++) {
                int ss = 0;
                for (int r = 0; r <= nr; r++) if (pf_rg[r] == g) { ss = pf_ss[r]; break; }
                if ((ff12_puff & 8) ? (pass == 0) == (ss != 0) : 1) gord[no++] = g;
            }
        for (int gi = 0; gi < no; gi++) {
            const int g = gord[gi];
            int n = 0, rows = 0, rw[4];
            const int lastg = gi == no - 1 && !alone;
            for (int r = 0; r <= nr; r++) {
                if (pf_rg[r] != g) continue;
                const CRun *c = &crun[r];
                if (c->k.clut_ver == CA_MARK) {    /* (parts of <= 4 rows: P8 views) */
                    int add = 0, nw[4], nn = 0;
                    if (c->trn > 4) add = 5;
                    else for (int j = 0; j < c->trn; j++) {
                        int h = 0;
                        for (int m = 0; m < rows; m++) h |= rw[m] == c->trr[j];
                        for (int m = 0; m < nn; m++) h |= nw[m] == c->trr[j];
                        if (!h) { if (nn < 4) nw[nn] = c->trr[j]; nn++; }
                    }
                    if (add || rows + nn > ((ff12_puff & 64) ? 1 : 4)) {   /* (bit 64, debug: one row a part) */
                        if (n) { pf_part(rs, n, why, pf_ss[r], 0); pf_st[9]++; n = 0; }
                        rows = 0; nn = 0;
                        if (c->trn > 4) { rs[0] = c; pf_part(rs, 1, why, 0, 0); pf_st[11]++; continue; }
                        for (int j = 0; j < c->trn && nn < 4; j++) nw[nn++] = c->trr[j];
                    }
                    for (int m = 0; m < nn && rows < 4; m++) rw[rows++] = nw[m];
                }
                rs[n++] = c;
            }
            int ss = 0;
            for (int r = 0; r <= nr; r++) if (pf_rg[r] == g) { ss = pf_ss[r]; break; }
            if (n) pf_part(rs, n, why, ss, lastg);
        }
        if (alone) { rs[0] = &crun[nr]; pf_part(rs, 1, why, 0, 1); }
    }
    crun_mid = 0; crun_room = 0; crun_rt_ok = 0;
    if (bv_placed) batch_mem();                    /* (a fresh room: the copies' ring use may have passed the old one) */
    else bv = bv_own;
    nbv = 0; nbi = 0; bseq = 1;
    puff_report();
}
/* --bbdbg N (lane BB, DEBUG bounds, default 0; the picture is wrong) from frame --bbdbgf F on: what batch breaks of the
   GS-model path cost. 1: a GS-model flush whose key equals one of the last BBC_N GS-model flushes' keys (this frame)
   takes that flush's BeDraw and target - its rt / zb / tex / state stages and their side work skipped (the back-end
   draw and the marks stay); 2: GS-model batches flushed but not drawn by the back-end; 4: a GS-model batch is not
   ended by a key change or a CLUT load (it goes on with the new key: no break at all); 8 (lane PUFF): as 4 for the CLUT
   breaks only (FR_CLUT_PRE / FR_CLUT_CHG; key breaks stay). BBDBG line every 600 frames */
int ff12_bbdbg, ff12_bbdbgf;
#define BBC_N 8
static struct { Key k; BeDraw d; Rt *r; } bbc[BBC_N];
static int bbc_n, bbc_nx;
static uint64_t bbc_fr, bb_cnt[6];                 /* hits, misses, breaks skipped, not drawn, stores */
static inline int bb_on(int b) { return __builtin_expect(ff12_bbdbg & b, 0) && hle_frame >= (uint64_t)ff12_bbdbgf; }
static void bb_report(void)
{
    static uint64_t said;
    if (!ff12_bbdbg || hle_frame / 600 == said) return;
    said = hle_frame / 600;
    LOG("BBDBG f%llu: --bbdbg %d: state reuse hits %llu, misses %llu, stores %llu; breaks skipped %llu; batches not drawn %llu\n",
        (unsigned long long)hle_frame, ff12_bbdbg, (unsigned long long)bb_cnt[0], (unsigned long long)bb_cnt[1],
        (unsigned long long)bb_cnt[4], (unsigned long long)bb_cnt[2], (unsigned long long)bb_cnt[3]);
}
void ff12_gpu_flush(void)
{
    if (__builtin_expect(ff12_bbdbg & 12, 0) && !crun_n && !nnv && nbv && nbv < BATCH_V / 2 &&
        (((fr_cur == FR_KEY || fr_cur == FR_CLUT_PRE || fr_cur == FR_CLUT_CHG) && bb_on(4)) ||
         ((fr_cur == FR_CLUT_PRE || fr_cur == FR_CLUT_CHG) && bb_on(8)))) {
        fr_cur = FR_OTHER; bb_cnt[2]++; bb_report(); return;   /* (--bbdbg 4: the batch goes on) */
    }
    if (!crun_n) { flush_body(); return; }
    if (crun_puff) { puff_flush(); return; }       /* (--puff: the runs grouped by pass key) */
    /* the runs, each as its own batch's flush: its state restored, its indices moved to the front (the vertices stay:
       the indices are absolute), the current run last */
    const int why = fr_cur;
    Vtx *base = bv;
    const int nv_all = nbv, ni_all = nbi, i0_cur = crun_i0;
    Key kcur = bkey;
    const int hud_cur = bk_hud;
    const float bbc[4] = {bb_x0, bb_y0, bb_x1, bb_y1}, exc[4] = {ex_s0, ex_s1, ex_t0, ex_t1};
    int rvbc[4]; uint64_t rvpc[8]; const int rvpokc = rvb_pm_ok;
    memcpy(rvbc, rvb, sizeof rvbc); memcpy(rvpc, rvb_pm, sizeof rvpc);
    const int cab0c = ca_brow0, cab1c = ca_brow1, trnc = tr_n;
    int trrc[4]; memcpy(trrc, tr_rows, sizeof trrc);
    const int nr = crun_n;
    crun_st[1]++; crun_st[2] += (uint64_t)nr + 1;
    crun_n = 0; crun_i0 = 0;
    crun_room = bv_placed && !msv_hold && be_batch_claim(base, nv_all);   /* (the room for all the runs, drawn in place) */
    for (int r = 0; r <= nr; r++) {
        const CRun *c = r < nr ? &crun[r] : NULL;
        const int i0 = c ? c->i0 : i0_cur, i1 = c ? c->i1 : ni_all, v0 = r ? crun[r - 1].v1 : 0;
        bv = base + v0;                            /* (the run's vertices; its indices made relative to them) */
        for (int i = i0; i < i1; i++) bi[i - i0] = (uint16_t)(bi[i] - v0);
        nbv = (c ? c->v1 : nv_all) - v0; nbi = i1 - i0; bseq = 0;
        bkey = c ? c->k : kcur; bk_hud = c ? c->hud : hud_cur;
        const float *b = c ? c->bb : bbc, *e = c ? c->ex : exc;
        bb_x0 = b[0]; bb_y0 = b[1]; bb_x1 = b[2]; bb_y1 = b[3];
        ex_s0 = e[0]; ex_s1 = e[1]; ex_t0 = e[2]; ex_t1 = e[3];
        memcpy(rvb, c ? c->rvb : rvbc, sizeof rvb); memcpy(rvb_pm, c ? c->rvb_pm : rvpc, sizeof rvb_pm); rvb_pm_ok = c ? c->rvb_pm_ok : rvpokc;
        ca_brow0 = c ? c->cab0 : cab0c; ca_brow1 = c ? c->cab1 : cab1c;
        tr_n = c ? c->trn : trnc; memcpy(tr_rows, c ? c->trr : trrc, sizeof tr_rows);
        fr_cur = why;
        crun_mid = r < nr;
#ifndef HLE_VITA
        if (crun_cen_on < 0) { const char *e = getenv("FF12_CRUNCEN"); crun_cen_on = e && atoi(e); }
        crun_cen_ok = 0;
#endif
        flush_body();
#ifndef HLE_VITA
        if (crun_cen_on) {
            static BeDraw pd; static int pv; static uint64_t cc[8], said;
            if (crun_cen_ok && pv && r) {
                BeDraw a = crun_cen_d, b = pd;
                cc[0]++;
                int rvatl = a.rv && a.atl && b.rv && b.atl;
                a.tex = b.tex = NULL; a.pink = b.pink = 0;
                if (!memcmp(&a, &b, sizeof a)) { cc[1]++; cc[2] += rvatl; cc[3] += rvatl && crun_cen_d.prow; cc[4] += crun_cen_d.tex == pd.tex;
                    cc[5] += crun_cen_d.tex && pd.tex && crun_cen_d.tex != pd.tex; }
                else { a.sx = b.sx; a.sy = b.sy; a.sw = b.sw; a.sh = b.sh; if (!memcmp(&a, &b, sizeof a)) cc[6]++;
                       BeDraw a2 = crun_cen_d, b2 = pd; a2.tex = b2.tex = NULL; a2.pink = b2.pink = 0; a2.prow = b2.prow = 0; if (!memcmp(&a2, &b2, sizeof a2)) cc[7]++; }
            }
            pv = crun_cen_ok; if (crun_cen_ok) pd = crun_cen_d;
            if (r == nr) pv = 0;
            if (hle_frame / 600 != said) { said = hle_frame / 600; LOG("CRUNCEN f%llu: run pairs %llu, draws equal but the texture %llu (rectangle + atlas %llu, with a single row %llu; same texture %llu, two textures %llu); equal but texture + scissor %llu; equal but texture + row %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)cc[0], (unsigned long long)cc[1], (unsigned long long)cc[2], (unsigned long long)cc[3], (unsigned long long)cc[4], (unsigned long long)cc[5], (unsigned long long)cc[6], (unsigned long long)cc[7]); }
        }
#endif
    }
    crun_mid = 0;
    crun_room = 0;
    crun_rt_ok = 0;
    if (bv == base + (nr ? crun[nr - 1].v1 : 0)) bv = base;   /* (no room taken by the last run's flush: the batch memory's start) */
    bkey = kcur;                                   /* (the batch's key, as a plain flush leaves it) */
}
/* --gfuse N (lane GFUSE 2026-12-06): generic two-pass fusion on the GS side. Bit 16: census only (record mode, nothing
   drawn differently): each flushed batch's geometry signature (the GS-model batch's triangles' x y z in index order;
   a kind-1 native batch's vertex positions and its transform) compared with the batch flushed just before it - equal
   geometry under another key is "the same strip drawn twice"; counted by class (native or GS, pass 1's ALPHA, pass 2's
   ALPHA, the rest of the key equal but TEX0 / CLAMP / CLUT / filter class, the source at pass 1's flush = pass 2's
   first draw's) with pass 2's pixels (its triangles' area) and the TEX0 pair last seen; GFCEN lines every 600 frames */
#ifdef HLE_VITA
int ff12_gfuse = 1;   /* 2026-12-06 Vita default (lane GFUSE: generic two-pass fusion; Daedalus f3300-7300 +1.07, f4300-5300 +2.7, 3/3; same fused draw the user accepted for MFUSE2; guards flat) */
#else
int ff12_gfuse;
#endif
#define GFC_N 128
typedef struct { uint16_t tag; uint8_t nat, req; uint8_t a1, a2; uint64_t n, tris, px, t1, t2; } GfcCls;
static GfcCls gfc[GFC_N + 1];                      /* [GFC_N]: the rest */
static struct { int ok, nat, ntri; uint16_t tag; uint64_t h; Key k; } gfc_prev;
static uint64_t gfc_fl, gfc_gs, gfc_nat, gfc_pairs, gfc_said, gfb_drop;
extern const char *ff12_gsp_tag_name(uint16_t tag, char *b, size_t n);
static void gf_census(int n, int ni, int seq)
{
    int nat = nnv > 0;
    gfc_fl++;
    if (nat && nkind != 1) { gfc_prev.ok = 0; return; }
    uint64_t h = 0xCBF29CE484222325ull;
    double px = 0.0;
    int ntri;
    if (!nat) {
        gfc_gs++;
        const int m = seq ? n : ni;
        ntri = m / 3;
        for (int j = 0; j + 2 < m; j += 3) {
            const Vtx *p[3];
            for (int c = 0; c < 3; c++) {
                p[c] = &bv[seq ? j + c : bi[j + c]];
                uint32_t w[3]; memcpy(w, &p[c]->x, 12);
                h = (h ^ w[0]) * 0x100000001B3ull; h = (h ^ w[1]) * 0x100000001B3ull; h = (h ^ w[2]) * 0x100000001B3ull;
            }
            px += fabs((double)((p[1]->x - p[0]->x) * (p[2]->y - p[0]->y) - (p[2]->x - p[0]->x) * (p[1]->y - p[0]->y))) * 0.5;
        }
    } else {
        gfc_nat++;
        ntri = nni / 3;
        for (int i = 0; i < nnv; i++) {
            uint32_t w[4]; memcpy(w, &nvb[i].x, 16);
            for (int c = 0; c < 4; c++) h = (h ^ w[c]) * 0x100000001B3ull;
        }
        for (int i = 0; i < nni; i++) h = (h ^ nib[i]) * 0x100000001B3ull;
        const uint8_t *ub = (const uint8_t *)&nun;
        for (size_t i = 0; i < sizeof nun; i++) h = (h ^ ub[i]) * 0x100000001B3ull;
    }
    if (gfc_prev.ok && gfc_prev.nat == nat && gfc_prev.ntri == ntri && gfc_prev.h == h && ntri) {
        Key a = gfc_prev.k, b = bkey;
        const uint8_t a1 = (uint8_t)a.alpha, a2 = (uint8_t)b.alpha;
        const uint64_t t1 = a.tex0, t2 = b.tex0;
        int same = !memcmp(&a, &b, sizeof a);
        a.alpha = b.alpha = 0; a.tex0 = b.tex0 = 0; a.clamp = b.clamp = 0; a.clut_ver = b.clut_ver = 0; a.kpad = b.kpad = 0;
        a.texa = b.texa = 0; a.ntex = b.ntex = 0;
        const uint8_t req = (uint8_t)(same ? 2 : !memcmp(&a, &b, sizeof a));
        const uint16_t tag = gfc_prev.tag;
        int c = 0;
        while (c < GFC_N && gfc[c].n && !(gfc[c].tag == tag && gfc[c].nat == nat && gfc[c].req == req && gfc[c].a1 == a1 && gfc[c].a2 == a2)) c++;
        GfcCls *g = &gfc[c];
        if (!g->n) { g->tag = tag; g->nat = (uint8_t)nat; g->req = req; g->a1 = a1; g->a2 = a2; }
        g->n++; g->tris += (uint64_t)ntri; g->px += (uint64_t)px; g->t1 = t1; g->t2 = t2;
        gfc_pairs++;
        gfc_prev.ok = 0;                           /* (a third equal batch starts a new pair) */
    } else {
        gfc_prev.ok = 1; gfc_prev.nat = nat; gfc_prev.ntri = ntri; gfc_prev.h = h; gfc_prev.k = bkey; gfc_prev.tag = ff12_gsp_on ? ff12_gsp_tag : 0;
    }
    if (hle_frame / 600 != gfc_said) {
        gfc_said = hle_frame / 600;
        LOG("GFCEN f%llu: flushes %llu (GS %llu, native kind 1 %llu), equal-geometry pairs %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)gfc_fl, (unsigned long long)gfc_gs, (unsigned long long)gfc_nat, (unsigned long long)gfc_pairs);
        for (int i = 0; i <= GFC_N && gfc[i].n; i++) {
            if (i < GFC_N && gfc[i].px < 200000 && gfc[i].n < 1000) continue;   /* (small classes not listed) */
            char nm[128] = "-";
            if (gfc[i].tag && i < GFC_N) ff12_gsp_tag_name(gfc[i].tag, nm, sizeof nm);
            LOG("GFCEN f%llu c%d %s ALPHA %02x -> %02x rest %s: pairs %llu tris %llu px %llu tex0 %016llx / %016llx src %s\n",
                (unsigned long long)hle_frame, i, gfc[i].nat ? "NAT" : "GS", gfc[i].a1, gfc[i].a2,
                gfc[i].req == 2 ? "same-key" : gfc[i].req ? "equal" : "DIFF", (unsigned long long)gfc[i].n,
                (unsigned long long)gfc[i].tris, (unsigned long long)gfc[i].px, (unsigned long long)gfc[i].t1,
                (unsigned long long)gfc[i].t2, i == GFC_N ? "(rest)" : nm);
        }
    }
}
static void flush_body(void)
{
    int why = fr_cur;
    fr_cur = FR_OTHER;
    SHUF_SYNC();
    if (!nbv && !nnv) { if (ff12_pinkfb) ff12_pink_fl = 0; return; }
#ifndef HLE_VITA
    if (!(nnv && nkind == 4)) ch0_sc[CH0_NS]++;   /* (CH0 census: a flush of another kind) */
#endif
#ifndef HLE_VITA
    {   /* debug (host): FF12_HUDTRACE=<from frame>:<n>: each flush - why, the batch's source, key, size, box */
        static long long tf = -2; static int tn;
        if (tf == -2) { const char *e = getenv("FF12_HUDTRACE"); tf = -1; if (e) sscanf(e, "%lld:%d", &tf, &tn); }
        if (tf >= 0 && (long long)hle_frame >= tf && tn > 0) {
            tn--;
            extern const char *ff12_gsp_tag_name(uint16_t tag, char *b, size_t n);
            char nm[96], nm2[96];
            LOG("HUDTRACE f%llu why %d src %s by %s nat %d nv %d ni %d box %.0f,%.0f-%.0f,%.0f FRAME %llx ZBUF %llx TEST %llx "
                "ALPHA %llx TEX0 %llx CLAMP %llx SCISSOR %llx prim %x cv %x\n", (unsigned long long)hle_frame, why,
                ff12_gsp_tag_name(gsp_btag_now(), nm, sizeof nm), ff12_gsp_tag_name(ff12_gsp_tag, nm2, sizeof nm2), nnv > 0,
                nbv, nbi, bb_x0, bb_y0, bb_x1, bb_y1, (unsigned long long)bkey.frame, (unsigned long long)bkey.zbuf,
                (unsigned long long)bkey.test, (unsigned long long)bkey.alpha, (unsigned long long)bkey.tex0,
                (unsigned long long)bkey.clamp, (unsigned long long)bkey.scissor, bkey.prim_bits, bkey.clut_ver);
        }
    }
#endif
#ifndef HLE_VITA
    {   /* (host census FF12_COMPCEN=1, uinat3 S3: adjacent GS-model flushes whose keys differ only in TEX0 / CLAMP / SCISSOR /
           TEST / CLUT version / filter class - what a composite batch would draw with one set-up) */
        static int on = -1; if (on < 0) { const char *e = getenv("FF12_COMPCEN"); on = e && atoi(e); }
        if (on) {
            static Key pk; static int pv; static uint64_t c[6], said, ch[5], c2, c3, c4, c5, c6, ut[2]; static int chn;
            const int gsm = nbv > 0 && !nnv;
            if (gsm && pv) {
                Key a = bkey, b = pk;
                int dtex = a.tex0 != b.tex0 || a.clut_ver != b.clut_ver || a.kpad != b.kpad, dcl = a.clamp != b.clamp, dsc = a.scissor != b.scissor, dte = a.test != b.test;
                a.tex0 = b.tex0 = 0; a.clamp = b.clamp = 0; a.scissor = b.scissor = 0; a.test = b.test = 0; a.clut_ver = b.clut_ver = 0; a.kpad = b.kpad = 0;
                c[0]++;
                if (!memcmp(&a, &b, sizeof a)) { c[1]++; c[2] += dtex; c[3] += dsc; c[4] += dte; c[5] += dcl; chn++; if (!dsc && !dte) c2++;
                    if (!dsc && !dte && (bkey.clamp & CLAMP_RV) && (pk.clamp & CLAMP_RV) && bkey.clut_ver == CA_MARK && pk.clut_ver == CA_MARK) {
                        c3++;                      /* (rectangle + atlas keys: the HUD class) */
                        if (ut[0] == 0) { ut[0] = pk.tex0; }
                        if (bkey.tex0 == ut[0] || bkey.tex0 == ut[1] || !ut[1]) { if (bkey.tex0 != ut[0]) ut[1] = bkey.tex0; c4++; } else { ut[0] = pk.tex0; ut[1] = bkey.tex0; }
                    } else ut[0] = ut[1] = 0;
                    if (!dte && (bkey.clamp & CLAMP_RV) && (pk.clamp & CLAMP_RV) && bkey.clut_ver == CA_MARK && pk.clut_ver == CA_MARK) c5++;   /* (scissor may differ) */
                    if ((bkey.clamp & CLAMP_RV) && (pk.clamp & CLAMP_RV) && bkey.clut_ver == CA_MARK && pk.clut_ver == CA_MARK) c6++; }
                else { int b2 = chn <= 1 ? chn : chn <= 3 ? 2 : chn <= 7 ? 3 : 4; ch[b2]++; chn = 0; ut[0] = ut[1] = 0; }
            }
            if (gsm) { pk = bkey; pv = 1; } else pv = 0;
            if (hle_frame / 600 != said) { said = hle_frame / 600; LOG("COMPCEN f%llu: GS-model flushes after one %llu, sharing the rest of the key %llu (texture differs %llu, scissor %llu, test %llu, clamp %llu)\n",
                (unsigned long long)hle_frame, (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[2], (unsigned long long)c[3], (unsigned long long)c[4], (unsigned long long)c[5]);
                LOG("COMPCEN f%llu: chains of merged flushes 0 %llu, 1 %llu, 2-3 %llu, 4-7 %llu, 8+ %llu; merges with the same SCISSOR and TEST %llu (rectangle + atlas keys %llu, within 2 textures %llu)\n", (unsigned long long)hle_frame,
                    (unsigned long long)ch[0], (unsigned long long)ch[1], (unsigned long long)ch[2], (unsigned long long)ch[3], (unsigned long long)ch[4], (unsigned long long)c2, (unsigned long long)c3, (unsigned long long)c4);
                LOG("COMPCEN f%llu: rectangle + atlas merges with the same TEST %llu, any %llu\n", (unsigned long long)hle_frame, (unsigned long long)c5, (unsigned long long)c6); }
        }
    }
#endif
    int dst_was = dst_run;                         /* (--dstencil: a run of its draws goes on only through this flush) */
    dst_run = 0;
    ca_bser++;                                     /* (--clutatlas: rows the queued batch used are free after this) */
    int ca_one = ca_brow0 == ca_brow1 ? ca_brow0 : -1;   /* (--texfilt: one atlas row for the whole batch) */
    ca_brow0 = CA_ROWS; ca_brow1 = -1;
    int tr_bn = tr_n, tr_brows[4] = {tr_rows[0], tr_rows[1], tr_rows[2], tr_rows[3]};   /* (--tfrows: its rows) */
    tr_n = 0;
    if (__builtin_expect(ptc_f0 != -1, 0)) ptc_flush(why, tr_bn);   /* (--ptcen) */
    if (!c3_in) c3_other = 1;                      /* (--c3: a light mask may have changed) */
    int b2q = b2_q;
    b2_q = 0;
    if (b2q && !nbv && b2_fast(why)) return;     /* B2: the last B2 flush's state still holds */
    if (ff12_c3 == 2 && c3b_take()) return;        /* (--c3 2: a light mask's 1fe draw, kept for the atlas) */
    PZ_SCOPE(gpu);
    if (ff12_bt > 0) { static uint64_t said; const uint64_t iv = ff12_bt > 1 ? (uint64_t)ff12_bt : 600;   /* (--bt N >= 2: lines every N frames) */
                       if (hle_frame / iv != said) { said = hle_frame / iv; ff12_bt_report(); ch0_report(); } }
    ff12_bt_begin(nnv ? (nkind == 4 ? 2 : 3) : bk_hud ? 1 : 0);   /* (--bt) */
    int bt_last __attribute__((cleanup(ff12_bt_end))) = BT_F_MARK;
    Fz fz __attribute__((cleanup(fz_done))) = {-1, 0};
    FZ_NEXT(fz, fl_head);
    cnt_flush++;
    fr_cnt[why]++;
    {   /* debug: FF12_FLUSHHIST=<from frame>: flushes by caller (return address - ff12_gpu_flush), every 300 frames */
        static long long from = -2;
        static struct { intptr_t ra; uint64_t n; } fh[32];
        static uint64_t last;
        if (from == -2) { const char *e = getenv("FF12_FLUSHHIST"); from = e ? atoll(e) : -1; }
        if (from >= 0 && (long long)hle_frame >= from) {
            intptr_t ra = (intptr_t)((char *)__builtin_return_address(0) - (char *)ff12_gpu_flush);
            int k = 0;
            while (k < 32 && fh[k].n && fh[k].ra != ra) k++;
            if (k < 32) { fh[k].ra = ra; fh[k].n++; }
            if (hle_frame >= last + b1a_iv(300)) {
                last = hle_frame;
                for (int i = 0; i < 32 && fh[i].n; i++)
                    LOG("FLUSHHIST f%llu: caller ff12_gpu_flush%+lld: %llu\n", (unsigned long long)hle_frame,
                        (long long)fh[i].ra, (unsigned long long)fh[i].n);
                memset(fh, 0, sizeof fh);
            }
        }
    }
    int n = nbv, ni = nbi, seq = bseq;
    if (__builtin_expect(ff12_gfuse & 16, 0)) gf_census(n, ni, seq);   /* (--gfuse 16: census) */
    nbv = 0; nbi = 0; bseq = 1;
    int nrun = sg_n, run_end[MAX_RUN];             /* the two-pass batch's runs (sb_split) */
    float run_box[MAX_RUN][4];
    if (nrun) {
        memcpy(run_end, sg_end, (size_t)nrun * sizeof *run_end);
        memcpy(run_box, sg_box, (size_t)nrun * sizeof *run_box);
        run_end[nrun] = nnv ? nni : ni;
    }
    sg_n = 0; sg_nbi = 0;
    int ue = nnv && (nkind == 3 || nkind == 5) ? env_runs_take(nrun) : (sg_ue = 0);   /* (--envsub: the runs' own uniforms) */
    cnt_bv += (uint64_t)n; cnt_bi += (uint64_t)ni;
    float ex_keep[4] = {ex_s0, ex_s1, ex_t0, ex_t1};
    ex_s0 = ex_t0 = INFINITY; ex_s1 = ex_t1 = -INFINITY;
    int rv_keep[4] = {rvb[0], rvb[1], rvb[2], rvb[3]};   /* (--glyphbatch: the batch's texels, its pages) */
    uint64_t rv_pm[8];
    int rv_pm_ok = rvb_pm_ok;
    memcpy(rv_pm, rvb_pm, sizeof rv_pm);
    rvb_reset();
    int native = nnv > 0, nn_v = nnv, nn_i = nni;  /* a native batch instead (never both) */
    int nn_c = nbi_char;                           /* (--cchar: a kind-4 batch's sub-draw indices, nib32's or not) */
    float es0 = ns0, es1 = ns1, et0 = nt0, et1 = nt1;
    int ea0 = na0, ea1 = na1, eta0 = -1, eta1 = -1;
    const int eqn1 = nqn1;                         /* (--ustq) */   /* (--envate: the vertex and texture alpha ranges, --envsc: the box) */
    float ebox[8];
    memcpy(ebox, nbox, sizeof ebox);
    nrange_reset();
    int n_ccs = nccs;                              /* (--cchar: a kind-4 batch's sub-draws) */
    const int n_ws = nnws;                         /* (--wg2 1: a kind-7 batch's sub-draws) */
    nnws = 0;
    const int n_ss = nnss;                         /* (--sv7 1: a kind-8 batch's sub-draws) */
    nnss = 0;
    const int n_fu = nnfu;                         /* (--mflush 16: a kind-9 batch's calls) */
    nnfu = 0;
    const int fu2 = nnv > 0 && nkind == 9 && fu_two;   /* (--mflush 128: two textures; the batch's) */
    const uint64_t fu2_tb = fu_tb;
    const int fu2_r1 = fu_r1, fu2_r2 = fu_r2;
    fu_two = 0;
    const uint32_t e_npc = nnv && nkind == 1 ? nnp_cls : 0, e_npn = nnp_calls;   /* (--npart 1024) */
    nnp_cls = nnp_calls = 0;
    nnv = nni = 0;
    nccs = nccs_pal = 0; nbi_char = 0;
    ns0 = nt0 = 1e30f; ns1 = nt1 = -1e30f;
    const Key *k = &bkey;
    if (b4m_tfcensus != 0) {   /* --texfilt census: this batch's key is the last one's but for TEX1's class (the class alone split them) (--tfcensus 0: not taken) */
        static Key lastk;
        static int lastn;
        if (ff12_texfilt > 0 && k->kpad != lastk.kpad) {
            Key x = *k;
            x.kpad = lastk.kpad;
            if (!memcmp(&x, &lastk, sizeof x)) {
                tf_splits2[native ? (nkind & 7) : 0]++;
                static int lim = 40;
                if (lim > 0 && getenv("FF12_TFSPLITLOG")) {
                    lim--;
                    LOG("TFSPLIT f%llu: kind %d (last %d) TEX0 %016llx CLAMP %llx prim %x class %u -> %u, %d / %d verts\n",
                        (unsigned long long)hle_frame, native ? nkind : 0, lastn, (unsigned long long)k->tex0,
                        (unsigned long long)k->clamp, k->prim_bits, lastk.kpad, k->kpad, native ? nn_v : n, nbv);
                }
            }
        }
        lastk = *k; lastn = native ? nkind : 0;
    }
    BeDraw d;
    memset(&d, 0, sizeof d);
    PK_D(d);
    FX_D(d);
    d.env = native && nkind == 3;                  /* (--cenv's env batch: the back-end's census, --envdiag) */
    if (d.env && (ff12_ustq & 1)) { d.q1 = !eqn1; cnt_ustq[eqn1 != 0]++; }   /* (--ustq 1) */
    d.hrep = ff12_hrep == 2 || (ff12_hrep == 1 && d.env);
    const int atl = !native && k->clut_ver == CA_MARK;   /* --clutatlas: Vtx.w is the palette's row (W = 1) */
    d.atl = atl;
    cnt_ca_batches += (uint64_t)atl;
    uint32_t fbp = (uint32_t)(k->frame & 511), fbw = (uint32_t)((k->frame >> 16) & 63);
    int fpsm = (int)((k->frame >> 24) & 63);
    int dofx = 0;                                  /* --dofrt: 1 the DOF's downsample, 2 its composite */
    if (ff12_dofrt != 0 && !c3x_rt && !c3_ov && (ff12_dofrt > 0 || ff12_gpu_dofrt_on())) {
        dofx = dof_class(k, native, fbp, fbw, fpsm);
        if (dofx == 1) {                           /* into the private target (as --c3 2's atlas: no GS memory) */
            c3x_rt = dof_rt; c3x_dx = c3x_dy = 0; c3x_full = 0;
            c3x_box[0] = 0; c3x_box[1] = 0; c3x_box[2] = dof_w - 1; c3x_box[3] = RT_H - 1;
        } else if (dofx == 2) {                    /* sampling it: as the GS target at its base would be sampled */
            c3_ov = dof_rt; c3_ovw = dof_w; c3_ovh = RT_H; c3_ovfull = 0; c3_ox = c3_oy = 0;
        }
    }
    FZ_NEXT(fz, fl_rt);
    int fl_hud = bk_hud && !native;                /* (--hudcut 3 / 4) */
    bk_hud = 0;
    int cmp_drop = 0;                              /* (--uinat2 bit 7, DEBUG bound of the composite batch: a GS-model batch whose key
                                                      equals the previous GS-model flush's but for TEX0 / CLAMP / SCISSOR / TEST /
                                                      CLUT version / filter class is not drawn - the picture is wrong) */
    {
        static int cb = -1; if (cb < 0) { extern int ff12_uinat2(void); cb = (ff12_uinat2() & 128) != 0; }
        if (cb) {
            static Key pk; static int pv;
            if (!native && pv) {
                Key a = *k, b = pk;
                a.tex0 = b.tex0 = 0; a.clamp = b.clamp = 0; a.scissor = b.scissor = 0; a.test = b.test = 0; a.clut_ver = b.clut_ver = 0; a.kpad = b.kpad = 0;
                cmp_drop = !memcmp(&a, &b, sizeof a);
            }
            if (!native) { pk = *k; pv = 1; } else pv = 0;
        }
    }
    {   /* --wgpu bit 8 (DEBUG bound, wgpu 2026-11-26; the picture is wrong): a GS-model batch drawing into the water's frame
           copy (FBP 0x1e0) with a texture is not drawn - the water then refracts what that page held before. Bit 4 (W3,
           not exact, effects rule): the same only in every other pair of vblanks (the copy made every other frame at 30
           fps: the water refracts a copy up to one frame old; each copy skipped saves its scene break) */
        static int wcs = -1; if (wcs < 0) wcs = ff12_wgpu_want() & 12;
        if (wcs && !native && fbp == 0x1e0 && (k->prim_bits & 16) && ((wcs & 8) || ((hle_frame >> 1) & 1))) cmp_drop = 1;
    }
    if ((fl_hud && ff12_hudcut == 3) || cmp_drop ||
        (!native && !dofx && !c3x_rt && !c3_ov && e3_skip(k, fbp, fbw, fpsm, n))) {   /* --e3skip; --hudcut 3 */
        bb_x0 = bb_y0 = 1e9f;
        bb_x1 = bb_y1 = -1e9f;
        sb_on = 0;
        stat_batches++;
        return;
    }
    Rt *r;
    uint64_t sc;
    int sx0, sx1, sy0, sy1;
    int bbh = -1;                                  /* (--bbdbg 1: the kept state taken) */
    if (__builtin_expect(ff12_bbdbg & 1, 0)) {
        bb_report();
        if (bbc_fr != hle_frame) { bbc_fr = hle_frame; bbc_n = 0; }
        if (!native && bb_on(1) && !dofx && !c3x_rt && !c3_ov && !e4_cap && !crun_mid && !crun_rt_ok && !fl_hud) {
            for (int i = 0; i < bbc_n; i++) if (!memcmp(&bbc[i].k, k, sizeof *k)) { bbh = i; break; }
            bb_cnt[bbh >= 0 ? 0 : 1]++;
            if (bbh >= 0) {
                d = bbc[bbh].d; r = bbc[bbh].r;
                sc = k->scissor;
                sx0 = (int)(sc & 2047); sx1 = (int)((sc >> 16) & 2047); sy0 = (int)((sc >> 32) & 2047); sy1 = (int)((sc >> 48) & 2047);
                goto bb_hit;
            }
        }
    }
    const int crun_cont = crun_rt_ok && !c3x_rt;   /* (--uinat2 bit 6: a later run of a composite batch - its target found,
                                                      its deferred transfers and copies done by the first run's flush, and
                                                      nothing ran between) */
    if (crun_cont) r = crun_rt;
    else {
    r = c3x_rt ? NULL : rt_find(fbp, fbw, fpsm, 1);   /* (--c3 2: a mask atlas instead, no GS memory of its own) */
    if (r) rt_b2t(r);                              /* (--b2tex: deferred transfers in its area first) */
    }
    if (crun_mid) { crun_rt = r; crun_rt_ok = 1; }
    if (ncpy_live) {                               /* pending copies into what this draws on or samples */
        CH0_SIDE(1);
        if (r && !crun_cont) cpy_need_rt(r);
        if (k->prim_bits & 16) {
            int tps = (int)((k->tex0 >> 20) & 63), ttw = 1 << ((k->tex0 >> 26) & 15), tth = 1 << ((k->tex0 >> 30) & 15);
            cpy_need((uint32_t)(k->tex0 & 0x3FFF), (uint32_t)((k->tex0 >> 14) & 63), tps, 0, 0, ttw > 1024 ? 1024 : ttw,
                     tth > 1024 ? 1024 : tth);
        }
    }
    if (r && rtc_on()) rtc_draw(r, k, native, n, ni, seq, nrun, run_box);   /* (--rtcover) */
    if (r && (r->chk_gen != pv_gen + 1 || r->chk_synced != r->synced)) {   /* no page version changed since: still none newer */
        if (rt_newer(r)) { CH0_SIDE(0); rt_upload(r, 0); }   /* memory got newer data there (an upload) */
        else { r->chk_gen = pv_gen + 1; r->chk_synced = r->synced; }
    }
    d.rt = r ? r->be : c3x_rt;
    FZ_NEXT(fz, fl_zb);
    /* depth */
    int zte = (int)((k->test >> 16) & 1), ztst = (int)((k->test >> 17) & 3);
    uint32_t zbp = (uint32_t)(k->zbuf & 511);
    int zmsk = (int)((k->zbuf >> 32) & 1);
    /* --zalways 1 (host FF12_ZALWAYS=1): ZTST ALWAYS without Z writes needs no depth buffer (the light masks' draws:
       a draw without one keeps the scene of a target whose depth buffer differs) */
    static int zal = -1;
    if (zal < 0) { const char *e = getenv("FF12_ZALWAYS"); zal = e ? atoi(e) : ff12_gpu_zalways_opt > 0; }
    d.zb = r && zte && !(zal && ztst == 1 && zmsk) ? zb_get(zbp, r->w, r->h) : NULL;
    d.depth = !d.zb ? DT_OFF : ztst == 0 ? DT_NEVER : ztst == 1 ? DT_ALWAYS : ztst == 2 ? DT_GEQUAL : DT_GREATER;
    d.zwrite = d.zb && !zmsk;
    sc = k->scissor;
    sx0 = (int)(sc & 2047); sx1 = (int)((sc >> 16) & 2047); sy0 = (int)((sc >> 32) & 2047); sy1 = (int)((sc >> 48) & 2047);
    d.sx = sx0; d.sy = sy0; d.sw = sx1 >= sx0 ? sx1 - sx0 + 1 : 0; d.sh = sy1 >= sy0 ? sy1 - sy0 + 1 : 0;
    if (c3x_rt) {                                  /* --c3 2: the scissor moved into the atlas slot, within it */
        int x0 = sx0 + c3x_dx, y0 = sy0 + c3x_dy, x1 = sx1 + c3x_dx, y1 = sy1 + c3x_dy;
        if (c3x_full) { x0 = c3x_box[0]; y0 = c3x_box[1]; x1 = c3x_box[2]; y1 = c3x_box[3]; }
        if (x0 < c3x_box[0]) x0 = c3x_box[0];
        if (y0 < c3x_box[1]) y0 = c3x_box[1];
        if (x1 > c3x_box[2]) x1 = c3x_box[2];
        if (y1 > c3x_box[3]) y1 = c3x_box[3];
        d.sx = x0; d.sy = y0; d.sw = x1 >= x0 ? x1 - x0 + 1 : 0; d.sh = y1 >= y0 ? y1 - y0 + 1 : 0;
    }
    uint32_t fbmsk = (uint32_t)(k->frame >> 32);
    d.cmask = ((fbmsk & 0xFF) != 0xFF) | ((fbmsk & 0xFF00) != 0xFF00) << 1 | ((fbmsk & 0xFF0000) != 0xFF0000) << 2 |
              ((fbmsk & 0xFF000000u) != 0xFF000000u) << 3;
    int gcl_hit = 0;                               /* (B2's fast flush: not after a guard) */
    if (r && gcl_n && gcl_rt == r) {               /* --gpureint: the GPU CLUT's texels in this target, drawn over? */
        CH0_SIDE(2);
        gcl_hit = 1;
        int gx0 = sx0, gy0 = sy0, gx1 = sx1 + 1, gy1 = sy1 + 1;
        if (!native && bb_x0 > -1e8f) {            /* the batch's box (all its runs) within the scissor */
            float b0 = bb_x0, b1 = bb_y0, b2 = bb_x1, b3 = bb_y1;
            for (int ru = 0; ru < nrun; ru++) {
                if (run_box[ru][0] < b0) b0 = run_box[ru][0];
                if (run_box[ru][1] < b1) b1 = run_box[ru][1];
                if (run_box[ru][2] > b2) b2 = run_box[ru][2];
                if (run_box[ru][3] > b3) b3 = run_box[ru][3];
            }
            int m0 = (int)floorf(b0) - 1, m1 = (int)floorf(b1) - 1, m2 = (int)ceilf(b2) + 1, m3 = (int)ceilf(b3) + 1;
            if (m0 > gx0) gx0 = m0;
            if (m1 > gy0) gy0 = m1;
            if (m2 < gx1) gx1 = m2;
            if (m3 < gy1) gy1 = m3;
        }
        gcl_guard(r->be, gx0, gy0, gx1, gy1);
        gbox[0] = gx0; gbox[1] = gy0; gbox[2] = gx1; gbox[3] = gy1;
        gbox_on = 1;                               /* (lz_pre's guard: the same box) */
    }
    FZ_NEXT(fz, fl_tex);
    d.afix = -1.0f;
    if (k->prim_bits & 64) blend_setup(&d, k->alpha);
    if (k->prim_bits & 32) fog_setup(&d, k, native);   /* (--fog) */
    if (k->prim_bits & 16) {
        int tw, th, ox = 0, oy = 0;
        {   /* debug: FF12_TBPLOG=<tbp hex>: the first batches that sample a texture based there */
            static int tb = -2, lim = 4000;
            if (tb == -2) { const char *e = getenv("FF12_TBPLOG"); tb = e ? (int)strtol(e, NULL, 16) : -1; }
            int hit = 0;
            if (tb >= 0 && lim > 0) {                  /* a texture over that block's page */
                int tpw, tph, tps = (int)((k->tex0 >> 20) & 63);
                psm_page(tps, &tpw, &tph);
                uint32_t tbw_ = (uint32_t)((k->tex0 >> 14) & 63), bwp = (tps == T8 || tps == T4) ? (tbw_ >> 1 ? tbw_ >> 1 : 1) : (tbw_ ? tbw_ : 1);
                int ttw = 1 << ((k->tex0 >> 26) & 15), tth = 1 << ((k->tex0 >> 30) & 15);
                for (int py = 0; py * tph < tth && !hit; py++)
                    for (int qx = 0; qx * tpw < ttw && !hit; qx++)
                        if ((int)((((uint32_t)k->tex0 & 0x3FFF) >> 5) + (uint32_t)py * bwp + (uint32_t)qx) == (tb >> 5)) hit = 1;
            }
            if (hit) {
                lim--;
                LOG("TBPLOG f%llu: TEX0 %016llx CLAMP %llx FRAME %llx ALPHA %llx, %d verts, box %.1f,%.1f-%.1f,%.1f, st0 %g %g\n",
                    (unsigned long long)hle_frame, (unsigned long long)k->tex0, (unsigned long long)k->clamp,
                    (unsigned long long)k->frame, (unsigned long long)k->alpha, n, bb_x0, bb_y0, bb_x1, bb_y1,
                    n ? bv[0].s : 0.0f, n ? bv[0].t : 0.0f);
            }
        }
        /* --texfilt 2 (polish, not the PS2): a GS batch of texel-coordinate (FST) draws the game samples nearest but draws
           scaled - its texels' extent and its pixels' differ by more than 5 % on an axis - filtered anyway. Not the
           glyph batches (--glyphbatch: text keeps its point-sampled look) */
        int tf_pol = 0;
        if ((ff12_texfilt & 2) && k->kpad && !(k->kpad & TF_LIN) && !native && n && (k->prim_bits & 256) &&
            !(k->clamp & CLAMP_RV) && bb_x1 > bb_x0 && bb_y1 > bb_y0) {
            float sx = (ex_keep[1] - ex_keep[0]) / (bb_x1 - bb_x0), sy = (ex_keep[3] - ex_keep[2]) / (bb_y1 - bb_y0);
            tf_pol = fabsf(sx - 1.0f) > 0.05f || fabsf(sy - 1.0f) > 0.05f;
        }
        {   /* the texels the batch samples: its texture coordinates' extent, unless they repeat or go below 0 */
            int fst = (k->prim_bits & 256) != 0, wms = (int)(k->clamp & 3), wmt = (int)((k->clamp >> 2) & 3);
            float ftw = (float)(1 << ((k->tex0 >> 26) & 15)), fth = (float)(1 << ((k->tex0 >> 30) & 15));
            float smin = 0.0f, tmin = 0.0f, smax = 0.0f, tmax = 0.0f;
            if (native && es1 >= es0) {            /* the native vertices' S/Q T/Q (normalised) */
                smin = es0 * ftw < 0.0f ? es0 * ftw : 0.0f; smax = es1 * ftw;
                tmin = et0 * fth < 0.0f ? et0 * fth : 0.0f; tmax = et1 * fth;
            }
            if (n) {                               /* the extents kept as the vertices came (x 2^k: order kept) */
                float a0 = fst ? ex_keep[0] : ex_keep[0] * ftw, a1 = fst ? ex_keep[1] : ex_keep[1] * ftw;
                float b0 = fst ? ex_keep[2] : ex_keep[2] * fth, b1 = fst ? ex_keep[3] : ex_keep[3] * fth;
                static int chk = -1;
                if (chk < 0) { const char *e = getenv("FF12_EXTCHECK"); chk = e && !strcmp(e, "1"); }
                if (chk) {
                    float c0 = INFINITY, c1 = -INFINITY, d0 = INFINITY, d1 = -INFINITY;
                    for (int i = 0; i < n; i++) {
                        float s = bv[i].s, t = bv[i].t;
                        if (!fst) { float q = bv[i].q != 0.0f ? bv[i].q : 1.0f; s = s / q * ftw; t = t / q * fth; }
                        if (s < c0) c0 = s;
                        if (t < d0) d0 = t;
                        if (s > c1) c1 = s;
                        if (t > d1) d1 = t;
                    }
                    static int bad;
                    if ((c0 != a0 || c1 != a1 || d0 != b0 || d1 != b1) && bad++ < 20)
                        LOG("EXTCHECK f%llu: %d verts: kept %g %g %g %g, measured %g %g %g %g\n", (unsigned long long)hle_frame,
                            n, a0, a1, b0, b1, c0, c1, d0, d1);
                }
                if (a0 < smin) smin = a0;
                if (b0 < tmin) tmin = b0;
                if (a1 > smax) smax = a1;
                if (b1 > tmax) tmax = b1;
            }
            static int tf_nowid = -1;              /* (debug: host FF12_TFWIDEN=0 keeps point sampling's extents) */
            if (tf_nowid < 0) { const char *e = getenv("FF12_TFWIDEN"); tf_nowid = e && !strcmp(e, "0"); }
            tf_clampx = 0;
            if ((k->kpad & TF_LIN) || tf_pol) {    /* --texfilt: the taps reach half a texel further */
                if (!tf_nowid && tf_widen_ok(k->tex0, wms, wmt, ftw, fth, smin, smax, tmin, tmax)) {
                    smin -= 0.5f; smax += 0.5f; tmin -= 0.5f; tmax += 0.5f;
                    tf_wid++;
                } else tf_clampx = 1;
            }
            tfr_cols = (wms == 1 || (wms == 0 && smin >= 0.0f && smax <= ftw)) ? (int)ceilf(smax) : 0;
            tfr_rows = (wmt == 1 || (wmt == 0 && tmin >= 0.0f && tmax <= fth)) ? (int)ceilf(tmax) : 0;
            if (wms == 2) tfr_cols = (int)((k->clamp >> 14) & 1023) + 1;   /* REGION_CLAMP: never past MAXU / MAXV */
            if (wmt == 2) tfr_rows = (int)((k->clamp >> 34) & 1023) + 1;
            /* the first column / row sampled: REGION_CLAMP's MINU / MINV, else the coordinates' (clamped at 0) */
            tfr_c0 = wms == 2 ? (int)((k->clamp >> 4) & 1023) : smin > 0.0f ? (int)floorf(smin) : 0;
            tfr_r0 = wmt == 2 ? (int)((k->clamp >> 24) & 1023) : tmin > 0.0f ? (int)floorf(tmin) : 0;
            if ((k->clamp & CLAMP_RV) && rv_keep[1] >= 0 && rv_keep[3] >= 0) {   /* --glyphbatch: its draws' union */
                tfr_c0 = rv_keep[0]; tfr_cols = rv_keep[1] + 1;
                tfr_r0 = rv_keep[2]; tfr_rows = rv_keep[3] + 1;
                if (rv_pm_ok) { memcpy(tfr_pm, rv_pm, sizeof tfr_pm); tfr_pm_on = 1; }   /* and its pages only */
            } else if (k->clamp & CLAMP_RV) tfr_cols = tfr_rows = tfr_c0 = tfr_r0 = 0;   /* (none: all of it) */
            if (tfr_cols <= 0 || tfr_c0 >= tfr_cols) tfr_c0 = 0;
            if (tfr_rows <= 0 || tfr_r0 >= tfr_rows) tfr_r0 = 0;
            if (tfr_cols < 1) tfr_cols = 0;
            if (tfr_rows < 1) tfr_rows = 0;
            tfr_dbg[0] = smin; tfr_dbg[1] = smax; tfr_dbg[2] = tmin; tfr_dbg[3] = tmax;
            tfr_clamp = k->clamp; tfr_n = n;
            static int all = -1;                  /* debug: FF12_TFR_ALL=1 checks the declared size (as before) */
            if (all < 0) all = getenv("FF12_TFR_ALL") != NULL;
            if (all) tfr_cols = tfr_rows = 0;
        }
        ff12_bt_mark(BT_F_TEXA);
        CsTex *nt = NULL;                          /* --cenvn: the env texture from its descriptor */
        if (k->ntex && !(k->ntex & CENV_NTEX_CHECK) && !c3_ov) {
            nt = ct_use(k->ntex - 1, k->texa);
            if (nt && !nt->tex) nt = NULL;
            if (nt) cnt_ct_draw++; else cnt_ct_miss++;
        }
        int mvw = 0, mvh = 0, mvx = 0, mvy = 0;    /* --fmv: the movie's decoded picture instead of its upload */
        BeTex *mvt = ff12_mov_live && !c3_ov && !nt ? mov_tex_for(k->tex0, &mvx, &mvy, &mvw, &mvh) : NULL;
        Rt *tr;
        if (__builtin_expect(b6f_tfcen > 0, 0)) {  /* (--tfcen: the census and its zones) */
            cnt_tfc[0]++; cnt_tfc[1] += nt != NULL; cnt_tfc[2] += mvt != NULL;
            if (c3_ov || nt || mvt) tr = NULL;
            else { GZ_SCOPE(ft_tfr); tfc_path = 3; tr = tex_from_rt(k->tex0, &ox, &oy); cnt_tfc[tfc_path]++; }
        } else
            tr = (c3_ov || nt || mvt) ? NULL : tex_from_rt(k->tex0, &ox, &oy);
        float bw, bh, ascale;
        if (mvt) {                                 /* the game's own sprite, layering and scaling: the picture's texels
                                                      at (mvx, mvy) of the GS texture; alpha 0x80 as uploaded */
            d.tex = mvt; tw = 1 << ((k->tex0 >> 26) & 15); th = 1 << ((k->tex0 >> 30) & 15);
            bw = (float)mvw; bh = (float)mvh; ascale = -129.0f; ox = -mvx; oy = -mvy;
            ff12_mov_draws++;
        } else if (c3_ov) {                               /* --c3: a light mask's snapshot (--c3 2: an atlas) */
            d.tex_rt = c3_ov; bw = (float)c3_ovw; bh = (float)c3_ovh; ascale = 128.0f;
            tw = 1 << ((k->tex0 >> 26) & 15); th = 1 << ((k->tex0 >> 30) & 15);
            if (c3_ovfull) { tw = c3_ovw; th = c3_ovh; }
            ox = c3_ox; oy = c3_oy;
        } else if (nt) {
            d.tex = nt->tex; tw = nt->tw; th = nt->th; bw = (float)tw; bh = (float)th; ascale = 255.0f; ox = oy = 0;
            if (ff12_envdiag == 5) { BeTex *hx = ct_half(nt); if (hx) d.tex = hx; }   /* (diagnostic: a half-size copy) */
            eta0 = nt->amin; eta1 = nt->amax;
        } else if (tr) {                                 /* a render target (the one drawn: the back-end copies it) */
            if (ff12_c3 == 2) c3b_miss(k);
            d.tex_rt = tr->be; bw = (float)tr->w; bh = (float)tr->h; ascale = 128.0f;
            if (((k->tex0 >> 20) & 63) == CT24) ascale = -(float)(k->texa & 255) - 1.0f;   /* alpha: TEXA.TA0 */
            tw = 1 << ((k->tex0 >> 26) & 15); th = 1 << ((k->tex0 >> 30) & 15);
        } else {
            {   /* debug: FF12_TEXDUMP=<frame>:<tbp hex>:<psm>:<file.pgm>: a CLUT texture's indices as drawn, once */
                static long long from = -2;
                static uint32_t tb;
                static int tpsm;
                static char path[256];
                if (from == -2) {
                    const char *e = getenv("FF12_TEXDUMP");
                    from = -1;
                    if (e && sscanf(e, "%lld:%x:%d:%255s", &from, &tb, &tpsm, path) != 4) from = -1;
                }
                int tp = (int)((k->tex0 >> 20) & 63);
                if (from >= 0 && (long long)hle_frame >= from && (uint32_t)(k->tex0 & 0x3FFF) == tb && tp == tpsm && (tp == T4 || tp == T8)) {
                    int w = 1 << ((k->tex0 >> 26) & 15), h = 1 << ((k->tex0 >> 30) & 15);
                    uint8_t *ix = malloc((size_t)w * h);
                    FILE *f = fopen(path, "wb");
                    if (ix && f) {
                        gs_mem_need(tb, (uint32_t)((k->tex0 >> 14) & 63), tp, 0, 0, w, h);
                        gs_decode_index(tp, tb, (uint32_t)((k->tex0 >> 14) & 63), 0, 0, w, h, ix, w);
                        if (tp == T4) for (int i = 0; i < w * h; i++) ix[i] = (uint8_t)(ix[i] * 17);
                        fprintf(f, "P5\n%d %d\n255\n", w, h);
                        fwrite(ix, 1, (size_t)w * h, f);
                        LOG("texture dump: TEX0 %llx at frame %llu -> %s\n", (unsigned long long)k->tex0,
                            (unsigned long long)hle_frame, path);
                    }
                    if (f) fclose(f);
                    free(ix);
                    from = -1;
                }
            }
            ff12_bt_mark(BT_F_TEXRT);
            d.tex = NULL;
            int b2ox = 0, b2oy = 0, b2bw = 0, b2bh = 0;
            if (gs_b2t_ndef) {                     /* --b2tex: a T8 / T4 texture of deferred transfers' data */
                int tps = (int)((k->tex0 >> 20) & 63);
                if (tps == T8 || tps == T4) d.tex = b2t_tex(k->tex0, &tw, &th, &b2ox, &b2oy, &b2bw, &b2bh);
            }
            uint64_t bt_tg0 = ff12_bt_in ? ff12_bt_now() : 0;
            if (__builtin_expect(b6f_tfcen > 0, 0)) {   /* (--tfcen: tex_get by outcome) */
                if (d.tex) cnt_tfc[19]++;
                else {
                    GZ_SCOPE(ft_tget);
                    uint64_t mh = cnt_tgm[1];
                    d.tex = tex_get(k->tex0, k->texa, &tw, &th);
                    cnt_tfc[21]++;
                    if (cnt_tgm[1] != mh && b1a_tgmemo == 1) cnt_tfc[9]++;
                    else {
                        static const char *const hn[8] = {"hit", "hit-pages", "ctag", "pool", "lazyrd", "pages", "pages-part", "whole"};
                        int i = 0;
                        while (i < 8 && strcmp(tl_how, hn[i])) i++;
                        cnt_tfc[10 + i]++;
                    }
                }
            }
            if (!d.tex) d.tex = tex_get(k->tex0, k->texa, &tw, &th);
            if (ff12_bt_in) {                      /* (--bt: the slow lookups, by how they went) */
                uint64_t dt = ff12_bt_now() - bt_tg0;
                extern void ff12_bt_slow(uint64_t tex0, uint64_t us, const char *how);
                if (dt >= 50) ff12_bt_slow(k->tex0, dt, tl_how);
            }
            ff12_bt_mark(BT_F_TEXGET);
            {   /* debug: FF12_TEXLOG=<frame>[:<n frames>]: every CLUT-texture batch and how its texture was found */
                static long long tlf = -2, tln = 1;
                if (tlf == -2) { const char *ev = getenv("FF12_TEXLOG"); tlf = -1; if (ev) { tlf = atoll(ev); const char *c = strchr(ev, ':'); if (c) tln = atoll(c + 1); } }
                int tps = (int)((k->tex0 >> 20) & 63);
                if (tlf >= 0 && (long long)hle_frame >= tlf && (long long)hle_frame < tlf + tln && (tps == T4 || tps == T8))
                    LOG("TEXLOG f%llu: TEX0 %016llx CLAMP %llx box %.0f,%.0f-%.0f,%.0f s %g..%g t %g..%g cols %d..%d rows %d..%d: %s (%d pages) tex %p\n",
                        (unsigned long long)hle_frame, (unsigned long long)k->tex0, (unsigned long long)k->clamp,
                        bb_x0, bb_y0, bb_x1, bb_y1, (double)tfr_dbg[0], (double)tfr_dbg[1], (double)tfr_dbg[2], (double)tfr_dbg[3],
                        tfr_c0, tfr_cols, tfr_r0, tfr_rows, tl_how, tl_npg, (void *)d.tex);
            }
#ifndef HLE_VITA
            if (tc_on() && (long long)hle_frame >= tc_from && (long long)hle_frame < tc_from + tc_n && d.tex) {
                int tps = (int)((k->tex0 >> 20) & 63);
                TcSh *c = (tps == T4 || tps == T8) ? tc_find(d.tex, 0) : NULL;
                if (c && c->px && c->bpp == 1) {
                    uint32_t tb = (uint32_t)(k->tex0 & 0x3FFF), tbw_ = (uint32_t)((k->tex0 >> 14) & 63);
                    int x0 = tfr_c0, y0 = tfr_r0, x1 = tfr_cols > 0 ? tfr_cols : tw, y1 = tfr_rows > 0 ? tfr_rows : th;
                    if (x1 > c->w) x1 = c->w;
                    if (y1 > c->h) y1 = c->h;
                    if (x1 > x0 && y1 > y0) {
                        static uint8_t *ix;
                        static size_t ixn;
                        size_t nn = (size_t)(x1 - x0) * (y1 - y0);
                        if (nn > ixn) { free(ix); ix = malloc(nn); ixn = ix ? nn : 0; }
                        if (ix) {
                            gs_mem_need(tb, tbw_, tps, x0, y0, x1 - x0, y1 - y0);
                            gs_decode_index(tps, tb, tbw_, x0, y0, x1 - x0, y1 - y0, ix, x1 - x0);
                            /* --glyphbatch: the batch's draws sample only the pages of tfr_pm (each draw clamped to
                               its own rectangle); the union's other pages are not decoded and not drawn from: their
                               differences are counted apart (tc_unsampled), not as stale texels */
                            int ppw_, pph_, bad = 0, fx = -1, fy = -1;
                            psm_page(tps, &ppw_, &pph_);
                            const int pgx_ = (tw + ppw_ - 1) / ppw_;
                            static uint64_t tc_unsampled, tc_unsampled_b;
                            int nun = 0;
                            for (int yy = y0; yy < y1; yy++)
                                for (int xx = x0; xx < x1; xx++)
                                    if (ix[(size_t)(yy - y0) * (x1 - x0) + (xx - x0)] != c->px[(size_t)yy * c->w + xx]) {
                                        if (!tfr_pg(yy / pph_ * pgx_ + xx / ppw_)) { nun++; continue; }
                                        if (!bad++) { fx = xx; fy = yy; }
                                    }
                            if (nun) {
                                tc_unsampled += (uint64_t)nun; tc_unsampled_b++;
                                if (tc_unsampled_b <= 3 || tc_unsampled_b % 50 == 0)
                                    LOG("TEXCHECK-UNSAMPLED f%llu: TEX0 %09llx: %d texels differ in pages no draw of the batch samples (--glyphbatch: not decoded, not drawn; %llu in %llu batches so far)\n",
                                        (unsigned long long)hle_frame, (unsigned long long)(k->tex0 & 0x3FFFFFFFFull), nun,
                                        (unsigned long long)tc_unsampled, (unsigned long long)tc_unsampled_b);
                            }
                            static int lim = 400;
                            if (bad && lim > 0) {
                                lim--;
                                int pi = -1;
                                for (int q = 0; q < pool_n; q++) if (pool[q].live && pool[q].tex == d.tex) { pi = q; break; }
                                LOG("TEXCHECK f%llu: TEX0 %09llx rect %d,%d-%d,%d: %d texels differ (first %d,%d), found by %s; pool entry %d named at line %d frame %llu cid %016llx refs %d\n",
                                    (unsigned long long)hle_frame, (unsigned long long)(k->tex0 & 0x3FFFFFFFFull), x0, y0, x1, y1, bad, fx, fy,
                                    tl_how, pi, pi >= 0 ? pool[pi].nm_line : 0, pi >= 0 ? pool[pi].nm_frame : 0ull,
                                    pi >= 0 ? (unsigned long long)pool[pi].cid : 0ull, pi >= 0 ? pool[pi].refs : 0);
                            }
                        }
                    }
                }
            }
#endif
            bw = (float)tw; bh = (float)th; ascale = 255.0f; ox = oy = 0;
            if (b2bw) { bw = (float)b2bw; bh = (float)b2bh; ox = b2ox; oy = b2oy; }   /* (--b2tex: a part's texture) */
        }
        if (gs_dofchk > 0 && gs_dofchk_live && !c3_ov && !nt) {   /* (--dofrt check: the texels it samples) */
            int cw = 1 << ((k->tex0 >> 26) & 15), ch = 1 << ((k->tex0 >> 30) & 15);
            if (cw > 1024) cw = 1024;
            if (ch > 1024) ch = 1024;
            if (tfr_cols > 0 && tfr_cols < cw) cw = tfr_cols;
            if (tfr_rows > 0 && tfr_rows < ch) ch = tfr_rows;
            gs_dofchk_rect(2, native ? "texture (native batch)" : "texture", (uint32_t)(k->tex0 & 0x3FFF),
                           (uint32_t)((k->tex0 >> 14) & 63), (int)((k->tex0 >> 20) & 63), tfr_c0, tfr_r0, cw - tfr_c0,
                           ch - tfr_r0);
        }
        b2_tfr[0] = tfr_c0; b2_tfr[1] = tfr_cols; b2_tfr[2] = tfr_r0; b2_tfr[3] = tfr_rows;   /* (B2's fast flush) */
        tfr_cols = tfr_rows = 0;
        tfr_c0 = tfr_r0 = 0;
        tfr_pm_on = 0;
        ff12_bt_mark(BT_F_TEXP);
        int tpsm = (int)((k->tex0 >> 20) & 63);
        int palon = !tr && !nt && (tpsm == T8 || tpsm == T8H || tpsm == T4 || tpsm == T4HL || tpsm == T4HH);
        if (nt && nt->pal) { d.pal = nt->pal; palon = 1; }   /* (--cenvn: its own palette) */
        else if (palon && fu2) {                   /* --mflush 128: the batch's two rows of the atlas (BeFu2) */
            ca_upload();
            d.pal = ca_tex;
        } else if (palon && atl) {                 /* --clutatlas: each vertex's row of the atlas */
            ca_upload();
            d.pal = ca_tex;
        } else if (palon) {                        /* the palette as the GS looks it up now (the batch's CLUT) */
            int ppsm = (tpsm == T4 || tpsm == T4HL || tpsm == T4HH) ? T4 : T8;
            int off = ppsm == T4 ? (int)((k->tex0 >> 56) & 31) * 16 : 0;   /* CSA: a 4-bit texture's slice */
            if (pal_ver != gs_clut_ver || pal_texa != k->texa || pal_psm != ppsm || pal_off != off) {
                uint32_t pal[256];
                pal_cur = pal_tex;
                if (b4m_palcache > 0 && !gcl_n) {
                    uint64_t nk = tag_mix((uint64_t)ppsm << 8 | (uint64_t)off, k->texa);
                    for (int s = off >> 4, e = (off + (ppsm == T4 ? 16 : 256) - 1) >> 4; s <= e && nk; s++)
                        nk = gs_clut_sname[s] ? tag_mix(nk, gs_clut_sname[s]) : 0;
                    if (nk) {
                        const int np = b4m_palcache > PC_N ? PC_N : b4m_palcache;
                        int sl = -1;
                        for (int i = 0; i < np; i++) if (pc_slot[i].tex && pc_slot[i].key == nk) { sl = i; break; }
                        if (pc_check < 0) pc_check = getenv("FF12_PALCACHE_CHECK") != NULL;
                        if (sl >= 0 && !pc_check) { cnt_pc[0]++; pal_cur = pc_slot[sl].tex; goto pal_have; }
                        if (sl >= 0) {             /* (check: converted and compared with the slot's copy) */
                            gs_clut_off = off;
                            gs_clut_rgba(ppsm, k->texa, pal);
                            gs_clut_off = 0;
                            cnt_pc[0]++;
                            if (!pc_slot[sl].cpu || memcmp(pal, pc_slot[sl].cpu, (ppsm == T4 ? 16 : 256) * sizeof pal[0])) {   /* (a T4 texture samples entries 0-15: the others are not in the name) */
                                if (cnt_pc[3]++ < 10) LOG("PALCACHE MISMATCH f%llu: slot %d key %016llx\n", (unsigned long long)hle_frame, sl, (unsigned long long)nk);
                            }
                            pal_cur = pc_slot[sl].tex;
                            goto pal_have;
                        }
                        sl = pc_clock++ % np;
                        if (!pc_slot[sl].tex) pc_slot[sl].tex = be_tex_new(256, 1, BE_RGBA8, NULL);
                        if (pc_slot[sl].tex) {
                            gs_clut_off = off;
                            if (b4m_t4pal16 > 0 && ppsm == T4) gs_clut_rgba_n(ppsm, k->texa, pal, 16);
                            else gs_clut_rgba(ppsm, k->texa, pal);
                            gs_clut_off = 0;
                            be_tex_write(pc_slot[sl].tex, 0, 0, 256, 1, pal);
                            if (pc_check) {
                                if (!pc_slot[sl].cpu) pc_slot[sl].cpu = malloc(sizeof pal);
                                if (pc_slot[sl].cpu) memcpy(pc_slot[sl].cpu, pal, sizeof pal);
                            }
                            pc_slot[sl].key = nk;
                            cnt_pc[1]++;
                            pal_cur = pc_slot[sl].tex;
                            goto pal_have;
                        }
                    }
                    cnt_pc[2]++;
                }
                gs_clut_off = off;
                if (b4m_t4pal16 > 0 && ppsm == T4) gs_clut_rgba_n(ppsm, k->texa, pal, 16);   /* (--t4pal16: a T4 texture samples entries 0-15) */
                else gs_clut_rgba(ppsm, k->texa, pal);
                gs_clut_off = 0;
                be_tex_write(pal_tex, 0, 0, 256, 1, pal);
            pal_have:
                pal_ver = gs_clut_ver; pal_texa = k->texa; pal_psm = ppsm; pal_off = off;
            }
            d.pal = pal_cur ? pal_cur : pal_tex;
        }
        d.palon = palon ? 1.0f : 0.0f;
        if (k->ntex & CENV_NTEX_CHECK) ct_check(k->tex0, k->texa, (k->ntex & ~CENV_NTEX_CHECK) - 1);   /* (--cenvn 2) */
        if (nt) palon = 0;                         /* (no --gpureint entries from targets: its palette is its own) */
        if (palon && gcl_n && pidx_tex && !atl && !fu2) {  /* --gpureint: entries from a target (or the snapshot) */
            int ppsm = (tpsm == T4 || tpsm == T4HL || tpsm == T4HH) ? T4 : T8;
            int off = ppsm == T4 ? (int)((k->tex0 >> 56) & 31) * 16 : 0;
            int ne = ppsm == T4 ? 16 : 256, any = 0;
            for (int i = 0; i < ne && !any; i++) any = gcl_on[(off + i) & 255];
            if (any && gcl_src == d.rt) gcl_to_snap();   /* never sample the target being drawn */
            if (any && gcl_n) {
                if (pidx_gen != gcl_gen || pidx_off != off || pidx_n != ne) {
                    static uint32_t pi[256];
                    memset(pi, 0, sizeof pi);
                    for (int i = 0; i < ne; i++) {
                        int e = (off + i) & 255;
                        if (!gcl_on[e]) continue;
                        uint32_t x = (uint32_t)gcl_x[e], y = (uint32_t)gcl_y[e];
                        pi[i] = (x & 255) | ((x >> 8) & 15) << 8 | ((y >> 8) & 15) << 12 | (y & 255) << 16 | 0xFF000000u;
                    }
                    be_tex_write(pidx_tex, 0, 0, 256, 1, pi);
                    pidx_gen = gcl_gen; pidx_off = off; pidx_n = ne;
                }
                d.palon = 2.0f;
                d.pidx = pidx_tex;
                d.pal_rt = gcl_src;
                d.prtsz[0] = (float)(gcl_rt ? gcl_rt->w : 16); d.prtsz[1] = (float)(gcl_rt ? gcl_rt->h : 16);
                cnt_gcl_draws++;
            }
        }
        d.tsize[0] = (float)tw; d.tsize[1] = (float)th; d.tsize[2] = bw; d.tsize[3] = bh;
        d.toff[0] = (float)ox; d.toff[1] = (float)oy; d.toff[2] = ascale; d.toff[3] = 1.0f;
        int wms = (int)(k->clamp & 3), wmt = (int)((k->clamp >> 2) & 3);
        d.mode[0] = (float)((k->tex0 >> 35) & 3); d.mode[1] = (float)((k->tex0 >> 34) & 1);
        d.mode[2] = (k->prim_bits & 256) ? 1.0f : 0.0f; d.mode[3] = (float)(wms + 4 * wmt);
        d.mip = nt && ff12_envmip > 0 && wms != 3 && wmt != 3 && d.tex == nt->tex;   /* (--envmip; not --envdiag 5's) */
        d.clampr[0] = (float)((k->clamp >> 4) & 1023); d.clampr[1] = (float)((k->clamp >> 14) & 1023);
        d.clampr[2] = (float)((k->clamp >> 24) & 1023); d.clampr[3] = (float)((k->clamp >> 34) & 1023);
        if (k->clamp & CLAMP_RV) { d.rv = 1; cnt_rv_batches++; }   /* --glyphbatch: the rectangles in the vertices */
        if (k->kpad) {                             /* --texfilt: TEX1's filter (the class in the key) */
            d.filt = (k->kpad & TF_LIN) != 0 || tf_pol;
            if (d.rv) d.filt = 2;                  /* (a glyph batch: each draw's class in its vertices) */
            if (d.filt && atl && ca_one >= 0) d.prow = ca_one + 1;   /* (one atlas row: the back-end's P8 view) */
            else if (d.filt && atl && tfrows_on() && tr_bn >= 2) {   /* (--tfrows: a P8 view per row) */
                if (tr_bn <= (pf_rows4 ? 4 : ff12_tfrows)) { d.nprow = tr_bn; memcpy(d.prows, tr_brows, sizeof d.prows); cnt_tr_multi++; }
                else {
                    cnt_tr_over++;
#ifndef HLE_VITA
                    static int lg = -1;
                    if (lg < 0) lg = getenv("FF12_TROVLOG") ? 400 : 0;
                    if (lg > 0) { lg--; LOG("TROV f%llu rv %d kpad %x rows %d native %d n %d\n", (unsigned long long)hle_frame, d.rv,
                                            (unsigned)k->kpad, tr_bn, native, native ? nn_i : seq ? n : ni); }
#endif
                }
            }
            if (d.filt && tf_clampx && !d.rv && !nt && !d.tex_rt) {   /* (not widened: the taps kept to the point extent) */
                int m = (int)d.mode[3], ms = m & 3, mt = (m >> 2) & 3;
                if (ms < 2 && b2_tfr[1] > 0) { ms = 2; d.clampr[0] = (float)b2_tfr[0]; d.clampr[1] = (float)(b2_tfr[1] - 1); }
                if (mt < 2 && b2_tfr[3] > 0) { mt = 2; d.clampr[2] = (float)b2_tfr[2]; d.clampr[3] = (float)(b2_tfr[3] - 1); }
                d.mode[3] = (float)(ms + 4 * mt);
                tf_clamped++;
            }
            tf_polish += (uint64_t)tf_pol;
            if (d.filt) {                          /* (why a back-end may need the 4 taps: the stats' reasons) */
                int ws = wms, wt = wmt, rep = ws == 0 || wt == 0;
                int rown = rep && (d.tex_rt || d.rv || d.toff[0] != 0.0f || d.toff[1] != 0.0f || d.tsize[0] != d.tsize[2] ||
                                   d.tsize[1] != d.tsize[3]);
                {   /* (debug: host FF12_TFTAPLOG=<frame>: the batches that need the taps, from that frame) */
                    static long long tl = -2;
                    static int lim = 60, lall;
                    if (tl == -2) { const char *e = getenv("FF12_TFTAPLOG"); tl = e ? atoll(e) : -1;
                                    e = getenv("FF12_TFTAPLIM"); if (e) { lim = atoi(e); lall = 1; } }
                    int why = d.atl ? (d.prow ? 6 : 0) : d.palon > 1.5f ? 1 : (ws == 3 || wt == 3) ? 2 : rown ? 3 : 9;
                    float area = native ? 1e9f : (bb_x1 - bb_x0) * (bb_y1 - bb_y0);
                    if (tl >= 0 && (long long)hle_frame >= tl && why <= 3 && lim > 0 && (area > 4000.0f || lall)) {
                        lim--;
                        LOG("TFTAP f%llu why %d native %d kind %d TEX0 %016llx CLAMP %llx prim %x tw %.0f th %.0f box %.1f,%.1f-%.1f,%.1f "
                            "st %.3f..%.3f %.3f..%.3f n %d\n", (unsigned long long)hle_frame, why, native, nkind,
                            (unsigned long long)k->tex0, (unsigned long long)k->clamp, k->prim_bits, d.tsize[0], d.tsize[1],
                            bb_x0, bb_y0, bb_x1, bb_y1, tfr_dbg[0], tfr_dbg[1], tfr_dbg[2], tfr_dbg[3], native ? nn_i : seq ? n : ni);
                    }
                }
                tf_why[d.atl ? (d.prow ? 6 : 0) : d.palon > 1.5f ? 1 : (ws == 3 || wt == 3) ? 2 : rown ? 3 : rep ? 4 : 5] +=
                    (uint64_t)(native ? nn_i : seq ? n : ni);
            }
            int src = c3_ov || d.tex_rt ? 1 : nt ? 2 : d.tex ? 0 : 3, ci = native ? nn_i : seq ? n : ni;
            tf_b[d.filt][src]++; tf_i[d.filt][src] += (uint64_t)ci;   /* ([2]: glyph batches, the class per vertex) */
        }
    } else {
        d.toff[2] = 255.0f;
    }
    FZ_NEXT(fz, fl_state);
    /* alpha test: KEEP discards; FB_ONLY / RGB_ONLY / ZB_ONLY: a second pass of the failing pixels, depth (or colour)
       untouched; RGB_ONLY keeps the destination alpha too */
    int ate = (int)(k->test & 1);
    d.atest[0] = ate ? 1.0f : 0.0f; d.atest[1] = (float)((k->test >> 1) & 7); d.atest[2] = (float)((k->test >> 4) & 255);
    d.pass2 = key_pass2(k);
    if (d.pass2) {                                 /* --onepass 1 */
        int op = key_onepass(k, d.pass2);
        if (op == 1 && d.pass2 == 2 && d.zwrite) cnt_onepass_approx++;   /* (--onepass 2) */
        if (op == 1) { d.pass2 = 0; d.atest[0] = 0.0f; }
        else if (op == 2) d.pass2 = 0;
        else if (op == 4) {                        /* --twopass 2, ATST NEVER: the second pass alone, no test */
            if (d.pass2 == 1) d.cmask = 0;
            else { d.zwrite = 0; if (d.pass2 == 3) d.cmask &= 7; }
            d.pass2 = 0; d.atest[0] = 0.0f;
        }
        else if (op == 3) d.onepass = 1;
        cnt_onepass[op]++;
        if (!op) cnt_p2[d.pass2 & 3][d.zwrite != 0]++;
        if (!op) p2hist(&d, native ? nkind : 0, nrun, native ? nn_i : seq ? n : ni);
        if (ff12_gpu_twopass & 2) { int none = key_p2_none(k, key_pass2(k)); cnt_tp_none[none && op == none ? none : 0]++; }
    }
    float e_at0 = d.atest[0];                      /* (B2's fast flush: the BeDraw before env_proofs) */
    int e_p2 = d.pass2, e_op = d.onepass;
    if (d.env && ue) env_proofs_runs(&d, k, nrun + 1, eta0, eta1);
    else if (d.env) env_proofs(&d, k, &nun, eta0, eta1, ea0, ea1, ebox);
    else if (native && nkind == 5 && (ff12_cutz & 256)) lit_proofs(&d, k, ue, nrun + 1, &nun, &nlit, eta0, eta1);   /* (--cutz 256) */
    /* the destination alpha test: the back-end reads the target's alpha MSB (the light masks: a silhouette drawn
       only where no other was (DATM 0), then a sprite only over the silhouettes (DATM 1)) */
    if (((k->test >> 14) & 1) && fpsm != CT24) d.date = 1 + (int)((k->test >> 15) & 1);
    if (e4_cap && (ff12_e4rec == 2 || ff12_e4rec == 3) && r && d.zb && !native && !c3x_rt && be_stencil_ok()) {
        if (e4_cap == 3) { d.date = 0; d.sten = 3; }   /* --e4rec 2: E4's passes on the stencil, no clears (ff12_e4rec.h) */
        else { d.sten = e4_cap; d.cmask = 0; d.blend = 0; }
        e4r_gst[7]++;
    } else if (r && d.zb && !native && !c3x_rt && ff12_dstencil != 0 && ff12_gpu_dstencil_on() && be_stencil_ok()) {
        int dc = dst_class(k, fpsm, bv, n);        /* --dstencil (above) */
        if (dc == 3 && !dst_was) dst_st[4]++;      /* (a darken outside a run: DATE as before) */
        else if (dc) {
            if (dc == 1 && !dst_was) { dst_clear(&d, r->w, r->h); dst_st[3]++; }
            dst_run = 1;
            dst_st[dc - 1]++;
            if (dc == 3) { d.date = 0; d.sten = 3; }
            else {
                d.sten = dc;
                if (ff12_dstencil == 2) d.cmask &= 8;
                else { d.cmask = 0; d.blend = 0; }
            }
        }
    }
    /* FBA: the alpha written with its MSB set, i.e. 0x80 or more: the target's 1.0, as alpha FIX 0x80 writes it -
       unless the blend reads the source alpha below 0x80 (then the alpha is written as it was; counted) */
    if (k->fba & 1) {
        int sa = d.blend && (d.bsrc == BF_SRC_ALPHA || d.bsrc == BF_INV_SRC_ALPHA || d.bdst == BF_SRC_ALPHA ||
                             d.bdst == BF_INV_SRC_ALPHA);
        if (d.afix == -1.0f && !sa) d.afix = 128.0f;
        else if (d.afix >= 0.0f && d.afix < 128.0f) {
            static int warned;
            cnt_fba_skip++;
            if (warned++ < 4) LOG("GPU: FBA with ALPHA %llx (FIX below 0x80): the alpha MSB not set\n", (unsigned long long)k->alpha);
        } else if (d.afix < 0.0f) {
            static int warned;
            cnt_fba_skip++;
            if (warned++ < 4) LOG("GPU: FBA with ALPHA %llx (afix %g): the alpha MSB not set\n", (unsigned long long)k->alpha, d.afix);
        }
        cnt_fba++;
    }
    cnt_date += d.date != 0;
#ifndef HLE_VITA
    {   /* the scene trace: the batch's pixels within the scissor (as marked below) */
        int bx0 = native ? sx0 : (int)ceilf(bb_x0 - 0.5f), by0 = native ? sy0 : (int)ceilf(bb_y0 - 0.5f);
        int bx1 = native ? sx1 : (int)ceilf(bb_x1 - 0.5f) - 1, by1 = native ? sy1 : (int)ceilf(bb_y1 - 0.5f) - 1;
        if (bx0 < sx0) bx0 = sx0;
        if (by0 < sy0) by0 = sy0;
        if (bx1 > sx1) bx1 = sx1;
        if (by1 > sy1) by1 = sy1;
        sct_box[0] = bx0; sct_box[1] = by0; sct_box[2] = bx1; sct_box[3] = by1; sct_box_ok = 1;
        sct_kind = native ? "nat" : "gs";
        sct_key(k);
    }
#endif
    if (e4_cap) {                                  /* --e4rec: this BeDraw for E4's passes of this state (ff12_gpu_e4) */
        E4C *c = &e4c[e4_cap & 3];
        c->ok = r && !native && !gcl_hit && !d.tex_rt && !dofx && !c3x_rt && !c3_ov && !nrun && !dof_valid && d.zb &&
                d.depth != DT_ALWAYS && !(k->prim_bits & 16) && !(gs_dofchk > 0 && gs_dofchk_live);
        if (c->ok && memcmp(k, &e4_capk, sizeof *k)) { c->ok = 0; e4r_gst[6]++; }
        else if (!c->ok) e4r_gst[5]++;
        else e4r_gst[4]++;
        c->ev = ff12_gs_ev; c->key = *k; c->d = d; c->r = r; c->raw = e4_capraw;
        e4_cap = 0;
    }
#ifndef HLE_VITA
    if (b2q && native && nkind == 4 && ch0_cen_on() > 0) ch0_cen_state(k, &d, r);   /* (CH0 census) */
#endif
    if (b2q && native) {                           /* B2's fast flush: this BeDraw for the next B2 batch with this key */
        b2c.ok = r && !gcl_hit && !d.tex_rt && d.palon != 2.0f && (!ncpy_live || b2cpy_on());
#ifndef HLE_VITA
        b2c_nok = !r ? 1 : gcl_hit ? 2 : d.tex_rt ? 3 : d.palon == 2.0f ? 4 : ncpy_live ? 5 : 0;
#endif
        b2c.ev = ff12_gs_ev; b2c.key = *k; b2c.d = d; b2c.r = r;
        b2c.d.atest[0] = e_at0; b2c.d.pass2 = e_p2; b2c.d.onepass = e_op; b2c.d.scin = 0;   /* (env_proofs again there) */
        b2c.eta[0] = eta0; b2c.eta[1] = eta1;
        memcpy(b2c.tfr, b2_tfr, sizeof b2c.tfr);
        if (nkind == 4 && charrec_on() && b4m_k4slot > 0) {   /* --k4slot: the same, b2c itself checked and copied once into its slot */
            int ok = r && !gcl_hit && d.palon != 2.0f && (!ncpy_live || b2cpy_on());
            if (k4c_chk) {
                cnt_k4c[4]++;
                cnt_k4c[6] += memcmp(b2c.tfr, k4c_chk->tfr, sizeof b2c.tfr) != 0;
                if (!ok || r != k4c_chk->r || memcmp(&b2c.d, &k4c_chk->d, sizeof b2c.d)) {
                    if (cnt_k4c[5]++ < 10)
                        LOG("CHARREC check f%llu: the kept state differs from the full flush's (ok %d, same target %d)\n",
                            (unsigned long long)hle_frame, ok, r == k4c_chk->r);
                }
                k4c_chk = NULL;
            }
            if (ok) { B2C *sl = k4c_slot(&b2c.key); *sl = b2c; sl->ok = 1; }
        } else if (nkind == 4 && charrec_on()) {   /* --charrec: kept among the last kind-4 states, a target sampled too */
            B2C c = b2c;
            c.ok = r && !gcl_hit && d.palon != 2.0f && (!ncpy_live || b2cpy_on());
            if (k4c_chk) {                         /* (FF12_CHARREC_CHECK: the hit's state against this one) */
                cnt_k4c[4]++;
                cnt_k4c[6] += memcmp(c.tfr, k4c_chk->tfr, sizeof c.tfr) != 0;   /* (another texel range: b2_fast's own test kept it inside) */
                if (!c.ok || c.r != k4c_chk->r || memcmp(&c.d, &k4c_chk->d, sizeof c.d)) {
                    if (cnt_k4c[5]++ < 10)
                        LOG("CHARREC check f%llu: the kept state differs from the full flush's (ok %d, same target %d)\n",
                            (unsigned long long)hle_frame, c.ok, c.r == k4c_chk->r);
                }
                k4c_chk = NULL;
            }
            if (c.ok) k4c_put(&c);
        } else k4c_clear();
        if (nkind == 4 && charrec_on() && (chdirect() & 1)) {   /* (--chdirect 1: kept by key) */
            B2C c = b2c;
            c.ok = r && !gcl_hit && d.palon != 2.0f && (!ncpy_live || b2cpy_on());
            ch_put(&c);
        }
    } else {
        k4c_clear();
        b2c.ok = 0;
#ifndef HLE_VITA
        b2c_nok = native ? 7 : 6;                  /* (6: a GS-model batch, 7: a native one not from B2) */
#endif
    }
    if (__builtin_expect(ff12_bbdbg & 1, 0) && bbh < 0 && !native && bb_on(1) && !dofx && !c3x_rt && !c3_ov && !crun_mid &&
        !crun_rt_ok && !fl_hud && !gcl_hit) {   /* (--bbdbg 1: this state kept) */
        int i = bbc_n < BBC_N ? bbc_n++ : (bbc_nx++ % BBC_N);
        bbc[i].k = *k; bbc[i].d = d; bbc[i].r = r;
        bb_cnt[4]++;
    }
bb_hit:
    if (nrun) { d.nrun = nrun + 1; d.run = run_end; }
    if (ue) { d.runu = fl_ru; if (nkind == 5) d.runl = fl_rl; }
#ifndef HLE_VITA
    if (ff12_b1_on > 0) ff12_b1_flush(native, d.tex_rt != NULL, (int)d.palon, d.pass2, nrun, d.onepass);
#endif
    lz_pre(&d);
    BeNative unx, *pun = &nun;                     /* (--unxlazy: the copies below are taken in the branch that changes them) */
    BeNative2 un2x, *pun2 = &nun2;
    if (!(b4m_unxlazy > 0)) { unx = nun; un2x = nun2; }
    if (c3x_rt && (c3x_dx || c3x_dy)) {            /* --c3 2: into the atlas slot */
        if (native) {                              /* (the window position: clip / w - XYOFFSET) */
            if (ue) for (int q = 0; q <= nrun; q++) { fl_ru[q].xf[0] -= (float)c3x_dx; fl_ru[q].xf[1] -= (float)c3x_dy; }
            if (b4m_unxlazy > 0) { unx = nun; un2x = nun2; }
            unx.xf[0] -= (float)c3x_dx; unx.xf[1] -= (float)c3x_dy; pun = &unx;
            un2x.xf[0] -= (float)c3x_dx; un2x.xf[1] -= (float)c3x_dy; pun2 = &un2x;
        } else for (int i = 0; i < n; i++) {
            float w = atl || d.fog == 3 ? 1.0f : bv[i].w;   /* (--clutatlas: w is the row, W 1; --fog 3: F) */
            bv[i].x += (float)c3x_dx * w; bv[i].y += (float)c3x_dy * w;
        }
    }
    if (ff12_gsp_act || ff12_gpdbg) ff12_gsp_dtag = gsp_btag_now();   /* (--gpuprof: the scenes split by the batch's source) */
    FZ_NEXT(fz, fl_be);
    if (native) {                                  /* clip space: drawn within the scissor */
        if (nkind == 2) { if (bv_placed && nvb2 != nvb2_own) be_draw_batch2(&d, nvb2, nn_v, nib, nn_i, pun2); else be_draw_native2(&d, pun2, nvb2, nn_v, nib, nn_i); }
        else if (nkind == 3) { nev_census(&d, k, pun, (const VtxN *)cs_base, nib32, nn_i); be_draw_native_s(&d, pun, (const VtxN *)cs_base, nn_v, nib32, nn_i); }
        else if (nkind == 5) be_draw_lit_s(&d, pun, &nlit, (const VtxL *)lm_base, nn_v, nib32, nn_i);   /* (--envgpu) */
        else if (nkind == 4) { if (ff12_charrec <= 0 || !(ff12_charrec & 8)) ch2_draw(&d, pun2, nn_c, n_ccs); else chr_n = 0; cnt_cc_flush++; }
        else if (nkind == 6) be_draw_water(&d, pun, &nwat, nvb, nn_v, nib, nn_i);   /* (--wgpu) */
        else if (nkind == 7) be_draw_water2(&d, pun, &nwat, nvb, nn_v, nws, n_ws);   /* (--wg2 1) */
        else if (nkind == 8) be_draw_strip7(&d, pun, nvb, nn_v, nib, nn_i, nss, n_ss);   /* (--sv7 1) */
        else if (nkind == 9) {                     /* (--mflush 16: pass 1's state, the fused blend; one pass, no depth
                                                      write - b78e's TEST NEVER + FB_ONLY) */
            BeDraw df = d;
            df.blend = 1; df.beq = BE_ADD; df.bsrc = BF_ONE; df.bdst = BF_INV_SRC_ALPHA;
            df.atest[0] = 0.0f; df.pass2 = 0; df.onepass = 0; df.zwrite = 0; df.date = 0; df.nrun = 0; df.run = NULL;
            if (fu2) {                             /* (--mflush 128: pass 2's texture, the whole of it - its S T repeat -
                                                      looked up now; its palette row and pass 1's in the atlas) */
                BeFu2 f2;
                memset(&f2, 0, sizeof f2);
                const int st0 = tfr_cols, st1 = tfr_rows, st2 = tfr_c0, st3 = tfr_r0;
                tfr_cols = tfr_rows = tfr_c0 = tfr_r0 = 0;
                int tw2 = 0, th2 = 0;
                f2.tex2 = d.palon > 0.5f && d.pal == ca_tex ? tex_get(fu2_tb, k->texa, &tw2, &th2) : NULL;
                tfr_cols = st0; tfr_rows = st1; tfr_c0 = st2; tfr_r0 = st3;
                f2.row1 = fu2_r1; f2.row2 = fu2_r2;
                f2.tsize2[0] = f2.tsize2[2] = (float)tw2; f2.tsize2[1] = f2.tsize2[3] = (float)th2;
                if (!f2.tex2) cnt_fu2[4]++;
                else if (f2.tex2 && !be_tex_dims_ok(f2.tex2, tw2, th2)) cnt_fu2[6]++;
                if (f2.tex2) be_draw_fuse2(&df, pun, (const VtxF *)(const void *)nvb, nn_v, nib, nn_i, fu_end, n_fu, &f2);
                cnt_fu2[1]++;
            } else
            be_draw_fuse(&df, pun, (const VtxF *)(const void *)nvb, nn_v, nib, nn_i, fu_end, n_fu);
            cnt_fu[1]++;
        }
        else {
            if (e_npc) be_np_hint(e_npc, e_npn);   /* (--npart 1024) */
            if (bv_placed) be_draw_batch(&d, nvb, nn_v, nib, nn_i, pun);
            else be_draw_native(&d, pun, nvb, nn_v, nib, nn_i);
            if (e_npc) be_np_hint(0, 0);
        }
        bb_x0 = bb_y0 = -1e9f;
        bb_x1 = bb_y1 = 1e9f;
        if (c3_ov && c3_bbv) { bb_x0 = c3_bb[0]; bb_y0 = c3_bb[1]; bb_x1 = c3_bb[2]; bb_y1 = c3_bb[3]; }   /* (--c3) */
    } else {
        int fxm = dofx && ff12_dofrt == 2 ? 0 : fxm_on() > 0 ? fxm_try(&d, k, r, bv, n, seq ? NULL : bi, seq ? n : ni, sx0, sy0, sx1, sy1) : 0;
        if (dofx && ff12_dofrt == 2 && dof2_draw(&d, k, dofx, bv, n, seq ? NULL : bi, seq ? n : ni, sx0, sy0, sx1, sy1,
                                                 r ? r->w : 0, r ? r->h : 0))
            fxm = 1;                               /* --dofrt 2: the composite drawn as one quad */
        if (fxm == 1) ;                            /* --fxmemo: drawn back from the kept copy */
        else if (fl_hud && ff12_hudcut == 4) ;     /* (--hudcut 4: no back-end draw; the placed room kept) */
        else if (pt_skipdraw(k)) ;                 /* (--ptskip 1 / 2 / 4: debug bound) */
        else if (bb_on(2)) { bb_cnt[3]++; bb_report(); }   /* (--bbdbg 2: debug bound) */
        else {
#ifdef HLE_VITA
            ff12_pt_cur = __builtin_expect(ff12_ptdbg | ff12_ptlayer, 0) && pt_class(k);   /* (batch 8 FX3: the back-end's
                                                      particle class draws) */
            ff12_fb_cur = __builtin_expect(ff12_fblean, 0) && fb_class(k);   /* (batch 10 GL1b: the full-screen feedback
                                                      class's candidates; the back-end checks the rest) */
#endif
#ifndef HLE_VITA
            {   /* (debug, batch 10 GL1b: FF12_FBDUMP=N - the vertices of the first N --fblean class draws) */
                static int fbd = -1;
                if (fbd < 0) { const char *e = getenv("FF12_FBDUMP"); fbd = e ? atoi(e) : 0; }
                if (fbd > 0 && fb_class(k)) {
                    fbd--;
                    LOG("FBDUMP f%llu n %d ni %d seq %d mode %g %g %g %g tsize %g %g %g %g toff %g %g %g %g\n", (unsigned long long)hle_frame,
                        n, ni, seq, d.mode[0], d.mode[1], d.mode[2], d.mode[3], d.tsize[0], d.tsize[1], d.tsize[2], d.tsize[3],
                        d.toff[0], d.toff[1], d.toff[2], d.toff[3]);
                    for (int i = 0; i < n; i++)
                        LOG("FBDUMP  v%d %.2f %.2f %.4f c %d %d %d %d st %.4f %.4f %.4f w %.4f\n", i, bv[i].x, bv[i].y, bv[i].z,
                            bv[i].c[0], bv[i].c[1], bv[i].c[2], bv[i].c[3], bv[i].s, bv[i].t, bv[i].q, bv[i].w);
                    if (!seq) for (int i = 0; i + 2 < ni; i += 3) LOG("FBDUMP  t %d %d %d\n", bi[i], bi[i + 1], bi[i + 2]);
                }
            }
#endif
#ifndef HLE_VITA
            if (crun_cen_on) { crun_cen_d = d; crun_cen_ok = 1; }   /* (host census FF12_CRUNCEN: the run's draw) */
#endif
            if (crun_room) be_draw_run(&d, bv, n, bi, ni);   /* (--uinat2 bit 6: a run inside the claimed room) */
            else if (bv_placed && !msv_hold) be_draw_batch(&d, bv, n, seq ? NULL : bi, seq ? n : ni, NULL);
            else if (seq) be_draw(&d, bv, n);
            else be_draw_i(&d, bv, n, bi, ni);
#ifdef HLE_VITA
            ff12_pt_cur = 0;
            ff12_fb_cur = 0;
#endif
        }
        if (fxm >= 2) fxm_after(fxm, r);
    }
    ff12_gsp_dtag = 0xFFFFu;
    FZ_NEXT(fz, fl_mark);
    if (bv_placed && !crun_mid && !(fl_hud && ff12_hudcut == 4) && !(msv_hold && !native) && !(!native && (pt_skipdraw(k) || bb_on(2)))) batch_mem();   /* the back-end has that room
                                                      now: the next batch's (--msvown: a GS batch from bv_own left it) */
#ifdef HLE_VITA
    if (msv_hold && !native) ff12_msv_cnt[1]++;
#endif
    if (!crun_mid) msv_pick(k);                    /* (--msvown: for a batch that goes on with this key) */
    {
        int nr = 1;
        if ((d.pass2 || d.runu) && nrun) { nr = 0; for (int q = 0; q <= nrun; q++) nr += run_end[q] > (q ? run_end[q - 1] : 0); }
        fr_draws += (uint64_t)(nr * (d.pass2 && !d.onepass ? 2 : 1));
        if (ff12_gsp_on) gsp_flushed(why, (uint64_t)(nr * (d.pass2 && !d.onepass ? 2 : 1)), (uint64_t)(native ? nn_v : n));
    }
    rt_serial++;
    {   /* debug: FF12_PROBE=<frame>:<x>:<y>: in that frame, the pixel of target 070 after each batch drawn there */
        static int pf = -2, px_, py_;
        if (pf == -2) { const char *e = getenv("FF12_PROBE"); pf = -1; if (e) sscanf(e, "%d:%d:%d", &pf, &px_, &py_); }
        if (pf >= 0 && hle_frame == (uint64_t)pf && fbp == 0x70 && r) {
            uint32_t c;
            lz_flush(r->be);
            be_rt_read(r->be, px_, py_, 1, 1, &c);
            LOG("PROBE f%llu after %d verts TEX0 %llx ALPHA %llx TEST %llx FRAME %llx: %08x (from rt %d, palon %g, "
                "clut ver %u [10] %08x, mode %g %g %g %g, toff %g %g %g, afix %g)\n", (unsigned long long)hle_frame,
                n, (unsigned long long)k->tex0, (unsigned long long)k->alpha, (unsigned long long)k->test,
                (unsigned long long)k->frame, c, d.tex_rt != NULL, d.palon, gs_clut_ver, gs_clut[10], d.mode[0],
                d.mode[1], d.mode[2], d.mode[3], d.toff[0], d.toff[1], d.toff[2], d.afix);
        }
    }
    if (r) cur_rt_for_pages = r;   /* memory lacks this drawing now: the pages under the primitives, inside the scissor */
    /* the pixels whose centres (x + 0.5) the box covers: a sprite to y = 224 ends at row 223, and the page below it
       (where FF12 keeps CLUTs) stays memory's */
    int mx0 = 0, my0 = 0, mx1 = -1, my1 = -1;
    if (nrun) mk_begin();                          /* (runs: their pages set once each, mk_end) */
    const int ch_mk = native && nkind == 4 && !nrun && (chdirect() & 8);   /* (--chdirect 8, CH2d) */
    for (int ru = 0; ru <= nrun && r; ru++) {     /* (--c3 2: an atlas has no GS memory) */           /* each run's box (as each was a batch of its own) */
        const float *b = ru < nrun ? run_box[ru] : NULL;
        float b0 = b ? b[0] : bb_x0, b1 = b ? b[1] : bb_y0, b2 = b ? b[2] : bb_x1, b3 = b ? b[3] : bb_y1;
        mx0 = (int)ceilf(b0 - 0.5f); my0 = (int)ceilf(b1 - 0.5f);
        mx1 = (int)ceilf(b2 - 0.5f) - 1; my1 = (int)ceilf(b3 - 0.5f) - 1;
        if (mx0 < sx0) mx0 = sx0;
        if (my0 < sy0) my0 = sy0;
        if (mx0 < 0) mx0 = 0;
        if (my0 < 0) my0 = 0;
        if (mx1 > sx1) mx1 = sx1;
        if (my1 > sy1) my1 = sy1;
        if (mx1 > r->w - 1) mx1 = r->w - 1;
        if (my1 > r->h - 1) my1 = r->h - 1;
        if (mx1 < mx0 || my1 < my0) continue;
        if (dof_valid) {                           /* (--dofrt: a draw into the private target's pages) */
            dof_hit = 0;
            for_pages(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1, dof_acc);
            if (dof_hit) dof_invalidate(3);
        }
        if (gs_dofchk > 0 && gs_dofchk_live)       /* (--dofrt check) */
            gs_dofchk_rect(3, "draw", fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1);
        if (nrun) for_pages(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1, mk_note);
        else if (ch_mk && ff12_mkdefer > 0 && !ff12_rbd_live && !dof_valid && gs_dofchk <= 0) {   /* --chdirect 8 (CH2d): a
                                                      character batch's pages as B2's fast flush marks them (--mkdefer:
                                                      pending, joined with the same box's) */
            if (mkp.on && !mkp.gs && mkp.rt == (const void *)r && mkp.fbp == fbp && mkp.fbw == fbw && mkp.fpsm == fpsm &&
                mkp.x0 == mx0 && mkp.y0 == my0 && mkp.x1 == mx1 && mkp.y1 == my1) {
                mkp.reps += 1;
                cnt_mkd[1]++;
            } else {
                mk_begin();
                for_pages(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1, mk_note);
                if (mk_idx) {
                    mkp.fbp = fbp; mkp.fbw = fbw; mkp.fpsm = fpsm; mkp.x0 = mx0; mkp.y0 = my0; mkp.x1 = mx1; mkp.y1 = my1;
                    mkp.rt = r; mkp.reps = 1; mkp.gs = 0; mkp.on = 1;
                    cnt_mkd[0]++;
                }
            }
            cnt_ch2[0]++;
        }
        else if (b1a_mkgs > 0 && !ff12_rbd_live && !dof_valid && gs_dofchk <= 0)   /* --mkgs: pending, joined */
            mk_gs_defer(r, fbp, fbw, fpsm, mx0, my0, mx1, my1);
        else mark_gpu_rect(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1);
    }
    if (nrun) mk_end(1);
    if (dofx == 1 && gs_dofchk > 0) {              /* (--dofrt check: the PS2 holds the downsample's pixels here) */
        int x0 = (int)ceilf(bb_x0 - 0.5f), y0 = (int)ceilf(bb_y0 - 0.5f);
        int x1 = (int)ceilf(bb_x1 - 0.5f) - 1, y1 = (int)ceilf(bb_y1 - 0.5f) - 1;
        if (x0 < sx0) x0 = sx0;
        if (y0 < sy0) y0 = sy0;
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > sx1) x1 = sx1;
        if (y1 > sy1) y1 = sy1;
        if (x1 > dof_w - 1) x1 = dof_w - 1;
        if (y1 > RT_H - 1) y1 = RT_H - 1;
        if (x1 >= x0 && y1 >= y0) gs_dofchk_rect(0, "DOF", fbp * 32, fbw, fpsm, x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    }
    {   /* debug: FF12_MARKLOG=<first frame>:<page hex>: the batches that mark that page drawn (30 lines) */
        static int lim = -1;
        static uint64_t from;
        static int pg;
        if (lim < 0) {
            const char *e = getenv("FF12_MARKLOG");
            lim = e ? 30 : 0;
            if (e) { char *q; from = strtoull(e, &q, 0); pg = *q ? (int)strtol(q + 1, NULL, 16) : 0; }
        }
        if (lim > 0 && hle_frame >= from && mx1 >= mx0 && my1 >= my0) {
            int hit = 0, pw, ph;
            psm_page(fpsm, &pw, &ph);
            for (int py = my0 / ph; py <= my1 / ph; py++)
                for (int qx = mx0 / pw; qx <= mx1 / pw; qx++)
                    if ((int)((fbp + (uint32_t)py * (fbw ? fbw : 1) + (uint32_t)qx) & 511) == pg) hit = 1;
            if (hit) {
                lim--;
                LOG("MARKLOG frame %llu: fbp %03x fbw %u %d prims, box %d,%d-%d,%d scissor %d,%d-%d,%d tex0 %016llx\n",
                    (unsigned long long)hle_frame, fbp, fbw, n / 3, mx0, my0, mx1, my1, sx0, sy0, sx1, sy1,
                    (unsigned long long)k->tex0);
            }
        }
    }
    bb_x0 = bb_y0 = 1e9f;
    bb_x1 = bb_y1 = -1e9f;
    sb_on = 0;
    c3x_rt = NULL; c3x_dx = c3x_dy = 0; c3x_full = 0;
    if (dofx == 2) { c3_ov = NULL; c3_ox = c3_oy = 0; }   /* (--dofrt: the composite's texture) */
    stat_batches++;
    stat_tris += (uint64_t)ni / 3;
    cnt_runs_drawn += (uint64_t)nrun;
}

static void key_of(Key *k, uint32_t prim, int ctxt)
{
    memset(k, 0, sizeof *k);
    k->frame = gs_regs.frame[ctxt];
    k->zbuf = gs_regs.zbuf[ctxt];
    k->test = gs_regs.test[ctxt];
    k->alpha = gs_regs.alpha[ctxt];
    k->scissor = gs_regs.scissor[ctxt];
    k->fba = gs_regs.fba[ctxt];
    k->pabe = gs_regs.pabe;
    k->colclamp = gs_regs.colclamp;
    k->prim_bits = prim & (16 | 64 | 256);
    if ((prim & 32) && ff12_fog > 0) {             /* --fog: FGE and FOGCOL */
        k->prim_bits |= 32;
        k->fogc = (uint32_t)gs_regs.fogcol & 0xFFFFFF;   /* (F: the GS path's per vertex - gf_cur; B2 records' fogf) */
    }
    if (prim & 16) {
        k->tex0 = gs_regs.tex0[ctxt];
        k->clamp = gs_regs.clamp[ctxt];
        k->texa = gs_regs.texa;
        k->clut_ver = gs_clut_ver;
        if (ff12_texfilt > 0) k->kpad = ff12_tf_class(gs_regs.tex1[ctxt]);   /* (--texfilt) */
    }
}

/* --keynorm 1: a key without the GS state its draw does not use (ff12_gpu_flush and the shaders do not read it), so
   that a change there does not end the batch: PABE / COLCLAMP (not drawn), FBA's other bits, DATM without DATE; ATST
   AREF AFAIL without ATE; ALPHA without ABE (FIX unless C = FIX); FST without TME; a texture without a CLUT: TEX0's CLUT
   fields and the CLUT's contents; a CLUT texture: CBP CPSM CSM CLD (the CLUT's contents count) and CSA unless 4-bit; TEXA
   for CT32; CLAMP's MINU MAXU (MINV MAXV) unless REGION_CLAMP / REGION_REPEAT. A two-pass alpha test's batch must not
   take primitives that overlap others across a change of its raw key (key_soft: a soft boundary there, as at a CLUT
   load) */
static void key_norm(Key *k)
{
    k->fba &= 1;
    k->pabe = k->colclamp = 0;
    if (!(k->test & (1ull << 14))) k->test &= ~(1ull << 15);
    if (!(k->test & 1)) k->test &= ~0x3FFEull;
    if (!(k->prim_bits & 64)) k->alpha = 0;
    else if (((k->alpha >> 4) & 3) != 2) k->alpha &= 0xFFull;
    if (!(k->prim_bits & 16)) { k->prim_bits &= ~256u; return; }
    static int keep = -1;                          /* (debug: host FF12_CENVN_KEYTBP=1 keeps TBP / the CLUT version) */
    if (keep < 0) { const char *e = getenv("FF12_CENVN_KEYTBP"); keep = e && atoi(e); }
    if (k->ntex && !(k->ntex & CENV_NTEX_CHECK) && !keep) {   /* --cenvn: its own texture and palette, not GS memory's */
        k->tex0 &= ~0x3FFFull;
        k->clut_ver = 0;
    }
    int psm = (int)((k->tex0 >> 20) & 63);
    int pal = psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH, p4 = pal && psm != T8 && psm != T8H;
    k->tex0 &= 0x1FFFFFFFFFull | (p4 ? 31ull << 56 : 0);
    if (!pal) k->clut_ver = 0;
    if (psm == CT32) k->texa = 0;
    if ((k->clamp & 3) < 2) k->clamp &= ~(0xFFFFFull << 4);
    if (((k->clamp >> 2) & 3) < 2) k->clamp &= ~(0xFFFFFull << 24);
}

/* batch 5 U0: ui_kick's runs (ff12_gs.c gs_native_tris sets ff12_gpu_uiz around ff12_gpu_tris while the zone profiles
   are on: --gsprof / --rtprof): sub-zones of uk_gsdraw - uk_cull (ui_culled), uk_key (tris_key), uk_cv (the vertices
   into cv[]), uk_bulk (tris_bulk; its flushes keep their own zones) - and the UIVTX counters: runs, vertices, TME + FST
   runs, runs whose key read their vertices (clamp_inside past its key tests, rv_key_'s CLAMP-axis loop), culled, ADC.
   Off: one test of a flag that stays 0 */
int ff12_gpu_uiz;
static int uz_s[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
static const char *const uz_n[8] = {"uk_cull", "uk_key", "uk_cv", "uk_bulk", "ukk_kc", "ukk_ci", "ukk_rv", "ukk_ca"};   /* (K0: key_cur, clamp_inside, rv_key, ca_key inside uk_key) */
static uint64_t uz_cnt[32];                        /* runs, vertices, TME+FST, read their vertices, culled, ADC, clamp_inside
                                                      read, rv_key read, triangles, runs of the general (put) path;
                                                      [10] rv_cur, [11] ca_cur, [12] keq (no flush for the key), [13] memo-able:
                                                      PRIM, context, kc_seq as the last run's, neither run's key took a vertex-
                                                      or state-dependent form (U2's case) */
static struct { uint32_t prim, seq; int ctxt, plain, ca, rv, row, pl, rd; } uz_last;
static int uz_rd;                                  /* (this run's key read its vertices: 1 clamp_inside, 2 rv_key) */
static inline int uz_in(int z) { return __builtin_expect(ff12_gpu_uiz, 0) ? ff12_gz_enter(&uz_s[z], uz_n[z]) : -1; }
static inline void uz_out(int p) { if (__builtin_expect(p >= 0, 0)) ff12_gz_end(&p); }
/* --keynorm 1: a REGION_CLAMP (CLAMP WMS / WMT 2) the primitive's texels stay within is a CLAMP. The shader clamps
   floor(u) to MINU..MAXU: no change where floor(u) is in there already, and CLAMP's 0..width - 1 holds that range. Only
   for UVs (FST) on a rectangle whose U depends on X alone (V on Y alone): every vertex at one of two X values, the same
   U at each (a sprite, a glyph's strip or triangle). U is then exact at the pixel centres it covers: put() moves the
   vertices by 1/2 - 1/64 pixel, GL samples at px + 1/2, so pixels ceil((4X0 - 1) / 64) .. ceil((4X1 - 1) / 64) - 1
   (X in 1/16 pixel) are covered, and both ends' U must be inside MINU .. MAXU + 1 by 1/64 texel. 1: k changed */
static int clamp_inside(Key *k, const GsVertex *v, int nv, int sprite)
{
    int n = sprite ? 2 : nv, ch = 0;
    if (n < 2 || n > 1024) return 0;
    for (int ax = 0; ax < 2; ax++) {
        if (((k->clamp >> (2 * ax)) & 3) != 2) continue;
        int lo = (int)((k->clamp >> (4 + 20 * ax)) & 1023), hi = (int)((k->clamp >> (14 + 20 * ax)) & 1023);
        int sz = 1 << ((k->tex0 >> (26 + 4 * ax)) & 15);
        if (sz > 1024) sz = 1024;
        if (hi > sz - 1 || lo > hi) return 0;
        if (__builtin_expect(ff12_gpu_uiz, 0)) uz_rd |= 1;   /* (U0) */
        int pa = ax ? v[0].y : v[0].x, pb = pa, ua = ax ? v[0].v : v[0].u, ub = ua, nb = 0;
        for (int i = 1; i < n; i++) {             /* the two positions and their coordinates */
            int pp = ax ? v[i].y : v[i].x, uu = ax ? v[i].v : v[i].u;
            if (pp == pa) { if (uu != ua) return 0; }
            else if (!nb) { pb = pp; ub = uu; nb = 1; }
            else if (pp != pb || uu != ub) return 0;
        }
        if (!nb) return 0;
        if (pb < pa) { int t = pa; pa = pb; pb = t; t = ua; ua = ub; ub = t; }
        int p0 = (4 * pa - 1 + 63 + 64 * 4096) / 64 - 4096, p1 = (4 * pb - 1 + 63 + 64 * 4096) / 64 - 4096 - 1;   /* ceil */
        if (p1 < p0) return 0;
        double va = 4.0 * pa + 31.0, vb = 4.0 * pb + 31.0, du = (ub - ua) / 16.0;
        double c0 = ua / 16.0 + (64.0 * p0 + 32.0 - va) / (vb - va) * du;
        double c1 = ua / 16.0 + (64.0 * p1 + 32.0 - va) / (vb - va) * du;
        double cmin = c0 < c1 ? c0 : c1, cmax = c0 < c1 ? c1 : c0;
        if (cmin < lo + 1.0 / 64.0 || cmax > hi + 1.0 - 1.0 / 64.0) return 0;
        k->clamp = (k->clamp & ~(3ull << (2 * ax)) & ~(0xFFFFFull << (4 + 20 * ax))) | (1ull << (2 * ax));
        ch = 1;
    }
    return ch;
}

/* --glyphbatch 1: the draw's key k (normalised; rawc: its CLAMP before clamp_inside) as a per-vertex rectangle key
   (CLAMP_RV). Either axis REGION_CLAMP still (outside its region), or both CLAMP now and a per-vertex batch of the same
   state queued (it joins). The rectangle: a REGION_CLAMP axis (also one clamp_inside made CLAMP: its texels are inside
   it, so the clamp changes nothing either way) its MIN .. MAX; a CLAMP axis 0 .. size - 1 (the shader's CLAMP), its
   texels for tex_get as the flush measures a CLAMP batch's (the coordinates' extent). Sets rv_cur, rv_pk, rv_ur. */
static int rv_key_(Key *k, uint64_t rawc, const GsVertex *v, int nv, int sprite, int lin);
/* --hudrv 1 (hudnat 2026-11-12, default 0; exact): a UI-family draw (gs_ui_kick: --uinative's packets, with --hudfam the
   battle HUD's) with CLAMP / CLAMP takes the per-vertex rectangle key (0 .. size - 1, the shader's CLAMP; a bilinear
   draw its decoded texels, as a CLAMP draw joining a rectangle batch does) even with no rectangle batch queued, so the
   REGION_CLAMP elements after it join its batch instead of ending it */
int ff12_hudrv = FF12_DEF_HUDRV;
extern int gs_ui_kick;
/* --texfilt: a glyph batch's key carries no filter class (TF_ON alone): each draw's class rides in its vertices
   (MINV's bit 15, the rectangle's values being 10-bit), so text the game samples nearest and icons it samples
   bilinear on the same page stay one batch (device g5: the class in these keys made +2 % flushes). A bilinear draw's
   CLAMP axis gets its decoded texels as the rectangle (its taps never read past them) */
static int rv_key(Key *k, uint64_t rawc, const GsVertex *v, int nv, int sprite)
{
    uint32_t kp = k->kpad;
    if (kp) k->kpad = TF_ON;
    int r = rv_key_(k, rawc, v, nv, sprite, (kp & TF_LIN) != 0);
    if (!r) k->kpad = kp;
    return r;
}
static int rv_key_(Key *k, uint64_t rawc, const GsVertex *v, int nv, int sprite, int lin)
{
    rv_cur = 0;
    if ((k->prim_bits & (16 | 256)) != (16 | 256)) return 0;
    int ws = (int)(k->clamp & 3), wt = (int)((k->clamp >> 2) & 3);
    if (ws == 0 || ws == 3 || wt == 0 || wt == 3) return 0;
    int lw = (int)((k->tex0 >> 26) & 15), lh = (int)((k->tex0 >> 30) & 15);
    if (lw > 10 || lh > 10) return 0;
    extern int gs_hud, ff12_uinrv;
    const int uinrv = ff12_uinrv && gs_hud == 2 && !lin;   /* (--uinat bit 7: a native UI sprite sampled point - CLAMP is the
                                                      rectangle 0 .. size - 1 either way; bilinear ones not: the 4 taps of
                                                      a per-vertex rectangle and the sampler's CLAMP differ, host g12 f1500) */
    if (ws != 2 && wt != 2 && !(ff12_hudrv > 0 && gs_ui_kick) && !uinrv) {   /* CLAMP / CLAMP: only into a queued per-vertex batch
                                                      (--hudrv 1: a UI expander's draw begins one too) */
        if (!bkey_ok || !(bkey.clamp & CLAMP_RV) || !nbv || nnv) return 0;
        Key a = *k;
        a.clamp = bkey.clamp;
        if (bkey.clut_ver == 0xCA7A5000u && rva_on()) {   /* (--glyphbatch 2: ca_key makes it an atlas key next, or the
                                                         key stays apart from the batch's and the batch is drawn) */
            int tp = (int)((a.tex0 >> 20) & 63);
            a.clut_ver = bkey.clut_ver;
            if (tp == T4 || tp == T4HL || tp == T4HH) a.tex0 &= ~(31ull << 56);
            if (!memcmp(&a, &bkey, sizeof a)) cnt_rva_join++;
        }
        if (memcmp(&a, &bkey, sizeof a)) return 0;
        cnt_rv_join++;
    }
    int n = sprite ? 2 : nv;
    for (int ax = 0; ax < 2; ax++) {
        int r = (int)((rawc >> (2 * ax)) & 3);
        if (r == 2) {
            int lo = (int)((rawc >> (4 + 20 * ax)) & 1023), hi = (int)((rawc >> (14 + 20 * ax)) & 1023);
            rv_pk[2 * ax] = (uint16_t)lo; rv_pk[2 * ax + 1] = (uint16_t)hi;
            rv_ur[2 * ax] = lo; rv_ur[2 * ax + 1] = hi;
        } else {                                   /* CLAMP: 0 .. size - 1; texels: the flush's CLAMP extent */
            int sz = 1 << (ax ? lh : lw);
            rv_pk[2 * ax] = 0; rv_pk[2 * ax + 1] = (uint16_t)(sz - 1);
            if (__builtin_expect(ff12_gpu_uiz, 0)) uz_rd |= 2;   /* (U0) */
            float e0 = INFINITY, e1 = -INFINITY;
            for (int i = 0; i < n; i++) { float c = (ax ? v[i].v : v[i].u) / 16.0f; if (c < e0) e0 = c; if (c > e1) e1 = c; }
            int cols = (int)ceilf(e1), c0 = e0 > 0.0f ? (int)floorf(e0) : 0;
            if (cols < 1 || c0 >= cols) { c0 = 0; cols = sz; }
            rv_ur[2 * ax] = c0; rv_ur[2 * ax + 1] = cols - 1;
            if (lin) { rv_pk[2 * ax] = (uint16_t)c0; rv_pk[2 * ax + 1] = (uint16_t)(cols - 1); }   /* (--texfilt) */
        }
    }
    {   /* its texture pages (as tex_get counts them: T4 / T8 / ... page sizes, the grid of the 1024-capped size) */
        int pw, ph;
        psm_page((int)((k->tex0 >> 20) & 63), &pw, &ph);
        int tw = 1 << lw, th = 1 << lh, gx = (tw + pw - 1) / pw, gy = (th + ph - 1) / ph;
        rv_pgx = gx * gy <= 512 ? gx : -1;
        rv_pg[0] = rv_ur[0] / pw; rv_pg[1] = rv_ur[1] / pw; rv_pg[2] = rv_ur[2] / ph; rv_pg[3] = rv_ur[3] / ph;
        if (rv_pg[0] < 0) rv_pg[0] = 0;
        if (rv_pg[2] < 0) rv_pg[2] = 0;
        if (rv_pg[1] >= gx) rv_pg[1] = gx - 1;
        if (rv_pg[3] >= gy) rv_pg[3] = gy - 1;
    }
    k->clamp = CLAMP_RV | 2u | 2u << 2;
    if (lin) rv_pk[2] |= 0x8000u;                  /* (--texfilt: this draw bilinear) */
    rv_cur = 1;
    cnt_rv_draws++;
    return 1;
}

/* the key of the GS state now, rebuilt only when a register in it was written (gs_key_ver), the CLUT changed or the
   PRIM bits / context differ; kc_eq: it equals the batch's key (bkey) (debug: FF12_KEYCACHE=0 builds it every time) */
extern uint32_t gs_key_ver;
static Key kc;
static uint32_t kc_ver, kc_cv, kc_bits;
static int kc_ctxt = -1, kc_eq;
/* --keynorm 1: kc is normalised; kcr the raw key (kc_gen: its rebuilds), bkr the batch's raw key (of its latest draw) */
static Key kcr, bkr;
static uint32_t kc_gen, bkr_gen;
static uint32_t kc_seq;                            /* (batch 2 C4) bumped at every rebuild of kc */
extern int ff12_keyver;                            /* (--keyver, ff12_gs.c) */
static uint64_t kv_chk[2];                         /* --keyver 2: cache hits checked, MISMATCHES */
/* batch 2 lane G: profile zones splitting gsdraw (GS-model draws: gd_key = ff12_gpu_draw's key and flush checks, gd_put =
   its vertices, gd_fl = the flushes it calls) and ev_rk (B2 records: rk_fl = the queued batch drawn first, rk_lit = the
   kind-5 records, rk_c3 = the light-mask checks). Only with the zone profiles on (--gsprof / --rtprof): off, a branch */
static int b2gz_s[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
enum { B2GZ_KEY, B2GZ_PUT, B2GZ_FL, B2GZ_RKFL, B2GZ_RKLIT, B2GZ_RKC3 };
static const char *const b2gz_n[8] = {"gd_key", "gd_put", "gd_fl", "rk_fl", "rk_lit", "rk_c3", "", ""};
static inline int b2gz_in(int z) { return __builtin_expect(ff12_gz_on, 0) ? ff12_gz_enter(&b2gz_s[z], b2gz_n[z]) : -1; }
static inline void b2gz_out(int p) { if (__builtin_expect(p >= 0, 0)) ff12_gz_end(&p); }
static inline void b2gz_to(int z) { if (__builtin_expect(ff12_gz_on, 0)) (void)ff12_gz_enter(&b2gz_s[z], b2gz_n[z]); }   /* (switch: the
                                                      caller's b2gz_out restores the zone before) */
#ifndef HLE_VITA
uint64_t b2g_cen[24];                              /* host census FF12_B2GCEN=1 (batch 2 lane G) */
int b2g_cen_on = -1;
#define B2G_CEN(i) do { if (b2g_cen_on > 0) b2g_cen[i]++; } while (0)
#else
#define B2G_CEN(i) ((void)0)
#endif
static void bk_raw(void) { bkr = kcr; bkr_gen = kc_gen; bk_hud = gs_hud; msv_pick(&bkey); }   /* (with bkey = the draw's
                                                      key; --msvown: the batch's memory) */
/* a draw whose normalised key equals the batch's: where its raw key changed, a two-pass batch gets a soft boundary
   (its later primitives in a new run where they overlap the earlier ones: the order the flush there gave) */
void ff12_gpu_soft_boundary(void);
static void key_soft(void)
{
    if (bkr_gen == kc_gen) return;
    bkr_gen = kc_gen;
    if (!memcmp(&kcr, &bkr, sizeof kcr)) return;
    bkr = kcr;
    if (two_pass_ord(&bkey)) { cnt_ksoft++; ff12_gpu_soft_boundary(); }
}
static void key_cur(Key *k, uint32_t prim, int ctxt)
{
    if (gs_dofchk_ctany && (prim & 16)) {          /* (--dofrt check: a draw with CLUT entries loaded from DOF pixels) */
        uint64_t t0 = gs_regs.tex0[ctxt];
        int tp = (int)((t0 >> 20) & 63), b = (tp == T4 || tp == T4HL || tp == T4HH) ? (int)((t0 >> 56) & 31) * 16 : 0;
        int ne = (tp == T8 || tp == T8H) ? 256 : (tp == T4 || tp == T4HL || tp == T4HH) ? 16 : 0, hit = 0;
        for (int i = 0; i < ne && !hit; i++) hit = gs_dofchk_ctaint[(b + i) & 255];
        if (hit) {
            gs_dofchk_st[9]++;
            static int lim = 20;
            if (lim > 0) {
                lim--;
                LOG("DOFCHK f%llu: READ draw with CLUT entries from DOF pixels: prim %03x TEX0 %016llx FRAME %llx\n",
                    (unsigned long long)hle_frame, prim, (unsigned long long)t0, (unsigned long long)gs_regs.frame[ctxt]);
            }
        }
    }
    if (c3_nseg && !c3_in) c3_before(gs_regs.frame[ctxt], (prim & 16) ? gs_regs.tex0[ctxt] : 0);
    if (ff12_c3 == 2) c3b_note(gs_regs.frame[ctxt]);   /* (--c3 2: a light mask's caster into its atlas slot) */
    static int off = -1;
    if (off < 0) { const char *e = getenv("FF12_KEYCACHE"); off = e && !strcmp(e, "0"); }
    uint32_t bits = prim & (ff12_fog > 0 ? 16 | 32 | 64 | 256 : 16 | 64 | 256);
    if (off || kc_ctxt != ctxt || kc_ver != gs_key_ver || kc_bits != bits || kc_cv != gs_clut_ver) {
        key_of(&kc, prim, ctxt);
        kc_seq++;                                  /* (batch 2 C4: kc's identity) */
        if (keynorm_on()) { kcr = kc; kc_gen++; key_norm(&kc); }
        kc_ctxt = ctxt; kc_ver = gs_key_ver; kc_bits = bits; kc_cv = gs_clut_ver;
        kc_eq = bkey_ok && memcmp(&kc, &bkey, sizeof kc) == 0;
    } else if (ff12_keyver > 1) {                  /* (--keyver 2: the cached key against a fresh one) */
        Key t;
        key_of(&t, prim, ctxt);
        if (keynorm_on()) key_norm(&t);
        kv_chk[0]++;
        if (memcmp(&t, &kc, sizeof t)) {
            kv_chk[1]++;
            static int lim = 20;
            if (lim > 0) { lim--; LOG("KEYVER MISMATCH f%llu: prim %03x ctxt %d: the cached key differs from the registers'\n",
                                      (unsigned long long)hle_frame, prim, ctxt); }
        }
    }
    *k = kc;
}

_Static_assert(Z24 == 49 && Z16 == 50 && Z16S == 58, "ff12_gpu_zf's formats");
static float zf(uint32_t z, int zpsm) { return ff12_gpu_zf(z, zpsm); }

/* the primitive put() makes (put_begin .. put_end): its box (a soft boundary's test), whether the texture extents are
   kept (TME). The batch's memory is only written here (on the Vita it is uncached): box and extents from the values */
static float pb_x0, pb_y0, pb_x1, pb_y1;
static int pb_tme;
/* --fog: the GS path's FGE draws (gpu_draw_, gpu_tris_; not a glyph or palette-atlas batch) carry each vertex's F
   (GsVertex.f: XYZF2's, or the FOG register's for XYZ2) in Vtx.w instead of W = 1 - their batches are drawn with
   BeDraw.fog 3 (the back-end's GS vertex shader with W 1 and F from a_w) */
static int gf_cur;
static int gf_ok(void) { static int ok = -1; if (ok < 0) ok = be_fogw_ok(); return ok; }
static void put(const GsVertex *g, float x, float y, float z, const GsVertex *col, float s, float t, float q, int fst)
{
    bi[nbi++] = (uint16_t)nbv;
    Vtx *o = &bv[nbv++];
    /* the GS samples pixel (x, y) at the integer point and owns a primitive's top and left edges, not the bottom and
       right ones; GL samples at x + 0.5 with its own tie rule. Half a pixel less a bias finer than the GS's 1/16:
       no sample lies exactly on an edge, and an edge on a sample point goes to the primitive below / right of it. */
    x += 0.5f - 1.0f / 64.0f;
    y += 0.5f - 1.0f / 64.0f;
    o->x = x; o->y = y; o->z = z;
    if (x < bb_x0) bb_x0 = x;
    if (x > bb_x1) bb_x1 = x;
    if (y < bb_y0) bb_y0 = y;
    if (y > bb_y1) bb_y1 = y;
    if (x < pb_x0) pb_x0 = x;
    if (x > pb_x1) pb_x1 = x;
    if (y < pb_y0) pb_y0 = y;
    if (y > pb_y1) pb_y1 = y;
    o->c[0] = col->r; o->c[1] = col->g; o->c[2] = col->b; o->c[3] = col->a;
    if (rv_cur) { o->s = s; o->t = t; memcpy(&o->q, rv_pk, 8); }   /* (--glyphbatch: FST, the rectangle) */
    else {
        if (fst) { o->s = s; o->t = t; o->q = 1.0f; }
        else { o->s = s; o->t = t; o->q = q; }
        o->w = ca_cur ? ca_w : gf_cur ? (float)col->f : 1.0f;   /* (--clutatlas: the palette's row; --fog: F, as the colour) */
    }
    if (pb_tme) {                                  /* as ext_add */
        if (!fst) { float qq = q != 0.0f ? q : 1.0f; s = s / qq; t = t / qq; }
        if (s < ex_s0) ex_s0 = s;
        if (t < ex_t0) ex_t0 = t;
        if (s > ex_s1) ex_s1 = s;
        if (t > ex_t1) ex_t1 = t;
    }
    (void)g;
}
/* --putfast 1 (A5, gsfast 8380b92): a sprite's / triangle's vertices without per-vertex float compares (vcmpe + vmrs each on
   the Vita). put_v: put() without the boxes; put_box: the primitive's box from its corners' order (x / 16 + PUT_BIAS keeps
   the integers' order, and is never NaN or -0); put_ext: the texture extents of one corner. The batch box bb_* is updated
   once a primitive; pb_* (read by put_end under sb_on only; nothing between put_begin and put_end changes sb_on) only then */
#define PUT_BIAS (0.5f - 1.0f / 64.0f)
static inline __attribute__((always_inline)) void put_v(float x, float y, float z, const GsVertex *col, float s, float t,
                                                        float q, int fst)
{
    bi[nbi++] = (uint16_t)nbv;
    Vtx *o = &bv[nbv++];
    o->x = x; o->y = y; o->z = z;
    o->c[0] = col->r; o->c[1] = col->g; o->c[2] = col->b; o->c[3] = col->a;
    if (rv_cur) { o->s = s; o->t = t; memcpy(&o->q, rv_pk, 8); }   /* (--glyphbatch: FST, the rectangle) */
    else {
        if (fst) { o->s = s; o->t = t; o->q = 1.0f; }
        else { o->s = s; o->t = t; o->q = q; }
        o->w = ca_cur ? ca_w : gf_cur ? (float)col->f : 1.0f;   /* (--clutatlas: the palette's row; --fog: F, as the colour) */
    }
}
static inline __attribute__((always_inline)) void put_ext(float s, float t, float q, int fst)   /* as put()'s */
{
    if (!fst) { float qq = q != 0.0f ? q : 1.0f; s = s / qq; t = t / qq; }
    if (s < ex_s0) ex_s0 = s;
    if (t < ex_t0) ex_t0 = t;
    if (s > ex_s1) ex_s1 = s;
    if (t > ex_t1) ex_t1 = t;
}
static inline __attribute__((always_inline)) void put_box(float x0, float y0, float x1, float y1)
{
    if (x0 < bb_x0) bb_x0 = x0;
    if (x1 > bb_x1) bb_x1 = x1;
    if (y0 < bb_y0) bb_y0 = y0;
    if (y1 > bb_y1) bb_y1 = y1;
    if (sb_on) {
        if (x0 < pb_x0) pb_x0 = x0;
        if (x1 > pb_x1) pb_x1 = x1;
        if (y0 < pb_y0) pb_y0 = y0;
        if (y1 > pb_y1) pb_y1 = y1;
    }
}
#ifndef HLE_VITA
static int pf_chk = -1;                            /* host debug FF12_MKCHECK=1: --putfast's boxes against the float compares */
static uint64_t pf_n, pf_bad;
#define PF_CHECK(a0, a1, a2, a3, b0, b1, b2, b3) do { \
        if (pf_chk < 0) { const char *e_ = getenv("FF12_MKCHECK"); pf_chk = e_ && atoi(e_) > 0; } \
        if (pf_chk) { pf_n++; pf_bad += !((a0) == (b0) && (a1) == (b1) && (a2) == (b2) && (a3) == (b3)); \
            if (pf_n % 200000 == 0) LOG("MKCHECK putfast: %llu boxes checked, %llu mismatches\n", (unsigned long long)pf_n, (unsigned long long)pf_bad); } \
    } while (0)
#else
#define PF_CHECK(a0, a1, a2, a3, b0, b1, b2, b3) ((void)0)
#endif
static void put_begin(int tme)
{
    pb_x0 = pb_y0 = 1e30f;
    pb_x1 = pb_y1 = -1e30f;
    pb_tme = tme;
}
static void sb_split(void);
/* across a soft boundary the primitive just put may not overlap the primitives before it (else those are drawn first;
   a flush while it was put ended the soft boundary) */
static void put_end(void)
{
    pb_tme = 0;
    if (sb_on && !(pb_x0 > sb_x1 || pb_x1 < sb_x0 || pb_y0 > sb_y1 || pb_y1 < sb_y0)) sb_split();
}

/* debug: FF12_RCLOG=<n>: the first n draws whose key differs from the batch's in CLAMP alone (where, PRIM, CLAMP, UVs) */
static void rc_log(const char *where, const Key *k, uint32_t prim, const GsVertex *v, int nv)
{
    static int lim = -1;
    if (lim < 0) { const char *e = getenv("FF12_RCLOG"); lim = e ? atoi(e) : 0; }
    if (lim <= 0 || !bkey_ok || !(nbv || nnv)) return;
    Key a = *k, b = bkey;
    a.clamp = b.clamp = 0;
    if (memcmp(&a, &b, sizeof a) || k->clamp == bkey.clamp) return;
    lim--;
    char t[256];
    int o = 0;
    for (int i = 0; i < nv && i < 6 && o < 200; i++)
        o += snprintf(t + o, sizeof t - (size_t)o, " (%.2f %.2f uv %.2f %.2f st %g %g q %g)", v[i].x / 16.0, v[i].y / 16.0,
                      v[i].u / 16.0, v[i].v / 16.0, v[i].s, v[i].t, v[i].q);
    LOG("RCLOG f%llu %s: prim %x nv %d CLAMP %llx (batch %llx) TEX0 %llx:%s\n", (unsigned long long)hle_frame, where, prim, nv,
        (unsigned long long)k->clamp, (unsigned long long)bkey.clamp, (unsigned long long)k->tex0, t);
}
static void gpu_draw_(uint32_t prim, int ctxt, const GsVertex *v, int nv);
/* --gsprog (ff12_gsp.h): a draw's numbers for its source's row; the batch's first source (the batches it began) */
/* --gpdbg N (batch 13 lane GP, DEBUG bounds, default 0; vita/ff12_gpu_gxm.c): the batches' first source kept outside
   --gsprog windows too, so the back-end knows a DIRECT-path draw */
int ff12_gpdbg;
static uint16_t gsp_btag;
static int gsp_bopen;
static void gsp_bnote(void) { if (!gsp_bopen && (nbv || nnv)) { gsp_btag = ff12_gsp_tag; gsp_bopen = 1; } }
static uint16_t gsp_btag_now(void) { return gsp_bopen ? gsp_btag : ff12_gsp_tag; }   /* the batch's first source */
static void gsp_flushed(int why, uint64_t draws, uint64_t verts)
{
    if (ff12_gsp_act) {
        GspRow *g = ff12_gsp_row();
        g->fl[why < 24 ? why : 23]++;
        g->fl_all++;
        g->bdraws += draws;
        g = ff12_gsp_row_(gsp_bopen ? gsp_btag : ff12_gsp_tag);
        g->batches++;
        g->bverts += verts;
    }
    gsp_bopen = 0;
}
/* the pixels a GS primitive covers within the scissor: sprites exactly, triangles by their area times the part of
   their box inside, lines by their length, points one each (screen coordinates: x, y with XYOFFSET applied) */
static double gsp_clip_part(float x0, float y0, float x1, float y1, const float *sc, float *box)
{
    float a = (x1 - x0) * (y1 - y0);
    float cx0 = x0 > sc[0] ? x0 : sc[0], cy0 = y0 > sc[1] ? y0 : sc[1], cx1 = x1 < sc[2] ? x1 : sc[2], cy1 = y1 < sc[3] ? y1 : sc[3];
    if (cx1 <= cx0 || cy1 <= cy0) return 0.0;
    if (cx0 < box[0]) box[0] = cx0;
    if (cy0 < box[1]) box[1] = cy0;
    if (cx1 > box[2]) box[2] = cx1;
    if (cy1 > box[3]) box[3] = cy1;
    return a > 0.0f ? (double)((cx1 - cx0) * (cy1 - cy0)) / a : 1.0;
}
static void gsp_scissor(int ctxt, float *sc)
{
    uint64_t s = gs_regs.scissor[ctxt];
    sc[0] = (float)(s & 2047); sc[2] = (float)((s >> 16) & 2047) + 1.0f;
    sc[1] = (float)((s >> 32) & 2047); sc[3] = (float)((s >> 48) & 2047) + 1.0f;
}
/* effects classes from the GS state alone (--gspcls; the effects paths): a draw that samples a frame-sized target (a
   page owned by a target 256 or more wide: the frame buffer or a copy of it); on a frame-sized target (FBW >= 8, CT32
   / CT24): no depth test (ZTE 0 or ZTST ALWAYS): a full-screen layer when one primitive covers 80 % of 512 x 448, else
   UI-like; depth-tested (GEQUAL / GREATER) and no depth write (ZMSK, or the alpha test NEVER with AFAIL FB_ONLY): a
   full-screen layer as above, else blended: a particle (textured or not); the rest: other */
enum { FXC_OTHER, FXC_FB, FXC_PART, FXC_PARTU, FXC_FULL, FXC_UI };
static int fxc_class(uint32_t prim, int ctxt, double px_prim)
{ MK_SYNC();
    uint64_t fr = gs_regs.frame[ctxt], te = gs_regs.test[ctxt], zb = gs_regs.zbuf[ctxt], t0 = gs_regs.tex0[ctxt];
    if (prim & 16) {
        int psm = (int)((t0 >> 20) & 63);
        uint32_t tbp = (uint32_t)(t0 & 0x3FFF);
        if ((psm == CT32 || psm == CT24) && !(tbp & 31) && page_rt[(tbp >> 5) & 511] && rts[page_rt[(tbp >> 5) & 511] - 1].w >= 256)
            return FXC_FB;
    }
    uint32_t fbw = (uint32_t)(fr >> 16) & 63, fpsm = (uint32_t)(fr >> 24) & 63;
    if (fbw < 8 || (fpsm != CT32 && fpsm != CT24)) return FXC_OTHER;
    int full = px_prim >= 0.8 * 512.0 * 448.0;
    uint32_t zte = (uint32_t)(te >> 16) & 1, ztst = (uint32_t)(te >> 17) & 3;
    if (!zte || ztst == 1) return full ? FXC_FULL : FXC_UI;
    int nozw = ((zb >> 32) & 1) || ((te & 1) && ((te >> 1) & 7) == 0 && ((te >> 12) & 3) == 1);
    if (!nozw || ztst < 2) return FXC_OTHER;
    if (full) return FXC_FULL;
    return (prim & 64) ? ((prim & 16) ? FXC_PART : FXC_PARTU) : FXC_OTHER;
}
static void gsp_note(uint32_t prim, int ctxt, uint64_t np, uint64_t nv, double px, const float *box)
{
    if (ff12_gsp_cls) ff12_gsp_setcls(fxc_class(prim, ctxt, np ? px / (double)np : 0.0));
    ff12_gsp_draw(prim, np, nv, px, gs_regs.frame[ctxt], gs_regs.tex0[ctxt], gs_regs.alpha[ctxt], gs_regs.test[ctxt], box);
    gsp_bnote();
}
static void gsp_gs(uint32_t prim, int ctxt, const GsVertex *v, int nv, const uint8_t *adc)
{
    float sc[4], box[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    gsp_scissor(ctxt, sc);
    int type = (int)(prim & 7);
    double px = 0.0;
    uint64_t np = 0;
#define GX(i) ((float)v[i].x / 16.0f)
#define GY(i) ((float)v[i].y / 16.0f)
    if (type == 6) {
        for (int i = 0; i + 1 < nv; i += 2, np++) {
            float x0 = GX(i), x1 = GX(i + 1), y0 = GY(i), y1 = GY(i + 1), t;
            if (x1 < x0) { t = x0; x0 = x1; x1 = t; }
            if (y1 < y0) { t = y0; y0 = y1; y1 = t; }
            px += (double)((x1 - x0) * (y1 - y0)) * gsp_clip_part(x0, y0, x1, y1, sc, box);
        }
    } else if (type >= 3 && type <= 5) {
        int ntri = type == 3 ? nv / 3 : nv - 2;
        for (int t = 0; t < ntri; t++) {
            int ia = type == 3 ? 3 * t : type == 5 ? 0 : t, ib = type == 3 ? 3 * t + 1 : t + 1, ic = ib + 1;
            if (adc && adc[ic]) continue;
            np++;
            float ax = GX(ia), ay = GY(ia), bx = GX(ib), by = GY(ib), cx = GX(ic), cy = GY(ic);
            float x0 = fminf(ax, fminf(bx, cx)), x1 = fmaxf(ax, fmaxf(bx, cx)), y0 = fminf(ay, fminf(by, cy)), y1 = fmaxf(ay, fmaxf(by, cy));
            double a = 0.5 * fabs((double)(bx - ax) * (cy - ay) - (double)(cx - ax) * (by - ay));
            px += a * gsp_clip_part(x0, y0, x1, y1, sc, box);
        }
    } else if (type == 0) {
        for (int i = 0; i < nv; i++, np++) px += gsp_clip_part(GX(i), GY(i), GX(i) + 1.0f, GY(i) + 1.0f, sc, box);
    } else {
        int step = type == 1 ? 2 : 1;
        for (int i = 0; i + 1 < nv; i += step, np++) {
            float x0 = fminf(GX(i), GX(i + 1)), x1 = fmaxf(GX(i), GX(i + 1)) + 1.0f, y0 = fminf(GY(i), GY(i + 1)), y1 = fmaxf(GY(i), GY(i + 1)) + 1.0f;
            px += (double)fmaxf(x1 - x0, y1 - y0) * gsp_clip_part(x0, y0, x1, y1, sc, box);
        }
    }
#undef GX
#undef GY
    gsp_note(prim, ctxt, np, (uint64_t)nv, px, box);
}
/* (--gspath) gsp_gs's triangle runs from their Vtx: x, y less put()'s 1/2 - 1/64 (exact: GS x / 16 + 31/64 in a float) */
static void gsp_vtx(uint32_t prim, int ctxt, const Vtx *v, int nv, const uint8_t *adc)
{
    float sc[4], box[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    gsp_scissor(ctxt, sc);
    int type = (int)(prim & 7);
    double px = 0.0;
    uint64_t np = 0;
#define GX(i) (v[i].x - (0.5f - 1.0f / 64.0f))
#define GY(i) (v[i].y - (0.5f - 1.0f / 64.0f))
    int ntri = type == 3 ? nv / 3 : nv - 2;
    for (int t = 0; t < ntri; t++) {
        int ia = type == 3 ? 3 * t : type == 5 ? 0 : t, ib = type == 3 ? 3 * t + 1 : t + 1, ic = ib + 1;
        if (adc && adc[ic]) continue;
        np++;
        float ax = GX(ia), ay = GY(ia), bx = GX(ib), by = GY(ib), cx = GX(ic), cy = GY(ic);
        float x0 = fminf(ax, fminf(bx, cx)), x1 = fmaxf(ax, fmaxf(bx, cx)), y0 = fminf(ay, fminf(by, cy)), y1 = fmaxf(ay, fmaxf(by, cy));
        double a = 0.5 * fabs((double)(bx - ax) * (cy - ay) - (double)(cx - ax) * (by - ay));
        px += a * gsp_clip_part(x0, y0, x1, y1, sc, box);
    }
#undef GX
#undef GY
    gsp_note(prim, ctxt, np, (uint64_t)nv, px, box);
}
static void gsp_h(uint32_t prim, int ctxt, const GsHVertex *v, int nv)   /* clip space: x / w, y / w less XYOFFSET */
{
    float sc[4], box[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    gsp_scissor(ctxt, sc);
    float ox = (float)(gs_regs.xyoffset[ctxt] & 0xFFFF) / 16.0f, oy = (float)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    int type = (int)(prim & 7), ntri = type == 3 ? nv / 3 : nv - 2;
    double px = 0.0;
    uint64_t np = 0;
    for (int t = 0; t < ntri; t++) {
        int ia = type == 3 ? 3 * t : type == 5 ? 0 : t, ib = type == 3 ? 3 * t + 1 : t + 1, ic = ib + 1;
        if (!(v[ia].w > 0.0f && v[ib].w > 0.0f && v[ic].w > 0.0f)) continue;
        np++;
        float ax = v[ia].x / v[ia].w - ox, ay = v[ia].y / v[ia].w - oy, bx = v[ib].x / v[ib].w - ox, by = v[ib].y / v[ib].w - oy;
        float cx = v[ic].x / v[ic].w - ox, cy = v[ic].y / v[ic].w - oy;
        float x0 = fminf(ax, fminf(bx, cx)), x1 = fmaxf(ax, fmaxf(bx, cx)), y0 = fminf(ay, fminf(by, cy)), y1 = fmaxf(ay, fmaxf(by, cy));
        double a = 0.5 * fabs((double)(bx - ax) * (cy - ay) - (double)(cx - ax) * (by - ay));
        px += a * gsp_clip_part(x0, y0, x1, y1, sc, box);
    }
    gsp_note(prim, ctxt, np, (uint64_t)nv, px, box);
}
static void gsp_nat(uint32_t prim, int ctxt, uint64_t ntri)
{
    if (ff12_gsp_cls) ff12_gsp_setcls(fxc_class(prim, ctxt, 0.0));
    ff12_gsp_nat(prim, ntri, gs_regs.frame[ctxt], gs_regs.tex0[ctxt], gs_regs.alpha[ctxt], gs_regs.test[ctxt]);
    gsp_bnote();
}

/* --uicull 1 (licboard, default 0; exact): a primitive of a UI expander's packet (gs_ui_kick: --uinative's family) whose
   vertices all lie outside the context's SCISSOR on one side draws nothing - dropped before the batch (key, CLUT row,
   vertices). The license board kicks its whole grid every frame, ~80 % of the tiles off the 512 x 448 frame (host
   f2500: boxes from x -536 to 616) */
#ifdef HLE_VITA
int ff12_uicull = 1;                           /* licboard 2026-11-01: Vita default */
#else
int ff12_uicull = 0;
#endif
static uint64_t cnt_uicull, cnt_uicull_all;
/* --gscull 1 (lane INTRO, default 0; exact): the same test for every GS primitive, not only the UI expander's: a primitive
   wholly outside the context's SCISSOR on one side draws nothing - dropped before the batch (no key change, no CLUT row,
   no flush, no self copy). Golden 16's boss intro kicks ~2/3 of its ~950 smoke-puff batches a present off the frame
   (x up to ~2150), each a key / CLUT flush and a back-end draw (~100 us of GS thread on the device apiece) */
#ifdef HLE_VITA
int ff12_gscull = 1;   /* Vita default 2026-11-27 (lane INTRO, exact; with --tsself 5 g16 intro 62.4 %) */
#else
int ff12_gscull = 0;
#endif
static uint64_t cnt_gscull, cnt_gscull_all;
extern int gs_ui_kick;
static int ui_culled(int ctxt, const GsVertex *v, int nv)
{
    if (nv <= 0) return 0;
    const int ui = ff12_uicull && gs_ui_kick;
    if (!ui && !ff12_gscull) return 0;
    if (ui) cnt_uicull_all++;
    else cnt_gscull_all++;
    uint64_t sc = gs_regs.scissor[ctxt];
    int32_t x0 = (int32_t)(sc & 2047) * 16, x1 = (int32_t)((sc >> 16) & 2047) * 16;
    int32_t y0 = (int32_t)((sc >> 32) & 2047) * 16, y1 = (int32_t)((sc >> 48) & 2047) * 16;
    int32_t ax = v[0].x, bx = v[0].x, ay = v[0].y, by = v[0].y;
    for (int i = 1; i < nv; i++) {
        if (v[i].x < ax) ax = v[i].x;
        if (v[i].x > bx) bx = v[i].x;
        if (v[i].y < ay) ay = v[i].y;
        if (v[i].y > by) by = v[i].y;
    }
    /* (a pixel's sample is at its integer position: nothing inside when the extent ends before the first column / row
       or begins a whole pixel after the last) */
    if (bx < x0 || ax > x1 + 16 || by < y0 || ay > y1 + 16) { if (ui) cnt_uicull++; else cnt_gscull++; return 1; }
#ifndef HLE_VITA
    {   static int nd = -1; if (nd < 0) { const char *e = getenv("FF12_UICULLDBG"); nd = e ? atoi(e) : 0; }
        if (nd > 0 && hle_frame >= 2500) { nd--; LOG("UICULL f%llu kept: x %d..%d y %d..%d scissor %d..%d %d..%d nv %d\n",
            (unsigned long long)hle_frame, ax / 16, bx / 16, ay / 16, by / 16, x0 / 16, x1 / 16, y0 / 16, y1 / 16, nv); } }
#endif
    return 0;
}
/* --gfuse 32 / 64 (DEBUG bounds, wrong picture): 1 = this GS draw / strip is not drawn. 32: --gspskip's sources only on
   their ALPHA 0x48 draws; 64 (any source): a textured ALPHA 0x48 draw while the queued GS batch is ALPHA 0x44 (pass 2
   after its pass 1: the pass-1 batches of consecutive calls then join, as one fused draw would leave them) */
static int gf_bound(uint32_t prim, int ctxt)
{
    if (ff12_gsp_skipped(prim, gs_regs.tex0[ctxt]) && (!(ff12_gfuse & 32) || (uint8_t)gs_regs.alpha[ctxt] == 0x48)) return 1;
    if ((ff12_gfuse & 64) && (prim & 16) && (uint8_t)gs_regs.alpha[ctxt] == 0x48 && bkey_ok && nbv && !nnv &&
        (uint8_t)bkey.alpha == 0x44) {
        gfb_drop++;
        static uint64_t lf;
        if (hle_frame >= lf + 600) { lf = hle_frame; LOG("GFUSE f%llu: --gfuse 64 bound: pass-2 draws dropped %llu\n", (unsigned long long)hle_frame, (unsigned long long)gfb_drop); }
        return 1;
    }
    return 0;
}
void ff12_gpu_draw(uint32_t prim, int ctxt, const GsVertex *v, int nv)
{
    if (__builtin_expect(ff12_gfuse & 96, 0) ? gf_bound(prim, ctxt) : ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip; --gfuse 32 / 64) */
    if (ui_culled(ctxt, v, nv)) return;            /* (--uicull) */
    CH0_EV();                                  /* (B2: GS-side work) */
    int zp = b2gz_in(B2GZ_KEY);
    put_begin((prim & 16) != 0);
    gpu_draw_(prim, ctxt, v, nv);
    put_end();
    b2gz_out(zp);
    ca_done();                                     /* (--clutatlas) */
    if (ff12_gsp_act) gsp_gs(prim, ctxt, v, nv, NULL);
    else if (ff12_gpdbg) gsp_bnote();             /* (--gpdbg: the batch's source kept) */
}
/* --glyphbatch 2: the draw being put is a per-vertex clamp one with an atlas palette (key k) and the queued batch an
   atlas batch of FST draws whose key differs only in CLAMP, there CLAMP / CLAMP (a REGION_CLAMP clamp_inside made one
   too): the batch is made a per-vertex clamp one - each queued vertex gets the rectangle 0 .. size - 1 (what CLAMP
   clamps to: the same texels) with its row (its Vtx.w) in the high bits, the batch's texels (rvb) its coordinates'
   extent as rv_key takes a CLAMP axis' (the pages: all of the rectangle) - and the draw joins it. 1: done (bkey is
   k's now) */
static uint16_t rva_rows[512];
static uint64_t cnt_rva_up, cnt_rva_upv;
static int rva_upgrade(const Key *k)
{
    const int v0 = crun_n ? crun[crun_n - 1].v1 : 0;   /* (--uinat2 bit 6: the current run's vertices only - the batch a
                                                      flush would have left) */
    if (!rv_cur || !ca_cur || !bkey_ok || nbv == v0 || nnv || sb_on || sg_n || nbv - v0 > 512 || !rva_on()) return 0;
    if (bkey.clut_ver != CA_MARK || (bkey.clamp & CLAMP_RV) || bkey.clamp != (1u | 1u << 2)) return 0;
    if ((bkey.prim_bits & (16 | 256)) != (16 | 256)) return 0;
    Key a = *k;
    a.clamp = bkey.clamp;
    if (memcmp(&a, &bkey, sizeof a)) return 0;
    int lw = (int)((bkey.tex0 >> 26) & 15), lh = (int)((bkey.tex0 >> 30) & 15);
    if (lw > 10 || lh > 10) return 0;
    for (int i = v0; i < nbv; i++) {               /* (read back: the batch's rows; short batches only) */
        float w = bv[i].w;
        int row = (int)w;
        if (row < 0 || row >= CA_ROWS || (float)row != w || bv[i].q != 1.0f) return 0;
        rva_rows[i - v0] = (uint16_t)row;
    }
    uint16_t pk[4] = {0, (uint16_t)((1 << lw) - 1), 0, (uint16_t)((1 << lh) - 1)};
    for (int i = v0; i < nbv; i++) {
        uint16_t q[4] = {(uint16_t)(pk[0] | (rva_rows[i - v0] & 63) << 10), (uint16_t)(pk[1] | (rva_rows[i - v0] >> 6) << 10), pk[2], pk[3]};
        memcpy(&bv[i].q, q, 8);
    }
    const float e[4] = {ex_s0, ex_s1, ex_t0, ex_t1};
    for (int ax = 0; ax < 2; ax++) {               /* the batch's texels, as rv_key's CLAMP axis */
        int sz = 1 << (ax ? lh : lw);
        float e0 = e[2 * ax], e1 = e[2 * ax + 1];
        int cols = e1 > -1e30f ? (int)ceilf(e1) : 0, c0 = e0 > 0.0f && e0 < 1e30f ? (int)floorf(e0) : 0;
        if (cols < 1 || c0 >= cols) { c0 = 0; cols = sz; }
        if (c0 < rvb[2 * ax]) rvb[2 * ax] = c0;
        if (cols - 1 > rvb[2 * ax + 1]) rvb[2 * ax + 1] = cols - 1;
    }
    rvb_pm_ok = 0;                                 /* (its pages: every one of the rectangle) */
    bkey.clamp = CLAMP_RV | 2u | 2u << 2;
    kc_eq = !memcmp(&kc, &bkey, sizeof kc);
    cnt_rva_up++;
    cnt_rva_upv += (uint64_t)(nbv - v0);
    return 1;
}
/* --kickmemo (C4, batch 2 lane G): the last gpu_draw_'s key, when its key took no vertex- or state-dependent form - its
   PRIM, kc's identity (kc_seq), its fog flag. A draw with that PRIM and kc unchanged (the key cache's own hit test, the
   same kc build) needs no clamp_inside / rv_key / ca_key / rva_upgrade: each returns 0 for kc whatever the vertices
   and the state (km_rv0, km_ca0), so its key is kc and eq is kc_eq; with the batch's room and no flush its draw goes to
   the vertices at once. Exact by construction: every input of the skipped code is either kc (unchanged), PRIM (equal),
   a constant switch, or checked here (the DOF check, --c3's waiting projections, --uinative's owed row) */
/* 2 (an atlas memo): the last draw's key took a palette-atlas row (ca_key's cached lookup); valid while no other GS-side
   entry (ff12_gs_ev: one bump, the draw's own) and no flush (ca_bser) came since - so the lookup, the batch (bkey = its
   final key) and the atlas state are as it left them; its --tfrows tag is recomputed and must be the same */
static struct { int ok, gf, row, tfr, tag; uint32_t prim, seq, ev; uint64_t bser; float w; Key k; } km;
static int km_norm = -1, km_dbg = -1;
static uint64_t km_cnt[4];                         /* fast draws, memos made, check: compared, MISMATCHES */
static int km_rv0(const Key *k)                    /* rv_key_ returns 0 for k (its first tests: k alone) */
{
    if ((k->prim_bits & (16 | 256)) != (16 | 256)) return 1;
    int ws = (int)(k->clamp & 3), wt = (int)((k->clamp >> 2) & 3);
    if (ws == 0 || ws == 3 || wt == 0 || wt == 3) return 1;
    return ((k->tex0 >> 26) & 15) > 10 || ((k->tex0 >> 30) & 15) > 10;
}
static int km_ca0(const Key *k)                    /* ca_key returns 0 for k (with ff12_gpu_ui_row < 0): ca_pre's tests of k */
{
    if ((k->prim_bits & 32) && gf_ok()) return 1;
    if (!(k->prim_bits & 16) || !ca_on() || k->ntex) return 1;
    int psm = (int)((k->tex0 >> 20) & 63);
    if (!(psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH)) return 1;
    if (ff12_c3 == 2 && (((k->frame >> 16) & 63) == 1 || c3b_kind(k->frame))) return 1;
    return two_pass(k);
}
static void gpu_draw_(uint32_t prim, int ctxt, const GsVertex *v, int nv)
{
    PK_SYNC();
    FX_SYNC();
    Key k;
    const Key *kq = &k;                            /* (the draw's key for the vertices: kc on --kickmemo's fast path) */
    int km_hit = 0;
    if (b2g_km > 0 && km.ok && prim == km.prim && kc_seq == km.seq && kc_ctxt == ctxt && kc_ver == gs_key_ver &&
        kc_cv == gs_clut_ver && !(gs_dofchk_ctany && (prim & 16)) && !(c3_nseg && !c3_in) && ff12_gpu_ui_row < 0 &&
        bkey_ok && !nnv && nbi - sg_nbi + 6 <= BATCH_V) {
        if (km.ok == 1 && kc_eq) km_hit = 1;
        else if (km.ok == 2 && ff12_gs_ev == km.ev + 1 && ca_bser == km.bser && ff12_gpu_ui_chk < 0 && !c3_in &&
                 ca_lrow == km.row) {
            int tag = -1;
            if (km.tfr) { tag = tr_tag; if (!tr_has(ca_lrow) && tr_n >= ff12_tfrows) tag ^= 1; }   /* (as ca_key) */
            if (tag == km.tag) km_hit = 2;
        }
        if (km_hit && b2g_km == 1) {               /* (--kickmemo 2: the slow path too, compared below) */
            rv_cur = 0; ca_last_row = -1;          /* (as rv_key / ca_key leave them) */
            if (km_hit == 1) { ca_cur = 0; gf_cur = km.gf; kq = &kc; }
            else { ca_cur = 1; ca_w = km.w; tr_ptag = km.tag; gf_cur = 0; kq = &km.k; km.ev = ff12_gs_ev; }
            if (nbv && km_norm) key_soft();
            km_cnt[0]++;
            goto km_put;
        }
    }
    int km_uichk = ff12_gpu_ui_chk;
    int km_fl = 0;
#ifndef HLE_VITA
    if (b2g_cen_on < 0) { const char *e = getenv("FF12_B2GCEN"); b2g_cen_on = e ? atoi(e) : 0; }
    uint32_t cen_seq = kc_seq;
    static uint32_t cen_prim = ~0u;
    int cen_ci = 0;
#endif
    key_cur(&k, prim, ctxt);
    int eq = kc_eq;
    uint64_t rawc = k.clamp;
    if ((prim & (16 | 256)) == (16 | 256) && ((k.clamp & 3) == 2 || ((k.clamp >> 2) & 3) == 2) && keynorm_on() &&
        (prim & 7) >= 3) {
#ifndef HLE_VITA
        cen_ci = 1;
#endif
        if (clamp_inside(&k, v, nv, (prim & 7) == 6)) eq = bkey_ok && !memcmp(&k, &bkey, sizeof k);
    }
    rv_cur = 0;
    if ((prim & 7) >= 3 && gb_on() && rv_key(&k, rawc, v, nv, (prim & 7) == 6)) eq = bkey_ok && !memcmp(&k, &bkey, sizeof k);
    if (ca_key(&k)) eq = bkey_ok && !memcmp(&k, &bkey, sizeof k);   /* (--clutatlas) */
#ifndef HLE_VITA
    if (b2g_cen_on > 0) {
        int hit = cen_seq == kc_seq, fl = !bkey_ok || nnv || !eq || nbi - sg_nbi + 6 > BATCH_V;
        b2g_cen[0]++; b2g_cen[1] += hit; b2g_cen[2] += hit && prim == cen_prim;
        b2g_cen[3] += hit && !cen_ci && !rv_cur && !ca_cur && !fl;
        b2g_cen[4] += ca_cur; b2g_cen[5] += rv_cur; b2g_cen[6] += fl; b2g_cen[7] += (prim & 7) == 6;
        b2g_cen[8] += cen_ci; b2g_cen[9] += hit && ca_cur && !fl && !rv_cur && !cen_ci;
        b2g_cen[10] += hit && rv_cur && !fl;
        cen_prim = prim;
    }
#endif
    if (!eq && rva_upgrade(&k)) eq = 1;            /* (--glyphbatch 2) */
    gf_cur = (k.prim_bits & 32) && !ca_cur && !rv_cur && gf_ok();   /* (--fog: F in Vtx.w) */
#ifndef HLE_VITA
    {   /* host debug FF12_UIPRIM=<from frame>:<frames> (uinat): each GS draw of the UI stage - its final batch key's hash,
           the fields, its vertices' box (pixels, before the scissor) */
        static long long pf = -2, pn;
        if (pf == -2) { const char *e = getenv("FF12_UIPRIM"); pf = e ? atoll(e) : -1; pn = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 1; }
        if (pf >= 0 && (long long)hle_frame >= pf && (long long)hle_frame < pf + pn && (ff12_prod_g == PR_UI || getenv("FF12_UIPRIMALL"))) {
            uint64_t h = 0xCBF29CE484222325ull; const uint8_t *kb = (const uint8_t *)&k;
            for (size_t i = 0; i < sizeof k; i++) h = (h ^ kb[i]) * 0x100000001B3ull;
            int x0 = 1 << 30, y0 = 1 << 30, x1 = -(1 << 30), y1 = -(1 << 30);
            for (int i = 0; i < nv; i++) { if (v[i].x < x0) x0 = v[i].x; if (v[i].x > x1) x1 = v[i].x; if (v[i].y < y0) y0 = v[i].y; if (v[i].y > y1) y1 = v[i].y; }
            extern int gs_hud;
            LOG("UIP f%llu %016llx h%d prim %03x nv %d box %d %d %d %d sc %llx tex0 %llx clamp %llx test %llx alpha %llx frame %llx\n",
                (unsigned long long)hle_frame, (unsigned long long)h, gs_hud, prim, nv, x0 >> 4, y0 >> 4, (x1 + 15) >> 4, (y1 + 15) >> 4,
                (unsigned long long)k.scissor, (unsigned long long)k.tex0, (unsigned long long)k.clamp, (unsigned long long)k.test,
                (unsigned long long)k.alpha, (unsigned long long)k.frame);
            if (getenv("FF12_UIPRIMV"))            /* (credit: the vertices too - xy 12.4, rgba, uv 10.4, TEX1, TEXCLUT) */
                for (int i = 0; i < nv && i < 4; i++)
                    LOG("UIPV %d xy %d %d z %u c %u %u %u %u uv %u %u st %g %g q %g tex1 %llx texclut %llx texa %llx rtex0 %llx\n", i,
                        v[i].x, v[i].y, (unsigned)v[i].z, v[i].r, v[i].g, v[i].b, v[i].a, v[i].u, v[i].v, v[i].s, v[i].t, v[i].q,
                        (unsigned long long)gs_regs.tex1[ctxt], (unsigned long long)gs_regs.texclut, (unsigned long long)k.texa,
                        (unsigned long long)gs_regs.tex0[ctxt]);
        }
    }
#endif
    if (eq && bkey_ok && nbv && !nnv && keynorm_on()) key_soft();
    if (!bkey_ok || nnv || !eq || nbi - sg_nbi + 6 > BATCH_V) {
        rc_log("draw", &k, prim, v, nv);
        fr_gs(&k, 1);
        int fzp = b2gz_in(B2GZ_FL);
        if (!(ff12_puff && bkey_ok && !nnv && !eq && nbi - sg_nbi + 6 <= BATCH_V && pf_cut(&k)))   /* (--puff: a run instead) */
        ff12_gpu_flush();
        b2gz_out(fzp);
        fr_newkey();
        bkey = k; bk_raw();
        kc_eq = !memcmp(&kc, &bkey, sizeof kc);
        bkey_ok = 1;
        km_fl = 1;
    }
    if (rv_cur) rv_note();
    if (b2g_km > 0) {                              /* --kickmemo: this draw's key as the memo; 2: the fast path's prediction checked */
        if (km_norm < 0) {
            km_norm = keynorm_on();
#ifndef HLE_VITA
            km_dbg = getenv("FF12_UIPRIM") != NULL || (getenv("FF12_KEYCACHE") && !strcmp(getenv("FF12_KEYCACHE"), "0"));
#else
            km_dbg = 0;
#endif
        }
        int ci = (prim & (16 | 256)) == (16 | 256) && ((kc.clamp & 3) == 2 || ((kc.clamp >> 2) & 3) == 2) && km_norm &&
                 (prim & 7) >= 3;
        if (km_hit) {
            km_cnt[2]++;
            const Key *pk = km_hit == 1 ? &kc : &km.k;
            int bad = km_fl || rv_cur || ca_cur != (km_hit == 2) || memcmp(&k, pk, sizeof k) ||
                      (km_hit == 1 ? gf_cur != km.gf : (gf_cur || ca_w != km.w || tr_ptag != km.tag));
            if (bad) {
                km_cnt[3]++;
                static int lim = 20;
                if (lim > 0) {
                    lim--;
                    LOG("KICKMEMO MISMATCH f%llu: memo %d prim %03x flushed %d rv %d ca %d gf %d/%d row %.0f/%.0f tag %d/%d key %s memo's\n",
                        (unsigned long long)hle_frame, km_hit, prim, km_fl, rv_cur, ca_cur, gf_cur, km.gf, ca_w, km.w,
                        tr_ptag, km.tag, memcmp(&k, pk, sizeof k) ? "!=" : "==");
                }
            }
        }
        int stab = !km_dbg && !ci && !rv_cur && ((prim & 7) < 3 || !gb_on() || km_rv0(&kc)) &&
                   (ff12_c3 != 2 || !c3b_kind(kc.frame));
        km.ok = 0;
        if (stab && !ca_cur && km_ca0(&kc) && !memcmp(&k, &kc, sizeof k)) km.ok = 1;
        else if (stab && ca_cur && km_uichk < 0 && ff12_gpu_ui_row < 0 && !c3_in && bkey_ok && !memcmp(&k, &bkey, sizeof k)) {
            km.ok = 2;                             /* (the atlas memo: as this draw left the lookup and the batch) */
            km.k = k; km.ev = ff12_gs_ev; km.bser = ca_bser; km.row = ca_lrow; km.w = ca_w; km.tag = tr_ptag;
            km.tfr = tr_keyed(&kc);
        }
        km.prim = prim; km.seq = kc_seq; km.gf = gf_cur;
        km_cnt[1] += (uint64_t)(km.ok != 0);
    }
km_put:;
    stat_draws++;
    int type = (int)(prim & 7), fst = (prim & 256) != 0, iip = (prim & 8) != 0;
    {   /* debug: FF12_GPUDBG_Y=<y>: primitives that reach that row */
        static int dy = -2, n;
        static uint64_t from;                      /* FF12_GPUDBG_FROM=<frame>: from that frame on */
        if (dy == -2) {
            const char *e = getenv("FF12_GPUDBG_Y"), *f = getenv("FF12_GPUDBG_FROM");
            dy = e ? atoi(e) : -1;
            from = f ? strtoull(f, NULL, 0) : 0;
        }
        static int cap = -1;                       /* FF12_GPUDBG_N: how many (default 60) */
        if (cap < 0) { const char *c = getenv("FF12_GPUDBG_N"); cap = c ? atoi(c) : 60; }
        if (dy >= 0 && n < cap && hle_frame >= from) {
            int ymin = 1 << 30, ymax = -(1 << 30);
            for (int i = 0; i < nv; i++) { int yy = v[i].y >> 4; if (yy < ymin) ymin = yy; if (yy > ymax) ymax = yy; }
            if (ymin <= dy && ymax >= dy) {
                n++;
                LOG("GPUDBG f%llu prim %03x nv %d y %d..%d x %d..%d FRAME %llx TEX0 %llx TEST %llx ALPHA %llx TEXA %llx\n",
                    (unsigned long long)hle_frame, prim, nv, ymin, ymax, v[0].x >> 4, v[nv - 1].x >> 4,
                    (unsigned long long)kq->frame, (unsigned long long)kq->tex0, (unsigned long long)kq->test,
                    (unsigned long long)kq->alpha, (unsigned long long)kq->texa);
                int tp = (int)((kq->tex0 >> 20) & 63);
                if ((prim & 16) && (tp == T4 || tp == T8)) {
                    int o = tp == T4 ? (int)((kq->tex0 >> 56) & 31) * 16 : 0, nc = tp == T4 ? 16 : 256;
                    LOG("GPUDBG   CLAMP %llx CLUT (CSA %d, ver %u):", (unsigned long long)kq->clamp, o / 16, gs_clut_ver);
                    for (int i = 0; i < nc; i++) LOG("%s %08x", i % 16 ? "" : "\nGPUDBG    ", gs_clut[(o + i) & 255]);
                    LOG("\n");
                }
                for (int i = 0; i < nv; i++)
                    LOG("GPUDBG   v%d xy %.2f %.2f uv %.2f %.2f st %g %g q %g rgba %d %d %d %d\n", i, v[i].x / 16.0,
                        v[i].y / 16.0, v[i].u / 16.0, v[i].v / 16.0, v[i].s, v[i].t, v[i].q, v[i].r, v[i].g, v[i].b, v[i].a);
            }
        }
    }
    int zpsm = (int)((kq->zbuf >> 24) & 15) | 0x30;
    b2gz_to(B2GZ_PUT);
    if (b1a_putfast > 0 && type == 6 && nv >= 2) {  /* --putfast: as the six put()s below, the boxes and extents once */
        float x0 = v[0].x / 16.0f + PUT_BIAS, y0 = v[0].y / 16.0f + PUT_BIAS, x1 = v[1].x / 16.0f + PUT_BIAS,
              y1 = v[1].y / 16.0f + PUT_BIAS;
        float s0 = fst ? v[0].u / 16.0f : v[0].s, t0 = fst ? v[0].v / 16.0f : v[0].t;
        float s1 = fst ? v[1].u / 16.0f : v[1].s, t1 = fst ? v[1].v / 16.0f : v[1].t, q = v[1].q, z = zf(v[1].z, zpsm);
        put_v(x0, y0, z, &v[1], s0, t0, q, fst); put_v(x1, y0, z, &v[1], s1, t0, q, fst); put_v(x0, y1, z, &v[1], s0, t1, q, fst);
        put_v(x1, y0, z, &v[1], s1, t0, q, fst); put_v(x1, y1, z, &v[1], s1, t1, q, fst); put_v(x0, y1, z, &v[1], s0, t1, q, fst);
        int ox = v[0].x <= v[1].x, oy = v[0].y <= v[1].y;
        put_box(ox ? x0 : x1, oy ? y0 : y1, ox ? x1 : x0, oy ? y1 : y0);
        PF_CHECK(ox ? x0 : x1, oy ? y0 : y1, ox ? x1 : x0, oy ? y1 : y0, fminf(x0, x1), fminf(y0, y1), fmaxf(x0, x1), fmaxf(y0, y1));
        if (pb_tme) { put_ext(s0, t0, q, fst); put_ext(s1, t0, q, fst); put_ext(s0, t1, q, fst); }   /* (the other corners repeat S and T) */
        return;
    }
    if (b1a_putfast > 0 && nv >= 3) {              /* --putfast: as the three put()s below */
        int ix0 = 0, ix1 = 0, iy0 = 0, iy1 = 0;
        for (int i = 1; i < 3; i++) {
            if (v[i].x < v[ix0].x) ix0 = i;
            if (v[i].x > v[ix1].x) ix1 = i;
            if (v[i].y < v[iy0].y) iy0 = i;
            if (v[i].y > v[iy1].y) iy1 = i;
        }
        float X[3], Y[3];
        for (int i = 0; i < 3; i++) {
            X[i] = v[i].x / 16.0f + PUT_BIAS;
            Y[i] = v[i].y / 16.0f + PUT_BIAS;
            put_v(X[i], Y[i], zf(v[i].z, zpsm), iip ? &v[i] : &v[2], fst ? v[i].u / 16.0f : v[i].s,
                  fst ? v[i].v / 16.0f : v[i].t, v[i].q, fst);
        }
        put_box(X[ix0], Y[iy0], X[ix1], Y[iy1]);
        PF_CHECK(X[ix0], Y[iy0], X[ix1], Y[iy1], fminf(fminf(X[0], X[1]), X[2]), fminf(fminf(Y[0], Y[1]), Y[2]),
                 fmaxf(fmaxf(X[0], X[1]), X[2]), fmaxf(fmaxf(Y[0], Y[1]), Y[2]));
        if (pb_tme)
            for (int i = 0; i < 3; i++) put_ext(fst ? v[i].u / 16.0f : v[i].s, fst ? v[i].v / 16.0f : v[i].t, v[i].q, fst);
        return;
    }
    if (type == 6 && nv >= 2) {                    /* sprite: two triangles, the second vertex's colour and Z */
        float x0 = v[0].x / 16.0f, y0 = v[0].y / 16.0f, x1 = v[1].x / 16.0f, y1 = v[1].y / 16.0f;
        float s0 = fst ? v[0].u / 16.0f : v[0].s, t0 = fst ? v[0].v / 16.0f : v[0].t;
        float s1 = fst ? v[1].u / 16.0f : v[1].s, t1 = fst ? v[1].v / 16.0f : v[1].t, q = v[1].q, z = zf(v[1].z, zpsm);
        put(v, x0, y0, z, &v[1], s0, t0, q, fst); put(v, x1, y0, z, &v[1], s1, t0, q, fst); put(v, x0, y1, z, &v[1], s0, t1, q, fst);
        put(v, x1, y0, z, &v[1], s1, t0, q, fst); put(v, x1, y1, z, &v[1], s1, t1, q, fst); put(v, x0, y1, z, &v[1], s0, t1, q, fst);
        return;
    }
    if (nv >= 3) {
        for (int i = 0; i < 3; i++)
            put(v, v[i].x / 16.0f, v[i].y / 16.0f, zf(v[i].z, zpsm), iip ? &v[i] : &v[2], fst ? v[i].u / 16.0f : v[i].s,
                fst ? v[i].v / 16.0f : v[i].t, v[i].q, fst);
        return;
    }
    /* points and lines: thin quads (one pixel wide) */
    const GsVertex *a = &v[0], *b = nv >= 2 ? &v[1] : &v[0];
    float ax = a->x / 16.0f, ay = a->y / 16.0f, bx = b->x / 16.0f, by = b->y / 16.0f;
    float dx = bx - ax, dy = by - ay, len = dx * dx + dy * dy;
    float nx = 0.5f, ny = 0.5f;
    if (len > 0) { float l = 1.0f / sqrtf(len); nx = -dy * l * 0.5f; ny = dx * l * 0.5f; }
    const GsVertex *ca = iip ? a : b;
    float z = zf(b->z, zpsm);
    float sa = fst ? a->u / 16.0f : a->s, ta = fst ? a->v / 16.0f : a->t, sb = fst ? b->u / 16.0f : b->s, tb = fst ? b->v / 16.0f : b->t;
    if (nv < 2) { bx += 1.0f; by += 1.0f; nx = 0.0f; ny = 0.0f; ax -= 0.0f; }
    put(v, ax - nx, ay - ny, z, ca, sa, ta, a->q, fst); put(v, bx - nx, by - ny, z, b, sb, tb, b->q, fst);
    put(v, ax + nx, ay + ny, z, ca, sa, ta, a->q, fst);
    put(v, bx - nx, by - ny, z, b, sb, tb, b->q, fst); put(v, bx + nx, by + ny, z, b, sb, tb, b->q, fst);
    put(v, ax + nx, ay + ny, z, ca, sa, ta, a->q, fst);
}

/* a CLUT load reads pages page .. page + npages - 1: may the queued batch (not drawn yet) draw there? (its target's
   pages, all 512 lines of it) */
uint64_t po_why[6];                                /* CLUT-load flushes: two-pass without a box, samples its target,
                                                      CLUT in the target's span (--flushwhy: under the box, not) */
static uint32_t po_page;
static int po_np, po_hit;
static void po_acc(int p) { if ((((uint32_t)p - po_page) & 511) < (uint32_t)po_np) po_hit = 1; }
int ff12_gpu_pending_overlaps_box(uint32_t page, int npages, int *why);
int ff12_gpu_pending_overlaps(uint32_t page, int npages)
{
    if (crun_puff && crun_n) { int w; return ff12_gpu_pending_overlaps_box(page, npages, &w); }   /* (--puff: by the runs' boxes) */
    if (!nbv && !nnv) return 0;
    if (!bkey_ok) return 1;
    uint32_t fbp = (uint32_t)(bkey.frame & 511), fbw = (uint32_t)((bkey.frame >> 16) & 63);
    uint32_t span = (fbw ? fbw : 1) * (RT_H / 32);
    if (two_pass_ord(&bkey) && (nnv || bb_x0 < -1e8f) && !(nnv && clutrun_on() && sg_n < MAX_RUN - 1)) {
        po_why[0]++;                               /* no box to keep apart (native / clip-space vertices) */
        return 1;
    }
    if ((bkey.prim_bits & 16) && ((((uint32_t)(bkey.tex0 & 0x3FFF) >> 5) - fbp) & 511) < span) {   /* samples its target */
        if (bkey_nat_tex()) cnt_cn_ovl++;          /* (--clutnat: no, its texture is its own; TBP 0 is key_norm's) */
        else { po_why[1]++; return 1; }
    }
    for (int k = 0; k < npages; k++)
        if ((((page + (uint32_t)k) - fbp) & 511) < span) {
            po_why[2]++;
            if (flushwhy_on()) {                       /* (--flushwhy) the CLUT's pages under the batch's box in the scissor? */
                po_page = page; po_np = npages; po_hit = 0;
                int sx0 = (int)(bkey.scissor & 2047), sx1 = (int)((bkey.scissor >> 16) & 2047);
                int sy0 = (int)((bkey.scissor >> 32) & 2047), sy1 = (int)((bkey.scissor >> 48) & 2047);
                int x0 = sx0, y0 = sy0, x1 = sx1, y1 = sy1;
                if (!nnv && bb_x0 > -1e8f) {
                    int bx0 = (int)ceilf(bb_x0 - 0.5f), by0 = (int)ceilf(bb_y0 - 0.5f);
                    int bx1 = (int)ceilf(bb_x1 - 0.5f) - 1, by1 = (int)ceilf(bb_y1 - 0.5f) - 1;
                    if (bx0 > x0) x0 = bx0;
                    if (by0 > y0) y0 = by0;
                    if (bx1 < x1) x1 = bx1;
                    if (by1 < y1) y1 = by1;
                }
                if (x0 < 0) x0 = 0;
                if (y0 < 0) y0 = 0;
                if (x1 > (int)(fbw ? fbw : 1) * 64 - 1) x1 = (int)(fbw ? fbw : 1) * 64 - 1;
                if (y1 > RT_H - 1) y1 = RT_H - 1;
                if (x1 >= x0 && y1 >= y0)
                    for_pages(fbp * 32, fbw, (int)((bkey.frame >> 24) & 63), x0, y0, x1 - x0 + 1, y1 - y0 + 1, po_acc);
                po_why[po_hit ? 3 : 4]++;
            }
            return 1;
        }
    return 0;
}
/* --csm2ovl 1 (ff12_gs.c): as ff12_gpu_pending_overlaps, but a CLUT on the batch target's pages (its 512 lines) counts
   only when it is on the pages the batch can draw: its scissor (and its box, vertices in pixels) - the GPU draws
   nothing outside the scissor. why: 0 none, 1 two-pass without a box, 2 samples its target, 3 under the scissor / box */
static int pending_box_one(const Key *bk, const float *bb, uint32_t page, int npages, int *why);
static int pending_box_cur(uint32_t page, int npages, int *why);
int ff12_gpu_pending_overlaps_box(uint32_t page, int npages, int *why)
{
    int r = pending_box_cur(page, npages, why);
    for (int k = 0; k < crun_n && !r; k++) {       /* (--uinat2 bit 6: the composite batch's earlier runs, not drawn yet) */
        r = pending_box_one(&crun[k].k, crun[k].bb, page, npages, why);
        if (r) crun_st[3]++;
    }
    return r;
}
static int pending_box_one(const Key *bk, const float *bb, uint32_t page, int npages, int *why)
{   /* (an earlier run: a GS-model, atlas / no-CLUT key not sampling its target - pending_box_cur's box test) */
    uint32_t fbp = (uint32_t)(bk->frame & 511), fbw = (uint32_t)((bk->frame >> 16) & 63);
    uint32_t span = (fbw ? fbw : 1) * (RT_H / 32);
    int in = 0;
    for (int k = 0; k < npages && !in; k++) in = (((page + (uint32_t)k) - fbp) & 511) < span;
    if (!in) return 0;
    int sx0 = (int)(bk->scissor & 2047), sx1 = (int)((bk->scissor >> 16) & 2047);
    int sy0 = (int)((bk->scissor >> 32) & 2047), sy1 = (int)((bk->scissor >> 48) & 2047);
    int x0 = sx0, y0 = sy0, x1 = sx1, y1 = sy1;
    if (bb[0] > -1e8f) {
        int bx0 = (int)ceilf(bb[0] - 0.5f), by0 = (int)ceilf(bb[1] - 0.5f);
        int bx1 = (int)ceilf(bb[2] - 0.5f) - 1, by1 = (int)ceilf(bb[3] - 0.5f) - 1;
        if (bx0 > x0) x0 = bx0;
        if (by0 > y0) y0 = by0;
        if (bx1 < x1) x1 = bx1;
        if (by1 < y1) y1 = by1;
    }
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int)(fbw ? fbw : 1) * 64 - 1) x1 = (int)(fbw ? fbw : 1) * 64 - 1;
    if (y1 > RT_H - 1) y1 = RT_H - 1;
    po_page = page; po_np = npages; po_hit = 0;
    if (x1 >= x0 && y1 >= y0)
        for_pages(fbp * 32, fbw, (int)((bk->frame >> 24) & 63), x0, y0, x1 - x0 + 1, y1 - y0 + 1, po_acc);
    if (po_hit) *why = 3;
    return po_hit;
}
static int pending_box_cur(uint32_t page, int npages, int *why)
{
    *why = 0;
    if (!nbv && !nnv) return 0;
    if (!bkey_ok) { *why = 1; return 1; }
    uint32_t fbp = (uint32_t)(bkey.frame & 511), fbw = (uint32_t)((bkey.frame >> 16) & 63);
    uint32_t span = (fbw ? fbw : 1) * (RT_H / 32);
    if (two_pass_ord(&bkey) && (nnv || bb_x0 < -1e8f) && !(nnv && clutrun_on() && sg_n < MAX_RUN - 1)) { *why = 1; return 1; }
    if ((bkey.prim_bits & 16) && ((((uint32_t)(bkey.tex0 & 0x3FFF) >> 5) - fbp) & 511) < span) {
        if (bkey_nat_tex()) cnt_cn_ovl++;          /* (--clutnat) */
        else if (crun_puff && crun_n && !nnv && pf_key_ok(&bkey)) pf_st[12]++;   /* (--puff: a frame-sampling run - by its box) */
        else { *why = 2; return 1; }
    }
    int in = 0;
    for (int k = 0; k < npages && !in; k++) in = (((page + (uint32_t)k) - fbp) & 511) < span;
    if (!in) return 0;
    int sx0 = (int)(bkey.scissor & 2047), sx1 = (int)((bkey.scissor >> 16) & 2047);
    int sy0 = (int)((bkey.scissor >> 32) & 2047), sy1 = (int)((bkey.scissor >> 48) & 2047);
    int x0 = sx0, y0 = sy0, x1 = sx1, y1 = sy1;
    if (!nnv && bb_x0 > -1e8f) {
        int bx0 = (int)ceilf(bb_x0 - 0.5f), by0 = (int)ceilf(bb_y0 - 0.5f);
        int bx1 = (int)ceilf(bb_x1 - 0.5f) - 1, by1 = (int)ceilf(bb_y1 - 0.5f) - 1;
        if (bx0 > x0) x0 = bx0;
        if (by0 > y0) y0 = by0;
        if (bx1 < x1) x1 = bx1;
        if (by1 < y1) y1 = by1;
    }
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int)(fbw ? fbw : 1) * 64 - 1) x1 = (int)(fbw ? fbw : 1) * 64 - 1;
    if (y1 > RT_H - 1) y1 = RT_H - 1;
    po_page = page; po_np = npages; po_hit = 0;
    if (x1 >= x0 && y1 >= y0)
        for_pages(fbp * 32, fbw, (int)((bkey.frame >> 24) & 63), x0, y0, x1 - x0 + 1, y1 - y0 + 1, po_acc);
    if (po_hit) *why = 3;
    return po_hit;
}
/* (--texloop, ff12_gs.c gif_fast_tex) a batch is queued; ff12_gpu_soft_boundary would leave everything as it is */
int ff12_gpu_pending_any(void) { return nbv || nnv; }
int ff12_gpu_soft_noop(void) { return (!nbv && !nnv) || !two_pass_ord(&bkey); }
/* the queued batch stays queued over a CLUT load that changed nothing (after ff12_gpu_pending_overlaps said 0) */
void ff12_gpu_soft_boundary(void)
{
    if (!nbv && nnv && (clutrun_on() || keynorm_on()) && two_pass_ord(&bkey)) {   /* --clutrun 1: a native batch, no box: a new run */
        if (sg_n < MAX_RUN - 1 && nni > sg_nbi) {
            if (nkind == 3 || nkind == 5) { env_run_cut(); return; }   /* (--envsub: the runs keep their uniforms and ranges) */
            sg_end[sg_n] = nni;
            sg_box[sg_n][0] = sg_box[sg_n][1] = -1e9f; /* (marked within the scissor, as the native batch) */
            sg_box[sg_n][2] = sg_box[sg_n][3] = 1e9f;
            sg_n++;
            sg_nbi = nni;
            cnt_nrun++;
        } else if (sg_n >= MAX_RUN - 1) ff12_gpu_flush();
        return;
    }
    if (!nbv) return;
    if (!two_pass_ord(&bkey)) return;              /* one pass: the GPU keeps the order (--twopass2 2: two-pass too) */
    sb_on = 1;
    sb_nbv = nbv;
    sb_nbi = nbi;
    sb_ex[0] = ex_s0; sb_ex[1] = ex_s1; sb_ex[2] = ex_t0; sb_ex[3] = ex_t1;
    sb_x0 = bb_x0; sb_y0 = bb_y0; sb_x1 = bb_x1; sb_y1 = bb_y1;
}
/* a primitive after the soft boundary overlaps those before it: those are drawn now (as the flush at the CLUT load
   would have drawn them), the ones after it stay queued as the next batch */
static Vtx sb_tmp[BATCH_ROOM];
static uint16_t sb_itmp[BATCH_ROOM];
static void sb_split(void)
{
    {   /* debug: FF12_SBHIST=<from frame>: the splits by AFAIL, depth write, alpha written, blend (every 300 frames) */
        static long long from = -2;
        static uint64_t h[64], last;
        if (from == -2) { const char *e = getenv("FF12_SBHIST"); from = e ? atoll(e) : -1; }
        if (from >= 0 && (long long)hle_frame >= from) {
            int afail = (int)((bkey.test >> 12) & 3), zw = (int)((bkey.test >> 16) & 1) && !((bkey.zbuf >> 32) & 1);
            int aw = ((uint32_t)(bkey.frame >> 32) & 0xFF000000u) != 0xFF000000u, bl = (bkey.prim_bits & 64) != 0;
            h[afail * 8 + zw * 4 + aw * 2 + bl]++;
            if (hle_frame >= last + b1a_iv(300)) {
                last = hle_frame;
                for (int i = 0; i < 32; i++)
                    if (h[i]) LOG("SBHIST f%llu: AFAIL %d zwrite %d alpha written %d blend %d: %llu splits\n",
                                  (unsigned long long)hle_frame, i / 8, (i >> 2) & 1, (i >> 1) & 1, i & 1,
                                  (unsigned long long)h[i]);
                memset(h, 0, sizeof h);
            }
        }
    }
    static int runs = -1;
    if (runs < 0) { const char *e = getenv("FF12_SBRUNS"); runs = !(e && !strcmp(e, "0")); }
    if (runs && sg_n < MAX_RUN - 1 && nbi <= BATCH_V) {   /* room for a whole run after it: a new run */
        sg_end[sg_n] = sb_nbi;
        sg_box[sg_n][0] = sb_x0; sg_box[sg_n][1] = sb_y0; sg_box[sg_n][2] = sb_x1; sg_box[sg_n][3] = sb_y1;
        sg_n++;
        sg_nbi = sb_nbi;
        sb_on = 0;
        bb_x0 = bb_y0 = 1e9f;                      /* the new run's box: its vertices so far (as the flush left it) */
        bb_x1 = bb_y1 = -1e9f;
        for (int i = sb_nbv; i < nbv; i++) {       /* (read back: rare, and short) */
            float x = bv[i].x, y = bv[i].y;
            if (x < bb_x0) bb_x0 = x;
            if (x > bb_x1) bb_x1 = x;
            if (y < bb_y0) bb_y0 = y;
            if (y > bb_y1) bb_y1 = y;
        }
        return;
    }
    int k = nbv - sb_nbv, ki = nbi - sb_nbi;
    memcpy(sb_tmp, bv + sb_nbv, (size_t)k * sizeof *sb_tmp);
    int sq = ki == k;                              /* the rest's indices, from 0 */
    for (int i = 0; i < ki; i++) { sb_itmp[i] = (uint16_t)(bi[sb_nbi + i] - sb_nbv); sq &= sb_itmp[i] == i; }
    nbv = sb_nbv;
    nbi = sb_nbi;
    bb_x0 = sb_x0; bb_y0 = sb_y0; bb_x1 = sb_x1; bb_y1 = sb_y1;
    ex_s0 = sb_ex[0]; ex_s1 = sb_ex[1]; ex_t0 = sb_ex[2]; ex_t1 = sb_ex[3];
    fr_cur = FR_SBSPLIT;
    int rvk[4], rvko = rvb_pm_ok;                  /* (--glyphbatch: the rest keeps the union, a superset) */
    uint64_t rvkm[8];
    memcpy(rvk, rvb, sizeof rvk);
    memcpy(rvkm, rvb_pm, sizeof rvkm);
    ff12_gpu_flush();
    memcpy(rvb, rvk, sizeof rvb);
    memcpy(rvb_pm, rvkm, sizeof rvb_pm);
    rvb_pm_ok = rvko;
    memcpy(bv, sb_tmp, (size_t)k * sizeof *sb_tmp);
    nbv = k;
    memcpy(bi, sb_itmp, (size_t)ki * sizeof *bi);
    nbi = ki;
    bseq = sq;
    if (bkey.prim_bits & 16) ext_add(bv, k, (bkey.prim_bits & 256) != 0);
    for (int i = 0; i < k; i++) {                  /* as put() */
        if (sb_tmp[i].x < bb_x0) bb_x0 = sb_tmp[i].x;
        if (sb_tmp[i].x > bb_x1) bb_x1 = sb_tmp[i].x;
        if (sb_tmp[i].y < bb_y0) bb_y0 = sb_tmp[i].y;
        if (sb_tmp[i].y > bb_y1) bb_y1 = sb_tmp[i].y;
    }
}

/* a primitive run of one PRIM (triangle list 3, strip 4, fan 5) with the state key built once (the native render
   modes; the same triangles as ff12_gpu_draw one by one) */
static void gpu_tris_(uint32_t prim, int ctxt, const GsVertex *v, int nv, const uint8_t *adc);
/* --e4rings N (gsfight; host FF12_E4RINGS; default 0: all; an EFFECTS change under the fidelity rule, not exact): the
   E4 dest-alpha soft shadows (EFFECTS_CENSUS E4, VU1 68da417e) with at most N of their nested rings. Per shadowed
   object the GS gets: mark (ALPHA 48, ATST NEVER / FB_ONLY, vertex alpha >= 0x80: dest alpha := 1 inside the
   volume), then K pairs [unmark (ALPHA 42, alpha 0), darken (DATE + DATM 1, RGB_ONLY, ALPHA 44 toward black with a
   small vertex alpha)] at shrinking scales (K = 4-5): the darkens stack into a soft edge. Pairs past the N-th are not
   drawn (no GS-model batch, flush, draw or fill); the N-th darken's alpha takes the dropped rings' darkness
   (1 - (1 - a)^(1 + R), R = the rings dropped from the object before), so the shadow's core keeps its darkness and
   only the edge gets harder. Recognised by GS state only (dst_class's signature); anything else ends an object. */
int ff12_e4rings = -1;
static int e4_in, e4_r, e4_k, e4_lastk = 5;        /* in an object; darkens seen in it; pairs; the last object's K */
static uint64_t e4_st[4];                          /* objects, pairs drawn, pairs dropped, darkens compensated */
static int e4_class(uint32_t prim, int ctxt, const GsVertex *v, int nv)   /* 1 mark, 2 unmark, 3 darken, 0 other */
{
    if ((prim & (16 | 64)) != 64) return 0;
    uint64_t fr = gs_regs.frame[ctxt];
    if (((fr >> 24) & 63) != CT32 || (uint32_t)(fr >> 32)) return 0;
    uint32_t t = (uint32_t)gs_regs.test[ctxt];
    if ((t & 0xF) != 1) return 0;
    int afail = (int)((t >> 12) & 3), date = (int)((t >> 14) & 1), datm = (int)((t >> 15) & 1);
    uint32_t a = (uint32_t)gs_regs.alpha[ctxt] & 0xFF;
    if (date) return datm && afail == 3 && a == 0x44 ? 3 : 0;
    if (afail != 1 || nv <= 0) return 0;
    if (a == 0x48 && v[0].a >= 0x80 && !(v[0].r | v[0].g | v[0].b)) return 1;
    if (a == 0x42 && v[0].a < 0x80 && !(v[0].r | v[0].g | v[0].b)) return 2;
    return 0;
}
/* 1: not drawn; *vo: the vertices to draw (the compensated copy for the N-th darken) */
static int e4_filter(uint32_t prim, int ctxt, const GsVertex *v, int nv, const GsVertex **vo)
{
    static GsVertex cv[1024];
    *vo = v;
    if (ff12_e4rings < 0) { const char *e = getenv("FF12_E4RINGS"); ff12_e4rings = e ? atoi(e) : FF12_DEF_E4RINGS; }
    if (ff12_e4rings <= 0) return 0;
    int c = e4_class(prim, ctxt, v, nv), N = ff12_e4rings;
    if (!c) {                                      /* anything else ends the object */
        if (e4_in && e4_k) e4_lastk = e4_k;
        e4_in = 0;
        return 0;
    }
    if (c == 1) {                                  /* mark (a second strip of it continues the mark) */
        if (!e4_in || e4_r != 1) {
            if (e4_in && e4_k) e4_lastk = e4_k;
            e4_in = 1; e4_k = 0;
            e4_st[0]++;
        }
        e4_r = 1;                                  /* (e4_r: the phase - 1 mark, 2 unmark, 3 darken) */
        return 0;
    }
    if (!e4_in) return 0;
    if (c == 2 && e4_r != 2) { e4_k++; e4_st[e4_k > N ? 2 : 1]++; }   /* a new pair */
    if (c == 3 && e4_r == 1) { e4_k++; e4_st[e4_k > N ? 2 : 1]++; }   /* (a darken without its unmark) */
    e4_r = c;
    if (e4_k > N) return 1;
    if (c == 3 && e4_k == N && e4_lastk > N && nv <= 1024) {   /* the last ring drawn: the dropped rings' darkness too */
        int R = e4_lastk - N;
        for (int i = 0; i < nv; i++) {
            cv[i] = v[i];
            double f = 1.0 - v[i].a / 128.0, g = 1.0;
            for (int j = 0; j <= R; j++) g *= f;
            int na = (int)(128.0 * (1.0 - g) + 0.5);
            cv[i].a = (uint8_t)(na > 255 ? 255 : na < 0 ? 0 : na);
        }
        *vo = cv;
        e4_st[3]++;
    }
    return 0;
}
void ff12_gpu_tris(uint32_t prim, int ctxt, const GsVertex *v, int nv, const uint8_t *adc)
{
    if (__builtin_expect(ff12_gfuse & 96, 0) ? gf_bound(prim, ctxt) : ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip; --gfuse 32 / 64) */
    if (__builtin_expect(ff12_gpu_uiz, 0)) {       /* (U0: the run counted, its cull test a zone) */
        uz_cnt[0]++; uz_cnt[1] += (uint64_t)nv; uz_cnt[2] += (prim & (16 | 256)) == (16 | 256); uz_cnt[5] += adc != NULL;
        int zp = uz_in(0), c = ui_culled(ctxt, v, nv);
        uz_out(zp);
        if (c) { uz_cnt[4]++; return; }
    } else
    if (ui_culled(ctxt, v, nv)) return;            /* (--uicull) */
    if (ff12_e4rings != 0) {                       /* (--e4rings) */
        const GsVertex *vo;
        if (e4_filter(prim, ctxt, v, nv, &vo)) return;
        v = vo;
    }
#ifndef HLE_VITA
    {   /* debug (host): FF12_TRISDUMP=<frame>:<tbp hex>: the runs that sample that TBP in that frame, vertex by vertex */
        static long long df = -2;
        static unsigned dtbp, dn;
        if (df == -2) { const char *e = getenv("FF12_TRISDUMP"); df = -1; if (e) sscanf(e, "%lld:%x", &df, &dtbp); }
        if (df >= 0 && (long long)hle_frame == df && (prim & 16) && (unsigned)(gs_regs.tex0[ctxt] & 0x3FFF) == dtbp &&
            dn++ < 64) {
            extern uint64_t ff12_cur_prog;
            LOG("TRISDUMP f%lld prim %03x nv %d TEX0 %llx CLAMP %llx TEST %llx ALPHA %llx FRAME %llx prog %llx\n", df, prim,
                nv, (unsigned long long)gs_regs.tex0[ctxt], (unsigned long long)gs_regs.clamp[ctxt],
                (unsigned long long)gs_regs.test[ctxt], (unsigned long long)gs_regs.alpha[ctxt],
                (unsigned long long)gs_regs.frame[ctxt], (unsigned long long)ff12_cur_prog);
            for (int i = 0; i < nv; i++)
                LOG("TRISDUMP   v%d xy %.2f %.2f uv %.2f %.2f st %g %g q %g rgba %d %d %d %d adc %d\n", i, v[i].x / 16.0,
                    v[i].y / 16.0, v[i].u / 16.0, v[i].v / 16.0, v[i].s, v[i].t, v[i].q, v[i].r, v[i].g, v[i].b, v[i].a,
                    adc ? adc[i] : 0);
        }
    }
#endif
    gpu_tris_(prim, ctxt, v, nv, adc);
    ca_done();                                     /* (--clutatlas) */
    if (ff12_gsp_act) gsp_gs(prim, ctxt, v, nv, adc);
    else if (ff12_gpdbg) gsp_bnote();             /* (--gpdbg) */
}
/* a GS-model triangle run's state (gpu_tris_ in parts: tris_key, the vertices converted, tris_bulk; --gspath's
   PACKED tags convert their vertices themselves between tris_key and tris_bulk) */
typedef struct { Key k; uint32_t prim; int type, fst, iip, keq, zpsm, ntri; } TrisRun;
static Vtx cv[1024];                               /* each vertex converted once (as put() makes it), then copied */
/* the run's key (v: its vertices - only a TME + FST run's key and the debug logs read them; NULL for --gspath) */
/* (a step that changes the key and returns 0 matters only after an earlier step returned 1: the old code compared at that one's end) */
#define TK_UNCHANGED(n) do { if (b3g_triskey >= 2 && kmod && memcmp(&sv, kp, sizeof sv)) { cnt_b3g[7]++; \
    LOG("TRISKEY MISMATCH f%llu: step %d changed the key and returned 0\n", (unsigned long long)hle_frame, n); } } while (0)
static struct { int ok, urow, row, tfr, tag, hud, uik; uint32_t prim, seq, ev, rec, bser; float w; Key k; } ucm;
static uint64_t ucm_cnt[4];                        /* runs by the memo, memos made, check: compared, MISMATCHES */
static uint64_t ucm_why[12];                       /* runs by the first condition refusing a memo (0 debug, 1 clamp_inside's case, 2 no atlas key, 3 rv, 4 no queued batch at the key, 5 uichk, 6 c3, 7 no bkey, 8 c3b, 9 key != bkey, 10 no lok, 11 made) */
extern uint32_t gs_b3_rec;
extern int gs_hud;
static int ucm_ci_reads(const Key *k)              /* clamp_inside would read the vertices for k: its first REGION_CLAMP axis passes the state-only test */
{
    for (int ax = 0; ax < 2; ax++) {
        if (((k->clamp >> (2 * ax)) & 3) != 2) continue;
        int lo = (int)((k->clamp >> (4 + 20 * ax)) & 1023), hi = (int)((k->clamp >> (14 + 20 * ax)) & 1023);
        int sz = 1 << ((k->tex0 >> (26 + 4 * ax)) & 15);
        if (sz > 1024) sz = 1024;
        return !(hi > sz - 1 || lo > hi);
    }
    return 0;
}
static inline int ucm_ci(uint32_t prim, int type)   /* tris_key's clamp_inside step would read the vertices (for kc) */
{
    return (prim & (16 | 256)) == (16 | 256) && ((kc.clamp & 3) == 2 || ((kc.clamp >> 2) & 3) == 2) && keynorm_on() && type >= 3 &&
           ucm_ci_reads(&kc);   /* (its state-only exits read nothing and change nothing) */
}
static inline int ucm_hit(uint32_t prim, int ctxt)   /* --uicamemo: this run may take the last run's atlas key (see k6_ucm) */
{
    if (!ucm.ok || prim != ucm.prim || kc_seq != ucm.seq || kc_ctxt != ctxt || kc_ver != gs_key_ver || kc_cv != gs_clut_ver ||
        !bkey_ok || nnv || (gs_dofchk_ctany && (prim & 16)) || (c3_nseg && !c3_in) || c3_in || ff12_keyver > 1 ||
        ff12_gs_ev != ucm.ev || gs_b3_rec != ucm.rec || ca_bser != ucm.bser || ff12_gpu_ui_chk >= 0 ||
        ff12_gpu_ui_row != ucm.urow || gs_hud != ucm.hud || gs_ui_kick != ucm.uik)   /* (rv_key_ reads them) */
        return 0;
    if (ucm.urow < 0 && !(ca_lver == gs_clut_ver && ca_lrow == ucm.row && ca_lok)) return 0;   /* (the lookup's cached row) */
    if (ucm.tfr && (tr_tag ^ (!tr_has(ucm.row) && tr_n >= ff12_tfrows)) != ucm.tag) return 0;   /* (as ca_key's tag) */
    return 1;
}
int ff12_gpu_uis = -1;                             /* --uinat2 bit 1: UI-family runs' keys without clamp_inside (2: check; -1 unread) */
/* --uinat2 bit 4 (uinat3 S1b-3): a UI-family run's rectangle + atlas key kept for the next run (uism): with bit 1 the
   runs of the HUD's sprites read no vertex for their key, so a later run whose key registers equal the memo's but for
   CLAMP's region (each sprite's own cell: the rectangle, from CLAMP itself), with no GS-side entry between (ff12_gs_ev,
   gs_b3_rec), no flush (ca_bser: the batch's key is still the memo's) and a forced atlas row (--uinative) takes the
   memo's key, the rectangle made from CLAMP and the row as ca_key makes them - without key_cur / rv_key / ca_key. The
   key cache (kc) is left as it was: key_cur rebuilds it at the next generic run (its version moved), and key_soft has
   nothing to do (an atlas key is never two-pass: ca_pre). FF12_UINAT2_CHECK=3: tris_key runs too and both are compared */
static struct { TrisRun r; uint64_t rg[12]; uint32_t prim, ev, b3, bser; int ctxt, ok, row, tag, hud, lin; } uism;
static int uism_hit;                               /* (this run took the memo: --uinat2 bit 5's append may follow) */
static int uisf_on = -1;                           /* --uinat2 bit 5 (S1b-4): a memo run's 4-vertex strip appended directly */
static uint64_t uisf_st[2];                        /* runs appended directly, memo runs left to tris_bulk */
uint64_t *ff12_gpu_uisf_st(void) { return uisf_st; }
static int uism_on = -1;
static uint64_t uism_st[4];                        /* runs by the memo, memos made, check compared, MISMATCHES */
uint64_t *ff12_gpu_uism_st(void) { return uism_st; }
static void uism_regs(uint64_t *g, int ctxt)
{
    g[0] = gs_regs.frame[ctxt]; g[1] = gs_regs.zbuf[ctxt]; g[2] = gs_regs.test[ctxt]; g[3] = gs_regs.alpha[ctxt];
    g[4] = gs_regs.scissor[ctxt]; g[5] = gs_regs.fba[ctxt]; g[6] = gs_regs.pabe; g[7] = gs_regs.colclamp;
    g[8] = gs_regs.tex0[ctxt]; g[9] = gs_regs.texa; g[10] = gs_clut_ver; g[11] = 0;   /* (TEX1's class: a rectangle key's kpad is TF_ON
                                                      whatever the class - the class rides in the rectangle, set per run) */
}

static uint64_t uis_st[4];                         /* runs without clamp_inside, with it, check: compared, MISMATCHES */
uint64_t *ff12_gpu_uis_st(void) { return uis_st; }
static void tris_key_(TrisRun *r, uint32_t prim, int ctxt, const GsVertex *v, int nv);
extern int gs_hud;
static int uism_take(TrisRun *r, uint32_t prim, int ctxt, int nv, int dry)   /* 1: the memo's key (dry: no side effects, r only) */
{
#ifndef HLE_VITA
    static int why = -1; if (why < 0) { const char *e = getenv("FF12_UISMWHY"); why = e && atoi(e); }   /* (host census: the first refusing condition) */
    if (why) {   static uint64_t w[12], said; int i = !uism.ok ? 0 : prim != uism.prim ? 1 : ff12_gs_ev != uism.ev ? 2 : gs_b3_rec != uism.b3 ? 3 :
            ca_bser != uism.bser ? 4 : ff12_gpu_ui_row < 0 ? 5 : !nbv ? 6 : (gs_regs.clamp[ctxt] & 15) != 10 ? 7 : 8;
        static uint64_t rk[12];
        if (i == 8) { uint64_t g[12]; uism_regs(g, ctxt); for (int k = 0; k < 12; k++) if (g[k] != uism.rg[k]) { i = 9 + (k == 8 ? 1 : k == 10 ? 2 : 0); rk[k]++; break; } }
        if (hle_frame / 1200 != said) LOG("UISMWHY regs: frame %llu zbuf %llu test %llu alpha %llu scissor %llu fba %llu pabe %llu colclamp %llu tex0 %llu texa %llu cv %llu tf %llu\n",
            (unsigned long long)rk[0], (unsigned long long)rk[1], (unsigned long long)rk[2], (unsigned long long)rk[3], (unsigned long long)rk[4], (unsigned long long)rk[5],
            (unsigned long long)rk[6], (unsigned long long)rk[7], (unsigned long long)rk[8], (unsigned long long)rk[9], (unsigned long long)rk[10], (unsigned long long)rk[11]);
        static uint64_t x[8];
        if (i == 8) x[!gs_ui_kick ? 0 : gs_hud != uism.hud ? 1 : !bkey_ok ? 2 : nnv ? 3 : b3g_triskey <= 0 ? 4 : ctxt != uism.ctxt ? 5 : ((c3_nseg && !c3_in) || c3_in || ff12_c3 == 2) ? 6 : 7]++;
        if (i == 8 && w[8] % 50000 == 1) LOG("UISMWHY2 uik %llu hud %llu bkey %llu nnv %llu triskey %llu ctxt %llu c3 %llu rest %llu dof %d ucm %d pt %d keyver %d\n",
            (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)x[2], (unsigned long long)x[3], (unsigned long long)x[4], (unsigned long long)x[5],
            (unsigned long long)x[6], (unsigned long long)x[7], gs_dofchk_ctany, k6_ucm, ff12_ptskip, ff12_keyver);
        w[i]++;
        if (hle_frame / 1200 != said) { said = hle_frame / 1200; LOG("UISMWHY f%llu: nomemo %llu prim %llu ev %llu b3 %llu bser %llu norow %llu nbv %llu clamp %llu ok %llu reg %llu tex0 %llu cv %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)w[0], (unsigned long long)w[1], (unsigned long long)w[2], (unsigned long long)w[3], (unsigned long long)w[4],
            (unsigned long long)w[5], (unsigned long long)w[6], (unsigned long long)w[7], (unsigned long long)w[8], (unsigned long long)w[9], (unsigned long long)w[10], (unsigned long long)w[11]); } }
#endif
    if (!uism.ok || prim != uism.prim || ctxt != uism.ctxt || ff12_gs_ev != uism.ev || gs_b3_rec != uism.b3 || ca_bser != uism.bser ||
        !gs_ui_kick || ff12_hudrv <= 0 || ff12_gpu_ui_row < 0 || gs_hud != uism.hud || ff12_gpu_ui_chk >= 0 || !bkey_ok || !nbv || nnv ||
        (c3_nseg && !c3_in) || c3_in || gs_dofchk_ctany || ff12_keyver > 1 || k6_ucm > 0 || b3g_triskey <= 0 ||
        (ff12_ptskip & 24))
        return 0;
    const uint64_t cl = gs_regs.clamp[ctxt];
    if ((cl & 15) != 10) return 0;                 /* (REGION_CLAMP on both axes: the rectangle from CLAMP alone) */
    uint64_t g[12];
    uism_regs(g, ctxt);
    if (memcmp(g, uism.rg, sizeof g)) return 0;
    const int row = ff12_gpu_ui_row;
    int tag = -1;
    const int klin = (uism.r.k.kpad & TF_LIN) != 0;   /* (ca_key's filter class: a rectangle key's is TF_ON alone - never) */
    if (tr_keyed(&uism.r.k)) {
        tag = tr_tag;
        if (!tr_has(row) && tr_n >= ff12_tfrows) tag ^= 1;
        if (tag != uism.tag) return 0;             /* (another --tfrows tag: another key) */
    } else if (klin && row != uism.row) return 0;  /* (a bilinear atlas key holds its row) */
    *r = uism.r;
    r->ntri = r->type == 3 ? nv / 3 : nv - 2;
    if (dry) return 1;
    if (ff12_c3 == 2) c3b_note(gs_regs.frame[ctxt]);   /* (key_cur's: a repeat of the memo's FRAME changes nothing) */
    if (nnv || !bkey_ok || !nbv || ca_bser != uism.bser) return 0;   /* (c3b_note may have drawn the batch) */
    CH0_EV();
    for (int ax = 0; ax < 2; ax++) {               /* rv_key_'s REGION_CLAMP axes */
        int lo = (int)((cl >> (4 + 20 * ax)) & 1023), hi = (int)((cl >> (14 + 20 * ax)) & 1023);
        rv_pk[2 * ax] = (uint16_t)lo; rv_pk[2 * ax + 1] = (uint16_t)hi;
        rv_ur[2 * ax] = lo; rv_ur[2 * ax + 1] = hi;
    }
    {
        int pw, ph, lw = (int)((r->k.tex0 >> 26) & 15), lh = (int)((r->k.tex0 >> 30) & 15);
        psm_page((int)((r->k.tex0 >> 20) & 63), &pw, &ph);
        int tw = 1 << lw, th = 1 << lh, gx = (tw + pw - 1) / pw, gy = (th + ph - 1) / ph;
        rv_pgx = gx * gy <= 512 ? gx : -1;
        rv_pg[0] = rv_ur[0] / pw; rv_pg[1] = rv_ur[1] / pw; rv_pg[2] = rv_ur[2] / ph; rv_pg[3] = rv_ur[3] / ph;
        if (rv_pg[0] < 0) rv_pg[0] = 0;
        if (rv_pg[2] < 0) rv_pg[2] = 0;
        if (rv_pg[1] >= gx) rv_pg[1] = gx - 1;
        if (rv_pg[3] >= gy) rv_pg[3] = gy - 1;
    }
    if (ff12_texfilt > 0 && (ff12_tf_class(gs_regs.tex1[ctxt]) & TF_LIN)) rv_pk[2] |= 0x8000u;   /* (rv_key's lin: this run's TEX1) */
    rv_cur = 1;
    cnt_rv_draws++;
    ca_last_row = -1;                              /* ca_key with a forced row */
    ca_lrow = row;
    ca_used[row] = 1;
    ca_lok = 1;
    ca_lver = ~0u;
    cnt_ui_forced++;
    tr_ptag = tag;
    ca_cur = 1;
    ca_w = (float)row;
    rv_pk[0] = (uint16_t)((rv_pk[0] & 1023u) | (unsigned)(row & 63) << 10);
    rv_pk[1] = (uint16_t)((rv_pk[1] & 1023u) | (unsigned)(row >> 6) << 10);
    cnt_rva_draws++;
    gf_cur = 0;
    r->keq = 1;
    uism_st[0]++;
    uism_hit = 1;
    return 1;
}
static void tris_key(TrisRun *r, uint32_t prim, int ctxt, const GsVertex *v, int nv)
{
    if (__builtin_expect(uism_on < 0, 0)) {
        extern int ff12_uinat2(void);
        uism_on = (ff12_uinat2() & 16) ? 1 : 0;
#ifndef HLE_VITA
        { const char *c = getenv("FF12_UINAT2_CHECK"); if (uism_on && c && atoi(c) == 3) uism_on = 2; }
#endif
    }
    if (uism_on > 0) {
        if (uism_on == 2) {                        /* (check: the memo's key against tris_key's) */
            TrisRun m;
            int took = uism_take(&m, prim, ctxt, nv, 1);
            tris_key_(r, prim, ctxt, v, nv);
            if (took) {
                uism_st[2]++;
                int lin = ff12_texfilt > 0 && (ff12_tf_class(gs_regs.tex1[ctxt]) & TF_LIN), row = ff12_gpu_ui_row;
                uint16_t pk[4] = {(uint16_t)((gs_regs.clamp[ctxt] >> 4) & 1023), (uint16_t)((gs_regs.clamp[ctxt] >> 14) & 1023),
                                  (uint16_t)((gs_regs.clamp[ctxt] >> 24) & 1023), (uint16_t)((gs_regs.clamp[ctxt] >> 34) & 1023)};
                if (lin) pk[2] |= 0x8000u;
                pk[0] = (uint16_t)((pk[0] & 1023u) | (unsigned)(row & 63) << 10);
                pk[1] = (uint16_t)((pk[1] & 1023u) | (unsigned)(row >> 6) << 10);
                if (memcmp(&m.k, &r->k, sizeof m.k) || !r->keq || m.zpsm != r->zpsm || m.type != r->type || m.fst != r->fst || m.iip != r->iip ||
                    !rv_cur || !ca_cur || ca_lrow != row || ca_w != (float)row || memcmp(pk, rv_pk, sizeof pk) || gf_cur) {
                    if (uism_st[3]++ < 20) LOG("UINAT2 MEMO MISMATCH f%llu: prim %03x keq %d rv %d ca %d row %d/%d key %s\n", (unsigned long long)hle_frame,
                                              prim, r->keq, rv_cur, ca_cur, ca_lrow, row, memcmp(&m.k, &r->k, sizeof m.k) ? "differs" : "same");
                }
            }
        } else if (!uism_take(r, prim, ctxt, nv, 0)) tris_key_(r, prim, ctxt, v, nv);
        else return;
        /* the memo for the next run: a rectangle + forced-row atlas key that read no vertex */
        uism.ok = 0;
        if (rv_cur && ca_cur && ff12_gpu_ui_row >= 0 && gs_ui_kick && ff12_hudrv > 0 && (gs_regs.clamp[ctxt] & 15) == 10 && ff12_gpu_uis > 0 &&
            ff12_gpu_ui_chk < 0 && !c3_in) {
            uism.r = *r; uism.r.keq = 1; uism.prim = prim; uism.ctxt = ctxt; uism.row = ca_lrow; uism.tag = tr_ptag; uism.hud = gs_hud;
            uism.lin = ff12_texfilt > 0 && (ff12_tf_class(gs_regs.tex1[ctxt]) & TF_LIN);
            uism_regs(uism.rg, ctxt);
            uism.ok = 1;
            uism_st[1]++;
        }
        return;
    }
    tris_key_(r, prim, ctxt, v, nv);
}
static void uism_end(void) { uism.ev = ff12_gs_ev; uism.b3 = gs_b3_rec; uism.bser = ca_bser; }
static void tris_key_(TrisRun *r, uint32_t prim, int ctxt, const GsVertex *v, int nv)
{
    B2G_CEN(11);
    PK_SYNC();
    FX_SYNC();
    int ucm_chk = 0;
    const int ucm_nb = nbv != 0 && !nnv;               /* (--uicamemo: a batch of this GS model was queued at the key: rv_key_'s join test) */
    if (__builtin_expect(k6_ucm > 0, 0) && ucm_hit(prim, ctxt)) {
        CH0_EV();                              /* (B2: GS-side work) */
        if (k6_ucm != 2) {                         /* (the key the steps would make) */
            rv_cur = 0; ca_cur = 1; ca_w = ucm.w; ca_lrow = ucm.row; ca_last_row = -1; tr_ptag = ucm.tfr ? ucm.tag : -1; gf_cur = 0;
            if (ucm.urow >= 0) { ca_used[ca_lrow] = 1; ca_lok = 1; ca_lver = ~0u; cnt_ui_forced++; }
            if (nbv && keynorm_on()) key_soft();   /* (keq 1, bkey_ok, !nnv: as the steps' end) */
            r->k = ucm.k;
            r->prim = prim; r->type = (int)(prim & 7); r->fst = (prim & 256) != 0; r->iip = (prim & 8) != 0; r->keq = 1;
            r->zpsm = (int)((ucm.k.zbuf >> 24) & 15) | 0x30;
            r->ntri = r->type == 3 ? nv / 3 : nv - 2;
            ucm_cnt[0]++;
            ucm.ev = ff12_gs_ev;                   /* (the memo holds for the next run: this one's entry is its own) */
            return;
        }
        ucm_chk = 1;                               /* (--uicamemo 2: the steps run, then compared) */
    } else
    CH0_EV();                                  /* (B2: GS-side work) */
    Key kl;                                        /* --triskey: the run's own Key is built in place (no copy into it below) */
    Key *const kp = b3g_triskey > 0 ? &r->k : &kl;
    int kz0 = uz_in(4);                            /* (K0) */
    key_cur(kp, prim, ctxt);
    uz_out(kz0);
    int type = (int)(prim & 7), fst = (prim & 256) != 0, iip = (prim & 8) != 0;
    int keq = kc_eq;                               /* k equals the batch's key */
    uint64_t rawc = kp->clamp;
    int kmod = 0;                                  /* --triskey: a step changed the key (one compare against bkey after them) */
    Key sv;                                        /* (--triskey 2: the key before each step: a step that returns 0 must leave it) */
    if (b3g_triskey >= 2) sv = *kp;
    kz0 = uz_in(5);
    /* --uinat2 bit 1 (uinat3 S1b): a record sprite's run (gs_uis_rec) whose rectangle key rv_key_ is sure to make
       (--hudrv with a UI-family kick, TME + FST, REGION_CLAMP on both axes, sizes <= 1024): clamp_inside's CLAMP is
       replaced by CLAMP_RV there and its rectangle comes from rawc - the key and rectangle are the same without it */
    /* (any UI-family run qualifies: CLAMP or REGION_CLAMP on each axis - clamp_inside only turns REGION_CLAMP into CLAMP,
       which rv_key_ neither refuses nor reads under --hudrv; ff12_gpu_uis: the switch, 2 with the check) */
    if (__builtin_expect(ff12_gpu_uis < 0, 0)) {
        extern int ff12_uinat2(void);
        ff12_gpu_uis = (ff12_uinat2() & 2) ? 1 : 0;
#ifndef HLE_VITA
        { const char *c = getenv("FF12_UINAT2_CHECK"); if (ff12_gpu_uis && c && atoi(c) == 2) ff12_gpu_uis = 2; }
#endif
    }
    const uint32_t wst = (uint32_t)kp->clamp & 3, wtt = (uint32_t)(kp->clamp >> 2) & 3;
    const int uis_noci = ff12_gpu_uis > 0 && ff12_hudrv > 0 && gs_ui_kick && (prim & (16 | 256)) == (16 | 256) && type >= 3 && gb_on() &&
        (wst == 1 || wst == 2) && (wtt == 1 || wtt == 2) && ((kp->tex0 >> 26) & 15) <= 10 && ((kp->tex0 >> 30) & 15) <= 10;
    Key uis_k0;
    if (uis_noci && ff12_gpu_uis > 1) uis_k0 = *kp;    /* (check: clamp_inside's key, then rv_key_'s, compared below) */
    int kci = !uis_noci && (prim & (16 | 256)) == (16 | 256) && ((kp->clamp & 3) == 2 || ((kp->clamp >> 2) & 3) == 2) && keynorm_on() &&
        type >= 3 && clamp_inside(kp, v, nv, 0);
    uis_st[uis_noci ? 0 : 1] += ff12_gpu_uis > 0 && gs_ui_kick;
    uz_out(kz0);
    if (kci) {
        if (b3g_triskey > 0) kmod = 1;
        else keq = bkey_ok && !memcmp(kp, &bkey, sizeof *kp);
    } else TK_UNCHANGED(1);
    rv_cur = 0;
    if (b3g_triskey >= 2) sv = *kp;
    kz0 = uz_in(6);
    int krv = type >= 3 && gb_on() && rv_key(kp, rawc, v, nv, 0);
    uz_out(kz0);
    if (uis_noci && ff12_gpu_uis > 1) {            /* (--uinat2 check, FF12_UINAT2_CHECK=2: the steps as tris_key runs them) */
        uint16_t pk[4]; int ur[4], pg[4], pgx = rv_pgx, cur = rv_cur;
        memcpy(pk, rv_pk, sizeof pk); memcpy(ur, rv_ur, sizeof ur); memcpy(pg, rv_pg, sizeof pg);
        Key a = uis_k0;
        if (keynorm_on()) clamp_inside(&a, v, nv, 0);
        int ok = rv_key(&a, rawc, v, nv, 0);
        uis_st[2]++;
        if (!ok || !krv || memcmp(&a, kp, sizeof a) || memcmp(pk, rv_pk, sizeof pk) || memcmp(ur, rv_ur, sizeof ur) ||
            memcmp(pg, rv_pg, sizeof pg) || pgx != rv_pgx || cur != rv_cur) {
            if (uis_st[3]++ < 10) LOG("UINAT2 KEY MISMATCH f%llu: TEX0 %016llx CLAMP %llx rv %d / %d\n", (unsigned long long)hle_frame,
                                     (unsigned long long)uis_k0.tex0, (unsigned long long)rawc, krv, ok);
        }
    }
    if (krv) {
        if (b3g_triskey > 0) kmod = 1;
        else keq = bkey_ok && !memcmp(kp, &bkey, sizeof *kp);
    } else TK_UNCHANGED(2);
    if (b3g_triskey >= 2) sv = *kp;
    kz0 = uz_in(7);
    int kca = ca_key(kp);
    uz_out(kz0);
    if (kca) {                                     /* (--clutatlas) */
        if (b3g_triskey > 0) kmod = 1;
        else keq = bkey_ok && !memcmp(kp, &bkey, sizeof *kp);
    } else TK_UNCHANGED(3);
    if (kmod) {                                    /* --triskey: the steps' last compare only (none of them reads keq) */
        keq = bkey_ok && !memcmp(kp, &bkey, sizeof *kp);
        cnt_b3g[6]++;
    }
    if (!keq && rva_upgrade(kp)) keq = 1;          /* (--glyphbatch 2) */
    gf_cur = (kp->prim_bits & 32) && !ca_cur && !rv_cur && gf_ok();   /* (--fog: F in Vtx.w) */
    if (keq && bkey_ok && nbv && !nnv && keynorm_on()) key_soft();
    if (!keq) rc_log("tris", kp, prim, v, nv);
    if (b3g_triskey <= 0) r->k = kl;
    r->prim = prim; r->type = type; r->fst = fst; r->iip = iip; r->keq = keq;
    r->zpsm = (int)((kp->zbuf >> 24) & 15) | 0x30;
    r->ntri = type == 3 ? nv / 3 : nv - 2;
    if (__builtin_expect(k6_ucm > 0, 0)) {   /* (K1: the check, then this run's memo) */
        if (ucm_chk) {
            ucm_cnt[2]++;
            if (memcmp(&r->k, &ucm.k, sizeof ucm.k) || !keq || rv_cur || !ca_cur || ca_w != ucm.w || ca_lrow != ucm.row ||
                tr_ptag != (ucm.tfr ? ucm.tag : -1) || gf_cur) {
                ucm_cnt[3]++;
                static int lim = 20;
                if (lim > 0) {
                    lim--;
                    LOG("UICAMEMO MISMATCH f%llu: prim %03x keq %d rv %d ca %d row %d/%d tag %d/%d gf %d key %s memo's\n",
                        (unsigned long long)hle_frame, prim, keq, rv_cur, ca_cur, ca_lrow, ucm.row, tr_ptag, ucm.tfr ? ucm.tag : -1,
                        gf_cur, memcmp(&r->k, &ucm.k, sizeof ucm.k) ? "!=" : "==");
                }
            }
        }
        static int dbg = -1;
        if (dbg < 0) { const char *e = getenv("FF12_KEYCACHE"), *rl = getenv("FF12_RCLOG"); dbg = (e && !strcmp(e, "0")) || (rl && atoi(rl) > 0); }
        ucm.ok = 0;
        if (k6_ucm >= 3) {   /* (K1 census, --uicamemo 3: the first condition that refuses a memo; as 1 otherwise, not paid by 1) */
            int w = dbg ? 0 : ucm_ci(prim, type) ? 1 : !ca_cur ? 2 : rv_cur ? 3 : !ucm_nb ? 4 : ff12_gpu_ui_chk >= 0 ? 5 : c3_in ? 6 : !bkey_ok ? 7 :
                    (ff12_c3 == 2 && c3b_kind(kc.frame)) ? 8 : memcmp(&r->k, &bkey, sizeof bkey) ? 9 : (ff12_gpu_ui_row < 0 && !ca_lok) ? 10 : 11;
            ucm_why[w]++;
        }
        if (ca_cur && !rv_cur && ucm_nb && !dbg && ff12_gpu_ui_chk < 0 && !c3_in && bkey_ok && !ucm_ci(prim, type) &&
            (ff12_c3 != 2 || !c3b_kind(kc.frame)) && !memcmp(&r->k, &bkey, sizeof bkey) && !(ff12_gpu_ui_row < 0 && !ca_lok)) {
            ucm.ok = 1; ucm.hud = gs_hud; ucm.uik = gs_ui_kick; ucm.urow = ff12_gpu_ui_row; ucm.row = ca_lrow; ucm.w = ca_w; ucm.k = r->k;
            ucm.tfr = tr_keyed(&kc); ucm.tag = tr_ptag;
            ucm.prim = prim; ucm.seq = kc_seq; ucm.ev = ff12_gs_ev; ucm.rec = gs_b3_rec; ucm.bser = ca_bser;
            ucm_cnt[1]++;
        }
    }
}
/* the run's converted vertices (cv[0 .. nv), nv <= 1024, ntri > 0) into the batch */
static void tris_bulk(TrisRun *r, int nv, const uint8_t *adc)
{
    Key kcp;                                       /* --triskey: the run's Key read in place, not copied */
    const Key *const kp = b3g_triskey > 0 ? &r->k : (kcp = r->k, &kcp);
    uint32_t prim = r->prim;
    int type = r->type, fst = r->fst, iip = r->iip, keq = r->keq, ntri = r->ntri, keyed = 0;
    float x0 = bb_x0, y0 = bb_y0, x1 = bb_x1, y1 = bb_y1;
    {   /* debug: FF12_TRISHIST=<from frame>: why runs take the per-triangle loop (every 300 frames) */
        static long long from = -2;
        static uint64_t h[8], last;
        if (from == -2) { const char *e = getenv("FF12_TRISHIST"); from = e ? atoll(e) : -1; }
        if (from >= 0 && (long long)hle_frame >= from) {
            h[adc ? 1 : sb_on ? 2 : !bkey_ok || !keq || nnv ? 3 : nbi - sg_nbi + 3 * ntri > BATCH_V ? 4 : 0] += (uint64_t)ntri;
            if (adc) { h[5 + (type == 3 ? 0 : iip ? 1 : 2)] += (uint64_t)ntri; }
            static uint64_t hv, hr, hd;
            if (adc) { hv += (uint64_t)nv; hr++; for (int i = 0; i < nv; i++) hd += adc[i]; }
            if (hle_frame >= last + b1a_iv(300) && hr) LOG("TRISHIST ADC runs %llu, vertices %llu, ADC vertices %llu; list %llu strip/fan iip %llu flat %llu\n",
                (unsigned long long)hr, (unsigned long long)hv, (unsigned long long)hd, (unsigned long long)h[5], (unsigned long long)h[6], (unsigned long long)h[7]);
            if (hle_frame >= last + b1a_iv(300)) {
                last = hle_frame;
                LOG("TRISHIST f%llu: triangles: fast %llu, ADC %llu, soft boundary %llu, key %llu, full %llu\n",
                    (unsigned long long)hle_frame, (unsigned long long)h[0], (unsigned long long)h[1],
                    (unsigned long long)h[2], (unsigned long long)h[3], (unsigned long long)h[4]);
                memset(h, 0, sizeof h);
            }
        }
    }
    /* the triangles drawn (ADC: a triangle whose last vertex has it is not) and the vertices they use */
    static uint8_t used_v[1024];
    int ndraw = ntri;
    if (adc) {
        ndraw = 0;
        memset(used_v, 0, (size_t)nv);
        for (int t = 0; t < ntri; t++) {
            int ia = type == 3 ? 3 * t : type == 5 ? 0 : t, ib = type == 3 ? 3 * t + 1 : t + 1, ic = ib + 1;
            if (adc[ic]) continue;
            ndraw++;
            used_v[ia] = used_v[ib] = used_v[ic] = 1;
        }
        if (!ndraw) return;                    /* (nothing drawn: no flush either) */
    }
    if (!sb_on && (!bkey_ok || nnv || !keq)) {   /* the batch changes at the first triangle: first, then */
        fr_gs(kp, 0);
        if (!crun_cut(kp)) ff12_gpu_flush();       /* (--uinat2 bit 6: a run of a composite batch instead) */
        x0 = bb_x0; y0 = bb_y0; x1 = bb_x1; y1 = bb_y1;
        fr_newkey();
        bkey = *kp; bk_raw();
        kc_eq = !memcmp(&kc, &bkey, sizeof kc); keq = 1;
        bkey_ok = 1;
    }
    if (rv_cur) rv_note();
    if (!sb_on && nbi - sg_nbi + 3 * ndraw <= BATCH_V) {
        /* no flush inside the run: the triangles copied in blocks, the box from the vertices they use (all of a
           strip's or fan's, a list's but its leftover; with ADC those of the triangles drawn) */
        int used = type == 3 ? 3 * ntri : nv;
        if (!adc) {
            if (b1a_putfast > 0) {                 /* --putfast: the extremes as integers (floats of x, y are never NaN or -0: an
                                                      integer / 16 + PUT_BIAS; the sign-folded bits keep their order) */
#define PF_KEY(f) ({ int32_t b_; memcpy(&b_, &(f), 4); b_ ^ ((b_ >> 31) & 0x7FFFFFFF); })
#define PF_VAL(k) ({ int32_t b_ = (k) ^ (((k) >> 31) & 0x7FFFFFFF); float f_; memcpy(&f_, &b_, 4); f_; })
                int32_t kx0 = PF_KEY(cv[0].x), kx1 = kx0, ky0 = PF_KEY(cv[0].y), ky1 = ky0;
                for (int i = 1; i < used; i++) {
                    int32_t kx = PF_KEY(cv[i].x), ky = PF_KEY(cv[i].y);
                    if (kx < kx0) kx0 = kx;
                    if (kx > kx1) kx1 = kx;
                    if (ky < ky0) ky0 = ky;
                    if (ky > ky1) ky1 = ky;
                }
                float fx0 = PF_VAL(kx0), fx1 = PF_VAL(kx1), fy0 = PF_VAL(ky0), fy1 = PF_VAL(ky1);
#ifndef HLE_VITA
                {   /* (host check: the float compares' extremes; NaN is skipped by those, so none expected) */
                    float rx0 = cv[0].x, rx1 = rx0, ry0 = cv[0].y, ry1 = ry0;
                    for (int i = 1; i < used; i++) {
                        if (cv[i].x < rx0) rx0 = cv[i].x;
                        if (cv[i].x > rx1) rx1 = cv[i].x;
                        if (cv[i].y < ry0) ry0 = cv[i].y;
                        if (cv[i].y > ry1) ry1 = cv[i].y;
                    }
                    PF_CHECK(fx0, fy0, fx1, fy1, rx0, ry0, rx1, ry1);
                }
#endif
                if (fx0 < x0) x0 = fx0;
                if (fx1 > x1) x1 = fx1;
                if (fy0 < y0) y0 = fy0;
                if (fy1 > y1) y1 = fy1;
            } else
            for (int i = 0; i < used; i++) {
                if (cv[i].x < x0) x0 = cv[i].x;
                if (cv[i].x > x1) x1 = cv[i].x;
                if (cv[i].y < y0) y0 = cv[i].y;
                if (cv[i].y > y1) y1 = cv[i].y;
            }
            if (prim & 16) ext_add(cv, used, fst);
        } else {                               /* the box and (TME) extents of the vertices used, as ext_add */
            int tme = (prim & 16) != 0;
            float s0 = ex_s0, s1 = ex_s1, t0 = ex_t0, t1 = ex_t1;
            for (int i = 0; i < used; i++) {
                if (!used_v[i]) continue;
                const Vtx *c = &cv[i];
                if (c->x < x0) x0 = c->x;
                if (c->x > x1) x1 = c->x;
                if (c->y < y0) y0 = c->y;
                if (c->y > y1) y1 = c->y;
                if (!tme) continue;
                float es = c->s, et = c->t;
                if (!fst) { float q = c->q != 0.0f ? c->q : 1.0f; es = es / q; et = et / q; }
                if (es < s0) s0 = es;
                if (et < t0) t0 = et;
                if (es > s1) s1 = es;
                if (et > t1) t1 = et;
            }
            ex_s0 = s0; ex_s1 = s1; ex_t0 = t0; ex_t1 = t1;
        }
        Vtx *o = &bv[nbv];
        uint16_t *ix = &bi[nbi];
        static int shared = -1;                /* debug: FF12_GPUIDX=0: strips and fans as separate triangles */
        if (shared < 0) { const char *e = getenv("FF12_GPUIDX"); shared = !(e && !strcmp(e, "0")); }
        if (iip && type != 3 && shared) {      /* a strip / fan: its vertices once, the triangles as indices */
            uint16_t b = (uint16_t)nbv;
            if (!adc) {
                memcpy(o, cv, (size_t)nv * sizeof *o);
                for (int t = 0; t < ntri; t++) {
                    ix[3 * t] = type == 5 ? b : (uint16_t)(b + t);
                    ix[3 * t + 1] = (uint16_t)(b + t + 1);
                    ix[3 * t + 2] = (uint16_t)(b + t + 2);
                }
                nbv += nv;
            } else {                           /* the vertices used only (no more vertices than indices) */
                static uint16_t re[1024];
                int nu = 0;
                for (int i = 0; i < nv; i++)
                    if (used_v[i]) { re[i] = (uint16_t)(b + nu); memcpy(o + nu, cv + i, sizeof *o); nu++; }
                for (int t = 0, w = 0; t < ntri; t++) {
                    if (adc[t + 2]) continue;
                    ix[w++] = re[type == 5 ? 0 : t];
                    ix[w++] = re[t + 1];
                    ix[w++] = re[t + 2];
                }
                nbv += nu;
            }
            nbi += 3 * ndraw;
            bseq = 0;
            stat_draws += (uint64_t)ndraw;
            bb_x0 = x0; bb_y0 = y0; bb_x1 = x1; bb_y1 = y1;
            return;
        }
        if (type == 3 && iip && !adc) memcpy(o, cv, (size_t)used * sizeof *o);
        else if (type == 4 && iip && !adc) for (int t = 0; t < ntri; t++) memcpy(o + 3 * t, cv + t, 3 * sizeof *o);
        else
            for (int t = 0, w = 0; t < ntri; t++) {   /* (built here: the batch's memory is written, not read) */
                int ia = type == 3 ? 3 * t : type == 5 ? 0 : t, ib = type == 3 ? 3 * t + 1 : t + 1, ic = ib + 1;
                if (adc && adc[ic]) continue;
                Vtx tri[3] = {cv[ia], cv[ib], cv[ic]};
                if (!iip) { memcpy(tri[0].c, cv[ic].c, 4); memcpy(tri[1].c, cv[ic].c, 4); }
                if (!iip && gf_cur) tri[0].w = tri[1].w = cv[ic].w;   /* (--fog: F flat as the colour) */
                memcpy(o + 3 * w++, tri, sizeof tri);
            }
        for (int i = 0; i < 3 * ndraw; i++) ix[i] = (uint16_t)(nbv + i);
        nbi += 3 * ndraw;
        nbv += 3 * ndraw;
        stat_draws += (uint64_t)ndraw;
        bb_x0 = x0; bb_y0 = y0; bb_x1 = x1; bb_y1 = y1;
        return;
    }
    for (int t = 0; t < ntri; t++) {
        int ia, ib, ic;
        if (type == 3) { ia = 3 * t; ib = 3 * t + 1; ic = 3 * t + 2; }
        else if (type == 5) { ia = 0; ib = t + 1; ic = t + 2; }
        else { ia = t; ib = t + 1; ic = t + 2; }
        if (adc && adc[ic]) continue;          /* its last vertex has ADC: not drawn */
        if (!bkey_ok || nnv || nbi - sg_nbi + 3 > BATCH_V || (!keyed && !keq)) {
            bb_x0 = x0; bb_y0 = y0; bb_x1 = x1; bb_y1 = y1;
            fr_gs(kp, 1);
            if (!(!keyed && !keq && nbi - sg_nbi + 3 <= BATCH_V && crun_cut(kp))) ff12_gpu_flush();   /* (--uinat2 bit 6) */
            x0 = bb_x0; y0 = bb_y0; x1 = bb_x1; y1 = bb_y1;
            fr_newkey();
            bkey = *kp; bk_raw();
    kc_eq = !memcmp(&kc, &bkey, sizeof kc); keq = 1;
            bkey_ok = 1;
        }
        if (rv_cur) rv_note();
        keyed = 1;
        if (sb_on) {                           /* across a soft boundary: apart from the primitives before it */
            float tx0 = cv[ia].x, tx1 = tx0, ty0 = cv[ia].y, ty1 = ty0;
            const Vtx *cc[2] = {&cv[ib], &cv[ic]};
            for (int i = 0; i < 2; i++) {
                if (cc[i]->x < tx0) tx0 = cc[i]->x;
                if (cc[i]->x > tx1) tx1 = cc[i]->x;
                if (cc[i]->y < ty0) ty0 = cc[i]->y;
                if (cc[i]->y > ty1) ty1 = cc[i]->y;
            }
            if (!(tx0 > sb_x1 || tx1 < sb_x0 || ty0 > sb_y1 || ty1 < sb_y0)) {
                bb_x0 = x0; bb_y0 = y0; bb_x1 = x1; bb_y1 = y1;
                sb_split();
                x0 = bb_x0; y0 = bb_y0; x1 = bb_x1; y1 = bb_y1;
            }
        }
        Vtx o[3] = {cv[ia], cv[ib], cv[ic]};
        if (!iip) { memcpy(o[0].c, cv[ic].c, 4); memcpy(o[1].c, cv[ic].c, 4); }
        if (!iip && gf_cur) o[0].w = o[1].w = cv[ic].w;   /* (--fog: F flat as the colour) */
        memcpy(bv + nbv, o, sizeof o);
        for (int i = 0; i < 3; i++) {          /* the batch's bounding box, as put() keeps it */
            if (o[i].x < x0) x0 = o[i].x;
            if (o[i].x > x1) x1 = o[i].x;
            if (o[i].y < y0) y0 = o[i].y;
            if (o[i].y > y1) y1 = o[i].y;
        }
        if (prim & 16) ext_add(o, 3, fst);
        bi[nbi] = (uint16_t)nbv; bi[nbi + 1] = (uint16_t)(nbv + 1); bi[nbi + 2] = (uint16_t)(nbv + 2);
        nbi += 3;
        nbv += 3;
        stat_draws++;
    }
    bb_x0 = x0; bb_y0 = y0; bb_x1 = x1; bb_y1 = y1;
    return;
}
static void gpu_tris_(uint32_t prim, int ctxt, const GsVertex *v, int nv, const uint8_t *adc)
{
    TrisRun r;
    int uzp = uz_in(1);                            /* (U0) */
    uz_rd = 0;
    tris_key(&r, prim, ctxt, v, nv);
    if (__builtin_expect(ff12_gpu_uiz, 0)) {
        uz_cnt[3] += uz_rd != 0; uz_cnt[6] += uz_rd & 1; uz_cnt[7] += uz_rd >> 1; uz_cnt[8] += (uint64_t)(r.ntri > 0 ? r.ntri : 0);
        uz_cnt[10] += rv_cur != 0; uz_cnt[11] += ca_cur != 0; uz_cnt[12] += r.keq != 0;
        int plain = !uz_rd && !rv_cur && !ca_cur;
        uz_cnt[13] += plain && uz_last.plain && uz_last.prim == prim && uz_last.ctxt == ctxt && uz_last.seq == kc_seq;
        int same = uz_last.prim == prim && uz_last.ctxt == ctxt && uz_last.seq == kc_seq;   /* (K0: the run after one with the same PRIM and kc) */
        uz_cnt[14] += same;
        uz_cnt[15] += same && ca_cur && uz_last.ca;
        uz_cnt[16] += same && ca_cur && uz_last.ca && uz_last.row == ca_lrow;
        uz_cnt[17] += same && ca_cur && uz_last.ca && uz_last.row == ca_lrow && rv_cur == uz_last.rv;
        uz_cnt[18] += ca_cur && !uz_rd;           /* (an atlas key that read no vertex) */
        {   /* (K0: what an atlas memo as --kickmemo's could take: both runs' atlas key without reading vertices or an rv rectangle, the same PRIM, kc, row) */
            int ci = (prim & (16 | 256)) == (16 | 256) && ((kc.clamp & 3) == 2 || ((kc.clamp >> 2) & 3) == 2) && keynorm_on() && (prim & 7) >= 3;
            int pl = ca_cur && !rv_cur && !uz_rd && !ci;
            uz_cnt[23] += same && pl && uz_last.pl && uz_last.row == ca_lrow;
            uz_cnt[24] += same && !uz_rd && !uz_last.rd;   /* (same kc, neither run read vertices) */
            uz_cnt[25] += rv_cur != 0 && !uz_rd;
            uz_last.pl = pl; uz_last.rd = uz_rd;
        }
        uz_last.prim = prim; uz_last.ctxt = ctxt; uz_last.seq = kc_seq; uz_last.plain = plain;
        uz_last.ca = ca_cur; uz_last.rv = rv_cur; uz_last.row = ca_lrow;
    }
    uz_out(uzp);
    Key kcp;
    const Key *const kp = b3g_triskey > 0 ? &r.k : (kcp = r.k, &kcp);
    int type = r.type, fst = r.fst, iip = r.iip, keq = r.keq, zpsm = r.zpsm, ntri = r.ntri, keyed = 0;
    static int bulk = -1;                          /* debug: FF12_GPUBULK=0: one put() per triangle corner (as before) */
    if (bulk < 0) { const char *e = getenv("FF12_GPUBULK"); bulk = !(e && !strcmp(e, "0")); }
    if (uism_hit) {                                /* --uinat2 bit 5 (S1b-4): a memo run's strip of 4 FST vertices (keq, no ADC, no soft
                                                      boundary) as tris_bulk's no-flush path appends it - the same vertices, indices,
                                                      box, extents and counters, without its general steps */
        uism_hit = 0;
        if (uisf_on < 0) { extern int ff12_uinat2(void); uisf_on = (ff12_uinat2() & 32) != 0; }
        static int shared = -1;
        if (shared < 0) { const char *e = getenv("FF12_GPUIDX"); shared = !(e && !strcmp(e, "0")); }
        if (uisf_on && bulk && nv == 4 && type == 4 && fst && !adc && !sb_on && keq && bkey_ok && !nnv && shared && nbi - sg_nbi + 6 <= BATCH_V) {
            Vtx c4[4];
            float x0 = bb_x0, y0 = bb_y0, x1 = bb_x1, y1 = bb_y1;
            for (int i = 0; i < 4; i++) {
                const GsVertex *x = &v[i];
                Vtx *o = &c4[i];
                o->x = x->x / 16.0f + (0.5f - 1.0f / 64.0f);
                o->y = x->y / 16.0f + (0.5f - 1.0f / 64.0f);
                o->z = zf(x->z, zpsm);
                o->c[0] = x->r; o->c[1] = x->g; o->c[2] = x->b; o->c[3] = x->a;
                o->s = x->u / 16.0f; o->t = x->v / 16.0f;
                o->w = ca_w;
                memcpy(&o->q, rv_pk, 8);
                if (o->x < x0) x0 = o->x;
                if (o->x > x1) x1 = o->x;
                if (o->y < y0) y0 = o->y;
                if (o->y > y1) y1 = o->y;
            }
            rv_note();
            ext_add(c4, 4, 1);
            if (iip) {
                Vtx *ob = &bv[nbv];
                uint16_t *ix = &bi[nbi];
                uint16_t b = (uint16_t)nbv;
                memcpy(ob, c4, sizeof c4);
                ix[0] = b; ix[1] = (uint16_t)(b + 1); ix[2] = (uint16_t)(b + 2);
                ix[3] = (uint16_t)(b + 1); ix[4] = (uint16_t)(b + 2); ix[5] = (uint16_t)(b + 3);
                nbv += 4; nbi += 6;
                bseq = 0;
            } else {
                Vtx t6[6] = {c4[0], c4[1], c4[2], c4[1], c4[2], c4[3]};
                memcpy(t6[0].c, c4[2].c, 4); memcpy(t6[1].c, c4[2].c, 4);
                memcpy(t6[3].c, c4[3].c, 4); memcpy(t6[4].c, c4[3].c, 4);
                memcpy(&bv[nbv], t6, sizeof t6);
                uint16_t *ix = &bi[nbi];
                for (int i = 0; i < 6; i++) ix[i] = (uint16_t)(nbv + i);
                nbi += 6; nbv += 6;
            }
            stat_draws += 2;
            bb_x0 = x0; bb_y0 = y0; bb_x1 = x1; bb_y1 = y1;
            uisf_st[0]++;
            if (uism.ok) uism_end();
            return;
        }
        uisf_st[1]++;
    }
    if (bulk && nv <= 1024 && ntri > 0) {
        int uzc = uz_in(2);                        /* (U0) */
        for (int i = 0; i < nv; i++) {
            const GsVertex *x = &v[i];
            Vtx *o = &cv[i];
            o->x = x->x / 16.0f + (0.5f - 1.0f / 64.0f);
            o->y = x->y / 16.0f + (0.5f - 1.0f / 64.0f);
            o->z = zf(x->z, zpsm);
            o->c[0] = x->r; o->c[1] = x->g; o->c[2] = x->b; o->c[3] = x->a;
            if (fst) { o->s = x->u / 16.0f; o->t = x->v / 16.0f; o->q = 1.0f; }
            else { o->s = x->s; o->t = x->t; o->q = x->q; }
            o->w = ca_cur ? ca_w : gf_cur ? (float)x->f : 1.0f;   /* (--clutatlas: the palette's row; --fog: F) */
            if (rv_cur) memcpy(&o->q, rv_pk, 8);   /* (--glyphbatch: the rectangle) */
        }
        uz_out(uzc);
        int uzb = uz_in(3);
        tris_bulk(&r, nv, adc);
        uz_out(uzb);
        if (uism_on > 0 && uism.ok) uism_end();   /* (--uinat2 bit 4: the state the memo holds for) */
        return;
    }
    if (__builtin_expect(ff12_gpu_uiz, 0)) uz_cnt[9]++;
    for (int t = 0; t < ntri; t++) {
        if (adc && adc[type == 3 ? 3 * t + 2 : t + 2]) continue;   /* its last vertex has ADC: not drawn */
        if (!bkey_ok || nnv || nbi - sg_nbi + 3 > BATCH_V || (!keyed && !keq)) {
            fr_gs(kp, 1);
            ff12_gpu_flush();
            fr_newkey();
            bkey = *kp; bk_raw();
        kc_eq = !memcmp(&kc, &bkey, sizeof kc); keq = 1;
            bkey_ok = 1;
        }
        keyed = 1;
        const GsVertex *a, *b, *c;
        if (type == 3) { a = &v[3 * t]; b = &v[3 * t + 1]; c = &v[3 * t + 2]; }
        else if (type == 5) { a = &v[0]; b = &v[t + 1]; c = &v[t + 2]; }
        else { a = &v[t]; b = &v[t + 1]; c = &v[t + 2]; }
        const GsVertex *tri[3] = {a, b, c};
        put_begin((prim & 16) != 0);
        for (int i = 0; i < 3; i++) {
            const GsVertex *x = tri[i];
            put(x, x->x / 16.0f, x->y / 16.0f, zf(x->z, zpsm), iip ? x : c, fst ? x->u / 16.0f : x->s,
                fst ? x->v / 16.0f : x->t, x->q, fst);
        }
        put_end();
        stat_draws++;
    }
}

/* --gspath (ff12_gpu.h): the run ff12_gpu_tris would make, its vertices read from the GIF data */
int ff12_gspath = -1;
static void gsp_vtx(uint32_t prim, int ctxt, const Vtx *v, int nv, const uint8_t *adc);
#define PK_QW(in, q) ((in)->mem + 16 * ((q) & 0x3FF))
static inline void pk_vtx(const FF12PkIn *in, uint32_t b, int zpsm, int fst, int wf, float w, Vtx *o)
{   /* one vertex as gpu_tris_ converts the GsVertex gif_fast_tris / gif_fast_any build (o: cached or batch memory) */
    uint32_t st[4], cl[4], xyz[4];
    memcpy(st, PK_QW(in, b), 16);
    memcpy(cl, PK_QW(in, b + 1), 16);
    memcpy(xyz, PK_QW(in, b + 2), 16);
    Vtx v;
    v.x = (float)((int32_t)(xyz[0] & 0xFFFF) - in->ox) / 16.0f + (0.5f - 1.0f / 64.0f);
    v.y = (float)((int32_t)(xyz[1] & 0xFFFF) - in->oy) / 16.0f + (0.5f - 1.0f / 64.0f);
    v.z = ff12_gpu_zf(in->xyz2 ? xyz[2] : (xyz[2] >> 4) & 0xFFFFFF, zpsm);
    v.c[0] = (uint8_t)cl[0]; v.c[1] = (uint8_t)cl[1]; v.c[2] = (uint8_t)cl[2]; v.c[3] = (uint8_t)cl[3];
    if (fst) { v.s = in->fs; v.t = in->ft; v.q = 1.0f; }
    else { memcpy(&v.s, &st[0], 4); memcpy(&v.t, &st[1], 4); memcpy(&v.q, &st[2], 4); }
    v.w = !wf ? w : in->xyz2 ? in->ff : (float)(uint8_t)(xyz[3] >> 4);
    memcpy(o, &v, sizeof v);
}
/* --ring2 (ring2 2026-11-06): vertex i of a compact tag (FF12PkIn cv: 24 bytes a vertex, ff12_gpu.h) - the same Vtx */
static inline void pk_vtxc(const FF12PkIn *in, uint32_t i, int zpsm, int fst, int wf, float w, Vtx *o)
{
    const uint8_t *p = in->cv + 24 * i;            /* (word loads: no copy through the stack) */
    uint32_t xy, zf;
    memcpy(&xy, p + 16, 4);
    memcpy(&zf, p + 20, 4);
    Vtx v;
    v.x = (float)((int32_t)(xy & 0xFFFF) - in->ox) / 16.0f + (0.5f - 1.0f / 64.0f);
    v.y = (float)((int32_t)(xy >> 16) - in->oy) / 16.0f + (0.5f - 1.0f / 64.0f);
    v.z = ff12_gpu_zf(in->xyz2 ? zf : zf & 0xFFFFFF, zpsm);
    memcpy(v.c, p + 12, 4);
    if (fst) { v.s = in->fs; v.t = in->ft; v.q = 1.0f; }
    else { memcpy(&v.s, p, 4); memcpy(&v.t, p + 4, 4); memcpy(&v.q, p + 8, 4); }
    v.w = !wf ? w : in->xyz2 ? in->ff : (float)(zf >> 24);
    memcpy(o, &v, sizeof v);
}
/* batch 11 PK1 (--p1cbulk, ff12_gs.c path1_kick_c): a --gspath run's key kept for the next one (pkm). A later run
   of the same PRIM and context with no GS-side entry between (ff12_gs_ev, gs_b3_rec), the key cache as it was (kc_seq,
   its key and CLUT versions), no flush since (ca_bser) and the atlas lookup's row as it was takes that key without
   tris_key's steps: the steps would make the same key from the same state (as --kickmemo's atlas case for gpu_draw_,
   batch 2 G). tris_key's side effects are made as the steps make them (ff12_gs_ev, rv_cur, ca_cur, ca_last_row, ca_w,
   tr_ptag, gf_cur, key_soft). Not taken (0, nothing done): --uicamemo, --pinkfb, --keyver 2, --triskey 2, --dofrt's check,
   a light mask pending (c3_before), --ptskip 8 / 16, a UI row, FF12_KEYCACHE=0, a key not equal to the batch's (the
   flush and rva_upgrade: tris_key's way). --p1cbulk 2 (check): every --gspath run computes the memo's key before
   tris_key and compares (P1CBULK MISMATCH, LOUD) */
extern int ff12_p1cbulk;                           /* (ff12_gs.c) */
static struct { TrisRun r; uint32_t prim, ev, b3, bser, kseq; int ctxt, ok, ca, row, tag, gf; float caw; } pkm;
static uint64_t pkm_st[6];                         /* continued runs, refused (pk_cont), check: compared, MISMATCHES, would have been refused */
static int pkm_kcoff = -1;
static void pkm_note(const TrisRun *r, uint32_t prim, int ctxt)   /* (after tris_key: before ca_done clears ca_cur) */
{
    if (pkm.ok == 2) {                             /* (--p1cbulk 2: what pkm_take would have made, against tris_key's) */
        int gf = (pkm.r.k.prim_bits & 32) && !pkm.ca && gf_ok();
        int bad = memcmp(&r->k, &pkm.r.k, sizeof r->k) || !r->keq || r->zpsm != pkm.r.zpsm || r->fst != pkm.r.fst ||
                  r->iip != pkm.r.iip || r->type != pkm.r.type || rv_cur || ca_cur != pkm.ca || gf_cur != gf ||
                  (pkm.ca && (ca_lrow != pkm.row || ca_w != pkm.caw || tr_ptag != pkm.tag)) || ca_last_row != -1;
        if (bad) {
            pkm_st[3]++;
            static int lim = 20;
            if (lim > 0) {
                lim--;
                LOG("P1CBULK MISMATCH f%llu: prim %03x keq %d ca %d/%d row %d/%d tag %d/%d gf %d/%d rv %d key %s\n",
                    (unsigned long long)hle_frame, prim, r->keq, ca_cur, pkm.ca, ca_lrow, pkm.row, tr_ptag, pkm.tag, gf_cur, gf,
                    rv_cur, memcmp(&r->k, &pkm.r.k, sizeof r->k) ? "differs" : "same");
            }
        }
    }
    pkm.r = *r; pkm.prim = prim; pkm.ctxt = ctxt; pkm.kseq = kc_seq;
    pkm.ca = ca_cur; pkm.row = ca_lrow; pkm.caw = ca_w; pkm.tag = tr_ptag; pkm.gf = gf_cur;
    pkm.ok = 1;
}
static void pkm_end(void) { pkm.ev = ff12_gs_ev; pkm.b3 = gs_b3_rec; pkm.bser = ca_bser; }
/* the memo's key for a run of prim / ctxt / nv now: 1 (*keq, *tag: the --tfrows tag ca_key would take) or 0 */
static int pkm_can(uint32_t prim, int ctxt, int *keq, int *tag)
{
    if (!pkm.ok || prim != pkm.prim || ctxt != pkm.ctxt || ff12_gs_ev != pkm.ev || gs_b3_rec != pkm.b3 || ca_bser != pkm.bser)
        return 0;
    if (pkm_kcoff < 0) { const char *e = getenv("FF12_KEYCACHE"); pkm_kcoff = e && !strcmp(e, "0"); }
    uint32_t bits = prim & (ff12_fog > 0 ? 16 | 32 | 64 | 256 : 16 | 64 | 256);
    if (pkm_kcoff || kc_seq != pkm.kseq || kc_ctxt != ctxt || kc_ver != gs_key_ver || kc_bits != bits || kc_cv != gs_clut_ver)
        return 0;
    if (k6_ucm > 0 || ff12_pinkfb || ff12_keyver > 1 || b3g_triskey >= 2 || (gs_dofchk_ctany && (prim & 16)) ||
        (c3_nseg && !c3_in) || (ff12_ptskip & 24) || ff12_gpu_ui_row >= 0 || ff12_gpu_ui_chk >= 0 || ff12_gpu_uiz)
        return 0;
    int tg = -1;
    if (pkm.ca) {
        if (ca_lver != gs_clut_ver || ca_lrow != pkm.row || !ca_lok) return 0;   /* (ca_key's cached lookup: that row) */
        if (tr_keyed(&kc)) {                       /* (as ca_key: the tag, and the key's kpad with it) */
            tg = tr_tag;
            if (!tr_has(ca_lrow) && tr_n >= ff12_tfrows) tg ^= 1;
        }
        if (tg != pkm.tag) return 0;
    }
    int q = pkm.ca ? bkey_ok && !memcmp(&pkm.r.k, &bkey, sizeof bkey) : kc_eq;   /* (tris_key's keq after its steps) */
    if (!q) return 0;
    *keq = q;
    *tag = tg;
    return 1;
}
static void pkm_take(TrisRun *r, int nv, int tag)  /* tris_key's work for the memo's key */
{
    B2G_CEN(11);
    CH0_EV();                                  /* (B2: GS-side work) */
    if (ff12_c3 == 2) c3b_note(gs_regs.frame[pkm.ctxt]);   /* (key_cur's: a repeat changes nothing) */
    rv_cur = 0;
    ca_cur = 0;
    ca_last_row = -1;
    if (pkm.ca) { tr_ptag = tag; ca_cur = 1; ca_w = (float)ca_lrow; }
    gf_cur = (pkm.r.k.prim_bits & 32) && !ca_cur && !rv_cur && gf_ok();
    if (bkey_ok && nbv && !nnv && keynorm_on()) key_soft();
    *r = pkm.r;
    r->keq = 1;
    r->ntri = r->type == 3 ? nv / 3 : nv - 2;
}
static void pkm_check_pre(uint32_t prim, int ctxt, int nv)   /* (--p1cbulk 2: before tris_key; pkm_check after it) */
{
    int keq, tag;
    pkm_st[2]++;
    if (!pkm_can(prim, ctxt, &keq, &tag)) { pkm_st[4]++; pkm.ok = 0; return; }
    pkm.ok = 2;                                    /* (compared in pkm_note) */
    pkm.tag = tag;
    (void)nv;
}
/* the run's vertices into the batch once its key is made (ff12_gpu_pk_run, ff12_gpu_pk_cont) */
static inline __attribute__((always_inline)) int pk_emit(TrisRun *r, uint32_t prim, int ctxt, const FF12PkIn *in, int *ndraw_out,
                                                         int nv, int type, int ntri, int gp, int pf, int pf2, int nodirect)
{
    const uint8_t *cvp = in->cv;
#define PKV(i, o) (cvp ? pk_vtxc(in, (uint32_t)(i), zpsm, fst, wf, w, (o)) \
                       : pk_vtx(in, in->base + 3 * (uint32_t)(i), zpsm, fst, wf, w, (o)))
    int zpsm = r->zpsm, fst = r->fst, wf = !ca_cur && gf_cur;
    float w = ca_cur ? ca_w : 1.0f;
    static uint8_t adc[1024];
    int ndraw = ntri, any_adc = 0, scanned = 0;
    /* --gspath bit 32: an IIP strip or list straight into the batch's memory - the ADC bits first (what is drawn, which
       vertices it uses), then the vertices used converted into the batch with the box and extents as tris_bulk keeps
       them (the same vertices, order, indices); else (a flat or fan run, a soft boundary, no room, the profile's
       pixels) the vertices into cv and tris_bulk */
    int direct = (gp & 32) && !nodirect && r->iip && (type == 3 || type == 4) && !sb_on;
    if (direct) {
        ndraw = 0;
        scanned = 1;
        if (cvp)                                   /* (--ring2: the ADC bits apart, a byte each) */
            for (int i = 0; i < nv; i++) { adc[i] = in->cadc[i]; any_adc |= adc[i]; }
        else
        for (int i = 0; i < nv; i++) {
            uint32_t w3, b = in->base + 3 * (uint32_t)i;
            if (pf2) { __builtin_prefetch(PK_QW(in, b + 24)); __builtin_prefetch(PK_QW(in, b + 26)); }
            else if (pf) __builtin_prefetch(PK_QW(in, b + 12));
            memcpy(&w3, PK_QW(in, b + 2) + 12, 4);
            adc[i] = (uint8_t)((w3 >> 15) & 1);
            any_adc |= adc[i];
        }
        for (int t = 0; t < ntri; t++) ndraw += !adc[type == 3 ? 3 * t + 2 : t + 2];
        if (!ndraw) {                              /* (nothing drawn: no flush either - tris_bulk's return) */
            *ndraw_out = 0;
            ca_done();
            if (ff12_gsp_act) {                    /* (its vertices counted: their x, y) */
                for (int i = 0; i < nv; i++) PKV(i, &cv[i]);
                gsp_vtx(r->prim, ctxt, cv, nv, adc);
            }
            return 1;
        }
        int fl = !bkey_ok || nnv || !r->keq;
        if (fl) {                                  /* (as tris_bulk: the batch changes at the first triangle) */
            fr_gs(&r->k, 0);
            ff12_gpu_flush();
            fr_newkey();
            bkey = r->k; bk_raw();
            kc_eq = !memcmp(&kc, &bkey, sizeof kc);
            r->keq = 1;
            bkey_ok = 1;
        }
        if (nbi - sg_nbi + 3 * ndraw > BATCH_V) direct = 0;   /* (no room: tris_bulk, its flush made) */
    }
    if (!direct && cvp) {                          /* (--ring2: compact vertices) */
        for (int i = 0; i < nv; i++) {
            if (pf | pf2) __builtin_prefetch(cvp + 24 * (i + 8));
            pk_vtxc(in, (uint32_t)i, zpsm, fst, wf, w, &cv[i]);
            if (!scanned) { adc[i] = in->cadc[i]; any_adc |= adc[i]; }
        }
    } else if (!direct) {
        Vtx *o = cv;
        uint32_t b = in->base;
        for (int i = 0; i < nv; i++, o++, b += 3) {
            if (pf) __builtin_prefetch(PK_QW(in, b + 12));   /* (bit 4: 4 vertices ahead) */
            if (pf2) { __builtin_prefetch(PK_QW(in, b + 24)); __builtin_prefetch(PK_QW(in, b + 26)); }   /* (bit 8) */
            pk_vtx(in, b, zpsm, fst, wf, w, o);
            if (!scanned) {
                uint32_t w3;
                memcpy(&w3, PK_QW(in, b + 2) + 12, 4);
                adc[i] = (uint8_t)((w3 >> 15) & 1);
                any_adc |= adc[i];
            }
        }
    }
    if (!direct) {
        tris_bulk(r, nv, any_adc ? adc : NULL);
        if (any_adc) { ndraw = 0; for (int t = 0; t < ntri; t++) ndraw += !adc[type == 3 ? 3 * t + 2 : t + 2]; }
        *ndraw_out = ndraw;
        ca_done();
        if (ff12_gsp_act) gsp_vtx(r->prim, ctxt, cv, nv, any_adc ? adc : NULL);
        return 1;
    }
    /* direct: the used vertices (a strip's: of a triangle drawn; a list's: of its triangles drawn) */
    float x0 = bb_x0, y0 = bb_y0, x1 = bb_x1, y1 = bb_y1;
    float s0 = ex_s0, s1 = ex_s1, t0 = ex_t0, t1 = ex_t1;
    int tme = (prim & 16) != 0, gsp = ff12_gsp_act, nu = 0;
    Vtx *o = &bv[nbv];
    uint16_t *ix = &bi[nbi];
    uint16_t base = (uint16_t)nbv;
    static uint16_t re[1024];
    int lim = type == 3 ? 3 * ntri : nv;
    for (int i = 0; i < lim; i++) {
        uint32_t b = in->base + 3 * (uint32_t)i;   /* (its lines fetched by the ADC pass) */
        int used = type == 3 ? !adc[3 * (i / 3) + 2]
                             : (i >= 2 && !adc[i]) || (i + 1 >= 2 && i + 1 < nv && !adc[i + 1]) || (i + 2 < nv && !adc[i + 2]);
        if (!used) continue;
        Vtx v;
        if (cvp) {
            if (pf | pf2) __builtin_prefetch(cvp + 24 * (i + 8));
            pk_vtxc(in, (uint32_t)i, zpsm, fst, wf, w, &v);
        } else pk_vtx(in, b, zpsm, fst, wf, w, &v);
        if (v.x < x0) x0 = v.x;
        if (v.x > x1) x1 = v.x;
        if (v.y < y0) y0 = v.y;
        if (v.y > y1) y1 = v.y;
        if (tme) {
            float es = v.s, et = v.t;
            if (!fst) { float q = v.q != 0.0f ? v.q : 1.0f; es = es / q; et = et / q; }
            if (es < s0) s0 = es;
            if (et < t0) t0 = et;
            if (es > s1) s1 = es;
            if (et > t1) t1 = et;
        }
        if (gsp) { cv[i].x = v.x; cv[i].y = v.y; }   /* (the profile's pixels) */
        memcpy(o + nu, &v, sizeof v);
        re[i] = (uint16_t)(base + nu);
        nu++;
    }
    if (tme) { ex_s0 = s0; ex_s1 = s1; ex_t0 = t0; ex_t1 = t1; }
    if (type == 4)
        for (int t = 0, k = 0; t < ntri; t++) {
            if (adc[t + 2]) continue;
            ix[k++] = re[t];
            ix[k++] = re[t + 1];
            ix[k++] = re[t + 2];
        }
    else
        for (int i = 0; i < 3 * ndraw; i++) ix[i] = (uint16_t)(nbv + i);   /* (a list: its triangles' vertices in turn) */
    nbi += 3 * ndraw;
    nbv += nu;
    if (type == 4) bseq = 0;                       /* (tris_bulk: a strip's shared indices; a list keeps bseq) */
    stat_draws += (uint64_t)ndraw;
    bb_x0 = x0; bb_y0 = y0; bb_x1 = x1; bb_y1 = y1;
    *ndraw_out = ndraw;
    ca_done();
    if (gsp) gsp_vtx(r->prim, ctxt, cv, nv, any_adc ? adc : NULL);
    return 1;
#undef PKV
}
int ff12_gpu_pk_run(uint32_t prim, int ctxt, const FF12PkIn *in, int *ndraw_out)
{
    static int dbg = -1;                           /* (the debug logs that read GsVertex: FF12_RCLOG, FF12_TRISDUMP;
                                                      FF12_GPUBULK=0; FF12_TRISHIST and FF12_GPUIDX=0: no direct path) */
    static int nodirect;
    if (dbg < 0) {
        const char *e = getenv("FF12_GPUBULK"), *x = getenv("FF12_GPUIDX");
        dbg = (getenv("FF12_RCLOG") && atoi(getenv("FF12_RCLOG")) > 0) || (e && !strcmp(e, "0"));
#ifndef HLE_VITA
        dbg |= getenv("FF12_TRISDUMP") != NULL;
#endif
        nodirect = getenv("FF12_TRISHIST") != NULL || (x && !strcmp(x, "0"));
    }
    int nv = in->nv, type = (int)(prim & 7), ntri = type == 3 ? nv / 3 : nv - 2;
    if (dbg || ntri <= 0 || nv > 1024 || type < 3 || type > 5 || (prim & (16 | 256)) == (16 | 256)) return 0;
    if (ff12_e4rings != 0 || (ff12_uicull && gs_ui_kick) || ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return 0;
    B2G_CEN(12);
    int gp = ff12_gspath, pf = (gp & 4) != 0, pf2 = (gp & 8) != 0;
    const uint8_t *cvp = in->cv;                   /* (--ring2: a compact tag's vertices, 24 bytes each) */
    if (cvp) {                                     /* (the first vertices, the next tag's first lines) */
        if (pf | pf2) {
            uint32_t e = 24u * (uint32_t)(nv < 8 ? nv : 8), nx = (24u * (uint32_t)nv + 15u) & ~15u;
            for (uint32_t q = 0; q < e; q += 32) __builtin_prefetch(cvp + q);
            __builtin_prefetch(cvp + nx);
            __builtin_prefetch(cvp + nx + 32);
        }
    } else if (pf2) {                                     /* (bit 8: the first vertices' lines fetched during the key's work,
                                                      the next tag's first lines too) */
        uint32_t e = in->base + 3 * (uint32_t)(nv < 6 ? nv : 6);
        for (uint32_t q = in->base; q < e; q += 2) __builtin_prefetch(PK_QW(in, q));
        uint32_t nx = in->base + 3 * (uint32_t)nv;
        __builtin_prefetch(PK_QW(in, nx));
        __builtin_prefetch(PK_QW(in, nx + 2));
    }
    TrisRun r;
    if (__builtin_expect(ff12_p1cbulk & 2, 0)) pkm_check_pre(prim, ctxt, nv);   /* (--p1cbulk 2: the memo's key, then compared) */
    tris_key(&r, prim, ctxt, NULL, nv);            /* (rv_key, clamp_inside: TME + FST only; rv_cur stays 0) */
    if (__builtin_expect(ff12_p1cbulk & 3, 0)) pkm_note(&r, prim, ctxt);
    int ok = pk_emit(&r, prim, ctxt, in, ndraw_out, nv, type, ntri, gp, pf, pf2, nodirect);
    if (__builtin_expect(ff12_p1cbulk & 3, 0)) pkm_end();
    return ok;
}
/* --p1cbulk 1 (ff12_gpu.h): ff12_gpu_pk_run with the memo's key (pkm above); 0: not taken, nothing done */
int ff12_gpu_pk_cont(uint32_t prim, int ctxt, const FF12PkIn *in, int *ndraw_out)
{
    int nv = in->nv, type = (int)(prim & 7), ntri = type == 3 ? nv / 3 : nv - 2, keq, tag;
    if (ntri <= 0 || nv > 1024 || ff12_e4rings != 0 || (ff12_uicull && gs_ui_kick) || ff12_gsp_skipped(prim, gs_regs.tex0[ctxt]) ||
        !pkm_can(prim, ctxt, &keq, &tag)) {
        pkm_st[1]++;
        return 0;
    }
    B2G_CEN(12);
    int gp = ff12_gspath, pf = (gp & 4) != 0, pf2 = (gp & 8) != 0;
    const uint8_t *cvp = in->cv;
    if (cvp && (pf | pf2)) {                       /* (as ff12_gpu_pk_run) */
        uint32_t e = 24u * (uint32_t)(nv < 8 ? nv : 8), nx = (24u * (uint32_t)nv + 15u) & ~15u;
        for (uint32_t q = 0; q < e; q += 32) __builtin_prefetch(cvp + q);
        __builtin_prefetch(cvp + nx);
        __builtin_prefetch(cvp + nx + 32);
    }
    static int nodirect = -1;                      /* (as ff12_gpu_pk_run's) */
    if (nodirect < 0) { const char *x = getenv("FF12_GPUIDX"); nodirect = getenv("FF12_TRISHIST") != NULL || (x && !strcmp(x, "0")); }
    TrisRun r;
    pkm_take(&r, nv, tag);
    pkm_st[0]++;
    int ok = pk_emit(&r, prim, ctxt, in, ndraw_out, nv, type, ntri, gp, pf, pf2, nodirect);
    pkm_end();
    return ok;
}
void ff12_gpu_pk_stats(uint64_t v[6]) { memcpy(v, pkm_st, sizeof pkm_st); }

/* triangles in clip space, for the GPU to clip (a native render mode's triangles that cross the guard band: the PS2
   clipped them with VU1 code). Per vertex: x, y, z, w as the VU's transform made them (GS screen coordinates times
   w), colour, and S T Q times w (the GS's screen-linear S / Q comes out of the GPU's perspective interpolation). The
   triangles' pixels are counted as drawn within the scissor. */
static void gpu_tris_h_(uint32_t prim, int ctxt, const GsHVertex *v, int nv);
void ff12_gpu_tris_h(uint32_t prim, int ctxt, const GsHVertex *v, int nv)
{
    if (ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip) */
    gpu_tris_h_(prim, ctxt, v, nv);
    if (ff12_gsp_act) gsp_h(prim, ctxt, v, nv);
}
static void gpu_tris_h_(uint32_t prim, int ctxt, const GsHVertex *v, int nv)
{
    PK_SYNC();
    FX_SYNC();
    CH0_EV();                                  /* (B2: GS-side work) */
    if ((prim & 32) && ff12_fog > 0) { prim &= ~32u; cnt_fog_h++; }   /* (--fog: clip space - W is the position's: no fog) */
    Key k;
    key_cur(&k, prim, ctxt);
    int type = (int)(prim & 7), iip = (prim & 8) != 0;
    int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
    float zk = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    float ox = (float)(gs_regs.xyoffset[ctxt] & 0xFFFF) / 16.0f, oy = (float)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    const float bias = 0.5f - 1.0f / 64.0f;        /* as put() */
    int ntri = type == 3 ? nv / 3 : nv - 2;
    int keyed = 0;
    if (kc_eq && bkey_ok && nbv && !nnv && keynorm_on()) key_soft();
    for (int t = 0; t < ntri; t++) {
        const GsHVertex *a, *b, *cc;
        if (type == 3) { a = &v[3 * t]; b = &v[3 * t + 1]; cc = &v[3 * t + 2]; }
        else if (type == 5) { a = &v[0]; b = &v[t + 1]; cc = &v[t + 2]; }
        else { a = &v[t]; b = &v[t + 1]; cc = &v[t + 2]; }
        {   /* no area on the screen (its vertices' x y w are linearly dependent): the PS2's clipper draws nothing;
               the GPU's could make a huge sliver of it where w crosses 0 */
            double det = (double)a->x * ((double)b->y * cc->w - (double)b->w * cc->y) -
                         (double)a->y * ((double)b->x * cc->w - (double)b->w * cc->x) +
                         (double)a->w * ((double)b->x * cc->y - (double)b->y * cc->x);
            double na = fabs(a->x) + fabs(a->y) + fabs(a->w), nb = fabs(b->x) + fabs(b->y) + fabs(b->w),
                   nc = fabs(cc->x) + fabs(cc->y) + fabs(cc->w);
            if (!(fabs(det) > 1e-5 * na * nb * nc)) continue;
        }
        if (sb_on && !keyed) sb_split();          /* clip space: no box to keep apart */
        if (!bkey_ok || nnv || nbi - sg_nbi + 3 > BATCH_V || (!keyed && !kc_eq)) {
            fr_gs(&k, 1);
            ff12_gpu_flush();
            fr_newkey();
            bkey = k; bk_raw();
        kc_eq = 1;
            bkey_ok = 1;
        }
        keyed = 1;
        const GsHVertex *tri[3] = {a, b, cc};
        Vtx t3[3];
        for (int i = 0; i < 3; i++) {
            const GsHVertex *s = tri[i], *col = iip ? s : cc;
            bi[nbi++] = (uint16_t)(nbv + i);
            Vtx *o = &t3[i];
            o->x = s->x - ox * s->w + bias * s->w;
            o->y = s->y - oy * s->w + bias * s->w;
            o->z = s->z * zk;
            o->w = s->w;
            o->c[0] = col->r; o->c[1] = col->g; o->c[2] = col->b; o->c[3] = col->a;
            o->s = s->s; o->t = s->t; o->q = s->q;
        }
        memcpy(bv + nbv, t3, sizeof t3);
        nbv += 3;
        if (prim & 16) ext_add(t3, 3, (prim & 256) != 0);
        stat_draws++;
    }
    if (ntri > 0) {                                /* clipped to the scissor in the flush's marking */
        bb_x0 = -1e9f; bb_y0 = -1e9f; bb_x1 = 1e9f; bb_y1 = 1e9f;
    }
}

/* ------------------------------------------------------------------ --c3 1: the light masks' projection, approximate
   Option C stage C3 (RENDERER_C.md, ENGINE_MAP §7). The game draws each shadow caster's light mask (64 x 64: silhouette
   into 1fc, 9-sprite blur into 1fe, channel shuffle, tint) and then projects it onto the ground by redrawing all the
   visible receivers (f66ab@6e8, ff12_native6e8.c) into the frame: per caster a return to the frame target and a full
   receiver redraw. With --c3 1 the VIF1 side marks the projection's native triangles (BeNative.par[3] = 3) and they are
   not drawn as they come:
   - per caster (a new one: anything else was drawn since the last marked call) its mask texture - the render target
     TEX0 names - is copied into a snapshot of its own, once, when its first triangle is kept;
   - a triangle whose three vertices' S/Q (or T/Q) all lie on one side of the mask ([0, 1]) is dropped: it samples only
     the mask's border (no shadow) - the footprint cull;
   - the kept triangles wait with their GS state (Key) and are drawn, each caster's from its snapshot, right before
     the next draw into (or sampling) the frame target, a B2 / cenv record, a copy / read / upload touching it, or the
     display: one return to the frame for all casters, the light masks' targets in between.
   Approximate (the user's rule for effect passes, 2026-10-23): the casters' projections blend in the same order, but
   a triangle sampling only the mask's clamped border is not drawn (no change where that border is 0, as the blur
   leaves it), and the projection goes through the GPU form (as --native6e8 3: float-level differences). The GS model
   sees the frame's pages drawn later (before anything reads or draws them). Default 0, host FF12_C3=1. */
int ff12_c3 = -1;
uint16_t ff12_gsp_c3slot;                         /* (--gsprog: C3PROJ@3, made by the VIF1 side's first projection call) */
int ff12_gpu_c3_on(void)
{
    if (ff12_c3 < 0) { const char *e = getenv("FF12_C3"); ff12_c3 = e ? atoi(e) : FF12_DEF_C3; }
    return ff12_c3 > 0;
}
#define C3_CAST 8                                  /* casters waiting at most (more: the first ones drawn) */
#define C3_SEG 64                                  /* runs of triangles with one key */
#define C3_V (3 * 8192)
typedef struct { Key k, kr; BeNative u; uint32_t prim; int cast, v0, nv, bbv; float bb[4]; } C3Seg;
static C3Seg c3s[C3_SEG];
static int c3_nseg, c3_nv, c3_ncast, c3_in, c3_snapped[C3_CAST];
static uint32_t c3_fbp, c3_fbw;
static VtxN c3_v[C3_V];
static BeRt *c3_snap[C3_CAST];
static int c3_sw[C3_CAST], c3_sh[C3_CAST];
static uint64_t c3_st[8];                          /* calls, triangles, kept, casters, snapshots, draws, batches, falls */
static int c3_page_in(uint32_t page)               /* a page of the waiting projections' frame (RT_H rows) */
{
    uint32_t w = c3_fbw ? c3_fbw : 1;
    return ((page - c3_fbp) & 511) < w * (RT_H / 32);
}
static void c3_draw(void);
static int c3clip_on(void);
static uint64_t c3c_st[4];
/* ------------------------------------------------------------------ --c3 2: the light masks in one atlas
   As --c3 1 (the projection deferred, footprint-culled), and the masks themselves batched (ENGINE_MAP section 7.3:
   per caster a clear, the silhouettes and a DATE sprite into the scratch 1fc; a clear, the blur sprites and a border
   strip into the mask 1fe; the channel shuffle of 1fe; the RGB-only tint):
   - a draw into 1fc (64 wide) goes into slot s of atlas A (C3B_NS 64 x 64 slots, C3B_GAP pixels apart), shifted there,
     its scissor within the slot: every caster's silhouette in one target, no return to the frame in between;
   - a draw into 1fe is not drawn: its GS vertices and key are kept with slot s, the shuffle's copies of 1fe only noted;
   - when the projections are drawn (c3_draw), the waiting slots' 1fe draws are replayed into atlas B: each phase (clear,
     blur sampling atlas A, border) of all slots as one draw where the keys agree, then one shuffle of atlas B, then the
     tints; each projection samples its slot of atlas B (offset, CLAMP within the 64 x 64 as before).
   Approximate where a blur tap leaves the slot (the atlas's gap - zero - instead of 1fc's clamped edge) and in the
   page model (1fc / 1fe never drawn: their GS memory keeps what it had; nothing else reads it). Only the 64 x 64 masks
   at the top of GS memory (1fc / 1fe, FBW 1); the 256 x 256 one (1c0 / 1e0) as before. Default off.
   --c3l 1 (host FF12_C3L; with --c3 2): the 128 x 128 pair as well (EFFECTS_CENSUS E1b: the cutscenes' larger casters,
   scratch 1f0 / mask 1f8, FBW 2, the same chain at twice the size; its shuffle copies over 1f8..1fb). The atlas's cells
   are then 128 + C3B_GAP square and a slot holds either size (C3bSlot.sz); the same approximation as the 64 x 64 path.
   --c3l 2: the 256 x 256 pair as well (golden 2's bridge: one big caster; scratch 1c0 / mask 1e0, FBW 4, ~1000 shuffle
   copies over 1e0..1ff; ENGINE_MAP 7.4's "constant ground shadow"), in a slot of its own (C3B_BIG, below the eight
   cells). 1e0 FBW 4 is also the post copies' target (EFFECTS_CENSUS E3): a draw there is taken as the mask's only while
   its chain goes on (C3bSlot.live: no other flush since the slot opened), else drawn as before. */
#define C3B_NS 9                                   /* slots: a ring of 8, and C3B_BIG for the 256 x 256 mask (--c3l 2) */
#define C3B_RING 8
#define C3B_BIG 8
#define C3B_GAP 32
static int c3b_cell = 64 + C3B_GAP, C3B_W = 4 * (64 + C3B_GAP), C3B_H = 2 * (64 + C3B_GAP);   /* (--c3l 1: 128 + gap) */
int ff12_c3l = -1;
int ff12_gpu_c3l_on(void)                          /* the --c3l level in effect (0 off) */
{
    if (ff12_c3l < 0) { const char *e = getenv("FF12_C3L"); ff12_c3l = e ? atoi(e) : FF12_DEF_C3L; }
    return ff12_c3l > 0 && ff12_c3 == 2 ? ff12_c3l : 0;
}
/* a light-mask chain's target by FRAME: its size (64, 128 or 256) for the scratch (1fc / 1f0 / 1c0), minus that for the
   mask (1fe / 1f8 / 1e0); 0 none. The 128 x 128 pair with --c3l 1 / 2, the 256 x 256 one with --c3l 2 / 3 (3: that one
   alone - on the Vita the 128 pair's atlas costs more than it saves, the 256 one pays) */
static int c3l_c = -1;
#define C3L_128 (c3l_c == 1 || c3l_c == 2)
#define C3L_256 (c3l_c >= 2)
static inline int c3b_kind(uint64_t frame)
{
    uint32_t fbp = (uint32_t)(frame & 511), fbw = (uint32_t)((frame >> 16) & 63);
    if (fbw == 1) return fbp == 0x1fc ? 64 : fbp == 0x1fe ? -64 : 0;
    if (fbw != 2 && fbw != 4) return 0;
    if (c3l_c < 0) c3l_c = ff12_gpu_c3l_on();
    if (!c3l_c) return 0;
    if (fbw == 4) return !C3L_256 ? 0 : fbp == 0x1c0 ? 256 : fbp == 0x1e0 ? -256 : 0;
    return !C3L_128 ? 0 : fbp == 0x1f0 ? 128 : fbp == 0x1f8 ? -128 : 0;
}
/* the mask's TEX0 (TBP TBW PSM TW TH) as the projection samples it: 1fe / 1f8 / 1e0, CT32, sz x sz */
static inline uint64_t c3b_mtex(int sz)
{
    uint64_t l = sz == 256 ? 8 : sz == 128 ? 7 : 6, fbp = sz == 256 ? 0x1e0 : sz == 128 ? 0x1f8 : 0x1fe,
             fbw = (uint64_t)sz / 64;
    return fbp * 32 | fbw << 14 | l << 26 | l << 30;
}
/* --x6cull (ff12_native6e8.c, the VIF1 side): 1 if a projection sampling tex0 is one --c3 2 takes (a light mask of the
   atlas: the 64 x 64 one, the 128 / 256 ones with their --c3l) - its triangles outside the mask's square are dropped */
int ff12_gpu_c3_masktex(uint64_t tex0)
{
    if (!ff12_gpu_c3_on() || ff12_c3 != 2) return 0;
    uint64_t t = tex0 & 0x3FFFFFFFFull;
    int l = ff12_gpu_c3l_on();
    return t == 0x198007fc0ull || ((l == 1 || l == 2) && t == c3b_mtex(128)) || (l >= 2 && t == c3b_mtex(256));
}
#define C3B_REC 8                                  /* 1fe draws a slot */
#define C3B_V 384                                  /* their vertices */
typedef struct { Key k, kr; int post, v0, nv; } C3bRec;
typedef struct { int nrec, nv, shuf, pend, built, ok, sz, hok, live; uint64_t h; C3bRec r[C3B_REC]; Vtx v[C3B_V]; } C3bSlot;
static C3bSlot c3b_s[C3B_NS];
/* --c3diag N (shadow2; DIAGNOSTIC, default 0, every value changes the picture): the sceGxm back-end leaves one part of
   --c3 2's atlas work out, to find its GPU cost on the device (SCENES 384x480): 1 atlas A's character (silhouette)
   draws, 2 atlas A's other draws, 4 every atlas B draw, 8 the atlases' draws without DATE, 16 the atlases' draws
   without the alpha test, 32 the in-place shuffle */
int ff12_c3diag;
struct BeRt *ff12_c3b_atl[2];
static BeRt *c3b_a, *c3b_b, *c3b_snap;
static int c3b_cur = -1, c3b_open, c3b_rep, c3b_fail;
static uint64_t c3b_st[16];                        /* slots, 1fe draws kept, dropped, shuffle copies, replay flushes,
                                                      resolves, slots built, shuffles, misses, 1fc flushes,
                                                      projection calls of another texture, slots of 128, of 256,
                                                      1e0 draws left alone (not the chain's) */
static void c3b_slot_xy(int s, int *x, int *y)
{
    if (s == C3B_BIG) { *x = C3B_GAP / 2; *y = 2 * c3b_cell + C3B_GAP / 2; return; }   /* (--c3l 2: below the ring) */
    *x = (s & 3) * c3b_cell + C3B_GAP / 2;
    *y = (s >> 2) * c3b_cell + C3B_GAP / 2;
}
static BeRt *c3b_new(void)                         /* a cleared atlas */
{
    BeRt *t = be_rt_new(C3B_W, C3B_H);
    uint32_t *z = calloc((size_t)C3B_W * C3B_H, 4);
    if (t && z) { be_rt_write_begin(t); be_rt_write(t, 0, 0, C3B_W, C3B_H, z); be_rt_write_end(t); }
    free(z);
    return t;
}
/* --c3half N (shadow; host FF12_C3HALF; default 0 = off; NOT exact): with --c3 2 each light mask is drawn every Nth
   presented frame only. In the others the frame's k-th chain of a size (the casters come in the same order) keeps the
   atlas slot the previous frame's k-th chain had, mask and all: its draws (silhouettes, clears, DATE / blur / border
   sprites, tint) are dropped as they come and the slot is not rebuilt; its projections - this frame's, with this
   frame's light matrices - sample that mask. The shadow's place is exact; its shape is one frame late in those frames
   (a caster's pose; a caster set that changes between two frames gives the later casters a neighbour's mask for one
   frame). A slot that was not built, failed or had another size is drawn as before. */
int ff12_c3half = -1;
static int c3h_n = -1, c3h_reuse, c3h_drop, c3h_prev[C3B_RING], c3h_cur[C3B_RING], c3h_nprev, c3h_ncur;
static uint64_t c3h_pf = ~0ull, c3h_fr, c3h_st[4];   /* (masks kept, drawn; draws dropped, B2 records dropped) */
static inline int c3h_dropping(uint64_t frame)    /* 1: a draw into a kept chain's target: dropped */
{
    return c3h_drop && c3b_cur >= 0 && c3b_kind(frame) != 0;
}
static inline void c3b_note(uint64_t frame)       /* a draw's FRAME (key_cur) */
{
    if (c3b_rep) return;
    if (c3h_n < 0) {
        if (ff12_c3half < 0) { const char *e = getenv("FF12_C3HALF"); ff12_c3half = e ? atoi(e) : FF12_DEF_C3HALF; }
        c3h_n = ff12_c3half;
        if (c3h_n > 1) LOG("C3: --c3half %d: each light mask drawn every %d presented frames (the others keep it)\n", c3h_n, c3h_n);
    }
    int kind = c3b_kind(frame);
    if (kind < 0) { c3b_open = 0; return; }
    if (!kind || (c3b_open && (c3b_cur < 0 || c3b_s[c3b_cur].sz == kind))) return;
    if (nbv || nnv) { fr_cur = FR_OTHER; ff12_gpu_flush(); }   /* (the batch before: the last slot's) */
    c3b_open = 1;
    c3b_cur = -1;
    if (!c3b_a && !c3b_fail) {
        if (c3l_c < 0) c3l_c = ff12_gpu_c3l_on();
        if (C3L_128) { c3b_cell = 128 + C3B_GAP; C3B_W = 4 * c3b_cell; C3B_H = 2 * c3b_cell; }
        if (C3L_256) { C3B_H += 256 + C3B_GAP; if (C3B_W < 256 + C3B_GAP) C3B_W = 256 + C3B_GAP; }   /* (the big slot) */
        c3b_a = c3b_new(); c3b_b = c3b_new();
        ff12_c3b_atl[0] = c3b_a; ff12_c3b_atl[1] = c3b_b;   /* (--c3diag: the back-end knows the atlases) */
        if (!c3b_a || !c3b_b) { c3b_fail = 1; LOG("C3: --c3 2: no mask atlas (%d x %d): the masks drawn as before\n", C3B_W, C3B_H); }
    }
    if (c3b_fail) return;
    static int next;
    if (c3h_n > 1) {                               /* --c3half: the frame's k-th chain of this size; reuse its mask? */
        extern uint64_t ff12_present_frame __attribute__((weak));   /* (vita/ff12_gfxq.c: the GS thread's present) */
        uint64_t pf = &ff12_present_frame && ff12_present_frame ? ff12_present_frame : hle_frame / 2;
        if (pf != c3h_pf) {                        /* (a new presented frame) */
            c3h_pf = pf;
            memcpy(c3h_prev, c3h_cur, sizeof c3h_prev); c3h_nprev = c3h_ncur; c3h_ncur = 0;
            c3h_reuse = ++c3h_fr % (uint64_t)c3h_n != 0;
        }
        int k = c3h_ncur, r = -1;
        if (kind == 256) r = c3h_reuse && c3b_s[C3B_BIG].built && c3b_s[C3B_BIG].ok && c3b_s[C3B_BIG].sz == 256 ? C3B_BIG : -1;
        else if (c3h_reuse && k < c3h_nprev) {
            int p = c3h_prev[k];
            if (p >= 0 && c3b_s[p].built && c3b_s[p].ok && c3b_s[p].sz == kind) r = p;
        }
        if (kind != 256 && c3h_ncur < C3B_RING) c3h_cur[c3h_ncur++] = r >= 0 ? r : next;
        if (r >= 0) {                              /* (the mask kept: this chain's draws into it dropped) */
            c3b_s[r].live = 1;
            c3b_cur = r;
            c3h_drop = 1;
            c3h_st[0]++;
            return;
        }
        c3h_st[1]++;
    }
    c3h_drop = 0;
    int s = next;
    if (kind == 256) s = C3B_BIG;
    else next = (next + 1) % C3B_RING;
    if (c3b_s[s].pend && c3_nseg) c3_draw();       /* (its projections first) */
    c3b_s[s].nrec = c3b_s[s].nv = c3b_s[s].shuf = c3b_s[s].pend = c3b_s[s].built = 0;
    c3b_s[s].ok = 1;
    c3b_s[s].sz = kind;
    c3b_s[s].live = 1;
    c3b_s[s].h = 1469598103934665603ull; c3b_s[s].hok = 1;   /* (debug FF12_C3MEMO_COUNT, c3m_add) */
    c3b_cur = s;
    if (kind == 128) c3b_st[11]++;
    if (kind == 256) c3b_st[12]++;
    c3b_st[0]++;
}
static void c3b_reset_batch(void)                  /* the batch dropped (as a flush leaves it) */
{
    nnp_cls = nnp_calls = 0;
    nbv = 0; nbi = 0; bseq = 1; sg_n = 0; sg_nbi = 0; sg_ue = 0;
    ex_s0 = ex_t0 = INFINITY; ex_s1 = ex_t1 = -INFINITY;
    rvb_reset();
    nnv = nni = 0;
    nccs = nccs_pal = 0; nbi_char = 0;
    ns0 = nt0 = 1e30f; ns1 = nt1 = -1e30f;
    bb_x0 = bb_y0 = 1e9f; bb_x1 = bb_y1 = -1e9f;
    sb_on = 0;
}
/* debug (host and Vita, FF12_C3MEMO_COUNT=1; changes nothing): how many light masks a frame repeats - a slot's inputs
   (every batch drawn into its scratch and kept for its mask: keys, GS vertices as the game gives them, relative to the
   mask's own origin) hashed; per frame the slots whose hash an earlier slot of the frame had, and those the previous
   frame had. A batch of native vertices makes the slot unhashed (counted) */
static int c3m_on = -1;
static uint64_t c3m_st[8];                         /* slots hashed (64, 128), repeats in the frame (64, 128), as the
                                                      previous frame (64, 128), unhashed, frames */
static void c3m_add(C3bSlot *sl, const void *p, size_t n)
{
    const uint8_t *b = p;
    uint64_t h = sl->h;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    sl->h = h;
}
static void c3m_batch(C3bSlot *sl)                 /* the queued batch (c3b_take) */
{
    if (!sl->hok) return;
    if (nnv) { sl->hok = 0; return; }
    c3m_add(sl, &bkey, sizeof bkey);
    c3m_add(sl, bv, (size_t)nbv * sizeof *bv);
    if (!bseq) c3m_add(sl, bi, (size_t)nbi * sizeof *bi);
}
static void c3m_built(const C3bSlot *sl)           /* a slot's mask built (c3b_resolve) */
{
    static uint64_t fr = ~0ull, cur[64], prev[64];
    static int ncur, nprev;
    if (hle_frame != fr) {
        if (fr != ~0ull) c3m_st[7]++;
        memcpy(prev, cur, sizeof cur); nprev = ncur; ncur = 0; fr = hle_frame;
    }
    if (!sl->hok) { c3m_st[6]++; return; }
    int b = sl->sz == 128, rep = 0, was = 0;
    c3m_st[b]++;
    for (int i = 0; i < ncur; i++) rep |= cur[i] == sl->h;
    for (int i = 0; i < nprev; i++) was |= prev[i] == sl->h;
    c3m_st[2 + b] += rep; c3m_st[4 + b] += was;
    if (ncur < 64) cur[ncur++] = sl->h;
    static uint64_t last;
    if (hle_frame >= last + b1a_iv(300)) {
        last = hle_frame;
        LOG("C3MEMO f%llu: masks hashed 64x64 %llu / 128x128 %llu; repeats in the same frame %llu / %llu; as in the "
            "previous frame %llu / %llu; unhashed %llu; frames %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)c3m_st[0], (unsigned long long)c3m_st[1], (unsigned long long)c3m_st[2],
            (unsigned long long)c3m_st[3], (unsigned long long)c3m_st[4], (unsigned long long)c3m_st[5],
            (unsigned long long)c3m_st[6], (unsigned long long)c3m_st[7]);
    }
}
static int c3b_take(void)
{
    if (c3b_rep || c3b_cur < 0) return 0;
    int kind = c3b_kind(bkey.frame), sz = c3b_s[c3b_cur].sz;
    if (!kind) { c3b_s[c3b_cur].live = 0; return 0; }   /* (another target: the chain is over) */
    if (kind == -256 && (sz != 256 || !c3b_s[c3b_cur].live)) { c3b_st[13]++; return 0; }   /* (a post copy: drawn) */
    if (c3h_drop && (kind == sz || -kind == sz)) { c3h_st[2]++; c3b_reset_batch(); return 1; }   /* (--c3half: kept mask) */
    if (kind > 0) {                                /* into the slot */
        if (kind != sz) return 0;                  /* (c3b_note opened a slot of this size: not reached) */
        int x, y;
        c3b_slot_xy(c3b_cur, &x, &y);
        c3x_rt = c3b_a; c3x_dx = x; c3x_dy = y; c3x_full = 0;
        c3x_box[0] = x; c3x_box[1] = y; c3x_box[2] = x + sz - 1; c3x_box[3] = y + sz - 1;
        c3b_st[9]++;
        if (c3m_on < 0) c3m_on = getenv("FF12_C3MEMO_COUNT") != NULL;
        if (c3m_on) c3m_batch(&c3b_s[c3b_cur]);
        return 0;
    }
    C3bSlot *sl = &c3b_s[c3b_cur];
    if (c3m_on > 0) c3m_batch(sl);
    int n = bseq ? nbv : nbi;
    if (nnv || -kind != sz || sl->nrec == C3B_REC || sl->nv + n > C3B_V) { sl->ok = 0; c3b_st[2]++; }   /* (not kept: no mask) */
    else {
        C3bRec *e = &sl->r[sl->nrec++];
        e->k = bkey; e->kr = bkr; e->post = sl->shuf; e->v0 = sl->nv; e->nv = n;
        for (int i = 0; i < n; i++) sl->v[sl->nv++] = bv[bseq ? i : bi[i]];
        c3b_st[1]++;
    }
    c3b_reset_batch();
    return 1;
}
/* a CT16 8 x 8 self-copy of 1fe (the shuffle): noted (ff12_gpu_copy) */
static int c3b_shuf_copy(uint32_t bp)
{
    if (ff12_c3 != 2 || c3b_cur < 0) return 0;
    uint32_t pg = (bp >> 5) & 511;
    int sz = c3b_s[c3b_cur].sz;
    if (sz == 256 ? pg - 0x1e0u >= 32u || !c3b_s[c3b_cur].live : sz == 128 ? pg - 0x1f8u >= 4u : pg - 0x1feu >= 2u) return 0;
    if (nbv || nnv) { fr_cur = FR_SHUF; ff12_gpu_flush(); }   /* (the border strip before it) */
    c3b_s[c3b_cur].shuf = 1;
    c3b_st[3]++;
    return 1;
}
/* --shuffast 1 (gsfight; host FF12_SHUFFAST; default 0): a light-mask sweep's CT16 8 x 8 self-copy that --c3 2's atlas
   takes (c3b_shuf_copy: the copy only notes the slot's shuffle; its result never reaches GS memory) is recognised by
   ff12_gs.c's sweep fast path before trx_start, so the copy costs none of the transfer's bookkeeping (gs_mem_need's
   page scan, ff12_gpu_copy's checks). Returns 1: the copy taken here (ff12_gs_ev, the --c3 page checks and the slot's
   note exactly as ff12_gpu_copy makes them); 0: not this copy (nothing changed: the caller goes the usual way). */
int ff12_shuffast = -1;
uint64_t ff12_shuffast_n;                          /* copies taken */
int ff12_gpu_shuf_fast(uint32_t sbp, uint32_t dbp)
{
    if (ff12_shuffast < 0) { const char *e = getenv("FF12_SHUFFAST"); ff12_shuffast = e ? atoi(e) : FF12_DEF_SHUFFAST; }
    if (ff12_shuffast <= 0 || !ff12_gpu_on || sbp != dbp || ff12_c3 != 2 || c3b_cur < 0) return 0;
    uint32_t pg = (dbp >> 5) & 511;
    int sz = c3b_s[c3b_cur].sz;
    if (sz == 256 ? pg - 0x1e0u >= 32u || !c3b_s[c3b_cur].live : sz == 128 ? pg - 0x1f8u >= 4u : pg - 0x1feu >= 2u) return 0;
    CH0_EV();                                  /* (as ff12_gpu_copy: B2: GS-side work) */
    c3_before_page(sbp); c3_before_page(dbp);     /* (--c3) */
    if (!c3b_shuf_copy(dbp)) return 0;             /* (the same test again: c3_before_page draws no light mask here) */
    ff12_shuffast_n++;
    return 1;
}
/* --shufrun 1 (shadow, default 1): after ff12_gpu_shuf_fast took a copy, the run's next copies of the same sweep
   (ff12_gs.c gs_gif: the same packet but for its block) are taken here without the per-copy walk when nothing could
   act between them: 1 = this block's copy taken as ff12_gpu_shuf_fast would (the slot's mask pages, no waiting
   projection a page check could draw, no batch queued, no DOF target a transfer check could hit); 0 = the caller
   goes the usual way */
int ff12_shufrun = FF12_DEF_SHUFRUN;
uint64_t ff12_shufrun_n;
int ff12_gpu_shuf_again(uint32_t bp)
{
    if (ff12_shufrun <= 0 || c3b_cur < 0 || c3_nseg || nbv || nnv || dof_valid) return 0;
    uint32_t pg = (bp >> 5) & 511;
    int sz = c3b_s[c3b_cur].sz;
    if (sz == 256 ? pg - 0x1e0u >= 32u || !c3b_s[c3b_cur].live : sz == 128 ? pg - 0x1f8u >= 4u : pg - 0x1feu >= 2u) return 0;
    if (!c3b_s[c3b_cur].shuf) return 0;            /* (the first copy noted it) */
    CH0_EV();
    c3b_st[3]++;
    ff12_shuffast_n++;
    ff12_shufrun_n++;
    return 1;
}
static void c3b_miss(const void *kp)               /* a draw sampling 1fe as a target (it holds no mask now) */
{
    const Key *k = kp;
    uint32_t pg = (uint32_t)((k->tex0 & 0x3FFF) >> 5), tbw = (uint32_t)((k->tex0 >> 14) & 63);
    if (c3b_cur >= 0 && ((pg - 0x1feu < 2u && tbw == 1) || (C3L_128 && pg - 0x1f8u < 4u && tbw == 2))) c3b_st[8]++;
}
/* the waiting slots' phase (post: after the shuffle or not) replayed into atlas B, a draw per key */
static void c3b_replay(int post, const int *todo)
{
    int nb = 0, same_ov = 0;
    Key kb;
    for (int j = 0; j < C3B_REC; j++)
        for (int s = 0; s < C3B_NS; s++) {
            if (!todo[s]) continue;
            int m = -1;                            /* the slot's j-th record of this phase */
            for (int i = 0, c = 0; i < c3b_s[s].nrec; i++)
                if (c3b_s[s].r[i].post == post && c++ == j) { m = i; break; }
            if (m < 0) continue;
            const C3bRec *e = &c3b_s[s].r[m];
            int x, y;
            c3b_slot_xy(s, &x, &y);
            Key k = e->k;
            int tex = (k.prim_bits & 16) != 0, fst = (k.prim_bits & 256) != 0;
            int ov = tex && (c3b_s[s].sz == 256 ? (k.tex0 & 0x3FFF) == 0x3800 && ((k.tex0 >> 14) & 63) == 4
                             : c3b_s[s].sz == 128 ? (k.tex0 & 0x3FFF) == 0x3e00 && ((k.tex0 >> 14) & 63) == 2
                                                  : (k.tex0 & 0x3FFF) == 0x3f80 && ((k.tex0 >> 14) & 63) == 1);   /* (samples the scratch: atlas A) */
            int tw = 1 << ((k.tex0 >> 26) & 15), th = 1 << ((k.tex0 >> 30) & 15);
            if (ov) {                              /* REGION_CLAMP's rectangle into the slot */
                if ((k.clamp & 3) == 2) k.clamp += ((uint64_t)x << 4) + ((uint64_t)x << 14);
                if (((k.clamp >> 2) & 3) == 2) k.clamp += ((uint64_t)y << 24) + ((uint64_t)y << 34);
            }
            if (nb && (memcmp(&k, &kb, sizeof k) || ov != same_ov || nb + e->nv > BATCH_V - BATCH_V % 3)) {
                fr_cur = FR_OTHER; ff12_gpu_flush(); nb = 0; c3b_st[4]++;
            }
            if (!nb) {
                kb = k; same_ov = ov;
                fr_newkey();
                bkey = k; bkr = e->kr; bkr_gen = kc_gen; bkey_ok = 1; kc_eq = 0;
            }
            for (int i = 0; i < e->nv; i++) {
                Vtx v = c3b_s[s].v[e->v0 + i];
                v.x += (float)x * v.w; v.y += (float)y * v.w;
                if (ov && fst) { v.s += (float)x * v.w; v.t += (float)y * v.w; }
                else if (ov) {                     /* (S / Q times the atlas's size) */
                    v.s = (v.s * (float)tw + (float)x * v.q) / (float)C3B_W;
                    v.t = (v.t * (float)th + (float)y * v.q) / (float)C3B_H;
                }
                bv[nb + i] = v;
                float px = v.w != 0.0f ? v.x / v.w : v.x, py = v.w != 0.0f ? v.y / v.w : v.y;
                if (px < bb_x0) bb_x0 = px;
                if (py < bb_y0) bb_y0 = py;
                if (px > bb_x1) bb_x1 = px;
                if (py > bb_y1) bb_y1 = py;
            }
            nb += e->nv; nbv = nb; nbi = 0; bseq = 1;
            c3x_rt = c3b_b; c3x_dx = c3x_dy = 0; c3x_full = 1;
            c3x_box[0] = 0; c3x_box[1] = 0; c3x_box[2] = C3B_W - 1; c3x_box[3] = C3B_H - 1;
            c3_ov = ov ? c3b_a : NULL; c3_ovw = C3B_W; c3_ovh = C3B_H; c3_ovfull = 1; c3_ox = c3_oy = 0;
        }
    if (nb) { fr_cur = FR_OTHER; ff12_gpu_flush(); c3b_st[4]++; }
    c3_ov = NULL; c3_ovfull = 0;
}
static void c3b_shuffle(const int *todo)           /* atlas B's slots: B := R, A := G (as gpu_shuffle) */
{
    static Vtx q[6 * C3B_NS];
    int nq = 0;
    for (int s = 0; s < C3B_NS; s++) {
        if (!todo[s] || !c3b_s[s].shuf) continue;
        int x, y;
        c3b_slot_xy(s, &x, &y);
        float X0 = (float)x, Y0 = (float)y, X1 = (float)(x + c3b_s[s].sz), Y1 = (float)(y + c3b_s[s].sz);
        const float c[6][2] = {{X0, Y0}, {X1, Y0}, {X0, Y1}, {X1, Y0}, {X1, Y1}, {X0, Y1}};
        for (int k = 0; k < 6; k++) {
            Vtx v = {c[k][0], c[k][1], 0, {255, 255, 255, 128}, c[k][0], c[k][1], 1, 1.0f};
            q[6 * nq + k] = v;
        }
        nq++;
    }
    if (!nq) return;
    if (shuf_mode < 0) {
        const char *e = getenv("FF12_SHUFFLE");
        shuf_mode = e ? atoi(e) : ff12_gpu_shuffle_opt > 0 ? ff12_gpu_shuffle_opt : 0;
    }
    int ip = shuf_mode == 2 && be_shuffle_ok();
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = c3b_b; d.cmask = 4 | 8; d.sx = 0; d.sy = 0; d.sw = C3B_W; d.sh = C3B_H;
    if (ip) d.shuf = 1;
    else {                                         /* (from a snapshot) */
        if (!c3b_snap) c3b_snap = be_rt_new(C3B_W, C3B_H);
        if (!c3b_snap) return;
        quad_copy(c3b_snap, C3B_W, C3B_H, 0, 0, c3b_b, C3B_W, C3B_H, 0, 0, C3B_W, C3B_H, 15, -1.0f);
        d.tex_rt = c3b_snap;
        d.tsize[0] = d.tsize[2] = (float)C3B_W; d.tsize[1] = d.tsize[3] = (float)C3B_H;
        d.toff[2] = 128.0f; d.toff[3] = 1.0f;
        d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;
        d.afix = -500.0f;
    }
#ifndef HLE_VITA
    sct_kind = "shuf";
#endif
    lz_pre(&d);
    be_draw(&d, q, 6 * nq);
    c3b_st[7]++;
}
/* the waiting slots' masks into atlas B (c3_draw, before the projections) */
static void c3b_resolve(void)
{
    int todo[C3B_NS], any = 0;
    for (int s = 0; s < C3B_NS; s++) {
        todo[s] = c3b_s[s].pend && !c3b_s[s].built && c3b_s[s].ok;
        any |= todo[s];
    }
    if (!any) return;
    c3b_rep = 1;
    if (nbv || nnv) { fr_cur = FR_OTHER; ff12_gpu_flush(); }
    c3b_replay(0, todo);
    c3b_shuffle(todo);
    c3b_replay(1, todo);
    bkey_ok = 0; kc_eq = 0; kc_ctxt = -1;
    for (int s = 0; s < C3B_NS; s++) if (todo[s]) { c3b_s[s].built = 1; c3b_st[6]++; if (c3m_on > 0) c3m_built(&c3b_s[s]); }
    c3b_st[5]++;
    c3b_rep = 0;
}

/* the waiting projections drawn; keep >= 0: that caster goes on (as caster 0, its snapshot kept) */
static void c3_draw_k(int keep)
{
    if (c3_nseg) {
        c3_in = 1;
        fr_cur = FR_OTHER;
        ff12_gpu_flush();                          /* (the queued batch: another target's) */
        uint16_t gsp_was = ff12_gsp_tag;           /* (--gsprog: the resolve and the projections are C3PROJ@3's) */
        if (ff12_gsp_on && ff12_gsp_c3slot) ff12_gsp_switch(ff12_gsp_c3slot);
        c3_st[5]++;
        if (ff12_c3 == 2) c3b_resolve();           /* (--c3 2: the waiting masks into atlas B) */
        for (int s = 0; s < c3_nseg; s++) {
            const C3Seg *g = &c3s[s];
            if (!g->nv || (ff12_c3 == 2 ? !c3b_s[g->cast].built : !c3_snapped[g->cast])) continue;
            if (ff12_c3 == 2) { c3_ov = c3b_b; c3_ovw = C3B_W; c3_ovh = C3B_H; c3b_slot_xy(g->cast, &c3_ox, &c3_oy); }
            else { c3_ov = c3_snap[g->cast]; c3_ovw = c3_sw[g->cast]; c3_ovh = c3_sh[g->cast]; }
            c3_bbv = g->bbv; memcpy(c3_bb, g->bb, sizeof c3_bb);
            for (int o = 0; o < g->nv;) {
                int n = g->nv - o;
                if (n > BATCH_V - BATCH_V % 3) n = BATCH_V - BATCH_V % 3;
                fr_newkey();
                bkey = g->k; bkr = g->kr; bkr_gen = kc_gen;
                bkey_ok = 1; kc_eq = 0;
                nun = g->u; nkind = 1;
                memcpy(nvb, c3_v + g->v0 + o, (size_t)n * sizeof *c3_v);
                for (int i = 0; i < n; i++) {
                    nib[i] = (uint16_t)i;
                    const VtxN *v = &c3_v[g->v0 + o + i];
                    float q = v->q != 0.0f ? v->q : 1.0f, ss = (v->s + g->u.par[1]) / q, tt = (v->t + g->u.par[2]) / q;
                    if (ss < ns0) ns0 = ss;
                    if (ss > ns1) ns1 = ss;
                    if (tt < nt0) nt0 = tt;
                    if (tt > nt1) nt1 = tt;
                }
                nnv = n; nni = n;
                stat_draws += (uint64_t)(n / 3);
                ff12_gpu_flush();
                c3_st[6]++;
                o += n;
            }
            c3_ov = NULL; c3_ox = c3_oy = 0;
        }
        bkey_ok = 0; kc_eq = 0; kc_ctxt = -1;     /* (the next draw: a key of its own) */
        if (ff12_gsp_on && ff12_gsp_c3slot) ff12_gsp_switch(gsp_was);
        c3_in = 0;
        if (ff12_c3 == 2) for (int s = 0; s < C3B_NS; s++) c3b_s[s].pend = 0;
    }
    c3_nseg = 0; c3_nv = 0; c3_ncast = 0; c3_other = 1;
    if (keep >= 0) {
        BeRt *t = c3_snap[0]; c3_snap[0] = c3_snap[keep]; c3_snap[keep] = t;
        int a = c3_sw[0]; c3_sw[0] = c3_sw[keep]; c3_sw[keep] = a;
        a = c3_sh[0]; c3_sh[0] = c3_sh[keep]; c3_sh[keep] = a;
        c3_snapped[0] = c3_snapped[keep];
        c3_ncast = 1; c3_other = 0;
    }
    static uint64_t last;
    if (hle_frame >= last + b1a_iv(600)) {
        last = hle_frame;
        LOG("C3 f%llu: projection calls %llu, casters %llu (snapshots %llu), triangles %llu kept %llu, draws %llu (%llu "
            "batches), fallbacks %llu\n", (unsigned long long)hle_frame, (unsigned long long)c3_st[0],
            (unsigned long long)c3_st[3], (unsigned long long)c3_st[4], (unsigned long long)c3_st[1],
            (unsigned long long)c3_st[2], (unsigned long long)c3_st[5], (unsigned long long)c3_st[6],
            (unsigned long long)c3_st[7]);
        if (ff12_c3 == 2)
            LOG("C3 f%llu: atlas: slots %llu, 1fc flushes %llu, 1fe draws kept %llu dropped %llu, shuffle copies %llu; "
                "resolves %llu (slots %llu, replay flushes %llu, shuffles %llu), misses %llu; --c3l %d: slots of 128 %llu, "
                "projection calls of another texture %llu; slots of 256 %llu, 1e0 draws not the chain's %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)c3b_st[0], (unsigned long long)c3b_st[9],
                (unsigned long long)c3b_st[1], (unsigned long long)c3b_st[2], (unsigned long long)c3b_st[3],
                (unsigned long long)c3b_st[5], (unsigned long long)c3b_st[6], (unsigned long long)c3b_st[4],
                (unsigned long long)c3b_st[7], (unsigned long long)c3b_st[8], c3l_c, (unsigned long long)c3b_st[11],
                (unsigned long long)c3b_st[10], (unsigned long long)c3b_st[12], (unsigned long long)c3b_st[13]);
        if (c3h_n > 1)
            LOG("C3 f%llu: --c3half %d: masks kept %llu, drawn %llu; draws dropped %llu, silhouette records dropped %llu\n",
                (unsigned long long)hle_frame, c3h_n, (unsigned long long)c3h_st[0], (unsigned long long)c3h_st[1],
                (unsigned long long)c3h_st[2], (unsigned long long)c3h_st[3]);
        if (c3clip_on())
            LOG("C3 f%llu: --c3clip: triangles cut to the mask's square %llu (into %llu; nothing left %llu)\n",
                (unsigned long long)hle_frame, (unsigned long long)c3c_st[0], (unsigned long long)c3c_st[1],
                (unsigned long long)c3c_st[2]);
        if (ff12_c3 == 2 && ff12_shuffast > 0)
            LOG("C3 f%llu: --shuffast: sweep copies taken before the transfer %llu (--shufrun: in runs %llu)\n", (unsigned long long)hle_frame,
                (unsigned long long)ff12_shuffast_n, (unsigned long long)ff12_shufrun_n);
        {
            extern int ff12_sweepq;
            extern uint64_t ff12_sweepq_st[2];
            if (ff12_sweepq > 0)
                LOG("C3 f%llu: --sweepq: sweep runs sent compact %llu, copies in them %llu\n", (unsigned long long)hle_frame,
                    (unsigned long long)ff12_sweepq_st[0], (unsigned long long)ff12_sweepq_st[1]);
        }
    }
}
static void c3_draw(void) { c3_draw_k(-1); }
/* the waiting projections drawn first if a draw into the frame `frame` (FRAME register) or sampling texture tex0 (0:
   none) would see them */
static inline void c3_before(uint64_t frame, uint64_t tex0)
{
    if (!c3_nseg || c3_in) return;
    if ((uint32_t)(frame & 511) == c3_fbp || (tex0 && c3_page_in((uint32_t)(tex0 & 0x3FFF) >> 5))) c3_draw();
}
static inline void c3_before_page(uint32_t bp) { if (c3_nseg && !c3_in && c3_page_in(bp >> 5)) c3_draw(); }
static inline void c3_before_all(void) { if (c3_nseg && !c3_in) c3_draw(); }
/* --c3clip 1 (shadow; host FF12_C3CLIP): a kept projection triangle that leaves the mask's square is clipped to it in
   light space before it waits - the planes S/Q = -e, S/Q = l + e, T/Q = -e, T/Q = l + e (homogeneous: linear in the
   vertex, so the cut is exact in the receiver's own space; e one texel), the polygon drawn as a fan. Outside the
   square the projection samples only the mask's clamped border, which --c3 already takes as 0 (no change to the
   ground), so the picture stays as before while the GPU no longer rasterises the rest of large receiver triangles (an
   arena floor's triangles cover most of the screen, once per caster). Position, S T Q and the colour are interpolated
   linearly along the cut edges (S T Q and the position exactly; the colour - the darkness, nearly constant - as the
   receiver's space has it, not the screen's). Default 1 where --c3 is on. */
int ff12_c3clip = -1;
static int c3clip_on(void)
{
    if (ff12_c3clip < 0) { const char *e = getenv("FF12_C3CLIP"); ff12_c3clip = e ? atoi(e) : FF12_DEF_C3CLIP; }
    return ff12_c3clip > 0;
}
static int c3_clip(const VtxN *const tv[3], float ls, float lt, float p1, float p2, VtxN out[][3])
{
    VtxN a[10], b[10];
    int n = 3;
    for (int i = 0; i < 3; i++) a[i] = *tv[i];
    const float es = ls / 64.0f, et = lt / 64.0f;  /* (a texel of a 64-wide mask; more than one of a larger one) */
    for (int pl = 0; pl < 4; pl++) {
        float d[10];
        for (int i = 0; i < n; i++) {
            float S = a[i].s + p1 * a[i].q, T = a[i].t + p2 * a[i].q, Q = a[i].q;   /* (S + par1) / Q ... as homogeneous */
            d[i] = pl == 0 ? S + es * Q : pl == 1 ? (ls + es) * Q - S : pl == 2 ? T + et * Q : (lt + et) * Q - T;
        }
        int m = 0;
        for (int i = 0; i < n; i++) {
            int j = i + 1 == n ? 0 : i + 1;
            if (d[i] >= 0.0f) b[m++] = a[i];
            if ((d[i] >= 0.0f) != (d[j] >= 0.0f) && m < 10) {
                float f = d[i] / (d[i] - d[j]);
                VtxN *o = &b[m++];
                o->x = a[i].x + f * (a[j].x - a[i].x); o->y = a[i].y + f * (a[j].y - a[i].y);
                o->z = a[i].z + f * (a[j].z - a[i].z); o->w = a[i].w + f * (a[j].w - a[i].w);
                o->s = a[i].s + f * (a[j].s - a[i].s); o->t = a[i].t + f * (a[j].t - a[i].t);
                o->q = a[i].q + f * (a[j].q - a[i].q);
                for (int l = 0; l < 4; l++) {
                    float c = (float)a[i].c[l] + f * ((float)a[j].c[l] - (float)a[i].c[l]);
                    o->c[l] = (uint8_t)(c < 0.0f ? 0 : c > 255.0f ? 255 : (int)(c + 0.5f));
                }
            }
        }
        n = m;
        if (n < 3) return 0;
        memcpy(a, b, (size_t)n * sizeof *a);
    }
    for (int i = 0; i + 2 < n; i++) { out[i][0] = a[0]; out[i][1] = a[i + 1]; out[i][2] = a[i + 2]; }
    return n - 2;
}
/* a marked projection call's triangles: 1 taken (waiting or dropped), 0 drawn as any native call */
static int c3_add(uint32_t prim, int ctxt, const BeNative *u0, const VtxN *v, int nv)
{
    int type = (int)(prim & 7), ntri = type == 3 ? nv / 3 : nv - 2;
    if (ntri <= 0 || !(prim & 16)) return 0;
    if (ff12_c3 == 2 && (gs_regs.tex0[ctxt] & 0x3FFFFFFFFull) != 0x198007fc0ull &&
        (!C3L_128 || (gs_regs.tex0[ctxt] & 0x3FFFFFFFFull) != c3b_mtex(128)) &&
        (!C3L_256 || (gs_regs.tex0[ctxt] & 0x3FFFFFFFFull) != c3b_mtex(256))) {
        c3b_st[10]++;                              /* (--c3 2, below; counted: another texture) */
        return 0;
    }
    c3_in = 1;
    if (nbv || nnv) { c3_other = 1; fr_cur = FR_OTHER; ff12_gpu_flush(); }   /* (the mask's last draw) */
    Key k;
    key_cur(&k, prim, ctxt);
    Key kr = kcr;
    c3_in = 0;
    uint32_t fbp = (uint32_t)(k.frame & 511), fbw = (uint32_t)((k.frame >> 16) & 63);
    if (ff12_c3 == 2 && (c3b_cur < 0 || !c3b_s[c3b_cur].ok || (k.tex0 & 0x3FFFFFFFFull) != c3b_mtex(c3b_s[c3b_cur].sz)))
        return 0;                                  /* (--c3 2: not the 64 x 64 mask 1fe of a slot: drawn as it comes) */
    if (c3_nseg && (fbp != c3_fbp || fbw != c3_fbw)) c3_draw();
    c3_fbp = fbp; c3_fbw = fbw;
    c3_st[0]++;
    if (ff12_c3 != 2 && c3_other) {               /* a new caster (its mask was drawn since) */
        if (c3_ncast == C3_CAST) c3_draw();
        c3_snapped[c3_ncast] = 0;
        c3_ncast++;
        c3_other = 0;
        c3_st[3]++;
    }
    int tw = 1 << ((k.tex0 >> 26) & 15), th = 1 << ((k.tex0 >> 30) & 15);
    float ls = (k.prim_bits & 256) ? (float)tw : 1.0f, lt = (k.prim_bits & 256) ? (float)th : 1.0f;
    BeNative u = *u0;
    u.par[3] = 0.0f;
    int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(gs_regs.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;                 /* as gpu_native_tris_ */
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    c3_st[1] += (uint64_t)ntri;
    for (int t = 0; t < ntri; t++) {
        int ci = ff12_c3 == 2 ? c3b_cur : c3_ncast - 1;
        const VtxN *tv[3];
        if (type == 3) { tv[0] = &v[3 * t]; tv[1] = &v[3 * t + 1]; tv[2] = &v[3 * t + 2]; }
        else if (type == 5) { tv[0] = &v[0]; tv[1] = &v[t + 1]; tv[2] = &v[t + 2]; }
        else { tv[0] = &v[t]; tv[1] = &v[t + 1]; tv[2] = &v[t + 2]; }
        int lo_s = 0, hi_s = 0, lo_t = 0, hi_t = 0, bad = 0;
        for (int i = 0; i < 3; i++) {
            float q = tv[i]->q;
            if (!(q > 0.0f)) { bad = 1; break; }
            float s = (tv[i]->s + u.par[1]) / q, tt = (tv[i]->t + u.par[2]) / q;
            lo_s += s < 0.0f; hi_s += s > ls; lo_t += tt < 0.0f; hi_t += tt > lt;
        }
        if (!bad && (lo_s == 3 || hi_s == 3 || lo_t == 3 || hi_t == 3)) continue;   /* outside the mask */
        if (ff12_c3 != 2 && !c3_snapped[ci]) {     /* the mask into this caster's snapshot (nothing of it waits yet) */
            SHUF_SYNC();
            uint32_t tbp = (uint32_t)(k.tex0 & 0x3FFF), tbw = (uint32_t)((k.tex0 >> 14) & 63);
            int tpsm = (int)((k.tex0 >> 20) & 63);
            if (ncpy_live) cpy_need(tbp, tbw, tpsm, 0, 0, tw, th);
            int ox = 0, oy = 0;
            Rt *tr = tw <= 1024 && th <= 1024 ? tex_from_rt(k.tex0, &ox, &oy) : NULL;
            if (tr && (!c3_snap[ci] || c3_sw[ci] != tw || c3_sh[ci] != th)) {
                if (c3_snap[ci]) be_rt_free(c3_snap[ci]);
                c3_snap[ci] = be_rt_new(tw, th);
                c3_sw[ci] = tw; c3_sh[ci] = th;
            }
            if (!tr || !c3_snap[ci]) {             /* (not a target's: this call drawn as it comes) */
                c3_st[7]++;
                if (c3_snap[ci] && !tr) { be_rt_free(c3_snap[ci]); c3_snap[ci] = NULL; c3_sw[ci] = c3_sh[ci] = 0; }
                c3_draw();
                return 0;                          /* (its triangles before this one were all outside: none waits) */
            }
            int cw = ox + tw > tr->w ? tr->w - ox : tw, ch = oy + th > tr->h ? tr->h - oy : th;
            rtup_by = 4; rt_cover(tr, oy + ch); rtup_by = 5;   /* (--rtcover: all of the rows copied) */
            quad_copy(c3_snap[ci], tw, th, 0, 0, tr->be, tr->w, tr->h, ox, oy, cw, ch, 15, -1.0f);
            c3_snapped[ci] = 1;
            c3_st[4]++;
        }
        VtxN cl[8][3];                             /* (--c3clip: the triangle cut to the mask's square) */
        int ncl = 1;
        if (!bad && (lo_s || hi_s || lo_t || hi_t) && c3clip_on()) {
            ncl = c3_clip(tv, ls, lt, u.par[1], u.par[2], cl);
            c3c_st[0]++; c3c_st[1] += (uint64_t)ncl;
            if (!ncl) { c3c_st[2]++; continue; }
        } else for (int i = 0; i < 3; i++) cl[0][i] = *tv[i];
        for (int ct = 0; ct < ncl; ct++) {
        tv[0] = &cl[ct][0]; tv[1] = &cl[ct][1]; tv[2] = &cl[ct][2];
        C3Seg *g = c3_nseg ? &c3s[c3_nseg - 1] : NULL;
        int same = g && g->cast == ci && g->prim == (prim & ~7u) && !memcmp(&g->k, &k, sizeof k) &&
                   !memcmp(&g->u, &u, sizeof u);
        if ((!same && c3_nseg == C3_SEG) || c3_nv + 3 > C3_V) {   /* full: the waiting ones drawn, this caster on */
            c3_st[7]++;
            if (ff12_c3 == 2) c3_draw();           /* (--c3 2: the slot stays) */
            else { c3_draw_k(ci); ci = 0; }
            same = 0;
        }
        if (!same) {
            g = &c3s[c3_nseg++];
            g->k = k; g->kr = kr; g->u = u; g->prim = prim & ~7u; g->cast = ci; g->v0 = c3_nv; g->nv = 0;
            g->bbv = 1; g->bb[0] = g->bb[1] = 1e9f; g->bb[2] = g->bb[3] = -1e9f;
        }
        for (int i = 0; i < 3 && g->bbv; i++) {    /* the box: the vertex shader's window position (pixels) */
            const VtxN *p = tv[i];
            const float *m = u.m;
            float X = m[0] * p->x + m[4] * p->y + m[8] * p->z + m[12] * p->w;
            float Y = m[1] * p->x + m[5] * p->y + m[9] * p->z + m[13] * p->w;
            float Wp = m[3] * p->x + m[7] * p->y + m[11] * p->z + m[15] * p->w;
            if (!(Wp > 1e-6f)) { g->bbv = 0; break; }   /* (behind the eye: clipped by the GPU, box unknown) */
            float wx = X / Wp - u.xf[0], wy = Y / Wp - u.xf[1];
            if (wx - 1.0f < g->bb[0]) g->bb[0] = wx - 1.0f;
            if (wy - 1.0f < g->bb[1]) g->bb[1] = wy - 1.0f;
            if (wx + 1.0f > g->bb[2]) g->bb[2] = wx + 1.0f;
            if (wy + 1.0f > g->bb[3]) g->bb[3] = wy + 1.0f;
        }
        for (int i = 0; i < 3; i++) c3_v[c3_nv++] = *tv[i];
        g->nv += 3;
        c3_st[2]++;
        if (ff12_c3 == 2) c3b_s[ci].pend = 1;
        }
    }
    return 1;
}

/* a native render mode's triangles (PRIM 3 list, 4 strip, 5 fan) for the native vertex shader: batched with the
   neighbours of the same GS state and uniforms */
int ff12_gpu_native_ok(void) { return be_native_ok(); }
static void gpu_native_tris_(uint32_t prim, int ctxt, const BeNative *u0, const VtxN *v, int nv);
/* --npart 1024 (ff12_vflush.c, ff12_gs.c ff12_np_tag): a tagged kind-1 batch - unit 7bae's frame-sampling C calls of one
   class - joins only items of its class; the flush hands the class and the calls in it to the back-end (be_np_hint:
   ff12_gpu_gxm.c draws it as the GS path draws such calls one by one: --fxfb / --tsself's previous frame, --dread's count) */
extern uint32_t ff12_np_tag;
void ff12_gpu_native_tris(uint32_t prim, int ctxt, const BeNative *u0, const VtxN *v, int nv)
{
    if (ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip) */
    if (u0->par[3] == 3.0f && ff12_gpu_c3_on() && c3_add(prim, ctxt, u0, v, nv)) return;   /* (--c3: waits) */
    gpu_native_tris_(prim, ctxt, u0, v, nv);
    if (ff12_gsp_act) gsp_nat(prim, ctxt, (prim & 7) == 3 ? (uint64_t)(nv / 3) : nv > 2 ? (uint64_t)(nv - 2) : 0);
    else if (ff12_gpdbg) gsp_bnote();             /* (--gpdbg) */
}
static void gpu_native_tris_(uint32_t prim, int ctxt, const BeNative *u0, const VtxN *v, int nv)
{
    PK_SYNC();
    FX_SYNC();
    CH0_EV();                                  /* (B2: GS-side work) */
    int type = (int)(prim & 7), ntri = type == 3 ? nv / 3 : nv - 2;
    if (ntri <= 0 || nv > BATCH_V) return;
    Key k;
    key_cur(&k, prim, ctxt);
    BeNative u = *u0;
    int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(gs_regs.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;                 /* as put() */
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    const uint32_t ntg = ff12_np_tag, ntc = ntg ? (ntg & 0xFFu) : 0;   /* (--npart 1024) */
    int go_on = !(nbv || !bkey_ok || nkind != 1 || nnv + nv > BATCH_V || nni + 3 * ntri > 3 * BATCH_V || !kc_eq ||
                  memcmp(&u, &nun, sizeof u) != 0 || (nnv && ntc != nnp_cls));
    if (go_on && nnv && keynorm_on()) key_soft();
    if (!go_on) {
        {   /* debug: FF12_NVHIST=<from frame>: why native batches end (every 300 frames) */
            static long long from = -2;
            static uint64_t h[8], last;
            if (from == -2) { const char *e = getenv("FF12_NVHIST"); from = e ? atoll(e) : -1; }
            if (from >= 0 && (long long)hle_frame >= from && nnv) {
                int w = !kc_eq ? 0 : nnv + nv > BATCH_V || nni + 3 * ntri > 3 * BATCH_V ? 1
                      : memcmp(u.m, nun.m, sizeof u.m) ? 2 : memcmp(u.cs, nun.cs, sizeof u.cs) ? 3
                      : memcmp(u.par, nun.par, sizeof u.par) ? 4 : 5;
                h[w]++;
                if (hle_frame >= last + b1a_iv(300)) {
                    static const char *const nm[6] = {"GS state", "full", "matrix", "colour scale", "colour max / ST offset",
                                                      "XYOFFSET / Z scale"};
                    last = hle_frame;
                    for (int i = 0; i < 6; i++)
                        if (h[i]) LOG("NVHIST f%llu: %s: %llu\n", (unsigned long long)hle_frame, nm[i], (unsigned long long)h[i]);
                    memset(h, 0, sizeof h);
                }
            }
        }
        fr_nat(&k, 1, nnv + nv > BATCH_V || nni + 3 * ntri > 3 * BATCH_V,
               memcmp(u.m, nun.m, sizeof u.m) ? 0 : memcmp(u.cs, nun.cs, sizeof u.cs) ? 1 : memcmp(u.par, nun.par, sizeof u.par) ? 2 : 3);
        ff12_gpu_flush();
        fr_newkey();
        bkey = k; bk_raw();
        kc_eq = 1;
        bkey_ok = 1;
        nun = u;
        nkind = 1;
    }
    if (!nnv) { nnp_cls = ntc; nnp_calls = 0; }
    if (ntg) nnp_calls += (ntg >> 8) & 0xFFFFu;
    uint16_t base = (uint16_t)nnv;
    memcpy(nvb + nnv, v, (size_t)nv * sizeof *v);
    nnv += nv;
    for (int t = 0; t < ntri; t++) {
        uint16_t *o = nib + nni;
        if (type == 3) { o[0] = (uint16_t)(base + 3 * t); o[1] = (uint16_t)(base + 3 * t + 1); o[2] = (uint16_t)(base + 3 * t + 2); }
        else if (type == 5) { o[0] = base; o[1] = (uint16_t)(base + t + 1); o[2] = (uint16_t)(base + t + 2); }
        else { o[0] = (uint16_t)(base + t); o[1] = (uint16_t)(base + t + 1); o[2] = (uint16_t)(base + t + 2); }
        nni += 3;
    }
    for (int i = 0; i < nv && (prim & 16); i++) {  /* the texels sampled (S/Q, T/Q; only a textured batch's) */
        float q = v[i].q != 0.0f ? v[i].q : 1.0f, s = (v[i].s + u.par[1]) / q, t = (v[i].t + u.par[2]) / q;
        if (s < ns0) ns0 = s;
        if (s > ns1) ns1 = s;
        if (t < nt0) nt0 = t;
        if (t > nt1) nt1 = t;
    }
    stat_draws += (uint64_t)ntri;
}

/* --wgpu 1 (ff12_nwater.c): one water surface call - its grid's wave data (hq: rows x cols vertices of 4 words: the
   height, the two texture offsets as the VU memory holds them, row | column << 8) and the program's triangles (each row
   pair a strip, old row / new row zig-zag), with the transform (u0: m), the water uniforms (w) and the GS state now
   (XYOFFSET, the Z format into xf): a native batch of kind 6 (vs_water), joined with the one before only when
   everything is the same. The texels sampled are not known here (the vertex shader computes S T): the batch's
   extents are the whole texture (0..1) */
int ff12_gpu_water_ok(void) { return be_water_ok(); }
unsigned ff12_wg2_vdec;                            /* (host FF12_WG2CHK, ff12_gs.c: the VIF1 side's cull of this call) */
void ff12_gpu_water(uint32_t prim, int ctxt, const BeNative *u0, const BeWater *w, const uint32_t *hq, int rows, int cols,
                    const float *hmx)
{
    if (ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip) */
    PK_SYNC();
    FX_SYNC();
    CH0_EV();
    const int nv = rows * cols, ni = 6 * (rows - 1) * (cols - 1);
    if (rows < 2 || cols < 2 || rows > 64 || cols > 64 || nv > BATCH_V || ni > 3 * BATCH_V) return;
    {   /* --wgpu bit 2 (W2): a call whose grid lies wholly outside the scissor is not drawn (exact: the grid's points lie
           in the box of its corner rows / columns and its height range; with every corner of that box in front of the eye
           its picture lies in the box of the corners' pictures) */
        static int cul = -1; if (cul < 0) cul = (ff12_wgpu_want() & 2) != 0;
        static uint64_t wc_n[2];
        if (cul) {
            float hmax = -1e30f;
            if (hmx) hmax = *hmx;                  /* (--wg2 2: the VIF1 side's) */
            else for (int i = 0; i < rows * cols; i++) { float h; memcpy(&h, hq + 4 * i, 4); if (h > hmax) hmax = h; }
            const float y0 = w->w[1][0], y1 = w->w[1][1] * hmax > y0 ? w->w[1][1] * hmax : y0;
            const float xs[2] = {w->w[0][0], w->w[0][0] + (float)(rows - 1) * w->w[0][1]};
            const float zs[2] = {w->w[0][2], w->w[0][2] + (float)(cols - 1) * w->w[0][3]};
            const float ys[2] = {y0, y1};
            const float ox = (float)(gs_regs.xyoffset[ctxt] & 0xFFFF) / 16.0f, oy = (float)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
            const uint64_t sc = gs_regs.scissor[ctxt];
            const float sx0 = (float)(sc & 0x7FF), sx1 = (float)((sc >> 16) & 0x7FF) + 1.0f;
            const float sy0 = (float)((sc >> 32) & 0x7FF), sy1 = (float)((sc >> 48) & 0x7FF) + 1.0f;
            float bx0 = 1e30f, by0 = 1e30f, bx1 = -1e30f, by1 = -1e30f;
            int front = 1;
            for (int q = 0; q < 8 && front; q++) {
                const float x = xs[q & 1], y = ys[(q >> 1) & 1], z = zs[q >> 2], *m = u0->m;
                const float X = m[0] * x + m[4] * y + m[8] * z + m[12], Y = m[1] * x + m[5] * y + m[9] * z + m[13];
                const float W = m[3] * x + m[7] * y + m[11] * z + m[15];
                if (!(W > 1e-6f)) { front = 0; break; }
                const float px = X / W - ox, py = Y / W - oy;
                if (px < bx0) bx0 = px;
                if (px > bx1) bx1 = px;
                if (py < by0) by0 = py;
                if (py > by1) by1 = py;
            }
            wc_n[1]++;
            if (ff12_wg2_vdec) {                   /* (host FF12_WG2CHK: --wg2 4's VIF1-side decision vs this one) */
                static uint64_t vc[2];
                const int off = front && (bx1 < sx0 - 1.0f || bx0 > sx1 + 1.0f || by1 < sy0 - 1.0f || by0 > sy1 + 1.0f);
                vc[off != (ff12_wg2_vdec == 1)]++;
                if (off != (ff12_wg2_vdec == 1) || (vc[0] & 1023) == 0)
                    LOG("WG2CHK f%llu: VIF1-side cull %s the GS side's (%d vs %d): agree %llu, differ %llu\n", (unsigned long long)hle_frame,
                        off != (ff12_wg2_vdec == 1) ? "DIFFERS from" : "as", ff12_wg2_vdec == 1, off, (unsigned long long)vc[0], (unsigned long long)vc[1]);
                ff12_wg2_vdec = 0;
            }
            if (front && (bx1 < sx0 - 1.0f || bx0 > sx1 + 1.0f || by1 < sy0 - 1.0f || by0 > sy1 + 1.0f)) {
                wc_n[0]++;
                if ((wc_n[1] & 4095) == 0) LOG("WGPU: --wgpu 2: calls off the scissor %llu of %llu\n", (unsigned long long)wc_n[0], (unsigned long long)wc_n[1]);
                return;
            }
            if ((wc_n[1] & 4095) == 0) LOG("WGPU: --wgpu 2: calls off the scissor %llu of %llu\n", (unsigned long long)wc_n[0], (unsigned long long)wc_n[1]);
        }
    }
    Key k;
    key_cur(&k, prim, ctxt);
#ifndef HLE_VITA
    { static int nl; if (nl < 24) { nl++; LOG("WGPU dbg f%llu: prim %x TEX0 %016llx FRAME %016llx ZBUF %016llx TEST %llx ALPHA %llx CLAMP %llx %dx%d\n",
        (unsigned long long)hle_frame, prim, (unsigned long long)k.tex0, (unsigned long long)k.frame, (unsigned long long)k.zbuf,
        (unsigned long long)k.test, (unsigned long long)k.alpha, (unsigned long long)k.clamp, rows, cols); } }
#endif
    BeNative u = *u0;
    int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(gs_regs.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;                 /* as put() */
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    {   /* --wg2 bit 1 (W2a): a kind-7 batch - the record's wave words copied as they are (16-byte vertices, written
           once into the batch's room), one sub-draw a call with its grid sums (the same sums as below, as uniforms) and
           the back-end's static index list; the same state, joins and draw order as kind 6 */
        static int w2a = -1;
        if (w2a < 0) {
            w2a = (ff12_wg2_want() & 1) && be_water2_ok();
            if (w2a && !(nws = malloc(WSUB_MAX * sizeof *nws))) w2a = 0;
            if (ff12_wg2_want() & 1) LOG("WG2: --wg2 1: record vertices %s\n", w2a ? "on" : "NOT available (kind 6 as before)");
        }
        if (w2a) {
            const int cap = (int)(BATCH_V * sizeof(VtxN) / 16);   /* (room or nvb_own: 16-byte vertices) */
            int go_on = !(nbv || !bkey_ok || nkind != 7 || !nnv || nnv + nv > cap || nnws >= WSUB_MAX || !kc_eq ||
                          memcmp(&u, &nun, sizeof u) != 0 || memcmp(w->wc, nwat.wc, sizeof nwat.wc) != 0 ||
                          memcmp(w->w[1], nwat.w[1], 4 * sizeof nwat.w[1]) != 0);   /* (w[0], the grid: a sub-draw's) */
            if (go_on && keynorm_on()) key_soft();
            if (!go_on) {
                fr_nat(&k, 1, nnv + nv > cap || nnws >= WSUB_MAX, memcmp(u.m, nun.m, sizeof u.m) ? 0 : 3);
                ff12_gpu_flush();
                fr_newkey();
                bkey = k; bk_raw();
                kc_eq = 1;
                bkey_ok = 1;
                nun = u;
                nwat = *w;
                nkind = 7;
                nnws = 0;
            }
            BeWaterSub *sb = &nws[nnws++];
            sb->v0 = (uint32_t)nnv; sb->rows = (uint16_t)rows; sb->cols = (uint16_t)cols;
            float gx = w->w[0][0], gz = w->w[0][2];   /* (the program's sums: x a row, z a column) */
            for (int i = 0, nm = rows > cols ? rows : cols; i < nm; i++) {
                sb->g[i][0] = gx; sb->g[i][1] = gz; sb->g[i][2] = sb->g[i][3] = 0.0f;
                gx += w->w[0][1]; gz += w->w[0][3];
            }
            memcpy((uint8_t *)(void *)nvb + 16u * (size_t)nnv, hq, 16u * (size_t)nv);
            nnv += nv;
            nni += ni;
            if (prim & 16) {                       /* (the texels: all of the texture) */
                if (0.0f < ns0) ns0 = 0.0f;
                if (1.0f > ns1) ns1 = 1.0f;
                if (0.0f < nt0) nt0 = 0.0f;
                if (1.0f > nt1) nt1 = 1.0f;
            }
            stat_draws += (uint64_t)(ni / 3);
            if (ff12_gsp_act) gsp_nat(prim, ctxt, (uint64_t)(ni / 3));
            else if (ff12_gpdbg) gsp_bnote();
            return;
        }
    }
    int go_on = !(nbv || !bkey_ok || nkind != 6 || nnv + nv > BATCH_V || nni + ni > 3 * BATCH_V || !kc_eq ||
                  memcmp(&u, &nun, sizeof u) != 0 || memcmp(w->wc, nwat.wc, sizeof nwat.wc) != 0 ||
                  memcmp(w->w[1], nwat.w[1], 4 * sizeof nwat.w[1]) != 0);   /* (w[0], the grid: in the vertices) */
    if (go_on && nnv && keynorm_on()) key_soft();
    if (!go_on) {
        fr_nat(&k, 1, nnv + nv > BATCH_V || nni + ni > 3 * BATCH_V, memcmp(u.m, nun.m, sizeof u.m) ? 0 : 3);
        ff12_gpu_flush();
        fr_newkey();
        bkey = k; bk_raw();
        kc_eq = 1;
        bkey_ok = 1;
        nun = u;
        nwat = *w;
        nkind = 6;
    }
    float gx[64], gz[64];                          /* (the program's sums: x a row, z a column) */
    gx[0] = w->w[0][0]; gz[0] = w->w[0][2];
    for (int r = 1; r < rows; r++) gx[r] = gx[r - 1] + w->w[0][1];
    for (int c = 1; c < cols; c++) gz[c] = gz[c - 1] + w->w[0][3];
    const int base = nnv;
    VtxN *o = nvb + nnv;
    for (int i = 0; i < nv; i++, o++, hq += 4) {   /* (the grid position here: calls of one state join one batch) */
        const int r = (int)(hq[3] & 255), c = (int)((hq[3] >> 8) & 255);
        float hv[3];
        memcpy(hv, hq, 12);
        o->x = gx[r]; o->y = hv[0]; o->z = gz[c]; o->w = 1.0f;
        o->c[0] = (uint8_t)r; o->c[1] = (uint8_t)c; o->c[2] = o->c[3] = 0;
        o->s = hv[1]; o->t = hv[2]; o->q = 1.0f;
    }
    nnv += nv;
    uint16_t *x = nib + nni;
    for (int r = 0; r + 1 < rows; r++)
        for (int c = 0; c + 1 < cols; c++) {
            const uint16_t o0 = (uint16_t)(base + r * cols + c), n0 = (uint16_t)(o0 + cols);
            x[0] = o0; x[1] = n0; x[2] = (uint16_t)(o0 + 1);
            x[3] = n0; x[4] = (uint16_t)(o0 + 1); x[5] = (uint16_t)(n0 + 1);
            x += 6;
        }
    nni += ni;
    if (prim & 16) {                               /* (the texels: all of the texture) */
        if (0.0f < ns0) ns0 = 0.0f;
        if (1.0f > ns1) ns1 = 1.0f;
        if (0.0f < nt0) nt0 = 0.0f;
        if (1.0f > nt1) nt1 = 1.0f;
    }
    stat_draws += (uint64_t)(ni / 3);
    if (ff12_gsp_act) gsp_nat(prim, ctxt, (uint64_t)(ni / 3));
    else if (ff12_gpdbg) gsp_bnote();
}

/* --sv7 1 (lane SV7 2026-11-29; ff12_nfx.c p742_rec): one call of unit 7429 (strip vertices) - its raw vertices copied
   once into the batch's room (48 bytes each), its triangles (call-local indices) into the index list, its constants as
   a sub-draw's uniforms (vs_strip7): a kind-8 native batch, joined with the one before while the GS state (key) and
   XYOFFSET / the Z format are the same (the calls' own transforms are per sub-draw). The texels sampled are not known
   here (the vertex shader computes S T Q): the batch's extents are the whole texture (0..1), as the water's */
int ff12_gpu_strip7_ok(void) { return be_strip7_ok(); }
void ff12_gpu_strip7(uint32_t prim, int ctxt, const void *c0, const void *v, int nv, const uint16_t *idx, int ni)
{
    if (ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip) */
    PK_SYNC();
    FX_SYNC();
    CH0_EV();
    const int cap = (int)(BATCH_V * sizeof(VtxN) / 48);   /* (room or nvb_own: 48-byte vertices) */
    if (nv <= 0 || ni <= 0 || nv > cap || ni > 3 * BATCH_V) return;
    if (!nss && !(nss = malloc(BE_S7SUB_MAX * sizeof *nss))) return;
    const float *c = (const float *)c0;            /* (E4RStrip7: m[16], cs[4], par[4], box[4], ext[4]) */
    Key k;
    key_cur(&k, prim, ctxt);
    BeNative u;
    memset(&u, 0, sizeof u);
    int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(gs_regs.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;                 /* as put() */
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    int go_on = !(nbv || !bkey_ok || nkind != 8 || !nnv || nnv + nv > cap || nni + ni > 3 * BATCH_V || nnss >= BE_S7SUB_MAX ||
                  !kc_eq || memcmp(u.xf, nun.xf, sizeof u.xf) != 0);
    if (go_on && keynorm_on()) key_soft();
    if (!go_on) {
        fr_nat(&k, 1, nnv + nv > cap || nni + ni > 3 * BATCH_V || nnss >= BE_S7SUB_MAX, 3);
        ff12_gpu_flush();
        fr_newkey();
        bkey = k; bk_raw();
        kc_eq = 1;
        bkey_ok = 1;
        nun = u;
        nkind = 8;
        nnss = 0;
    }
    BeS7Sub *sb = &nss[nnss++];
    sb->v0 = (uint32_t)nnv; sb->i0 = (uint32_t)nni; sb->ni = (uint32_t)ni; sb->nv = (uint32_t)nv;
    memcpy(sb->m, c, 32 * sizeof(float));         /* (m cs par box ext) */
    sb->bb[0] = c[32] - u.xf[0] + u.xf[2]; sb->bb[1] = c[33] - u.xf[1] + u.xf[2];   /* (window -> target pixels, as vs_strip7) */
    sb->bb[2] = c[34] - u.xf[0] + u.xf[2]; sb->bb[3] = c[35] - u.xf[1] + u.xf[2];
    memcpy((uint8_t *)(void *)nvb + 48u * (size_t)nnv, v, 48u * (size_t)nv);
    memcpy(nib + nni, idx, 2u * (size_t)ni);
    nnv += nv;
    nni += ni;
    if (prim & 16) {                               /* (the texels: the record's S T extents; --sv7 / cbec: all of the texture) */
        const float *x = c + 28;                   /* (E4RStrip7.ext: s0 t0 s1 t1) */
        if (x[0] < ns0) ns0 = x[0];
        if (x[2] > ns1) ns1 = x[2];
        if (x[1] < nt0) nt0 = x[1];
        if (x[3] > nt1) nt1 = x[3];
    }
    stat_draws += (uint64_t)(ni / 3);
    if (ff12_gsp_act) gsp_nat(prim, ctxt, (uint64_t)(ni / 3));
    else if (ff12_gpdbg) gsp_bnote();
}

/* --mflush 16 (lane MFUSE 2026-12-05; ff12_nfx.c pb78_run, ff12_gs.c gs_e4_rec): one call of unit b78e with both passes
   in one strip (E4RVtxF) - a kind-9 native batch keyed by pass 1's GS state (the registers now: its header came first),
   joined with the one before while that key is the same (consecutive calls: one draw); its vertices as the GS path's Vtx
   (pk_vtx's window position and depth) with pass 2's colour and S T beside pass 1's. The flush draws it with pass 1's
   state but blend ONE / ONE_MINUS_SRC_ALPHA, no alpha test and no depth write (b78e's TEST: NEVER + FB_ONLY) */
int ff12_gpu_fuse_ok(void) { return ff12_gpu_on && be_fuse_ok(); }
void ff12_gpu_fuse(uint32_t prim, int ctxt, const E4RVtxF *v, int nv)
{
    if (ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip) */
    PK_SYNC();
    FX_SYNC();
    CH0_EV();
    const int cap = (int)(BATCH_V * sizeof(VtxN) / sizeof(VtxF));
    int ni = 0;
    for (int i = 2; i < nv; i++) ni += (v[i].fl & 1) ? 0 : 3;
    if (nv < 3 || !ni || nv > cap || ni > 3 * BATCH_V) return;
    Key k;
    key_cur(&k, prim, ctxt);
    BeNative u;
    memset(&u, 0, sizeof u);
    const int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
    int go_on = !(nbv || !bkey_ok || nkind != 9 || fu_two || !nnv || nnv + nv > cap || nni + ni > 3 * BATCH_V || nnfu >= FU_MAXC || !kc_eq);
    if (go_on && keynorm_on()) key_soft();
    if (!go_on) {
        fr_nat(&k, 1, nnv + nv > cap || nni + ni > 3 * BATCH_V || nnfu >= FU_MAXC, 3);
        ff12_gpu_flush();
        fr_newkey();
        bkey = k; bk_raw();
        kc_eq = 1;
        bkey_ok = 1;
        nun = u;
        nkind = 9;
        nnfu = 0;
        fu_two = 0;
    }
    const int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    VtxF *o = (VtxF *)(void *)nvb + nnv;
    const int fst = (prim & 256) != 0;
    for (int i = 0; i < nv; i++) {
        const E4RVtxF *e = &v[i];
        VtxF w;
        w.x = (float)((int32_t)(e->xy & 0xFFFF) - ox) / 16.0f + (0.5f - 1.0f / 64.0f);   /* (as pk_vtx) */
        w.y = (float)((int32_t)(e->xy >> 16) - oy) / 16.0f + (0.5f - 1.0f / 64.0f);
        w.z = ff12_gpu_zf(e->z, zpsm);
        memcpy(w.c, &e->rgba1, 4); memcpy(w.c2, &e->rgba2, 4);
        w.s = e->s1; w.t = e->t1; w.q = e->q; w.s2 = e->s2; w.t2 = e->t2; w.pad[0] = w.pad[1] = 0.0f;
        memcpy(&o[i], &w, sizeof w);               /* (batch memory: written once) */
        if (prim & 16) {                           /* (the texels: as put()'s extents, both passes') */
            const float qq = fst ? 1.0f : e->q != 0.0f ? e->q : 1.0f;
            const float sa = e->s1 / qq, ta = e->t1 / qq, sb = e->s2 / qq, tb = e->t2 / qq;
            if (sa < ns0) ns0 = sa;
            if (sa > ns1) ns1 = sa;
            if (sb < ns0) ns0 = sb;
            if (sb > ns1) ns1 = sb;
            if (ta < nt0) nt0 = ta;
            if (ta > nt1) nt1 = ta;
            if (tb < nt0) nt0 = tb;
            if (tb > nt1) nt1 = tb;
        }
    }
    uint16_t *x = nib + nni;
    for (int i = 2; i < nv; i++) {
        if (v[i].fl & 1) continue;                 /* (ADC: no triangle) */
        x[0] = (uint16_t)(nnv + i - 2); x[1] = (uint16_t)(nnv + i - 1); x[2] = (uint16_t)(nnv + i);
        x += 3;
    }
    nnv += nv;
    nni += ni;
    fu_end[nnfu++] = nni;
    cnt_fu[0]++; cnt_fu[2] += (uint64_t)nv;
    stat_draws += (uint64_t)(ni / 3);
    if (ff12_gsp_act) gsp_nat(prim, ctxt, (uint64_t)(ni / 3));
    else if (ff12_gpdbg) gsp_bnote();
}

/* --mflush 128 (lane MFUSE2 2026-12-05; ff12_nfx.c pb78_run, ff12_gs.c gs_e4_rec): b78e's calls whose pass 2 samples its
   own texture (Mateus' burst: T8 128 x 128 with CLUT 3b10, then T8 64 x 64 with CLUT 3b14, each pass reloading its CLUT).
   The GS side finds pass 1's palette row (the CLUT buffer as pass 1's header left it), does pass 2's CLUT load (the one
   pass 2's header does right after the record) and finds its row; the batch is keyed as an atlas batch (CA_MARK: a CLUT
   load no longer ends it) by pass 1's state, with pass 2's TEX0 and both rows fixed for the batch - the next call's two
   headers (TEX0 back and forth, the CLUTs reloaded) leave it open, so consecutive calls are one draw. The flush looks up
   pass 2's texture whole (its S T repeat with a per-call offset) and the back-end samples each texture through a P8
   view of its row (exact palettes: the entries the GS loads). Not exact as --mflush 16 (pass 1 not rounded to 8 bits,
   the frame alpha As1). */
int ff12_gpu_fuse2_ok(void) { return ff12_gpu_on && be_fuse_ok() && be_fuse2_ok() && ff12_gpu_ca_asked(); }
int ff12_gpu_fuse2_row(uint64_t tex0, int *gen)
{
    if (!ca_on()) return -1;
    const int psm = (int)((tex0 >> 20) & 63);
    if (!(psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH)) return -1;
    const int ppsm = (psm == T4 || psm == T4HL || psm == T4HH) ? T4 : T8;
    const int off = ppsm == T4 ? (int)((tex0 >> 56) & 31) * 16 : 0;
    cnt_fu2[7]++;
    if (ca_lver != gs_clut_ver || ca_ltexa != gs_regs.texa || ca_lpsm != ppsm || ca_loff != off) ca_find(ppsm, gs_regs.texa, off);
    if (!ca_lok) return -1;
    ca_used[ca_lrow] = 1;
    *gen = (int)ca_rgen[ca_lrow];
    return ca_lrow;
}
void ff12_gpu_fuse2(uint32_t prim, int ctxt, const E4RVtxF *v, int nv, uint64_t tex0b, int row1, int gen1, int row2, int gen2)
{
    if (ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip) */
    if (row1 < 0 || row2 < 0) {                    /* (never in the census: --gpureint entries from a target) */
        if (cnt_fu2[2]++ < 8) LOG("MFUSE2 f%llu: a two-texture call without palette rows (%d %d): not drawn\n",
                                  (unsigned long long)hle_frame, row1, row2);
        return;
    }
    PK_SYNC();
    FX_SYNC();
    CH0_EV();
    const int cap = (int)(BATCH_V * sizeof(VtxN) / sizeof(VtxF));
    int ni = 0;
    for (int i = 2; i < nv; i++) ni += (v[i].fl & 1) ? 0 : 3;
    if (nv < 3 || !ni || nv > cap || ni > 3 * BATCH_V) return;
    Key k;
    key_cur(&k, prim, ctxt);
    k.clut_ver = CA_MARK;                          /* (the palettes are the batch's own rows: CLUT loads leave it open) */
    BeNative u;
    memset(&u, 0, sizeof u);
    const int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
    const int full = nnv + nv > cap || nni + ni > 3 * BATCH_V || nnfu >= FU_MAXC;
    int go_on = !(nbv || !bkey_ok || nkind != 9 || !fu_two || !nnv || full || fu_tb != tex0b || fu_r1 != row1 ||
                  fu_r2 != row2 || memcmp(&k, &bkey, sizeof k));
    if (go_on && keynorm_on()) key_soft();
    if (!go_on) {
        fr_nat(&k, 1, full, 3);
        ff12_gpu_flush();
        fr_newkey();
        bkey = k; bk_raw();
        kc_eq = !memcmp(&kc, &bkey, sizeof kc);
        bkey_ok = 1;
        nun = u;
        nkind = 9;
        nnfu = 0;
        fu_two = 1; fu_tb = tex0b; fu_r1 = row1; fu_r2 = row2;
    } else cnt_fu2[5]++;
    if (ca_rgen[row1] != (uint32_t)gen1 || ca_rgen[row2] != (uint32_t)gen2) cnt_fu2[3]++;   /* (must stay 0) */
    ca_stamp[row1] = ca_stamp[row2] = ca_bser;     /* (the queued batch's rows: not replaced before it is drawn) */
    const int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    const float tw2 = (float)(1 << ((tex0b >> 26) & 15)), th2 = (float)(1 << ((tex0b >> 30) & 15));
    VtxF *o = (VtxF *)(void *)nvb + nnv;
    const int fst = (prim & 256) != 0;
    for (int i = 0; i < nv; i++) {
        const E4RVtxF *e = &v[i];
        VtxF w;
        w.x = (float)((int32_t)(e->xy & 0xFFFF) - ox) / 16.0f + (0.5f - 1.0f / 64.0f);   /* (as pk_vtx) */
        w.y = (float)((int32_t)(e->xy >> 16) - oy) / 16.0f + (0.5f - 1.0f / 64.0f);
        w.z = ff12_gpu_zf(e->z, zpsm);
        memcpy(w.c, &e->rgba1, 4); memcpy(w.c2, &e->rgba2, 4);
        w.s = e->s1; w.t = e->t1; w.q = e->q; w.s2 = e->s2; w.t2 = e->t2; w.pad[0] = tw2; w.pad[1] = th2;   /* (pad: texture 2's size) */
        memcpy(&o[i], &w, sizeof w);               /* (batch memory: written once) */
        if (prim & 16) {                           /* (texture 1's texels: pass 1's S T only) */
            const float qq = fst ? 1.0f : e->q != 0.0f ? e->q : 1.0f;
            const float sa = e->s1 / qq, ta = e->t1 / qq;
            if (sa < ns0) ns0 = sa;
            if (sa > ns1) ns1 = sa;
            if (ta < nt0) nt0 = ta;
            if (ta > nt1) nt1 = ta;
        }
    }
    uint16_t *x = nib + nni;
    for (int i = 2; i < nv; i++) {
        if (v[i].fl & 1) continue;                 /* (ADC: no triangle) */
        x[0] = (uint16_t)(nnv + i - 2); x[1] = (uint16_t)(nnv + i - 1); x[2] = (uint16_t)(nnv + i);
        x += 3;
    }
    nnv += nv;
    nni += ni;
    fu_end[nnfu++] = nni;
    cnt_fu[0]++; cnt_fu[2] += (uint64_t)nv; cnt_fu2[0]++;
    stat_draws += (uint64_t)(ni / 3);
    if (ff12_gsp_act) gsp_nat(prim, ctxt, (uint64_t)(ni / 3));
    else if (ff12_gpdbg) gsp_bnote();
    static uint64_t lf;
    if (hle_frame >= lf + 300) {
        lf = hle_frame;
        LOG("MFUSE2 f%llu: two-texture calls %llu (joined %llu), batches %llu; no rows %llu, rows lost %llu, texture 2 missing %llu / not its size %llu; lookups %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)cnt_fu2[0], (unsigned long long)cnt_fu2[5],
            (unsigned long long)cnt_fu2[1], (unsigned long long)cnt_fu2[2], (unsigned long long)cnt_fu2[3],
            (unsigned long long)cnt_fu2[4], (unsigned long long)cnt_fu2[6], (unsigned long long)cnt_fu2[7]);
    }
}

/* B2 (ff12_b2.h): a batch of render mode 1's calls made on the VIF1 side - the key from its register shadow, the
   uniforms, vertices, indices, extents and soft boundaries ff12_gpu_native_tris would have made - drawn now, after the
   GS model's queued batch (one submission order). The key's CLUT version is the GS model's now: nothing between the
   calls and this record could change the CLUT the batch uses (the VIF1 side's barriers) */
static uint64_t cnt_b2_rec, cnt_b2_calls, cnt_b2_pre;
/* B2's fast flush (see b2c): 1 = the queued native batch drawn with the last B2 flush's BeDraw; 0 = flush it */
#ifndef HLE_VITA
/* (host debug FF12_B2WHY=1, gsfight) why a queued B2 batch is not drawn by the fast flush: by reason and kind, and for
   a key that differs, the fields (as --flushwhy's), every 300 frames */
static uint64_t b2w_n[8][5], b2w_kf[1 << KF_N], b2w_nok[8];
static void b2_why(int r)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("FF12_B2WHY"); on = e && *e == '1'; }
    if (!on) return;
    b2w_n[r][nkind < 5 ? nkind : 0]++;
    if (r == 1 && nkind == 3) b2w_nok[b2c_nok & 7]++;
    if (r == 4) {
        const Key *a = &bkey, *b = &b2c.key;
        unsigned m = 0;
        if ((a->frame ^ b->frame) & 0xFFFFFFFFull) m |= 1u << KF_FB;
        if ((a->frame ^ b->frame) >> 32) m |= 1u << KF_FBMSK;
        if (a->zbuf != b->zbuf) m |= 1u << KF_ZBUF;
        if (a->test != b->test) m |= 1u << KF_TEST;
        if (a->alpha != b->alpha) m |= 1u << KF_ALPHA;
        if ((a->tex0 ^ b->tex0) & 0x3FFFFFFFFull) m |= 1u << KF_TEX;
        if ((a->tex0 ^ b->tex0) & 0x1C00000000ull) m |= 1u << KF_TFX;
        if ((a->tex0 ^ b->tex0) >> 37) m |= 1u << KF_CLUTF;
        if (a->clamp != b->clamp) m |= 1u << KF_CLAMP;
        if (a->scissor != b->scissor) m |= 1u << KF_SCISSOR;
        if (a->texa != b->texa) m |= 1u << KF_TEXA;
        if (a->clut_ver != b->clut_ver) m |= 1u << KF_CLUTV;
        if (a->prim_bits != b->prim_bits) m |= 1u << KF_PRIM;
        if (a->ntex != b->ntex) m |= 1u << KF_MISC;
        b2w_kf[m]++;
    }
    static uint64_t last;
    if (hle_frame >= last + b1a_iv(300)) {
        last = hle_frame;
        static const char *const rn[8] = {"fast", "not ok", "GS work since", "copies live", "key", "GPU CLUT", "texels", "?"};
        char o[900];
        int w = 0;
        for (int i = 0; i < 7; i++)
            w += snprintf(o + w, sizeof o - (size_t)w, " %s %llu/%llu/%llu/%llu;", rn[i], (unsigned long long)b2w_n[i][1],
                          (unsigned long long)b2w_n[i][2], (unsigned long long)b2w_n[i][3], (unsigned long long)b2w_n[i][4]);
        LOG("B2WHY f%llu (kind 1/2/3/4):%s\n", (unsigned long long)hle_frame, o);
        LOG("B2WHY   env not ok: last flush B2 but ok %llu, no target %llu, GPU CLUT guard %llu, samples a target %llu, "
            "GPU CLUT palette %llu, copies live %llu, last flush a GS-model batch %llu, a native batch not B2 %llu\n",
            (unsigned long long)b2w_nok[0], (unsigned long long)b2w_nok[1], (unsigned long long)b2w_nok[2],
            (unsigned long long)b2w_nok[3], (unsigned long long)b2w_nok[4], (unsigned long long)b2w_nok[5],
            (unsigned long long)b2w_nok[6], (unsigned long long)b2w_nok[7]);
        memset(b2w_nok, 0, sizeof b2w_nok);
        for (int t = 0; t < 8; t++) {
            unsigned bm = 0; uint64_t bn = 0;
            for (unsigned m = 0; m < (1u << KF_N); m++) if (b2w_kf[m] > bn) { bn = b2w_kf[m]; bm = m; }
            if (!bn) break;
            w = 0; o[0] = 0;
            for (int f = 0; f < KF_N; f++) if (bm >> f & 1) w += snprintf(o + w, sizeof o - (size_t)w, "%s%s", w ? "+" : "", f == KF_MISC ? "ntex" : kf_name[f]);
            LOG("B2WHY   key fields %s: %llu\n", o, (unsigned long long)bn);
            b2w_kf[bm] = 0;
        }
        memset(b2w_n, 0, sizeof b2w_n); memset(b2w_kf, 0, sizeof b2w_kf);
    }
}
#else
static inline void b2_why(int r) { (void)r; }
#endif
/* CH1 --chdirect (lane CH; Vita / host FF12_CHDIRECT; default 0): character (kind-4) batches resolved once per key.
   bit 1 (CH1a): a 64-entry table (bit 2: a hit also becomes one of --charrec's 4 states) of the full flushes' states (B2C) for kind-4 keys that sample no target and whose
   texture, if any, is a named one (--nchartex: ct_use, not GS memory), kept across GS-side work and other flushes
   (unlike --charrec's 4 states, which ff12_gs_ev and any other flush clear). A batch whose key is there and whose
   inputs the full flush would read are unchanged takes B2's fast flush with that state: the inputs are recomputed as
   the full flush computes them - the target (rt_find: the same slot, its back-end target and size), the depth buffer
   (zb_get), the named texture (ct_use: its texture, palette, size, alpha range) - and the full flush's own side
   work on them is done the same way first (deferred transfers into the target, pending copies into the target and the
   texture's area, --rtcover's coverage, an upload when memory got newer data there, --dofrt's phase reset); everything else in its BeDraw
   is a function of the key. Not taken (the full flush instead) with a light-mask atlas, --c3 overlay, E4 capture,
   composite runs, a GPU CLUT guard on the target or --envdiag 5. Exact: the same BeDraw (host
   FF12_CHARREC_CHECK=1 checks every hit against the full flush, as --charrec's). */
int ff12_chdirect = -1;
/* --chdbg (lane CH, DEBUG bounds, wrong picture; default 0): bit 1 the gxm back-end's kept char set-up (ff12_gpu_gxm.c);
   bit 2 a character record joins the queued kind-4 batch whatever its texture (TEX0, CLAMP, TEXA, named texture, CLUT
   version, filter class) and uniforms (the batch's first record's are drawn) - one flush and one back-end set-up per run
   of records with the same target, depth, test and blend: the ceiling of a char-run submit's GS-side saving */
int ff12_chdbg;
static uint64_t cnt_chdbg[2];
static int chdirect(void)
{
    if (ff12_chdirect < 0) { const char *e = getenv("FF12_CHDIRECT"); ff12_chdirect = e ? atoi(e) : FF12_DEF_CHDIRECT; }
    return ff12_chdirect;
}
#define CHT_N 64
typedef struct {
    B2C c;
    uint32_t h, ser;
    BeTex *nt_tex, *nt_pal;                        /* (the named texture as the full flush found it) */
    int nt_tw, nt_th, nt_amin, nt_amax, nt_hw;
    int rw, rh;
} ChEnt;
static ChEnt cht[CHT_N];
static uint32_t cht_h[CHT_N];                      /* (the entries' hashes, packed: a lookup reads 4 cache lines, not 64) */
static int cht_n;
static uint32_t cht_ser;
static uint64_t cnt_ch[10];                        /* hits, no entry, refused: state, target, depth, texture, put, put refused,
                                                      entries replaced, (spare) */
static inline uint32_t ch_hash(const Key *k)
{
    const uint32_t *w = (const uint32_t *)k;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < sizeof *k / 4; i++) h = (h ^ w[i]) * 16777619u;
    return h;
}
static void ch_put(const B2C *c)                   /* (the full flush's state for its kind-4 key) */
{
    const Key *k = &c->key;
    int tex = (k->prim_bits & 16) != 0;
    if (!c->ok || c->d.tex_rt || c->d.pal_rt || c->d.pidx || (tex && (!k->ntex || (k->ntex & CENV_NTEX_CHECK))) ||
        ff12_envdiag == 5) { cnt_ch[7]++; return; }
    CsTex *nt = NULL;
    if (tex) {
        uint32_t id = k->ntex - 1;
        nt = id < CENV_MAX_TEX ? cs_tex[id] : NULL;
        if (!nt || !nt->tex || c->d.tex != nt->tex) { cnt_ch[7]++; return; }
    }
    uint32_t h = ch_hash(k);
    int i = 0;
    while (i < cht_n && (cht_h[i] != h || memcmp(&cht[i].c.key, k, sizeof *k))) i++;
    if (i == cht_n) {
        if (cht_n < CHT_N) i = cht_n++;
        else { i = 0; for (int j = 1; j < CHT_N; j++) if (cht[j].ser < cht[i].ser) i = j; cnt_ch[8]++; }
    }
    ChEnt *e = &cht[i];
    e->c = *c; e->h = h; e->ser = ++cht_ser; cht_h[i] = h;
    e->rw = c->r ? c->r->w : 0; e->rh = c->r ? c->r->h : 0;
    e->nt_tex = nt ? nt->tex : NULL; e->nt_pal = nt ? nt->pal : NULL;
    e->nt_tw = nt ? nt->tw : 0; e->nt_th = nt ? nt->th : 0;
    e->nt_amin = nt ? nt->amin : 0; e->nt_amax = nt ? nt->amax : 0; e->nt_hw = nt ? nt->hw : 0;
    cnt_ch[6]++;
}
#define CHT_T(i) do { if (cht_tb) { uint64_t t_ = ff12_bt_now(); cht_t[i] += t_ - cht_tb; cht_tb = t_; } } while (0)
static B2C *ch_hit(void)                           /* (bkey: the queued kind-4 batch's key) */
{
    uint64_t cht_tb = __builtin_expect(ff12_bt > 0, 0) ? ff12_bt_now() : 0;
    if (cht_tb) cht_tn++;
    const Key *k = &bkey;
    uint32_t h = ch_hash(k);
    int i = 0;
    while (i < cht_n && (cht_h[i] != h || memcmp(&cht[i].c.key, k, sizeof *k))) i++;
    CHT_T(0);                                      /* (--bt: ch_hit's parts by plain timers - it runs before the fast
                                                      flush's own --bt stages begin) */
    if (i == cht_n) { cnt_ch[1]++; return NULL; }
    ChEnt *e = &cht[i];
    if (c3x_rt || c3_ov || e4_cap || crun_n || crun_rt_ok) { cnt_ch[2]++; return NULL; }
    /* the target, as fl_rt finds it, with its side work */
    uint32_t fbp = (uint32_t)(k->frame & 511), fbw = (uint32_t)((k->frame >> 16) & 63);
    int fpsm = (int)((k->frame >> 24) & 63);
    if (ff12_dofrt != 0 && (ff12_dofrt > 0 || ff12_gpu_dofrt_on())) dof_ph = 0;   /* (dof_class's reset for a native batch) */
    Rt *r = rt_find(fbp, fbw, fpsm, 0);
    if (!r || r != e->c.r || r->be != e->c.d.rt || r->w != e->rw || r->h != e->rh) { cnt_ch[3]++; return NULL; }
    rt_b2t(r);
    if (ncpy_live) {
        cpy_need_rt(r);
        if (k->prim_bits & 16) {
            int tps = (int)((k->tex0 >> 20) & 63), ttw = 1 << ((k->tex0 >> 26) & 15), tth = 1 << ((k->tex0 >> 30) & 15);
            cpy_need((uint32_t)(k->tex0 & 0x3FFF), (uint32_t)((k->tex0 >> 14) & 63), tps, 0, 0, ttw > 1024 ? 1024 : ttw,
                     tth > 1024 ? 1024 : tth);
        }
    }
    if (rtc_on()) rtc_draw(r, k, 1, 0, 0, 0, 0, NULL);   /* (--rtcover: a native batch covers to the scissor's bottom) */
    if (r->chk_gen != pv_gen + 1 || r->chk_synced != r->synced) {
        if (rt_newer(r)) rt_upload(r, 0);
        else { r->chk_gen = pv_gen + 1; r->chk_synced = r->synced; }
    }
    CHT_T(1);                                      /* (the target and its side work) */
    /* the depth buffer, as fl_zb */
    int zte = (int)((k->test >> 16) & 1), ztst = (int)((k->test >> 17) & 3), zmsk = (int)((k->zbuf >> 32) & 1);
    static int zal = -1;
    if (zal < 0) { const char *ez = getenv("FF12_ZALWAYS"); zal = ez ? atoi(ez) : ff12_gpu_zalways_opt > 0; }
    BeZb *zb = zte && !(zal && ztst == 1 && zmsk) ? zb_get((uint32_t)(k->zbuf & 511), r->w, r->h) : NULL;
    if (zb != e->c.d.zb) { cnt_ch[4]++; return NULL; }
    if (gcl_n && gcl_rt == r) { cnt_ch[2]++; return NULL; }
    CHT_T(2);
    /* the named texture, as fl_tex */
    if (k->prim_bits & 16) {
        CsTex *nt = ct_use(k->ntex - 1, k->texa);
        if (!nt || !nt->tex || nt->tex != e->nt_tex || nt->pal != e->nt_pal || nt->tw != e->nt_tw || nt->th != e->nt_th ||
            nt->amin != e->nt_amin || nt->amax != e->nt_amax || nt->hw != e->nt_hw) { cnt_ch[5]++; return NULL; }
    }
    CHT_T(3);
    e->c.ev = ff12_gs_ev;                          /* (valid now: b2_fast's own checks follow) */
    cnt_ch[0]++;
    if (ff12_chdirect & 2) {                       /* (bit 2: also one of --charrec's states, for the batches that follow
                                                      with no GS-side work between) */
        if (b4m_k4slot > 0) { B2C *sl = k4c_slot(k); *sl = e->c; sl->ok = 1; }
        else k4c_put(&e->c);
        cnt_ch[9]++;
    }
    return &e->c;
}
static int b2_fast(int why)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("FF12_B2FAST"); on = !(e && *e == '0'); }
    if (!on || !nnv || nbv || nkind == 6 || nkind == 7 || nkind == 8 || nkind == 9) return 0;   /* (--wgpu: a water batch takes the full flush) */
    B2C *c = &b2c;
    k4c_chk = NULL;
    if (nkind == 4 && charrec_on()) {              /* --charrec: the kept kind-4 state with this key */
        int i = 0;
        while (i < k4c_n && memcmp(&K4C(i)->key, &bkey, sizeof bkey)) i++;
        if (i == k4c_n || K4C(i)->ev != ff12_gs_ev) {
            B2C *ch = (chdirect() & 1) ? ch_hit() : NULL;   /* (--chdirect 1: the key's resolved state) */
            if (!ch) { cnt_k4c[2]++; CH0_WHY(i == k4c_n ? 1 : 2); return 0; }
            c = ch;
        } else c = K4C(i);
    } else k4c_clear();                            /* (another kind's batch: it may draw where a kept state samples) */
    CH0_WHY(4);
    if (!c->ok) { b2_why(1); return 0; }
    if (c->ev != ff12_gs_ev) { b2_why(2); return 0; }
    if (ncpy_live && !b2cpy_on()) { b2_why(3); return 0; }
    CsTex *swt = NULL;                             /* --b2swap: the new batch's named texture */
    if (memcmp(&c->key, &bkey, sizeof bkey)) {
        if (!(swt = b2_swap_tex(&c->key, &bkey))) { b2_why(4); return 0; }
    }
    if (gcl_n && gcl_rt == c->r) { b2_why(5); return 0; }
    const Key *k = &bkey;
    if ((k->prim_bits & 16) && !swt) {             /* the texels sampled (as the flush's tfr_*): inside the last flush's */
        int wms = (int)(k->clamp & 3), wmt = (int)((k->clamp >> 2) & 3);
        float ftw = (float)(1 << ((k->tex0 >> 26) & 15)), fth = (float)(1 << ((k->tex0 >> 30) & 15));
        float smin = 0.0f, tmin = 0.0f, smax = 0.0f, tmax = 0.0f;
        if (ns1 >= ns0) {
            smin = ns0 * ftw < 0.0f ? ns0 * ftw : 0.0f; smax = ns1 * ftw;
            tmin = nt0 * fth < 0.0f ? nt0 * fth : 0.0f; tmax = nt1 * fth;
        }
        int cols = (wms == 1 || (wms == 0 && smin >= 0.0f && smax <= ftw)) ? (int)ceilf(smax) : 0;
        int rows = (wmt == 1 || (wmt == 0 && tmin >= 0.0f && tmax <= fth)) ? (int)ceilf(tmax) : 0;
        if (wms == 2) cols = (int)((k->clamp >> 14) & 1023) + 1;
        if (wmt == 2) rows = (int)((k->clamp >> 34) & 1023) + 1;
        int c0 = wms == 2 ? (int)((k->clamp >> 4) & 1023) : smin > 0.0f ? (int)floorf(smin) : 0;
        int r0 = wmt == 2 ? (int)((k->clamp >> 24) & 1023) : tmin > 0.0f ? (int)floorf(tmin) : 0;
        if (cols <= 0 || c0 >= cols) c0 = 0;
        if (rows <= 0 || r0 >= rows) r0 = 0;
        if (cols < 1) cols = 0;
        if (rows < 1) rows = 0;
        static int all = -1;
        if (all < 0) all = getenv("FF12_TFR_ALL") != NULL;
        if (all) cols = rows = 0;
        const int *p = c->tfr;                    /* [c0, cols) x [r0, rows), 0: the declared size */
        if (p[1] && (!cols || c0 < p[0] || cols > p[1])) { b2_why(6); CH0_WHY(3); return 0; }
        if (p[3] && (!rows || r0 < p[2] || rows > p[3])) { b2_why(6); CH0_WHY(3); return 0; }
    }
    if (c != &b2c) {                               /* (--charrec: a kept kind-4 state) */
        if (k4c_check()) { k4c_chk = c; return 0; }   /* (FF12_CHARREC_CHECK: the full flush, compared) */
        cnt_k4c[0]++;
        cnt_k4c[1] += c->d.tex_rt != NULL;
    }
    b2_why(0);
    PZ_SCOPE(gpu);
    ff12_bt_begin(4 + (nkind == 4 ? 2 : 3));      /* (--bt: B2's fast flush) */
    int bt_last __attribute__((cleanup(ff12_bt_end))) = BT_F_B2;
    cnt_flush++;
    fr_cnt[why]++;
    cnt_b2_fast++;
    int nrun = sg_n, run_end[MAX_RUN];
    if (nrun) { memcpy(run_end, sg_end, (size_t)nrun * sizeof *run_end); run_end[nrun] = nni; }
    sg_n = 0; sg_nbi = 0;
    int ue = nkind == 3 || nkind == 5 ? env_runs_take(nrun) : (sg_ue = 0);   /* (--envsub: the runs' own uniforms) */
    int nn_v = nnv, nn_i = nni, n_ccs = nccs, nn_c = nbi_char;
    const uint32_t e_npc = nnv && nkind == 1 ? nnp_cls : 0, e_npn = nnp_calls;   /* (--npart 1024) */
    nnp_cls = nnp_calls = 0;
    nnv = nni = 0;
    nccs = nccs_pal = 0; nbi_char = 0;
    ns0 = nt0 = 1e30f; ns1 = nt1 = -1e30f;
    int ea0 = na0, ea1 = na1;
    const int eqn1 = nqn1;                         /* (--ustq) */
    float ebox[8];
    memcpy(ebox, nbox, sizeof ebox);
    nrange_reset();
    Rt *r = c->r;
    BeDraw d = c->d;
    d.pink = 0;
    PK_D(d);
    FX_D(d);
    if (swt) {                                     /* --b2swap: the texture's part as the full flush makes it (nt) */
        b2_swap_apply(&d, k, swt);
        c->key = *k; c->d = d;                   /* (the next batch's state: this one's, before env_proofs) */
        c->eta[0] = swt->amin; c->eta[1] = swt->amax;
        memset(c->tfr, 0, sizeof c->tfr);        /* (a named texture: no texel range to keep inside) */
        cnt_b2_swap++;
        cnt_ct_draw++;
    }
    d.nrun = 0; d.run = NULL; d.runu = NULL; d.runl = NULL;
    d.env = nkind == 3;
    d.q1 = 0;
    if (d.env && (ff12_ustq & 1)) { d.q1 = !eqn1; cnt_ustq[eqn1 != 0]++; }   /* (--ustq 1: this batch's, not the kept BeDraw's) */
    {
    GZ_SCOPE(ev_proof);
    if (d.env && ue) env_proofs_runs(&d, k, nrun + 1, c->eta[0], c->eta[1]);   /* (--envsub: each run's ranges) */
    else if (d.env) env_proofs(&d, k, &nun, c->eta[0], c->eta[1], ea0, ea1, ebox);   /* (this batch's ranges) */
    else if (nkind == 5 && (ff12_cutz & 256)) lit_proofs(&d, k, ue, nrun + 1, &nun, &nlit, c->eta[0], c->eta[1]);   /* (--cutz 256) */
    }
    cnt_date += d.date != 0;
    uint64_t sc = k->scissor;
    int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
#ifndef HLE_VITA
    sct_box[0] = sx0; sct_box[1] = sy0; sct_box[2] = sx1; sct_box[3] = sy1; sct_box_ok = 1;
    sct_kind = "nat";
    sct_key(k);
#endif
    if (nrun) { d.nrun = nrun + 1; d.run = run_end; }
    if (ue) { d.runu = fl_ru; if (nkind == 5) d.runl = fl_rl; }
#ifndef HLE_VITA
    if (ff12_b1_on > 0) ff12_b1_flush(1, 0, (int)d.palon, d.pass2, nrun, d.onepass);
#endif
    lz_pre(&d);
    if (nkind == 2) { if (bv_placed && nvb2 != nvb2_own) be_draw_batch2(&d, nvb2, nn_v, nib, nn_i, &nun2); else be_draw_native2(&d, &nun2, nvb2, nn_v, nib, nn_i); }
    else if (nkind == 3) { nev_census(&d, k, &nun, (const VtxN *)cs_base, nib32, nn_i); be_draw_native_s(&d, &nun, (const VtxN *)cs_base, nn_v, nib32, nn_i); }
    else if (nkind == 5) be_draw_lit_s(&d, &nun, &nlit, (const VtxL *)lm_base, nn_v, nib32, nn_i);   /* (--envgpu) */
    else if (nkind == 4) { if (ff12_charrec <= 0 || !(ff12_charrec & 8)) ch2_draw(&d, &nun2, nn_c, n_ccs); else chr_n = 0; cnt_cc_flush++; }
    else if (nkind == 6) be_draw_water(&d, &nun, &nwat, nvb, nn_v, nib, nn_i);   /* (--wgpu) */
    else {
        if (e_npc) be_np_hint(e_npc, e_npn);       /* (--npart 1024) */
        if (bv_placed) be_draw_batch(&d, nvb, nn_v, nib, nn_i, &nun);
        else be_draw_native(&d, &nun, nvb, nn_v, nib, nn_i);
        if (e_npc) be_np_hint(0, 0);
    }
    if (bv_placed) batch_mem();
    {
        int nr = 1;
        if ((d.pass2 || d.runu) && nrun) { nr = 0; for (int q = 0; q <= nrun; q++) nr += run_end[q] > (q ? run_end[q - 1] : 0); }
        fr_draws += (uint64_t)(nr * (d.pass2 && !d.onepass ? 2 : 1));
        if (ff12_gsp_on) gsp_flushed(FR_B2, (uint64_t)(nr * (d.pass2 && !d.onepass ? 2 : 1)), 0);
    }
    rt_serial++;
    cur_rt_for_pages = r;                          /* the pages under the batch (each run's box: the scissor's) */
    uint32_t fbp = (uint32_t)(k->frame & 511), fbw = (uint32_t)((k->frame >> 16) & 63);
    int fpsm = (int)((k->frame >> 24) & 63);
    int mx0 = sx0 < 0 ? 0 : sx0, my0 = sy0 < 0 ? 0 : sy0, mx1 = sx1 > r->w - 1 ? r->w - 1 : sx1, my1 = sy1 > r->h - 1 ? r->h - 1 : sy1;
    if (mx1 >= mx0 && my1 >= my0) {                /* (the same box for each run: its pages set once, mk_end) */
        GZ_SCOPE(ev_mark);
        { static int env = -1; if (env < 0) { const char *e = getenv("FF12_MKDEFER"); env = 1; if (e) ff12_mkdefer = atoi(e); } }   /* (host) */
        if (ff12_mkdefer > 0 && !ff12_rbd_live) {  /* --mkdefer: pending (above) */
            if (mkp.on && !mkp.gs && mkp.rt == (const void *)r && mkp.fbp == fbp && mkp.fbw == fbw && mkp.fpsm == fpsm && mkp.x0 == mx0 &&
                mkp.y0 == my0 && mkp.x1 == mx1 && mkp.y1 == my1) {
                mkp.reps += (uint32_t)nrun + 1;
                cnt_mkd[1]++;
            } else {
                mk_begin();                        /* (applies the pending ones first) */
                for_pages(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1, mk_note);
                if (mk_idx) {
                    mkp.fbp = fbp; mkp.fbw = fbw; mkp.fpsm = fpsm; mkp.x0 = mx0; mkp.y0 = my0; mkp.x1 = mx1; mkp.y1 = my1;
                    mkp.rt = r; mkp.reps = (uint32_t)nrun + 1; mkp.gs = 0; mkp.on = 1;
                    cnt_mkd[0]++;
                }
            }
        } else {
            mk_begin();
            for_pages(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1, mk_note);
            mk_end((uint32_t)nrun + 1);
        }
    }
    bb_x0 = bb_y0 = 1e9f;
    bb_x1 = bb_y1 = -1e9f;
    sb_on = 0;
    stat_batches++;
    cnt_runs_drawn += (uint64_t)nrun;
    return 1;
}
static void gpu_b2_native_(const B2Hdr *h, const B2Soft *s, const void *vv, const uint16_t *idx);
/* --cbdiag 1 (diagnostic, counts only): why character records do not join the queued kind-4 batch, and how many
   sub-draws have the same uniforms (palette, skin, cull, clip) as the one before them in the batch */
int ff12_cbdiag = -1;                              /* (-1: host FF12_CBDIAG; Vita --cbdiag) */
static uint64_t cbd_n[16], cbd_kf[16], cbd_uf[8];
static void cb_diag(const B2Hdr *h, const CcSub *sb, const float *pal, const Key *k, int go_on, int room)
{
    enum { D_REC, D_JOIN, D_NOTQ, D_ROOM, D_KEY, D_KEYONLY, D_U2, D_U2ONLY, D_SUB, D_SAMEPREV, D_SAMEPAL, D_SAMESKIN,
           D_KEYTEX, D_PASS2 };
    cbd_n[D_REC]++;
    if (go_on) cbd_n[D_JOIN]++;
    else if (nbv || !bkey_ok || nkind != 4) cbd_n[D_NOTQ]++;
    else {
        int kd = memcmp(k, &bkey, sizeof *k) != 0, ud = memcmp(b2_u2(h), &nun2, sizeof nun2) != 0;
        if (room) cbd_n[D_ROOM]++;
        if (kd) {
            cbd_n[D_KEY]++;
            if (!ud) cbd_n[D_KEYONLY]++;
            const uint64_t *a = &k->frame, *b = &bkey.frame;
            int only_tex = 1;
            for (int f = 0; f < 11; f++) if (a[f] != b[f]) { cbd_kf[f]++; if (f != 4 && f != 5) only_tex = 0; }
            if (k->prim_bits != bkey.prim_bits) { cbd_kf[11]++; only_tex = 0; }
            if (k->clut_ver != bkey.clut_ver) cbd_kf[12]++;
            if (k->ntex != bkey.ntex) cbd_kf[13]++;
            if (k->kpad != bkey.kpad) { cbd_kf[14]++; only_tex = 0; }
            if (only_tex && !ud) cbd_n[D_KEYTEX]++;
        }
        if (ud) {
            cbd_n[D_U2]++;
            if (!kd) cbd_n[D_U2ONLY]++;
            const BeNative2 *x = b2_u2(h), *y = &nun2;
            if (memcmp(x->m, y->m, sizeof x->m)) cbd_uf[0]++;
            if (memcmp(x->l, y->l, sizeof x->l)) cbd_uf[1]++;
            if (memcmp(x->k, y->k, sizeof x->k)) cbd_uf[2]++;
            if (memcmp(x->par, y->par, sizeof x->par)) cbd_uf[3]++;
            if (memcmp(x->xf, y->xf, sizeof x->xf)) cbd_uf[4]++;
            if (memcmp(x->env, y->env, sizeof x->env)) cbd_uf[5]++;
        }
    }
    if ((k->test & 1) && ((k->test >> 12) & 3) != 0) cbd_n[D_PASS2]++;
    for (uint32_t j = 0; j < h->pad[0]; j++) {
        cbd_n[D_SUB]++;
        if (!j) continue;
        const CcSub *a = &sb[j], *b = &sb[j - 1];
        int sp = (a->nmat & 0xFF) == (b->nmat & 0xFF) && !memcmp(pal + a->pal, pal + b->pal, 64u * (a->nmat & 0xFF));
        int ss = !memcmp(a->skin, b->skin, sizeof a->skin) && (a->nmat >> 8) == (b->nmat >> 8) &&
                 !memcmp(a->clip, b->clip, sizeof a->clip);
        cbd_n[D_SAMEPAL] += (uint64_t)sp;
        cbd_n[D_SAMESKIN] += (uint64_t)ss;
        cbd_n[D_SAMEPREV] += (uint64_t)(sp && ss);
    }
    if ((cbd_n[D_REC] & 16383) == 0) {
        LOG("CBDIAG f%llu: records %llu joined %llu, not after a kind-4 batch %llu; refused: room %llu, key %llu (key only %llu, "
            "TEX0/CLAMP only with the same uniforms %llu), uniforms %llu (uniforms only %llu); alpha test with AFAIL %llu; "
            "sub-draws %llu: same palette as the one before %llu, same skin/cull/clip %llu, both %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)cbd_n[D_REC], (unsigned long long)cbd_n[D_JOIN],
            (unsigned long long)cbd_n[D_NOTQ], (unsigned long long)cbd_n[D_ROOM], (unsigned long long)cbd_n[D_KEY],
            (unsigned long long)cbd_n[D_KEYONLY], (unsigned long long)cbd_n[D_KEYTEX], (unsigned long long)cbd_n[D_U2],
            (unsigned long long)cbd_n[D_U2ONLY], (unsigned long long)cbd_n[D_PASS2], (unsigned long long)cbd_n[D_SUB],
            (unsigned long long)cbd_n[D_SAMEPAL], (unsigned long long)cbd_n[D_SAMESKIN], (unsigned long long)cbd_n[D_SAMEPREV]);
        static const char *const kn[15] = {"frame", "zbuf", "test", "alpha", "tex0", "clamp", "scissor", "texa", "fba",
                                           "pabe", "colclamp", "prim", "clut_ver", "ntex", "kpad"};
        char b[600]; int o = 0;
        for (int f = 0; f < 15; f++) o += snprintf(b + o, sizeof b - (size_t)o, " %s %llu", kn[f], (unsigned long long)cbd_kf[f]);
        o += snprintf(b + o, sizeof b - (size_t)o, " | uniforms: m %llu l %llu k %llu par %llu xf %llu env %llu",
                      (unsigned long long)cbd_uf[0], (unsigned long long)cbd_uf[1], (unsigned long long)cbd_uf[2],
                      (unsigned long long)cbd_uf[3], (unsigned long long)cbd_uf[4], (unsigned long long)cbd_uf[5]);
        LOG("CBDIAG   key fields differing:%s\n", b);
    }
}
/* --cchar: a B2 record of kind 4 (ff12_cchar.h): its sub-draws joined to the queued kind-4 batch when the key (raw and
   normalised: no soft boundary inside a character batch), the uniforms and room allow, else that batch drawn first;
   each sub-draw's chunk indices (absolute arena numbers) appended to nib32, its palette kept */
/* CH0 (lane CH stage 0, debug; --bt 1): kind-4 record intake by plain timers, outside the flushes --bt splits: the record
   path (ff12_gpu_b2_native for kind 4, the flush it triggers excluded) and that triggered flush; per record, sub-draw */

static void ch0_report(void)
{
    if (!ch0_n_rec) return;
    LOG("BT f%llu char records %llu (sub-draws %llu, skipped %llu): intake us %llu (%.2f a record), the flushes they "
        "trigger %llu (us %llu); in the intake: waiting light-mask projections drawn first %llu (us %llu), sub-draw copies "
        "us %llu\n", (unsigned long long)hle_frame, (unsigned long long)ch0_n_rec, (unsigned long long)ch0_n_sub,
        (unsigned long long)ch0_n_skip, (unsigned long long)ch0_t_rec, (double)ch0_t_rec / (double)ch0_n_rec,
        (unsigned long long)ch0_n_fl, (unsigned long long)ch0_t_fl, (unsigned long long)ch0_n_c3,
        (unsigned long long)ch0_t_c3, (unsigned long long)ch0_t_sub);
    if (cht_tn)
        LOG("BT f%llu --chdirect lookups %llu: us lookup %llu, target + side work %llu, depth %llu, texture %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)cht_tn, (unsigned long long)cht_t[0], (unsigned long long)cht_t[1],
            (unsigned long long)cht_t[2], (unsigned long long)cht_t[3]);
    memset(cht_t, 0, sizeof cht_t); cht_tn = 0;
    LOG("BT f%llu char intake parts us: before gpu_b2_char %llu, compares + key %llu, after the sub-draw loop %llu; "
        "> 1 ms: %llu / %llu / loop %llu / %llu; longest record %llu us\n", (unsigned long long)hle_frame,
        (unsigned long long)ch0_ip[0], (unsigned long long)ch0_ip[1], (unsigned long long)ch0_ip[3],
        (unsigned long long)ch0_isp[0], (unsigned long long)ch0_isp[1], (unsigned long long)ch0_isp[2],
        (unsigned long long)ch0_isp[3], (unsigned long long)ch0_imax);
    memset(ch0_ip, 0, sizeof ch0_ip); memset(ch0_isp, 0, sizeof ch0_isp); ch0_imax = 0;
    ch0_t_rec = ch0_t_fl = ch0_n_rec = ch0_n_fl = ch0_n_sub = ch0_n_skip = ch0_t_c3 = ch0_n_c3 = ch0_t_sub = 0;
}
static void gpu_b2_char(const B2Hdr *h, const uint8_t *p, const Key *k, const Key *kr, const Key *k0)
{
    GZ_SCOPE(cb_rec);
    uint64_t ct_a = __builtin_expect(ff12_bt > 0, 0) ? ff12_bt_now() : 0, ct_f0 = ch0_t_fl;
    if (ct_a && ch0_ie) { uint64_t x = ct_a - ch0_ie; ch0_ip[0] += x; ch0_isp[0] += x > 1000; }
    const CcSub *sb = (const CcSub *)p;
    const float *pal = (const float *)(p + h->pad[0] * sizeof(CcSub));
    uint32_t ni = 0;
    for (uint32_t j = 0; j < h->pad[0]; j++) ni += sb[j].ni;
    int go_on = !(nbv || !bkey_ok || nkind != 4 || nbi_char + (int)ni > 3 * BATCH_V || nccs + (int)h->pad[0] > CC_SUB ||
                  nccs_pal + (int)h->pad[1] > CC_SUB * BE_CHAR_PALAVG * 16 || memcmp(k, &bkey, sizeof *k) ||
                  memcmp(k0, &bkr, sizeof *k0) || memcmp(b2_u2(h), &nun2, sizeof nun2));
    const int ch2 = (chdirect() & 4) != 0;
    int ch2_run = 0;                               /* (CH2a: this record begins a run of the queued batch) */
    if (ch2 && chr_n > 1 && nkind == 4 && !nbv && bkey_ok) {   /* (runs: joins the last run only with its key and uniforms) */
        const ChRun *lr = &chr[chr_n - 1];
        go_on = !(nbi_char + (int)ni > 3 * BATCH_V || nccs + (int)h->pad[0] > CC_SUB ||
                  nccs_pal + (int)h->pad[1] > CC_SUB * BE_CHAR_PALAVG * 16 || memcmp(k, &lr->key, sizeof *k) ||
                  memcmp(k0, &bkr, sizeof *k0) || memcmp(b2_u2(h), &lr->u, sizeof lr->u));
    }
    if (ch2 && !go_on && chr_n >= 1 && chr_n < CHR_MAX && !nbv && bkey_ok && nkind == 4 && chr_ev == ff12_gs_ev &&
        nbi_char + (int)ni <= 3 * BATCH_V && nccs + (int)h->pad[0] <= CC_SUB &&
        nccs_pal + (int)h->pad[1] <= CC_SUB * BE_CHAR_PALAVG * 16 && ch2_joinable(k, &chr[chr_n - 1].key)) {
        ChRun *nr = &chr[chr_n++];
        nr->key = *k; nr->u = *b2_u2(h); nr->sub0 = nccs;
        go_on = 1; ch2_run = 1;
        cnt_chr[3]++;
    }
    if (__builtin_expect(ff12_chdbg & 2, 0) && !go_on && !nbv && bkey_ok && nkind == 4 && nbi_char + (int)ni <= 3 * BATCH_V &&
        nccs + (int)h->pad[0] <= CC_SUB && nccs_pal + (int)h->pad[1] <= CC_SUB * BE_CHAR_PALAVG * 16) {   /* (--chdbg 2) */
        Key a = *k, b = bkey;
        a.tex0 = b.tex0 = 0; a.clamp = b.clamp = 0; a.texa = b.texa = 0; a.ntex = b.ntex = 0; a.clut_ver = b.clut_ver = 0; a.kpad = b.kpad = 0;
        go_on = !memcmp(&a, &b, sizeof a);
        cnt_chdbg[go_on ? 0 : 1]++;
    }
    if (ff12_cbdiag < 0) { const char *e = getenv("FF12_CBDIAG"); ff12_cbdiag = e ? atoi(e) : 0; }
    if (ff12_cbdiag) cb_diag(h, sb, pal, k, go_on, nbi_char + (int)ni > 3 * BATCH_V || nccs + (int)h->pad[0] > CC_SUB ||
                                                       nccs_pal + (int)h->pad[1] > CC_SUB * BE_CHAR_PALAVG * 16);
    if (!go_on) {
        if ((nbv || nnv) && nkind == 4) tf_split_note(k);   /* (--texfilt's census) */
        if (nbv || nnv) {
            GZ_SCOPE(cb_fl); fr_cur = FR_B2; cnt_b2_pre++;
            if (ff12_bt > 0) { uint64_t t0 = ff12_bt_now(); ff12_gpu_flush(); ch0_t_fl += ff12_bt_now() - t0; ch0_n_fl++; }
            else ff12_gpu_flush();
        }
        fr_newkey();
        bkey = *k; bkr = *k0; bkr_gen = kc_gen;
        bkey_ok = 1;
        nun2 = *b2_u2(h);
        nkind = 4;
        if (ch2) {                                 /* (CH2a: the batch's first run) */
            chr_n = ch2_key_ok(k) ? 1 : 0;
            chr[0].key = *k; chr[0].u = nun2; chr[0].sub0 = 0;
            chr_ev = ff12_gs_ev;
        }
    }
    (void)ch2_run;
    kc_ctxt = -1;                                  /* the key cache: rebuilt (and compared with bkey) at the next draw */
#ifdef HLE_VITA
    extern int ff12_gspf;                          /* (--gspf 2: the palettes read ahead - the record is in the ring,
                                                      written by another core long before: memory reads) */
    if (ff12_gspf > 1) {
        const char *pp = (const char *)pal;
        uint32_t pb = 4u * (uint32_t)h->pad[1];
        for (uint32_t o = 0; o < pb && o < 1024u; o += 32) __builtin_prefetch(pp + o);
    }
#endif
    const float *lp_pal = NULL;                    /* (--b2pal: the last palette copied, its offset in the record) */
    uint32_t lp_off = 0, lp_nmat = 0;
    uint64_t st0 = __builtin_expect(ff12_bt > 0, 0) ? ff12_bt_now() : 0;   /* (CH0: the sub-draw loop) */
    if (st0 && ct_a) { uint64_t x = st0 - ct_a - (ch0_t_fl - ct_f0); ch0_ip[1] += x; ch0_isp[1] += x > 1000; }
    for (uint32_t j = 0; j < h->pad[0]; j++) {
#ifdef HLE_VITA
        if (ff12_gspf > 1 && j + 2 < h->pad[0]) {  /* (the palette two sub-draws on) */
            const char *pp = (const char *)(pal + sb[j + 2].pal);
            for (uint32_t o = 0; o < 64u * (sb[j + 2].nmat & 0xFF); o += 32) __builtin_prefetch(pp + o);
        }
#endif
        const CcMeshG *m = sb[j].id < CCHAR_MAX_ID ? &cc_mesh[sb[j].id] : NULL;
        uint32_t nmat = sb[j].nmat & 0xFF;
        if (!m || !m->idx || m->ni != sb[j].ni || nmat < 1 || nmat > BE_CHAR_MAXMAT) { cnt_cc_miss++; continue; }
        BeCharSub *c = &ccs[nccs++];
        c->ni = m->ni; c->nmat = (int)nmat; c->cull = (int)(sb[j].nmat >> 8) & 3;
        memcpy(c->skin, sb[j].skin, sizeof c->skin);
        memcpy(c->clip, sb[j].clip, sizeof c->clip);
        if (__builtin_expect(ff12_chdbg & 8, 0)) c->pal = pal + sb[j].pal;   /* (--chdbg 8, DEBUG bound: the record's own
                                                      palette, not copied - wrong if its ring bytes are reused first) */
        else if (ff12_b2pal > 0 && lp_pal && sb[j].pal == lp_off && nmat == lp_nmat) c->pal = lp_pal;   /* (--b2pal: the
                                                      palette the sub-draw before was given, the same floats) */
        else {
            memcpy(ccs_pal + nccs_pal, pal + sb[j].pal, 64u * nmat);
            c->pal = ccs_pal + nccs_pal;
            nccs_pal += 16 * (int)nmat;
            lp_pal = c->pal; lp_off = sb[j].pal; lp_nmat = nmat;
        }
        if (m->gi && ff12_charbatch > 0) { c->gi = m->gi; c->i0 = 0; }   /* (--charbatch: drawn from the character memory) */
        else {
            c->gi = NULL; c->i0 = (uint32_t)nni;
            memcpy(nib32 + nni, m->idx, (size_t)m->ni * 4);
            nni += (int)m->ni;
        }
        nbi_char += m->ni;
        cnt_cc_sub++;
    }
    uint64_t st1 = st0 ? ff12_bt_now() : 0;
    if (st0) { ch0_t_sub += st1 - st0; ch0_isp[2] += st1 - st0 > 1000; }
    nnv++;                                         /* (a native batch: nnv > 0; the vertices are the arena's) */
    if (h->prim_bits & 16) {
        if (h->ext[0] < ns0) ns0 = h->ext[0];
        if (h->ext[1] > ns1) ns1 = h->ext[1];
        if (h->ext[2] < nt0) nt0 = h->ext[2];
        if (h->ext[3] > nt1) nt1 = h->ext[3];
    }
    bkr = *kr;
    b2_q = 1;
    stat_draws += h->ntri;
    cnt_b2_rec++;
    cnt_b2_calls += h->ncalls;
    cnt_cc_rec++;
    if (st1) { uint64_t x = ff12_bt_now() - st1; ch0_ip[3] += x; ch0_isp[3] += x > 1000; }
}
void ff12_gpu_b2_native(const B2Hdr *h, const B2Soft *s, const void *vv, const uint16_t *idx)
{
    if (__builtin_expect(ff12_bt > 0, 0) && h->kind == 4) {   /* (CH0: the record path's time, its flush excluded) */
        uint64_t t0 = ff12_bt_now(), f0 = ch0_t_fl;
        ch0_ie = t0;
        if (ff12_gsp_skipped(h->prim_bits, h->tex0)) { ch0_n_skip++; return; }
        ch0_n_rec++; ch0_n_sub += h->pad[0];
        gpu_b2_native_(h, s, vv, idx);
        if (ff12_gsp_act) { if (ff12_gsp_cls) ff12_gsp_setcls(FXC_OTHER); ff12_gsp_nat(h->prim_bits | 3, h->ntri, h->frame, h->tex0, h->alpha, h->test); gsp_bnote(); }
        uint64_t x = ff12_bt_now() - t0 - (ch0_t_fl - f0);
        ch0_t_rec += x;
        if (x > ch0_imax) ch0_imax = x;
        ch0_ie = 0;
        return;
    }
    if (ff12_gsp_skipped(h->prim_bits, h->tex0)) return;   /* (--gspskip) */
    gpu_b2_native_(h, s, vv, idx);
    if (ff12_gsp_act) { if (ff12_gsp_cls) ff12_gsp_setcls(FXC_OTHER); ff12_gsp_nat(h->prim_bits | 3, h->ntri, h->frame, h->tex0, h->alpha, h->test); gsp_bnote(); }
}
/* --e4rec 3: E4's passes on the stencil (as 2), two kinds a back-end draw: two-sided stencil, the first kind's
   triangles turned to face the back-end's front, the second's its back (each kind's own test and write: mark := 1,
   unmark := 0, darken where 1); a mark / unmark triangle in a draw with darkens is drawn with alpha 0 (the darken's
   blend then leaves the colour as it is). The same pixels in the same order as one draw a pass: per object
   [mark unmark] [darken unmark] ... [darken] instead of mark, unmark, darken, unmark, ... e4_ts_probe finds once which
   winding the back-end's front faces have (an 8 x 8 target: a triangle that sets the stencil on its front only, then a
   quad drawn where it is 1); unusable: 2's draws */
static int e4_tsmap = -1;                          /* 1: a positive area in GS window coordinates (x right, y down) is
                                                      the back-end's front face; 0: its back; -2: two-sided unusable */
static uint64_t e4p_st[4];                         /* merged draws, passes in them, probes */
static int e4_ts_try(BeRt *t, BeZb *z, int positive)
{
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = t; d.zb = z; d.depth = DT_ALWAYS; d.zwrite = 0; d.sx = 0; d.sy = 0; d.sw = 8; d.sh = 8; d.afix = -1.0f;
    Vtx q[6];
    memset(q, 0, sizeof q);
    static const float xy[6][2] = {{0, 0}, {8, 0}, {0, 8}, {8, 0}, {8, 8}, {0, 8}};
    for (int k = 0; k < 6; k++) { q[k].x = xy[k][0]; q[k].y = xy[k][1]; q[k].q = 1.0f; q[k].w = 1.0f; q[k].z = 0.5f; q[k].c[3] = 128; }
    d.cmask = 15; d.sten = 2;                      /* black, stencil 0 */
    be_draw(&d, q, 6);
    Vtx tr[3];
    memcpy(tr, q, sizeof tr);
    tr[1].x = 16.0f; tr[1].y = 0.0f; tr[2].x = 0.0f; tr[2].y = 16.0f;   /* (0,0) (16,0) (0,16): a positive area */
    if (!positive) { Vtx x = tr[1]; tr[1] = tr[2]; tr[2] = x; }
    d.cmask = 0; d.sten = 1; d.sten2 = 2;          /* front := 1, back := 0 */
    be_draw(&d, tr, 3);
    for (int k = 0; k < 6; k++) q[k].c[0] = q[k].c[1] = q[k].c[2] = 255;
    d.cmask = 15; d.sten = 3; d.sten2 = 0;         /* white where 1 */
    be_draw(&d, q, 6);
    uint32_t px = 0;
    be_rt_read(t, 2, 2, 1, 1, &px);
    return (px & 0xFF) > 0x80;
}
static void e4_ts_probe(void)
{
    e4p_st[2]++;
    e4_tsmap = -2;
    BeRt *t = be_rt_new(8, 8);
    BeZb *z = t ? be_zb_new(8, 8) : NULL;
    if (!t || !z) { LOG("E4REC --e4rec 3: no probe target: one kind a draw\n"); if (t) be_rt_free(t); return; }
    int a = e4_ts_try(t, z, 1), b = e4_ts_try(t, z, 0);
    if (a != b) e4_tsmap = a;
    LOG("E4REC --e4rec 3: two-sided stencil probe: positive area %s, negative %s -> %s\n", a ? "front" : "back",
        b ? "front" : "back", e4_tsmap == 1 ? "positive = front" : e4_tsmap == 0 ? "negative = front" : "unusable (one kind a draw)");
    be_rt_free(t);                                 /* (the 8 x 8 depth buffer stays: there is no be_zb_free) */
}
static int e4_ts_ok(void)
{
    if (e4_tsmap == -1) { if (nbv || nnv) { fr_cur = FR_OTHER; ff12_gpu_flush(); } e4_ts_probe(); }
    return e4_tsmap >= 0;
}
static struct { int n, ncls, cls[2]; Rt *r; float box[4]; Key key; } e4p;
static Vtx e4p_v[3 * 4096];
static void e4p_draw(void)
{
    if (!e4p.n) return;
    int dk = e4p.cls[0] == 3 || (e4p.ncls > 1 && e4p.cls[1] == 3);
    BeDraw d = e4c[dk ? 3 : e4p.cls[0]].d;        /* (the darken's colour, blend, depth; else the mark / unmark's: none) */
    d.sten = e4p.cls[0]; d.sten2 = e4p.ncls > 1 ? e4p.cls[1] : 0;
    if (!d.sten2) d = e4c[e4p.cls[0]].d;
    Rt *r = e4p.r;
    PZ_SCOPE(gpu);
    lz_pre(&d);
    if (ff12_gsp_act || ff12_gpdbg) ff12_gsp_dtag = gsp_btag_now();
    be_draw(&d, e4p_v, e4p.n);
    ff12_gsp_dtag = 0xFFFFu;
    fr_draws++;
    if (ff12_gsp_on) gsp_flushed(FR_KEY, 1, (uint64_t)e4p.n);
    rt_serial++;
    cur_rt_for_pages = r;
    uint64_t sc = e4p.key.scissor;
    int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
    int mx0 = (int)ceilf(e4p.box[0] - 0.5f), my0 = (int)ceilf(e4p.box[1] - 0.5f);
    int mx1 = (int)ceilf(e4p.box[2] - 0.5f) - 1, my1 = (int)ceilf(e4p.box[3] - 0.5f) - 1;
    if (mx0 < sx0) mx0 = sx0;
    if (my0 < sy0) my0 = sy0;
    if (mx0 < 0) mx0 = 0;
    if (my0 < 0) my0 = 0;
    if (mx1 > sx1) mx1 = sx1;
    if (my1 > sy1) my1 = sy1;
    if (mx1 > r->w - 1) mx1 = r->w - 1;
    if (my1 > r->h - 1) my1 = r->h - 1;
    uint32_t fbp = (uint32_t)(e4p.key.frame & 511), fbw = (uint32_t)((e4p.key.frame >> 16) & 63);
    int fpsm = (int)((e4p.key.frame >> 24) & 63);
    if (mx1 >= mx0 && my1 >= my0) mark_gpu_rect(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1);
    stat_batches++;
    e4p_st[0]++;
    e4p.n = 0; e4p.ncls = 0;
}
static void e4p_draw_if(int cls)                   /* the pending draw first unless a pass of this kind could join it */
{
    if (e4p.n && !(cls && (e4p.cls[0] == cls || e4p.ncls < 2 || e4p.cls[1] == cls))) e4p_draw();
}
void ff12_gpu_e4_end(void) { e4p_draw(); }         /* (gs_e4_rec: the record's end) */
/* a fast pass's triangles into the pending draw (0: not taken - drawn alone) */
static int e4p_add(int cls, const Key *k, Vtx *tv, int n, float x0, float y0, float x1, float y1)
{
    const E4C *c = &e4c[cls];
    if (e4p.n) {
        int j = e4p.cls[0] == cls ? 0 : e4p.ncls > 1 && e4p.cls[1] == cls ? 1 : e4p.ncls < 2 ? 1 : -1;
        const E4C *o = &e4c[e4p.cls[0]];
        if (j < 0 || e4p.n + n > 3 * 4096 || c->r != e4p.r || c->d.zb != o->d.zb || c->d.rt != o->d.rt ||
            memcmp(k, &e4p.key, sizeof *k) && (k->frame != e4p.key.frame || k->zbuf != e4p.key.zbuf || k->scissor != e4p.key.scissor))
            e4p_draw();
    }
    if (!e4p.n) {
        e4p.ncls = 0; e4p.r = c->r; e4p.key = *k;
        e4p.box[0] = e4p.box[1] = 1e9f; e4p.box[2] = e4p.box[3] = -1e9f;
    }
    int j = e4p.ncls > 0 && e4p.cls[0] == cls ? 0 : e4p.ncls > 1 && e4p.cls[1] == cls ? 1 : e4p.ncls;
    if (j == e4p.ncls) e4p.cls[e4p.ncls++] = cls;
    int want_pos = (j == 0) == (e4_tsmap == 1);    /* (this kind's triangles: a positive area when it is the front's) */
    Vtx *o = &e4p_v[e4p.n];
    for (int t = 0; t < n; t += 3) {
        Vtx a = tv[t], b = tv[t + 1], cc = tv[t + 2];
        float ar = (b.x - a.x) * (cc.y - a.y) - (cc.x - a.x) * (b.y - a.y);
        if ((ar > 0.0f) != want_pos) { Vtx x = b; b = cc; cc = x; }
        if (cls != 3) { a.c[0] = a.c[1] = a.c[2] = a.c[3] = 0; memcpy(b.c, a.c, 4); memcpy(cc.c, a.c, 4); }
        o[t] = a; o[t + 1] = b; o[t + 2] = cc;
    }
    e4p.n += n;
    if (x0 < e4p.box[0]) e4p.box[0] = x0;
    if (y0 < e4p.box[1]) e4p.box[1] = y0;
    if (x1 > e4p.box[2]) e4p.box[2] = x1;
    if (y1 > e4p.box[3]) e4p.box[3] = y1;
    e4p_st[1]++;
    e4r_gst[0]++;
    e4r_gst[3] += (uint64_t)(n / 3);
    stat_draws += (uint64_t)(n / 3);
    stat_tris += (uint64_t)(n / 3);
    return 1;
}

/* --fxbox (batch 11 lane EB, ff12_e4rec.h): bit 1 (EB1) E4's fast passes leaner - the key build and compare skipped
   when the GS registers it reads are the ones the kept BeDraw's key was made from (E4Raw); the strips' vertices
   converted once each and drawn by index from the back-end's own memory (be_batch_mem / be_draw_batch: no staging
   triangle list, no copy), the kept BeDraw used in place. The same triangles in the same order with the same vertex
   values: exact. A flat (IIP 0) strip whose vertices' colours differ takes the triangle-list path as before.
   Bit 4 (with 1): the strips drawn as the triangle list the list path makes (written in place: no staging copy) instead
   of by index - the GPU gets the very same vertex stream as before.
   Bit 8 (with 1): that triangle list handed to be_draw (copied by the back-end, as the list path does: the same call).
   Bit 16 (EB0, census): counters (FXBOX line with the GPU stats) and --gsprof / --rtprof sub-zones of the fast pass
   (fx_key, fx_cvt, fx_mark) */
#define E4FX_V 4096
static uint64_t fxc[16];                           /* fast passes, raw-register key hits, indexed draws, flat strips with
                                                      several colours (list path), strips, vertices in, indices out,
                                                      calls, full, other state, room refused, records (gs side) ... */
static inline void e4_raw_of(E4Raw *w, uint32_t prim, int ctxt)
{
    w->frame = gs_regs.frame[ctxt]; w->zbuf = gs_regs.zbuf[ctxt]; w->test = gs_regs.test[ctxt];
    w->alpha = gs_regs.alpha[ctxt]; w->scissor = gs_regs.scissor[ctxt]; w->fba = gs_regs.fba[ctxt];
    w->pabe = gs_regs.pabe; w->colclamp = gs_regs.colclamp; w->fogcol = gs_regs.fogcol;
    w->pb = prim & (16 | 32 | 64 | 256); w->ctxt = ctxt;
}
static inline int e4_raw_eq(const E4Raw *w, uint32_t prim, int ctxt)
{
    return w->ctxt == ctxt && w->pb == (prim & (16 | 32 | 64 | 256)) && w->alpha == gs_regs.alpha[ctxt] &&
           w->test == gs_regs.test[ctxt] && w->frame == gs_regs.frame[ctxt] && w->zbuf == gs_regs.zbuf[ctxt] &&
           w->scissor == gs_regs.scissor[ctxt] && w->fba == gs_regs.fba[ctxt] && w->pabe == gs_regs.pabe &&
           w->colclamp == gs_regs.colclamp && w->fogcol == gs_regs.fogcol;
}
#define FXZ(name) static int fxz_##name = -1; int fxp_##name = fxcen && ff12_gz_on ? ff12_gz_enter(&fxz_##name, #name) : -1
#define FXZ_END(name) do { if (fxp_##name != -1) { ff12_gz_end(&fxp_##name); fxp_##name = -1; } } while (0)
/* --fxbox 1: the fast pass's triangles from the strips - each vertex converted once into cv (cached memory), indices
   for the triangles drawn (ADC's left out, at most 4096 triangles and strips of at most 1024 vertices, as the list
   path), their box; 0: a flat strip with several colours (the list path then) */
static Vtx fx_cv[E4FX_V];
static uint16_t fx_ix[3 * 4096];
/* a strip's triangles as indices (base + its vertex numbers; ADC's left out; at most 4096 triangles in all, as the list
   path) and the box of the vertices they use (b: x0 y0 x1 y1, widened): min / max over that set, as over the triangles'
   corners - when nothing is left out, the strip's first vertices themselves */
static uint8_t fx_ad[1024], fx_used[1024];
static inline void e4_fx_tris(const Vtx *cv, int m, int ntri, int type, const uint8_t *adc, int base, int *pn, float b[4])
{
    int n = *pn, lim = type == 3 ? 3 * ntri : m, full = n + 3 * ntri <= 3 * 4096;
    if (adc && full) for (int t = 0; t < ntri && full; t++) full = !adc[type == 3 ? 3 * t + 2 : t + 2];
    if (!full) memset(fx_used, 0, (size_t)lim);
    for (int t = 0; t < ntri && n + 3 <= 3 * 4096; t++) {
        int ia = type == 3 ? 3 * t : type == 5 ? 0 : t, ib = type == 3 ? 3 * t + 1 : t + 1, ic = ib + 1;
        if (adc && adc[ic]) continue;
        fx_ix[n] = (uint16_t)(base + ia); fx_ix[n + 1] = (uint16_t)(base + ib); fx_ix[n + 2] = (uint16_t)(base + ic);
        if (!full) fx_used[ia] = fx_used[ib] = fx_used[ic] = 1;
        n += 3;
    }
    for (int i = 0; i < lim; i++) {
        if (!full && !fx_used[i]) continue;
        const Vtx *o = &cv[i];
        if (o->x < b[0]) b[0] = o->x;
        if (o->x > b[2]) b[2] = o->x;
        if (o->y < b[1]) b[1] = o->y;
        if (o->y > b[3]) b[3] = o->y;
    }
    *pn = n;
}
static int e4_fx_build(uint32_t prim, int zpsm, int ns, const GsVertex *const *sv, const int *snv, const uint8_t *const *sadc,
                       int *pnv, int *pni, float bb[4])
{
    int iip = (prim & 8) != 0, type = (int)(prim & 7), nv = 0, n = 0;
    float bx[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    if (!iip)
        for (int s = 0; s < ns; s++) {
            const GsVertex *v = sv[s];
            uint32_t c0;
            memcpy(&c0, &v[0].r, 4);
            for (int i = 1; i < snv[s]; i++) { uint32_t c; memcpy(&c, &v[i].r, 4); if (c != c0) return 0; }
        }
    for (int s = 0; s < ns; s++) {
        const GsVertex *v = sv[s];
        const uint8_t *adc = sadc[s];
        int m = snv[s], ntri = type == 3 ? m / 3 : m - 2;
        if (ntri <= 0 || m > 1024) continue;
        if (nv + m > E4FX_V) return 0;
        Vtx *cv = &fx_cv[nv];
        for (int i = 0; i < m; i++) {
            const GsVertex *x = &v[i];
            Vtx *o = &cv[i];
            o->x = x->x / 16.0f + (0.5f - 1.0f / 64.0f);
            o->y = x->y / 16.0f + (0.5f - 1.0f / 64.0f);
            o->z = zf(x->z, zpsm);
            o->c[0] = x->r; o->c[1] = x->g; o->c[2] = x->b; o->c[3] = x->a;
            o->s = x->s; o->t = x->t; o->q = x->q;
            o->w = 1.0f;
        }
        e4_fx_tris(cv, m, ntri, type, adc, nv, &n, bx);
        nv += m;
    }
    *pnv = nv; *pni = n;
    bb[0] = bx[0]; bb[1] = bx[1]; bb[2] = bx[2]; bb[3] = bx[3];
    return 1;
}

/* --fxbox 2: e4_fx_build from the record's vertices (ff12_e4_rs) - the values gs_e4_rec's GsVertex conversion and the
   list path's Vtx conversion give, in one step */
static int e4_fx_build_raw(uint32_t prim, int zpsm, int ns, const E4RStrip *rs, const int *snv, int *pnv, int *pni, float bb[4])
{
    int iip = (prim & 8) != 0, type = (int)(prim & 7), nv = 0, n = 0;
    float bx[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    if (!iip)
        for (int s = 0; s < ns; s++) {
            const E4RVtx *v = (const E4RVtx *)rs[s].v;
            for (int i = 1; i < snv[s]; i++) if (v[i].rgba != v[0].rgba) return 0;
        }
    for (int s = 0; s < ns; s++) {
        const E4RStrip *r = &rs[s];
        const E4RVtx *v = (const E4RVtx *)r->v;
        int m = snv[s], ntri = type == 3 ? m / 3 : m - 2;
        if (ntri <= 0 || m > 1024) continue;
        if (nv + m > E4FX_V) return 0;
        Vtx *cv = &fx_cv[nv];
        float fs, ft, fq;
        memcpy(&fs, &r->s0, 4); memcpy(&ft, &r->t0, 4); memcpy(&fq, &r->qr, 4);
        for (int i = 0; i < m; i++) {
            const E4RVtx *w = &v[i];
            Vtx *o = &cv[i];
            int32_t gx = (int32_t)(w->xy & 0xFFFF) - r->ox, gy = (int32_t)(w->xy >> 16) - r->oy;
            o->x = gx / 16.0f + (0.5f - 1.0f / 64.0f);
            o->y = gy / 16.0f + (0.5f - 1.0f / 64.0f);
            o->z = zf(w->z, zpsm);
            memcpy(o->c, &w->rgba, 4);
            o->s = fs; o->t = ft; o->q = fq;
            o->w = 1.0f;
        }
        uint8_t *adc = NULL;
        if (r->adc) { adc = fx_ad; for (int i = 0; i < m; i++) fx_ad[i] = (uint8_t)(v[i].fl & 1); }
        e4_fx_tris(cv, m, ntri, type, adc, nv, &n, bx);
        nv += m;
    }
    *pnv = nv; *pni = n;
    bb[0] = bx[0]; bb[1] = bx[1]; bb[2] = bx[2]; bb[3] = bx[3];
    return 1;
}
static inline void e4_gv0(GsVertex *g, const E4RStrip *r)   /* (the colour e4_class reads, from strip r's first vertex) */
{
    uint32_t c = ((const E4RVtx *)r->v)[0].rgba;
    g->r = (uint8_t)c; g->g = (uint8_t)(c >> 8); g->b = (uint8_t)(c >> 16); g->a = (uint8_t)(c >> 24);
}

/* --e4rec (ff12_e4rec.h): strips of one PRIM and one state from an E4 record (gs_e4_rec). In one of E4's three states
   (e4_class) with a kept BeDraw for it (e4c: the same key, no GS-side work since, as B2's fast flush) the triangles are
   drawn here at once: the queued batch first (it is older), then one back-end draw of the strips' triangles with the
   kept BeDraw, the target's pages under them marked - what a full flush of the same batch does, without the GS model's
   intake, the key's lookups or the target / depth buffer / blend / test set-up. Otherwise (the first pass of a state
   after other GS work, another state) the strips go through ff12_gpu_tris as any GS-model run, and for an E4 state the
   batch is flushed at once with its BeDraw kept (e4_cap). */
static void e4_fx_after(Rt *r, const Key *kp, const float bb[4], int n, int fxcen);
void ff12_gpu_e4(uint32_t prim, int ctxt, int ns, const GsVertex *const *sv, const int *snv, const uint8_t *const *sadc)
{
    const E4RStrip *rs = ff12_e4_rs;               /* (--fxbox 2: GS vertices not made yet) */
    int lz = rs != NULL;
    ff12_e4_rs = NULL;
#define E4MAT() do { if (lz) { ff12_e4_mat(); lz = 0; } } while (0)
    if (lz && !(ff12_fxbox > 0 && (ff12_fxbox & 1) && ff12_e4rec != 3)) E4MAT();
    if (ns <= 0 || ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip) */
    if (ff12_e4rings < 0) { const char *e = getenv("FF12_E4RINGS"); ff12_e4rings = e ? atoi(e) : FF12_DEF_E4RINGS; }
    int cls = 0;
    if (ff12_e4rings == 0 && !(prim & 16)) {
        if (lz) {
            GsVertex g0;
            e4_gv0(&g0, &rs[0]);
            cls = e4_class(prim, ctxt, &g0, snv[0]);
            for (int s = 1; s < ns && cls; s++) { e4_gv0(&g0, &rs[s]); if (e4_class(prim, ctxt, &g0, snv[s]) != cls) cls = 0; }
        } else {
            cls = e4_class(prim, ctxt, sv[0], snv[0]);
            for (int s = 1; s < ns && cls; s++) if (e4_class(prim, ctxt, sv[s], snv[s]) != cls) cls = 0;
        }
    }
    e4p_draw_if(cls);                              /* (--e4rec 3: the pending draw first unless this joins it) */
    if (!cls) E4MAT();
    if (!cls) {                                    /* (another state: as any GS-model run) */
        e4r_gst[2]++;
        if (ff12_fxbox > 0 && (ff12_fxbox & 16)) fxc[9]++;
        for (int s = 0; s < ns; s++) ff12_gpu_tris(prim, ctxt, sv[s], snv[s], sadc[s]);
        return;
    }
    const int fx = ff12_fxbox > 0 && (ff12_fxbox & 1), fxcen = ff12_fxbox > 0 && (ff12_fxbox & 16);
    if (fxcen) { fxc[7]++; for (int s = 0; s < ns; s++) { fxc[4]++; fxc[5] += (uint64_t)snv[s]; } }
    Key k;
    const Key *kp = &k;                            /* (--fxbox 1: the kept key when the registers are its own) */
    E4C *c = &e4c[cls];
    int why;
    FXZ(fx_key);
    if (fx) {                                      /* (key_of / key_norm read registers only: after the c3 calls, as before) */
        if (c3_nseg && !c3_in) c3_before(gs_regs.frame[ctxt], 0);   /* (as key_cur) */
        if (ff12_c3 == 2) c3b_note(gs_regs.frame[ctxt]);
        int guard = (gcl_n && gcl_rt == c->r) || c3_nseg || (ncpy_live && !b2cpy_on()) || dof_valid ||
                    (gs_dofchk > 0 && gs_dofchk_live);
        if (c->ok && c->ev == ff12_gs_ev && !guard && e4_raw_eq(&c->raw, prim, ctxt)) { kp = &c->key; why = 0; fxc[1]++; }
        else {
            key_of(&k, prim, ctxt);
            if (keynorm_on()) key_norm(&k);
            why = !c->ok ? 8 : c->ev != ff12_gs_ev ? 8 : memcmp(&k, &c->key, sizeof k) ? 9 : guard ? 10 : 0;
        }
    } else {
    key_of(&k, prim, ctxt);
    if (keynorm_on()) key_norm(&k);
    if (c3_nseg && !c3_in) c3_before(gs_regs.frame[ctxt], 0);   /* (as key_cur) */
    if (ff12_c3 == 2) c3b_note(gs_regs.frame[ctxt]);
    why = !c->ok ? 8 : c->ev != ff12_gs_ev ? 8 : memcmp(&k, &c->key, sizeof k) ? 9 :
              (gcl_n && gcl_rt == c->r) || c3_nseg || (ncpy_live && !b2cpy_on()) || dof_valid ||
              (gs_dofchk > 0 && gs_dofchk_live) ? 10 : 0;
    }
    FXZ_END(fx_key);
    if (why) {
        E4MAT();
        if (fxcen) fxc[8]++;                                     /* the full path, its BeDraw kept */
        e4p_draw();
        e4r_gst[1]++;
        e4r_gst[why]++;
        uint32_t ev0 = ff12_gs_ev;
        for (int s = 0; s < ns; s++) ff12_gpu_tris(prim, ctxt, sv[s], snv[s], sadc[s]);
        if (nbv && !nnv && bkey_ok && !memcmp(&bkey, &k, sizeof k)) {
            e4_cap = cls; e4_capk = k; e4_raw_of(&e4_capraw, prim, ctxt);
            fr_cur = FR_KEY;
            ff12_gpu_flush();
            e4_cap = 0;
            /* (this run was E4's own draw, as a fast one would be: the other states' kept BeDraws stay valid) */
            for (int j = 1; j < 4; j++) if (j != cls && e4c[j].ev == ev0) e4c[j].ev = ff12_gs_ev;
        }
        return;
    }
    if (nbv || nnv) { fr_cur = FR_KEY; ff12_gpu_flush(); }   /* (the queued batch: before these) */
    if (fxcen) fxc[0]++;
    if (fx && !(ff12_e4rec == 3 && c->d.sten)) {   /* --fxbox 1: by index from the back-end's memory (not with --e4rec 3's
                                                      merged draws: they take the triangle list) */
        int fnv = 0, fni = 0;
        float bb[4];
        FXZ(fx_cvt);
        int zp = (int)((kp->zbuf >> 24) & 15) | 0x30;
        int ok = lz ? e4_fx_build_raw(prim, zp, ns, rs, snv, &fnv, &fni, bb) : e4_fx_build(prim, zp, ns, sv, snv, sadc, &fnv, &fni, bb);
        FXZ_END(fx_cvt);
        if (fxcen && lz) fxc[11]++;
        if (ok && !fni) return;                    /* (nothing drawn: nothing to do, as gpu_tris_) */
        if (ok) {
            e4p_draw();
            PZ_SCOPE(gpu);
            lz_pre(&c->d);
            if (ff12_gsp_act || ff12_gpdbg) ff12_gsp_dtag = gsp_btag_now();
            if (ff12_fxbox & 8) {                  /* (--fxbox 8: that triangle list through be_draw, as the list path) */
                static Vtx fx_tl8[3 * 4096];
                for (int i = 0; i < fni; i++) fx_tl8[i] = fx_cv[fx_ix[i]];
                be_draw(&c->d, fx_tl8, fni);
            } else if (ff12_fxbox & 4) {           /* (--fxbox 4: the triangle list the list path draws, written in place) */
                static Vtx fx_tl[3 * 4096];
                Vtx *room = be_batch_mem((size_t)fni * sizeof(Vtx));
                Vtx *o = room ? room : fx_tl;
                for (int i = 0; i < fni; i++) o[i] = fx_cv[fx_ix[i]];
                if (room) be_draw_batch(&c->d, room, fni, NULL, fni, NULL);
                else { be_draw(&c->d, fx_tl, fni); if (fxcen) fxc[10]++; }
            } else {
            Vtx *room = be_batch_mem((size_t)fnv * sizeof(Vtx));
            if (room) { memcpy(room, fx_cv, (size_t)fnv * sizeof(Vtx)); be_draw_batch(&c->d, room, fnv, fx_ix, fni, NULL); }
            else { be_draw_i(&c->d, fx_cv, fnv, fx_ix, fni); if (fxcen) fxc[10]++; }
            }
            ff12_gsp_dtag = 0xFFFFu;
            if (fxcen) { fxc[2]++; fxc[6] += (uint64_t)fni; }
            e4_fx_after(c->r, kp, bb, fni, fxcen);
            return;
        }
        if (fxcen) fxc[3]++;
    }
    E4MAT();
    /* the triangles as gpu_tris_ puts them into a batch: each vertex converted once, a flat triangle's colour its
       last vertex's, ADC's triangles left out; the box of the vertices drawn */
    static Vtx tv[3 * 4096];
    int zpsm = (int)((kp->zbuf >> 24) & 15) | 0x30, iip = (prim & 8) != 0, type = (int)(prim & 7), n = 0;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int s = 0; s < ns; s++) {
        const GsVertex *v = sv[s];
        const uint8_t *adc = sadc[s];
        int nv = snv[s], ntri = type == 3 ? nv / 3 : nv - 2;
        if (ntri <= 0 || nv > 1024) continue;
        static Vtx cv[1024];
        for (int i = 0; i < nv; i++) {
            const GsVertex *x = &v[i];
            Vtx *o = &cv[i];
            o->x = x->x / 16.0f + (0.5f - 1.0f / 64.0f);
            o->y = x->y / 16.0f + (0.5f - 1.0f / 64.0f);
            o->z = zf(x->z, zpsm);
            o->c[0] = x->r; o->c[1] = x->g; o->c[2] = x->b; o->c[3] = x->a;
            o->s = x->s; o->t = x->t; o->q = x->q;
            o->w = 1.0f;
        }
        for (int t = 0; t < ntri && n + 3 <= 3 * 4096; t++) {
            int ia = type == 3 ? 3 * t : type == 5 ? 0 : t, ib = type == 3 ? 3 * t + 1 : t + 1, ic = ib + 1;
            if (adc && adc[ic]) continue;
            Vtx *o = &tv[n];
            o[0] = cv[ia]; o[1] = cv[ib]; o[2] = cv[ic];
            if (!iip) { memcpy(o[0].c, cv[ic].c, 4); memcpy(o[1].c, cv[ic].c, 4); }
            for (int j = 0; j < 3; j++) {
                if (o[j].x < x0) x0 = o[j].x;
                if (o[j].x > x1) x1 = o[j].x;
                if (o[j].y < y0) y0 = o[j].y;
                if (o[j].y > y1) y1 = o[j].y;
            }
            n += 3;
        }
    }
    if (!n) return;                                /* (nothing drawn: nothing to do, as gpu_tris_) */
    if (ff12_e4rec == 3 && c->d.sten && e4_ts_ok() && e4p_add(cls, kp, tv, n, x0, y0, x1, y1)) return;   /* (--e4rec 3) */
    e4p_draw();
    PZ_SCOPE(gpu);
    BeDraw d = c->d;
    lz_pre(&d);
    if (ff12_gsp_act || ff12_gpdbg) ff12_gsp_dtag = gsp_btag_now();
    be_draw(&d, tv, n);
    ff12_gsp_dtag = 0xFFFFu;
    float bb[4] = {x0, y0, x1, y1};
    e4_fx_after(c->r, kp, bb, n, fxcen);
}
/* a fast pass drawn: its accounting and the target's pages under the triangles, inside the scissor (as the flush) */
static void e4_fx_after(Rt *r, const Key *kp, const float bb[4], int n, int fxcen)
{
    FXZ(fx_mark);
    float x0 = bb[0], y0 = bb[1], x1 = bb[2], y1 = bb[3];
    fr_draws++;
    if (ff12_gsp_on) gsp_flushed(FR_KEY, 1, (uint64_t)n);
    rt_serial++;
    cur_rt_for_pages = r;                          /* the pages under the triangles, inside the scissor (as the flush) */
    uint64_t sc = kp->scissor;
    int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
    int mx0 = (int)ceilf(x0 - 0.5f), my0 = (int)ceilf(y0 - 0.5f), mx1 = (int)ceilf(x1 - 0.5f) - 1, my1 = (int)ceilf(y1 - 0.5f) - 1;
    if (mx0 < sx0) mx0 = sx0;
    if (my0 < sy0) my0 = sy0;
    if (mx0 < 0) mx0 = 0;
    if (my0 < 0) my0 = 0;
    if (mx1 > sx1) mx1 = sx1;
    if (my1 > sy1) my1 = sy1;
    if (mx1 > r->w - 1) mx1 = r->w - 1;
    if (my1 > r->h - 1) my1 = r->h - 1;
    uint32_t fbp = (uint32_t)(kp->frame & 511), fbw = (uint32_t)((kp->frame >> 16) & 63);
    int fpsm = (int)((kp->frame >> 24) & 63);
    if (mx1 >= mx0 && my1 >= my0) mark_gpu_rect(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1);
    stat_batches++;
    stat_draws += (uint64_t)(n / 3);
    stat_tris += (uint64_t)(n / 3);
    e4r_gst[0]++;
    e4r_gst[3] += (uint64_t)(n / 3);
    FXZ_END(fx_mark);
}
void ff12_gpu_e4_report(void)
{
    if (!e4r_gst[0] && !e4r_gst[1] && !e4r_gst[2]) return;
    LOG("GPU --e4rec %d: passes drawn fast %llu (%llu triangles), by the full path %llu (GS work since %llu, key %llu, "
        "guard / c3 / copies %llu), in another state %llu; BeDraws kept %llu, refused %llu (key %llu); on the stencil %llu\n",
        ff12_e4rec, (unsigned long long)e4r_gst[0], (unsigned long long)e4r_gst[3], (unsigned long long)e4r_gst[1],
        (unsigned long long)e4r_gst[8], (unsigned long long)e4r_gst[9], (unsigned long long)e4r_gst[10],
        (unsigned long long)e4r_gst[2], (unsigned long long)e4r_gst[4], (unsigned long long)e4r_gst[5],
        (unsigned long long)e4r_gst[6], (unsigned long long)e4r_gst[7]);
    if (fxc[7])
        LOG("FXBOX (--fxbox %d): E4 calls %llu (fast %llu, full %llu, other state %llu), strips %llu, vertices %llu; fast: key "
            "by registers %llu, indexed %llu (%llu indices), flat strips with several colours %llu, no room %llu; gs side: "
            "records %llu, groups %llu, A+D items %llu (other registers %llu); from record vertices (2) %llu\n", ff12_fxbox, (unsigned long long)fxc[7],
            (unsigned long long)fxc[0], (unsigned long long)fxc[8], (unsigned long long)fxc[9], (unsigned long long)fxc[4],
            (unsigned long long)fxc[5], (unsigned long long)fxc[1], (unsigned long long)fxc[2], (unsigned long long)fxc[6],
            (unsigned long long)fxc[3], (unsigned long long)fxc[10], (unsigned long long)ff12_fxbox_gs[0],
            (unsigned long long)ff12_fxbox_gs[1], (unsigned long long)ff12_fxbox_gs[2], (unsigned long long)ff12_fxbox_gs[3],
            (unsigned long long)fxc[11]);
    if (e4p_st[2])
        LOG("GPU --e4rec 3: two-sided draws %llu (%llu passes in them); probe: %s\n", (unsigned long long)e4p_st[0],
            (unsigned long long)e4p_st[1], e4_tsmap == 1 ? "positive area = front" : e4_tsmap == 0 ? "negative area = front" : "unusable");
}

static uint64_t c3j[11];                          /* kind-3 joins: joined, after GS draws, no key, kind, room, key+uniforms, key, uniforms (m, cs/par, xf) */
/* --envgpu (ff12_cenv.h): a lit env record (kind 5) - its refs' triangles into nib32, its items as runs with their own
   uniforms and light (as --envsub's runs; the table full: the batch drawn, a new one), joined to a queued kind-5 batch
   with the same key. The vertex alpha range and box are not known (lit on the GPU): no --envate / --envsc proofs */
static void lit_run(const CenvRunL *r, const Key *k, const Key *k0)
{
    if (nni == sg_nbi) { sg_ue |= sg_n > 0; }      /* (an empty run: its uniforms replaced) */
    else if (sg_n < MAX_RUN - 1) { env_run_cut(); sg_ue = 1; }
    else {                                         /* (the run table full: the batch drawn, a new one with these) */
        FF12_PINK_BATCH();
        if (nbv || nnv) { fr_cur = FR_B2; cnt_b2_pre++; ff12_gpu_flush(); }
        fr_newkey();
        bkey = *k; bkr = *k0; bkr_gen = kc_gen;
        bkey_ok = 1;
        nkind = 5;
        sg_ue = 0;
        kc_ctxt = -1;
        cnt_esub_recfl++;
    }
    nun = r->u; nlit = r->l;
    sg_u[sg_n] = nun; sg_l[sg_n] = nlit;
}
static void gpu_b2_lit(const B2Hdr *h, const uint8_t *p, const Key *kp, const Key *krp, const Key *k0p)
{
    const Key k = *kp, kr = *krp, k0 = *k0p;
    const CenvRef *ref = (const CenvRef *)p;
    const CenvRunL *rr = (const CenvRunL *)(ref + h->pad[0]);
    const uint32_t nrr = h->pad[2];
    if (!nrr) return;
    int norm = keynorm_on();
    int tp = norm && two_pass_ord(&k);
    int go_on = !(nbv || !bkey_ok || nkind != 5 || nnv + (int)h->nv > BATCH_V || nni + (int)h->ni > 3 * BATCH_V ||
                  memcmp(&k, &bkey, sizeof k));
    if (go_on && nnv && norm && memcmp(&k0, &bkr, sizeof k0)) {   /* key_soft */
        bkr = k0;
        if (tp) { cnt_ksoft++; ff12_gpu_soft_boundary(); }
    }
    if (!go_on) {
        if ((nbv || nnv) && nkind == 5) tf_split_note(&k);
        if (nbv || nnv) { fr_cur = FR_B2; cnt_b2_pre++; ff12_gpu_flush(); }
        fr_newkey();
        bkey = k; bkr = k0; bkr_gen = kc_gen;
        bkey_ok = 1;
        nkind = 5;
        nun = rr[0].u; nlit = rr[0].l;
        sg_u[sg_n] = nun; sg_l[sg_n] = nlit; sg_ue = 0;
    }
    kc_ctxt = -1;
    uint32_t ri = 0;
    for (uint32_t j = 0; j < h->pad[0]; j++) {
        for (; ri < nrr && rr[ri].ref0 <= j; ri++) lit_run(&rr[ri], &k, &k0);
        const LmMesh *m = ref[j].id < CENV_LIT_IDS ? &lm_mesh[ref[j].id] : NULL;
        if (!m || !m->idx || (uint32_t)ref[j].b0 + ref[j].nb > m->nb) { cnt_lm_miss++; continue; }
        if (ff12_cutz & 256) for (uint32_t b = ref[j].b0; b < (uint32_t)ref[j].b0 + ref[j].nb; b++) {   /* (--cutz 256) */
            if (!m->la) { rla[0] = -32768; rla[1] = rla[2] = 32767; break; }
            if (m->la[b][0] < rla[0]) rla[0] = m->la[b][0];
            if (m->la[b][1] > rla[1]) rla[1] = m->la[b][1];
            if (m->la[b][2] > rla[2]) rla[2] = m->la[b][2];
        }
        uint32_t i0 = m->rng[ref[j].b0][0], i1 = m->rng[ref[j].b0 + ref[j].nb - 1][0] + m->rng[ref[j].b0 + ref[j].nb - 1][1];
        if (nni + (int)(i1 - i0) > 3 * BATCH_V) { cnt_lm_miss++; continue; }
        memcpy(nib32 + nni, m->idx + i0, (size_t)(i1 - i0) * 4);
        nni += (int)(i1 - i0);
    }
    na0 = 0; na1 = 255; nbox[0] = -INFINITY; nbox[4] = INFINITY;   /* (unknown: no proofs) */
    rna0 = 0; rna1 = 255; rnbox[0] = -INFINITY; rnbox[4] = INFINITY;
    nnv += (int)h->nv;
    if (h->prim_bits & 16) {
        if (h->ext[0] < ns0) ns0 = h->ext[0];
        if (h->ext[1] > ns1) ns1 = h->ext[1];
        if (h->ext[2] < nt0) nt0 = h->ext[2];
        if (h->ext[3] > nt1) nt1 = h->ext[3];
    }
    bkr = kr;
    b2_q = 1;
    stat_draws += h->ntri;
    cnt_b2_rec++;
    cnt_b2_calls += h->ncalls;
    cnt_lm_rec++;
}
/* --envgpu: a lit mesh defined (its vertices into the lit arena at voff, its triangles kept absolute) or every one
   dropped (the queued kind-5 batch drawn first; the arena's memory waited for) */
static void gpu_lit_rec(const CenvGsDef *g)
{
    if (g->kind == CR_LRESET) {
        if (nnv && nkind == 5) { fr_cur = FR_OTHER; ff12_gpu_flush(); }
        CH0_EV();
        if (lm_base) be_lit_reset();
        for (uint32_t k = 0; k < CENV_LIT_IDS; k++) { free(lm_mesh[k].idx); free(lm_mesh[k].rng); free(lm_mesh[k].la); memset(&lm_mesh[k], 0, sizeof lm_mesh[k]); }
        cnt_lm_reset++;
        return;
    }
    if (g->id >= CENV_LIT_IDS || !ff12_gpu_on) return;
    if (!lm_base && !lm_dead) {
        lm_bytes = (size_t)ff12_envgpu_mb << 20;
        lm_base = be_lit_mem(lm_bytes);
        LOG("GPU: --envgpu: the lit env arena %s (%zu MB)\n", lm_base ? "allocated" : "NOT allocated: lit env items go back to the CPU", lm_bytes >> 20);
        if (!lm_base) { lm_bytes = 0; lm_dead = 1; }
    }
    if (!lm_base || ((size_t)g->voff + g->nv) * sizeof(VtxL) > lm_bytes) { cnt_lm_full++; return; }
    const uint32_t *rg = (const uint32_t *)(g + 1);
    const VtxL *v = (const VtxL *)(rg + 2 * g->nb);
    const uint16_t *ix = (const uint16_t *)(v + g->nv);
    LmMesh *m = &lm_mesh[g->id];
    free(m->idx);
    free(m->rng);
    free(m->la); m->la = NULL;
    m->idx = malloc((size_t)g->ni * 4 + 4);
    m->rng = malloc((size_t)g->nb * 8 + 8);
    if (!m->idx || !m->rng) { free(m->idx); free(m->rng); memset(m, 0, sizeof *m); cnt_lm_full++; return; }
    memcpy(lm_base + (size_t)g->voff * sizeof(VtxL), v, (size_t)g->nv * sizeof(VtxL));
    for (uint32_t k = 0; k < g->ni; k++) m->idx[k] = g->voff + ix[k];
    memcpy(m->rng, rg, (size_t)g->nb * 8);
    m->nb = g->nb;
    if ((ff12_cutz & 256) && (m->la = malloc((size_t)g->nb * sizeof *m->la + 8)) != NULL)   /* (--cutz 256: per batch) */
        for (uint32_t b = 0; b < g->nb; b++) {
            int a0 = 32767, a1 = -32768, w1 = -32768;
            for (uint32_t k = rg[2 * b]; k < rg[2 * b] + rg[2 * b + 1] && k < g->ni; k++) {
                if (ix[k] >= g->nv) { a0 = -32768; a1 = w1 = 32767; break; }
                const VtxL *q = &v[ix[k]];
                if (q->c[3] < a0) a0 = q->c[3];
                if (q->c[3] > a1) a1 = q->c[3];
                if (q->n[3] > w1) w1 = q->n[3];
            }
            m->la[b][0] = (int16_t)a0; m->la[b][1] = (int16_t)a1; m->la[b][2] = (int16_t)w1;
        }
    cnt_lm_def++;
}
static void gpu_b2_native_(const B2Hdr *h, const B2Soft *s, const void *vv, const uint16_t *idx)
{
    B2G_CEN(13);
    if (h->kind == 4) B2G_CEN(14);
    static int evz_s1 = -1;
    int evz_p __attribute__((cleanup(ff12_gz_end))) = ff12_gz_enter(&evz_s1, "ev_rk");
    PK_SYNC();
    FX_SYNC();
    if (ff12_c3 == 2 && c3h_n > 1 && c3b_kind(h->frame) > 0) {   /* (--c3half: a kept mask's silhouettes) */
        c3b_note(h->frame);
        if (c3h_dropping(h->frame) && c3b_kind(h->frame) == c3b_s[c3b_cur].sz) { c3h_st[3]++; return; }
    }
    c3_other = 1;
    if (c3_nseg) {                                 /* (--c3: the waiting projections first if it draws on them) */
        int czp = b2gz_in(B2GZ_RKC3);
        uint64_t ct0 = __builtin_expect(ff12_bt > 0, 0) && h->kind == 4 ? ff12_bt_now() : 0;
        c3_before(h->frame, (h->prim_bits & 16) ? h->tex0 : 0);
        c3_before(h->r0[0], (h->prim_bits & 16) ? h->r0[8] : 0);
        if (ct0) { ch0_t_c3 += ff12_bt_now() - ct0; ch0_n_c3++; }   /* (CH0: the projections drawn first) */
        b2gz_out(czp);
    }
    Key kr, k0;                                    /* the last and the first call's raw keys */
    memset(&kr, 0, sizeof kr);
    kr.frame = h->frame; kr.zbuf = h->zbuf; kr.test = h->test; kr.alpha = h->alpha; kr.scissor = h->scissor;
    kr.fba = h->fba; kr.pabe = h->pabe; kr.colclamp = h->colclamp;
    kr.prim_bits = h->prim_bits;
    if (h->prim_bits & 16) { kr.tex0 = h->tex0; kr.clamp = h->clamp; kr.texa = h->texa; kr.clut_ver = gs_clut_ver; }
    if (h->prim_bits & 32) { kr.fogc = h->tpad[0]; kr.fogf = h->tpad[1]; }   /* (--fog) */
    k0 = kr;
    k0.frame = h->r0[0]; k0.zbuf = h->r0[1]; k0.test = h->r0[2]; k0.alpha = h->r0[3]; k0.scissor = h->r0[4];
    k0.fba = h->r0[5]; k0.pabe = h->r0[6]; k0.colclamp = h->r0[7];
    if (h->prim_bits & 16) { k0.tex0 = h->r0[8]; k0.clamp = h->r0[9]; k0.texa = h->r0[10]; }
    if (h->prim_bits & 16) { kr.kpad = h->tf; k0.kpad = h->tf0; }   /* (--texfilt: the VIF1 side's TEX1 classes) */
    if ((h->prim_bits & 16) && ff12_texfilt > 0) {   /* (census: the GS model's TEX1 now gives another class) */
        uint32_t g0 = ff12_tf_class(gs_regs.tex1[0]), g1 = ff12_tf_class(gs_regs.tex1[1]);
        if (h->tf != g0 && h->tf != g1) tf_b2diff++;
    }
    if ((h->kind == 3 || h->kind == 1 || h->kind == 5) && (h->prim_bits & 16)) kr.ntex = k0.ntex = h->pad[1];   /* (--cenvn; kinds 1 / 5: --nenv) */
    if ((h->kind == 2 || h->kind == 4) && (h->prim_bits & 16)) kr.ntex = k0.ntex = h->pad[2];   /* (--nchartex) */
    Key k = kr;
    int norm = keynorm_on();
    if (norm) key_norm(&k);
    if (h->kind == 4) { gpu_b2_char(h, (const uint8_t *)vv, &k, &kr, &k0); return; }   /* (--cchar) */
    if (h->kind == 5) { int lzp = b2gz_in(B2GZ_RKLIT); gpu_b2_lit(h, (const uint8_t *)vv, &k, &kr, &k0); b2gz_out(lzp); return; }   /* (--envgpu) */
    int k2 = h->kind == 2, kind = k2 ? 2 : h->kind == 3 ? 3 : 1;
    const void *u = k2 ? (const void *)b2_u2(h) : (const void *)&h->u;   /* (--b2hdr: u2 in u's place) */
    size_t usz = k2 ? sizeof h->u2 : sizeof h->u;
    /* as ff12_gpu_native_tris / native2_tris for its first call (the rest of the record joined it on the VIF1 side) */
    int go_on = !(nbv || !bkey_ok || nkind != kind || nnv + (int)h->nv > BATCH_V || nni + (int)h->ni > 3 * BATCH_V ||
                  memcmp(&k, &bkey, sizeof k) || memcmp(u, k2 ? (const void *)&nun2 : (const void *)&nun, usz));
    if (!go_on && kind == 3 && nkind == 3 && nnv && !nbv && bkey_ok && envsub_on() && nnv + (int)h->nv <= BATCH_V &&
        nni + (int)h->ni <= 3 * BATCH_V && !memcmp(&k, &bkey, sizeof k)) {   /* --envsub: the uniforms alone differ */
        if (nni == sg_nbi) { nun = h->u; sg_u[sg_n] = h->u; sg_ue |= sg_n > 0; go_on = 1; cnt_esub++; }   /* (empty run) */
        else if (sg_n < MAX_RUN - 1) { env_run_cut(); nun = h->u; sg_u[sg_n] = h->u; sg_ue = 1; go_on = 1; cnt_esub++; }
        else { cnt_esub_full++; FF12_PINK_BATCH(); }
    }
    int tp = norm && two_pass_ord(&k);
    if (kind == 3) {                               /* (census: why a kind-3 record does not join the queued batch) */
        int r = go_on ? 0 : nbv ? 1 : !bkey_ok ? 2 : nkind != kind ? 3 : (nnv + (int)h->nv > BATCH_V || nni + (int)h->ni > 3 * BATCH_V) ? 4
              : memcmp(&k, &bkey, sizeof k) ? (memcmp(u, &nun, usz) ? 5 : 6) : 7;
        c3j[r]++;
        if (r == 7) {                              /* uniforms alone: which part */
            if (memcmp(h->u.m, nun.m, sizeof nun.m)) c3j[8]++;
            if (memcmp(h->u.cs, nun.cs, sizeof nun.cs) || memcmp(h->u.par, nun.par, sizeof nun.par)) c3j[9]++;
            if (memcmp(h->u.xf, nun.xf, sizeof nun.xf)) c3j[10]++;
        }
    }
    if (go_on && nnv && norm && memcmp(&k0, &bkr, sizeof k0)) {   /* key_soft */
        bkr = k0;
        if (tp) { cnt_ksoft++; ff12_gpu_soft_boundary(); }
    }
    if (!go_on) {
        if ((nbv || nnv) && nkind == kind) tf_split_note(&k);   /* (--texfilt's census) */
        if (nbv || nnv) { int rzp = b2gz_in(B2GZ_RKFL); fr_cur = FR_B2; cnt_b2_pre++; ff12_gpu_flush(); b2gz_out(rzp); }
        fr_newkey();
        bkey = k; bkr = k0; bkr_gen = kc_gen;
        bkey_ok = 1;
        if (k2) nun2 = *b2_u2(h);
        else nun = h->u;
        nkind = kind;
        if (kind == 3) { sg_u[sg_n] = h->u; sg_ue = 0; }   /* (--envsub: the first run's uniforms) */
    }
    kc_ctxt = -1;                                  /* the key cache: rebuilt (and compared with bkey) at the next draw */
    ff12_gz_end(&evz_p); evz_p = -1;
    if (kind == 3) {                               /* --cenv: the named batches' indices (their vertices are the arena's) */
        GZ_SCOPE(ev_rl);
        const CenvRef *ref = (const CenvRef *)vv;
        const CenvRun *rr = (const CenvRun *)(ref + h->pad[0]);   /* (--envsub 2: the record's uniform runs) */
        uint32_t nrr = h->pad[2], ri = 0;
        for (uint32_t j = 0; j < h->pad[0]; j++) {
            for (; ri < nrr && rr[ri].ref0 <= j; ri++) {   /* a uniform run begins at this ref */
                if (envsub_on() && nni == sg_nbi) { nun = rr[ri].u; sg_u[sg_n] = rr[ri].u; sg_ue |= sg_n > 0; cnt_esub_rec++; }
                else if (envsub_on() && sg_n < MAX_RUN - 1) {
                    env_run_cut(); nun = rr[ri].u; sg_u[sg_n] = rr[ri].u; sg_ue = 1; cnt_esub_rec++;
                } else {                           /* (the run table full: the batch drawn, a new one with these) */
                    FF12_PINK_BATCH();             /* (--pinkfb) */
                    if (nbv || nnv) { fr_cur = FR_B2; cnt_b2_pre++; ff12_gpu_flush(); }
                    fr_newkey();
                    bkey = k; bkr = k0; bkr_gen = kc_gen;
                    bkey_ok = 1;
                    nun = rr[ri].u;
                    nkind = 3;
                    sg_u[sg_n] = rr[ri].u; sg_ue = 0;
                    kc_ctxt = -1;
                    cnt_esub_recfl++;
                }
            }
            const CsMesh *m = ref[j].id < CENV_MAX_ID ? &cs_mesh[ref[j].id] : NULL;
            if (!m || !m->idx || (uint32_t)ref[j].b0 + ref[j].nb > m->nb) { cnt_cs_miss++; continue; }
            uint32_t i0 = m->rng[ref[j].b0][0], i1 = m->rng[ref[j].b0 + ref[j].nb - 1][0] + m->rng[ref[j].b0 + ref[j].nb - 1][1];
            if (nni + (int)(i1 - i0) > 3 * BATCH_V) { cnt_cs_miss++; continue; }
            nqn1 |= m->qn1;                       /* (--ustq) */
            memcpy(nib32 + nni, m->idx + i0, (size_t)(i1 - i0) * 4);
            nni += (int)(i1 - i0);
            if (m->arng && m->box && ff12_envbatch > 0 && ref[j].b0 == 0 && ref[j].nb == m->nb && m->nb > 1) {   /* the whole mesh: its aggregate (the same minima and maxima) */
                CsMesh *wm = &cs_mesh[ref[j].id];
                if (!wm->wok) {
                    wm->wa[0] = 255; wm->wa[1] = 0;
                    for (int q = 0; q < 4; q++) { wm->wbox[q] = INFINITY; wm->wbox[4 + q] = -INFINITY; }
                    for (uint32_t b = 0; b < wm->nb; b++) {
                        if (wm->arng[b][0] < wm->wa[0]) wm->wa[0] = wm->arng[b][0];
                        if (wm->arng[b][1] > wm->wa[1]) wm->wa[1] = wm->arng[b][1];
                        for (int q = 0; q < 4; q++) {
                            if (wm->box[b][q] < wm->wbox[q]) wm->wbox[q] = wm->box[b][q];
                            if (wm->box[b][4 + q] > wm->wbox[4 + q]) wm->wbox[4 + q] = wm->box[b][4 + q];
                        }
                    }
                    wm->wok = 1;
                }
                if (wm->wa[0] < na0) na0 = wm->wa[0];
                if (wm->wa[1] > na1) na1 = wm->wa[1];
                if (wm->wa[0] < rna0) rna0 = wm->wa[0];
                if (wm->wa[1] > rna1) rna1 = wm->wa[1];
                for (int q = 0; q < 4; q++) {
                    if (wm->wbox[q] < nbox[q]) nbox[q] = wm->wbox[q];
                    if (wm->wbox[4 + q] > nbox[4 + q]) nbox[4 + q] = wm->wbox[4 + q];
                    if (wm->wbox[q] < rnbox[q]) rnbox[q] = wm->wbox[q];
                    if (wm->wbox[4 + q] > rnbox[4 + q]) rnbox[4 + q] = wm->wbox[4 + q];
                }
            } else if (m->arng && m->box && ff12_partbox > 0) {   /* --partbox (M7): the part's aggregate, memo per mesh (the
                                                      same minima and maxima: min / max taken in another order) */
                CsMesh *pm = &cs_mesh[ref[j].id];
                int ck_a[4] = {na0, na1, rna0, rna1};   /* (--partbox 2: the batches' fold as before, compared) */
                float ck_b[16];
                if (ff12_partbox >= 2) {
                    memcpy(ck_b, nbox, 32); memcpy(ck_b + 8, rnbox, 32);
                    for (uint32_t b = ref[j].b0; b < (uint32_t)ref[j].b0 + ref[j].nb; b++) {
                        if (m->arng[b][0] < ck_a[0]) ck_a[0] = m->arng[b][0];
                        if (m->arng[b][1] > ck_a[1]) ck_a[1] = m->arng[b][1];
                        if (m->arng[b][0] < ck_a[2]) ck_a[2] = m->arng[b][0];
                        if (m->arng[b][1] > ck_a[3]) ck_a[3] = m->arng[b][1];
                        for (int q = 0; q < 4; q++) {
                            if (m->box[b][q] < ck_b[q]) ck_b[q] = m->box[b][q];
                            if (m->box[b][4 + q] > ck_b[4 + q]) ck_b[4 + q] = m->box[b][4 + q];
                            if (m->box[b][q] < ck_b[8 + q]) ck_b[8 + q] = m->box[b][q];
                            if (m->box[b][4 + q] > ck_b[12 + q]) ck_b[12 + q] = m->box[b][4 + q];
                        }
                    }
                }
                if (!pm->pok || pm->pb0 != ref[j].b0 || pm->pnb != ref[j].nb) {
                    pm->pa[0] = 255; pm->pa[1] = 0;
                    for (int q = 0; q < 4; q++) { pm->pbox[q] = INFINITY; pm->pbox[4 + q] = -INFINITY; }
                    for (uint32_t b = ref[j].b0; b < (uint32_t)ref[j].b0 + ref[j].nb; b++) {
                        if (pm->arng[b][0] < pm->pa[0]) pm->pa[0] = pm->arng[b][0];
                        if (pm->arng[b][1] > pm->pa[1]) pm->pa[1] = pm->arng[b][1];
                        for (int q = 0; q < 4; q++) {
                            if (pm->box[b][q] < pm->pbox[q]) pm->pbox[q] = pm->box[b][q];
                            if (pm->box[b][4 + q] > pm->pbox[4 + q]) pm->pbox[4 + q] = pm->box[b][4 + q];
                        }
                    }
                    pm->pb0 = ref[j].b0; pm->pnb = ref[j].nb; pm->pok = 1;
                    cnt_pbox[1]++;
                } else cnt_pbox[0]++;
                if (pm->pa[0] < na0) na0 = pm->pa[0];
                if (pm->pa[1] > na1) na1 = pm->pa[1];
                if (pm->pa[0] < rna0) rna0 = pm->pa[0];
                if (pm->pa[1] > rna1) rna1 = pm->pa[1];
                for (int q = 0; q < 4; q++) {
                    if (pm->pbox[q] < nbox[q]) nbox[q] = pm->pbox[q];
                    if (pm->pbox[4 + q] > nbox[4 + q]) nbox[4 + q] = pm->pbox[4 + q];
                    if (pm->pbox[q] < rnbox[q]) rnbox[q] = pm->pbox[q];
                    if (pm->pbox[4 + q] > rnbox[4 + q]) rnbox[4 + q] = pm->pbox[4 + q];
                }
                if (ff12_partbox >= 2 && (ck_a[0] != na0 || ck_a[1] != na1 || ck_a[2] != rna0 || ck_a[3] != rna1 ||
                                          memcmp(ck_b, nbox, 32) || memcmp(ck_b + 8, rnbox, 32)))
                    if (cnt_pbox[2]++ < 10) LOG("PARTBOX MISMATCH f%llu: mesh %u batches %u+%u\n", (unsigned long long)hle_frame,
                                                (unsigned)ref[j].id, (unsigned)ref[j].b0, (unsigned)ref[j].nb);
            } else if (m->arng && m->box)          /* (--envate / --envsc: the batch's ranges) */
                for (uint32_t b = ref[j].b0; b < (uint32_t)ref[j].b0 + ref[j].nb; b++) {
                    if (m->arng[b][0] < na0) na0 = m->arng[b][0];
                    if (m->arng[b][1] > na1) na1 = m->arng[b][1];
                    if (m->arng[b][0] < rna0) rna0 = m->arng[b][0];
                    if (m->arng[b][1] > rna1) rna1 = m->arng[b][1];
                    for (int q = 0; q < 4; q++) {
                        if (m->box[b][q] < nbox[q]) nbox[q] = m->box[b][q];
                        if (m->box[b][4 + q] > nbox[4 + q]) nbox[4 + q] = m->box[b][4 + q];
                        if (m->box[b][q] < rnbox[q]) rnbox[q] = m->box[b][q];
                        if (m->box[b][4 + q] > rnbox[4 + q]) rnbox[4 + q] = m->box[b][4 + q];
                    }
                }
            else { na0 = 0; na1 = 255; nbox[0] = -INFINITY; nbox[4] = INFINITY; rna0 = 0; rna1 = 255; rnbox[0] = -INFINITY; rnbox[4] = INFINITY; }
        }
        nnv += (int)h->nv;
        if (h->prim_bits & 16) {
            if (h->ext[0] < ns0) ns0 = h->ext[0];
            if (h->ext[1] > ns1) ns1 = h->ext[1];
            if (h->ext[2] < nt0) nt0 = h->ext[2];
            if (h->ext[3] > nt1) nt1 = h->ext[3];
        }
        bkr = kr;
        b2_q = 1;
        stat_draws += h->ntri;
        cnt_b2_rec++;
        cnt_b2_calls += h->ncalls;
        cnt_cs_rec++;
        return;
    }
    const VtxN *v = (const VtxN *)vv;
    const VtxN2 *v2 = (const VtxN2 *)vv;
    uint32_t v0 = 0, i0 = 0;
    for (uint32_t j = 0; j <= h->nsoft; j++) {
        uint32_t v1 = j < h->nsoft ? s[j].v : h->nv, i1 = j < h->nsoft ? s[j].i : h->ni;
        const float *e = j < h->nsoft ? s[j].ext : h->ext;
        if (j > 0 && tp && nnv) { cnt_ksoft++; ff12_gpu_soft_boundary(); }   /* the record's own soft boundaries */
        int base = nnv - (int)v0;
        if (k2) memcpy(nvb2 + nnv, v2 + v0, (size_t)(v1 - v0) * sizeof *v2);
        else memcpy(nvb + nnv, v + v0, (size_t)(v1 - v0) * sizeof *v);
        for (uint32_t i = i0; i < i1; i++) nib[nni++] = (uint16_t)(idx[i] + base);
        nnv += (int)(v1 - v0);
        if (h->prim_bits & 16) {
            if (e[0] < ns0) ns0 = e[0];
            if (e[1] > ns1) ns1 = e[1];
            if (e[2] < nt0) nt0 = e[2];
            if (e[3] > nt1) nt1 = e[3];
        }
        v0 = v1; i0 = i1;
    }
    bkr = kr;
    b2_q = 1;
    stat_draws += h->ntri;
    cnt_b2_rec++;
    cnt_b2_calls += h->ncalls;
}

/* --cenv: a cached mesh defined (its vertices into the arena at voff, its indices kept absolute) or every one dropped
   (the queued kind-3 batch drawn first; the arena's memory waited for) */
static volatile int cc_dead;                       /* the arena could not be made: the VIF1 side stops naming chunks */
int ff12_gpu_char_ok(void) { return ff12_gpu_on && be_char_ok() && !cc_dead; }
/* --cchar: a chunk defined (its vertices into the character arena at voff, its triangles kept absolute) or every one
   dropped (the queued kind-4 batch drawn first; the arena's memory waited for) */
void ff12_gpu_cchar_rec(const void *rec)
{
    const CcGsDef *g = (const CcGsDef *)rec;
    if (g->kind == CR_CRESET) {
        if (nnv && nkind == 4) { fr_cur = FR_OTHER; ff12_gpu_flush(); }
        CH0_EV();
        if (cc_base) be_char_reset();
        for (uint32_t k = 0; k < CCHAR_MAX_ID; k++) { free(cc_mesh[k].idx); cc_mesh[k].idx = NULL; cc_mesh[k].gi = NULL; cc_mesh[k].ni = 0; }
        cc_itop = 0;                               /* (--charbatch: the index part emptied with the vertices) */
        cnt_cc_reset++;
        return;
    }
    if (g->kind != CR_CDEF || g->id >= CCHAR_MAX_ID || !ff12_gpu_on) return;
    if (!cc_base) {
        cc_bytes = (size_t)ff12_cchar_mb << 20;
        cc_ibytes = ff12_charbatch > 0 ? cc_bytes / 2 : 0;   /* (--charbatch: the chunks' indices after the vertices) */
        cc_base = be_char_mem(cc_bytes + cc_ibytes);
        if (!cc_base && cc_ibytes) { cc_ibytes = 0; cc_base = be_char_mem(cc_bytes); }
        LOG("GPU: --cchar: the character arena %s (%zu MB, indices %zu KB)\n", cc_base ? "allocated" : "NOT allocated",
            cc_bytes >> 20, cc_ibytes >> 10);
        if (!cc_base) { cc_bytes = 0; cc_dead = 1; }
    }
    if (!cc_base || ((size_t)g->voff + g->nv) * sizeof(VtxC) > cc_bytes) { cnt_cc_full++; return; }
    const VtxC *v = (const VtxC *)(g + 1);
    const uint16_t *ix = (const uint16_t *)(v + g->nv);
    CcMeshG *m = &cc_mesh[g->id];
    free(m->idx);
    m->idx = malloc((size_t)g->ni * 4 + 4);
    m->ni = m->idx ? g->ni : 0;
    if (!m->idx) { cnt_cc_full++; return; }
    memcpy(cc_base + (size_t)g->voff * sizeof(VtxC), v, (size_t)g->nv * sizeof(VtxC));
    for (uint32_t k = 0; k < g->ni; k++) m->idx[k] = g->voff + ix[k];
    m->gi = NULL;
    if (cc_ibytes && g->ni) {                      /* --charbatch: a copy in the character memory, drawn from there */
        size_t nb = ((size_t)g->ni * 4 + 15) & ~(size_t)15;
        if (cc_itop + nb <= cc_ibytes) {
            m->gi = (uint32_t *)(cc_base + cc_bytes + cc_itop);
            memcpy(m->gi, m->idx, (size_t)g->ni * 4);
            cc_itop += nb;
            cnt_cc_gi++;
        } else cnt_cc_noroom++;
    }
    cnt_cc_def++;
}

void ff12_gpu_cenv_rec(const void *rec)
{
    GS_UI_SETTLE();                                /* (--uinative) */
    const CenvGsDef *g = (const CenvGsDef *)rec;
    if (g->kind == CR_LDEF || g->kind == CR_LRESET) { gpu_lit_rec(g); return; }   /* (--envgpu's) */
    if (g->kind >= CR_CDEF) { ff12_gpu_cchar_rec(rec); return; }   /* (--cchar's records, by the same road) */
    c3_before_all();                               /* (--c3) */
    if (g->kind == CR_TEXDEF) {                    /* --cenvn: a texture (or its CLUT) defined */
        if (nnv && (nkind == 3 || nkind == 5) && bkey.ntex == ((const CenvTexDef *)rec)->id + 1) { fr_cur = FR_OTHER; ff12_gpu_flush(); }
        CH0_EV();                              /* (B2's fast flush: its BeDraw may name the old one) */
        if (ff12_gpu_on) ct_def((const CenvTexDef *)rec);
        return;
    }
    if (g->kind == CR_RESET) {
        if (nnv && (nkind == 3 || nkind == 5)) { fr_cur = FR_OTHER; ff12_gpu_flush(); }
        CH0_EV();
        ct_free_all();
        if (cs_base) be_static_reset();
        for (uint32_t k = 0; k < CENV_MAX_ID; k++) {
            free(cs_mesh[k].idx);
            free(cs_mesh[k].rng);
            free(cs_mesh[k].arng);
            free(cs_mesh[k].box);
            memset(&cs_mesh[k], 0, sizeof cs_mesh[k]);
        }
        cnt_cs_reset++;
        return;
    }
    if (g->kind != CR_DEFINE || g->id >= CENV_MAX_ID || !ff12_gpu_on) return;
    if (!cs_base) {
        cs_bytes = (size_t)ff12_cenv_mb << 20;
        cs_base = be_static_mem(cs_bytes);
        LOG("GPU: --cenv: the static geometry arena %s (%zu MB)\n", cs_base ? "allocated" : "NOT allocated", cs_bytes >> 20);
        if (!cs_base) cs_bytes = 0;
    }
    if (!cs_base || ((size_t)g->voff + g->nv) * sizeof(VtxN) > cs_bytes) { cnt_cs_full++; return; }
    const uint32_t *rg = (const uint32_t *)(g + 1);
    const VtxN *v = (const VtxN *)(rg + 2 * g->nb);
    const uint16_t *ix = (const uint16_t *)(v + g->nv);
    CsMesh *m = &cs_mesh[g->id];
    free(m->idx);
    free(m->rng);
    free(m->arng);
    free(m->box);
    m->arng = NULL; m->box = NULL; m->wok = 0; m->pok = 0;
    m->idx = malloc((size_t)g->ni * 4 + 4);
    m->rng = malloc((size_t)g->nb * 8 + 8);
    if (!m->idx || !m->rng) { free(m->idx); free(m->rng); memset(m, 0, sizeof *m); cnt_cs_full++; return; }
    memcpy(cs_base + (size_t)g->voff * sizeof(VtxN), v, (size_t)g->nv * sizeof(VtxN));
    for (uint32_t k = 0; k < g->ni; k++) m->idx[k] = g->voff + ix[k];
    m->qn1 = 0;
    for (uint32_t k = 0; k < g->nv; k++) if (v[k].q != 1.0f) { m->qn1 = 1; break; }   /* (--ustq: once per mesh) */
    memcpy(m->rng, rg, (size_t)g->nb * 8);
    m->nb = g->nb;
    if (ff12_envate > 0 || ff12_envsc > 0) {      /* per mesh batch: its vertices' alpha range and position box */
        m->arng = malloc((size_t)g->nb * 2 + 2);
        m->box = malloc((size_t)g->nb * 32 + 32);
        if (m->arng && m->box)
            for (uint32_t b = 0; b < g->nb; b++) {
                int a0 = 255, a1 = 0;
                float bx[8] = {INFINITY, INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
                for (uint32_t q = rg[2 * b]; q < rg[2 * b] + rg[2 * b + 1] && q < g->ni; q++) {
                    if (ix[q] >= g->nv) { a0 = 0; a1 = 255; bx[0] = -INFINITY; bx[4] = INFINITY; break; }
                    const VtxN *p = &v[ix[q]];
                    if (p->c[3] < a0) a0 = p->c[3];
                    if (p->c[3] > a1) a1 = p->c[3];
                    const float c4[4] = {p->x, p->y, p->z, p->w};
                    for (int e = 0; e < 4; e++) {
                        if (c4[e] < bx[e]) bx[e] = c4[e];
                        if (c4[e] > bx[4 + e]) bx[4 + e] = c4[e];
                    }
                }
                if (a0 > a1) { a0 = 0; a1 = 255; }
                m->arng[b][0] = (uint8_t)a0; m->arng[b][1] = (uint8_t)a1;
                memcpy(m->box[b], bx, sizeof bx);
            }
        else { free(m->arng); free(m->box); m->arng = NULL; m->box = NULL; }
    }
    cnt_cs_def++;
}

/* render mode 2's triangles (ni indices into its nv vertices) for its vertex shader: batched with the neighbours of
   the same GS state and uniforms */
int ff12_gpu_native2_ok(void) { return be_native2_ok(); }
static void gpu_native2_tris_(uint32_t prim, int ctxt, const BeNative2 *u0, const VtxN2 *v, int nv, const uint16_t *idx, int ni);
void ff12_gpu_native2_tris(uint32_t prim, int ctxt, const BeNative2 *u0, const VtxN2 *v, int nv, const uint16_t *idx, int ni)
{
    if (ff12_gsp_skipped(prim, gs_regs.tex0[ctxt])) return;   /* (--gspskip) */
    gpu_native2_tris_(prim, ctxt, u0, v, nv, idx, ni);
    if (ff12_gsp_act) gsp_nat(prim, ctxt, (uint64_t)(ni / 3));
    else if (ff12_gpdbg) gsp_bnote();             /* (--gpdbg) */
}
static void gpu_native2_tris_(uint32_t prim, int ctxt, const BeNative2 *u0, const VtxN2 *v, int nv, const uint16_t *idx, int ni)
{
    PK_SYNC();
    FX_SYNC();
    CH0_EV();                                  /* (B2: GS-side work) */
    if (nv <= 0 || ni < 3 || nv > BATCH_V || ni > 3 * BATCH_V) return;
    Key k;
    key_cur(&k, prim, ctxt);
    BeNative2 u = *u0;
    int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(gs_regs.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;                 /* as put() */
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    int go_on = !(nbv || !bkey_ok || nkind != 2 || nnv + nv > BATCH_V || nni + ni > 3 * BATCH_V || !kc_eq ||
                  memcmp(&u, &nun2, sizeof u) != 0);
    if (go_on && nnv && keynorm_on()) key_soft();
    if (!go_on) {
        fr_nat(&k, 2, nnv + nv > BATCH_V || nni + ni > 3 * BATCH_V,
               memcmp(u.m, nun2.m, sizeof u.m) ? 0 : memcmp(u.l, nun2.l, sizeof u.l) ? 1 : memcmp(u.k, nun2.k, sizeof u.k) ? 2
               : memcmp(u.par, nun2.par, sizeof u.par) ? 3 : 4);
        ff12_gpu_flush();
        fr_newkey();
        bkey = k; bk_raw();
        kc_eq = 1;
        bkey_ok = 1;
        nun2 = u;
        nkind = 2;
    }
    uint16_t base = (uint16_t)nnv;
    memcpy(nvb2 + nnv, v, (size_t)nv * sizeof *v);
    nnv += nv;
    for (int i = 0; i < ni; i++) nib[nni + i] = (uint16_t)(base + idx[i]);
    nni += ni;
    for (int i = 0; i < nv; i++) {                 /* the texels sampled (Q = 1) */
        if (v[i].s < ns0) ns0 = v[i].s;
        if (v[i].s > ns1) ns1 = v[i].s;
        if (v[i].t < nt0) nt0 = v[i].t;
        if (v[i].t > nt1) nt1 = v[i].t;
    }
    stat_draws += (uint64_t)(ni / 3);
}

/* ------------------------------------------------------------------ display */
static Rt *display_rt(uint64_t dispfb, int y1)   /* y1: the rows shown, from the top of the target */
{
    /* the render target of that base and width, brought up to date with what memory has newer; none: memory has
       the picture (the caller decodes GS memory, after ff12_gpu_mem_read) */
    uint32_t fbp = (uint32_t)(dispfb & 511), fbw = (uint32_t)((dispfb >> 9) & 63);
    Rt *r = rt_find(fbp, fbw, 0, 0);
    if (!r) return NULL;
    cpy_need_rt(r);
    rtup_by = 6; rt_cover(r, y1); rtup_by = 5;    /* (--rtcover) */
    lz_flush(r->be);
    max_ver_acc = 0;
    rt_b2t(r), rt_pages(r, acc_max_ver);
    if (max_ver_acc > r->synced) { rtup_by = 6; rt_upload(r, 0); }
    lz_flush(r->be);
    return r;
}

/* --credit (ff12_credit.c): the credit line over the shown picture during the opening movie. The picture's displayed
   rectangle is copied into a target of our own and the credit drawn there as one sprite (our texture, composed once
   from the game's font in guest RAM), and that copy is shown instead: the game's targets and GS memory are never
   drawn into, so nothing of the guest or the GS model changes, and showing a picture twice cannot draw it twice.
   Two copies alternate (the GPU may still show the last); everything is freed once the window is over. */
int ff12_credit_alpha(uint64_t f);
int ff12_credit_image(uint32_t **px, int *w, int *h);
int ff12_credit_top(void);
extern int ff12_credit, ff12_credit_f1;
#ifdef HLE_VITA
extern uint64_t ff12_present_frame;
#define CR_FRAME (ff12_present_frame ? ff12_present_frame : hle_frame)
#else
#define CR_FRAME hle_frame
#endif
static BeRt *cr_rt[2];
static BeTex *cr_tex;
static int cr_k, cr_rw, cr_rh, cr_tw, cr_th, cr_state;   /* cr_state: 0 not made yet, 1 made, -1 off for good */
static uint64_t cnt_cr_shown;
static void cr_free(void)
{
    for (int k = 0; k < 2; k++) if (cr_rt[k]) { be_rt_free(cr_rt[k]); cr_rt[k] = NULL; }
    if (cr_tex) { be_tex_free(cr_tex); cr_tex = NULL; }
}
static BeRt *credit_over(Rt *r, int dbx, int dby, int w, int h)
{
    if (__builtin_expect(ff12_credit <= 0 || cr_state < 0, 1)) return NULL;
    uint64_t f = CR_FRAME;
    int a = ff12_credit_alpha(f);
    if (a <= 0) {
        if (cr_state == 1 && (int64_t)f >= ff12_credit_f1) {   /* (the window is over: shown once a boot) */
            cr_free();
            cr_state = -1;
            LOG("credit: done at f%llu (%llu pictures with it)\n", (unsigned long long)f, (unsigned long long)cnt_cr_shown);
        }
        return NULL;
    }
    if (!cr_state) {
        uint32_t *px;
        cr_state = -1;
        if (!ff12_credit_image(&px, &cr_tw, &cr_th)) return NULL;
        cr_tex = be_tex_new(cr_tw, cr_th, BE_RGBA8, px);
        free(px);
        if (!cr_tex || !be_tex_ok(cr_tex)) { LOG("credit: no texture memory: no credit\n"); cr_free(); return NULL; }
        cr_state = 1;
    }
    if (w <= 0 || h <= 0 || dbx + w > r->w || dby + h > r->h) return NULL;
    if (cr_rw != w || cr_rh != h) {
        for (int k = 0; k < 2; k++) if (cr_rt[k]) { be_rt_free(cr_rt[k]); cr_rt[k] = NULL; }
        cr_rw = w; cr_rh = h;
    }
    cr_k ^= 1;
    if (!cr_rt[cr_k] && !(cr_rt[cr_k] = be_rt_new(w, h))) return NULL;
    BeRt *o = cr_rt[cr_k];
    quad_copy(o, w, h, 0, 0, r->be, r->w, r->h, dbx, dby, w, h, 15, -0.5f);
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = o; d.cmask = 15; d.sx = 0; d.sy = 0; d.sw = w; d.sh = h; d.tex = cr_tex;
    d.tsize[0] = d.tsize[2] = (float)cr_tw; d.tsize[1] = d.tsize[3] = (float)cr_th;
    d.toff[2] = 255.0f; d.toff[3] = 1.0f;          /* (the texture's alpha is already in the GS domain) */
    d.mode[0] = 0.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;   /* MODULATE, TCC, texel coords, clamp */
    d.afix = -1.0f;
    d.blend = 1; d.beq = BE_ADD; d.bsrc = BF_SRC_ALPHA; d.bdst = BF_INV_SRC_ALPHA;   /* ALPHA 0x44, as the title labels */
    float X0 = (float)((w - cr_tw) / 2), Y0 = (float)(ff12_credit_top() + (h - 448) / 2);   /* (centred; its top row) */
    float X1 = X0 + (float)cr_tw, Y1 = Y0 + (float)cr_th, S1 = (float)cr_tw, T1 = (float)cr_th;
    uint8_t ca = (uint8_t)a;
    Vtx q[6] = {{X0, Y0, 0, {128, 128, 128, ca}, 0, 0, 1, 1.0f}, {X1, Y0, 0, {128, 128, 128, ca}, S1, 0, 1, 1.0f},
                {X0, Y1, 0, {128, 128, 128, ca}, 0, T1, 1, 1.0f}, {X1, Y0, 0, {128, 128, 128, ca}, S1, 0, 1, 1.0f},
                {X1, Y1, 0, {128, 128, 128, ca}, S1, T1, 1, 1.0f}, {X0, Y1, 0, {128, 128, 128, ca}, 0, T1, 1, 1.0f}};
#ifndef HLE_VITA
    sct_kind = "credit";
#endif
    lz_pre(&d);
    be_draw(&d, q, 6);
    cnt_cr_shown++;
    return o;
}

void ff12_gpu_why(const char *w) { rb_why = w; }
void ff12_gpu_why_key(uint64_t k) { rb_key = k; }

void ff12_gpu_stats(void)
{
    sct_frame();
    static uint64_t last;
    if (hle_frame - last < b1a_iv(300)) return;
    last = hle_frame;
    if (ff12_pinkfb)
        LOG("GPU --pinkfb %d: batches marked: by FF12_PINK_BATCH %llu, by the record's mark %llu\n", ff12_pinkfb,
            (unsigned long long)pk_cnt[0], (unsigned long long)pk_cnt[1]);
    b2t_stats();
    if (cnt_fog[0] || cnt_fog[1] || cnt_fog[2] || cnt_fog[3] || cnt_fog_h)
        LOG("GPU --fog %d: FGE batches fogged per vertex %llu (GS vertices %llu), with the FOG register %llu, left without %llu (clip-space strips %llu)\n",
            ff12_fog, (unsigned long long)cnt_fog[0], (unsigned long long)cnt_fog[3], (unsigned long long)cnt_fog[1],
            (unsigned long long)cnt_fog[2], (unsigned long long)cnt_fog_h);
    if (ff12_e3skip > 0) LOG("GPU --e3skip: post copies not drawn %llu\n", (unsigned long long)cnt_e3skip);
    if (ff12_e4rings > 0)
        LOG("GPU --e4rings %d: shadowed objects %llu, ring pairs drawn %llu, dropped %llu, darkens compensated %llu (rings an "
            "object: %d)\n", ff12_e4rings, (unsigned long long)e4_st[0], (unsigned long long)e4_st[1],
            (unsigned long long)e4_st[2], (unsigned long long)e4_st[3], e4_lastk);
    if (ff12_keyver > 1)
        LOG("GPU --keyver %d: key cache hits checked %llu, MISMATCHES %llu\n", ff12_keyver, (unsigned long long)kv_chk[0],
            (unsigned long long)kv_chk[1]);
    if (b3g_cidmemo > 0)
        LOG("GPU --cidmemo %d: names redone in part %llu, pages named %llu, blocks named %llu\n", b3g_cidmemo, (unsigned long long)cnt_cid_inc,
            (unsigned long long)cnt_cid_pgs, (unsigned long long)cnt_cid_blks);
    if (b3g_uskqm > 0 || b3g_memrdpg > 0 || b3g_usmark > 0 || b3g_cidmemo > 0 || b3g_triskey > 0)
        LOG("GPU batch3-G: --uskqm %d (hits %llu, MISMATCHES %llu) --memrdpg %d (early exits %llu, MISMATCHES %llu) --usmark %d (list used %llu, "
            "MISMATCHES %llu) --cidmemo %d (hits %llu, misses %llu, MISMATCHES %llu) --triskey %d (one compare after steps %llu, MISMATCHES %llu)\n",
            b3g_uskqm, (unsigned long long)cnt_b3g[0], (unsigned long long)cnt_b3g[1], b3g_memrdpg, (unsigned long long)cnt_b3g[4],
            (unsigned long long)cnt_b3g[5], b3g_usmark, (unsigned long long)cnt_b3g[2], (unsigned long long)cnt_b3g[3], b3g_cidmemo,
            (unsigned long long)cnt_b3g[8], (unsigned long long)cnt_b3g[9], (unsigned long long)cnt_b3g[10], b3g_triskey,
            (unsigned long long)cnt_b3g[6], (unsigned long long)cnt_b3g[7]);
    if (b2g_km > 0)
        LOG("GPU --kickmemo %d: draws by the memo %llu, memos made %llu; check: %llu compared, %llu MISMATCHES\n", b2g_km,
            (unsigned long long)km_cnt[0], (unsigned long long)km_cnt[1], (unsigned long long)km_cnt[2], (unsigned long long)km_cnt[3]);
#ifndef HLE_VITA
    if (b2g_cen_on > 0)
        LOG("B2GCEN f%llu: gpu_draw_ %llu: kc hit %llu (same prim %llu), plain-fast %llu, ca %llu (hit no-flush %llu), rv %llu (hit no-flush %llu), "
            "flush %llu, sprite %llu, clamp-test %llu | tris_key %llu pk_run %llu | b2 recs %llu (kind4 %llu)\n",
            (unsigned long long)hle_frame, (unsigned long long)b2g_cen[0], (unsigned long long)b2g_cen[1], (unsigned long long)b2g_cen[2],
            (unsigned long long)b2g_cen[3], (unsigned long long)b2g_cen[4], (unsigned long long)b2g_cen[9], (unsigned long long)b2g_cen[5],
            (unsigned long long)b2g_cen[10], (unsigned long long)b2g_cen[6], (unsigned long long)b2g_cen[7], (unsigned long long)b2g_cen[8],
            (unsigned long long)b2g_cen[11], (unsigned long long)b2g_cen[12], (unsigned long long)b2g_cen[13], (unsigned long long)b2g_cen[14]);
#endif
    if (cnt_b2_rec)
        LOG("GPU B2: %llu records (%llu native calls) taken, %llu of them after drawing the queued batch; %llu batches "
            "drawn with the last B2 batch's state (fast flush; %llu of them --b2swap's, another named texture)\n",
            (unsigned long long)cnt_b2_rec, (unsigned long long)cnt_b2_calls, (unsigned long long)cnt_b2_pre,
            (unsigned long long)cnt_b2_fast, (unsigned long long)cnt_b2_swap);
    if (b1a_tgmemo > 0)
        LOG("GPU --tgmemo %d: lookups %llu, memo hits %llu, entries made %llu, dropped by a page %llu, check mismatches %llu; "
            "not quiet %llu, key found but tix_set since %llu / entry changed %llu / a copy pending %llu, entries replaced %llu\n",
            b1a_tgmemo, (unsigned long long)cnt_tgm[0], (unsigned long long)cnt_tgm[1], (unsigned long long)cnt_tgm[2],
            (unsigned long long)cnt_tgm[3], (unsigned long long)cnt_tgm[4], (unsigned long long)cnt_tgm[5],
            (unsigned long long)cnt_tgm[6], (unsigned long long)cnt_tgm[7], (unsigned long long)cnt_tgm[9], (unsigned long long)cnt_tgm[8]);
    if (b1a_tgmemo > 0 && b7_tgver > 0)
        LOG("GPU --tgver %d: hits on written pages %llu, missed: a target's page %llu, stamp below the pages' versions %llu; entries taken again %llu\n",
            b7_tgver, (unsigned long long)cnt_tgm[10], (unsigned long long)cnt_tgm[11], (unsigned long long)cnt_tgm[12],
            (unsigned long long)cnt_tgm[13]);
    if (b1a_tgmemo > 0 && b7_tgver >= 2) LOG("GPU --tgver %d: still its candidate after a tix_set %llu; (3) missed: a candidate before it good %llu\n",
                                             b7_tgver, (unsigned long long)cnt_tgm[14], (unsigned long long)cnt_tgm[15]);
    if (b6f_tfcen > 0) {
        const uint64_t *c = cnt_tfc;
        LOG("TFCEN f%llu: textured flushes %llu: env texture %llu, movie %llu; tex_from_rt: not CT32/24 aligned %llu, no target %llu, refused %llu, "
            "first page's target %llu, found by scan %llu, found + upload %llu | tex_get %llu: memo hit %llu, hit %llu, hit-pages %llu, ctag %llu, "
            "pool %llu, lazyrd %llu, pages %llu, pages-part %llu, whole %llu, other %llu; --b2tex %llu; memo entries refused (target page) %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[2], (unsigned long long)c[3],
            (unsigned long long)c[4], (unsigned long long)c[5], (unsigned long long)c[6], (unsigned long long)c[7], (unsigned long long)c[8],
            (unsigned long long)c[21], (unsigned long long)c[9], (unsigned long long)c[10], (unsigned long long)c[11], (unsigned long long)c[12],
            (unsigned long long)c[13], (unsigned long long)c[14], (unsigned long long)c[15], (unsigned long long)c[16], (unsigned long long)c[17],
            (unsigned long long)c[18], (unsigned long long)c[19], (unsigned long long)c[20]);
    }
    if (b1a_tgmemo > 0) {                          /* P3: by format class, then reason */
        static const char *const cn[4] = { "CT32", "T8", "T4", "other" };
        for (int c = 0; c < 4; c++) {
            uint64_t t = 0;
            for (int i = 0; i < 6; i++) t += cnt_tgr[c][i];
            if (t) LOG("GPU --tgmemo by class %s: lookups %llu: hit %llu, not quiet %llu, no entry %llu, copy pending %llu, tix_set since %llu, "
                       "entry changed %llu | full lookups with no entry made %llu, entries made %llu\n", cn[c], (unsigned long long)t,
                       (unsigned long long)cnt_tgr[c][0], (unsigned long long)cnt_tgr[c][1], (unsigned long long)cnt_tgr[c][2],
                       (unsigned long long)cnt_tgr[c][3], (unsigned long long)cnt_tgr[c][4], (unsigned long long)cnt_tgr[c][5],
                       (unsigned long long)cnt_tgr[c][6], (unsigned long long)cnt_tgr[c][7]);
        }
    }
    if (b1a_mkgs > 1) {
        char b[900]; int o = 0;
        for (int i = 0; i < 48 && mkw[i].who; i++) o += snprintf(b + o, sizeof b - (size_t)o, " %s %llu;", mkw[i].who, (unsigned long long)mkw[i].n);
        LOG("GPU --mkgs 2: pending marks applied by:%s\n", b);
    }
    if (b1a_mkgs > 0)
        LOG("GPU --mkgs: GS-model flush page marks deferred %llu, joined to the pending ones %llu (applied, with --mkdefer's: %llu); "
            "same box as the flush before %llu\n", (unsigned long long)cnt_mkg[0], (unsigned long long)cnt_mkg[1],
            (unsigned long long)cnt_mkd[2], (unsigned long long)cnt_mkg[2]);
    if (ff12_mkdefer > 0)
        LOG("GPU --mkdefer: fast-flush page marks deferred %llu, joined to the pending ones %llu, applied %llu\n",
            (unsigned long long)cnt_mkd[0], (unsigned long long)cnt_mkd[1], (unsigned long long)cnt_mkd[2]);
    if (ff12_charrec > 0)
        LOG("GPU --charrec %d: kind-4 batches drawn with a kept state %llu (sampling a target %llu), no kept state %llu, "
            "kept states dropped %llu times; checked %llu, differing %llu (texel range only %llu)\n", ff12_charrec, (unsigned long long)cnt_k4c[0],
            (unsigned long long)cnt_k4c[1], (unsigned long long)cnt_k4c[2], (unsigned long long)cnt_k4c[3],
            (unsigned long long)cnt_k4c[4], (unsigned long long)cnt_k4c[5], (unsigned long long)cnt_k4c[6]);
    if (ff12_chdirect & 4)
        LOG("GPU --chdirect CH2a: records begun as runs %llu; batches drawn as runs %llu, runs after the first %llu (refused %llu)\n",
            (unsigned long long)cnt_chr[3], (unsigned long long)cnt_chr[0], (unsigned long long)cnt_chr[1], (unsigned long long)cnt_chr[2]);
    if (ff12_chdirect & 8)
        LOG("GPU --chdirect CH2d: char full flushes marked as B2's fast flush marks %llu\n", (unsigned long long)cnt_ch2[0]);
    if (ff12_chdbg & 2)
        LOG("GPU --chdbg %d: records joined across texture / uniforms %llu, refused %llu\n", ff12_chdbg,
            (unsigned long long)cnt_chdbg[0], (unsigned long long)cnt_chdbg[1]);
    if (ff12_chdirect > 0)
        LOG("GPU --chdirect %d: kind-4 states by key: hits %llu, no entry %llu; refused: state %llu, target %llu, depth %llu, "
            "texture %llu; kept %llu (refused %llu, replaced %llu); into --charrec's %llu\n", ff12_chdirect, (unsigned long long)cnt_ch[0],
            (unsigned long long)cnt_ch[1], (unsigned long long)cnt_ch[2], (unsigned long long)cnt_ch[3],
            (unsigned long long)cnt_ch[4], (unsigned long long)cnt_ch[5], (unsigned long long)cnt_ch[6],
            (unsigned long long)cnt_ch[7], (unsigned long long)cnt_ch[8], (unsigned long long)cnt_ch[9]);
    if (cnt_cc_def || cnt_cc_rec)
        LOG("GPU --cchar: chunks defined %llu, resets %llu, kind-4 records %llu, sub-draws %llu (missing %llu), batches drawn "
            "%llu, arena full %llu\n", (unsigned long long)cnt_cc_def, (unsigned long long)cnt_cc_reset,
            (unsigned long long)cnt_cc_rec, (unsigned long long)cnt_cc_sub, (unsigned long long)cnt_cc_miss,
            (unsigned long long)cnt_cc_flush, (unsigned long long)cnt_cc_full);
    if (cnt_cc_gi || cnt_cc_noroom)
        LOG("GPU --charbatch %d: chunks with their indices in the character memory %llu, no room there %llu (%zu of %zu KB used)\n",
            ff12_charbatch, (unsigned long long)cnt_cc_gi, (unsigned long long)cnt_cc_noroom, cc_itop >> 10, cc_ibytes >> 10);
    if (cnt_cs_def || cnt_cs_rec)
        LOG("GPU --cenv: meshes defined %llu, resets %llu, kind-3 records %llu, refs missing %llu, arena full %llu\n",
            (unsigned long long)cnt_cs_def, (unsigned long long)cnt_cs_reset, (unsigned long long)cnt_cs_rec,
            (unsigned long long)cnt_cs_miss, (unsigned long long)cnt_cs_full);
    if (cnt_ustq[0] || cnt_ustq[1])
        LOG("GPU --ustq %d: env batches with every Q 1.0 (no per-pixel S / Q) %llu, with another Q %llu\n", ff12_ustq,
            (unsigned long long)cnt_ustq[0], (unsigned long long)cnt_ustq[1]);
    if (cnt_pbox[0] || cnt_pbox[1])
        LOG("GPU --partbox %d: part-mesh refs from the memo %llu, aggregates made %llu; check (2) MISMATCHES %llu\n", ff12_partbox,
            (unsigned long long)cnt_pbox[0], (unsigned long long)cnt_pbox[1], (unsigned long long)cnt_pbox[2]);
    if (cnt_cs_rec)
        LOG("GPU --envsub %d: env records joined as runs %llu, run table full %llu; records' own runs taken %llu, drawn apart %llu; proofs lost to a join: alpha test %llu, scissor %llu\n",
            ff12_envsub, (unsigned long long)cnt_esub, (unsigned long long)cnt_esub_full, (unsigned long long)cnt_esub_rec,
            (unsigned long long)cnt_esub_recfl, (unsigned long long)cnt_esub_ate, (unsigned long long)cnt_esub_sc);
    if (cnt_cs_rec)
        LOG("GPU --cenv joins: joined %llu; ended after GS draws %llu, no key %llu, kind %llu, room %llu, key and uniforms %llu, key %llu, uniforms only %llu (matrix %llu, colour %llu, xyoffset %llu)\n",
            (unsigned long long)c3j[0], (unsigned long long)c3j[1], (unsigned long long)c3j[2], (unsigned long long)c3j[3],
            (unsigned long long)c3j[4], (unsigned long long)c3j[5], (unsigned long long)c3j[6], (unsigned long long)c3j[7],
            (unsigned long long)c3j[8], (unsigned long long)c3j[9], (unsigned long long)c3j[10]);
    if (ff12_envate > 0 || ff12_envsc > 0)
        LOG("GPU --envate %d: env alpha tests left out %llu, kept %llu; --envsc %d: env batches inside the scissor %llu, "
            "not proven %llu; --hrep %d; --cutz census: never passing batches %llu, runs %llu of %llu; lit (256): batches %llu, runs never %llu of %llu\n", ff12_envate, (unsigned long long)cnt_eate_free, (unsigned long long)cnt_eate_kept,
            ff12_envsc, (unsigned long long)cnt_esc_in, (unsigned long long)cnt_esc_out, ff12_hrep, (unsigned long long)cnt_nev[0],
            (unsigned long long)cnt_nev[1], (unsigned long long)cnt_nev[2], (unsigned long long)cnt_lnev[0], (unsigned long long)cnt_lnev[1],
            (unsigned long long)cnt_lnev[2]);
    if (ff12_gpu_clutnat > 0)
        LOG("GPU --clutnat %d: native env batches kept over CLUT loads %llu (\"samples its target\" by key_norm's TBP 0), "
            "over CLUT changes %llu (two-pass: a soft boundary %llu)\n", ff12_gpu_clutnat, (unsigned long long)cnt_cn_ovl,
            (unsigned long long)cnt_cn_chg, (unsigned long long)cnt_cn_soft);
    if (cnt_ct_def || cnt_ct_chk)
        LOG("GPU --cenvn: textures defined %llu, CLUTs again %llu, batches drawn with one %llu, missing %llu; check: "
            "compared %llu, differ %llu (texels %llu, palette %llu, PSM / size %llu)\n", (unsigned long long)cnt_ct_def,
            (unsigned long long)cnt_ct_clut, (unsigned long long)cnt_ct_draw, (unsigned long long)cnt_ct_miss,
            (unsigned long long)cnt_ct_chk, (unsigned long long)cnt_ct_chk_bad, (unsigned long long)cnt_ct_chk_texels,
            (unsigned long long)cnt_ct_chk_pal, (unsigned long long)cnt_ct_chk_psm);
    if (nrbh) {                                   /* FF12_RBHIST: the largest, then cleared */
        for (int i = 0; i < nrbh; i++)
            for (int j = i + 1; j < nrbh; j++)
                if (rbh[j].n > rbh[i].n) { __typeof__(rbh[0]) t = rbh[i]; rbh[i] = rbh[j]; rbh[j] = t; }
        for (int i = 0; i < nrbh && i < 16; i++)
            LOG("RBHIST f%llu: %s key %011llx RT page %03x: %u pages\n", (unsigned long long)hle_frame, rbh[i].why,
                (unsigned long long)rbh[i].key, rbh[i].fbp, rbh[i].n);
        nrbh = 0;
    }
    {
        extern uint64_t gs_need_bytes[10];
        LOG("GPU swizzled KB: texture %llu, RT sync %llu, CLUT %llu, copy %llu, display %llu, small upload %llu, queue full %llu, "
            "write-through %llu, other %llu; as they came %llu\n", (unsigned long long)(gs_need_bytes[1] >> 10),
            (unsigned long long)(gs_need_bytes[2] >> 10), (unsigned long long)(gs_need_bytes[3] >> 10),
            (unsigned long long)(gs_need_bytes[4] >> 10), (unsigned long long)(gs_need_bytes[5] >> 10),
            (unsigned long long)(gs_need_bytes[6] >> 10), (unsigned long long)(gs_need_bytes[7] >> 10),
            (unsigned long long)(gs_need_bytes[8] >> 10), (unsigned long long)(gs_need_bytes[0] >> 10),
            (unsigned long long)(gs_need_bytes[9] >> 10));
        /* readers of GS memory (gs_mem_need): calls / with pending transfers on their pages / KB of their rectangles */
        extern uint64_t gs_rq_calls[10], gs_rq_hit[10], gs_rq_bytes[10], gs_plin[4], gs_gsmem_stats[8];
        static const char *const rqn[9] = { "other", "texture", "RT sync", "CLUT", "copy", "display", "small upload",
                                            "queue full", "write-through" };
        char rl[640];
        int o = snprintf(rl, sizeof rl, "GS readers (calls/pending/KB):");
        for (int i = 0; i < 9 && o < (int)sizeof rl - 64; i++)
            if (gs_rq_calls[i])
                o += snprintf(rl + o, sizeof rl - o, " %s %llu/%llu/%llu,", rqn[i], (unsigned long long)gs_rq_calls[i],
                              (unsigned long long)gs_rq_hit[i], (unsigned long long)(gs_rq_bytes[i] >> 10));
        LOG("%s from pending data %llu (%llu KB), refused %llu\n", rl, (unsigned long long)gs_plin[0],
            (unsigned long long)(gs_plin[1] >> 10), (unsigned long long)gs_plin[2]);
        LOG("GSMEM: blocks swizzled for readers %llu, transfers whole %llu / in part %llu; writes at once: blocks whole %llu, "
            "in part with pending data %llu, without a table %llu; races %llu, incomplete %llu\n",
            (unsigned long long)gs_gsmem_stats[0], (unsigned long long)gs_gsmem_stats[1], (unsigned long long)gs_gsmem_stats[2],
            (unsigned long long)gs_gsmem_stats[3], (unsigned long long)gs_gsmem_stats[4], (unsigned long long)gs_gsmem_stats[7],
            (unsigned long long)gs_gsmem_stats[5], (unsigned long long)gs_gsmem_stats[6]);
        extern uint64_t gs_pend_scan[6];
        LOG("GS pending scans: %llu flushes over %llu transfers, %llu adds over %llu; peak %llu transfers, %llu KB\n",
            (unsigned long long)gs_pend_scan[1], (unsigned long long)gs_pend_scan[0], (unsigned long long)gs_pend_scan[3],
            (unsigned long long)gs_pend_scan[2], (unsigned long long)gs_pend_scan[4], (unsigned long long)(gs_pend_scan[5] >> 10));
    }
    ff12_intake_stats();                           /* --intake: the producer's counters */
    if (b4m_histoff > 0 || b4m_palcache > 0 || b4m_t4pal16 > 0 || b4m_k4slot > 0 || b4m_unxlazy > 0 || b4m_tfcensus == 0 || b4q_k2place > 0)
        LOG("GPU batch4-MQ: --histoff %d --palcache %d --t4pal16 %d --k4slot %d --unxlazy %d --tfcensus %d --k2place %d: palcache hits %llu "
            "converted %llu unnamed/refused %llu mismatches %llu; charrec hits %llu\n", b4m_histoff, b4m_palcache, b4m_t4pal16, b4m_k4slot,
            b4m_unxlazy, b4m_tfcensus, b4q_k2place, (unsigned long long)cnt_pc[0], (unsigned long long)cnt_pc[1],
            (unsigned long long)cnt_pc[2], (unsigned long long)cnt_pc[3], (unsigned long long)cnt_k4c[0]);
    LOG("GPU lazy uploads: %llu kept as they came, %llu swizzled later, %llu replaced before use; swizzled for: texture %llu, "
        "RT sync %llu, CLUT %llu, copy %llu, display %llu, small upload %llu, queue full %llu, write-through %llu, other %llu\n",
        (unsigned long long)gs_lazy_stats[0], (unsigned long long)gs_lazy_stats[1], (unsigned long long)gs_lazy_stats[2],
        (unsigned long long)gs_need_by[1], (unsigned long long)gs_need_by[2], (unsigned long long)gs_need_by[3],
        (unsigned long long)gs_need_by[4], (unsigned long long)gs_need_by[5], (unsigned long long)gs_need_by[6],
        (unsigned long long)gs_need_by[7], (unsigned long long)gs_need_by[8], (unsigned long long)gs_need_by[0]);
    if (getenv("FF12_GPU_HIST")) {
        for (int pass = 0; pass < 2; pass++) {
            Hist *h = pass ? hup : hdec;
            for (int r = 0; r < 8; r++) {
                int best = -1;
                for (int k = 0; k < 64; k++) if (h[k].n && (best < 0 || h[k].px > h[best].px)) best = k;
                if (best < 0) break;
                uint64_t key = h[best].key;
                if (pass == 0)
                    LOG("  decoded %10llu px in %6llu: tbp %04llx tbw %llu psm %llu %dx%d%s\n", (unsigned long long)h[best].px,
                        (unsigned long long)h[best].n, (unsigned long long)(key & 0x3FFF), (unsigned long long)((key >> 14) & 63),
                        (unsigned long long)((key >> 20) & 63), 1 << ((key >> 26) & 15), 1 << ((key >> 30) & 15),
                        (key >> 63) ? " (changed pages)" : "");
                else
                    LOG("  uploaded %9llu px in %6llu: dbp %04llx dbw %llu psm %llu %llux%llu\n", (unsigned long long)h[best].px,
                        (unsigned long long)h[best].n, (unsigned long long)(key & 0x3FFF), (unsigned long long)((key >> 14) & 63),
                        (unsigned long long)((key >> 20) & 63), (unsigned long long)((key >> 32) & 4095),
                        (unsigned long long)((key >> 44) & 4095));
                h[best].px = 0; h[best].n = 0;
            }
            memset(h, 0, sizeof hdec);
        }
    }
    if (rtc_on())
        LOG("GPU RT cover (--rtcover %d): page re-uploads skipped (rows not covered) %llu; covers %llu, grown (fallback) "
            "%llu (%llu pages taken then), drawn page below cover %llu; pages claimed by opaque rectangles %llu (%llu "
            "batches)\n", ff12_gpu_rtcover,
            (unsigned long long)cnt_rtc_skip, (unsigned long long)cnt_rtc_first, (unsigned long long)cnt_rtc_grow,
            (unsigned long long)cnt_rtc_growpg, (unsigned long long)cnt_rtc_late, (unsigned long long)cnt_rtc_claim,
            (unsigned long long)cnt_rtc_claimb);
    LOG("GPU RT syncs by caller (calls/Kpx): create %llu/%llu, read-back %llu/%llu, shuffle %llu/%llu, copy %llu/%llu, "
        "texture from target %llu/%llu, draw %llu/%llu, display %llu/%llu, CLUT %llu/%llu\n",
        (unsigned long long)rtup_n[0], (unsigned long long)(rtup_px[0] >> 10), (unsigned long long)rtup_n[1],
        (unsigned long long)(rtup_px[1] >> 10), (unsigned long long)rtup_n[2], (unsigned long long)(rtup_px[2] >> 10),
        (unsigned long long)rtup_n[3], (unsigned long long)(rtup_px[3] >> 10), (unsigned long long)rtup_n[4],
        (unsigned long long)(rtup_px[4] >> 10), (unsigned long long)rtup_n[5], (unsigned long long)(rtup_px[5] >> 10),
        (unsigned long long)rtup_n[6], (unsigned long long)(rtup_px[6] >> 10), (unsigned long long)rtup_n[7],
        (unsigned long long)(rtup_px[7] >> 10));
    if (ff12_gpu_reint > 0)
        LOG("GPU CLUTs on the GPU (--gpureint): loads %llu, entries %llu, batches %llu, snapshots %llu, read back (no "
            "snapshot) %llu; as before: target not CT32 %llu, two targets %llu, outside %llu, pending copy %llu\n",
            (unsigned long long)cnt_gcl[0], (unsigned long long)cnt_gcl[1], (unsigned long long)cnt_gcl_draws,
            (unsigned long long)cnt_gcl[2], (unsigned long long)cnt_gcl[3], (unsigned long long)cnt_gcl[4],
            (unsigned long long)cnt_gcl[5], (unsigned long long)cnt_gcl[6], (unsigned long long)cnt_gcl[7]);
    LOG("GPU stats @frame %llu: %llu prims, %llu flushes, %llu tris; read-backs %llu (%llu px), RT uploads %llu "
        "(%llu px), texture decodes %llu (%llu px), cache hits %llu; %d RTs, %d textures; read-backs by upload %llu, "
        "texture %llu, CLUT %llu, other %llu; direct texture updates %llu (%llu px); blocks written through %llu; textures found by content %llu (%llu px); copies on the GPU %llu (into memory %llu, dropped %llu), block shuffles %llu (snapshots %llu, draws %llu, in place %llu); direct updates skipped (same data) %llu (%llu px)\n",
        (unsigned long long)hle_frame, (unsigned long long)stat_draws, (unsigned long long)cnt_flush,
        (unsigned long long)stat_tris, (unsigned long long)cnt_readback, (unsigned long long)px_readback,
        (unsigned long long)cnt_rtup, (unsigned long long)px_rtup, (unsigned long long)cnt_texdec,
        (unsigned long long)px_texdec, (unsigned long long)cnt_texhit, nrt, ntex, (unsigned long long)rb_by[0],
        (unsigned long long)rb_by[1], (unsigned long long)rb_by[2], (unsigned long long)rb_by[3],
        (unsigned long long)cnt_direct, (unsigned long long)px_direct, (unsigned long long)cnt_wt,
        (unsigned long long)cnt_ctag, (unsigned long long)px_ctag, (unsigned long long)cnt_cpy_gpu,
        (unsigned long long)cnt_cpy_mat, (unsigned long long)cnt_cpy_drop, (unsigned long long)cnt_shuf,
        (unsigned long long)cnt_shuf_snap, (unsigned long long)cnt_shuf_draws, (unsigned long long)cnt_shuf_ip,
        (unsigned long long)cnt_dskip, (unsigned long long)px_dskip);
    if (ff12_dofrt > 0 || gs_dofchk > 0)
        LOG("GPU --dofrt %d: downsample batches %llu, composite batches %llu; invalidated by a transfer %llu, by a draw "
            "%llu, before a composite (conflicts) %llu; no target %llu; downsample looks without the bands %llu\n",
            ff12_dofrt, (unsigned long long)dof_st[0], (unsigned long long)dof_st[1], (unsigned long long)dof_st[2],
            (unsigned long long)dof_st[3], (unsigned long long)dof_st[4], (unsigned long long)dof_st[5],
            (unsigned long long)dof_st[6]);
    if (uz_cnt[0]) {                           /* (U0) */
        LOG("UIVTX f%llu: ui_kick runs %llu, vertices %llu, triangles %llu; TME+FST %llu, key read the vertices %llu "
            "(clamp_inside %llu, rv_key %llu); culled %llu, ADC %llu, put path %llu; rv %llu, ca %llu, key = batch's %llu, "
            "memo-able %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)uz_cnt[0], (unsigned long long)uz_cnt[1], (unsigned long long)uz_cnt[8],
            (unsigned long long)uz_cnt[2], (unsigned long long)uz_cnt[3], (unsigned long long)uz_cnt[6],
            (unsigned long long)uz_cnt[7], (unsigned long long)uz_cnt[4], (unsigned long long)uz_cnt[5],
            (unsigned long long)uz_cnt[9], (unsigned long long)uz_cnt[10], (unsigned long long)uz_cnt[11],
            (unsigned long long)uz_cnt[12], (unsigned long long)uz_cnt[13]);
        LOG("UIKEY f%llu: same PRIM+kc as the last run %llu, of them both atlas %llu, same row %llu, same rv %llu; atlas key without vertex reads %llu; "
            "ca lookups %llu (forced row %llu, name hit %llu, ca_row %llu); atlas-memo hits %llu, same kc and neither read vertices %llu, rv without reads %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)uz_cnt[14], (unsigned long long)uz_cnt[15], (unsigned long long)uz_cnt[16], (unsigned long long)uz_cnt[17],
            (unsigned long long)uz_cnt[18], (unsigned long long)uz_cnt[19], (unsigned long long)uz_cnt[20], (unsigned long long)uz_cnt[21],
            (unsigned long long)uz_cnt[22], (unsigned long long)uz_cnt[23], (unsigned long long)uz_cnt[24], (unsigned long long)uz_cnt[25]);
        memset(uz_cnt, 0, sizeof uz_cnt);
    }
    if (ff12_texfilt > 0) {
        LOG("GPU --texfilt %d: batches (indices) point: GS-memory textures %llu (%llu), targets %llu (%llu), env %llu (%llu), "
            "other %llu (%llu); bilinear: %llu (%llu), %llu (%llu), %llu (%llu), %llu (%llu); glyph batches (the class per vertex) %llu (%llu); keys made with MMAG != MMIN "
            "%llu, with mips asked %llu (all: the LOD and the game's levels not modelled), extents widened %llu (not: a new page %llu; taps clamped to the extent %llu); scaled UI filtered (--texfilt 2) %llu; batches ended by TEX1's class alone %llu, B2 records whose class the GS model's TEX1 does not give %llu\n", ff12_texfilt,
            (unsigned long long)tf_b[0][0], (unsigned long long)tf_i[0][0], (unsigned long long)tf_b[0][1],
            (unsigned long long)tf_i[0][1], (unsigned long long)tf_b[0][2], (unsigned long long)tf_i[0][2],
            (unsigned long long)tf_b[0][3], (unsigned long long)tf_i[0][3], (unsigned long long)tf_b[1][0],
            (unsigned long long)tf_i[1][0], (unsigned long long)tf_b[1][1], (unsigned long long)tf_i[1][1],
            (unsigned long long)tf_b[1][2], (unsigned long long)tf_i[1][2], (unsigned long long)tf_b[1][3],
            (unsigned long long)tf_i[1][3], (unsigned long long)(tf_b[2][0] + tf_b[2][1] + tf_b[2][2] + tf_b[2][3]),
            (unsigned long long)(tf_i[2][0] + tf_i[2][1] + tf_i[2][2] + tf_i[2][3]), (unsigned long long)tf_cls_mix, (unsigned long long)tf_cls_mip,
            (unsigned long long)tf_wid, (unsigned long long)tf_nowid_rt, (unsigned long long)tf_clamped, (unsigned long long)tf_polish,
            (unsigned long long)tf_splits, (unsigned long long)tf_b2diff);
        LOG("GPU --texfilt: consecutive batches the class alone keeps apart, by kind: GS %llu, native 1 %llu, 2 %llu, 3 (env) %llu, 4 (characters) %llu\n",
            (unsigned long long)tf_splits2[0], (unsigned long long)tf_splits2[1], (unsigned long long)tf_splits2[2],
            (unsigned long long)tf_splits2[3], (unsigned long long)tf_splits2[4]);
        memset(tf_splits2, 0, sizeof tf_splits2);
        LOG("GPU --texfilt: filtered indices by kind: clutatlas %llu, gpureint %llu, REGION_REPEAT %llu, REPEAT off its own "
            "size %llu (these four: the shader's taps), REPEAT the sampler wraps %llu, clamped %llu; clutatlas batches of one "
            "row (a P8 view of it) %llu\n",
            (unsigned long long)tf_why[0], (unsigned long long)tf_why[1], (unsigned long long)tf_why[2],
            (unsigned long long)tf_why[3], (unsigned long long)tf_why[4], (unsigned long long)tf_why[5],
            (unsigned long long)tf_why[6]);
        memset(tf_why, 0, sizeof tf_why);
        if (ff12_gscull) LOG("GPU --gscull: other GS primitives outside the scissor dropped %llu of %llu\n",
                             (unsigned long long)cnt_gscull, (unsigned long long)cnt_gscull_all);
        if (ff12_uicull) LOG("GPU --uicull: UI primitives outside the scissor dropped %llu of %llu\n",
                             (unsigned long long)cnt_uicull, (unsigned long long)cnt_uicull_all);
        if (tfrows_on())
            LOG("GPU --tfrows %d: bilinear atlas batches of 2..%d rows (a P8 view each) %llu, of more rows (the taps) %llu, "
                "batches a new row ended %llu\n", ff12_tfrows, ff12_tfrows, (unsigned long long)cnt_tr_multi,
                (unsigned long long)cnt_tr_over, (unsigned long long)cnt_tr_split);
        memset(tf_b, 0, sizeof tf_b); memset(tf_i, 0, sizeof tf_i); tf_wid = tf_polish = tf_nowid_rt = tf_clamped = tf_splits = tf_b2diff = 0;
    }
    if (ff12_dofrt == 2)
        LOG("GPU --dofrt 2: native downsamples %llu, composites %llu (one quad each); left to --dofrt 1's drawing: not "
            "sprites %llu, taps / scale %llu, colour / blend / TFX %llu, layer coverage %llu, no shader %llu\n",
            (unsigned long long)dof2_st[0], (unsigned long long)dof2_st[1], (unsigned long long)dof2_st[2],
            (unsigned long long)dof2_st[3], (unsigned long long)dof2_st[4], (unsigned long long)dof2_st[5],
            (unsigned long long)dof2_st[7]);
    if (gs_dofchk > 0)
        LOG("DOFCHK @frame %llu: DOF nibbles marked %llu (now %llu); covering writes %llu (nibbles cleared %llu); reads "
            "checked %llu, READS MEETING DOF PIXELS %llu (nibbles %llu); draws onto DOF pixels %llu; copies carrying "
            "them on %llu; CLUT loads of DOF pixels %llu, DRAWS WITH THOSE ENTRIES %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)gs_dofchk_st[0], (unsigned long long)gs_dofchk_live,
            (unsigned long long)gs_dofchk_st[3], (unsigned long long)gs_dofchk_st[4], (unsigned long long)gs_dofchk_st[6],
            (unsigned long long)gs_dofchk_st[1], (unsigned long long)gs_dofchk_st[2], (unsigned long long)gs_dofchk_st[5],
            (unsigned long long)gs_dofchk_st[7], (unsigned long long)gs_dofchk_st[8],
            (unsigned long long)gs_dofchk_st[9]);
    if (ff12_gpu_rbdefer > 0) {
        LOG("GPU --rbdefer %d: deferred read-backs (debts) %llu (pages %llu, blocks owed %llu), refused: 16-bit target "
            "%llu, memory's pixels in part %llu, pending copy %llu, no free debt %llu, no snapshot %llu; debts read %llu "
            "(blocks still owed %llu; the same frame %llu; the snapshot not done yet %llu; by why 0-9:",
            ff12_gpu_rbdefer, (unsigned long long)cnt_dfr, (unsigned long long)cnt_dfr_pg,
            (unsigned long long)cnt_dfr_blk, (unsigned long long)cnt_dref[0], (unsigned long long)cnt_dref[1],
            (unsigned long long)cnt_dref[2], (unsigned long long)cnt_dref[3], (unsigned long long)cnt_dref[4],
            (unsigned long long)cnt_dmat, (unsigned long long)cnt_dmat_blk, (unsigned long long)cnt_dmat_samef,
            (unsigned long long)cnt_dmat_busy);
        for (int k = 0; k < 10; k++) LOG(" %llu", (unsigned long long)cnt_dmat_why[k]);
        if (ff12_gpu_rbdefer == 3)
            LOG("; own syncs kept (3): pages %llu, pixels %llu, refused %llu, kept not as the snapshot (host) %llu",
                (unsigned long long)cnt_keep_pg, (unsigned long long)cnt_keep_px, (unsigned long long)cnt_keep_ref,
                (unsigned long long)cnt_keep_bad);
        LOG("; pages given back to their target %llu", (unsigned long long)cnt_unpage);
        LOG("; before a read-back or debt on its page %llu), dropped unread (all written) %llu (blocks %llu), live %d; "
            "by target (page.fbw: debts / blocks owed / read / blocks read / dropped):", (unsigned long long)cnt_dmat_safety,
            (unsigned long long)cnt_ddrop, (unsigned long long)cnt_ddrop_blk, ndebt);
        for (int k = 0; k < DMAP_N; k++)
            if (dmap[k].n)
                LOG(" %03x.%u: %llu/%llu/%llu/%llu/%llu", dmap[k].key & 511, dmap[k].key >> 16,
                    (unsigned long long)dmap[k].n, (unsigned long long)dmap[k].blk, (unsigned long long)dmap[k].mat,
                    (unsigned long long)dmap[k].mat_blk, (unsigned long long)dmap[k].drop);
#ifndef HLE_VITA
        if (ff12_gpu_rbdefer == 2) {
            uint64_t rd = 0, el = 0;
            for (int k = 0; k < 10; k++) { rd += rbd_rd[k]; el += rbd_rdel[k]; }
            LOG("; check: transfers with read-backs %llu, words a detach would leave different %llu (now %d); reads of "
                "them %llu (%llu elements; by why 0-9:", (unsigned long long)rbd_det_ev, (unsigned long long)rbd_det_w,
                rbd_ndiff, (unsigned long long)rd, (unsigned long long)el);
            for (int k = 0; k < 10; k++) LOG(" %llu", (unsigned long long)rbd_rd[k]);
            LOG("), RT syncs the same after conversion %llu, readers of a format with no block table %llu",
                (unsigned long long)rbd_sync_same, (unsigned long long)rbd_nofmt);
        }
#endif
        LOG("\n");
    }
    if (ff12_gpu_shufsweep > 0) {
        extern uint64_t gs_shs_st[2];
        LOG("GPU --shufsweep %d: copy packets taken whole %llu (look-alikes left to the GIF walk %llu); blocks of large "
            "targets collected %llu, sweeps drawn as row runs %llu (%llu quads), memory-newer rechecks %llu (uploads "
            "between blocks %llu)\n", ff12_gpu_shufsweep, (unsigned long long)gs_shs_st[0], (unsigned long long)gs_shs_st[1],
            (unsigned long long)cnt_shs_blk, (unsigned long long)cnt_shs_sweeps, (unsigned long long)cnt_shs_quads,
            (unsigned long long)cnt_shs_chk, (unsigned long long)cnt_shs_resync);
    }
    if (upp_on())
        LOG("GPU --uppart: target pages written in part through %llu (%llu px kept as memory's), reads from those pixels "
            "without a read-back %llu, pixels kept by read-backs %llu\n", (unsigned long long)cnt_upp_wr,
            (unsigned long long)cnt_upp_px, (unsigned long long)cnt_upp_rd, (unsigned long long)cnt_upp_keep);
    if (dst_st[0] || dst_st[4] || dst_st[5])
        LOG("GPU --dstencil %d: marks %llu, unmarks %llu, darkens on the stencil %llu; runs (stencil clears) %llu; darkens "
            "outside a run (DATE) %llu; look-alikes refused %llu\n", ff12_dstencil, (unsigned long long)dst_st[0],
            (unsigned long long)dst_st[1], (unsigned long long)dst_st[2], (unsigned long long)dst_st[3],
            (unsigned long long)dst_st[4], (unsigned long long)dst_st[5]);
    ff12_gpu_e4_report();
    { extern void gs_texloop_report(void); gs_texloop_report(); }
    if (cnt_date || cnt_fba)
        LOG("GPU destination alpha: draws with DATE %llu, with FBA %llu (MSB not set %llu)\n", (unsigned long long)cnt_date,
            (unsigned long long)cnt_fba, (unsigned long long)cnt_fba_skip);
    if (gs_lazyrd > 0)
        LOG("GPU lazy reads (--lazyrd): textures decoded from pending data %llu, rectangles from pending data %llu, not "
            "%llu; small transfers kept pending %llu\n", (unsigned long long)cnt_texlin,
            (unsigned long long)gs_lazyrd_stats[0], (unsigned long long)gs_lazyrd_stats[1],
            (unsigned long long)gs_lazyrd_stats[2]);
    if (texpool_on())
        LOG("GPU texture pool @frame %llu: %d entries, %u KB; direct updates: pooled %llu (%llu px), held already %llu "
            "(%llu px), written into a new texture %llu, shared (left to decode) %llu; decodes: pooled %llu (%llu px), "
            "decoded %llu (unnamed blocks %llu, no longer pooled %llu, new content %llu); new GPU textures %llu, reused %llu, evicted %llu (%llu for want of GPU memory), named %llu; names kept %llu, computed %llu; second data hash skipped %llu KB\n",
            (unsigned long long)hle_frame, pool_n, (unsigned)(pool_bytes >> 10), (unsigned long long)cnt_pdir_hit,
            (unsigned long long)px_pdir_hit, (unsigned long long)cnt_pdir_same, (unsigned long long)px_pdir_same,
            (unsigned long long)cnt_pdir_new, (unsigned long long)cnt_pdir_shared, (unsigned long long)cnt_pdec_hit,
            (unsigned long long)px_pdec_hit, (unsigned long long)cnt_pdec_miss, (unsigned long long)cnt_pmiss_unnamed,
            (unsigned long long)cnt_pmiss_gone, (unsigned long long)cnt_pmiss_first, (unsigned long long)cnt_pool_new,
            (unsigned long long)cnt_pool_reuse, (unsigned long long)cnt_pool_evict, (unsigned long long)cnt_pool_nomem, (unsigned long long)cnt_pool_name, (unsigned long long)cnt_cid_hit,
            (unsigned long long)cnt_cid_miss,
            (unsigned long long)(by_hash_skipped >> 10));
    if (ff12_ui6 > 0)
        LOG("UI6 f%llu: U2 part lookups without the pool %llu (named after all %llu)\n", (unsigned long long)hle_frame,
            (unsigned long long)cnt_u6[0], (unsigned long long)cnt_u6[1]);
    bc_report();                                   /* (--bigcen) */
    if (b5b_bigsame > 0)
        LOG("GPU --bigsame: whole direct updates named by their data %llu, held already %llu, found pooled %llu\n",
            (unsigned long long)cnt_bigsame[0], (unsigned long long)cnt_bigsame[1], (unsigned long long)cnt_bigsame[2]);
    if (texpool_on()) {
        extern uint64_t gs_clut_memo[2];
        LOG("GS CLUT loads (--texpool): remembered %llu, read %llu\n", (unsigned long long)gs_clut_memo[0],
            (unsigned long long)gs_clut_memo[1]);
        extern int ff12_clutfast;
        extern uint64_t gs_clf[8];
        if (ff12_clutfast > 0)
            LOG("CLUTFAST (--clutfast %d): loads known the same %llu, compared %llu; checked %llu, mismatches %llu; read "
                "loads taken by place %llu; checked %llu, mismatches %llu\n", ff12_clutfast, (unsigned long long)gs_clf[0],
                (unsigned long long)gs_clf[1], (unsigned long long)gs_clf[2], (unsigned long long)gs_clf[3],
                (unsigned long long)gs_clf[4], (unsigned long long)gs_clf[5], (unsigned long long)gs_clf[6]);
    }
    LOG("GPU texture lookups (FF12_TEXIDX %d): %llu, candidates %llu (%d entries), index mismatches %llu\n", tix_mode,
        (unsigned long long)cnt_tix_q, (unsigned long long)cnt_tix_cand, ntex, (unsigned long long)cnt_tix_bad);
    if (rva_state > 0)
        LOG("GPU glyph batches (--glyphbatch 2) @frame %llu: per-vertex clamp draws with an atlas palette %llu (CLAMP ones "
            "joining an atlas batch %llu); CLAMP atlas batches made per-vertex clamp ones %llu (%llu vertices)\n",
            (unsigned long long)hle_frame, (unsigned long long)cnt_rva_draws, (unsigned long long)cnt_rva_join,
            (unsigned long long)cnt_rva_up, (unsigned long long)cnt_rva_upv);
    if (gb_state > 0)
        LOG("GPU glyph batches (--glyphbatch) @frame %llu: draws with the clamp per vertex %llu (CLAMP ones joining %llu), "
            "batches %llu\n", (unsigned long long)hle_frame, (unsigned long long)cnt_rv_draws,
            (unsigned long long)cnt_rv_join, (unsigned long long)cnt_rv_batches);
    if (ca_state > 0)
        LOG("GPU CLUT atlas (--clutatlas) @frame %llu: draws with the palette per vertex %llu, batches %llu; CLUT changes "
            "that kept the batch %llu; palette lookups %llu (found %llu, new rows %llu; batches drawn first for a row %llu); "
            "--gpureint palettes (not per vertex) %llu; atlas writes %llu (%llu rows)\n", (unsigned long long)hle_frame,
            (unsigned long long)cnt_ca_draws, (unsigned long long)cnt_ca_batches, (unsigned long long)cnt_ca_kept,
            (unsigned long long)cnt_ca_look, (unsigned long long)cnt_ca_hit, (unsigned long long)cnt_ca_new,
            (unsigned long long)cnt_ca_full, (unsigned long long)cnt_ca_gcl, (unsigned long long)cnt_ca_wr,
            (unsigned long long)cnt_ca_wrrows);
    if (ca_state > 0 && ff12_gpu_clutatlas >= 2)
        LOG("GPU CLUT atlas names (--clutatlas %d) @frame %llu: rows found by the CLUT slices' names %llu, not %llu; "
            "checked %llu, name mismatches %llu\n", ff12_gpu_clutatlas, (unsigned long long)hle_frame,
            (unsigned long long)cnt_ca_nhit, (unsigned long long)cnt_ca_nmiss, (unsigned long long)cnt_ca_nchk,
            (unsigned long long)cnt_ca_nbad);
    if (k6_ucm > 0)                                /* (K1) */
        LOG("GPU --uicamemo %d: ui_kick runs keyed by the memo %llu, memos made %llu; check: compared %llu, MISMATCHES %llu\n", k6_ucm,
            (unsigned long long)ucm_cnt[0], (unsigned long long)ucm_cnt[1], (unsigned long long)ucm_cnt[2], (unsigned long long)ucm_cnt[3]);
    if (k6_ucm >= 3)
        LOG("GPU --uicamemo runs by the first refusal: debug %llu, clamp_inside %llu, no atlas key %llu, rv %llu, no queued batch %llu, uichk %llu, c3 %llu, no bkey %llu, c3b %llu, key != batch's %llu, no lok %llu; made %llu\n",
            (unsigned long long)ucm_why[0], (unsigned long long)ucm_why[1], (unsigned long long)ucm_why[2], (unsigned long long)ucm_why[3],
            (unsigned long long)ucm_why[4], (unsigned long long)ucm_why[5], (unsigned long long)ucm_why[6], (unsigned long long)ucm_why[7],
            (unsigned long long)ucm_why[8], (unsigned long long)ucm_why[9], (unsigned long long)ucm_why[10], (unsigned long long)ucm_why[11]);
    if (k6_ame > 0)                                /* (K2) */
        LOG("GPU --atlasame %d @frame %llu: big-transfer flushes left out %llu (lazyup %d: %llu left out, %llu made)\n", k6_ame,
            (unsigned long long)hle_frame, (unsigned long long)cnt_k6_ame, ff12_lazyup, (unsigned long long)cnt_lzu_keep,
            (unsigned long long)cnt_lzu_flush);
    if (ff12_lazyup > 0)
        LOG("GPU --lazyup %d @frame %llu: mem-written flushes left out %llu, made %llu\n", ff12_lazyup,
            (unsigned long long)hle_frame, (unsigned long long)cnt_lzu_keep, (unsigned long long)cnt_lzu_flush);
    if (lzd_on())
        LOG("GPU LZDIAG @frame %llu: mem-written flushes of a queued batch: no page of it %llu (untextured %llu), its texture's "
            "pages %llu (name same %llu, other %llu, unknown %llu; kinds %llu %llu %llu %llu %llu), its frame / depth %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)ff12_lzd[0], (unsigned long long)ff12_lzd[11],
            (unsigned long long)ff12_lzd[1], (unsigned long long)ff12_lzd[3], (unsigned long long)ff12_lzd[4],
            (unsigned long long)ff12_lzd[5], (unsigned long long)ff12_lzd[6], (unsigned long long)ff12_lzd[7],
            (unsigned long long)ff12_lzd[8], (unsigned long long)ff12_lzd[9], (unsigned long long)ff12_lzd[10],
            (unsigned long long)ff12_lzd[2]);
    if (us_why[0] | us_why[1] | us_why[2] | us_why[3] | us_why[4] | us_why[5] | us_why[6] | us_why[7])
        LOG("GPU upskip refusals @frame %llu: busy: lazy copy on its pages %llu, write-through pending %llu, shuffle queued %llu, "
            "no block grid %llu; written since: target owns the page %llu, block written %llu, page event %llu, queued "
            "batch draws there %llu\n", (unsigned long long)hle_frame, (unsigned long long)us_why[0],
            (unsigned long long)us_why[1], (unsigned long long)us_why[2], (unsigned long long)us_why[3],
            (unsigned long long)us_why[4], (unsigned long long)us_why[5], (unsigned long long)us_why[6],
            (unsigned long long)us_why[7]);
    if (fc_on())
        LOG("GPU font cache (--fontcache) @frame %llu: texture pages unchanged in memory (not decoded) %llu (%llu px), "
            "snapshots taken %llu, pages kept %d, no room %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)cnt_fc_same, (unsigned long long)px_fc_same, (unsigned long long)cnt_fc_snap, fc_npg,
            (unsigned long long)cnt_fc_nosnap);
    if (fc2_on())
        LOG("GPU font cache 2 (--fontcache 2) @frame %llu: pages made by the same pending transfers (not put into memory) "
            "%llu (%llu px), others %llu, signatures set %llu; page signatures: yes %llu, no: off / none pending %llu, "
            "format %llu, newer other write %llu, too many %llu, placement %llu, none own %llu, block written %llu, "
            "not covered %llu, no memory %llu; own transfers by reference %llu / not %llu; bytes compared %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)cnt_fc_sig, (unsigned long long)px_fc_sig,
            (unsigned long long)cnt_fc_signo, (unsigned long long)cnt_fc_sigset, (unsigned long long)gs_sig_why[0],
            (unsigned long long)gs_sig_why[1], (unsigned long long)gs_sig_why[2], (unsigned long long)gs_sig_why[3],
            (unsigned long long)gs_sig_why[4], (unsigned long long)gs_sig_why[5], (unsigned long long)gs_sig_why[6],
            (unsigned long long)gs_sig_why[7], (unsigned long long)gs_sig_why[8], (unsigned long long)gs_sig_why[9],
            (unsigned long long)gs_sig_why[10], (unsigned long long)gs_sig_why[11], (unsigned long long)gs_sig_cmp_bytes);
    if (ff12_btlist > 0)
        LOG("GPU --btlist %d @frame %llu: writes in part named by a list %llu, no change %llu, lists begun %llu, full %llu\n",
            ff12_btlist, (unsigned long long)hle_frame, (unsigned long long)cnt_btl[0], (unsigned long long)cnt_btl[1],
            (unsigned long long)cnt_btl[2], (unsigned long long)cnt_btl[3]);
    if (fcn_on())
        LOG("GPU --fcname %d @frame %llu: pages kept by their name %llu (2: would be); check: agreed %llu, BAD %llu (must "
            "stay 0); refused: name differs %llu, no name for the snapshot %llu; names recorded %llu\n", ff12_fcname,
            (unsigned long long)hle_frame, (unsigned long long)cnt_fcn[0], (unsigned long long)cnt_fcn[1],
            (unsigned long long)cnt_fcn[2], (unsigned long long)cnt_fcn[3], (unsigned long long)cnt_fcn[4],
            (unsigned long long)cnt_fcn[5]);
    if (ts_on())
        LOG("GPU --texsnap %d @frame %llu: pages kept by their sequence %llu, sequences recorded %llu; refused: no snapshot "
            "sequence %llu, sequence differs %llu, memory differs %llu; check: agreed %llu, BAD %llu (must stay 0); "
            "cleared for room %llu (held %llu KB); gs_ts_sig yes %llu, no: off %llu, too many %llu, no data %llu, no "
            "version %llu, count %llu\n", ff12_texsnap, (unsigned long long)hle_frame, (unsigned long long)cnt_ts[0],
            (unsigned long long)cnt_ts[1], (unsigned long long)cnt_ts[2], (unsigned long long)cnt_ts[3],
            (unsigned long long)cnt_ts[4], (unsigned long long)cnt_ts[5], (unsigned long long)cnt_ts[6],
            (unsigned long long)cnt_ts[7], (unsigned long long)(ts_held >> 10), (unsigned long long)gs_ts_why[0],
            (unsigned long long)gs_ts_why[1], (unsigned long long)gs_ts_why[2], (unsigned long long)gs_ts_why[3],
            (unsigned long long)gs_ts_why[4], (unsigned long long)gs_ts_why[5]);
    if (lz_on())
        if (cnt_lzm_calls)
            LOG("GPU --lmask 2: pending target writes merged %llu times: %llu writes drawn as %llu\n",
                (unsigned long long)cnt_lzm_calls, (unsigned long long)cnt_lzm_in, (unsigned long long)cnt_lzm_out);
        LOG("GPU lazy target writes: %llu kept, %llu drawn in, %llu dropped, %d pending\n", (unsigned long long)cnt_lz_q,
            (unsigned long long)cnt_lz_flush, (unsigned long long)cnt_lz_drop, lz_n);
    fxm_stats();
    if (ff12_gpu_postn_on() > 0)
        LOG("GPU --postn 1: pending target writes at the bound flushed by target %llu times (%llu targets)\n",
            (unsigned long long)cnt_pn_bound, (unsigned long long)cnt_pn_tgts);
    {
        extern uint64_t gs_clut_noflush;
        LOG("GPU batching @frame %llu: CLUT loads without a flush %llu; GS vertices %llu for %llu triangle corners\n",
            (unsigned long long)hle_frame, (unsigned long long)gs_clut_noflush, (unsigned long long)cnt_bv,
            (unsigned long long)cnt_bi);
        LOG("GPU two-pass batches @frame %llu: runs instead of flushes %llu; batches (with depth writes): ZB_ONLY "
            "%llu (%llu), FB_ONLY %llu (%llu), RGB_ONLY %llu (%llu); native runs at soft boundaries %llu, raw key soft boundaries %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)cnt_runs_drawn, (unsigned long long)(cnt_p2[1][0] + cnt_p2[1][1]),
            (unsigned long long)cnt_p2[1][1], (unsigned long long)(cnt_p2[2][0] + cnt_p2[2][1]),
            (unsigned long long)cnt_p2[2][1], (unsigned long long)(cnt_p2[3][0] + cnt_p2[3][1]),
            (unsigned long long)cnt_p2[3][1], (unsigned long long)cnt_nrun, (unsigned long long)cnt_ksoft);
        if (ff12_gpu_twopass & 2)
            LOG("GPU --twopass %d @frame %llu: passes that write nothing: drawn without the test %llu, the first pass alone "
                "%llu, the second pass alone (ATST NEVER) %llu; two-pass batches otherwise %llu\n", ff12_gpu_twopass,
                (unsigned long long)hle_frame, (unsigned long long)cnt_tp_none[1], (unsigned long long)cnt_tp_none[2],
                (unsigned long long)cnt_tp_none[4], (unsigned long long)cnt_tp_none[0]);
        if (ff12_twopass2 > 0)
            LOG("GPU --twopass2 %d @frame %llu (NOT exact): soft boundaries two-pass batches went on over (bit 2) %llu\n",
                ff12_twopass2, (unsigned long long)hle_frame, (unsigned long long)cnt_tp2_soft);
        if (ff12_gpu_onepass)
            LOG("GPU one-pass alpha tests @frame %llu: two passes %llu, no test %llu, first pass only %llu, the back-end's "
                "one pass %llu; --onepass 2 approximations (FB_ONLY with depth writes, no test) %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)cnt_onepass[0], (unsigned long long)cnt_onepass[1],
                (unsigned long long)cnt_onepass[2], (unsigned long long)cnt_onepass[3],
                (unsigned long long)cnt_onepass_approx);
    }
    {   /* why batches end (cumulative) */
        char line[1024];
        int o = snprintf(line, sizeof line, "GPU flushes @frame %llu: %llu, back-end draws %llu; by reason:",
                         (unsigned long long)hle_frame, (unsigned long long)cnt_flush, (unsigned long long)fr_draws);
        for (int i = 0; i < FR_N && o < (int)sizeof line - 64; i++)
            if (fr_cnt[i]) o += snprintf(line + o, sizeof line - (size_t)o, " %s %llu,", fr_name[i], (unsigned long long)fr_cnt[i]);
        LOG("%s\n", line);
        if (flushwhy_on()) {
            uint64_t bit[KF_N] = {0}, one[KF_N] = {0}, all = 0;
            for (unsigned m = 0; m < (1u << KF_N); m++) {
                if (!kf_mask[m]) continue;
                all += kf_mask[m];
                for (int b = 0; b < KF_N; b++)
                    if (m & (1u << b)) { bit[b] += kf_mask[m]; if (m == (1u << b)) one[b] += kf_mask[m]; }
            }
            o = snprintf(line, sizeof line, "GPU key changes @frame %llu: %llu (back to the key 2 batches ago %llu, the same "
                         "once normalised %llu, REGION_CLAMP changed %llu); field (alone):", (unsigned long long)hle_frame,
                         (unsigned long long)all, (unsigned long long)kf_aba, (unsigned long long)kf_norm_same,
                         (unsigned long long)kf_clamp_rc);
            for (int b = 0; b < KF_N && o < (int)sizeof line - 64; b++)
                if (bit[b]) o += snprintf(line + o, sizeof line - (size_t)o, " %s %llu (%llu),", kf_name[b],
                                          (unsigned long long)bit[b], (unsigned long long)one[b]);
            LOG("%s\n", line);
            for (int r = 0; r < 16; r++) {             /* the commonest combinations */
                unsigned best = 0;
                for (unsigned m = 1; m < (1u << KF_N); m++) if (kf_mask[m] > kf_mask[best]) best = m;
                if (!best || !kf_mask[best]) break;
                o = snprintf(line, sizeof line, "  KEYDIFF %8u:", kf_mask[best]);
                for (int b = 0; b < KF_N; b++) if (best & (1u << b)) o += snprintf(line + o, sizeof line - (size_t)o, " %s;", kf_name[b]);
                LOG("%s\n", line);
                kf_hold[r] = best; kf_holdn[r] = kf_mask[best];   /* (out of the search, put back below) */
                kf_mask[best] = 0;
            }
            for (int r = 0; r < 16; r++) if (kf_holdn[r]) { kf_mask[kf_hold[r]] = kf_holdn[r]; kf_holdn[r] = 0; }
            LOG("GPU CLUT-load flushes: CSM2 or always %llu, two-pass without a box %llu, the batch samples its target %llu, "
                "the CLUT in the target's 512 lines %llu (under the batch's box in its scissor %llu, not %llu)\n",
                (unsigned long long)po_why[5], (unsigned long long)po_why[0], (unsigned long long)po_why[1],
                (unsigned long long)po_why[2], (unsigned long long)po_why[3], (unsigned long long)po_why[4]);
            LOG("GPU native uniform changes: mode 1 matrix %llu, colour scale %llu, par %llu, XYOFFSET/Z %llu; mode 2 matrix "
                "%llu, lights %llu, light colours %llu, par %llu, XYOFFSET/Z %llu\n", (unsigned long long)nu_cnt[0][0],
                (unsigned long long)nu_cnt[0][1], (unsigned long long)nu_cnt[0][2], (unsigned long long)nu_cnt[0][3],
                (unsigned long long)nu_cnt[1][0], (unsigned long long)nu_cnt[1][1], (unsigned long long)nu_cnt[1][2],
                (unsigned long long)nu_cnt[1][3], (unsigned long long)nu_cnt[1][4]);
        }
    }
    LOG("GPU self copies (draws sampling their own target): %llu\n", (unsigned long long)sc_cnt);
    be_stats();
}

/* debug: is the displayed buffer a render target (no side effects) */
int ff12_gpu_display_has_rt(uint64_t dispfb)
{
    return rt_find((uint32_t)(dispfb & 511), (uint32_t)((dispfb >> 9) & 63), 0, 0) != NULL;
}

int ff12_gpu_display_tex(uint64_t dispfb, int w, int h, uintptr_t *tex, float uv[4])
{
    const int prl = b6w_prlog > 0;                 /* (--prlog: the parts' times) */
    uint64_t pt0 = prl ? ff12_bt_now() : 0, pt1;
    { GZ_SCOPE(pr_c3); c3_before_all(); }          /* (--c3) */
    if (prl) { pt1 = ff12_bt_now(); ff12_pr_us[1] += pt1 - pt0; pt0 = pt1; }
    CH0_EV();                                  /* (B2: GS-side work) */
    if (!ff12_gpu_on) return 0;
    fr_cur = FR_DISPLAY;
    { GZ_SCOPE(pr_flush); ff12_gpu_flush(); }
    if (prl) { pt1 = ff12_bt_now(); ff12_pr_us[2] += pt1 - pt0; pt0 = pt1; }
    Rt *r;
    { GZ_SCOPE(pr_drt); r = display_rt(dispfb, (int)((dispfb >> 43) & 2047) + h); }
    if (prl) ff12_pr_us[3] += ff12_bt_now() - pt0;
    if (!r) return 0;
    int dbx = (int)((dispfb >> 32) & 2047), dby = (int)((dispfb >> 43) & 2047);
    {   /* (--credit: a copy with the credit shown instead) */
        BeRt *co = credit_over(r, dbx, dby, w, h);
        if (co) { *tex = be_rt_handle(co); uv[0] = uv[1] = 0.0f; uv[2] = uv[3] = 1.0f; return 1; }
    }
    *tex = be_rt_handle(r->be);
    uv[0] = (float)dbx / (float)r->w; uv[1] = (float)dby / (float)r->h;
    uv[2] = (float)(dbx + w) / (float)r->w; uv[3] = (float)(dby + h) / (float)r->h;
    static int every;
    if (!(every++ & 1023))
        LOG("GPU: %llu primitives, %llu batches, %llu triangles so far; %d render targets, %d textures\n",
            (unsigned long long)stat_draws, (unsigned long long)stat_batches, (unsigned long long)stat_tris, nrt, ntex);
    return 1;
}

int ff12_gpu_display_rgb(uint64_t dispfb, uint8_t *rgb, int w, int h)
{
    c3_before_all();                               /* (--c3) */
    CH0_EV();                                  /* (B2: GS-side work) */
    if (!ff12_gpu_on) return 0;
    fr_cur = FR_DISPLAY;
    ff12_gpu_flush();
    Rt *r = display_rt(dispfb, (int)((dispfb >> 43) & 2047) + h);
    if (!r) return 0;
    int dbx = (int)((dispfb >> 32) & 2047), dby = (int)((dispfb >> 43) & 2047);
    BeRt *co = credit_over(r, dbx, dby, w, h);    /* (--credit: the copy with the credit, read instead) */
    BeRt *rb = co ? co : r->be;
    int rw_ = co ? w : r->w, rh_ = co ? h : r->h;
    if (co) dbx = dby = 0;
    uint8_t *px = malloc((size_t)rw_ * rh_ * 4);
    if (!px) return 0;
    lz_flush(rb);
    be_rt_read(rb, 0, 0, rw_, rh_, (uint32_t *)px);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int sx = x + dbx, sy = y + dby;
            const uint8_t *s = (sx < rw_ && sy < rh_) ? px + 4 * (sy * rw_ + sx) : (const uint8_t *)"\0\0\0";
            memcpy(rgb + 3 * (y * w + x), s, 3);
        }
    free(px);
    return 1;
}

/* a rectangle (x, y, w, h in display pixels) of the displayed picture as RGB (--autopilot reads the minimap with it:
   only those pixels are read back; one GPU wait). 0 = no render target for DISPFB */
int ff12_gpu_display_rect(uint64_t dispfb, int dh, int x, int y, int w, int h, uint8_t *rgb)
{
    c3_before_all();                               /* (--c3) */
    CH0_EV();                                  /* (B2: GS-side work) */
    if (!ff12_gpu_on || w <= 0 || h <= 0 || w > 256 || h > 256) return 0;
    fr_cur = FR_DISPLAY;
    ff12_gpu_flush();
    Rt *r = display_rt(dispfb, (int)((dispfb >> 43) & 2047) + dh);
    if (!r) return 0;
    int sx = (int)((dispfb >> 32) & 2047) + x, sy = (int)((dispfb >> 43) & 2047) + y;
    if (sx < 0 || sy < 0 || sx + w > r->w || sy + h > r->h) return 0;
    static uint32_t px[256 * 256];                 /* (one caller: the present's thread) */
    lz_flush(r->be);
    be_rt_read(r->be, sx, sy, w, h, px);
    for (int i = 0; i < w * h; i++) memcpy(rgb + 3 * i, (const uint8_t *)&px[i], 3);
    return 1;
}

#ifndef HLE_VITA
/* ------------------------------------------------------------------ scene trace (FF12_SCENETRACE, host debug) */
#undef be_draw
#undef be_draw_native
#undef be_draw_native2
#undef be_rt_write
#undef be_rt_read
#undef be_rt_free
#undef be_rt_new
extern uint64_t ff12_cur_prog;
static int sct_on = -1;                            /* 1: the model runs (the env var is set) */
static FILE *sct_f;
static uint64_t sct_first, sct_count;
static int sct_parity = 1;
static const Key *sct_kp;                          /* the flush's key for the next draw */
static struct { BeRt *p; int w, h; uint32_t use; char name[16]; } sct_rt[96];
static int sct_nrt;
static BeRt *sct_srt;                              /* the model's open scene: target, depth buffer, draws, number */
static BeZb *sct_szb;
static int sct_sdraws;
static uint64_t sct_scene;
static uint32_t sct_ep = 1, sct_epdone;
/* closes by (target size, reason) since the last SCENEMODEL line */
enum { SR_SWITCH, SR_DEPTH, SR_SELF, SR_RTREAD, SR_RTWRITE, SR_PRESENT, SR_FREE, SR_N };
static const char *const sr_name[SR_N] = {"switch", "depth", "self copy", "wait RT read", "wait RT write", "present", "free"};
static struct { int w, h, why; uint64_t n, draws; } sct_cnt[64];
static int sct_ncnt;
static uint64_t sct_finish_noscene;

static int sct_win(void) { return sct_f && hle_frame >= sct_first && hle_frame < sct_first + sct_count; }
static void sct_init(void)
{
    if (sct_on >= 0) return;
    const char *e = getenv("FF12_SCENETRACE");
    sct_on = e != NULL;
    if (!e) return;
    char path[256] = "-";
    unsigned long long a = 0, b = 0;
    if (sscanf(e, "%255[^:]:%llu:%llu", path, &a, &b) == 3 && b) {
        sct_f = fopen(path, "w");
        sct_first = a; sct_count = b;
    }
    const char *pp = getenv("FF12_SCENETRACE_PARITY");
    if (pp) sct_parity = atoi(pp) & 1;
    LOG("SCENETRACE: model on, trace %s frames %llu+%llu, present on %s vblanks\n", sct_f ? path : "-", a, b,
        sct_parity ? "odd" : "even");
}
static int sct_ix(BeRt *p)
{
    for (int i = 0; i < sct_nrt; i++) if (sct_rt[i].p == p) return i;
    if (sct_nrt == 96) return 95;
    sct_rt[sct_nrt].p = p; sct_rt[sct_nrt].w = sct_rt[sct_nrt].h = 0; sct_rt[sct_nrt].use = 0;
    snprintf(sct_rt[sct_nrt].name, sizeof sct_rt[0].name, "x%d", sct_nrt);
    return sct_nrt++;
}
static const char *sct_name(BeRt *p)
{
    for (int k = 0; k < nrt; k++)
        if (rts[k].be == p) {
            static char b[4][24];
            static int bi;
            char *o = b[bi++ & 3];
            snprintf(o, 24, "%03x.%u.%d", rts[k].fbp, rts[k].fbw, rts[k].psm);
            return o;
        }
    return sct_rt[sct_ix(p)].name;
}
static void sct_wh(BeRt *p, int *w, int *h)
{
    for (int k = 0; k < nrt; k++) if (rts[k].be == p) { *w = rts[k].w; *h = rts[k].h; return; }
    int i = sct_ix(p);
    *w = sct_rt[i].w; *h = sct_rt[i].h;
}
static BeRt *sct_rt_new(BeRt *r, int w, int h)
{
    sct_init();
    if (r && sct_on) { int i = sct_ix(r); sct_rt[i].w = w; sct_rt[i].h = h; sct_rt[i].use = 0; }
    return r;
}
static void sct_close(int why)
{
    if (!sct_srt) return;
    int w, h;
    sct_wh(sct_srt, &w, &h);
    int k = 0;
    while (k < sct_ncnt && !(sct_cnt[k].w == w && sct_cnt[k].h == h && sct_cnt[k].why == why)) k++;
    if (k == sct_ncnt && sct_ncnt < 64) { sct_cnt[k].w = w; sct_cnt[k].h = h; sct_cnt[k].why = why; sct_ncnt++; }
    if (k < 64) { sct_cnt[k].n++; sct_cnt[k].draws += (uint64_t)sct_sdraws; }
    if (sct_win()) fprintf(sct_f, "E %llu %s %dx%d why=%s draws=%d\n", (unsigned long long)sct_scene, sct_name(sct_srt), w, h,
                           sr_name[why], sct_sdraws);
    sct_srt = NULL; sct_szb = NULL; sct_sdraws = 0;
    sct_ep++;
}
static void sct_finish(int why)
{
    if (sct_srt) sct_close(why);
    else { sct_finish_noscene++; sct_ep++; }
    sct_epdone = sct_ep - 1;
}
static void sct_open(BeRt *r, BeZb *z)
{
    if (sct_srt == r && (!z || z == sct_szb)) return;
    if (sct_srt == r) GSP_ADD(scene_depth, 1);     /* (--gsprog: the scenes its draws opened) */
    else GSP_ADD(scenes, 1);
    sct_close(sct_srt == r ? SR_DEPTH : SR_SWITCH);
    sct_srt = r; sct_szb = z;
    sct_scene++;
}
static void sct_key(const void *k) { sct_kp = (const Key *)k; }
static void sct_vbox(const BeDraw *d, const void *v, int nv)   /* (intro debug: a self-sampling draw's drawn / sampled boxes) */
{
    sct_init();
    if (!sct_on || !sct_win() || !d->rt || d->tex_rt != d->rt || !v || nv <= 0) return;
    const Vtx *q = (const Vtx *)v;
    int fst = d->mode[2] > 0.5f;
    float db[4] = {1e9f, 1e9f, -1e9f, -1e9f}, sb[4] = {1e9f, 1e9f, -1e9f, -1e9f}, dd[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    for (int i = 0; i < nv; i++) {
        float w = d->fog == 3 || !(q[i].w > 0.0f) ? 1.0f : q[i].w, x = q[i].x / w, y = q[i].y / w, sx, sy;
        if (fst) { sx = q[i].s / w + d->toff[0]; sy = q[i].t / w + d->toff[1]; }
        else { sx = q[i].s / q[i].q * d->tsize[0] + d->toff[0]; sy = q[i].t / q[i].q * d->tsize[1] + d->toff[1]; }
        if (x < db[0]) db[0] = x; if (y < db[1]) db[1] = y; if (x > db[2]) db[2] = x; if (y > db[3]) db[3] = y;
        if (sx < sb[0]) sb[0] = sx; if (sy < sb[1]) sb[1] = sy; if (sx > sb[2]) sb[2] = sx; if (sy > sb[3]) sb[3] = sy;
        if (sx - x < dd[0]) dd[0] = sx - x; if (sy - y < dd[1]) dd[1] = sy - y;
        if (sx - x > dd[2]) dd[2] = sx - x; if (sy - y > dd[3]) dd[3] = sy - y;
    }
    fprintf(sct_f, "SV dx %.3f..%.3f dy %.3f..%.3f", dd[0], dd[2], dd[1], dd[3]);   /* (lane DREAD: per vertex sampled - drawn) */
    for (int i = 0; i < nv && i < 6; i++) {
        float w = d->fog == 3 || !(q[i].w > 0.0f) ? 1.0f : q[i].w;
        fprintf(sct_f, " [%.2f,%.2f s%.2f,%.2f q%.4f]", q[i].x / w, q[i].y / w,
                fst ? q[i].s / w + d->toff[0] : q[i].s / q[i].q * d->tsize[0] + d->toff[0],
                fst ? q[i].t / w + d->toff[1] : q[i].t / q[i].q * d->tsize[1] + d->toff[1], q[i].q);
    }
    fprintf(sct_f, "\n");
    fprintf(sct_f, "S fst=%d nv=%d drawn %.1f,%.1f-%.1f,%.1f sampled %.1f,%.1f-%.1f,%.1f tsize %.0f %.0f toff %.1f %.1f q0 %.4f w0 %.4f\n",
            fst, nv, db[0], db[1], db[2], db[3], sb[0], sb[1], sb[2], sb[3], d->tsize[0], d->tsize[1], d->toff[0], d->toff[1], q[0].q, q[0].w);
}
static void sct_draw(const BeDraw *d, int native, int nv)
{
    sct_init();
    if (d->rt && d->tex_rt == d->rt) sc_cnt++;
    if (!sct_on || !d->rt || sct_skip) { sct_kp = NULL; sct_box_ok = 0; sct_skip = 0; return; }
    if (d->tex_rt == d->rt) sct_finish(SR_SELF);   /* self_copy: a wait, then the copy */
    sct_open(d->rt, d->zb);
    sct_rt[sct_ix(d->rt)].use = sct_ep;
    if (d->tex_rt) sct_rt[sct_ix(d->tex_rt)].use = sct_ep;
    sct_sdraws++;
    if (sct_win()) {
        int b0 = d->sx, b1 = d->sy, b2 = d->sx + d->sw - 1, b3 = d->sy + d->sh - 1;
        if (sct_box_ok) { b0 = sct_box[0]; b1 = sct_box[1]; b2 = sct_box[2]; b3 = sct_box[3]; }
        char tex[96] = "-";
        if (d->tex_rt) {
            int tw = (int)d->tsize[0], th = (int)d->tsize[1];
            snprintf(tex, sizeof tex, "rt:%s+%d,%d:%dx%d", sct_name(d->tex_rt), (int)d->toff[0], (int)d->toff[1], tw, th);
        } else if (d->tex && sct_kp) {
            uint64_t t0 = sct_kp->tex0;
            snprintf(tex, sizeof tex, "mem:%04x.%u.%u:%dx%d%s", (unsigned)(t0 & 0x3FFF), (unsigned)((t0 >> 14) & 63),
                     (unsigned)((t0 >> 20) & 63), 1 << ((t0 >> 26) & 15), 1 << ((t0 >> 30) & 15), d->palon > 0.5f ? ":pal" : "");
        } else if (d->tex) snprintf(tex, sizeof tex, "up");
        fprintf(sct_f, "D %llu %s %s z=", (unsigned long long)sct_scene, sct_kind, sct_name(d->rt));
        if (d->zb && sct_kp) fprintf(sct_f, "%03x", (unsigned)(sct_kp->zbuf & 511));
        else fprintf(sct_f, "%s", d->zb ? "?" : "-");
        fprintf(sct_f, " dt=%d zw=%d prog=%llx tex=%s box=%d,%d,%d,%d n=%d bl=%d", d->depth, d->zwrite,
                (unsigned long long)(sct_kp ? ff12_cur_prog : 0), tex, b0, b1, b2, b3, nv, d->blend);
        if (sct_kp)
            fprintf(sct_f, " alpha=%llx test=%llx fbmsk=%08x fba=%d tex0=%llx clamp=%llx",
                    (unsigned long long)sct_kp->alpha, (unsigned long long)sct_kp->test,
                    (unsigned)(sct_kp->frame >> 32), (int)(sct_kp->fba & 1), (unsigned long long)sct_kp->tex0,
                    (unsigned long long)sct_kp->clamp);
        else fprintf(sct_f, " cmask=%d", d->cmask);
        fprintf(sct_f, "%s\n", native ? " native" : "");
    }
    sct_kp = NULL; sct_box_ok = 0; sct_kind = "?";
}
static void sct_rt_write(BeRt *r, int x, int y, int w, int h)
{
    sct_init();
    if (!sct_on) return;
    if ((w & 7) == 0 && ff12_gpu_rtsync != 2) {   /* GXM: drawn into the target from vertex memory */
        sct_open(r, NULL);
        sct_rt[sct_ix(r)].use = sct_ep;
        sct_sdraws++;
        if (sct_win()) fprintf(sct_f, "W %llu %s %d,%d,%d,%d\n", (unsigned long long)sct_scene, sct_name(r), x, y, w, h);
    } else if (sct_rt[sct_ix(r)].use > sct_epdone) sct_finish(SR_RTWRITE);
}
static void sct_rt_read(BeRt *r, int x, int y, int w, int h)
{
    sct_init();
    if (!sct_on) return;
    int busy = sct_rt[sct_ix(r)].use > sct_epdone;
    if (busy) sct_finish(SR_RTREAD);
    if (sct_win()) fprintf(sct_f, "R %s %d,%d,%d,%d why=%s key=%llx%s\n", sct_name(r), x, y, w, h, rb_why,
                           (unsigned long long)rb_key, busy ? " wait" : "");
}
static void sct_rt_free(BeRt *r)
{
    sct_init();
    if (!sct_on || !r) return;
    if (sct_srt == r) sct_close(SR_FREE);
    int i = sct_ix(r);
    if (sct_win()) fprintf(sct_f, "X free %s\n", sct_name(r));
    sct_rt[i].p = (BeRt *)(uintptr_t)1;            /* the slot is dead (the pointer may come back) */
}
static void sct_frame(void)
{
    sct_init();
    if (!sct_on) return;
    if (sct_win()) fprintf(sct_f, "F %llu\n", (unsigned long long)hle_frame);
    if ((int)(hle_frame & 1) == sct_parity) {     /* the Vita's present (hle_pack_display_tex) every 2nd vblank */
        uint64_t pm = hle_mem_read(NULL, 0x12000000u, 8);
        uint64_t df = hle_mem_read(NULL, (pm & 2) ? 0x12000090u : 0x12000070u, 8);
        ff12_gpu_flush();
        Rt *r = display_rt(df, RT_H);
        if (r) {
            if (sct_srt == r->be) sct_close(SR_PRESENT);
            sct_rt[sct_ix(r->be)].use = sct_ep;
            if (sct_win()) fprintf(sct_f, "P %s\n", sct_name(r->be));
        }
    }
    static uint64_t last;
    if (hle_frame - last >= b1a_iv(300)) {
        last = hle_frame;
        for (int k = 0; k < sct_ncnt; k++) {
            if (!sct_cnt[k].n) continue;
            LOG("SCENEMODEL f%llu: %4dx%-4d %-14s %6llu scenes %7llu draws\n", (unsigned long long)hle_frame, sct_cnt[k].w,
                sct_cnt[k].h, sr_name[sct_cnt[k].why], (unsigned long long)sct_cnt[k].n, (unsigned long long)sct_cnt[k].draws);
            sct_cnt[k].n = sct_cnt[k].draws = 0;
        }
        LOG("SCENEMODEL f%llu: waits with no open scene %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)sct_finish_noscene);
        sct_finish_noscene = 0;
        if (sct_f) fflush(sct_f);
    }
}
/* debug (host): a note line in the scene trace (FF12_SCENETRACE), in GS order: "N <text>" */
void ff12_gpu_sct_note(const char *s)
{
    sct_init();
    if (sct_on && sct_win()) fprintf(sct_f, "N %s\n", s);
}
#endif

#ifndef HLE_VITA
/* debug (host): GS memory as the CPU side would find it if every page a render target drew were read back now (the
   target's pixels, but the blocks and pixels memory holds current - page_mblk, page_pxm - memory's), for a dump
   (pack_main.c, FF12_GSMEM_EFF=1 with FF12_GS_PPM). Nothing of the model's state changes: ff12_gpu_mem_eff_begin
   returns memory as it was, ff12_gpu_mem_eff_end puts it back. Two builds whose targets own different pages compare
   equal when the GS memory they stand for is. */
extern uint32_t *gs_mem;
void *ff12_gpu_mem_eff_begin(void)
{ MK_SYNC();
    if (!ff12_gpu_on || !gs_mem) return NULL;
    fr_cur = FR_OTHER;
    ff12_gpu_flush();                              /* (the queued batch drawn: --lazyup may hold one past a transfer) */
    uint32_t *save = malloc((size_t)4 << 20);
    if (!save) return NULL;
    memcpy(save, gs_mem, (size_t)4 << 20);
    static uint32_t px[64 * 64];
    static uint8_t a80[256];
    if (!a80[255]) for (int a = 0; a < 256; a++) a80[a] = (uint8_t)((a * 128 + 127) / 255);
    for (int k = 0; k < nrt; k++) {
        Rt *r = &rts[k];
        if (!r->be) continue;
        int pw, ph, me = k + 1;
        rt_page_dims(r, &pw, &ph);
        RT_FOR_PAGES(r, p, x0, y0, pw, ph) {
            if (page_rt[p] != me) continue;
            be_rt_read(r->be, x0, y0, pw, ph, px);
            if (rt_is16(r)) {
                for (int y = 0; y < ph; y++)
                    for (int x = 0; x < pw; x++) {
                        uint32_t c = px[y * pw + x], a = ((c >> 24) * 128 + 127) / 255;
                        gs_wr_pix(r->psm, r->fbp * 32, r->fbw, x0 + x, y0 + y, ((c & 0xFF) >> 3) | (((c >> 11) & 31) << 5) |
                                  (((c >> 19) & 31) << 10) | (a >= 0x40 ? 0x8000u : 0u));
                    }
            } else {
                gs_put_rect32(r->fbp * 32, r->fbw, x0, y0, pw, ph, px, pw, page_mblk[p], a80);
                uint32_t keepb = page_pblk[p] & ~page_mblk[p];
                if (keepb && page_pxm[p])
                    for (int ly = 0; ly < 32; ly++)
                        for (int lx = 0; lx < 64; lx++)
                            if ((keepb >> blk32[ly >> 3][lx >> 3] & 1) && pxm_get(p, lx, ly)) {
                                /* (memory's value: from the saved copy, read through a scratch swap of gs_mem) */
                                uint32_t *cur = gs_mem;
                                gs_mem = save;
                                uint32_t v = gs_rd_pix(CT32, r->fbp * 32, r->fbw, x0 + lx, y0 + ly);
                                gs_mem = cur;
                                gs_wr_pix(CT32, r->fbp * 32, r->fbw, x0 + lx, y0 + ly, v);
                            }
            }
        }
    }
    return save;
}
void ff12_gpu_mem_eff_end(void *save)
{
    if (!save) return;
    memcpy(gs_mem, save, (size_t)4 << 20);
    free(save);
}
#endif
