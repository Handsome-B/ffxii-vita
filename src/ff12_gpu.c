/* ff12_gpu.c - the GPU back-end of the GS model: OpenGL ES 2 (vitaGL on the Vita, EGL + Mesa on the host). See
 * ff12_gpu.h for the ownership of GS memory pages.
 *
 * Render targets: one RGBA8 texture + framebuffer object per FRAME base page (width FBW * 64, height 512), GS (x, y)
 * at texel (x, y); depth: one renderbuffer per ZBUF base page, attached when a draw uses it. Colour channels are stored
 * as the GS's 0..255; alpha in the "alpha / 128" domain (0x80 = 1.0, larger values clamp) so that GL's blend factors
 * read it directly - decoded textures carry their alpha as 0..255 and a uniform tells the shader which it is.
 * Primitives are batched by GS state (a key of the registers that matter) and flushed on a change of state.
 * Textures: decoded on the CPU from GS memory (CLUT and TEXA applied) into a cache keyed by TEX0 + CLUT version and
 * checked against the version stamps of the pages they cover; a CT32 texture that is a render target is bound
 * directly. The GS texture functions, the alpha test and the coordinate wrap run in the fragment shader. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef HLE_VITA
#include <vitaGL.h>
#else
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#endif
#include "hle.h"
#include "hle_prof.h"
#include "ff12_gpu.h"

int ff12_gpu_on;
int ff12_gpu_rtsync = 1, ff12_gpu_disable;

uint32_t gs_rd_pix(int psm, uint32_t bp, uint32_t bw, int x, int y);
void gs_decode_rgba(int psm, uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, uint64_t ta, uint32_t *out,
                    int stride);
void gs_decode_index(int psm, uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, uint8_t *out, int stride);
void gs_clut_rgba(int psm, uint64_t ta, uint32_t *out);
void gs_wr_pix(int psm, uint32_t bp, uint32_t bw, int x, int y, uint32_t v);
extern uint32_t gs_clut_ver;

enum { CT32 = 0, CT24 = 1, CT16 = 2, CT16S = 10, T8 = 19, T4 = 20, T8H = 27, T4HL = 36, T4HH = 44,
       Z32 = 48, Z24 = 49, Z16 = 50, Z16S = 58 };

/* ------------------------------------------------------------------ pages: ownership and versions */
static uint32_t page_ver[512];                     /* stamp of the last CPU-side write */
static int16_t page_rt[512];                       /* render target (index + 1) whose drawing memory lacks; 0 = none */
static uint32_t stamp;
/* cost counters (FF12_GPU_STATS / the periodic log): read-backs, render-target uploads, texture decodes */
static const char *rb_why = "?";                  /* who asked for the read-back in progress */
static uint64_t rb_by[4];                          /* read-backs by reason: upload, texture, CLUT, other */
static uint64_t cnt_readback, px_readback, cnt_rtup, px_rtup, cnt_texdec, px_texdec, cnt_texhit, cnt_flush;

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
   next page of each row) */
static void for_pages(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, void (*fn)(int))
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

/* ------------------------------------------------------------------ texture cache entries */
#define MAX_TEX 192
typedef struct {
    uint64_t tex0;                                 /* TBP TBW PSM TW TH */
    uint64_t texa;
    uint32_t clut_ver, stamp, used;
    GLuint tex;
    int idx;                                       /* a CLUT format: 8-bit indices (the palette is a texture) */
    int direct;                                    /* valid before the transfer in progress: it updates it directly */
} Tex;
static uint64_t cnt_direct, px_direct;
/* debug histograms: decoded pixels by texture layout, uploaded pixels by transfer layout (top entries logged) */
typedef struct { uint64_t key, px, n; } Hist;
static Hist hdec[64], hup[64];
static void hist_add(Hist *h, uint64_t key, uint64_t px)
{
    int k = 0;
    while (k < 64 && h[k].n && h[k].key != key) k++;
    if (k == 64) return;
    h[k].key = key; h[k].px += px; h[k].n++;
}
static Tex texs[MAX_TEX];
static int ntex;

/* ------------------------------------------------------------------ render targets */
#define MAX_RT 32
#define RT_H 512
typedef struct {
    uint32_t fbp, fbw;                             /* base page, width in 64-pixel units */
    int psm, w, h;
    GLuint tex, fbo;
    uint32_t synced;                               /* stamp of the memory contents last uploaded into it */
    uint32_t used;
} Rt;
static Rt rts[MAX_RT];
static int nrt;
static uint32_t use_clock;
typedef struct { uint32_t zbp; int w, h; GLuint rb; } Zb;
static Zb zbs[16];
static int nzb;

static void rt_pages(const Rt *r, void (*fn)(int)) { for_pages(r->fbp * 32, r->fbw, r->psm, 0, 0, r->w, r->h, fn); }

static uint32_t max_ver_acc;
static void acc_max_ver(int p) { if (page_ver[p] > max_ver_acc) max_ver_acc = page_ver[p]; }

/* the pages of a render target, one rectangle each (the targets' widths are whole pages) */
static int rt_page_dims(const Rt *r, int *pw, int *ph) { psm_page(r->psm, pw, ph); return 0; }
#define RT_FOR_PAGES(r, p, px0, py0, pw, ph)                                                                          \
    for (int py0 = 0; py0 < (r)->h; py0 += (ph))                                                                      \
        for (int px0 = 0, p = (int)(((r)->fbp + (uint32_t)(py0 / (ph)) * (r)->fbw) & 511); px0 < (r)->w;            \
             px0 += (pw), p = (p + 1) & 511)

static int rt_is16(const Rt *r) { return r->psm == CT16 || r->psm == CT16S; }

static void rt_blit(Rt *r, int x0, int y0, int w, int h, const uint32_t *px);
/* GS memory -> render target texture: the pages memory wrote after the last sync (all of them when `all`) */
static void rt_upload(Rt *r, int all)
{
    PZ_SCOPE(gpurtup);
    int pw, ph;
    rt_page_dims(r, &pw, &ph);
    uint32_t *px = malloc((size_t)pw * ph * 4);
    if (!px) return;
    int direct = 0;                                /* methods 1 / 2: the texture written, then attached again */
    RT_FOR_PAGES(r, p, x0, y0, pw, ph) {
        if (!all && (page_rt[p] || page_ver[p] <= r->synced)) continue;
        gs_need_why = 2;
        gs_mem_need(r->fbp * 32, r->fbw, rt_is16(r) ? r->psm : CT32, x0, y0, pw, ph);
        gs_need_why = 0;
        for (int y = 0; y < ph; y++)
            for (int x = 0; x < pw; x++) {
                uint32_t c = gs_rd_pix(rt_is16(r) ? r->psm : CT32, r->fbp * 32, r->fbw, x0 + x, y0 + y), a;
                if (rt_is16(r)) {
                    a = (c & 0x8000) ? 0x80 : 0;
                    c = ((c & 31) << 3) | (((c >> 5) & 31) << 11) | (((c >> 10) & 31) << 19);
                } else a = c >> 24;
                a = a >= 0x80 ? 255 : a * 255 / 128;   /* the alpha / 128 domain */
                px[y * pw + x] = (c & 0xFFFFFFu) | (a << 24);
            }
        if (ff12_gpu_rtsync == 0) rt_blit(r, x0, y0, pw, ph, px);   /* drawn in through a scratch texture */
        else {
            if (!direct && ff12_gpu_rtsync == 1) glFinish();   /* the GPU's drawing into it is complete */
            if (!direct) glBindTexture(GL_TEXTURE_2D, r->tex);
            direct = 1;
            glTexSubImage2D(GL_TEXTURE_2D, 0, x0, y0, pw, ph, GL_RGBA, GL_UNSIGNED_BYTE, px);
        }
        cnt_rtup++; px_rtup += (uint64_t)pw * ph;
    }
    free(px);
    if (direct) {                                  /* vitaGL may have given the texture new storage */
        glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, r->tex, 0);
    }
    r->synced = stamp;
}

static Rt *rt_find(uint32_t fbp, uint32_t fbw, int psm, int create)
{
    for (int k = 0; k < nrt; k++)
        if (rts[k].fbp == fbp && rts[k].fbw == fbw) { rts[k].used = ++use_clock; return &rts[k]; }
    if (!create) return NULL;
    Rt *r;
    if (nrt < MAX_RT) r = &rts[nrt++];
    else {                                         /* the least recently used one */
        r = &rts[0];
        for (int k = 1; k < MAX_RT; k++) if (rts[k].used < r->used) r = &rts[k];
        glDeleteFramebuffers(1, &r->fbo);
        glDeleteTextures(1, &r->tex);
    }
    memset(r, 0, sizeof *r);
    r->fbp = fbp; r->fbw = fbw; r->psm = psm; r->w = (int)(fbw ? fbw : 1) * 64; r->h = RT_H;
    glGenTextures(1, &r->tex);
    glBindTexture(GL_TEXTURE_2D, r->tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, r->w, r->h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenFramebuffers(1, &r->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, r->tex, 0);
    rt_upload(r, 1);                               /* starts as what GS memory holds there */
    r->used = ++use_clock;
    LOG("GPU: render target %d: page %03x, %dx%d, psm %d\n", (int)(r - rts), fbp, r->w, r->h, psm);
    return r;
}

static GLuint zb_get(uint32_t zbp, int w, int h)
{
    for (int k = 0; k < nzb; k++)
        if (zbs[k].zbp == zbp && zbs[k].w == w && zbs[k].h == h) return zbs[k].rb;
    if (nzb == 16) return 0;
    Zb *z = &zbs[nzb++];
    z->zbp = zbp; z->w = w; z->h = h;
    glGenRenderbuffers(1, &z->rb);
    glBindRenderbuffer(GL_RENDERBUFFER, z->rb);
#if defined(GL_DEPTH_COMPONENT24_OES)
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24_OES, w, h);
#elif defined(GL_DEPTH_COMPONENT24)
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
#else
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, w, h);
#endif
    return z->rb;
}

/* render target -> GS memory: the pages it drew that memory lacks (the CPU side is about to read them). The target
   first takes the pages memory has newer, so that afterwards both agree everywhere. */
static uint8_t want[512];                          /* pages a read-back is for */
static void rt_readback(Rt *r)
{
    PZ_SCOPE(gpurb);
    ff12_gpu_flush();
    rt_upload(r, 0);
    int pw, ph, me = (int)(r - rts) + 1;
    rt_page_dims(r, &pw, &ph);
    /* one glReadPixels for the rectangle of the wanted pages (each read waits for the GPU to finish) */
    int bx0 = 1 << 30, by0 = 1 << 30, bx1 = -1, by1 = -1;
    RT_FOR_PAGES(r, p, x0, y0, pw, ph) {
        if (page_rt[p] != me || !want[p]) continue;
        if (x0 < bx0) bx0 = x0;
        if (y0 < by0) by0 = y0;
        if (x0 + pw > bx1) bx1 = x0 + pw;
        if (y0 + ph > by1) by1 = y0 + ph;
    }
    if (bx1 < 0) { stamp++; r->synced = stamp; return; }
    uint32_t *big = malloc((size_t)(bx1 - bx0) * (by1 - by0) * 4), *px = malloc((size_t)pw * ph * 4);
    if (!big || !px) { free(big); free(px); return; }
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glReadPixels(bx0, by0, bx1 - bx0, by1 - by0, GL_RGBA, GL_UNSIGNED_BYTE, big);
    RT_FOR_PAGES(r, p, x0, y0, pw, ph) {
        if (page_rt[p] != me || !want[p]) continue;
        for (int y = 0; y < ph; y++)
            memcpy(px + (size_t)y * pw, big + (size_t)(y0 - by0 + y) * (bx1 - bx0) + (x0 - bx0), (size_t)pw * 4);
        cnt_readback++; px_readback += (uint64_t)pw * ph;
        rb_by[rb_why[0] == 'u' ? 0 : rb_why[0] == 't' ? 1 : rb_why[0] == 'c' ? 2 : 3]++;
        {
            static int shown;
            if (shown < 12) { shown++; LOG("GPU read-back (%s): RT page %03x, page %03x\n", rb_why, r->fbp, p); }
        }
        for (int y = 0; y < ph; y++)
            for (int x = 0; x < pw; x++) {
                uint32_t c = px[y * pw + x], a = ((c >> 24) * 128 + 127) / 255;   /* back to 0..0x80 */
                if (rt_is16(r))
                    gs_wr_pix(r->psm, r->fbp * 32, r->fbw, x0 + x, y0 + y, ((c & 0xFF) >> 3) | (((c >> 11) & 31) << 5) |
                              (((c >> 19) & 31) << 10) | (a >= 0x40 ? 0x8000u : 0u));
                else gs_wr_pix(CT32, r->fbp * 32, r->fbw, x0 + x, y0 + y, (c & 0xFFFFFFu) | (a << 24));
            }
        page_rt[p] = 0;
        page_ver[p] = stamp + 1;                   /* memory changed there: textures decoded from it redo */
    }
    free(px);
    free(big);
    stamp++;
    r->synced = stamp;                             /* it had memory's newer pages already (rt_upload above) */
}

static Rt *cur_rt_for_pages;
static void mark_gpu(int p) { page_rt[p] = (int16_t)(cur_rt_for_pages - rts + 1); }
static void mark_mem(int p) { page_rt[p] = 0; page_ver[p] = stamp; }
static int dirty_rt_acc;
static void find_dirty(int p) { if (page_rt[p] && !dirty_rt_acc) dirty_rt_acc = page_rt[p]; }
static void set_want(int p) { want[p] = 1; }
static void clear_rt_pages(int p) { if (page_rt[p] == dirty_rt_acc) page_rt[p] = 0; }
static void bump_ver(int p) { page_ver[p] = stamp; }

void ff12_gpu_mem_written(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (!ff12_gpu_on) return;
    /* pages the GPU drew that the write covers only in part (a CLUT, a small texture next to a frame buffer) come
       back to memory first, since memory then owns the whole page; pages it overwrites entirely need nothing */
    ff12_gpu_flush();
    if (w > 0 && h > 0) {
        int pw, ph;
        psm_page(psm, &pw, &ph);
        uint32_t bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
        int aligned = (bp & 31) == 0, any = 0;
        memset(want, 0, sizeof want);
        for (int py = y / ph; py <= (y + h - 1) / ph; py++)
            for (int px = x / pw; px <= (x + w - 1) / pw + !aligned; px++) {
                int p = (int)(((bp >> 5) + (uint32_t)py * bwp + (uint32_t)px) & 511);
                int full = aligned && x <= px * pw && x + w >= (px + 1) * pw && y <= py * ph && y + h >= (py + 1) * ph;
                if (page_rt[p] && !full) { want[p] = 1; any = 1; }
            }
        if (any) {
            rb_why = "upload";
            for (int guard = 0; guard < MAX_RT; guard++) {
                int rt = 0;
                for (int p = 0; p < 512 && !rt; p++) if (want[p] && page_rt[p]) rt = page_rt[p];
                if (!rt) break;
                rt_readback(&rts[rt - 1]);
            }
            rb_why = "?";
        }
    }
    hist_add(hup, (uint64_t)bp | ((uint64_t)bw << 14) | ((uint64_t)psm << 20) | ((uint64_t)w << 32) | ((uint64_t)h << 44),
             (uint64_t)w * h);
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
    }
    stamp++;
    for_pages(bp, bw, psm, x, y, w, h, mark_mem);
}

void ff12_gpu_image(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, const uint8_t *data)
{
    PZ_SCOPE(gpuimg);
    if (!ff12_gpu_on) return;
    for (int k = 0; k < ntex; k++) {
        Tex *e = &texs[k];
        if (!e->direct) continue;
        e->direct = 0;
        int tw = 1 << ((e->tex0 >> 26) & 15), th = 1 << ((e->tex0 >> 30) & 15);
        if (tw > 1024) tw = 1024;
        if (th > 1024) th = 1024;
        int cw = x + w > tw ? tw - x : w, ch = y + h > th ? th - y : h;
        if (cw <= 0 || ch <= 0) continue;
        glBindTexture(GL_TEXTURE_2D, e->tex);
        if (psm == CT32 && cw == w) {
            glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, cw, ch, GL_RGBA, GL_UNSIGNED_BYTE, data);
        } else if (psm == T8 && e->idx && cw == w) {
            glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, cw, ch, GL_LUMINANCE, GL_UNSIGNED_BYTE, data);
        } else if (psm == T4 && e->idx) {          /* two pixels a byte, the first in the low nibble */
            uint8_t *b = malloc((size_t)cw * ch);
            if (!b) continue;
            for (int yy = 0; yy < ch; yy++)
                for (int xx = 0; xx < cw; xx++) {
                    size_t i = (size_t)yy * w + xx;
                    b[(size_t)yy * cw + xx] = (uint8_t)((data[i >> 1] >> ((i & 1) * 4)) & 15);
                }
            glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, cw, ch, GL_LUMINANCE, GL_UNSIGNED_BYTE, b);
            free(b);
        } else continue;                           /* clipped rows of a wider transfer: decoded the usual way */
        e->stamp = stamp;
        cnt_direct++;
        px_direct += (uint64_t)cw * ch;
    }
}

void ff12_gpu_mem_read(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (!ff12_gpu_on) return;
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
    if (psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH) c = gs_clut[c & 255];
    else if (psm == CT16 || psm == CT16S) c |= 0x80000000u;
    else if (psm == CT24) c = (c & 0xFFFFFFu) | ((uint32_t)(ta & 255) << 24);
    if (c & 0x80000000u && psm != CT32 && (c & 0x7FFF0000u) == 0) {      /* a 16-bit texel (or 16-bit CLUT entry) */
        uint32_t p = c & 0xFFFF;
        uint32_t a = (p & 0x8000) ? (uint32_t)((ta >> 32) & 255) : (uint32_t)(ta & 255);
        c = ((p & 31) << 3) | (((p >> 5) & 31) << 11) | (((p >> 10) & 31) << 19) | (a << 24);
    }
    return c;
}

static GLuint tex_get(uint64_t t0, uint64_t texa, int *tw_out, int *th_out)
{
    PZ_SCOPE(gputex);
    int psm = (int)((t0 >> 20) & 63), tw = 1 << ((t0 >> 26) & 15), th = 1 << ((t0 >> 30) & 15);
    uint32_t tbp = (uint32_t)(t0 & 0x3FFF), tbw = (uint32_t)((t0 >> 14) & 63);
    if (tw > 1024) tw = 1024;
    if (th > 1024) th = 1024;
    *tw_out = tw; *th_out = th;
    int clutted = psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH;
    uint64_t key = t0 & 0x3FFFFFFFFull;          /* TBP TBW PSM TW TH; a CLUT format's palette is a texture of its own */
    uint64_t kta = (psm == CT24 || psm == CT16 || psm == CT16S) ? texa : 0;
    uint32_t cv = 0;
    rb_why = "texture";
    {   /* debug: the textures that make read-backs (first 24 distinct TEX0 values) */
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
    ff12_gpu_mem_read(tbp, tbw, psm, 0, 0, tw, th);  /* the GPU drew there: memory first */
    rb_why = "?";
    max_ver_acc = 0;
    for_pages(tbp, tbw, psm, 0, 0, tw, th, acc_max_ver);
    Tex *e = NULL;
    for (int k = 0; k < ntex; k++)
        if (texs[k].tex0 == key && texs[k].texa == kta && texs[k].clut_ver == cv) { e = &texs[k]; break; }
    if (e && e->stamp >= max_ver_acc) { e->used = ++use_clock; cnt_texhit++; return e->tex; }
    ff12_gpu_flush();                              /* the texture object changes: queued draws first */
    gs_need_why = 1;
    gs_mem_need(tbp, tbw, psm, 0, 0, tw, th);      /* pending transfers there go into memory now */
    gs_need_why = 0;
    if (e && (tbp & 31) == 0) {                    /* known texture, page-aligned: only the pages that changed */
        int pw, ph;
        psm_page(psm, &pw, &ph);
        uint32_t bwp = (psm == T8 || psm == T4) ? (tbw >> 1 ? tbw >> 1 : 1) : (tbw ? tbw : 1);
        uint32_t *px = malloc((size_t)pw * ph * 4);
        if (px) {
            glBindTexture(GL_TEXTURE_2D, e->tex);
            for (int py = 0; py * ph < th; py++)
                for (int qx = 0; qx * pw < tw; qx++) {
                    int p = (int)(((tbp >> 5) + (uint32_t)py * bwp + (uint32_t)qx) & 511);
                    if (page_ver[p] <= e->stamp) continue;
                    int rw = pw < tw - qx * pw ? pw : tw - qx * pw, rh = ph < th - py * ph ? ph : th - py * ph;
                    if (e->idx) {
                        gs_decode_index(psm, tbp, tbw, qx * pw, py * ph, rw, rh, (uint8_t *)px, rw);
                        glTexSubImage2D(GL_TEXTURE_2D, 0, qx * pw, py * ph, rw, rh, GL_LUMINANCE, GL_UNSIGNED_BYTE, px);
                    } else {
                        gs_decode_rgba(psm, tbp, tbw, qx * pw, py * ph, rw, rh, texa, px, rw);
                        glTexSubImage2D(GL_TEXTURE_2D, 0, qx * pw, py * ph, rw, rh, GL_RGBA, GL_UNSIGNED_BYTE, px);
                    }
                    cnt_texdec++; px_texdec += (uint64_t)rw * rh;
                    hist_add(hdec, (t0 & 0x3FFFFFFFFull) | (1ull << 63), (uint64_t)rw * rh);
                }
            free(px);
            e->stamp = stamp;
            e->used = ++use_clock;
            return e->tex;
        }
    }
    cnt_texdec++; px_texdec += (uint64_t)tw * th;
    hist_add(hdec, t0 & 0x3FFFFFFFFull, (uint64_t)tw * th);
    if (!e) {
        if (ntex < MAX_TEX) e = &texs[ntex++];
        else {
            e = &texs[0];
            for (int k = 1; k < MAX_TEX; k++) if (texs[k].used < e->used) e = &texs[k];
            glDeleteTextures(1, &e->tex);
        }
        memset(e, 0, sizeof *e);
        glGenTextures(1, &e->tex);
        glBindTexture(GL_TEXTURE_2D, e->tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    e->tex0 = key; e->texa = kta; e->clut_ver = cv; e->stamp = stamp; e->used = ++use_clock; e->idx = clutted;
    uint32_t *px = malloc((size_t)tw * th * 4);
    if (px) {
        glBindTexture(GL_TEXTURE_2D, e->tex);
        if (clutted) {
            gs_decode_index(psm, tbp, tbw, 0, 0, tw, th, (uint8_t *)px, tw);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, tw, th, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, px);
        } else {
            gs_decode_rgba(psm, tbp, tbw, 0, 0, tw, th, texa, px, tw);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, tw, th, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
        }
        free(px);
    }
    return e->tex;
}

/* a CT32 / CT24 texture that lies in a render target's area with its width: that target's texture and the offset */
static Rt *tex_from_rt(uint64_t t0, int *offx, int *offy)
{
    int psm = (int)((t0 >> 20) & 63);
    uint32_t tbp = (uint32_t)(t0 & 0x3FFF), tbw = (uint32_t)((t0 >> 14) & 63);
    if ((psm != CT32 && psm != CT24) || (tbp & 31)) return NULL;
    uint32_t pg = tbp >> 5;
    if (!page_rt[pg & 511]) return NULL;
    Rt *r = &rts[page_rt[pg & 511] - 1];
    if (r->fbw != tbw || (r->psm != CT32 && r->psm != CT24) || pg < r->fbp) return NULL;
    uint32_t rel = pg - r->fbp;
    *offx = (int)(rel % r->fbw) * 64;
    *offy = (int)(rel / r->fbw) * 32;
    if (*offy >= r->h) return NULL;
    return r;
}

/* ------------------------------------------------------------------ shaders */
static const char *vs_src =
    "attribute vec3 a_pos;\n"
    "attribute vec4 a_col;\n"
    "attribute vec3 a_stq;\n"
    "uniform vec2 u_scale;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "void main() {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  gl_Position = vec4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
static const char *fs_src =
    "#ifdef GL_ES\nprecision highp float;\n#endif\n"
    "uniform sampler2D u_tex;\n"
    "uniform vec4 u_tsize;\n"      /* tw, th (the GS texture), the bound texture's width, height */
    "uniform vec4 u_toff;\n"       /* offset x, y in the bound texture; alpha scale (255 decoded, 128 render target); TME */
    "uniform vec4 u_mode;\n"       /* TFX, TCC, FST, wrap (wms + 2 * wmt, clamp bits) */
    "uniform vec4 u_atest;\n"      /* ATE, ATST, AREF, invert */
    "uniform float u_afix;\n"      /* >= 0: the alpha written (blend C = FIX) */
    "uniform sampler2D u_pal;\n"   /* the CLUT, 256 x 1 (CLUT formats: the texture holds indices) */
    "uniform float u_palon;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "void main() {\n"
    "  vec4 c = floor(v_col);\n"
    "  if (u_toff.w > 0.5) {\n"
    "    vec2 uv = u_mode.z > 0.5 ? v_stq.xy : v_stq.xy / v_stq.z * u_tsize.xy;\n"
    "    uv = floor(uv);\n"
    "    if (mod(u_mode.w, 2.0) > 0.5) uv.x = clamp(uv.x, 0.0, u_tsize.x - 1.0); else uv.x = mod(uv.x, u_tsize.x);\n"
    "    if (u_mode.w > 1.5) uv.y = clamp(uv.y, 0.0, u_tsize.y - 1.0); else uv.y = mod(uv.y, u_tsize.y);\n"
    "    vec4 t = texture2D(u_tex, (uv + u_toff.xy + 0.5) / u_tsize.zw);\n"
    "    if (u_palon > 0.5) t = texture2D(u_pal, vec2((floor(t.r * 255.0 + 0.5) + 0.5) / 256.0, 0.5));\n"
    "    t = floor(vec4(t.rgb * 255.0, t.a * u_toff.z) + 0.5);\n"
    "    if (u_mode.x < 0.5) { c.rgb = floor(t.rgb * c.rgb / 128.0); if (u_mode.y > 0.5) c.a = floor(t.a * c.a / 128.0); }\n"
    "    else if (u_mode.x < 1.5) { c.rgb = t.rgb; if (u_mode.y > 0.5) c.a = t.a; }\n"
    "    else { c.rgb = floor(t.rgb * c.rgb / 128.0) + c.a; if (u_mode.y > 0.5) c.a = u_mode.x < 2.5 ? t.a + c.a : t.a; }\n"
    "    c = clamp(c, 0.0, 255.0);\n"
    "  }\n"
    "  if (u_atest.x > 0.5) {\n"
    "    float a = c.a, r = u_atest.z, m = u_atest.y; bool pass;\n"
    "    if (m < 0.5) pass = false; else if (m < 1.5) pass = true; else if (m < 2.5) pass = a < r;\n"
    "    else if (m < 3.5) pass = a <= r; else if (m < 4.5) pass = a == r; else if (m < 5.5) pass = a >= r;\n"
    "    else if (m < 6.5) pass = a > r; else pass = a != r;\n"
    "    if (pass == (u_atest.w > 0.5)) discard;\n"
    "  }\n"
    "  if (u_afix >= 0.0) c.a = u_afix;\n"
    "  gl_FragColor = vec4(c.rgb / 255.0, min(c.a / 128.0, 1.0));\n"
    "}\n";

#ifdef HLE_VITA
/* the Vita: the same shaders in Cg, compiled by the system's shader compiler without vitaGL's GLSL translator */
#define VS_TYPE GL_CG_VERTEX_SHADER_EXT
#define FS_TYPE GL_CG_FRAGMENT_SHADER_EXT
static const char *vs_cg =
    "void main(float3 a_pos, float4 a_col, float3 a_stq, uniform float2 u_scale,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1) {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
static const char *fs_cg =
    "float wrapc(float x, float n) { return x - n * floor(x / n); }\n"
    "float4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1, uniform sampler2D u_tex, uniform float4 u_tsize,\n"
    "            uniform float4 u_toff, uniform float4 u_mode, uniform float4 u_atest, uniform float u_afix,\n"
    "            uniform sampler2D u_pal, uniform float u_palon) : COLOR {\n"
    "  float4 c = floor(v_col);\n"
    "  if (u_toff.w > 0.5) {\n"
    "    float2 uv = v_stq.xy;\n"
    "    if (u_mode.z < 0.5) uv = v_stq.xy / v_stq.z * u_tsize.xy;\n"
    "    uv = floor(uv);\n"
    "    if (wrapc(u_mode.w, 2.0) > 0.5) uv.x = clamp(uv.x, 0.0, u_tsize.x - 1.0); else uv.x = wrapc(uv.x, u_tsize.x);\n"
    "    if (u_mode.w > 1.5) uv.y = clamp(uv.y, 0.0, u_tsize.y - 1.0); else uv.y = wrapc(uv.y, u_tsize.y);\n"
    "    float4 t = tex2D(u_tex, (uv + u_toff.xy + 0.5) / u_tsize.zw);\n"
    "    if (u_palon > 0.5) t = tex2D(u_pal, float2((floor(t.r * 255.0 + 0.5) + 0.5) / 256.0, 0.5));\n"
    "    t = floor(float4(t.rgb * 255.0, t.a * u_toff.z) + 0.5);\n"
    "    if (u_mode.x < 0.5) { c.rgb = floor(t.rgb * c.rgb / 128.0); if (u_mode.y > 0.5) c.a = floor(t.a * c.a / 128.0); }\n"
    "    else if (u_mode.x < 1.5) { c.rgb = t.rgb; if (u_mode.y > 0.5) c.a = t.a; }\n"
    "    else { c.rgb = floor(t.rgb * c.rgb / 128.0) + c.a; if (u_mode.y > 0.5) { if (u_mode.x < 2.5) c.a = t.a + c.a; else c.a = t.a; } }\n"
    "    c = clamp(c, 0.0, 255.0);\n"
    "  }\n"
    "  if (u_atest.x > 0.5) {\n"
    "    float a = c.a, r = u_atest.z, m = u_atest.y, ok = 0.0;\n"   /* not \"pass\": a Cg keyword */
    "    if (m < 0.5) ok = 0.0; else if (m < 1.5) ok = 1.0; else if (m < 2.5) ok = a < r ? 1.0 : 0.0;\n"
    "    else if (m < 3.5) ok = a <= r ? 1.0 : 0.0; else if (m < 4.5) ok = a == r ? 1.0 : 0.0;\n"
    "    else if (m < 5.5) ok = a >= r ? 1.0 : 0.0; else if (m < 6.5) ok = a > r ? 1.0 : 0.0; else ok = a != r ? 1.0 : 0.0;\n"
    "    float inv = u_atest.w > 0.5 ? 1.0 : 0.0;\n"
    "    if (ok == inv) discard;\n"
    "  }\n"
    "  if (u_afix >= 0.0) c.a = u_afix;\n"
    "  return float4(c.rgb / 255.0, min(c.a / 128.0, 1.0));\n"
    "}\n";
#else
#define VS_TYPE GL_VERTEX_SHADER
#define FS_TYPE GL_FRAGMENT_SHADER
#endif
static GLuint prog;
static GLint u_scale, u_tsize, u_toff, u_mode, u_atest, u_afix, u_tex, u_pal, u_palon, a_pos, a_col, a_stq;
static GLuint pal_tex;
static uint32_t pal_ver = ~0u;
static uint64_t pal_texa;
static int pal_psm = -1;

static GLuint compile(GLenum type, const char *src)
{
    const char *what = (type == GL_VERTEX_SHADER
#ifdef HLE_VITA
                        || type == GL_CG_VERTEX_SHADER_EXT
#endif
                        ) ? "vertex" : "fragment";
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = "";
        glGetShaderInfoLog(s, sizeof log, NULL, log);
        LOG("GPU: %s shader compile failed: %s\n", what, log);
        hle_plat_log_flush();
        return 0;
    }
    return s;
}

/* ------------------------------------------------------------------ batches */
typedef struct { float x, y, z; uint8_t c[4]; float s, t, q; } Vtx;
typedef struct {                                   /* everything a draw's look depends on */
    uint64_t frame, zbuf, test, alpha, tex0, clamp, scissor, texa, fba, pabe, colclamp;
    uint32_t prim_bits, clut_ver;                  /* TME FST ABE (+ IIP handled per vertex) */
} Key;
#define BATCH_V 6144
static Vtx bv[BATCH_V];
static int nbv;
static Key bkey;
static int bkey_ok;
static float bb_x0 = 1e9f, bb_y0 = 1e9f, bb_x1 = -1e9f, bb_y1 = -1e9f;   /* the batch's bounding box (pixels) */

int ff12_gpu_init(void)
{
    if (ff12_gpu_disable) { LOG("GPU: off (--gpu 0)\n"); return 0; }
    if (!ff12_gpu_context()) return 0;
    LOG("GPU: render-target sync method %d (--rtsync)\n", ff12_gpu_rtsync);
#ifdef HLE_VITA
    const char *vsrc = vs_cg, *fsrc = fs_cg;
#else
    const char *vsrc = vs_src, *fsrc = fs_src;
#endif
    LOG("GPU: compiling the GS shaders\n");
    hle_plat_log_flush();                          /* a crash in the shader compiler must not lose the log */
    GLuint vs = compile(VS_TYPE, vsrc), fs = compile(FS_TYPE, fsrc);
    if (!vs || !fs) {                              /* is it the compiler or the source? a trivial pair says */
#ifdef HLE_VITA
        static const char *tv = "void main(float3 p, float4 out o : POSITION) { o = float4(p, 1.0); }\n";
        static const char *tf = "float4 main() : COLOR { return float4(1.0, 0.0, 0.0, 1.0); }\n";
#else
        static const char *tv = "attribute vec3 p; void main() { gl_Position = vec4(p, 1.0); }\n";
        static const char *tf = "void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n";
#endif
        GLuint a = compile(VS_TYPE, tv), b = compile(FS_TYPE, tf);
        LOG("GPU: a trivial shader pair compiles: vertex %s, fragment %s - the GS shaders stay off (software drawing)\n",
            a ? "yes" : "NO", b ? "yes" : "NO");
        hle_plat_log_flush();
        return 0;
    }
    LOG("GPU: linking\n");
    hle_plat_log_flush();
    prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glBindAttribLocation(prog, 0, "a_pos");
    glBindAttribLocation(prog, 1, "a_col");
    glBindAttribLocation(prog, 2, "a_stq");
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] = "";
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
        LOG("GPU: shader link failed: %s\n", log);
        hle_plat_log_flush();
        return 0;
    }
    a_pos = 0; a_col = 1; a_stq = 2;
    u_scale = glGetUniformLocation(prog, "u_scale");
    u_tsize = glGetUniformLocation(prog, "u_tsize");
    u_toff = glGetUniformLocation(prog, "u_toff");
    u_mode = glGetUniformLocation(prog, "u_mode");
    u_atest = glGetUniformLocation(prog, "u_atest");
    u_afix = glGetUniformLocation(prog, "u_afix");
    u_tex = glGetUniformLocation(prog, "u_tex");
    u_pal = glGetUniformLocation(prog, "u_pal");
    u_palon = glGetUniformLocation(prog, "u_palon");
    glGenTextures(1, &pal_tex);
    glBindTexture(GL_TEXTURE_2D, pal_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    ff12_gpu_on = 1;
    LOG("GPU: back-end on (%s, %s)\n", (const char *)glGetString(GL_RENDERER), (const char *)glGetString(GL_VERSION));
    return 1;
}


/* a rectangle of RGBA (alpha in the / 128 domain) drawn into a render target through a scratch texture: vitaGL may
   give a texture new storage when it is written while a framebuffer uses it, so a target's texture is only ever drawn
   into (writing it directly made the two frame buffers drift apart on the Vita: the flickering copyright line) */
static GLuint blit_tex;
static int blit_w, blit_h;
static void rt_blit(Rt *r, int x0, int y0, int w, int h, const uint32_t *px)
{
    if (!blit_tex) {
        glGenTextures(1, &blit_tex);
        glBindTexture(GL_TEXTURE_2D, blit_tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, blit_tex);
    if (w != blit_w || h != blit_h) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
        blit_w = w; blit_h = h;
    } else glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0);
    glViewport(0, 0, r->w, r->h);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_FALSE);
    glUseProgram(prog);
    glUniform2f(u_scale, 2.0f / (float)r->w, 2.0f / (float)r->h);
    glUniform1i(u_tex, 0);
    glUniform4f(u_tsize, (float)w, (float)h, (float)w, (float)h);
    glUniform4f(u_toff, 0, 0, 128.0f, 1.0f);       /* the alpha is in the / 128 domain already */
    glUniform4f(u_mode, 1.0f, 1.0f, 1.0f, 3.0f);   /* DECAL with alpha, texel coordinates, clamp */
    glUniform4f(u_atest, 0, 0, 0, 0);
    glUniform1f(u_afix, -1.0f);
    glUniform1f(u_palon, 0.0f);
    float X0 = (float)x0, Y0 = (float)y0, X1 = (float)(x0 + w), Y1 = (float)(y0 + h), W = (float)w, H = (float)h;
    Vtx q[6] = {{X0, Y0, 0, {255, 255, 255, 128}, 0, 0, 1}, {X1, Y0, 0, {255, 255, 255, 128}, W, 0, 1},
                {X0, Y1, 0, {255, 255, 255, 128}, 0, H, 1}, {X1, Y0, 0, {255, 255, 255, 128}, W, 0, 1},
                {X1, Y1, 0, {255, 255, 255, 128}, W, H, 1}, {X0, Y1, 0, {255, 255, 255, 128}, 0, H, 1}};
    glEnableVertexAttribArray((GLuint)a_pos);
    glEnableVertexAttribArray((GLuint)a_col);
    glEnableVertexAttribArray((GLuint)a_stq);
    glVertexAttribPointer((GLuint)a_pos, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), &q[0].x);
    glVertexAttribPointer((GLuint)a_col, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Vtx), &q[0].c[0]);
    glVertexAttribPointer((GLuint)a_stq, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), &q[0].s);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

static uint64_t stat_draws, stat_batches, stat_tris;

static void blend_setup(uint64_t al)
{
    int A = (int)(al & 3), B = (int)((al >> 2) & 3), C = (int)((al >> 4) & 3), D = (int)((al >> 6) & 3);
    /* C = FIX: the shader writes FIX as its alpha (no constant blend colour in vitaGL), the factor is source alpha */
    GLenum cf = C == 1 ? GL_DST_ALPHA : GL_SRC_ALPHA;
    GLenum icf = C == 1 ? GL_ONE_MINUS_DST_ALPHA : GL_ONE_MINUS_SRC_ALPHA;
    glUniform1f(u_afix, C == 2 ? (float)((al >> 32) & 255) : -1.0f);
    GLenum eq = GL_FUNC_ADD, s = GL_ONE, d = GL_ZERO;
    if (A == 0 && B == 1 && D == 1) { s = cf; d = icf; }                   /* (Cs - Cd) * C + Cd */
    else if (A == 0 && B == 2 && D == 1) { s = cf; d = GL_ONE; }           /* Cs * C + Cd */
    else if (A == 0 && B == 2 && D == 2) { s = cf; d = GL_ZERO; }          /* Cs * C */
    else if (A == 2 && B == 0 && D == 1) { eq = GL_FUNC_REVERSE_SUBTRACT; s = cf; d = GL_ONE; }   /* Cd - Cs * C */
    else if (A == 2 && B == 1 && D == 1) { s = GL_ZERO; d = icf; }         /* Cd - Cd * C = Cd * (1 - C) */
    else if (A == 2 && B == 1 && D == 2) { s = GL_ZERO; d = GL_ZERO; }     /* -Cd * C, clamped: 0 */
    else if (A == 1 && B == 0 && D == 0) { s = icf; d = cf; }              /* (Cd - Cs) * C + Cs */
    else if (A == 1 && B == 2 && D == 0) { s = GL_ONE; d = cf; }           /* Cd * C + Cs */
    else if (A == B) { s = D == 0 ? GL_ONE : GL_ZERO; d = D == 1 ? GL_ONE : GL_ZERO; }   /* D only */
    else {
        static int warned;
        if (warned++ < 8) LOG("GPU: blend A%d B%d C%d D%d approximated as (Cs - Cd) * C + Cd\n", A, B, C, D);
        s = cf; d = icf;
    }
    glEnable(GL_BLEND);
    glBlendEquationSeparate(eq, GL_FUNC_ADD);
    glBlendFuncSeparate(s, d, GL_ONE, GL_ZERO);
}

static void draw_pass(int n, float invert)
{
    PZ_SCOPE(gpudraw);
    glUniform4f(u_atest, (bkey.test & 1) ? 1.0f : 0.0f, (float)((bkey.test >> 1) & 7), (float)((bkey.test >> 4) & 255),
                invert);
    glDrawArrays(GL_TRIANGLES, 0, n);
}

void ff12_gpu_flush(void)
{
    if (!nbv) return;
    PZ_SCOPE(gpu);
    cnt_flush++;
    int n = nbv;
    nbv = 0;
    const Key *k = &bkey;
    uint32_t fbp = (uint32_t)(k->frame & 511), fbw = (uint32_t)((k->frame >> 16) & 63);
    int fpsm = (int)((k->frame >> 24) & 63);
    Rt *r = rt_find(fbp, fbw, fpsm, 1);
    max_ver_acc = 0;
    rt_pages(r, acc_max_ver);
    if (max_ver_acc > r->synced) rt_upload(r, 0); /* memory got newer data there (an upload) */
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    /* depth */
    int zte = (int)((k->test >> 16) & 1), ztst = (int)((k->test >> 17) & 3);
    uint32_t zbp = (uint32_t)(k->zbuf & 511);
    int zmsk = (int)((k->zbuf >> 32) & 1);
    GLuint rb = zte ? zb_get(zbp, r->w, r->h) : 0;
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb);
    if (rb && ztst != 1) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(ztst == 0 ? GL_NEVER : ztst == 2 ? GL_GEQUAL : GL_GREATER);
    } else if (rb) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_ALWAYS);
    } else glDisable(GL_DEPTH_TEST);
    glDepthMask(rb && !zmsk ? GL_TRUE : GL_FALSE);
    glViewport(0, 0, r->w, r->h);
    uint64_t sc = k->scissor;
    int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
    glEnable(GL_SCISSOR_TEST);
    glScissor(sx0, sy0, sx1 >= sx0 ? sx1 - sx0 + 1 : 0, sy1 >= sy0 ? sy1 - sy0 + 1 : 0);
    uint32_t fbmsk = (uint32_t)(k->frame >> 32);
    glColorMask((fbmsk & 0xFF) != 0xFF, (fbmsk & 0xFF00) != 0xFF00, (fbmsk & 0xFF0000) != 0xFF0000,
                (fbmsk & 0xFF000000u) != 0xFF000000u);
    glUseProgram(prog);
    glUniform1f(u_afix, -1.0f);
    if (k->prim_bits & 64) blend_setup(k->alpha); else glDisable(GL_BLEND);
    glUniform2f(u_scale, 2.0f / (float)r->w, 2.0f / (float)r->h);
    glUniform1i(u_tex, 0);
    glActiveTexture(GL_TEXTURE0);
    if (k->prim_bits & 16) {
        int tw, th, ox = 0, oy = 0;
        Rt *tr = tex_from_rt(k->tex0, &ox, &oy);
        GLuint tex;
        float bw, bh, ascale;
        if (tr == r) {                             /* sampling the target being drawn: a copy on the GPU */
            static GLuint scratch;
            static int sw, sh;
            if (!scratch || sw != r->w || sh != r->h) {
                if (!scratch) glGenTextures(1, &scratch);
                glBindTexture(GL_TEXTURE_2D, scratch);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, r->w, r->h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                sw = r->w; sh = r->h;
            }
            glBindTexture(GL_TEXTURE_2D, scratch);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, r->w, r->h);
            tex = scratch; bw = (float)r->w; bh = (float)r->h; ascale = 128.0f;
            tw = 1 << ((k->tex0 >> 26) & 15); th = 1 << ((k->tex0 >> 30) & 15);
        } else if (tr) {
            tex = tr->tex; bw = (float)tr->w; bh = (float)tr->h; ascale = 128.0f;
            tw = 1 << ((k->tex0 >> 26) & 15); th = 1 << ((k->tex0 >> 30) & 15);
        } else {
            tex = tex_get(k->tex0, k->texa, &tw, &th);
            bw = (float)tw; bh = (float)th; ascale = 255.0f; ox = oy = 0;
        }
        int tpsm = (int)((k->tex0 >> 20) & 63);
        int palon = !tr && (tpsm == T8 || tpsm == T8H || tpsm == T4 || tpsm == T4HL || tpsm == T4HH);
        if (palon) {                               /* the palette as the GS looks it up now (the batch's CLUT) */
            int ppsm = (tpsm == T4 || tpsm == T4HL || tpsm == T4HH) ? T4 : T8;
            if (pal_ver != gs_clut_ver || pal_texa != k->texa || pal_psm != ppsm) {
                uint32_t pal[256];
                gs_clut_rgba(ppsm, k->texa, pal);
                glActiveTexture(GL_TEXTURE1);
                glBindTexture(GL_TEXTURE_2D, pal_tex);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 1, GL_RGBA, GL_UNSIGNED_BYTE, pal);
                pal_ver = gs_clut_ver; pal_texa = k->texa; pal_psm = ppsm;
            }
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, pal_tex);
            glActiveTexture(GL_TEXTURE0);
        }
        glUniform1i(u_pal, 1);
        glUniform1f(u_palon, palon ? 1.0f : 0.0f);
        glBindTexture(GL_TEXTURE_2D, tex);
        glUniform4f(u_tsize, (float)tw, (float)th, bw, bh);
        glUniform4f(u_toff, (float)ox, (float)oy, ascale, 1.0f);
        int wms = (int)(k->clamp & 3), wmt = (int)((k->clamp >> 2) & 3);
        glUniform4f(u_mode, (float)((k->tex0 >> 35) & 3), (float)((k->tex0 >> 34) & 1), (k->prim_bits & 256) ? 1.0f : 0.0f,
                    (float)((wms & 1) + 2 * (wmt & 1)));
    } else {
        glUniform4f(u_toff, 0, 0, 255.0f, 0.0f);
        glUniform4f(u_mode, 0, 0, 0, 0);
        glUniform1f(u_palon, 0.0f);
    }
    glEnableVertexAttribArray((GLuint)a_pos);
    glEnableVertexAttribArray((GLuint)a_col);
    glEnableVertexAttribArray((GLuint)a_stq);
    glVertexAttribPointer((GLuint)a_pos, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), &bv[0].x);
    glVertexAttribPointer((GLuint)a_col, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Vtx), &bv[0].c[0]);
    glVertexAttribPointer((GLuint)a_stq, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), &bv[0].s);
    /* alpha test: KEEP discards; FB_ONLY / RGB_ONLY / ZB_ONLY: a second pass of the failing pixels, depth (or colour)
       untouched */
    int ate = (int)(k->test & 1), afail = (int)((k->test >> 12) & 3);
    draw_pass(n, 0.0f);
    if (ate && afail != 0 && ((k->test >> 1) & 7) != 1) {
        if (afail == 2) glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        else glDepthMask(GL_FALSE);
        draw_pass(n, 1.0f);
    }
    cur_rt_for_pages = r;      /* memory lacks this drawing now: the pages under the primitives, inside the scissor */
    int mx0 = (int)bb_x0, my0 = (int)bb_y0, mx1 = (int)bb_x1, my1 = (int)bb_y1;
    if (mx0 < sx0) mx0 = sx0;
    if (my0 < sy0) my0 = sy0;
    if (mx0 < 0) mx0 = 0;
    if (my0 < 0) my0 = 0;
    if (mx1 > sx1) mx1 = sx1;
    if (my1 > sy1) my1 = sy1;
    if (mx1 > r->w - 1) mx1 = r->w - 1;
    if (my1 > r->h - 1) my1 = r->h - 1;
    if (mx1 >= mx0 && my1 >= my0) for_pages(fbp * 32, fbw, fpsm, mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1, mark_gpu);
    bb_x0 = bb_y0 = 1e9f;
    bb_x1 = bb_y1 = -1e9f;
    stat_batches++;
    stat_tris += (uint64_t)n / 3;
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
    if (prim & 16) {
        k->tex0 = gs_regs.tex0[ctxt];
        k->clamp = gs_regs.clamp[ctxt];
        k->texa = gs_regs.texa;
        k->clut_ver = gs_clut_ver;
    }
}

static float zf(uint32_t z, int zpsm)
{
    switch (zpsm) {
    case Z24: return (float)(z > 0xFFFFFFu ? 0xFFFFFFu : z) / 16777216.0f;
    case Z16: case Z16S: return (float)(z > 0xFFFFu ? 0xFFFFu : z) / 65536.0f;
    default: return (float)((double)z / 4294967296.0);
    }
}

static void put(const GsVertex *g, float x, float y, float z, const GsVertex *col, float s, float t, float q, int fst)
{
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
    o->c[0] = col->r; o->c[1] = col->g; o->c[2] = col->b; o->c[3] = col->a;
    if (fst) { o->s = s; o->t = t; o->q = 1.0f; }
    else { o->s = s; o->t = t; o->q = q; }
    (void)g;
}

void ff12_gpu_draw(uint32_t prim, int ctxt, const GsVertex *v, int nv)
{
    Key k;
    key_of(&k, prim, ctxt);
    if (!bkey_ok || memcmp(&k, &bkey, sizeof k) != 0 || nbv + 6 > BATCH_V) {
        ff12_gpu_flush();
        bkey = k;
        bkey_ok = 1;
    }
    stat_draws++;
    int type = (int)(prim & 7), fst = (prim & 256) != 0, iip = (prim & 8) != 0;
    {   /* debug: FF12_GPUDBG_Y=<y>: primitives that reach that row */
        static int dy = -2, n;
        if (dy == -2) { const char *e = getenv("FF12_GPUDBG_Y"); dy = e ? atoi(e) : -1; }
        if (dy >= 0 && n < 30) {
            int ymin = 1 << 30, ymax = -(1 << 30);
            for (int i = 0; i < nv; i++) { int yy = v[i].y >> 4; if (yy < ymin) ymin = yy; if (yy > ymax) ymax = yy; }
            if (ymin <= dy && ymax >= dy) {
                n++;
                LOG("GPUDBG prim %03x nv %d y %d..%d x %d..%d FRAME %llx TEX0 %llx TEST %llx\n", prim, nv, ymin, ymax,
                    v[0].x >> 4, v[nv - 1].x >> 4, (unsigned long long)k.frame, (unsigned long long)k.tex0,
                    (unsigned long long)k.test);
            }
        }
    }
    int zpsm = (int)((k.zbuf >> 24) & 15) | 0x30;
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

/* ------------------------------------------------------------------ display */
static Rt *display_rt(uint64_t dispfb)
{
    /* the render target of that base and width, brought up to date with what memory has newer; none: memory has
       the picture (the caller decodes GS memory, after ff12_gpu_mem_read) */
    uint32_t fbp = (uint32_t)(dispfb & 511), fbw = (uint32_t)((dispfb >> 9) & 63);
    Rt *r = rt_find(fbp, fbw, 0, 0);
    if (!r) return NULL;
    max_ver_acc = 0;
    rt_pages(r, acc_max_ver);
    if (max_ver_acc > r->synced) rt_upload(r, 0);
    return r;
}

void ff12_gpu_why(const char *w) { rb_why = w; }

void ff12_gpu_stats(void)
{
    static uint64_t last;
    if (hle_frame - last < 600) return;
    last = hle_frame;
    LOG("GPU lazy uploads: %llu kept as they came, %llu swizzled later, %llu replaced before use; swizzled for: texture %llu, "
        "RT sync %llu, CLUT %llu, copy %llu, display %llu, other %llu\n",
        (unsigned long long)gs_lazy_stats[0], (unsigned long long)gs_lazy_stats[1], (unsigned long long)gs_lazy_stats[2],
        (unsigned long long)gs_need_by[1], (unsigned long long)gs_need_by[2], (unsigned long long)gs_need_by[3],
        (unsigned long long)gs_need_by[4], (unsigned long long)gs_need_by[5], (unsigned long long)gs_need_by[0]);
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
    LOG("GPU stats @frame %llu: %llu prims, %llu flushes, %llu tris; read-backs %llu (%llu px), RT uploads %llu "
        "(%llu px), texture decodes %llu (%llu px), cache hits %llu; %d RTs, %d textures; read-backs by upload %llu, "
        "texture %llu, CLUT %llu, other %llu; direct texture updates %llu (%llu px)\n",
        (unsigned long long)hle_frame, (unsigned long long)stat_draws, (unsigned long long)cnt_flush,
        (unsigned long long)stat_tris, (unsigned long long)cnt_readback, (unsigned long long)px_readback,
        (unsigned long long)cnt_rtup, (unsigned long long)px_rtup, (unsigned long long)cnt_texdec,
        (unsigned long long)px_texdec, (unsigned long long)cnt_texhit, nrt, ntex, (unsigned long long)rb_by[0],
        (unsigned long long)rb_by[1], (unsigned long long)rb_by[2], (unsigned long long)rb_by[3],
        (unsigned long long)cnt_direct, (unsigned long long)px_direct);
}

int ff12_gpu_display_tex(uint64_t dispfb, int w, int h, unsigned *tex, float uv[4])
{
    if (!ff12_gpu_on) return 0;
    ff12_gpu_flush();
    Rt *r = display_rt(dispfb);
    if (!r) return 0;
    int dbx = (int)((dispfb >> 32) & 2047), dby = (int)((dispfb >> 43) & 2047);
    *tex = r->tex;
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
    if (!ff12_gpu_on) return 0;
    ff12_gpu_flush();
    Rt *r = display_rt(dispfb);
    if (!r) return 0;
    int dbx = (int)((dispfb >> 32) & 2047), dby = (int)((dispfb >> 43) & 2047);
    uint8_t *px = malloc((size_t)r->w * r->h * 4);
    if (!px) return 0;
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glReadPixels(0, 0, r->w, r->h, GL_RGBA, GL_UNSIGNED_BYTE, px);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int sx = x + dbx, sy = y + dby;
            const uint8_t *s = (sx < r->w && sy < r->h) ? px + 4 * (sy * r->w + sx) : (const uint8_t *)"\0\0\0";
            memcpy(rgb + 3 * (y * w + x), s, 3);
        }
    free(px);
    return 1;
}
