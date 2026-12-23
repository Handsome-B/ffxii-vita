/* ff12_gpu_gxm.c - the sceGxm back-end of the GPU path (ff12_gpu_be.h), on the context of the Vita's platform layer
 * (hle/vita/hle_vita_gxm.c).
 *
 * Memory: textures and render targets come from two heaps (one memory block each, CDRAM; render targets in main memory
 * with --rtmem 1), carved in power-of-two classes with a free list per class (a larger free block is split).
 * Progress: the work is counted in epochs, one per scene; the GPU writes a scene's epoch into a notification word when
 * its fragments are done. Memory last used in an epoch the GPU has not finished is freed only once it has, and a
 * texture written then gets new memory at once (the old one is freed later); a render target the CPU writes or reads
 * then waits for the GPU. Vertex data (and pixels drawn into targets) go to an arena of chunks reused in turn.
 * Render targets: a linear RGBA8 colour surface, also bound as a texture; GS (x, y) at pixel (x, y). One scene is open
 * at a time, on the target being drawn (and its depth buffer); another target, or the CPU needing a target's pixels,
 * ends it. Blending and the colour mask are part of a GXM fragment program: one per combination, made on first use.
 * The GS scissor is a test in the fragment shader (GXM clips per tile only). */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ff12_fxp.h"
#include <stddef.h>
#include <psp2/gxm.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/io/stat.h>
#include <vitashark.h>
#include "hle.h"
#include "hle_hact.h"
#include "ff12_defaults.h"
#include "hle_prof.h"
#include "ff12_bt.h"
#include "ff12_gz.h"
#include "hle_vita_gxm.h"
#include "ff12_gpu.h"
#include "ff12_gpu_be.h"
#include "ff12_gsp.h"
#include "ff12_gpu_shaders.h"

#define ALIGN(x, a) (((x) + ((a) - 1)) & ~((size_t)(a) - 1))
#define CTX hle_gxm_ctx

/* --seamcen N (default 1; bug 1118, 2026-11-18): the fragment shaders' texture coordinates (v_stq; bit 2: the vertex
   colour v_col too) interpolated at the covered samples' centroid (Cg semantic TEXCOORDn_CENTROID). In a --msaa scene
   an edge pixel is shaded once, at its centre, even when the centre lies outside the triangle (only some samples
   covered): the coordinates were extrapolated past the triangle, and where a texture is mapped up to its edge with the
   GS's REPEAT the extrapolated coordinate wrapped to the texture's far side - the mirrored face halves, whose seam is
   the half-face texture's edge, drew a thin dark line down every face (the samples of the seam pixels covered by one
   half took the far side's texels). The PS2 GS samples pixel centres only, which are always inside. In a 1x scene a
   pixel is drawn only when its centre is inside, so the centroid is the centre: unchanged. 0: centre interpolation */
int ff12_seamcen = 1;
extern int ff12_mipfix;                            /* (--mipfix: ff12_gpu.c) */
/* --gscol N (lane GSCOL, default 0; Vita): the GS vertex programs write v_col = a_col * 255.0, which on the device comes out
   just under the integer for some bytes (128: 127.99..), and the fragment's c = floor(v_col) then takes 127: every modulated
   texel floor(t * c / 128) ~1 level too dark (the native programs add 1/32: floor(...) + 1.0 / 32.0). 1: every GS vertex
   program (vs_gxm, fog, per-vertex clamp, palette atlas, both) writes a_col * 255.0 + 1.0 / 32.0 - all four channels (alpha has
   the same rounding: byte 128 -> floor 127 -> alpha 127/128 and a darker/lighter alpha blend), so the colour and alpha are the
   GS vertex bytes. The vertex programs are made over at compile (the wrapper below; the source's hash differs: a new shader) */
#ifdef HLE_VITA
int ff12_gscol = 1;   /* Vita default (lane GSCOL 2026-12-02: GS vertex colour +1/32, texels/alpha no longer 1 level dark; speed flat; user OK) */
#else
int ff12_gscol;
#endif
/* the source as this back-end compiles it (--gscol's vertex colour, --seamcen's centroid inputs): a malloc'd copy, or
   NULL when it is src unchanged */
static char *seam_text(const char *src, int fragment)
{
    static const char gc_from[] = "v_col = a_col * 255.0;", gc_to[] = "v_col = a_col * 255.0 + 1.0 / 32.0;";
    if (!fragment && ff12_gscol && strstr(src, gc_from)) {
        size_t n = strlen(src);
        char *a = malloc(n + 16 * (sizeof gc_to) + 1);
        if (!a) return NULL;
        char *o = a;
        const char *q = src, *p;
        while ((p = strstr(q, gc_from))) {
            memcpy(o, q, (size_t)(p - q)); o += p - q;
            memcpy(o, gc_to, sizeof gc_to - 1); o += sizeof gc_to - 1;
            q = p + sizeof gc_from - 1;
        }
        strcpy(o, q);
        return a;
    }
    static const char *const from[2] = {"v_stq : TEXCOORD1", "v_col : TEXCOORD0"};
    static const char *const to[2] = {"v_stq : TEXCOORD1_CENTROID", "v_col : TEXCOORD0_CENTROID"};
    if (!fragment || !(ff12_seamcen & 3)) return NULL;
    size_t n = strlen(src);
    char *a = malloc(n + 64), *b = malloc(n + 64);
    if (!a || !b) { free(a); free(b); return NULL; }
    memcpy(a, src, n + 1);
    for (int k = 0; k < 2; k++) {
        if (!(ff12_seamcen & (1 << k))) continue;
        char *p = strstr(a, from[k]);
        if (!p || strstr(a, to[k])) continue;      /* (one fragment input each; already made over: nothing) */
        size_t at = (size_t)(p - a), fl = strlen(from[k]), tl = strlen(to[k]);
        memcpy(b, a, at); memcpy(b + at, to[k], tl); memcpy(b + at + tl, p + fl, n + 1 - at - fl);
        n += tl - fl;
        char *t = a; a = b; b = t;
    }
    free(b);
    return a;
}
static int shc_boot_prog;                          /* (be_init: its in-place compiles shown on the screen) */
static void shc_boot_note(void);
static SceGxmProgram *gxm_compile_seam(const char *src, int fragment, const char *what)
{
    char *t = seam_text(src, fragment);
    SceGxmProgram *r = hle_gxm_compile(t ? t : src, fragment, what);
    free(t);
    if (shc_boot_prog) shc_boot_note();
    return r;
}
static SceGxmProgram *gxm_compile_seam_async(const char *src, int fragment, const char *what, int *pending)
{
    char *t = seam_text(src, fragment);
    SceGxmProgram *r = hle_gxm_compile_async(t ? t : src, fragment, what, pending);
    free(t);
    return r;
}
#define hle_gxm_compile gxm_compile_seam           /* (every program of this back-end, made over) */
#define hle_gxm_compile_async gxm_compile_seam_async

/* ------------------------------------------------------------------ heaps */
/* the buddy heap (ff12_buddy.h, shared with the host's simulation); texheap.twoend: --texheap2 (default 1) */
#include "ff12_buddy.h"
#include "ff12_loudfb.h"
#include "ff12_tf4.h"
/* (tf4tap 2026-11-02, link workaround: 4 KB of text in this object's own .text - kept by --gc-sections - so the text
   no longer ends 2,536 bytes short of the 64 KB-aligned data segment, where vita-elf-create needs 2,628 for its SCE
   data ("segment 1 overlaps"). The core's relink pad (mk/Makefile.vita, .text.zz_vita_pad) did not change the gap.
   Drop it once the core's pad works; any later text change may need it again or not) */
__asm__(".text\n.balign 4\n.space 4096\n");
static Heap texheap = {"textures"}, rtheap = {"render targets"}, shheap = {"texture copies"};
int ff12_texheapmb;                                 /* --texheapmb N (TEST; 0: 40 MB) */
int ff12_texheap2 = 1;                             /* --texheap2 N (pack_main.c): small and large textures kept apart */

/* GPU progress: epochs (one per scene) and the last one the GPU has finished, from its notification word */
static uint32_t ep_cur = 1, ep_done;
static volatile unsigned int *fence;
static int busy(uint32_t use)
{
    if (use <= ep_done) return 0;
    uint32_t f = fence ? *fence : 0;
    if (f > ep_done) ep_done = f;
    return use > ep_done;
}

/* frees waiting for the GPU */
typedef struct { Heap *h; void *p; int c; uint32_t ep; } Later;   /* (h NULL: a texture's own memory block, c its uid) */
static void ov_release(SceUID uid);
static Later *later;
static int nlater, clater;
static void heap_free(Heap *h, void *p, int c, uint32_t last_use)
{
    if (!p) return;
    if (!busy(last_use)) { heap_put(h, p, c); return; }
    if (nlater == clater) {
        clater = clater ? clater * 2 : 256;
        later = realloc(later, (size_t)clater * sizeof *later);
    }
    later[nlater++] = (Later){h, p, c, last_use};
}
static void reclaim(void)
{
    int w = 0;
    busy(ep_cur);                                  /* the GPU's progress read */
    for (int i = 0; i < nlater; i++)
        if (later[i].ep <= ep_done) { if (later[i].h) heap_put(later[i].h, later[i].p, later[i].c); else ov_release(later[i].c); }
        else later[w++] = later[i];
    nlater = w;
}

/* why scenes end, by the ended target's size: scenes, draws and (--gpubusy 1) GPU time. se_why is set just before a
   scene may be closed; the scene's end takes it and resets it to SE_PRESENT (the only other closer: the screen's scene). */
enum { SE_NONE, SE_SWITCH, SE_DEPTH, SE_DISPLAY, SE_FREE, SE_PRESENT, SE_PROBE, SE_GPUPROF, SE_WAIT /* + FW_* */ };
static const char *const se_name[] = {"-", "switch", "depth", "display", "free", "present", "probe", "gpuprof split",
                                      "wait RT write",
                                      "wait RT read", "wait texture part", "wait texture memory", "wait vertex memory",
                                      "wait self copy"};
static int se_why = SE_PRESENT;
typedef struct { int16_t w, h; uint8_t why; uint64_t scenes, draws, small, us, b[4], d[4]; } SeEnt; /* b: at the last stats */
static SeEnt se_tab[64];                           /* [0]: epochs with no scene */
static int se_n = 1;
static uint32_t se_draws;                          /* draws in the open scene */
static int se_key(int w, int h, int why)
{
    for (int i = 1; i < se_n; i++)
        if (se_tab[i].w == w && se_tab[i].h == h && se_tab[i].why == why) return i;
    if (se_n == 64) return 0;
    se_tab[se_n].w = (int16_t)w; se_tab[se_n].h = (int16_t)h; se_tab[se_n].why = (uint8_t)why;
    return se_n++;
}
#define GB_RING 4096u
static uint8_t gb_key[GB_RING];                    /* each epoch's se_tab entry */
static uint16_t gb_tag[GB_RING];                   /* (--gsprog) each epoch's scene: the source whose draw opened it */
static uint8_t gb_cls[GB_RING];                    /* (--gsprog) ff12_gsp_split when it ended (--gpuprof) */
static uint16_t se_open_tag = GSP_OUT;

/* waits for the GPU, counted by reason */
enum { FW_RTWRITE, FW_RTREAD, FW_TEXPART, FW_TEXMEM, FW_ARENA, FW_SELF, FW_N };
static const char *const fw_name[FW_N] = {"RT write", "RT read", "texture part", "texture memory", "vertex memory",
                                          "self copy"};
static uint64_t fw_all_us;                         /* all waits' time (us; --gsprog's FRAMESPLIT) */
static uint64_t fw_cnt[FW_N], fw_us[FW_N], fw_n[FW_N], cnt_orphan, cnt_scenes, orph_kb, orph_us, tw_kb, tw_us, sh_new, sh_hit;   /* fw_us / fw_n: since the last stats */
static void finish(int why)
{
    fw_cnt[why]++;
    fw_n[why]++;
    SceInt64 t0 = sceKernelGetProcessTimeWide();
    se_why = SE_WAIT + why;
    hle_gxm_finish();                              /* the open scene ends (a new epoch) and the GPU is idle */
    se_why = SE_PRESENT;
    uint64_t dt = (uint64_t)(sceKernelGetProcessTimeWide() - t0);
    fw_us[why] += dt;
    fw_all_us += dt;
    GSP_ADD(waits, 1);                             /* (--gsprog: the source whose work waited) */
    GSP_ADD(wait_us, dt);
    gb_key[ep_cur % GB_RING] = 0;                  /* an epoch with no scene */
    gb_tag[ep_cur % GB_RING] = GSP_OUT;
    gb_cls[ep_cur % GB_RING] = 0;
    ep_done = ep_cur++;
    reclaim();
}
static void *alloc_or_wait(Heap *h, size_t n, int *cls)
{
    void *p = heap_take(h, n, cls);
    if (!p && nlater) { reclaim(); p = heap_take(h, n, cls); }
    if (!p && nlater) { finish(FW_TEXMEM); p = heap_take(h, n, cls); }
    if (!p && h == &texheap) {                     /* idle pooled textures out (--texpool), a few at a time */
        extern int ff12_gpu_tex_evict(int n);
        HACT_ENTER(HA_TEXEVICT);                   /* (the freeze detector: a long eviction loop shows in a HITCH block) */
        while (!p && ff12_gpu_tex_evict(8)) {
            reclaim();
            p = heap_take(h, n, cls);
            if (!p && nlater) { finish(FW_TEXMEM); p = heap_take(h, n, cls); }
        }
        HACT_LEAVE(HA_TEXEVICT);
    }
    if (!p) {
        static int warned;
        if (warned++ < 4) LOG("GPU: the %s heap is full (%u KB used of %u KB), %u bytes asked\n", h->name,
                              (unsigned)(h->used >> 10), (unsigned)(h->size >> 10), (unsigned)n);
    }
    return p;
}

/* vertex data in chunks used in turn, each free again once the GPU has finished its last epoch (the index list and
   the dummy texture at the start of the block). Two rings of chunks: the batches' vertices (be_batch_mem: room taken
   before the batch is built, only its used part kept at the draw) and everything else (copied in: indices, other
   draws' vertices, pixels into targets) */
#define ARENA_SIZE (16u << 20)
#define ACHUNK (2u << 20)
#define NCHUNK (ARENA_SIZE / ACHUNK)
static uint8_t *arena;
static size_t arena_lo;
static uint32_t chunk_ep[NCHUNK];
typedef struct { int c0, nc, cur; size_t top; } Ring;   /* chunks c0 .. c0 + nc - 1; the one in use, its next byte */
static Ring ring_g = {0, NCHUNK / 2, 0, 0}, ring_v = {NCHUNK / 2, NCHUNK / 2, NCHUNK / 2, (size_t)(NCHUNK / 2) * ACHUNK};
#define SEQ_N 16384                                /* a draw's most indices (a batch: two runs of 6144) */
static uint16_t *seq_idx;                          /* 0, 1, 2, ... (SEQ_N of them) */

/* ------------------------------------------------------------------ objects */
struct BeTex { SceGxmTexture tex; void *mem; int cls; int w, h, fmt, stride; uint32_t use; uint8_t *sh; int shcls;
               SceUID ouid;                     /* (> 0: mem is a memory block of its own - the heap had no room, tex_ov) */
               void *pal; int pcls; uint32_t puse;      /* (BE_P8: its palette, 1 KB of texheap; puse: its last draw) */
               SceGxmTexture texm; int mips;            /* (--envmip: be_tex_new_mip's, all its levels; mips > 1) */
               uint32_t wgen;                            /* (--tf4sc: bumped by every be_tex_write; --dronce: given at creation too) */
               uint32_t pgen;                            /* (--dronce: bumped by every be_tex_pal) */
               uint64_t chash, phash; };                 /* (--dronce: its texels' hash after a whole write while on, 0
                                                            unknown; its palette's after be_tex_pal while on) */
struct BeRt { SceGxmTexture tex; SceGxmColorSurface surf; SceGxmRenderTarget *grt; void *mem; int cls, w, h; uint32_t use;
               SceGxmColorSurface surf_ms; SceGxmRenderTarget *grt_ms;   /* (--msaa: its multisampled scenes') */
               uint32_t gq_ep;                     /* (--gp4: the display epoch of the last draw drawn into it) */
               uint32_t gq_xep, gq_lep;
               uint32_t cp_ep;                     /* (lane COPY --cpdbg 2 / --cpd 1: the display epoch of its last frame copy) */
               uint32_t cp_rd, cp_dep;             /* (--cpd 1: reads of it so far; the epoch its queued drawing was last
                                                      found dead) */
               uint8_t cp_spec;
               uint32_t do_wg; };                  /* (--dronce: draws / writes into it so far, while it is on) */                 /* (--cpd 1: a guessed-dead frame copy into it is queued) */         /* (--gp4 bit 1: epochs of its last exact / late frame copy) */   /* (--msaa: its multisampled scenes') */
/* --dronce (lane MENU3, ff12_dronce.h): its hooks */
extern int ff12_dronce;
static uint32_t tex_gen_ctr;                       /* (BeTex.wgen: unique over all textures) */
static int do_act;                                 /* (--dronce on now: the scenes are 1x) */
static int do_cool;                                /* (--dronce: displays left of a back-off; ff12_dronce.h) */
static uint64_t do_hash(const void *p, size_t n)   /* (--dronce: textures' contents, 64 bits, never 0) */
{
    const uint8_t *b = p;
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h ^= w; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 32;
    }
    for (; i < n; i++) { h ^= b[i]; h *= 0x100000001B3ull; }
    h ^= h >> 29; h *= 0xC4CEB9FE1A85EC53ull; h ^= h >> 32;
    return h | 1;
}
enum { DOW_DIFF, DOW_NOGS, DOW_A, DOW_RD, DOW_WR, DOW_FREE, DOW_DISP, DOW_TEX, DOW_SMP, DOW_OFF, DOW_Z, DOW_N };
static void do_rt_ev(BeRt *r, int why);
static void do_tex_ev(const BeTex *t);
static int do_tex_free(BeTex *t);
static void do_frame(void);
static void do_stats(void);
struct BeZb { SceGxmDepthStencilSurface ds; void *mem, *smem; int cls, scls, w, h;
              int ms; SceUID muid;              /* (--msaa: its samples, in a memory block of its own) */
              SceGxmDepthStencilSurface ds1; SceUID uid1; int has1, no1;      /* (--msaamenu: a multisampled one's 1x twin) */
              SceGxmDepthStencilSurface mdv[2][3]; uint8_t mdv_ok[2];   /* (batch 11 MD: ds / ds1 without force load (1),
                                                      store (2), both (3)) */
              uint8_t md_st1[2], md_used; uint8_t md_endwhy;
              uint8_t mz_dirty[2];                  /* (--mdload 2 check: begun without the load while md_st1, no full stencil clear since) */
              int16_t md_tb[2][4];                  /* (MD: the box any draw may have written depth / stencil in, x0 y0
                                                      x1 y1 past; empty x0 >= x1) */
              SceGxmDepthStencilSurface zro[2]; uint8_t zro_ok;
              SceGxmDepthStencilSurface zv[2][2]; uint8_t zv_ok; int zstr[2]; };   /* (--zview: ds / ds1's depth plane
                                                      alone, with / without the force load; their strides in samples) */   /* (--zro: ds / ds1 without force store) */   /* (MD: stencil set to 1 ever; a scene used it; how the
                                                      last one ended) */

/* --msaa N (Vita; default 0 off; 2, 4: SCE_GXM_MULTISAMPLE_2X / 4X): edge antialiasing of the 3D scenes. The colour
   surfaces stay 1x (SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE: the samples are resolved in tile memory at the scene's
   end), so target memory - sampled as textures, read back, synced as pages, copied, shuffled - keeps its layout. Which
   scenes: the depth buffer decides, since its samples are kept between scenes (force load / store) and so its mode
   must never change. A depth buffer of at least MS_MINW x MS_MINH (the 3D frame) is multisampled; a scene that opens
   with it is a multisampled scene (its own SceGxmRenderTarget and colour surface for the target, fragment programs of
   that mode); every other scene - without a depth buffer (2D, UI, copies, shuffles, pixel writes into a target, the
   effect passes) or with a small one - stays 1x and pixel-exact. A draw without depth into the open multisampled scene
   of its target (no scene break, as before) is multisampled too: axis-aligned quads on pixel edges cover all samples
   alike, so it is exact but for edges inside pixels. */
#ifndef FF12_DEF_MSAA
#define FF12_DEF_MSAA 0
#endif
int ff12_gpu_msaa = FF12_DEF_MSAA;
#define MS_MINW 512
#define MS_MINH 384
static int s_ms;                                   /* the open scene is multisampled */
static uint64_t cnt_ms_scenes, cnt_ms_rd, cnt_ms_shuf, cnt_ms_date; /* multisampled scenes; their draws reading the target (one pass /
                                                      DATE: framebuffer fetch), shuffles in them */
/* --msaavp N (default 4; bugfix 2026-11-18): a multisampled scene's viewport moved by -PUT_BIAS (ff12_gpu.c: every vertex
   is drawn at its GS position + 0.5 - 1/64, so that a 1x pixel centre samples where the GS samples its pixel). With
   the samples spread over the pixel, that bias put the GS's integer edges on pixel centres: a full-screen quad (the 3D
   frame's colour layers, fog, clears drawn as sprites) from GS 0 covered only the right / lower half of column 0 and
   row 0 - the samples outside kept what was there (a light line along the top and left screen edges, tester
   2026-11-18) - and every edge on an integer GS coordinate became a half-covered pixel. Moved, the GS's integer
   coordinates are the pixel edges again (axis-aligned quads on them cover all samples alike, as the --msaa note
   says), the GS's sample point is the pixel's centre - 1/64. 0: the old placement (the A/B switch).
   3 (default since fix1118b, 2026-11-18): the viewport stays where 1x scenes have it (every draw samples its texture
   where the GS and --msaa 0 do: with 1 the whole multisampled scene - the HUD and text drawn in it too - sampled half a
   pixel off, and moved against the 1x scenes' draws: the tester's "2D UI shifting by a pixel here and there"), and only
   the triangles that end exactly on the target's left / top edge (GS 0: x or y = PUT_BIAS) are carried one pixel past
   it, their attributes extended along their own plane (ms_edge_ext, be_draw): column 0 / row 0's samples covered, every
   pixel inside drawn as before. 3 left the half-covered pixels at every UI sprite edge (device shots 1118: ticks where
   the menu box's pieces meet) and a faint line in column 0 where no GS-vertex draw covered it.
   4 (default since fix1118b): the viewport moved as 1 (the GS's integer edges on pixel edges: no edge line, sprite
   edges cover whole pixels as at 1x), and each GS-vertex draw's attributes (z, colour, s t q) taken back by the same
   half pixel along each triangle's own plane (ms_vp_comp, triangles with one w: the 2D draws), so every pixel samples
   where 1x / the GS do: the HUD and text placed and sampled as --msaa 0 (device shots), the 3D (native draws, and GS
   draws with a perspective w) half a pixel moved as with 1. Only the HUD's draws are compensated (no depth buffer,
   joining the 3D's scene, first triangle flat; --msaavp4 1 all 2D draws), in a cached copy: reading the GPU's vertex
   memory with the CPU cost ~2 ms a frame (device census 1119-0020). Cost left: g13 fight about -2 points, GS thread
   81 -> 86 % (device 1119-0041, one run). (1 was the default 1118-1923; 0: no edge fix, no cost) */
int ff12_msaavp = 4;
int ff12_msaavp4;                                   /* --msaavp4 N (test): 1 also compensate 2D draws with a depth buffer */
static uint64_t cnt_msext_draws, cnt_msext_tris;   /* --msaavp 3: draws / triangles carried past the left / top edge */
static int ms_edge_ext(Vtx *vt, int nv, const uint16_t *idx, int ni);
static int ms_vp_comp(Vtx *vt, int nv, const uint16_t *idx, int ni, int keepq);
/* the scene this draw goes into is multisampled: its depth buffer is, or it has none and joins the open scene of its
   target (scene_begin keeps a scene open for a draw without a depth buffer: the HUD drawn after the 3D) */
static BeRt *srt;
/* --msaamenu N (MZ1, batch 10; default 0 off; QA item: not exact): frames with no 3D geometry (menus: the license board)
   drawn without MSAA. MZ0's census: the board frame has no native (env / char) draw at all; its only depth-tested draws
   are a small particle-like class testing against UI-only Z, so the rule keys on native draws, not on depth tests.
   Decided per present (be_rt_handle, after the frame's flush): after N presents in a row without a native draw the
   multisampled depth buffers are used through a 1x twin (ds1: its own memory block, made on first use, one per
   multisampled depth buffer, which are never freed), so their scenes are 1x scenes - the --msaa 0 path: 1x programs,
   no ms_vp_comp / d_mswr, the viewport and UI placement as 1x (--msaavp / --msvown / --msvatlas follow s_ms); the
   first present after a frame with a native draw goes back to 4X. The mode changes only there, with the open scene
   closed, so a scene never mixes sample counts; the frame that brings the first native draw is drawn 1x (one frame).
   The twin's depth is not carried over (each mode keeps its own; the 3D frame clears its Z). If the twin cannot be
   made, that depth buffer stays multisampled. */
int ff12_msaamenu = 8;                         /* default 8 since 2026-11-21 (user: "indistinguishable"): menu frames at 1x; device board 67.3 -> 76.4 %, gameplay byte-identical */
static int mz_on = 1, mz_nat, mz_quiet;            /* MSAA in use now; a native draw since the last present; presents without */
static uint64_t cnt_mz_pres1, cnt_mz_sw[2], cnt_mz_scenes1;   /* presents in 1x, switches to 1x / back to MSAA, 1x twin scenes */
static inline int zb_ms(const BeZb *z) { return z->ms && (mz_on || z->no1); }
/* --dread N (lane DREAD, default 0; NOT exact: the MSAA edges of the frames it takes are 1x). Bit 0: a present whose 3D
   frame had >= --dreadt T (default 12) draws sampling their own multisampled-depth target (the Mateus burst: ~46 a
   present; elsewhere 0-2) makes the next presents 1x scenes (--msaamenu's switch and 1x depth twin), held for --dreadh H
   (default 30) presents after the last such present. Bit 1 (with bit 0): in those 1x scenes the class's GS draws read
   the target's pixel (V_DST) instead of taking a copy + scene end + depth reload each. */
int ff12_dread = 3, ff12_dreadt = 12, ff12_dreadh = 30;   /* --dread 3 default (2026-12-03, user OK: "I can deal with the dread visual change"; roll back if a big lever makes it unnecessary) - this file is Vita-only */
static unsigned dr_pc, dr_pk[4];                   /* this present's class draws; (--dreadcen) GS / char / native, had a copy already */
static int dr_hold;                                /* presents still forced 1x */
static uint64_t cnt_dr[8];                         /* burst presents, 1x presents forced, class draws, read the pixel,
                                                      variant failed, class draws copied at 1x, at 4x, switches */
/* batch 11 lane MD (default 0; args.txt, ff12_b4q_arg): a depth buffer is force loaded at each scene's start and force
   stored at its end (be_zb_new: kept between scenes); a multisampled one is 4 MB of DF32 samples at 512x512 - vitabench
   v2 (VITA_PERF_FACTS 11.6): ~2.1 ms of GPU per full-coverage 4x scene, paid per tile touched.
   --mdskip N (DEBUG, wrong picture: the bound): 1 no force load, 2 no force store, in multisampled scenes; 4 in every
     depth scene (1x too)
   --mdcen 1 (census, the MDCEN line): depth scenes opened, what their first draw is, whether the store before was dead
   --mdload 1 (MD1, exact): a depth scene whose first draw writes every sample's depth (md_cls 0: GS vertices, an
     axis-aligned rectangle - or full-height columns / full-width rows of them - over the whole target, depth test
     ALWAYS / off with the depth write on, nothing that discards: no alpha test, DATE, stencil) over the whole of its
     scissor box R (the 3D frame: 512x448 of a 512x512 target) is begun without the force load: the GPU starts its
     tiles from the background depth, which that draw overwrites inside R. Outside R the background is 0.0 / stencil 0,
     the buffer's memset at its making: allowed only while no draw ever wrote depth or stencil outside R (md_tb: the
     union of every depth / stencil-writing draw's scissor box; the whole target for a 1x two-pass stencil-writing draw,
     whose reading second pass keeps pixels outside it), so those samples hold 0 either way. The stencil inside R must be known
     all zero too (never set to 1 since the buffer was made: md_st1; each per plane, the samples and --msaamenu's 1x twin), or absent.
   --mdload 2 (batch 14 MZ, exact by argument, checked): as 1, and md_st1 no longer refuses when the stencil's only user is
     --dstencil (not --e4rec 2 / 3): every stencil read is then a darken inside a dstencil run, and every run that reads
     begins with dst_clear (ff12_gpu.c: stencil := 0 over the whole target at the run's first mark), so the stencil is
     dead at the scene's start. md_tb then grows by depth writes only (stencil writes outside R are dead too). Checked
     at run time: a stencil test on a plane begun so before a whole-target stencil := 0 is counted ("MZ" line, must be 0) */
int ff12_mdskip, ff12_mdcen, ff12_mdload = 2;   /* --mdload: Vita default 2 (lane MZ1b, exact; effect windows ~+0.9, g9 +0.11, g13 -0.15 - recheck after the next PGO refresh) */
/* --mdprof N (batch 14 MZ, DEBUG cost bound): the md_ path's GS-thread work (md_open's classify, the per-draw written box)
   done N times (idempotent repeats): its cost x N, for a device bound of what one costs */
int ff12_mdprof;
static const BeZb *md_lz; static const BeRt *md_lr; static int md_lms, md_lsc[4];   /* (md_boxq: the last plain scissor box grown) */
static int mz_st = -1;                             /* (--mdload 2: the stencil's only user is --dstencil) */
static uint64_t cnt_mz[4];                         /* (--mdload 2: loads skipped with md_st1 set, stencil reads before a clear
                                                      (must stay 0), whole-target clears ending one, stencil-only writes kept
                                                      out of md_tb) */
static int mz_stok(void)
{
    if (mz_st < 0) { extern int ff12_e4rec_on(void); mz_st = ff12_mdload == 2 && ff12_gpu_dstencil_on() && ff12_e4rec_on() != 2 && ff12_e4rec_on() != 3; }
    return mz_st;
}
static int md_nl;                                  /* (draw_any_ -> scene_begin: the scene about to begin needs no load) */
static uint64_t cnt_md_open[2], cnt_md_cls[2][8], cnt_md_dead[2], cnt_md_need[2], cnt_md_by[2][16], cnt_md_pres,
                cnt_md_nl, cnt_md_st1, cnt_md_deadby[16];
static int ms_next(const BeDraw *d) { return d->zb ? zb_ms(d->zb) : (srt == d->rt && s_ms); }
/* --msvown (V1): a draw without a depth buffer into r now would join r's open multisampled scene and be compensated
   (ms_next, --msaavp 4): ff12_gpu.c's msv_pick asks at a batch's start which memory to build it in */
extern uint64_t ff12_msv_cnt[4];
int be_msv_open(const BeRt *r)
{
    return (ff12_msaavp == 4 && s_ms && srt == r && r) || (__builtin_expect(do_act, 0) && (ff12_dronce & 16) && !do_cool && r);   /* (--dronce
                                                      bit 4: depth-less GS batches built in cached memory - its compares
                                                      and records read no vertex memory) */
}
static uint64_t cnt_mscomp_draws, cnt_mscomp_tris;  /* --msaavp 4: draws / triangles whose attributes were taken back */
static uint64_t cnt_msv_scan, cnt_msv_scanv, cnt_msv_copyb, cnt_msv_walk, cnt_msv_walkt;   /* (cost census: draws
                                                      scanned, vertices scanned, bytes copied, draws / triangles walked) */
/* batch 6 lane V (default 0, args.txt, read as plain ints; ff12_b4q_arg):
   --msvown 1 (V1): the HUD's batches in a multisampled scene built in ff12_gpu.c's cached bv_own instead of a batch room
     (msv_pick there, by be_msv_open below): draw_any_ gets them placed 0, so the 2D test, the copy into mcb and the
     compensation read cached memory (no uncached read-back) and no second arena block is taken
   --msvfast N (V2): 2 (exact): ms_vp_comp skips the divide of an attribute that does not vary over the triangle (its
     gradient is that signed zero: num * det * B), and a placed-0 draw's vertex memory is written once (the compensated
     copy, not the plain one first); 1: as 2, and the other gradients by one reciprocal of det a triangle (display-only:
     an attribute may differ in its last bit, colour rounding +-1 at most)
   V0 census (the --msaa line): KB copied from uncached rooms, triangles left as they are (nothing varies / degenerate),
   compensated triangles with axis-aligned legs (sprite halves), gradient divides done / with a zero numerator */
int ff12_msvown = FF12_DEF_MSVOWN, ff12_msvfast = FF12_DEF_MSVFAST;   /* (Vita defaults since batch 5) */
static uint64_t cnt_msv_copyu, cnt_msv_flat, cnt_msv_degen, cnt_msv_axis, cnt_msv_div, cnt_msv_div0, cnt_msv_walk0;
int be_msv_open(const BeRt *r);
/* batch 7 lane MT (default 0, args.txt, read as plain ints; ff12_b4q_arg):
   --msvmemo 1 (MS1): an exact memo of ms_vp_comp. ms_vp_comp is a function of its arguments' bytes only (the vertices,
     nv, the indices, ni, keepq; --msvfast is read once): a table of the last inputs and outputs (2-way sets by a hash of
     nv, ni, keepq and the first / last vertex: a draw's place on screen, so the HUD's draws find their slot whatever the
     order), each slot checked by memcmp of the whole input; on a match the stored output (and the return) is copied,
     else ms_vp_comp runs and the slot is replaced. Nothing to invalidate (every byte read is compared); bounded
     (MSM_N slots, MSM_MAXB a draw, MSM_TOTB in all). 2: check mode and census (MS0): the memo is looked up and kept,
     ms_vp_comp always runs, and a hit's stored output is compared with it (MSVMEMO MISMATCH lines, must stay 0)
   --btnof 1 (P1, profiler only): a draw made outside a flush marks "(no flush)" (BT_N + 1) on return, not d_out (the
     stage then holds whatever the GS thread does next, up to the next flush: accounting, not a cost) */
int ff12_msvmemo, ff12_btnof;
/* batch 12 lane HB (default 0, args.txt, read as a plain int; ff12_b4q_arg): --hudbe N (bits), the HUD's back-end draws
   (--msaavp 4's compensation of the depth-less draws joining the multisampled 3D scene):
   1 (HB2b, exact): ms_vp_comp's triangles with --msvfast 2 through msv_hb_tri - which attributes vary is found by
     integer compares of the vertices' bytes in memory (not of VFP registers: each vmov / vmrs back to the core stalls
     the A9's VFP), and only the varying ones get a gradient (a HUD sprite half: s and t; z, colour and q are flat). An
     attribute equal at the three vertices gives msv_fast_tri a signed-zero gradient (num = +-0, det finite), and x -
     (+-0) is x unless x is -0: such a triangle (a flat value -0, a denormal, NaN or inf; det not finite) goes the old way. The w
     test and the degenerate test as integer compares of the same values (NaN / signed zeros kept as the float tests
     have them). Same values, same order, same done flags: the output bytes are msv_fast_tri's.
   2 (check mode, with 1): every compensated draw also run through the old loop on a copy; outputs and returns compared
     (HUDBE MISMATCH lines, must stay 0). (HB2 proper - the compensation at batch build - is batch 9's MS2e --msvput2:
     exact, not faster; not rebuilt.) */
int ff12_hudbe = 1;   /* Vita default 1 (batch 12 HB2b: exact; g13 +0.49 3/3, g9 +0.10 3/3; d_mscomp 0.77 -> 0.42 ms/vb) */
/* --hud1x 1 (HB1, batch 12 lane HB; NOT exact - user QA): the frame's HUD (the depth-less GS draws that would join the
   open multisampled 3D scene and be compensated by --msaavp 4) drawn in a 1x scene on the same target after the
   multisampled scene ends: no compensation, no copy, 1x fragment programs; the HUD's pixels are --msaa 0's. Costs one
   scene end / begin a frame (more when 3D follows the HUD: the multisampled scene is reopened - counted) */
int ff12_hud1x = 1;   /* Vita default 1 (batch 12 HB1, user OK 2026-11-24; g13 +0.93 3/3; HUD as with --msaa 0) */
static BeRt *h1_rt;
static uint32_t h1_ep = 0xFFFFFFFFu;
static uint64_t cnt_h1[3];                         /* HUD 1x scenes opened, multisampled scenes reopened after one, draws in them */
static uint64_t cnt_hb[6];                         /* triangles by msv_hb_tri: changed, flat; fallbacks to the old path;
                                                      check: draws compared, mismatches; attributes given a gradient */
/* --msvatlas 1 (correctness, lane UB's report 2026-11-20): --msaavp 4 compensates a draw only when its vertices share one
   w (a 2D draw), but a palette-atlas batch's (d->atl, --clutatlas: GS W = 1) Vtx.w is each vertex's palette row: a
   batch mixing two rows was not compensated and its HUD pixels sat half a pixel off (1 px after rounding). With 1 the
   w tests are skipped for atlas batches (q is compensated as before: it is the real q); ms_vp_comp gets it as bit 1 of
   keepq (so --msvmemo's key carries it) */
int ff12_msvatlas = 1;                              /* default 1 since 2026-11-20: HUD atlas batches compensated like the rest (device shots: changed HUD pixels land on --msaa 0 placement, g13 290/310, g12 280/311) */
#define MSM_SETS 64
#define MSM_WAYS 2
#define MSM_MAXB 32768                             /* (a draw's input bytes: vertices + indices) */
#define MSM_TOTB (1024u << 10)                    /* (384 KB filled in g13: half the lookups found no slot) */
typedef struct { uint32_t h, age; int nv, ni, keepq, ix, ch, valid; size_t vb, cap; uint8_t *buf; } MsMemo;   /* buf: input
                                                      vertices, indices, output vertices */
static MsMemo msm[MSM_SETS * MSM_WAYS];
static uint32_t msm_clock;
static uint64_t cnt_msm_big;                       /* (not stored: over MSM_MAXB; the rest of cnt_msm[5]: the MSM_TOTB bound) */
static size_t msm_tot;
static uint64_t cnt_msm[8];                        /* [0] looked up, [1] hits, [2] same slot key, bytes differ, [3] no slot
                                                      of the key, [4] stored, [5] not stored (size / bound), [6] check
                                                      mismatches, [7] bytes compared (KB: >> 10 at the report) */
static int ms_vp_comp(Vtx *vt, int nv, const uint16_t *idx, int ni, int keepq);
static int ms_vp_memo(Vtx *vt, int nv, const uint16_t *idx, int ni, int keepq)
{
    const size_t vb = (size_t)nv * sizeof(Vtx), ib = idx ? (size_t)ni * 2 : 0;
    uint32_t a[4], z[2];
    memcpy(a, &vt[0], 16); memcpy(z, &vt[nv - 1], 8);
    uint32_t h = (uint32_t)nv * 0x9E3779B1u ^ (uint32_t)ni * 0x85EBCA77u ^ (uint32_t)keepq ^ (uint32_t)(idx != NULL) << 31;
    h = (h ^ a[0]) * 0xC2B2AE3Du; h = (h ^ a[1]) * 0x27D4EB2Fu; h = (h ^ a[2]) * 0x165667B1u; h = (h ^ a[3]) * 0x9E3779B1u;
    h = (h ^ z[0]) * 0x85EBCA77u; h = (h ^ z[1]) * 0xC2B2AE3Du; h ^= h >> 15;
    MsMemo *const set = &msm[(h >> 7) % MSM_SETS * MSM_WAYS];
    MsMemo *e = NULL;
    int keyed = 0;
    cnt_msm[0]++;
    for (int i = 0; i < MSM_WAYS; i++) {
        MsMemo *c = &set[i];
        if (!c->valid || c->h != h || c->nv != nv || c->ni != ni || c->keepq != keepq || c->ix != (idx != NULL)) continue;
        keyed = 1;
        cnt_msm[7] += vb + ib;
        if (memcmp(c->buf, vt, vb) || (ib && memcmp(c->buf + vb, idx, ib))) continue;
        e = c;
        break;
    }
    if (e) {
        e->age = ++msm_clock;
        cnt_msm[1]++;
        if (ff12_msvmemo == 1) {
            if (e->ch) memcpy(vt, e->buf + vb + ib, vb);
            return e->ch;
        }
        int ch = ms_vp_comp(vt, nv, idx, ni, keepq);   /* (2: check mode) */
        if (ch != e->ch || (ch && memcmp(vt, e->buf + vb + ib, vb))) {
            static int nlog;
            cnt_msm[6]++;
            if (nlog++ < 16) LOG("MSVMEMO MISMATCH f%llu: nv %d ni %d keepq %d: stored ch %d, computed %d\n",
                                 (unsigned long long)hle_frame, nv, ni, keepq, e->ch, ch);
        }
        return ch;
    }
    cnt_msm[keyed ? 2 : 3]++;
    const size_t need = vb + ib + vb;
    MsMemo *w = NULL;
    if (vb + ib <= MSM_MAXB) {
        w = &set[0];
        for (int i = 0; i < MSM_WAYS; i++) {
            if (!set[i].valid) { w = &set[i]; break; }
            if ((int32_t)(set[i].age - w->age) < 0) w = &set[i];
        }
        if (w->cap < need) {
            if (msm_tot - w->cap + need > MSM_TOTB) w = NULL;
            else {
                uint8_t *nb = realloc(w->buf, need);
                if (!nb) w = NULL;
                else { msm_tot += need - w->cap; w->buf = nb; w->cap = need; }
            }
        }
    }
    if (!w) { cnt_msm[5]++; cnt_msm_big += vb + ib > MSM_MAXB; return ms_vp_comp(vt, nv, idx, ni, keepq); }
    w->valid = 0;
    memcpy(w->buf, vt, vb);
    if (ib) memcpy(w->buf + vb, idx, ib);
    int ch = ms_vp_comp(vt, nv, idx, ni, keepq);
    if (ch) memcpy(w->buf + vb + ib, vt, vb);
    w->h = h; w->nv = nv; w->ni = ni; w->ix = idx != NULL; w->keepq = keepq; w->vb = vb; w->ch = ch; w->valid = 1; w->age = ++msm_clock;
    cnt_msm[4]++;
    return ch;
}
static void vp_set(const BeRt *r)
{
    float b = s_ms && (ff12_msaavp == 1 || ff12_msaavp == 4) ? -(0.5f - 1.0f / 64.0f) : 0.0f;
    sceGxmSetViewport(CTX, r->w / 2.0f + b, r->w / 2.0f, r->h / 2.0f + b, r->h / 2.0f, 0.5f, 0.5f);   /* y down, z 0..1 */
}
static SceGxmMultisampleMode ms_mode(void)
{
    return ff12_gpu_msaa >= 4 ? SCE_GXM_MULTISAMPLE_4X : ff12_gpu_msaa >= 2 ? SCE_GXM_MULTISAMPLE_2X : SCE_GXM_MULTISAMPLE_NONE;
}

static SceGxmTexture dummy_tex;                    /* bound to samplers a draw does not use, or when memory ran out */

static SceGxmRenderTarget *target_for(int w, int h, int ms)
{
    static struct { int w, h, ms; SceGxmRenderTarget *t; } ts[24];
    static int nts;
    for (int i = 0; i < nts; i++) if (ts[i].w == w && ts[i].h == h && ts[i].ms == ms) return ts[i].t;
    if (nts == 24) return NULL;
    SceGxmRenderTargetParams rp;
    memset(&rp, 0, sizeof rp);
    rp.width = (uint16_t)w;
    rp.height = (uint16_t)h;
    rp.scenesPerFrame = 8;                         /* scenes in flight on targets of this size (the maximum) */
    rp.multisampleMode = ms ? ms_mode() : SCE_GXM_MULTISAMPLE_NONE;
    rp.driverMemBlock = -1;
    SceGxmRenderTarget *t = NULL;
    int e = sceGxmCreateRenderTarget(&rp, &t);     /* (its driver memory: a block of main memory, made here) */
    if (e < 0) {                                   /* no target: the caller's BeRt would be drawn into as NULL */
        LOG("GPU: sceGxmCreateRenderTarget %dx%d: %08x\n", w, h, (unsigned)e);
        static char what[48];
        snprintf(what, sizeof what, "sceGxmCreateRenderTarget %dx%d", w, h);
        hle_vita_mem_fatal(what, 0, e);
    }
    char why[48];
    snprintf(why, sizeof why, "render target %dx%d%s made (%d sizes)", w, h, ms ? " multisampled" : "", nts + 1);
    hle_vita_mem_log(why);
    ts[nts].w = w; ts[nts].h = h; ts[nts].ms = ms; ts[nts].t = t;
    nts++;
    return t;
}

/* BE_P8 (--hwpal 1): P8_ABGR's palette entries are read as U8U8U8U8_ABGR texels are (R lowest byte), so a palette in
   the RGBA8 palette texture's byte order samples as the shader's lookup in it did */
static SceGxmTextureFormat tex_fmt(int fmt)
{
    return fmt == BE_L8 ? SCE_GXM_TEXTURE_FORMAT_L8 : fmt == BE_P8 ? SCE_GXM_TEXTURE_FORMAT_P8_ABGR
                                                                   : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
}
static void tex_setup(SceGxmTexture *t, void *mem, int fmt, int w, int h)
{
    sceGxmTextureInitLinear(t, mem, tex_fmt(fmt), (unsigned)w, (unsigned)h, 0);
    sceGxmTextureSetMinFilter(t, SCE_GXM_TEXTURE_FILTER_POINT);
    sceGxmTextureSetMagFilter(t, SCE_GXM_TEXTURE_FILTER_POINT);
    sceGxmTextureSetUAddrMode(t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    sceGxmTextureSetVAddrMode(t, SCE_GXM_TEXTURE_ADDR_CLAMP);
}

/* ------------------------------------------------------------------ programs */
static SceGxmProgram *vs_prog, *fs_prog;
static SceGxmShaderPatcherId fs_id;
/* a fragment shader and its parameters (NULL: the shader does not use it) */
typedef struct {
    SceGxmShaderPatcherId id;
    const SceGxmProgramParameter *tsize, *toff, *mode, *clamp, *atest, *afix, *palon, *sc, *prtsz, *fogc;
    const SceGxmProgramParameter *dof;             /* (--dofrt 2's u_dof[9]) */
    int s_tex, s_pal, s_pidx, s_prt;               /* sampler resource indices (-1: unused) */
    int s_tx[3];                                   /* (--tfrows: u_tex1..3, the P8 views of rows 2..4) */
    int s_texb;                                    /* (--mflush 128: u_texb, pass 2's texture) */
    int fast;                                      /* --gxmcache 1: the uniforms written directly (offsets checked) */
    int16_t o_tsize, o_toff, o_mode, o_clamp, o_atest, o_afix, o_palon, o_sc, o_fogc;   /* their offsets (floats; -1: unused) */
} Fs;
static Fs fs_uber, fs_uber_gpal;                  /* (fs_uber_gpal: --gpureint 1, id 0 when not compiled) */
/* --glyphbatch (BeDraw.rv): the GS vertex shader with the clamp rectangle per vertex and the uber shaders made over for
   it (rv_sub); compiled at init only when asked for; be_rv_ok: all of them compiled */
static SceGxmProgram *vsr_prog;
static SceGxmVertexProgram *vprog_r;
static const SceGxmProgramParameter *pr_scale;
static Fs fs_uber_rv, fs_uber_rv_gpal;
static int16_t vo_r = -1;
static int dr_rv;                                  /* draw_any's batch is a per-vertex clamp one */
/* --clutatlas (BeDraw.atl): the GS vertex shader with W = 1 and the palette atlas row a varying, and the uber shader made
   over for it (rv_sub); compiled at init only when asked for; be_atl_ok: both compiled */
static SceGxmProgram *vsa_prog;
static SceGxmVertexProgram *vprog_a;
static const SceGxmProgramParameter *pa_scale;
static Fs fs_uber_atl;
static int16_t vo_a = -1;
static int dr_atl;                                 /* draw_any's batch has the palette row per vertex */
/* --glyphbatch 2 (BeDraw.rv and .atl): the per-vertex clamp vertex shader that also splits the atlas row out of the
   rectangle's high bits, and the uber shader made over for both; compiled at init only when asked for */
static SceGxmProgram *vsra_prog;
static SceGxmVertexProgram *vprog_ra;
static const SceGxmProgramParameter *pra_scale;
static Fs fs_uber_rvatl;
static int16_t vo_ra = -1;
static int dr_ra;                                  /* draw_any's batch has both */
/* --fog 3 (BeDraw.fog): the GS vertex shader with W 1 and the vertex's F in a_w (vs_gfog_gxm); NULL: none (fog lost) */
static SceGxmProgram *vsf_prog;
static SceGxmVertexProgram *vprog_gf;
static const SceGxmProgramParameter *pgf_scale;
static int16_t vo_gf = -1;
static int dr_gf;                                  /* draw_any's batch is such a one */
static int is_uber(const Fs *f)
{
    return f == &fs_uber || f == &fs_uber_gpal || f == &fs_uber_rv || f == &fs_uber_rv_gpal || f == &fs_uber_atl ||
           f == &fs_uber_rvatl;
}
static SceGxmVertexProgram *vprog;
static SceGxmProgram *vsn_prog;                    /* the native render modes' vertex shader (NULL: none) */
static SceGxmVertexProgram *vprog_n;
static SceGxmVertexProgram *vprog_n32;             /* the same, its stream indexed by 32 bits (--cenv's static arena:
                                                      with INDEX_16BIT the GPU keeps only an index's low 16 bits) */
static const SceGxmProgramParameter *pn_scale, *pn_m[4], *pn_cs, *pn_par, *pn_xf, *pn_fog;
static SceGxmProgram *vsnl_prog;                   /* --envgpu: the lit env vertex shader (NULL: none) */
static SceGxmVertexProgram *vprog_nl;              /* (its stream indexed by 32 bits: the lit arena) */
static const SceGxmProgramParameter *pl_q[17];     /* u_scale, u_m0-3, u_cs, u_par, u_xf, u_fog, u_n0-2, u_l0-3, u_lp */
static int dr_lit;                                 /* draw_any's batch is a lit one (be_draw_lit_s) */
static SceGxmProgram *vsw_prog;                    /* --wgpu 1: the water surface's vertex shader (NULL: none) */
static SceGxmVertexProgram *vprog_w;
static const SceGxmProgramParameter *pw_q[11];     /* u_scale, u_m0-3, u_xf, u_wc, u_w1-4 */
static int16_t vo_w[11];
static int vfast_w;
static const BeWater *dr_w;                        /* draw_any's batch is a water one (be_draw_water): its uniforms */
static SceGxmProgram *vsw2_prog;                   /* --wg2 1 (W2a): vs_water2 (NULL: none) */
static SceGxmVertexProgram *vprog_w2;
static const SceGxmProgramParameter *pw2_q[12];    /* u_scale, u_m0-3, u_xf, u_wc, u_w1-4, u_g */
static int16_t vo_w2[12];
static int vfast_w2;
static const BeWaterSub *dr_ws, *dr_wsub;          /* (W2a) draw_any's sub-draws; the one whose uniforms are written */
static int dr_nws;
static int wr_n = 1, wr_end[64];                   /* (W2a) the batch's runs: their index ends (be_draw_water2) */
static SceGxmProgram *vss_prog;                    /* --sv7 1: vs_strip7 (NULL: none) */
static SceGxmVertexProgram *vprog_s7;
static const SceGxmProgramParameter *ps7_q[9];     /* u_scale, u_m0-3, u_cs, u_par, u_box, u_xf */
static int16_t vo_s7[9];
static int vfast_s7;
static SceGxmProgram *vsfu_prog;                   /* --mflush 16 (lane MFUSE): vs_fuse (NULL: none) */
static SceGxmVertexProgram *vprog_fu;
static const SceGxmProgramParameter *pfu_scale;
static int16_t vo_fu;
static int vfast_fu;
static int dr_fu;                                  /* draw_any's batch is a kind-9 one (be_draw_fuse; 2: be_draw_fuse2) */
static const BeFu2 *dr_fu2;                        /* (be_draw_fuse2: pass 2's texture, both rows) */
static SceGxmTexture fu2_txb;                      /* (its P8 view, as drawn) */
static uint64_t cnt_fu2_draws, cnt_fu2_odd;
static uint64_t cnt_fu_draws, cnt_fu_odd;
static const BeS7Sub *dr_s7, *dr_s7sub;            /* (--sv7) draw_any's sub-draws; the one whose uniforms are written */
static int dr_ns7;
extern int ff12_sv7;                               /* (ff12_nfx.c: --sv7) */
extern int ff12_sv8;                               /* (ff12_nfx.c: --sv8: vs_strip8 for both units' records) */
static const uint16_t *wr_ix[BE_WSUB_MAX];         /* (W2a) each sub-draw's index list (before the draw: an arena wait
                                                      ends scenes) */
static const BeLit *dr_l0, *dr_lk;                 /* its light: the draw's own, the run's being drawn */
static SceGxmProgram *vsn2_prog;                   /* render mode 2's vertex shader (NULL: none) */
static SceGxmVertexProgram *vprog_n2;
static const SceGxmProgramParameter *p2_scale, *p2_m[4], *p2_l[6], *p2_k[7], *p2_par, *p2_xf;
static const BeNative2 *du2;                       /* draw_any's render-mode-2 uniforms (its batch) */
/* --cchar: the character vertex shaders, [0] full (BE_CHAR_MAXMAT palette matrices, the drop rule: u_clip, CLP0), [1]
   small (12 matrices, no drop rule: the uniform buffer and outputs of before - most sub-draws); NULL: none. Their
   stream is indexed by 32 bits (the character arena). pcq: u_scale, u_m0-3, u_l0-5, u_k0-6, u_par, u_xf, u_skin,
   u_env, u_clip (the full one's); pcpal: u_bpal */
#define CC_SMALLMAT 12
static SceGxmProgram *vsc_progs[2];
static SceGxmVertexProgram *vprog_cs[2];
static const SceGxmProgramParameter *pcq[2][23], *pcpal[2];
#define vsc_prog vsc_progs[0]
#define vprog_c vprog_cs[0]
extern int ff12_c3diag;                           /* (ff12_gpu.c, diagnostic) */
extern BeRt *ff12_c3b_atl[2];
static int dr_char;                                /* draw_any's batch is a character one (be_draw_char): 1 the full
                                                      program, 2 the small one (the one set now) */
static int dr_cmix;                                /* a sub-draw of the batch needs the full one */
static uint64_t cnt_cc_full;                       /* (sub-draw passes with the full program) */
#define CC_FULL(sb) ((sb)->nmat > CC_SMALLMAT || (sb)->clip[3] > 0.5f)
static const BeCharSub *dr_subs, *dr_sub;          /* its sub-draws, the one whose uniforms are written */
static int dr_nsub;
static int dr_i32;                                 /* draw_any's indices are u32 (be_draw_native_s) */
static int gpd_vp;                                 /* (--gpdbg 2: the 1x1 viewport is set) */
static int dr_vp1, dr_vp_set;                      /* --envdiag 4: draw_any's batch into a 1x1 pixel viewport; set */
/* draw_any's batch state above is set by its callers (be_draw_char, _native2, _native_s, _lit_s) for the one draw they
   make. A draw the back-end makes of its own while that draw is being set up (self_copy's GPU copy, --fxfb 3's
   snapshot, --scshare 2's queue, be_rt_write's blit) is a GS draw and must not see it: saved and cleared around it.
   (du2fix 2026-11-16: self_copy kept dr_char, so the copy for a character batch sampling its own target went down
   cb_draw with du2 NULL - the tester's data abort in cb_vtmpl, build 1116-1706.) */
typedef struct {
    const BeNative2 *u2;
    const BeCharSub *subs, *sub;
    const BeLit *l0, *lk;
    const BeWater *w;
    const BeWaterSub *ws;
    const BeS7Sub *s7;
    int ch, cmix, nsub, lit, i32, vp1, nws, ns7, fu;
} DrSave;
static void dr_save(DrSave *s)
{
    s->u2 = du2; s->subs = dr_subs; s->sub = dr_sub; s->l0 = dr_l0; s->lk = dr_lk; s->w = dr_w; dr_w = NULL;
    s->ws = dr_ws; s->nws = dr_nws; dr_ws = dr_wsub = NULL; dr_nws = 0;
    s->s7 = dr_s7; s->ns7 = dr_ns7; dr_s7 = dr_s7sub = NULL; dr_ns7 = 0;
    s->fu = dr_fu; dr_fu = 0;
    s->ch = dr_char; s->cmix = dr_cmix; s->nsub = dr_nsub; s->lit = dr_lit; s->i32 = dr_i32; s->vp1 = dr_vp1;
    du2 = NULL; dr_subs = dr_sub = NULL; dr_l0 = dr_lk = NULL;
    dr_char = dr_cmix = dr_nsub = dr_lit = dr_i32 = dr_vp1 = 0;
}
static void dr_restore(const DrSave *s)
{
    du2 = s->u2; dr_subs = s->subs; dr_sub = s->sub; dr_l0 = s->l0; dr_lk = s->lk; dr_w = s->w; dr_ws = s->ws; dr_nws = s->nws;
    dr_s7 = s->s7; dr_ns7 = s->ns7;
    dr_fu = s->fu;
    dr_char = s->ch; dr_cmix = s->cmix; dr_nsub = s->nsub; dr_lit = s->lit; dr_i32 = s->i32; dr_vp1 = s->vp1;
}
static unsigned cnt_du2_lost;                      /* (never: draw_any_ with dr_char set and du2 NULL - the guard below) */
FF12_FB(du2lost, "gxm: character batch without its mode-2 uniforms (guard, no crash)", cnt_du2_lost)
static int vp_cur;                                 /* the vertex program set in the open scene: 0 GS, 1 native, 2 mode 2,
                                                      3 glyphs, 4 native with u32 indices (--cenv), 5 palette atlas,
                                                      6 characters (--cchar, u32 indices), 7 glyphs with the
                                                      palette atlas row (--glyphbatch 2) */
static const SceGxmProgramParameter *p_scale, *p_tsize, *p_toff, *p_mode, *p_clamp, *p_atest, *p_afix, *p_palon, *p_sc;
static unsigned s_tex, s_pal;
typedef struct { uint64_t key; SceGxmFragmentProgram *fp; } Fp;
static Fp fps[1024];                               /* by blend, colour mask and shader variant (open addressing) */
static int nfps;
#define FP_FAILED ((SceGxmFragmentProgram *)1)     /* (a key whose program the patcher refused: not asked again) */
static unsigned nfp_fail, nfp_full;                /* fragment programs refused (by key) / made past the table's end */
FF12_FB(fpfail, "shader: fragment program refused (draw lost)", nfp_fail)
FF12_FB(fpfull, "shader: fragment program table full", nfp_full)

static const SceGxmBlendFactor bfac[] = {
    SCE_GXM_BLEND_FACTOR_ZERO, SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_SRC_ALPHA,
    SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, SCE_GXM_BLEND_FACTOR_DST_ALPHA, SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
    SCE_GXM_BLEND_FACTOR_DST_COLOR};

/* ---- shader variants: the uber shader's code for one combination of the GS state it branches on, compiled on first
   use (the source made from the uber shader's own pieces); a variant that does not compile uses the uber shader */
extern int ff12_gpu_fsvar;                         /* --fsvar 0: the uber shader always (ff12_gpu.c) */
#define V_SC 1u                                    /* the scissor test (not the whole target) */
#define V_TEX 2u
#define V_FST 4u
#define V_WS(x) ((x) << 3)                         /* wrap S 0..3, wrap T 0..3 */
#define V_WT(x) ((x) << 5)
#define V_PAL (1u << 7)
#define V_CT24 (1u << 8)                           /* alpha from TEXA.TA0 (u_toff.z < 0) */
#define V_TFX(x) ((x) << 9)
#define V_TCC (1u << 11)
#define V_ATE (1u << 12)
#define V_ATST(x) ((x) << 13)
#define V_AINV (1u << 16)
#define V_AFIX(x) ((x) << 17)                      /* 1: u_afix < -1.5 (alpha as the colour), 2: u_afix >= 0,
                                                      3: -600 < u_afix < -400 (B = R, A = G) */
/* --onepass 1: the alpha test's second pass in the first one. The fragment program reads the target's pixel
   (__nativecolor, FRAGCOLOR) and writes it back where the test fails (V_OP 1: ZB_ONLY, the colour kept, the depth
   written as the draw writes it) or its alpha (V_OP 2: RGB_ONLY, no depth writes); so the blend and the colour mask
   are the shader's (V_BL..V_CM) and the fragment program has none */
#define V_OP(x) ((uint64_t)(x) << 19)
#define V_BL (1ull << 21)                          /* blending on */
#define V_BREV (1ull << 22)                        /* reverse subtract */
#define V_BS(x) ((uint64_t)(x) << 23)              /* BF_* source factor */
#define V_BD(x) ((uint64_t)(x) << 26)              /* BF_* destination factor */
#define V_CM(x) ((uint64_t)(x) << 29)              /* colour channels written */
#define V_GPAL (1ull << 33)                        /* --gpureint 1: palette entries from a target (u_palon 2) */
/* DATE (BeDraw.date 1 / 2): the fragment program reads the target's pixel (FRAGCOLOR) and discards where its alpha MSB
   (alpha 255 in the / 128 domain) is not DATM - per pixel in drawing order, as the GS tests it; like the one-pass
   variants it blends and masks in the shader (V_BL..V_CM) */
#define V_DATE(x) ((uint64_t)(x) << 34)
/* --twopass 1: the second pass of a two-pass alpha test (FB_ONLY / RGB_ONLY: no depth writes) without a discard: the
   fragment program reads the target's pixel and writes it back where the test passes (or outside the scissor), the
   blended colour where it fails; like the one-pass variants it blends and masks in the shader (V_BL..V_CM) */
#define V_P2 (1ull << 36)
/* --glyphbatch: the clamp rectangle per vertex (v_rc from the per-vertex clamp vertex shader; u_clamp a local of it) */
#define V_RV (1ull << 37)
/* --clutatlas: the palette atlas row per vertex (v_pr from the atlas vertex shader; the palette lookup in its row) */
#define V_ATL (1ull << 38)
/* --envdiag 3 (diagnostic, env draws only): a minimal shader - the vertex colour, no texture, no discard, no scissor */
#define V_MIN (1ull << 39)
/* --envmip: the texture's mip chain sampled (BeTex.texm: REPEAT addressing): a REPEAT axis (wrap 0) is not wrapped in
   the shader but by the sampler, so the coordinates stay continuous and the GPU's level of detail is right (the
   shader's wrap makes a jump at every repeat: the smallest level there). Texel for texel the same at level 0 (the
   texture's size is a power of two, TEX0's) */
#define V_MIP (1ull << 40)
#define V_DOF(x) ((uint64_t)(x) << 41)              /* --dofrt 2 (BeDraw.dof 1 / 2): the depth of field's own shaders */
/* --hrep (BeDraw.hrep): the same without mips - REPEAT axes wrapped by the sampler (a copy of the texture's control
   words with REPEAT addressing; hrep_ok: a power of two, sampled at its own size, no offset). Exact: uv is an integer
   texel number, (uv + 0.5) / n wraps to texel uv mod n */
static int hrep_ok(const BeDraw *d)
{
    const BeTex *t = d->tex;
    if (!d->hrep || !t || d->tex_rt || d->rv || d->atl || d->palon > 1.5f || t->mips > 1) return 0;
    int m = (int)d->mode[3];
    if ((m & 3) != 0 && ((m >> 2) & 3) != 0) return 0;   /* (no REPEAT axis) */
    if ((t->w & (t->w - 1)) || (t->h & (t->h - 1))) return 0;
    return d->tsize[0] == (float)t->w && d->tsize[1] == (float)t->h && d->tsize[2] == (float)t->w &&
           d->tsize[3] == (float)t->h && d->toff[0] == 0.0f && d->toff[1] == 0.0f;
}

/* --tvmemo 1 (uinat4, default 0): a filtered draw's view of its texture - the control words with LINEAR filters, REPEAT
   addressing where the sampler wraps, the P8 format and palette of the atlas row - kept by (source control words,
   palette address, those choices) in TVM_N slots and copied on a hit instead of made again (the same 16 bytes) */
int ff12_tvmemo = 1;   /* Vita default 1 (uinat4 TV, exact; with --uinat2 127 and --tf4sc 1: g13 +0.56 3/3) */
int ff12_tf4sc = 1;                                   /* --tf4sc 1 (uinat4, default 0): tf4_sub's REGION_REPEAT tiles kept as textures (TSC_N slots) */
#define TVM_N 8
static struct { SceGxmTexture src, out; const void *pal; unsigned fk; } tvm[TVM_N];
static unsigned tvm_clk, tvm_fk;
static uint64_t cnt_tvm[2];
/* --texfilt (BeDraw.filt): how a filtered draw samples. V_FLH: the sampler's bilinear (the control words copied with a
   LINEAR filter) at the continuous texel position, clamped to the texel centres CLAMP / REGION_CLAMP allow (both taps
   then stay inside: the same as the GS clamping each tap), a REPEAT axis wrapped by the sampler (the texture a power of
   two at its own size: hrep's conditions). A CLUT texture (L8, the palette a texture) is sampled through a P8 view of
   it with that palette (tf_p8view: the GPU's palette applied before it filters, as the GS's CLUT). V_FL4: four point
   taps in the shader, each wrapped / clamped as the GS wraps a tap and looked up in the palette, then weighted - for
   what the sampler cannot do: the palette atlas (--clutatlas: a row per vertex), --gpureint's entries, REGION_REPEAT,
   REPEAT without the sampler (--texfilt 4: always) */
#define V_FLH (1ull << 43)
#define V_FL4 (1ull << 44)
/* --tfrows (BeDraw.nprow 2..4): a bilinear atlas batch of several rows through a P8 view of each (u_tex, u_tex1..3);
   the vertex's row (v_pr.x, its slot after draw_any's remap: 0..n-1) chooses. x = n - 1 */
#define V_P8M(x) ((uint64_t)(x) << 46)
#define V_PINK (1ull << 48)                        /* --pinkfb: the draw went through a fallback - tinted magenta at the end
                                                      of the fragment shader (BeDraw.pink, or this back-end's own: a texfilt
                                                      4-tap draw). Never set with --pinkfb 0: the variants are as before */
/* --fog (BeDraw.fog): the GS's fogging after the texture function (ff12_gpu_shaders.h FS_FOG_CG): V_FOG with u_fogc
   (FOGCOL R G B, F); V_FOGV F per vertex instead - v_fog (F w) from the native vertex shader (TEXCOORD5), over v_pix.z
   (w): screen-linear. The uber shaders have no fog: a variant that does not compile loses it (counted) */
#define V_FOG (1ull << 49)
#define V_FOGV (1ull << 50)
/* --fsdiag N (batch 11 lane FS, DIAGNOSTIC bounds, default 0; the picture is wrong): 1 every STQ variant's texel
   coordinate without the per-pixel division (V_NOQ: v_stq.xy * u_tsize.xy); 2 no scissor test in any variant */
#define V_NOQ (1ull << 51)
/* --dread 2 (lane DREAD): a draw that samples its own target where it draws reads the target's pixel (FRAGCOLOR)
   instead of a copy of it (1x scenes only: sceGxm refuses target-reading programs in 2X / 4X scenes, 805b0003); it blends
   and masks in the shader (V_BL..V_CM) as the one-pass variants */
#define V_DST (1ull << 54)
#define V_BSF (1ull << 53)                         /* --bshade 1 (lane BSHADE): a textured MODULATE draw whose vertices all have RGB 128: the modulate is the
                                                      identity (floor(t * 128 / 128) = t for a byte t), so the texel goes out unrounded (the target's
                                                      store rounds it to the byte) and only the alpha keeps its floors; no clamp but the alpha's */
#define V_LENV (1ull << 55)                        /* --ustq 2 / 4 (lane USTQ): a MODULATE draw's lean combine - the texel times the vertex
                                                      colour * 255 / 128 unrounded, out as (x - 0.49) / 255 (the store's rounding ~ the
                                                      floor; up to ~1-2 levels off the GS's floors), the store saturating (no clamp); the
                                                      alpha exact (its floors kept). Bit 55 since 2026-12-14 (lane CHARGPU): it
                                                      was bit 54 = V_DST (--dread) - every lean variant read the target's pixel
                                                      instead of its texture (refused in the 4x frame: its draws lost; the
                                                      --ustq 18 Garuda env loss of 12-07), and V_DST draws took this lean
                                                      combine. test/vbits checks the bits */
extern int ff12_ustq;
/* --mflush 16 (lane MFUSE): a kind-9 batch's fused program - the texture block made twice (pass 1's colour and S T,
   pass 2's v_co2 / v_st2 with the same Q), out Cs1 * As1 + Cs2 * As2 with alpha As1 (blend ONE / ONE_MINUS_SRC_ALPHA:
   the GS's d (1 - As1) + Cs1 As1 + Cs2 As2 without pass 1's 8-bit rounding); each As as the UCHAR4 output register
   would hold min(A / 128, 1) */
#define V_FUSE (1ull << 56)
/* --mflush 128 (lane MFUSE2): with V_FUSE, pass 2's block samples its own texture u_texb (a P8 view of its palette row,
   the whole texture: its size in v_st2.zw, no offset), and pass 1's texture is a P8 view of its row (no palette lookup) */
#define V_FUSE2 (1ull << 57)
/* --mflush 512 (lane MFUSE2): after a fused batch, the same triangles again with only the alpha channel written, no blend:
   alpha = pass 2's As2 (the GS leaves As2 - FB_ONLY writes RGBA - where the fused draw left As1) */
#define V_FUA (1ull << 58)
static int dr_fua;
/* --mflush 1024 (DEBUG, lane MFUSE2): a two-texture batch drawn as each call's two passes (pass 1's term with blend
   SRC_ALPHA / ONE_MINUS_SRC_ALPHA, then pass 2's with SRC_ALPHA / ONE), through the same fused programs: bisects the
   fused draw's look (the single-draw blend vs the textures / palettes / plumbing) */
#define V_FUP(x) ((uint64_t)(x) << 59)
static int dr_fup;
#define V_TMIN (1ull << 52)                        /* --fsdiag 131072 / 262144 (BSHADE DEBUG): the texel straight out, no function / clamp maths */
int ff12_fsdiag;
static uint64_t cnt_fog_lost;
FF12_FB(foglost, "fog: variant failed (no fog)", cnt_fog_lost)
static SceGxmTexture p8m_tx[4];                    /* the draw's views (draw_any) */
static int p8m_n;
#define V_FLV (1ull << 45)                         /* (BeDraw.filt 2, glyph batches: point or bilinear per vertex, by
                                                      MINV's bit 15 - a point draw's position snapped to its texel's
                                                      centre, where the bilinear sampler returns that texel) */
extern int ff12_texfilt;
int ff12_tf_p8ok = 1;                              /* the device's P8 filters after the palette (--tfbench answers;
                                                      --texfilt 8: treat it as not: the 4 taps instead) */
static uint64_t cnt_tf[4], cnt_tf_p8v, cnt_tf_lost, cnt_tf_p8m;   /* filtered draws: -, sampler, 4 taps, -; P8 views; variant failed */
static int tf_rep_ok(const BeDraw *d)              /* a REPEAT axis can be the sampler's (as hrep_ok, any palette) */
{
    const BeTex *t = d->tex;
    if (d->tex_rt && !d->rv && (ff12_tf4_on() & 1)) {   /* (tf4tap: a target sampled at its own power-of-two size, no
                                                      offset: its texture wraps in the sampler as the GS wraps it) */
        int w = d->tex_rt->w, h = d->tex_rt->h;
        return !(w & (w - 1)) && !(h & (h - 1)) && d->tsize[0] == (float)w && d->tsize[1] == (float)h &&
               d->tsize[2] == (float)w && d->tsize[3] == (float)h && d->toff[0] == 0.0f && d->toff[1] == 0.0f;
    }
    if (!t || d->tex_rt || d->rv) return 0;
    if (d->mip && t->mips > 1) return 1;           /* (--envmip: the mip chain repeats already) */
    if ((t->w & (t->w - 1)) || (t->h & (t->h - 1))) return 0;
    return d->tsize[0] == (float)t->w && d->tsize[1] == (float)t->h && d->tsize[2] == (float)t->w &&
           d->tsize[3] == (float)t->h && d->toff[0] == 0.0f && d->toff[1] == 0.0f;
}
/* 0 point, 1 V_FLH, 2 V_FL4; *p8v: V_FLH through a P8 view of an L8 texture with the draw's palette */
static int tf_mode_(const BeDraw *d, int *p8v);
/* why the last tf_mode_ chose the taps (the stats): 1 REGION_REPEAT; REPEAT the sampler cannot wrap: 2 a target, 3 a glyph
   batch, 4 no texture, 5 not a power of two, 6 an offset, 7 sampled at another size; 8 --gpureint, 9 atlas rows, 10 other
   palette; 11 P8 */
static int tf_wbe;
static uint64_t tf_wbe_n[12], tf_wbe_i[12];
FF12_FB(tf0, "texfilt 4-tap: forced (--texfilt 4)", tf_wbe_n[0])
FF12_FB(tf1, "texfilt 4-tap: region repeat", tf_wbe_n[1])
FF12_FB(tf2, "texfilt 4-tap: repeat on a target", tf_wbe_n[2])
FF12_FB(tf3, "texfilt 4-tap: repeat in a glyph batch", tf_wbe_n[3])
FF12_FB(tf4, "texfilt 4-tap: repeat, no texture", tf_wbe_n[4])
FF12_FB(tf5, "texfilt 4-tap: repeat, not a power of 2", tf_wbe_n[5])
FF12_FB(tf6, "texfilt 4-tap: repeat with an offset", tf_wbe_n[6])
FF12_FB(tf7, "texfilt 4-tap: repeat at another size", tf_wbe_n[7])
FF12_FB(tf8, "texfilt 4-tap: gpureint palette", tf_wbe_n[8])
FF12_FB(tf9, "texfilt 4-tap: atlas rows", tf_wbe_n[9])
FF12_FB(tf10, "texfilt 4-tap: other palette", tf_wbe_n[10])
FF12_FB(tf11, "texfilt 4-tap: P8", tf_wbe_n[11])
FF12_FB(tflost, "texfilt: point (variant failed)", cnt_tf_lost)
static int tf_wbe_log = 20;
/* batch 2 lane B switches (default 0, parsed by ff12_b2b_arg from pack_main.c, read as plain ints):
   --bentry N (B2): bit 0 draw_any_'s entry: --tf4's flag read once, the --scshare tracker called only when it could do
   anything (its own first test inline); bit 1 tf_mode_ once per draw (the entry's tf4 test, variant_of twice, the
   texture filter block: 4 calls with the same answer);
   --bprog N (B4): bit 0 rclip_ok without the software divisions (a power-of-two N: the mask, the same for the
   non-negative edges it tests) and once per draw (draw_any_'s region clip and variant_of's V_SC);
   --buni N (B3): bit 0 the vertex default uniform block of the draws with a scale-only or a native program reused
   when its values equal the last one's; bit 1 the same for the fragment block; bit 2 2/w, 2/h once per target size.
   B1 (scene_begin's early return exists), B5 (cull set on change only in cb_draw) and B6 (cb_draw's batch template)
   need no code: see work/SMALL_WINS.md batch 2 lane B. */
static int b2b_entry = FF12_DEF_BENTRY, b2b_prog = FF12_DEF_BPROG, b2b_uni = FF12_DEF_BUNI;   /* (Vita defaults since batch 2) */
/* batch 4 lane Q switches (default 0 except --twtime, which is 1 as before; read as plain ints, parsed by ff12_b4q_arg, called from
   ff12_gpu.c's argument chain):
   --twtime 0 (Q1): be_tex_write's tw_us / orph_us stats timers (2 process-time calls a write) not taken
   --varmemo 1 (Q2): variant_of's draw-only part memoised per draw (see the code)
   --idxroom 1 (Q3): kind 2-5 draws' index copy straight into ring room
   --k2place 1 (Q4): kind-2 batches built in the back-end's batch room (switch in ff12_gpu.c; be_draw_batch2 here) */
static int b4q_twtime = FF12_DEF_TWTIME, b4q_varmemo = FF12_DEF_VARMEMO, b4q_idxroom;   /* (Vita defaults since batch 4) */
extern int ff12_pt_cur, ff12_ptdbg, ff12_ptlayer;   /* (batch 8 FX3, below) */
extern int ff12_shcasync, ff12_shcwarm;            /* (lane SHADERS, below) */
int ff12_b4q_arg(const char *a, const char *v)
{
    if (!strcmp(a, "--shcasync")) { ff12_shcasync = atoi(v); return 1; }   /* (lane SHADERS) */
    if (!strcmp(a, "--shcwarm")) { ff12_shcwarm = atoi(v); return 1; }
    /* --shcbg P,M,K[,N[,S]] (lane SHADERS): the background compile thread's priority, core mask, stack KB (0: kept); N 1 =
       the background path ignores the caches (debug: every variant compiles there); S: its card writes (hle_gxm_bg_save) */
    if (!strcmp(a, "--shcbg")) {
        int p = 0, m = 0, k = 0, n = 0, sv = -1;
        sscanf(v, "%i,%i,%i,%i,%i", &p, &m, &k, &n, &sv);
        if (sv >= 0) hle_gxm_bg_save = sv;
        if (p) hle_gxm_bg_prio = p;
        if (m) hle_gxm_bg_mask = m;
        if (k) hle_gxm_bg_stack_kb = k;
        hle_gxm_bg_nocache = n;
        return 1;
    }
    if (!strcmp(a, "--twtime")) { b4q_twtime = atoi(v); return 1; }
    if (!strcmp(a, "--varmemo")) { b4q_varmemo = atoi(v); return 1; }
    if (!strcmp(a, "--idxroom")) { b4q_idxroom = atoi(v); return 1; }
    if (!strcmp(a, "--msvown")) { ff12_msvown = atoi(v); return 1; }   /* (batch 6 lane V) */
    if (!strcmp(a, "--msvfast")) { ff12_msvfast = atoi(v); return 1; }
    if (!strcmp(a, "--msvmemo")) { ff12_msvmemo = atoi(v); return 1; }   /* (batch 7 lane MT) */
    if (!strcmp(a, "--btnof")) { ff12_btnof = atoi(v); return 1; }
    if (!strcmp(a, "--msvatlas")) { ff12_msvatlas = atoi(v); return 1; }
    if (!strcmp(a, "--tvmemo")) { ff12_tvmemo = atoi(v); return 1; }   /* (uinat4) */
    if (!strcmp(a, "--tf4sc")) { ff12_tf4sc = atoi(v); return 1; }   /* (uinat4) */
    if (!strcmp(a, "--hudbe")) { ff12_hudbe = atoi(v); return 1; }   /* (batch 12 lane HB) */
    if (!strcmp(a, "--hud1x")) { ff12_hud1x = atoi(v); return 1; }
    if (!strcmp(a, "--ptdbg")) { ff12_ptdbg = atoi(v); return 1; }   /* (batch 8 FX3) */
    if (!strcmp(a, "--ptlayer")) { ff12_ptlayer = atoi(v); return 1; }
    if (!strcmp(a, "--msaamenu")) { ff12_msaamenu = atoi(v); return 1; }   /* (batch 10 MZ1) */
    if (!strcmp(a, "--fblean")) { extern int ff12_fblean; ff12_fblean = atoi(v); return 1; }   /* (batch 10 GL1b) */
    if (!strcmp(a, "--fxg")) { extern int ff12_fxg; ff12_fxg = atoi(v); return 1; }   /* (FXG) */
    if (!strcmp(a, "--fbldbg")) { extern int ff12_fbldbg; ff12_fbldbg = atoi(v); return 1; }   /* (FXG, debug) */
    if (!strcmp(a, "--zview")) { extern int ff12_zview; ff12_zview = atoi(v); return 1; }   /* (batch 13 GP2/3) */
    if (!strcmp(a, "--gp4")) { extern int ff12_gp4; ff12_gp4 = atoi(v); return 1; }   /* (batch 13 GP4) */
    if (!strcmp(a, "--dread")) { extern int ff12_dread; ff12_dread = atoi(v); return 1; }   /* (lane DREAD) */
    if (!strcmp(a, "--dreadt")) { extern int ff12_dreadt; ff12_dreadt = atoi(v); return 1; }
    if (!strcmp(a, "--dreadh")) { extern int ff12_dreadh; ff12_dreadh = atoi(v); return 1; }
    if (!strcmp(a, "--dreadcen")) { extern int ff12_dreadcen; ff12_dreadcen = atoi(v); return 1; }   /* (lane DREAD census) */
    if (!strcmp(a, "--gp4dbg")) { extern int ff12_gp4dbg; ff12_gp4dbg = atoi(v); return 1; }   /* (batch 13 GP4) */
    if (!strcmp(a, "--cpdbg")) { extern int ff12_cpdbg; ff12_cpdbg = atoi(v); return 1; }   /* (lane COPY, debug) */
    if (!strcmp(a, "--cpd")) { extern int ff12_cpd; ff12_cpd = atoi(v); return 1; }   /* (lane COPY) */
    if (!strcmp(a, "--zro")) { extern int ff12_zro; ff12_zro = atoi(v); return 1; }   /* (batch 13 GP1) */
    if (!strcmp(a, "--gpdbg")) { extern int ff12_gpdbg; ff12_gpdbg = atoi(v); if (ff12_gpdbg) ff12_gsp_on = 1; return 1; }   /* (batch 13 GP) */
    if (!strcmp(a, "--mdskip")) { ff12_mdskip = atoi(v); return 1; }   /* (batch 11 lane MD) */
    if (!strcmp(a, "--mdcen")) { ff12_mdcen = atoi(v); return 1; }
    if (!strcmp(a, "--mdload")) { ff12_mdload = atoi(v); return 1; }
    if (!strcmp(a, "--mdprof")) { extern int ff12_mdprof; ff12_mdprof = atoi(v); return 1; }   /* (batch 14 MZ, debug) */
    return 0;
}
int ff12_b2b_arg(const char *a, const char *v)
{
    if (!strcmp(a, "--bentry")) { b2b_entry = atoi(v); return 1; }
    if (!strcmp(a, "--bprog")) { b2b_prog = atoi(v); return 1; }
    if (!strcmp(a, "--buni")) { b2b_uni = atoi(v); return 1; }
    return 0;
}
/* per-draw memos (draw_any_ only: mm_in > 0; the pointer of the BeDraw the answer is for - draw_any_ copies a BeDraw
   it changes, and every entry and exit of draw_any_ drops it, so a pointer reused by a later draw never hits) */
static int mm_in;
static const BeDraw *mm_d;
static unsigned mm_ok;                             /* bit 0 tf_mode_, bit 1 rclip_ok */
static int mm_tf_r, mm_tf_p8, mm_tf_wbe, mm_rc_r;
static uint64_t cnt_b2b[12];                       /* tf_mode_ memo hits / computed, rclip_ok memo hits / computed, vertex blocks
                                                      reused / written, fragment blocks reused / written, sc_track calls
                                                      skipped, scene_begin calls */
static int b2b_tf4 = -1;
static inline int b2b_tf4_on(void)                 /* (--bentry 1: ff12_tf4_on read once, at the first draw) */
{
    if (b2b_tf4 < 0) { extern int ff12_tf4_on(void); b2b_tf4 = ff12_tf4_on() != 0; }
    return b2b_tf4;
}
static inline int mm_enter(void)                   /* (draw_any_'s entry: the memos on only when a switch asks) */
{
    if (!((b2b_entry & 2) || (b2b_prog & 1) || b4q_varmemo > 0)) return 0;
    mm_in++; mm_d = NULL; mm_ok = 0;
    return 1;
}
static inline void mm_leave(int *on) { if (*on) { mm_in--; mm_d = NULL; mm_ok = 0; } }
static inline int mm_chk(const BeDraw *d, unsigned bit)
{
    if (!mm_in) return 0;
    if (mm_d != d) { mm_d = d; mm_ok = 0; }
    return (mm_ok & bit) != 0;
}
static uint64_t cnt_pink_d;                        /* --pinkfb: draws marked by the front end (BeDraw.pink) */
static int tf_mode(const BeDraw *d, int *p8v)
{
    int r = tf_mode_(d, p8v);
    if ((ff12_texfilt & 32) || (r == 2 && (ff12_texfilt & 16))) { *p8v = 0; r = 0; }   /* (diagnostics: 32 all, 16 the
                                                      taps' draws sampled point; the front end as with 1) */
    return r;
}
static int tf_mode_raw(const BeDraw *d, int *p8v);
static int tf_mode_(const BeDraw *d, int *p8v)
{
    if (!(b2b_entry & 2) || !d->filt) return tf_mode_raw(d, p8v);   /* (a draw with no filter answers 0 at once) */
    if (mm_chk(d, 1)) { *p8v = mm_tf_p8; tf_wbe = mm_tf_wbe; cnt_b2b[0]++; return mm_tf_r; }
    int r = tf_mode_raw(d, p8v);
    if (mm_in) { mm_tf_r = r; mm_tf_p8 = *p8v; mm_tf_wbe = tf_wbe; mm_ok |= 1; cnt_b2b[1]++; }
    return r;
}
static int tf_mode_raw(const BeDraw *d, int *p8v)
{
    *p8v = 0;
    if (!d->filt || d->toff[3] < 0.5f || d->dof || d->shuf || (!d->tex && !d->tex_rt)) return 0;
    int m = (int)d->mode[3], ws = m & 3, wt = (m >> 2) & 3;
    if (ff12_texfilt & 4) { tf_wbe = 0; return 2; }   /* (diagnostic: the shader's taps always; why 0: --loudfb's "forced") */
    if (ws == 3 || wt == 3) { tf_wbe = 1; return 2; }
    if ((ws == 0 || wt == 0) && !tf_rep_ok(d)) {
        tf_wbe = d->tex_rt ? 2 : d->rv ? 3 : !d->tex ? 4 : ((d->tex->w & (d->tex->w - 1)) || (d->tex->h & (d->tex->h - 1))) ? 5 :
                 (d->toff[0] != 0.0f || d->toff[1] != 0.0f) ? 6 : 7;   /* (7: tsize not the texture's size) */
        return 2;
    }
    if (d->palon > 0.5f) {                         /* the shader's palette: a P8 view, or the taps */
        int pm = d->atl && !d->prow && d->nprow >= 2 && d->nprow <= 4;   /* (--tfrows: a view per row) */
        tf_wbe = d->palon > 1.5f ? 8 : (d->atl && !d->prow && !pm) ? 9 : 10;
        if (d->palon > 1.5f || (d->atl && !d->prow && !pm) || !d->tex || d->tex->fmt != BE_L8 || !d->pal || !d->pal->mem ||
            ((uintptr_t)d->pal->mem & (SCE_GXM_PALETTE_ALIGNMENT - 1)) || !ff12_tf_p8ok || (ff12_texfilt & 8)) return 2;
        *p8v = 1;
        return 1;
    }
    if (d->tex && d->tex->fmt == BE_P8 && (!ff12_tf_p8ok || (ff12_texfilt & 8))) { tf_wbe = 11; return 2; }   /* (P8: the 4 taps
                                                      read colours) */
    return 1;
}

/* --rclip N (default 0): a scissor whose edges are on multiples of N pixels (N > 0; 32: GXM's tiles, the region clip's
   granularity as this back-end's notes have it) is drawn with the region clip (sceGxmSetRegionClip, outside clipped)
   instead of the shader's test - no discard, so opaque draws keep the GPU's hidden-surface removal. Exact where the
   region clip is pixel-exact at that alignment (--rclip 1 on the device answers whether it is per pixel: compare the
   picture). The shader's scissor uses the same pixels (v_pix = the window position: the viewport maps clip space onto
   the target 1:1) */
int ff12_rclip = FF12_DEF_RCLIP;
static int rclip_ok_raw(const BeDraw *d)
{
    int n = ff12_rclip;
    if (n <= 0 || d->shuf || d->sw <= 0 || d->sh <= 0) return 0;
    int x0 = d->sx < 0 ? 0 : d->sx, y0 = d->sy < 0 ? 0 : d->sy;
    int x1 = d->sx + d->sw > d->rt->w ? d->rt->w : d->sx + d->sw, y1 = d->sy + d->sh > d->rt->h ? d->rt->h : d->sy + d->sh;
    if (x1 <= x0 || y1 <= y0) return 0;
    /* (an edge at the target's own edge needs no alignment) */
    if ((b2b_prog & 1) && !(n & (n - 1))) {        /* (--bprog: the edges are > 0 here; a power of two: the mask, no software division) */
        const int mk = n - 1;
        return !(x0 & mk) && !(y0 & mk) && (!(x1 & mk) || x1 == d->rt->w) && (!(y1 & mk) || y1 == d->rt->h);
    }
    return x0 % n == 0 && y0 % n == 0 && (x1 % n == 0 || x1 == d->rt->w) && (y1 % n == 0 || y1 == d->rt->h);
}
static int rclip_ok(const BeDraw *d)
{
    if (!(b2b_prog & 1)) return rclip_ok_raw(d);
    if (mm_chk(d, 2)) { cnt_b2b[2]++; return mm_rc_r; }
    int r = rclip_ok_raw(d);
    if (mm_in) { mm_rc_r = r; mm_ok |= 2; cnt_b2b[3]++; }
    return r;
}
/* op: 0 none, 1 the back-end's one pass (--onepass), 3 the channel shuffle, 4 a second pass reading the target */
static uint64_t mm_vb;                             /* --varmemo: variant_base's answer for mm_d (mm_ok bit 2) */
static uint64_t cnt_b4q[2];                        /* --varmemo: variant_base memo hits / computed */
/* the part of variant_of that depends on the draw alone (not on atest, op, cmask), after its early returns */
static uint64_t variant_base(const BeDraw *d)
{
    uint64_t v = 0;
    int pk = ff12_pinkfb && d->pink;               /* (--pinkfb: a mark from the front end) */
    if (!(d->sx <= 0 && d->sy <= 0 && d->sx + d->sw >= d->rt->w && d->sy + d->sh >= d->rt->h) &&
        !(d->env && ff12_envdiag == 6) && !rclip_ok(d) && !d->scin) v |= V_SC;   /* (--envsc: proven inside) */   /* (--envdiag 6, diagnostic: the env without its
                                                      scissor test; --rclip: the region clip does it) */
    if (d->toff[3] > 0.5f) {
        v |= V_TEX;
        if (d->mode[2] > 0.5f) v |= V_FST;
        else if ((ff12_fsdiag & 1) || d->q1) v |= V_NOQ;   /* (--fsdiag 1, diagnostic; --ustq 1: BeDraw.q1, every Q 1.0 - the
                                                      GPU's interpolation of a constant 1 is 1, S / Q = S: exact up to rounding) */
        int m = (int)d->mode[3];
        v |= V_WS((uint32_t)(m & 3)) | V_WT((uint32_t)((m >> 2) & 3));
        int p8v, fl = tf_mode(d, &p8v);           /* (--texfilt) */
        if (fl) v |= fl == 1 ? V_FLH : V_FL4;
        pk |= (ff12_pinkfb & PK_BE) && fl == 2;    /* (--pinkfb: the 4 taps are a fallback - tf_wbe says why) */
        if (fl == 1 && p8v && d->atl && !d->prow && d->nprow >= 2) v |= V_P8M((uint64_t)(d->nprow - 1));   /* (--tfrows) */
        if (d->filt == 2 && d->rv) v |= V_FLV;    /* (a glyph batch: its vertices carry the flag, point or not) */
        if (d->palon > 0.5f && !p8v) v |= V_PAL;
        if (d->palon > 1.5f && d->pidx && d->pal_rt) v |= V_GPAL;
        if (d->toff[2] < 0.0f) v |= V_CT24;
        int tfx = (int)d->mode[0];
        v |= V_TFX((uint32_t)(tfx & 3));
        if (d->mode[1] > 0.5f) v |= V_TCC;
        if (d->rv) v |= V_RV;
        if (((d->mip && d->tex && d->tex->mips > 1 && !d->rv) || hrep_ok(d)) && fl != 2) v |= V_MIP;   /* (V_MIP: --envmip,
                                                      --hrep; not with the 4 taps: they wrap themselves) */
    }
    int p8x, flx = tf_mode(d, &p8x);
    if (d->atl && (d->rv ? vprog_ra != NULL : vprog_a != NULL) && !(flx == 1 && p8x)) v |= V_ATL;   /* (--glyphbatch 2:
                                                      with V_RV; --texfilt's P8 view of one row: no lookup) */
    if (d->afix < -400.0f && d->afix > -600.0f) v |= V_AFIX(3u);
    else if (d->afix < -1.5f) v |= V_AFIX(1u);
    else if (d->afix >= 0.0f) v |= V_AFIX(2u);
    if (d->date) v |= V_DATE((uint64_t)(d->date & 3));
    if (pk) v |= V_PINK;
    if (d->fog) v |= V_FOG | (d->fog != 2 ? V_FOGV : 0);   /* (--fog: 1 and 3 per vertex, 2 the FOG register) */
    if (ff12_fsdiag & 2) v &= ~(uint64_t)V_SC;     /* (--fsdiag 2, diagnostic) */
    return v;
}
#ifdef HLE_VITA
int ff12_bshade = 3;   /* Vita default (lane BSHADE: flat-128 MODULATE fast path, byte-identical with --gscol 1; board slow stretch +5) */
#else
int ff12_bshade;
#endif
//                                  /* (bit 0 the fast path; bit 1: with the texel rounded, bit-exact) */
/* --bshade 1 (lane BSHADE, default 0): per draw (draw_any_), bs_flat = a textured MODULATE batch of GS vertices (Vtx) all with RGB 128 (and no fog):
   variant_of adds V_BSF (the identity modulate, unrounded texel). Counted: draws / vertices of such batches. */
static int bs_flat;
static uint64_t cnt_bs[3];                         /* batches scanned, flat 128 batches, their vertices */
FF12_FB(bshade, "bshade: flat-128 textured batches on the fast fragment program", cnt_bs[1])
static void bs_leave(int *x) { (void)x; bs_flat = 0; }
static void bs_scan(const BeDraw *d, const void *v, size_t vbytes, const BeNative *u)
{
    if (!ff12_bshade || u || du2 || !(d->toff[3] > 0.5f) || d->env || d->dof || d->shuf || (int)d->mode[0] != 0 || d->fog ||
        vbytes < 32 || (vbytes & 31))
        return;
    const uint8_t *p = (const uint8_t *)v + 12;    /* Vtx.c */
    size_t nv = vbytes / 32;
    cnt_bs[0]++;
    for (size_t i = 0; i < nv; i++, p += 32)
        if (p[0] != 128 || p[1] != 128 || p[2] != 128) return;
    bs_flat = 1;
    cnt_bs[1]++; cnt_bs[2] += nv;
}
/* op: 0 none, 1 the back-end's one pass (--onepass), 3 the channel shuffle, 4 a second pass reading the target */
static uint64_t variant_of(const BeDraw *d, const float *atest, int op, int cmask)
{
    uint64_t v;
    if (d->shuf) return V_OP(3);                   /* the channel shuffle in place (nothing else of the state) */
    if (d->dof) return V_DOF((uint64_t)(d->dof & 3));   /* (--dofrt 2: its shader; no scissor test, no alpha test) */
    if (d->env && ff12_envdiag == 3) return V_MIN; /* (diagnostic) */
    if (__builtin_expect(d->fxp && (ff12_fxpdbg & 1), 0)) return V_MIN;   /* (--fxpdbg 1, lane FXP DEBUG bound: the class's
                                                      draws the vertex colour only; pixels, blending, draws kept) */
    if (b4q_varmemo > 0 && mm_chk(d, 4)) { v = mm_vb; cnt_b4q[0]++; }
    else {
        v = variant_base(d);
        if (b4q_varmemo > 0 && mm_in) { mm_vb = v; mm_ok |= 4; cnt_b4q[1]++; }
    }
    if (__builtin_expect(bs_flat, 0) && (v & V_TEX) && !((v >> 9) & 3) && !(v & (V_FL4 | V_FOG | V_FOGV | V_MIN | V_TMIN))) {
        const uint64_t lean = V_TEX | V_FST | V_WS(3) | V_WT(3) | V_FLH | V_TCC | V_SC;   /* (the --ptlayer lean draws keep their own shader) */
        if (!(ff12_pt_cur && ff12_ptlayer == 1 && !(v & ~lean))) v |= V_BSF;
    }
    if (__builtin_expect(ff12_ustq & 6, 0) && (v & V_TEX) && !(v & V_FST) && !((v >> 9) & 3) && !op && !d->date &&
        !(v & (V_PAL | V_GPAL | V_FL4 | V_TMIN | V_BSF | V_MIN | V_AFIX(3u))) && (d->env ? (ff12_ustq & 2) : (ff12_ustq & 4)))
        v |= V_LENV;                               /* (--ustq 2: the env's STQ modulate draws; 4: the other STQ ones) */
    if (atest[0] > 0.5f) {
        v |= V_ATE | V_ATST((uint32_t)((int)atest[1] & 7));
        if (atest[3] > 0.5f) v |= V_AINV;
    }
    if (op || d->date) {
        if (op == 4) v |= V_P2;
        else if (op) v |= V_OP(d->pass2 == 1 ? 1 : 2);
        v |= V_CM((unsigned)cmask & 15);
        if (d->blend) v |= V_BL | (d->beq == BE_REVSUB ? V_BREV : 0) | V_BS((unsigned)d->bsrc & 7) | V_BD((unsigned)d->bdst & 7);
    }
    if (__builtin_expect(ff12_fsdiag & 0x7fff8, 0)) {   /* (--fsdiag 8..512, batch-19 BSHADE DEBUG bound: the minimal program for the draws of
                                                      these classes only (an OR of the bits; wrong picture): 8 V_PAL (the shader's palette
                                                      lookup), 16 V_FL4 (4 taps), 32 V_FLH (sampler bilinear), 64 V_ATL (atlas row per
                                                      vertex), 128 V_RV (glyph / rectangle batch), 256 V_ATE (alpha test), 512 V_TEX with
                                                      no V_PAL (RGBA8 / hardware P8)) */
        int c = ((v & V_PAL) ? 8 : 0) | ((v & V_FL4) ? 16 : 0) | ((v & V_FLH) ? 32 : 0) | ((v & V_ATL) ? 64 : 0) |
                ((v & V_RV) ? 128 : 0) | ((v & V_ATE) ? 256 : 0) | (((v & V_TEX) && !(v & V_PAL)) ? 512 : 0);
        c |= ((v & V_P8M(3)) ? 1024 : 0) | ((v & V_FLV) ? 2048 : 0) | (((v & V_TEX) && !(v & V_FST)) ? 4096 : 0) |
             (((v & V_FLH) && !(v & V_RV) && !(v & V_P8M(3))) ? 8192 : 0);   /* (1024 two or more views, 2048 per-vertex point / bilinear,
                                                      4096 per-pixel division, 8192 one view; then by the texture's area: 16384 >= 512 x 512,
                                                      65536 in between, 32768 <= 128 x 128) */
        if ((v & V_TEX) && d->tex) { unsigned ar = (unsigned)(d->tex->w * d->tex->h); c |= ar >= 262144u ? 16384 : ar <= 16384u ? 32768 : 65536; }
        if ((v & V_TEX) && (((ff12_fsdiag & 131072) && (v & V_FLH)) || (ff12_fsdiag & 262144))) v |= V_TMIN;   /* (131072: sampler-bilinear draws; 262144: every textured one) */
        if (c & ff12_fsdiag & 0x1fff8) return V_MIN;
    }
    if (dr_fu == 2) v = (v & ~(uint64_t)(V_LENV | V_BSF | V_PAL | V_ATL | V_GPAL | V_P8M(3))) | V_FUSE | V_FUSE2;   /* (--mflush 128) */
    if (dr_fu && dr_fua) v |= V_FUA;               /* (--mflush 512: the alpha pass) */
    if (dr_fu && dr_fup) v |= V_FUP((uint64_t)dr_fup);   /* (--mflush 1024) */
    else if (dr_fu) v = (v & ~(uint64_t)(V_LENV | V_BSF)) | V_FUSE;   /* (--mflush 16: the exact combine, twice) */
    return v;
}

static void cat(char **o, const char *s) { size_t n = strlen(s); memcpy(*o, s, n); *o += n; **o = 0; }
/* --mflush 16: the text made since b0 (the colour and texture block: c from v_col and v_stq) made into two scoped blocks -
   c1 from v_col / v_stq.xy, c2 from v_co2 / v_st2.xy (Q: v_stq.z for both) - then c = c1 for what follows */
static void fu_sub(char **o, const char *src, const char *const *from, const char *const *to, int n)
{
    for (const char *p = src; *p;) {
        int k = 0;
        while (k < n && strncmp(p, from[k], strlen(from[k]))) k++;
        if (k < n) { cat(o, to[k]); p += strlen(from[k]); }
        else { **o = *p++; (*o)++; **o = 0; }
    }
}
static void fu_twice(char *b0, char **o, int two)
{
    static char blk[8192];
    size_t n = (size_t)(*o - b0);
    if (n >= sizeof blk) n = sizeof blk - 1;
    memcpy(blk, b0, n); blk[n] = 0;
    *o = b0; **o = 0;
    cat(o, "  float4 c1, c2;\n  {\n");
    cat(o, blk);
    cat(o, "  c1 = c;\n  }\n  {\n");
    /* (--mflush 128: pass 2's texture - u_texb, whole, its size in v_st2.zw: no offset; longest names first) */
    static const char *const f1[2] = {"v_col", "v_stq.xy"}, *const t1[2] = {"v_co2", "v_st2.xy"};
    static const char *const f2[8] = {"v_col", "v_stq.xy", "u_tex,", "u_tsize.xy", "u_tsize.zw", "u_tsize.x", "u_tsize.y",
                                      "u_toff.xy"};
    static const char *const t2[8] = {"v_co2", "v_st2.xy", "u_texb,", "v_st2.zw", "v_st2.zw", "v_st2.z", "v_st2.w",
                                      "float2(0.0, 0.0)"};
    if (two) fu_sub(o, blk, f2, t2, 8);
    else fu_sub(o, blk, f1, t1, 2);
    cat(o, "  c2 = c;\n  }\n  float4 c = c1;\n");
}
static void variant_src(char *buf, uint64_t v)
{
    char *o = buf;
    int op = (int)((v >> 19) & 3);
    if (v & V_DOF(3)) { cat(&o, ((v >> 41) & 3) == 1 ? fs_dof1_gxm : fs_dof2_gxm); return; }   /* (--dofrt 2) */
    if (v & V_MIN) {                               /* --envdiag 3 (diagnostic): the vertex colour only */
        cat(&o, "float4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1, float3 v_pix : TEXCOORD2) : COLOR {\n"
                "  return float4(floor(v_col.rgb) / 255.0, 0.5);\n}\n");
        return;
    }
    if (op == 3) {                                 /* BeDraw.shuf: B = R, A = G (as a target's alpha: / 128, clamped) */
        cat(&o, "__nativecolor __regformat unsigned char4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1,\n"
                "            float3 v_pix : TEXCOORD2, __regformat unsigned char4 dst : FRAGCOLOR) : COLOR {\n"
                "  float4 d = float4(dst);\n"
                "  float a = floor(min(d.g / 128.0, 1.0) * 255.0 + 0.5);\n"
                "  return unsigned char4(float4(d.r, d.g, d.r, a));\n}\n");
        return;
    }
    int date = (int)((v >> 34) & 3), p2 = (v & V_P2) != 0, rd = op || date || p2 || (v & V_DST) != 0;   /* rd: it reads the target */
    cat(&o, "float wrapc(float x, float n) { return x - n * floor(x / n); }\n");
    cat(&o, rd ? "__nativecolor __regformat unsigned char4 main(" : "float4 main(");
    cat(&o, "float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1, float3 v_pix : TEXCOORD2,\n");
    if (v & V_FUSE) cat(&o, "            float4 v_co2 : TEXCOORD3, float4 v_st2 : TEXCOORD4,\n");   /* (--mflush 16) */
    if (v & V_FOGV) cat(&o, "            float v_fog : TEXCOORD5,\n");   /* (--fog: the native vertex shader's) */
    if (v & V_RV) cat(&o, "            float4 v_rc : TEXCOORD3,\n");
    if ((v & V_RV) && (v & V_ATL)) cat(&o, "            float4 v_pr : TEXCOORD4,\n");   /* (--glyphbatch 2) */
    else if (v & V_ATL) cat(&o, "            float4 v_pr : TEXCOORD3,\n");
    else if (v & V_P8M(3)) cat(&o, (v & V_RV) ? "            float4 v_pr : TEXCOORD4,\n" : "            float4 v_pr : TEXCOORD3,\n");
    int p8m = (int)((v >> 46) & 3);                /* (--tfrows: the extra views) */
    if (rd) cat(&o, "            __regformat unsigned char4 dst : FRAGCOLOR,\n");
    cat(&o, (v & V_RV) ? "            uniform sampler2D u_tex, uniform float4 u_tsize, uniform float4 u_toff,\n"
                       : "            uniform sampler2D u_tex, uniform float4 u_tsize, uniform float4 u_toff, uniform float4 u_clamp,\n");
    cat(&o, "            uniform float4 u_atest, uniform float u_afix, uniform sampler2D u_pal, uniform float4 u_sc");
    if (v & V_FOG) cat(&o, ", uniform float4 u_fogc");
    if (v & V_FUSE2) cat(&o, ", uniform sampler2D u_texb");   /* (--mflush 128) */
    if (p8m >= 1) cat(&o, ", uniform sampler2D u_tex1");
    if (p8m >= 2) cat(&o, ", uniform sampler2D u_tex2");
    if (p8m >= 3) cat(&o, ", uniform sampler2D u_tex3");
    cat(&o, (v & V_GPAL) ? ",\n            uniform sampler2D u_pidx, uniform sampler2D u_prt, uniform float4 u_prtsz) : COLOR {\n"
                         : ") : COLOR {\n");
    if (p2) cat(&o, "  float keep = 0.0;\n");   /* (--twopass 1: outside the scissor the pixel is kept, not discarded) */
    if ((v & V_SC) && p2)
        cat(&o, "  { float2 p = floor(v_pix.xy / v_pix.z); if (p.x < u_sc.x || p.y < u_sc.y || p.x >= u_sc.z || p.y >= u_sc.w) keep = 1.0; }\n");
    else if (v & V_SC)
        cat(&o, "  { float2 p = floor(v_pix.xy / v_pix.z); if (p.x < u_sc.x || p.y < u_sc.y || p.x >= u_sc.z || p.y >= u_sc.w) discard; }\n");
    if (date) cat(&o, date == 1 ? "  if (float4(dst).a > 254.5) discard;\n" : "  if (float4(dst).a < 254.5) discard;\n");
    char *fu_b0 = o;                               /* (--mflush 16: the texture block, made twice below) */
    cat(&o, ((v & V_LENV) && (ff12_ustq & 16)) ? "  float4 c = float4(v_col.rgb, floor(v_col.a));\n"   /* (--ustq +16: the lean combine's
                                                      colour unfloored) */
                                               : "  float4 c = floor(v_col);\n");
    if (v & V_TEX) {
        if (v & V_DST) cat(&o, "  float4 t = float4(dst) / 255.0;\n");   /* (--dread 2: the pixel itself, not a copy) */
        else {
        if (v & V_RV) cat(&o, (v & V_FLV) ? RV_LOCAL_FLV_CG : RV_LOCAL_CG);
        static const char *const ws[4] = {"  uv.x = wrapc(uv.x, u_tsize.x);\n", "  uv.x = clamp(uv.x, 0.0, u_tsize.x - 1.0);\n",
                                          "  uv.x = clamp(uv.x, u_clamp.x, u_clamp.y);\n",
                                          "  uv.x = wrapc(uv.x, u_clamp.x + 1.0) + u_clamp.y;\n"};
        static const char *const wt[4] = {"  uv.y = wrapc(uv.y, u_tsize.y);\n", "  uv.y = clamp(uv.y, 0.0, u_tsize.y - 1.0);\n",
                                          "  uv.y = clamp(uv.y, u_clamp.z, u_clamp.w);\n",
                                          "  uv.y = wrapc(uv.y, u_clamp.z + 1.0) + u_clamp.w;\n"};
        const char *uvc = (v & V_FST) ? "v_stq.xy" : (v & V_NOQ) ? "v_stq.xy * u_tsize.xy" : "v_stq.xy / v_stq.z * u_tsize.xy";
        if (v & V_FLH) {                           /* --texfilt: the sampler's bilinear, the position clamped to the
                                                      texel centres the GS's clamp allows (both taps inside) */
            static const char *const hs[3] = {"", "  uv.x = clamp(uv.x, 0.5, u_tsize.x - 0.5);\n",
                                              "  uv.x = clamp(uv.x, u_clamp.x + 0.5, u_clamp.y + 0.5);\n"};
            static const char *const ht[3] = {"", "  uv.y = clamp(uv.y, 0.5, u_tsize.y - 0.5);\n",
                                              "  uv.y = clamp(uv.y, u_clamp.z + 0.5, u_clamp.w + 0.5);\n"};
            if (v & V_FLV) {                       /* (per vertex: the point position first, a texel's centre) */
                cat(&o, "  float2 uv = floor("); cat(&o, uvc); cat(&o, ");\n");
                cat(&o, ws[(v >> 3) & 3]); cat(&o, wt[(v >> 5) & 3]);
                cat(&o, "  float2 up = uv + 0.5;\n");
                cat(&o, "  uv = "); cat(&o, uvc); cat(&o, ";\n");
            } else { cat(&o, "  float2 uv = "); cat(&o, uvc); cat(&o, ";\n"); }
            int a = (int)((v >> 3) & 3), b = (int)((v >> 5) & 3);
            cat(&o, hs[a < 3 ? a : 0]);           /* (REPEAT: the sampler's; REGION_REPEAT never here) */
            cat(&o, ht[b < 3 ? b : 0]);
            if (v & V_FLV) cat(&o, "  uv = rvf > 0.5 ? uv : up;\n");
            if (p8m) {                             /* (--tfrows: the vertex's view) */
                /* (the view chosen by weights 1 / 0, not a chain of selects: with 4 views the device's compiled
                   select gave one right pixel per 2 x 2 quad - the load screen's large font dotted, tf4glyph
                   2026-11-10; the weights are exact: v_pr.x is the slot, an integer) */
                cat(&o, "  float2 tc = (uv + u_toff.xy) / u_tsize.zw;\n  float sl = floor(v_pr.x + 0.5);\n"
                        "  float4 t = tex2D(u_tex, tc) * saturate(1.0 - abs(sl));\n"
                        "  t += tex2D(u_tex1, tc) * saturate(1.0 - abs(sl - 1.0));\n");
                if (p8m >= 2) cat(&o, "  t += tex2D(u_tex2, tc) * saturate(1.0 - abs(sl - 2.0));\n");
                if (p8m >= 3) cat(&o, "  t += tex2D(u_tex3, tc) * saturate(1.0 - abs(sl - 3.0));\n");
            } else cat(&o, "  float4 t = tex2D(u_tex, (uv + u_toff.xy) / u_tsize.zw);\n");
        } else {
            int taps = (v & V_FL4) ? 4 : 1;
            if (taps == 4) {                       /* --texfilt: 4 point taps, each as the GS wraps it, through the
                                                      palette, weighted */
                cat(&o, "  float2 uf = "); cat(&o, uvc); cat(&o, " - 0.5;\n");
                cat(&o, "  float2 i0 = floor(uf); float2 fw = uf - i0;\n  float4 ta = float4(0.0, 0.0, 0.0, 0.0);\n");
                if (v & V_FLV) cat(&o, "  if (rvf < 0.5) { i0 = floor(uf + 0.5); fw = float2(0.0, 0.0); }\n");
            }
            static const char *const off[4] = {"0.0, 0.0", "1.0, 0.0", "0.0, 1.0", "1.0, 1.0"};
            static const char *const wgt[4] = {"(1.0 - fw.x) * (1.0 - fw.y)", "fw.x * (1.0 - fw.y)", "(1.0 - fw.x) * fw.y",
                                               "fw.x * fw.y"};
            for (int k = 0; k < taps; k++) {
                if (taps == 4) { cat(&o, "  { float2 uv = i0 + float2("); cat(&o, off[k]); cat(&o, ");\n"); }
                else { cat(&o, "  float2 uv = floor("); cat(&o, uvc); cat(&o, ");\n"); }
                if (!((v & V_MIP) && ((v >> 3) & 3) == 0)) cat(&o, ws[(v >> 3) & 3]);   /* (V_MIP: REPEAT by the sampler) */
                if (!((v & V_MIP) && ((v >> 5) & 3) == 0)) cat(&o, wt[(v >> 5) & 3]);
                cat(&o, "  float4 t = tex2D(u_tex, (uv + u_toff.xy + 0.5) / u_tsize.zw);\n");
                if (v & V_GPAL) cat(&o, GPAL_CG);
                else if ((v & V_PAL) && (v & V_ATL))
                    cat(&o, "  t = tex2D(u_pal, float2((floor(t.r * 255.0 + 0.5) + 0.5) " CA_PAL_CG ");\n");
                else if (v & V_PAL) cat(&o, "  t = tex2D(u_pal, float2((floor(t.r * 255.0 + 0.5) + 0.5) / 256.0, 0.5));\n");
                if (taps == 4) { cat(&o, "  ta += t * ("); cat(&o, wgt[k]); cat(&o, "); }\n"); }
            }
            if (taps == 4) cat(&o, "  float4 t = ta;\n");
        }
        }
    if (v & V_TMIN) cat(&o, "  c = float4(t.rgb * 255.0, c.a);\n");
    else if (v & V_LENV) {                         /* (--ustq 2 / 4: see V_LENV; tfx 0 only) */
        cat(&o, (v & V_CT24) ? "  float ta = -u_toff.z - 1.0;\n" : "  float ta = floor(t.a * u_toff.z + 0.5);\n");
        cat(&o, (ff12_ustq & 8) ? "  c.rgb = floor(t.rgb * 255.0 + 0.5) * (c.rgb / 128.0);\n"   /* (--ustq +8: the texel rounded to its byte first) */
                                : "  c.rgb = t.rgb * (c.rgb * (255.0 / 128.0));\n");
        if (v & V_TCC) cat(&o, "  c.a = min(floor(ta * c.a / 128.0), 255.0);\n");   /* (clamped as the exact path: the alpha test) */
        if (v & (V_FOG | V_FOGV)) cat(&o, "  c.rgb = min(c.rgb, 255.0);\n");   /* (the fog mixes the clamped colour: unclamped, a bright
                                                      texel under fog came out up to ~40 levels too bright - g14 f4600 foliage) */
    } else {
        int tfx = (int)((v >> 9) & 3), tcc = (v & V_TCC) != 0;
        if (v & V_BSF) {                           /* (--bshade 1: see V_BSF; tfx 0 only, the variant_of test) */
            cat(&o, (v & V_CT24) ? "  float ta = -u_toff.z - 1.0;\n" : "  float ta = floor(t.a * u_toff.z + 0.5);\n");
            const char *rg = (ff12_bshade & 4) ? "floor(floor(t.rgb * 255.0 + 0.5) * 0.9921875)" : (ff12_bshade & 2) ? "floor(t.rgb * 255.0 + 0.5)" : "t.rgb * 255.0";   /* (bit 2: --bshade 7, the colour as the device's a_col * 255 gives 128: 127.99998, floor 127 - the old path's) */   /* (--bshade 3: the texel rounded to its byte as before: bit-exact) */
            cat(&o, "  c.rgb = "); cat(&o, rg); cat(&o, ";\n");
            if (tcc) cat(&o, "  c.a = clamp(floor(ta * c.a / 128.0), 0.0, 255.0);\n");
        } else {
        cat(&o, (v & V_CT24) ? "  t = floor(float4(t.rgb * 255.0, -u_toff.z - 1.0) + 0.5);\n"
                             : "  t = floor(float4(t.rgb * 255.0, t.a * u_toff.z) + 0.5);\n");
        if (tfx == 0) cat(&o, tcc ? "  c.rgb = floor(t.rgb * c.rgb / 128.0); c.a = floor(t.a * c.a / 128.0);\n"
                                  : "  c.rgb = floor(t.rgb * c.rgb / 128.0);\n");
        else if (tfx == 1) cat(&o, tcc ? "  c = t;\n" : "  c.rgb = t.rgb;\n");
        else cat(&o, !tcc ? "  c.rgb = floor(t.rgb * c.rgb / 128.0) + c.a;\n"
                          : tfx == 2 ? "  c.rgb = floor(t.rgb * c.rgb / 128.0) + c.a; c.a = t.a + c.a;\n"
                                     : "  c.rgb = floor(t.rgb * c.rgb / 128.0) + c.a; c.a = t.a;\n");
        cat(&o, "  c = clamp(c, 0.0, 255.0);\n");
        }
    }
    }
    if (v & V_FUSE) fu_twice(fu_b0, &o, (v & V_FUSE2) != 0);
    if (v & V_FOGV) cat(&o, FS_FOG_CG("floor(v_fog / v_pix.z)"));   /* (--fog) */
    else if (v & V_FOG) cat(&o, FS_FOG_CG("u_fogc.w"));
    if (v & V_ATE) {                               /* pass when ok; the second pass (AINV) draws those that fail */
        /* NEVER as "c.a < -1.0" (never true: c is 0..255), not "false": the device's compiler failed a --gpureint
           palette variant whose test was a constant discard ("fatal internal error", 1019-2258 / 1020-0758:
           200001883), and after one failed compile every later one fails too */
        static const char *const ok[8] = {"c.a < -1.0", "true", "c.a < u_atest.z", "c.a <= u_atest.z", "c.a == u_atest.z",
                                          "c.a >= u_atest.z", "c.a > u_atest.z", "c.a != u_atest.z"};
        const char *e = ok[(v >> 13) & 7];
        if (op || p2) {                            /* one pass / a second pass reading: the result, not a discard */
            cat(&o, "  float ok = (");
            cat(&o, e);
            cat(&o, ") ? 1.0 : 0.0;\n");
        } else {
            cat(&o, (v & V_AINV) ? "  if (" : "  if (!(");
            cat(&o, e);
            cat(&o, (v & V_AINV) ? ") discard;\n" : ")) discard;\n");
        }
    } else if (op || p2) cat(&o, "  float ok = 1.0;\n");
    int af = (int)((v >> 17) & 3);
    if (af == 1) cat(&o, "  { float k = u_afix < -999.0 ? -u_afix - 1000.0 : c.a; c.rgb = float3(min(k * 255.0 / 128.0, 255.0)); }\n");
    else if (af == 2) cat(&o, "  c.a = u_afix;\n");
    else if (af == 3) cat(&o, "  c.b = c.r; c.a = c.g;\n");
    if (v & V_PINK) cat(&o, "  c.rgb = c.rgb * 0.35 + float3(255.0, 0.0, 255.0) * 0.65;\n");   /* --pinkfb */
    if (!rd && (v & V_FUSE)) {                     /* (--mflush 16: both passes' terms, pass 1's alpha for the blend) */
        cat(&o, "  float a1 = floor(min(c1.a / 128.0, 1.0) * 255.0 + 0.5) / 255.0;\n"
                "  float a2 = floor(min(c2.a / 128.0, 1.0) * 255.0 + 0.5) / 255.0;\n"
                "  return float4((c1.rgb * a1 + c2.rgb * a2) / 255.0, a1);\n}\n");
        if (v & V_FUA) { char *e = strstr(buf, "  return float4((c1.rgb"); if (e) strcpy(e, "  return float4(0.0, 0.0, 0.0, a2);\n}\n"); }
        else if ((v >> 59) & 3) {
            char *e = strstr(buf, "  return float4((c1.rgb");
            if (e) strcpy(e, ((v >> 59) & 3) == 1 ? "  return float4(c1.rgb / 255.0, a1);\n}\n" : "  return float4(c2.rgb / 255.0, a2);\n}\n");
        }
        return;
    }
    if (!rd) {
        cat(&o, (v & V_LENV) ? "  return float4((c.rgb - 0.49) / 255.0, min(c.a / 128.0, 1.0));\n}\n"
                             : "  return float4(c.rgb / 255.0, min(c.a / 128.0, 1.0));\n}\n");
        return;
    }
    /* one pass: the colour as the UCHAR4 output register would hold it (alpha in the / 128 domain), the blend unit's
       sum, the colour mask, the failing pixels' destination */
    cat(&o, "  float4 s = floor(clamp(float4(c.rgb, min(c.a / 128.0, 1.0) * 255.0), 0.0, 255.0) + 0.5) / 255.0;\n"
            "  float4 d = float4(dst) / 255.0;\n"
            "  float4 r = s;\n");
    if (v & V_BL) {
        static const char *const fac[7] = {"0.0", "1.0", "s.a", "(1.0 - s.a)", "d.a", "(1.0 - d.a)", "d.rgb"};
        int bs = (int)((v >> 23) & 7), bd = (int)((v >> 26) & 7);
        if (bs > 6) bs = 1;
        if (bd > 6) bd = 0;
        cat(&o, "  r.rgb = clamp(");
        if (v & V_BREV) { cat(&o, "d.rgb * "); cat(&o, fac[bd]); cat(&o, " - s.rgb * "); cat(&o, fac[bs]); }
        else { cat(&o, "s.rgb * "); cat(&o, fac[bs]); cat(&o, " + d.rgb * "); cat(&o, fac[bd]); }
        cat(&o, ", 0.0, 1.0);\n");
    }
    int cm = (int)((v >> 29) & 15);
    static const char *const keep[4] = {"  r.r = d.r;\n", "  r.g = d.g;\n", "  r.b = d.b;\n", "  r.a = d.a;\n"};
    for (int i = 0; i < 4; i++) if (!(cm & (1 << i))) cat(&o, keep[i]);
    if (op) cat(&o, op == 1 ? "  if (ok < 0.5) r = d;\n" : "  if (ok < 0.5) r.a = d.a;\n");
    if (p2) cat(&o, "  if (ok > 0.5 || keep > 0.5) r = d;\n");   /* the second pass: only its failing pixels change */
    cat(&o, "  return unsigned char4(floor(r * 255.0 + 0.5));\n}\n");
}

/* --gxmcache 1 (default 0): per draw, the GXM state set only where it changed since the last draw of the open scene
   (depth function, depth writes, fragment program, textures: compared by their 16-byte control words), the uniforms
   written straight into the reserved default uniform buffers at the parameters' offsets (each offset checked once
   against sceGxmSetUniformDataF's own write into a scratch buffer; a parameter that differs keeps the call), no
   per-draw timing (the stats' uniform / sceGxmDraw ms are then 0), and the shader-variant lookup hashed */
int ff12_gpu_gxmcache = FF12_DEF_GXMCACHE;
static uint64_t gc_skip[4], gc_set[4];             /* state sets skipped / made: depth, fragment program, textures, - */
static struct { int valid, dfunc, dwrite; const SceGxmFragmentProgram *fp; SceGxmTexture tx[2]; int txv[2]; } gc;
/* --buni (batch 2 lane B3): the last default uniform blocks written for a scale-only / native vertex program and for a
   fragment program, with the values they hold. A draw whose values are the same rebinds that buffer (sceGxm...Default
   UniformBuffer, as cb_draw does) instead of reserving and writing a new one. Valid in the scene they were written in
   (gc_reset) and while fewer than BU_AGE blocks of the same stage were reserved since (the context's uniform rings are
   2 MB each: a block of <= 4 KB, 128 of them, is far from a wrap). */
#define BU_AGE 128u
typedef struct { float tsize[4], toff[4], mode[4], clamp[4], atest[4], afix, palon, fogc[4], s[4]; } BuFragV;
static struct { void *vb; int vp, ok; float sc[2]; BeNative u; int isu; unsigned seq; } bu_v;
static struct { void *fb; const void *f; int ok; BuFragV v; unsigned seq; } bu_f;
static unsigned bu_vseq, bu_fseq;                  /* vertex / fragment default blocks reserved so far */
static int gc_st;                                  /* --dstencil: the stencil state set (BeDraw.sten), -1 unknown */
static void gc_reset(void) { memset(&gc, 0, sizeof gc); if (gc_st) gc_st = -1; bu_v.ok = bu_f.ok = 0; }
static int st_on = -1;
int be_stencil_ok(void)
{
    if (st_on < 0) { extern int ff12_e4rec_on(void); st_on = ff12_gpu_dstencil_on() || ff12_e4rec_on() == 2 || ff12_e4rec_on() == 3; if (st_on) gc_st = -1; }   /* (--e4rec 2) */
    return st_on;
}
static uint64_t cnt_sten[4];                       /* --dstencil: draws by BeDraw.sten */
static void gc_stencil(int s)                      /* (a draw on a depth buffer with a stencil, or none: off); bits 0-1 the
                                                      front faces' (or all faces') code, 2-3 the back faces' (two-sided) */
{
    static const SceGxmStencilOp dp[4] = {SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_REPLACE, SCE_GXM_STENCIL_OP_ZERO,
                                          SCE_GXM_STENCIL_OP_KEEP};
    int f = s & 3, b = (s >> 2) & 3;
    sceGxmSetFrontStencilFunc(CTX, f == 3 ? SCE_GXM_STENCIL_FUNC_EQUAL : SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP,
                              SCE_GXM_STENCIL_OP_KEEP, dp[f], 0xFF, f == 3 || !f ? 0x00 : 0xFF);
    if (f) sceGxmSetFrontStencilRef(CTX, 1);
    if (b || gc_st < 0 || (gc_st >> 2)) {          /* (--e4rec 3: two-sided while a back code is given) */
        sceGxmSetTwoSidedEnable(CTX, b ? SCE_GXM_TWO_SIDED_ENABLED : SCE_GXM_TWO_SIDED_DISABLED);
        if (b) {
            sceGxmSetBackStencilFunc(CTX, b == 3 ? SCE_GXM_STENCIL_FUNC_EQUAL : SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP,
                                     SCE_GXM_STENCIL_OP_KEEP, dp[b], 0xFF, b == 3 ? 0x00 : 0xFF);
            sceGxmSetBackStencilRef(CTX, 1);
        }
    }
    gc_st = s;
}
static void gc_depth(SceGxmDepthFunc f, SceGxmDepthWriteMode w)
{
    if (ff12_gpu_gxmcache && gc.valid && gc.dfunc == (int)f && gc.dwrite == (int)w) { gc_skip[0]++; return; }
    sceGxmSetFrontDepthFunc(CTX, f);
    sceGxmSetFrontDepthWriteEnable(CTX, w);
    gc.dfunc = (int)f; gc.dwrite = (int)w; gc.valid = 1;
    gc_set[0]++;
}
static void gc_dwrite(SceGxmDepthWriteMode w)
{
    if (ff12_gpu_gxmcache && gc.valid && gc.dwrite == (int)w) { gc_skip[0]++; return; }
    sceGxmSetFrontDepthWriteEnable(CTX, w);
    gc.dwrite = (int)w;
    gc_set[0]++;
}
/* --fscen F0:F1 (batch 11 lane FS, census; default off): game frames (hle_frame) F0 <= f < F1 counted:
   draws by fragment-shader feature (per-pixel S / Q division by the class of Q at the vertices, the scissor test),
   their pixels (GS-vertex draws: the triangles' areas, overdraw included), fragment program sets (a different program
   vs the same program with other blend / mask). Logged at every stats ("FSCEN"). Costs the GS thread a vertex scan per
   draw: never in speed runs */
long long ff12_fscen_f0 = -1, ff12_fscen_f1 = -1;
static int fsc_on;                                 /* (the census counts this frame: draw_any_ sets it) */
static uint64_t fsc_fp_set, fsc_fp_prog, fsc_vp_set, fsc_scenes;
static const SceGxmProgram *fsc_lastp;
static void gc_fp(const SceGxmFragmentProgram *fp)
{
    if (ff12_gpu_gxmcache && gc.fp == fp) { gc_skip[1]++; return; }
    if (__builtin_expect(fsc_on, 0)) {
        const SceGxmProgram *pg = sceGxmFragmentProgramGetProgram(fp);
        fsc_fp_set++;
        if (pg != fsc_lastp) fsc_fp_prog++;
        fsc_lastp = pg;
    }
    sceGxmSetFragmentProgram(CTX, fp);
    gc.fp = fp;
    gc_set[1]++;
}
static void gc_tex(unsigned slot, const SceGxmTexture *t)
{
    int k = slot & 1;
    if (ff12_gpu_gxmcache && slot < 2 && gc.txv[k] && !memcmp(&gc.tx[k], t, sizeof *t)) { gc_skip[2]++; return; }
    sceGxmSetFragmentTexture(CTX, slot, t);
    if (slot < 2) { gc.tx[k] = *t; gc.txv[k] = 1; }
    gc_set[2]++;
}
/* a uniform's offset in floats in its program's default uniform buffer, checked: sceGxmSetUniformDataF's write of a
   pattern into a scratch buffer must be the pattern there and nothing else (-1: not so; the call stays) */
static int uf_off(const SceGxmProgram *p, const SceGxmProgramParameter *q, int comps)
{
    if (!q) return -1;
    if (sceGxmProgramParameterGetCategory(q) != SCE_GXM_PARAMETER_CATEGORY_UNIFORM) return -1;
    unsigned sz = sceGxmProgramGetDefaultUniformBufferSize(p), ix = sceGxmProgramParameterGetResourceIndex(q);
    if (sz > 4096 || (ix + (unsigned)comps) * 4 > sz) return -1;
    static float a[1024], b[1024];
    float pat[4] = {1.25f, -2.5f, 3.0625f, 1000.5f};
    memset(a, 0x5A, sizeof a); memset(b, 0x5A, sizeof b);
    if (sceGxmSetUniformDataF(a, q, 0, (unsigned)comps, pat) < 0) return -1;
    memcpy(b + ix, pat, (size_t)comps * 4);
    return memcmp(a, b, sz) ? -1 : (int)ix;
}
static int16_t vo_scale = -1, vo_n[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1}, vo_2[21];   /* the vertex programs' offsets */
static int16_t vo_c[2][23], vo_cpal[2] = {-1, -1}; /* --cchar: the character programs' (u_bpal: its first element) */
static int16_t vo_l[17];                           /* --envgpu: the lit program's offsets */
static int vfast_l;
static int vfast[9];                               /* GS, mode 1, mode 2, glyphs, palette atlas, characters, glyphs with atlas rows: all
                                                      its offsets good */
/* an array uniform's offset (floats), checked as uf_off for all its n floats (-1: not so) */
static int uf_off_arr(const SceGxmProgram *p, const SceGxmProgramParameter *q, int n)
{
    if (!q || n > 512) return -1;
    if (sceGxmProgramParameterGetCategory(q) != SCE_GXM_PARAMETER_CATEGORY_UNIFORM) return -1;
    unsigned sz = sceGxmProgramGetDefaultUniformBufferSize(p), ix = sceGxmProgramParameterGetResourceIndex(q);
    if (sz > 4096 || (ix + (unsigned)n) * 4 > sz) return -1;
    static float a[1024], b[1024], pat[512];
    for (int i = 0; i < n; i++) pat[i] = 1.25f + (float)i * 0.5f;
    memset(a, 0x5A, sizeof a); memset(b, 0x5A, sizeof b);
    if (sceGxmSetUniformDataF(a, q, 0, (unsigned)n, pat) < 0) return -1;
    memcpy(b + ix, pat, (size_t)n * 4);
    return memcmp(a, b, sz) ? -1 : (int)ix;
}
static uint64_t uf_fast, uf_slow;
static const SceGxmProgramParameter *param_opt(const SceGxmProgram *p, const char *n)
{
    return sceGxmProgramFindParameterByName(p, n);
}
static void fs_params(Fs *f, const SceGxmProgram *p)
{
    f->tsize = param_opt(p, "u_tsize"); f->toff = param_opt(p, "u_toff"); f->mode = param_opt(p, "u_mode");
    f->clamp = param_opt(p, "u_clamp"); f->atest = param_opt(p, "u_atest"); f->afix = param_opt(p, "u_afix");
    f->palon = param_opt(p, "u_palon"); f->sc = param_opt(p, "u_sc");
    f->fogc = param_opt(p, "u_fogc");              /* (--fog: V_FOG variants) */
    const SceGxmProgramParameter *pt = param_opt(p, "u_tex"), *pp = param_opt(p, "u_pal");
    f->s_tex = pt ? (int)sceGxmProgramParameterGetResourceIndex(pt) : -1;
    f->s_pal = pp ? (int)sceGxmProgramParameterGetResourceIndex(pp) : -1;
    f->prtsz = param_opt(p, "u_prtsz");            /* --gpureint 1 (V_GPAL variants and the uber shader) */
    const SceGxmProgramParameter *pi = param_opt(p, "u_pidx"), *pr = param_opt(p, "u_prt");
    f->s_pidx = pi ? (int)sceGxmProgramParameterGetResourceIndex(pi) : -1;
    f->s_prt = pr ? (int)sceGxmProgramParameterGetResourceIndex(pr) : -1;
    {   const SceGxmProgramParameter *pb = param_opt(p, "u_texb");   /* (--mflush 128) */
        f->s_texb = pb ? (int)sceGxmProgramParameterGetResourceIndex(pb) : -1; }
    for (int i = 0; i < 3; i++) {                  /* --tfrows */
        static const char *const nm[3] = {"u_tex1", "u_tex2", "u_tex3"};
        const SceGxmProgramParameter *px = param_opt(p, nm[i]);
        f->s_tx[i] = px ? (int)sceGxmProgramParameterGetResourceIndex(px) : -1;
    }
    const SceGxmProgramParameter *const qs[9] = {f->tsize, f->toff, f->mode, f->clamp, f->atest, f->afix, f->palon, f->sc,
                                                 f->fogc};
    static const int nc[9] = {4, 4, 4, 4, 4, 1, 1, 4, 4};
    int16_t *os[9] = {&f->o_tsize, &f->o_toff, &f->o_mode, &f->o_clamp, &f->o_atest, &f->o_afix, &f->o_palon, &f->o_sc,
                      &f->o_fogc};
    f->fast = 1;
    for (int i = 0; i < 9; i++) {
        *os[i] = (int16_t)(qs[i] ? uf_off(p, qs[i], nc[i]) : -1);
        if (qs[i] && *os[i] < 0) f->fast = 0;
    }
    if (f->prtsz) f->fast = 0;                     /* (--gpureint's u_prtsz: set_uniforms_fast does not write it) */
    f->dof = param_opt(p, "u_dof");
    if (f->dof) f->fast = 0;                       /* (--dofrt 2: nor u_dof) */
}

static const Fs *uber_for(uint64_t v)
{
    if ((v & V_RV) && (v & V_ATL)) return &fs_uber_rvatl;   /* (--glyphbatch 2; never V_GPAL, as V_ATL) */
    if (v & V_RV) return (v & V_GPAL) && fs_uber_rv_gpal.id ? &fs_uber_rv_gpal : &fs_uber_rv;
    if (v & V_ATL) return &fs_uber_atl;            /* (never V_GPAL: an atlas batch has no GPU CLUT entries) */
    return (v & V_GPAL) && fs_uber_gpal.id ? &fs_uber_gpal : &fs_uber;
}
typedef struct { uint64_t v; int state; Fs fs; uint64_t polled; } Var;   /* state 1 compiled, -1 failed, 0 compiling (--shcasync; polled: the frame it was last asked) */
static Var vars[512];
static int nvars, nvar_fail;
static unsigned sh_na;                             /* optional shaders NOT available at start-up (--loudfb) */
FF12_FB(varfail, "shader: variant failed (uber shader)", nvar_fail)
FF12_FB(shna, "shader: NOT available at start-up", sh_na)
/* --shcasync N (lane SHADERS, default 1 on the Vita): a variant no cache holds is compiled on the core's background
   thread (hle_gxm_compile_async) while its draws use the uber shader - the same fallback as a variant that failed
   (exact for most state; DATE, --texfilt's filtering, --fog and the one-pass alpha test are lost or drawn in two passes
   for those frames) - instead of stopping the game for the compile (~1.9 s a program on the device; 39 of them stalled a
   soak 68 s, HITCH 12-11). The one-time checks (op_check, be_dof_ok, be_shuffle_ok) still compile in place. 0: in place */
int ff12_shcasync = 1;
int ff12_shcwarm;                                  /* --shcwarm N: 1 the lane SHADERS tool run (shc_warm_all); 2 / 3 / -1 the
                                                      key list's warm-up (shc_firststart; opt-in); 0 (default) off */
static int fs_sync;                                /* (> 0: this call must not go to the background) */
static int fs_pend_last;                           /* (fs_for_: the answer is the uber shader while a compile runs) */
static uint64_t cnt_fs_bg[3];                      /* variants sent to the background, taken from it, draws meanwhile */
FF12_FB(shcbg, "shader: draws on the uber shader while their variant compiles (background)", cnt_fs_bg[2])
static const Fs *fs_for_(uint64_t v);
static const Fs *fs_for(uint64_t v)
{
    static struct { uint64_t v; const Fs *f; } fc[256];
    if (!ff12_gpu_gxmcache || !ff12_gpu_fsvar) return fs_for_(v);
    unsigned h = (unsigned)((v * 0x9E3779B97F4A7C15ull) >> 56);
    if (fc[h].f && fc[h].v == v) return fc[h].f;
    fs_pend_last = 0;
    const Fs *f = fs_for_(v);
    if (fs_pend_last) return f;                    /* (not kept: asked again until the program is there) */
    fc[h].v = v; fc[h].f = f;
    return f;
}
static void var_ready(Var *x, SceGxmProgram *p)
{
    if (p) {
        SceGxmShaderPatcherId id = hle_gxm_register(p);
        if (id) { x->fs.id = id; fs_params(&x->fs, p); x->state = 1; }
    }
    if (x->state < 0 && (x->v & V_FOG)) cnt_fog_lost++;   /* (--fog: counted once per variant) */
    if (x->state < 0 && nvar_fail++ < 4)
        LOG("GPU: shader variant %09llx did not compile; the uber shader instead\n", (unsigned long long)x->v);
}
static const Fs *fs_for_(uint64_t v)
{
    if (!ff12_gpu_fsvar) return uber_for(v);
    static char src[16384];                        /* (--texfilt's 4 taps with --gpureint's lookup: ~5 KB) */
    for (int i = 0; i < nvars; i++) {
        if (vars[i].v != v) continue;
        if (vars[i].state == 0) {                  /* (compiling in the background: asked again at most once a frame) */
            if (vars[i].polled != hle_frame || fs_sync) {
                vars[i].polled = hle_frame;
                int pend = 0;
                variant_src(src, v);
                SceGxmProgram *p = fs_sync ? hle_gxm_compile(src, 1, "GS variant") : hle_gxm_compile_async(src, 1, "GS variant", &pend);
                if (!pend) {
                    vars[i].state = -1;
                    var_ready(&vars[i], p);
                    cnt_fs_bg[1]++;
                    LOG("GPU: shader variant %09llx %s (background, %d variants)\n", (unsigned long long)v,
                        vars[i].state > 0 ? "ready" : "failed", nvars);
                }
            }
            if (vars[i].state == 0) { fs_pend_last = 1; cnt_fs_bg[2]++; return uber_for(v); }
        }
        return vars[i].state > 0 ? &vars[i].fs : uber_for(v);
    }
    if (nvars == (int)(sizeof vars / sizeof vars[0])) {
        static unsigned full;
        if (full++ < 4 || (full & 4095) == 0)
            LOG("GPU: SHADER VARIANT TABLE FULL (%d): variant %09llx drawn with the uber shader (%u times)\n", nvars,
                (unsigned long long)v, full);
        return uber_for(v);
    }
    Var *x = &vars[nvars++];
    x->v = v;
    x->state = -1;
    x->polled = 0;
    variant_src(src, v);
    SceInt64 t0 = sceKernelGetProcessTimeWide();
    int pend = 0;
    SceGxmProgram *p = ff12_shcasync > 0 && !fs_sync ? hle_gxm_compile_async(src, 1, "GS variant", &pend)
                                                     : hle_gxm_compile(src, 1, "GS variant");
    if (pend) {
        x->state = 0; x->polled = hle_frame;
        cnt_fs_bg[0]++;
        LOG("GPU: shader variant %09llx compiling in the background (%d variants)\n", (unsigned long long)v, nvars);
        fs_pend_last = 1; cnt_fs_bg[2]++;
        return uber_for(v);
    }
    var_ready(x, p);
    /* (every variant logged: the list a warm-up and the host's key census read) */
    LOG("GPU: shader variant %09llx %s in %llu ms (%d variants)\n", (unsigned long long)v, x->state > 0 ? "compiled" : "failed",
        (unsigned long long)((sceKernelGetProcessTimeWide() - t0) / 1000), nvars);
    return x->state > 0 ? &x->fs : uber_for(v);
}

/* ---- batch 8 FX3: the particle class (ff12_gpu.c pt_class: T8 / T4 textured, blended, depth-tested GEQUAL / GREATER,
   no depth writes - the spells' flames). ff12_pt_cur: set by ff12_gpu.c around such a batch's back-end draw (only
   while --ptdbg / --ptlayer ask for it).
   --ptdbg N (DEBUG bounds, default 0; the picture is wrong for 2 and 4): 1 the class drawn with the lean shader (below);
   2 with a shader of the vertex colour only (no texture: the pixels' fill + blend alone); 4 drawn through a viewport of
   half the width and height about the target's centre (a quarter of the pixels, the same triangles and state: the
   per-pixel share of the class's cost). Bits combine. */
int ff12_pt_cur, ff12_ptdbg, ff12_ptlayer = 1;   /* --ptlayer default 1 since 2026-11-21 (user approved the device side-by-sides): lean particle shaders; g9 spells 42 -> 57 %, g9 f3419-5226 48 -> 55 %, window 57.5 -> 60.3 % */
static uint64_t cnt_pt[4];                         /* class draws: lean shader, not lean (state), lean failed, quarter viewport */
#define PT_NV 16
static struct { uint64_t v; int state; Fs fs; } pt_vars[PT_NV];
static int pt_nvars;
/* the lean source for variant v (0: v has state the lean shader does not do - the normal variant is drawn). The GS's
   modulate (TFX 0) without the integer steps: RGB = T * Cf / 128, A = TA * Af / 128 (TCC; else Af), in the / 255 and
   / 128 domains as the uber shader's result - the same to rounding (about 1 level) */
static int pt_src(char *buf, uint64_t v, int mode)
{
    char *o = buf;
    *o = 0;
    if (mode == 2) {                               /* (--ptdbg 2: the vertex colour) */
        cat(&o, "float4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1) : COLOR {\n"
                "  return float4(v_col.rgb * (1.0 / 255.0), min(v_col.a * (1.0 / 128.0), 1.0));\n}\n");
        return 1;
    }
    const uint64_t ok = V_SC | V_TEX | V_FST | V_WS(3) | V_WT(3) | V_FLH | V_TCC;
    if ((v & ~ok) || !(v & V_TEX) || !(v & V_FLH)) return 0;   /* (TFX 0 only: V_TFX bits are 0) */
    int a = (int)((v >> 3) & 3), b = (int)((v >> 5) & 3);
    if (a == 3 || b == 3) return 0;
    cat(&o, "float4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1, float3 v_pix : TEXCOORD2,\n"
            "            uniform sampler2D u_tex, uniform float4 u_tsize, uniform float4 u_toff, uniform float4 u_clamp,\n"
            "            uniform float4 u_sc) : COLOR {\n");
    if (v & V_SC)
        cat(&o, "  { float2 p = floor(v_pix.xy / v_pix.z); if (p.x < u_sc.x || p.y < u_sc.y || p.x >= u_sc.z || p.y >= u_sc.w) discard; }\n");
    cat(&o, (v & V_FST) ? "  float2 uv = v_stq.xy;\n" : "  float2 uv = v_stq.xy / v_stq.z * u_tsize.xy;\n");
    static const char *const hs[3] = {"", "  uv.x = clamp(uv.x, 0.5, u_tsize.x - 0.5);\n",
                                      "  uv.x = clamp(uv.x, u_clamp.x + 0.5, u_clamp.y + 0.5);\n"};
    static const char *const ht[3] = {"", "  uv.y = clamp(uv.y, 0.5, u_tsize.y - 0.5);\n",
                                      "  uv.y = clamp(uv.y, u_clamp.z + 0.5, u_clamp.w + 0.5);\n"};
    cat(&o, hs[a]); cat(&o, ht[b]);
    cat(&o, "  half4 t = tex2D(u_tex, (uv + u_toff.xy) / u_tsize.zw);\n"
            "  half4 c = half4(v_col);\n");
    cat(&o, (v & V_TCC) ? "  return float4(t.rgb * c.rgb * (1.0 / 128.0), min(t.a * (half)u_toff.z * c.a * (1.0 / 16384.0), 1.0));\n}\n"
                        : "  return float4(t.rgb * c.rgb * (1.0 / 128.0), min(c.a * (1.0 / 128.0), 1.0));\n}\n");
    return 1;
}
static const Fs *pt_fs(uint64_t v, int mode)       /* (NULL: the normal variant) */
{
    uint64_t key = mode == 2 ? ~0ull : v;
    for (int i = 0; i < pt_nvars; i++) if (pt_vars[i].v == key) return pt_vars[i].state > 0 ? &pt_vars[i].fs : NULL;
    if (pt_nvars == PT_NV) return NULL;
    static char src[4096];
    int i = pt_nvars++;
    pt_vars[i].v = key; pt_vars[i].state = -1;
    if (!pt_src(src, v, mode)) { pt_vars[i].state = -2; return NULL; }
    SceGxmProgram *p = hle_gxm_compile(src, 1, "GS particle");
    if (p) {
        SceGxmShaderPatcherId id = hle_gxm_register(p);
        if (id) { pt_vars[i].fs.id = id; fs_params(&pt_vars[i].fs, p); pt_vars[i].state = 1; }
    }
    LOG("GPU --ptdbg: particle shader for variant %09llx (mode %d) %s\n", (unsigned long long)v, mode,
        pt_vars[i].state > 0 ? "compiled" : "FAILED (the normal variant)");
    if (pt_vars[i].state < 0) cnt_pt[2]++;
    return pt_vars[i].state > 0 ? &pt_vars[i].fs : NULL;
}

/* --ptlayer N (batch 8 FX3, default 0; NOT exact, effects only - the user's QA decides): cheaper particle pixels.
   1: the class's GS draws with the palette atlas layout (one row, the sampler's bilinear through a P8 view of it, no
   scissor test, the GS's modulate) drawn with the lean shaders (ff12_gpu_shaders.h vs_pt_gxm / fs_pt_gxm): the texture
   mapping per vertex, one texture read of a varying, one multiply. A CLAMP / REGION_CLAMP axis is the sampler's CLAMP
   (only where the GS's region is the whole texture: the same as the shader's clamp to the texel centres), a REPEAT
   axis the sampler's REPEAT (texfilt's own condition). Anything else draws as before (counted) */
static SceGxmProgram *vspt_prog, *fspt_prog[2];
static SceGxmVertexProgram *vprog_pt;
static SceGxmShaderPatcherId fspt_id[2];
static const SceGxmProgramParameter *ppt_scale, *ppt_tc, *ppt_ka;
static int fspt_tex[2] = {-1, -1};
static int pt_ready;                               /* 0 not tried, 1 ready, -1 not available */
static uint64_t cnt_ptl[6];
static uint64_t cnt_fxl;                           /* (--fxp 258: fan-class draws drawn lean) */                        /* drawn lean; not: state, texture size / offset / region, program */
static int pt_init(void)
{
    if (pt_ready) return pt_ready > 0;
    pt_ready = -1;
    vspt_prog = hle_gxm_compile(vs_pt_gxm, 0, "GS particle");
    SceGxmShaderPatcherId vid = vspt_prog ? hle_gxm_register(vspt_prog) : 0;
    if (!vid) { LOG("GPU --ptlayer: vertex shader NOT available\n"); return 0; }
    SceGxmVertexAttribute aa[4];
    memset(aa, 0, sizeof aa);
    const char *an_[4] = {"a_pos", "a_col", "a_stq", "a_w"};
    uint16_t aoff[4] = {0, 12, 16, 28};
    uint8_t afmt[4] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32,
                       SCE_GXM_ATTRIBUTE_FORMAT_F32};
    uint8_t acnt[4] = {3, 4, 3, 1};
    int na = 0;
    for (int i = 0; i < 4; i++) {
        const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vspt_prog, an_[i]);
        if (!q) continue;                          /* (a_w is unused: the compiler may drop it) */
        aa[na].offset = aoff[i]; aa[na].format = afmt[i]; aa[na].componentCount = acnt[i];
        aa[na].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
        na++;
    }
    SceGxmVertexStream ast = {sizeof(Vtx), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    if (sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vid, aa, (unsigned)na, &ast, 1, &vprog_pt) < 0) vprog_pt = NULL;
    ppt_scale = sceGxmProgramFindParameterByName(vspt_prog, "u_scale");
    ppt_tc = sceGxmProgramFindParameterByName(vspt_prog, "u_tc");
    ppt_ka = sceGxmProgramFindParameterByName(vspt_prog, "u_ka");
    for (int k = 0; k < 2; k++) {
        fspt_prog[k] = hle_gxm_compile(fs_pt_gxm[k], 1, "GS particle");
        fspt_id[k] = fspt_prog[k] ? hle_gxm_register(fspt_prog[k]) : 0;
        const SceGxmProgramParameter *t = fspt_prog[k] ? sceGxmProgramFindParameterByName(fspt_prog[k], "u_tex") : NULL;
        fspt_tex[k] = t ? (int)sceGxmProgramParameterGetResourceIndex(t) : -1;
    }
    int ok = vprog_pt && ppt_scale && ppt_tc && ppt_ka && fspt_id[0] && fspt_id[1] && fspt_tex[0] >= 0 && fspt_tex[1] >= 0;
    LOG("GPU --ptlayer %d: particle shaders %s\n", ff12_ptlayer, ok ? "ready" : "NOT available (the class draws as before)");
    pt_ready = ok ? 1 : -1;
    return ok;
}
static struct { uint32_t key; SceGxmFragmentProgram *fp; } pt_fps[32];
static int pt_nfps;
static SceGxmFragmentProgram *pt_fprog(const BeDraw *d, int tcc)   /* (NULL: refused) */
{
    uint32_t key = (uint32_t)(d->blend ? 1 | d->beq << 1 | d->bsrc << 2 | d->bdst << 5 : 0) | (uint32_t)d->cmask << 8 |
                   (uint32_t)s_ms << 12 | (uint32_t)tcc << 13 | 1u << 14;
    for (int i = 0; i < pt_nfps; i++) if (pt_fps[i].key == key) return pt_fps[i].fp;
    if (pt_nfps == 32) return NULL;
    SceGxmBlendInfo bl;
    memset(&bl, 0, sizeof bl);
    int cm = d->cmask;
    bl.colorMask = (uint8_t)(((cm & 1) ? SCE_GXM_COLOR_MASK_R : 0) | ((cm & 2) ? SCE_GXM_COLOR_MASK_G : 0) |
                             ((cm & 4) ? SCE_GXM_COLOR_MASK_B : 0) | ((cm & 8) ? SCE_GXM_COLOR_MASK_A : 0));
    bl.colorFunc = d->blend ? (d->beq == BE_REVSUB ? SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT : SCE_GXM_BLEND_FUNC_ADD)
                            : SCE_GXM_BLEND_FUNC_NONE;
    bl.alphaFunc = d->blend ? SCE_GXM_BLEND_FUNC_ADD : SCE_GXM_BLEND_FUNC_NONE;
    bl.colorSrc = d->blend ? bfac[d->bsrc] : SCE_GXM_BLEND_FACTOR_ONE;
    bl.colorDst = d->blend ? bfac[d->bdst] : SCE_GXM_BLEND_FACTOR_ZERO;
    bl.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
    bl.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
    SceGxmFragmentProgram *fp = NULL;
    HACT_ENTER(HA_PATCHER);
    int e = sceGxmShaderPatcherCreateFragmentProgram(hle_gxm_patcher, fspt_id[tcc], SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
                                                     s_ms ? ms_mode() : SCE_GXM_MULTISAMPLE_NONE, &bl, vspt_prog, &fp);
    HACT_LEAVE(HA_PATCHER);
    if (e < 0) { fp = NULL; LOG("GPU --ptlayer: fragment program refused (key %x): %08x\n", (unsigned)key, (unsigned)e); }
    pt_fps[pt_nfps].key = key; pt_fps[pt_nfps].fp = fp; pt_nfps++;
    return fp;
}
/* ---- lane FXP2 (--fxp 512 / 1024): the lean shaders for native render mode 1 draws of the fan class (alpha-tested,
   STQ; ff12_gpu_shaders.h vs_ptn_gxm / fs_ptn_gxm) */
static SceGxmProgram *vsptn_prog, *fsptn_prog[4];
static SceGxmVertexProgram *vprog_ptn;
static SceGxmShaderPatcherId fsptn_id[4];
static const SceGxmProgramParameter *pptn_scale, *pptn_m[4], *pptn_cs, *pptn_par, *pptn_xf, *pptn_tc, *pptn_ka, *pptn_at[4];
static int fsptn_tex[4] = {-1, -1, -1, -1};
static int ptn_ready;
static uint64_t cnt_fxn[4];                        /* native-1 fan draws drawn lean: with the test / test dropped / refused (state) / refused (program) */
static int ptn_init(void)
{
    if (ptn_ready) return ptn_ready > 0;
    ptn_ready = -1;
    vsptn_prog = hle_gxm_compile(vs_ptn_gxm, 0, "GS particle native");
    SceGxmShaderPatcherId vid = vsptn_prog ? hle_gxm_register(vsptn_prog) : 0;
    if (!vid) { LOG("GPU --fxp 512: native lean vertex shader NOT available\n"); return 0; }
    SceGxmVertexAttribute an_[3];
    memset(an_, 0, sizeof an_);
    const char *nn[3] = {"a_pos", "a_col", "a_st"};
    uint16_t noff[3] = {0, 16, 20};
    uint8_t nfmt[3] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8, SCE_GXM_ATTRIBUTE_FORMAT_F32};
    uint8_t ncnt[3] = {4, 4, 3};
    for (int i = 0; i < 3; i++) {
        const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsptn_prog, nn[i]);
        if (!q) { LOG("GPU --fxp 512: native lean vertex shader lacks %s\n", nn[i]); return 0; }
        an_[i].offset = noff[i]; an_[i].format = nfmt[i]; an_[i].componentCount = ncnt[i];
        an_[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
    }
    SceGxmVertexStream nst = {sizeof(VtxN), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    if (sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vid, an_, 3, &nst, 1, &vprog_ptn) < 0) vprog_ptn = NULL;
    pptn_scale = sceGxmProgramFindParameterByName(vsptn_prog, "u_scale");
    const char *mn[4] = {"u_m0", "u_m1", "u_m2", "u_m3"};
    for (int i = 0; i < 4; i++) pptn_m[i] = sceGxmProgramFindParameterByName(vsptn_prog, mn[i]);
    pptn_cs = sceGxmProgramFindParameterByName(vsptn_prog, "u_cs");
    pptn_par = sceGxmProgramFindParameterByName(vsptn_prog, "u_par");
    pptn_xf = sceGxmProgramFindParameterByName(vsptn_prog, "u_xf");
    pptn_tc = sceGxmProgramFindParameterByName(vsptn_prog, "u_tc");
    pptn_ka = sceGxmProgramFindParameterByName(vsptn_prog, "u_ka");
    int ok = vprog_ptn && pptn_scale && pptn_m[0] && pptn_m[1] && pptn_m[2] && pptn_m[3] && pptn_cs && pptn_par && pptn_xf && pptn_tc && pptn_ka;
    for (int k = 0; k < 4; k++) {
        fsptn_prog[k] = hle_gxm_compile(fs_ptn_gxm[k], 1, "GS particle native");
        fsptn_id[k] = fsptn_prog[k] ? hle_gxm_register(fsptn_prog[k]) : 0;
        const SceGxmProgramParameter *t = fsptn_prog[k] ? sceGxmProgramFindParameterByName(fsptn_prog[k], "u_tex") : NULL;
        fsptn_tex[k] = t ? (int)sceGxmProgramParameterGetResourceIndex(t) : -1;
        pptn_at[k] = (k & 1) && fsptn_prog[k] ? sceGxmProgramFindParameterByName(fsptn_prog[k], "u_at") : NULL;
        ok &= fsptn_id[k] != 0 && fsptn_tex[k] >= 0 && (!(k & 1) || pptn_at[k] != NULL);
    }
    LOG("GPU --fxp 512: native lean shaders %s\n", ok ? "ready" : "NOT available (the fans draw as before)");
    ptn_ready = ok ? 1 : -1;
    return ok;
}
static struct { uint32_t key; SceGxmFragmentProgram *fp; } ptn_fps[32];
static int ptn_nfps;
static SceGxmFragmentProgram *ptn_fprog(const BeDraw *d, int sel, int cmask)   /* sel = tcc * 2 + ate (NULL: refused) */
{
    uint32_t key = (uint32_t)(d->blend ? 1 | d->beq << 1 | d->bsrc << 2 | d->bdst << 5 : 0) | (uint32_t)cmask << 8 |
                   (uint32_t)s_ms << 12 | (uint32_t)sel << 13;
    for (int i = 0; i < ptn_nfps; i++) if (ptn_fps[i].key == key) return ptn_fps[i].fp;
    if (ptn_nfps == 32) return NULL;
    SceGxmBlendInfo bl;
    memset(&bl, 0, sizeof bl);
    int cm = cmask;
    bl.colorMask = (uint8_t)(((cm & 1) ? SCE_GXM_COLOR_MASK_R : 0) | ((cm & 2) ? SCE_GXM_COLOR_MASK_G : 0) |
                             ((cm & 4) ? SCE_GXM_COLOR_MASK_B : 0) | ((cm & 8) ? SCE_GXM_COLOR_MASK_A : 0));
    bl.colorFunc = d->blend ? (d->beq == BE_REVSUB ? SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT : SCE_GXM_BLEND_FUNC_ADD)
                            : SCE_GXM_BLEND_FUNC_NONE;
    bl.alphaFunc = d->blend ? SCE_GXM_BLEND_FUNC_ADD : SCE_GXM_BLEND_FUNC_NONE;
    bl.colorSrc = d->blend ? bfac[d->bsrc] : SCE_GXM_BLEND_FACTOR_ONE;
    bl.colorDst = d->blend ? bfac[d->bdst] : SCE_GXM_BLEND_FACTOR_ZERO;
    bl.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
    bl.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
    SceGxmFragmentProgram *fp = NULL;
    HACT_ENTER(HA_PATCHER);
    int e = sceGxmShaderPatcherCreateFragmentProgram(hle_gxm_patcher, fsptn_id[sel], SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
                                                     s_ms ? ms_mode() : SCE_GXM_MULTISAMPLE_NONE, &bl, vsptn_prog, &fp);
    HACT_LEAVE(HA_PATCHER);
    if (e < 0) { fp = NULL; LOG("GPU --fxp 512: fragment program refused (key %x): %08x\n", (unsigned)key, (unsigned)e); }
    ptn_fps[ptn_nfps].key = key; ptn_fps[ptn_nfps].fp = fp; ptn_nfps++;
    return fp;
}
/* may this native-1 fan draw be drawn lean? *tcc, *ate (1: the GEQUAL test kept as a discard; 0: none) - the texture's
   address modes as pt_lean sets them. ft: --fxp bit 1024 (drop the test where no depth is written: zwr 0) */
static int ptn_lean(const BeDraw *d, SceGxmTexture *txr, int *tcc, int *ate, int ft, int zwr)
{
    uint64_t v = variant_of(d, d->atest, 0, d->cmask) & ~V_BSF;
    const uint64_t ok = V_TEX | V_WS(3) | V_WT(3) | V_FLH | V_TCC | V_ATE | V_ATST(7) | V_AINV;
    if ((v & ~ok) || !(v & V_TEX) || !(v & V_FLH)) return 0;
    *ate = 0;
    if (v & V_ATE) {
        if ((v & V_AINV) || ((v >> 13) & 7) != 5) return 0;   /* (GEQUAL only; the pass-failing second pass is not here: !d->pass2) */
        *ate = !(ft && !zwr);
    }
    v &= ~(uint64_t)(V_ATE | V_ATST(7) | V_AINV);
    int ax[2] = {(int)((v >> 3) & 3), (int)((v >> 5) & 3)};
    SceGxmTextureAddrMode am[2];
    for (int i = 0; i < 2; i++) {
        float n = d->tsize[i], tn = d->tsize[2 + i];
        if (ax[i] == 0) am[i] = SCE_GXM_TEXTURE_ADDR_REPEAT;
        else if (ax[i] == 1 && n == tn && d->toff[i] == 0.0f) am[i] = SCE_GXM_TEXTURE_ADDR_CLAMP;
        else if (ax[i] == 2 && d->toff[i] == 0.0f && d->clampr[2 * i] <= 0.0f && d->clampr[2 * i + 1] >= tn - 1.0f)
            am[i] = SCE_GXM_TEXTURE_ADDR_CLAMP;
        else return 0;
    }
    sceGxmTextureSetUAddrMode(txr, am[0]);
    sceGxmTextureSetVAddrMode(txr, am[1]);
    *tcc = (v & V_TCC) != 0;
    return 1;
}

/* may this draw (the open scene's; GS vertices with the palette atlas layout) be drawn lean? *tcc: its alpha mode;
   txr: the texture's control words as the draw samples them (the P8 view), given the axes' address modes here */
static int pt_lean(const BeDraw *d, SceGxmTexture *txr, int *tcc)
{
    uint64_t v = variant_of(d, d->atest, 0, d->cmask);
    const uint64_t ok = V_TEX | V_FST | V_WS(3) | V_WT(3) | V_FLH | V_TCC;
    if ((v & ~ok) || !(v & V_TEX) || !(v & V_FLH)) { cnt_ptl[1]++; return 0; }
    int ax[2] = {(int)((v >> 3) & 3), (int)((v >> 5) & 3)};
    SceGxmTextureAddrMode am[2];
    for (int i = 0; i < 2; i++) {
        float n = d->tsize[i], tn = d->tsize[2 + i];
        if (ax[i] == 0) am[i] = SCE_GXM_TEXTURE_ADDR_REPEAT;   /* (texfilt checked: the texture's own size, no offset) */
        else if (ax[i] == 1 && n == tn && d->toff[i] == 0.0f) am[i] = SCE_GXM_TEXTURE_ADDR_CLAMP;
        else if (ax[i] == 2 && d->toff[i] == 0.0f && d->clampr[2 * i] <= 0.0f && d->clampr[2 * i + 1] >= tn - 1.0f)
            am[i] = SCE_GXM_TEXTURE_ADDR_CLAMP;   /* (the region is the whole texture) */
        else { cnt_ptl[2]++; return 0; }
    }
    sceGxmTextureSetUAddrMode(txr, am[0]);
    sceGxmTextureSetVAddrMode(txr, am[1]);
    *tcc = (v & V_TCC) != 0;
    return 1;
}

/* op: a one-pass variant (its own blend and colour mask: none here) */
static SceGxmFragmentProgram *fprog(const BeDraw *d, int cmask, const Fs *f, int native, int op)
{
    uint64_t nk = native == 17 ? 1ull << 52 : native == 9 ? 1ull << 56 : native == 8 ? 1ull << 57 : native == 7 ? 1ull << 58 : native == 6 ? 1ull << 59 : native == 5 ? 1ull << 60 : (uint64_t)(native & 1) << 63 | (uint64_t)(native >> 1) << 61;
    uint64_t key = op ? (uint64_t)1 << 62 | (uint64_t)(uintptr_t)f << 16 | nk :
                   (uint64_t)(d->blend ? 1 | d->beq << 1 | d->bsrc << 2 | d->bdst << 5 : 0) | (uint64_t)cmask << 8 |
                   (uint64_t)(uintptr_t)f << 16 | nk;
    key |= (uint64_t)s_ms << 48;                   /* (--msaa: the open scene's mode; bits 48-55 are free) */
    uint32_t hsh = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 54), slot = hsh;
    for (;;) {
        if (!fps[slot].fp) break;
        if (fps[slot].key == key) return fps[slot].fp == FP_FAILED ? NULL : fps[slot].fp;
        slot = (slot + 1) & 1023;
        if (slot == hsh) break;
    }
    SceGxmBlendInfo bl;
    memset(&bl, 0, sizeof bl);
    bl.colorMask = (uint8_t)(((cmask & 1) ? SCE_GXM_COLOR_MASK_R : 0) | ((cmask & 2) ? SCE_GXM_COLOR_MASK_G : 0) |
                             ((cmask & 4) ? SCE_GXM_COLOR_MASK_B : 0) | ((cmask & 8) ? SCE_GXM_COLOR_MASK_A : 0));
    bl.colorFunc = d->blend ? (d->beq == BE_REVSUB ? SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT : SCE_GXM_BLEND_FUNC_ADD)
                            : SCE_GXM_BLEND_FUNC_NONE;
    bl.alphaFunc = d->blend ? SCE_GXM_BLEND_FUNC_ADD : SCE_GXM_BLEND_FUNC_NONE;
    bl.colorSrc = d->blend ? bfac[d->bsrc] : SCE_GXM_BLEND_FACTOR_ONE;
    bl.colorDst = d->blend ? bfac[d->bdst] : SCE_GXM_BLEND_FACTOR_ZERO;
    bl.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
    bl.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
    SceGxmFragmentProgram *fp = NULL;
    HACT_ENTER(HA_PATCHER);
    int e = sceGxmShaderPatcherCreateFragmentProgram(hle_gxm_patcher, f->id, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
                                                     s_ms ? ms_mode() : SCE_GXM_MULTISAMPLE_NONE, op ? NULL : &bl,
                                                     native == 17 ? vsfu_prog : native == 9 ? vsf_prog : native == 8 ? vsc_progs[1] : native == 7 ? vsra_prog : native == 6 ? vsc_prog : native == 5 ? vsa_prog : native == 3 ? vsr_prog :
                                                     native == 2 ? vsn2_prog : native ? vsn_prog : vs_prog, &fp);
    HACT_LEAVE(HA_PATCHER);
    if (e < 0 || !fp) {   /* loud: the draws of this key are lost (the patcher's heaps full: hle_gxm_patcher_usage) */
        nfp_fail++;
        if (nfp_fail <= 8 || (nfp_fail & 63) == 0) {
            char u[200];
            hle_gxm_patcher_usage(u, sizeof u);
            LOG("GPU: FRAGMENT PROGRAM REFUSED %03llx (key %016llx): %08x; its draws are lost; %d programs kept, %u refused; %s\n",
                (unsigned long long)(key & 0xFFFF), (unsigned long long)key, (unsigned)e, nfps, nfp_fail, u);
        }
        if (nfps < 900 && !fps[slot].fp) { fps[slot].key = key; fps[slot].fp = FP_FAILED; nfps++; }
        return NULL;
    }
    if (nfps < 900 && !fps[slot].fp) { fps[slot].key = key; fps[slot].fp = fp; nfps++; }
    else if (nfp_full++ < 4 || (nfp_full & 1023) == 0) {   /* (not kept: made again on every use; the patcher refcounts it) */
        char u[200];
        hle_gxm_patcher_usage(u, sizeof u);
        LOG("GPU: FRAGMENT PROGRAM TABLE FULL (%d kept): program %016llx not kept (%u times); %s\n", nfps,
            (unsigned long long)key, nfp_full, u);
    }
    return fp;
}

const char *be_name(void) { return "sceGxm"; }
int be_fogw_ok(void) { return vprog_gf != NULL; }   /* (--fog 3: ff12_gpu_be.h) */

static const SceGxmProgramParameter *param(const SceGxmProgram *p, const char *n)
{
    const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(p, n);
    if (!q) LOG("GPU: shader parameter %s not found\n", n);
    return q;
}

/* --cchar: a character vertex program (k 0 full, 1 small) from Cg source: compiled, its attributes, its parameters */
static void char_prog(const char *src, int k, const char *what)
{
    SceGxmProgram *pg = hle_gxm_compile(src, 0, what);
    SceGxmShaderPatcherId id = pg ? hle_gxm_register(pg) : 0;
    if (!id) return;
    SceGxmVertexAttribute ac[6];
    memset(ac, 0, sizeof ac);
    const char *nn[6] = {"a_pos", "a_nrm", "a_col", "a_st", "a_bi", "a_w"};
    uint16_t coff[6] = {0, 12, 20, 24, 32, 36};
    uint8_t cfmt[6] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_S16, SCE_GXM_ATTRIBUTE_FORMAT_U8N,
                       SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8, SCE_GXM_ATTRIBUTE_FORMAT_F32};
    uint8_t ccnt[6] = {3, 3, 4, 2, 4, 3};
    for (int i = 0; i < 6; i++) {
        const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(pg, nn[i]);
        if (!q) return;
        ac[i].offset = coff[i]; ac[i].format = cfmt[i]; ac[i].componentCount = ccnt[i];
        ac[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
    }
    SceGxmVertexStream cst = {sizeof(VtxC), SCE_GXM_INDEX_SOURCE_INDEX_32BIT};
    SceGxmVertexProgram *vp = NULL;
    if (sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, id, ac, 6, &cst, 1, &vp) < 0 || !vp) return;
    static const char *const un[23] = {"u_scale", "u_m0", "u_m1", "u_m2", "u_m3", "u_l0", "u_l1", "u_l2", "u_l3", "u_l4",
                                       "u_l5", "u_k0", "u_k1", "u_k2", "u_k3", "u_k4", "u_k5", "u_k6", "u_par", "u_xf",
                                       "u_skin", "u_env", "u_clip"};
    int all = 1;
    for (int i = 0; i < (k ? 22 : 23); i++) all &= (pcq[k][i] = sceGxmProgramFindParameterByName(pg, un[i])) != NULL;
    all &= (pcpal[k] = sceGxmProgramFindParameterByName(pg, "u_bpal")) != NULL;
    if (!all) return;
    vsc_progs[k] = pg;
    vprog_cs[k] = vp;
}

/* --shcwarm N (lane SHADERS, a one-off tool run, never a player's): the program sources a host census gathered (the
   gxmhost harness: tools/gxmhost, work/shaders) compiled into the card's shader cache at start-up, each one the cache
   does not hold yet - then harvested from the Vita into the shipped pack (work/vita/shc_harvest.py). The sources are
   linked in only by a warm build (ff12_shcwarm_z: zlib, records of a letter, text and NUL: 'f' | 'v' + a program's
   source exactly as the back-end compiles it, or 'k' + a GS variant key in hex - its source made here by variant_src, so
   keys from any build's logs give this build's programs); without it --shcwarm says so and does nothing */
extern const unsigned char ff12_shcwarm_z[] __attribute__((weak));
extern const unsigned int ff12_shcwarm_zn __attribute__((weak)), ff12_shcwarm_n __attribute__((weak));
#include <zlib.h>
static void shc_warm_all(void)
{
    if (!ff12_shcwarm_z || !&ff12_shcwarm_zn || !&ff12_shcwarm_n) { LOG("SHCWARM: no warm list in this build\n"); return; }
    uLongf n = ff12_shcwarm_n;
    unsigned char *b = malloc(n + 1);
    if (!b || uncompress(b, &n, ff12_shcwarm_z, ff12_shcwarm_zn) != Z_OK) { LOG("SHCWARM: the list did not unpack\n"); free(b); return; }
    b[n] = 0;
    unsigned tot = 0, made = 0, had = 0, bad = 0;
    for (size_t i = 0; i < n; i += strlen((char *)b + i) + 1) tot += b[i] == 'f' || b[i] == 'v' || b[i] == 'k';
    static char vs[16384];
    SceInt64 t0 = sceKernelGetProcessTimeWide();
    LOG("SHCWARM: %u programs to check\n", tot);
    unsigned k = 0;
    for (size_t i = 0; i < n; i += strlen((char *)b + i) + 1) {
        int r;
        if (b[i] == 'k') {                         /* (a variant key: this build's source for it, as fs_for_ makes it) */
            variant_src(vs, strtoull((const char *)b + i + 1, NULL, 16));
            char *t = seam_text(vs, 1);
            r = hle_gxm_warm(t ? t : vs, 1, "warm variant");
            free(t);
        } else if (b[i] == 'f' || b[i] == 'v') r = hle_gxm_warm((const char *)b + i + 1, b[i] == 'f', "warm");
        else continue;
        made += r > 0; had += r == 0; bad += r < 0;
        sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);
        if (++k % 20 == 0 || k == tot)
            LOG("SHCWARM: %u / %u: compiled %u, cached already %u, failed %u (%llu s)\n", k, tot, made, had, bad,
                (unsigned long long)((sceKernelGetProcessTimeWide() - t0) / 1000000));
    }
    free(b);
    LOG("SHCWARM: done: %u programs, compiled %u, cached already %u, failed %u\n", tot, made, had, bad);
    hle_plat_log_flush();
}

/* ---- the first-start warm-up (recipe 2026-12-14): the pack's key list lists/shader_keys.txt (pack.toml [build] embed:
   linked in as ff12_shader_keys) names the programs the game asks for at run time beyond the fixed set be_init compiles:
   "v <hex>" a GS fragment variant key (its source made here by variant_src, as fs_for_ makes it), "pt" the lean
   particle shaders (--ptlayer 1), "ptn" the native lean ones (--fxp 512 / 1024). Keys are settings, not programs: the
   same list gives this build's sources (a hash of the source names a program, so a generator change renames them all).
   At the end of be_init every listed program no cache holds (app0:shaders.pak, app0:shaders/, the card's cache) is
   compiled into the card's cache with the Vita's compiler, ~2 s each, with a progress line on the screen. START skips
   the rest (they compile on demand in the background, --shcasync); a later start goes on where it stopped (each program
   is saved as it is made). When every listed program is there, the list's fingerprint (FNV-1a 64 of all its sources)
   goes to the card (shaders/warm.txt) and later starts check that one line only.
   Opt-in (a fallback: the VPK ships app0:shaders.pak, the compiled set, and a program missing from it compiles in the
   background when first needed, --shcasync): --shcwarm 2 on (programs the pack holds count as cached: only the
   missing ones compile - e.g. after a shader-generator change made the pack stale); 3 on and the fingerprint ignored
   (every program checked); -1 on only when the VPK ships no app0:shaders.pak; 0 (default) off. be_init's own fixed
   programs compile in place before it (with the warm-up on, the screen shows their count too). */
extern const unsigned char ff12_shader_keys[] __attribute__((weak));
extern const unsigned int ff12_shader_keys_size __attribute__((weak));
#define SHC_WARM_MARK "ux0:data/ps2rc/" HLE_PACK_NAME "/shaders/warm.txt"
static const char shc_title[] = "FIRST START: PREPARING THE GRAPHICS SHADERS (ONCE)";
static unsigned shc_boot_base, shc_boot_seen;     /* (the compile count when be_init began, and when last shown) */
static void shc_boot_note(void)
{
    unsigned n = hle_gxm_compiled_n();
    if (n == shc_boot_seen) return;
    shc_boot_seen = n;
    char l2[96];
    snprintf(l2, sizeof l2, "BASE SET: %u COMPILED", n - shc_boot_base);
    hle_vita_boot_text(shc_title, l2);
}
typedef struct { char *src; int fragment; } ShcItem;
/* the listed programs as this build compiles them (seam_text applied); n items, malloc'd */
static ShcItem *shc_list(unsigned *n)
{
    *n = 0;
    if (!ff12_shader_keys || !&ff12_shader_keys_size) return NULL;
    const char *b = (const char *)ff12_shader_keys, *e = b + ff12_shader_keys_size;
    unsigned cap = 64, k = 0;
    ShcItem *it = malloc(cap * sizeof *it);
    static char src[16384];
    for (const char *l = b; it && l < e; ) {
        const char *nl = memchr(l, '\n', (size_t)(e - l));
        if (!nl) nl = e;
        char ln[64];
        size_t len = (size_t)(nl - l) < sizeof ln - 1 ? (size_t)(nl - l) : sizeof ln - 1;
        memcpy(ln, l, len); ln[len] = 0;
        l = nl + 1;
        const char *add[8];
        int fr[8], na = 0;
        if (ln[0] == 'v' && ln[1] == ' ') {
            variant_src(src, strtoull(ln + 2, NULL, 16));
            add[na] = src; fr[na++] = 1;
        } else if (!strcmp(ln, "pt") && ff12_ptlayer == 1) {
            add[na] = vs_pt_gxm; fr[na++] = 0;
            for (int i = 0; i < 2; i++) { add[na] = fs_pt_gxm[i]; fr[na++] = 1; }
        } else if (!strcmp(ln, "ptn") && ff12_ptlayer == 1 && (ff12_fxp & (512 | 1024))) {
            add[na] = vs_ptn_gxm; fr[na++] = 0;
            for (int i = 0; i < 4; i++) { add[na] = fs_ptn_gxm[i]; fr[na++] = 1; }
        }
        for (int i = 0; i < na; i++) {
            if (k == cap) { ShcItem *t = realloc(it, (cap *= 2) * sizeof *it); if (!t) break; it = t; }
            char *t = seam_text(add[i], fr[i]);
            it[k].src = t ? t : strdup(add[i]);
            it[k].fragment = fr[i];
            if (it[k].src) k++;
        }
    }
    *n = k;
    return it;
}
static void shc_firststart(void)
{
    if (!ff12_shcwarm) return;
    if (!ff12_shader_keys || !&ff12_shader_keys_size) { LOG("SHCWARM: no key list in this build\n"); return; }
    SceIoStat st;
    if (ff12_shcwarm < 0 && sceIoGetstat("app0:shaders.pak", &st) >= 0) {
        LOG("SHCWARM: app0:shaders.pak shipped: no first-start warm-up (--shcwarm 2 asks for it)\n");
        return;
    }
    SceInt64 t0 = sceKernelGetProcessTimeWide();
    unsigned n = 0;
    ShcItem *it = shc_list(&n);
    uint64_t fp = 0xcbf29ce484222325ull;
    for (unsigned i = 0; i < n; i++) {
        fp = (fp ^ (uint8_t)(it[i].fragment ? 'f' : 'v')) * 0x100000001b3ull;
        for (const char *t = it[i].src; *t; t++) fp = (fp ^ (uint8_t)*t) * 0x100000001b3ull;
    }
    char want[40], have[40] = "";
    snprintf(want, sizeof want, "%016llx %u", (unsigned long long)fp, n);
    FILE *f = ff12_shcwarm == 3 ? NULL : fopen(SHC_WARM_MARK, "r");
    if (f) { if (!fgets(have, sizeof have, f)) have[0] = 0; fclose(f); have[strcspn(have, "\r\n")] = 0; }
    unsigned miss = 0, made = 0, bad = 0, skipped = 0;
    if (!strcmp(have, want)) {
        LOG("SHCWARM: the %u listed programs are cached (fingerprint %s)\n", n, want);
        goto out;
    }
    unsigned char *need = calloc(n ? n : 1, 1);
    for (unsigned i = 0; need && i < n; i++) miss += need[i] = !hle_gxm_have(it[i].src, it[i].fragment);
    LOG("SHCWARM: first-start warm-up: %u listed programs, %u not cached (checked in %llu ms; fingerprint %s, card %s)\n",
        n, miss, (unsigned long long)((sceKernelGetProcessTimeWide() - t0) / 1000), want, have[0] ? have : "none");
    hle_plat_log_flush();
    SceInt64 t1 = sceKernelGetProcessTimeWide();
    unsigned k = 0;
    for (unsigned i = 0; need && i < n; i++) {
        if (!need[i]) continue;
        char l2[128];
        unsigned left = miss - k;
        unsigned s = k ? (unsigned)((sceKernelGetProcessTimeWide() - t1) / 1000000 * left / k) : left * 9 / 4;
        snprintf(l2, sizeof l2, "%u / %u  -  ABOUT %u MIN LEFT  -  START: SKIP (GOES ON AT THE NEXT START)", k, miss,
                 (s + 59) / 60);
        if (hle_vita_boot_text(shc_title, l2)) { skipped = miss - k; break; }
        int r = hle_gxm_warm(it[i].src, it[i].fragment, "first-start warm-up");
        made += r > 0; bad += r < 0; k++;
        sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);
        if (k % 20 == 0 || k == miss)
            LOG("SHCWARM: %u / %u: compiled %u, failed %u (%llu s)\n", k, miss, made, bad,
                (unsigned long long)((sceKernelGetProcessTimeWide() - t1) / 1000000));
        if (r < 0) {                               /* (after a failure the compiler fails every later compile: the
                                                      rest on demand; the fingerprint written, or every start retries) */
            LOG("SHCWARM: a compile FAILED: the warm-up stops (the other programs compile on demand)\n");
            skipped = miss - k;
            break;
        }
    }
    free(need);
    if (!skipped || bad) {
        sceIoMkdir("ux0:data/ps2rc/" HLE_PACK_NAME "/shaders", 0777);
        if ((f = fopen(SHC_WARM_MARK, "w"))) { fprintf(f, "%s\n", want); fclose(f); }
    }
    LOG("SHCWARM: done in %llu s: compiled %u, failed %u, %s %u\n",
        (unsigned long long)((sceKernelGetProcessTimeWide() - t0) / 1000000), made, bad,
        bad ? "left to run time" : "skipped (START)", skipped);
out:
    for (unsigned i = 0; i < n; i++) free(it[i].src);
    free(it);
    hle_vita_boot_text("", "");
    hle_plat_log_flush();
}

int be_init(void)
{
    if (!hle_gxm_init()) return 0;
    shc_boot_prog = ff12_shcwarm != 0;             /* (the fixed set's in-place compiles counted on the screen) */
    shc_boot_base = shc_boot_seen = hle_gxm_compiled_n();
    LOG("GPU: compiling the GS shaders\n");
    hle_plat_log_flush();
    vs_prog = hle_gxm_compile(vs_gxm, 0, "GS");
    fs_prog = hle_gxm_compile(fs_gxm, 1, "GS");
    if (!vs_prog || !fs_prog) return 0;
    SceGxmShaderPatcherId vs_id = hle_gxm_register(vs_prog);
    fs_id = hle_gxm_register(fs_prog);
    if (!vs_id || !fs_id) return 0;
    SceGxmVertexAttribute at[4];
    memset(at, 0, sizeof at);
    const char *an[4] = {"a_pos", "a_col", "a_stq", "a_w"};
    uint16_t off[4] = {0, 12, 16, 28};
    uint8_t fmt[4] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32,
                      SCE_GXM_ATTRIBUTE_FORMAT_F32};
    uint8_t cnt[4] = {3, 4, 3, 1};
    for (int i = 0; i < 4; i++) {
        const SceGxmProgramParameter *q = param(vs_prog, an[i]);
        if (!q) return 0;
        at[i].offset = off[i]; at[i].format = fmt[i]; at[i].componentCount = cnt[i];
        at[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
    }
    SceGxmVertexStream st = {sizeof(Vtx), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    int e = sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vs_id, at, 4, &st, 1, &vprog);
    if (e < 0) { LOG("GPU: vertex program: %08x\n", (unsigned)e); return 0; }
    vsf_prog = hle_gxm_compile(vs_gfog_gxm, 0, "GS fog");   /* --fog 3: optional (the GS vertices' fog lost without) */
    SceGxmShaderPatcherId vsf_id = vsf_prog ? hle_gxm_register(vsf_prog) : 0;
    if (vsf_id) {
        SceGxmVertexAttribute af[4];
        memset(af, 0, sizeof af);
        int okf = 1;
        for (int i = 0; i < 4; i++) {
            const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsf_prog, an[i]);
            if (!q) { okf = 0; break; }
            af[i].offset = off[i]; af[i].format = fmt[i]; af[i].componentCount = cnt[i];
            af[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
        }
        if (!okf || sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vsf_id, af, 4, &st, 1, &vprog_gf) < 0) vprog_gf = NULL;
        pgf_scale = vprog_gf ? sceGxmProgramFindParameterByName(vsf_prog, "u_scale") : NULL;
        if (!pgf_scale) vprog_gf = NULL;
    }
    sh_na += !(vprog_gf);
    LOG("GPU: GS fog vertex shader (--fog) %s\n", vprog_gf ? "ready" : "NOT available");
    vsn_prog = hle_gxm_compile(vs_native_gxm, 0, "GS native");   /* optional: without it the native modes draw as GS */
    SceGxmShaderPatcherId vsn_id = vsn_prog ? hle_gxm_register(vsn_prog) : 0;
    if (vsn_id) {
        SceGxmVertexAttribute an_[3];
        memset(an_, 0, sizeof an_);
        const char *nn[3] = {"a_pos", "a_col", "a_st"};
        uint16_t noff[3] = {0, 16, 20};
        uint8_t nfmt[3] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8, SCE_GXM_ATTRIBUTE_FORMAT_F32};
        uint8_t ncnt[3] = {4, 4, 3};
        int okn = 1;
        for (int i = 0; i < 3; i++) {
            const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsn_prog, nn[i]);
            if (!q) { okn = 0; break; }
            an_[i].offset = noff[i]; an_[i].format = nfmt[i]; an_[i].componentCount = ncnt[i];
            an_[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
        }
        SceGxmVertexStream nst = {sizeof(VtxN), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
        if (okn && sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vsn_id, an_, 3, &nst, 1, &vprog_n) < 0) vprog_n = NULL;
        SceGxmVertexStream nst32 = {sizeof(VtxN), SCE_GXM_INDEX_SOURCE_INDEX_32BIT};
        if (okn && sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vsn_id, an_, 3, &nst32, 1, &vprog_n32) < 0)
            vprog_n32 = NULL;
        if (vprog_n) {
            pn_scale = sceGxmProgramFindParameterByName(vsn_prog, "u_scale");
            const char *mn[4] = {"u_m0", "u_m1", "u_m2", "u_m3"};
            for (int i = 0; i < 4; i++) pn_m[i] = sceGxmProgramFindParameterByName(vsn_prog, mn[i]);
            pn_cs = sceGxmProgramFindParameterByName(vsn_prog, "u_cs");
            pn_par = sceGxmProgramFindParameterByName(vsn_prog, "u_par");
            pn_xf = sceGxmProgramFindParameterByName(vsn_prog, "u_xf");
            pn_fog = sceGxmProgramFindParameterByName(vsn_prog, "u_fog");   /* (--fog) */
            if (!pn_scale || !pn_m[0] || !pn_m[1] || !pn_m[2] || !pn_m[3] || !pn_cs || !pn_par || !pn_xf || !pn_fog) vprog_n = NULL;
        }
    }
    sh_na += !(vprog_n);
    LOG("GPU: native vertex shader %s\n", vprog_n ? "ready" : "NOT available (the native modes draw as GS)");
    if (vprog_n && !vprog_n32) sh_na++;
    if (vprog_n && !vprog_n32) LOG("GPU: the native vertex shader indexed by 32 bits NOT available (no --cenv arena)\n");
    if (vprog_n32) {                               /* --envgpu: optional (without it the lit env items stay on the CPU) */
        vsnl_prog = hle_gxm_compile(vs_nlit_gxm, 0, "lit env");
        SceGxmShaderPatcherId vsnl_id = vsnl_prog ? hle_gxm_register(vsnl_prog) : 0;
        if (vsnl_id) {
            SceGxmVertexAttribute al[4];
            memset(al, 0, sizeof al);
            const char *nn[4] = {"a_pos", "a_nrm", "a_col", "a_st"};
            uint16_t loff[4] = {0, 16, 24, 32};
            uint8_t lfmt[4] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_S16, SCE_GXM_ATTRIBUTE_FORMAT_S16,
                               SCE_GXM_ATTRIBUTE_FORMAT_F32};
            uint8_t lcnt[4] = {4, 4, 4, 3};
            int okl = 1;
            for (int i = 0; i < 4; i++) {
                const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsnl_prog, nn[i]);
                if (!q) { okl = 0; break; }
                al[i].offset = loff[i]; al[i].format = lfmt[i]; al[i].componentCount = lcnt[i];
                al[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
            }
            SceGxmVertexStream lst = {sizeof(VtxL), SCE_GXM_INDEX_SOURCE_INDEX_32BIT};
            if (okl && sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vsnl_id, al, 4, &lst, 1, &vprog_nl) < 0) vprog_nl = NULL;
            if (!okl) vprog_nl = NULL;
            static const char *const ln[17] = {"u_scale", "u_m0", "u_m1", "u_m2", "u_m3", "u_cs", "u_par", "u_xf", "u_fog",
                                               "u_n0", "u_n1", "u_n2", "u_l0", "u_l1", "u_l2", "u_l3", "u_lp"};
            for (int i = 0; vprog_nl && i < 17; i++)
                if (!(pl_q[i] = sceGxmProgramFindParameterByName(vsnl_prog, ln[i]))) vprog_nl = NULL;
        }
        LOG("GPU: lit env vertex shader (--envgpu) %s\n", vprog_nl ? "ready" : "NOT available (lit env items lit on the CPU)");
    }
    if (vprog_n && ff12_wgpu_want()) {             /* --wgpu 1: optional (without it the water is drawn as before) */
        vsw_prog = hle_gxm_compile(vs_water_gxm, 0, "water surface");
        SceGxmShaderPatcherId vsw_id = vsw_prog ? hle_gxm_register(vsw_prog) : 0;
        if (vsw_id) {
            SceGxmVertexAttribute aw[3];
            memset(aw, 0, sizeof aw);
            const char *nn[3] = {"a_pos", "a_col", "a_st"};
            uint16_t woff[3] = {0, 16, 20};
            uint8_t wfmt[3] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8, SCE_GXM_ATTRIBUTE_FORMAT_F32};
            uint8_t wcnt[3] = {4, 4, 3};
            int na = 0;
            for (int i = 0; i < 3; i++) {              /* (one the compiler left out is not bound) */
                const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsw_prog, nn[i]);
                if (!q) continue;
                aw[na].offset = woff[i]; aw[na].format = wfmt[i]; aw[na].componentCount = wcnt[i];
                aw[na].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
                na++;
            }
            SceGxmVertexStream wst = {sizeof(VtxN), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
            if (na < 2 || sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vsw_id, aw, (unsigned)na, &wst, 1, &vprog_w) < 0)
                { LOG("GPU: water surface vertex program not made (%d attributes)\n", na); vprog_w = NULL; }
            static const char *const wn[11] = {"u_scale", "u_m0", "u_m1", "u_m2", "u_m3", "u_xf", "u_wc", "u_w1", "u_w2",
                                               "u_w3", "u_w4"};
            for (int i = 0; vprog_w && i < 11; i++)
                if (!(pw_q[i] = sceGxmProgramFindParameterByName(vsw_prog, wn[i]))) {
                    LOG("GPU: water surface vertex shader: no parameter %s\n", wn[i]);
                    vprog_w = NULL;
                }
        }
        LOG("GPU: water surface vertex shader (--wgpu) %s\n", vprog_w ? "ready" : "NOT available (the water drawn as before)");
    }
    if (vprog_w && (ff12_wg2_want() & 1)) {        /* --wg2 1 (W2a): optional (without it kind 6 as before) */
        vsw2_prog = hle_gxm_compile(vs_water2_gxm, 0, "water surface W2");
        SceGxmShaderPatcherId vsw2_id = vsw2_prog ? hle_gxm_register(vsw2_prog) : 0;
        if (vsw2_id) {
            SceGxmVertexAttribute aw[2];
            memset(aw, 0, sizeof aw);
            const char *nn[2] = {"a_w", "a_rc"};
            uint16_t woff[2] = {0, 12};
            uint8_t wfmt[2] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8};
            uint8_t wcnt[2] = {3, 2};
            int na = 0;
            for (int i = 0; i < 2; i++) {
                const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsw2_prog, nn[i]);
                if (!q) continue;
                aw[na].offset = woff[i]; aw[na].format = wfmt[i]; aw[na].componentCount = wcnt[i];
                aw[na].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
                na++;
            }
            SceGxmVertexStream wst = {16, SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
            if (na < 2 || sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vsw2_id, aw, (unsigned)na, &wst, 1, &vprog_w2) < 0)
                { LOG("GPU: water surface W2 vertex program not made (%d attributes)\n", na); vprog_w2 = NULL; }
            static const char *const wn[12] = {"u_scale", "u_m0", "u_m1", "u_m2", "u_m3", "u_xf", "u_wc", "u_w1", "u_w2",
                                               "u_w3", "u_w4", "u_g"};
            for (int i = 0; vprog_w2 && i < 12; i++)
                if (!(pw2_q[i] = sceGxmProgramFindParameterByName(vsw2_prog, wn[i]))) {
                    LOG("GPU: water surface W2 vertex shader: no parameter %s\n", wn[i]);
                    vprog_w2 = NULL;
                }
        }
        LOG("GPU: water surface W2 vertex shader (--wg2 1) %s\n", vprog_w2 ? "ready" : "NOT available (kind 6 as before)");
    }
    if (vprog_n && ((ff12_sv7 & 1) || (ff12_sv8 & 0x73))) {   /* --sv7 1 / --sv8 1: optional (without it the program runs) */
        vss_prog = (ff12_sv8 & 0x73) ? hle_gxm_compile(vs_strip8_gxm, 0, "strip vertices SV8")
                                  : hle_gxm_compile(vs_strip7_gxm, 0, "strip vertices SV7");
        SceGxmShaderPatcherId vss_id = vss_prog ? hle_gxm_register(vss_prog) : 0;
        if (vss_id) {
            SceGxmVertexAttribute as[3];
            memset(as, 0, sizeof as);
            const char *nn[3] = {"a_st", "a_col", "a_pos"};
            uint16_t soff[3] = {0, 16, 32};
            uint8_t scnt[3] = {3, 4, 3};
            int na = 0;
            for (int i = 0; i < 3; i++) {
                const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vss_prog, nn[i]);
                if (!q) continue;
                as[na].offset = soff[i]; as[na].format = SCE_GXM_ATTRIBUTE_FORMAT_F32; as[na].componentCount = scnt[i];
                as[na].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
                na++;
            }
            SceGxmVertexStream sst = {48, SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
            if (na < 3 || sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vss_id, as, (unsigned)na, &sst, 1, &vprog_s7) < 0)
                { LOG("GPU: SV7 vertex program not made (%d attributes)\n", na); vprog_s7 = NULL; }
            static const char *const sn[9] = {"u_scale", "u_m0", "u_m1", "u_m2", "u_m3", "u_cs", "u_par", "u_box", "u_xf"};
            for (int i = 0; vprog_s7 && i < 9; i++)
                if (!(ps7_q[i] = sceGxmProgramFindParameterByName(vss_prog, sn[i]))) {
                    LOG("GPU: SV7 vertex shader: no parameter %s\n", sn[i]);
                    vprog_s7 = NULL;
                }
        }
        LOG("GPU: SV7 strip vertices vertex shader (--sv7 1) %s\n", vprog_s7 ? "ready" : "NOT available (the program)");
    }
    {   extern int ff12_mflush;
    if (ff12_mflush & 16) {                        /* --mflush 16 (lane MFUSE): optional (without it b78e's two passes stay) */
        {   /* (--gscol: both colours + 1/32, as every GS vertex program - without it bytes 128 floor to 127 in the
               fragment: both passes' texels and alphas a level dark, the burst ~3 levels darker over many layers) */
            static char fsrc[2048];
            const char *src = vs_fuse_gxm;
            if (ff12_gscol && strlen(vs_fuse_gxm) + 64 < sizeof fsrc) {
                char *o = fsrc;
                for (const char *q = vs_fuse_gxm; *q;) {
                    if (!strncmp(q, "a_col * 255.0;", 14)) { strcpy(o, "a_col * 255.0 + 1.0 / 32.0;"); o += strlen(o); q += 14; }
                    else if (!strncmp(q, "a_col2 * 255.0;", 15)) { strcpy(o, "a_col2 * 255.0 + 1.0 / 32.0;"); o += strlen(o); q += 15; }
                    else *o++ = *q++;
                }
                *o = 0;
                src = fsrc;
            }
            vsfu_prog = hle_gxm_compile(src, 0, "b78e fused passes MFUSE");
        }
        SceGxmShaderPatcherId vfu_id = vsfu_prog ? hle_gxm_register(vsfu_prog) : 0;
        if (vfu_id) {
            SceGxmVertexAttribute af[5];
            memset(af, 0, sizeof af);
            const char *nn[5] = {"a_pos", "a_col", "a_stq", "a_col2", "a_st2"};
            const uint16_t foff[5] = {0, 12, 16, 28, 32};
            const uint8_t ffmt[5] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32,
                                     SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32};
            const uint8_t fcnt[5] = {3, 4, 3, 4, 4};   /* (a_st2: S2 T2 and VtxF.pad) */
            int ok = 1;
            for (int i = 0; i < 5; i++) {
                const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsfu_prog, nn[i]);
                if (!q) { ok = 0; break; }
                af[i].offset = foff[i]; af[i].format = ffmt[i]; af[i].componentCount = fcnt[i];
                af[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
            }
            SceGxmVertexStream fst = {sizeof(VtxF), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
            if (!ok || sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vfu_id, af, 5, &fst, 1, &vprog_fu) < 0) vprog_fu = NULL;
            pfu_scale = vprog_fu ? sceGxmProgramFindParameterByName(vsfu_prog, "u_scale") : NULL;
            if (!pfu_scale) vprog_fu = NULL;
        }
        LOG("GPU: MFUSE fused b78e vertex shader (--mflush 16) %s\n", vprog_fu ? "ready" : "NOT available (two passes)");
    } }
    vsn2_prog = hle_gxm_compile(vs_native2_gxm, 0, "render mode 2");   /* optional, as the native one */
    SceGxmShaderPatcherId vsn2_id = vsn2_prog ? hle_gxm_register(vsn2_prog) : 0;
    if (vsn2_id) {
        SceGxmVertexAttribute a2[4];
        memset(a2, 0, sizeof a2);
        const char *nn[4] = {"a_pos", "a_nrm", "a_col", "a_st"};
        uint16_t noff[4] = {0, 12, 24, 40};
        uint8_t ncnt[4] = {3, 3, 4, 2};
        int okn = 1;
        for (int i = 0; i < 4; i++) {
            const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsn2_prog, nn[i]);
            if (!q) { okn = 0; break; }
            a2[i].offset = noff[i]; a2[i].format = SCE_GXM_ATTRIBUTE_FORMAT_F32; a2[i].componentCount = ncnt[i];
            a2[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
        }
        SceGxmVertexStream nst = {sizeof(VtxN2), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
        if (okn && sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vsn2_id, a2, 4, &nst, 1, &vprog_n2) < 0) vprog_n2 = NULL;
        if (vprog_n2) {
            char nm[8];
            int all = (p2_scale = sceGxmProgramFindParameterByName(vsn2_prog, "u_scale")) != NULL;
            for (int i = 0; i < 4; i++) { snprintf(nm, sizeof nm, "u_m%d", i); all &= (p2_m[i] = sceGxmProgramFindParameterByName(vsn2_prog, nm)) != NULL; }
            for (int i = 0; i < 6; i++) { snprintf(nm, sizeof nm, "u_l%d", i); all &= (p2_l[i] = sceGxmProgramFindParameterByName(vsn2_prog, nm)) != NULL; }
            for (int i = 0; i < 7; i++) { snprintf(nm, sizeof nm, "u_k%d", i); all &= (p2_k[i] = sceGxmProgramFindParameterByName(vsn2_prog, nm)) != NULL; }
            all &= (p2_par = sceGxmProgramFindParameterByName(vsn2_prog, "u_par")) != NULL;
            all &= (p2_xf = sceGxmProgramFindParameterByName(vsn2_prog, "u_xf")) != NULL;
            if (!all) vprog_n2 = NULL;
        }
    }
    sh_na += !(vprog_n2);
    LOG("GPU: render mode 2 vertex shader %s\n", vprog_n2 ? "ready" : "NOT available");
    if (vprog_n2) {                                /* --cchar: optional, as mode 2's */
        static char sm[8192], t1[8192], t2[8192], t3[8192];
        char_prog(vs_char_gxm, 0, "characters");
        if (rv_sub(t1, sizeof t1, vs_char_gxm, "uniform float4 u_bpal[96], uniform float4 u_clip,", "uniform float4 u_bpal[48],") &&
            rv_sub(t2, sizeof t2, t1, ", float out v_clip : CLP0)", ")") &&
            rv_sub(t3, sizeof t3, t2, "  float3 sv = p.xyz * (1.0 / p.w);\n", "") &&
            rv_sub(sm, sizeof sm, t3, "  float vin = (p.w > 0.0 && sv.x > 0.0 && sv.x < u_clip.x && sv.y > 0.0 && sv.y < u_clip.y && sv.z > 0.0 && sv.z < u_clip.z) ? 1.0 : 0.0;\n", "") &&
            rv_sub(t1, sizeof t1, sm, "  v_clip = (u_clip.w > 0.5 && vin < 0.5) ? -1.0e9 : 1.0;\n", ""))
            char_prog(t1, 1, "characters, 12 matrices");
        if (!vprog_cs[0]) vprog_cs[1] = NULL;      /* (the full one is the one every sub-draw can take) */
    }
    sh_na += !(vprog_c);
    LOG("GPU: character vertex shader (--cchar) %s%s\n", vprog_c ? "ready" : "NOT available",
        vprog_c && vprog_cs[1] ? " (and its 12-matrix form)" : vprog_c ? " (its 12-matrix form NOT available: the full one only)" : "");
    p_scale = param(vs_prog, "u_scale");
    p_tsize = param(fs_prog, "u_tsize"); p_toff = param(fs_prog, "u_toff"); p_mode = param(fs_prog, "u_mode"); p_clamp = param(fs_prog, "u_clamp");
    p_atest = param(fs_prog, "u_atest"); p_afix = param(fs_prog, "u_afix"); p_palon = param(fs_prog, "u_palon");
    p_sc = param(fs_prog, "u_sc");
    const SceGxmProgramParameter *pt = param(fs_prog, "u_tex"), *pp = param(fs_prog, "u_pal");
    if (!p_scale || !p_tsize || !p_toff || !p_mode || !p_clamp || !p_atest || !p_afix || !p_palon || !p_sc || !pt || !pp) return 0;
    s_tex = sceGxmProgramParameterGetResourceIndex(pt);
    s_pal = sceGxmProgramParameterGetResourceIndex(pp);
    fs_uber.id = fs_id;
    fs_params(&fs_uber, fs_prog);
    {   /* --gpureint 1: the uber shader with the GPU CLUT lookup (else the option is turned off) */
        extern int ff12_gpu_reint_on(void);
        extern int ff12_gpu_reint;
        if (ff12_gpu_reint_on()) {
            SceGxmProgram *pg = hle_gxm_compile(fs_gxm_gpal, 1, "GS GPU CLUT");
            SceGxmShaderPatcherId gid = pg ? hle_gxm_register(pg) : 0;
            if (gid) { fs_uber_gpal.id = gid; fs_params(&fs_uber_gpal, pg); }
            else ff12_gpu_reint = 0;
            LOG("GPU: GPU CLUT shader %s\n", gid ? "ready (--gpureint 1)" : "did NOT compile: --gpureint off");
        }
    }
    {   /* --glyphbatch: the per-vertex clamp vertex shader and uber shaders (else BeDraw.rv is never asked for) */
        extern int ff12_gpu_gb_asked(void);
        extern int ff12_gpu_reint_on(void);
        static char fr[8192], t1[8192], t2[8192];
        int ok = 0;
        if (ff12_gpu_gb_asked()) {
            vsr_prog = hle_gxm_compile(vs_rv_gxm, 0, "GS per-vertex clamp");
            SceGxmShaderPatcherId vr_id = vsr_prog ? hle_gxm_register(vsr_prog) : 0;
            if (vr_id) {
                SceGxmVertexAttribute ar[4];
                memset(ar, 0, sizeof ar);
                const char *rn[4] = {"a_pos", "a_col", "a_st", "a_rc"};
                uint16_t roff[4] = {0, 12, 16, 24};
                uint8_t rfmt[4] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32,
                                   SCE_GXM_ATTRIBUTE_FORMAT_U16};
                uint8_t rcnt[4] = {3, 4, 2, 4};
                int okr = 1;
                for (int i = 0; i < 4; i++) {
                    const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsr_prog, rn[i]);
                    if (!q) { okr = 0; break; }
                    ar[i].offset = roff[i]; ar[i].format = rfmt[i]; ar[i].componentCount = rcnt[i];
                    ar[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
                }
                SceGxmVertexStream rst = {sizeof(Vtx), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
                if (okr && sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vr_id, ar, 4, &rst, 1, &vprog_r) < 0) vprog_r = NULL;
                pr_scale = vprog_r ? sceGxmProgramFindParameterByName(vsr_prog, "u_scale") : NULL;
                if (!pr_scale) vprog_r = NULL;
            }
            /* the uber shaders: v_rc after v_pix, no u_clamp uniform, u_clamp a local of v_rc */
            for (int g = 0; g < 2 && vprog_r; g++) {
                if (g && !(ff12_gpu_reint_on() && fs_uber_gpal.id)) break;
                Fs *fu = g ? &fs_uber_rv_gpal : &fs_uber_rv;
                const char *src = g ? fs_gxm_gpal : fs_gxm;
                SceGxmProgram *pg = NULL;
                if (rv_sub(t1, sizeof t1, src, "float3 v_pix : TEXCOORD2,", "float3 v_pix : TEXCOORD2, float4 v_rc : TEXCOORD3,") &&
                    rv_sub(t2, sizeof t2, t1, "uniform float4 u_clamp, ", "") &&
                    rv_sub(fr, sizeof fr, t2, ") : COLOR {\n", ") : COLOR {\n" RV_LOCAL_CG))
                    pg = hle_gxm_compile(fr, 1, g ? "GS per-vertex clamp GPU CLUT" : "GS per-vertex clamp");
                SceGxmShaderPatcherId id = pg ? hle_gxm_register(pg) : 0;
                if (id) { fu->id = id; fs_params(fu, pg); }
            }
            /* (with --gpureint: a GPU CLUT batch whose variant fails needs the GPU CLUT uber shader too) */
            ok = vprog_r && fs_uber_rv.id && (!(ff12_gpu_reint_on() && fs_uber_gpal.id) || fs_uber_rv_gpal.id);
            if (!ok) vprog_r = NULL;
            vo_r = vprog_r ? (int16_t)uf_off(vsr_prog, pr_scale, 2) : -1;
            vfast[3] = vo_r >= 0;
            sh_na += !(ok);
            LOG("GPU: per-vertex clamp shaders (--glyphbatch) %s%s\n", ok ? "ready" : "NOT available",
                ok && ff12_gpu_reint_on() ? (fs_uber_rv_gpal.id ? " (GPU CLUT uber too)" : " (no GPU CLUT uber)") : "");
        }
    }
    {   /* --clutatlas: the palette atlas vertex shader and uber shader (else BeDraw.atl is never asked for) */
        extern int ff12_gpu_ca_asked(void);
        static char fa[8192], t1[8192];
        if (ff12_gpu_ca_asked()) {
            vsa_prog = hle_gxm_compile(vs_atl_gxm, 0, "GS palette atlas");
            SceGxmShaderPatcherId va_id = vsa_prog ? hle_gxm_register(vsa_prog) : 0;
            if (va_id) {
                SceGxmVertexAttribute aa[4];
                memset(aa, 0, sizeof aa);
                const char *an_[4] = {"a_pos", "a_col", "a_stq", "a_w"};
                uint16_t aoff[4] = {0, 12, 16, 28};
                uint8_t afmt[4] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32,
                                   SCE_GXM_ATTRIBUTE_FORMAT_F32};
                uint8_t acnt[4] = {3, 4, 3, 1};
                int oka = 1;
                for (int i = 0; i < 4; i++) {
                    const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsa_prog, an_[i]);
                    if (!q) { oka = 0; break; }
                    aa[i].offset = aoff[i]; aa[i].format = afmt[i]; aa[i].componentCount = acnt[i];
                    aa[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
                }
                SceGxmVertexStream ast = {sizeof(Vtx), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
                if (oka && sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, va_id, aa, 4, &ast, 1, &vprog_a) < 0) vprog_a = NULL;
                pa_scale = vprog_a ? sceGxmProgramFindParameterByName(vsa_prog, "u_scale") : NULL;
                if (!pa_scale) vprog_a = NULL;
            }
            if (vprog_a) {                         /* the uber shader: v_pr after v_pix, the palette's row from it */
                SceGxmProgram *pg = NULL;
                if (rv_sub(t1, sizeof t1, fs_gxm, CA_VAR_CG_FROM, CA_VAR_CG) && rv_sub(fa, sizeof fa, t1, CA_PAL_FROM, CA_PAL_CG))
                    pg = hle_gxm_compile(fa, 1, "GS palette atlas");
                SceGxmShaderPatcherId id = pg ? hle_gxm_register(pg) : 0;
                if (id) { fs_uber_atl.id = id; fs_params(&fs_uber_atl, pg); }
                else vprog_a = NULL;
            }
            vo_a = vprog_a ? (int16_t)uf_off(vsa_prog, pa_scale, 2) : -1;
            vfast[4] = vo_a >= 0;
            sh_na += !(vprog_a);
            LOG("GPU: palette atlas shaders (--clutatlas) %s\n", vprog_a ? "ready" : "NOT available");
        }
    }
    {   /* --glyphbatch 2: the per-vertex clamp + palette atlas row vertex shader and uber shader */
        extern int ff12_gpu_gb_asked(void), ff12_gpu_ca_asked(void), ff12_gpu_glyphbatch;
        static char f1[8192], f2[8192], f3[8192];
        if (vprog_r && vprog_a && ff12_gpu_gb_asked() && ff12_gpu_glyphbatch >= 2 && ff12_gpu_ca_asked()) {
            vsra_prog = hle_gxm_compile(vs_rvatl_gxm, 0, "GS per-vertex clamp + palette atlas");
            SceGxmShaderPatcherId vr_id = vsra_prog ? hle_gxm_register(vsra_prog) : 0;
            if (vr_id) {
                SceGxmVertexAttribute ar[4];
                memset(ar, 0, sizeof ar);
                const char *rn[4] = {"a_pos", "a_col", "a_st", "a_rc"};
                uint16_t roff[4] = {0, 12, 16, 24};
                uint8_t rfmt[4] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32,
                                   SCE_GXM_ATTRIBUTE_FORMAT_U16};
                uint8_t rcnt[4] = {3, 4, 2, 4};
                int okr = 1;
                for (int i = 0; i < 4; i++) {
                    const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vsra_prog, rn[i]);
                    if (!q) { okr = 0; break; }
                    ar[i].offset = roff[i]; ar[i].format = rfmt[i]; ar[i].componentCount = rcnt[i];
                    ar[i].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
                }
                SceGxmVertexStream rst = {sizeof(Vtx), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
                if (okr && sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vr_id, ar, 4, &rst, 1, &vprog_ra) < 0) vprog_ra = NULL;
                pra_scale = vprog_ra ? sceGxmProgramFindParameterByName(vsra_prog, "u_scale") : NULL;
                if (!pra_scale) vprog_ra = NULL;
            }
            if (vprog_ra) {                        /* the uber shader: v_rc, v_pr after v_pix; u_clamp a local; the row */
                SceGxmProgram *pg = NULL;
                if (rv_sub(f1, sizeof f1, fs_gxm, "float3 v_pix : TEXCOORD2,", RVATL_VAR_CG) &&
                    rv_sub(f2, sizeof f2, f1, "uniform float4 u_clamp, ", "") &&
                    rv_sub(f3, sizeof f3, f2, ") : COLOR {\n", ") : COLOR {\n" RV_LOCAL_CG) &&
                    rv_sub(f1, sizeof f1, f3, CA_PAL_FROM, CA_PAL_CG))
                    pg = hle_gxm_compile(f1, 1, "GS per-vertex clamp + palette atlas");
                SceGxmShaderPatcherId id = pg ? hle_gxm_register(pg) : 0;
                if (id) { fs_uber_rvatl.id = id; fs_params(&fs_uber_rvatl, pg); }
                else vprog_ra = NULL;
            }
            vo_ra = vprog_ra ? (int16_t)uf_off(vsra_prog, pra_scale, 2) : -1;
            vfast[6] = vo_ra >= 0;
            sh_na += !(vprog_ra);
            LOG("GPU: per-vertex clamp + palette atlas shaders (--glyphbatch 2) %s\n", vprog_ra ? "ready" : "NOT available");
        }
    }
    vo_scale = (int16_t)uf_off(vs_prog, p_scale, 2);
    vfast[0] = vo_scale >= 0;
    vo_gf = vprog_gf ? (int16_t)uf_off(vsf_prog, pgf_scale, 2) : -1;
    vfast[8] = vo_gf >= 0;
    if (vsn_prog && pn_scale) {
        const SceGxmProgramParameter *q[9] = {pn_scale, pn_m[0], pn_m[1], pn_m[2], pn_m[3], pn_cs, pn_par, pn_xf, pn_fog};
        vfast[1] = 1;
        for (int i = 0; i < 9; i++) { vo_n[i] = (int16_t)uf_off(vsn_prog, q[i], i ? 4 : 2); vfast[1] &= vo_n[i] >= 0; }
    }
    if (vprog_w) {                                 /* --wgpu */
        vfast_w = 1;
        for (int i = 0; i < 11; i++) { vo_w[i] = (int16_t)uf_off(vsw_prog, pw_q[i], i ? 4 : 2); vfast_w &= vo_w[i] >= 0; }
    }
    if (vprog_w2) {                                /* --wg2 1 */
        vfast_w2 = 1;
        for (int i = 0; i < 11; i++) { vo_w2[i] = (int16_t)uf_off(vsw2_prog, pw2_q[i], i ? 4 : 2); vfast_w2 &= vo_w2[i] >= 0; }
        vo_w2[11] = (int16_t)uf_off_arr(vsw2_prog, pw2_q[11], 4 * BE_WG_MAX);
        vfast_w2 &= vo_w2[11] >= 0;
        LOG("GPU: water surface W2 uniforms by offset %s\n", vfast_w2 ? "yes" : "no (by name)");
    }
    if (vprog_fu) {                                /* --mflush 16 */
        vo_fu = (int16_t)uf_off(vsfu_prog, pfu_scale, 2);
        vfast_fu = vo_fu >= 0;
    }
    if (vprog_s7) {                                /* --sv7 1 */
        vfast_s7 = 1;
        for (int i = 0; i < 9; i++) { vo_s7[i] = (int16_t)uf_off(vss_prog, ps7_q[i], i ? 4 : 2); vfast_s7 &= vo_s7[i] >= 0; }
        LOG("GPU: SV7 uniforms by offset %s\n", vfast_s7 ? "yes" : "no (by name)");
    }
    if (vprog_nl) {                                /* --envgpu */
        vfast_l = 1;
        for (int i = 0; i < 17; i++) { vo_l[i] = (int16_t)uf_off(vsnl_prog, pl_q[i], i ? 4 : 2); vfast_l &= vo_l[i] >= 0; }
    }
    if (vsn2_prog && p2_scale) {
        const SceGxmProgramParameter *q[21];
        q[0] = p2_scale;
        for (int i = 0; i < 4; i++) q[1 + i] = p2_m[i];
        for (int i = 0; i < 6; i++) q[5 + i] = p2_l[i];
        for (int i = 0; i < 7; i++) q[11 + i] = p2_k[i];
        q[18] = p2_par; q[19] = p2_xf; q[20] = NULL;
        vfast[2] = 1;
        for (int i = 0; i < 20; i++) { vo_2[i] = (int16_t)uf_off(vsn2_prog, q[i], i ? 4 : 2); vfast[2] &= vo_2[i] >= 0; }
    }
    for (int k = 0; k < 2; k++) {                  /* --cchar: the batch uniforms, u_skin (u_clip) and the palette array */
        if (!vprog_cs[k]) continue;
        vfast[k ? 7 : 5] = 1;
        for (int i = 0; i < (k ? 22 : 23); i++) { vo_c[k][i] = (int16_t)uf_off(vsc_progs[k], pcq[k][i], i ? 4 : 2); vfast[k ? 7 : 5] &= vo_c[k][i] >= 0; }
        vo_cpal[k] = (int16_t)uf_off_arr(vsc_progs[k], pcpal[k], 16 * (k ? CC_SMALLMAT : BE_CHAR_MAXMAT));
        vfast[k ? 7 : 5] &= vo_cpal[k] >= 0;
    }
    if (ff12_shcwarm == 1) shc_warm_all();
    LOG("GPU: --gxmcache %d: direct uniform writes: GS %d, mode 1 %d, mode 2 %d, characters %d, uber fragment %d\n",
        ff12_gpu_gxmcache, vfast[0], vfast[1], vfast[2], vfast[5] + vfast[7], fs_uber.fast);

    /* memory: the vertex arena, the heaps (smaller when the system has less) */
    SceUID uid;
    arena = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, ARENA_SIZE, &uid, "ff12_vertices");
    if (!arena) { LOG("GPU: no memory for vertex data\n"); return 0; }
    seq_idx = (uint16_t *)arena;
    for (int i = 0; i < SEQ_N; i++) seq_idx[i] = (uint16_t)i;
    uint32_t *dz = (uint32_t *)(arena + SEQ_N * 2);
    memset(dz, 0, 8 * 8 * 4);
    tex_setup(&dummy_tex, dz, BE_RGBA8, 8, 8);
    arena_lo = ring_g.top = SEQ_N * 2 + 256;
    fence = sceGxmGetNotificationRegion();         /* word 0: the last epoch the GPU has finished */
    if (fence) *fence = 0;
    Heap *hs[2] = {&texheap, &rtheap};
    size_t want[2] = {(size_t)(ff12_texheapmb > 0 ? ff12_texheapmb : 40) << 20, 24u << 20};
    for (int i = 0; i < 2; i++) {
        unsigned type = (i == 1 && ff12_gpu_rtmem) ? SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW
                                                    : SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW;
        for (size_t sz = want[i]; sz >= (4u << 20) && !hs[i]->base; sz /= 2) {
            hs[i]->base = hle_gxm_mem_alloc_named(type, sz, &uid, i ? "ff12_rtheap" : "ff12_texheap");
            hs[i]->size = sz;
        }
        if (!hs[i]->base) { LOG("GPU: no memory for the %s heap\n", hs[i]->name); return 0; }
        LOG("GPU: %s heap: %u KB of %s\n", hs[i]->name, (unsigned)(hs[i]->size >> 10),
            type == SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW ? "CDRAM" : "main memory");
    }
    texheap.twoend = ff12_texheap2 > 0;
    LOG("GPU: --texheap2 %d (textures heap: small blocks from the bottom, 256 KB and up from the top)\n", ff12_texheap2);
    if (ff12_gpu_msaa) LOG("GPU: --msaa %d (depth buffers of %dx%d and up multisampled, and the scenes that use them; "
                           "--msaavp %d: the viewport on the GS pixel grid, 2D attributes as 1x (4; 1 moved only, 3 edge triangles); --seamcen %d: centroid texture coordinates)\n", ff12_gpu_msaa, MS_MINW, MS_MINH,
                           ff12_msaavp, ff12_seamcen);
    hle_vita_mem_log("GPU back-end ready (vertex arena, heaps)");
    {   /* --fblean 1-3: every layer count's programs compiled now (the runtime compiler takes ~0.1 s a program: met in
           the effect's first frames they stalled the GS thread ~1 s) */
        extern int ff12_fblean;
        extern void ff12_fbl_precompile(int mode);
        if (ff12_fblean >= 1 && ff12_fblean <= 3) ff12_fbl_precompile(ff12_fblean);
        if (ff12_fblean == 13) ff12_fbl_precompile(3);
    }
    shc_boot_prog = 0;
    if (ff12_shcwarm != 1) shc_firststart();      /* (recipe: the key list, after every fixed program) */
    return 1;
}

/* ------------------------------------------------------------------ textures */
/* A texture the heap has no room for gets a memory block of its own (flick, 2026-10-30): the buddy heap can be in
   pieces - device golden 2 f6792 / f7522: "the textures heap is full (17695 KB used of 40960 KB), 1048576 bytes asked"
   - and a texture without memory draws as nothing (be_tex_new's dummy): FF12's 1024 x 1024 font atlas (T4 2aa0 / 2a00)
   was such a texture for one of the two frame buffers' dialogue draws, so the dialogue text vanished every other frame
   (dialogue flicker, work/flick/FLICK.md). CDRAM first, then main memory; OV_MAX in all (the rest: as before). Freed
   like heap memory, once the GPU is done with it (later[]'s h NULL). */
#define OV_MAX (24u << 20)
static size_t ov_bytes, ov_peak;
static uint64_t cnt_ov, cnt_ov_fail;
FF12_FB(ov, "textures heap: no room (own block)", cnt_ov)
FF12_FB(ovfail, "textures heap: NO MEMORY (not drawn)", cnt_ov_fail)
/* heads 2026-11-30: 64 -> 256 blocks. A long stay in one area (the tester's Archades cutscenes, f228500-f241250 of a
   65-minute session) kept the heap full for minutes: every texture made then needs a block of its own, and with
   --envmip 2 they came from be_tex_new_mip, which had no such fallback (faces drawn with the dummy: heads missing).
   Main memory only while OV_MAIN_KEEP_KB stays free after it (the mid-game movies' frame block is 7-12 MB) */
#define OV_SLOTS 256
#define OV_MAIN_KEEP_KB (16u << 10)
static struct { SceUID uid; size_t sz; } ov_tab[OV_SLOTS];
static void *tex_ov(size_t sz, SceUID *uid)
{
    *uid = 0;
    size_t asz = ALIGN(sz, 256 * 1024);
    int slot = -1;
    for (int i = 0; i < OV_SLOTS && slot < 0; i++) if (!ov_tab[i].uid) slot = i;
    if (slot < 0 || ov_bytes + ALIGN(sz, 4096) > OV_MAX) { cnt_ov_fail++; return NULL; }
    SceUID u = -1;
    void *m = ov_bytes + asz <= OV_MAX ? hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, asz, &u, "ff12_texov")
                                       : NULL;
    if (!m) {
        asz = ALIGN(sz, 4096);
        if (hle_vita_free_main_kb() >= (unsigned)(asz >> 10) + OV_MAIN_KEEP_KB)
            m = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, asz, &u, "ff12_texov");
    }
    if (!m) { cnt_ov_fail++; return NULL; }
    ov_tab[slot].uid = u; ov_tab[slot].sz = asz;
    ov_bytes += asz;
    if (ov_bytes > ov_peak) ov_peak = ov_bytes;
    cnt_ov++;
    static int said;
    if (said++ < 8) LOG("GPU: texture of %u KB in a memory block of its own (the heap had no room; %u KB of such now)\n",
                        (unsigned)(sz >> 10), (unsigned)(ov_bytes >> 10));
    *uid = u;
    return m;
}
static void ov_release(SceUID uid)
{
    for (int i = 0; i < OV_SLOTS; i++)
        if (ov_tab[i].uid == uid) { ov_bytes -= ov_tab[i].sz; ov_tab[i].uid = 0; break; }
    hle_gxm_mem_free(uid);
}
static void tex_mem_free(void *mem, int cls, SceUID ouid, uint32_t last_use)   /* (heap memory, or tex_ov's block) */
{
    if (!mem) return;
    if (ouid <= 0) { heap_free(&texheap, mem, cls, last_use); return; }
    if (!busy(last_use)) { ov_release(ouid); return; }
    if (nlater == clater) {
        clater = clater ? clater * 2 : 256;
        later = realloc(later, (size_t)clater * sizeof *later);
    }
    later[nlater++] = (Later){NULL, mem, (int)ouid, last_use};
}
BeTex *be_tex_new(int w, int h, int fmt, const void *px)
{
    BeTex *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->w = w; t->h = h; t->fmt = fmt; t->stride = (int)ALIGN(w, 8);
    size_t sz = (size_t)t->stride * h * (fmt == BE_RGBA8 ? 4 : 1);
    t->mem = alloc_or_wait(&texheap, sz, &t->cls);
    if (!t->mem) {                                 /* (the heap in pieces: a block of its own, not no texture) */
        t->mem = tex_ov(sz, &t->ouid);
        static uint64_t said_f = ~0ull;            /* (once a vblank, uncapped: where it happens) */
        if (hle_frame != said_f) {
            said_f = hle_frame;
            LOG("GPU: f%llu: no room in the textures heap for %dx%d (%u KB; %u KB used of %u KB, largest free %u KB): %s\n",
                (unsigned long long)hle_frame, w, h, (unsigned)(sz >> 10), (unsigned)(texheap.used >> 10),
                (unsigned)(texheap.size >> 10), (unsigned)(heap_largest(&texheap) >> 10),
                t->mem ? "a block of its own" : "NO MEMORY (draws as nothing)");
        }
    }
    if (t->mem) tex_setup(&t->tex, t->mem, fmt, w, h);
    else t->tex = dummy_tex;
    if (ff12_dronce) t->wgen = ++tex_gen_ctr;     /* (--dronce: never two textures at one address with one generation) */
    if (px) be_tex_write(t, 0, 0, w, h, px);
    return t;
}

/* --envmip: a texture with its mip chain (levels > 1; lv[l]: level l, max(w >> l, 1) x max(h >> l, 1) texels in tight
   rows). GXM's linear mip layout: the levels one after the other in one block, each row ALIGN(level width, 8) texels.
   BeTex.tex samples level 0 alone (as be_tex_new's: point, CLAMP), texm all the levels (point, the nearest level - no
   mip filter -, REPEAT: see V_MIP). Never written again (be_tex_write ignores it): made anew instead */
static uint64_t cnt_mip_tex, cnt_mip_kb, cnt_mip_nomem;
FF12_FB(mipnomem, "envmip: no memory for a mip chain (level 0 alone)", cnt_mip_nomem)
extern int ff12_envtri;
/* --miplod N (lane TEXGLITCH 2026-12-22, Vita default -8; 0: as before): the --envmip chains' LOD bias in 1/8 levels (negative: sharper).
   The GPU picks a chain's level from the larger of the two screen-space footprints (no anisotropic filtering): a surface
   seen at a grazing angle (the Tomb of Raithwall's knee walls along the walkway) gets the level its compressed axis asks
   for, so the other axis is smeared - vertical streaks where the texture has horizontal rails - and the look jumps with
   the camera's angle. A negative bias is an anisotropy cap of 2^(-N/8) without the extra taps (minified textures keep
   a little more shimmer). The control word's 6-bit field: 31 + N (31 = no bias; read back on the device: 31 by default).
   Device (rec1222 MARK 3 replay, f8890-8999): -8 and -16 both bring the rails back (-16 = closest to --envmip 0); -8 kept
   as the default for the least shimmer */
int ff12_miplod = -8;
BeTex *be_tex_new_mip(int w, int h, int fmt, int levels, const void *const *lv)
{
    if (levels <= 1) return be_tex_new(w, h, fmt, lv[0]);
    int bpp = fmt == BE_RGBA8 ? 4 : 1;
    size_t sz = 0;
    for (int l = 0, lw = w, lh = h; l < levels; l++, lw = lw > 1 ? lw / 2 : 1, lh = lh > 1 ? lh / 2 : 1)
        sz += (size_t)ALIGN(lw, 8) * lh * bpp;
    BeTex *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->w = w; t->h = h; t->fmt = fmt; t->stride = (int)ALIGN(w, 8);
    if (ff12_dronce) t->wgen = ++tex_gen_ctr;     /* (--dronce) */
    t->mem = alloc_or_wait(&texheap, sz, &t->cls);
    if (!t->mem) t->mem = tex_ov(sz, &t->ouid);   /* (heads: the heap full - a block of its own, as be_tex_new's) */
    if (!t->mem) {                                 /* (no block either: level 0 alone, be_tex_new's own rules; never the
                                                      dummy in silence) */
        cnt_mip_nomem++;
        free(t);
        return be_tex_new(w, h, fmt, lv[0]);
    }
    uint8_t *m = t->mem;
    for (int l = 0, lw = w, lh = h; l < levels; l++, lw = lw > 1 ? lw / 2 : 1, lh = lh > 1 ? lh / 2 : 1) {
        size_t st = (size_t)ALIGN(lw, 8) * bpp;
        for (int y = 0; y < lh; y++) memcpy(m + y * st, (const uint8_t *)lv[l] + (size_t)y * lw * bpp, (size_t)lw * bpp);
        m += st * lh;
    }
    tex_setup(&t->tex, t->mem, fmt, w, h);
    sceGxmTextureInitLinear(&t->texm, t->mem, tex_fmt(fmt), (unsigned)w, (unsigned)h, (unsigned)levels);
    sceGxmTextureSetMinFilter(&t->texm, SCE_GXM_TEXTURE_FILTER_POINT);
    sceGxmTextureSetMagFilter(&t->texm, SCE_GXM_TEXTURE_FILTER_POINT);
    sceGxmTextureSetMipFilter(&t->texm, ff12_envtri && fmt != BE_L8 ? SCE_GXM_TEXTURE_MIP_FILTER_ENABLED
                                                                 : SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
    sceGxmTextureSetUAddrMode(&t->texm, SCE_GXM_TEXTURE_ADDR_REPEAT);
    sceGxmTextureSetVAddrMode(&t->texm, SCE_GXM_TEXTURE_ADDR_REPEAT);
    if (ff12_miplod) {                             /* (--miplod: the chain's LOD bias) */
        static int lg = 1;
        int b = 31 + ff12_miplod;
        b = b < 0 ? 0 : b > 63 ? 63 : b;
        unsigned b0 = sceGxmTextureGetLodBias(&t->texm);
        int r = sceGxmTextureSetLodBias(&t->texm, (unsigned)b);
        if (lg) { lg = 0; LOG("GPU --miplod %d: mip chain LOD bias field %u -> %d (rc %d, now %u)\n", ff12_miplod, b0, b, r,
                              sceGxmTextureGetLodBias(&t->texm)); }
    }
    t->mips = levels;
    cnt_mip_tex++;
    cnt_mip_kb += sz >> 10;
    return t;
}

/* textures written in part while the GPU may read them get a copy in main memory (cached): their next such write copies
   the old contents into the new memory from it, not from CDRAM (~64 MB/s for the CPU to read; a 1 MB atlas: ~16 ms).
   The block comes from the physically contiguous pool first (cached like main memory, otherwise unused): taken from
   main memory it left 7 MB of that after the first map load, and the system's own allocations then failed */
#define SHADOW_HEAP ((unsigned)ff12_shheapmb << 20)   /* their own block of cached memory (a buddy heap) */
int ff12_shheapmb = 24;                            /* --shheapmb N (lane MEM; 8, 16 or 24 MB, default 24): the block's size.
                                                      Device peaks 9.6 MB live (soak 1127, 3 h); 16 leaves 8 MB of phycont
                                                      for the movies' frame blocks, which otherwise go to main memory */
static size_t sh_bytes;
static int sh_state;                               /* 0 not yet, 1 there, -1 no memory for it */
size_t ff12_sh_pending(void) { return sh_state ? 0 : (size_t)SHADOW_HEAP; }   /* (ff12_fmv.c --fmvphy) */
static void *sh_take(size_t sz, int *cls)
{
    if (!sh_state) {
        static const unsigned types[2] = {SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW, SCE_KERNEL_MEMBLOCK_TYPE_USER_RW};
        static const char *const tname[2] = {"phycont", "main"};
        SceUID id = -1;
        int k = 0;
        for (; k < 2; k++) {
            void *b = NULL;
            id = sceKernelAllocMemBlock("ff12_texcopies", types[k], SHADOW_HEAP, NULL);
            if (id >= 0 && sceKernelGetMemBlockBase(id, &b) >= 0 && b) { shheap.base = b; shheap.size = SHADOW_HEAP; break; }
            LOG("GPU: texture copies: no %u MB of %s memory (%08x)\n", (unsigned)ff12_shheapmb, tname[k], (unsigned)id);
            if (id >= 0) sceKernelFreeMemBlock(id);
        }
        sh_state = shheap.base ? 1 : -1;
        if (sh_state > 0) LOG("GPU: texture copies: %u MB of %s memory (%08x)\n", (unsigned)ff12_shheapmb, tname[k], (unsigned)id);
        else LOG("GPU: texture copies: no memory (copied from CDRAM)\n");
        static char why[48];
        snprintf(why, sizeof why, sh_state < 0 ? "texture copies NOT made" : "texture copies (%u MB, %s) made",
                 (unsigned)ff12_shheapmb, tname[k < 2 ? k : 1]);
        hle_vita_mem_log(why);
    }
    if (sh_state < 0) return NULL;
    void *q = heap_take(&shheap, sz, cls);
    if (q) sh_bytes += (size_t)1 << *cls;
    return q;
}
/* (--gp4, the queue below draw_any_'s helpers) */
static int gq_n, gq_flushing, gq_int;              /* draws queued; drawing them; a back-end draw of its own (never queued) */
static int fd_n;                                   /* (--cpd 2: a feedback pass held back - fd_take) */
static BeRt *fd_rt;
static void fd_flush(int why);
static void gq_flush(int why);
static int gq_reft(const void *t);
static int gq_blit(BeRt *r, int x, int y, int w, int h, const uint32_t *px);
/* --twsame 1 (MN1, lane MENU; default 0; exact): a part write into a texture the GPU may still read, when the texture
   has its copy in main memory (t->sh: made at its first such write, it follows every write since, so it holds what
   t->mem holds) and the bytes written equal the copy's there, is not made: no new memory, no copy of the old contents
   (the menu's 1024x1024 font atlas: two parts of ~145 KB a present, each the same data as last time, each costing a
   1 MB orphan copy into CDRAM: ~6-9 ms a write on the device). The comparison reads main memory only */
int ff12_twsame = 1;   /* Vita default 2026-11-28 (lane MENU MN1: exact; menu +2.8, board +2.6, g13 +0.23) */
static uint64_t cnt_tws[4];                        /* compared, same (not written), differed, their KB compared */
void be_tex_write(BeTex *t, int x, int y, int w, int h, const void *px)
{
    if (!t || !t->mem) return;
    if (ff12_twsame > 0 && t->sh && t->mips <= 1 && busy(t->use) && !(x == 0 && y == 0 && w == t->w && h == t->h)) {
        int bpp_ = t->fmt == BE_RGBA8 ? 4 : 1, same = 1;
        const uint8_t *s_ = px, *e_ = t->sh + ((size_t)y * t->stride + x) * bpp_;
        size_t rb = (size_t)w * bpp_;
        for (int r = 0; r < h && same; r++) same = !memcmp(e_ + (size_t)r * t->stride * bpp_, s_ + (size_t)r * rb, rb);
        cnt_tws[0]++;
        cnt_tws[3] += ((uint64_t)w * h * bpp_) >> 10;
        if (same) { cnt_tws[1]++; return; }
        cnt_tws[2]++;
    }
    if (__builtin_expect(do_act, 0)) do_tex_ev(t);   /* (--dronce: held draws sampling it drawn first) */
    if (gq_n && gq_reft(t)) gq_flush(5);           /* (--gp4: queued draws sample it - drawn first) */
    t->wgen = ++tex_gen_ctr;                       /* (unique over all textures: --tf4sc's key, --dronce's) */
    if (__builtin_expect(do_act, 0)) {             /* (--dronce: a whole write's texels hashed - textures made anew with the
                                                      same contents match) */
        const size_t tb = (size_t)w * h * (t->fmt == BE_RGBA8 ? 4 : 1);
        t->chash = x == 0 && y == 0 && w == t->w && h == t->h && tb <= (1u << 20) ? do_hash(px, tb) : 0;
    } else t->chash = 0;
    if (t->mips > 1) {                             /* (be_tex_new_mip's: not written; a caller's mistake) */
        static int warned;
        if (warned++ < 4) LOG("GPU: be_tex_write on a mip-mapped texture ignored\n");
        return;
    }
    int bpp = t->fmt == BE_RGBA8 ? 4 : 1;
    if (busy(t->use)) {                           /* the GPU may still read it: new memory, the old one freed later */
        int all = x == 0 && y == 0 && w == t->w && h == t->h, c;
        size_t sz = (size_t)t->stride * t->h * bpp;
        void *n = heap_take(&texheap, sz, &c);
        if (n) {
            if (!all) {                            /* a part: the rest as it was (cheaper than a wait for the GPU) */
                SceInt64 t0 = b4q_twtime ? sceKernelGetProcessTimeWide() : 0;
                if (t->sh) sh_hit++;
                else if ((t->sh = sh_take(sz, &t->shcls)) != NULL) {
                    memcpy(t->sh, t->mem, sz);
                    sh_bytes += sz;
                    sh_new++;
                }
                memcpy(n, t->sh ? t->sh : (const uint8_t *)t->mem, sz);
                if (b4q_twtime) orph_us += (uint64_t)(sceKernelGetProcessTimeWide() - t0);
                orph_kb += sz >> 10;
            }
            tex_mem_free(t->mem, t->cls, t->ouid, t->use);
            t->mem = n; t->cls = c; t->ouid = 0;
            tex_setup(&t->tex, n, t->fmt, t->w, t->h);
            if (t->pal) sceGxmTextureSetPalette(&t->tex, t->pal);
            t->use = 0;                            /* the new memory: no draw has it yet (later writes go straight in) */
            cnt_orphan++;
        } else finish(all ? FW_TEXMEM : FW_TEXPART);
    }
    const uint8_t *s = px;
    uint8_t *d = (uint8_t *)t->mem + ((size_t)y * t->stride + x) * bpp;
    SceInt64 t0 = b4q_twtime ? sceKernelGetProcessTimeWide() : 0;
    for (int r = 0; r < h; r++) memcpy(d + (size_t)r * t->stride * bpp, s + (size_t)r * w * bpp, (size_t)w * bpp);
    if (t->sh) {                                   /* the copy follows */
        uint8_t *e = t->sh + ((size_t)y * t->stride + x) * bpp;
        for (int r = 0; r < h; r++) memcpy(e + (size_t)r * t->stride * bpp, s + (size_t)r * w * bpp, (size_t)w * bpp);
    }
    if (b4q_twtime) tw_us += (uint64_t)(sceKernelGetProcessTimeWide() - t0);
    tw_kb += ((uint64_t)w * h * bpp) >> 10;
}

#ifdef FF12_GXMHOST
void be_dbg_texdump(const BeTex *t, const char *tag)   /* (debug, ICONS: the texture's memory as the GPU reads it, FF12_ICONDIR/<tag>.raw) */
{
    const char *dir = getenv("FF12_ICONDIR");
    if (!t || !t->mem || !dir) return;
    char p[512]; snprintf(p, sizeof p, "%s/%s_%dx%d_f%d_s%d.raw", dir, tag, t->w, t->h, t->fmt, t->stride);
    FILE *f = fopen(p, "wb");
    if (!f) return;
    fwrite(t->mem, 1, (size_t)t->stride * t->h * (t->fmt == BE_RGBA8 ? 4 : 1), f);
    if (t->fmt == BE_P8 && t->pal) fwrite(t->pal, 1, 1024, f);
    fclose(f);
}
#endif
int be_tex_ok(const BeTex *t) { return t && t->mem; }
int ff12_hwpal_opt = 1;                            /* --hwpal (pack_main.c; default 1 since 2026-10-25: GPU -3 ms/frame) */
int be_hwpal_on(void) { return ff12_hwpal_opt > 0; }
static uint64_t cnt_pal_set, cnt_pal_orphan;
/* the palette in its own block: new memory when a draw the GPU has not finished may read the old one (freed later) */
int be_tex_pal(BeTex *t, const uint32_t *pal)
{
    if (!t || !t->mem || t->fmt != BE_P8) return 0;
    if (__builtin_expect(do_act, 0)) do_tex_ev(t);   /* (--dronce) */
    t->pgen++;
    if (gq_n && gq_reft(t)) gq_flush(5);           /* (--gp4) */
    if (!t->pal || busy(t->puse)) {
        int c;
        void *n = heap_take(&texheap, 256 * 4, &c);   /* (buddy blocks: 1 KB aligned, >= SCE_GXM_PALETTE_ALIGNMENT) */
        if (!n && !t->pal) n = alloc_or_wait(&texheap, 256 * 4, &c);
        if (n) {
            if (t->pal) { heap_free(&texheap, t->pal, t->pcls, t->puse); cnt_pal_orphan++; }
            t->pal = n; t->pcls = c; t->puse = 0;
        } else if (t->pal) finish(FW_TEXMEM);      /* (no memory: the GPU done with the old one first) */
        else return 0;
    }
    memcpy(t->pal, pal, 256 * 4);
    t->phash = __builtin_expect(do_act, 0) ? do_hash(pal, 256 * 4) : 0;   /* (--dronce) */
    sceGxmTextureSetPalette(&t->tex, t->pal);
    if (t->mips > 1) sceGxmTextureSetPalette(&t->texm, t->pal);
    cnt_pal_set++;
    return 1;
}
void be_tex_free(BeTex *t)
{
    if (!t) return;
    if (__builtin_expect(do_act, 0) && do_tex_free(t)) return;   /* (--dronce: a held draw samples it - freed after) */
    if (gq_n && gq_reft(t)) gq_flush(5);           /* (--gp4) */
    heap_free(&texheap, t->pal, t->pcls, t->puse);
    tex_mem_free(t->mem, t->cls, t->ouid, t->use);
    if (t->sh) { heap_put(&shheap, t->sh, t->shcls); sh_bytes -= (size_t)1 << t->shcls; }
    free(t);
}

/* --fmv (vita/ff12_fmv.c): a decoded movie frame as a texture - sceAvPlayer's YUV 4:2:0, two planes (Y, then the
   interleaved chroma), w x h in GPU-mapped memory it owns - sampled as RGB (GXM's colour space conversion in the
   sampler; sel: 0 YVU CSC1, 1 YUV CSC1, 2 YVU CSC0, 3 YUV CSC0). t NULL: a new BeTex; else t is pointed at this frame.
   The memory is not the back-end's: never be_tex_free such a texture (free() it); be_tex_idle before its memory goes */
BeTex *be_tex_yuv(BeTex *t, void *mem, int w, int h, int sel)
{
    static const SceGxmTextureFormat f[4] = {SCE_GXM_TEXTURE_FORMAT_YVU420P2_CSC1, SCE_GXM_TEXTURE_FORMAT_YUV420P2_CSC1,
                                             SCE_GXM_TEXTURE_FORMAT_YVU420P2_CSC0, SCE_GXM_TEXTURE_FORMAT_YUV420P2_CSC0};
    if (!t && !(t = calloc(1, sizeof *t))) return NULL;
    if (__builtin_expect(do_act, 0)) do_tex_ev(t);   /* (--dronce) */
    if (ff12_dronce) t->wgen = ++tex_gen_ctr;
    t->chash = 0;
    t->w = w; t->h = h; t->fmt = BE_RGBA8; t->stride = w; t->mem = mem;
    if (sceGxmTextureInitLinear(&t->tex, mem, f[sel & 3], (unsigned)w, (unsigned)h, 0) < 0) return NULL;
    sceGxmTextureSetMinFilter(&t->tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
    sceGxmTextureSetMagFilter(&t->tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
    sceGxmTextureSetUAddrMode(&t->tex, SCE_GXM_TEXTURE_ADDR_CLAMP);
    sceGxmTextureSetVAddrMode(&t->tex, SCE_GXM_TEXTURE_ADDR_CLAMP);
    return t;
}
/* a scene the GPU has not finished may sample t (no wait; --fmvhold) */
int be_tex_busy(const BeTex *t) { if (t && gq_n && gq_reft(t)) gq_flush(5); return t && busy(t->use); }   /* (--gp4: drawn first) */
/* the GPU is done with t's memory (waits if a scene not finished yet samples it) */
void be_tex_idle(const BeTex *t)
{
    if (t && gq_n && gq_reft(t)) gq_flush(5);     /* (--gp4) */
    if (t && busy(t->use)) finish(FW_TEXMEM);
}

/* ------------------------------------------------------------------ GPU busy time (--gpubusy 1)
   A thread on the third core polls the fence word every 50 us and timestamps each epoch's completion; a scene's GPU
   work starts at the later of its submission (sceGxmEndScene) and the previous completion, so the busy time is the sum
   of (completion - that start). Epochs that complete between two polls count as one span (an idle gap among them is
   counted as busy: at most ~50 us each). The display's own scenes (no fence) fall into the next span. */
extern int ff12_gpu_busy_opt;                      /* ff12_gpu.c */
static uint64_t gb_submit[GB_RING];               /* the CPU time each epoch was submitted (us) */
static volatile uint64_t gb_busy_us;
static volatile uint32_t gb_spans;
static SceUID gb_thread = -1;
static int gb_main(SceSize args, void *argp)
{
    (void)args; (void)argp;
    uint32_t last = *(volatile uint32_t *)fence;
    uint64_t last_t = (uint64_t)sceKernelGetProcessTimeWide();
    for (;;) {
        uint32_t v = *(volatile uint32_t *)fence;
        if (v != last && v - last < GB_RING) {
            uint64_t t = (uint64_t)sceKernelGetProcessTimeWide();
            uint64_t s = gb_submit[(last + 1) % GB_RING];
            uint64_t start = s > last_t ? s : last_t;
            if (t > start) {
                gb_busy_us += t - start;
                uint64_t per = (t - start) / (v - last);  /* shared evenly by the epochs done in this span */
                for (uint32_t e = last + 1; e != v + 1; e++) {
                    se_tab[gb_key[e % GB_RING]].us += per;
                    if (ff12_gsp_act) ff12_gsp_gpu_us(gb_tag[e % GB_RING], per, gb_cls[e % GB_RING], v - last > 1);   /* (--gsprog) */
                }
            }
            gb_spans++;
            last = v;
            last_t = t;
        } else if (v != last) {
            last = v;
            last_t = (uint64_t)sceKernelGetProcessTimeWide();
        }
        sceKernelDelayThread(50);
    }
    return 0;
}

/* (--gsprog's FRAMESPLIT, the GS thread) the GPU's busy time (--gpubusy 1; else 0) and the waits for it so far (us) */
void be_gpu_split(uint64_t v[2]) { v[0] = gb_busy_us; v[1] = fw_all_us; }

/* ------------------------------------------------------------------ render targets, depth */
static BeRt *srt;                                  /* the open scene's target and depth buffer */
static int rc_cur[4];                              /* --rclip: the open scene's region clip (x0 y0 x1 y1, x1 y1 past) */
static uint64_t cnt_rclip_set, cnt_rclip_draws, cnt_hrep;
static BeZb *szb;
/* --gspbe 1 (debug, with --gsprog): the back-end's time by part, per source (GSPROG ... back-end lines): where the GS
   thread waits inside sceGxm (a full ring, a scene queue) instead of working */
uint64_t ff12_gxm_nscenes(void) { return cnt_scenes; }   /* (P1, --rtprof 2: scenes begun) */
static inline uint64_t bx_t0(void) { return (ff12_gspbe & 1) && ff12_gsp_act ? (uint64_t)sceKernelGetProcessTimeWide() : 0; }
static void bx_add(int k, uint64_t t0)
{
    if (!t0 || !ff12_gsp_act) return;
    uint64_t us = (uint64_t)sceKernelGetProcessTimeWide() - t0;
    GspRow *g = ff12_gsp_row();
    g->bx_us[k] += us; g->bx_n[k]++;
    if (us >= 200) { g->bx_st[k]++; g->bx_st_us[k] += us; }
}
/* --gpdbg 16 (batch 13 GP, census): the scenes of the --fscen window, one SCT line at each begin / first draw / end */
extern int ff12_gpdbg;
static int sct_left = 600, sct_cur, sct_dr, sct_zd, sct_zt, sct_dl = 400;
/* --gp4dbg N (batch 13 GP4, DEBUG bounds, wrong picture) and the GP4 reopen census: a multisampled depth scene reopened
   on the target and depth buffer of the last multisampled scene after scenes on other targets, classed by what was
   drawn into those: 1 a copy of the frame (a draw sampling it), 2 other work only (nothing sampling it), 4 a self copy
   (self_copy's). --gp4dbg bit k: a reopen whose class has bit k begins without the depth force-load (background 0.0,
   as --mdskip 1 for that scene alone). Census: the "GPU --gp4" stats line; SCT d lines (--gpdbg 16 + --fscen) for the
   draws into 1x targets */
int ff12_gp4dbg;
int ff12_cpdbg;                                    /* (lane COPY, debug bounds: draw_any_) */
/* --cpd N (lane COPY 2026-11-26, default 0): frame copies.
   bit 0 (C1, exact where it holds): dead drawing in the --gp4 queue. A draw into a 1x target that writes every channel
     of an axis-aligned rectangle unconditionally (a sprite's two triangles, no blend / alpha test / depth / DATE, not
     sampling that target) makes the queued drawing into the same target inside that rectangle dead when nothing has
     read the target since it was queued: those queue entries are dropped, not drawn. The game copies its frame into
     the 256 x 512 work target twice a present (E3's stage-11 and stage-14 post copies, after 33 rectangles of GS memory
     uploaded into it), and only the second copy is ever sampled (the water / haze in g9, nothing in g2): the first
     copy's break (4x frame end, copy scene, 4x depth reopen) goes. --gp4 bit 1 queues that first copy on every other
     present only; on the others the first frame copy of a present into a target whose queued drawing was found dead
     in the last 3 displays is queued as a guess (cp_spec). A guess that is read before it is overwritten is drawn at
     the next flush (a --gp4 late copy: counted, and the target guessed no more until it is found dead again).
   bit 1 (C2): see fd_take. Counted in the "GPU --cpd" stats line. */
int ff12_cpd = 1;   /* Vita default 2026-11-27 (lane COPY; user QA: indistinguishable) */
static uint64_t cnt_cpd1[8];                       /* overwrites that found dead entries, entries dropped, guesses queued,
                                                      guesses dropped dead, guesses read (late), overwrite candidates
                                                      refused by shape, [6] flushes with a guess pending */
static uint64_t cnt_cpd[2];
static BeRt *cpd_brk;                              /* (--cpdbg 1: the open multisampled frame a self / half copy ended) */
static BeRt *gp_rt;                                /* the last multisampled depth scene's target, depth (0: none since) */
static BeZb *gp_zb;
static int gp_cls, gp_insc;                        /* what was drawn elsewhere since it ended; in self_copy's copy */
static uint64_t cnt_gp4r[8], cnt_gp4nl;            /* reopens by class; begun without the load (--gp4dbg) */
static void sct_end(void);
static void scene_end(void)
{
    if (!srt) return;
    if (__builtin_expect(sct_cur, 0)) sct_end();
    SceGxmNotification nf;                         /* the GPU writes the epoch once the scene's fragments are done */
    nf.address = fence;
    nf.value = ep_cur;
    int se_why_end = se_why;                       /* (MD census) */
    {
        int k = se_key(srt->w, srt->h, se_why);
        se_tab[k].scenes++;
        se_tab[k].draws += se_draws;
        if (se_draws <= 2) se_tab[k].small++;
        gb_key[ep_cur % GB_RING] = (uint8_t)k;
        gb_tag[ep_cur % GB_RING] = se_open_tag;
        gb_cls[ep_cur % GB_RING] = (uint8_t)ff12_gsp_split;
        se_draws = 0;
        se_why = SE_PRESENT;
    }
    if (ff12_gpu_busy_opt && fence) {
        gb_submit[ep_cur % GB_RING] = (uint64_t)sceKernelGetProcessTimeWide();
        if (gb_thread < 0) {
            gb_thread = sceKernelCreateThread("ff12_gpubusy", gb_main, 0x40, 0x1000, 0, SCE_KERNEL_CPU_MASK_USER_2, NULL);
            { extern void hle_vita_thr_note(const char *, SceUID) __attribute__((weak)); if (hle_vita_thr_note) hle_vita_thr_note("gpubusy", gb_thread); }
            if (gb_thread >= 0) sceKernelStartThread(gb_thread, 0, NULL);
            LOG("GPU busy monitor: %s\n", gb_thread >= 0 ? "started on core 2" : "NOT started");
        }
    }
    uint64_t bt = bx_t0();
    if (szb && ff12_mdcen) szb->md_endwhy = (uint8_t)(se_why_end < 16 ? se_why_end : 15);   /* (MD census) */
    sceGxmEndScene(CTX, NULL, fence ? &nf : NULL);
    bx_add(3, bt);
    if (s_ms && szb) { gp_rt = srt; gp_zb = szb; gp_cls = 0; }   /* (GP4 census) */
    ep_cur++;
    srt = NULL;
    szb = NULL;
}

/* (--scshare, self_copy below) */
static int sq_flushing, sq_why;                    /* (--scshare 2: the queue, before draw_any) */
static BeRt *sq_rt;
static void sq_flush(void);
static float sc_dirty[4] = {1e9f, 1e9f, -1e9f, -1e9f}; /* x0 y0 x1 y1 drawn into sc_of since its copy */
static float sc_smp[4];                            /* the draw's sampled texels (x0 y0 x1 y1, exclusive ends) */
static int sc_smp_ok;                              /* sc_smp known (a GS draw with its own vertices) */
static uint32_t sc_epoch = 1, sc_ep;               /* displays so far; the epoch of the scratch's copy (0: none) */
static const BeRt *sc_of;                          /* the target the scratch holds a copy of */
static BeRt *fxfb_cur, *fxfb_prev;                 /* (--fxfb) the 3D frame targets: the one drawn now, the one before */
static BeRt *fxs_snap;                             /* (--fxfb 3) the frame target before its HUD */
static uint32_t fxs_ep, fxs_haze_ep = 0x80000000u; /* (--fxfb 3) the snapshot's frame epoch; the last frame with the class */
static int fxs_z;                                  /* (--fxfb 3) the frame target's last draw had a depth buffer */

BeRt *be_rt_new(int w, int h)
{
    BeRt *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->w = w; r->h = h;
    r->grt = target_for(w, h, 0);
    r->mem = alloc_or_wait(&rtheap, (size_t)w * h * 4, &r->cls);
    if (!r->mem || !r->grt) { LOG("GPU: render target %dx%d not made\n", w, h); free(r); return NULL; }
    memset(r->mem, 0, (size_t)w * h * 4);
    sceGxmColorSurfaceInit(&r->surf, SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR, SCE_GXM_COLOR_SURFACE_LINEAR,
                           SCE_GXM_COLOR_SURFACE_SCALE_NONE, SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, (unsigned)w, (unsigned)h,
                           (unsigned)w, r->mem);
    tex_setup(&r->tex, r->mem, BE_RGBA8, w, h);
    return r;
}

void be_rt_free(BeRt *r)
{
    if (!r) return;
    if (__builtin_expect(do_act, 0)) do_rt_ev(r, DOW_FREE);   /* (--dronce) */
    if (md_lr == r) md_lr = NULL;                  /* (batch 14 MZ1b: md_boxq's last box) */
    if (fd_n) fd_flush(4);                         /* (--cpd 2) */
    if (gq_n) gq_flush(4);                         /* (--gp4: before any target goes) */
    if (sq_rt == r) { sq_why = 1; sq_flush(); }
    se_why = SE_FREE;
    if (sc_of == r) { sc_of = NULL; sc_ep = 0; }    /* (--scshare: its copy no longer names a live target) */
    if (fxfb_cur == r) fxfb_cur = NULL;            /* (--fxfb) */
    if (fxfb_prev == r) fxfb_prev = NULL;
    if (fxs_snap == r) fxs_snap = NULL;
    if (srt == r) hle_gxm_close_scene();
    se_why = SE_PRESENT;
    heap_free(&rtheap, r->mem, r->cls, r->use);
    free(r);
}

/* GS memory's pixels into a target: drawn by the GPU from a copy in vertex memory (in order with the drawing queued
   before, no wait), or with --rtsync 2 written by the CPU after a wait for the GPU */
static void *arena_get(size_t n);
static uint64_t cnt_rtblit;
void be_rt_write_begin(BeRt *r) { if (!r) return; if (gq_n && ff12_gpu_rtsync == 2) gq_flush(3); if (ff12_gpu_rtsync == 2 && busy(r->use)) finish(FW_RTWRITE); }
void be_rt_write(BeRt *r, int x, int y, int w, int h, const uint32_t *px)
{
    if (__builtin_expect(!r, 0)) return;          /* (CRASH1214: no target - a safety net; ff12_gpu.c makes none without one) */
    if (__builtin_expect(do_act, 0)) do_rt_ev(r, DOW_WR);   /* (--dronce) */
    if (fd_n && r == fd_rt) fd_flush(3);           /* (--cpd 2) */
    if (gq_blit(r, x, y, w, h, px)) return;        /* (--gp4: queued - the GS memory's pixels drawn in order later) */
    if (gq_n) gq_flush(3);                         /* (--gp4) */
    if (sq_rt == r) { sq_why = 2; sq_flush(); }    /* (--scshare 2) */
    if (sc_of == r) { sc_dirty[0] = sc_dirty[1] = 0.0f; sc_dirty[2] = (float)r->w; sc_dirty[3] = (float)r->h; }   /* (--scshare) */
    void *m = ff12_gpu_rtsync != 2 && (w & 7) == 0 ? arena_get((size_t)w * h * 4) : NULL;
    if (m) {
        BeTex t;
        memset(&t, 0, sizeof t);
        t.w = w; t.h = h; t.fmt = BE_RGBA8; t.stride = w;
        t.mem = m;
        memcpy(t.mem, px, (size_t)w * h * 4);
        tex_setup(&t.tex, t.mem, BE_RGBA8, w, h);
        BeDraw d;
        memset(&d, 0, sizeof d);
        d.rt = r; d.cmask = 15; d.sw = r->w; d.sh = r->h; d.tex = &t;
        d.tsize[0] = d.tsize[2] = (float)w; d.tsize[1] = d.tsize[3] = (float)h;
        d.toff[2] = 128.0f; d.toff[3] = 1.0f;      /* the alpha is in the / 128 domain already */
        d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;   /* DECAL + alpha, texel coords, clamp */
        d.afix = -1.0f;
        float X0 = (float)x, Y0 = (float)y, X1 = (float)(x + w), Y1 = (float)(y + h), W = (float)w, H = (float)h;
        Vtx q[6] = {{X0, Y0, 0, {255, 255, 255, 128}, 0, 0, 1, 1.0f}, {X1, Y0, 0, {255, 255, 255, 128}, W, 0, 1, 1.0f},
                    {X0, Y1, 0, {255, 255, 255, 128}, 0, H, 1, 1.0f}, {X1, Y0, 0, {255, 255, 255, 128}, W, 0, 1, 1.0f},
                    {X1, Y1, 0, {255, 255, 255, 128}, W, H, 1, 1.0f}, {X0, Y1, 0, {255, 255, 255, 128}, 0, H, 1, 1.0f}};
        DrSave ds;
        dr_save(&ds);
        gq_int++;                                  /* (--gp4: its texture is this function's) */
        be_draw(&d, q, 6);
        gq_int--;
        dr_restore(&ds);
        cnt_rtblit++;
        return;
    }
    if (busy(r->use)) finish(FW_RTWRITE);
    uint32_t *d = (uint32_t *)r->mem + (size_t)y * r->w + x;
    for (int k = 0; k < h; k++) memcpy(d + (size_t)k * r->w, px + (size_t)k * w, (size_t)w * 4);
}
void be_rt_write_end(BeRt *r) { (void)r; }

static uint64_t rd_us, rd_px, rd_n;
static uint64_t dr_us[2], dr_n;                    /* draws since the last stats: uniforms set up, sceGxmDraw (us) */                 /* the CPU's reads of target memory since the last stats */
int be_rt_busy(BeRt *r) { return r && busy(r->use); }
void be_rt_read(BeRt *r, int x, int y, int w, int h, uint32_t *px)
{
    if (__builtin_expect(do_act, 0)) do_rt_ev(r, DOW_RD);   /* (--dronce) */
    r->cp_rd++;                                    /* (--cpd 1) */
    if (fd_n && r == fd_rt) fd_flush(3);           /* (--cpd 2) */
    if (gq_n) gq_flush(3);                         /* (--gp4) */
    if (sq_rt == r) { sq_why = 3; sq_flush(); }    /* (--scshare 2) */
    if (busy(r->use)) finish(FW_RTREAD);
    SceInt64 t0 = sceKernelGetProcessTimeWide();
    const uint32_t *s = (const uint32_t *)r->mem + (size_t)y * r->w + x;
    for (int k = 0; k < h; k++) memcpy(px + (size_t)k * w, s + (size_t)k * r->w, (size_t)w * 4);
    rd_us += (uint64_t)(sceKernelGetProcessTimeWide() - t0);
    rd_px += (uint64_t)w * (uint64_t)h;
    rd_n++;
}

/* --qkgs 2 (lane QKGS): a snapshot target drawn on this (the GS) thread is submitted now - the queued draws flushed,
   its scene ended - and the epoch the GPU writes once it is done is returned (be_rt_read_ep reads it later from any
   thread, waiting for that epoch only). 0: nothing drawn into it (no epoch to wait for) */
uint32_t be_rt_submit(BeRt *r)
{
    if (!r) return 0;
    if (fd_n && r == fd_rt) fd_flush(3);           /* (--cpd 2) */
    if (gq_n) gq_flush(3);                         /* (--gp4) */
    if (sq_rt == r) { sq_why = 3; sq_flush(); }    /* (--scshare 2) */
    if (srt == r) hle_gxm_close_scene();           /* (its scene to the GPU; the notification carries r->use) */
    return r->use;
}
/* the GPU's epoch counter read only (no back-end state touched: safe on the game's thread) */
int be_rt_read_ep(BeRt *r, uint32_t ep, int x, int y, int w, int h, uint32_t *px, int wait_us)
{
    if (!r || !fence) return 0;
    for (int t = 0; ep && (int32_t)(*fence - ep) < 0; t += 100) {
        if (t >= wait_us) return 0;
        sceKernelDelayThread(100);
    }
    __sync_synchronize();
    const uint32_t *s = (const uint32_t *)r->mem + (size_t)y * r->w + x;
    for (int k = 0; k < h; k++) memcpy(px + (size_t)k * w, s + (size_t)k * r->w, (size_t)w * 4);
    return 1;
}

uintptr_t be_rt_handle(BeRt *r)
{
    if (__builtin_expect(do_act, 0)) do_rt_ev(r, DOW_DISP);   /* (--dronce: a hold ends at a display) */
    r->cp_rd++;                                    /* (--cpd 1) */
    if (fd_n) fd_flush(0);                         /* (--cpd 2: before the display) */
    if (gq_n) gq_flush(0);                         /* (--gp4: before the display) */
    sq_flush();                                    /* (--scshare 2: before the display) */
    se_why = SE_DISPLAY;
    if (++sc_epoch == 0) sc_epoch = 1;             /* (--scshare: a new frame) */
    cpd_brk = NULL;                                /* (--cpdbg 1) */
    if (srt == r) hle_gxm_close_scene();           /* the screen's scene samples it next */
    cnt_md_pres++;                                 /* (MD census: presents) */
    if (ff12_msaamenu > 0 && ff12_gpu_msaa >= 2) { /* --msaamenu (MZ1): this frame's mode decides the next one's */
        int want = mz_nat ? 1 : (++mz_quiet >= ff12_msaamenu ? 0 : mz_on);
        if (mz_nat) mz_quiet = 0;
        mz_nat = 0;
        void np2_cen(void);
        if (__builtin_expect(ff12_dread & 1, 0)) {   /* --dread: the burst's presents 1x */
            extern int ff12_dreadcen;
            static int nl;
            if (ff12_dreadcen > 0 && hle_frame >= (uint64_t)ff12_dreadcen && nl < 400 && (dr_pc || dr_hold)) {
                nl++;
                LOG("DREADP f%llu: class %u (gs %u char %u nat %u, copy before %u) hold %d mode %s\n", (unsigned long long)hle_frame,
                    dr_pc, dr_pk[0], dr_pk[1], dr_pk[2], dr_pk[3], dr_hold, mz_on ? "4x" : "1x");
            }
            if (ff12_dreadcen > 0 && hle_frame >= (uint64_t)ff12_dreadcen) np2_cen();   /* (lane NPART2: the self-sampling classes) */
            memset(dr_pk, 0, sizeof dr_pk);
            if (dr_pc >= (unsigned)ff12_dreadt) { cnt_dr[0]++; dr_hold = ff12_dreadh > 0 ? ff12_dreadh : 1; }
            else if (dr_hold > 0) dr_hold--;
            dr_pc = 0;
            if (dr_hold > 0) { want = 0; cnt_dr[1]++; }
        }
        if (want != mz_on) {
            if (srt) hle_gxm_close_scene();       /* (no scene spans the change) */
            mz_on = want;
            cnt_mz_sw[want]++;
            cnt_dr[7] += (uint64_t)(ff12_dread != 0);
            static int nlog;
            extern uint64_t ff12_present_frame;
            if (nlog++ < 64) LOG("GPU --msaamenu: f%llu pf%llu scenes now %s\n", (unsigned long long)hle_frame,
                                 (unsigned long long)ff12_present_frame, want ? "multisampled" : "1x");
        }
        cnt_mz_pres1 += (uint64_t)!mz_on;
    }
    se_why = SE_PRESENT;
    r->use = ep_cur;
    if (__builtin_expect(ff12_dronce, 0)) do_frame();   /* (--dronce: on while the scenes are 1x) */
    return (uintptr_t)&r->tex;
}

BeZb *be_zb_new(int w, int h)
{
    md_lz = NULL;                                  /* (batch 14 MZ1b: md_boxq's last box) */
    BeZb *z = calloc(1, sizeof *z);
    if (!z) return NULL;
    int aw = (int)ALIGN(w, 32), ah = (int)ALIGN(h, 32);
    z->w = w; z->h = h;
    if (ff12_gpu_msaa >= 2 && w >= MS_MINW && h >= MS_MINH) {   /* --msaa: its samples (one block: depth, stencil) */
        /* stride in samples 2 x: 2X's samples are 2 x 1, 4X's 2 x 2 (and so twice the rows) */
        int st = be_stencil_ok();
        size_t ns = (size_t)aw * 2 * ah * (ff12_gpu_msaa >= 4 ? 2 : 1), sz = ns * 4 + (st ? ns : 0);
        SceUID u;
        void *m = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, sz, &u, "ff12_msaa_depth");
        if (!m) m = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, sz, &u, "ff12_msaa_depth");
        char why[64];
        snprintf(why, sizeof why, "--msaa %d depth buffer %dx%d: %u KB%s", ff12_gpu_msaa, w, h, (unsigned)(sz >> 10),
                 m ? "" : " NOT MADE (1x)");
        hle_vita_mem_log(why);
        if (m) {
            memset(m, 0, sz);
            z->ms = 1; z->muid = u; z->mem = m; z->smem = st ? (uint8_t *)m + ns * 4 : NULL;
            sceGxmDepthStencilSurfaceInit(&z->ds, st ? SCE_GXM_DEPTH_STENCIL_FORMAT_DF32_S8 : SCE_GXM_DEPTH_STENCIL_FORMAT_DF32,
                                          SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, (unsigned)aw * 2, z->mem, z->smem);
            z->zstr[0] = aw * 2;
        }
    }
    if (!z->ms) {
        z->mem = alloc_or_wait(&rtheap, (size_t)aw * ah * 4, &z->cls);
        if (!z->mem) { free(z); return NULL; }
        memset(z->mem, 0, (size_t)aw * ah * 4);
        if (be_stencil_ok()) {                     /* --dstencil: an 8-bit stencil beside the 32-bit float depth */
            z->smem = alloc_or_wait(&rtheap, (size_t)aw * ah, &z->scls);
            if (z->smem) memset(z->smem, 0, (size_t)aw * ah);
            else { static int warned; if (warned++ < 4) LOG("GPU --dstencil: no memory for a %dx%d stencil\n", w, h); }
        }
        sceGxmDepthStencilSurfaceInit(&z->ds, z->smem ? SCE_GXM_DEPTH_STENCIL_FORMAT_DF32_S8 : SCE_GXM_DEPTH_STENCIL_FORMAT_DF32,
                                      SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, (unsigned)aw, z->mem, z->smem);
        z->zstr[0] = aw;
    }
    sceGxmDepthStencilSurfaceSetForceLoadMode(&z->ds, SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED);   /* kept between */
    sceGxmDepthStencilSurfaceSetForceStoreMode(&z->ds, SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED); /* scenes */
    return z;
}

/* ------------------------------------------------------------------ drawing */
/* --zro 1 (batch 13 lane GP, default 0; exact): a depth scene whose first draw writes neither depth nor stencil (it
   only tests, or keeps a depth buffer bound) begins with the depth / stencil force store off: nothing in it changes the
   samples, so memory keeps what was loaded (the last store; no other writer of depth memory exists). The first draw in
   it that would write depth or stencil ends that scene and begins another on the same buffers with the store on (its
   load reads the same memory). In the GPU-bound effect windows the 4x DF32 sample traffic is the wall (--mdskip 3
   bound +9.6 / +9.8 pt in g9 f3500-5000 / g2 f12525-12850) and the reopened scenes after the effect copies mostly only
   test depth. Counted in the "GPU --zro" stats line */
int ff12_zro;
/* --zview N (batch 13 lane GP, default 0; exact): a depth buffer with a stencil plane (DF32_S8) opened as its DF32 depth
   plane alone (same memory, same tiles) when the scene's first draw uses no stencil: the stencil plane is neither
   loaded nor stored (memory keeps it); a later draw in that scene that tests or writes stencil ends it and reopens
   the full surface (its load reads the depth just stored and the untouched stencil). Bit 1: --mdload's dead load
   (MD1) also when the stencil is live (the stencil plane is not attached, so its contents do not matter); bit 2:
   every such scene (a fifth less sample traffic per load / store at 4x). */
int ff12_zview;
static int s_zv, zv_st;                            /* the open scene: depth plane alone; the draw about to open / join uses stencil */
static uint64_t cnt_zv[2];                         /* depth-only scenes begun with / without the load */
static int s_zro, zro_wr = 1;                      /* the open scene: read-only depth; the draw about to open / join: writes */
static uint64_t cnt_zro[4];                        /* scenes begun read-only, ended for a write, begun with the store, */
static void scene_begin(BeRt *r, BeZb *z)
{
    int split = 0;
    cnt_b2b[9]++;
    const int zro_brk = (s_zro && z && srt == r && z == szb && zro_wr) ||   /* (--zro: a write into a read-only scene) */
                        (s_zv && z && srt == r && z == szb && zv_st);   /* (--zview: stencil into a depth-only one) */
    if (zro_brk) cnt_zro[s_zv && zv_st ? 3 : 1]++;
    if (srt == r && (!z || z == szb) && !zro_brk) {
        /* --gpuprof, a split frame: a new scene on this target (and depth buffer) for the next source's draws */
        if (ff12_gsp_split != 2 || !se_draws || ff12_gsp_draw_tag() == se_open_tag) { md_nl = 0; return; }
        z = szb;
        split = 1;
        se_why = SE_GPUPROF;
    } else se_why = srt == r ? SE_DEPTH : SE_SWITCH;
    int same_rt = srt == r;                        /* (--gsprog) */
    hle_gxm_close_scene();
    se_why = SE_PRESENT;
    uint64_t bt = bx_t0();
    if (z && z->ms && !mz_on && !z->has1 && !z->no1) {   /* --msaamenu: the 1x twin, made on first use */
        int aw = (int)ALIGN(z->w, 32), ah = (int)ALIGN(z->h, 32), st = z->smem != NULL;
        size_t ns = (size_t)aw * ah, sz = ns * 4 + (st ? ns : 0);
        SceUID u;
        void *m = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, sz, &u, "ff12_msaamenu_depth");
        if (!m) m = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, sz, &u, "ff12_msaamenu_depth");
        char why[72];
        snprintf(why, sizeof why, "--msaamenu 1x depth twin %dx%d: %u KB%s", z->w, z->h, (unsigned)(sz >> 10),
                 m ? "" : " NOT MADE (stays multisampled)");
        hle_vita_mem_log(why);
        if (m) {
            memset(m, 0, sz);
            z->uid1 = u; z->has1 = 1;
            sceGxmDepthStencilSurfaceInit(&z->ds1, st ? SCE_GXM_DEPTH_STENCIL_FORMAT_DF32_S8 : SCE_GXM_DEPTH_STENCIL_FORMAT_DF32,
                                          SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, (unsigned)aw, m, st ? (uint8_t *)m + ns * 4 : NULL);
            z->zstr[1] = aw;
            sceGxmDepthStencilSurfaceSetForceLoadMode(&z->ds1, SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED);
            sceGxmDepthStencilSurfaceSetForceStoreMode(&z->ds1, SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED);
        } else z->no1 = 1;
    }
    int ms = z && zb_ms(z);                        /* (--msaa: the depth buffer's mode; --msaamenu: now) */
    const SceGxmDepthStencilSurface *zds = !z ? NULL : z->ms && !ms ? &z->ds1 : &z->ds;
    if (ms && !r->grt_ms) {
        r->grt_ms = target_for(r->w, r->h, 1);
        sceGxmColorSurfaceInit(&r->surf_ms, SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR, SCE_GXM_COLOR_SURFACE_LINEAR,
                               SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE, SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT,
                               (unsigned)r->w, (unsigned)r->h, (unsigned)r->w, r->mem);
    }
    if (gp_rt && (ms || r == gp_rt)) {             /* (GP4 census: a reopen of the last multisampled depth scene) */
        if (ms && r == gp_rt && z == gp_zb && gp_cls) {
            cnt_gp4r[gp_cls & 7]++;
            if ((ff12_gp4dbg & gp_cls) && !ff12_mdskip && !md_nl) { md_nl = 1; cnt_gp4nl++; }   /* (--gp4dbg: bound) */
        }
        gp_rt = NULL;
    }
    if (z && (ff12_mdskip || md_nl)) {             /* (batch 11 MD: the depth surface without its force load / store) */
        int m = (ms || (ff12_mdskip & 4)) ? ff12_mdskip & 3 : 0;
        m |= md_nl == 1;                           /* (2: --zview's, below) */
        if (m) {
            int t = zds == &z->ds1;
            if (!(z->mdv_ok[t] & 1)) {
                for (int k = 0; k < 3; k++) {
                    z->mdv[t][k] = *zds;
                    if ((k + 1) & 1) {                 /* (the background: 0.0 / 0, the buffer's memset - see --mdload) */
                        sceGxmDepthStencilSurfaceSetForceLoadMode(&z->mdv[t][k], SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_DISABLED);
                        sceGxmDepthStencilSurfaceSetBackgroundDepth(&z->mdv[t][k], 0.0f);
                        sceGxmDepthStencilSurfaceSetBackgroundStencil(&z->mdv[t][k], 0);
                    }
                    if ((k + 1) & 2) sceGxmDepthStencilSurfaceSetForceStoreMode(&z->mdv[t][k], SCE_GXM_DEPTH_STENCIL_FORCE_STORE_DISABLED);
                }
                z->mdv_ok[t] |= 1;
            }
            zds = &z->mdv[t][m - 1];
            cnt_md_nl += (uint64_t)(md_nl != 0);
        }
    }
    int zv_now = 0;
    if (ff12_zview && z && z->smem && !zv_st && !ff12_mdskip &&
        (zds == &z->ds || zds == &z->ds1 || (md_nl == 1 && zds == &z->mdv[z->ms && !ms][0]))) {
        /* --zview: the depth plane alone (the stencil plane neither loaded nor stored: it keeps what memory holds); md_nl
           (2: stencil live; 1: all zero) - without the force load, background 0.0 as MD1 */
        int t = z->ms && !ms;
        int nl = md_nl ? 1 : 0;
        if ((md_nl == 2 || (ff12_zview & 2)) && z->zstr[t] > 0) {
            if (!(z->zv_ok & (1 << t))) {
                for (int k = 0; k < 2; k++) {
                    SceGxmDepthStencilSurface *q = &z->zv[t][k];
                    const SceGxmDepthStencilSurface *src = t ? &z->ds1 : &z->ds;
                    sceGxmDepthStencilSurfaceInit(q, SCE_GXM_DEPTH_STENCIL_FORMAT_DF32, SCE_GXM_DEPTH_STENCIL_SURFACE_TILED,
                                                  (unsigned)z->zstr[t], src->depthData, NULL);
                    sceGxmDepthStencilSurfaceSetForceLoadMode(q, k ? SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_DISABLED : SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED);
                    sceGxmDepthStencilSurfaceSetForceStoreMode(q, SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED);
                    sceGxmDepthStencilSurfaceSetBackgroundDepth(q, 0.0f);
                }
                z->zv_ok |= (uint8_t)(1 << t);
            }
            zds = &z->zv[t][nl];
            zv_now = 1;
            cnt_zv[nl]++;
        }
    }
    md_nl = 0;
    int zro_now = 0;
    if (ff12_zro && z && !zro_wr && (zds == &z->ds || zds == &z->ds1)) {   /* --zro: no store */
        int t = zds == &z->ds1;
        if (!(z->zro_ok & (1 << t))) {
            z->zro[t] = *zds;
            sceGxmDepthStencilSurfaceSetForceStoreMode(&z->zro[t], SCE_GXM_DEPTH_STENCIL_FORCE_STORE_DISABLED);
            z->zro_ok |= (uint8_t)(1 << t);
        }
        zds = &z->zro[t];
        zro_now = 1;
    }
    int e = ms && !r->grt_ms ? -1 : sceGxmBeginScene(CTX, 0, ms ? r->grt_ms : r->grt, NULL, NULL, NULL, ms ? &r->surf_ms : &r->surf,
                                                     zds);
    bx_add(4, bt);
    if (e < 0) {
        static int warned;
        if (warned++ < 8) LOG("GPU: sceGxmBeginScene %dx%d%s: %08x\n", r->w, r->h, ms ? " multisampled" : "", (unsigned)e);
        return;
    }
    s_ms = ms;
    s_zro = zro_now;
    s_zv = zv_now;
    if (z) cnt_zro[zro_now ? 0 : 2]++;
    if (__builtin_expect((ff12_gpdbg & 16) && fsc_on && sct_left > 0, 0)) {
        extern uint64_t ff12_present_frame;
        sct_left--; sct_cur = 1; sct_dr = sct_zd = sct_zt = 0;
        LOG("SCT f%llu pf%llu B rt %p %dx%d ms %d z %p%s why %d tag %04x\n", (unsigned long long)hle_frame,
            (unsigned long long)ff12_present_frame, (void *)r, r->w, r->h, ms, (void *)z,
            zds && z && zds != &z->ds && zds != &z->ds1 ? " (mdskip)" : "", se_why, (unsigned)ff12_gsp_draw_tag());
    }
    cnt_ms_scenes += (uint64_t)ms;
    cnt_mz_scenes1 += (uint64_t)(z && z->ms && !ms);
    hle_gxm_scene_owner(scene_end);
    if (split) { if (ff12_gsp_act) ff12_gsp_nsplit++; }
    else if (same_rt) GSP_ADD(scene_depth, 1);     /* (--gsprog: the scenes its draws opened) */
    else GSP_ADD(scenes, 1);
    se_open_tag = ff12_gsp_draw_tag();
    if (z && r->w >= 256 && r != fxfb_cur) {       /* (--fxfb: the 3D frame targets; the one before of the same size) */
        if (fxfb_cur && fxfb_cur->w == r->w && fxfb_cur->h == r->h) fxfb_prev = fxfb_cur;
        fxfb_cur = r;
    }
    srt = r; szb = z;
    cnt_scenes++;
    if (__builtin_expect(fsc_on, 0)) fsc_scenes++;
    sceGxmSetDefaultRegionClipAndViewport(CTX, (unsigned)r->w, (unsigned)r->h);
    vp_set(r);                                     /* (--msaavp: a multisampled scene's moved) */
    rc_cur[0] = rc_cur[1] = 0; rc_cur[2] = r->w; rc_cur[3] = r->h;   /* (--rclip: the whole target) */
    sceGxmSetCullMode(CTX, SCE_GXM_CULL_NONE);
    sceGxmSetVertexProgram(CTX, vprog);
    vp_cur = 0;
    gc_reset();
}

int be_native_ok(void) { return vprog_n != NULL; }

/* a copy of the target, for drawing into it while sampling it */
extern int ff12_gpu_selfcopy;                      /* ff12_gpu.c */
static uint64_t cnt_selfgpu;                       /* --selfcopy 1: copies drawn by the GPU */
/* --scshare 1 (fight1; NOT exact, effects only): the frame's first copy of a target serves every later draw of the same
   frame that samples that target while drawing into it (the fight's heat haze / glow: 2-12 of them a present, each a
   copy scene and a reopened target scene, ~1.5 ms of GPU apiece on the device). Those later draws see the target as it
   was at the frame's first such draw: what was drawn into it in between (sparks, other haze) is missing from what they
   sample. A new frame starts at the display of a target (be_rt_handle).
   2026-11-02 first device/host look: shared blindly, the haze erased fire drawn between two haze draws (whole flames
   gone). So the copy is shared only while nothing drawn into the target since the copy (sc_dirty: the boxes of the GS
   draws' vertices; a native / character / mode-2 draw or a pixel write: all of it) overlaps the texels the draw samples
   (sc_smp: its S T box in the target, 2 texels of margin for the bilinear taps). That is exact as far as these boxes
   are (what is sampled is unchanged since the copy). */

/* --fxfb N (effects; NOT exact, effects only; default 0): the screen-feedback class - a localised blended draw that
   samples the target it draws into (heat haze, warps around effect sprites) - without a copy of the target per draw.
   1: it samples the previous frame's target (the game double-buffers: the target of the same size that 3D - scenes with
   a depth buffer - was drawn into before this one; that frame is complete in memory, so nothing is copied and no scene
   ends); 2: it is not drawn; 3: it samples the frame target as it was before its last HUD (fxs_take below: no previous
   frame's HUD seen through it). The class is strict, from the draw's state and
   geometry alone: a GS draw with its own vertices into its own sampled target, blended, no depth writes, not a second
   pass / shuffle / DOF / DATE / atlas / palette draw, covering under a quarter of the target, sampling only inside its
   own box (48 px of margin: a warp, not a copy from elsewhere), into the current 3D frame target, with a previous one of
   the same size (so the light masks, the shuffle and every off-screen render-to-texture stay on the exact path, as do
   full-screen self-sampling passes). What it catches and refuses: the "GPU --fxfb" stats line. */
int ff12_gpu_fxfb = 1;                             /* (pack_main.c --fxfb; Vita default 1: g7 3+3 and user QA 2026-11-05) */
static uint64_t cnt_fxfb[10];                       /* 0 caught, 1 not a candidate state, 2 no shown target / same / size,
                                                      3 too large, 4 samples outside its box, 5 no vertex box, 6 dropped (2) */
/* --bbvbox 1 (lane BB, default 0; exact): a GS draw's vertex boxes - drawn (x / w) and sampled (texture space) - made
   once per draw_any_ entry from one cached copy of its vertices, for fxfb_box (--fxfb / --tsself / --fblean) and
   sc_track (--scshare, both phases). Before, each of those scanned the vertices again, with the divides, out of the
   batch's room: GPU memory the CPU reads uncached (~139 MB/s): a self-sampling puff of golden 16's boss intro was
   scanned four times, its other passes once. Same arithmetic in the same order: the same boxes */
int ff12_bbvbox = 1;   /* Vita default 2026-11-27 (lane BB1: exact, g16 intro ~+0.6) */
static uint32_t vbm_gen;                           /* (draw_any_ entries: a memo of another entry is stale) */
static struct {
    uint32_t gen; const void *v; size_t vb; const uint16_t *idx; int n;
    float k[5]; int f3;                            /* (the draw's fields the boxes use: mode[2] tsize[0..1] toff[0..1], fog 3) */
    int ok, sbok; float db[4], sb[4];
} vbm;
static uint64_t cnt_vbm[2];                        /* scans, memo hits */
static Vtx vbm_c[64];
static int vb_get(const BeDraw *d, const void *v, size_t vbytes, const uint16_t *idx, int n)
{
    const int f3 = d->fog == 3;
    if (vbm.gen == vbm_gen && vbm.v == v && vbm.vb == vbytes && vbm.idx == idx && vbm.n == n && vbm.f3 == f3 &&
        vbm.k[0] == d->mode[2] && vbm.k[1] == d->tsize[0] && vbm.k[2] == d->tsize[1] && vbm.k[3] == d->toff[0] &&
        vbm.k[4] == d->toff[1]) { cnt_vbm[1]++; return vbm.ok; }
    cnt_vbm[0]++;
    vbm.gen = vbm_gen; vbm.v = v; vbm.vb = vbytes; vbm.idx = idx; vbm.n = n; vbm.f3 = f3;
    vbm.k[0] = d->mode[2]; vbm.k[1] = d->tsize[0]; vbm.k[2] = d->tsize[1]; vbm.k[3] = d->toff[0]; vbm.k[4] = d->toff[1];
    int nv = idx ? (int)(vbytes / sizeof(Vtx)) : n;
    vbm.ok = v && nv > 0 && (!idx || vbytes % sizeof(Vtx) == 0);
    vbm.sbok = 0;
    if (!vbm.ok) return 0;
    const Vtx *q = (const Vtx *)v;
    if (nv <= 64) { memcpy(vbm_c, v, (size_t)nv * sizeof(Vtx)); q = vbm_c; }   /* (one bulk read of the room) */
    const int fst = d->mode[2] > 0.5f;
    float *db = vbm.db, *sb = vbm.sb;
    db[0] = db[1] = sb[0] = sb[1] = 1e9f; db[2] = db[3] = sb[2] = sb[3] = -1e9f;
    int sok = 1;
    for (int i = 0; i < nv; i++) {
        float w = f3 || !(q[i].w > 0.0f) ? 1.0f : q[i].w, x = q[i].x / w, y = q[i].y / w;
        if (x < db[0]) db[0] = x;
        if (y < db[1]) db[1] = y;
        if (x > db[2]) db[2] = x;
        if (y > db[3]) db[3] = y;
        if (!sok) continue;
        float sx, sy;
        if (fst) { sx = q[i].s / w + d->toff[0]; sy = q[i].t / w + d->toff[1]; }
        else {
            if (!(q[i].q > 0.0f)) { sok = 0; continue; }
            sx = q[i].s / q[i].q * d->tsize[0] + d->toff[0]; sy = q[i].t / q[i].q * d->tsize[1] + d->toff[1];
        }
        if (sx < sb[0]) sb[0] = sx;
        if (sy < sb[1]) sb[1] = sy;
        if (sx > sb[2]) sb[2] = sx;
        if (sy > sb[3]) sb[3] = sy;
    }
    vbm.sbok = sok;
    return 1;
}
static int fxfb_box(const BeDraw *d, const void *v, size_t vbytes, const uint16_t *idx, int n, float *db, float *sb)
{
    if (ff12_sv8 && dr_s7 && dr_ns7 > 0) {         /* (--sv8: a kind-8 batch - the boxes its records carry) */
        int any = 0;
        db[0] = db[1] = sb[0] = sb[1] = 1e9f; db[2] = db[3] = sb[2] = sb[3] = -1e9f;
        for (int k = 0; k < dr_ns7; k++) {
            const BeS7Sub *b = &dr_s7[k];
            if (!b->ni) continue;
            any = 1;
            const float sx0 = b->ext[0] * d->tsize[0] + d->toff[0], sy0 = b->ext[1] * d->tsize[1] + d->toff[1];
            const float sx1 = b->ext[2] * d->tsize[0] + d->toff[0], sy1 = b->ext[3] * d->tsize[1] + d->toff[1];
            if (b->bb[0] < db[0]) db[0] = b->bb[0];
            if (b->bb[1] < db[1]) db[1] = b->bb[1];
            if (b->bb[2] > db[2]) db[2] = b->bb[2];
            if (b->bb[3] > db[3]) db[3] = b->bb[3];
            if (sx0 < sb[0]) sb[0] = sx0;
            if (sy0 < sb[1]) sb[1] = sy0;
            if (sx1 > sb[2]) sb[2] = sx1;
            if (sy1 > sb[3]) sb[3] = sy1;
        }
        return any;
    }
    if (ff12_bbvbox > 0) {
        if (!vb_get(d, v, vbytes, idx, n) || !vbm.sbok) return 0;
        memcpy(db, vbm.db, sizeof vbm.db); memcpy(sb, vbm.sb, sizeof vbm.sb);
        return 1;
    }
    int nv = idx ? (int)(vbytes / sizeof(Vtx)) : n;
    if (!v || nv <= 0 || (idx && vbytes % sizeof(Vtx))) return 0;
    const Vtx *q = (const Vtx *)v;
    int fst = d->mode[2] > 0.5f;
    db[0] = db[1] = sb[0] = sb[1] = 1e9f; db[2] = db[3] = sb[2] = sb[3] = -1e9f;
    for (int i = 0; i < nv; i++) {
        float w = d->fog == 3 || !(q[i].w > 0.0f) ? 1.0f : q[i].w, x = q[i].x / w, y = q[i].y / w, sx, sy;   /* (--fog 3: F in w, W 1) */
        if (fst) { sx = q[i].s / w + d->toff[0]; sy = q[i].t / w + d->toff[1]; }
        else {
            if (!(q[i].q > 0.0f)) return 0;
            sx = q[i].s / q[i].q * d->tsize[0] + d->toff[0]; sy = q[i].t / q[i].q * d->tsize[1] + d->toff[1];
        }
        if (x < db[0]) db[0] = x;
        if (y < db[1]) db[1] = y;
        if (x > db[2]) db[2] = x;
        if (y > db[3]) db[3] = y;
        if (sx < sb[0]) sb[0] = sx;
        if (sy < sb[1]) sb[1] = sy;
        if (sx > sb[2]) sb[2] = sx;
        if (sy > sb[3]) sb[3] = sy;
    }
    return 1;
}
/* the source for a self-sampling draw under --fxfb (NULL: the exact path, a copy); *drop: not drawn */
static BeRt *fxfb_src(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                      const BeNative *u, int placed, int *drop)
{
    *drop = 0;
    if (ff12_gpu_fxfb <= 0) return NULL;
    if ((u && !(ff12_sv8 && dr_s7)) || du2 || (placed != 0 && placed != 1) || !v || d->tex || d->pal || d->pidx || d->pal_rt || d->run || d->runu ||
        d->nrun > 1 || !d->blend || d->zwrite || d->pass2 || d->date || d->shuf || d->dof || d->rv || d->atl) {
        cnt_fxfb[1]++; return NULL;
    }
    if ((ff12_gpu_fxfb != 2 && r != fxfb_cur) || (ff12_gpu_fxfb == 1 && (!fxfb_prev || fxfb_prev == r ||
                                                                          fxfb_prev->w != r->w || fxfb_prev->h != r->h))) {
        cnt_fxfb[2]++; return NULL;
    }
    float db[4], sb[4];
    if (!fxfb_box(d, v, vbytes, idx, n, db, sb)) { cnt_fxfb[5]++; return NULL; }
    if ((db[2] - db[0]) * (db[3] - db[1]) > 0.25f * (float)r->w * (float)r->h) {
        cnt_fxfb[3]++;
        static int nlog;                           /* (what the large ones are: the first 24 a run) */
        if (nlog++ < 24) {
            LOG("FXFB large f%llu: target %dx%d, drawn %.0f,%.0f-%.0f,%.0f, sampled %.0f,%.0f-%.0f,%.0f, blend %d zb %d n %d "
                "filt %d fst %d\n", (unsigned long long)hle_frame, r->w, r->h, (double)db[0], (double)db[1], (double)db[2],
                (double)db[3], (double)sb[0], (double)sb[1], (double)sb[2], (double)sb[3], d->blend, d->zb != NULL, n, d->filt,
                d->mode[2] > 0.5f);
        }
        return NULL;
    }
    if (sb[0] < db[0] - 48.0f || sb[1] < db[1] - 48.0f || sb[2] > db[2] + 48.0f || sb[3] > db[3] + 48.0f) {
        cnt_fxfb[4]++; return NULL;
    }
    cnt_fxfb[0]++;
    if (ff12_gpu_fxfb == 2) { cnt_fxfb[6]++; *drop = 1; return NULL; }
    if (ff12_gpu_fxfb == 3) {                      /* the latest pre-HUD snapshot, if fresh and of this size */
        fxs_haze_ep = sc_epoch;
        if (!fxs_snap || fxs_snap->w != r->w || fxs_snap->h != r->h || sc_epoch - fxs_ep > 2u) { cnt_fxfb[7]++; return NULL; }
        return fxs_snap;
    }
    return fxfb_prev;
}
/* --tsself N (lane INTRO, 2026-11-26; NOT exact, effects only; default 0): the texture-space self-sampling class - a
   small blended GS draw into the current 3D frame target that uses that target as a texture with coordinates of its
   own (the sampled box is not around the drawn one: --fxfb's "samples outside its box" refusal), e.g. smoke / cloud
   puffs textured with pieces of the frame (golden 16's boss intro: ~300 puffs a present, each a self copy - a copy scene
   and a reopened 4x frame scene, ~1 ms of GPU apiece - 18 % speed). What it samples is a jumble of the frame, so
   which moment of the frame it is taken from does not show:
   1: every such draw of a display epoch samples the epoch's first copy of the target (self_copy's scratch, made once;
      the puffs drawn in between are missing from what later ones sample);
   2: it samples the previous present's frame target (--fxfb's fxfb_prev, no copy at all; falls back to 1 when there is
      none of the same size);
   bit 4 (exact): a self-sampling GS draw whose drawn box lies wholly outside the target takes no copy (nothing of it
      is drawn; it samples the scratch as it is).
   The "GPU --tsself" stats line counts them. */
int ff12_tsself = 6;   /* Vita default 6 (lane DVU 2026-12-03: the class samples the previous present, no copy - Daedalus
                           63.3 -> 67.8, g16 / Mateus flat, shots look the same); was 5 (lane INTRO 2026-11-27) */
static int tss_blind;                              /* (self_copy: 1 share the epoch's copy whatever was drawn since,
                                                      2 the scratch as it is) */
static uint64_t cnt_tss[8];                        /* 0 class draws, 1 sampled the epoch's copy, 2 the previous frame,
                                                      3 outside the target (4), 4 copies made for the class */
static BeRt *tss_src(const BeDraw *d, BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                     const BeNative *u, int placed)
{
    if ((u && !(ff12_sv8 && dr_s7)) || du2 || (placed != 0 && placed != 1) || !v || d->tex || d->pal || d->pidx || d->pal_rt ||
        d->run || d->runu || d->nrun > 1 || d->pass2 || d->date || d->shuf || d->dof || d->rv || d->atl)
        return NULL;                               /* (--sv8: kind-8 batches by their records' boxes, fxfb_box) */
    float db[4], sb[4];
    if (!fxfb_box(d, v, vbytes, idx, n, db, sb)) return NULL;
    if ((ff12_tsself & 4) && (db[0] >= (float)r->w || db[1] >= (float)r->h || db[2] <= 0.0f || db[3] <= 0.0f)) {
        cnt_tss[3]++; tss_blind = 2; return NULL;  /* (drawn nowhere: self_copy gives the scratch as it is) */
    }
    int m = ff12_tsself & 3;
    if (!m || !d->blend || d->zwrite || r != fxfb_cur) return NULL;
    extern int ff12_puff_grp;                      /* (--puff: a group of runs each in the class by its own boxes) */
    if (ff12_puff_grp) goto tss_in;
    float x0 = db[0] < 0.0f ? 0.0f : db[0], y0 = db[1] < 0.0f ? 0.0f : db[1];
    float x1 = db[2] > (float)r->w ? (float)r->w : db[2], y1 = db[3] > (float)r->h ? (float)r->h : db[3];
    if ((x1 - x0) * (y1 - y0) > 0.25f * (float)r->w * (float)r->h) return NULL;   /* (full-screen passes: exact / --fblean) */
    if (!(sb[0] < db[0] - 48.0f || sb[1] < db[1] - 48.0f || sb[2] > db[2] + 48.0f || sb[3] > db[3] + 48.0f))
        return NULL;                               /* (a local warp: --fxfb's class) */
tss_in:
    cnt_tss[0]++;
    if (m == 2 && fxfb_prev && fxfb_prev != r && fxfb_prev->w == r->w && fxfb_prev->h == r->h) { cnt_tss[2]++; return fxfb_prev; }
    tss_blind = 1;
    return NULL;
}

/* --fxfb 3: while the class was drawn in the last 8 frames, the frame target is copied into fxs_snap where its 3D gives
   way to a draw with no depth buffer (the HUD, damage numbers): the last such copy before the HUD holds the frame's 3D,
   effects included, without its HUD - what the next self-sampling draws sample (one copy a 3D -> HUD change instead of
   one a draw) */
static void fxs_take(BeRt *r)
{
    if (gq_n) gq_flush(6);                         /* (--gp4: a copy of the back-end's own) */
    if (!fxs_snap || fxs_snap->w != r->w || fxs_snap->h != r->h) {
        if (fxs_snap) be_rt_free(fxs_snap);
        fxs_snap = be_rt_new(r->w, r->h);
        if (!fxs_snap) return;
    }
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = fxs_snap; d.tex_rt = r; d.cmask = 15; d.sw = r->w; d.sh = r->h;
    d.tsize[0] = d.tsize[2] = (float)r->w; d.tsize[1] = d.tsize[3] = (float)r->h;
    d.toff[2] = 128.0f; d.toff[3] = 1.0f;          /* (as self_copy's GPU copy: the stored alpha kept) */
    d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;
    d.afix = -1.0f;
    float W = (float)r->w, H = (float)r->h;
    Vtx q[6] = {{0, 0, 0, {255, 255, 255, 128}, 0, 0, 1, 1.0f}, {W, 0, 0, {255, 255, 255, 128}, W, 0, 1, 1.0f},
                {0, H, 0, {255, 255, 255, 128}, 0, H, 1, 1.0f}, {W, 0, 0, {255, 255, 255, 128}, W, 0, 1, 1.0f},
                {W, H, 0, {255, 255, 255, 128}, W, H, 1, 1.0f}, {0, H, 0, {255, 255, 255, 128}, 0, H, 1, 1.0f}};
    DrSave ds;                                     /* (the caller's batch state: not this draw's) */
    dr_save(&ds);
    gq_int++;
    be_draw(&d, q, 6);
    gq_int--;
    dr_restore(&ds);
    fxs_ep = sc_epoch;
    cnt_fxfb[8]++;
}

/* --fblean N (batch 10 GL1b, default 0; NOT exact, effects only - the user's QA decides): the full-screen feedback class -
   a blended GS draw with no depth test or write that samples the target it draws into (CT24 / CT32 as the frame's own
   texture, ff12_gpu.c's tag ff12_fb_cur) and covers over a quarter of it (the glow / blur layers over the whole frame;
   --fxfb takes the small ones). Each such draw costs a GPU copy of the target (a copy scene and a reopened target scene)
   and its layers' fill through the GS shader. 9 (a DEBUG bound, the picture is wrong): the class is not drawn; 8 (DEBUG) only its first 6 indices (one layer) after
   the copy. The
   class and what it was: the "GPU --fblean" stats line, FBLEAN lines for the first draws */
int ff12_fblean = 3, ff12_fb_cur;   /* Vita default 3 (GL1b, user QA 2026-11-22: g2/g5 effect stretches +16 pt) */
static uint64_t cnt_fbl[8];                        /* 0 class draws, 1 dropped (9), 2 not the class (state), 3 small,
                                                      4 no box, 5 vertices, 6 box px (K) */
static int fbl_class(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                     const BeNative *u, int placed)
{
    if (u || du2 || (placed != 0 && placed != 1) || !v || d->tex || d->pal || d->pidx || d->pal_rt || d->run || d->runu ||
        d->nrun > 1 || !d->blend || d->zwrite || d->pass2 || d->date || d->shuf || d->dof || d->rv || d->atl ||
        (d->zb && d->depth != DT_ALWAYS)) {
        cnt_fbl[2]++; return 0;
    }
    float db[4], sb[4];
    if (!fxfb_box(d, v, vbytes, idx, n, db, sb)) { cnt_fbl[4]++; return 0; }
    float a = (db[2] - db[0]) * (db[3] - db[1]);
    if (a <= 0.25f * (float)r->w * (float)r->h) { cnt_fbl[3]++; return 0; }
    cnt_fbl[0]++; cnt_fbl[5] += (uint64_t)n; cnt_fbl[6] += (uint64_t)(a / 1024.0f);
    static int nlog;
    if (nlog < 32) {
        nlog++;
        const Vtx *q = (const Vtx *)v;
        LOG("FBLEAN f%llu: target %dx%d ms %d, n %d idx %d, drawn %.1f,%.1f-%.1f,%.1f, sampled %.1f,%.1f-%.1f,%.1f, blend %d/%d/%d "
            "cmask %x filt %d mode %.0f %.0f %.0f %.0f toff %.1f %.1f %.0f %.0f tsize %.0f %.0f %.0f %.0f afix %.3f atest %.0f "
            "fog %d v0 c %d %d %d %d xy %.1f %.1f st %.2f %.2f q %.3f w %.3f\n",
            (unsigned long long)hle_frame, r->w, r->h, s_ms, n, idx != NULL, (double)db[0], (double)db[1], (double)db[2],
            (double)db[3], (double)sb[0], (double)sb[1], (double)sb[2], (double)sb[3], d->beq, d->bsrc, d->bdst, d->cmask,
            d->filt, (double)d->mode[0], (double)d->mode[1], (double)d->mode[2], (double)d->mode[3], (double)d->toff[0],
            (double)d->toff[1], (double)d->toff[2], (double)d->toff[3], (double)d->tsize[0], (double)d->tsize[1],
            (double)d->tsize[2], (double)d->tsize[3], (double)d->afix, (double)d->atest[0], d->fog, q[0].c[0], q[0].c[1],
            q[0].c[2], q[0].c[3], (double)q[0].x, (double)q[0].y, (double)q[0].s, (double)q[0].t, (double)q[0].q,
            (double)q[0].w);
    }
    return 1;
}

/* --fblean 1 / 2: the class's layers drawn as ONE full-screen pass. The draw is L quads (6 indices each, L <= FBL_L), each
   the target's copy mapped axis-aligned (an affine S / T of x / y) with one colour, blended (Cs - Cd) As + Cd, the GS's
   modulate with the texture alpha fixed (CT24, TCC: At = TEXA's) - the zoom-glow layers. All the layers sample the same
   copy, so the chain of L blends at a pixel is a function of the copy alone: one quad over the layers' common box with a
   shader of L + 1 bilinear reads (ff12_gpu_shaders.h fs_fbl_gxm text, made per L).
   1: the copy as before (full resolution); the pass writes the chain's result (no blend; alpha := the last layer's As,
   as the GS leaves it). 2: the copy at half resolution (one quarter of the copy's pixels); the pass blends ONE,
   SRC_ALPHA: RGB = the layers' weighted sum S, A = the product P of the (1 - As) - the target keeps its own pixel at full
   resolution (Cd P + S), only the layers' taps are half resolution; its alpha is not written (stays the target's).
   3: as 2, with at most FBL_G taps: consecutive layers grouped, each group read once at its middle layer's map and
   weighted by its layers' summed blend weights (the zoom layers are 0.1-2 pixels apart: a shorter blur trail).
   Layers may be fans: each layer's alpha per vertex = its peak x a weight shared by all the layers (the vignette of
   the radial glow), drawn as the widest layer's triangles with that weight in the vertex alpha.
   Anything else in the class (more layers, a non-affine map, other blend / texture function) draws as before: counted */
#define FBL_L 16                                   /* layers at most (1 / 2: 8 - their taps are varyings, 10 at most) */
#define FBL_T 16                                   /* triangles a layer at most */
static float fbl_k[4 * (FBL_L + 1)], fbl_c[4 * FBL_L];
static Vtx fbl_q[3 * FBL_T];                       /* (the merged pass's triangles) */
static int fbl_nl, fbl_nv, fbl_go, fbl_mode, fbl_mode_want;                         /* (the parsed draw: layers; 1 the draw below is the merged pass) */
static uint64_t cnt_fblm[8];                       /* merged draws; refused: layers / indices, state, quad not affine,
                                                      colour varies, box, shader */
static int fbl_parse(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n)
{
    const Vtx *q = (const Vtx *)v;
    int nv = idx ? (int)(vbytes / sizeof(Vtx)) : n;
    if (n % 3 || n < 6 || n > 3 * FBL_T * FBL_L) { cnt_fblm[1]++; return 0; }
    if (d->beq != BE_ADD || d->bsrc != BF_SRC_ALPHA || d->bdst != BF_INV_SRC_ALPHA || d->mode[0] != 0.0f ||
        (d->mode[1] > 0.5f && d->toff[2] >= 0.0f) || d->atest[0] != 0.0f || d->fog || d->palon != 0.0f ||
        (d->cmask & 7) != 7) { cnt_fblm[2]++; return 0; }
    const int fst = d->mode[2] > 0.5f;
    const float at = d->mode[1] > 0.5f ? (-d->toff[2] - 1.0f) / 128.0f : 1.0f;   /* (TCC with At fixed; else As = Af) */
    /* each triangle's texel map X = ax x + bx, Y = ay y + by (axis-aligned; checked); a layer = the run of triangles
       with one map */
    int T = n / 3, L = 0, lt0[FBL_L + 1];
    float m[FBL_L][4];
    for (int t = 0; t < T; t++) {
        const Vtx *p[3];
        float X[3], Y[3];
        for (int c = 0; c < 3; c++) {
            int i = idx ? idx[3 * t + c] : 3 * t + c;
            if (i >= nv) { cnt_fblm[1]++; return 0; }
            p[c] = &q[i];
            if (fst) { X[c] = p[c]->s + d->toff[0]; Y[c] = p[c]->t + d->toff[1]; }
            else {
                if (!(p[c]->q > 0.0f)) { cnt_fblm[3]++; return 0; }
                X[c] = p[c]->s / p[c]->q * d->tsize[0] + d->toff[0]; Y[c] = p[c]->t / p[c]->q * d->tsize[1] + d->toff[1];
            }
        }
        /* the map from the triangle's two vertices furthest apart in x (in y) */
        int a = 0, b = 1, e = 0, f = 1;
        for (int c = 0; c < 3; c++) for (int k = c + 1; k < 3; k++) {
            if (fabsf(p[k]->x - p[c]->x) > fabsf(p[b]->x - p[a]->x)) { a = c; b = k; }
            if (fabsf(p[k]->y - p[c]->y) > fabsf(p[f]->y - p[e]->y)) { e = c; f = k; }
        }
        if (fabsf(p[b]->x - p[a]->x) < 0.5f || fabsf(p[f]->y - p[e]->y) < 0.5f) { cnt_fblm[3]++; return 0; }
        float ax = (X[b] - X[a]) / (p[b]->x - p[a]->x), bx = X[a] - ax * p[a]->x;
        float ay = (Y[f] - Y[e]) / (p[f]->y - p[e]->y), by = Y[e] - ay * p[e]->y;
        for (int c = 0; c < 3; c++)
            if (fabsf(ax * p[c]->x + bx - X[c]) > 0.1f || fabsf(ay * p[c]->y + by - Y[c]) > 0.1f) { cnt_fblm[3]++; return 0; }
        int sh = 0;                                /* (it shares a vertex with the triangle before: a quad's second half, a
                                                      fan's next; a new layer's first triangle shares none) */
        if (t) for (int c = 0; c < 3; c++) for (int k = 0; k < 3; k++)
            sh |= idx ? idx[3 * t + c] == idx[3 * (t - 1) + k] : !memcmp(&q[3 * t + c].x, &q[3 * (t - 1) + k].x, 2 * sizeof(float));
        if (L && sh) {                             /* (the same layer: the maps agree within 0.3 texel across the target -
                                                      the GS's 1/16 pixel vertices make each triangle's map a little off) */
            float dx0 = bx - m[L - 1][2], dx1 = dx0 + (ax - m[L - 1][0]) * (float)r->w;
            float dy0 = by - m[L - 1][3], dy1 = dy0 + (ay - m[L - 1][1]) * (float)r->h;
            if (fabsf(dx0) < 0.3f && fabsf(dx1) < 0.3f && fabsf(dy0) < 0.3f && fabsf(dy1) < 0.3f) continue;
        }
        if (L == FBL_L) { cnt_fblm[1]++; return 0; }
        m[L][0] = ax; m[L][1] = ay; m[L][2] = bx; m[L][3] = by;
        lt0[L++] = t;
    }
    lt0[L] = T;
    if (L > 8 && fbl_mode_want != 3) { cnt_fblm[1]++; return 0; }   /* (1 / 2: L + 1 / L varyings) */
    int nt = lt0[1] - lt0[0];
    if (nt > FBL_T) { cnt_fblm[1]++; return 0; }
    for (int l = 1; l < L; l++) if (lt0[l + 1] - lt0[l] != nt) { cnt_fblm[1]++; return 0; }
    /* the colours: RGB one per layer; alpha per vertex = the layer's peak x a weight shared by all layers (vertex k of
       each layer's triangles); the geometry drawn: the largest layer's triangles with that weight */
    int g = 0;
    float ga = -1.0f, A[FBL_L], lw[FBL_L], lh[FBL_L];
    for (int l = 0; l < L; l++) {
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f, pk = 0.0f;
        for (int k = 0; k < 3 * nt; k++) {
            const Vtx *p = &q[idx ? idx[3 * lt0[l] + k] : 3 * lt0[l] + k];
            if (p->x < x0) x0 = p->x;
            if (p->x > x1) x1 = p->x;
            if (p->y < y0) y0 = p->y;
            if (p->y > y1) y1 = p->y;
            if (p->c[3] > pk) pk = p->c[3];
        }
        A[l] = pk; lw[l] = x1 - x0; lh[l] = y1 - y0;
        if (x1 - x0 > ga) { ga = x1 - x0; g = l; }
    }
    for (int l = 0; l < L; l++)                    /* (stacked layers only: each within 10 % of the widest's size) */
        if (lw[l] < 0.9f * lw[g] || lh[l] < 0.9f * lh[g]) { cnt_fblm[5]++; return 0; }
    int ga2 = 0;                                   /* (the alpha pattern from the layer with the highest peak: the least
                                                      rounded) */
    for (int l = 1; l < L; l++) if (A[l] > A[ga2]) ga2 = l;
    float gp = A[ga2];
    for (int l = 0; l < L; l++) {
        for (int k = 0; k < 3 * nt; k++) {
            const Vtx *p = &q[idx ? idx[3 * lt0[l] + k] : 3 * lt0[l] + k], *pg = &q[idx ? idx[3 * lt0[ga2] + k] : 3 * lt0[ga2] + k];
            float w = gp > 0.0f ? pg->c[3] / gp : 1.0f, tol = 0.2f * A[l];
            if (fabsf(p->c[3] - A[l] * w) > (tol > 5.0f ? tol : 5.0f)) { cnt_fblm[4]++; return 0; }   /* (the alpha
                                                      pattern within 20 %: small layers round) */
            for (int c = 0; c < 3; c++) if (abs((int)p->c[c] - (int)pg->c[c]) > 2) { cnt_fblm[4]++; return 0; }   /* (RGB per
                                                      vertex: one pattern for all the layers) */
        }
    }
    float u0 = 1e9f, v0 = 1e9f, u1 = -1e9f, v1 = -1e9f;
    for (int k = 0; k < 3 * nt; k++) {
        const Vtx *p = &q[idx ? idx[3 * lt0[g] + k] : 3 * lt0[g] + k], *pa = &q[idx ? idx[3 * lt0[ga2] + k] : 3 * lt0[ga2] + k];
        Vtx o = *p;
        float w = gp > 0.0f ? pa->c[3] / gp : 1.0f;
        o.c[3] = (uint8_t)(w * 255.0f + 0.5f);   /* (RGB as the GS's: 128 = 1.0, the shader's x 255 / 128) */
        o.s = p->x; o.t = p->y; o.q = 1.0f; o.w = 1.0f;
        fbl_q[k] = o;
        if (p->x < u0) u0 = p->x;
        if (p->x > u1) u1 = p->x;
        if (p->y < v0) v0 = p->y;
        if (p->y > v1) v1 = p->y;
    }
    if ((u1 - u0) * (v1 - v0) <= 0.25f * (float)r->w * (float)r->h) { cnt_fblm[5]++; return 0; }
    for (int l = 0; l < L; l++) {
        float *k = &fbl_k[4 * (l + 1)], *cc = &fbl_c[4 * l];
        k[0] = m[l][0] / d->tsize[2]; k[1] = m[l][1] / d->tsize[3]; k[2] = m[l][2] / d->tsize[2]; k[3] = m[l][3] / d->tsize[3];
        cc[0] = cc[1] = cc[2] = 1.0f;            /* (the RGB: the vertices' shared pattern) */
        float a = A[l] / 128.0f * at;
        cc[3] = a > 1.0f ? 1.0f : a;
    }
    fbl_k[0] = 1.0f / (float)r->w; fbl_k[1] = 1.0f / (float)r->h; fbl_k[2] = 0.0f; fbl_k[3] = 0.0f;   /* (the pixel itself) */
    fbl_nl = L;
    fbl_nv = 3 * nt;
    {   /* (what is merged after frame 14000: the first 12) */
        static int nlg;
        if (hle_frame >= 14000 && nlg < 12) {
            nlg++;
            LOG("FBLEAN merged f%llu: target %dx%d, %d layers of %d triangles, widest %.0fx%.0f, peaks %.0f..%.0f\n",
                (unsigned long long)hle_frame, r->w, r->h, L, nt, (double)lw[g], (double)lh[g], (double)A[0], (double)A[L - 1]);
        }
    }
    return 1;
}
/* --fxg bit 0 (FXG1, effects - not exact): the class draws fbl_parse refuses because the game's clipping made slivers.
   g9's zoom glow comes as L layers, each a full-target rectangle the GS clipped at the scissor's edge: two big triangles
   plus 1-2 slivers (<= ~2 px across, at y ~448-450 / -1, outside the shown rows) whose texture coordinates are clamped at
   the copy's edge, and the layer's vertices duplicated (no index shared between its triangles). fbl_parse then sees a
   new map at each sliver (or a vertex off the map) and draws the class as before (a full-resolution copy + L layers
   through the GS shader). Here a layer is the run of triangles with one vertex alpha sharing a vertex position with the
   run; its map is that of its largest triangle (every vertex of its triangles >= 3 px across within 0.3 texel, slivers
   unchecked); the layers' RGB one value; the pass drawn as one rectangle over the layers' common box (stacked within
   10 % as fbl_parse's). The picture differs only in the sliver pixels (off the shown rows) and by the merged pass's own
   approximations (--fblean 3: half-resolution taps, <= 3 groups) */
int ff12_fxg = 1;                                    /* --fxg N (FXG lane switches; default 0) */
static int fbl_parse_box(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n)
{
    const Vtx *q = (const Vtx *)v;
    int nv = idx ? (int)(vbytes / sizeof(Vtx)) : n;
    if (n % 3 || n < 6 || n > 3 * FBL_T * FBL_L) return 0;
    if (d->beq != BE_ADD || d->bsrc != BF_SRC_ALPHA || d->bdst != BF_INV_SRC_ALPHA || d->mode[0] != 0.0f ||
        (d->mode[1] > 0.5f && d->toff[2] >= 0.0f) || d->atest[0] != 0.0f || d->fog || d->palon != 0.0f ||
        (d->cmask & 7) != 7) return 0;
    const int fst = d->mode[2] > 0.5f;
    const float at = d->mode[1] > 0.5f ? (-d->toff[2] - 1.0f) / 128.0f : 1.0f;
    const int T = n / 3;
    int L = 0, lt0[FBL_L + 1], big[FBL_L];
    float bigA[FBL_L], sumA[FBL_L], A[FBL_L], bx0[FBL_L], by0[FBL_L], bx1[FBL_L], by1[FBL_L];
    const Vtx *c0 = NULL;
    for (int t = 0; t < T; t++) {
        const Vtx *p[3];
        for (int c = 0; c < 3; c++) {
            int i = idx ? idx[3 * t + c] : 3 * t + c;
            if (i >= nv) return 0;
            p[c] = &q[i];
            if (!fst && !(p[c]->q > 0.0f)) return 0;
            if (!c0) c0 = p[c];
            for (int k = 0; k < 3; k++) if (abs((int)p[c]->c[k] - (int)c0->c[k]) > 2) return 0;   /* (RGB one value) */
        }
        if (p[1]->c[3] != p[0]->c[3] || p[2]->c[3] != p[0]->c[3]) return 0;   /* (alpha one value a layer) */
        int same = 0;
        if (L && p[0]->c[3] == (uint8_t)A[L - 1])
            for (int u = lt0[L - 1]; u < t && !same; u++)
                for (int c = 0; c < 3 && !same; c++) {
                    const Vtx *w = &q[idx ? idx[3 * u + c] : 3 * u + c];
                    for (int k = 0; k < 3; k++) if (w->x == p[k]->x && w->y == p[k]->y) { same = 1; break; }
                }
        float ar = 0.5f * fabsf((p[1]->x - p[0]->x) * (p[2]->y - p[0]->y) - (p[2]->x - p[0]->x) * (p[1]->y - p[0]->y));
        if (same) {                                /* (a layer's triangles tile its box: one that would overlap them - the
                                                      next layer with the same alpha and a shared corner - starts one) */
            float x0 = bx0[L - 1], y0 = by0[L - 1], x1 = bx1[L - 1], y1 = by1[L - 1];
            for (int c = 0; c < 3; c++) {
                if (p[c]->x < x0) x0 = p[c]->x;
                if (p[c]->x > x1) x1 = p[c]->x;
                if (p[c]->y < y0) y0 = p[c]->y;
                if (p[c]->y > y1) y1 = p[c]->y;
            }
            if (sumA[L - 1] + ar > 1.02f * (x1 - x0) * (y1 - y0) + 4.0f) same = 0;
        }
        if (!same) {
            if (L == FBL_L) return 0;
            lt0[L] = t; A[L] = p[0]->c[3]; big[L] = t; bigA[L] = -1.0f; sumA[L] = 0.0f;
            bx0[L] = by0[L] = 1e9f; bx1[L] = by1[L] = -1e9f;
            L++;
        }
        sumA[L - 1] += ar;
        if (ar > bigA[L - 1]) { bigA[L - 1] = ar; big[L - 1] = t; }
        for (int c = 0; c < 3; c++) {
            if (p[c]->x < bx0[L - 1]) bx0[L - 1] = p[c]->x;
            if (p[c]->x > bx1[L - 1]) bx1[L - 1] = p[c]->x;
            if (p[c]->y < by0[L - 1]) by0[L - 1] = p[c]->y;
            if (p[c]->y > by1[L - 1]) by1[L - 1] = p[c]->y;
        }
    }
    lt0[L] = T;
    if (L > 8 && fbl_mode_want != 3) return 0;
    float m[FBL_L][4];
    float u0 = -1e9f, v0 = -1e9f, u1 = 1e9f, v1 = 1e9f, gw = 0.0f, gh = 0.0f;
    for (int l = 0; l < L; l++) {
        const Vtx *p[3];
        float X[3], Y[3];
        for (int c = 0; c < 3; c++) {
            p[c] = &q[idx ? idx[3 * big[l] + c] : 3 * big[l] + c];
            if (fst) { X[c] = p[c]->s + d->toff[0]; Y[c] = p[c]->t + d->toff[1]; }
            else { X[c] = p[c]->s / p[c]->q * d->tsize[0] + d->toff[0]; Y[c] = p[c]->t / p[c]->q * d->tsize[1] + d->toff[1]; }
        }
        int a = 0, b = 1, e = 0, f = 1;
        for (int c = 0; c < 3; c++) for (int k = c + 1; k < 3; k++) {
            if (fabsf(p[k]->x - p[c]->x) > fabsf(p[b]->x - p[a]->x)) { a = c; b = k; }
            if (fabsf(p[k]->y - p[c]->y) > fabsf(p[f]->y - p[e]->y)) { e = c; f = k; }
        }
        if (fabsf(p[b]->x - p[a]->x) < 0.25f * (float)r->w || fabsf(p[f]->y - p[e]->y) < 0.25f * (float)r->h) return 0;
        float ax = (X[b] - X[a]) / (p[b]->x - p[a]->x), bxx = X[a] - ax * p[a]->x;
        float ay = (Y[f] - Y[e]) / (p[f]->y - p[e]->y), byy = Y[e] - ay * p[e]->y;
        m[l][0] = ax; m[l][1] = ay; m[l][2] = bxx; m[l][3] = byy;
        for (int t = lt0[l]; t < lt0[l + 1]; t++) {   /* (the layer's other big triangles on the same map) */
            const Vtx *g[3];
            float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
            for (int c = 0; c < 3; c++) {
                g[c] = &q[idx ? idx[3 * t + c] : 3 * t + c];
                if (g[c]->x < x0) x0 = g[c]->x;
                if (g[c]->x > x1) x1 = g[c]->x;
                if (g[c]->y < y0) y0 = g[c]->y;
                if (g[c]->y > y1) y1 = g[c]->y;
            }
            if (x1 - x0 < 3.0f || y1 - y0 < 3.0f) continue;   /* (a sliver) */
            for (int c = 0; c < 3; c++) {
                float Xc, Yc;
                if (fst) { Xc = g[c]->s + d->toff[0]; Yc = g[c]->t + d->toff[1]; }
                else { Xc = g[c]->s / g[c]->q * d->tsize[0] + d->toff[0]; Yc = g[c]->t / g[c]->q * d->tsize[1] + d->toff[1]; }
                if (fabsf(ax * g[c]->x + bxx - Xc) > 0.3f || fabsf(ay * g[c]->y + byy - Yc) > 0.3f) return 0;
            }
        }
        float w = bx1[l] - bx0[l], h = by1[l] - by0[l];
        if (w > gw) gw = w;
        if (h > gh) gh = h;
        if (bx0[l] > u0) u0 = bx0[l];              /* (the common box: the layers' intersection) */
        if (by0[l] > v0) v0 = by0[l];
        if (bx1[l] < u1) u1 = bx1[l];
        if (by1[l] < v1) v1 = by1[l];
    }
    for (int l = 0; l < L; l++)
        if (bx1[l] - bx0[l] < 0.9f * gw || by1[l] - by0[l] < 0.9f * gh) return 0;
    if ((u1 - u0) * (v1 - v0) <= 0.25f * (float)r->w * (float)r->h) return 0;
    const Vtx *pc = c0;
    const float cx[6] = {u0, u1, u0, u1, u1, u0}, cy[6] = {v0, v0, v1, v0, v1, v1};
    for (int k = 0; k < 6; k++) {
        Vtx o = *pc;
        o.x = cx[k]; o.y = cy[k];
        o.c[3] = 255;
        o.s = o.x; o.t = o.y; o.q = 1.0f; o.w = 1.0f;
        fbl_q[k] = o;
    }
    for (int l = 0; l < L; l++) {
        float *k = &fbl_k[4 * (l + 1)], *cc = &fbl_c[4 * l];
        k[0] = m[l][0] / d->tsize[2]; k[1] = m[l][1] / d->tsize[3]; k[2] = m[l][2] / d->tsize[2]; k[3] = m[l][3] / d->tsize[3];
        cc[0] = cc[1] = cc[2] = 1.0f;
        float a = A[l] / 128.0f * at;
        cc[3] = a > 1.0f ? 1.0f : a;
    }
    fbl_k[0] = 1.0f / (float)r->w; fbl_k[1] = 1.0f / (float)r->h; fbl_k[2] = 0.0f; fbl_k[3] = 0.0f;
    fbl_nl = L;
    fbl_nv = 6;
    cnt_fblm[7]++;
    return 1;
}
/* --fbldbg N (FXG, DEBUG): the first N class draws fbl_parse refuses, logged with the reason and every vertex (FBLDBG
   lines), for an offline look at why they do not merge */
int ff12_fbldbg;
static void fbl_dump(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n)
{
    uint64_t c0[8];                                /* (the real parse runs after this one: counts restored) */
    memcpy(c0, cnt_fblm, sizeof c0);
    int ok = fbl_parse(d, r, v, vbytes, idx, n), why = 0;
    for (int k = 1; k < 8; k++) if (cnt_fblm[k] != c0[k]) why = k;
    memcpy(cnt_fblm, c0, sizeof c0);
    static int nok;
    if (ok && nok >= 8) return;                    /* (the first 8 merged ones: the header only, why 0) */
    if (ok) nok++;
    else ff12_fbldbg--;
    const Vtx *q = (const Vtx *)v;
    int nv = idx ? (int)(vbytes / sizeof(Vtx)) : n;
    LOG("FBLDBG f%llu why %d target %dx%d n %d nv %d idx %d mode %.0f %.0f %.0f %.0f toff %.2f %.2f %.0f %.0f tsize %.0f %.0f %.0f %.0f "
        "blend %d/%d/%d zb %d depth %d ms %d srt %d\n", (unsigned long long)hle_frame, why, r->w, r->h, n, nv, idx != NULL, (double)d->mode[0],
        (double)d->mode[1], (double)d->mode[2], (double)d->mode[3], (double)d->toff[0], (double)d->toff[1], (double)d->toff[2],
        (double)d->toff[3], (double)d->tsize[0], (double)d->tsize[1], (double)d->tsize[2], (double)d->tsize[3], d->beq, d->bsrc,
        d->bdst, d->zb != NULL, d->depth, s_ms, srt == r);
    if (ok) return;
    if (idx) {
        char b[512], *o = b;
        for (int i = 0; i < n && i < 96 && o < b + sizeof b - 8; i++) o += sprintf(o, " %u", (unsigned)idx[i]);
        LOG("FBLDBG idx%s\n", b);
    }
    for (int i = 0; i < nv && i < 64; i++)
        LOG("FBLDBG v%d %.4f %.4f %.6f c %d %d %d %d st %.6f %.6f q %.6f w %.4f\n", i, (double)q[i].x, (double)q[i].y,
            (double)q[i].z, q[i].c[0], q[i].c[1], q[i].c[2], q[i].c[3], (double)q[i].s, (double)q[i].t, (double)q[i].q,
            (double)q[i].w);
}
/* --fblean 2: the target at half resolution (point samples: texel 2i + 1 of each pair; one kept, bounded) */
static BeRt *fbl_half, *fbl_hk[2];                 /* (the copy in use; kept per target size, two sizes: a target of another
                                                      size in turn must not free and allocate one per draw) */
static BeRt *fbl_half_copy(BeRt *r)
{
    if (gq_n) gq_flush(6);                         /* (--gp4) */
    if (srt == r && s_ms) cpd_brk = r;            /* (--cpdbg 1) */
    int w = r->w / 2, h = r->h / 2, k = 0;
    if (fbl_hk[0] && (fbl_hk[0]->w != w || fbl_hk[0]->h != h)) k = 1;
    if (k && fbl_hk[1] && (fbl_hk[1]->w != w || fbl_hk[1]->h != h)) {   /* (a third size: the older slot replaced) */
        be_rt_free(fbl_hk[1]); fbl_hk[1] = NULL;
    }
    if (!fbl_hk[k]) fbl_hk[k] = be_rt_new(w, h);
    fbl_half = fbl_hk[k];
    if (!fbl_half) return NULL;
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = fbl_half; d.tex_rt = r; d.cmask = 15; d.sw = w; d.sh = h;
    d.tsize[0] = d.tsize[2] = (float)r->w; d.tsize[1] = d.tsize[3] = (float)r->h;
    d.toff[2] = 128.0f; d.toff[3] = 1.0f;
    d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;
    d.afix = -1.0f;
    float W = (float)w, H = (float)h, S = (float)r->w, T = (float)r->h;
    Vtx q[6] = {{0, 0, 0, {255, 255, 255, 128}, 0, 0, 1, 1.0f}, {W, 0, 0, {255, 255, 255, 128}, S, 0, 1, 1.0f},
                {0, H, 0, {255, 255, 255, 128}, 0, T, 1, 1.0f}, {W, 0, 0, {255, 255, 255, 128}, S, 0, 1, 1.0f},
                {W, H, 0, {255, 255, 255, 128}, S, T, 1, 1.0f}, {0, H, 0, {255, 255, 255, 128}, 0, T, 1, 1.0f}};
    DrSave ds;
    dr_save(&ds);
    gq_int++;                                      /* (--gp4: never queued) */
    be_draw(&d, q, 6);
    gq_int--;
    dr_restore(&ds);
    return srt == fbl_half ? fbl_half : NULL;
}
/* the merged pass's programs, per [mode 1 / 2 / 3][layers 1..FBL_L]: a vertex shader that computes every tap's texture
   coordinate (taps: 1 the pixel itself + L layers; 2 the L layers; 3 at most FBL_G groups of consecutive layers, each
   tap at its middle layer's map, weighted by the group's summed blend weights) as its own varying, so the fragment
   shader's reads are all non-dependent (a coordinate computed in the fragment shader costs ~3x a read: VITA_PERF_FACTS
   s6); the fragment shader: the reads, the blend chain's arithmetic */
#define FBL_G 3
typedef struct {
    int st, T;
    SceGxmProgram *vs, *fs;
    SceGxmVertexProgram *vp;
    SceGxmShaderPatcherId fid;
    const SceGxmProgramParameter *pscale, *pk, *pc;
    int tex;
    SceGxmFragmentProgram *fp[2];
} FblSh;
static FblSh fbl_sh[3][FBL_L];
static int fbl_taps(int mode, int L) { return mode == 1 ? L + 1 : mode == 2 ? L : (L < FBL_G ? L : FBL_G); }
static int fbl_grp(int L, int g) { int K = L < FBL_G ? L : FBL_G; return g * L / K; }   /* (group g's first layer) */
static FblSh *fbl_prog(int mode, int L)              /* (mode < 0: -mode's programs compiled only) */
{
    int cmp = mode < 0;
    if (cmp) mode = -mode;
    FblSh *e = &fbl_sh[mode - 1][L - 1];
    if (!e->st) {
        e->st = -1;
        int T = fbl_taps(mode, L);
        e->T = T;
        static char src[4096];
        char *o = src;
        o += sprintf(o, "void main(float3 a_pos, float4 a_col, float3 a_stq, uniform float2 u_scale, uniform float4 u_k[%d],\n"
                        "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0", T);
        for (int i = 0; i < T; i++) o += sprintf(o, ", float2 out v_t%d : TEXCOORD%d", i, i + 1);
        o += sprintf(o, ") {\n  v_col = a_col;\n");
        for (int i = 0; i < T; i++) o += sprintf(o, "  v_t%d = a_stq.xy * u_k[%d].xy + u_k[%d].zw;\n", i, i, i);
        o += sprintf(o, "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n}\n");
        e->vs = hle_gxm_compile(src, 0, "GS feedback layers");
        o = src;
        o += sprintf(o, "half4 main(half4 v_col : TEXCOORD0");
        for (int i = 0; i < T; i++) o += sprintf(o, ", float2 v_t%d : TEXCOORD%d", i, i + 1);
        o += sprintf(o, ", uniform sampler2D u_tex, uniform float4 u_c[%d]) : COLOR {\n  half3 s;\n  half a;\n"
                        "  half3 vc = v_col.rgb * 1.9921875;\n", L);
        if (mode == 1) {
            o += sprintf(o, "  s = tex2D(u_tex, v_t0).rgb;\n");
            for (int l = 0; l < L; l++)
                o += sprintf(o, "  a = (half)u_c[%d].a * v_col.a;\n  s = lerp(s, tex2D(u_tex, v_t%d).rgb * vc, a);\n", l, l + 1);
            o += sprintf(o, "  return half4(s, a);\n}\n");
        } else if (mode == 2) {
            o += sprintf(o, "  half p = 1.0;\n  s = half3(0.0, 0.0, 0.0);\n");
            for (int l = 0; l < L; l++)
                o += sprintf(o, "  a = (half)u_c[%d].a * v_col.a;\n  s = lerp(s, tex2D(u_tex, v_t%d).rgb * vc, a);\n"
                                "  p = p * (1.0 - a);\n", l, l);
            o += sprintf(o, "  return half4(s, p);\n}\n");
        } else {                                   /* (3: the weights from the last layer down: w_l = a_l x the product
                                                      of (1 - a) above it; a group's weight their sum) */
            int K = T;
            o += sprintf(o, "  half p = 1.0;\n  half g[%d];\n", K);
            for (int k = 0; k < K; k++) o += sprintf(o, "  g[%d] = 0.0;\n", k);
            for (int l = L - 1; l >= 0; l--) {
                int k = K - 1;
                while (k > 0 && fbl_grp(L, k) > l) k--;
                o += sprintf(o, "  a = (half)u_c[%d].a * v_col.a;\n  g[%d] += a * p;\n  p = p * (1.0 - a);\n", l, k);
            }
            o += sprintf(o, "  s = half3(0.0, 0.0, 0.0);\n");
            for (int k = 0; k < K; k++) o += sprintf(o, "  s += tex2D(u_tex, v_t%d).rgb * g[%d];\n", k, k);
            o += sprintf(o, "  return half4(s * vc, p);\n}\n");
        }
        e->fs = hle_gxm_compile(src, 1, "GS feedback layers");
        SceGxmShaderPatcherId vid = e->vs ? hle_gxm_register(e->vs) : 0;
        e->fid = e->fs ? hle_gxm_register(e->fs) : 0;
        if (vid && e->fid) {
            SceGxmVertexAttribute aa[3];
            memset(aa, 0, sizeof aa);
            const char *an_[3] = {"a_pos", "a_col", "a_stq"};
            uint16_t aoff[3] = {0, 12, 16};
            uint8_t afmt[3] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32};
            uint8_t acnt[3] = {3, 4, 3};
            int na = 0;
            for (int i = 0; i < 3; i++) {
                const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(e->vs, an_[i]);
                if (!q) continue;
                aa[na].offset = aoff[i]; aa[na].format = afmt[i]; aa[na].componentCount = acnt[i];
                aa[na].regIndex = (uint16_t)sceGxmProgramParameterGetResourceIndex(q);
                na++;
            }
            SceGxmVertexStream ast = {sizeof(Vtx), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
            if (sceGxmShaderPatcherCreateVertexProgram(hle_gxm_patcher, vid, aa, (unsigned)na, &ast, 1, &e->vp) < 0) e->vp = NULL;
            e->pscale = sceGxmProgramFindParameterByName(e->vs, "u_scale");
            e->pk = sceGxmProgramFindParameterByName(e->vs, "u_k");
            e->pc = sceGxmProgramFindParameterByName(e->fs, "u_c");
            const SceGxmProgramParameter *t = sceGxmProgramFindParameterByName(e->fs, "u_tex");
            e->tex = t ? (int)sceGxmProgramParameterGetResourceIndex(t) : -1;
            if (e->vp && e->pscale && e->pk && e->pc && e->tex >= 0) e->st = 1;
        }
        LOG("GPU --fblean %d: layer shaders (%d layers, %d taps) %s\n", mode, L, T, e->st > 0 ? "ready" : "FAILED (drawn as before)");
    }
    if (e->st < 0 || cmp) return NULL;
    if (!e->fp[s_ms]) {
        SceGxmBlendInfo bl;
        memset(&bl, 0, sizeof bl);
        if (mode == 1) {
            bl.colorMask = SCE_GXM_COLOR_MASK_ALL;
            bl.colorFunc = bl.alphaFunc = SCE_GXM_BLEND_FUNC_NONE;
            bl.colorSrc = bl.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
            bl.colorDst = bl.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
        } else {
            bl.colorMask = SCE_GXM_COLOR_MASK_R | SCE_GXM_COLOR_MASK_G | SCE_GXM_COLOR_MASK_B;
            bl.colorFunc = bl.alphaFunc = SCE_GXM_BLEND_FUNC_ADD;
            bl.colorSrc = SCE_GXM_BLEND_FACTOR_ONE; bl.colorDst = SCE_GXM_BLEND_FACTOR_SRC_ALPHA;
            bl.alphaSrc = SCE_GXM_BLEND_FACTOR_ZERO; bl.alphaDst = SCE_GXM_BLEND_FACTOR_ONE;
        }
        SceGxmFragmentProgram *fp = NULL;
        int er = sceGxmShaderPatcherCreateFragmentProgram(hle_gxm_patcher, e->fid, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
                                                          s_ms ? ms_mode() : SCE_GXM_MULTISAMPLE_NONE, &bl, e->vs, &fp);
        if (er < 0) { LOG("GPU --fblean: fragment program refused: %08x\n", (unsigned)er); e->st = -1; return NULL; }
        e->fp[s_ms] = fp;
    }
    return e;
}
void ff12_fbl_precompile(int mode)
{
    for (int L = 1; L <= FBL_L; L++) {
        if (mode == 3 || L <= 8) (void)fbl_prog(-mode, L);
        if (mode >= 2 && L <= 8) (void)fbl_prog(-1, L);   /* (2 / 3 fall back to 1 when the half copy is not made) */
    }
}

/* --npart 1024 (ff12_gpu.c be_np_hint): the native draw now is unit 7bae's frame-sampling C calls of one class, classified
   on the VIF1 side by fxfb_src / tss_src's box rules call by call (ff12_vflush.c np_cls) - drawn here as the GS path draws
   those calls: class 1 samples the previous present's frame (--fxfb 1's / --tsself 2's source, with their state tests),
   both classes count their calls towards --dread's burst, and class 2 reads the target's pixel in --dread's 1x presents */
static uint32_t np_hc, np_hn;
static uint64_t cnt_np2[8];                         /* class-1 draws, given the previous frame; class-2 draws, read the pixel;
                                                      calls counted for --dread; self copies taken by tagged draws */
void be_np_hint(uint32_t cls, uint32_t calls) { np_hc = cls; np_hn = calls; }
static uint64_t cnt_scopies;                       /* (self_copy: exact copies made) */
void np2_cen(void)                                 /* (--dreadcen F, lane NPART2: per present from F, 400 lines: the run's totals of
                                                      the self-sampling decisions - diff two runs' lines to see the window's) */
{
    static int nl;
    if (nl >= 400) return;
    nl++;
    LOG("NP2CEN f%llu: fxfb caught %llu (state %llu, no prev %llu, large %llu, outside %llu); tsself class %llu prev %llu; dread class %llu "
        "pixel %llu copied 1x %llu 4x %llu; self copies %llu (gpu %llu); npart1024 c1 %llu prev %llu c2 %llu pixel %llu calls %llu copies %llu; %s\n",
        (unsigned long long)hle_frame, (unsigned long long)cnt_fxfb[0], (unsigned long long)cnt_fxfb[1], (unsigned long long)cnt_fxfb[2],
        (unsigned long long)cnt_fxfb[3], (unsigned long long)cnt_fxfb[4], (unsigned long long)cnt_tss[0], (unsigned long long)cnt_tss[2],
        (unsigned long long)cnt_dr[2], (unsigned long long)cnt_dr[3], (unsigned long long)cnt_dr[5], (unsigned long long)cnt_dr[6],
        (unsigned long long)cnt_scopies, (unsigned long long)cnt_selfgpu, (unsigned long long)cnt_np2[0], (unsigned long long)cnt_np2[1],
        (unsigned long long)cnt_np2[2], (unsigned long long)cnt_np2[3], (unsigned long long)cnt_np2[4], (unsigned long long)cnt_np2[5],
        mz_on ? "4x" : "1x");
}
extern int ff12_gpu_scshare;                       /* (ff12_gpu.c) */
int ff12_du2test;                                  /* --du2test N (debug, pack_main.c; default 0) */
static uint64_t cnt_scshare;                       /* --scshare: copies not made (the frame's copy taken) */
static BeRt *self_copy(BeRt *r)
{
    static BeRt *scratch;
    if (scratch && (scratch->w != r->w || scratch->h != r->h)) { be_rt_free(scratch); scratch = NULL; sc_ep = 0; }
    if (!scratch) { scratch = be_rt_new(r->w, r->h); sc_ep = 0; }
    if (!scratch) return NULL;
    if (sq_flushing && sc_ep == sc_epoch && sc_of == r) { cnt_scshare++; return scratch; }   /* (--scshare 2's queue) */
    if (tss_blind) {                               /* (--tsself 1: the epoch's copy, whatever was drawn since; 4: none) */
        const int b = tss_blind;
        tss_blind = 0;
        if (b == 2) return scratch;
        if (sc_ep == sc_epoch && sc_of == r) { cnt_tss[1]++; return scratch; }
        cnt_tss[4]++;
    }
    if (ff12_gpu_scshare && sc_ep == sc_epoch && sc_of == r && sc_smp_ok &&
        (sc_dirty[2] <= sc_dirty[0] || sc_smp[2] <= sc_dirty[0] || sc_smp[0] >= sc_dirty[2] || sc_smp[3] <= sc_dirty[1] ||
         sc_smp[1] >= sc_dirty[3])) { cnt_scshare++; return scratch; }
    cnt_scopies++;
    if (gq_n) gq_flush(6);                         /* (--gp4: the copy below is a break of its own - the queue first) */
    if (srt == r && s_ms) cpd_brk = r;            /* (--cpdbg 1) */
    sc_ep = 0;
    sc_dirty[0] = sc_dirty[1] = 1e9f; sc_dirty[2] = sc_dirty[3] = -1e9f;   /* (the copy below: nothing drawn since) */
    if (ff12_gpu_selfcopy) {                       /* --selfcopy 1: drawn by the GPU in order, no wait */
        BeDraw d;
        memset(&d, 0, sizeof d);
        d.rt = scratch; d.tex_rt = r; d.cmask = 15; d.sw = r->w; d.sh = r->h;
        d.tsize[0] = d.tsize[2] = (float)r->w; d.tsize[1] = d.tsize[3] = (float)r->h;
        d.toff[2] = 128.0f; d.toff[3] = 1.0f;      /* the target's alpha: / 128 in, * 128 out (the stored value kept) */
        d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;   /* DECAL + alpha, texel coords, clamp */
        d.afix = -1.0f;
        float W = (float)r->w, H = (float)r->h;
        Vtx q[6] = {{0, 0, 0, {255, 255, 255, 128}, 0, 0, 1, 1.0f}, {W, 0, 0, {255, 255, 255, 128}, W, 0, 1, 1.0f},
                    {0, H, 0, {255, 255, 255, 128}, 0, H, 1, 1.0f}, {W, 0, 0, {255, 255, 255, 128}, W, 0, 1, 1.0f},
                    {W, H, 0, {255, 255, 255, 128}, W, H, 1, 1.0f}, {0, H, 0, {255, 255, 255, 128}, 0, H, 1, 1.0f}};
        DrSave ds;                                 /* (the caller's batch state - a character, mode-2, static or lit
                                                      draw: not this one; du2 alone left dr_char set: du2fix) */
        if (ff12_du2test & 2) { ds.u2 = du2; du2 = NULL; }   /* (--du2test 2, debug: the old save, du2 only) */
        else dr_save(&ds);
        gp_insc = 1; gq_int++;                     /* (GP4 census; --gp4: never queued) */
        be_draw(&d, q, 6);                         /* (r's scene ends: a switch) */
        gp_insc = 0; gq_int--;
        if (ff12_du2test & 2) du2 = ds.u2;
        else dr_restore(&ds);
        if (srt == scratch) { cnt_selfgpu++; sc_ep = sc_epoch; sc_of = r; return scratch; }
    }
    finish(FW_SELF);
    int e = sceGxmTransferCopy((uint32_t)r->w, (uint32_t)r->h, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
                               SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, r->mem, 0, 0, r->w * 4,
                               SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, scratch->mem, 0, 0,
                               r->w * 4, NULL, 0, NULL);
    if (e < 0) memcpy(scratch->mem, r->mem, (size_t)r->w * r->h * 4);
    else sceGxmTransferFinish();
    sc_ep = sc_epoch; sc_of = r;
    return scratch;
}

/* n bytes of a ring (take 0: only room for them, the ring's top unchanged: ring_v's batch room) */
static void *ring_get(Ring *g, size_t n, int take)
{
    n = ALIGN(n, 16);
    if (n > ACHUNK - arena_lo) return NULL;        /* more than a chunk holds */
    if (g->top + n > (size_t)(g->cur + 1) * ACHUNK) {
        int k = g->c0 + (g->cur - g->c0 + 1) % g->nc;
        if (busy(chunk_ep[k])) finish(FW_ARENA);
        g->cur = k;
        g->top = k ? (size_t)k * ACHUNK : arena_lo;
        reclaim();
    }
    void *p = arena + g->top;
    if (take) {
        g->top += n;
        chunk_ep[g->cur] = ep_cur;
    }
    return p;
}
static void *arena_get(size_t n) { return ring_get(&ring_g, n, 1); }

/* a batch's vertices in place (ff12_gpu_be.h): room at ring_v's top, kept at the draw as far as it is used */
static uint8_t *bm_room;
static size_t bm_size;
static uint64_t cnt_bm, cnt_bm_copy;
void *be_batch_mem(size_t bytes)
{
    bm_room = ring_get(&ring_v, bytes, 0);
    bm_size = bm_room ? bytes : 0;
    return bm_room;
}
/* arena memory a draw of the open scene reads */
static void arena_use(const void *p)
{
    const uint8_t *q = p;
    if (q >= arena + arena_lo && q < arena + ARENA_SIZE) chunk_ep[(q - arena) / ACHUNK] = ep_cur;
}

#define UW(buf, o, src, n) memcpy((float *)(buf) + (o), (src), (size_t)(n) * 4)
static void lit_uw(void *vb, const float *sc, const BeNative *u)   /* --envgpu: the lit program's uniforms (offsets) */
{
    const BeLit *l = dr_lk;
    UW(vb, vo_l[0], sc, 2);
    for (int i = 0; i < 4; i++) UW(vb, vo_l[1 + i], u->m + 4 * i, 4);
    UW(vb, vo_l[5], u->cs, 4);
    UW(vb, vo_l[6], u->par, 4);
    UW(vb, vo_l[7], u->xf, 4);
    UW(vb, vo_l[8], u->fog, 4);
    for (int i = 0; i < 3; i++) UW(vb, vo_l[9 + i], l->n[i], 4);
    for (int i = 0; i < 4; i++) UW(vb, vo_l[12 + i], l->l[i], 4);
    UW(vb, vo_l[16], l->lp, 4);
}
static void wat_uw(void *vb, const float *sc, const BeNative *u)   /* --wgpu: the water program's uniforms (offsets) */
{
    const int16_t *o = dr_wsub ? vo_w2 : vo_w;     /* (--wg2 1: vs_water2's, and the sub-draw's grid sums) */
    UW(vb, o[0], sc, 2);
    for (int i = 0; i < 4; i++) UW(vb, o[1 + i], u->m + 4 * i, 4);
    UW(vb, o[5], u->xf, 4);
    UW(vb, o[6], dr_w->wc, 4);
    for (int i = 0; i < 4; i++) UW(vb, o[7 + i], dr_w->w[1 + i], 4);
    if (dr_wsub) UW(vb, o[11], dr_wsub->g, 4 * (dr_wsub->rows > dr_wsub->cols ? dr_wsub->rows : dr_wsub->cols));
}
static void s7_uw(void *vb, const float *sc, const BeNative *u)   /* --sv7: the sub-draw's uniforms (offsets) */
{
    const BeS7Sub *b = dr_s7sub;
    UW(vb, vo_s7[0], sc, 2);
    for (int i = 0; i < 4; i++) UW(vb, vo_s7[1 + i], b->m + 4 * i, 4);
    UW(vb, vo_s7[5], b->cs, 4);
    UW(vb, vo_s7[6], b->par, 4);
    UW(vb, vo_s7[7], b->box, 4);
    UW(vb, vo_s7[8], u->xf, 4);
}
static void s7_us(void *vb, const float *sc, const BeNative *u)   /* (the same by name) */
{
    const BeS7Sub *b = dr_s7sub;
    sceGxmSetUniformDataF(vb, ps7_q[0], 0, 2, sc);
    for (int i = 0; i < 4; i++) sceGxmSetUniformDataF(vb, ps7_q[1 + i], 0, 4, b->m + 4 * i);
    sceGxmSetUniformDataF(vb, ps7_q[5], 0, 4, b->cs);
    sceGxmSetUniformDataF(vb, ps7_q[6], 0, 4, b->par);
    sceGxmSetUniformDataF(vb, ps7_q[7], 0, 4, b->box);
    sceGxmSetUniformDataF(vb, ps7_q[8], 0, 4, u->xf);
}
static void wat_us(void *vb, const float *sc, const BeNative *u)   /* (the same by name) */
{
    const SceGxmProgramParameter *const *q = dr_wsub ? pw2_q : pw_q;
    sceGxmSetUniformDataF(vb, q[0], 0, 2, sc);
    for (int i = 0; i < 4; i++) sceGxmSetUniformDataF(vb, q[1 + i], 0, 4, u->m + 4 * i);
    sceGxmSetUniformDataF(vb, q[5], 0, 4, u->xf);
    sceGxmSetUniformDataF(vb, q[6], 0, 4, dr_w->wc);
    for (int i = 0; i < 4; i++) sceGxmSetUniformDataF(vb, q[7 + i], 0, 4, dr_w->w[1 + i]);
    if (dr_wsub) sceGxmSetUniformDataF(vb, q[11], 0, (unsigned)(4 * (dr_wsub->rows > dr_wsub->cols ? dr_wsub->rows : dr_wsub->cols)), &dr_wsub->g[0][0]);
}
static void lit_us(void *vb, const float *sc, const BeNative *u)   /* (the same by name) */
{
    const BeLit *l = dr_lk;
    sceGxmSetUniformDataF(vb, pl_q[0], 0, 2, sc);
    for (int i = 0; i < 4; i++) sceGxmSetUniformDataF(vb, pl_q[1 + i], 0, 4, u->m + 4 * i);
    sceGxmSetUniformDataF(vb, pl_q[5], 0, 4, u->cs);
    sceGxmSetUniformDataF(vb, pl_q[6], 0, 4, u->par);
    sceGxmSetUniformDataF(vb, pl_q[7], 0, 4, u->xf);
    sceGxmSetUniformDataF(vb, pl_q[8], 0, 4, u->fog);
    for (int i = 0; i < 3; i++) sceGxmSetUniformDataF(vb, pl_q[9 + i], 0, 4, l->n[i]);
    for (int i = 0; i < 4; i++) sceGxmSetUniformDataF(vb, pl_q[12 + i], 0, 4, l->l[i]);
    sceGxmSetUniformDataF(vb, pl_q[16], 0, 4, l->lp);
}
static void set_uniforms_fast(const BeDraw *d, const float *atest, const Fs *f, const BeNative *u)
{
    void *vb, *fb;
    uint64_t bt = bx_t0();
    float sc[2];
    if (b2b_uni & 4) {                             /* (--buni 4: 2 / w, 2 / h computed once per target size) */
        static int sw_ = -1, sh_ = -1; static float s2[2];
        if (d->rt->w != sw_ || d->rt->h != sh_) { s2[0] = 2.0f / (float)d->rt->w; s2[1] = 2.0f / (float)d->rt->h; sw_ = d->rt->w; sh_ = d->rt->h; }
        sc[0] = s2[0]; sc[1] = s2[1];
    } else { sc[0] = 2.0f / (float)d->rt->w; sc[1] = 2.0f / (float)d->rt->h; }
    const int bv = (b2b_uni & 1) && !dr_lit && !dr_char && !du2 && !dr_w && !dr_s7sub;   /* (a scale-only or native program's block) */
    if (bv && bu_v.ok && bu_v.vp == vp_cur && bu_vseq - bu_v.seq < BU_AGE && bu_v.isu == (u != NULL) &&
        bu_v.sc[0] == sc[0] && bu_v.sc[1] == sc[1] && (!u || !memcmp(u, &bu_v.u, sizeof *u))) {
        sceGxmSetVertexDefaultUniformBuffer(CTX, bu_v.vb);
        cnt_b2b[4]++;
        goto vdone;
    }
    sceGxmReserveVertexDefaultUniformBuffer(CTX, &vb);
    bu_vseq++;
    bx_add(2, bt);
    if (bv) { cnt_b2b[5]++; bu_v.vb = vb; bu_v.vp = vp_cur; bu_v.sc[0] = sc[0]; bu_v.sc[1] = sc[1]; bu_v.isu = u != NULL;
              if (u) bu_v.u = *u; bu_v.seq = bu_vseq; bu_v.ok = 1; }
    else if (b2b_uni & 1) bu_v.ok = 0;
    if (dr_fu && u) UW(vb, vo_fu, sc, 2);          /* (--mflush 16) */
    else if (dr_s7sub && u) s7_uw(vb, sc, u);      /* (--sv7) */
    else if (dr_w && u) wat_uw(vb, sc, u);         /* (--wgpu) */
    else if (dr_lit && u) lit_uw(vb, sc, u);       /* (--envgpu) */
    else if (dr_char) {                            /* --cchar: the batch's mode-2 uniforms, the sub-draw's skin, palette */
        const int16_t *o = vo_c[dr_char - 1];
        UW(vb, o[0], sc, 2);
        for (int i = 0; i < 4; i++) UW(vb, o[1 + i], du2->m + 4 * i, 4);
        for (int i = 0; i < 6; i++) UW(vb, o[5 + i], du2->l + 4 * i, 4);
        for (int i = 0; i < 7; i++) UW(vb, o[11 + i], du2->k + 4 * i, 4);
        UW(vb, o[18], du2->par, 4);
        UW(vb, o[19], du2->xf, 4);
        UW(vb, o[20], dr_sub->skin, 4);
        UW(vb, o[21], du2->env, 4);
        if (dr_char == 1) UW(vb, o[22], dr_sub->clip, 4);
        UW(vb, vo_cpal[dr_char - 1], dr_sub->pal, 16 * dr_sub->nmat);
    } else if (du2) {
        UW(vb, vo_2[0], sc, 2);
        for (int i = 0; i < 4; i++) UW(vb, vo_2[1 + i], du2->m + 4 * i, 4);
        for (int i = 0; i < 6; i++) UW(vb, vo_2[5 + i], du2->l + 4 * i, 4);
        for (int i = 0; i < 7; i++) UW(vb, vo_2[11 + i], du2->k + 4 * i, 4);
        UW(vb, vo_2[18], du2->par, 4);
        UW(vb, vo_2[19], du2->xf, 4);
    } else if (u) {
        UW(vb, vo_n[0], sc, 2);
        for (int i = 0; i < 4; i++) UW(vb, vo_n[1 + i], u->m + 4 * i, 4);
        UW(vb, vo_n[5], u->cs, 4);
        UW(vb, vo_n[6], u->par, 4);
        UW(vb, vo_n[7], u->xf, 4);
        UW(vb, vo_n[8], u->fog, 4);
    } else UW(vb, dr_gf ? vo_gf : dr_ra ? vo_ra : dr_rv ? vo_r : dr_atl ? vo_a : vo_scale, sc, 2);
vdone:
    bt = bx_t0();
    if (b2b_uni & 2) {                             /* (--buni 2: the fragment block reused when its values are the same) */
        BuFragV cv;
        memcpy(cv.tsize, d->tsize, 16); memcpy(cv.toff, d->toff, 16); memcpy(cv.mode, d->mode, 16);
        memcpy(cv.clamp, d->clampr, 16); memcpy(cv.atest, atest, 16); cv.afix = d->afix; cv.palon = d->palon;
        memcpy(cv.fogc, d->fogc, 16);
        cv.s[0] = (float)d->sx; cv.s[1] = (float)d->sy; cv.s[2] = (float)(d->sx + d->sw); cv.s[3] = (float)(d->sy + d->sh);
        if (d->sx <= 0 && d->sy <= 0 && d->sx + d->sw >= d->rt->w && d->sy + d->sh >= d->rt->h) cv.s[0] = -1.0f;   /* all */
        if (bu_f.ok && bu_f.f == f && bu_fseq - bu_f.seq < BU_AGE && !memcmp(&cv, &bu_f.v, sizeof cv)) {
            sceGxmSetFragmentDefaultUniformBuffer(CTX, bu_f.fb);
            cnt_b2b[6]++;
            bx_add(2, bt);
            return;
        }
        sceGxmReserveFragmentDefaultUniformBuffer(CTX, &fb);
        bu_fseq++;
        bx_add(2, bt);
        cnt_b2b[7]++;
        bu_f.fb = fb; bu_f.f = f; bu_f.v = cv; bu_f.seq = bu_fseq; bu_f.ok = 1;
    } else {
        sceGxmReserveFragmentDefaultUniformBuffer(CTX, &fb);
        bu_fseq++;
        bx_add(2, bt);
    }
    if (f->o_tsize >= 0) UW(fb, f->o_tsize, d->tsize, 4);
    if (f->o_toff >= 0) UW(fb, f->o_toff, d->toff, 4);
    if (f->o_mode >= 0) UW(fb, f->o_mode, d->mode, 4);
    if (f->o_clamp >= 0) UW(fb, f->o_clamp, d->clampr, 4);
    if (f->o_atest >= 0) UW(fb, f->o_atest, atest, 4);
    if (f->o_afix >= 0) UW(fb, f->o_afix, &d->afix, 1);
    if (f->o_palon >= 0) UW(fb, f->o_palon, &d->palon, 1);
    if (f->o_fogc >= 0) UW(fb, f->o_fogc, d->fogc, 4);   /* (--fog) */
    if (f->o_sc >= 0) {
        float s[4] = {(float)d->sx, (float)d->sy, (float)(d->sx + d->sw), (float)(d->sy + d->sh)};
        if (d->sx <= 0 && d->sy <= 0 && d->sx + d->sw >= d->rt->w && d->sy + d->sh >= d->rt->h) s[0] = -1.0f;   /* all */
        UW(fb, f->o_sc, s, 4);
    }
}
static void set_uniforms(const BeDraw *d, const float *atest, const Fs *f, const BeNative *u)
{
    if (ff12_gpu_gxmcache && f->fast && (dr_fu && u ? vfast_fu : dr_s7sub ? vfast_s7 : dr_w ? (dr_wsub ? vfast_w2 : vfast_w) : dr_lit ? vfast_l : vfast[dr_char ? (dr_char == 2 ? 7 : 5) : du2 ? 2 : u ? 1 : dr_ra ? 6 : dr_rv ? 3 : dr_atl ? 4 : dr_gf ? 8 : 0])) { uf_fast++; set_uniforms_fast(d, atest, f, u); return; }
    uf_slow++;
    void *vb, *fb;
    sceGxmReserveVertexDefaultUniformBuffer(CTX, &vb);
    bu_vseq++; bu_v.ok = bu_f.ok = 0;
    float sc[2] = {2.0f / (float)d->rt->w, 2.0f / (float)d->rt->h};
    if (dr_fu && u) sceGxmSetUniformDataF(vb, pfu_scale, 0, 2, sc);   /* (--mflush 16) */
    else if (dr_s7sub && u) s7_us(vb, sc, u);      /* (--sv7) */
    else if (dr_w && u) wat_us(vb, sc, u);         /* (--wgpu) */
    else if (dr_lit && u) lit_us(vb, sc, u);       /* (--envgpu) */
    else if (dr_char) {                            /* --cchar */
        const SceGxmProgramParameter *const *q = pcq[dr_char - 1];
        sceGxmSetUniformDataF(vb, q[0], 0, 2, sc);
        for (int i = 0; i < 4; i++) sceGxmSetUniformDataF(vb, q[1 + i], 0, 4, du2->m + 4 * i);
        for (int i = 0; i < 6; i++) sceGxmSetUniformDataF(vb, q[5 + i], 0, 4, du2->l + 4 * i);
        for (int i = 0; i < 7; i++) sceGxmSetUniformDataF(vb, q[11 + i], 0, 4, du2->k + 4 * i);
        sceGxmSetUniformDataF(vb, q[18], 0, 4, du2->par);
        sceGxmSetUniformDataF(vb, q[19], 0, 4, du2->xf);
        sceGxmSetUniformDataF(vb, q[20], 0, 4, dr_sub->skin);
        sceGxmSetUniformDataF(vb, q[21], 0, 4, du2->env);
        if (dr_char == 1) sceGxmSetUniformDataF(vb, q[22], 0, 4, dr_sub->clip);
        sceGxmSetUniformDataF(vb, pcpal[dr_char - 1], 0, (unsigned)(16 * dr_sub->nmat), dr_sub->pal);
    } else if (du2) {
        sceGxmSetUniformDataF(vb, p2_scale, 0, 2, sc);
        for (int i = 0; i < 4; i++) sceGxmSetUniformDataF(vb, p2_m[i], 0, 4, du2->m + 4 * i);
        for (int i = 0; i < 6; i++) sceGxmSetUniformDataF(vb, p2_l[i], 0, 4, du2->l + 4 * i);
        for (int i = 0; i < 7; i++) sceGxmSetUniformDataF(vb, p2_k[i], 0, 4, du2->k + 4 * i);
        sceGxmSetUniformDataF(vb, p2_par, 0, 4, du2->par);
        sceGxmSetUniformDataF(vb, p2_xf, 0, 4, du2->xf);
    } else if (u) {
        sceGxmSetUniformDataF(vb, pn_scale, 0, 2, sc);
        for (int i = 0; i < 4; i++) sceGxmSetUniformDataF(vb, pn_m[i], 0, 4, u->m + 4 * i);
        sceGxmSetUniformDataF(vb, pn_cs, 0, 4, u->cs);
        sceGxmSetUniformDataF(vb, pn_par, 0, 4, u->par);
        sceGxmSetUniformDataF(vb, pn_xf, 0, 4, u->xf);
        sceGxmSetUniformDataF(vb, pn_fog, 0, 4, u->fog);
    } else sceGxmSetUniformDataF(vb, dr_gf ? pgf_scale : dr_ra ? pra_scale : dr_rv ? pr_scale : dr_atl ? pa_scale : p_scale, 0, 2, sc);
    sceGxmReserveFragmentDefaultUniformBuffer(CTX, &fb);
    if (f->tsize) sceGxmSetUniformDataF(fb, f->tsize, 0, 4, d->tsize);
    if (f->toff) sceGxmSetUniformDataF(fb, f->toff, 0, 4, d->toff);
    if (f->mode) sceGxmSetUniformDataF(fb, f->mode, 0, 4, d->mode);
    if (f->clamp) sceGxmSetUniformDataF(fb, f->clamp, 0, 4, d->clampr);
    if (f->atest) sceGxmSetUniformDataF(fb, f->atest, 0, 4, atest);
    if (f->afix) sceGxmSetUniformDataF(fb, f->afix, 0, 1, &d->afix);
    if (f->palon) sceGxmSetUniformDataF(fb, f->palon, 0, 1, &d->palon);
    if (f->fogc) sceGxmSetUniformDataF(fb, f->fogc, 0, 4, d->fogc);   /* (--fog) */
    if (f->prtsz) sceGxmSetUniformDataF(fb, f->prtsz, 0, 4, d->prtsz);
    if (f->dof && d->dofu) sceGxmSetUniformDataF(fb, f->dof, 0, 36, d->dofu);
    if (f->sc) {
        float s[4] = {(float)d->sx, (float)d->sy, (float)(d->sx + d->sw), (float)(d->sy + d->sh)};
        if (d->sx <= 0 && d->sy <= 0 && d->sx + d->sw >= d->rt->w && d->sy + d->sh >= d->rt->h) s[0] = -1.0f;   /* all */
        sceGxmSetUniformDataF(fb, f->sc, 0, 4, s);
    }
}

static const SceGxmDepthFunc dfunc[] = {SCE_GXM_DEPTH_FUNC_ALWAYS, SCE_GXM_DEPTH_FUNC_NEVER, SCE_GXM_DEPTH_FUNC_ALWAYS,
                                        SCE_GXM_DEPTH_FUNC_GREATER_EQUAL, SCE_GXM_DEPTH_FUNC_GREATER};


/* ------------------------------------------------------------------ --fbprobe 1: does a fragment program read the
   target's colour (programmable blending)? An 8 x 8 target holds R 200, G 100, B 50, A 255; each candidate spelling of
   the destination input is compiled (the compiler's messages logged) and drawn over it, returning the destination with
   R and G swapped and B halved: a working one leaves R 100, G 200, B 25 (a fetch of 0 leaves 0s). Logged, nothing else
   changes. */
extern int ff12_gpu_fbprobe;
static void fbp_log(const char *msg, shark_log_level lvl, int line)
{
    LOG("FBPROBE   compiler (%d, line %d): %s\n", (int)lvl, line, msg);
}
/* --fbprobe 2: can a fragment program write its own depth (a DEPTH output)? That would make the alpha tests that write
   depth only where they pass (FB_ONLY / RGB_ONLY with depth writes) one exact pass. Each spelling is compiled and the
   result logged, nothing drawn. A compile that fails can break the compiler for the rest of the run (device log
   1019-2258), so this is a probe for a short run with the shader cache warm. */
static void depth_probe(void)
{
    static const struct { const char *name, *src; } cand[] = {
        {"out float : DEPTH",
         "float4 main(float4 v_col : TEXCOORD0, out float dep : DEPTH) : COLOR\n"
         "{ dep = 0.5; return v_col; }\n"},
        {"struct with DEPTH",
         "struct O { float4 c : COLOR; float d : DEPTH; };\n"
         "O main(float4 v_col : TEXCOORD0) { O o; o.c = v_col; o.d = 0.5; return o; }\n"},
    };
    shark_install_log_cb(fbp_log);
    for (unsigned i = 0; i < sizeof cand / sizeof cand[0]; i++) {
        LOG("DEPTHPROBE %u (%s): compiling\n", i, cand[i].name);
        SceGxmProgram *p = hle_gxm_compile(cand[i].src, 1, "depthprobe");
        LOG("DEPTHPROBE %u (%s): %s\n", i, cand[i].name, p ? "compiled" : "did not compile");
        free(p);
    }
}
static void fbfetch_probe(void)
{
    static const struct { const char *name, *src; SceGxmOutputRegisterFormat fmt; } cand[] = {
        {"float4 out, __regformat unsigned char4 in : FRAGCOLOR",
         "float4 main(__regformat unsigned char4 dst : FRAGCOLOR) : COLOR\n"
         "{ return float4(dst.g, dst.r, dst.b * 0.5, dst.a) / 255.0; }\n", SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4},
        {"float4 out, unsigned char4 in : FRAGCOLOR",
         "float4 main(unsigned char4 dst : FRAGCOLOR) : COLOR\n"
         "{ return float4(dst.g, dst.r, dst.b * 0.5, dst.a) / 255.0; }\n", SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4},
        {"float4 out, float4 in : FRAGCOLOR",
         "float4 main(float4 dst : FRAGCOLOR) : COLOR\n"
         "{ return float4(dst.g, dst.r, dst.b * 0.5, dst.a); }\n", SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4},
        {"half4 out, half4 in : FRAGCOLOR",
         "half4 main(half4 dst : FRAGCOLOR) : COLOR\n"
         "{ return half4(dst.g, dst.r, dst.b * 0.5, dst.a); }\n", SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4},
        {"__nativecolor __regformat unsigned char4 out and in",
         "__nativecolor __regformat unsigned char4 main(__regformat unsigned char4 dst : FRAGCOLOR) : COLOR\n"
         "{ return unsigned char4(dst.g, dst.r, dst.b / 2, dst.a); }\n", SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED},
        {"__nativecolor unsigned char4 out and in (UCHAR4 output)",
         "__nativecolor __regformat unsigned char4 main(__regformat unsigned char4 dst : FRAGCOLOR) : COLOR\n"
         "{ return unsigned char4(dst.g, dst.r, dst.b / 2, dst.a); }\n", SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4},
    };
    BeRt *r = be_rt_new(8, 8);
    if (!r) { LOG("FBPROBE: no target\n"); return; }
    shark_install_log_cb(fbp_log);
    for (unsigned i = 0; i < sizeof cand / sizeof cand[0]; i++) {
        se_why = SE_PROBE;
        hle_gxm_close_scene();
        if (busy(r->use)) finish(FW_RTWRITE);
        for (int k = 0; k < 64; k++) ((uint32_t *)r->mem)[k] = 0xFF3264C8u;   /* A 255, B 50, G 100, R 200 */
        LOG("FBPROBE %u (%s): compiling\n", i, cand[i].name);
        SceGxmProgram *p = hle_gxm_compile(cand[i].src, 1, "fbprobe");
        if (!p) { LOG("FBPROBE %u: did not compile\n", i); continue; }
        SceGxmShaderPatcherId id = hle_gxm_register(p);
        if (!id) { LOG("FBPROBE %u: not registered\n", i); continue; }
        SceGxmFragmentProgram *fp = NULL;
        int e = sceGxmShaderPatcherCreateFragmentProgram(hle_gxm_patcher, id, cand[i].fmt, SCE_GXM_MULTISAMPLE_NONE, NULL,
                                                         vs_prog, &fp);
        if (e < 0 || !fp) { LOG("FBPROBE %u: fragment program: %08x\n", i, (unsigned)e); continue; }
        Vtx *q = arena_get(6 * sizeof(Vtx));
        if (!q) { LOG("FBPROBE %u: no vertex memory\n", i); continue; }
        static const float xy[6][2] = {{0, 0}, {8, 0}, {0, 8}, {8, 0}, {8, 8}, {0, 8}};
        for (int k = 0; k < 6; k++) {
            memset(&q[k], 0, sizeof q[k]);
            q[k].x = xy[k][0]; q[k].y = xy[k][1]; q[k].q = 1.0f; q[k].w = 1.0f;
            q[k].c[0] = q[k].c[1] = q[k].c[2] = 255; q[k].c[3] = 128;
        }
        scene_begin(r, NULL);
        sceGxmSetVertexProgram(CTX, vprog);
        vp_cur = 0;
        sceGxmSetFragmentProgram(CTX, fp);
        void *vb;
        sceGxmReserveVertexDefaultUniformBuffer(CTX, &vb);
        float sc[2] = {2.0f / 8.0f, 2.0f / 8.0f};
        sceGxmSetUniformDataF(vb, p_scale, 0, 2, sc);
        sceGxmSetVertexStream(CTX, 0, q);
        e = sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, seq_idx, 6);
        r->use = ep_cur;
        se_why = SE_PROBE;
        hle_gxm_close_scene();
        uint32_t px[64];
        be_rt_read(r, 0, 0, 8, 8, px);
        LOG("FBPROBE %u: draw %08x; pixel (3,3) %08x (R %u G %u B %u A %u): %s\n", i, (unsigned)e, px[27], px[27] & 255,
            (px[27] >> 8) & 255, (px[27] >> 16) & 255, px[27] >> 24,
            ((px[27] & 255) == 100 && ((px[27] >> 8) & 255) == 200) ? "THE DESTINATION WAS READ" :
            px[27] == 0xFF3264C8u ? "unchanged (not drawn)" : "drawn, destination not read");
    }
    shark_install_log_cb(NULL);
    hle_plat_log_flush();
}

/* --onepass 1 (ff12_gpu.c): the alpha test's second pass drawn in the first one where it can be (the batching then
   needs no split of two-pass batches whose primitives overlap). ZB_ONLY (pass2 1): the failing pixels keep the
   target's colour, their depth written as the draw writes it. RGB_ONLY (pass2 3) without depth writes: they keep its
   alpha. FB_ONLY (pass2 2) with depth writes cannot: a pixel's depth write is skipped only by a discard, which drops
   its colour too (without depth writes ff12_gpu.c draws it as one pass with no test, like the other cases where both
   passes write the same). op_ok: the reading fragment program compiled (checked at the first draw). */
extern int ff12_gpu_onepass;
/* --twopass N (ff12_gpu.c; default 0): how the second pass of a two-pass alpha test is drawn. Exact: bit 1 (1, 3) -
   FB_ONLY / RGB_ONLY (no depth writes in the second pass) by a fragment program that reads the target and has no
   discard (V_P2; a variant that does not compile keeps the discard, counted); bit 2 (2, 3) is the front end's (a
   second pass that provably writes nothing is not drawn). Diagnostics only (NOT exact, for a GPU-time A/B): 7 the first
   pass without its alpha test (no discard), the second as before; 8 the second pass with the depth test NEVER (its
   geometry, no fragments); 9 no second pass */
extern int ff12_gpu_twopass;
/* --twopass2 1 (ff12_gpu.c, NOT exact): the second pass's depth test strict where the first pass wrote depth (GEQUAL as
   GREATER, ALWAYS as NOTEQUAL): the pixels the first pass drew are rejected before shading */
extern int ff12_twopass2;
int ff12_gpu_twopass2_on(void);
static uint64_t cnt_tp2[2];                        /* --twopass2 1: second passes with the strict test, left as they were */
/* --twopass2 bit 4 (with bit 1; fight1, NOT exact as bit 1): a second pass whose depth test is the strict one (the
   first pass wrote depth) is drawn by the draw's plain program - no alpha test, no read of the target, the blend
   unit's blending - instead of the program that reads the target (--twopass 1) or discards: the strict test already
   rejects the pixels the first pass drew (the same triangles' depth), so the pixels left are the ones that failed the
   alpha test, as before. The fight's smoke / fire grids (stage fx, AFAIL FB_ONLY with depth writes) paid a
   framebuffer-fetch layer for each of these second passes. */
static uint64_t cnt_tp2plain;
static SceGxmDepthFunc tp2_func(SceGxmDepthFunc f)
{
    if (f == SCE_GXM_DEPTH_FUNC_GREATER_EQUAL) return SCE_GXM_DEPTH_FUNC_GREATER;
    if (f == SCE_GXM_DEPTH_FUNC_ALWAYS) return SCE_GXM_DEPTH_FUNC_NOT_EQUAL;
    return f;
}
static uint64_t cnt_tp[4];                         /* second passes: reading the target, with a discard, reading
                                                      variant failed (discard kept), not drawn (--twopass 9) */
static int op_ok = -1;
static uint64_t cnt_op, cnt_op_fail, cnt_runs, cnt_date_lost;   /* (cnt_date_lost: DATE draws without a variant) */
int be_onepass_ok(int pass2, int zwrite, int cmask)
{
    (void)cmask;
    if (!ff12_gpu_onepass || !op_ok) return 0;
    /* --onepass 2 (a quality lever, not exact): RGB_ONLY with depth writes as well - its failing pixels write depth */
    return pass2 == 1 || (pass2 == 3 && (!zwrite || ff12_gpu_onepass >= 2));
}
static void op_check(void)
{
    uint64_t v = V_ATE | V_ATST(6u) | V_OP(1) | V_CM(15u) | V_BL | V_BS((uint64_t)BF_SRC_ALPHA) | V_BD((uint64_t)BF_INV_SRC_ALPHA);
    fs_sync++; op_ok = fs_for(v) != &fs_uber; fs_sync--;
    LOG("GPU: --onepass %d: the fragment program reading the target %s\n", ff12_gpu_onepass,
        op_ok ? "compiled (one-pass alpha test on)" : "did NOT compile (two passes)");
    if (!op_ok) ff12_gpu_onepass = 0;
}

/* a batch: GS vertices (u NULL; n of them, sequential triangles) or native ones (u; idx: ni indices). placed: v is in
   the arena already (be_batch_mem's room, kept by be_draw_batch). A two-pass batch in runs (BeDraw.nrun): both passes
   of each run before the next, each run's indices from a 16-byte boundary of their own */
static void tp_probe(void);
/* --gpureint 1: the GPU CLUT's samplers (the entry table, the target its entries are in) */
static void gpal_bind(const BeDraw *d, const Fs *f)
{
    if (f->s_pidx >= 0) sceGxmSetFragmentTexture(CTX, (unsigned)f->s_pidx, d->pidx ? &d->pidx->tex : &dummy_tex);
    if (f->s_prt >= 0) sceGxmSetFragmentTexture(CTX, (unsigned)f->s_prt, d->pal_rt ? &d->pal_rt->tex : &dummy_tex);
    if (f->s_pidx >= 0 && f->s_pidx < 2) gc.txv[f->s_pidx] = 0;   /* (--gxmcache: that slot is not what it remembers) */
    if (f->s_prt >= 0 && f->s_prt < 2) gc.txv[f->s_prt] = 0;
    for (int i = 0; i < 3; i++)                    /* --tfrows: the other rows' P8 views */
        if (f->s_tx[i] >= 0) gc_tex((unsigned)f->s_tx[i], i + 1 < p8m_n ? &p8m_tx[i + 1] : &dummy_tex);
    if (f->s_texb >= 0) gc_tex((unsigned)f->s_texb, dr_fu == 2 ? &fu2_txb : &dummy_tex);   /* (--mflush 128) */
}
/* the env census (BeDraw.env: --cenv's batches as drawn), since the last stats: draws, indices; the scissor test in the
   shader (a discard), the alpha test (a discard), two passes, one pass (reading the target), blending, depth writes,
   DATE; the texture: none / P8 (hardware palette) / L8 with the shader's palette lookup / RGBA8 / other, its larger
   side <= 64 / 128 / 256 / more; wrapped (REPEAT on either axis); --envdiag's value */
static uint64_t ec_draws, ec_idx, ec_sc, ec_ate, ec_two, ec_one, ec_blend, ec_zw, ec_date, ec_fmt[5], ec_sz[4], ec_rep,
    ec_idx_two, ec_idx_sc, ec_mip, ec_al32;
static int ec_lsc[6];                              /* the last env draw's scissor (x0 y0 x1 y1 past) and target size */
static void env_census(const BeDraw *d, int op, int two, int n, int nrun)
{
    uint64_t v = variant_of(d, d->atest, op, d->cmask);
    (void)nrun;
    ec_draws++;
    ec_idx += (uint64_t)n;
    if (v & V_SC) { ec_sc++; ec_idx_sc += (uint64_t)n; }
    ec_mip += (v & V_MIP) != 0;
    if (!(d->sx <= 0 && d->sy <= 0 && d->sx + d->sw >= d->rt->w && d->sy + d->sh >= d->rt->h)) {
        int keep = ff12_rclip;
        ff12_rclip = 32;
        ec_al32 += rclip_ok_raw(d);               /* (not the per-draw memo: the census asks with its own N) */
        ff12_rclip = keep;
        ec_lsc[0] = d->sx; ec_lsc[1] = d->sy; ec_lsc[2] = d->sx + d->sw; ec_lsc[3] = d->sy + d->sh;
        ec_lsc[4] = d->rt->w; ec_lsc[5] = d->rt->h;
    }
    ec_ate += (v & V_ATE) != 0;
    if (two) { ec_two++; ec_idx_two += (uint64_t)n; }
    ec_one += op != 0;
    ec_blend += d->blend != 0;
    ec_zw += d->zwrite != 0;
    ec_date += d->date != 0;
    const BeTex *t = d->toff[3] > 0.5f ? d->tex : NULL;
    int fk = !t ? 0 : t->fmt == BE_P8 ? 1 : t->fmt == BE_L8 ? 2 : t->fmt == BE_RGBA8 ? 3 : 4;
    ec_fmt[fk]++;
    if (t) {
        int m = t->w > t->h ? t->w : t->h;
        ec_sz[m <= 64 ? 0 : m <= 128 ? 1 : m <= 256 ? 2 : 3]++;
        int wm = (int)d->mode[3];
        ec_rep += (wm & 3) == 0 || ((wm >> 2) & 3) == 0;
    }
}
static void env_census_log(void)
{
    if (!ec_draws) return;
    LOG("GPU env census since the last stats (--envdiag %d): %llu draws, %llu indices; scissor test (discard) %llu draws "
        "(%llu indices); alpha test %llu, two passes %llu (%llu indices), one pass %llu; blend %llu; depth writes %llu; "
        "DATE %llu; textures none %llu, P8 %llu, L8+shader palette %llu, RGBA8 %llu, other %llu; larger side <=64 %llu, "
        "<=128 %llu, <=256 %llu, more %llu; repeat-wrapped %llu; mip-mapped %llu; scissor not the whole target and "
        "aligned to 32 %llu, the last %d,%d-%d,%d on %dx%d; --rclip %d: region clips set %llu, draws clipped so %llu "
        "(all draws); --envmip textures %llu (%llu KB); --hrep draws %llu (all)\n", ff12_envdiag, (unsigned long long)ec_draws,
        (unsigned long long)ec_idx, (unsigned long long)ec_sc, (unsigned long long)ec_idx_sc, (unsigned long long)ec_ate,
        (unsigned long long)ec_two, (unsigned long long)ec_idx_two, (unsigned long long)ec_one,
        (unsigned long long)ec_blend, (unsigned long long)ec_zw, (unsigned long long)ec_date, (unsigned long long)ec_fmt[0],
        (unsigned long long)ec_fmt[1], (unsigned long long)ec_fmt[2], (unsigned long long)ec_fmt[3],
        (unsigned long long)ec_fmt[4], (unsigned long long)ec_sz[0], (unsigned long long)ec_sz[1],
        (unsigned long long)ec_sz[2], (unsigned long long)ec_sz[3], (unsigned long long)ec_rep,
        (unsigned long long)ec_mip, (unsigned long long)ec_al32, ec_lsc[0], ec_lsc[1], ec_lsc[2], ec_lsc[3], ec_lsc[4],
        ec_lsc[5], ff12_rclip, (unsigned long long)cnt_rclip_set, (unsigned long long)cnt_rclip_draws,
        (unsigned long long)cnt_mip_tex, (unsigned long long)cnt_mip_kb, (unsigned long long)cnt_hrep);
    ec_draws = ec_idx = ec_sc = ec_ate = ec_two = ec_one = ec_blend = ec_zw = ec_date = ec_rep = ec_idx_two = ec_idx_sc = 0;
    ec_mip = ec_al32 = cnt_rclip_set = cnt_rclip_draws = cnt_hrep = 0;
    memset(ec_fmt, 0, sizeof ec_fmt);
    memset(ec_sz, 0, sizeof ec_sz);
}
/* --tf4 bit 2 (tf4tap): a filtered draw whose two axes are REGION_REPEAT (the GS's (u & MSK) | FIX; the shader's
   wrap(u, MSK + 1) + FIX) and that tf4_fold could not prove inside one period (a tile repeated or scrolled across):
   the tile (MSK + 1 x MSK + 1 texels at FIX, texel offset included) copied into ring memory as a texture of its own,
   sampled with REPEAT on both axes - its size a power of two: the sampler wraps it exactly as the GS (texel FIX +
   (u mod P)), then bilinear as any other V_FLH draw (P8 views of CLUT textures included). Copied at the draw (the
   texture's content then is the one the draw reads; 1 KB for the 32 x 32 L8 tiles golden 5 has) */
static BeTex tf4_st;
extern int ff12_tf4sc;                             /* (above) */
#define TSC_N 8
static struct { BeTex *t; const BeTex *src; void *mem, *pal; uint32_t wgen; int x0, y0, pw, ph, fmt; } tsc[TSC_N];
static unsigned tsc_clk;
static uint64_t cnt_tsc[2];
static uint64_t cnt_tf4_sub, cnt_tf4_subno;
FF12_FB(tf4sub, "texfilt: region repeat tile not copied (4-tap)", cnt_tf4_subno)
static const BeDraw *tf4_sub(const BeDraw *d, BeDraw *o)
{
    if (!(ff12_tf4_on() & 2) || !d->filt || d->rv || !d->tex || d->tex_rt || d->toff[3] < 0.5f || d->dof || d->shuf) return d;
    int m = (int)d->mode[3];
    if ((m & 3) != 3 || ((m >> 2) & 3) != 3) return d;
    const BeTex *t = d->tex;
    int pw = (int)d->clampr[0] + 1, ph = (int)d->clampr[2] + 1;
    int x0 = (int)d->clampr[1] + (int)d->toff[0], y0 = (int)d->clampr[3] + (int)d->toff[1];
    int bpp = t->fmt == BE_RGBA8 ? 4 : 1;
    if ((pw & (pw - 1)) || (ph & (ph - 1)) || pw < 8 || ph < 1 || pw > 256 || ph > 256 || x0 < 0 || y0 < 0 ||
        x0 + pw > t->w || y0 + ph > t->h || !t->mem || t->mips > 1 ||
        (float)(int)d->toff[0] != d->toff[0] || (float)(int)d->toff[1] != d->toff[1]) { cnt_tf4_subno++; return d; }
    if (ff12_tf4sc > 0) {                          /* --tf4sc 1 (uinat4): the tile kept as a texture of its own, by the source's
                                                      memory, write generation, place, size, format and palette */
        int k = 0;
        while (k < TSC_N && !(tsc[k].t && tsc[k].src == t && tsc[k].mem == t->mem && tsc[k].wgen == t->wgen && tsc[k].x0 == x0 &&
                              tsc[k].y0 == y0 && tsc[k].pw == pw && tsc[k].ph == ph && tsc[k].fmt == t->fmt && tsc[k].pal == t->pal)) k++;
        if (k == TSC_N) {                          /* (made: the slot's texture rewritten - be_tex_write's orphaning if busy) */
            k = (int)(tsc_clk++ % TSC_N);
            if (tsc[k].t && (tsc[k].t->w != pw || tsc[k].t->h != ph || tsc[k].t->fmt != t->fmt)) { be_tex_free(tsc[k].t); tsc[k].t = NULL; }
            if (!tsc[k].t) tsc[k].t = be_tex_new(pw, ph, t->fmt, NULL);
            if (!tsc[k].t || !tsc[k].t->mem) { cnt_tf4_subno++; return d; }
            static uint8_t row[256 * 256 * 4];
            for (int y = 0; y < ph; y++)
                memcpy(row + (size_t)y * pw * bpp, (const uint8_t *)t->mem + ((size_t)(y0 + y) * t->stride + x0) * bpp, (size_t)pw * bpp);
            be_tex_write(tsc[k].t, 0, 0, pw, ph, row);
            if (t->fmt == BE_P8 && t->pal) { tsc[k].t->pal = t->pal; sceGxmTextureSetPalette(&tsc[k].t->tex, t->pal); }
            tsc[k].src = t; tsc[k].mem = t->mem; tsc[k].wgen = t->wgen; tsc[k].x0 = x0; tsc[k].y0 = y0; tsc[k].pw = pw; tsc[k].ph = ph;
            tsc[k].fmt = t->fmt; tsc[k].pal = t->pal;
            cnt_tsc[1]++;
        } else cnt_tsc[0]++;
        *o = *d;
        o->tex = tsc[k].t;
        o->tsize[0] = o->tsize[2] = (float)pw; o->tsize[1] = o->tsize[3] = (float)ph;
        o->toff[0] = o->toff[1] = 0.0f;
        o->mode[3] = 0.0f;
        o->hrep = 0; o->mip = 0;
        cnt_tf4_sub++;
        return o;
    }
    uint8_t *mem = arena_get((size_t)pw * ph * bpp);
    if (!mem) { cnt_tf4_subno++; return d; }
    for (int y = 0; y < ph; y++)
        memcpy(mem + (size_t)y * pw * bpp, (const uint8_t *)t->mem + ((size_t)(y0 + y) * t->stride + x0) * bpp, (size_t)pw * bpp);
    arena_use(mem);
    tf4_st = *t;
    tf4_st.mem = mem; tf4_st.w = pw; tf4_st.h = ph; tf4_st.stride = pw; tf4_st.mips = 0; tf4_st.ouid = 0;
    tex_setup(&tf4_st.tex, mem, t->fmt, pw, ph);
    if (t->fmt == BE_P8 && t->pal) sceGxmTextureSetPalette(&tf4_st.tex, t->pal);
    *o = *d;
    o->tex = &tf4_st;
    o->tsize[0] = o->tsize[2] = (float)pw; o->tsize[1] = o->tsize[3] = (float)ph;
    o->toff[0] = o->toff[1] = 0.0f;
    o->mode[3] = 0.0f;                             /* (REPEAT both: the sampler's, tf_rep_ok) */
    o->hrep = 0; o->mip = 0;
    cnt_tf4_sub++;
    {
        static int lg = 30;
        extern uint64_t ff12_present_frame;
        if (lg > 0) { lg--; LOG("TF4SUB pf%llu tex %dx%d fmt %d tile %dx%d at %d,%d atl %d prow %d nprow %d\n",
                                (unsigned long long)ff12_present_frame, t->w, t->h, t->fmt, pw, ph, x0, y0, d->atl, d->prow, d->nprow); }
    }
    return o;
}
static uint32_t cs_ep;                             /* --cenv: the last epoch that drew from the static arena */
static uint32_t cc_ep;                             /* --cchar: the same for the character arena */
static uint32_t cl_ep;                             /* --envgpu: the same for the lit arena */
static void draw_any_(const BeDraw *d, const void *v, size_t vbytes, const uint16_t *idx, int n, const BeNative *u,
                      int placed);
/* --scshare: phase 0 the texels a self-sampling GS draw reads (sc_smp), phase 1 what a draw into the copied target
   covers (sc_dirty; anything but a GS draw with its own vertices: the whole target) */
static void sc_track(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                     const BeNative *u, int placed, int phase)
{
    if (phase == 0) sc_smp_ok = 0;
    if (r != sc_of || sc_ep != sc_epoch) return;
    if (phase == 0 && d->tex_rt != r) return;
    float b[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    if (ff12_sv8 && dr_s7 && dr_ns7 > 0) {         /* (--sv8: kind-8 sub-draws by the boxes their records carry -
                                                      the S T sampled, the pixels drawn; unknown ones are all) */
        for (int k = 0; k < dr_ns7; k++) {
            const BeS7Sub *sb = &dr_s7[k];
            if (!sb->ni) continue;
            float x0, y0, x1, y1;
            if (phase) { x0 = sb->bb[0]; y0 = sb->bb[1]; x1 = sb->bb[2]; y1 = sb->bb[3]; }
            else {
                x0 = sb->ext[0] * d->tsize[0] + d->toff[0]; y0 = sb->ext[1] * d->tsize[1] + d->toff[1];
                x1 = sb->ext[2] * d->tsize[0] + d->toff[0]; y1 = sb->ext[3] * d->tsize[1] + d->toff[1];
            }
            if (x0 < b[0]) b[0] = x0;
            if (y0 < b[1]) b[1] = y0;
            if (x1 > b[2]) b[2] = x1;
            if (y1 > b[3]) b[3] = y1;
        }
        goto boxed;
    }
    int nv = idx ? (int)(vbytes / sizeof(Vtx)) : n;
    int gs = !u && !du2 && (placed == 0 || placed == 1) && v && nv > 0 && (!idx || vbytes % sizeof(Vtx) == 0);
    if (!gs) {
        if (phase) { sc_dirty[0] = sc_dirty[1] = 0.0f; sc_dirty[2] = (float)r->w; sc_dirty[3] = (float)r->h; }
        return;
    }
    const Vtx *q = (const Vtx *)v;
    int fst = d->mode[2] > 0.5f;
    if (ff12_bbvbox > 0) {                         /* (--bbvbox: the boxes of this draw, made once) */
        (void)vb_get(d, v, vbytes, idx, n);
        if (phase == 0 && !vbm.sbok) return;
        memcpy(b, phase ? vbm.db : vbm.sb, sizeof b);
        nv = 0;                                    /* (the loop below: skipped) */
    }
    for (int i = 0; i < nv; i++) {
        float w = d->fog != 3 && q[i].w > 0.0f ? q[i].w : 1.0f, x, y;   /* (--fog 3: w is F, W 1) */
        if (phase) { x = q[i].x / w; y = q[i].y / w; }
        else if (fst) { x = q[i].s / w + d->toff[0]; y = q[i].t / w + d->toff[1]; }
        else {
            if (!(q[i].q > 0.0f)) return;           /* (no box: sc_smp_ok stays 0, a copy is made) */
            x = q[i].s / q[i].q * d->tsize[0] + d->toff[0]; y = q[i].t / q[i].q * d->tsize[1] + d->toff[1];
        }
        if (x < b[0]) b[0] = x;
        if (y < b[1]) b[1] = y;
        if (x > b[2]) b[2] = x;
        if (y > b[3]) b[3] = y;
    }
boxed:
    if (phase == 0) {
        sc_smp[0] = b[0] - 2.0f; sc_smp[1] = b[1] - 2.0f; sc_smp[2] = b[2] + 2.0f; sc_smp[3] = b[3] + 2.0f;
        sc_smp_ok = 1;
        return;
    }
    b[0] -= 1.0f; b[1] -= 1.0f; b[2] += 1.0f; b[3] += 1.0f;   /* (pixel coverage of the vertex box, a margin) */
    if (d->sw > 0 && d->sh > 0) {                  /* (inside the scissor) */
        if (b[0] < (float)d->sx) b[0] = (float)d->sx;
        if (b[1] < (float)d->sy) b[1] = (float)d->sy;
        if (b[2] > (float)(d->sx + d->sw)) b[2] = (float)(d->sx + d->sw);
        if (b[3] > (float)(d->sy + d->sh)) b[3] = (float)(d->sy + d->sh);
    }
    if (b[2] <= b[0] || b[3] <= b[1]) return;
    if (b[0] < sc_dirty[0]) sc_dirty[0] = b[0];
    if (b[1] < sc_dirty[1]) sc_dirty[1] = b[1];
    if (b[2] > sc_dirty[2]) sc_dirty[2] = b[2];
    if (b[3] > sc_dirty[3]) sc_dirty[3] = b[3];
}
/* --scshare 2 (fight1; NOT exact, effects only): a blended GS draw that samples its own target and would need a new
   copy (something drawn since the frame's copy overlaps what it samples: the fight's heat haze between its fire and
   sparks) is queued instead of drawn, with the next ones like it; the queue is drawn - one fresh copy of the target,
   then the queued draws in their order, all sampling it - before the target's next draw that is not an effect
   (depth writes, no blending, or no depth buffer: the HUD), before any other draw sampling it, a read or write of its
   pixels, its display or its free. So the haze is drawn after the effects that were drawn between its pieces (they
   are distorted with the scene instead of erased by an older copy), and each burst costs one copy (two scenes) instead
   of one per haze piece. */
#define SQ_MAX 96
#define SQ_VB (256 * 1024)
static struct { BeDraw d; uint32_t vo, vb, io; int n, idx; } sq[SQ_MAX];
static uint8_t sq_v[SQ_VB];
static int sq_n;
static uint32_t sq_top;
static uint64_t cnt_sq_q, cnt_sq_fl;               /* draws queued, queue flushes (= copies made for them) */
static uint64_t cnt_sq_why[8];                     /* flushes by why: 0 display, 1 free, 2 pixel write, 3 read, 4 sampled elsewhere, 5 non-effect draw, 6 a draw that cannot wait, 7 full / other target */
static void draw_any_(const BeDraw *d, const void *v, size_t vbytes, const uint16_t *idx, int n, const BeNative *u,
                      int placed);
static void sq_flush(void)
{
    if (!sq_n || sq_flushing) return;
    cnt_sq_why[sq_why & 7]++;
    sq_why = 0;
    sq_flushing = 1;
    sc_ep = 0;                                     /* (a fresh copy for the first, shared by the rest) */
    cnt_sq_fl++;
    DrSave ds;                                     /* (GS draws: a flush from a native draw's sq_take is not that draw) */
    dr_save(&ds);
    for (int k = 0; k < sq_n; k++)
        draw_any_(&sq[k].d, sq_v + sq[k].vo, sq[k].vb, sq[k].idx ? (const uint16_t *)(const void *)(sq_v + sq[k].io) : NULL,
                  sq[k].n, NULL, 0);
    dr_restore(&ds);
    sq_n = 0; sq_top = 0; sq_rt = NULL;
    sq_flushing = 0;
}
static int sq_fx(const BeDraw *d)                  /* an effect draw that may be reordered against the queue */
{
    return d->blend && !d->zwrite && d->zb && !d->pass2;
}
/* 1: the draw is queued (not drawn now) */
static int sq_take(const BeDraw *d, BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                   const BeNative *u, int placed)
{
    if (sq_flushing) return 0;
    if (sq_n) {                                    /* the queue's flush points */
        if (d->tex_rt == sq_rt && d->rt != sq_rt) { sq_why = 4; sq_flush(); }
        else if (r == sq_rt && !sq_fx(d) && !(d->tex_rt == r)) {
            sq_why = 5; sq_flush();
            static int nlog;
            if (nlog++ < 12) LOG("SCSHARE2 flush by draw: blend %d zwrite %d zb %d pass2 %d native %d tex %d n %d\n", d->blend, d->zwrite,
                                 d->zb != NULL, d->pass2, u != NULL || du2 != NULL, d->tex != NULL, n);
        }
    }
    if (ff12_gpu_scshare < 2 || d->tex_rt != r || u || du2 || (placed != 0 && placed != 1) || !v || d->tex || d->pal || d->pidx || d->pal_rt ||
        d->run || d->runu || d->nrun > 1 || !d->blend || d->zwrite || d->pass2 || d->date || d->shuf || d->dof || d->rv ||
        d->atl) {
        if (sq_n && r == sq_rt && d->tex_rt == r) { sq_why = 6; sq_flush(); }   /* (a self-sampling draw that cannot
                                                      wait; an effect draw that samples something else goes first) */
        return 0;
    }
    if (sq_n && sq_rt != r) { sq_why = 7; sq_flush(); }
    if (!sq_n) {                                   /* the first: only when the frame's copy cannot serve it */
        sc_track(d, r, v, vbytes, idx, n, u, placed, 0);
        if (sc_ep == sc_epoch && sc_of == r && sc_smp_ok &&
            (sc_dirty[2] <= sc_dirty[0] || sc_smp[2] <= sc_dirty[0] || sc_smp[0] >= sc_dirty[2] ||
             sc_smp[3] <= sc_dirty[1] || sc_smp[1] >= sc_dirty[3])) return 0;
        if (!(sc_ep == sc_epoch && sc_of == r)) return 0;   /* (the frame's first copy: made as before) */
    }
    if (idx && vbytes % sizeof(Vtx)) return 0;
    size_t ib = idx ? (size_t)n * 2 : 0;
    size_t need = ((vbytes + 15) & ~(size_t)15) + ((ib + 15) & ~(size_t)15);
    if (sq_n == SQ_MAX || sq_top + need > SQ_VB) { sq_why = 7; sq_flush(); if (need > SQ_VB) return 0; }
    sq[sq_n].d = *d;
    sq[sq_n].vo = sq_top; sq[sq_n].vb = (uint32_t)vbytes;
    memcpy(sq_v + sq_top, v, vbytes);
    sq_top += (uint32_t)((vbytes + 15) & ~(size_t)15);
    sq[sq_n].idx = idx != NULL;
    if (idx) { sq[sq_n].io = sq_top; memcpy(sq_v + sq_top, idx, ib); sq_top += (uint32_t)((ib + 15) & ~(size_t)15); }
    sq[sq_n].n = n;
    sq_n++;
    sq_rt = r;
    cnt_sq_q++;
    return 1;
}
/* --gp4 N (batch 13 lane GP4, default 0): fewer reopens of the open multisampled frame in the GPU-bound effect frames.
   While a multisampled depth scene is open (the 3D frame at --msaa 4) every draw into another target ends it, and the
   frame's next draw reopens it with the 4x DF32 depth force-loaded (~2 ms of GPU a full reopen on the device; the wall of
   g9 f3500-5000 / g2 f12525-12850, lane GP). The queue keeps such draws (GS draws, no depth buffer, into 1x targets) and
   draws them, in their order, when they are needed or at a break the frame makes anyway (a copy of the back-end's own -
   self_copy / the --fblean half copy -, a draw that cannot wait, a read / write / free of a target, the display):
   bit 0 (GP4a, exact as far as GXM's order goes; MSAA edge samples are no longer resolved and reloaded at the break):
     draws that do not sample the open frame (a caster / work target). Anything that samples a queued target, a draw into
     one that cannot be queued, a third target's draw, a write / free of a texture a queued draw samples: drawn first.
   bit 1 (GP4b, NOT exact, effects only - user QA): also a copy of the open frame into such a target (a draw sampling it),
     when that target was last drawn in the previous present; draws into the open frame that sample it then sample its
     previous content (the frame one present late), with no flush - the copy itself is drawn at the next break (it
     samples the frame as it is then).
   bit 2 (GP4b', NOT exact, effects only): a draw into the open multisampled frame that samples it (a self copy - the
     haze; not the --fblean class) samples the previous present's frame target (--fxfb's fxfb_prev) instead, when that
     was drawn in the previous present and has the same size.
   Counted in the "GPU --gp4" stats line. */
int ff12_gp4 = 3;   /* Vita default 3 (lane GP4, user OK 2026-11-24; effect windows g9 +1.1..1.6, g2 +1.6..2.0) */
#define GQ_MAX 160
#define GQ_VB (640 * 1024)
#define GQ_RT 8
#define GQ_TX 64
static struct { BeDraw d; uint32_t vo, vb, io; int n, idx; int blit, bx, by, bw, bh;
                float cb[4]; uint8_t spec; uint32_t rd; } gq[GQ_MAX];   /* (--cpd 1: the region it may write x0 y0 x1 y1 - its
                                                      vertices' box in its scissor; a guessed-dead copy; its target's reads when queued) */   /* (blit: be_rt_write's
                                                      pixels at vo, a rectangle of d.rt) */
static uint8_t gq_v[GQ_VB];
static uint32_t gq_top;
static BeRt *gq_rt[GQ_RT];                         /* the targets queued draws draw into */
static int gq_nrt;
static const void *gq_tx[GQ_TX];                   /* the textures / palettes queued draws sample */
static int gq_ntx, gq_ncp;                         /* (gq_ncp: frame copies queued) */
static uint64_t cnt_gq[8];                         /* ([7]: be_rt_write rectangles queued) */                         /* draws queued (0 work, 1 copies), flushes, stale samples, self copies
                                                      from the previous frame, refused: full / state */
static uint64_t cnt_gq_why[8];                     /* flushes: 0 display, 1 sampled, 2 draw that cannot wait, 3 rt read /
                                                      write, 4 rt free, 5 texture write / free, 6 back-end copy, 7 full */
static int gq_reft(const void *t)
{
    for (int k = 0; k < gq_ntx; k++) if (gq_tx[k] == t) return 1;
    return 0;
}
static int gq_isrt(const BeRt *r)
{
    for (int k = 0; k < gq_nrt; k++) if (gq_rt[k] == r) return 1;
    return 0;
}
static void gq_flush(int why)
{
    if (!gq_n || gq_flushing) return;
    cnt_gq[2]++;
    cnt_gq_why[why & 7]++;
    gq_flushing = 1;
    DrSave ds;                                     /* (GS draws: not the caller's batch state) */
    dr_save(&ds);
    const int fbc = ff12_fb_cur, ins = gp_insc, gi = gq_int;
    ff12_fb_cur = 0; gp_insc = 0; gq_int = 0;
    for (int k = 0; k < gq_n; k++) if (gq[k].spec) { gq[k].d.rt->cp_spec = 0; cnt_cpd1[6]++; }   /* (--cpd 1: a guess
                                                      drawn late) */
    for (int k = 0; k < gq_n; k++)
        if (gq[k].blit) be_rt_write(gq[k].d.rt, gq[k].bx, gq[k].by, gq[k].bw, gq[k].bh, (const uint32_t *)(const void *)(gq_v + gq[k].vo));
        else draw_any_(&gq[k].d, gq_v + gq[k].vo, gq[k].vb, gq[k].idx ? (const uint16_t *)(const void *)(gq_v + gq[k].io) : NULL,
                  gq[k].n, NULL, 0);
    ff12_fb_cur = fbc; gp_insc = ins; gq_int = gi;
    dr_restore(&ds);
    gq_n = 0; gq_top = 0; gq_nrt = 0; gq_ntx = 0; gq_ncp = 0;
    gq_flushing = 0;
}
/* the queued target t holds the previous present's drawing only (bit 1: may be sampled as it is) */
static int gq_prev(const BeRt *t)                  /* (1-3 displays ago: sc_epoch counts every display, not presents) */
{
    const uint32_t a = sc_epoch - t->gq_ep;
    return t->gq_ep && a >= 1u && a <= 3u;
}
static uint64_t cnt_gqr[12];                       /* draws elsewhere while the frame is open, not queued: 0 not GS, 1 depth,
                                                      2 fb class, 3 pal_rt, 4 runs, 5 dof / shuf / date, 6 indices, 7 samples
                                                      another target, 8 copy (bit 1 off / target not fresh), 9 back-end's */
static int gq_why(const BeDraw *d, int gs, size_t vbytes, const uint16_t *idx)
{
    if (!gs) return 0;
    if (d->zb) return 1;
    if (ff12_fb_cur) return 2;
    if (d->pal_rt) return 3;
    if (d->nrun > 1) return 4;
    if (d->dof || d->shuf || d->date) return 5;
    if (idx && vbytes % sizeof(Vtx)) return 6;
    if (d->tex_rt && d->tex_rt != srt) return 7;
    return 8;
}
/* --cpd 1: the region a GS draw may write: its vertices' box inside its scissor (pixel i: [i, i + 1)) */
static void cpd_box(const BeDraw *d, const Vtx *q, const uint16_t *idx, int n, float *b)
{
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int i = 0; i < n; i++) {
        const Vtx *p = &q[idx ? idx[i] : i];
        if (p->x < x0) x0 = p->x;
        if (p->x > x1) x1 = p->x;
        if (p->y < y0) y0 = p->y;
        if (p->y > y1) y1 = p->y;
    }
    b[0] = fmaxf(x0, (float)d->sx); b[1] = fmaxf(y0, (float)d->sy);
    b[2] = fminf(x1, (float)(d->sx + d->sw)); b[3] = fminf(y1, (float)(d->sy + d->sh));
}
/* --cpd 1: the draw writes every channel of every pixel of an axis-aligned rectangle (b: that rectangle inside its
   scissor; a drawing whose region lies inside it covers a subset of its pixels: the same edges rasterise the same);
   0 if not such a draw */
static int cpd_over(const BeDraw *d, const BeRt *r, const void *v, const uint16_t *idx, int n, int gs, float *b)
{
    if (!gs || idx || n != 6 || d->zb || d->blend || (d->cmask & 15) != 15 || d->atest[0] > 0.5f || d->pass2 || d->date ||
        d->shuf || d->dof || d->nrun > 1 || d->tex_rt == r || d->pal_rt == r || d->rv) return 0;
    const Vtx *q = (const Vtx *)v;
    float x0 = q[0].x, x1 = q[0].x, y0 = q[0].y, y1 = q[0].y;
    for (int i = 1; i < 6; i++) {
        if (q[i].x < x0) x0 = q[i].x;
        if (q[i].x > x1) x1 = q[i].x;
        if (q[i].y < y0) y0 = q[i].y;
        if (q[i].y > y1) y1 = q[i].y;
    }
    if (!(x1 > x0 && y1 > y0)) return 0;
    int miss[2] = {-1, -1};                        /* each triangle: three corners, the corner it lacks */
    for (int t = 0; t < 2; t++) {
        int seen = 0;
        for (int i = 0; i < 3; i++) {
            const Vtx *p = &q[3 * t + i];
            int cx = p->x == x0 ? 0 : p->x == x1 ? 1 : -1, cy = p->y == y0 ? 0 : p->y == y1 ? 1 : -1;
            if (cx < 0 || cy < 0) return 0;
            seen |= 1 << (cy * 2 + cx);
        }
        if (seen == 7) miss[t] = 3; else if (seen == 11) miss[t] = 2; else if (seen == 13) miss[t] = 1; else if (seen == 14) miss[t] = 0;
        else return 0;
    }
    if ((miss[0] ^ miss[1]) != 3) return 0;        /* (the two must lack opposite corners: they share a diagonal) */
    (void)r;
    b[0] = fmaxf(x0, (float)d->sx); b[1] = fmaxf(y0, (float)d->sy);
    b[2] = fminf(x1, (float)(d->sx + d->sw)); b[3] = fminf(y1, (float)(d->sy + d->sh));
    return b[2] > b[0] && b[3] > b[1];
}
/* --cpd 1: queue entries into r inside b, unread since queued: dropped */
static void cpd_kill(BeRt *r, const float *b)
{
    int o = 0, nk = 0, ns = 0;
    for (int k = 0; k < gq_n; k++) {
        const int into = gq[k].d.rt == r, in = gq[k].cb[0] >= b[0] && gq[k].cb[1] >= b[1] && gq[k].cb[2] <= b[2] &&
                                                gq[k].cb[3] <= b[3];
        if (into && (in || gq[k].cb[0] >= gq[k].cb[2] || gq[k].cb[1] >= gq[k].cb[3]) && gq[k].rd == r->cp_rd) {
            nk++; ns += gq[k].spec;
            continue;
        }
        if (into) {                                /* (census: a live entry left) */
            static int nlog;
            if (nlog++ < 8) LOG("CPD f%llu: entry %d into %dx%d kept: box %.2f %.2f %.2f %.2f over %.2f %.2f %.2f %.2f rd %u/%u "
                                "spec %d blit %d\n", (unsigned long long)hle_frame, k, r->w, r->h, (double)gq[k].cb[0],
                                (double)gq[k].cb[1], (double)gq[k].cb[2], (double)gq[k].cb[3], (double)b[0], (double)b[1],
                                (double)b[2], (double)b[3], gq[k].rd, r->cp_rd, gq[k].spec, gq[k].blit);
        }
        if (o != k) gq[o] = gq[k];
        o++;
    }
    if (!nk) return;
    gq_n = o;
    gq_ncp = 0;
    for (int k = 0; k < gq_n; k++) gq_ncp += !gq[k].blit && gq[k].d.tex_rt != NULL && gq[k].d.tex_rt != gq[k].d.rt;
    if (ns) r->cp_spec = 0;
    if (!gq_n) { gq_top = 0; gq_nrt = 0; gq_ntx = 0; }
    r->cp_dep = sc_epoch;
    cnt_cpd1[0]++; cnt_cpd1[1] += (uint64_t)nk; cnt_cpd1[3] += (uint64_t)ns;
}
/* 1: the draw is queued (not drawn now) */
static int gq_take(const BeDraw *d, BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                   const BeNative *u, int placed)
{
    if (gq_flushing) return 0;
    if (gq_int) { if (srt && s_ms && srt != d->rt) cnt_gqr[9]++; return 0; }
    const int gs = !u && !du2 && !dr_char && !dr_i32 && !dr_lit && (placed == 0 || placed == 1) && v;
    const int open = srt && s_ms && szb && srt != r;   /* (a draw elsewhere while the multisampled frame is open) */
    int ok = open && gs && !d->zb && !ff12_fb_cur && !d->pal_rt && d->nrun <= 1 && !d->dof &&
             !d->shuf && !d->date && (!idx || vbytes % sizeof(Vtx) == 0) && (!d->tex_rt || d->tex_rt == srt);
    int copy = ok && d->tex_rt == srt;             /* (bit 1: a copy of the open frame) */
    int spec = 0;
    if (ff12_cpd & 1) {                            /* --cpd 1: drawing into r found dead; a guess */
        float ob[4];
        if (gq_n && r != srt && gq_isrt(r)) {
            if (cpd_over(d, r, v, idx, n, gs, ob)) cpd_kill(r, ob);
            else cnt_cpd1[5]++;
        }
        if (copy && r->cp_ep != sc_epoch && r->cp_dep && sc_epoch - r->cp_dep <= 3u && !r->cp_spec) spec = 1;
        if (copy) r->cp_ep = sc_epoch;
    }
    if (copy && !spec && (!(ff12_gp4 & 2) || !gq_prev(r) || (r->gq_lep >= r->gq_xep && r->gq_lep != sc_epoch))) ok = 0;   /* (bit 1:
                                                      every other present - the one after an exact copy; a late copy
                                                      samples the frame with its effects, and sampled again by them
                                                      it would feed back: the fog went white, device 1124-0108) */
    if (copy && ok && !spec) r->gq_lep = sc_epoch;
    if (d->tex_rt && d->tex_rt == srt && open && !ok && (ff12_gp4 & 2)) r->gq_xep = sc_epoch;   /* (an exact copy) */
    if (open && !ok) {                             /* (census: why not) */
        int w = gq_why(d, gs, vbytes, idx);
        cnt_gqr[w]++;
        static int nlog;
        if (nlog++ < 24) LOG("GP4 not queued f%llu: why %d rt %dx%d native %d placed %d char %d du2 %d lit %d i32 %d zb %d fb %d "
                             "nrun %d dof %d shuf %d date %d tex_rt %d n %d\n", (unsigned long long)hle_frame, w, r->w, r->h, u != NULL,
                             placed, dr_char, du2 != NULL, dr_lit, dr_i32, d->zb != NULL, ff12_fb_cur, d->nrun, d->dof, d->shuf,
                             d->date, d->tex_rt != NULL, n);
    }
    if (gq_n) {                                    /* the queue's flush points */
        int smp = (d->tex_rt && gq_isrt(d->tex_rt)) || (d->pal_rt && gq_isrt(d->pal_rt));
        if (smp && d->tex_rt && d->tex_rt->cp_spec) {   /* (--cpd 1: a guess read - drawn first, late; no more guesses) */
            cnt_cpd1[4]++; d->tex_rt->cp_dep = 0;
        } else if (smp && (ff12_gp4 & 2) && r == srt && !d->pal_rt && gq_prev(d->tex_rt)) { cnt_gq[3]++; smp = 0; }   /* (bit 1:
                                                      the previous present's content, sampled as it is) */
        if (smp) gq_flush(1);
        else if (!ok && r != srt) gq_flush(2);     /* (a queued target's or a third target's draw that cannot wait) */
        else if (r == srt && !d->zb && gq_ncp) gq_flush(2);   /* (bit 1: the frame's 3D gives way to 2D - the HUD - so
                                                      the queued copies sample the 3D without it) */
    }
    if (!ok) return 0;
    if (!gq_isrt(r)) {
        if (gq_nrt == GQ_RT) { gq_flush(7); }
        gq_rt[gq_nrt++] = r;
    }
    const void *tx[3] = {d->tex, d->pal, d->pidx};
    for (int k = 0; k < 3; k++)
        if (tx[k] && !gq_reft(tx[k])) {
            if (gq_ntx == GQ_TX) { cnt_gq[6]++; gq_flush(7); return 0; }
            gq_tx[gq_ntx++] = tx[k];
        }
    size_t ib = idx ? (size_t)n * 2 : 0;
    size_t need = ((vbytes + 15) & ~(size_t)15) + ((ib + 15) & ~(size_t)15);
    if (need > GQ_VB) { cnt_gq[6]++; gq_flush(7); return 0; }
    if (gq_n == GQ_MAX || gq_top + need > GQ_VB) {
        gq_flush(7);
        gq_rt[gq_nrt++] = r;                       /* (the queue now empty: this draw's own) */
        for (int k = 0; k < 3; k++) if (tx[k]) gq_tx[gq_ntx++] = tx[k];
    }
    gq[gq_n].d = *d;
    gq[gq_n].blit = 0;
    gq[gq_n].vo = gq_top; gq[gq_n].vb = (uint32_t)vbytes;
    memcpy(gq_v + gq_top, v, vbytes);
    gq_top += (uint32_t)((vbytes + 15) & ~(size_t)15);
    gq[gq_n].idx = idx != NULL;
    if (idx) { gq[gq_n].io = gq_top; memcpy(gq_v + gq_top, idx, ib); gq_top += (uint32_t)((ib + 15) & ~(size_t)15); }
    gq[gq_n].n = n;
    gq[gq_n].spec = (uint8_t)spec;
    gq[gq_n].rd = r->cp_rd;
    if (ff12_cpd & 1) cpd_box(d, (const Vtx *)v, idx, n, gq[gq_n].cb);
    else gq[gq_n].cb[0] = gq[gq_n].cb[2] = 0;
    if (spec) { r->cp_spec = 1; cnt_cpd1[2]++; }
    gq_n++;
    gq_ncp += copy;
    cnt_gq[copy ? 1 : 0]++;
    return 1;
}
/* --gp4 bit 0: be_rt_write's rectangle (GS memory's pixels uploaded into a target - the work target's 33 rectangles a
   present in g9 / g2) while the multisampled frame is open: queued as a draw of the queue (its pixels kept in the queue),
   drawn by be_rt_write itself when the queue is */
static int gq_blit(BeRt *r, int x, int y, int w, int h, const uint32_t *px)
{
    if (!(ff12_gp4 & 1) || gq_flushing || gq_int || !srt || !s_ms || !szb || srt == r || ff12_gpu_rtsync == 2 || (w & 7) ||
        w <= 0 || h <= 0)
        return 0;
    size_t need = ((size_t)w * h * 4 + 15) & ~(size_t)15;
    if (need > GQ_VB / 2) { cnt_gq[6]++; return 0; }
    if (gq_n == GQ_MAX || gq_top + need > GQ_VB || (!gq_isrt(r) && gq_nrt == GQ_RT)) gq_flush(7);
    if (!srt || !s_ms || srt == r) return 0;       /* (the flush closed the frame: as before) */
    if (!gq_isrt(r)) gq_rt[gq_nrt++] = r;
    memset(&gq[gq_n].d, 0, sizeof gq[gq_n].d);
    gq[gq_n].d.rt = r;
    gq[gq_n].blit = 1; gq[gq_n].bx = x; gq[gq_n].by = y; gq[gq_n].bw = w; gq[gq_n].bh = h;
    gq[gq_n].cb[0] = (float)x; gq[gq_n].cb[1] = (float)y; gq[gq_n].cb[2] = (float)(x + w); gq[gq_n].cb[3] = (float)(y + h);
    gq[gq_n].spec = 0; gq[gq_n].rd = r->cp_rd;
    gq[gq_n].vo = gq_top;
    memcpy(gq_v + gq_top, px, (size_t)w * h * 4);
    gq_top += (uint32_t)need;
    gq_n++;
    cnt_gq[7]++;
    return 1;
}
/* --charbatch 1 (agent charbatch): a character batch's sub-draws drawn from uniform blocks of our own in the vertex
   arena instead of the default uniform buffers GXM reserves per draw. A sub-draw's vertex block (the batch's mode-2
   uniforms from a template made once per batch, its skin / clip and palette) is written once and bound with
   sceGxmSetVertexDefaultUniformBuffer for both alpha-test passes; the fragment block is written once a pass; neighbours
   with the same uniforms, cull and program whose indices follow on are one sceGxmDraw; the cull mode is set only when it
   changes. The same draws, in the same order, with the same uniform values: exact. --charbatch 0: set_uniforms per
   sub-draw and pass (the A/B switch) */
extern int ff12_charbatch;                         /* (ff12_gpu.c) */
extern int ff12_envbatch;                          /* (ff12_gpu.c) */
static uint64_t cnt_cb[6];                         /* batches, sub-draws, groups (vertex blocks), sceGxmDraws, fragment
                                                      blocks, batches left to the old path */
static float cb_tmpl[2][1024];                     /* the batch's vertex block per program form (0 full, 1 small) */
static int cb_tsz[2] = {-1, -1};                   /* their sizes (bytes; -1: not known yet) */
static int cb_fsz(const Fs *f)                     /* a fragment program's default block: its last uniform's end (bytes) */
{
    const int16_t o[9] = {f->o_tsize, f->o_toff, f->o_mode, f->o_clamp, f->o_atest, f->o_afix, f->o_palon, f->o_sc, f->o_fogc};
    static const int nc[9] = {4, 4, 4, 4, 4, 1, 1, 4, 4};
    int e = 0;
    for (int i = 0; i < 9; i++) if (o[i] >= 0 && o[i] + nc[i] > e) e = o[i] + nc[i];
    return e * 4;
}
/* --chdbg 1 (lane CH, DEBUG bound - wrong picture): a character draw that follows another on the same open scene, with no
   other draw between and the same BeDraw but for the texture, is drawn with that draw's resolved GXM state (programs,
   texture, depth, alpha-test pass) and its own uniforms and sub-draws - draw_any_'s set-up skipped (only the texture
   is wrong). The ceiling of a char-run submit's set-up saving */
extern int ff12_chdbg;
static uint32_t dra_seq;                           /* (draw_any_ entries) */
static struct {
    int ok; BeRt *r; uint32_t ep, seq; BeDraw d;   /* (d: the draw's state, its texture pointer cleared) */
    const Fs *f, *f2; SceGxmFragmentProgram *fp, *fp2, *fpf, *fp2f;
    SceGxmTexture tx, tx0; float at[4]; int tp; SceGxmDepthFunc df1, df2; SceGxmDepthWriteMode zw;
} chs;
static uint64_t cnt_chs[2];                        /* char draws through the kept set-up, through draw_any_ */
static int cb_ok(const Fs *f, const Fs *f2)
{
    if (ff12_charbatch <= 0 || !ff12_gpu_gxmcache || !vfast[5] || (vprog_cs[1] && !vfast[7]) || !f->fast ||
        (f2 && !f2->fast)) { cnt_cb[5]++; return 0; }
    if (cb_tsz[0] < 0)
        for (int k = 0; k < 2; k++) {
            unsigned s = vsc_progs[k] ? sceGxmProgramGetDefaultUniformBufferSize(vsc_progs[k]) : 0;
            cb_tsz[k] = s <= sizeof cb_tmpl[k] ? (int)s : 0;
        }
    if (!cb_tsz[0] || (vprog_cs[1] && !cb_tsz[1])) { cnt_cb[5]++; return 0; }
    return 1;
}
static void cb_frag(float *fb, const BeDraw *d, const float *atest, const Fs *f)
{
    if (f->o_tsize >= 0) UW(fb, f->o_tsize, d->tsize, 4);
    if (f->o_toff >= 0) UW(fb, f->o_toff, d->toff, 4);
    if (f->o_mode >= 0) UW(fb, f->o_mode, d->mode, 4);
    if (f->o_clamp >= 0) UW(fb, f->o_clamp, d->clampr, 4);
    if (f->o_atest >= 0) UW(fb, f->o_atest, atest, 4);
    if (f->o_afix >= 0) UW(fb, f->o_afix, &d->afix, 1);
    if (f->o_palon >= 0) UW(fb, f->o_palon, &d->palon, 1);
    if (f->o_fogc >= 0) UW(fb, f->o_fogc, d->fogc, 4);   /* (--fog) */
    if (f->o_sc >= 0) {
        float s[4] = {(float)d->sx, (float)d->sy, (float)(d->sx + d->sw), (float)(d->sy + d->sh)};
        if (d->sx <= 0 && d->sy <= 0 && d->sx + d->sw >= d->rt->w && d->sy + d->sh >= d->rt->h) s[0] = -1.0f;   /* all */
        UW(fb, f->o_sc, s, 4);
    }
}
static void cb_vtmpl(int k, const BeDraw *d)       /* form k's template: everything but u_skin, u_clip, u_bpal */
{
    float *t = cb_tmpl[k];
    const int16_t *o = vo_c[k];
    float sc[2] = {2.0f / (float)d->rt->w, 2.0f / (float)d->rt->h};
    UW(t, o[0], sc, 2);
    for (int i = 0; i < 4; i++) UW(t, o[1 + i], du2->m + 4 * i, 4);
    for (int i = 0; i < 6; i++) UW(t, o[5 + i], du2->l + 4 * i, 4);
    for (int i = 0; i < 7; i++) UW(t, o[11 + i], du2->k + 4 * i, 4);
    UW(t, o[18], du2->par, 4);
    UW(t, o[19], du2->xf, 4);
    UW(t, o[21], du2->env, 4);
}
static int cb_same(const BeCharSub *a, const BeCharSub *b, int wa, int wb)   /* b drawn in a's draw */
{
    return wa == wb && a->nmat == b->nmat && a->cull == b->cull &&
           !memcmp(a->skin, b->skin, sizeof a->skin) && !memcmp(a->clip, b->clip, sizeof a->clip) &&
           (a->pal == b->pal || !memcmp(a->pal, b->pal, 64u * (unsigned)a->nmat));
}
static void cb_draw(const BeDraw *d, const Fs *f, const Fs *f2, SceGxmFragmentProgram *fp, SceGxmFragmentProgram *fp2,
                    SceGxmFragmentProgram *fpf, SceGxmFragmentProgram *fp2f, const SceGxmTexture *tx,
                    const SceGxmTexture *tx0, const float *at, int tp, SceGxmDepthFunc df1, SceGxmDepthFunc df2,
                    SceGxmDepthWriteMode zw, const uint8_t *ixb, int n)
{
    static void *gub[256];                         /* a group's vertex block */
    static const uint8_t *gix[256];                /* its first index */
    static uint32_t gni[256];
    static uint8_t gw[256], gcull[256];
    extern int ff12_ccull_opt;
    const int small = dr_char;                     /* (the batch's program: 2 small, 1 full) */
    int ng = 0, tm[2] = {0, 0};
    const BeCharSub *last = NULL;
    cnt_cb[0]++;
    for (int k = 0; k < dr_nsub && ng < 256; k++) {   /* the groups and their vertex blocks */
        const BeCharSub *sb = &dr_subs[k];
        if (!sb->ni || sb->nmat <= 0 || sb->nmat > BE_CHAR_MAXMAT || (!sb->gi && (!ixb || sb->i0 + sb->ni > (uint32_t)n))) continue;
        const uint8_t *sx = sb->gi ? (const uint8_t *)sb->gi : ixb + 4 * (size_t)sb->i0;
        cnt_cb[1]++;
        int want = small == 2 && !CC_FULL(sb) ? 2 : 1;
        if (want == 1 && small == 2 && !fpf) want = 2;   /* (no full fragment program: as the old loop, the small one) */
        if (ng && cb_same(last, sb, gw[ng - 1], want) && gix[ng - 1] + 4 * (size_t)gni[ng - 1] == sx) {
            gni[ng - 1] += sb->ni;
            last = sb;
            continue;
        }
        last = sb;
        int fk = want - 1;                         /* (the form: 0 full, 1 small) */
        if (!tm[fk]) { cb_vtmpl(fk, d); tm[fk] = 1; }
        float *t = cb_tmpl[fk];
        const int16_t *o = vo_c[fk];
        UW(t, o[20], sb->skin, 4);
        if (!fk) UW(t, o[22], sb->clip, 4);
        int po = vo_cpal[fk], pn = 16 * (fk ? CC_SMALLMAT : BE_CHAR_MAXMAT), tot = cb_tsz[fk] / 4;
        float *ub = arena_get((size_t)cb_tsz[fk]);
        if (!ub) break;
        memcpy(ub, t, (size_t)po * 4);
        memcpy(ub + po, sb->pal, 64u * (unsigned)sb->nmat);
        if (po + pn < tot) memcpy(ub + po + pn, t + po + pn, (size_t)(tot - po - pn) * 4);
        gub[ng] = ub; gix[ng] = sx; gni[ng] = sb->ni; gw[ng] = (uint8_t)want; gcull[ng] = (uint8_t)sb->cull;
        ng++;
        cnt_cb[2]++;
    }
    int cull = 0;
    for (int pass = 0; pass < (fp2 ? 2 : 1); pass++) {
        const Fs *ff = pass ? f2 : f;
        if (dr_char != small) {                    /* (the batch's program again after a full one) */
            dr_char = small;
            sceGxmSetVertexProgram(CTX, vprog_cs[small - 1]);
            vp_cur = small == 2 ? 8 : 6;
        }
        if (pass) {
            gc_fp(fp2);
            if (tp == 8) gc_depth(SCE_GXM_DEPTH_FUNC_NEVER, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
            else if (df2 != df1) gc_depth(df2, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);   /* (--twopass2 1) */
            else if (d->pass2 != 1) gc_dwrite(SCE_GXM_DEPTH_WRITE_DISABLED);
        } else gc_fp(fp);
        if (ff->s_tex >= 0) gc_tex((unsigned)ff->s_tex, is_uber(ff) ? tx0 : tx);
        if (ff->s_pal >= 0) gc_tex((unsigned)ff->s_pal, d->pal ? &d->pal->tex : &dummy_tex);
        gpal_bind(d, ff);
        int fsz = cb_fsz(ff);
        float *fb = fsz ? arena_get((size_t)fsz) : NULL;
        if (fsz && !fb) break;
        if (fb) { cb_frag(fb, d, pass ? at : d->atest, ff); cnt_cb[4]++; }
        for (int g = 0; g < ng; g++) {
            int want = gw[g];
            if (want != dr_char) {                 /* (the full / small program for this one) */
                dr_char = want;
                sceGxmSetVertexProgram(CTX, vprog_cs[want - 1]);
                vp_cur = want == 2 ? 8 : 6;
                gc_fp(want == 2 ? (pass ? fp2 : fp) : (pass ? fp2f : fpf));
            }
            if (want == 1) cnt_cc_full++;
            if (gcull[g] != cull) {                /* (--nchar 3: window coordinates are GS coordinates, y down: a positive
                                                      shoelace area is clockwise on the screen; --ccull 2 the other way) */
                cull = gcull[g];
                int cw = (cull == 1) ^ (ff12_ccull_opt == 2);
                sceGxmSetCullMode(CTX, !cull ? SCE_GXM_CULL_NONE : cw ? SCE_GXM_CULL_CW : SCE_GXM_CULL_CCW);
            }
            sceGxmSetVertexDefaultUniformBuffer(CTX, gub[g]);
            if (fb) sceGxmSetFragmentDefaultUniformBuffer(CTX, fb);
            if (!ff12_gpu_null) {
                uint64_t bt = bx_t0();
                sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U32, gix[g], gni[g]);
                bx_add(1, bt);
            }
            cnt_cb[3]++;
            dr_n++;
            se_draws++;
        }
    }
    if (cull) sceGxmSetCullMode(CTX, SCE_GXM_CULL_NONE);
}
/* --envbatch 1 (agent envbatch): an environment batch (--cenv's kind 3: the native program indexed by 32 bits) drawn from
   uniform blocks of our own in the vertex arena instead of the two default uniform buffers GXM reserves per sceGxmDraw
   (vertex + fragment, for each run and each alpha-test pass). A run's vertex block (scale, matrix, cs, par, xf: the
   run's own uniforms) is written once and bound for both passes (and kept for the next run when its uniforms are the
   same); a pass's fragment block is written once for the batch. The same draws, in the same order, with the same
   uniform values: exact. --envbatch 0: set_uniforms per draw (the A/B switch) */
static uint64_t cnt_eb[6];                         /* batches, draws, vertex blocks, fragment blocks, vertex blocks shared with the
                                                      run before, batches left to set_uniforms */
static float eb_tmpl[64];
static int eb_tsz = -1;                            /* the native program's default block (bytes; 0: unusable) */
static int eb_ok(const Fs *f, const Fs *f2)
{
    if (ff12_envbatch <= 0 || !ff12_gpu_gxmcache || !vfast[1] || !f->fast || (f2 && !f2->fast)) { cnt_eb[5]++; return 0; }
    if (eb_tsz < 0) {
        unsigned s = vsn_prog ? sceGxmProgramGetDefaultUniformBufferSize(vsn_prog) : 0;
        eb_tsz = s && s <= sizeof eb_tmpl ? (int)s : 0;
    }
    if (!eb_tsz) { cnt_eb[5]++; return 0; }
    return 1;
}
/* --cutz 128 (lane CUTZ, default 0; exact): an env run whose alpha test can never pass (ff12_gpu.c env_ate_free's range of
   texel alpha x vertex alpha, a level to spare, all below / outside AREF: BeDraw.nevm) draws nothing in its first pass -
   every fragment is discarded, no colour, no depth - so that pass is not drawn (only the failing pixels' pass, or nothing
   for a KEEP test). The census (host, Nabudis hall / King Bomb) put 51 % / 26 % of the env class's depth-passing
   first-pass fragments in such runs: soft layers whose alpha never reaches 0x60 */
extern int ff12_cutz;
static uint64_t cnt_cznev[2];                      /* first passes not drawn: two-pass runs, whole KEEP draws */
static inline int cz_nev(const BeDraw *d, int nrun, int k)
{
    return (ff12_cutz & 128) && d->nevm && d->atest[0] > 0.5f &&
           (nrun > 1 ? k < 64 && (d->nevm >> k & 1) : d->nrun <= 1 ? (int)(d->nevm & 1) : d->nevm == ~0ull);
}
static void eb_draw(const BeDraw *d, const Fs *f, const Fs *f2, SceGxmFragmentProgram *fp, SceGxmFragmentProgram *fp2,
                    const SceGxmTexture *tx, const SceGxmTexture *tx0, const float *at, int tp, SceGxmDepthFunc df1,
                    SceGxmDepthFunc df2, SceGxmDepthWriteMode zw, int nrun, void *const *rid, const void *id, int n,
                    const BeNative *u)
{
    float *fb[2] = {NULL, NULL};
    for (int pass = 0; pass < (fp2 ? 2 : 1); pass++) {   /* the fragment blocks, once a pass */
        const Fs *ff = pass ? f2 : f;
        int fsz = cb_fsz(ff);
        if (!fsz) continue;
        fb[pass] = arena_get((size_t)fsz);
        if (!fb[pass]) return;
        cb_frag(fb[pass], d, pass ? at : d->atest, ff);
        cnt_eb[3]++;
    }
    cnt_eb[0]++;
    const float sc[2] = {2.0f / (float)d->rt->w, 2.0f / (float)d->rt->h};
    void *vb = NULL;
    const BeNative *vu = NULL;
    for (int k = 0; k < nrun; k++) {
        int i0 = nrun > 1 && k ? d->run[k - 1] : 0, i1 = nrun > 1 && k < nrun - 1 ? d->run[k] : n;
        const void *ix = nrun > 1 ? (const void *)rid[k] : id;
        if (i1 <= i0) continue;
        const BeNative *uk = d->runu && nrun > 1 ? &d->runu[k] : u;   /* (--envsub: the run's own uniforms) */
        if (!vb || !(uk == vu || !memcmp(uk, vu, sizeof *uk))) {   /* this run's vertex block */
            float *t = eb_tmpl;
            UW(t, vo_n[0], sc, 2);
            for (int i = 0; i < 4; i++) UW(t, vo_n[1 + i], uk->m + 4 * i, 4);
            UW(t, vo_n[5], uk->cs, 4);
            UW(t, vo_n[6], uk->par, 4);
            UW(t, vo_n[7], uk->xf, 4);
            UW(t, vo_n[8], uk->fog, 4);
            vb = arena_get((size_t)eb_tsz);
            if (!vb) return;
            memcpy(vb, t, (size_t)eb_tsz);
            vu = uk;
            cnt_eb[2]++;
        } else cnt_eb[4]++;
        if (k && (tp == 8 || df2 != df1)) gc_depth(df1, zw);   /* (--twopass2 1: its function too) */
        else if (k) gc_dwrite(zw);                 /* the first pass's state again */
        uint64_t bt;
        if (__builtin_expect(ff12_cutz & 128, 0) && (fp2 ? 1 : !d->pass2 && !d->onepass) && cz_nev(d, nrun, k)) cnt_cznev[fp2 ? 0 : 1]++;   /* (--cutz 128) */
        else {
        gc_fp(fp);
        if (f->s_tex >= 0) gc_tex((unsigned)f->s_tex, is_uber(f) ? tx0 : tx);
        if (f->s_pal >= 0) gc_tex((unsigned)f->s_pal, d->pal ? &d->pal->tex : &dummy_tex);
        gpal_bind(d, f);
        sceGxmSetVertexDefaultUniformBuffer(CTX, vb);
        if (fb[0]) sceGxmSetFragmentDefaultUniformBuffer(CTX, fb[0]);
        bt = bx_t0();
        if (!ff12_gpu_null) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U32, ix, (unsigned)(i1 - i0));
        bx_add(1, bt);
        cnt_eb[1]++;
        dr_n++;
        se_draws++;
        }
        if (fp2) {                                 /* the pixels that failed the alpha test */
            gc_fp(fp2);
            if (tp == 8) gc_depth(SCE_GXM_DEPTH_FUNC_NEVER, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
            else if (df2 != df1) gc_depth(df2, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);   /* (--twopass2 1) */
            else if (d->pass2 != 1) gc_dwrite(SCE_GXM_DEPTH_WRITE_DISABLED);
            if (f2->s_tex >= 0) gc_tex((unsigned)f2->s_tex, is_uber(f2) ? tx0 : tx);
            if (f2->s_pal >= 0) gc_tex((unsigned)f2->s_pal, d->pal ? &d->pal->tex : &dummy_tex);
            gpal_bind(d, f2);
            sceGxmSetVertexDefaultUniformBuffer(CTX, vb);
            if (fb[1]) sceGxmSetFragmentDefaultUniformBuffer(CTX, fb[1]);
            bt = bx_t0();
            if (!ff12_gpu_null) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U32, ix, (unsigned)(i1 - i0));
            bx_add(1, bt);
            cnt_eb[1]++;
        }
    }
}
/* (--gsprof 1, debug: a character batch's setup in draw_any_ as zones cb_s0..3) */
static int cbz_slot[4] = {-1, -1, -1, -1}, evz_slot[4] = {-1, -1, -1, -1}, cbz_prev = -1;
#define CBZ(i, name) do { if ((dr_char || dr_i32) && ff12_gz_on) { if (cbz_prev >= 0) ff12_gz_end(&cbz_prev); \
    cbz_prev = dr_char ? ff12_gz_enter(&cbz_slot[i], name) : ff12_gz_enter(&evz_slot[i], "ev_s" #i); } } while (0)
#define CBZ_END() do { if (cbz_prev >= 0) { ff12_gz_end(&cbz_prev); cbz_prev = -1; } } while (0)
/* (batch 11 MD) the depth scene d is about to open: 0 its draw writes the depth of every sample of the target (see
   --mdload); else why not: 1 not GS vertices, 2 the depth state (no write, or a test), 3 something may discard, 4 not
   a rectangle over the whole scissor box R, 5 a vertex's z / w (clipped, or w not a w), 7 depth / stencil written
   outside R before (md_tb) */
static int md_cls(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                  const BeNative *u, int placed, int ms)
{
    if (u || du2 || dr_char || dr_i32 || (placed != 0 && placed != 1) || !v || d->rv || d->atl || d->fog == 3) return 1;
    if (!d->zwrite || (d->depth != DT_OFF && d->depth != DT_ALWAYS)) return 2;
    if (d->atest[0] != 0.0f || d->pass2 || (d->date && !ms) || d->shuf || d->dof || (d->sten & 3) || (d->sten2 & 3) ||
        dr_vp1) return 3;
    const int R0x = d->sx < 0 ? 0 : d->sx, R0y = d->sy < 0 ? 0 : d->sy;   /* R: the scissor box inside the target */
    const int R1x = d->sx + d->sw > r->w ? r->w : d->sx + d->sw, R1y = d->sy + d->sh > r->h ? r->h : d->sy + d->sh;
    if (R1x <= R0x || R1y <= R0y) return 4;
    const BeZb *z = d->zb;
    const int16_t *tb = z->md_tb[z->ms && !ms];    /* (per plane: the samples, or --msaamenu's 1x twin) */
    if (tb[0] < tb[2] && (tb[0] < R0x || tb[1] < R0y || tb[2] > R1x || tb[3] > R1y))
        return 7;                                  /* (written outside R before) */
    const Vtx *vt = (const Vtx *)v;
    int nv = (int)(vbytes / sizeof(Vtx));
    if (n < 6 || n % 6 || n > 6 * 64) return 4;
    if (!idx && n > nv) return 4;
    const float b = ms && (ff12_msaavp == 1 || ff12_msaavp == 4) ? -(0.5f - 1.0f / 64.0f) : 0.0f;   /* (vp_set's) */
    float rx[64][4];                               /* each quad's x0 y0 x1 y1, window coordinates */
    int nq = n / 6;
    for (int q = 0; q < nq; q++) {
        const Vtx *p[6];
        for (int k = 0; k < 6; k++) {
            int i = idx ? idx[q * 6 + k] : q * 6 + k;
            if (i >= nv) return 4;
            p[k] = &vt[i];
            if (!(p[k]->z >= 0.0f && p[k]->z <= 1.0f) || p[k]->w != 1.0f) return 5;
        }
        float x0 = p[0]->x, x1 = p[0]->x, y0 = p[0]->y, y1 = p[0]->y;
        for (int k = 1; k < 6; k++) {
            if (p[k]->x < x0) x0 = p[k]->x;
            if (p[k]->x > x1) x1 = p[k]->x;
            if (p[k]->y < y0) y0 = p[k]->y;
            if (p[k]->y > y1) y1 = p[k]->y;
        }
        if (!(x0 < x1 && y0 < y1)) return 4;
        int miss[2];                               /* each triangle: three distinct corners; the one it lacks */
        for (int t = 0; t < 2; t++) {
            int seen = 0;
            for (int k = 0; k < 3; k++) {
                const Vtx *c = p[t * 3 + k];
                if ((c->x != x0 && c->x != x1) || (c->y != y0 && c->y != y1)) return 4;
                seen |= 1 << ((c->x == x1) | (c->y == y1) << 1);
            }
            if (__builtin_popcount(seen) != 3) return 4;
            miss[t] = __builtin_ctz(~seen & 15);
        }
        if ((miss[0] ^ miss[1]) != 3) return 4;   /* (the two lack opposite corners: together the rectangle) */
        rx[q][0] = x0 + b; rx[q][1] = y0 + b; rx[q][2] = x1 + b; rx[q][3] = y1 + b;
    }
    /* the rectangles cover every sample of R: each spans R's whole height and their x ranges chain over R's width
       (columns), or the same with rows. Multisampled: the samples lie inside the pixels, so edges on R's edges cover
       them; 1x: the pixel centres (R0 + 0.5 .. R1 - 0.5) must be inside */
    const float t = ms ? 0.0f : 0.5f - 1.0f / 1024.0f;
    const float Rb[4] = {(float)R0x + t, (float)R0y + t, (float)R1x - t, (float)R1y - t};
    for (int axis = 0; axis < 2; axis++) {
        const int a = axis, o = 1 - axis;          /* (a: the chained axis) */
        float reach = Rb[a];
        int ok = 1;
        uint64_t used = 0;
        for (int q = 0; q < nq; q++) if (rx[q][o] > Rb[o] || rx[q][o + 2] < Rb[o + 2]) { ok = 0; break; }
        if (!ok) continue;
        for (int pass = 0; pass < nq && reach < Rb[a + 2]; pass++) {   /* (extend the covered prefix up to reach) */
            int got = 0;
            for (int q = 0; q < nq; q++)
                if (!(used >> q & 1) && rx[q][a] <= reach && rx[q][a + 2] > reach) { reach = rx[q][a + 2]; used |= 1ull << q; got = 1; }
            if (!got) break;
        }
        if (reach >= Rb[a + 2]) return 0;
    }
    return 4;
}
/* (batch 11 MD: the box draw d may write depth / stencil in, grown into its plane's md_tb; the slow path of md_boxq) */
static void __attribute__((noinline)) md_box(const BeDraw *d, BeRt *r, int native)
{
    int sw = szb->smem && ((d->sten & 3) == 1 || (d->sten2 & 3) == 1);   /* (:= 0 keeps the memset's 0 where it was) */
    if (sw && ff12_mdload == 2 && mz_stok()) { sw = 0; cnt_mz[3] += (uint64_t)!d->zwrite; }   /* (--mdload 2: the stencil is dead at scene starts) */
    if (d->zwrite || sw) {
        int b[4] = {0, 0, r->w, r->h};
        /* (the whole target only where a pixel outside the scissor may be kept, not discarded: --twopass's reading
           second pass, V_P2 - 1x, FB_ONLY / RGB_ONLY, which writes no depth, but a stencil op would apply) */
        if (!(!s_ms && d->pass2 && sw) && !d->shuf && !d->dof) {
            if (d->sx > 0) b[0] = d->sx;
            if (d->sy > 0) b[1] = d->sy;
            if (d->sx + d->sw < r->w) b[2] = d->sx + d->sw;
            if (d->sy + d->sh < r->h) b[3] = d->sy + d->sh;
        }
        int16_t *tb = szb->md_tb[szb->ms && !s_ms];
        if (ff12_mdcen && b[0] < b[2] && b[1] < b[3] && (tb[0] >= tb[2] || b[0] < tb[0] || b[1] < tb[1] || b[2] > tb[2] || b[3] > tb[3])) {
            static int nlog;                   /* (census: what grows the written box) */
            if (nlog++ < 24) LOG("MDCEN f%llu: depth/stencil written box of a %dx%d depth buffer%s grows by %d %d %d %d (zwrite %d "
                                 "sten %d/%d pass2 %d date %d shuf %d dof %d sc %d %d %d %d native %d char %d)\n",
                                 (unsigned long long)hle_frame, szb->w, szb->h, szb->ms ? (s_ms ? " (4x)" : " (1x twin)") : "",
                                 b[0], b[1], b[2], b[3], d->zwrite, d->sten, d->sten2, d->pass2, d->date, d->shuf, d->dof,
                                 d->sx, d->sy, d->sw, d->sh, native, dr_char);
        }
        if (b[0] < b[2] && b[1] < b[3]) {
            if (tb[0] >= tb[2]) { tb[0] = (int16_t)b[0]; tb[1] = (int16_t)b[1]; tb[2] = (int16_t)b[2]; tb[3] = (int16_t)b[3]; }
            else {
                if (b[0] < tb[0]) tb[0] = (int16_t)b[0];
                if (b[1] < tb[1]) tb[1] = (int16_t)b[1];
                if (b[2] > tb[2]) tb[2] = (int16_t)b[2];
                if (b[3] > tb[3]) tb[3] = (int16_t)b[3];
            }
        }
    }
}
/* (batch 14 MZ1b: md_box only for draws that may grow the box: depth or stencil writes, and of those not again for the
   draw before's scissor on the same target / plane - md_tb only grows, so the same box again changes nothing) */
static int md_box_on = -1;                         /* (--mdload / --mdcen / --zview 1: the box is kept; -1 not known yet) */
static inline void md_boxq(const BeDraw *d, BeRt *r, int native)
{
    if (__builtin_expect(md_box_on != 0, 0)) {
        if (md_box_on < 0) md_box_on = (ff12_mdload | ff12_mdcen | (ff12_zview & 1)) != 0;
        if (!md_box_on || !szb || !d->zb) return;
        const int st = (d->sten | d->sten2) & 3;   /* (a stencil code: md_box decides) */
        if (!d->zwrite && !st) return;
        if (!st && !d->shuf && !d->dof && ff12_mdprof <= 1 && szb == md_lz && r == md_lr && s_ms == md_lms &&
            d->sx == md_lsc[0] && d->sy == md_lsc[1] && d->sw == md_lsc[2] && d->sh == md_lsc[3]) return;
        for (int k = 0; k < (ff12_mdprof > 1 ? ff12_mdprof : 1); k++) { __asm__ volatile("" ::: "memory"); md_box(d, r, native); }   /* (--mdprof: repeats) */
        if (!st && !d->shuf && !d->dof) { md_lz = szb; md_lr = r; md_lms = s_ms; md_lsc[0] = d->sx; md_lsc[1] = d->sy; md_lsc[2] = d->sw; md_lsc[3] = d->sh; }
    }
}
static void md_open(const BeDraw *d, BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                    const BeNative *u, int placed)
{
    BeZb *z = d->zb;
    const int ms = zb_ms(z);
    int c = md_cls(d, r, v, vbytes, idx, n, u, placed, ms);
    for (int k = 1; k < ff12_mdprof; k++) { __asm__ volatile("" ::: "memory"); c = md_cls(d, r, v, vbytes, idx, n, u, placed, ms); }   /* (--mdprof) */
    const int dead = c == 0 && (!z->smem || !z->md_st1[z->ms && !ms]);   /* (the load is dead: MD1) */
    if ((ff12_mdload > 0 || (ff12_zview & 1)) && dead) md_nl = 1;
    else if (ff12_mdload == 2 && c == 0 && mz_stok()) {   /* (--mdload 2: the stencil set before, but dead: MZ) */
        md_nl = 1;
        z->mz_dirty[z->ms && !ms] = 1;
        cnt_mz[0]++;
    }
    else if ((ff12_zview & 1) && c == 0 && z->smem && !zv_st) md_nl = 2;   /* (--zview 1: stencil live, plane not attached) */
    if (!ff12_mdcen) return;
    cnt_md_open[ms]++;
    cnt_md_cls[ms][c == 0 && !dead ? 6 : c]++;
    if (z->md_used) {                              /* (the store at the end of the scene before on z: dead if this one clears) */
        if (dead) { cnt_md_dead[ms]++; cnt_md_deadby[z->md_endwhy & 15]++; } else cnt_md_need[ms]++;
        cnt_md_by[ms][z->md_endwhy & 15]++;
    }
    z->md_used = 1;
    static int nlog;
    if (nlog < 40 && (c != 1 || nlog < 8)) {
        nlog++;
        const Vtx *vt = (c == 1 || !v) ? NULL : (const Vtx *)v;
        extern uint64_t ff12_present_frame;
        LOG("MDCEN f%llu pf%llu: depth scene %dx%d%s opens: class %d%s, n %d%s, depth %d zwrite %d atest %.0f pass2 %d date %d "
            "sten %d/%d sc %d %d %d %d, prev end %d, v0 %.3f %.3f %.6f w %.3f\n", (unsigned long long)hle_frame,
            (unsigned long long)ff12_present_frame, r->w, r->h, ms ? " 4x" : "", c, c == 0 && !dead ? " (stencil live)" : "", n,
            idx ? " indexed" : "", d->depth, d->zwrite, d->atest[0], d->pass2, d->date, d->sten, d->sten2, d->sx, d->sy, d->sw, d->sh,
            z->md_endwhy, vt ? vt[0].x : 0.0f, vt ? vt[0].y : 0.0f, vt ? vt[0].z : 0.0f, vt ? vt[0].w : 0.0f);
    }
}
/* --fscen (census, see gc_fp): per class draws [0] and pixels [1] (GS-vertex draws only; 0 for native ones) */
enum { FC_ALL, FC_TEX, FC_FST, FC_STQ, FC_Q1, FC_QP2, FC_QC, FC_QV, FC_STQN, FC_STQNC, FC_PT, FC_SC, FC_SCIN, FC_SC8,
       FC_SC16, FC_P2, FC_N };
static const char *const fc_name[FC_N] = {"all", "textured", "FST", "STQ(GS)", "Q=1", "Q const pow2", "Q const other",
                                          "Q varies", "STQ(native)", "STQ(native) Q const", "lean particle",
                                          "scissor test", "scissor test, box inside", "scissor test, edges /8",
                                          "scissor test, edges /16", "second passes"};
static uint64_t fc_n[FC_N];
static double fc_px[FC_N];
static struct { int x, y, w, h, rw, rh; uint64_t n; double px; } fc_sc[24];   /* (the scissor-test draws' rectangles) */
static int fc_nsc;
static void fs_census(const BeDraw *d, const void *v, size_t vbytes, const uint16_t *idx, int n, const BeNative *u,
                      int native, uint64_t var, int two, int lean)
{
    double px = 0.0;
    float bx0 = 1e30f, by0 = 1e30f, bx1 = -1e30f, by1 = -1e30f;
    int gsv = !u && !du2 && !dr_char && !dr_i32 && (native == 0 || native == 3 || native == 5 || native == 7 || native == 9);
    int qc = 0;                                    /* 1 Q = 1, 2 a power of two, 3 other constant, 4 varies */
    if (gsv) {
        const Vtx *vv = (const Vtx *)v;
        int nv = (int)(vbytes / sizeof(Vtx));
        uint32_t q0 = 0;
        for (int i = 0; i + 2 < n; i += 3) {
            int k[3] = {idx ? idx[i] : i, idx ? idx[i + 1] : i + 1, idx ? idx[i + 2] : i + 2};
            if (k[0] >= nv || k[1] >= nv || k[2] >= nv) continue;
            const Vtx *a = &vv[k[0]], *b = &vv[k[1]], *c = &vv[k[2]];
            float cr = (b->x - a->x) * (c->y - a->y) - (c->x - a->x) * (b->y - a->y);
            px += 0.5 * (cr < 0.0f ? -cr : cr);
            for (int j = 0; j < 3; j++) {
                const Vtx *e = &vv[k[j]];
                if (e->x < bx0) bx0 = e->x;
                if (e->x > bx1) bx1 = e->x;
                if (e->y < by0) by0 = e->y;
                if (e->y > by1) by1 = e->y;
                uint32_t qb;
                memcpy(&qb, &e->q, 4);
                if (!qc) { q0 = qb; qc = 1; }
                else if (qb != q0) qc = 4;
            }
        }
        if (qc == 1) {
            if (q0 == 0x3F800000u) qc = 1;
            else if (!(q0 & 0x007FFFFFu) && ((q0 >> 23) & 255) != 0 && ((q0 >> 23) & 255) != 255) qc = 2;
            else qc = 3;
        }
    }
    if (two) { px *= 2.0; fc_n[FC_P2]++; }
    fc_n[FC_ALL]++; fc_px[FC_ALL] += px;
    if (var & V_TEX) {
        fc_n[FC_TEX]++; fc_px[FC_TEX] += px;
        if (lean) { fc_n[FC_PT]++; fc_px[FC_PT] += px; }
        else if (var & V_FST) { fc_n[FC_FST]++; fc_px[FC_FST] += px; }
        else if (gsv) {
            int c = qc == 1 ? FC_Q1 : qc == 2 ? FC_QP2 : qc == 3 ? FC_QC : FC_QV;
            fc_n[FC_STQ]++; fc_px[FC_STQ] += px;
            fc_n[c]++; fc_px[c] += px;
        } else {
            fc_n[FC_STQN]++;
            if (u && !dr_char && !dr_lit) {      /* (native VtxN: Q at every vertex) */
                const VtxN *vn = (const VtxN *)v;
                int nv = (int)(vbytes / sizeof(VtxN)), same = nv > 0;
                for (int i = 1; i < nv && same; i++) same = vn[i].q == vn[0].q;
                if (same) fc_n[FC_STQNC]++;
            }
        }
    }
    if ((var & V_SC) && !lean) {
        fc_n[FC_SC]++; fc_px[FC_SC] += px;
        const float m = 1.0f / 16.0f;
        if (gsv && bx0 >= (float)d->sx + m && by0 >= (float)d->sy + m && bx1 <= (float)(d->sx + d->sw) - m &&
            by1 <= (float)(d->sy + d->sh) - m) { fc_n[FC_SCIN]++; fc_px[FC_SCIN] += px; }
        int x0 = d->sx < 0 ? 0 : d->sx, y0 = d->sy < 0 ? 0 : d->sy;
        int x1 = d->sx + d->sw > d->rt->w ? d->rt->w : d->sx + d->sw, y1 = d->sy + d->sh > d->rt->h ? d->rt->h : d->sy + d->sh;
        int a8 = !(x0 & 7) && !(y0 & 7) && (!(x1 & 7) || x1 == d->rt->w) && (!(y1 & 7) || y1 == d->rt->h);
        int a16 = !(x0 & 15) && !(y0 & 15) && (!(x1 & 15) || x1 == d->rt->w) && (!(y1 & 15) || y1 == d->rt->h);
        if (a8) { fc_n[FC_SC8]++; fc_px[FC_SC8] += px; }
        if (a16) { fc_n[FC_SC16]++; fc_px[FC_SC16] += px; }
        int j;
        for (j = 0; j < fc_nsc; j++)
            if (fc_sc[j].x == d->sx && fc_sc[j].y == d->sy && fc_sc[j].w == d->sw && fc_sc[j].h == d->sh && fc_sc[j].rw == d->rt->w &&
                fc_sc[j].rh == d->rt->h) break;
        if (j == fc_nsc && fc_nsc < 24) {
            fc_sc[j].x = d->sx; fc_sc[j].y = d->sy; fc_sc[j].w = d->sw; fc_sc[j].h = d->sh; fc_sc[j].rw = d->rt->w; fc_sc[j].rh = d->rt->h;
            fc_nsc++;
        }
        if (j < fc_nsc) { fc_sc[j].n++; fc_sc[j].px += px; }
    }
}
/* --gpdbg N (batch 13 lane GP, DEBUG bounds, default 0; the picture is wrong for bits 1-4): a DIRECT-path draw
   (ff12_gsp_draw_tag: its batch's first source a DIRECT packet that draws; ff12_gpu.c keeps the tag with --gpdbg):
   1 not issued (sceGxmDraw left out; all CPU work kept), 2 drawn into a 1x1 viewport (draws and state kept, no pixels),
   4 drawn without its alpha test (one pass, no discard), 8 census in the --fscen window (GPDCEN lines: the DIRECT
   draws by variant / two passes / scene kind / texture, pixels; scenes they began, self copies). 256: the tags only */
extern int ff12_gpdbg;
static uint64_t cnt_gpd[6];                        /* D draws, scenes they began, self copies, ms-scene draws, vp1, census */
#define GPC_N 40
static struct { uint64_t var; int two, ms, tk, tw, th, tf, zon, zw; uint64_t n; double px; } gpc[GPC_N + 1];
static int gpc_n;
static double gpc_px_all, gpc_px_d;
static void gpd_census(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                       uint64_t var, int two, int ms, int zon, int zw)
{
    double px = 0.0;
    const Vtx *vv = (const Vtx *)v;
    int nv = (int)(vbytes / sizeof(Vtx));
    for (int i = 0; i + 2 < n; i += 3) {
        int k0 = idx ? idx[i] : i, k1 = idx ? idx[i + 1] : i + 1, k2 = idx ? idx[i + 2] : i + 2;
        if (k0 >= nv || k1 >= nv || k2 >= nv) continue;
        const Vtx *a = &vv[k0], *b = &vv[k1], *c = &vv[k2];
        float cr = (b->x - a->x) * (c->y - a->y) - (c->x - a->x) * (b->y - a->y);
        px += 0.5 * (cr < 0.0f ? -cr : cr);
    }
    if (two) px *= 2.0;
    gpc_px_d += px;
    int tk = d->tex_rt ? (d->tex_rt == r ? 2 : 1) : d->tex ? 3 : 0;
    int tw = d->tex_rt ? d->tex_rt->w : d->tex ? d->tex->w : 0, th = d->tex_rt ? d->tex_rt->h : d->tex ? d->tex->h : 0;
    int tf = d->tex ? d->tex->fmt : -1;
    int j;
    for (j = 0; j < gpc_n; j++)
        if (gpc[j].var == var && gpc[j].two == two && gpc[j].ms == ms && gpc[j].tk == tk && gpc[j].tw == tw &&
            gpc[j].th == th && gpc[j].tf == tf && gpc[j].zon == zon && gpc[j].zw == zw) break;
    if (j == gpc_n) {
        if (gpc_n < GPC_N) gpc_n++; else j = GPC_N;   /* ([GPC_N]: the rest) */
        gpc[j].var = var; gpc[j].two = two; gpc[j].ms = ms; gpc[j].tk = tk; gpc[j].tw = tw; gpc[j].th = th; gpc[j].tf = tf;
        gpc[j].zon = zon; gpc[j].zw = zw;
    }
    gpc[j].n++; gpc[j].px += px;
}
static void gpd_census_log(void)
{
    if (!ff12_gpdbg) return;
    LOG("GPDCEN --gpdbg %d: DIRECT draws %llu, scenes they began %llu, self copies %llu, in multisampled scenes %llu, 1x1 "
        "viewport %llu, census %llu (%.0f px of all draws' %.0f)\n", ff12_gpdbg, (unsigned long long)cnt_gpd[0],
        (unsigned long long)cnt_gpd[1], (unsigned long long)cnt_gpd[2], (unsigned long long)cnt_gpd[3],
        (unsigned long long)cnt_gpd[4], (unsigned long long)cnt_gpd[5], gpc_px_d, gpc_px_all);
    for (int j = 0; j <= GPC_N; j++) {
        if (j == gpc_n && j < GPC_N) j = GPC_N;
        if (!gpc[j].n) continue;
        LOG("GPDCEN  var %013llx two %d ms %d tex %d %dx%d fmt %d z %d/%d: draws %llu px %.0f\n", (unsigned long long)gpc[j].var,
            gpc[j].two, gpc[j].ms, gpc[j].tk, gpc[j].tw, gpc[j].th, gpc[j].tf, gpc[j].zon, gpc[j].zw,
            (unsigned long long)gpc[j].n, gpc[j].px);
    }
}
static void sct_end(void)
{
    LOG("SCT   E draws %d depth-tested %d depth-writing %d end why %d\n", sct_dr, sct_zt, sct_zd, se_why);
    sct_cur = 0;
}
static void fs_census_log(void)
{
    gpd_census_log();
    if (ff12_fscen_f0 < 0) return;
    char b[1400];
    int o = 0;
    for (int i = 0; i < FC_N && o < (int)sizeof b - 80; i++)
        o += snprintf(b + o, sizeof b - (size_t)o, "%s%s %llu / %.0f", i ? "; " : "", fc_name[i], (unsigned long long)fc_n[i], fc_px[i]);
    LOG("FSCEN f%lld-%lld (game frames, census so far): draws / pixels: %s\n", ff12_fscen_f0, ff12_fscen_f1, b);
    LOG("FSCEN fragment program sets %llu, of them a different program %llu; vertex program sets %llu; scenes %llu\n",
        (unsigned long long)fsc_fp_set, (unsigned long long)fsc_fp_prog, (unsigned long long)fsc_vp_set,
        (unsigned long long)fsc_scenes);
    o = 0;
    for (int j = 0; j < fc_nsc && o < (int)sizeof b - 80; j++)
        o += snprintf(b + o, sizeof b - (size_t)o, " [%d,%d %dx%d in %dx%d: %llu / %.0f]", fc_sc[j].x, fc_sc[j].y, fc_sc[j].w,
                      fc_sc[j].h, fc_sc[j].rw, fc_sc[j].rh, (unsigned long long)fc_sc[j].n, fc_sc[j].px);
    LOG("FSCEN scissor-test rectangles (x,y wxh in the target: draws / pixels):%s\n", b);
}
#define DO_GXM 1
#include "ff12_dronce.h"
static void draw_any(const BeDraw *d, const void *v, size_t vbytes, const uint16_t *idx, int n, const BeNative *u,
                     int placed)
{
    if (__builtin_expect(do_act, 0) && do_hook(&d, v, vbytes, idx, n, u, placed)) return;   /* (--dronce: held) */
    uint64_t bt = bx_t0();
    const int bt_out = ff12_bt_samp && (ff12_bt_sl == BT_N + 1 || ff12_bt_sl == BT_D_OUT);   /* (G0: a draw outside a flush) */
    draw_any_(d, v, vbytes, idx, n, u, placed);
    CBZ_END();
    bx_add(0, bt);
    ff12_bt_mark(bt_out ? (ff12_btnof > 0 ? BT_N + 1 : BT_D_OUT) : BT_D_RET);   /* (--btnof 1, P1: "(no flush)"; G0, --rtprof 1: d_ret the flush after its back-end call, d_out the
                                                      GS thread after a draw made outside a flush, up to the next flush) */
}
/* --cpd bit 1 (C2, lane COPY; exact but for MSAA edge samples of the alpha, as --gp4 bit 0): the --fblean class's merged
   pass (its half copy of the frame + one 1x pass) is held back while the frame's multisampled scene is open, and the
   draws after it that cannot interact with it join that scene instead of reopening it at 4x: draws into the frame
   with its depth buffer that write no colour channel but alpha (cmask & 7 == 0) and do not sample it. The pass (modes
   2 / 3) reads the copy's colour only and writes the frame's colour only (alpha not written), so the two commute; the
   pass is drawn before anything else (another draw, a read / write / free of the frame, the display). g9's effect
   frames end with such a draw - depth-tested, alpha only, after the glow - which reopened the 4x frame (its DF32
   depth force-loaded and stored) for one draw a present. Counted in the "GPU --cpd" stats line. */
static BeDraw fd_d;
static uint8_t fd_v[16384] __attribute__((aligned(16)));
static uint16_t fd_i[2048];
static size_t fd_vb;
static int fd_cnt, fd_hasi, fd_fbc, fd_replay;
static uint64_t cnt_fd[8];                         /* held, drawn (flushed), joined draws; flushes: 0 display, 1 a draw, 2 -,
                                                      3 rt read / write, 4 rt free */
static int fd_take(const BeDraw *d, const void *v, size_t vbytes, const uint16_t *idx, int n, const BeNative *u, int placed)
{
    if (!(ff12_cpd & 2) || fd_replay || fd_n || u || (placed != 0 && placed != 1) || !v || du2 || dr_char || dr_i32 ||
        dr_lit || dr_w || d->nrun > 1 || d->run || vbytes > sizeof fd_v || (idx && (size_t)n > sizeof fd_i / 2) ||
        !(ff12_fblean == 2 || ff12_fblean == 3) || !srt || srt != d->rt || !s_ms || !szb)
        return 0;
    fd_d = *d;
    memcpy(fd_v, v, vbytes);
    fd_vb = vbytes;
    fd_hasi = idx != NULL;
    if (idx) memcpy(fd_i, idx, (size_t)n * 2);
    fd_cnt = n;
    fd_fbc = ff12_fb_cur;
    fd_rt = d->rt;
    fd_n = 1;
    cnt_fd[0]++;
    return 1;
}
static void fd_flush(int why)
{
    if (!fd_n || fd_replay) return;
    fd_replay = 1;
    DrSave ds;
    dr_save(&ds);
    const int fbc = ff12_fb_cur;
    ff12_fb_cur = fd_fbc;
    draw_any_(&fd_d, fd_v, fd_vb, fd_hasi ? fd_i : NULL, fd_cnt, NULL, 0);
    ff12_fb_cur = fbc;
    dr_restore(&ds);
    fd_n = 0; fd_rt = NULL;
    fd_replay = 0;
    cnt_fd[1]++;
    cnt_fd[why == 4 ? 7 : 3 + (why & 3)]++;
}
/* --cpd 2: the draw may join the open multisampled frame with the pass held back */
static inline int fd_pass(const BeDraw *d, const BeRt *r)
{
    return r == fd_rt && srt == r && s_ms && d->zb && (d->cmask & 7) == 0 && d->tex_rt != r && d->pal_rt != r && !ff12_fb_cur &&
           !d->shuf;
}
/* --fxp (lane FXP, ff12_fxp.h): the VU1 particle classes' draws. --fxpdbg 8: their census, logged every 500 frames -
   draws, indices, approximate pixels (triangle areas of GS vertices), in a multisampled scene, depth-tested, blended,
   textured, lean (--ptlayer), by native kind, the most frequent variants; skipped (--fxpdbg 4) */
static struct { uint64_t draws, idx, ms, zt, bl, tex, lean, uber, skip, nat[10], vv[6], vn[6]; double px; } fxc[8];
static struct { uint64_t draws, idx, nat1, p2, zw, ms, lean, nat1idx, nat1zw, nat1p2; int st, inv, dep; float ref; } fxa;   /* (FXP2 census: class 2 draws with the alpha test) */
static double fxp_area(const void *v, const uint16_t *idx, int n, int native)
{
    if (native != 0 && native != 5) return -1.0;
    const Vtx *w = (const Vtx *)v;
    double a = 0.0;
    for (int i = 0; i + 2 < n; i += 3) {
        int i0 = idx ? idx[i] : i, i1 = idx ? idx[i + 1] : i + 1, i2 = idx ? idx[i + 2] : i + 2;
        float ax = w[i1].x - w[i0].x, ay = w[i1].y - w[i0].y, bx = w[i2].x - w[i0].x, by = w[i2].y - w[i0].y;
        a += fabs((double)(ax * by - ay * bx)) * 0.5;
    }
    return a;
}
static void fxp_cen(const BeDraw *d, const void *v, const uint16_t *idx, int n, int native, int lean, const Fs *f)
{
    if (!(ff12_fxpdbg & 8)) return;
    int c = d->fxp & 7;
    fxc[c].draws++; fxc[c].idx += (uint64_t)n; fxc[c].ms += (uint64_t)(s_ms != 0); fxc[c].zt += (uint64_t)(d->zb && d->depth != DT_ALWAYS && d->depth != DT_OFF);
    fxc[c].bl += (uint64_t)(d->blend != 0); fxc[c].tex += (uint64_t)(d->toff[3] > 0.5f); fxc[c].lean += (uint64_t)lean;
    fxc[c].uber += (uint64_t)is_uber(f); fxc[c].nat[native < 10 ? native : 9]++;
    double a = fxp_area(v, idx, n, native);
    if (a > 0.0) fxc[c].px += a;
    uint64_t var = variant_of(d, d->atest, 0, d->cmask);
    if (c == 2 && d->atest[0] > 0.5f) {            /* (FXP2: the alpha-tested fans: native, pass 2, depth write, test, size) */
        fxa.draws++; fxa.idx += (uint64_t)n; fxa.nat1 += (uint64_t)(native == 1); fxa.p2 += (uint64_t)(d->pass2 != 0);
        fxa.zw += (uint64_t)(d->zwrite != 0); fxa.ms += (uint64_t)(s_ms != 0); fxa.lean += (uint64_t)lean;
        fxa.nat1idx += native == 1 ? (uint64_t)n : 0; fxa.nat1zw += native == 1 && d->zwrite ? (uint64_t)n : 0;
        fxa.nat1p2 += native == 1 && d->pass2 ? (uint64_t)n : 0;
        fxa.st = (int)d->atest[1]; fxa.ref = d->atest[2]; fxa.inv = (int)d->atest[3]; fxa.dep = d->depth;
    }
    int k;
    for (k = 0; k < 6 && fxc[c].vn[k] && fxc[c].vv[k] != var; k++) {}
    if (k < 6) { if (!fxc[c].vn[k]) fxc[c].vv[k] = var; fxc[c].vn[k]++; }
    static uint64_t lastf;
    if (hle_frame / 500 != lastf / 500) {
        lastf = hle_frame;
        for (int q = 1; q < 6; q++) {
            if (!fxc[q].draws && !fxc[q].skip) continue;
            LOG("FXPCEN f%llu class %d: draws %llu idx %llu px %.0f ms %llu zt %llu blend %llu tex %llu lean %llu uber %llu skip %llu "
                "nat0/1/3/5 %llu/%llu/%llu/%llu kicks %llu var", (unsigned long long)hle_frame, q, (unsigned long long)fxc[q].draws,
                (unsigned long long)fxc[q].idx, fxc[q].px, (unsigned long long)fxc[q].ms, (unsigned long long)fxc[q].zt,
                (unsigned long long)fxc[q].bl, (unsigned long long)fxc[q].tex, (unsigned long long)fxc[q].lean,
                (unsigned long long)fxc[q].uber, (unsigned long long)fxc[q].skip, (unsigned long long)fxc[q].nat[0],
                (unsigned long long)fxc[q].nat[1], (unsigned long long)fxc[q].nat[3], (unsigned long long)fxc[q].nat[5],
                (unsigned long long)ff12_fxp_kicks[q]);
            for (int j = 0; j < 6 && fxc[q].vn[j]; j++) LOG(" %llx:%llu", (unsigned long long)fxc[q].vv[j], (unsigned long long)fxc[q].vn[j]);
            LOG("\n");
        }
        if (fxa.draws)
            LOG("FXPCEN2 f%llu class 2 alpha-tested: draws %llu idx %llu native1 %llu (idx %llu, depth-writing idx %llu, pass2 idx %llu) pass2 %llu zwrite %llu ms %llu lean %llu "
                "atst %d ref %.0f inv %d depth %d\n", (unsigned long long)hle_frame, (unsigned long long)fxa.draws, (unsigned long long)fxa.idx,
                (unsigned long long)fxa.nat1, (unsigned long long)fxa.nat1idx, (unsigned long long)fxa.nat1zw, (unsigned long long)fxa.nat1p2,
                (unsigned long long)fxa.p2, (unsigned long long)fxa.zw, (unsigned long long)fxa.ms, (unsigned long long)fxa.lean, fxa.st, fxa.ref, fxa.inv, fxa.dep);
        memset(&fxa, 0, sizeof fxa);
        memset(fxc, 0, sizeof fxc);
        memset(ff12_fxp_kicks, 0, sizeof ff12_fxp_kicks);
    }
}
/* --dreadcen F (lane DREAD, debug census, default 0): from frame F, the first 600 draws that sample their own target
   (the copy path): per vertex, where it samples minus where it is drawn (pixels). Identity + rounding means a
   destination read would be the same pixel; a spread of several pixels is a real offset (refraction). */
int ff12_dreadcen;
static void dread_cen(const BeDraw *d, const BeRt *r, const void *v, size_t vbytes, const uint16_t *idx, int n,
                      const BeNative *u, int placed)
{
    static int nlog;
    if (nlog >= 600) return;
    nlog++;
    if (u || du2 || dr_char || !v) {
        LOG("DREAD f%llu: native %d du2 %d char %d n %d zw %d dt %d bl %d bsrc %d bdst %d ms %d (no GS vertices)\n",
            (unsigned long long)hle_frame, u != NULL, du2 != NULL, dr_char, n, d->zwrite, d->depth, d->blend, (int)d->bsrc,
            (int)d->bdst, s_ms && srt == r);
        return;
    }
    int nv = idx ? (int)(vbytes / sizeof(Vtx)) : n, fst = d->mode[2] > 0.5f;
    const Vtx *q = (const Vtx *)v;
    float dd[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    char ex[200] = "";
    int el = 0;
    for (int i = 0; i < nv; i++) {
        float w = d->fog == 3 || !(q[i].w > 0.0f) ? 1.0f : q[i].w, x = q[i].x / w, y = q[i].y / w, sx, sy;
        if (fst) { sx = q[i].s / w + d->toff[0]; sy = q[i].t / w + d->toff[1]; }
        else { if (!(q[i].q > 0.0f)) return; sx = q[i].s / q[i].q * d->tsize[0] + d->toff[0]; sy = q[i].t / q[i].q * d->tsize[1] + d->toff[1]; }
        if (sx - x < dd[0]) dd[0] = sx - x;
        if (sy - y < dd[1]) dd[1] = sy - y;
        if (sx - x > dd[2]) dd[2] = sx - x;
        if (sy - y > dd[3]) dd[3] = sy - y;
        if (i < 4 && el < (int)sizeof ex - 48) el += snprintf(ex + el, sizeof ex - (size_t)el, " [%.2f,%.2f s%.2f,%.2f]", (double)x, (double)y, (double)sx, (double)sy);
    }
    LOG("DREAD f%llu: n %d nv %d placed %d zw %d dt %d bl %d bsrc %d bdst %d fst %d tsize %.0f %.0f toff %.1f %.1f ms %d dx %.3f..%.3f dy %.3f..%.3f%s\n",
        (unsigned long long)hle_frame, n, nv, placed, d->zwrite, d->depth, d->blend, (int)d->bsrc, (int)d->bdst, fst,
        (double)d->tsize[0], (double)d->tsize[1], (double)d->toff[0], (double)d->toff[1], s_ms && srt == r,
        (double)dd[0], (double)dd[2], (double)dd[1], (double)dd[3], ex);
}
static uint64_t cnt_czd[8];                         /* --cutz 512 / 1024 DEBUG: converted two-pass draws by kind (char, native i32,
                                                      native, render mode 2, GS), KEEP draws dropped by kind */
static int cz_kind(const void *u);
static void draw_any_(const BeDraw *d, const void *v, size_t vbytes, const uint16_t *idx, int n, const BeNative *u,
                      int placed)
{
    BeDraw czd;                                    /* --cutz 512 / 1024 (lane CUTZ2, DEBUG bound, wrong picture): every NON-env
                                                      alpha-tested draw's first pass left out - 512 a two-pass draw (plain strict
                                                      second pass, --twopass2 7) drawn as its second pass only; 1024 a KEEP
                                                      test (no second pass) not drawn: the ceiling of any "cannot pass"
                                                      proof outside the env */
    if (__builtin_expect(ff12_cutz & 1536, 0) && !d->env && d->atest[0] > 0.5f && !d->onepass && !d->date && !d->shuf) {
        if (ff12_twopass2 < 0) ff12_gpu_twopass2_on();
        const int kd = cz_kind(u);                 /* (2048: only the lit env items' (i32) passes; 4096: only the characters') */
        const int kok = !(ff12_cutz & 6144) || ((ff12_cutz & 2048) && kd == 1) || ((ff12_cutz & 4096) && kd == 0);
        if (kok && (ff12_cutz & 512) && (d->pass2 == 2 || d->pass2 == 3) && d->zb && d->zwrite && (ff12_twopass2 & 5) == 5 &&
            (d->depth == DT_GEQUAL || d->depth == DT_GREATER)) {
            czd = *d;
            czd.atest[0] = 0.0f; czd.zwrite = 0; czd.depth = DT_GREATER;
            if (d->pass2 == 3) czd.cmask &= 7;
            czd.pass2 = 0; czd.nrun = d->runu ? d->nrun : 0; if (!czd.nrun) czd.run = NULL;
            d = &czd;
            cnt_czd[kd]++;
        } else if (kok && (ff12_cutz & 1024) && !d->pass2) { cnt_czd[4 + (kd > 3 ? 3 : kd)]++; return; }
    }
    ff12_bt_mark(BT_F_BE);                         /* (--bt: the flush's back-end call up to here) */
    int bt_dlast __attribute__((cleanup(ff12_bt_tail))) = BT_D_TAIL;
    dra_seq++;
    vbm_gen++;                                     /* (--bbvbox: a new draw's boxes) */
    int mm_on __attribute__((cleanup(mm_leave))) = mm_enter();   /* (--bentry 2, --bprog 1: per-draw memos) */
    {   /* --fbprobe 1: once, before the first draw */
        static int probed;
        if (ff12_gpu_fbprobe == 2 && !probed) { probed = 1; depth_probe(); }
        else if (ff12_gpu_fbprobe == 3 && !probed) { probed = 1; tp_probe(); }
        else if (ff12_gpu_fbprobe && !probed) { probed = 1; fbfetch_probe(); }
        if (op_ok < 0) { op_ok = 0; if (ff12_gpu_onepass) op_check(); }
    }
    BeRt *r = d->rt;
    if (!r || n <= 0) return;
    if (__builtin_expect(d->fxp && (ff12_fxpdbg & 4), 0)) { fxc[d->fxp & 7].skip++; return; }   /* (--fxpdbg 4: not drawn) */
    int bs_g __attribute__((cleanup(bs_leave))) = 0;
    if (__builtin_expect(ff12_bshade, 0)) bs_scan(d, v, vbytes, u);
    if (__builtin_expect(fd_n, 0) && !fd_replay) { /* --cpd 2: the held pass first, unless this draw commutes with it */
        if (fd_pass(d, r)) cnt_fd[2]++;
        else fd_flush(1);
    }
    const BeDraw *d_in = d;                        /* (--cpd 2: the draw as it came) */
    const void *v_in = v;
    const size_t vb_in = vbytes;
    const uint16_t *idx_in = idx;
    const int n_in = n, pl_in = placed;
    if (__builtin_expect(ff12_fscen_f0 >= 0, 0))   /* (--fscen: the census window) */
        fsc_on = (long long)hle_frame >= ff12_fscen_f0 && (long long)hle_frame < ff12_fscen_f1;
    mz_nat |= u != NULL || du2 != NULL;            /* (--msaamenu: a native - env / char - draw this frame) */
    if (__builtin_expect(dr_char && !du2, 0)) {    /* (never since du2fix: a character batch's state without its uniforms -
                                                      loud, not a crash; a draw from an arena skipped, else drawn as the
                                                      GS / native draw it is) */
        static int nlog;
        cnt_du2_lost++;
        if (nlog++ < 8) LOG("DU2 f%llu: draw with the character-batch state but no mode-2 uniforms (placed %d, n %d, native %d): %s\n",
                            (unsigned long long)hle_frame, placed, n, u != NULL, placed > 1 ? "skipped" : "drawn without it");
        if (placed > 1) return;
        DrSave ds;
        dr_save(&ds);
        draw_any_(d, v, vbytes, idx, n, u, placed);
        dr_restore(&ds);
        return;
    }
    if (__builtin_expect(ff12_cpdbg, 0)) {         /* --cpdbg N (lane COPY, DEBUG bounds, wrong picture) */
        if ((ff12_cpdbg & 1) && cpd_brk == r && d->zb) { cnt_cpd[0]++; return; }   /* 1: a depth draw into the frame after
                                                      a self / half copy ended its multisampled scene (no 4x reopen) */
        if ((ff12_cpdbg & 2) && !gq_int && srt && s_ms && szb && r != srt && d->tex_rt == srt && !d->zb && r->cp_ep != sc_epoch) {
            r->cp_ep = sc_epoch; cnt_cpd[1]++; return;   /* 2: the present's first copy of the open multisampled frame into
                                                      a target not drawn (its break) */
        }
    }
    if (__builtin_expect(ff12_cpd & 1, 0)) {       /* (--cpd 1: reads of targets) */
        if (d->tex_rt) d->tex_rt->cp_rd++;
        if (d->pal_rt) d->pal_rt->cp_rd++;
    }
    if (__builtin_expect(ff12_gp4 & 3, 0) && gq_take(d, r, v, vbytes, idx, n, u, placed)) return;   /* (--gp4: queued) */
    if (ff12_gpu_fxfb == 3 && r == fxfb_cur) {     /* --fxfb 3: the frame's 3D gives way to a draw with no depth buffer */
        if (d->zb) fxs_z = 1;
        else {
            if (fxs_z && sc_epoch - fxs_haze_ep <= 8u) fxs_take(r);
            fxs_z = 0;
        }
    }
    BeDraw c3dd;                                   /* --c3diag (diagnostic): a part of the atlas work left out */
    if (ff12_c3diag && (r == ff12_c3b_atl[0] || r == ff12_c3b_atl[1])) {
        const int ia = r == ff12_c3b_atl[0];
        if (ia && (ff12_c3diag & 1) && dr_char) return;
        if (ia && (ff12_c3diag & 2) && !dr_char) return;
        if (!ia && (ff12_c3diag & 4)) return;
        if ((ff12_c3diag & 32) && d->shuf) return;
        if (ff12_c3diag & (8 | 16)) {
            c3dd = *d;
            if (ff12_c3diag & 8) c3dd.date = 0;
            if (ff12_c3diag & 16) { c3dd.atest[0] = 0.0f; c3dd.pass2 = 0; }
            d = &c3dd;
        }
    }
    BeDraw gpdd;                                   /* --gpdbg (DEBUG): a DIRECT-path draw */
    int gpd = 0;
    const uint64_t gpd_sc0 = cnt_scenes;
    if (__builtin_expect(ff12_gpdbg, 0) && !u && !du2 && !dr_char && (placed == 0 || placed == 1)) {
        const uint16_t t = ff12_gsp_draw_tag();
        if (GSP_CLS(t) == GSP_DRAWS && (t & 0x3000u) == GSP_DIRECT) {
            gpd = ff12_gpdbg | 0x10000;
            cnt_gpd[0]++;
            if (gpd & 4) { gpdd = *d; gpdd.atest[0] = 0.0f; gpdd.pass2 = 0; d = &gpdd; }
        }
    }
    if (__builtin_expect(ff12_gpdbg & (32 | 64 | 128), 0) && srt && s_ms) {   /* --gpdbg 32 / 64 / 128 (DEBUG bounds, wrong
                                                      picture): while a multisampled scene is open, drop 32 a draw into
                                                      another target sampling it (a copy of the frame), 64 a draw sampling
                                                      its own open target (a self copy), 128 a draw into another target not
                                                      sampling it - each without the scene break it would make */
        if ((ff12_gpdbg & 32) && r != srt && d->tex_rt == srt) { cnt_gpd[4]++; return; }
        if ((ff12_gpdbg & 64) && r == srt && d->tex_rt == r) { cnt_gpd[4]++; return; }
        if ((ff12_gpdbg & 128) && r != srt && d->tex_rt != srt) { cnt_gpd[4]++; return; }
    }
    if (__builtin_expect(gpd_vp, 0) && srt) { gpd_vp = 0; vp_set(srt); }
    const int gnull = ff12_gpu_null || (gpd & 1);   /* (--gpdbg 1: not issued) */
    CBZ(0, "cb_s0");
    ff12_bt_mark(BT_D_ENTRY);
    if (!u && !du2 && n > SEQ_N) n = SEQ_N;
    BeDraw tf4d;                                   /* --tf4: REPEAT axes proven not to wrap, clamped (the sampler's) */
    if (d->filt && ((b2b_entry & 1) ? b2b_tf4_on() : ff12_tf4_on())) {   /* --tf4: only draws that would take the 4 taps (the proof and the row
                                                      scan read the vertices: CPU on the GS thread) */
        int p8x, why = tf_mode_(d, &p8x) == 2 ? tf_wbe : -1;
        int gs = !u && !du2 && !dr_char && !dr_i32 && (placed == 0 || placed == 1);
        if (gs && (why == 1 || why == 2 || (why >= 5 && why <= 7))) d = tf4_fold(d, r->w, r->h, (const Vtx *)v, idx, n, &tf4d);
        if (why == 1 && d != &tf4d) d = tf4_sub(d, &tf4d);   /* (--tf4 2: a REGION_REPEAT tile as a texture the sampler wraps) */
        if (gs && why == 9) d = tf4_glyph(d, (const Vtx *)v, idx, n, &tf4d);
    }
    ff12_bt_mark(BT_D_TF4);
    const SceGxmTexture *tx = &dummy_tex;
    SceGxmTexture txr;                             /* (--hrep's copy) */
    if (ff12_gpu_scshare >= 2 && sq_take(d, r, v, vbytes, idx, n, u, placed)) return;   /* (--scshare 2: queued) */
    if (ff12_gpu_scshare) {                        /* (--scshare: what this draw samples; --bentry 1: sc_track's own first test here) */
        if (!(b2b_entry & 1) || (r == sc_of && sc_ep == sc_epoch)) sc_track(d, r, v, vbytes, idx, n, u, placed, 0);
        else { sc_smp_ok = 0; cnt_b2b[8]++; }
    }
    ff12_bt_mark(BT_D_SC1);
    BeRt *cp = NULL;
    if (d->tex_rt == r && ff12_gpu_fxfb > 0) {     /* --fxfb: the screen-feedback class, no copy */
        int drop;
        cp = fxfb_src(d, r, v, vbytes, idx, n, u, placed, &drop);
        if (drop) return;
    }
    if (__builtin_expect(ff12_du2test & 1, 0) && dr_char && !cp && d->tex_rt != r) {   /* (--du2test 1, debug: the
                                                      crash's path forced - a self copy for each character batch) */
        static uint64_t nt; static uint32_t ef;
        if (!(nt++ & 255) || ef != sc_epoch) { ef = sc_epoch; sc_ep = 0; (void)self_copy(r); }
    }
    if (__builtin_expect(ff12_fb_cur, 0) && !cp && d->tex_rt == r && fbl_class(d, r, v, vbytes, idx, n, u, placed)) {
        if (ff12_fblean == 9) { cnt_fbl[1]++; return; }   /* (--fblean 9: debug bound) */
        if (ff12_fblean == 8 && idx && n > 6) n = 6;   /* (--fblean 8: debug bound - the copy and the first layer only) */
        fbl_mode_want = ff12_fblean == 13 ? 3 : ff12_fblean;
        if (__builtin_expect(ff12_fbldbg > 0, 0) && ((ff12_fblean >= 1 && ff12_fblean <= 3) || ff12_fblean == 13))
            fbl_dump(d, r, v, vbytes, idx, n);   /* (--fbldbg N, DEBUG: the first N refused draws, vertices) */
        if (((ff12_fblean >= 1 && ff12_fblean <= 3) || ff12_fblean == 13) &&
            (fbl_parse(d, r, v, vbytes, idx, n) || ((ff12_fxg & 1) && fbl_parse_box(d, r, v, vbytes, idx, n)))) {   /* (--fblean
                                                      1 / 2 / 3: one pass; 13 DEBUG: 3 without the pass's draw) */
            fbl_mode = ff12_fblean == 13 ? 3 : ff12_fblean;
            if (__builtin_expect(ff12_cpd & 2, 0) && fd_take(d_in, v_in, vb_in, idx_in, n_in, u, pl_in)) return;   /* (--cpd 2:
                                                      held back) */
            if (ff12_fblean >= 2) cp = fbl_half_copy(r);
            if (cp || fbl_nl <= 8) {               /* (no half copy and too many layers for 1: drawn as before) */
                if (!cp) cp = self_copy(r);       /* (2 without its half copy: the full one, drawn as 1) */
                v = fbl_q; vbytes = (size_t)fbl_nv * sizeof(Vtx); idx = NULL; n = fbl_nv; placed = 0;
                fbl_go = 1;                       /* (after the copies: their own draws come through here first) */
            }
        }
    }
    if (__builtin_expect(ff12_tsself, 0) && !cp && d->tex_rt == r) cp = tss_src(d, r, v, vbytes, idx, n, u, placed);
    if (__builtin_expect(np_hc, 0) && d->tex_rt == r) {   /* (--npart 1024: a tagged batch of 7bae's frame samplers) */
        if (np_hc == 1) {
            cnt_np2[0]++;
            if (!cp && d->blend && !d->zwrite && !d->pass2 && !d->date && !d->pal_rt && d->nrun <= 1 && r == fxfb_cur &&
                (ff12_gpu_fxfb == 1 || (ff12_tsself & 3) == 2) && fxfb_prev && fxfb_prev != r && fxfb_prev->w == r->w &&
                fxfb_prev->h == r->h) { cp = fxfb_prev; cnt_np2[1]++; }
        } else cnt_np2[2]++;
    }
    if ((ff12_gp4 & 4) && !cp && d->tex_rt == r && srt == r && s_ms && !ff12_fb_cur && fxfb_prev && fxfb_prev != r &&
        fxfb_prev->w == r->w && fxfb_prev->h == r->h && gq_prev(fxfb_prev)) { cp = fxfb_prev; cnt_gq[4]++; }   /* (--gp4 bit 2:
                                                      the previous present's frame, no copy) */
    if (__builtin_expect(ff12_dreadcen > 0, 0) && !cp && d->tex_rt == r && hle_frame >= (uint64_t)ff12_dreadcen)
        dread_cen(d, r, v, vbytes, idx, n, u, placed);   /* (lane DREAD: per-vertex sampled - drawn) */
    int dr_dst = 0;                                /* (--dread 2: this draw reads the target's pixel, no copy) */
    const Fs *dr_f = NULL;
    if (__builtin_expect(ff12_dread, 0) && d->tex_rt == r && d->zb && d->zb->ms) {
        if (np_hc) { dr_pc += np_hn; cnt_np2[4] += np_hn; } else dr_pc++;   /* (--npart 1024: its calls, as the GS path's draws) */
        cnt_dr[2]++;
        dr_pk[dr_char || du2 ? 1 : u ? 2 : 0]++; dr_pk[3] += (uint64_t)(cp != NULL);
        if ((ff12_dread & 2) && !cp && !mz_on && !d->zb->no1 && (!u || np_hc == 2) && !du2 && !dr_char && !d->pass2 && !d->date &&
            !d->shuf && !d->dof && !d->pal_rt && !d->rv && !d->atl) {
            uint64_t vv = variant_of(d, d->atest, 0, d->cmask);
            if ((vv & V_TEX) && !(vv & (V_PAL | V_GPAL | V_P8M(3) | V_MIN | V_OP(3) | V_P2 | V_DATE(3)))) {
                vv |= V_DST | V_CM((unsigned)d->cmask & 15);
                if (d->blend) vv |= V_BL | (d->beq == BE_REVSUB ? V_BREV : 0) | V_BS((unsigned)d->bsrc & 7) | V_BD((unsigned)d->bdst & 7);
                dr_f = fs_for(vv);
                if (!is_uber(dr_f)) { dr_dst = 1; cnt_dr[3]++; } else cnt_dr[4]++;
            }
        }
        if (!dr_dst && !cp) cnt_dr[mz_on || d->zb->no1 ? 6 : 5]++;
    }
    if (__builtin_expect(np_hc, 0) && d->tex_rt == r) { if (dr_dst) cnt_np2[3]++; else if (!cp) cnt_np2[5]++; }
    if (!cp && d->tex_rt == r && !dr_dst) cp = self_copy(r);  /* the waits first (they end the scene) */
    tss_blind = 0;                                 /* (--tsself: taken by self_copy, or not wanted) */
    if (ff12_gpu_scshare && (!(b2b_entry & 1) || (r == sc_of && sc_ep == sc_epoch)))
        sc_track(d, r, v, vbytes, idx, n, u, placed, 1);   /* (--scshare: what it draws) */
    else if (ff12_gpu_scshare) cnt_b2b[8]++;
    ff12_bt_mark(BT_D_SC2);
    int nrun = (d->pass2 || d->runu) && d->nrun > 1 ? d->nrun : 1;   /* (--envsub: runs with their own uniforms) */
    void *vd = placed ? (void *)v : arena_get(vbytes);
    void *id = NULL;
    size_t esz = dr_i32 ? 4 : 2;                   /* (--cenv: u32 indices into the static arena) */
    void *rid[64];                                 /* each run's indices */
    if (nrun > 64) nrun = 1;
    if (nrun > 1) {
        size_t tot = 0;
        for (int k = 0; k < nrun; k++) {
            int i0 = k ? d->run[k - 1] : 0, i1 = k < nrun - 1 ? d->run[k] : n;
            tot += ALIGN((size_t)(i1 > i0 ? i1 - i0 : 0) * esz, 16);
        }
        uint8_t *m = arena_get(tot);
        if (!m) return;
        for (int k = 0; k < nrun; k++) {
            int i0 = k ? d->run[k - 1] : 0, i1 = k < nrun - 1 ? d->run[k] : n;
            rid[k] = m;
            if (i1 <= i0) continue;
            if (idx) memcpy(m, (const uint8_t *)idx + (size_t)i0 * esz, (size_t)(i1 - i0) * esz);
            else for (int i = i0; i < i1; i++) ((uint16_t *)m)[i - i0] = (uint16_t)i;
            m += ALIGN((size_t)(i1 - i0) * esz, 16);
        }
        id = rid[0];
    }
    if (idx && nrun == 1) id = arena_get((size_t)n * esz);
    if (!vd || (idx && !id)) return;
    const int msv_sw = ff12_msvfast > 0 && !placed; /* (--msvfast: a placed-0 draw's vertex memory written once) */
    if (!placed && !msv_sw) memcpy(vd, v, vbytes);
    if (idx && nrun == 1) memcpy(id, idx, (size_t)n * esz);
    /* --msaavp 4 / 3: a multisampled scene's GS-vertex draw changed in a cached copy (the caller's vertices when they
       are in cached memory, placed 0; a batch's room, placed 1, read once), then written to vertex memory (vd, or a new
       arena block for a room, which --fxmemo may keep and draw again): never the caller's, never twice. The arena and
       the batch rooms are GPU memory that the CPU reads uncached: scanning and changing them in place cost the GS
       thread ~2 ms a frame for ~25 draws (devices 1118-2347 / 1119-0020: g13 fight 67 -> 60 %, census in the --msaa
       line), so they are only read once, by memcpy, and only for a draw whose first triangle is flat (2D) */
    if (__builtin_expect(ff12_hud1x > 0, 0)) {     /* --hud1x (HB1): a depth-less GS draw into the open multisampled scene of
                                                      its target (the HUD after the 3D) ends that scene; it and the draws
                                                      after it go into a 1x scene on the same target */
        if (d->zb && srt == r && ep_cur == h1_ep && h1_rt == r) { cnt_h1[1]++; h1_rt = NULL; }   /* (3D after the HUD:
                                                      the multisampled scene reopened) */
        if (!d->zb && srt == r && s_ms && ff12_msaavp == 4 && !u && !du2 && !dr_char && !dr_i32 && (placed == 0 || placed == 1)) {
            hle_gxm_close_scene();
            scene_begin(r, NULL);
            cnt_h1[0]++;
            h1_rt = r; h1_ep = ep_cur;
        }
        if (!d->zb && srt == r && ep_cur == h1_ep) cnt_h1[2]++;
    }
    static Vtx *mcb;
    static size_t mccap;
    Vtx *msw = NULL;
    const int msva = ff12_msvatlas > 0 && d->atl;  /* (--msvatlas: an atlas batch's w is its palette row) */
    if ((ff12_msaavp == 4 || ff12_msaavp == 3) && ms_next(d) && !u && !du2 && !dr_char && !dr_i32 &&
        (placed == 0 || placed == 1) && vbytes >= 3 * sizeof(Vtx) &&
        (ff12_msaavp == 3 || !d->zb || (ff12_msaavp4 & 1))) {   /* (4: the HUD's draws - no depth buffer, joining the
                                                      3D's scene; --msaavp4 1 (test) all; 2D layers of the 3D frame stay
                                                      moved as with 1) */
        const Vtx *sv = (const Vtx *)v;            /* (placed 0: the caller's cached copy; 1: the room) */
        int nv = (int)(vbytes / sizeof(Vtx)), go = 1;
        if (ff12_msaavp == 4)                      /* (4: a 2D draw - its first triangle one z, one w; else nothing read) */
            go = sv[1].z == sv[0].z && sv[2].z == sv[0].z && (d->rv || msva || (sv[1].w == sv[0].w && sv[2].w == sv[0].w));
        if (go && vbytes > mccap) { Vtx *nb = realloc(mcb, vbytes); if (nb) { mcb = nb; mccap = vbytes; } else go = 0; }
        if (go) {
            memcpy(mcb, v, vbytes);
            cnt_msv_scan++; cnt_msv_copyb += vbytes;
            if (placed == 1) cnt_msv_copyu += vbytes;  /* (V0: of those, read from an uncached room) */
            int k, ok = 1;
            const float B = 0.5f - 1.0f / 64.0f, E = 1.0f / 64.0f;
            if (ff12_msaavp == 4) for (k = 3; k < nv && ok; k++) ok = mcb[k].z == mcb[0].z && (d->rv || msva || mcb[k].w == mcb[0].w);
            else for (k = 0, ok = 0; k < nv && !ok; k++) ok = (mcb[k].x > B - E && mcb[k].x < B + E) || (mcb[k].y > B - E && mcb[k].y < B + E);
            cnt_msv_scanv += (uint64_t)k;
            if (ok) msw = mcb;
        }
    }
    if (msv_sw && !msw) memcpy(vd, v, vbytes);     /* (--msvfast: not compensated - the plain copy, once) */
    void *mdst = msw && placed == 1 ? arena_get(vbytes) : NULL;   /* (before scene_begin: an arena wait ends scenes) */
    ff12_bt_mark(BT_D_ARENA);
    if (ff12_zview) {                              /* (--zview: does this draw use the stencil? as gc_stencil's s below) */
        int sc = d->zb && d->zb->smem && st_on != 0 ? (d->sten & 3) | (d->sten2 & 3) << 2 : 0;
        zv_st = sc != 0;
    }
    if (d->zb && (srt != r || szb != d->zb) && (ff12_mdcen | ff12_mdload | (ff12_zview & 1))) md_open(d, r, v, vbytes, idx, n, u, placed);   /* (batch 11 MD) */
    if (ff12_zro) {                                /* (--zro: does this draw write depth or stencil? as zw / gc_stencil below) */
        int sw = 0;
        if (d->zb && d->zb->smem && st_on != 0) {
            int sc = (d->sten & 3) | (d->sten2 & 3) << 2, f = sc & 3, b = (sc >> 2) & 3;
            sw = f == 1 || f == 2 || b == 1 || b == 2;
        }
        zro_wr = !d->zb || d->zwrite || sw;
    }
    scene_begin(r, d->zb);
    if (gp_rt && r != gp_rt && srt == r) gp_cls |= d->tex_rt == gp_rt ? (gp_insc ? 4 : 1) : 2;   /* (GP4 census) */
    int msv_due = msv_sw && msw;                   /* (--msvfast: vd still to be written, from msw) */
    if (msw && s_ms) {
        int nv = (int)(vbytes / sizeof(Vtx)), ni = idx ? n : (n < nv ? n : nv);
        cnt_msv_walk++; cnt_msv_walkt += (uint64_t)(ni / 3);
        cnt_msv_walk0 += (uint64_t)(placed == 0);
        ff12_bt_mark(BT_D_MSC);                    /* (V0: --rtprof 1's d_mscomp: the compensation, d_mswr: its write) */
        const int kq = (d->rv ? 1 : 0) | (msva ? 2 : 0);   /* (--msvatlas: bit 1, w not a perspective w) */
        int ch = ff12_msaavp == 4 ? (ff12_msvmemo > 0 && nv > 0 ? ms_vp_memo(msw, nv, idx, ni, kq) : ms_vp_comp(msw, nv, idx, ni, kq))
                                  : ms_edge_ext(msw, nv, idx, ni);   /* (--msvmemo: MS1's memo) */
        ff12_bt_mark(BT_D_MSW);
        if (ch) {                                  /* (written to vertex memory: vd itself for a copy, a new block for a room) */
            void *dst = placed == 1 ? mdst : vd;
            if (dst) { memcpy(dst, msw, vbytes); vd = dst; msv_due = 0; }
        }
    }
    if (msv_due) { ff12_bt_mark(BT_D_MSW); memcpy(vd, msw, vbytes); }   /* (unchanged: msw is still the caller's vertices) */
    BeDraw d_ms;                                   /* (--msaa: a multisampled scene's fragment programs cannot read the
                                                      target - sceGxm refuses them, 805b0003 - so DATE is not tested
                                                      there: counted) */
    if (s_ms && d->date) { d_ms = *d; d_ms.date = 0; d = &d_ms; cnt_ms_date++; }
    if (srt != r) return;
    CBZ(1, "cb_s1");
    ff12_bt_mark(BT_D_SCENE);
    if (ff12_rclip > 0) {                          /* --rclip: the scissor as the region clip, or the whole target */
        int c[4] = {0, 0, r->w, r->h};
        if (rclip_ok(d)) {
            c[0] = d->sx < 0 ? 0 : d->sx; c[1] = d->sy < 0 ? 0 : d->sy;
            c[2] = d->sx + d->sw > r->w ? r->w : d->sx + d->sw; c[3] = d->sy + d->sh > r->h ? r->h : d->sy + d->sh;
            cnt_rclip_draws++;
        }
        if (memcmp(c, rc_cur, sizeof c)) {
            sceGxmSetRegionClip(CTX, SCE_GXM_REGION_CLIP_OUTSIDE, (unsigned)c[0], (unsigned)c[1], (unsigned)(c[2] - 1),
                                (unsigned)(c[3] - 1));
            memcpy(rc_cur, c, sizeof c);
            cnt_rclip_set++;
        }
    }
    if (dr_vp1) {                                  /* --envdiag 4 (diagnostic): everything into pixel 0, 0 */
        sceGxmSetViewport(CTX, 0.5f, 0.25f, 0.5f, 0.25f, 0.5f, 0.5f);
        dr_vp_set = 1;
    }
    if (gpd) {
        if (cnt_scenes != gpd_sc0) cnt_gpd[1]++;
        if (cp && d->tex_rt == r) cnt_gpd[2]++;
        if (s_ms) cnt_gpd[3]++;
        if (gpd & 2) { sceGxmSetViewport(CTX, 0.5f, 0.25f, 0.5f, 0.25f, 0.5f, 0.5f); gpd_vp = 1; cnt_gpd[4]++; }   /* (--gpdbg 2) */
    }
    if (placed == 2) cs_ep = ep_cur;               /* (the static arena: in use by this scene's epoch) */
    if (placed == 3) cc_ep = ep_cur;               /* (--cchar: the character arena) */
    if (placed == 4) cl_ep = ep_cur;               /* (--envgpu: the lit arena) */
    /* in use by this scene's epoch (scene_begin may have begun a new one) */
    arena_use(vd);
    if (id) arena_use(id);
    dr_rv = !du2 && !u && d->rv && vprog_r;        /* (--glyphbatch: only when be_rv_ok said so) */
    dr_atl = !du2 && !u && !dr_rv && d->atl && vprog_a;   /* (--clutatlas: only when be_atl_ok said so) */
    dr_ra = dr_rv && d->atl && vprog_ra;           /* (--glyphbatch 2: only when be_rvatl_ok said so) */
    dr_gf = !du2 && !u && !dr_rv && !dr_atl && d->fog == 3 && vprog_gf;   /* (--fog 3) */
    int native = dr_char ? (dr_char == 2 ? 8 : 6) : du2 ? 2 : dr_fu && u ? 17 : u ? 1 : dr_ra ? 7 : dr_rv ? 3 : dr_atl ? 5 : dr_gf ? 9 : 0;
    int vpc = dr_s7 && native == 1 ? 15 : dr_w && dr_ws && native == 1 ? 14 : dr_w && native == 1 ? 13 : dr_lit && native == 1 ? 10 : native == 1 && dr_i32 ? 4 : native;   /* (10: --envgpu's lit program) */  /* (4: u32 indices, the native program indexed by 32 bits; 6: characters,
                                                      also u32) */
    if (vp_cur != vpc) {
        sceGxmSetVertexProgram(CTX, vpc == 17 ? vprog_fu : vpc == 15 ? vprog_s7 : vpc == 14 ? vprog_w2 : vpc == 13 ? vprog_w : vpc == 10 ? vprog_nl : vpc == 9 ? vprog_gf : vpc == 8 ? vprog_cs[1] : vpc == 7 ? vprog_ra : vpc == 6 ? vprog_c : vpc == 4 ? vprog_n32 : native == 5 ? vprog_a : native == 3 ? vprog_r :
                               native == 2 ? vprog_n2 : native ? vprog_n : vprog);
        vp_cur = vpc; gc.fp = NULL;
        if (__builtin_expect(fsc_on, 0)) fsc_vp_set++;
    }
    if (cp) { tx = &cp->tex; cp->use = ep_cur; }
    else if (d->tex_rt) {
        if (d->tex_rt != r) { tx = &d->tex_rt->tex; d->tex_rt->use = ep_cur; }
        if (d->dof && tx != &dummy_tex) {          /* (--dofrt 2: its control words with a bilinear sampler) */
            txr = *tx;
            sceGxmTextureSetMinFilter(&txr, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMagFilter(&txr, SCE_GXM_TEXTURE_FILTER_LINEAR);
            tx = &txr;
        }
    }
    else if (d->tex) {
        tx = d->mip && d->tex->mips > 1 && !d->rv ? &d->tex->texm : &d->tex->tex;   /* (--envmip: V_MIP's) */
        if (tx == &d->tex->tex && hrep_ok(d)) {    /* (--hrep: its control words with REPEAT addressing) */
            txr = d->tex->tex;
            sceGxmTextureSetUAddrMode(&txr, SCE_GXM_TEXTURE_ADDR_REPEAT);
            sceGxmTextureSetVAddrMode(&txr, SCE_GXM_TEXTURE_ADDR_REPEAT);
            tx = &txr;
            cnt_hrep++;
        }
        d->tex->use = d->tex->puse = ep_cur; arena_use(d->tex->mem);
        if (dr_fu == 2 && dr_fu2 && d->pal && d->pal->mem && d->tex->fmt == BE_L8) {   /* (--mflush 128: a P8 view of row 1) */
            if (tx != &txr) { txr = *tx; tx = &txr; }
            sceGxmTextureSetFormat(&txr, SCE_GXM_TEXTURE_FORMAT_P8_ABGR);
            sceGxmTextureSetPalette(&txr, (const uint8_t *)d->pal->mem + (size_t)dr_fu2->row1 * 1024u);
        }
    }
    r->use = ep_cur;
    r->gq_ep = sc_epoch;                           /* (--gp4) */
    md_boxq(d, r, native);
    int zon = szb && d->zb && d->depth != DT_OFF;
    SceGxmDepthWriteMode zw = szb && d->zb && d->zwrite ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED;
    gc_depth(zon ? dfunc[d->depth] : SCE_GXM_DEPTH_FUNC_ALWAYS, zw);
    if (st_on > 0) {                               /* --dstencil */
        int s = szb && d->zb && szb->smem ? (d->sten & 3) | (d->sten2 & 3) << 2 : 0;
        if (s != gc_st) gc_stencil(s);
        if (s && ff12_mdload == 2) {               /* (--mdload 2's check: no stencil read between a load skipped so and a clear) */
            uint8_t *dy = &szb->mz_dirty[szb->ms && !s_ms];
            if (*dy && ((s & 3) == 3 || ((s >> 2) & 3) == 3)) {
                cnt_mz[1]++;
                static int nlog;
                if (nlog++ < 8) LOG("MZ f%llu: stencil read before a whole-target clear in a %dx%d depth buffer%s (target %dx%d, sten %d/%d)\n",
                                    (unsigned long long)hle_frame, szb->w, szb->h, szb->ms ? (s_ms ? " (4x)" : " (1x twin)") : "",
                                    r->w, r->h, d->sten, d->sten2);
            } else if (*dy && s == 2 && d->depth == DT_OFF && d->sx <= 0 && d->sy <= 0 && d->sx + d->sw >= r->w &&
                       d->sy + d->sh >= r->h) { *dy = 0; cnt_mz[2]++; }
        }
        if (((s & 3) == 1 || ((s >> 2) & 3) == 1) && !szb->md_st1[szb->ms && !s_ms]) {   /* (MD: stencil may be non-zero) */
            szb->md_st1[szb->ms && !s_ms] = 1;
            cnt_md_st1++;
            static int nlog;
            if (nlog++ < 8) LOG("MDCEN f%llu: stencil set to 1 in a %dx%d depth buffer%s (target %dx%d)\n", (unsigned long long)hle_frame,
                                szb->w, szb->h, szb->ms ? (s_ms ? " (4x samples)" : " (its 1x twin)") : "", r->w, r->h);
        }
        cnt_sten[s & 3]++;
    }
    if (__builtin_expect(ff12_chdbg & 4, 0) && dr_char) ff12_bt_mark(BT_F_TEXRT);   /* (--chdbg 4, lane CH sizing: a char
                                                      draw's d_prog split - "texrt" up to here (programs, texture, depth),
                                                      d_prog the fragment-program choice after) */
    int op = d->shuf ? 3 : d->pass2 && d->onepass && !s_ms;   /* the second pass in this one (a reading fragment program;
                                                      --msaa: not in a multisampled scene, two passes there) */
    const Fs *f = fs_for(variant_of(d, d->atest, op, d->cmask));
    if (op == 3 && is_uber(f)) return;   /* (be_shuffle_ok said no: not asked for) */
    if (op && is_uber(f)) {   /* that variant did not compile: two passes after all */
        op = 0;
        cnt_op_fail++;
        f = fs_for(variant_of(d, d->atest, 0, d->cmask));
    }
    if (ff12_pt_cur && (ff12_ptdbg & 3) && !op && !d->pass2 && !d->date && (native == 0 || native == 5)) {   /* (--ptdbg 1 / 2) */
        const Fs *fq = pt_fs(variant_of(d, d->atest, 0, d->cmask), (ff12_ptdbg & 2) ? 2 : 1);
        if (fq) { f = fq; cnt_pt[0]++; } else cnt_pt[1]++;
    }
    cnt_op += (uint64_t)op;
    int rd = (op || d->date) && !is_uber(f);   /* (DATE: the uber shader draws without it) */
    if (dr_dst && !op && !s_ms) { f = dr_f; rd = 1; }   /* (--dread 2: chosen above; the scene is 1x) */
    if (d->date && !rd) cnt_date_lost++;
    int tp = d->pass2 && !op ? ff12_gpu_twopass : 0;
    if (tp == 7) {                                 /* (diagnostic) the first pass without its alpha test */
        float no[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const Fs *fn = fs_for(variant_of(d, no, 0, d->cmask));
        rd = d->date && !is_uber(fn);
        f = fn;
    }
    if (s_ms) { cnt_ms_rd += (uint64_t)(rd != 0); cnt_ms_shuf += (uint64_t)(op == 3); }
    SceGxmFragmentProgram *fp = fprog(d, d->cmask, f, native, rd);
    CBZ(2, "cb_s2");
    ff12_bt_mark(BT_D_PROG);
    SceGxmFragmentProgram *fpf = dr_char && dr_cmix ? fprog(d, d->cmask, f, 6, rd) : NULL, *fp2f = NULL;   /* (--cchar: the full
                                                      program's, for the sub-draws that need it) */
    const SceGxmTexture *tx0 = tx;                 /* (the texture as the uber shader samples it) */
    {   /* --texfilt: the sampler's bilinear (V_FLH) on a copy of the control words; V_FL4 point taps of level 0 */
        int p8v, fl = tf_mode(d, &p8v);
        if (ff12_pinkfb && d->pink) cnt_pink_d++;
        if (fl && is_uber(f)) { cnt_tf_lost++; fl = 0; }   /* (the variant did not compile: point, as before) */
        if (fl) cnt_tf[fl]++;
        if (fl == 2) {                             /* (the taps' census) */
            tf_wbe_n[tf_wbe]++; tf_wbe_i[tf_wbe] += (uint64_t)n;
            {   /* (tf4tap: the first REGION_REPEAT / target-repeat taps left, with what they sample) */
                static int lg1 = 60;
                extern uint64_t ff12_present_frame;
                if ((tf_wbe == 1 || tf_wbe == 2 || tf_wbe == 9) && lg1 > 0) {
                    lg1--;
                    LOG("TF4LEFT pf%llu why %d %s %dx%d fmt %d atl %d rv %d prow %d nprow %d tsize %.0f %.0f toff %.0f %.0f mode %.0f "
                        "clamp %.0f %.0f %.0f %.0f native %d char %d n %d placed\n", (unsigned long long)ff12_present_frame, tf_wbe,
                        d->tex_rt ? "rt" : "tex", d->tex_rt ? d->tex_rt->w : d->tex ? d->tex->w : 0,
                        d->tex_rt ? d->tex_rt->h : d->tex ? d->tex->h : 0, d->tex ? d->tex->fmt : -1, d->atl, d->rv, d->prow,
                        d->nprow, d->tsize[0], d->tsize[1], d->toff[0], d->toff[1], d->mode[3], d->clampr[0], d->clampr[1],
                        d->clampr[2], d->clampr[3], native, dr_char, n);
                }
            }
            if (tf_wbe >= 5 && tf_wbe <= 7 && tf_wbe_log > 0) {
                tf_wbe_log--;
                LOG("GPU --texfilt taps: why %d tex %dx%d fmt %d tsize %.0f %.0f %.0f %.0f toff %.0f %.0f mode %.0f env %d mip %d native %d n %d\n",
                    tf_wbe, d->tex ? d->tex->w : 0, d->tex ? d->tex->h : 0, d->tex ? d->tex->fmt : -1, d->tsize[0], d->tsize[1],
                    d->tsize[2], d->tsize[3], d->toff[0], d->toff[1], d->mode[3], d->env, d->mip, native, n);
            }
        }
        if (fl == 2 && d->tex && tx == &d->tex->texm) tx = tx0 = &d->tex->tex;
        const int mfx = fl == 1 && (ff12_mipfix & 2) && !d->tex_rt && d->mip && d->tex && d->tex->mips > 1 && !d->rv;   /* (--mipfix 2:
                                                      the chain, texm, sampled bilinear - 6737's choice) */
        int tvm_slot = -1;                         /* (--uinat2 bit 6's companion --tvmemo: the filtered view's control words kept) */
        if (fl == 1 && tx != &dummy_tex && ff12_tvmemo > 0) {
            const int m = (int)d->mode[3];
            const int pm = p8v && d->atl && !d->prow && d->nprow >= 2 && d->nprow <= 4 && !is_uber(f) && !u;
            if (!pm) {
                const void *pl = p8v ? (const void *)((const uint8_t *)d->pal->mem + (d->atl ? (size_t)(d->prow - 1) * 1024u : 0)) : NULL;
                const unsigned fk = (unsigned)p8v | (((m & 3) == 0 || ((m >> 2) & 3) == 0) ? 2u : 0u) |
                                    (mfx ? 4u | ((m & 3) == 0 ? 8u : 0u) | (((m >> 2) & 3) == 0 ? 16u : 0u) : 0u);   /* (--mipfix 2) */
                for (int k = 0; k < TVM_N; k++)
                    if (tvm[k].fk == fk + 1 && tvm[k].pal == pl && !memcmp(&tvm[k].src, tx, sizeof *tx)) { tvm_slot = k; break; }
                if (tvm_slot >= 0) { txr = tvm[tvm_slot].out; tx = &txr; if (p8v) p8m_n = 0; cnt_tvm[0]++; if (p8v) cnt_tf_p8v++; goto tvm_done; }
                tvm_slot = (int)(tvm_clk++ % TVM_N);
                tvm[tvm_slot].src = *tx; tvm[tvm_slot].pal = pl; tvm[tvm_slot].fk = 0;
                tvm_fk = fk + 1;
                cnt_tvm[1]++;
            }
        }
        ff12_bt_mark(BT_D_TVM);
        if (fl == 1 && tx != &dummy_tex) {
            if (tx != &txr) { txr = *tx; tx = &txr; }
            sceGxmTextureSetMinFilter(&txr, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMagFilter(&txr, SCE_GXM_TEXTURE_FILTER_LINEAR);
            int m = (int)d->mode[3];
            if ((m & 3) == 0 || ((m >> 2) & 3) == 0) {   /* (a REPEAT axis: the sampler wraps; tf_rep_ok said it can) */
                sceGxmTextureSetUAddrMode(&txr, SCE_GXM_TEXTURE_ADDR_REPEAT);
                sceGxmTextureSetVAddrMode(&txr, SCE_GXM_TEXTURE_ADDR_REPEAT);
            }
            if (mfx) {                             /* (--mipfix 2: a mip chain's CLAMP axes clamp in the
                                                      sampler too - the shader's clamp to level 0's texel centres reaches
                                                      past a smaller level's last centre, and REPEAT blended the far edge in) */
                sceGxmTextureSetUAddrMode(&txr, (m & 3) == 0 ? SCE_GXM_TEXTURE_ADDR_REPEAT : SCE_GXM_TEXTURE_ADDR_CLAMP);
                sceGxmTextureSetVAddrMode(&txr, ((m >> 2) & 3) == 0 ? SCE_GXM_TEXTURE_ADDR_REPEAT : SCE_GXM_TEXTURE_ADDR_CLAMP);
            }
            if (p8v) {                             /* the CLUT texture as P8 with the batch's palette */
                sceGxmTextureSetFormat(&txr, SCE_GXM_TEXTURE_FORMAT_P8_ABGR);
                int pm = d->atl && !d->prow && d->nprow >= 2 && d->nprow <= 4 && !is_uber(f) && !u;
                size_t r0 = d->atl && d->prow ? (size_t)(d->prow - 1) : pm ? (size_t)d->prows[0] : 0;
                sceGxmTextureSetPalette(&txr, (const uint8_t *)d->pal->mem + (d->atl ? r0 * 1024u : 0));
                cnt_tf_p8v++;
                p8m_n = 0;
                if (pm) {                          /* --tfrows: a view per row; the vertices' rows made slots */
                    void *vc = arena_get(vbytes);
                    if (vc) {
                        memcpy(vc, vd, vbytes);    /* (a copy: the batch's own may be in place and kept, --fxmemo) */
                        Vtx *vv = (Vtx *)vc;
                        int nv = (int)(vbytes / sizeof(Vtx));   /* (every vertex: with indices n counts those) */
                        for (int i = 0; i < nv; i++) {
                            int row;
                            uint16_t q[2];
                            if (dr_ra) { memcpy(q, &vv[i].q, 4); row = (q[0] >> 10) | (q[1] >> 10) << 6; }
                            else row = (int)(vv[i].w + 0.5f);
                            int sl = 0;
                            for (int j = 1; j < d->nprow; j++) if (d->prows[j] == row) sl = j;
                            if (dr_ra) { q[0] = (uint16_t)((q[0] & 1023u) | (unsigned)sl << 10); q[1] &= 1023u; memcpy(&vv[i].q, q, 4); }
                            else vv[i].w = (float)sl;
                        }
                        vd = vc;
                        arena_use(vc);
                        for (int j = 0; j < d->nprow; j++) {
                            p8m_tx[j] = txr;
                            sceGxmTextureSetPalette(&p8m_tx[j], (const uint8_t *)d->pal->mem + (size_t)d->prows[j] * 1024u);
                        }
                        p8m_n = d->nprow;
                        cnt_tf_p8m++;
                    } else return;
                }
            }
            if (tvm_slot >= 0) { tvm[tvm_slot].out = txr; tvm[tvm_slot].fk = tvm_fk; }   /* (--tvmemo: kept for the next) */
        }
    tvm_done:;
    }
    if (dr_fu == 2 && dr_fu2 && dr_fu2->tex2 && d->pal && d->pal->mem) {   /* (--mflush 128: pass 2's texture, a P8 view of row 2,
                                                      sampled as texture 1 is: its filter and REPEAT axes) */
        BeTex *t2 = dr_fu2->tex2;
        fu2_txb = t2->tex;
        if (t2->fmt == BE_L8) {
            sceGxmTextureSetFormat(&fu2_txb, SCE_GXM_TEXTURE_FORMAT_P8_ABGR);
            sceGxmTextureSetPalette(&fu2_txb, (const uint8_t *)d->pal->mem + (size_t)dr_fu2->row2 * 1024u);
        } else cnt_fu2_odd++;
        int p8x, flx = tf_mode(d, &p8x);
        if (flx == 1) {
            sceGxmTextureSetMinFilter(&fu2_txb, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMagFilter(&fu2_txb, SCE_GXM_TEXTURE_FILTER_LINEAR);
            const int m = (int)d->mode[3];
            if ((m & 3) == 0 || ((m >> 2) & 3) == 0) {
                sceGxmTextureSetUAddrMode(&fu2_txb, SCE_GXM_TEXTURE_ADDR_REPEAT);
                sceGxmTextureSetVAddrMode(&fu2_txb, SCE_GXM_TEXTURE_ADDR_REPEAT);
            }
        }
        t2->use = t2->puse = ep_cur; arena_use(t2->mem);
    }
    ff12_bt_mark(BT_D_TXS);
    SceGxmFragmentProgram *ptfp = NULL;            /* (--ptlayer 1: the lean program; NULL: drawn as before) */
    int pttex = -1;
    const int fxl = __builtin_expect(d->fxp, 0) && (ff12_fxp & 256) && d->fxp == 2;   /* (--fxp 258, lane FXP: the VU1 fan class -
                                                      depth-less palette-atlas layers - on --ptlayer's lean shaders too) */
    if (__builtin_expect((ff12_pt_cur || fxl) && ff12_ptlayer == 1, 0) && native == 5 && !op && !rd && !d->pass2 && !d->date &&
        f != NULL && !is_uber(f) && tx == &txr && pt_init()) {
        int tcc = 0;
        if (pt_lean(d, &txr, &tcc)) {
            ptfp = pt_fprog(d, tcc);
            pttex = fspt_tex[tcc];
            if (!ptfp) cnt_ptl[3]++;
        }
    }
    SceGxmFragmentProgram *ptnfp2 = NULL;
    SceGxmFragmentProgram *ptnfp = NULL;           /* (--fxp 512 / 1024: the native-1 fans' lean program) */
    int ptntex = -1, ptnate = 0, ptntcc = 0;
    int ptnp2 = 0;                                 /* (the alpha test's second pass: the plain strict-depth one, --twopass2 bit 4) */
    if (__builtin_expect(d->fxp, 0) && d->fxp == 2 && (ff12_fxp & (512 | 1024)) && d->pass2 && d->pass2 != 1 && !op && ff12_gpu_twopass != 8 && ff12_gpu_twopass != 9) {
        if (ff12_twopass2 < 0) ff12_gpu_twopass2_on();
        ptnp2 = (ff12_twopass2 & 5) == 5 && zon && zw == SCE_GXM_DEPTH_WRITE_ENABLED && ff12_gpu_fsvar;
    }
    if (__builtin_expect(d->fxp, 0) && d->fxp == 2 && (ff12_fxp & (512 | 1024)) && ff12_ptlayer == 1 && native == 1 && vpc == 1 && u && nrun == 1 &&
        !op && !rd && (!d->pass2 || ptnp2) && !d->date && f != NULL && !is_uber(f) && tx == &txr && !d->fog && ptn_init()) {
        if (ptn_lean(d, &txr, &ptntcc, &ptnate, ff12_fxp & 1024, zw == SCE_GXM_DEPTH_WRITE_ENABLED)) {
            ptnfp = ptn_fprog(d, ptntcc * 2 + ptnate, d->cmask);
            ptntex = fsptn_tex[ptntcc * 2 + ptnate];
            if (ptnfp && ptnp2) {                  /* (pass 2: no test, the pass's colour mask) */
                int cm2 = d->pass2 == 3 ? d->cmask & 7 : d->cmask;
                ptnfp2 = ptn_fprog(d, ptntcc * 2, cm2);
                if (!ptnfp2) ptnfp = NULL;
            }
            if (!ptnfp) cnt_fxn[3]++;
        } else cnt_fxn[2]++;
    }
    FblSh *fbls = NULL;                            /* (--fblean 1 / 2 / 3: the merged layers' programs) */
    SceGxmTexture fbltx;
    if (__builtin_expect(fbl_go, 0)) {
        fbl_go = 0;
        if (native == 0 && v == (const void *)fbl_q && cp && !d->pass2 && !d->date)   /* (tx may be a filtering copy: cp's own) */
            fbls = fbl_prog(cp == fbl_half ? fbl_mode : 1, fbl_nl);
        else if (cnt_fblm[6] < 4)
            LOG("GPU --fblean: merged pass not drawn: native %d quad %d copy %d pass2 %d date %d\n", native, v == (const void *)fbl_q,
                cp != NULL, d->pass2, d->date);
        if (fbls) {
            fbltx = cp->tex;
            sceGxmTextureSetMinFilter(&fbltx, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetMagFilter(&fbltx, SCE_GXM_TEXTURE_FILTER_LINEAR);
            sceGxmTextureSetUAddrMode(&fbltx, SCE_GXM_TEXTURE_ADDR_CLAMP);
            sceGxmTextureSetVAddrMode(&fbltx, SCE_GXM_TEXTURE_ADDR_CLAMP);
        } else cnt_fblm[6]++;
    }
    CBZ(3, "cb_s3");
    ff12_bt_mark(BT_D_TEXF);
    {   /* --drawlog F0:F1 (debug, flick): the draws sampling a 1024 x 1024 texture, presents F0..F1 */
        extern long long ff12_dl_f0, ff12_dl_f1;
        extern uint64_t ff12_present_frame;
        if (ff12_dl_f0 >= 0 && (long long)ff12_present_frame >= ff12_dl_f0 && (long long)ff12_present_frame <= ff12_dl_f1 &&
            ((d->tex && d->tex->w == 1024) || (!d->tex && !d->tex_rt && d->sy >= 300))) {
            const Vtx *v0 = (const Vtx *)vd;
            LOG("DL pf%llu ep%u rt%p %dx%d n%d nat%d v%09llx uber%d fp%p rd%d tex%p mem%p fmt%d use%u pal%p pmem%p "
                "sc%d,%d,%d,%d rc%d,%d,%d,%d bl%d/%d/%d/%d cm%x pal%.0f toff%.0f,%.0f,%.0f,%.0f mode%.0f,%.0f,%.0f,%.0f "
                "at%.2f,%.2f,%.2f p2%d op%d rv%d atl%d dt%d zw%d date%d v0 %.1f,%.1f c%u,%u,%u,%u s%.1f t%.1f q%08x w%08x\n",
                (unsigned long long)ff12_present_frame, (unsigned)ep_cur, (void *)r, r->w, r->h, n, native,
                (unsigned long long)variant_of(d, d->atest, op, d->cmask), is_uber(f), (void *)fp, rd, (void *)d->tex,
                d->tex ? d->tex->mem : NULL, d->tex ? d->tex->fmt : -1, d->tex ? d->tex->use : 0, (void *)d->pal,
                d->pal ? d->pal->mem : NULL, d->sx, d->sy, d->sw, d->sh, rc_cur[0], rc_cur[1], rc_cur[2], rc_cur[3],
                d->blend, d->beq, d->bsrc, d->bdst, d->cmask, d->palon, d->toff[0], d->toff[1], d->toff[2], d->toff[3],
                d->mode[0], d->mode[1], d->mode[2], d->mode[3], d->atest[0], d->atest[1], d->atest[2], d->pass2, op,
                dr_rv, dr_atl | dr_ra << 1, d->depth, d->zwrite, d->date, v0 ? v0->x : 0.0f, v0 ? v0->y : 0.0f,
                v0 ? v0->c[0] : 0, v0 ? v0->c[1] : 0, v0 ? v0->c[2] : 0, v0 ? v0->c[3] : 0, v0 ? v0->s : 0.0f,
                v0 ? v0->t : 0.0f, v0 ? *(const uint32_t *)&v0->q : 0, v0 ? *(const uint32_t *)&v0->w : 0);
        }
    }
    if (!fp) return;
    const Fs *f2 = NULL;                           /* the second pass's */
    SceGxmFragmentProgram *fp2 = NULL;
    float at[4] = {d->atest[0], d->atest[1], d->atest[2], 1.0f};
    int tp2plain = 0;                              /* --twopass2 bit 4 (fight1): the plain second pass */
    if (d->pass2 && !op && tp != 9 && tp != 8 && d->pass2 != 1) {
        if (ff12_twopass2 < 0) ff12_gpu_twopass2_on();
        tp2plain = (ff12_twopass2 & 5) == 5 && zon && zw == SCE_GXM_DEPTH_WRITE_ENABLED && ff12_gpu_fsvar;
    }
    if (d->pass2 && !op && tp != 9) {
        int cm2 = d->pass2 == 1 ? 0 : d->pass2 == 3 ? d->cmask & 7 : d->cmask;
        int p2rd = (tp == 1 || tp == 3) && d->pass2 != 1 && ff12_gpu_fsvar && !tp2plain && !s_ms;   /* --twopass 1: no discard
                                                      (--msaa: a reading program, not in a multisampled scene) */
        if (tp2plain) {                            /* (the strict depth test keeps the first pass's pixels: no test, no
                                                      read of the target - the blend unit's own blending) */
            float no[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            f2 = fs_for(variant_of(d, no, 0, cm2));
            if (is_uber(f2)) tp2plain = 0; else cnt_tp2plain++;
        }
        if (p2rd) {
            f2 = fs_for(variant_of(d, d->atest, 4, cm2));
            if (is_uber(f2)) { p2rd = 0; cnt_tp[2]++; }
        }
        if (!p2rd && !tp2plain) f2 = fs_for(variant_of(d, at, 0, cm2));
        fp2 = fprog(d, cm2, f2, native, p2rd || (d->date && !is_uber(f2)));
        if (dr_cmix) fp2f = fprog(d, cm2, f2, 6, p2rd || (d->date && !is_uber(f2)));   /* (--cchar: the full program's) */
        cnt_tp[p2rd ? 0 : 1]++;
    } else if (d->pass2 && !op) cnt_tp[3]++;
    if (nrun > 1) cnt_runs += (uint64_t)(nrun - 1);
    SceGxmDepthFunc df1 = zon ? dfunc[d->depth] : SCE_GXM_DEPTH_FUNC_ALWAYS, df2 = df1;   /* (--twopass2 1) */
    if (fp2 && tp != 8) {
        if (ff12_twopass2 < 0) ff12_gpu_twopass2_on();
        int strict = (ff12_twopass2 & 1) && zon && zw == SCE_GXM_DEPTH_WRITE_ENABLED;
        if (strict) df2 = tp2_func(df1);
        cnt_tp2[strict ? 0 : 1]++;
    }
    if (__builtin_expect(fsc_on, 0)) {
        fs_census(d, v, vbytes, idx, n, u, native, variant_of(d, d->atest, op, d->cmask), fp2 != NULL, ptfp != NULL);
        if (sct_cur) {
            if (!sct_dr)
                LOG("SCT   first draw: tag %04x zon %d zw %d tex_rt %s blend %d pass2 %d atest %.0f n %d native %d\n",
                    (unsigned)ff12_gsp_draw_tag(), zon, zw == SCE_GXM_DEPTH_WRITE_ENABLED,
                    d->tex_rt ? (d->tex_rt == r ? "self" : "other") : "-", d->blend, d->pass2, d->atest[0], n, native);
            sct_dr++; sct_zd += zw == SCE_GXM_DEPTH_WRITE_ENABLED; sct_zt += zon;
            if (s_ms && d->tex_rt && d->tex_rt != r && sct_dl > 0) {   /* (GP4 census: a draw into the multisampled
                                                      frame sampling another target) */
                sct_dl--;
                LOG("SCT   s tag %04x native %d zon %d zw %d blend %d samples %p %dx%d drawn this present %d n %d\n",
                    (unsigned)ff12_gsp_draw_tag(), native, zon, zw == SCE_GXM_DEPTH_WRITE_ENABLED, d->blend, (void *)d->tex_rt,
                    d->tex_rt->w, d->tex_rt->h, d->tex_rt->gq_ep == sc_epoch, n);
            }
            if (!s_ms && sct_dl > 0) {             /* (GP4 census: each draw into a 1x target) */
                sct_dl--;
                LOG("SCT   d tag %04x rt %p native %d placed %d char %d du2 %d tex %d pal %d pidx %d pal_rt %d tex_rt %s %dx%d zb %d "
                    "blend %d atest %.0f pass2 %d date %d nrun %d n %d vb %u\n", (unsigned)ff12_gsp_draw_tag(), (void *)r, native, placed,
                    dr_char, du2 != NULL, d->tex != NULL, d->pal != NULL, d->pidx != NULL, d->pal_rt != NULL,
                    !d->tex_rt ? "-" : d->tex_rt == r ? "self" : d->tex_rt == gp_rt ? "frame" : "other",
                    d->tex_rt ? d->tex_rt->w : 0, d->tex_rt ? d->tex_rt->h : 0, d->zb != NULL, d->blend, d->atest[0],
                    d->pass2, d->date, d->nrun, n, (unsigned)vbytes);
            }
        }
        if (ff12_gpdbg & 8) {
            gpc_px_all = fc_px[FC_ALL];
            if (gpd) { cnt_gpd[5]++; gpd_census(d, r, v, vbytes, idx, n, variant_of(d, d->atest, op, d->cmask), fp2 != NULL, s_ms, zon, zw == SCE_GXM_DEPTH_WRITE_ENABLED); }
        }
    }
    if (d->env) env_census(d, op, fp2 != NULL, n, nrun);
    sceGxmSetVertexStream(CTX, 0, vd);
    SceGxmIndexFormat ixf = dr_i32 ? SCE_GXM_INDEX_FORMAT_U32 : SCE_GXM_INDEX_FORMAT_U16;
    if (d->pal) d->pal->use = ep_cur;
    if (d->pidx) d->pidx->use = ep_cur;
    if (d->pal_rt) d->pal_rt->use = ep_cur;
    CBZ_END();
    ff12_bt_mark(BT_D_SETUP);
    PZ_SCOPE(gpudraw);
    /* G0 (batch 6): marks for --rtprof 1's samples, each before the part it names (d_cb, d_cchar, d_eb; d_end: the
       cleanups at the return - the PZ zone, mm_leave; --bt's timers give each the time before it instead) */
    if (dr_ws) {                                   /* --wg2 1 (W2a): the water calls' sub-draws - per run (kind 6's soft
                                                      boundaries, by index count), pass 1 of its sub-draws, then the alpha
                                                      test's second pass of them (as kind 6's one draw a run) */
        const uint8_t *vbase = (const uint8_t *)vd;
        int ks = 0, acc = 0;
        for (int kr = 0; kr < wr_n && ks < dr_nws; kr++) {
            const int i1 = kr < wr_n - 1 ? wr_end[kr] : n;
            int ke = ks, a1 = acc;
            while (ke < dr_nws && a1 < i1) { a1 += 6 * (dr_ws[ke].rows - 1) * (dr_ws[ke].cols - 1); ke++; }
            if (ke == ks) continue;
            if (kr && (tp == 8 || df2 != df1)) gc_depth(df1, zw);   /* (the first pass's state again) */
            else if (kr) gc_dwrite(zw);
            for (int pass = 0; pass < (fp2 ? 2 : 1); pass++) {
                const Fs *ff = pass ? f2 : f;
                if (pass) {
                    gc_fp(fp2);
                    if (tp == 8) gc_depth(SCE_GXM_DEPTH_FUNC_NEVER, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
                    else if (df2 != df1) gc_depth(df2, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
                    else if (d->pass2 != 1) gc_dwrite(SCE_GXM_DEPTH_WRITE_DISABLED);
                } else gc_fp(fp);
                if (ff->s_tex >= 0) gc_tex((unsigned)ff->s_tex, is_uber(ff) ? tx0 : tx);
                if (ff->s_pal >= 0) gc_tex((unsigned)ff->s_pal, d->pal ? &d->pal->tex : &dummy_tex);
                gpal_bind(d, ff);
                for (int k = ks; k < ke; k++) {
                    const BeWaterSub *sb = &dr_ws[k];
                    const int ni = 6 * (sb->rows - 1) * (sb->cols - 1);
                    const uint16_t *ix = wr_ix[k];
                    if (!ix || ni <= 0) continue;
                    arena_use(ix);                 /* (an arena list: in use by this scene's epoch) */
                    dr_wsub = sb;
                    sceGxmSetVertexStream(CTX, 0, vbase + 16u * sb->v0);
                    set_uniforms(d, pass ? at : d->atest, ff, u);
                    if (!gnull) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, ix, (unsigned)ni);
                    dr_n++;
                    se_draws++;
                }
                dr_wsub = NULL;
            }
            ks = ke; acc = a1;
        }
        ff12_bt_mark(BT_D_END);
        return;
    }
    if (dr_s7) {                                   /* --sv7 1: unit 7429's calls - per run (soft boundaries, by index
                                                      count), pass 1 of its sub-draws, then the alpha test's second pass
                                                      of them (as the water's) */
        const uint8_t *vbase = (const uint8_t *)vd;
        const uint16_t *ib = (const uint16_t *)id;
        int ks = 0;
        for (int kr = 0; kr < wr_n && ks < dr_ns7; kr++) {
            const int i1 = kr < wr_n - 1 ? wr_end[kr] : n;
            int ke = ks;
            while (ke < dr_ns7 && (int)dr_s7[ke].i0 < i1) ke++;
            if (ke == ks) continue;
            if (kr && (tp == 8 || df2 != df1)) gc_depth(df1, zw);   /* (the first pass's state again) */
            else if (kr) gc_dwrite(zw);
            for (int pass = 0; pass < (fp2 ? 2 : 1); pass++) {
                const Fs *ff = pass ? f2 : f;
                if (pass) {
                    gc_fp(fp2);
                    if (tp == 8) gc_depth(SCE_GXM_DEPTH_FUNC_NEVER, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
                    else if (df2 != df1) gc_depth(df2, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
                    else if (d->pass2 != 1) gc_dwrite(SCE_GXM_DEPTH_WRITE_DISABLED);
                } else gc_fp(fp);
                if (ff->s_tex >= 0) gc_tex((unsigned)ff->s_tex, is_uber(ff) ? tx0 : tx);
                if (ff->s_pal >= 0) gc_tex((unsigned)ff->s_pal, d->pal ? &d->pal->tex : &dummy_tex);
                gpal_bind(d, ff);
                for (int k = ks; k < ke; k++) {
                    const BeS7Sub *sb = &dr_s7[k];
                    if (!sb->ni) continue;
                    dr_s7sub = sb;
                    sceGxmSetVertexStream(CTX, 0, vbase + 48u * sb->v0);
                    set_uniforms(d, pass ? at : d->atest, ff, u);
                    if (!gnull) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, ib + sb->i0, sb->ni);
                    dr_n++;
                    se_draws++;
                }
                dr_s7sub = NULL;
            }
            ks = ke;
        }
        ff12_bt_mark(BT_D_END);
        return;
    }
    if (dr_char && cb_ok(f, f2)) {                 /* --charbatch 1: the sub-draws from uniform blocks of our own */
        if (__builtin_expect(ff12_chdbg & 1, 0)) { /* (--chdbg 1: kept for the char draws right after this one) */
            chs.ok = 1; chs.r = r; chs.ep = ep_cur; chs.seq = dra_seq; chs.d = *d; chs.d.tex = NULL;
            chs.f = f; chs.f2 = f2; chs.fp = fp; chs.fp2 = fp2; chs.fpf = fpf; chs.fp2f = fp2f;
            chs.tx = *tx; chs.tx0 = *tx0; memcpy(chs.at, at, sizeof chs.at); chs.tp = tp; chs.df1 = df1; chs.df2 = df2; chs.zw = zw;
            cnt_chs[1]++;
        }
        ff12_bt_mark(BT_D_CB);
        cb_draw(d, f, f2, fp, fp2, fpf, fp2f, tx, tx0, at, tp, df1, df2, zw, (const uint8_t *)id, n);
        ff12_bt_mark(BT_D_END);
        return;
    }
    if (dr_char) {                                 /* --cchar: the sub-draws, each with its palette (pass 1 of all, then
                                                      the alpha test's second pass of all) */
        ff12_bt_mark(BT_D_CCH);
        const uint8_t *ixb = (const uint8_t *)id;
        const int small = dr_char;                 /* (the batch's program: 2 small, 1 full) */
        for (int pass = 0; pass < (fp2 ? 2 : 1); pass++) {
            const Fs *ff = pass ? f2 : f;
            if (dr_char != small) {                /* (the batch's program again after a full one) */
                dr_char = small;
                sceGxmSetVertexProgram(CTX, vprog_cs[small - 1]);
                vp_cur = small == 2 ? 8 : 6;
            }
            if (pass) {
                gc_fp(fp2);
                if (tp == 8) gc_depth(SCE_GXM_DEPTH_FUNC_NEVER, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
                else if (df2 != df1) gc_depth(df2, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);   /* (--twopass2 1) */
                else if (d->pass2 != 1) gc_dwrite(SCE_GXM_DEPTH_WRITE_DISABLED);
            } else gc_fp(fp);
            if (ff->s_tex >= 0) gc_tex((unsigned)ff->s_tex, is_uber(ff) ? tx0 : tx);
            if (ff->s_pal >= 0) gc_tex((unsigned)ff->s_pal, d->pal ? &d->pal->tex : &dummy_tex);
            gpal_bind(d, ff);
            for (int k = 0; k < dr_nsub; k++) {
                const BeCharSub *sb = &dr_subs[k];
                if (!sb->ni || sb->nmat <= 0 || sb->nmat > BE_CHAR_MAXMAT || (!sb->gi && (!ixb || sb->i0 + sb->ni > (uint32_t)n))) continue;
                dr_sub = sb;
                int want = small == 2 && !CC_FULL(sb) ? 2 : 1;
                if (want != dr_char && (want == 2 || (pass ? fp2f : fpf))) {   /* (the full / small program for this one) */
                    dr_char = want;
                    sceGxmSetVertexProgram(CTX, vprog_cs[want - 1]);
                    vp_cur = want == 2 ? 8 : 6;
                    gc_fp(want == 2 ? (pass ? fp2 : fp) : (pass ? fp2f : fpf));
                }
                if (want == 1) cnt_cc_full++;
                set_uniforms(d, pass ? at : d->atest, ff, NULL);
                if (sb->cull) {                    /* (--nchar 3: window coordinates are GS coordinates, y down: a positive
                                                      shoelace area is clockwise on the screen; --ccull 2 the other way) */
                    extern int ff12_ccull_opt;
                    int cw = (sb->cull == 1) ^ (ff12_ccull_opt == 2);
                    sceGxmSetCullMode(CTX, cw ? SCE_GXM_CULL_CW : SCE_GXM_CULL_CCW);
                }
                if (!gnull) {
                    uint64_t bt = bx_t0();
                    sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U32,
                               sb->gi ? (const void *)sb->gi : ixb + 4 * (size_t)sb->i0, sb->ni);
                    bx_add(1, bt);
                }
                if (sb->cull) sceGxmSetCullMode(CTX, SCE_GXM_CULL_NONE);
                dr_n++;
                se_draws++;
            }
        }
        dr_sub = NULL;
        ff12_bt_mark(BT_D_END);
        return;
    }
    if (u && dr_i32 && !dr_char && !du2 && !dr_lit && eb_ok(f, f2)) {   /* --envbatch 1: uniform blocks of our own */
        ff12_bt_mark(BT_D_EB);
        eb_draw(d, f, f2, fp, fp2, tx, tx0, at, tp, df1, df2, zw, nrun, rid, id, n, u);
        ff12_bt_mark(BT_D_END);
        return;
    }
    if (fbls) {                                    /* --fblean 1 / 2 / 3: the merged layers, one pass */
        sceGxmSetVertexProgram(CTX, fbls->vp);
        vp_cur = 12; gc.fp = NULL;
        gc_fp(fbls->fp[s_ms]);
        gc_tex((unsigned)fbls->tex, &fbltx);
        float tk[4 * (FBL_L + 1)];                 /* (the taps' maps) */
        const int L = fbl_nl, md = cp == fbl_half ? fbl_mode : 1;
        if (md == 1) memcpy(tk, fbl_k, sizeof(float) * 4 * (size_t)(L + 1));
        else if (md == 2) memcpy(tk, fbl_k + 4, sizeof(float) * 4 * (size_t)L);
        else for (int g = 0; g < fbls->T; g++) {   /* (3: a group's middle layer) */
            int l0 = fbl_grp(L, g), l1 = g + 1 < fbls->T ? fbl_grp(L, g + 1) : L;
            memcpy(tk + 4 * g, fbl_k + 4 * (1 + (l0 + l1 - 1) / 2), sizeof(float) * 4);
        }
        void *vb, *fb;
        sceGxmReserveVertexDefaultUniformBuffer(CTX, &vb);
        bu_vseq++;
        float sc[2] = {2.0f / (float)d->rt->w, 2.0f / (float)d->rt->h};
        sceGxmSetUniformDataF(vb, fbls->pscale, 0, 2, sc);
        sceGxmSetUniformDataF(vb, fbls->pk, 0, 4 * (unsigned)fbls->T, tk);
        sceGxmReserveFragmentDefaultUniformBuffer(CTX, &fb);
        bu_fseq++;
        sceGxmSetUniformDataF(fb, fbls->pc, 0, 4 * (unsigned)L, fbl_c);
        if (!gnull && ff12_fblean != 13) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, seq_idx, (unsigned)fbl_nv);
        dr_n++;
        se_draws++;
        cnt_fblm[0]++;
        ff12_bt_mark(BT_D_END);
        return;
    }
    if (ptfp) {                                    /* --ptlayer 1: the lean shaders (their own uniforms, below) */
        sceGxmSetVertexProgram(CTX, vprog_pt);
        vp_cur = 11; gc.fp = NULL;
        cnt_ptl[0]++;
        cnt_fxl += (uint64_t)fxl;
    }
    if (ptnfp) {                                   /* --fxp 512 / 1024: the native-1 fans' lean shaders */
        sceGxmSetVertexProgram(CTX, vprog_ptn);
        vp_cur = 16; gc.fp = NULL;
        cnt_fxn[ptnate ? 0 : 1]++;
    }
    if (__builtin_expect(d->fxp, 0)) fxp_cen(d, v, idx, n, native, ptfp != NULL || ptnfp != NULL, f);   /* (--fxp: the class's census) */
    const int fxq = d->fxp && (ff12_fxpdbg & 2);   /* (--fxpdbg 2: a 1x1 viewport - the class's pixels gone) */
    if (__builtin_expect(fxq, 0)) sceGxmSetViewport(CTX, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f);
    const int ptq = ff12_pt_cur && (ff12_ptdbg & 4);   /* (--ptdbg 4: a quarter of the pixels) */
    if (ptq) {
        float bq = s_ms && (ff12_msaavp == 1 || ff12_msaavp == 4) ? -(0.5f - 1.0f / 64.0f) : 0.0f;
        sceGxmSetViewport(CTX, r->w / 2.0f + bq, r->w / 4.0f, r->h / 2.0f + bq, r->h / 4.0f, 0.5f, 0.5f);
        cnt_pt[3]++;
    }
    for (int k = 0; k < nrun; k++) {
        int i0 = nrun > 1 && k ? d->run[k - 1] : 0, i1 = nrun > 1 && k < nrun - 1 ? d->run[k] : n;
        const void *ix = nrun > 1 ? (const void *)rid[k] : id ? id : seq_idx;
        if (i1 <= i0) continue;
        const BeNative *uk = d->runu && nrun > 1 ? &d->runu[k] : u;   /* (--envsub: the run's own uniforms) */
        if (dr_lit) dr_lk = d->runl && nrun > 1 ? &d->runl[k] : dr_l0;   /* (--envgpu: its light) */
        if (k && (tp == 8 || df2 != df1)) gc_depth(df1, zw);   /* (--twopass2 1: its function too) */
        else if (k) gc_dwrite(zw);                 /* the first pass's state again */
        if (ptnfp) {                               /* (--fxp 512 / 1024) */
            gc_fp(ptnfp);
            gc_tex((unsigned)ptntex, tx);
            void *vb, *fb;
            sceGxmReserveVertexDefaultUniformBuffer(CTX, &vb);
            bu_vseq++;
            float sc[2] = {2.0f / (float)d->rt->w, 2.0f / (float)d->rt->h};
            float tc[4] = {d->tsize[0] / d->tsize[2], d->tsize[1] / d->tsize[3], d->toff[0] / d->tsize[2], d->toff[1] / d->tsize[3]};
            float ka[2] = {d->mode[1] > 0.5f ? d->toff[2] / 16384.0f : 1.0f / 128.0f, 0.0f};
            sceGxmSetUniformDataF(vb, pptn_scale, 0, 2, sc);
            for (int i2 = 0; i2 < 4; i2++) sceGxmSetUniformDataF(vb, pptn_m[i2], 0, 4, uk->m + 4 * i2);
            sceGxmSetUniformDataF(vb, pptn_cs, 0, 4, uk->cs);
            sceGxmSetUniformDataF(vb, pptn_par, 0, 4, uk->par);
            sceGxmSetUniformDataF(vb, pptn_xf, 0, 4, uk->xf);
            sceGxmSetUniformDataF(vb, pptn_tc, 0, 4, tc);
            sceGxmSetUniformDataF(vb, pptn_ka, 0, 2, ka);
            if (ptnate) {
                sceGxmReserveFragmentDefaultUniformBuffer(CTX, &fb);
                bu_fseq++;
                sceGxmSetUniformDataF(fb, pptn_at[ptntcc * 2 + 1], 0, 4, d->atest);
            }
            if (!gnull) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, ixf, ix, (unsigned)(i1 - i0));
            dr_n++;
            se_draws++;
            if (ptnfp2) {                          /* the failing pixels: the plain lean pass, strict depth, no depth write */
                gc_fp(ptnfp2);
                if (df2 != df1) gc_depth(df2, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
                else if (d->pass2 != 1) gc_dwrite(SCE_GXM_DEPTH_WRITE_DISABLED);
                gc_tex((unsigned)fsptn_tex[ptntcc * 2], tx);
                if (!gnull) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, ixf, ix, (unsigned)(i1 - i0));
                cnt_fxn[1] += 0;
            }
            continue;
        }
        if (ptfp) {                                /* (--ptlayer 1) */
            gc_fp(ptfp);
            gc_tex((unsigned)pttex, tx);
            void *vb;
            sceGxmReserveVertexDefaultUniformBuffer(CTX, &vb);
            bu_vseq++;
            const int fst = d->mode[2] > 0.5f;
            float sc[2] = {2.0f / (float)d->rt->w, 2.0f / (float)d->rt->h};
            float tc[4] = {(fst ? 1.0f : d->tsize[0]) / d->tsize[2], (fst ? 1.0f : d->tsize[1]) / d->tsize[3],
                           d->toff[0] / d->tsize[2], d->toff[1] / d->tsize[3]};
            float ka[2] = {(d->mode[1] > 0.5f ? d->toff[2] / 16384.0f : 1.0f / 128.0f) * 255.0f, fst ? 1.0f : 0.0f};
            sceGxmSetUniformDataF(vb, ppt_scale, 0, 2, sc);
            sceGxmSetUniformDataF(vb, ppt_tc, 0, 4, tc);
            sceGxmSetUniformDataF(vb, ppt_ka, 0, 2, ka);
            if (!gnull) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, ixf, ix, (unsigned)(i1 - i0));
            dr_n++;
            se_draws++;
            continue;
        }
        if (__builtin_expect(ff12_cutz & 128, 0) && (fp2 ? 1 : !d->pass2 && !d->onepass) && cz_nev(d, nrun, k)) cnt_cznev[fp2 ? 0 : 1]++;   /* (--cutz 128) */
        else {
        gc_fp(fp);
        if (f->s_tex >= 0) gc_tex((unsigned)f->s_tex, is_uber(f) ? tx0 : tx);
        if (f->s_pal >= 0) gc_tex((unsigned)f->s_pal, d->pal ? &d->pal->tex : &dummy_tex);
        gpal_bind(d, f);
        if (ff12_gpu_gxmcache) {                   /* (no timing) */
            ff12_bt_mark(BT_D_SETUP);
            { GZ_SCOPE(ev_un); set_uniforms(d, d->atest, f, uk); }
            ff12_bt_mark(BT_D_UNI);
            uint64_t bt = bx_t0();
            { GZ_SCOPE(ev_dr); if (!gnull) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, ixf, ix, (unsigned)(i1 - i0)); }
            bx_add(1, bt);
            ff12_bt_mark(BT_D_DRAW);
        } else {
            SceInt64 t0 = sceKernelGetProcessTimeWide();
            set_uniforms(d, d->atest, f, uk);
            SceInt64 t1 = sceKernelGetProcessTimeWide();
            if (!gnull) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, ixf, ix, (unsigned)(i1 - i0));
            dr_us[0] += (uint64_t)(t1 - t0);
            dr_us[1] += (uint64_t)(sceKernelGetProcessTimeWide() - t1);
        }
        dr_n++;
        se_draws++;
        }
        if (fp2) {                                 /* the pixels that failed the alpha test */
            gc_fp(fp2);
            if (tp == 8) gc_depth(SCE_GXM_DEPTH_FUNC_NEVER, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);
            else if (df2 != df1) gc_depth(df2, d->pass2 != 1 ? SCE_GXM_DEPTH_WRITE_DISABLED : zw);   /* (--twopass2 1) */
            else if (d->pass2 != 1) gc_dwrite(SCE_GXM_DEPTH_WRITE_DISABLED);
            if (f2->s_tex >= 0) gc_tex((unsigned)f2->s_tex, is_uber(f2) ? tx0 : tx);
            if (f2->s_pal >= 0) gc_tex((unsigned)f2->s_pal, d->pal ? &d->pal->tex : &dummy_tex);
            gpal_bind(d, f2);
            set_uniforms(d, at, f2, uk);
            uint64_t bt = bx_t0();
            if (!gnull) sceGxmDraw(CTX, SCE_GXM_PRIMITIVE_TRIANGLES, ixf, ix, (unsigned)(i1 - i0));
            bx_add(1, bt);
            ff12_bt_mark(BT_D_P2);
        }
    }
    if (ptq || fxq) vp_set(r);
    if (gpd_vp) { gpd_vp = 0; vp_set(r); }
    ff12_bt_mark(BT_D_END);
}

/* --msaavp 3: a multisampled scene's GS triangles (a list; indexed or not) with a vertex exactly on the target's left
   or top edge (GS x or y = 0: PUT_BIAS) and none far past it - the full-screen layers, fades, clears drawn as sprites -
   have that vertex carried one pixel past the edge: its attributes (z, colour, s t q) extended along the triangle's own
   plane (from its current corners: a corner moved already lies on that plane), so every pixel the triangle covered
   interpolates as before and the edge pixels' outer samples (the edge was on the pixel centres) are covered too, as
   the GS and a 1x scene draw that pixel. Triangles with one w only (affine). vt: the vertices, changed in place */
static int ms_edge_ext(Vtx *vt, int nv, const uint16_t *idx, int ni)
{
    const float B = 0.5f - 1.0f / 64.0f, E = 1.0f / 64.0f;
    int moved_any = 0;
    for (int t = 0; t + 2 < ni; t += 3) {
        int k0 = idx ? idx[t] : t, k1 = idx ? idx[t + 1] : t + 1, k2 = idx ? idx[t + 2] : t + 2;
        if (k0 >= nv || k1 >= nv || k2 >= nv) continue;
        Vtx *o[3] = {&vt[k0], &vt[k1], &vt[k2]};
        int on = 0;
        for (int k = 0; k < 3; k++) on |= (o[k]->x > B - E && o[k]->x < B + E) || (o[k]->y > B - E && o[k]->y < B + E);
        if (!on || o[0]->w != o[1]->w || o[0]->w != o[2]->w) continue;
        float bx = o[1]->x - o[0]->x, by = o[1]->y - o[0]->y, cx = o[2]->x - o[0]->x, cy = o[2]->y - o[0]->y;
        float det = bx * cy - cx * by;
        if (det > -1e-4f && det < 1e-4f) continue;
        float A[3][8], gx[8], gy[8];                /* z, colour 0..3, s, t, q */
        for (int k = 0; k < 3; k++) {
            A[k][0] = o[k]->z; A[k][5] = o[k]->s; A[k][6] = o[k]->t; A[k][7] = o[k]->q;
            for (int j = 0; j < 4; j++) A[k][1 + j] = o[k]->c[j];
        }
        for (int j = 0; j < 8; j++) {
            float db = A[1][j] - A[0][j], dc = A[2][j] - A[0][j];
            gx[j] = (db * cy - dc * by) / det; gy[j] = (dc * bx - db * cx) / det;
        }
        int moved = 0;
        for (int ax = 0; ax < 2; ax++) {           /* 0: the left edge (x), 1: the top edge (y) */
            float m[3];
            for (int k = 0; k < 3; k++) m[k] = ax ? o[k]->y : o[k]->x;
            if (m[0] < B - 1.0f - E || m[1] < B - 1.0f - E || m[2] < B - 1.0f - E) continue;   /* (far past: covered) */
            const float *g = ax ? gy : gx;
            for (int k = 0; k < 3; k++) {
                if (!(m[k] > B - E && m[k] < B + E)) continue;
                Vtx *q = o[k];                     /* one pixel back along the axis */
                if (ax) q->y -= 1.0f; else q->x -= 1.0f;
                q->z -= g[0]; q->s -= g[5]; q->t -= g[6]; q->q -= g[7];
                for (int j = 0; j < 4; j++) {
                    float cv = (float)q->c[j] - g[1 + j];
                    q->c[j] = (uint8_t)(cv < 0.0f ? 0 : cv > 255.0f ? 255 : cv + 0.5f);
                }
                moved = 1;
            }
        }
        if (moved) { cnt_msext_tris++; moved_any = 1; }
    }
    if (moved_any) cnt_msext_draws++;
    return moved_any;
}

/* --msvfast N (V2) for one triangle of ms_vp_comp: the same gradients and updates with integer tests in place of the
   float compares (the A9's vcmp + vmrs): an attribute bit-equal at the three vertices (colours: equal bytes) has a zero
   or NaN numerator, and num * det * B is then exactly num / det * B (det finite); g's "not zero" as its bits << 1 (a
   NaN counts as not zero, as g != 0 does). 1: the varying ones as num * (B / det), not bit-exact. 1: the triangle changed */
static inline uint32_t msv_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static int msv_fast_tri(Vtx *o[3], uint8_t *done, const int k[3], float det, float bx, float by, float cx, float cy,
                        int keepq, float A[3][8])
{
    const float B = 0.5f - 1.0f / 64.0f;
    const int fin = det <= 3.4e38f && det >= -3.4e38f;
    const float rd = ff12_msvfast == 1 ? B / det : 0.0f;
    float g[8];
    unsigned nz = 0;                               /* bit j: g[j] is not zero */
    for (int j = 0; j < 8; j++) {
        if (j == 7 && keepq) { g[j] = 0.0f; continue; }
        float db = A[1][j] - A[0][j], dc = A[2][j] - A[0][j];
        float num = (db * cy - dc * by) + (dc * bx - db * cx);
        int same = j >= 1 && j <= 4 ? o[0]->c[j - 1] == o[1]->c[j - 1] && o[0]->c[j - 1] == o[2]->c[j - 1]
                                    : msv_bits(A[0][j]) == msv_bits(A[1][j]) && msv_bits(A[0][j]) == msv_bits(A[2][j]);
        if (same && fin) g[j] = num * det * B;
        else if (ff12_msvfast == 1) g[j] = num * rd;
        else g[j] = num / det * B;
        nz |= (unsigned)((msv_bits(g[j]) << 1) != 0) << j;
    }
    if (!nz) { cnt_msv_flat++; return 0; }         /* (nothing varies: as it is) */
    for (int j = 0; j < 3; j++) {
        if (done) { if (done[k[j]]) continue; done[k[j]] = 1; }
        Vtx *q = o[j];
        q->z -= g[0]; q->s -= g[5]; q->t -= g[6];
        if (!keepq) q->q -= g[7];
        if (nz & 0x1E)
            for (int c = 0; c < 4; c++) {
                if (!(nz & (2u << c))) continue;
                float cv = (float)q->c[c] - g[1 + c];
                q->c[c] = (uint8_t)(cv < 0.0f ? 0 : cv > 255.0f ? 255 : cv + 0.5f);
            }
    }
    return 1;
}

/* --hudbe 1 (HB2b, batch 12 lane HB): msv_fast_tri's result with only the varying attributes computed. Varying = the
   three vertices' bytes differ (read from memory as integers). A flat float attribute must be finite and not -0 (its
   gradient is then a signed zero and the subtraction leaves it as it is), else -1: the caller takes the old path.
   det is finite here (the caller's test). 1: the triangle changed, 0: nothing varies (as it is) */
static inline uint32_t hb_u32(const void *p) { uint32_t u; memcpy(&u, p, 4); return u; }
static int msv_hb_tri(Vtx *o[3], uint8_t *done, const int k[3], float det, float bx, float by, float cx, float cy,
                      int keepq)
{
    const float B = 0.5f - 1.0f / 64.0f;
    static const uint8_t off[4] = {offsetof(Vtx, z), offsetof(Vtx, s), offsetof(Vtx, t), offsetof(Vtx, q)};
    const uint8_t *p0 = (const uint8_t *)o[0], *p1 = (const uint8_t *)o[1], *p2 = (const uint8_t *)o[2];
    float g[8];
    unsigned var = 0, nz = 0;                      /* bit j: attribute j (z, colour 0..3, s, t, q as msv_fast_tri) varies /
                                                      its gradient is not zero */
    for (int a = 0; a < 4; a++) {
        if (a == 3 && keepq) break;
        const uint32_t a0 = hb_u32(p0 + off[a]), a1 = hb_u32(p1 + off[a]), a2 = hb_u32(p2 + off[a]);
        if (a0 == a1 && a0 == a2) {
            if ((a0 & 0x7FFFFFFFu) >= 0x7F800000u || a0 == 0x80000000u || ((a0 & 0x7F800000u) == 0 && (a0 & 0x7FFFFFu)))
                return -1;                         /* (NaN / inf, -0, a denormal: a flush-to-zero mode would change it) */
            continue;
        }
        const int j = a ? a + 4 : 0;
        float A0, A1, A2;
        memcpy(&A0, &a0, 4); memcpy(&A1, &a1, 4); memcpy(&A2, &a2, 4);
        float db = A1 - A0, dc = A2 - A0;
        float num = (db * cy - dc * by) + (dc * bx - db * cx);
        g[j] = num / det * B;
        var |= 1u << j;
        nz |= (unsigned)((msv_bits(g[j]) << 1) != 0) << j;
    }
    if (hb_u32(o[0]->c) != hb_u32(o[1]->c) || hb_u32(o[0]->c) != hb_u32(o[2]->c))
        for (int c = 0; c < 4; c++) {
            if (o[0]->c[c] == o[1]->c[c] && o[0]->c[c] == o[2]->c[c]) continue;
            float A0 = o[0]->c[c], A1 = o[1]->c[c], A2 = o[2]->c[c];
            float db = A1 - A0, dc = A2 - A0;
            float num = (db * cy - dc * by) + (dc * bx - db * cx);
            g[1 + c] = num / det * B;
            var |= 2u << c;
            nz |= (unsigned)((msv_bits(g[1 + c]) << 1) != 0) << (1 + c);
        }
    cnt_hb[5] += (uint64_t)__builtin_popcount(var);
    if (!nz) { cnt_msv_flat++; cnt_hb[1]++; return 0; }   /* (nothing varies: as it is) */
    for (int j = 0; j < 3; j++) {
        if (done) { if (done[k[j]]) continue; done[k[j]] = 1; }
        Vtx *q = o[j];
        if (var & 1) q->z -= g[0];                 /* (a flat one: x - (+-0) = x, x not -0) */
        if (var & 0x20) q->s -= g[5];
        if (var & 0x40) q->t -= g[6];
        if (var & 0x80) q->q -= g[7];              /* (keepq: never set) */
        if (nz & 0x1E)
            for (int c = 0; c < 4; c++) {
                if (!(nz & (2u << c))) continue;
                float cv = (float)q->c[c] - g[1 + c];
                q->c[c] = (uint8_t)(cv < 0.0f ? 0 : cv > 255.0f ? 255 : cv + 0.5f);
            }
    }
    cnt_hb[0]++;
    return 1;
}
/* --hudbe 1: ms_vp_comp's loop (--msvfast 2) with msv_hb_tri; the w and degenerate tests on the values' bits (equal bits
   and not NaN: the floats are equal; else the float test decides) */
static int ms_vp_hb(Vtx *vt, int nv, const uint16_t *idx, int ni, int keepq)
{
    const int igw = keepq & 2;
    keepq &= 1;
    static uint8_t *done;
    static int dcap;
    if (idx) {
        if (nv > dcap) { uint8_t *nb = realloc(done, (size_t)nv); if (!nb) return 0; done = nb; dcap = nv; }
        memset(done, 0, (size_t)nv);
    }
    int any = 0;
    for (int t = 0; t + 2 < ni; t += 3) {
        int k[3] = {idx ? idx[t] : t, idx ? idx[t + 1] : t + 1, idx ? idx[t + 2] : t + 2};
        if (k[0] >= nv || k[1] >= nv || k[2] >= nv) continue;
        Vtx *o[3] = {&vt[k[0]], &vt[k[1]], &vt[k[2]]};
        if (!keepq && !igw) {
            const uint32_t w0 = hb_u32(&o[0]->w), w1 = hb_u32(&o[1]->w), w2 = hb_u32(&o[2]->w);
            if (!(w0 == w1 && w0 == w2 && (w0 & 0x7FFFFFFFu) <= 0x7F800000u) && (o[0]->w != o[1]->w || o[0]->w != o[2]->w))
                continue;
        }
        if (idx && done[k[0]] && done[k[1]] && done[k[2]]) continue;
        float bx = o[1]->x - o[0]->x, by = o[1]->y - o[0]->y, cx = o[2]->x - o[0]->x, cy = o[2]->y - o[0]->y;
        float det = bx * cy - cx * by;
        const uint32_t da = msv_bits(det) & 0x7FFFFFFFu;
        if (da < 0x38D1B717u) { cnt_msv_degen++; continue; }   /* (|det| < 1e-4f: bits of 1e-4f; NaN above, as the
                                                      float test lets it through) */
        int r = da < 0x7F800000u ? msv_hb_tri(o, idx ? done : NULL, k, det, bx, by, cx, cy, keepq) : -1;
        if (r < 0) {                               /* (the old path for this triangle) */
            float A[3][8];
            for (int j = 0; j < 3; j++) {
                A[j][0] = o[j]->z; A[j][5] = o[j]->s; A[j][6] = o[j]->t; A[j][7] = o[j]->q;
                for (int c = 0; c < 4; c++) A[j][1 + c] = o[j]->c[c];
            }
            cnt_hb[2]++;
            r = msv_fast_tri(o, idx ? done : NULL, k, det, bx, by, cx, cy, keepq, A);
        }
        if (r) { cnt_mscomp_tris++; any = 1; }
    }
    if (any) cnt_mscomp_draws++;
    return any;
}
static int ms_vp_comp0(Vtx *vt, int nv, const uint16_t *idx, int ni, int keepq);
static int ms_vp_comp(Vtx *vt, int nv, const uint16_t *idx, int ni, int keepq)
{
    if (!(ff12_hudbe & 1) || ff12_msvfast != 2) return ms_vp_comp0(vt, nv, idx, ni, keepq);
    if (!(ff12_hudbe & 2)) return ms_vp_hb(vt, nv, idx, ni, keepq);
    static Vtx *cb;                                /* (check mode: the old loop on a copy) */
    static size_t ccap;
    const size_t vb = (size_t)nv * sizeof(Vtx);
    if (vb > ccap) { Vtx *nb = realloc(cb, vb); if (!nb) return ms_vp_hb(vt, nv, idx, ni, keepq); cb = nb; ccap = vb; }
    memcpy(cb, vt, vb);
    int r0 = ms_vp_comp0(cb, nv, idx, ni, keepq), r1 = ms_vp_hb(vt, nv, idx, ni, keepq);
    cnt_hb[3]++;
    if (r0 != r1 || memcmp(cb, vt, vb)) {
        static int nlog;
        cnt_hb[4]++;
        if (nlog++ < 16) {
            int i = 0;
            while (i < nv && !memcmp(&cb[i], &vt[i], sizeof(Vtx))) i++;
            LOG("HUDBE MISMATCH f%llu: nv %d ni %d keepq %d idx %d: returns %d / %d, first vertex differing %d\n",
                (unsigned long long)hle_frame, nv, ni, keepq, idx != NULL, r0, r1, i);
        }
    }
    return r1;
}
/* --msaavp 4: with the viewport moved by -PUT_BIAS (vp_set), a pixel centre shows the attributes at its position +
   PUT_BIAS: each vertex's attributes are taken back along its triangle's plane by PUT_BIAS in x and in y, so the pixel
   shows what a 1x pixel shows (the 1x pixel set is the same: the edges are on pixel edges). A vertex shared by several
   triangles (indexed) is changed once (its first triangle's plane: planar quads, sprites). Triangles with one w only */
static int ms_vp_comp0(Vtx *vt, int nv, const uint16_t *idx, int ni, int keepq)
{
    const int igw = keepq & 2;                     /* (--msvatlas 1: an atlas batch's w is its palette row - not tested) */
    keepq &= 1;
    static uint8_t *done;
    static int dcap;
    const float B = 0.5f - 1.0f / 64.0f;
    if (idx) {
        if (nv > dcap) { uint8_t *nb = realloc(done, (size_t)nv); if (!nb) return 0; done = nb; dcap = nv; }
        memset(done, 0, (size_t)nv);
    }
    int any = 0;
    for (int t = 0; t + 2 < ni; t += 3) {
        int k[3] = {idx ? idx[t] : t, idx ? idx[t + 1] : t + 1, idx ? idx[t + 2] : t + 2};
        if (k[0] >= nv || k[1] >= nv || k[2] >= nv) continue;
        Vtx *o[3] = {&vt[k[0]], &vt[k[1]], &vt[k[2]]};
        if (!keepq && !igw && (o[0]->w != o[1]->w || o[0]->w != o[2]->w)) continue;
        if (idx && done[k[0]] && done[k[1]] && done[k[2]]) continue;
        float bx = o[1]->x - o[0]->x, by = o[1]->y - o[0]->y, cx = o[2]->x - o[0]->x, cy = o[2]->y - o[0]->y;
        float det = bx * cy - cx * by;
        if (det > -1e-4f && det < 1e-4f) { cnt_msv_degen++; continue; }
        float A[3][8], g[8];                       /* z, colour 0..3, s, t, q: g = (d/dx + d/dy) * PUT_BIAS */
        for (int j = 0; j < 3; j++) {
            A[j][0] = o[j]->z; A[j][5] = o[j]->s; A[j][6] = o[j]->t; A[j][7] = o[j]->q;
            for (int c = 0; c < 4; c++) A[j][1 + c] = o[j]->c[c];
        }
        if (ff12_msvfast > 0) {                    /* (V2's path: no float compares but det's range - each a vcmp + vmrs) */
            if (msv_fast_tri(o, idx ? done : NULL, k, det, bx, by, cx, cy, keepq, A)) { cnt_mscomp_tris++; any = 1; }
            continue;
        }
        int flat = 1;
        /* --msvfast (V2): fz - an attribute equal at the three vertices: its numerator is a signed zero, and so is
           num / det * B; num * det * B is that same signed zero without the divide (det finite: not +-inf). 1: rd, the
           other gradients as num * (B / det) - one divide a triangle, not bit-exact */
        const int fz = ff12_msvfast > 0 && det <= 3.4e38f && det >= -3.4e38f;
        const float rd = ff12_msvfast == 1 ? B / det : 0.0f;
        for (int j = 0; j < 8; j++) {
            if (j == 7 && keepq) { g[j] = 0.0f; continue; }
            float db = A[1][j] - A[0][j], dc = A[2][j] - A[0][j];
            float num = (db * cy - dc * by) + (dc * bx - db * cx);
            if (fz && db == 0.0f && dc == 0.0f) { g[j] = num * det * B; cnt_msv_div0++; }
            else if (ff12_msvfast == 1) g[j] = num * rd;
            else { g[j] = num / det * B; cnt_msv_div++; cnt_msv_div0 += (uint64_t)(db == 0.0f && dc == 0.0f); }
            if (j && g[j] != 0.0f) flat = 0;
        }
        if (flat && g[0] == 0.0f) { cnt_msv_flat++; continue; }   /* (nothing varies: as it is) */
        cnt_msv_axis += (uint64_t)((by == 0.0f || cy == 0.0f || o[2]->y == o[1]->y) &&   /* (an edge level, one upright) */
                                   (bx == 0.0f || cx == 0.0f || o[2]->x == o[1]->x));
        for (int j = 0; j < 3; j++) {
            if (idx) { if (done[k[j]]) continue; done[k[j]] = 1; }
            Vtx *q = o[j];
            q->z -= g[0]; q->s -= g[5]; q->t -= g[6];
            if (!keepq) q->q -= g[7];               /* (--glyphbatch: q / w hold the clamp rectangle, not numbers) */
            for (int c = 0; c < 4; c++) {
                if (g[1 + c] == 0.0f) continue;
                float cv = (float)q->c[c] - g[1 + c];
                q->c[c] = (uint8_t)(cv < 0.0f ? 0 : cv > 255.0f ? 255 : cv + 0.5f);
            }
        }
        cnt_mscomp_tris++;
        any = 1;
    }
    if (any) cnt_mscomp_draws++;
    return any;
}

void be_draw(const BeDraw *d, const Vtx *v, int n)
{
    if (n > SEQ_N) n = SEQ_N;
    draw_any(d, v, (size_t)(n > 0 ? n : 0) * sizeof(Vtx), NULL, n, NULL, 0);
}

/* GS vertices shared by triangles (strips, fans): ni indices into nv vertices */
void be_draw_i(const BeDraw *d, const Vtx *v, int nv, const uint16_t *idx, int ni)
{
    if (nv <= 0 || ni <= 0) return;
    draw_any(d, v, (size_t)nv * sizeof(Vtx), idx, ni > SEQ_N ? SEQ_N : ni, NULL, 0);
}

void be_draw_native(const BeDraw *d, const BeNative *u, const VtxN *v, int nv, const uint16_t *idx, int ni)
{
    if (!vprog_n || nv <= 0 || ni <= 0) return;
    draw_any(d, v, (size_t)nv * sizeof(VtxN), idx, ni, u, 0);
}

/* --wgpu 1: the water surface by its vertex shader (the native one's vertices and fragment programs) */
static uint64_t cnt_w_draws;
int be_water_ok(void) { return vprog_w != NULL; }
void be_draw_water(const BeDraw *d, const BeNative *u, const BeWater *w, const VtxN *v, int nv, const uint16_t *idx, int ni)
{
    if (!vprog_w || nv <= 0 || ni <= 0 || !u || !w) return;
    dr_w = w;
    draw_any(d, v, (size_t)nv * sizeof(VtxN), idx, ni, u, 0);
    dr_w = NULL;
    cnt_w_draws++;
}

/* --wg2 1 (W2a): the water's index lists, one per column count (rows x cols grid, each row pair a strip as kind 6's:
   old row / new row zig-zag), built once for 64 rows (a grid of fewer rows uses its start) in a memory block of their
   own (kept; never rewritten); 8 column counts at most (another: its list in the arena for that draw) */
#define WIB_N 8
#define WIB_ROWS 64
static struct { int cols; const uint16_t *ix; } wib[WIB_N];
static int wib_n;
static uint8_t *wib_mem;
static size_t wib_top, wib_size;
static uint64_t cnt_wib[3];                        /* lists made, draws from the arena, sub-draws */
static void wib_fill(uint16_t *x, int rows, int cols)
{
    for (int r = 0; r + 1 < rows; r++)
        for (int c = 0; c + 1 < cols; c++) {
            const uint16_t o0 = (uint16_t)(r * cols + c), n0 = (uint16_t)(o0 + cols);
            x[0] = o0; x[1] = n0; x[2] = (uint16_t)(o0 + 1);
            x[3] = n0; x[4] = (uint16_t)(o0 + 1); x[5] = (uint16_t)(n0 + 1);
            x += 6;
        }
}
static const uint16_t *wib_get(int rows, int cols)
{
    cnt_wib[2]++;
    for (int i = 0; i < wib_n; i++) if (wib[i].cols == cols) return wib[i].ix;
    const size_t nb = ALIGN((size_t)6 * (WIB_ROWS - 1) * (size_t)(cols - 1) * 2, 16);
    if (!wib_mem) {
        SceUID uid;
        wib_size = 512u << 10;
        wib_mem = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, wib_size, &uid, "ff12_wib");
        if (!wib_mem) wib_mem = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, wib_size, &uid, "ff12_wib");
        if (!wib_mem) wib_size = 0;
        LOG("GPU: --wg2 1: the water's index lists %s\n", wib_mem ? "made (512 KB)" : "NOT made (from the arena)");
    }
    if (rows <= WIB_ROWS && wib_n < WIB_N && wib_mem && wib_top + nb <= wib_size) {
        uint16_t *x = (uint16_t *)(void *)(wib_mem + wib_top);
        wib_fill(x, WIB_ROWS, cols);
        wib_top += nb;
        wib[wib_n].cols = cols; wib[wib_n].ix = x; wib_n++;
        cnt_wib[0]++;
        return x;
    }
    uint16_t *x = arena_get((size_t)6 * (size_t)(rows - 1) * (size_t)(cols - 1) * 2);   /* (this draw's own) */
    if (!x) return NULL;
    wib_fill(x, rows, cols);
    arena_use(x);
    cnt_wib[1]++;
    return x;
}
static uint64_t cnt_w2_draws, cnt_w2_subs;
int be_water2_ok(void) { return vprog_w2 != NULL; }
void be_draw_water2(const BeDraw *d, const BeNative *u, const BeWater *w, const void *v, int nv, const BeWaterSub *s, int ns)
{
    if (!vprog_w2 || nv <= 0 || ns <= 0 || !u || !w) return;
    const size_t vb = (size_t)nv * 16u;
    int placed = 0;
    if (bm_room && (const uint8_t *)v == bm_room && vb <= bm_size) {   /* (be_batch_mem's room: kept, no copy) */
        ring_v.top = (size_t)(bm_room - arena) + ALIGN(vb, 16);
        chunk_ep[ring_v.cur] = ep_cur;
        bm_room = NULL;
        bm_size = 0;
        cnt_bm++;
        placed = 1;
    } else cnt_bm_copy++;
    if (ns > BE_WSUB_MAX) ns = BE_WSUB_MAX;
    int ni = 0;
    for (int k = 0; k < ns; k++) { ni += 6 * (s[k].rows - 1) * (s[k].cols - 1); wr_ix[k] = wib_get(s[k].rows, s[k].cols); }
    BeDraw dd = *d;                                /* (the runs drawn by the sub-draw loop, not as index copies) */
    wr_n = (d->pass2 || d->runu) && d->nrun > 1 && d->nrun <= 64 ? d->nrun : 1;
    for (int k = 0; k + 1 < wr_n; k++) wr_end[k] = d->run[k];
    dd.nrun = 0; dd.run = NULL;
    dr_w = w; dr_ws = s; dr_nws = ns;
    draw_any(&dd, v, vb, NULL, ni, u, placed);
    dr_w = NULL; dr_ws = dr_wsub = NULL; dr_nws = 0;
    wr_n = 1;
    cnt_w2_draws++; cnt_w2_subs += (uint64_t)ns;
    if ((cnt_w2_draws & 4095) == 1) LOG("WG2: batches %llu, sub-draws %llu, index lists made %llu, from the arena %llu\n",
        (unsigned long long)cnt_w2_draws, (unsigned long long)cnt_w2_subs, (unsigned long long)cnt_wib[0], (unsigned long long)cnt_wib[1]);
}

/* --sv7 1: a kind-8 batch (ff12_gpu.c ff12_gpu_strip7): the calls' raw vertices (48 bytes, in be_batch_mem's room or
   copied), the indices (call-local, copied to the arena once), one sub-draw a call */
static uint64_t cnt_s7_draws, cnt_s7_subs;
int be_strip7_ok(void) { return vprog_s7 != NULL; }
void be_draw_strip7(const BeDraw *d, const BeNative *u, const void *v, int nv, const uint16_t *idx, int ni, const BeS7Sub *s, int ns)
{
    if (!vprog_s7 || nv <= 0 || ni <= 0 || ns <= 0 || !u || !idx) return;
    const size_t vb = (size_t)nv * 48u;
    int placed = 0;
    if (bm_room && (const uint8_t *)v == bm_room && vb <= bm_size) {   /* (be_batch_mem's room: kept, no copy) */
        ring_v.top = (size_t)(bm_room - arena) + ALIGN(vb, 16);
        chunk_ep[ring_v.cur] = ep_cur;
        bm_room = NULL;
        bm_size = 0;
        cnt_bm++;
        placed = 1;
    } else cnt_bm_copy++;
    if (ns > BE_S7SUB_MAX) ns = BE_S7SUB_MAX;
    BeDraw dd = *d;                                /* (the runs drawn by the sub-draw loop, not as index copies) */
    wr_n = (d->pass2 || d->runu) && d->nrun > 1 && d->nrun <= 64 ? d->nrun : 1;
    for (int k = 0; k + 1 < wr_n; k++) wr_end[k] = d->run[k];
    dd.nrun = 0; dd.run = NULL;
    dr_s7 = s; dr_ns7 = ns;
    draw_any(&dd, v, vb, idx, ni, u, placed);
    dr_s7 = dr_s7sub = NULL; dr_ns7 = 0;
    wr_n = 1;
    cnt_s7_draws++; cnt_s7_subs += (uint64_t)ns;
    if ((cnt_s7_draws & 4095) == 1) LOG("SV7: batches %llu, sub-draws %llu\n", (unsigned long long)cnt_s7_draws, (unsigned long long)cnt_s7_subs);
}

/* --mflush 16: a kind-9 batch (ff12_gpu.c ff12_gpu_fuse): b78e's calls with both passes a vertex (VtxF, in be_batch_mem's
   room or copied), one draw with vs_fuse and the fused fragment variant (cend / nc: the host twin's) */
int be_fuse_ok(void) { return vprog_fu != NULL; }
void be_draw_fuse(const BeDraw *d, const BeNative *u, const VtxF *v, int nv, const uint16_t *idx, int ni, const int *cend, int nc)
{
    (void)cend; (void)nc;
    if (!vprog_fu || nv <= 0 || ni <= 0 || !u || !idx) return;
    if (d->rv || d->atl || d->fog || d->date || d->shuf || d->dof || d->nprow) {   /* (states the fused program does not take) */
        if (cnt_fu_odd++ < 8) LOG("MFUSE: a fused batch with rv %d atl %d fog %d date %d nprow %d (drawn as it comes)\n", d->rv,
                                  d->atl, d->fog, d->date, d->nprow);
    }
    const size_t vb = (size_t)nv * sizeof(VtxF);
    int placed = 0;
    if (bm_room && (const uint8_t *)v == bm_room && vb <= bm_size) {   /* (be_batch_mem's room: kept, no copy) */
        ring_v.top = (size_t)(bm_room - arena) + ALIGN(vb, 16);
        chunk_ep[ring_v.cur] = ep_cur;
        bm_room = NULL;
        bm_size = 0;
        cnt_bm++;
        placed = 1;
    } else cnt_bm_copy++;
    dr_fu = 1;
    draw_any(d, v, vb, idx, ni, u, placed);
    {   extern int ff12_mflush;
    if (ff12_mflush & 512) {                       /* (--mflush 512: the alpha pass) */
        BeDraw da = *d;
        da.blend = 0; da.cmask = 8;
        dr_fua = 1;
        draw_any(&da, v, vb, idx, ni, u, placed);
        dr_fua = 0;
    } }
    dr_fu = 0;
    cnt_fu_draws++;
    if ((cnt_fu_draws & 4095) == 1) LOG("MFUSE: fused batches drawn %llu\n", (unsigned long long)cnt_fu_draws);
}

/* --mflush 128 (lane MFUSE2): a two-texture kind-9 batch - as be_draw_fuse, with pass 1's texture a P8 view of row 1 and
   pass 2's (f2->tex2, whole) a P8 view of row 2 of the palette atlas d->pal (V_FUSE2: no palette lookup in the shader) */
int be_fuse2_ok(void) { return vprog_fu != NULL; }
int be_tex_dims_ok(const BeTex *t, int w, int h) { return t && t->w == w && t->h == h; }
void be_draw_fuse2(const BeDraw *d, const BeNative *u, const VtxF *v, int nv, const uint16_t *idx, int ni, const int *cend,
                   int nc, const BeFu2 *f2)
{
    if (!vprog_fu || nv <= 0 || ni <= 0 || !u || !idx || !f2 || !f2->tex2 || !d->pal || !d->pal->mem) return;
    if (((uintptr_t)d->pal->mem & (SCE_GXM_PALETTE_ALIGNMENT - 1)) || !d->tex || d->tex->fmt != BE_L8 || d->tex_rt || d->rv ||
        d->fog || d->date || d->shuf || d->dof) {   /* (states the program does not take) */
        if (cnt_fu2_odd++ < 8) LOG("MFUSE2: a two-texture batch with tex %p fmt %d rt %p rv %d fog %d date %d (not drawn)\n",
                                   (void *)d->tex, d->tex ? d->tex->fmt : -1, (void *)d->tex_rt, d->rv, d->fog, d->date);
        return;
    }
    BeDraw dd = *d;
    dd.palon = 0.0f; dd.atl = 0; dd.prow = 0; dd.nprow = 0;   /* (the palettes are the P8 views') */
    const size_t vb = (size_t)nv * sizeof(VtxF);
    int placed = 0;
    if (bm_room && (const uint8_t *)v == bm_room && vb <= bm_size) {   /* (be_batch_mem's room: kept, no copy) */
        ring_v.top = (size_t)(bm_room - arena) + ALIGN(vb, 16);
        chunk_ep[ring_v.cur] = ep_cur;
        bm_room = NULL;
        bm_size = 0;
        cnt_bm++;
        placed = 1;
    } else cnt_bm_copy++;
    dr_fu = 2; dr_fu2 = f2;
    {   extern int ff12_mflush;
    if ((ff12_mflush & 1024) && cend && nc > 0) {  /* (DEBUG: each call's two passes) */
        BeDraw d1 = dd, d2 = dd;
        d1.bsrc = BF_SRC_ALPHA; d1.bdst = BF_INV_SRC_ALPHA;
        d2.bsrc = BF_SRC_ALPHA; d2.bdst = BF_ONE;
        int i0 = 0;
        for (int k = 0; k < nc; k++) {
            const int i1 = cend[k] < ni ? cend[k] : ni;
            if (i1 > i0) {
                dr_fup = 1; draw_any(&d1, v, vb, idx + i0, i1 - i0, u, placed);
                dr_fup = 2; draw_any(&d2, v, vb, idx + i0, i1 - i0, u, placed);
            }
            i0 = i1;
        }
        dr_fup = 0;
    } else
    draw_any(&dd, v, vb, idx, ni, u, placed);
    }
    {   extern int ff12_mflush;
    if (ff12_mflush & 512) {                       /* (the alpha pass: As2, as the GS leaves it) */
        BeDraw da = dd;
        da.blend = 0; da.cmask = 8;
        dr_fua = 1;
        draw_any(&da, v, vb, idx, ni, u, placed);
        dr_fua = 0;
    } }
    dr_fu = 0; dr_fu2 = NULL;
    d->pal->use = ep_cur;
    cnt_fu2_draws++;
    if ((cnt_fu2_draws & 4095) == 1) LOG("MFUSE2: two-texture batches drawn %llu (odd %llu)\n", (unsigned long long)cnt_fu2_draws,
                                         (unsigned long long)cnt_fu2_odd);
}

/* --cenv: the static geometry arena (one memory block, kept; its own epoch of last use) */
static uint8_t *cs_mem;
static size_t cs_size;
static uint64_t cnt_cs_draws, cnt_cs_waits;
void *be_static_mem(size_t bytes)
{
    if (!vprog_n32) return NULL;                   /* (its draws need the native program indexed by 32 bits) */
    if (cs_mem) return bytes <= cs_size ? cs_mem : NULL;
    SceUID uid;
    size_t sz = ALIGN(bytes, 1u << 20);
    /* CDRAM first (the CPU only writes it, the GPU reads it faster there); main memory is the scarce pool */
    int in_cdram = (cs_mem = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, sz, &uid, "ff12_cenv")) != NULL;
    if (!cs_mem) cs_mem = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, sz, &uid, "ff12_cenv");
    cs_size = cs_mem ? sz : 0;
    hle_vita_mem_log(!cs_mem ? "cenv arena NOT made (cenv off)" : in_cdram ? "cenv arena made (CDRAM)" : "cenv arena made (main)");
    return cs_mem;
}
void be_static_reset(void)
{
    if (cs_ep && busy(cs_ep)) { cnt_cs_waits++; finish(FW_ARENA); }
}
void be_draw_native_s(const BeDraw *d, const BeNative *u, const VtxN *v, int nv, const uint32_t *idx, int ni)
{
    if (!vprog_n32 || nv <= 0 || ni <= 0 || !v) return;
    BeDraw dg;                                     /* --envdiag (diagnostic): the env batch with one cost removed */
    int dgn = d->env ? ff12_envdiag : 0;
    if (dgn == 1 || dgn == 2 || dgn == 3) {
        dg = *d;
        if (dgn == 1 && dg.toff[3] > 0.5f && dg.tex) {   /* a 1x1 texture (RGBA 0x80 each), no palette */
            static BeTex *one;
            if (!one) { static const uint32_t px = 0x80808080u; one = be_tex_new(1, 1, BE_RGBA8, &px); }
            if (one && one->mem) { dg.tex = one; dg.pal = NULL; dg.palon = 0.0f; }
        }
        if (dgn >= 2) { dg.pass2 = 0; dg.onepass = 0; dg.atest[0] = 0.0f; dg.nrun = 0; dg.run = NULL; }   /* no alpha test */
        if (dgn == 3) dg.date = 0;
        d = &dg;
    }
    dr_i32 = 1;
    dr_vp1 = dgn == 4;
    draw_any(d, v, 0, (const uint16_t *)(const void *)idx, ni, u, 2);
    if (dr_vp_set && srt) vp_set(srt);
    dr_vp1 = dr_vp_set = 0;
    dr_i32 = 0;
    cnt_cs_draws++;
}

/* --envgpu: the lit arena (one memory block, kept; its own epoch of last use) and its draws */
static uint8_t *cl_mem;
static size_t cl_size;
static uint64_t cnt_cl_draws, cnt_cl_waits;
int be_lit_ok(void) { return vprog_nl != NULL; }
void *be_lit_mem(size_t bytes)
{
    if (!vprog_nl) return NULL;
    if (cl_mem) return bytes <= cl_size ? cl_mem : NULL;
    SceUID uid;
    size_t sz = ALIGN(bytes, 1u << 20);
    int in_cdram = (cl_mem = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, sz, &uid, "ff12_litenv")) != NULL;
    if (!cl_mem) cl_mem = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, sz, &uid, "ff12_litenv");
    cl_size = cl_mem ? sz : 0;
    hle_vita_mem_log(!cl_mem ? "lit env arena NOT made (envgpu off)" : in_cdram ? "lit env arena made (CDRAM)" : "lit env arena made (main)");
    return cl_mem;
}
void be_lit_reset(void)
{
    if (cl_ep && busy(cl_ep)) { cnt_cl_waits++; finish(FW_ARENA); }
}
void be_draw_lit_s(const BeDraw *d, const BeNative *u, const BeLit *l, const VtxL *v, int nv, const uint32_t *idx, int ni)
{
    if (!vprog_nl || nv <= 0 || ni <= 0 || !v || !u || !l) return;
    dr_i32 = 1;
    dr_lit = 1;
    dr_l0 = dr_lk = l;
    draw_any(d, v, 0, (const uint16_t *)(const void *)idx, ni, u, 4);
    dr_lit = 0;
    dr_l0 = dr_lk = NULL;
    dr_i32 = 0;
    cnt_cl_draws++;
}

/* --cchar: the character arena (one memory block, kept; its own epoch of last use) and its draws */
static uint8_t *cc_mem;
static size_t cc_size;
static uint64_t cnt_cc_draws, cnt_cc_subs, cnt_cc_waits;
int be_char_ok(void) { return vprog_c != NULL; }
void *be_char_mem(size_t bytes)
{
    if (!vprog_c) return NULL;
    if (cc_mem) return bytes <= cc_size ? cc_mem : NULL;
    SceUID uid;
    size_t sz = ALIGN(bytes, 1u << 20);
    int in_cdram = (cc_mem = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, sz, &uid, "ff12_cchar")) != NULL;
    if (!cc_mem) cc_mem = hle_gxm_mem_alloc_named(SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, sz, &uid, "ff12_cchar");
    cc_size = cc_mem ? sz : 0;
    hle_vita_mem_log(!cc_mem ? "cchar arena NOT made (cchar off)" : in_cdram ? "cchar arena made (CDRAM)" : "cchar arena made (main)");
    return cc_mem;
}
void be_char_reset(void)
{
    if (cc_ep && busy(cc_ep)) { cnt_cc_waits++; finish(FW_ARENA); }
}
void be_draw_char(const BeDraw *d, const BeNative2 *u, const VtxC *arena_v, const uint32_t *idx, int ni, const BeCharSub *sub,
                  int nsub)
{
    if (!vprog_c || nsub <= 0 || !arena_v) return;
    GZ_SCOPE(cb_be);
    {   /* (--charbatch: sub-draws with their indices in the character memory have none in idx: copied are only the
           others') */
        uint32_t nc = 0;
        for (int k = 0; k < nsub; k++) if (!sub[k].gi && sub[k].i0 + sub[k].ni > nc) nc = sub[k].i0 + sub[k].ni;
        if (!nc) { idx = NULL; ni = 1; } else ni = (int)nc;
    }
    BeDraw dd = *d;
    dd.nrun = 0; dd.run = NULL;                    /* (a character batch has no runs: no soft boundaries in it) */
    /* the small program unless a sub-draw has more than 12 matrices or the drop rule: those switch to the full one in
       draw_any_'s sub-draw loop (the passes' order kept: pass 1 of all, then pass 2 of all) */
    dr_cmix = 0;
    if (vprog_cs[1])
        for (int k = 0; k < nsub; k++) if (CC_FULL(&sub[k])) { dr_cmix = 1; break; }
    du2 = u; dr_char = vprog_cs[1] ? 2 : 1; dr_subs = sub; dr_nsub = nsub; dr_i32 = 1;
    BeDraw dk;
    if (__builtin_expect(ff12_chdbg & 1, 0)) { dk = dd; dk.tex = NULL; }
    if (__builtin_expect(ff12_chdbg & 1, 0) && chs.ok && !idx && chs.r == dd.rt && srt == dd.rt && chs.ep == ep_cur &&
        chs.seq == dra_seq && !ff12_gpu_null && !memcmp(&dk, &chs.d, sizeof dk)) {   /* (--chdbg 1: DEBUG bound, the kept
                                                      set-up for a draw whose state is the kept one's but for the texture) */
        cc_ep = ep_cur;
        cb_draw(&dd, chs.f, chs.f2, chs.fp, chs.fp2, chs.fpf, chs.fp2f, &chs.tx, &chs.tx0, chs.at, chs.tp, chs.df1, chs.df2,
                chs.zw, NULL, ni);
        cnt_chs[0]++;
    } else
    draw_any(&dd, arena_v, 0, (const uint16_t *)(const void *)idx, ni, NULL, 3);
    du2 = NULL; dr_char = 0; dr_subs = NULL; dr_nsub = 0; dr_i32 = 0;
    cnt_cc_draws++;
    cnt_cc_subs += (uint64_t)nsub;
}

/* the batch be_batch_mem's room holds: its used part kept in ring_v (no copy); anything else is copied as before */
void be_draw_batch(const BeDraw *d, const void *v, int nv, const uint16_t *idx, int ni, const BeNative *u)
{
    size_t vb = (size_t)(nv > 0 ? nv : 0) * (u ? sizeof(VtxN) : sizeof(Vtx));
    if (!bm_room || (const uint8_t *)v != bm_room || vb > bm_size) {
        cnt_bm_copy++;
        if (u) be_draw_native(d, u, v, nv, idx, ni);
        else if (idx) be_draw_i(d, v, nv, idx, ni);
        else be_draw(d, v, nv);
        return;
    }
    ring_v.top = (size_t)(bm_room - arena) + ALIGN(vb, 16);   /* the room's used part stays the GPU's */
    chunk_ep[ring_v.cur] = ep_cur;
    bm_room = NULL;
    bm_size = 0;
    cnt_bm++;
    if (nv <= 0) return;
    if (u) { if (vprog_n && ni > 0) draw_any(d, v, vb, idx, ni, u, 1); }
    else if (idx) { if (ni > 0) draw_any(d, v, vb, idx, ni > SEQ_N ? SEQ_N : ni, NULL, 1); }
    else draw_any(d, v, vb, NULL, nv > SEQ_N ? SEQ_N : nv, NULL, 1);
}

/* --uinat2 bit 6: a composite batch's runs drawn from one room (ff12_gpu.c flush of the runs) */
static const uint8_t *crm_lo, *crm_hi;
int be_batch_claim(const void *v, int nv)
{
    size_t vb = (size_t)(nv > 0 ? nv : 0) * sizeof(Vtx);
    crm_lo = crm_hi = NULL;
    if (!bm_room || (const uint8_t *)v != bm_room || vb > bm_size || !vb) return 0;
    ring_v.top = (size_t)(bm_room - arena) + ALIGN(vb, 16);   /* the room's used part stays the GPU's (be_draw_batch's) */
    chunk_ep[ring_v.cur] = ep_cur;
    bm_room = NULL;
    bm_size = 0;
    cnt_bm++;
    crm_lo = (const uint8_t *)v; crm_hi = crm_lo + vb;
    return 1;
}
void be_draw_run(const BeDraw *d, const void *v, int nv, const uint16_t *idx, int ni)
{
    size_t vb = (size_t)(nv > 0 ? nv : 0) * sizeof(Vtx);
    if (!crm_lo || (const uint8_t *)v < crm_lo || (const uint8_t *)v + vb > crm_hi) { cnt_bm_copy++; be_draw_i(d, v, nv, idx, ni); return; }
    if (nv <= 0 || ni <= 0) return;
    draw_any(d, v, vb, idx, ni > SEQ_N ? SEQ_N : ni, NULL, 1);
}
/* --k2place: the same for a kind-2 batch (VtxN2 vertices, mode-2 uniforms u) built in be_batch_mem's room */
void be_draw_batch2(const BeDraw *d, const VtxN2 *v, int nv, const uint16_t *idx, int ni, const BeNative2 *u)
{
    size_t vb = (size_t)(nv > 0 ? nv : 0) * sizeof(VtxN2);
    if (!bm_room || (const uint8_t *)v != bm_room || vb > bm_size) {
        cnt_bm_copy++;
        be_draw_native2(d, u, v, nv, idx, ni);
        return;
    }
    ring_v.top = (size_t)(bm_room - arena) + ALIGN(vb, 16);   /* the room's used part stays the GPU's */
    chunk_ep[ring_v.cur] = ep_cur;
    bm_room = NULL;
    bm_size = 0;
    cnt_bm++;
    if (!vprog_n2 || nv <= 0 || ni <= 0) return;
    du2 = u;
    draw_any(d, v, vb, idx, ni, NULL, 1);
    du2 = NULL;
}

/* --fbprobe 3: is --twopass 1's second pass (a fragment program reading the target, no discard) pixel for pixel the
   second pass with a discard and the blend unit? Two 256 x 256 targets get the same destination pattern and the same
   two-pass draw (a 256 x 256 texture: R x, G y, B 3x + y, A x ^ 5y; DECAL with TCC, so the colour is the texel), one
   with --twopass 0 and one with 1; the targets are read back and compared. Eight blend / mask / test / scissor cases,
   two destination patterns each. Logged ("TPPROBE"), nothing else changes. */
static void tp_probe(void)
{
    static const struct { int pass2, blend, bsrc, bdst, beq, cmask, atst, aref, sc; } cs[] = {
        {2, 1, BF_SRC_ALPHA, BF_INV_SRC_ALPHA, BE_ADD, 15, 6, 64, 0},    /* the characters' form: blend 0x44, GREATER */
        {2, 1, BF_SRC_ALPHA, BF_INV_SRC_ALPHA, BE_ADD, 15, 6, 0, 0},
        {2, 1, BF_SRC_ALPHA, BF_ONE, BE_ADD, 15, 5, 32, 0},
        {2, 1, BF_SRC_ALPHA, BF_ONE, BE_REVSUB, 15, 2, 100, 0},
        {2, 0, BF_ONE, BF_ZERO, BE_ADD, 15, 5, 128, 0},
        {3, 1, BF_SRC_ALPHA, BF_INV_SRC_ALPHA, BE_ADD, 15, 6, 64, 0},   /* RGB_ONLY */
        {2, 1, BF_SRC_ALPHA, BF_INV_SRC_ALPHA, BE_ADD, 7, 6, 64, 1},    /* alpha masked, a scissor */
        {2, 1, BF_DST_ALPHA, BF_INV_DST_ALPHA, BE_ADD, 15, 7, 128, 0},
    };
    enum { W = 256 };
    static uint32_t *px, *pa, *pb;                 /* (heap 2026-11-01: allocated by the probe, was 768 KB static) */
    if (!px) px = malloc(W * W * 4), pa = malloc(W * W * 4), pb = malloc(W * W * 4);
    if (!px || !pa || !pb) { LOG("TPPROBE: no memory\n"); return; }
    BeRt *ra = be_rt_new(W, W), *rb = be_rt_new(W, W);
    for (int i = 0; i < W * W; i++) {
        uint32_t x = (uint32_t)(i % W), y = (uint32_t)(i / W);
        px[i] = x | y << 8 | ((x * 3 + y) & 255) << 16 | ((x ^ (y * 5)) & 255) << 24;
    }
    BeTex *t = be_tex_new(W, W, BE_RGBA8, px);
    if (!ra || !rb || !t || !be_tex_ok(t)) { LOG("TPPROBE: no targets / texture\n"); return; }
    int save = ff12_gpu_twopass;
    uint64_t all = 0, bad_all = 0;
    for (unsigned c = 0; c < sizeof cs / sizeof cs[0]; c++)
        for (int k = 0; k < 2; k++) {
            BeRt *rr[2] = {ra, rb};
            for (int j = 0; j < 2; j++) {          /* the destination pattern, written by the CPU */
                se_why = SE_PROBE;
                hle_gxm_close_scene();
                if (busy(rr[j]->use)) finish(FW_RTWRITE);
                uint32_t *m = (uint32_t *)rr[j]->mem;
                for (int i = 0; i < W * W; i++) {
                    uint32_t x = (uint32_t)(i % W), y = (uint32_t)(i / W);
                    m[i] = ((y + 37u * (uint32_t)k) & 255) | ((255 - x + 11u * (uint32_t)k) & 255) << 8 |
                           ((x * 7 + y * 3 + (uint32_t)k) & 255) << 16 | ((x + y + 91u * (uint32_t)k) & 255) << 24;
                }
            }
            for (int j = 0; j < 2; j++) {
                BeDraw d;
                memset(&d, 0, sizeof d);
                d.rt = rr[j]; d.depth = DT_OFF;
                d.blend = cs[c].blend; d.bsrc = cs[c].bsrc; d.bdst = cs[c].bdst; d.beq = cs[c].beq;
                d.cmask = cs[c].cmask;
                d.sx = cs[c].sc ? 16 : 0; d.sy = cs[c].sc ? 16 : 0; d.sw = cs[c].sc ? 224 : W; d.sh = cs[c].sc ? 224 : W;
                d.tex = t;
                d.tsize[0] = d.tsize[1] = d.tsize[2] = d.tsize[3] = (float)W;
                d.toff[2] = 255.0f; d.toff[3] = 1.0f;
                d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f;
                d.atest[0] = 1.0f; d.atest[1] = (float)cs[c].atst; d.atest[2] = (float)cs[c].aref;
                d.afix = -1.0f;
                d.pass2 = cs[c].pass2;
                Vtx v[6];
                static const float xy[6][2] = {{0, 0}, {W, 0}, {0, W}, {W, 0}, {W, W}, {0, W}};
                for (int q = 0; q < 6; q++) {
                    memset(&v[q], 0, sizeof v[q]);
                    v[q].x = xy[q][0]; v[q].y = xy[q][1]; v[q].s = xy[q][0]; v[q].t = xy[q][1];
                    v[q].q = 1.0f; v[q].w = 1.0f;
                    v[q].c[0] = v[q].c[1] = v[q].c[2] = v[q].c[3] = 128;
                }
                ff12_gpu_twopass = j;
                be_draw(&d, v, 6);
            }
            ff12_gpu_twopass = save;
            be_rt_read(ra, 0, 0, W, W, pa);
            be_rt_read(rb, 0, 0, W, W, pb);
            int bad = 0;
            for (int i = 0; i < W * W; i++)
                if (pa[i] != pb[i]) {
                    if (bad < 3)
                        LOG("TPPROBE case %u/%d: pixel (%d,%d): two passes %08x, reading second pass %08x (texel %08x)\n", c, k,
                            i % W, i / W, pa[i], pb[i], px[i]);
                    bad++;
                }
            LOG("TPPROBE case %u/%d (pass2 %d blend %d %d/%d eq %d cmask %x ATST %d AREF %d scissor %d): %d of %d pixels differ\n",
                c, k, cs[c].pass2, cs[c].blend, cs[c].bsrc, cs[c].bdst, cs[c].beq, cs[c].cmask, cs[c].atst, cs[c].aref,
                cs[c].sc, bad, W * W);
            all += (uint64_t)W * W;
            bad_all += (uint64_t)bad;
        }
    LOG("TPPROBE: %llu of %llu pixels differ (second passes read %llu, with a discard %llu)\n", (unsigned long long)bad_all,
        (unsigned long long)all, (unsigned long long)cnt_tp[0], (unsigned long long)cnt_tp[1]);
    memset(cnt_tp, 0, sizeof cnt_tp);
    se_why = SE_PROBE;
    hle_gxm_close_scene();
    be_tex_free(t);
    be_rt_free(ra);
    be_rt_free(rb);
    hle_plat_log_flush();
}

int be_native2_ok(void) { return vprog_n2 != NULL; }
/* the channel shuffle in place (BeDraw.shuf): its reading fragment program compiles (checked once) */
int be_rv_ok(void) { return vprog_r != NULL; }   /* --glyphbatch: the per-vertex clamp shaders compiled at init */
int be_atl_ok(void) { return vprog_a != NULL; }
int be_rvatl_ok(void) { return vprog_ra != NULL; }   /* --glyphbatch 2 */
int be_dof_ok(void)                                /* --dofrt 2: both depth of field variants compiled (checked once) */
{
    static int ok = -1;
    if (ok < 0) {
        fs_sync++;
        ok = ff12_gpu_fsvar && !is_uber(fs_for(V_DOF(1))) && !is_uber(fs_for(V_DOF(2)));
        fs_sync--;
        sh_na += !(ok);
        LOG("GPU: depth of field shaders (--dofrt 2) %s\n", ok ? "ready" : "NOT available (--dofrt 1's drawing instead)");
    }
    return ok;
}
int be_shuffle_ok(void)
{
    static int ok = -1;
    if (ok < 0) {
        BeDraw d;
        memset(&d, 0, sizeof d);
        d.shuf = 1;
        fs_sync++;
        ok = ff12_gpu_fsvar && fs_for(variant_of(&d, d.atest, 3, 0)) != &fs_uber;
        fs_sync--;
        sh_na += !(ok);
        LOG("GPU: the channel shuffle in place %s\n", ok ? "on (a fragment program reading the target)" :
                                                     "NOT available (a snapshot of the target instead)");
    }
    return ok;
}
void be_draw_native2(const BeDraw *d, const BeNative2 *u, const VtxN2 *v, int nv, const uint16_t *idx, int ni)
{
    if (!vprog_n2 || nv <= 0 || ni <= 0) return;
    du2 = u;
    draw_any(d, v, (size_t)nv * sizeof(VtxN2), idx, ni, NULL, 0);
    du2 = NULL;
}

static int cz_kind(const void *u) { return dr_char ? 0 : dr_i32 ? 1 : u ? 2 : 3; }
void be_stats(void)
{
    do_stats();
    if (ff12_cutz & 1536)
        LOG("GPU --cutz %d DEBUG: non-env first passes left out: two-pass char %llu, native i32 %llu, native %llu, other %llu; KEEP draws dropped char %llu, i32 %llu, native %llu, other %llu\n",
            ff12_cutz, (unsigned long long)cnt_czd[0], (unsigned long long)cnt_czd[1], (unsigned long long)cnt_czd[2], (unsigned long long)cnt_czd[3],
            (unsigned long long)cnt_czd[4], (unsigned long long)cnt_czd[5], (unsigned long long)cnt_czd[6], (unsigned long long)cnt_czd[7]);
    if (ff12_cutz & 128)
        LOG("GPU --cutz 128: first passes not drawn (alpha test can never pass): two-pass runs %llu, KEEP draws %llu\n",
            (unsigned long long)cnt_cznev[0], (unsigned long long)cnt_cznev[1]);
    env_census_log();
    fs_census_log();
    LOG("GPU sceGxm textures heap: %u KB used of %u KB, largest free block %u KB (--texheap2 %d)\n",
        (unsigned)(texheap.used >> 10), (unsigned)(texheap.size >> 10), (unsigned)(heap_largest(&texheap) >> 10),
        texheap.twoend);
    if (cnt_ov || cnt_ov_fail)
        LOG("GPU sceGxm textures in blocks of their own (the heap had no room): %llu made, %u KB now, peak %u KB, refused "
            "%llu\n", (unsigned long long)cnt_ov, (unsigned)(ov_bytes >> 10), (unsigned)(ov_peak >> 10),
            (unsigned long long)cnt_ov_fail);
    if (ff12_pinkfb)
        LOG("GPU sceGxm --pinkfb %d: draws marked by the front end %llu; texfilt 4-tap draws %llu (all tinted)\n", ff12_pinkfb,
            (unsigned long long)cnt_pink_d, (unsigned long long)(cnt_tf[2]));
    if (ff12_texfilt > 0)
        LOG("GPU sceGxm --texfilt %d: filtered draws by the sampler %llu (P8 views of CLUT textures %llu), by 4 shader taps "
            "%llu, left point (no variant) %llu; P8 filters after the palette: %s\n", ff12_texfilt,
            (unsigned long long)cnt_tf[1], (unsigned long long)cnt_tf_p8v, (unsigned long long)cnt_tf[2],
            (unsigned long long)cnt_tf_lost, ff12_tf_p8ok ? "assumed" : "no");
    if (cnt_tf_p8m) LOG("GPU sceGxm --tfrows: atlas batches through a P8 view per row %llu\n", (unsigned long long)cnt_tf_p8m);
    if (ff12_texfilt > 0) {
        char b[512];
        int o = 0;
        for (int i = 1; i < 12; i++) o += snprintf(b + o, sizeof b - (size_t)o, " %d: %llu (%llu)", i, (unsigned long long)tf_wbe_n[i],
                                                (unsigned long long)tf_wbe_i[i]);
        LOG("GPU sceGxm --texfilt taps by why (draws (indices)):%s\n", b);
    }
    if (tf4_n[0]) LOG("GPU sceGxm --tf4 %d: filtered draws with a wrapping axis %llu: clamped (no wrap proven) %llu, range unknown %llu, two periods %llu\n",
                      ff12_tf4_on(), (unsigned long long)tf4_n[0], (unsigned long long)tf4_n[1], (unsigned long long)tf4_n[2],
                      (unsigned long long)tf4_n[3]);
    if (tf4_ee[0]) LOG("UI6 U1: --tf4 ranges with the early stop %llu, stopped early %llu, triangles not walked %llu of %llu\n",
                       (unsigned long long)tf4_ee[0], (unsigned long long)tf4_ee[1], (unsigned long long)tf4_ee[2], (unsigned long long)tf4_ee[3]);
    if (tf4_gpt) LOG("GPU sceGxm --tf4: atlas batches given a P8 view per row (2..4 rows from the vertices) %llu\n", (unsigned long long)tf4_gpt);
    if (ff12_tvmemo > 0) LOG("GPU sceGxm --tvmemo: filtered views by the memo %llu, made %llu\n", (unsigned long long)cnt_tvm[0], (unsigned long long)cnt_tvm[1]);
    if (ff12_tf4sc > 0) LOG("GPU sceGxm --tf4sc: REGION_REPEAT tiles kept %llu, made %llu\n", (unsigned long long)cnt_tsc[0], (unsigned long long)cnt_tsc[1]);
    if (cnt_tf4_sub || cnt_tf4_subno) LOG("GPU sceGxm --tf4: REGION_REPEAT tiles copied to a texture of their own %llu, not %llu\n",
                                          (unsigned long long)cnt_tf4_sub, (unsigned long long)cnt_tf4_subno);
    if (cnt_pal_set) LOG("GPU sceGxm --hwpal: palettes written %llu (given new memory %llu)\n",
                         (unsigned long long)cnt_pal_set, (unsigned long long)cnt_pal_orphan);
    if (ff12_chdbg & 1) LOG("GPU sceGxm --chdbg 1: char draws with the kept set-up %llu, through draw_any_ %llu\n", (unsigned long long)cnt_chs[0], (unsigned long long)cnt_chs[1]);
    if (cnt_cc_draws) LOG("GPU sceGxm --cchar: %llu character batches, %llu sub-draws (with the full program: %llu), %llu arena waits\n",
                          (unsigned long long)cnt_cc_draws, (unsigned long long)cnt_cc_subs, (unsigned long long)cnt_cc_full,
                          (unsigned long long)cnt_cc_waits);
    if (cnt_cb[0] || cnt_cb[5])
        LOG("GPU sceGxm --charbatch %d: batches %llu (left to set_uniforms %llu), sub-draws %llu in %llu vertex blocks, "
            "sceGxmDraws %llu, fragment blocks %llu\n", ff12_charbatch, (unsigned long long)cnt_cb[0],
            (unsigned long long)cnt_cb[5], (unsigned long long)cnt_cb[1], (unsigned long long)cnt_cb[2],
            (unsigned long long)cnt_cb[3], (unsigned long long)cnt_cb[4]);
    if (b2b_entry || b2b_prog || b2b_uni || cnt_b2b[9])
        LOG("GPU sceGxm batch 2 lane B: --bentry %d --bprog %d --buni %d: tf_mode_ memo hits %llu computed %llu, rclip_ok memo hits %llu "
            "computed %llu, vertex blocks reused %llu written %llu, fragment blocks reused %llu written %llu, sc_track calls skipped %llu, "
            "scene_begin calls %llu (scenes begun %llu)\n", b2b_entry, b2b_prog, b2b_uni, (unsigned long long)cnt_b2b[0],
            (unsigned long long)cnt_b2b[1], (unsigned long long)cnt_b2b[2], (unsigned long long)cnt_b2b[3], (unsigned long long)cnt_b2b[4],
            (unsigned long long)cnt_b2b[5], (unsigned long long)cnt_b2b[6], (unsigned long long)cnt_b2b[7], (unsigned long long)cnt_b2b[8],
            (unsigned long long)cnt_b2b[9], (unsigned long long)cnt_scenes);
    LOG("GPU sceGxm --envbatch %d: batches %llu (left to set_uniforms %llu), sceGxmDraws %llu, vertex blocks %llu (shared with the run before %llu), "
        "fragment blocks %llu\n", ff12_envbatch, (unsigned long long)cnt_eb[0], (unsigned long long)cnt_eb[5],
        (unsigned long long)cnt_eb[1], (unsigned long long)cnt_eb[2], (unsigned long long)cnt_eb[4], (unsigned long long)cnt_eb[3]);
    if (st_on > 0) LOG("GPU sceGxm --dstencil: draws without the stencil %llu, set 1 %llu, set 0 %llu, tested %llu\n",
                       (unsigned long long)cnt_sten[0], (unsigned long long)cnt_sten[1], (unsigned long long)cnt_sten[2],
                       (unsigned long long)cnt_sten[3]);
    LOG("GPU sceGxm: %llu scenes, %llu render-target pages drawn in; waits for the GPU: RT write %llu, RT read %llu, texture part %llu, texture memory %llu, "
        "vertex memory %llu, self copy %llu; textures given new memory %llu; heaps: textures %u / %u KB, render targets "
        "%u / %u KB (%d frees pending); epochs %u, the GPU done with %u; %d fragment programs, %d shader variants\n",
        (unsigned long long)cnt_scenes, (unsigned long long)cnt_rtblit,
        (unsigned long long)fw_cnt[FW_RTWRITE],
        (unsigned long long)fw_cnt[FW_RTREAD], (unsigned long long)fw_cnt[FW_TEXPART], (unsigned long long)fw_cnt[FW_TEXMEM],
        (unsigned long long)fw_cnt[FW_ARENA], (unsigned long long)fw_cnt[FW_SELF], (unsigned long long)cnt_orphan,
        (unsigned)(texheap.used >> 10), (unsigned)(texheap.size >> 10), (unsigned)(rtheap.used >> 10),
        (unsigned)(rtheap.size >> 10), nlater, (unsigned)ep_cur, (unsigned)(busy(ep_cur), ep_done), nfps, nvars);
    {
        char u[200];
        int pc = hle_gxm_patcher_usage(u, sizeof u);
        LOG("GPU sceGxm: %s (fullest %d %%); fragment programs refused %u, not kept (table full) %u\n", u, pc, nfp_fail, nfp_full);
    }
    if (ff12_ptdbg || ff12_ptlayer)
        LOG("GPU --ptdbg %d --ptlayer %d: class draws with the lean / vertex-colour shader %llu, not lean (state) %llu, shaders "
            "failed %llu, quarter viewport %llu\n", ff12_ptdbg, ff12_ptlayer, (unsigned long long)cnt_pt[0],
            (unsigned long long)cnt_pt[1], (unsigned long long)cnt_pt[2], (unsigned long long)cnt_pt[3]);
    if (ff12_fxp) LOG("GPU --fxp %d: fan-class draws lean %llu; native-1 lean (512/1024): test %llu, test dropped %llu, state-refused %llu, program-refused %llu\n", ff12_fxp, (unsigned long long)cnt_fxl,
                      (unsigned long long)cnt_fxn[0], (unsigned long long)cnt_fxn[1], (unsigned long long)cnt_fxn[2], (unsigned long long)cnt_fxn[3]);
    if (ff12_ptlayer)
        LOG("GPU --ptlayer %d: class draws lean %llu; not: state %llu, texture size / offset / region %llu, program %llu\n",
            ff12_ptlayer, (unsigned long long)cnt_ptl[0], (unsigned long long)cnt_ptl[1], (unsigned long long)cnt_ptl[2],
            (unsigned long long)cnt_ptl[3]);
    if (ff12_gpu_msaa && ff12_msaamenu > 0)
        LOG("GPU --msaamenu %d: presents drawn 1x %llu, switches to 1x %llu / back %llu, 1x twin scenes %llu, now %s\n",
            ff12_msaamenu, (unsigned long long)cnt_mz_pres1, (unsigned long long)cnt_mz_sw[0], (unsigned long long)cnt_mz_sw[1],
            (unsigned long long)cnt_mz_scenes1, mz_on ? "multisampled" : "1x");
    if (ff12_dread)
        LOG("GPU --dread %d (t %d h %d): burst presents %llu, presents forced 1x %llu, switches %llu; class draws %llu: read the "
            "pixel %llu, variant failed %llu, copied in 1x %llu, copied in 4x %llu\n", ff12_dread, ff12_dreadt, ff12_dreadh,
            (unsigned long long)cnt_dr[0], (unsigned long long)cnt_dr[1], (unsigned long long)cnt_dr[7], (unsigned long long)cnt_dr[2],
            (unsigned long long)cnt_dr[3], (unsigned long long)cnt_dr[4], (unsigned long long)cnt_dr[5], (unsigned long long)cnt_dr[6]);
    if (ff12_mdcen | ff12_mdload | ff12_mdskip) {
        char b[256];
        int o = 0;
        for (int i = 0; i < 16; i++)
            if (cnt_md_by[1][i] || cnt_md_by[0][i])
                o += snprintf(b + o, sizeof b - (size_t)o, " %s %llu/%llu (dead %llu)", se_name[i < SE_WAIT + 6 ? i : 0],
                              (unsigned long long)cnt_md_by[1][i], (unsigned long long)cnt_md_by[0][i], (unsigned long long)cnt_md_deadby[i]);
        LOG("MDCEN --mdskip %d --mdcen %d --mdload %d: presents %llu; depth scenes opened 4x %llu / 1x %llu; their first draw "
            "(4x / 1x): clears every sample %llu / %llu (but stencil live %llu / %llu), not GS %llu / %llu, depth state %llu / %llu, "
            "may discard %llu / %llu, not the whole target %llu / %llu, z/w %llu / %llu, written outside R before %llu / %llu; stores before them dead %llu / %llu, "
            "needed %llu / %llu; reopened after (4x/1x):%s; buffers with stencil set %llu; loads skipped %llu\n",
            ff12_mdskip, ff12_mdcen, ff12_mdload, (unsigned long long)cnt_md_pres, (unsigned long long)cnt_md_open[1],
            (unsigned long long)cnt_md_open[0], (unsigned long long)cnt_md_cls[1][0], (unsigned long long)cnt_md_cls[0][0],
            (unsigned long long)cnt_md_cls[1][6], (unsigned long long)cnt_md_cls[0][6], (unsigned long long)cnt_md_cls[1][1],
            (unsigned long long)cnt_md_cls[0][1], (unsigned long long)cnt_md_cls[1][2], (unsigned long long)cnt_md_cls[0][2],
            (unsigned long long)cnt_md_cls[1][3], (unsigned long long)cnt_md_cls[0][3], (unsigned long long)cnt_md_cls[1][4],
            (unsigned long long)cnt_md_cls[0][4], (unsigned long long)cnt_md_cls[1][5], (unsigned long long)cnt_md_cls[0][5],
            (unsigned long long)cnt_md_cls[1][7], (unsigned long long)cnt_md_cls[0][7],
            (unsigned long long)cnt_md_dead[1], (unsigned long long)cnt_md_dead[0], (unsigned long long)cnt_md_need[1],
            (unsigned long long)cnt_md_need[0], b, (unsigned long long)cnt_md_st1, (unsigned long long)cnt_md_nl);
        if (ff12_mdload == 2)
            LOG("MZ --mdload 2 (stencil dead: %d): loads skipped with the stencil set before %llu; stencil reads before a clear %llu "
                "(must be 0); clears after one %llu; stencil-only writes kept out of the box %llu\n", mz_stok(),
                (unsigned long long)cnt_mz[0], (unsigned long long)cnt_mz[1], (unsigned long long)cnt_mz[2], (unsigned long long)cnt_mz[3]);
    }
    if (ff12_gpu_msaa) {
        LOG("GPU --msaa %d: %llu multisampled scenes of %llu; their draws reading the target %llu (must stay 0), shuffles %llu, "
            "DATE draws without the test %llu; --msaavp %d: draws carried past the left / top edge %llu (%llu triangles), "
            "attributes taken back %llu (%llu triangles); cost census: draws scanned %llu (%llu vertices), copied %llu KB, "
            "walked %llu (%llu triangles); V0: copied from uncached rooms %llu KB, walked from cached copies %llu, triangles "
            "as they are %llu (degenerate %llu), compensated with axis-aligned legs %llu, divides %llu (zero numerator %llu); "
            "--msvown %d (draws taken from bv_own %llu, batches begun there %llu) --msvfast %d\n",
            ff12_gpu_msaa, (unsigned long long)cnt_ms_scenes, (unsigned long long)cnt_scenes, (unsigned long long)cnt_ms_rd,
            (unsigned long long)cnt_ms_shuf, (unsigned long long)cnt_ms_date, ff12_msaavp, (unsigned long long)cnt_msext_draws,
            (unsigned long long)cnt_msext_tris, (unsigned long long)cnt_mscomp_draws, (unsigned long long)cnt_mscomp_tris,
            (unsigned long long)cnt_msv_scan, (unsigned long long)cnt_msv_scanv, (unsigned long long)(cnt_msv_copyb >> 10),
            (unsigned long long)cnt_msv_walk, (unsigned long long)cnt_msv_walkt, (unsigned long long)(cnt_msv_copyu >> 10),
            (unsigned long long)cnt_msv_walk0, (unsigned long long)cnt_msv_flat, (unsigned long long)cnt_msv_degen,
            (unsigned long long)cnt_msv_axis, (unsigned long long)cnt_msv_div, (unsigned long long)cnt_msv_div0, ff12_msvown,
            (unsigned long long)ff12_msv_cnt[1], (unsigned long long)ff12_msv_cnt[0], ff12_msvfast);
        if (ff12_hud1x)
            LOG("GPU --hud1x %d: HUD 1x scenes %llu, multisampled scenes reopened after one %llu, draws in them %llu\n", ff12_hud1x,
                (unsigned long long)cnt_h1[0], (unsigned long long)cnt_h1[1], (unsigned long long)cnt_h1[2]);
        if (ff12_hudbe)
            LOG("GPU --hudbe %d: msv_hb_tri triangles changed %llu, as they are %llu, old path %llu; attributes with a gradient "
                "%llu; check: draws compared %llu, mismatches %llu (must stay 0)\n", ff12_hudbe, (unsigned long long)cnt_hb[0],
                (unsigned long long)cnt_hb[1], (unsigned long long)cnt_hb[2], (unsigned long long)cnt_hb[5],
                (unsigned long long)cnt_hb[3], (unsigned long long)cnt_hb[4]);
        if (ff12_msvmemo > 0)
            LOG("GPU --msvmemo %d: looked up %llu, hits %llu, missed with the key found %llu, no slot of the key %llu, stored %llu, "
                "not stored %llu (too big %llu), check mismatches %llu (must stay 0), compared %llu KB, memo %u KB\n", ff12_msvmemo,
                (unsigned long long)cnt_msm[0], (unsigned long long)cnt_msm[1], (unsigned long long)cnt_msm[2],
                (unsigned long long)cnt_msm[3], (unsigned long long)cnt_msm[4], (unsigned long long)cnt_msm[5],
                (unsigned long long)cnt_msm_big, (unsigned long long)cnt_msm[6], (unsigned long long)(cnt_msm[7] >> 10), (unsigned)(msm_tot >> 10));
    }
    if (ff12_twsame > 0) LOG("GPU --twsame %d: busy part writes compared %llu (%llu KB), the same (not written) %llu, differed %llu\n",
                             ff12_twsame, (unsigned long long)cnt_tws[0], (unsigned long long)cnt_tws[3],
                             (unsigned long long)cnt_tws[1], (unsigned long long)cnt_tws[2]);
    LOG("GPU texture writes: %llu KB in %llu ms; busy textures given new memory: %llu KB of the old contents copied in %llu ms (from a copy in main memory "
        "%llu times; copies made %llu, %u KB now)\n",
        (unsigned long long)tw_kb, (unsigned long long)(tw_us / 1000), (unsigned long long)orph_kb,
        (unsigned long long)(orph_us / 1000), (unsigned long long)sh_hit, (unsigned long long)sh_new,
        (unsigned)(sh_bytes >> 10));
    if (ff12_gpu_fxfb) LOG("GPU --fxfb %d: self-sampling draws caught %llu (dropped %llu); refused: state %llu, no previous "
                           "frame target %llu, over a quarter %llu, samples outside its box %llu, no box %llu; (3) no fresh snapshot "
                           "%llu, snapshots %llu\n", ff12_gpu_fxfb,
                           (unsigned long long)cnt_fxfb[0], (unsigned long long)cnt_fxfb[6], (unsigned long long)cnt_fxfb[1],
                           (unsigned long long)cnt_fxfb[2], (unsigned long long)cnt_fxfb[3], (unsigned long long)cnt_fxfb[4],
                           (unsigned long long)cnt_fxfb[5], (unsigned long long)cnt_fxfb[7], (unsigned long long)cnt_fxfb[8]);
    if (cnt_np2[0] | cnt_np2[2]) LOG("GPU --npart 1024: frame-sampling batches class 1 %llu (the previous frame %llu), class 2 %llu "
        "(read the pixel %llu); calls counted for --dread %llu; self copies %llu\n", (unsigned long long)cnt_np2[0],
        (unsigned long long)cnt_np2[1], (unsigned long long)cnt_np2[2], (unsigned long long)cnt_np2[3],
        (unsigned long long)cnt_np2[4], (unsigned long long)cnt_np2[5]);
    if (ff12_tsself) LOG("GPU --tsself %d: texture-space self-sampling draws %llu: the epoch's copy %llu, the previous frame %llu, "
                         "copies made %llu; drawn outside the target (no copy) %llu\n", ff12_tsself, (unsigned long long)cnt_tss[0],
                         (unsigned long long)cnt_tss[1], (unsigned long long)cnt_tss[2], (unsigned long long)cnt_tss[4],
                         (unsigned long long)cnt_tss[3]);
    if (ff12_bbvbox) LOG("GPU --bbvbox %d: vertex box scans %llu, taken again %llu\n", ff12_bbvbox, (unsigned long long)cnt_vbm[0],
                         (unsigned long long)cnt_vbm[1]);
    if (ff12_zview) LOG("GPU --zview %d: depth-plane-only scenes with the load %llu, without (dead load) %llu; reopened for a "
                        "stencil draw %llu\n", ff12_zview, (unsigned long long)cnt_zv[0], (unsigned long long)cnt_zv[1],
                        (unsigned long long)cnt_zro[3]);
    LOG("GPU --gp4 %d / --gp4dbg %d: multisampled depth scenes reopened after a frame copy %llu, other-target work only "
        "%llu, both %llu, a self copy %llu (+ others %llu); begun without the load (bound) %llu; presents %llu\n", ff12_gp4,
        ff12_gp4dbg, (unsigned long long)cnt_gp4r[1], (unsigned long long)cnt_gp4r[2], (unsigned long long)cnt_gp4r[3],
        (unsigned long long)cnt_gp4r[4], (unsigned long long)(cnt_gp4r[5] + cnt_gp4r[6] + cnt_gp4r[7]),
        (unsigned long long)cnt_gp4nl, (unsigned long long)cnt_md_pres);
    if (ff12_gp4) LOG("GPU --gp4 %d: queued work draws %llu, frame copies %llu; flushes %llu (display %llu, sampled %llu, a draw "
                      "that cannot wait %llu, rt read/write %llu, rt free %llu, texture %llu, back-end copy %llu, full %llu); "
                      "stale samples %llu, self copies from the previous frame %llu, refused (room) %llu, rt rectangles "
                      "queued %llu\n", ff12_gp4,
                      (unsigned long long)cnt_gq[0], (unsigned long long)cnt_gq[1], (unsigned long long)cnt_gq[2],
                      (unsigned long long)cnt_gq_why[0], (unsigned long long)cnt_gq_why[1], (unsigned long long)cnt_gq_why[2],
                      (unsigned long long)cnt_gq_why[3], (unsigned long long)cnt_gq_why[4], (unsigned long long)cnt_gq_why[5],
                      (unsigned long long)cnt_gq_why[6], (unsigned long long)cnt_gq_why[7], (unsigned long long)cnt_gq[3],
                      (unsigned long long)cnt_gq[4], (unsigned long long)cnt_gq[6], (unsigned long long)cnt_gq[7]);
    if (ff12_cpd & 2) LOG("GPU --cpd %d: feedback passes held back %llu, drawn %llu; draws joined %llu; flushed by the display "
                          "%llu, a draw %llu, rt read / write %llu, rt free %llu\n", ff12_cpd, (unsigned long long)cnt_fd[0],
                          (unsigned long long)cnt_fd[1], (unsigned long long)cnt_fd[2], (unsigned long long)cnt_fd[3],
                          (unsigned long long)cnt_fd[4], (unsigned long long)cnt_fd[6], (unsigned long long)cnt_fd[7]);
    if (ff12_cpd & 1) LOG("GPU --cpd %d: dead queue drawing: overwrites %llu, entries dropped %llu; guesses queued %llu, dropped "
                          "dead %llu, read (drawn late) %llu, flushed late %llu; overwrite candidates refused %llu\n", ff12_cpd,
                          (unsigned long long)cnt_cpd1[0], (unsigned long long)cnt_cpd1[1], (unsigned long long)cnt_cpd1[2],
                          (unsigned long long)cnt_cpd1[3], (unsigned long long)cnt_cpd1[4], (unsigned long long)cnt_cpd1[6],
                          (unsigned long long)cnt_cpd1[5]);
    if (ff12_cpdbg) LOG("GPU --cpdbg %d: depth draws after a self / half copy dropped %llu, first frame copies dropped %llu\n",
                        ff12_cpdbg, (unsigned long long)cnt_cpd[0], (unsigned long long)cnt_cpd[1]);
    if (ff12_gp4) LOG("GPU --gp4 not queued: not GS %llu, depth %llu, fb class %llu, pal_rt %llu, runs %llu, dof/shuf/date %llu, "
                      "indices %llu, samples another target %llu, copy %llu, back-end's own %llu\n",
                      (unsigned long long)cnt_gqr[0], (unsigned long long)cnt_gqr[1], (unsigned long long)cnt_gqr[2],
                      (unsigned long long)cnt_gqr[3], (unsigned long long)cnt_gqr[4], (unsigned long long)cnt_gqr[5],
                      (unsigned long long)cnt_gqr[6], (unsigned long long)cnt_gqr[7], (unsigned long long)cnt_gqr[8],
                      (unsigned long long)cnt_gqr[9]);
    if (ff12_zro) LOG("GPU --zro %d: depth scenes begun without the store %llu, ended for a depth / stencil write %llu, "
                      "begun with the store %llu\n", ff12_zro, (unsigned long long)cnt_zro[0], (unsigned long long)cnt_zro[1],
                      (unsigned long long)cnt_zro[2]);
    if (ff12_fblean) LOG("GPU --fblean %d: class draws %llu (%llu vertices, %llu Mpx of boxes), dropped (9) %llu; refused: state %llu, "
                         "a quarter or less %llu, no box %llu\n", ff12_fblean, (unsigned long long)cnt_fbl[0], (unsigned long long)cnt_fbl[5],
                         (unsigned long long)(cnt_fbl[6] >> 10), (unsigned long long)cnt_fbl[1], (unsigned long long)cnt_fbl[2],
                         (unsigned long long)cnt_fbl[3], (unsigned long long)cnt_fbl[4]);
    if ((ff12_fblean >= 1 && ff12_fblean <= 3) || ff12_fblean == 13)
        LOG("GPU --fblean %d: merged passes %llu; drawn as before: layers / indices %llu, state %llu, not affine %llu, colour "
            "varies %llu, box %llu, program %llu; of the refused, merged by --fxg 1's box rule %llu\n", ff12_fblean, (unsigned long long)cnt_fblm[0], (unsigned long long)cnt_fblm[1],
            (unsigned long long)cnt_fblm[2], (unsigned long long)cnt_fblm[3], (unsigned long long)cnt_fblm[4],
            (unsigned long long)cnt_fblm[5], (unsigned long long)cnt_fblm[6], (unsigned long long)cnt_fblm[7]);
    if (ff12_gpu_selfcopy) LOG("GPU --selfcopy 1: %llu self copies drawn by the GPU (no wait); --scshare %d (FIGHT1): %llu not made "
                               "(the frame's copy taken); queued %llu, queue flushes %llu (by why %llu %llu %llu %llu %llu %llu %llu %llu)\n", (unsigned long long)cnt_selfgpu,
                               ff12_gpu_scshare, (unsigned long long)cnt_scshare, (unsigned long long)cnt_sq_q, (unsigned long long)cnt_sq_fl,
                               (unsigned long long)cnt_sq_why[0], (unsigned long long)cnt_sq_why[1], (unsigned long long)cnt_sq_why[2],
                               (unsigned long long)cnt_sq_why[3], (unsigned long long)cnt_sq_why[4], (unsigned long long)cnt_sq_why[5],
                               (unsigned long long)cnt_sq_why[6], (unsigned long long)cnt_sq_why[7]);
    {   /* the time the CPU waited for the GPU since the last stats line, by reason */
        char line[400] = "";                       /* (empty when nothing waited) */
        int o = 0;
        uint64_t all = 0;
        for (int k = 0; k < FW_N; k++) {
            all += fw_us[k];
            if (fw_n[k]) o += snprintf(line + o, sizeof line - (size_t)o, ", %s %llu in %llu ms", fw_name[k],
                                       (unsigned long long)fw_n[k], (unsigned long long)(fw_us[k] / 1000));
            fw_us[k] = fw_n[k] = 0;
        }
        LOG("GPU waits since the last stats: %llu ms%s; target memory read by the CPU: %llu reads, %llu px in %llu ms\n",
            (unsigned long long)(all / 1000), line, (unsigned long long)rd_n, (unsigned long long)rd_px,
            (unsigned long long)(rd_us / 1000));
        rd_us = rd_px = rd_n = 0;
        if (ff12_gpu_busy_opt) {                   /* the GPU's busy time against the wall time since the last stats */
            static uint64_t t_last, b_last;
            uint64_t t = (uint64_t)sceKernelGetProcessTimeWide(), b = gb_busy_us;
            if (t_last)
                LOG("GPU busy since the last stats: %llu ms of %llu ms (%.1f%%), %u spans\n",
                    (unsigned long long)((b - b_last) / 1000), (unsigned long long)((t - t_last) / 1000),
                    100.0 * (double)(b - b_last) / (double)(t - t_last), (unsigned)gb_spans);
            t_last = t; b_last = b; gb_spans = 0;
        }
        {   /* scene ends since the last stats, by the ended target's size and the reason, the costliest first */
            uint64_t ts = 0, tu = 0;
            int ord[64], no = 0;
            for (int i = 0; i < se_n; i++) {
                SeEnt *e = &se_tab[i];
                uint64_t now[4] = {e->scenes, e->draws, e->small, e->us};
                for (int k = 0; k < 4; k++) { e->d[k] = now[k] - e->b[k]; e->b[k] = now[k]; }
                ts += e->d[0]; tu += e->d[3];
                if (e->d[0] || e->d[3]) ord[no++] = i;
            }
            for (int a = 1; a < no; a++)
                for (int b = a; b > 0; b--) {
                    SeEnt *x = &se_tab[ord[b - 1]], *y = &se_tab[ord[b]];
                    if (x->d[ff12_gpu_busy_opt ? 3 : 0] >= y->d[ff12_gpu_busy_opt ? 3 : 0]) break;
                    int t = ord[b]; ord[b] = ord[b - 1]; ord[b - 1] = t;
                }
            LOG("GPU scene ends since the last stats: %llu, GPU %llu ms; by target and reason (scenes, draws, scenes of "
                "<= 2 draws, GPU ms, GPU us per scene):\n", (unsigned long long)ts, (unsigned long long)(tu / 1000));
            for (int a = 0; a < no && a < 24; a++) {
                SeEnt *e = &se_tab[ord[a]];
                LOG("  SCENES %4dx%-4d %-20s %7llu scenes %8llu draws %7llu small %7llu ms %6llu us\n", e->w, e->h,
                    se_name[e->why], (unsigned long long)e->d[0], (unsigned long long)e->d[1],
                    (unsigned long long)e->d[2], (unsigned long long)(e->d[3] / 1000),
                    (unsigned long long)(e->d[0] ? e->d[3] / e->d[0] : 0));
            }
        }
        LOG("GPU draws since the last stats: %llu; uniforms %llu ms, sceGxmDraw %llu ms%s\n", (unsigned long long)dr_n,
            (unsigned long long)(dr_us[0] / 1000), (unsigned long long)(dr_us[1] / 1000),
            ff12_gpu_null ? " (--gpunull: not issued)" : "");
        LOG("GPU batches written in place %llu (copied %llu); one-pass alpha tests %llu (fell back to two passes %llu); "
            "two-pass runs after the first %llu; DATE draws without their variant %llu\n", (unsigned long long)cnt_bm,
            (unsigned long long)cnt_bm_copy, (unsigned long long)cnt_op, (unsigned long long)cnt_op_fail,
            (unsigned long long)cnt_runs, (unsigned long long)cnt_date_lost);
        if (ff12_gpu_twopass)
            LOG("GPU --twopass %d: second passes reading the target %llu, with a discard %llu (reading variant failed %llu), "
                "not drawn (diagnostic) %llu\n", ff12_gpu_twopass, (unsigned long long)cnt_tp[0],
                (unsigned long long)cnt_tp[1], (unsigned long long)cnt_tp[2], (unsigned long long)cnt_tp[3]);
        if (ff12_twopass2 > 0)
            LOG("GPU --twopass2 %d (NOT exact): second passes with the strict depth test %llu, as they were %llu; plain "
                "(bit 4) %llu\n", ff12_twopass2, (unsigned long long)cnt_tp2[0], (unsigned long long)cnt_tp2[1],
                (unsigned long long)cnt_tp2plain);
        if (ff12_gpu_gxmcache)
            LOG("GPU --gxmcache: state sets skipped / made: depth %llu / %llu, fragment program %llu / %llu, textures %llu / "
                "%llu; uniforms written directly %llu, by call %llu\n", (unsigned long long)gc_skip[0], (unsigned long long)gc_set[0],
                (unsigned long long)gc_skip[1], (unsigned long long)gc_set[1], (unsigned long long)gc_skip[2],
                (unsigned long long)gc_set[2], (unsigned long long)uf_fast, (unsigned long long)uf_slow);
        dr_us[0] = dr_us[1] = 0;
        dr_n = 0;
    }
}

/* ------------------------------------------------------------------ --tfbench 1 (agent texfilt; synthetic data only,
   nothing of the game's): once at GPU start, before the first draw. (1) Does P8 (the GPU's palette) filter after the
   palette? A 16 x 16 texture of indices 0 / 255 in alternate columns (palette: 0 black, 255 white, 1..254 red) drawn
   1:1 at half a texel's offset with BeDraw.filt: a pixel between a black and a white texel is grey (128) if the
   palette comes before the filter, red if the indices are filtered (index ~127). The same through each of --texfilt's
   ways: P8 by the sampler, an L8 + palette texture as a P8 view, the shader's 4 taps (L8 + palette), RGBA8 by the
   sampler, and point (black / white). (2) GPU time per full-screen layer (960 x 544, blended, a 512 x 512 texture
   stretched over it, FST): (9 layers - 1 layer) / 8, median of 5, the GPU idle before each; RGBA8 / P8 / L8 + palette,
   point and filtered each way. Logged as TFBENCH lines */
int ff12_tfbench;
static void tfb_quad(Vtx *q, float w, float h, float s0, float t0, float s1, float t1, int a)
{
    static const int cx[6] = {0, 1, 0, 1, 1, 0}, cy[6] = {0, 0, 1, 0, 1, 1};
    for (int k = 0; k < 6; k++) {
        memset(&q[k], 0, sizeof q[k]);
        q[k].x = cx[k] ? w : 0.0f; q[k].y = cy[k] ? h : 0.0f; q[k].z = 0.0f;
        q[k].c[0] = q[k].c[1] = q[k].c[2] = 128; q[k].c[3] = (uint8_t)a;
        q[k].s = cx[k] ? s1 : s0; q[k].t = cy[k] ? t1 : t0; q[k].q = 1.0f; q[k].w = 1.0f;
    }
}
static void tfb_draw(BeDraw *d, BeRt *r, BeTex *t, BeTex *pal, int filt, int blend, const Vtx *q)
{
    memset(d, 0, sizeof *d);
    d->rt = r; d->cmask = 15; d->sx = 0; d->sy = 0; d->sw = r->w; d->sh = r->h; d->depth = DT_OFF;
    d->tex = t; d->pal = pal; d->palon = pal ? 1.0f : 0.0f;
    d->tsize[0] = d->tsize[2] = (float)t->w; d->tsize[1] = d->tsize[3] = (float)t->h;
    d->toff[2] = 255.0f; d->toff[3] = 1.0f;
    d->mode[0] = 1.0f; d->mode[1] = 1.0f; d->mode[2] = 1.0f; d->mode[3] = 5.0f;   /* DECAL + alpha, texel coordinates, CLAMP */
    d->afix = -1.0f; d->filt = filt;
    if (blend) { d->blend = 1; d->beq = BE_ADD; d->bsrc = BF_SRC_ALPHA; d->bdst = BF_INV_SRC_ALPHA; }
    be_draw(d, q, 6);
}
/* --texfilt at GPU start (the Vita): P8's filter checked as --tfbench's first part does it - an L8 + palette texture as
   a P8 view and a P8 texture, each drawn bilinear by the sampler; both grey: ff12_tf_p8ok stays 1, else 0 (the CLUT
   textures then take the shader's 4 taps). A few ms, once */
void be_tf_selftest(void)
{
    static uint32_t pal[256];
    static uint8_t ix[16 * 16];
    for (int i = 0; i < 256; i++) pal[i] = 0x800000FFu;
    pal[0] = 0x80000000u; pal[255] = 0x80FFFFFFu;
    for (int i = 0; i < 16 * 16; i++) ix[i] = (i & 1) ? 255 : 0;
    BeTex *tp8 = be_tex_new(16, 16, BE_P8, ix), *tl8 = be_tex_new(16, 16, BE_L8, ix), *tpal = be_tex_new(256, 1, BE_RGBA8, pal);
    BeRt *r = be_rt_new(16, 16);
    int keep = ff12_texfilt, ok = 0, n = 0;
    ff12_tf_p8ok = 1;
    if (tp8 && tl8 && tpal && r && be_tex_pal(tp8, pal)) {
        static Vtx q[6];
        BeDraw d;
        tfb_quad(q, 16.0f, 16.0f, 0.5f, 0.0f, 16.5f, 16.0f, 128);
        ff12_texfilt = 1;
        for (int c = 0; c < 2; c++) {
            uint64_t s0 = cnt_tf[1];
            tfb_draw(&d, r, c ? tl8 : tp8, c ? tpal : NULL, 1, 0, q);
            uint32_t px[16];
            be_rt_read(r, 0, 4, 16, 1, px);
            unsigned rr = px[4] & 255, gg = (px[4] >> 8) & 255, bb = (px[4] >> 16) & 255;
            int grey = rr > 100 && rr < 156 && gg > 100 && gg < 156 && bb > 100 && bb < 156 && cnt_tf[1] > s0;
            LOG("GPU --texfilt: P8 check %s: pixel 4 R %u G %u B %u -> %s\n", c ? "L8 + palette as a P8 view" : "P8 texture",
                rr, gg, bb, grey ? "filtered after the palette" : "NOT filtered after the palette");
            ok += grey; n++;
        }
    }
    ff12_texfilt = keep;
    ff12_tf_p8ok = n == 2 && ok == 2;
    LOG("GPU --texfilt: CLUT textures filtered by %s\n", ff12_tf_p8ok ? "the sampler (P8)" : "the shader's 4 taps");
    be_tex_free(tp8); be_tex_free(tl8); be_tex_free(tpal); be_rt_free(r);
}
static int tfb_cmp(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return x < y ? -1 : x > y; }
void be_tfbench(void)
{
    LOG("TFBENCH: start (--tfbench %d)\n", ff12_tfbench);
    hle_plat_log_flush();
    int keep = ff12_texfilt;
    static uint32_t pal[256], rgba[16 * 16];
    static uint8_t ix[16 * 16];
    for (int i = 0; i < 256; i++) pal[i] = 0x800000FFu;                 /* red (alpha byte 0x80) */
    pal[0] = 0x80000000u; pal[255] = 0x80FFFFFFu;                       /* black, white */
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) { ix[y * 16 + x] = (x & 1) ? 255 : 0; rgba[y * 16 + x] = pal[ix[y * 16 + x]]; }
    BeTex *tp8 = be_tex_new(16, 16, BE_P8, ix), *tl8 = be_tex_new(16, 16, BE_L8, ix), *tc = be_tex_new(16, 16, BE_RGBA8, rgba);
    BeTex *tpal = be_tex_new(256, 1, BE_RGBA8, pal);
    int p8 = tp8 && be_tex_pal(tp8, pal);
    BeRt *r = be_rt_new(16, 16);
    if (!r || !tl8 || !tc || !tpal) { LOG("TFBENCH: no memory\n"); return; }
    static Vtx q[6];
    BeDraw d;
    tfb_quad(q, 16.0f, 16.0f, 0.5f, 0.0f, 16.5f, 16.0f, 128);   /* pixel x samples s = x + 1: between texels x, x + 1 */
    static const struct { const char *name; int what, filt, tf; } cs[] = {
        {"P8 point", 0, 0, 1}, {"P8 sampler bilinear (V_FLH)", 0, 1, 1}, {"P8 4 taps (V_FL4)", 0, 1, 5},
        {"L8+palette point (shader lookup)", 1, 0, 1}, {"L8+palette as a P8 view, sampler bilinear", 1, 1, 1},
        {"L8+palette 4 taps (V_FL4)", 1, 1, 5}, {"RGBA8 point", 2, 0, 1}, {"RGBA8 sampler bilinear", 2, 1, 1},
        {"RGBA8 4 taps", 2, 1, 5}};
    for (unsigned c = 0; c < sizeof cs / sizeof cs[0]; c++) {
        if (cs[c].what == 0 && !p8) { LOG("TFBENCH correctness %-44s: no P8 texture\n", cs[c].name); continue; }
        ff12_texfilt = cs[c].tf;
        uint64_t l0 = cnt_tf[1], l2 = cnt_tf[2], lv = cnt_tf_p8v, lost = cnt_tf_lost;
        tfb_draw(&d, r, cs[c].what == 0 ? tp8 : cs[c].what == 1 ? tl8 : tc, cs[c].what == 1 ? tpal : NULL, cs[c].filt, 0, q);
        uint32_t px[16];
        be_rt_read(r, 0, 4, 16, 1, px);
        char s[256];
        int o = 0;
        for (int x = 0; x < 8; x++) o += snprintf(s + o, sizeof s - (size_t)o, " %02x%02x%02x", px[x] & 255, (px[x] >> 8) & 255, (px[x] >> 16) & 255);
        unsigned rr = px[4] & 255, gg = (px[4] >> 8) & 255, bb = (px[4] >> 16) & 255;
        const char *verdict = rr > 100 && rr < 156 && gg > 100 && gg < 156 && bb > 100 && bb < 156 ? "GREY: filtered after the palette"
                            : rr > 200 && gg < 50 ? "RED: the indices were filtered"
                            : (rr < 8 && gg < 8) || (rr > 247 && gg > 247) ? "black/white: point" : "other";
        LOG("TFBENCH correctness %-44s: pixels 0..7 of row 4 (RGB)%s -> %s (sampler %llu, taps %llu, P8 views %llu, no variant %llu)\n",
            cs[c].name, s, verdict, (unsigned long long)(cnt_tf[1] - l0), (unsigned long long)(cnt_tf[2] - l2),
            (unsigned long long)(cnt_tf_p8v - lv), (unsigned long long)(cnt_tf_lost - lost));
        hle_plat_log_flush();
    }
    /* (2) cost per full-screen layer */
    enum { TW = 512 };
    uint8_t *bi = malloc(TW * TW);
    uint32_t *bc = malloc((size_t)TW * TW * 4);
    static uint32_t bp[256];
    BeRt *big = be_rt_new(960, 544);
    if (!bi || !bc || !big) { LOG("TFBENCH: no memory for the timing\n"); ff12_texfilt = keep; return; }
    uint32_t sd = 12345;
    for (int i = 0; i < 256; i++) { sd = sd * 1103515245u + 12345u; bp[i] = (sd >> 8 & 0x00FFFFFFu) | 0x40000000u; }   /* (alpha byte 0x40: blended) */
    for (int i = 0; i < TW * TW; i++) { sd = sd * 1103515245u + 12345u; bi[i] = (uint8_t)(sd >> 16); bc[i] = bp[bi[i]]; }
    BeTex *xp8 = be_tex_new(TW, TW, BE_P8, bi), *xl8 = be_tex_new(TW, TW, BE_L8, bi), *xc = be_tex_new(TW, TW, BE_RGBA8, bc);
    BeTex *xpal = be_tex_new(256, 1, BE_RGBA8, bp);
    int xp = xp8 && be_tex_pal(xp8, bp);
    tfb_quad(q, 960.0f, 544.0f, 0.0f, 0.0f, (float)TW, (float)TW, 128);
    static const struct { const char *name; int what, filt, tf; } ts[] = {
        {"RGBA8 point", 2, 0, 1}, {"RGBA8 sampler bilinear (V_FLH)", 2, 1, 1}, {"RGBA8 4 taps (V_FL4)", 2, 1, 5},
        {"P8 point", 0, 0, 1}, {"P8 sampler bilinear (V_FLH)", 0, 1, 1}, {"P8 4 taps (V_FL4)", 0, 1, 5},
        {"L8+palette point (shader lookup)", 1, 0, 1}, {"L8+palette P8 view bilinear (V_FLH)", 1, 1, 1},
        {"L8+palette 4 taps + lookups (V_FL4)", 1, 1, 5}};
    for (unsigned c = 0; c < sizeof ts / sizeof ts[0]; c++) {
        BeTex *t = ts[c].what == 0 ? xp8 : ts[c].what == 1 ? xl8 : xc;
        if (!t || (ts[c].what == 0 && !xp)) { LOG("TFBENCH timing %-40s: no texture\n", ts[c].name); continue; }
        ff12_texfilt = ts[c].tf;
        int64_t per[5];
        uint32_t px;
        for (int w = 0; w < 2; w++) tfb_draw(&d, big, t, ts[c].what == 1 ? xpal : NULL, ts[c].filt, 1, q);   /* (warm: the variant compiled) */
        be_rt_read(big, 0, 0, 1, 1, &px);
        for (int rep = 0; rep < 5; rep++) {
            int64_t tt[2];
            for (int k = 0; k < 2; k++) {
                int nl = k ? 9 : 1;
                be_rt_read(big, 0, 0, 1, 1, &px);   /* (idle) */
                SceInt64 t0 = sceKernelGetProcessTimeWide();
                for (int i = 0; i < nl; i++) tfb_draw(&d, big, t, ts[c].what == 1 ? xpal : NULL, ts[c].filt, 1, q);
                be_rt_read(big, 0, 0, 1, 1, &px);
                tt[k] = (int64_t)(sceKernelGetProcessTimeWide() - t0);
            }
            per[rep] = (tt[1] - tt[0]) / 8;
        }
        qsort(per, 5, sizeof per[0], tfb_cmp);
        LOG("TFBENCH timing %-40s: %lld us per full-screen layer (min %lld, max %lld)\n", ts[c].name,
            (long long)per[2], (long long)per[0], (long long)per[4]);
        hle_plat_log_flush();
        sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);
    }
    ff12_texfilt = keep;
    be_tex_free(tp8); be_tex_free(tl8); be_tex_free(tc); be_tex_free(tpal);
    be_tex_free(xp8); be_tex_free(xl8); be_tex_free(xc); be_tex_free(xpal);
    be_rt_free(r); be_rt_free(big);
    free(bi); free(bc);
    LOG("TFBENCH: done\n");
    hle_plat_log_flush();
}

/* --autopilot: the GPU memory in one line (AUTOPILOT MEM, with peaks): texture / render-target heaps, fragment
   programs and variants, the shader patcher's fullest heap (ff12_autopilot.c; the game thread or the present's) */
int ff12_gxm_ap_mem(char *buf, int n)
{
    static unsigned pk_tex, pk_rt;
    static int pk_fps, pk_pc;
    unsigned t = (unsigned)(texheap.used >> 10), r = (unsigned)(rtheap.used >> 10);
    char u[200];
    int pc = hle_gxm_patcher_usage(u, sizeof u);
    if (t > pk_tex) pk_tex = t;
    if (r > pk_rt) pk_rt = r;
    if (nfps > pk_fps) pk_fps = nfps;
    if (pc > pk_pc) pk_pc = pc;
    return snprintf(buf, (size_t)n, "textures %u / %u KB (peak %u), render targets %u / %u KB (peak %u), fragment programs "
                    "%d (peak %d), variants %d, patcher fullest %d %% (peak %d), refused %u", t,
                    (unsigned)(texheap.size >> 10), pk_tex, r, (unsigned)(rtheap.size >> 10), pk_rt, nfps, pk_fps, nvars,
                    pc, pk_pc, nfp_fail);
}

/* the freeze detector's line (core hle_vita_hitch.c, via ff12_gfxq.c): the texture heap's use */
int ff12_gpu_hitch_heap(char *buf, unsigned n)
{
    return snprintf(buf, n, "texheap %uK/%uK rtheap %uK/%uK texcopies %uK/%uK", (unsigned)(texheap.used >> 10), (unsigned)(texheap.size >> 10),
                    (unsigned)(rtheap.used >> 10), (unsigned)(rtheap.size >> 10), (unsigned)(shheap.used >> 10), (unsigned)(shheap.size >> 10));
}
