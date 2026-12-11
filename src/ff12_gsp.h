/* ff12_gsp.h - debug: --gsprog <from>:<frames>[,<from>:<frames>...] (host FF12_GSPROG): the GS side's work over frame
 * windows (vblanks) split by the source of that work - the VU1 program (image hash @ MSCAL entry) whose output it is,
 * the DIRECT (PATH2) / PATH3 traffic sent after a program (by packet: draws, register-only, IMAGE uploads, other),
 * the present, the vblank block - logged as GSPROG lines at each window's end (ff12_gsp.c).
 * The VIF1 side names the source of what it hands on (ff12_gsp_src: a tag); with --gsthread 2 the tag rides in each
 * GS ring record / batch item (its pad word) and the GS thread takes it (ff12_gsp_switch) before the work; on the host
 * (GS work inline) the tag is switched around each GS-side call. Per tag: the GS side's time (every clock read closes
 * one interval and opens the next: the parts add up to the window's wall time; a read only where the tag changes),
 * primitives by type, vertices, covered pixels (the primitives' area within the scissor; blended / alpha-tested /
 * textured / CLUT / depth-tested), native (vertex-shader) triangles, flushes it caused by reason and the back-end draws
 * they issued, the batches it began, texture decodes, direct texture updates, IMAGE bytes, read-backs (CLUT ones),
 * target uploads, CLUT loads, GPU waits (Vita), scene switches (Vita; host with FF12_SCENETRACE), the GPU time of the
 * scenes it opened (Vita --gpubusy 1), its screen box and its top states (target, texture, ALPHA, TEST) by pixels; then
 * the window's top states over all sources (GSPROG ... STATE lines), and the DIRECT / PATH3 packets' split by class (time,
 * packets, quadwords, uploads; a GSPROG ... split line; the counts are the VIF1 side's while a window is open).
 * --gspskip <spec>[,...] (host FF12_GSPSKIP; a visual check): draws not drawn (the GS state they set is kept). A spec:
 * <img>@<entry> (that program's draws), D / P3 (DIRECT / PATH3 packets that draw), tbp:<lo>-<hi> (hex, blocks:
 * textured draws whose TEX0.TBP is in [lo, hi)).
 * --gpuprof N (Vita, with --gsprog and --gpubusy 1; debug): GPU time by source. The GPU (tile-based) does a scene's
 * fragment work per tile after the scene ends, so a fence within a scene cannot split it; instead, in every Nth presented
 * frame of a window (a split frame) the back-end ends the open scene and begins another on the same target whenever
 * the draw's source (its batch's first tag) changes, and each scene's GPU time (the busy monitor) is its source's.
 * Unsplit frames keep the true total; split minus unsplit is the splitting's own cost (N = 2: both in one window).
 * Logged as GSPROG ... GPUPROF lines; each window also logs a FRAMESPLIT line (game / VIF1 / GS thread / GPU busy and
 * the waits between them).
 * Off (no --gsprog / --gspskip): one load and a branch per record / call. */
#ifndef FF12_GSP_H
#define FF12_GSP_H

#include <stdint.h>

/* tags: a program slot (1..2047; 0: no program yet), or a kind with the last program's slot */
#define GSP_SLOTS 2048u
#define GSP_DIRECT 0x1000u                         /* DIRECT (PATH2) after that program */
#define GSP_PATH3 0x2000u                          /* PATH3 after that program */
#define GSP_OUT 0x3000u                            /* not GS work (Vita: the GS thread idle; host: the rest) */
#define GSP_PRESENT 0x3001u
#define GSP_FRAME 0x3002u                          /* the vblank block, stores */
/* a DIRECT / PATH3 packet's class (GSP_CLS bits; none: register-only - PACKED register writes the B2 shadow could keep,
   no IMAGE, no PRIM / vertex, no transfer, no CLUT load) */
#define GSP_DRAWS 0x0800u                          /* the packet draws (PRE, PRIM / vertex in its tags' REGS, an A+D
                                                      PRIM / vertex write in a tag's first loop) */
#define GSP_IMAGE 0x4000u                          /* no draws: an upload (IMAGE data, or a TRXDIR host->local / HWREG) */
#define GSP_OTHER 0x4800u                          /* no draws, no upload, not register-only: CLUT loads, REGLIST,
                                                      GS copies / read-backs, vertex writes past a tag's first loop */
#define GSP_CLS(t) ((t) & 0x4800u)
#define GSP_NTAG 0x8000u
/* --gspcls 1 (effects; debug, with --gsprog): the GS side's work and GPU time by the draws' class from their GS state
   (ff12_fxc.h) instead of by source: rows "class ..." (tags GSP_CLASS + class); a record's own tag is replaced by the
   class of the last draw (an IMAGE upload: the upload row) */
#define GSP_CLASS 0x3010u
extern int ff12_gsp_cls;
void ff12_gsp_setcls(int c);                       /* the GS side: the next work is a draw of class c (FXC_*) */

extern int ff12_gspbe;                             /* --gspbe bits (host FF12_GSPBE): 1 back-end parts (Vita), 2 zones
                                                      by source (needs --gsprof 1 / FF12_GSPROF_AT), 4 thread run time (Vita) */
void ff12_gsp_zone_add(int slot, uint64_t us);    /* (ff12_gz.c, --gspbe 2) */
extern int ff12_gsp_on;                            /* --gsprog / --gspskip given: tags are kept */
extern int ff12_gsp_act;                           /* the GS side: a window open (the counters run) */
extern uint16_t ff12_gsp_src;                      /* the VIF1 side: whose GS work is being handed on */
extern uint16_t ff12_gsp_last;                     /* the VIF1 side: the last program's slot */
extern uint16_t ff12_gsp_tag;                      /* the GS side: whose GS work is being done */
extern int ff12_gsp_skipany;
extern int ff12_gsp_gpuprof;                       /* --gpuprof N (0: off) */
extern int ff12_gsp_split;                         /* the GS side: 0 not a counted frame (no window, or the window's
                                                      first, partial frame), 1 counted, 2 counted and its scenes split
                                                      by source (--gpuprof) */
extern uint16_t ff12_gsp_dtag;                     /* the GS side: the source of the batch being drawn (0xFFFF: none) */
static inline uint16_t ff12_gsp_draw_tag(void) { return ff12_gsp_dtag != 0xFFFFu ? ff12_gsp_dtag : ff12_gsp_tag; }
void ff12_gsp_present(void);                       /* the GS side, after a present: the next frame split or not */

int ff12_gsp_parse(const char *s);                 /* --gsprog's value; 0: not understood */
int ff12_gsp_parse_skip(const char *s);            /* --gspskip's value */
void ff12_gsp_init(void);                          /* reads the host's environment once */
uint16_t ff12_gsp_prog(uint64_t img, uint32_t addr);   /* the VIF1 side: a program's slot (made on its first call) */
void ff12_gsp_prog_native(uint16_t slot);          /* the VIF1 side: the call ran as a native render mode */
/* the VIF1 side: the tag of a DIRECT / PATH3 transfer (its GIF tags read: does it draw?) */
uint16_t ff12_gsp_gif_tag(int path, const uint8_t *d, uint32_t nq);
void ff12_gsp_tick(uint64_t frame);                /* the GS side, at the vblank block: windows open / close */
int ff12_gsp_where(int *idx, long long *from, long long *n);   /* the window now / next (the status line) */
void ff12_gsp_switch_(uint16_t tag);
static inline void ff12_gsp_switch(uint16_t tag) { if (tag != ff12_gsp_tag) ff12_gsp_switch_(tag); }
/* the VIF1 side's program, from an MSCAL (in mscal_body) */
static inline void ff12_gsp_mscal(uint64_t img, uint32_t addr)
{
    if (ff12_gsp_on) ff12_gsp_src = ff12_gsp_last = ff12_gsp_prog(img, addr);
}
/* a draw dropped (--gspskip): by its source, or by its texture (TME draws: TEX0) */
int ff12_gsp_skip_draw(uint32_t prim, uint64_t tex0);
extern int gs_hud, ff12_hudcut;                    /* (--hudcut 1: H's draws dropped here; ff12_ui.c) */
extern volatile int ff12_m30_gs;                   /* --menu30: an undrawn menu frame's draws (pack_main.c ff12_m30_check) */
static inline int ff12_gsp_skipped(uint32_t prim, uint64_t tex0)
{
    return (ff12_gsp_skipany && ff12_gsp_skip_draw(prim, tex0)) || (gs_hud && ff12_hudcut == 1) || ff12_m30_gs;
}

typedef struct {
    uint64_t ns, items;                            /* GS-side time; entries (records, items, calls) */
    uint64_t prims, pt[8], verts, px, px_blend, px_atst, px_tex, px_clut, px_ztest;   /* GS primitives: pt by PRIM type */
    uint64_t nat_calls, nat_tris;                  /* native (vertex shader) triangles: no screen area known */
    uint64_t fl[24], fl_all, bdraws;               /* flushes it caused (by reason), back-end draws issued there */
    uint64_t batches, bverts;                      /* batches it began (when drawn) */
    uint64_t texdec, texdec_px, direct, direct_px, img_bytes, rb, rb_px, rb_clut, rtup, rtup_px, clut_loads;
    uint64_t waits, wait_us, scenes, scene_depth;
    uint64_t run_us, pre_thr, pre_intr;           /* (--gspbe 4, Vita) the GS thread's run time (runClocks) and preemptions */
    uint64_t pend_n, pend_bytes;                   /* (--gspbe 2) pending transfers it made be written (swizzled) into GS memory */
    uint64_t pgdec_n, pgdec_px;                    /* (--gspbe 2) texture pages decoded (tex_get's page-wise decode) */
    uint32_t zus[64];                              /* (--gspbe 2, with --gsprof 1) GS-thread zone self time (us) by zone slot: the first 64 of ff12_gz.h GZ_MAX */
    uint64_t bx_us[5], bx_n[5], bx_st[5], bx_st_us[5];   /* (Vita --gspbe 1) back-end time by part: draws (draw_any), sceGxmDraw,
                                                      uniform reserves, scene ends, scene begins; calls >= 200 us */
    int32_t bx0, by0, bx1, by1;                    /* its primitives' screen box */
#define GSP_NKEY 6
    struct { uint64_t frame, tex0, alpha, test; uint32_t prim; uint64_t prims, px; } key[GSP_NKEY + 1];   /* [N]: the rest */
} GspRow;
GspRow *ff12_gsp_row_(uint16_t tag);
static inline GspRow *ff12_gsp_row(void) { return ff12_gsp_row_(ff12_gsp_tag); }
#define GSP_ADD(field, n) do { if (ff12_gsp_act) ff12_gsp_row()->field += (uint64_t)(n); } while (0)
/* a GS draw's numbers (ff12_gpu.c): prims, vertices, pixels and its state */
void ff12_gsp_draw(uint32_t prim, uint64_t nprim, uint64_t nv, double px, uint64_t frame, uint64_t tex0, uint64_t alpha,
                   uint64_t test, const float box[4]);
void ff12_gsp_nat(uint32_t prim, uint64_t ntri, uint64_t frame, uint64_t tex0, uint64_t alpha, uint64_t test);
/* (Vita, the GPU busy monitor's thread) a scene's GPU time; cls: ff12_gsp_split when the scene ended (0 not in a
   counted frame, 1 an unsplit frame, 2 a split one); shared: the span it was timed in held more than one scene (its
   time shared evenly) */
void ff12_gsp_gpu_us(uint16_t tag, uint64_t us, int cls, int shared);
extern uint64_t ff12_gsp_nsplit;                   /* (Vita) scenes ended by --gpuprof while a window is open */
void ff12_gsp_kicklog(const uint8_t *vu1mem, uint32_t qw);   /* debug (host FF12_GSPKICK=<frame>): PATH1 GIF tags */

#endif
