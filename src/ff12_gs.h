/* ff12_gs.h - the GS model of the pack's renderer boundary: GIF packets (PATH1 XGKICK, PATH2 VIF1 DIRECT, PATH3 GIF
 * DMA) -> GS registers, local memory (4 MB, the GS's swizzled layouts) and primitives. A back-end draws them: the
 * software rasteriser here (host debug view, the reference) or the Vita's GPU. */
#ifndef FF12_GS_H
#define FF12_GS_H

#include <stdint.h>

#define GS_MEM_WORDS (1024 * 1024)                 /* 4 MB of 32-bit words */

typedef struct {
    int32_t x, y;                                  /* 12.4 fixed point, XYOFFSET applied */
    uint32_t z;
    uint8_t r, g, b, a;
    float s, t, q;
    uint16_t u, v;                                 /* 10.4 */
    uint8_t f;
} GsVertex;
typedef struct {                                   /* a vertex in clip space (see ff12_gpu_tris_h) */
    float x, y, z, w;
    uint8_t r, g, b, a;
    float s, t, q;
} GsHVertex;

typedef struct {
    uint64_t prim, prmodecont, prmode, tex0[2], tex1[2], tex2[2], clamp[2], xyoffset[2], miptbp1[2], miptbp2[2];
    uint64_t texclut, scanmsk, texa, fogcol, scissor[2], alpha[2], dimx, dthe, colclamp, test[2], pabe, fba[2];
    uint64_t frame[2], zbuf[2], bitbltbuf, trxpos, trxreg, trxdir;
    uint64_t rgbaq, st, uv, fog;
    float q;                                       /* the Q that ST / RGBAQ deliver */
} GsRegs;

extern uint32_t *gs_mem;                           /* local memory */
extern GsRegs gs_regs;
extern int gs_clut_off;                            /* TEX0.CSA * 16 for 4-bit lookups */
extern uint32_t gs_clut[256];                      /* the CLUT buffer (32-bit entries) */
extern uint8_t gs_clut16[256];                     /* 1: that entry is a 16-bit colour (its low half) */
uint32_t gs_c16_rgba(uint32_t p, uint64_t ta);     /* a 16-bit colour -> RGBA8 (TEXA alphas) */
extern uint64_t gs_stats[16];
extern int gs_raster;                              /* 0: draws are counted only */

void gs_init(void);
/* a GIF stream of `n` quadwords on PATH `path` (1, 2, 3); packets may continue across calls of the same path */
void gs_gif(int path, const uint8_t *data, uint32_t n);
/* --sweepq: gs_gif(2, ...) on n light-mask sweep copy packets sent compact (ff12_gs.c) */
void gs_gif_sweep(const uint8_t *tmpl, const uint64_t *pr, uint32_t n);
/* a primitive is complete: the back-end draws it (prim = PRIM or PRMODE fields in effect, ctxt 0 / 1) */
void gs_draw(uint32_t prim, const GsVertex *v, int nv);
void gs_native_tris(uint64_t prim, int set_prim, const GsVertex *v, int nv, const uint8_t *adc);
int gs_native_tris_h(uint64_t prim, const GsHVertex *v, int nv);
struct BeNativeS;
int gs_native_vs(uint64_t prim, const void *u, const void *v, int nv);   /* BeNative, VtxN (ff12_gpu_be.h) */
/* render mode 2's triangles (ni indices into nv vertices) for its vertex shader: BeNative2, VtxN2 */
int gs_native_vs2(uint64_t prim, const void *u, const void *v, int nv, const uint16_t *idx, int ni);
/* the GS's intake from the VIF1 / VU1 side (pack_main.c): direct, or queued for the GS thread (--gsthread 2) */
extern int ff12_gs_fwd;
/* a pending transfer's linear data holding a rectangle at a buffer's origin (--lazyrd), or NULL */
const uint8_t *gs_pending_rect(uint32_t bp, uint32_t bw, int psm, int w, int h, int *stride);
extern int gs_lazyrd;
extern uint64_t gs_lazyrd_stats[4];
void ff12_to_gif(int path, const uint8_t *d, uint32_t nq);
void ff12_to_path1(const uint8_t *vu1mem, uint32_t qw);
void ff12_to_native_vs(uint64_t prim, const void *u, const void *v, int nv);
void ff12_to_native_m1(uint64_t prim, const void *u, const void *v, int nv);   /* render mode 1 (--b2: B2) */
void ff12_to_native_vs2(uint64_t prim, const void *u, const void *v, int nv, const uint16_t *idx, int ni);
void ff12_to_frame(uint64_t prev, uint64_t frame);
void ff12_frame_block(uint64_t prev, uint64_t frame);
/* host debug view: the display buffer (DISPFB2, else FRAME_1) as 24-bit RGB, w x h; returns 0 when none */
int gs_display_rgb(uint8_t *rgb, int maxw, int maxh, int *w, int *h);
void gs_path1_kick(const uint8_t *vu1mem, uint32_t qw);   /* XGKICK: one GIF packet from VU1 memory */
/* --ring2 (ff12_gs.c): PATH1 packets with their vertex-triple tags compact - scan (1: worth packing; *n its quadwords),
   pack (VIF1 side: bytes written, at most 16 n), kick (GS side) */
extern int ff12_ring2;
int ff12_ring2_on(void);
int gs_p1c_scan(const uint8_t *vu1mem, uint32_t qw, uint32_t *n);
uint32_t gs_p1c_pack(const uint8_t *vu1mem, uint32_t qw, uint32_t n, uint8_t *o);
void gs_path1_kick_c(const uint8_t *s, uint32_t nb);
void gs_path1_kick_cm(const uint8_t *s, uint32_t nb);   /* (--p1cbulk 4: several such packets, one after another) */
/* --uinative (ff12_gs.c): CLUT loads of the UI expanders' packets owed by name; GS-side work other than those packets
   settles them first (every GS-side entry: GIF, PATH1, native draws, B2 / cenv records, the vblank block, stores, CPU
   reads of GS memory) */
extern int gs_ui_nowe;
/* --uinat2 bit 0 (uinat3 S1a, ff12_uinat.c): a native sprite batch of the 2D module as the GS-visible values the a10
   expander's packet holds (TEST, ALPHA; per sprite TEX0, TEX2 or NOP, TEX1, PRIM, CLAMP and 4 strip vertices), taken
   by gs_uis_rec as ui_kick takes that packet (the same register writes, owed CLUT loads and runs, in the same order) */
typedef struct { uint32_t rgba, uv, xy, zf; } GsUisV;   /* RGBA bytes; U | V << 16 (14 bits); X | Y << 16 (16 bits);
                                                      Z (24 bits) | F << 24 (XYZF2) */
typedef struct { uint64_t tex0, q1d, tex1, clamp; uint32_t q1r, adc; GsUisV v[4]; } GsUisSpr;   /* adc: bit i vertex i */
typedef struct { uint32_t n, prim, pad[2]; uint64_t test, alpha; } GsUisHdr;   /* then n GsUisSpr */
void gs_uis_rec(const uint8_t *rec);
int gs_ui_on(void);
/* --uinat2 bit 2 (uinat3 S2a): any UI-family PATH1 packet pre-walked on the VIF1 side (gs_uip_build: ui_kick's tag
   rules, A+D pairs, PRE runs' vertices decoded, the rest of the packet raw where ui_kick would walk it generally),
   taken by gs_uip_rec as ui_kick takes the packet. Returns the record's bytes (0: not taken - send the packet) */
uint32_t gs_uip_build(const uint8_t *vu1mem, uint32_t qw, uint8_t *out, uint32_t cap);
void gs_uip_rec(const uint8_t *rec, int uik);   /* uik: gs_ui_kick's value for the GPU layer (0: --hudfam3's kick) */
void gs_ui_settle_now(void);
#define GS_UI_SETTLE() do { if (gs_ui_nowe) gs_ui_settle_now(); } while (0)

/* addresses in 32-bit words / pixels of the swizzled formats (bp in 64-word blocks, bw in 64-pixel units) */
uint32_t gs_addr32(uint32_t bp, uint32_t bw, int x, int y);
uint32_t gs_addr16(uint32_t bp, uint32_t bw, int x, int y);     /* halfword index */
uint32_t gs_addr8(uint32_t bp, uint32_t bw, int x, int y);      /* byte index */
uint32_t gs_addr4(uint32_t bp, uint32_t bw, int x, int y);      /* nibble index */

#endif

/* lazy uploads (GPU back-end): the CPU side is about to read GS memory there / everywhere */
void gs_mem_need(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h);
/* --fontcache 2 (ff12_gpu.c): GS page p of a page-aligned buffer (bp, bw, psm: T4 / T8 / CT32 / CT16 / CT16S) as the
   pending transfers will leave it, when they alone make all of it: gs_page_sig 1 and *s the list of those transfers
   (oldest first: their registers, length and the version of their data - a number that changes whenever the bytes a
   transfer of those registers carries differ from the last ones, compared byte for byte). Two equal lists make equal
   page bytes. 0: not so (gs_sig_why: why, by reason). */
#ifndef GS_SIG_MAX                                 /* (outside FF12_GS_H's guard, as gs_mem_need) */
#define GS_SIG_MAX 6
typedef struct { uint64_t bb, pos, rg; uint32_t len, ver; } GsSigEnt;
typedef struct { int n; GsSigEnt e[GS_SIG_MAX]; } GsSig;
int gs_page_sig(uint32_t bp, uint32_t bw, int psm, int p, GsSig *s);
extern uint64_t gs_sig_why[12], gs_sig_cmp_bytes;
#endif
/* --texsnap (ff12_gpu.c, hudgs): GS page p's whole pending sequence - every pending transfer that still owes a block
   of p, oldest first, any format: registers, length, and its bytes by reference (--texmgr 2: the cache copy and the
   place in it, held by the caller so it stays immutable) or by version (sig_ver) - gs_ts_sig 1 and *s; 0: not so
   (gs_ts_why). gs_ts_settle(p): p's blocks count as written by those transfers (memory already holds what they would
   leave there: the caller checked it), as a reader's swizzle would leave the bookkeeping, without the swizzle. */
#ifndef GS_TS_MAX
#define GS_TS_MAX 12
typedef struct { uint64_t bb, pos, rg; uint32_t len, ver; const void *ref; const uint8_t *data; } GsTsEnt;
typedef struct { int n; GsTsEnt e[GS_TS_MAX]; } GsTs;
int gs_ts_sig(int p, GsTs *s);
void gs_ts_settle(int p);
extern uint64_t gs_ts_why[8];
#endif
void gs_mem_need_all(void);
extern uint64_t gs_lazy_stats[3], gs_need_by[9];
extern int gs_need_why;

/* debug: FF12_SEQTRACE=<frame> logs that frame's GIF / VIF1 event order (ff12_seq returns 1 while tracing) */
int ff12_seq(void);

/* local -> host (sceGsExecStoreImage, pack_main.c): the rectangle BITBLTBUF / TRXPOS / TRXREG name, as a host transfer
   of the source format carries it, into dst (at most cap bytes); on the GS side, after the GS work queued before it.
   Returns the bytes written */
#include <stddef.h>
size_t gs_store_image(uint64_t bitbltbuf, uint64_t trxpos, uint64_t trxreg, uint8_t *dst, size_t cap);
extern uint64_t gs_store_stats[4];                 /* calls, bytes, pixels, calls refused */
/* where a store's time goes (ns, ff12_split_now; the STOREIMG log line): the game queued it / the VIF1 thread reached it /
   the GS side started / finished it (gfxq; without the threads all four are the call's start / end), and inside
   gs_store_image: pending uploads swizzled in (need), the GPU's part (ff12_gpu_mem_read: the read-back of the target's
   pages - its flush, the target's sync from memory, the CPU's reads of target memory (the first one waits for the
   GPU), the pixels into GS memory), the pixels packed into the destination */
#ifndef FF12_GS_STORE_SPLIT
#define FF12_GS_STORE_SPLIT
typedef struct {
    uint64_t t_enq, t_vif, t_beg, t_end;
    uint64_t need, gpu, pack;
    uint64_t rb_flush, rb_up, rb_read1, rb_read, rb_swz;
    uint32_t rb_pages, rb_calls;
} GsStoreSplit;
extern GsStoreSplit gs_store_split;
uint64_t ff12_split_now(void);
/* rt_readback's running totals (ff12_gpu.c): ns of the flush, the sync from memory, the first page's read (the GPU
   wait), the other pages' reads, the pixels into GS memory; pages read; calls */
extern uint64_t ff12_rb_ns[5];
extern uint32_t ff12_rb_pages, ff12_rb_calls;
#endif
/* a rectangle of 32-bit pixels (rows of px, stride apart) into GS memory as CT32, block by block (x0, y0, w, h in
   whole 8x8 blocks); the blocks whose number in their page (0..31) is set in skip are left as they are; amap (or NULL):
   each pixel's top byte through it */
void gs_put_rect32(uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, const uint32_t *px, int stride, uint32_t skip,
                   const uint8_t *amap);
/* --gsthread 1 / 2 (vita/ff12_gfxq.c): the same queued behind the GS work before it, the caller waiting for it;
   -1 = the threads are not running (the caller does it itself) */
long ff12_gfxq_store(uint64_t bitbltbuf, uint64_t trxpos, uint64_t trxreg, uint8_t *dst, size_t cap)
    __attribute__((weak));
/* --dofrt check (host FF12_DOFRT_CHECK=1, ff12_gs.c): op 0 marks a rectangle "the PS2 holds the DOF's pixels here",
   1 clears it (a covering write), 2 counts a read meeting marked nibbles, 3 a draw onto them; returns those met */
extern int gs_dofchk;
extern uint64_t gs_dofchk_live, gs_dofchk_st[12];
extern uint8_t gs_dofchk_ctaint[256];             /* CLUT entries loaded from marked pixels */
extern int gs_dofchk_ctany;
int gs_dofchk_on(void);
uint64_t gs_dofchk_rect(int op, const char *what, uint32_t bp, uint32_t bw, int psm, int x0, int y0, int w, int h);
