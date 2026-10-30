/* ff12_cchar3.h - option C, stage C4 M3a (--cchar3 N, default 0): the character builder's static payloads kept off the
 * game thread's ring (src/ff12_cchar3.c; design and measurements: work/c_research/C4_M3.md).
 *
 * The character builder (fn_0019e198) still runs, unchanged: its packets, kicks, DMA lengths, side effects and
 * back-edges are the original's, so a replay stays in step by construction. What changes is the transport of what its
 * packets REF: per batch the mesh chunk (FDM + b[0], ~1.8 KB), per texture the IMAGE data of @FTE / @FCT (~7 KB) - static
 * data inside the object's "@FRP" model container, re-sent every frame (golden 2 3D windows: ~0.5 MB a frame, about a
 * third of all VIF1 bytes; on the Vita each byte is copied into the graphics thread's ring by the game thread at ~240
 * MB/s). With --cchar3 1, while fn_0019e198 runs, hle_pack_gfx (the DMA model's hand-over, in DMA order) takes the data
 * of each REF of 8 to 32768 quadwords whose source lies inside the container of the object being built ([obj + 0x1d0],
 * "@FRP" at +0, its size at +8), or is one of the skin / strip microcode chains (NOP, MPG ... inside the ELF's data):
 *   - the first time (or when its content changed) as a DEF record: the bytes, kept by the VIF1 side in a store at an
 *     offset the game's thread chose;
 *   - after that as a REF record of 16 bytes naming the store offset.
 * The VIF1 side hands the stored bytes to ff12_gfx_do exactly where the original data would have gone (the REF's tag
 * itself still goes the normal way first), with the EE address of the original (--intake 2's key). Exact as long as the
 * stored bytes are the guest's bytes at DMA time: an entry is keyed by (EE address, quadwords, content hash); the hash
 * is the whole data up to 16 quadwords, else 4 cache lines (64 bytes, line-aligned) spread over it; every hit of such an
 * entry also checks one 256-byte chunk against its hash taken when it was stored, the chunks in turn (a write the key's
 * lines miss is found within the entry's chunk count of hits); an entry found unchanged in this vblank is not read again
 * in the same vblank. A change found drops the entry (counted, logged); a map load (fn_0026a920) or a full store drops
 * every entry. On the Vita the store is a memory block of its own (phycont, else main), outside the newlib heap.
 * Bone matrices (4 quadwords, animated), the chain's own CNT data and anything else go as before.
 *
 * --cchar3 2 (host, check): the same decisions, but a hit sends the guest's bytes too (a CHK record); the VIF1 side
 * compares them with its stored copy (mismatches counted and logged) and processes the guest's bytes, so nothing
 * changes. --cchar3mb N: the store (MB, default 2).
 *
 * --uicache N (default 0; host FF12_UICACHE): the same, a second instance with its own entries, store and record kinds,
 * for the REFs whose tag carries VIF DIRECT / DIRECTHL (GS IMAGE uploads from guest RAM) while the UI stage
 * fn_00325040, the effects' fn_002c9a80 or the env draw fn_002694f8 runs (pack_main.c hooks; the --cenvn uploads are
 * taken before: what --cenvn leaves). Host FF12_TEXSRC golden 2: these re-send the same ~200 KB of UI textures (T4 / T8,
 * the 640 x 262 / 640 x 226 images), the env's T4 256 x 257 and the effects' textures every game frame. 2: the check
 * (CHK records), as --cchar3 2. --uicachemb N: its store (MB, default 6). */
#ifndef FF12_CCHAR3_H
#define FF12_CCHAR3_H

#include <stdint.h>

extern int ff12_cchar3_opt;                        /* --cchar3 N (pack_main.c); -1: host FF12_CCHAR3 */
extern int ff12_cchar3_mb;                         /* --cchar3mb N */
int ff12_cchar3_mode(void);                        /* 0 off, 1 on, 2 check */
extern int ff12_cchar3_depth;                      /* > 0 while the character builder runs (mode on) */

/* the game's thread */
void ff12_cchar3_enter(uint32_t obj, uint32_t obj2);   /* fn_0019e198's hook: the objects' containers */
void ff12_cchar3_leave(void);
void ff12_cchar3_mapload(void);                    /* fn_0026a920 ran: every entry dropped (both instances) */
int ff12_cchar3_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n);   /* hle_pack_gfx, VIF1: 1 = taken */
extern int ff12_uicache_opt, ff12_uicache_mb;      /* --uicache N, --uicachemb N (pack_main.c) */
int ff12_uicache_mode(void);                       /* 0 off, 1 on, 2 check */
extern int ff12_uicache_depth;                     /* > 0 while a covered builder runs (mode on) */
void ff12_uicache_enter(void);
void ff12_uicache_leave(void);
int ff12_uicache_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n);   /* hle_pack_gfx, VIF1: 1 = taken */

/* records to the VIF1 side (through ff12_cenv_emit, in DMA order; kinds after ff12_cenv.h's and ff12_cchar.h's) */
enum { CR_C3DEF = 48, CR_C3REF, CR_C3CHK, CR_C3RESET,
       CR_UCDEF = 52, CR_UCREF, CR_UCCHK, CR_UCRESET };   /* (--uicache: the same records, the second instance) */
typedef struct { uint32_t kind, n, addr, off; } C3Rec;   /* DEF / CHK: then the n quadwords */
int ff12_cchar3_rec(const void *rec, uint32_t nb, uint64_t frame);   /* the VIF1 side (ff12_cenv_do): 1 = one of these */
extern void (*ff12_cchar3_sink)(const void *rec, uint32_t nb);   /* set (--cchar3b): the records go there, not out */

/* --cchar3b N (C4 M3b, default 0; host FF12_CCHAR3B=N; ff12_cchar3b.c, design C4_M3.md 5.2): kick-time compaction of
 * the character builder's DMA chunks. In fn_00266c98's hook (fn_00266b78's MFIFO room check: D8_SADR / D8_QWC set, the
 * next guest access the D8_CHCR store that copies the chunk into the VIF1 MFIFO ring and lets the stalled drain walk
 * it), while the character builder or its object (fn_0019e198 / fn_001a01d0) runs: the chunk's tags are walked in the
 * scratchpad; the run of CNT / REF tags from its first quadword up to (not including) its last tag - the one
 * fn_00266b78 looked at - becomes one CNT of the same size: only its first quadword is overwritten (CNT, QWC = the run's
 * quadwords - 1, ADDR a marker), the rest stays. The guest kick runs as before (same registers, MMIO, interrupt, ring
 * room; the walk ends on the same last tag, so D1_TADR / MADR / CHCR end where they did). In hle_pack_gfx (DMA time,
 * in the walk) the marker's tag and data are taken: the original quadword goes back into the ring and the scratchpad
 * at once (before any guest code or safe point), and the run's items - every tag, CNT data, REF data read now, as the
 * walk would have read it - go as one record (CR_C3B), --cchar3's stored payloads inside it. The VIF1 side runs the
 * items as one VIF word stream (ff12_vif1_stream: same commands, data and source pointers as item by item), M1's
 * (--cchar) chunk hooks and --cchar3's replays at their places.
 * 2 (host, check): the same, and the ring's copy of the run compared with the scratchpad's at DMA time. */
extern int ff12_cchar3b_opt;                       /* --cchar3b N (pack_main.c); -1: host FF12_CCHAR3B */
extern int ff12_cchar3b_depth;                     /* > 0 while fn_001a01d0 / fn_0019e198 run */
int ff12_cchar3b_mode(void);
extern int ff12_cchar3b_pend;                      /* a compacted chunk in the kick: hle_pack_gfx asks ff12_cchar3b_gfx */
void ff12_cchar3b_kick(void);                      /* fn_00266c98's hook, after it said "room" */
int ff12_cchar3b_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n);   /* 1 = taken */
int ff12_cchar3b_rec(const void *rec, uint32_t nb, uint64_t frame);   /* the VIF1 side */
void ff12_cchar3b_report(void);
enum { CR_C3B = 56, CR_C3BTAG, CR_C3BDATA, CR_C3BNTEX, CR_C3BWORDS, CR_NCPAL = 72, CR_NCMATS };   /* (--ncharpal: CR_NCPAL {n} + n matrices of 64 bytes, the record's palette grows; CR_NCMATS {n} + n x {u32 VU address, u32 palette index}: per entry the words STCYCL 4/4, UNPACK V4-32 x4 -> address, the matrix) */   /* CR_C3BWORDS (--nchar): C3Rec {kind, n words} + the VIF words, padded to 16 */   /* CR_C3BNTEX (--nchartex): C3Rec {kind, n} + n x {u64 TEX0, u32 id + 1, pad} */       /* CR_C3B: C3Rec {kind, 0, 0, 0} then sub-records (C3Rec + bytes):
                                                      CR_C3BTAG {n 0, addr: the tag's ring address, off: 1 = its words'
                                                      source is the copy} + 16 bytes; CR_C3BDATA {n quadwords, addr: EE
                                                      source, off: --vif1fast chunk serial} + data; CR_C3DEF / REF / CHK /
                                                      RESET as alone */
typedef struct { uint32_t at; const uint8_t *src; } Ff12VSeg;   /* ff12_vif1_stream's items (src NULL: the words) */
void ff12_vif1_stream(const uint32_t *w, uint32_t n, const Ff12VSeg *sg, int ns, int cross);
/* --vif1cut N (default 0; host FF12_VIF1CUT=N; work/vif1cut/VIF1CUT.md): the VIF1 thread's work cut, exact. Bits:
 *   1  --cchar3 / --uicache store replays named: each stored payload (immutable from its DEF to the store's reset: the
 *      game's thread appends, never rewrites) gets a content serial of the VIF1 side's own (high bit set: never one of
 *      the game's thread's V1F_CHK serials) and is replayed as that chunk (ff12_chunk_cur): an --intake 2 upload from
 *      it whose cache entry holds that serial at that offset is equal without the two-stream compare (and --texmgr 2
 *      lends the cache's copy). Character textures are re-sent every frame from a cold 2-8 MB store.
 *   2  an MPG whose data are a named chunk's (bit 1, or --vif1fast's V1F_CHK serials) at the same offset, address and
 *      size as the upload micro memory holds from that chunk needs no memcmp (micro memory is written by MPG alone;
 *      host FF12_VIF1CUT_CHECK=1 compares anyway and counts mismatches).
 *   4  --vif1fast's read-ahead (V1F_PF) asks for a DIRECT's first 256 bytes + --vif1pf, not up to 4 KB of its IMAGE
 *      data: those are read by --intake's compare, which reads ahead itself, or not at all (a named upload, bit 1); a
 *      burst of PLDs past the A9's line-fill buffers stalls the core. (Prefetch only: nothing else changes.
 *   8  the one-word register / no-op VIF codes (NOP, STCYCL, OFFSET, BASE, ITOP, STMOD, MSKPATH3, MARK, FLUSH*: ~55 %
 *      of the codes) done inline in the parse loops, without the generic size decode and dispatch call.
 *  16  a V4-32 UNPACK without mask / MODE / skipping writes (the matrices, VU 75-77, most small UNPACKs) copied in
 *      vif1_cmd, without unpack()'s per-call debug checks (the same bytes as unpack_fast's memcpy case).
 *  32  per VIF1 item, the hooks that would return at once are not called: --cchar's data_pre / post / wants behind
 *      their pending flags, --cenv 2's mesh-end check behind its wait flag, the SEQ trace behind its variable. */
extern int ff12_vc_hooks;                          /* bit 32 on (set by ff12_vif1cut()) */
extern int ff12_vif1cut_opt;                       /* --vif1cut N (pack_main.c); -1: host FF12_VIF1CUT */
int ff12_vif1cut(void);                            /* the bits on */
enum { VC_C3SER = 1, VC_MPGSER = 2, VC_PFDIR = 4, VC_FASTCMD = 8, VC_UNPK = 16, VC_HOOKS = 32 };
extern uint64_t ff12_vc_st[8];                     /* (stats) replays named, their bytes, MPG compares skipped, their
                                                      bytes, MPGs compared, DIRECT bytes inside replays */
void ff12_cchar3_stats(void);                      /* a line every 600 vblanks */
void ff12_cchar3_report(void);                     /* end of run */

#endif
