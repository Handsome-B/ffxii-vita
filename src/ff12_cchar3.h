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
void ff12_cchar3_stats(void);                      /* a line every 600 vblanks */
void ff12_cchar3_report(void);                     /* end of run */

#endif
