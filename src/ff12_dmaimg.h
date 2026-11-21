/* ff12_dmaimg.h - --dmaimg N (host FF12_DMAIMG=N; default 0): REF'd DIRECT payloads (the GS IMAGE uploads' pixels, in
 * EE memory where the game keeps them) handed to the VIF1 thread BY REFERENCE instead of copied into ring 1.
 *
 * The Vita's game thread copies every DMA transfer's data into ring 1 (vita/ff12_gfxq.c ff12_gfxq_put); ~75 % of those
 * bytes are REF'd DIRECT data (~420 KB per vblank in the field). With --dmaimg 1 such a transfer (channel 1, data of a
 * REF / REFE / REFS tag whose VIF code is DIRECT / DIRECTHL, at least --dmaimgmin bytes, all in EE RAM) goes as a
 * small record naming its EE range; the VIF1 thread runs ff12_gfx_do on EE memory itself, later.
 *
 * Exact iff nothing writes the range between the hand-on and the VIF1 thread's read. Each such record gets a serial
 * (ff12_di_ser); every 1 KB block of its range keeps the serial of the newest record naming it (ff12_di_ref); the VIF1
 * thread publishes the serial it has finished (ff12_di_done). Two waits keep the read ahead of every write:
 *  - the core's paths that write guest RAM (disc / memcard reads, SIF DMA from the IOP, the HLE memcpy / memset,
 *    Copy, SPR -> RAM DMA) call hle_ram_writing_hook BEFORE they write, as do the pack's own stores (the movie
 *    picture, the speed-B word, --shufhle's MFIFO chunks): a range whose blocks are still named by a record not yet
 *    done waits for the VIF1 thread (ring 1's open batch published first). All of them run on the game thread;
 *    sceGsExecStoreImage's read-back is ordered behind every earlier record by ring 1 itself.
 *  - game code's own stores are not seen. They come at the earliest 2 vblanks after the hand-on: the host checker
 *    (FF12_DMAIMG_WATCH) found them all to be the heap allocator re-using a freed upload buffer (fn_0020fff8,
 *    fn_00210598 ... a new block header in it), the decompressor fn_003bda70 and the CPU image builders (fn_002c9ee8,
 *    fn_002cd088 ...), all during vblank +2 or later. So at the start of each vblank (core hle_pack_vblank) every
 *    record handed on --dmaimgage (2) vblanks ago or earlier is run first. The host checker (--dmaimg 2 on the host)
 *    hashes every by-reference range at the hand-on and again at the start of vblank +1, +2, +3, +4, +8 and +16: a
 *    change before +dmaimgage with no waiting writer is a HAZARD (0 on golden 2 / 3 / 4, the menu and replay 2053).
 * --dmaimg 2 on the Vita: the copy goes as before AND the VIF1 thread compares it with EE memory when it runs it (the
 * waits included): mismatches counted / logged; the copy is used. --dmaimgverify N (default 64): with 1, every Nth
 * by-reference record carries the copy too and is compared the same way (the copy used).
 */
#ifndef FF12_DMAIMG_H
#define FF12_DMAIMG_H

#include <stdint.h>

#define DI_SHIFT 10                                /* 1 KB blocks */
#define DI_NBLK (32u << (20 - DI_SHIFT))           /* 32 MB of EE memory */

extern int ff12_dmaimg;                            /* --dmaimg N: 0 off, 1 by reference, 2 check */
extern int ff12_dmaimg_min;                        /* --dmaimgmin N: bytes at least (default 1040: the 1 KB CLUTs never) */
extern int ff12_dmaimg_age;                        /* --dmaimgage N: references this many vblanks old run before a vblank (2) */
extern int ff12_dmaimg_verify;                     /* --dmaimgverify N: every Nth reference also compared (64) */
extern int ff12_dmaimg_q;                          /* --dmaimgq N: by reference only while ring 1 holds <= N KB not taken (256; 0 no limit) */
int ff12_dmaimg_on(void);                          /* the effective mode; installs the core hook */

extern uint32_t ff12_di_ref[DI_NBLK];              /* the serial of the newest record naming each block */
extern uint32_t ff12_di_ser;                       /* the game thread: the last serial given */
extern volatile uint32_t ff12_di_done;             /* the VIF1 thread: the last serial run */
extern int ff12_di_tagdirect;                      /* pack_gfx: the last channel-1 tag's VIF code is DIRECT / DIRECTHL */
extern int ff12_di_cur;                            /* pack_gfx -> ff12_gfxq_put: this data call goes by reference */
extern uint64_t ff12_di_st[48];                    /* stats */
/* --dmaimgres N (batch 8 G2, default 0 = off; the Vita): every REF'd DIRECT transfer by reference (no "behind" / ring-room
   copy at the hand-on); where today's rules wait for the VIF1 thread (the vblank-age deadline, a waiting writer) the
   game thread instead copies the records the VIF1 thread has not taken yet into a side arena (N KB, 1 = 4096) and the
   VIF1 thread reads that copy. The copy is taken at the same moment as today's wait, before any write: exact as
   reference mode. Only a record the VIF1 thread is reading at that moment is waited for (vita/ff12_gfxq.c) */
extern int ff12_dmaimg_res;

extern int ff12_dmaimg_behind;                     /* --dmaimgbehind N (ff12_dmaimg.c; batch 3 I1) */
extern int ff12_dmaimg_cool, ff12_dmaimg_coolus;    /* --dmaimgcool N[,U] (ff12_dmaimg.c) */
int ff12_di_behind(void);                          /* the VIF1 thread more than this vblank behind */
uint32_t ff12_di_mark(uint32_t pa, uint32_t nb);   /* the game thread: a new serial naming [pa, pa + nb) */
uint32_t ff12_di_mark_listed(uint32_t pa, uint32_t nb);   /* (--dmaimgres: the same, for a record on ring 1's rescue list) */
#define DI_FS 256
extern uint32_t ff12_di_fs[DI_FS], ff12_di_fs_n;  /* (--dmaimgres: the newest serials not on the list) */
void ff12_di_writing(uint32_t pa, uint32_t n);     /* [pa, pa + n) is about to be written (the game thread) */
void ff12_di_check(const uint8_t *copy, const uint8_t *ee, uint32_t nb, uint32_t frame);   /* (VIF1: the compare) */
void ff12_di_log(void);                            /* stats, every few hundred vblanks */
void ff12_di_host_put(const uint8_t *data, uint32_t nb);   /* (host checker: a range handed on) */
/* vita/ff12_gfxq.c: wait until the VIF1 thread has run serial ser (ring 1's open batch published first) */
void ff12_gfxq_di_wait(uint32_t ser) __attribute__((weak));
/* vita/ff12_gfxq.c (--dmaimgres): every record up to serial need not run yet rescued (copied for the VIF1 thread); n 0:
   all of them (the vblank deadline), else only those naming a block of [pa, pa + n) (a writer) */
void ff12_gfxq_di_rescue(uint32_t need, uint32_t pa, uint32_t n) __attribute__((weak));

#endif
