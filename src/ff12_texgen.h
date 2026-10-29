/* ff12_texgen.h - --texgen N (TEXPROV step 1; host FF12_TEXGEN=N, FF12_TEXGEN=check = 2; default 0): upload data
 * versioned by the writes into EE memory, so that an --intake 2 upload re-sent from bytes nothing wrote since the
 * cache's copy was made is known equal without its compare (ff12_intake.c).
 *
 * Stamps. A stamp is the game thread's vblank count + 2 (0 = unknown). The bytes the VIF1 side reads were read from EE
 * memory at the stamp of the vblank they were handed on in (the ring copy on the Vita, the DMA itself on the host).
 * A write into EE memory stamps the 1 KB blocks it touches with the stamp of the vblank after it (+1: a write and a
 * read in the same vblank are not ordered by their stamps). Bytes read at stamps g and r of a range none of whose
 * blocks was stamped >= min(g, r) are equal.
 *
 * Writers that stamp: the core (hle_ram_written_hook: disc and memcard reads, SIF DMA from the IOP, the HLE memcpy /
 * memset, Copy, SPR -> RAM DMA), the GS -> EE read-back (sceGsExecStoreImage), the movie picture and the pack's own
 * stores into guest RAM. Game code storing into upload data is not seen: uploads of --texgenmin bytes or less (the
 * 1 KB CLUTs: every per-frame writer the TEXPROV survey found writes one) are always compared, only REF'd PATH2 data
 * qualify (a packet's inline data are rewritten by the game's stores), and a found mismatch makes the key volatile.
 * The host checker (--texgen 2) compares every upload the stamps call equal and reports the ones that differ.
 */
#ifndef FF12_TEXGEN_H
#define FF12_TEXGEN_H

#include <stdint.h>

#define TG_SHIFT 10                                /* 1 KB blocks */
#define TG_NBLK (32u << (20 - TG_SHIFT))           /* 32 MB of EE memory: 32768 blocks */
#define TG_A_REF 0x100u                            /* (Vita ring 1: a data record's `a` = channel | this when REF'd) */

extern int ff12_texgen;                            /* --texgen N: 0 off, 1 on, 2 host check (every skip compared) */
extern int ff12_texgen_min;                        /* --texgenmin N: uploads of N bytes or less always compared (1024) */
extern int ff12_texgen_verify;                     /* --texgenverify N: every Nth skip compared anyway (0 never; 64) */
int ff12_texgen_on(void);                          /* the effective mode (0 / 1 / 2); installs the core hook */

extern uint32_t ff12_tg_blk[TG_NBLK];              /* the stamp of each block's last write */
extern volatile uint32_t ff12_tg_floor;            /* a write of all of memory (ff12_tg_wrote_all) */
extern uint32_t ff12_tg_rseq;                      /* the VIF1 side: the read stamp of the data being run (0 unknown) */
extern uint64_t ff12_tg_st[24];                    /* stats (ff12_intake_stats) */

static inline uint32_t ff12_tg_now(void)           /* the game thread: the stamp of data read now */
{
    extern uint64_t hle_frame;
    return (uint32_t)hle_frame + 2u;
}
void ff12_tg_wrote(uint32_t pa, uint32_t n);       /* EE [pa, pa + n) written (any thread; the game's vblank count) */
void ff12_tg_wrote_all(void);                      /* all of EE memory written (a writer whose range is not known) */
/* 1: no block of EE [pa, pa + n) was written at a stamp >= m */
static inline int ff12_tg_unwritten(uint32_t pa, uint32_t n, uint32_t m)
{
    if (!m || ff12_tg_floor >= m) return 0;
    uint32_t b = pa >> TG_SHIFT, e = (pa + n - 1) >> TG_SHIFT;
    if (e >= TG_NBLK) return 0;
    uint32_t x = 0;
    for (; b <= e; b++) x |= ff12_tg_blk[b] >= m;  /* (no early exit: the loads issue back to back) */
    return !x;
}

#endif
