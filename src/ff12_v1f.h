/* ff12_v1f.h - --vif1fast N (default 0; host FF12_VIF1FAST=N): cheaper data paths on the VIF1 thread, all exact (the same
 * GS traffic, records and frames as without; pack_main.c ff12_v1f_init). 1 = every part below; --vif1fastmask M (host
 * FF12_VIF1FAST_MASK=M) picks parts for an A/B:
 *   V1F_PF     1  the VIF1 thread's input (the game's ring records) prefetched ahead of the parse: VIF codes, UNPACK and
 *                 DIRECT data come from memory the game's core wrote MBs earlier (cold on the Vita)
 *   V1F_B2W    2  the B2 register shadow walks GIF loops by their tags: a PACKED / REGLIST loop that can write no
 *                 shadowed register is passed over whole (its vertex kicks one barrier event), DIRECT and PATH1
 *   V1F_B2R    4  a B2 batch record is written straight into the GS ring, not built in a buffer and copied there
 *                 (Vita: the host has no GS ring)
 *   V1F_B2K    8  a render mode 1 call whose PRIM and shadowed registers are the last call's (the same batch) reuses
 *                 that call's keys and XYOFFSET / Z scale: only the program's uniforms are compared
 *   V1F_CHK   16  (--intake 2/3) the game's thread compares each DMA chunk of 1 KB or more it hands on with the last one
 *                 sent from that address (its own copy, --vif1chunkmb N MB, default 8) and names its content; an upload
 *                 re-sent as the same bytes of the same content needs no compare on the VIF1 thread (ff12_intake.c)
 *   V1F_UNPK  32  UNPACK's masked and skipping-write forms (MODE 0) by 16-byte masks per write cycle row, not per
 *                 field (ff12_vif1.c up_blend; host FF12_UNPACKCHK=1 checks every call against the old form) */
#ifndef FF12_V1F_H
#define FF12_V1F_H

enum { V1F_PF = 1, V1F_B2W = 2, V1F_B2R = 4, V1F_B2K = 8, V1F_CHK = 16, V1F_UNPK = 32, V1F_ALL = 63 };
extern int ff12_vif1fast;                          /* --vif1fast N (pack_main.c); -1: host FF12_VIF1FAST */
extern int ff12_vif1fast_mask;                     /* --vif1fastmask M; -1: host FF12_VIF1FAST_MASK, else every part */
extern int ff12_v1f_m;                             /* the parts on (-1: not read yet) */
int ff12_v1f_init(void);
static inline int ff12_v1f(int part) { int m = ff12_v1f_m; if (m < 0) m = ff12_v1f_init(); return m & part; }

/* prefetch for reading: the lines of [p, p + n) (ARM PLD; elsewhere the compiler's builtin) */
static inline void ff12_pf_range(const void *p, unsigned n)
{
    const char *c = (const char *)p;
    for (unsigned k = 0; k < n; k += 32) __builtin_prefetch(c + k);
}

#endif
