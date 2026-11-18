/* ff12_intake.h - --intake N: the content hash of each host -> local transfer (texture / CLUT upload) made on the
 * producer side of the GS intake (the VIF1 thread with --gsthread 2; inline before gs_gif without threads), so that the
 * GS thread gets it for free (ff12_intake.c). */
#ifndef FF12_INTAKE_H
#define FF12_INTAKE_H

#include <stddef.h>
#include <stdint.h>

extern int ff12_intake;                            /* --intake N (host FF12_INTAKE=N); 0 off (default) */
extern int ff12_intake_mb;                         /* --intakemb N: the --intake 2/3 cache's budget (MB, default 16) */
extern int ff12_intake_min;                        /* --intakemin N: uploads under N bytes left to the GS side (0) */
extern int ff12_intake_paths;                      /* --intakepaths M: bit 2 PATH2, bit 3 PATH3 (default 12) */
int ff12_intake_on(void);                          /* 0 off, 1 hash on the producer side, 2 also reused when unchanged,
                                                      3 as 2 with the uploads that are not reused left to the GS side */

/* the producer side: a GIF stream of nq quadwords on PATH `path` (2 DIRECT, 3 GIF DMA), before it goes to the GS;
   src: where its first quadword came from (EE memory, a key only; NULL unknown) */
void ff12_intake_scan(int path, const uint8_t *d, uint32_t nq, const uint8_t *src);
int ff12_intake_idle(int path);                    /* (--direct0) the producer's walk of that path is between packets */

/* the GS side: the hash of transfer number `ord` of PATH `path` (its TRXDIR writes counted from 1) if the producer made
   it for exactly this destination and length; 1 = *H set */
int ff12_intake_take(int path, uint32_t ord, uint64_t bb, uint64_t pos, uint64_t rg, size_t len, uint64_t *H);

/* the upload hash (as texpool_image's): FNV-1a 64 by 8-byte words with a fold, then the tail bytes */
#define FF12_IMG_H0 0xCBF29CE484222325ull
static inline uint64_t ff12_img_hash_words(uint64_t H, const uint8_t *p, size_t nwords)
{
    for (size_t i = 0; i < nwords; i++) {
        uint64_t v;
        __builtin_memcpy(&v, p + 8 * i, 8);
        H = (H ^ v) * 0x100000001B3ull;
        H ^= H >> 31;
    }
    return H;
}
static inline uint64_t ff12_img_hash_tail(uint64_t H, const uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++) H = (H ^ p[i]) * 0x100000001B3ull;
    return H;
}
static inline uint64_t ff12_img_hash(const uint8_t *p, size_t len)
{
    return ff12_img_hash_tail(ff12_img_hash_words(FF12_IMG_H0, p, len / 8), p + (len & ~(size_t)7), len & 7);
}

/* --texmgr N (host FF12_TEXMGR=N; default 0): uploads identified by their EE source (texture manager, TEXMGR step 2).
   1: the EE source of DIRECT data begun by a DMA tag's VIF code is the EE address on the Vita's graphics threads too
      (before, the ring copy's address: every --intake 2 key was new, no PATH2 upload ever hit);
   2: as 1, and the IMAGE data of an upload whose bytes the --intake 2 cache holds (every byte compared equal) is not
      copied on: the GS side reads the cache's copy by reference (no ring copy, no capture copy; the pending transfer
      keeps the copy). Exact: the GS side gets the same bytes. Needs --intake 2 or 3. */
extern int ff12_texmgr;
int ff12_texmgr_on(void);
/* a reference-counted copy of an upload's data (the --intake 2/3 cache's entries; immutable while shared: the
   producer rewrites an entry's copy in place only when it is the only holder, else it takes a new one) */
typedef struct TmBuf { volatile int refs; uint32_t len; uint32_t pad[2]; uint8_t data[]; } TmBuf;
void ff12_tm_ref(TmBuf *b);
void ff12_tm_unref(TmBuf *b);
/* the IMAGE runs of the last ff12_intake_scan call that equal a cached copy: quadwords [q0, q0 + nq) of its data are
   buf->data[off .. off + 16 nq) (each holds a reference for the caller to pass on or drop) */
typedef struct { uint32_t q0, nq, off; TmBuf *buf; } TmSeg;
int ff12_intake_segs(const TmSeg **s);
extern uint64_t ff12_tm_st[8];                     /* producer: references, their bytes, copies on write, copies made,
                                                      check mismatches; GS side: captures by reference, their bytes,
                                                      captures copied while a reference was read */
extern volatile int ff12_tm_live;                  /* copies alive */
/* the GS side: a GIF stream whose data are a cached copy's (gs_gif, the capture by reference); drops the reference */
void gs_gif_ref(int path, TmBuf *b, uint32_t off, uint32_t nq);

/* batch 3 lane F (P4, debug): counters, reported over the --b3fwin window by ff12_gs.c (count / bytes pairs); the ASK ones
   are the VIF1 side's (ff12_intake_scan: the IMAGE runs, by why they were or were not passed by reference) */
enum {
    B3C_CAP_REF, B3C_CAP_REF_B,      /* captures: by reference (--texmgr 2) */
    B3C_CAP_USK, B3C_CAP_USK_B,      /* ... copied, whole in one call: skipped (--upskip) */
    B3C_CAP_NOW, B3C_CAP_NOW_B,      /* ... taken now (not pending) */
    B3C_CAP_DEF, B3C_CAP_DEF_B,      /* ... pending (lazy) */
    B3C_CAP_B2T, B3C_CAP_B2T_B,      /* ... --b2tex deferred */
    B3C_CAP_PCS, B3C_CAP_PCS_B,      /* ... in pieces (several calls) */
    B3C_CAP_BOR, B3C_CAP_BOR_B,      /* F1: borrowed (of USK + NOW) */
    B3C_ASK_GOT, B3C_ASK_GOT_B,      /* IMAGE runs: passed by reference */
    B3C_ASK_NO, B3C_ASK_NO_B,         /* ... asked, no reference (not cached / not equal) */
    B3C_ASK_SMALL, B3C_ASK_SMALL_B,   /* ... not asked: under TM_MIN */
    B3C_ASK_FULL, B3C_ASK_FULL_B,   /* ... not asked: the call's segments full */
    B3C_ASK_OFF, B3C_ASK_OFF_B,      /* ... not asked: --texmgr < 2 / not ready */
    B3C_SIG_HIT,                     /* sig_ver: the same pending transfer again */
    B3C_SIG_EQ, B3C_SIG_EQ_B, B3C_SIG_DIF, B3C_SIG_DIF_B, B3C_SIG_NEW, B3C_SIG_NEW_B,   /* compared equal / differ / new */
    B3C_SIG_REF, B3C_SIG_REF_B,                        /* ... of the compares: by-reference transfers */
    B3C_SIG_PTR, B3C_SIG_PTR_B,                        /* F3: compares left out (the same copy and offset) */
    B3C_USK_FIN, B3C_USK_INV, B3C_USK_ONE, B3C_USK_BAD,   /* usk_finish: calls, invariant held, F2 one check, (2) disagree */
    B3C_PEND_ADD, B3C_PEND_REM, B3C_PEND_SLAB,         /* pend_add, pend_remove, F4 slab takes */
    B3C_OWE_CALL, B3C_OWE_MEMO,                        /* ui_owe_hit calls, F5 answers kept */
    B3C_TRX,                                           /* host -> local TRXDIRs */
    B3C_NO_OFF, B3C_NO_OFF_B, B3C_NO_NOE, B3C_NO_NOE_B, B3C_NO_DIFF, B3C_NO_DIFF_B, B3C_NO_PART, B3C_NO_PART_B,
    B3C_NO_BOFF, B3C_NO_BOFF_B,                        /* asked / none by why: no transfer on, no equal copy (new,
                                                          not found), differs, the run not all of the transfer's rest,
                                                          backed off */
    B3C_N
};
extern uint64_t ff12_b3c[B3C_N];
extern long long ff12_b3fwin;
#define B3C_ADD(i, n) do { if (__builtin_expect(ff12_b3fwin >= 0, 0)) ff12_b3c[i] += (uint64_t)(n); } while (0)
#define B3C_PAIR(i, b) do { if (__builtin_expect(ff12_b3fwin >= 0, 0)) { ff12_b3c[i]++; ff12_b3c[(i) + 1] += (uint64_t)(b); } } while (0)

/* --vif1fast (V1F_CHK, ff12_v1f.h): the game's thread, handing on a DMA transfer's data (bytes: what the VIF1 side will
   read; key: their EE address), gets the chunk's content serial (0: none; ff12_intake.c); the VIF1 side names the
   chunk whose data it is reading (ser 0: none) */
uint32_t ff12_chunk_note(const uint8_t *key, const uint8_t *bytes, uint32_t n);
void ff12_chunk_cur(uint32_t ser, const uint8_t *base, uint32_t n);
uint32_t ff12_chunk_at(const uint8_t *p, uint32_t n, uint32_t *off);   /* the current chunk's serial if it holds
                                                      [p, p + n) (*off: p's offset in it); 0: none / not all in it */
extern int ff12_v1f_chunk_mb;                      /* --vif1chunkmb N: the chunks' copies, MB (default 8) */

/* stats (the log line: ff12_intake_log, every 50 vblanks with FF12_INTAKE_LOG) */
extern uint64_t ff12_in_gif[4], ff12_in_img[4];    /* GS side: GIF bytes by PATH, of which IMAGE data */
extern uint64_t ff12_in_trx[6];                    /* GS side: host->local transfers, captured bytes, hashed on the GS
                                                      side (bytes), hints taken, hints missing, check mismatches */
void ff12_intake_log(void);
void ff12_intake_stats(void);
int ff12_icount_begin(int k);                      /* host debug FF12_INTAKE_ICOUNT=1 (k 0 producer, 1 GS-side hash) */
void ff12_icount_end(int k);                      /* the producer's counters in the stats block (host and Vita) */

#endif
