/* ff12_gfxq.c - the graphics threads (--gsthread 1 / 2): the GS's work on cores of its own.
 *
 * The game's thread copies each VIF1 / GIF DMA transfer (hle_pack_gfx, channels 1 and 2) into a ring and goes on.
 * --gsthread 1: a thread on core 1 takes the transfers in order and does what hle_pack_gfx did with them (ff12_gfx_do)
 * and the screen's present. --gsthread 2: that thread (VIF1 / VU1) hands the GS's intake on - GIF packets (PATH1 kicks
 * copied out of VU1 memory, DIRECT, PATH3), native vertex batches, the per-vblank stats, the presents - through a second
 * ring to a thread on core 2 (the GS translation, the GPU back-end, the present).
 * The present: the vblank that presents queues a record with the display registers as they are then, and the thread
 * that draws presents when it reaches it (the platform's present function, called back). Nothing flows back to the
 * game: its DMA completes at once as before and the VIF / GIF status reads idle. VIF0 (VU0 micro programs and data,
 * used by the game's own code) stays on the game's thread.
 * Back-pressure: a producer waits when its ring is full; the game waits when it is GQ_AHEAD presents ahead.
 * Rings hold records of 64-byte units: a header (kind, a, bytes of data, the vblank, b), then the data.
 * --gfxbatch 1: small transfers and GS records travel packed in batch records (R_BATCH: items of a 32-byte header and
 * their data, up to B_CAP bytes) - one ring record, one wake-up check and one pair of clock reads for many DMA tags,
 * PATH1 kicks or native strips. A batch is published when full, before any record sent alone, at a present, when
 * the VIF1 thread runs out of work, and at the end. */
#include <stdlib.h>
#include <malloc.h>
#include <string.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_gs.h"
#include "ff12_gpu_be.h"
#include "ff12_gz.h"
void ff12_gpu_c3gt(uint32_t a);                     /* (ff12_gpu.c: --c3gt markers, R_C3GT) */
#include "ff12_b2.h"
#include "ff12_intake.h"
#include "ff12_v1p.h"
#include "ff12_gsp.h"
#include "ff12_fxp.h"
#include "ff12_eep.h"
#include "ff12_cenv.h"
#include "ff12_texgen.h"
#include "ff12_dmaimg.h"
#include "ff12_prod.h"
#include "ff12_loudfb.h"
#include "ff12_e4rec.h"
#include "ff12_defaults.h"

#define Q_BYTES (8u << 20)                         /* a ring's bytes (the game's ring: --gfxqkb). heap 2026-11-01: was 16 MB
                                                      each (32 MB of the newlib heap); device V1MEM peaks in flight 4.1 MB
                                                      (ring 1) / 4.3 MB (ring 2) on goldens 2-5 with GQ_AHEAD 2 */
#define Q_CHUNK (256u << 10)                       /* data bytes per record at most */
extern int ff12_gq_ahead;                          /* --gqahead N (pack_main.c; default 2) */
#define GQ_AHEAD ff12_gq_ahead                     /* presents the game may queue before it waits */
enum { R_WRAP, R_DATA, R_TAG, R_PRESENT, R_GIF, R_PATH1, R_NVS, R_FRAME, R_NVS2, R_BATCH, R_GIFREF, R_B2, R_STORE, R_CENV,
       R_CENV2, R_E4, R_SWEEP, R_SWEEP1, R_DREF, R_DCHK, R_P1C, R_UIN, R_UIS, R_UIP, R_PREC, R_M30, R_C3GT };
/* R_C3GT (ring 1 -> ring 2, --c3gt, lane LMASK3): a = a shadow-call marker for ff12_gpu_c3gt (C3GT_BEGIN / C3GT_KEEP | size) */
/* R_M30 (ring 1 -> ring 2, --menu30): a = 1 the next records are an undrawn menu frame's (the GS side drops their draws, keeps
   their state and uploads: ff12_m30_gs), 0 drawn again (pack_main.c ff12_m30_check) */
/* R_PREC (ring 1, --prec): the particle flush's sprite packets as an E4 record (ff12_prec.c), for the VIF1 side in DMA order */
/* R_UIP (ring 2, --uinat2 bit 2): a UI-family packet pre-walked (ff12_gs.c gs_uip_build; a: gs_hud << 1) for gs_uip_rec */
/* R_UIS (ring 2, --uinat2 bit 0): a native sprite batch's record (ff12_gs.h GsUisHdr; a: gs_hud << 1) for gs_uis_rec */
/* R_UIN (ring 1, --uinat): the 2D module's native items (ff12_uinat.c), for the VIF1 side in DMA order */
/* R_P1C (ring 2, --ring2): a PATH1 packet with its vertex-triple tags compact (ff12_gs.c gs_p1c_pack) */
/* R_DREF (ring 1, --dmaimg): a data transfer by reference - b the data's EE address, then 16 bytes {bytes, serial};
   R_DCHK: the same with the copy after those 16 bytes (--dmaimg 2 / --dmaimgverify: compared with EE memory, the copy
   run) */
/* R_SWEEP1 (ring 1, --sweepfast 4): a light-mask sweep run from the game's thread, compact (ff12_gfxq_sweep1) */
/* R_SWEEP (ring 2, --sweepq): a DIRECT run of light-mask sweep copies, compact - the first packet (112 bytes), then each
   copy's BITBLTBUF and TRXPOS (16 bytes; ff12_gs.c gs_gif_sweep) */
/* R_E4 (ring 2, --e4rec): an E4 record (ff12_e4rec.h) for the GS side */
/* R_CENV (ring 1, --cenv): a CenvRec from the game's thread (ff12_cenv.h), for the VIF1 side in DMA order;
   R_CENV2 (ring 2): a CenvGsDef (a cached mesh defined, or all dropped) for the GS side */
/* R_STORE: sceGsExecStoreImage (StoreReq): GS memory -> EE memory on the thread that does the GS work, after all the
   records before it; the game waits for it (ff12_gfxq_store) */
/* R_GIFREF (--texmgr 2): GIF data of PATH a by reference - a TmBuf *, the offset and quadwords (GifRef), the
   reference passed on with the record (the GS side drops it) */
typedef struct { uint64_t buf; uint32_t off, nq; } GifRef;
#define PINK_A 0x200u                              /* (--pinkfb) a ring-1 data / tag record's `a`: in a marked DMA chain */
#define GSRC() ((uint32_t)ff12_gsp_src | (uint32_t)(ff12_prod_v & 0x7Fu) << 16 | (uint32_t)(ff12_fxp_v & 15u) << 23 | (ff12_pink_v ? 0x80000000u : 0u))   /* ring 2's
                                                      pad: --gsprog's tag, (rthreads, --rtprof) the VIF1 side's producer
                                                      in bits 16-22, --pinkfb's bit 31 */
typedef struct { uint32_t kind, a, nb, pad; uint64_t frame, b; uint8_t fill[32]; } Rec;   /* 64 bytes */

extern int ff12_gfxq_on;                           /* --gsthread (pack_main.c) */
void ff12_gfx_do(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n, uint64_t frame);
extern uint64_t ff12_disp_snap[5];                 /* PMODE, DISPFB1, DISPLAY1, DISPFB2, DISPLAY2 for the present */
extern int ff12_disp_snap_on;

static inline void mb(void) { __sync_synchronize(); }
#ifndef cpu_yield
#define cpu_yield() __asm__ volatile("yield")
#endif

/* ------------------------------------------------------------------ a ring: one producer, one consumer */
/* R3 (batch 4, a build variant: FF12_QSPLIT 1, default 0 = the layout below): the producer's fields (head, prod_sleep and
   the producer's counters) and the consumer's (tail, cons_sleep) on lines of their own, apart from the read-only ones
   (buf, size, sems) - no line is written by both threads and head / tail are not read-shared with the counters */
#ifndef FF12_QSPLIT
#define FF12_QSPLIT 0
#endif
#if FF12_QSPLIT
typedef struct {
    uint8_t *buf;
    uint32_t size;                                 /* a power of two */
    SceUID sem_data, sem_space;
    volatile uint32_t head __attribute__((aligned(64)));   /* bytes written, modulo 2^32 (size divides it) */
    volatile int prod_sleep;
    uint64_t waits, wait_us, bytes, recs;          /* the producer's waits for room; what went through */
    volatile uint64_t wait_all;                    /* the producer's waits for room, never reset (us; --gsprog) */
    volatile uint32_t tail __attribute__((aligned(64)));   /* bytes taken */
    volatile int cons_sleep;
} __attribute__((aligned(64))) Q;
#else
typedef struct {
    uint8_t *buf;
    uint32_t size;                                 /* a power of two */
    volatile uint32_t head, tail;                  /* bytes written / taken, modulo 2^32 (size divides it) */
    volatile int cons_sleep, prod_sleep;
    SceUID sem_data, sem_space;
    uint64_t waits, wait_us, bytes, recs;          /* the producer's waits for room; what went through */
    volatile uint64_t wait_all;                    /* the producer's waits for room, never reset (us; --gsprog) */
} Q;
#endif
static Q q1, q2;                                   /* the game -> the VIF1 thread; the VIF1 thread -> the GS thread */
static volatile int q_stop;

static int q_init(Q *q, const char *name, uint32_t size)
{
    q->size = size;
    q->buf = memalign(64, size);
    q->sem_data = sceKernelCreateSema(name, 0, 0, 1, NULL);
    q->sem_space = sceKernelCreateSema(name, 0, 0, 1, NULL);
    return q->buf && q->sem_data >= 0 && q->sem_space >= 0;
}
static int q_room(const Q *q, uint32_t need) { return q->size - (q->head - q->tail) >= need; }
/* --prefcen 1 (lane PREF census, ff12_pref.c; DEBUG): the VIF1 thread's state for the game thread's rescue waits, its lag
   behind the flush's by-reference records, the rescue split */
extern int ff12_prefcen;
static volatile uint8_t pc_v1r2, pc_v1dref;        /* the VIF1 thread: in a ring-2 room wait / inside run_dref */
static uint64_t pc_v1lag[41], pc_v1resc;           /* (VIF1 thread) flush records run: lag in quarter vblanks; of them from a rescue copy */
static uint64_t pc_st[2][24];                      /* (game thread) [0] deadline, [1] writers: see ff12_pref_log */
static void q_wait_room(Q *q, uint32_t need)
{
    if (q_room(q, need)) return;
    int vp = ff12_v1p_act && q == &q2 ? ff12_v1p_enter(V1P_RINGWAIT) : -1;   /* (--vif1prof: the VIF1 thread's waits) */
    if (ff12_prefcen && q == &q2) pc_v1r2 = 1;
    SceUInt64 t0 = sceKernelGetProcessTimeWide();
    q->waits++;
    if (q == &q1) ff12_eep_wait = EEP_W_RING1;    /* (--eeprof) */
    for (;;) {
        q->prod_sleep = 1;
        mb();
        if (q_room(q, need)) { q->prod_sleep = 0; break; }
        sceKernelWaitSema(q->sem_space, 1, NULL);
        if (q_room(q, need)) break;
    }
    uint64_t dt = (uint64_t)(sceKernelGetProcessTimeWide() - t0);
    q->wait_us += dt;
    q->wait_all += dt;
    if (q == &q1) ff12_eep_wait = 0;
    if (q == &q2) pc_v1r2 = 0;
    if (vp >= 0) ff12_v1p_leave(vp);
}
FF12_HOT static void q_wake(Q *q)
{
    mb();
    if (q->cons_sleep) {
        if (q != &q1) { sceKernelSignalSema(q->sem_data, 1); return; }   /* (ring 2: the VIF1 thread's) */
        uint8_t s = ff12_eep_sub;                  /* (--eeprof: the game's wake-up system call) */
        ff12_eep_sub = EEP_S_QWAIT;
        sceKernelSignalSema(q->sem_data, 1);
        ff12_eep_sub = s;
    }
}
/* room for a record of `bytes` (header included, a multiple of 64) at the head, contiguous */
FF12_HOT static Rec *q_reserve(Q *q, uint32_t bytes)
{
    uint32_t to_end = q->size - q->head % q->size;
    if (to_end < bytes) {                          /* the rest of the ring is skipped */
        q_wait_room(q, to_end);
        ((Rec *)(q->buf + q->head % q->size))->kind = R_WRAP;
        mb();
        q->head += to_end;
        q_wake(q);
    }
    q_wait_room(q, bytes);
    return (Rec *)(q->buf + q->head % q->size);
}
FF12_HOT static void q_publish(Q *q, uint32_t bytes)
{
    mb();
    q->head += bytes;
    q_wake(q);
    q->bytes += bytes;
    q->recs++;
}
static uint32_t rec_bytes(uint32_t nb) { return (64 + nb + 63) & ~63u; }

/* --gfxbatch: a batch being filled at the ring's head (reserved, not published: nothing else may be reserved on that
   ring until it is published - every lone record's writer publishes it first) */
#define B_CAP (64u << 10)
typedef struct { uint32_t kind, a, nb, pad; uint64_t b, frame; } Item;   /* 32 bytes, then the data, 16-aligned */
typedef struct { Rec *r; uint32_t used, pfto; } Bat;   /* (pfto: --ringpldw / --r1pldw, prepared up to this offset) */
static Bat b1, b2;                                 /* the game's (ring 1), the VIF1 thread's (ring 2) */
/* --p1cbulk 4 (batch 11 PK1b, ff12_gsq_path1 below): the open ring-2 batch's last R_P1C item, grown by the next packets */
#define P1C_MULTI 16u
#define P1C_MCAP 8192u
static struct { Rec *r; Item *it; uint32_t end; } p1m;
static uint64_t p1m_st[2];                         /* packets appended, items made */
extern int ff12_gfxq_batch;                        /* --gfxbatch (pack_main.c) */
static uint64_t bat_recs, bat_items;               /* (ring 1 and 2 together, for the log) */
static uint32_t item_bytes(uint32_t nb) { return (uint32_t)((sizeof(Item) + nb + 15) & ~15u); }
/* --gspf 1 (shadow2; default 1; changes no output): the GS thread asks for the next record / batch item's first bytes
   (n, at most 256: PLD, 32-byte lines) before it works on the current one - the ring is written by the VIF1 thread on
   another core, usually more than the caches hold ahead of the GS thread, so each record's first touch was a memory
   read the thread waited for */
int ff12_gspf = FF12_DEF_GSPF;
int ff12_gspf4 = FF12_DEF_GSPF4;                                    /* --gspf4 N (R4, batch 4, Vita default 1536 since batch 4): the GS thread's rolling prefetch cursor through a batch, N bytes ahead of the item (1024-2048) */
static inline void pf_ahead(const void *p, uint32_t n)
{
    const char *c = (const char *)p;
    if (n > 256u) n = 256u;
    for (uint32_t o = 0; o < n; o += 32) __builtin_prefetch(c + o);
}
/* --uinring 1 (batch 3 H4, ff12_uinat.c): the UI records written straight into an R_UIN item of ring 1's open batch
   (uin_it, uin_used bytes so far) instead of rec_buf then a copy. While it is open it is the batch's last item: every
   other ring-1 writer closes it first (bat_item / bat_flush below), counted - none is expected (the UI code flushes its
   items before any other transfer) */
static Item *uin_it;
static uint32_t uin_used;
int ff12_gfxq_uin_live;                            /* (ff12_uinat.c: an item is open) */
static uint64_t uin_st[4];                         /* items, bytes, closed by another writer */
static void uin_end_(int other)
{
    if (!uin_it) return;
    const uint32_t cap = uin_it->nb;
    b1.used -= item_bytes(cap) - item_bytes(uin_used);
    uin_it->nb = uin_used;
    uin_it->frame = hle_frame;                     /* (as the copy's record: the vblank and producer at its flush) */
    uin_it->a = (uint32_t)ff12_prod_g << 16;
    uin_st[0]++; uin_st[1] += uin_used; uin_st[2] += (uint64_t)other;
    uin_it = NULL;
    ff12_gfxq_uin_live = 0;
}
static Item *prec_it;                              /* (--prec: the open R_PREC item, as uin_it) */
static uint32_t prec_used;
static void prec_end_(void)
{
    if (!prec_it) return;
    b1.used -= item_bytes(prec_it->nb) - item_bytes(prec_used);
    prec_it->nb = prec_used;
    prec_it->frame = hle_frame;
    prec_it = NULL;
}
static void bat_flush(Q *q, Bat *bt)
{
    if (__builtin_expect(uin_it != NULL, 0) && bt == &b1) uin_end_(1);
    if (__builtin_expect(prec_it != NULL, 0) && bt == &b1) prec_end_();
    if (!bt->r) return;
    bt->r->kind = R_BATCH;
    bt->r->a = 0;
    bt->r->nb = bt->used;
    bt->r->b = 0;
    bt->r->frame = 0;
    q_publish(q, rec_bytes(bt->used));
    bt->r = NULL;
    bt->used = 0;
    bat_recs++;
    if (bt == &b2) p1m.it = NULL;                  /* (--p1cbulk 4: no item to grow in the next batch) */
}
/* an item's data space in the open batch (one opened if none); NULL: batches off or the item too large - it goes
   alone (the open batch published first) */
FF12_HOT static uint8_t *bat_item(Q *q, Bat *bt, uint32_t kind, uint32_t a, uint32_t nb, uint64_t b, uint64_t frame)
{
    if (__builtin_expect(uin_it != NULL, 0) && bt == &b1) uin_end_(1);
    if (__builtin_expect(prec_it != NULL, 0) && bt == &b1) prec_end_();
    uint32_t ib = item_bytes(nb);
    if (!ff12_gfxq_batch || ib > B_CAP / 4) { bat_flush(q, bt); return NULL; }
    if (bt->r && bt->used + ib > B_CAP) bat_flush(q, bt);
    if (!bt->r) { bt->r = q_reserve(q, rec_bytes(B_CAP)); bt->used = 0; bt->pfto = 0; }
    Item *it = (Item *)((uint8_t *)(bt->r + 1) + bt->used);
    {                                              /* --ringpldw / --r1pldw (B4): the lines up to N bytes past this item
                                                      prepared for writing (the batch's own room: nothing reads it yet) */
        const uint32_t pn = bt == &b2 ? (uint32_t)ff12_ringpldw : (uint32_t)ff12_r1pldw;
        if (pn) {
            uint32_t to = bt->used + ib + pn, from = bt->pfto > bt->used ? bt->pfto : bt->used & ~31u;
            if (to > B_CAP) to = B_CAP;
            const uint8_t *base = (const uint8_t *)(bt->r + 1);
            for (uint32_t o = from; o < to; o += 32) ff12_pldw(base + o);
            if (to > bt->pfto) bt->pfto = to;
        }
    }
    it->kind = kind; it->a = a; it->nb = nb; it->b = b; it->frame = frame;
    it->pad = q == &q2 ? GSRC() : 0;         /* (ring 2: --gsprog's source tag; ring 1: --vif1fast's note) */
    bt->used += ib;
    bat_items++;
    return (uint8_t *)(it + 1);
}
/* the consumer: the next record (NULL: stopped and empty); q_done after it */
FF12_HOT static const Rec *q_next(Q *q)
{
    for (;;) {
        uint32_t t = q->tail;
        if (q->head == t) {
            extern int ff12_gfxq_spin;             /* --gfxspin: the VIF1 thread spins longer before it sleeps */
            extern int ff12_gfxq_spin2;            /* --gfxspin2 N (C5, ff12_gs.c's switches): the GS thread's (ring 2) */
            int nspin = q == &q1 ? ff12_gfxq_spin : ff12_gfxq_spin2 > 0 ? ff12_gfxq_spin2 : 2000;
            for (int spin = 0; spin < nspin && q->head == t; spin++) cpu_yield();
            if (q->head == t) {
                if (q_stop) return NULL;
                q->cons_sleep = 1;
                mb();
                if (q->head == t && !q_stop) sceKernelWaitSema(q->sem_data, 1, NULL);
                q->cons_sleep = 0;
                continue;
            }
        }
        mb();                                      /* the record's bytes after its head */
        const Rec *r = (const Rec *)(q->buf + t % q->size);
        if (r->kind == R_WRAP) {
            mb();
            q->tail = t + (q->size - t % q->size);
            mb();
            if (q->prod_sleep) { q->prod_sleep = 0; sceKernelSignalSema(q->sem_space, 1); }
            continue;
        }
        return r;
    }
}
FF12_HOT static void q_done(Q *q, const Rec *r)
{
    uint32_t len = rec_bytes(r->nb);
    mb();                                          /* done with the bytes before the tail moves */
    q->tail += len;
    mb();
    if (q->prod_sleep) { q->prod_sleep = 0; sceKernelSignalSema(q->sem_space, 1); }
}

/* --dmaimg: a transfer by reference (R_DREF) or by reference and copy (R_DCHK) run on the VIF1 thread; its serial
   published as done after it */
static void run_dref(uint32_t kind, uint32_t a, uint64_t b, uint64_t frame, const uint8_t *d, uint32_t pad)
{
    if (ff12_prefcen) pc_v1dref = 1;
    uint32_t hdr[4];
    memcpy(hdr, d, 16);
    const uint8_t *ee = (const uint8_t *)(uintptr_t)b, *src = ee, *cmp = ee;
    if (ff12_dmaimg_res) {                         /* --dmaimgres: taken (0 -> 1), or the game thread's copy (3) */
        uint32_t *st = (uint32_t *)(uintptr_t)d + 2, v = 0;
        if (!__atomic_compare_exchange_n(st, &v, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            while (v != 3u) { cpu_yield(); v = __atomic_load_n(st, __ATOMIC_ACQUIRE); }   /* (2: being copied) */
            src = cmp = (const uint8_t *)(uintptr_t)((const uint32_t *)(const void *)d)[3];
        }
    }
    if (kind == R_DCHK) { src = d + 16; ff12_di_check(src, cmp, hdr[0], (uint32_t)frame); }   /* (rescued: compared with
                                                      EE memory as it was at the rescue) */
    {   /* (stats: how many vblanks behind the game this runs) */
        uint32_t lag = (uint32_t)hle_frame - (uint32_t)frame;
        ff12_di_st[lag == 0 ? 10 : lag == 1 ? 11 : lag == 2 ? 12 : lag <= 4 ? 13 : lag <= 8 ? 14 : lag <= 16 ? 15 : 16]++;
        if (lag < 100000 && lag > ff12_di_st[17]) ff12_di_st[17] = lag;
    }
    extern ptrdiff_t ff12_gfx_src_delta;
    ff12_gfx_src_delta = (ptrdiff_t)((intptr_t)ee - (intptr_t)src);
    ff12_prod_v = (uint8_t)(a >> 16);              /* (census2: the producer) */
    ff12_tg_rseq = a & TG_A_REF ? (uint32_t)frame + 2u : 0;
    ff12_gfx_do((int)(a & 0xFF), NULL, src, hdr[0] / 16, frame);
    ff12_tg_rseq = 0;
    ff12_gfx_src_delta = 0;
    mb();                                          /* (the reads before the serial) */
    ff12_di_done = hdr[1];
    if (ff12_prefcen) {
        pc_v1dref = 0;
        if (pad & 1u) {                            /* (a flush record: guest cycles >> 6 at its hand-on) */
            const uint32_t lag = (uint32_t)(hle_vtime >> 6) - (pad & ~1u);
            uint32_t q = lag / (76800u / 4u); if (q > 40) q = 40;
            pc_v1lag[q]++;
            if (src != ee) pc_v1resc++;
        }
    }
}

/* ------------------------------------------------------------------ the threads */
static SceUID th_vif = -1, th_gs = -1;
static volatile int gq_presents;                   /* presents queued, not yet done */
static volatile int present_wait;
static SceUID sem_present = -1;
static void (*present_fn)(void);
static volatile uint64_t game_wait_present, game_wait_store;   /* the game's waits, never reset (us; --gsprog) */

/* --prlog N (batch 6 W0, a census): every N vblanks the presents' time by part, per present (us): the pack's parts
   (ff12_pr_us: B2 sync, c3, the display flush, display_rt, the pack's rest), the core's GXM present (the whole present
   less the pack's display_tex: scene ends, the display queue), and the slowest present's core part */
static uint64_t now_us(void);
static void pr_log(uint64_t all, uint64_t pack)
{
    extern int b6w_prlog;
    extern uint64_t ff12_pr_us[8];
    static uint64_t n, t_all, t_core, core_max, f0;
    uint64_t core = all > pack ? all - pack : 0;
    n++; t_all += all; t_core += core;
    if (core > core_max) core_max = core;
    if (!f0) f0 = hle_frame;
    if (hle_frame - f0 < (uint64_t)b6w_prlog) return;
    const uint64_t *p = ff12_pr_us;
    uint64_t rest = p[4] > p[0] + p[1] + p[2] + p[3] ? p[4] - p[0] - p[1] - p[2] - p[3] : 0;
    LOG("PRLOG f%llu-%llu: %llu presents, per present (us): all %llu = B2 sync %llu, c3 %llu, display flush %llu, display_rt %llu, "
        "pack rest %llu, core GXM %llu (slowest %llu); per vblank %.2f ms\n", (unsigned long long)f0, (unsigned long long)hle_frame,
        (unsigned long long)n, (unsigned long long)(t_all / n), (unsigned long long)(p[0] / n), (unsigned long long)(p[1] / n),
        (unsigned long long)(p[2] / n), (unsigned long long)(p[3] / n), (unsigned long long)(rest / n), (unsigned long long)(t_core / n),
        (unsigned long long)core_max, t_all / 1000.0 / (double)(hle_frame - f0));
    memset(ff12_pr_us, 0, sizeof ff12_pr_us);
    n = t_all = t_core = core_max = 0;
    f0 = hle_frame;
}
/* --pstl F0[:N] (lane PS census, debug, default off; changes no output): a timeline of N presents (default 256, at
   most 1024) from the first present the game queues at or after vblank F0 - per present the game's entry / slot-wait
   end / exit in hle_pack_present_async, the VIF1 thread's hand-on, the GS thread's present start / end (us), the game
   thread's run clock, presents queued, ring fills and the threads' cumulative idle / wait clocks - dumped as PSTL lines
   by the game thread once the GS thread has drawn the last one (work/present/PRESENT.md reads them).
   --psrh F[,F...] (debug): at the first present at or after each vblank F (at most 8) a hash of guest RAM, the
   scratchpad and virtual time (PSRH lines): equal across configurations = the game ran the same (the device in-step
   check for pipeline-depth switches) */
extern int ff12_pstl_f0, ff12_pstl_n, ff12_psrh_n;   /* (pack_main.c) */
extern long long ff12_psrh_at[8];
typedef struct { uint64_t g0, g1, g2, v, s0, s1, grun0, grun2, gsidle, vifidle, wpres, wring1, wstore, diw, dvb;
                 uint32_t frame, pq, q1f, q2f; } Pst;
static Pst *pst;
static volatile int pst_k0 = -1, pst_done;
static uint32_t pst_gseq, pst_vseq, pst_sseq;
static inline Pst *pst_at(uint32_t seq)
{
    const int k0 = pst_k0;
    if (__builtin_expect(k0 < 0, 1) || !pst) return NULL;
    const uint32_t i = seq - (uint32_t)k0;
    return i < (uint32_t)ff12_pstl_n ? &pst[i] : NULL;
}
static void pst_idle(Pst *pe);
static uint64_t pst_runclk(void)
{
    SceKernelThreadInfo ti;
    memset(&ti, 0, sizeof ti);
    ti.size = sizeof ti;
    return sceKernelGetThreadInfo(sceKernelGetThreadId(), &ti) >= 0 ? (uint64_t)ti.runClocks : 0;
}
static void do_present(const Rec *r)
{
    Pst *pe = pst_at(pst_sseq);
    if (__builtin_expect(pe != NULL, 0)) pe->s0 = sceKernelGetProcessTimeWide();
    extern int b6w_prlog;
    extern uint64_t ff12_pr_us[8];
    memcpy(ff12_disp_snap, r + 1, sizeof ff12_disp_snap);
    ff12_disp_snap_on = 1;
    if (__builtin_expect(b6w_prlog > 0, 0)) {
        uint64_t pk0 = ff12_pr_us[4], t0 = now_us();
        if (present_fn) present_fn();
        pr_log(now_us() - t0, ff12_pr_us[4] - pk0);
    } else if (present_fn) present_fn();
    ff12_disp_snap_on = 0;
    if (__builtin_expect(pe != NULL, 0)) {
        pe->s1 = sceKernelGetProcessTimeWide();
        pst_idle(pe);
        if (pe == &pst[ff12_pstl_n - 1]) { mb(); pst_done = 1; }
    }
    pst_sseq++;
    __sync_fetch_and_sub(&gq_presents, 1);
    mb();
    if (present_wait) { present_wait = 0; sceKernelSignalSema(sem_present, 1); }
}

/* each thread's time: waiting for records, and by the kind of record it worked on (us) */
enum { S_CH0, S_CH1, S_CH2, S_TAG, S_PRESENT, S_GIF0, S_GIF1, S_GIF2, S_GIF3, S_PATH1, S_NVS, S_FRAME, S_BATCH, S_B2,
       S_CENV, S_STORE, S_N };
/* (rthreads: "vblank stats" was every kind not listed - on the VIF1 thread mostly the lone --cenv / --nchar 3 NCOBJ
   records, character and env drawing, not statistics; they have rows of their own now) */
static const char *const s_name[S_N] = {"VIF0", "VIF1 data", "GIF data", "DMA tags", "present", "GIF -", "GIF PATH1",
                                        "GIF PATH2 (DIRECT)", "GIF PATH3", "PATH1 kicks", "native batches",
                                        "vblank block", "batches (--gfxbatch)", "B2 records", "cenv / NCOBJ records",
                                        "stores"};
/* --rtprof (rthreads, ff12_v1p.c's sampler): the record / batch item kind each thread works on now (RT_IDLE: waiting
   for its ring) - one store per record or item, kept without --rtprof */
#define RT_IDLE 31
/* --rtkind 0 (R2, batch 4; default 1 = as before; --rtprof forces 1): the three bytes below are adjacent and written per
   record / item by the VIF1 thread (core 1) and the GS thread (core 2): one line bouncing between the cores. Off: no
   stores (only the sampler reads them). One predicted branch per store. */
int ff12_rtkind = FF12_DEF_RTKIND;   /* (Vita default 0 since batch 4) */
#define RT_SET(v, x) do { if (__builtin_expect(ff12_rtkind, 1)) (v) = (x); } while (0)
volatile uint8_t ff12_rt_v1_kind = RT_IDLE, ff12_rt_gs_kind = RT_IDLE, ff12_rt_gs_prod;   /* (and the GS side's
                                                      record's producer, ring 2's pad bits 16-22) */
const char *ff12_rt_kind_name(int k)
{
    static const char *const n[] = {"wrap", "data", "tag", "present", "GIF", "PATH1", "NVS", "vblank", "NVS2", "batch",
                                    "GIFREF", "B2", "store", "CENV", "CENV2", "E4", "SWEEP", "SWEEP1", "DREF", "DCHK", "P1C", "UIN", "UIS", "UIP"};
    if (k == RT_IDLE) return "(idle: ring empty)";
    if (k == 30) return "(batch: between items)";
    return k >= 0 && k < (int)(sizeof n / sizeof n[0]) ? n[k] : "?";
}
/* the VIF1 and GS threads' run time so far (us; SceKernelThreadInfo.runClocks) and preemptions; 0: not running */
int ff12_gfxq_runclk(uint64_t v[6]);
typedef struct { volatile uint64_t idle, busy[S_N]; uint64_t b_idle, b_busy[S_N]; } Tst;
static Tst st_vif, st_gs;
static void pst_idle(Pst *pe) { pe->gsidle = st_gs.idle; pe->vifidle = st_vif.idle; }
static int started, failed;
static int slot(const Rec *r)
{
    switch (r->kind) {
    case R_DATA: case R_DREF: case R_DCHK: return S_CH0 + (int)(r->a & 3) % 3;
    case R_SWEEP1: return S_CH0 + 1;
    case R_TAG: return S_TAG;
    case R_PRESENT: return S_PRESENT;
    case R_GIF: case R_GIFREF: return S_GIF0 + (int)(r->a & 3);
    case R_SWEEP: return S_GIF0 + 2;
    case R_PATH1: case R_P1C: return S_PATH1;
    case R_NVS: case R_NVS2: return S_NVS;
    case R_BATCH: return S_BATCH;
    case R_B2: return S_B2;
    case R_E4: return S_PATH1;
    case R_CENV: case R_CENV2: return S_CENV;
    case R_STORE: return S_STORE;
    default: return S_FRAME;
    }
}
static uint64_t now_us(void) { return (uint64_t)sceKernelGetProcessTimeWide(); }
/* the --netlog heartbeat (ff12_netlog_hb.c, another thread: the counters read as they are): the VIF1 and GS threads'
   busy time so far (us), the presents queued; 0 when the threads are not running */
int ff12_gfxq_hb(uint64_t *vif_busy, uint64_t *gs_busy, int *presents)
{
    if (!started) return 0;
    uint64_t v = 0, g = 0;
    for (int k = 0; k < S_N; k++) { v += st_vif.busy[k]; g += st_gs.busy[k]; }
    *vif_busy = v, *gs_busy = g, *presents = gq_presents;
    return 1;
}
/* --gsprog's FRAMESPLIT (the GS thread; other threads' counters read as they are): cumulative us - [0] VIF1 busy, [1]
   VIF1 idle, [2] VIF1 waits for ring 2 room, [3] GS busy, [4] GS idle, [5] the game's waits for a present slot, [6] for
   ring 1 room, [7] for a store; 0: the threads are not running */
int ff12_gfxq_split(uint64_t v[8])
{
    if (!started) return 0;
    for (int k = 0; k < S_N; k++) { v[0] += st_vif.busy[k]; v[3] += st_gs.busy[k]; }
    v[1] = st_vif.idle; v[2] = q2.wait_all; v[4] = st_gs.idle;
    v[5] = game_wait_present; v[6] = q1.wait_all; v[7] = game_wait_store;
    return 1;
}
/* one log line: a thread's time since the last one, the costliest kinds first */
static void tst_log(const char *who, Tst *t)
{
    uint64_t d[S_N], idle = t->idle - t->b_idle, all = idle;
    t->b_idle += idle;
    for (int k = 0; k < S_N; k++) { d[k] = t->busy[k] - t->b_busy[k]; t->b_busy[k] += d[k]; all += d[k]; }
    char line[600];
    int o = snprintf(line, sizeof line, "GS threads: %s thread %llu ms: idle %llu ms (%.0f%%)", who,
                     (unsigned long long)(all / 1000), (unsigned long long)(idle / 1000), all ? 100.0 * idle / all : 0.0);
    for (int n = 0; n < S_N; n++) {
        int best = -1;
        for (int k = 0; k < S_N; k++) if (d[k] && (best < 0 || d[k] > d[best])) best = k;
        if (best < 0 || d[best] < 1000) break;
        o += snprintf(line + o, sizeof line - (size_t)o, ", %s %llu ms", s_name[best], (unsigned long long)(d[best] / 1000));
        d[best] = 0;
    }
    LOG("%s\n", line);
}

/* --npart (pack_main.c ff12_np_hook): the VIF1 side's pending native particle batches before any ring-2 record */
extern void (*ff12_np_hook)(void);
#define NP_PEND() do { if (__builtin_expect(ff12_np_hook != NULL, 0)) ff12_np_hook(); } while (0)
/* a copy of a record into the GS thread's ring */
static void fwd(const Rec *r)
{
    NP_PEND();
    bat_flush(&q2, &b2);
    uint32_t bytes = rec_bytes(r->nb);
    Rec *w = q_reserve(&q2, bytes);
    memcpy(w, r, bytes);
    q_publish(&q2, bytes);
}

/* R_STORE's work, on the thread that does the GS work (the GS thread; with --gsthread 1 the VIF1 thread) */
typedef struct { uint64_t bb, pos, rg, dst, cap, pad; } StoreReq;
static SceUID sem_store = -1;
static uint64_t store_idle_from, store_idle_frame;   /* (vif_main: the VIF1 thread's idle time after a store) */
static volatile long store_res;
/* --qkgs 2 (lane QKGS): a lagged capture's slot (StoreReq.pad = slot + 1): the rectangle copied on the GPU into the
   slot's snapshot target (made here, the GS thread's), its epoch in qk_ep[slot] (0: read back into dst as before) */
static BeRt *qk_snap[4];
static volatile uint32_t qk_ep[4];
uint32_t ff12_gpu_store_snap(uint64_t bb, uint64_t pos, uint64_t rg, BeRt **snap);
int ff12_gpu_store_fetch(BeRt *snap, uint32_t ep, uint64_t bb, uint64_t rg, uint8_t *dst, size_t cap, int wait_us);
static void store_do(const Rec *r)
{
    StoreReq q;
    memcpy(&q, r + 1, sizeof q);
    uint64_t tb = ff12_split_now();
    if (q.pad >= 1 && q.pad <= 4) {
        int k = (int)q.pad - 1;
        static int qk_w[4], qk_h[4];
        const int w = (int)(q.rg & 4095), h = (int)((q.rg >> 32) & 4095);
        if (qk_snap[k] && (qk_w[k] != w || qk_h[k] != h)) { be_rt_free(qk_snap[k]); qk_snap[k] = NULL; }
        qk_w[k] = w; qk_h[k] = h;
        uint32_t ep = ff12_gpu_store_snap(q.bb, q.pos, q.rg, &qk_snap[k]);
        qk_ep[k] = ep;
        if (ep) {
            store_res = (long)q.cap;
            gs_store_split.t_beg = tb;
            gs_store_split.t_end = ff12_split_now();
            mb();
            sceKernelSignalSema(sem_store, 1);
            return;
        }
    }
    store_res = (long)gs_store_image(q.bb, q.pos, q.rg, (uint8_t *)(uintptr_t)q.dst, (size_t)q.cap);
    gs_store_split.t_beg = tb;
    gs_store_split.t_end = ff12_split_now();
    mb();                                          /* the destination's bytes before the game goes on */
    sceKernelSignalSema(sem_store, 1);
}

/* --gsnull N (a measurement, not for play): 1 the GS thread drops its drawing work (GS, PATH1, native batches; vblanks
   and presents kept), 2 the VIF1 thread drops the VIF1 / GIF data as well - how fast the game's own threads run when
   graphics cost nothing (nothing flows back from these threads to the game) */
extern int ff12_gsnull_opt;
extern int ff12_gsspin_us;                         /* (gthread) --gsspin US (ff12_dmaimg.c, pack_main.c) */

/* debug --v1mem N (ff12_v1p.h): per 100 vblanks, ring 1's bytes and how far behind the producer this thread reads them
   (bytes in flight: what was written since the record's bytes were), ring 2's, the busy time, and with the PMU the
   busy time's events; 2 / 8: each record's bytes read once first (8: with PLD ahead), timed */
static struct {
    uint64_t f0, recs, b1, infl1, max1, infl2, max2, b2_0, touch_us, touch_b, busy0, pmu_cc, pmu[FF12_PMU_NEV], kb0[5];
    uint32_t cc0, e0[FF12_PMU_NEV];
} vm;
static uint32_t vm_sink;
static void vm_touch(const uint8_t *p, uint32_t n)
{
    uint32_t s = 0;
    if (ff12_v1mem & 8)
        for (uint32_t k = 0; k < n; k += 32) { __builtin_prefetch(p + k + 512); s += *(const volatile uint32_t *)(p + k); }
    else
        for (uint32_t k = 0; k < n; k += 32) s += *(const volatile uint32_t *)(p + k);
    vm_sink += s;
}
/* --v1mem 32: a --cchar3 store payload read once before its replay, timed (ff12_cchar3.c) */
static uint64_t vm_st_us, vm_st_b, vm_items;
void ff12_v1mem_touch(const void *p, uint32_t n)
{
    uint64_t t = now_us();
    vm_touch((const uint8_t *)p, n);
    vm_st_us += now_us() - t;
    vm_st_b += n;
}
static uint64_t vm_frame(const Rec *r)
{
    if (r->kind == R_BATCH) return r->nb ? ((const Item *)(r + 1))->frame : 0;
    return r->frame;
}
static void vm_log(uint64_t f)
{
    uint64_t busy = 0;
    for (int k = 0; k < S_N; k++) busy += st_vif.busy[k];
    if (vm.f0 && vm.recs) {
        double nf = (double)(f - vm.f0);
        char pm[400] = "";
        if (ff12_pmu_ok && vm.pmu_cc) {
            double c = (double)vm.pmu_cc;
            snprintf(pm, sizeof pm, "; PMU busy %.1f ms/vblank: D-stall %.1f%% I-stall %.1f%% write-stall %.1f%% PLD-stall "
                     "%.1f%%, L1D refills %.0f/vblank (%.1f stall cycles each), IPC %.2f", c / 444e3 / nf,
                     100.0 * vm.pmu[0] / c, 100.0 * vm.pmu[1] / c, 100.0 * vm.pmu[4] / c, 100.0 * vm.pmu[5] / c,
                     vm.pmu[2] / nf, vm.pmu[2] ? (double)vm.pmu[0] / vm.pmu[2] : 0.0, vm.pmu[3] / c);
        }
        LOG("V1MEM f%llu-%llu: busy %.1f ms/vblank; ring 1 %.0f KB/vblank in %.0f records, in flight avg %.0f KB max %.0f KB; "
            "ring 2 %.0f KB/vblank, in flight avg %.0f KB max %.0f KB; touch %.2f ms/vblank (%.0f KB, %.0f MB/s); read KB/vblank: "
            "cchar3 store %.0f, cenv replay %.0f, DIRECT %.0f, UNPACK src %.0f, MPG %.0f; store touch %.2f ms/vblank (%.0f MB/s); "
            "batch items %.0f/vblank%s\n",
            (unsigned long long)vm.f0, (unsigned long long)f, (busy - vm.busy0) / 1e3 / nf, vm.b1 / 1024.0 / nf,
            vm.recs / nf, vm.infl1 / 1024.0 / vm.recs, vm.max1 / 1024.0, (q2.bytes - vm.b2_0) / 1024.0 / nf,
            vm.infl2 / 1024.0 / vm.recs, vm.max2 / 1024.0, vm.touch_us / 1e3 / nf, vm.touch_b / 1024.0 / nf,
            vm.touch_us ? vm.touch_b / (double)vm.touch_us : 0.0, (ff12_v1mem_b[0] - vm.kb0[0]) / 1024.0 / nf,
            (ff12_v1mem_b[1] - vm.kb0[1]) / 1024.0 / nf, (ff12_v1mem_b[2] - vm.kb0[2]) / 1024.0 / nf,
            (ff12_v1mem_b[3] - vm.kb0[3]) / 1024.0 / nf, (ff12_v1mem_b[4] - vm.kb0[4]) / 1024.0 / nf,
            vm_st_us / 1e3 / nf, vm_st_us ? vm_st_b / (double)vm_st_us : 0.0, vm_items / nf, pm);
    }
    memset(&vm, 0, sizeof vm);
    vm.f0 = f;
    vm.busy0 = busy;
    vm.b2_0 = q2.bytes;
    memcpy(vm.kb0, ff12_v1mem_b, sizeof vm.kb0);
    vm_st_us = vm_st_b = vm_items = 0;
}
static void vm_rec(const Rec *r)
{
    uint64_t f = vm_frame(r);
    if (f && f >= vm.f0 + 100) vm_log(f - f % 100);
    uint32_t i1 = q1.head - q1.tail, i2 = q2.head - q2.tail, nb = rec_bytes(r->nb);
    vm.recs++;
    vm.b1 += nb;
    vm.infl1 += i1;
    if (i1 > vm.max1) vm.max1 = i1;
    vm.infl2 += i2;
    if (i2 > vm.max2) vm.max2 = i2;
    if (ff12_v1mem & 10) {
        uint64_t t = now_us();
        vm_touch((const uint8_t *)r, nb);
        vm.touch_us += now_us() - t;
        vm.touch_b += nb;
    }
    if (ff12_pmu_ok) { vm.cc0 = ff12_pmu_cc(); ff12_pmu_read(vm.e0); }
}
static void vm_done(void)
{
    if (!ff12_pmu_ok) return;
    uint32_t c = ff12_pmu_cc(), e[FF12_PMU_NEV];
    ff12_pmu_read(e);
    vm.pmu_cc += (uint32_t)(c - vm.cc0);
    for (int k = 0; k < FF12_PMU_NEV; k++) vm.pmu[k] += (uint32_t)(e[k] - vm.e0[k]);
}


/* (lane MEM) the VIF1 and GS threads' stacks: --gfxstack KB (default 4096; the kernel takes all of it from main memory
   at once). Each thread paints the part of its stack below its first frame at start (once, ~10 ms for 4 MB); the
   every-600-presents line reports how deep each has been ("GS threads: stacks used") */
int ff12_gfxstack_kb = 1024;   /* (lane MEM 2026-11-28 default: was 4096; neither thread uses more than 16 KB) */
typedef struct { uint8_t *lo; uint32_t n; } StkPaint;
static StkPaint stk_vif, stk_gs;
static void stk_paint(StkPaint *k)
{
    SceKernelThreadInfo ti;
    memset(&ti, 0, sizeof ti);
    ti.size = sizeof ti;
    if (sceKernelGetThreadInfo(sceKernelGetThreadId(), &ti) < 0 || !ti.stack) return;
    uint8_t *lo = (uint8_t *)ti.stack, *sp = (uint8_t *)__builtin_frame_address(0);
    if (sp <= lo + (32u << 10) || sp > lo + ti.stackSize) return;
    uint32_t n = (uint32_t)(sp - lo) - (16u << 10);   /* (16 KB under this frame left alone) */
    memset(lo, 0x5A, n);
    k->lo = lo, k->n = n;
}
static unsigned stk_used_kb(const StkPaint *k)       /* the deepest the thread went, KB from its stack's top */
{
    if (!k->lo) return 0;
    uint32_t i = 0;
    while (i < k->n && k->lo[i] == 0x5A) i++;
    return (unsigned)(((uint32_t)ff12_gfxstack_kb << 10) - i) >> 10;
}
static void sweep1_do(uint32_t a, const uint8_t *d, uint32_t nb, uint64_t frame);   /* (--sweepfast 4, below) */
FF12_HOT static int vif_main(SceSize args, void *argp)
{
    (void)args; (void)argp;
    stk_paint(&stk_vif);
    LOG("GS threads: VIF1 / VU1%s on core 1\n", ff12_gs_fwd ? "" : " / GS / GPU");
    if (ff12_v1mem) LOG("V1MEM: --v1mem %d, PMUSERENR %x\n", ff12_v1mem, ff12_pmu_init());
    const Rec *r;
    uint64_t t0 = now_us();
    for (;;) {
        if (q1.head == q1.tail) {                  /* out of work: what is batched goes to the GS thread */
            V1P_SCOPE(V1P_REC);
            NP_PEND();
            bat_flush(&q2, &b2);
        }
        RT_SET(ff12_rt_v1_kind, RT_IDLE);
        if ((r = q_next(&q1)) == NULL) break;
        RT_SET(ff12_rt_v1_kind, (uint8_t)r->kind);
        if (ff12_v1p_nwin) ff12_v1p_tick(ff12_v1p_frame);   /* --vif1prof: windows open / close between records */
        int vp = ff12_v1p_act ? ff12_v1p_enter(V1P_REC) : -1;
        uint64_t t1 = now_us();
        if (store_idle_from) {                     /* the first record after a store: how long this thread (the
                                                      bottleneck) had nothing to do - the store's real cost here */
            LOG("STOREIMG f%llu: the VIF1 thread idle %llu us after it (the GS side's store, the game's wake-up and "
                "its next transfer)\n", (unsigned long long)store_idle_frame, (unsigned long long)(t1 - store_idle_from));
            store_idle_from = 0;
        }
        st_vif.idle += t1 - t0;
        if (ff12_v1mem) vm_rec(r);
        if (ff12_gsnull_opt >= 2 && (r->kind == R_DATA || r->kind == R_SWEEP1 || r->kind == R_TAG || r->kind == R_BATCH ||
                                     r->kind == R_DREF || r->kind == R_DCHK)) {
            ff12_di_done = ff12_di_ser;            /* (--gsnull 2, a measurement: nothing reads the data) */
            goto done1;
        }
        if (ff12_pinkfb) ff12_pink_set_v((r->kind == R_DATA || r->kind == R_SWEEP1 || r->kind == R_TAG || r->kind == R_DREF ||
                                          r->kind == R_DCHK) && (r->a & PINK_A));   /* (--pinkfb) */
        switch (r->kind) {
        case R_DATA: {                             /* (the data's EE address: a key for --intake 2) */
            extern ptrdiff_t ff12_gfx_src_delta;
            ff12_gfx_src_delta = (ptrdiff_t)((intptr_t)r->b - (intptr_t)(r + 1));
            ff12_prod_v = (uint8_t)(r->a >> 16);   /* (census2: the producer, ff12_prod.h) */
            if (r->pad) ff12_chunk_cur(r->pad, (const uint8_t *)(r + 1), r->nb);   /* (--vif1fast: its content) */
            ff12_tg_rseq = r->a & TG_A_REF ? (uint32_t)r->frame + 2u : 0;   /* (--texgen: REF'd, read in that vblank) */
            ff12_gfx_do((int)(r->a & 0xFF), NULL, (const uint8_t *)(r + 1), r->nb / 16, r->frame);
            ff12_tg_rseq = 0;
            if (r->pad) ff12_chunk_cur(0, NULL, 0);
            ff12_gfx_src_delta = 0;
            break;
        }
        case R_TAG: ff12_gfx_do((int)(r->a & 0xFF), (const uint8_t *)(r + 1), NULL, 0, r->frame); break;
        case R_SWEEP1: sweep1_do(r->a, (const uint8_t *)(r + 1), r->nb, r->frame); break;
        case R_DREF: case R_DCHK: run_dref(r->kind, r->a, r->b, r->frame, (const uint8_t *)(r + 1), r->pad); break;
        case R_CENV: ff12_prod_v = (uint8_t)(r->a >> 16); ff12_cenv_do(r + 1, r->nb, r->frame); break;
        case R_UIN: { void ff12_uin_do(const void *rec, uint32_t nb, uint64_t frame); ff12_prod_v = (uint8_t)(r->a >> 16); ff12_uin_do(r + 1, r->nb, r->frame); break; }
        case R_PREC: { void ff12_prec_do(const void *rec, uint32_t nb, uint64_t frame); ff12_prod_v = (uint8_t)(r->a >> 16); ff12_prec_do(r + 1, r->nb, r->frame); break; }
        case R_PRESENT:
            NP_PEND();
            if (ff12_v1p_act) ff12_v1p_switch(V1P_FRAME);
            if (ff12_b2_live) ff12_b2_sync();      /* --b2: the queued batch before the present */
            { Pst *pe = pst_at(pst_vseq++); if (__builtin_expect(pe != NULL, 0)) pe->v = sceKernelGetProcessTimeWide(); }   /* (--pstl) */
            if (ff12_gs_fwd) fwd(r); else do_present(r);
            break;
        case R_M30: { extern volatile int ff12_m30_gs; if (ff12_gs_fwd) fwd(r); else ff12_m30_gs = (int)r->a; break; }
        case R_C3GT:                               /* (--c3gt: behind everything before it, as a present) */
            NP_PEND();
            if (ff12_b2_live) ff12_b2_sync();
            if (ff12_gs_fwd) fwd(r); else ff12_gpu_c3gt(r->a);
            break;
        case R_STORE:
            NP_PEND();
            if (ff12_v1p_act) ff12_v1p_switch(V1P_FRAME);
            gs_store_split.t_vif = ff12_split_now();   /* (the STOREIMG line: the VIF1 thread's part of the wait) */
            if (ff12_b2_live) ff12_b2_sync();      /* --b2: the queued batch before the read */
            if (ff12_gs_fwd) fwd(r); else store_do(r);
            store_idle_from = now_us();
            store_idle_frame = r->frame;
            break;
        case R_BATCH:
            for (uint32_t o = 0; o < r->nb;) {
                const Item *it = (const Item *)((const uint8_t *)(r + 1) + o);
                const uint8_t *d = (const uint8_t *)(it + 1);
                RT_SET(ff12_rt_v1_kind, (uint8_t)it->kind);
                if (ff12_pinkfb) ff12_pink_set_v((it->kind == R_DATA || it->kind == R_SWEEP1 || it->kind == R_TAG ||
                                                  it->kind == R_DREF || it->kind == R_DCHK) && (it->a & PINK_A));
                if (it->kind == R_TAG) ff12_gfx_do((int)(it->a & 0xFF), d, NULL, 0, it->frame);
                else if (it->kind == R_SWEEP1) sweep1_do(it->a, d, it->nb, it->frame);
                else if (it->kind == R_DREF || it->kind == R_DCHK) run_dref(it->kind, it->a, it->b, it->frame, d, it->pad);
                else if (it->kind == R_CENV) { ff12_prod_v = (uint8_t)(it->a >> 16); ff12_cenv_do(d, it->nb, it->frame); }
                else if (it->kind == R_UIN) { void ff12_uin_do(const void *rec, uint32_t nb, uint64_t frame); ff12_prod_v = (uint8_t)(it->a >> 16); ff12_uin_do(d, it->nb, it->frame); }
                else if (it->kind == R_PREC) { void ff12_prec_do(const void *rec, uint32_t nb, uint64_t frame); ff12_prod_v = (uint8_t)(it->a >> 16); ff12_prec_do(d, it->nb, it->frame); }
                else {                             /* (the data's EE address, as R_DATA's: the --intake 2 key) */
                    extern ptrdiff_t ff12_gfx_src_delta;
                    ff12_gfx_src_delta = (ptrdiff_t)((intptr_t)it->b - (intptr_t)d);
                    ff12_prod_v = (uint8_t)(it->a >> 16);   /* (census2) */
                    if (it->pad) ff12_chunk_cur(it->pad, d, it->nb);
                    ff12_tg_rseq = it->a & TG_A_REF ? (uint32_t)it->frame + 2u : 0;
                    ff12_gfx_do((int)(it->a & 0xFF), NULL, d, it->nb / 16, it->frame);
                    ff12_tg_rseq = 0;
                    if (it->pad) ff12_chunk_cur(0, NULL, 0);
                    ff12_gfx_src_delta = 0;
                }
                o += item_bytes(it->nb);
                if (ff12_v1mem) vm_items++;
            }
            break;
        }
    done1:
        if (ff12_v1mem) vm_done();
        t0 = now_us();
        st_vif.busy[slot(r)] += t0 - t1;
        q_done(&q1, r);
        if (vp >= 0) ff12_v1p_leave(vp);
    }
    bat_flush(&q2, &b2);
    LOG("GS threads: the VIF1 thread stopped\n");
    return 0;
}

/* one GS-side record's work (a lone record or a batch item); gsnull: the drawing dropped */
static void gs_do(uint32_t kind, uint32_t a, uint32_t nb, uint64_t b, uint64_t frame, const uint8_t *d)
{
    if (kind == R_GIFREF) {
        GifRef x;
        memcpy(&x, d, sizeof x);
        TmBuf *tb = (TmBuf *)(uintptr_t)x.buf;
        if (ff12_gsnull_opt) { ff12_tm_unref(tb); return; }
        if (a == 2) { GZ_SCOPE(rec_direct); gs_gif_ref(2, tb, x.off, x.nq); }
        else { GZ_SCOPE(rec_path3); gs_gif_ref((int)a, tb, x.off, x.nq); }
        return;
    }
    { extern volatile int ff12_m30_gs; extern int ff12_menu30;   /* (--menu30 + 4: debug bound, undrawn draw records dropped whole) */
      if (__builtin_expect(ff12_m30_gs && (ff12_menu30 & 4), 0) && (kind == R_SWEEP || kind == R_PATH1 || kind == R_P1C || kind == R_NVS ||
          kind == R_NVS2 || kind == R_B2 || kind == R_E4 || kind == R_UIS || kind == R_UIP)) return; }
    if (ff12_gsnull_opt && (kind == R_GIF || kind == R_SWEEP || kind == R_PATH1 || kind == R_P1C || kind == R_NVS || kind == R_NVS2 || kind == R_B2 || kind == R_E4 || kind == R_UIS || kind == R_UIP)) return;
    switch (kind) {
    case R_GIF: {
        if (a == 2) { GZ_SCOPE(rec_direct); gs_gif(2, d, nb / 16); }
        else { GZ_SCOPE(rec_path3); gs_gif((int)a, d, nb / 16); }
        break;
    }
    case R_SWEEP: { GZ_SCOPE(rec_direct); gs_gif_sweep(d, (const uint64_t *)(const void *)(d + 112), (nb - 112) / 16); break; }
    case R_PATH1: { GZ_SCOPE(rec_path1); extern int gs_ui_kick, gs_hud; gs_ui_kick = (a & 8) ? 2 : (int)(a & 1); gs_hud = (int)(a >> 1) & 3;
                    gs_path1_kick(d, 0); gs_ui_kick = 0; gs_hud = 0; break; }   /* (a: bit 0 --uinative, 1 --hudcut's H) */
    case R_P1C: { GZ_SCOPE(rec_path1); extern int gs_hud; gs_hud = (int)(a >> 1) & 3;
                  if (a & P1C_MULTI) gs_path1_kick_cm(d, nb);   /* (--p1cbulk 4: several packets) */
                  else gs_path1_kick_c(d, nb);
                  gs_hud = 0; break; }
    case R_NVS: { GZ_SCOPE(rec_native); gs_native_vs(b, d, d + sizeof(BeNative), (int)a); break; }
    case R_NVS2: {                                 /* BeNative2, a vertices, then the indices (the rest) */
        GZ_SCOPE(rec_native);
        const uint8_t *vx = d + sizeof(BeNative2), *ix = vx + (size_t)a * sizeof(VtxN2);
        int ni = (int)((nb - sizeof(BeNative2) - (size_t)a * sizeof(VtxN2)) / 2);
        gs_native_vs2(b, d, vx, (int)a, (const uint16_t *)ix, ni);
        break;
    }
    case R_FRAME: { GZ_SCOPE(rec_vblank); ff12_frame_block(b, frame); break; }
    case R_B2: { GZ_SCOPE(rec_b2); gs_b2_native(d); break; }
    case R_E4: { GZ_SCOPE(rec_path1); gs_e4_rec(d); break; }
    case R_UIS: { GZ_SCOPE(rec_path1); extern int gs_hud; gs_hud = (int)(a >> 1) & 3; gs_uis_rec(d); gs_hud = 0; break; }   /* (--uinat2) */
    case R_UIP: { GZ_SCOPE(rec_path1); extern int gs_hud; gs_hud = (int)(a >> 1) & 3; gs_uip_rec(d, (int)(a & 1)); gs_hud = 0; break; }   /* (--uinat2 bit 2) */
    }
    if (kind == R_CENV2) ff12_gpu_cenv_rec(d);     /* (--cenv: also under --gsnull - the arena is memory) */
}

uint64_t ff12_present_frame;                       /* the game frame of the present being drawn (--shot, pack_main.c) */
static int gs_main(SceSize args, void *argp)
{
    (void)args; (void)argp;
    stk_paint(&stk_gs);
    LOG("GS threads: GS / GPU on core 2\n");
    extern int ff12_gsprof_opt;
    ff12_gz_on = ff12_gsprof_opt;                  /* --gsprof 1: the GS-side zones on this thread */
    {   /* --rtprof 1 (rthreads): the zones sampled (no clock reads; ff12_gz.c) unless --gsprof times them */
        extern int ff12_rtprof, ff12_gz_samp;
        if (ff12_rtprof && !ff12_gz_on) { ff12_gz_samp = 1; ff12_gz_on = 1; }
    }
    unsigned npresent = 0;
    const Rec *r;
    uint64_t t0 = now_us();
    for (;;) {
        RT_SET(ff12_rt_gs_kind, RT_IDLE);
        if ((r = q_next(&q2)) == NULL) break;
        RT_SET(ff12_rt_gs_kind, (uint8_t)r->kind);
        RT_SET(ff12_rt_gs_prod, (uint8_t)((r->pad >> 16) & 0x7F));
        uint64_t t1 = now_us();
        st_gs.idle += t1 - t0;
        const uint8_t *d = (const uint8_t *)(r + 1);
        if (ff12_gspf > 0) {                       /* (--gspf: the next record's header; this one's first data) */
            pf_ahead((const uint8_t *)r + rec_bytes(r->nb), 64);
            pf_ahead(d, r->nb);
        }
        if (ff12_gsp_on)                           /* --gsprog: the record's source (batch items: each its own) */
            ff12_gsp_switch(r->kind == R_PRESENT ? GSP_PRESENT : r->kind == R_STORE || r->kind == R_FRAME ? GSP_FRAME
                            : r->kind == R_BATCH ? ff12_gsp_tag : (uint16_t)r->pad);
        if (__builtin_expect(ff12_fxp, 0)) ff12_fxp_cur = (r->kind == R_PATH1 || r->kind == R_P1C || r->kind == R_B2 || r->kind == R_NVS || r->kind == R_NVS2) ? (uint8_t)((r->pad >> 23) & 15u) : 0;   /* (--fxp) */
        if (ff12_pinkfb) ff12_pink_cur = (r->kind == R_GIF || r->kind == R_GIFREF || r->kind == R_SWEEP || r->kind == R_PATH1 || r->kind == R_P1C || r->kind == R_UIS || r->kind == R_UIP || r->kind == R_NVS || r->kind == R_NVS2 ||
                                         r->kind == R_B2) && (r->pad >> 31);   /* (--pinkfb) */
        if (r->kind == R_PRESENT || r->kind == R_STORE) GS_UI_SETTLE();   /* (--uinative: owed CLUT loads done first) */
        switch (r->kind) {
        case R_PRESENT: {
            ff12_present_frame = r->frame;
            { GZ_SCOPE(rec_present); do_present(r); }
            if (ff12_gsp_on) ff12_gsp_present();   /* (--gsprog / --gpuprof: frames counted, the next one split?) */
            if (ff12_gsspin_us > 0) {              /* (gthread) --gsspin US: a measurement, the GS thread made slower */
                uint64_t t0 = sceKernelGetProcessTimeWide();
                while (sceKernelGetProcessTimeWide() - t0 < (uint64_t)ff12_gsspin_us) { }
            }
            if (++npresent % 600 == 0) { ff12_gz_report(); ff12_p2_report(); }
            break;
        }
        case R_STORE: { extern volatile int ff12_m30_gs; extern uint32_t ff12_m30_st[8]; if (ff12_m30_gs) ff12_m30_st[3]++; store_do(r); break; }
        case R_M30: { extern volatile int ff12_m30_gs; ff12_m30_gs = (int)r->a; break; }
        case R_C3GT: ff12_gpu_c3gt(r->a); break;
        case R_BATCH:
            for (uint32_t o = 0, pfc = 0; o < r->nb;) {
                const Item *it = (const Item *)(d + o);
                if (__builtin_expect(ff12_gspf4 > 0, 0)) {   /* (--gspf4 N, R4: a cursor N bytes ahead through the batch, 8 lines at most per item) */
                    uint32_t tg = o + (uint32_t)ff12_gspf4;
                    if (tg > r->nb) tg = r->nb;
                    if (pfc < o) pfc = o;
                    for (int n = 0; pfc < tg && n < 8; n++, pfc += 32) __builtin_prefetch(d + pfc);
                }
                if (ff12_gspf > 0) {               /* (--gspf: the next item, the first lines of this one's data) */
                    const uint32_t ib = item_bytes(it->nb);
                    if (o + ib < r->nb) pf_ahead(d + o + ib, 256);
                    if (it->nb > 32u) pf_ahead((const uint8_t *)(it + 1) + 32, it->nb - 32u);
                }
                RT_SET(ff12_rt_gs_kind, (uint8_t)it->kind);
                RT_SET(ff12_rt_gs_prod, (uint8_t)((it->pad >> 16) & 0x7F));
                if (ff12_gsp_on) ff12_gsp_switch(it->kind == R_FRAME ? GSP_FRAME : (uint16_t)it->pad);
                if (__builtin_expect(ff12_fxp, 0)) ff12_fxp_cur = (it->kind == R_PATH1 || it->kind == R_P1C || it->kind == R_B2 || it->kind == R_NVS || it->kind == R_NVS2) ? (uint8_t)((it->pad >> 23) & 15u) : 0;   /* (--fxp) */
                if (ff12_pinkfb) ff12_pink_cur = (it->kind == R_GIF || it->kind == R_GIFREF || it->kind == R_SWEEP || it->kind == R_PATH1 || it->kind == R_P1C || it->kind == R_UIS || it->kind == R_UIP || it->kind == R_NVS || it->kind == R_NVS2 ||
                                     it->kind == R_B2) && (it->pad >> 31);   /* (--pinkfb) */
                gs_do(it->kind, it->a, it->nb, it->b, it->frame, (const uint8_t *)(it + 1));
                RT_SET(ff12_rt_gs_kind, 30);
                o += item_bytes(it->nb);
                if (ff12_v1mem) vm_items++;
            }
            break;
        default: gs_do(r->kind, r->a, r->nb, r->b, r->frame, d); break;
        }
        t0 = now_us();
        st_gs.busy[slot(r)] += t0 - t1;
        q_done(&q2, r);
        if (ff12_gsp_on && q2.head == q2.tail) ff12_gsp_switch(GSP_OUT);   /* (--gsprog: about to wait) */
    }
    LOG("GS threads: the GS thread stopped\n");
    return 0;
}

int ff12_gfxq_runclk(uint64_t v[6])
{
    if (!started) return 0;
    SceUID t[2] = {th_vif, th_gs};
    for (int k = 0; k < 2; k++) {
        SceKernelThreadInfo ti;
        memset(&ti, 0, sizeof ti);
        ti.size = sizeof ti;
        if (t[k] >= 0 && sceKernelGetThreadInfo(t[k], &ti) >= 0) {
            v[3 * k] = ti.runClocks; v[3 * k + 1] = ti.threadPreemptCount; v[3 * k + 2] = ti.intrPreemptCount;
        } else v[3 * k] = v[3 * k + 1] = v[3 * k + 2] = 0;
    }
    return 1;
}

/* --rtprof 2 (P1, batch 4, debug): the GS thread's scheduler state for the sampler (ff12_v1p.c): status (1 running, 2 ready,
   8 waiting ...), the wait type and the wait object's name ("" when not one of the graphics sems), the CPU it last ran on */
int ff12_gfxq_gsstate(unsigned *status, unsigned *wtype, const char **wname, int *cpu, unsigned *intr, unsigned *tpre)
{
    SceKernelThreadInfo ti;
    if (th_gs < 0) return 0;
    memset(&ti, 0, sizeof ti);
    ti.size = sizeof ti;
    if (sceKernelGetThreadInfo(th_gs, &ti) < 0) return 0;
    *status = ti.status; *wtype = ti.waitType; *cpu = ti.currentCpuId; *intr = ti.intrPreemptCount; *tpre = ti.threadPreemptCount;
    const char *n = "?";
    if (ti.waitId == q1.sem_data) n = "q1.data"; else if (ti.waitId == q1.sem_space) n = "q1.space";
    else if (ti.waitId == q2.sem_data) n = "q2.data"; else if (ti.waitId == q2.sem_space) n = "q2.space";
    else if (ti.waitId == sem_present) n = "present"; else if (ti.waitId == sem_store) n = "store";
    *wname = n;
    return 1;
}

/* (raba) --membench 1: at the graphics threads' start, the ring copy's memcpy against other copies, from guest RAM
   (cached, beyond L2) into an 8 MB cached buffer, in pieces of 2 / 16 / 64 KB; MEMBENCH lines (MB/s). Debug only. */
#include <psp2/kernel/clib.h>
int ff12_membench;
static void cpy_neon(void *d, const void *s, size_t n, int far)
{
    uint8_t *dd = (uint8_t *)d;
    const uint8_t *ss = (const uint8_t *)s;
    size_t i = 0;
    if (far)
        for (; i + 64 <= n; i += 64, ss += 64, dd += 64)
            __asm__ volatile("pld [%1, #448]\n\tvld1.64 {d0-d3}, [%1]\n\tadd r12, %1, #32\n\tvld1.64 {d4-d7}, [r12]\n\t"
                             "vst1.64 {d0-d3}, [%0]\n\tadd r12, %0, #32\n\tvst1.64 {d4-d7}, [r12]"
                             :: "r"(dd), "r"(ss) : "r12", "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "memory");
    else
        for (; i + 64 <= n; i += 64, ss += 64, dd += 64)
            __asm__ volatile("pld [%1, #192]\n\tvld1.64 {d0-d3}, [%1]\n\tadd r12, %1, #32\n\tvld1.64 {d4-d7}, [r12]\n\t"
                             "vst1.64 {d0-d3}, [%0]\n\tadd r12, %0, #32\n\tvst1.64 {d4-d7}, [r12]"
                             :: "r"(dd), "r"(ss) : "r12", "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "memory");
    if (i < n) memcpy(dd, ss, n - i);
}
/* (raba) --ringcpy N: the copy of the game's DMA data into ring 1 (the "ring copy"): 0 newlib memcpy, 1 sceClibMemcpy,
   2 NEON with pld 192 bytes ahead, 3 NEON with pld 448 ahead. The same bytes whichever (exact). */
int ff12_ringcpy = 0;
static uint64_t rc_us[4], rc_b[4], rc_n[4];
static void ring_cpy_v(int v, void *d, const void *s, size_t n)
{
    switch (v) {
    case 1: sceClibMemcpy(d, s, n); break;
    case 2: cpy_neon(d, s, n, 0); break;
    case 3: cpy_neon(d, s, n, 1); break;
    default: memcpy(d, s, n); break;
    }
}
static FF12_HOT void ring_cpy(void *d, const void *s, size_t n)
{
    if (ff12_ringcpy == 9) {                       /* --ringcpy 9 (debug): the four copies by turns (a present
                                                      each), each one's time and bytes; RINGCPY lines */
        int v = (int)((hle_frame >> 1) & 3);
        SceUInt32 t0 = sceKernelGetProcessTimeLow();
        ring_cpy_v(v, d, s, n);
        rc_us[v] += sceKernelGetProcessTimeLow() - t0;
        rc_b[v] += n;
        rc_n[v]++;
        static uint64_t last;
        if (hle_frame >= last + 1200) {
            last = hle_frame;
            LOG("RINGCPY f%llu: memcpy %.1f MB/s (%llu KB, %llu), sceClibMemcpy %.1f (%llu KB), NEON 192 %.1f (%llu KB), "
                "NEON 448 %.1f (%llu KB)\n", (unsigned long long)hle_frame,
                rc_us[0] ? (double)rc_b[0] / rc_us[0] : 0.0, (unsigned long long)(rc_b[0] >> 10), (unsigned long long)rc_n[0],
                rc_us[1] ? (double)rc_b[1] / rc_us[1] : 0.0, (unsigned long long)(rc_b[1] >> 10),
                rc_us[2] ? (double)rc_b[2] / rc_us[2] : 0.0, (unsigned long long)(rc_b[2] >> 10),
                rc_us[3] ? (double)rc_b[3] / rc_us[3] : 0.0, (unsigned long long)(rc_b[3] >> 10));
            memset(rc_us, 0, sizeof rc_us); memset(rc_b, 0, sizeof rc_b); memset(rc_n, 0, sizeof rc_n);
        }
        return;
    }
    switch (ff12_ringcpy) {
    case 1: sceClibMemcpy(d, s, n); break;
    case 2: cpy_neon(d, s, n, 0); break;
    case 3: cpy_neon(d, s, n, 1); break;
    default: memcpy(d, s, n); break;
    }
}
static void membench(void)
{
    const uint32_t DB = 8u << 20, TOT = 24u << 20;
    uint8_t *dst = (uint8_t *)memalign(64, DB);
    if (!dst) { LOG("MEMBENCH: no memory\n"); return; }
    static const char *nm[5] = {"newlib memcpy", "sceClibMemcpy", "NEON pld 192", "NEON pld 448", "check"};
    static const uint32_t pc[3] = {2048, 16384, 65536};
    for (int rep = 0; rep < 2; rep++)
        for (int pi = 0; pi < 3; pi++)
            for (int v = 0; v < 4; v++) {
                uint32_t so = (uint32_t)(v * 5 + pi * 3 + rep) << 20, dofs = 0;   /* (a source not just read) */
                SceUInt64 t0 = sceKernelGetProcessTimeWide();
                for (uint32_t done = 0; done < TOT; done += pc[pi]) {
                    const uint8_t *src = hle_ram + ((so + done) & ((24u << 20) - 1)) + (1u << 20);
                    uint8_t *d = dst + dofs;
                    if (v == 0) memcpy(d, src, pc[pi]);
                    else if (v == 1) sceClibMemcpy(d, src, pc[pi]);
                    else cpy_neon(d, src, pc[pi], v == 3);
                    dofs = (dofs + pc[pi]) & (DB - 1);
                }
                SceUInt64 dt = sceKernelGetProcessTimeWide() - t0;
                LOG("MEMBENCH rep %d piece %u %s: %.1f MB/s (%llu us for %u MB)\n", rep, pc[pi], nm[v],
                    dt ? (double)TOT / (double)dt : 0.0, (unsigned long long)dt, TOT >> 20);
            }
    {   /* the NEON copies give the same bytes */
        cpy_neon(dst, hle_ram + (1u << 20), 65536 + 48, 1);
        LOG("MEMBENCH check: %s\n", memcmp(dst, hle_ram + (1u << 20), 65536 + 48) ? "DIFFERENT" : "same bytes");
    }
    free(dst);
}

/* (raba) --gfxprio N: the VIF1 and GS threads' priority (was 0x10000100, the game thread's). Below the game's
   (e.g. 0x10000108), a sound mixer boosted between the two (--sndboost 0x10000104) takes an idle core or VIF1's / the
   GS thread's time, never the game thread's (cores 0-2, --sndmask 0x70000) */
int ff12_gfxprio = 0x10000108;                     /* (raba 2026-11-04: Vita default, with --sndboost 0x10000104 in
                                                      the pack's default options; device g6 whole 82.8 -> 84.3 %, bazaar
                                                      72.9 -> 74.3, g2 / g5 not slower) */
static int gq_start(void)
{
    if (started) return 1;
    if (ff12_membench) { ff12_membench = 0; membench(); }
    LOG("GS threads: --gfxprio 0x%x (the VIF1 and GS threads)\n", (unsigned)ff12_gfxprio);
    LOG("GS threads: --ringcpy %d (the ring copy: %s)\n", ff12_ringcpy, ff12_ringcpy == 1 ? "sceClibMemcpy" :
        ff12_ringcpy == 2 ? "NEON, pld 192" : ff12_ringcpy == 3 ? "NEON, pld 448" : "memcpy");
    if (failed) return 0;
    int split = ff12_gfxq_on == 2;
    extern int ff12_gfxq_kb;                       /* --gfxqkb: the game's ring (a power of two, 1 MB at least) */
    uint32_t q1b = 1u << 20;
    while (q1b < (uint32_t)ff12_gfxq_kb << 10 && q1b < Q_BYTES) q1b <<= 1;
    uint32_t q2b = Q_BYTES;                        /* (--ring2 bit 2: ring 2 of 1 MB, bit 4: 2 MB - less in flight, more of
                                                      it in L2; the VIF1 thread waits for room sooner) */
    { extern int ff12_rtprof; if (ff12_rtprof) ff12_rtkind = 1; }   /* (--rtprof's sampler reads the kind bytes) */
    ff12_ring2_on();
    if (ff12_ring2 & 6) q2b = (ff12_ring2 & 2) ? 1u << 20 : 2u << 20;
    if (split) LOG("GS threads: ring 2 %u KB (--ring2 %d)\n", q2b >> 10, ff12_ring2);
    int ok = q_init(&q1, "ff12_q1", q1b) && (!split || q_init(&q2, "ff12_q2", q2b));
    sem_present = sceKernelCreateSema("ff12_present", 0, 0, 1, NULL);
    if (ok && split) {
        th_gs = sceKernelCreateThread("ff12_gs", gs_main, ff12_gfxprio, (SceSize)ff12_gfxstack_kb << 10, 0, SCE_KERNEL_CPU_MASK_USER_2, NULL);
        ok = th_gs >= 0;
        if (ok) ff12_gs_fwd = 1;                   /* before either thread runs */
    }
    if (ok) th_vif = sceKernelCreateThread("ff12_vif", vif_main, ff12_gfxprio, (SceSize)ff12_gfxstack_kb << 10, 0, SCE_KERNEL_CPU_MASK_USER_1, NULL);
    {   /* (the core's thread list: --eeprof's cpu line) */
        extern void hle_vita_thr_note(const char *, SceUID) __attribute__((weak));
        if (hle_vita_thr_note) { hle_vita_thr_note("gs", th_gs); hle_vita_thr_note("vif1", th_vif); }
    }
    ok = ok && th_vif >= 0 && sem_present >= 0;
    if (ok && split) ok = sceKernelStartThread(th_gs, 0, NULL) >= 0;
    if (ok) ok = sceKernelStartThread(th_vif, 0, NULL) >= 0;
    if (!ok) {
        LOG("GS threads: NOT started (%08x %08x); graphics stay on the game's thread\n", (unsigned)th_vif, (unsigned)th_gs);
        ff12_gfxq_on = ff12_gs_fwd = 0;
        failed = 1;
        return 0;
    }
    started = 1;
    return 1;
}

/* ------------------------------------------------------------------ the game's thread */
/* hle_pack_gfx's channels 1 and 2 when the threads are on: 1 = queued */
static uint64_t put_by_id[8];                      /* (stats) data bytes queued by the DMA tag id before them */
static unsigned put_id;
static uint64_t put_ref_kind[3];
static uint32_t put_tagcmd;
static uint64_t put_ref_cmd[128][3];               /* (stats) by the first VIF code, then UNPACK / DIRECT / other next */
/* --dmaimgq N: the VIF1 thread keeps up - ring 1 holds at most N KB it has not taken (published + the open batch);
   else --dmaimg copies (a reference read later only adds waits when the VIF1 thread is the limit) */
/* --dmaimgslack N (batch 5 D2): the room limit applies only while the VIF1 thread's idle share over the last 16 observed
   vblanks is below N % (a VIF1 thread with slack takes references without limit; a VIF1-bound scene keeps the rule).
   Timing only: the writer waits and the vblank-age rule keep reads before writes whatever this answers */
extern int ff12_dmaimg_slack, ff12_dmaimg_resvif;
static int di_idle_pct(void)                       /* the VIF1 thread's idle share (%) over the last 16 observed vblanks (-1: not yet known) */
{
    static uint32_t fr = ~0u, pos;
    static uint64_t ts[16], idl[16];
    static int pct = -1;
    if (fr != (uint32_t)hle_frame) {
        fr = (uint32_t)hle_frame;
        const uint64_t t = now_us(), id = st_vif.idle;
        const uint64_t dt = t - ts[pos & 15], di = id - idl[pos & 15];   /* (the slot written 16 observations ago) */
        pct = ts[pos & 15] && dt > 0 ? (int)(di * 100u / dt) : -1;
        ts[pos & 15] = t; idl[pos & 15] = id; pos++;
        if (pct >= 0) ff12_di_st[32 + (pct > 99 ? 9 : pct / 10)]++;     /* (stats: the histogram, 10 % steps) */
    }
    return pct;
}
static int di_slack(void)
{
    const int p = di_idle_pct();
    return p >= 0 && p >= ff12_dmaimg_slack;
}
static int di_room(void)
{
    if (ff12_dmaimg_q <= 0) return 1;
    if (ff12_dmaimg_slack > 0 && di_slack()) return 1;
    uint32_t held = q1.head - q1.tail + b1.used;
    if (held <= (uint32_t)ff12_dmaimg_q << 10) return 1;
    ff12_di_st[24]++;
    return 0;
}
int ff12_gfxq_di_room(void) { return di_room(); }   /* (--uiup, ff12_uinat.c) */
/* --dmaimgres (batch 8 G2, ff12_dmaimg.h): the records by reference not yet run, in serial order (the game thread's list;
   a record's state word is its header's third word: 0 queued, 1 taken by the VIF1 thread, 2 being copied, 3 copied -
   the fourth word then the copy's address), and the arena the copies go to (a byte ring; a copy freed when its record
   has run, in allocation order). A record's ring bytes stay put until the VIF1 thread has run it (only this thread
   reserves ring 1, and the tail passes a record only after its serial is published), so the list may point into them */
typedef struct { uint32_t ser, pa, nb; uint32_t *h; uint32_t fl; } ResEnt;   /* (fl: --prefcen, a flush record) */
#define RES_N 8192u
static ResEnt *res_q;
static uint32_t res_h, res_t, res_dl;              /* the list: head, tail, the deadline's scan position */
typedef struct { uint32_t ser, end; } ResAl;
static ResAl *res_al;                              /* the arena's allocations, oldest first */
static uint32_t res_alh, res_alt;
static uint8_t *res_a;
static uint32_t res_asz, res_ah, res_at;           /* the arena: size (a power of two), head, tail (bytes, mod 2^32) */
static int res_ok(void)
{
    static int st = -1;
    if (st >= 0) return st;
    uint32_t kb = ff12_dmaimg_res == 1 ? 4096u : (uint32_t)ff12_dmaimg_res, sz = 1u << 16;
    while (sz < (kb << 10) && sz < (64u << 20)) sz <<= 1;
    res_q = malloc(RES_N * sizeof *res_q);
    res_al = malloc(RES_N * sizeof *res_al);
    res_a = memalign(64, sz);
    st = res_q && res_al && res_a;
    if (st) res_asz = sz;
    else { free(res_q); free(res_al); free(res_a); LOG("GS: --dmaimgres: no memory for the arena (%u KB): off\n", sz >> 10); }
    return st;
}
static void res_retire(void)
{
    mb();                                          /* (the serial after the tail the ring was reserved against) */
    const uint32_t done = ff12_di_done;
    while (res_t != res_h && (int32_t)(res_q[res_t & (RES_N - 1)].ser - done) <= 0) res_t++;
    if ((int32_t)(res_dl - res_t) < 0) res_dl = res_t;
    while (res_alt != res_alh && (int32_t)(res_al[res_alt & (RES_N - 1)].ser - done) <= 0)
        res_at = res_al[res_alt++ & (RES_N - 1)].end;
}
static uint8_t *res_alloc(uint32_t nb, uint32_t ser)
{
    nb = (nb + 63u) & ~63u;
    if (res_alh - res_alt >= RES_N || nb > res_asz) return NULL;
    uint32_t off = res_ah & (res_asz - 1), skip = off + nb > res_asz ? res_asz - off : 0;
    if (res_asz - (res_ah - res_at) < skip + nb) return NULL;
    res_ah += skip;
    uint8_t *p = res_a + (res_ah & (res_asz - 1));
    res_ah += nb;
    res_al[res_alh++ & (RES_N - 1)] = (ResAl){ser, res_ah};
    if (res_ah - res_at > ff12_di_st[31]) ff12_di_st[31] = res_ah - res_at;
    return p;
}
/* one record: 1 = copied (or the VIF1 thread has it no more), 0 = wait for it (taken: being read now; or no arena room) */
static int res_one(const ResEnt *e)
{
    uint32_t v = __atomic_load_n(&e->h[2], __ATOMIC_ACQUIRE);
    if (v == 3u) return 1;
    if (v != 0u) return 0;
    const uint32_t ah = res_ah, alh = res_alh;
    uint8_t *p = res_alloc(e->nb, e->ser);
    if (!p) { ff12_di_st[28]++; return 0; }
    if (!__atomic_compare_exchange_n(&e->h[2], &v, 2u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        res_ah = ah, res_alh = alh;                /* (taken meanwhile: the allocation given back) */
        return v == 3u;
    }
    uint8_t es = ff12_eep_sub;
    ff12_eep_sub = EEP_S_COPY;
    ring_cpy(p, hle_ram + e->pa, e->nb);
    ff12_eep_sub = es;
    e->h[3] = (uint32_t)(uintptr_t)p;
    __atomic_store_n(&e->h[2], 3u, __ATOMIC_RELEASE);
    ff12_di_st[25]++;
    ff12_di_st[26] += e->nb;
    return 1;
}
/* (uinat5 S4b, --uinat2 bit 8) --uiup's REF data by reference on the rescue list when --dmaimg's plain rule (not behind,
   ring room) says no: the same rule as ff12_gfxq_put's (--dmaimgres on, VIF1 idle share as --dmaimgresvif, list room);
   h: the item's 16-byte header {bytes, serial, state, copy} inside ring 1 (it stays put until the VIF1 thread runs it) */
int ff12_gfxq_res_now(uint32_t k)
{
    if (!ff12_dmaimg_res || !res_ok()) return 0;
    if (ff12_dmaimg_resvif > 0) { const int p = di_idle_pct(); if (p < 0 || p < ff12_dmaimg_resvif) return 0; }
    if (res_h - res_t + k > RES_N) res_retire();
    return res_h - res_t + k <= RES_N;
}
uint32_t ff12_gfxq_res_add(uint32_t pa, uint32_t nb, uint32_t *h)
{
    const uint32_t s = ff12_di_mark_listed(pa, nb);
    h[0] = nb; h[1] = s; h[2] = 0; h[3] = 0;
    res_q[res_h++ & (RES_N - 1)] = (ResEnt){s, pa, nb, h, 0};
    return s;
}
void ff12_gfxq_di_rescue(uint32_t need, uint32_t pa, uint32_t n)
{
    if (!res_q) { ff12_gfxq_di_wait(need); return; }
    uint64_t t0 = now_us();
    res_retire();
    const int pc = ff12_prefcen;                   /* (--prefcen: the split) */
    uint64_t *P = pc_st[n ? 1 : 0];
    const uint64_t c25 = ff12_di_st[25], c26 = ff12_di_st[26];
    if (pc) { P[0]++; P[19] += need - ff12_di_done; }
    const uint32_t b0 = pa >> DI_SHIFT, b1e = n ? (pa + n - 1) >> DI_SHIFT : 0;
    uint32_t wait = 0;                             /* the newest serial still to wait for */
    extern int ff12_pref;                          /* (lane PREF --pref bit 3: a record the VIF1 thread is running is not
                                                      waited for at once; the later ones are copied first, then the wait) */
    const int defer = (ff12_pref & 8) != 0;
    uint32_t tk = 0;                               /* (defer: the newest taken serial passed over) */
    uint32_t i = n ? res_t : res_dl;
    for (; i != res_h; i++) {
        const ResEnt *e = &res_q[i & (RES_N - 1)];
        if ((int32_t)(e->ser - need) > 0) break;
        if (n && (b1e < e->pa >> DI_SHIFT || b0 > (e->pa + e->nb - 1) >> DI_SHIFT)) continue;   /* (not this writer's) */
        if (pc) {
            const uint32_t v = __atomic_load_n(&e->h[2], __ATOMIC_ACQUIRE);
            if (v == 0u) {
                if (e->fl) { P[5]++; P[6] += e->nb; }
                if (b1.r && (const uint8_t *)e->h >= (const uint8_t *)(b1.r + 1) && (const uint8_t *)e->h < (const uint8_t *)(b1.r + 1) + b1.used) P[7]++;
            }
        }
        if (res_one(e)) continue;
        if (defer && __atomic_load_n(&e->h[2], __ATOMIC_ACQUIRE) == 1u) { tk = e->ser; if (pc) P[23]++; continue; }
        if (__atomic_load_n(&e->h[2], __ATOMIC_ACQUIRE) == 1u) ff12_di_st[27]++;
        uint64_t tw = 0;
        if (pc) { tw = now_us(); P[8]++; if (pc_v1r2) P[10]++; if (pc_v1dref) P[11]++; if (e->fl) P[21]++; }
        ff12_gfxq_di_wait(e->ser);                 /* (it runs now, or the arena is full: then every record before it
                                                      has run when this returns) */
        if (pc) { tw = now_us() - tw; P[9] += tw; P[tw < 50 ? 12 : tw < 200 ? 13 : tw < 1000 ? 14 : tw < 4000 ? 15 : 16]++; }
        res_retire();
        if ((int32_t)(i - res_t) < 0) i = res_t - 1;
    }
    if (tk && (int32_t)(tk - ff12_di_done) > 0) {  /* (defer: the taken ones run by now, or waited for here) */
        ff12_di_st[27]++;
        uint64_t tw = 0;
        if (pc) { tw = now_us(); P[8]++; if (pc_v1r2) P[10]++; if (pc_v1dref) P[11]++; }
        ff12_gfxq_di_wait(tk);
        if (pc) { tw = now_us() - tw; P[9] += tw; P[tw < 50 ? 12 : tw < 200 ? 13 : tw < 1000 ? 14 : tw < 4000 ? 15 : 16]++; }
        res_retire();
    }
    if (!n) res_dl = i;                            /* (every record up to need handled: the next deadline starts here) */
    {   /* the serials that are not on the list (the UI's references): waited for as before */
        const uint32_t done = ff12_di_done, m = ff12_di_fs_n < DI_FS ? ff12_di_fs_n : DI_FS;
        uint32_t k = 0;
        for (; k < m; k++) {
            const uint32_t s = ff12_di_fs[(ff12_di_fs_n - 1 - k) & (DI_FS - 1)];
            if ((int32_t)(s - done) <= 0) break;
            if ((int32_t)(s - need) <= 0) { wait = s; break; }
        }
        if (k == m && m == DI_FS && ff12_di_fs_n > DI_FS) wait = need;   /* (older ones not kept: the whole range) */
    }
    if (wait && (int32_t)(wait - ff12_di_done) > 0) {
        uint64_t tw = pc ? now_us() : 0;
        if (pc) { P[17]++; if (pc_v1r2) P[22]++; }
        ff12_gfxq_di_wait(wait);
        if (pc) P[18] += now_us() - tw;
    }
    const uint64_t dt = now_us() - t0;
    ff12_di_st[30] += dt;
    if (pc) { P[1] += dt; P[3] += ff12_di_st[25] - c25; P[4] += ff12_di_st[26] - c26; }
}
/* --prefcen 1: the census lines (ff12_dmaimg.c ff12_di_log, every 600 vblanks) */
void ff12_pref_log(void)
{
    if (!ff12_prefcen) return;
    for (int k = 0; k < 2; k++) {
        const uint64_t *P = pc_st[k];
        LOG("PREFCEN f%llu %s: calls %llu, %llu ms (waits for a taken record %llu = %llu ms [VIF1 in a ring-2 wait %llu, inside a "
            "by-ref record %llu, flush record %llu; <50us %llu <200 %llu <1ms %llu <4ms %llu more %llu], unlisted waits %llu = %llu ms "
            "[ring-2 %llu], taken passed over %llu); copied %llu (%llu KB), of them flush records seen unrun %llu (%llu KB), in the open batch %llu; serials behind at the call %.1f\n",
            (unsigned long long)hle_frame, k ? "writers" : "deadline", (unsigned long long)P[0], (unsigned long long)(P[1] / 1000),
            (unsigned long long)P[8], (unsigned long long)(P[9] / 1000), (unsigned long long)P[10], (unsigned long long)P[11],
            (unsigned long long)P[21], (unsigned long long)P[12], (unsigned long long)P[13], (unsigned long long)P[14],
            (unsigned long long)P[15], (unsigned long long)P[16], (unsigned long long)P[17], (unsigned long long)(P[18] / 1000),
            (unsigned long long)P[22], (unsigned long long)P[23], (unsigned long long)P[3], (unsigned long long)(P[4] >> 10), (unsigned long long)P[5],
            (unsigned long long)(P[6] >> 10), (unsigned long long)P[7], P[0] ? (double)P[19] / (double)P[0] : 0.0);
    }
    char b[700]; int m = snprintf(b, sizeof b, "PREFCEN f%llu VIF1 lag of the flush's by-ref records (quarter vblanks 0..9.75, 10+; rescued %llu):",
                                  (unsigned long long)hle_frame, (unsigned long long)pc_v1resc);
    for (int q = 0; q < 41; q++) m += snprintf(b + m, sizeof b - (size_t)m, " %llu", (unsigned long long)pc_v1lag[q]);
    LOG("%s\n", b);
}
int ff12_gfxq_put(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    if (!ff12_gfxq_on || !gq_start()) return 0;
    if (tag) {
        put_id = (tag[3] >> 4) & 7u;
        uint32_t w2, w3;                           /* (stats) the tag's VIF codes: the second, else the first */
        memcpy(&w2, tag + 8, 4); memcpy(&w3, tag + 12, 4);
        put_tagcmd = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu;
        uint32_t pa = (uint32_t)ch | (ff12_pinkfb && ff12_pink_this ? PINK_A : 0u);   /* (--pinkfb: bit 9) */
        uint8_t *bd = bat_item(&q1, &b1, R_TAG, pa, 16, 0, hle_frame);
        if (bd) { memcpy(bd, tag, 16); return 1; }
        Rec *r = q_reserve(&q1, rec_bytes(16));
        r->kind = R_TAG; r->a = pa; r->nb = 16; r->frame = hle_frame;
        memcpy(r + 1, tag, 16);
        q_publish(&q1, rec_bytes(16));
        return 1;
    }
    put_by_id[put_id] += 16ull * n;
    if (put_id == 3) {                             /* (stats) a REF's data by its first VIF code: DIRECT, UNPACK, other */
        uint32_t cmd = put_tagcmd;
        put_ref_kind[cmd == 0x50 || cmd == 0x51 ? 0 : cmd >= 0x60 ? 1 : 2] += 16ull * n;
        put_ref_cmd[cmd][0] += 16ull * n;
    }
    static int tg = -1;                            /* --texgen: REF'd data marked (their read stamp: the record's vblank) */
    if (tg < 0) tg = ff12_texgen_on() > 0;
    uint32_t ca = (uint32_t)ch | (tg && hle_pack_gfx_ref ? TG_A_REF : 0u) | (uint32_t)ff12_prod_g << 16 | (ff12_pinkfb && ff12_pink_this ? PINK_A : 0u);   /* (--pinkfb: bit 9) (census2: the
                                                      producer in bits 16-23; the consumers take a & 0xFF, a & TG_A_REF) */
    int res = 0;                                   /* --dmaimgres: every one by reference, on the rescue list (--dmaimgresvif N: only
                                                      while the VIF1 thread's idle share is N % or more; else as without it) */
    int resoff = 0;
    if (ff12_dmaimg_res && ff12_dmaimg_resvif > 0) {
        const int p = di_idle_pct();
        resoff = p < 0 || p < ff12_dmaimg_resvif;
        ff12_di_st[42 + resoff]++;
    }
    if (ff12_di_cur && ff12_dmaimg_res && !resoff && res_ok()) {
        if (res_h - res_t + n / (Q_CHUNK / 16) + 1 > RES_N) res_retire();
        if (res_h - res_t + n / (Q_CHUNK / 16) + 1 <= RES_N) res = 1;
        else ff12_di_st[29]++;                     /* (the list full: copied) */
    }
    if (ff12_di_cur && (res || ((!ff12_dmaimg_res || resoff) && !ff12_di_behind() && di_room()))) {   /* --dmaimg: by reference (the same
                                                      pieces as the copies below) */
        static uint32_t vcnt;
        const int chk = ff12_dmaimg_on() == 2;
        while (n) {
            uint32_t k = n < Q_CHUNK / 16 ? n : Q_CHUNK / 16, nb = 16 * k, pa = (uint32_t)(data - hle_ram);
            uint32_t hdr[4] = {nb, res ? ff12_di_mark_listed(pa, nb) : ff12_di_mark(pa, nb), 0, 0};
            int cp = chk || (ff12_dmaimg_verify > 0 && ++vcnt % (uint32_t)ff12_dmaimg_verify == 0);
            uint32_t kind = cp ? R_DCHK : R_DREF, pb = cp ? 16 + nb : 16;
            uint8_t *bd = bat_item(&q1, &b1, kind, ca, pb, (uint64_t)(uintptr_t)data, hle_frame);
            Rec *r = NULL;
            if (!bd) {
                r = q_reserve(&q1, rec_bytes(pb));
                r->kind = kind; r->a = ca; r->nb = pb; r->frame = hle_frame; r->b = (uint64_t)(uintptr_t)data; r->pad = 0;
                bd = (uint8_t *)(r + 1);
            }
            memcpy(bd, hdr, 16);
            if (res) { extern int ff12_prec_in; res_q[res_h++ & (RES_N - 1)] = (ResEnt){hdr[1], pa, nb, (uint32_t *)(void *)bd, (uint32_t)ff12_prec_in}; }
            if (ff12_prefcen) { extern int ff12_prec_in;   /* (--prefcen: the flush's records carry their hand-on time) */
                const uint32_t pv = ff12_prec_in ? ((uint32_t)(hle_vtime >> 6) & ~1u) | 1u : 0u;
                if (r) r->pad = pv; else ((Item *)(void *)bd - 1)->pad = pv; }
            if (cp) {
                uint8_t es = ff12_eep_sub;
                ff12_eep_sub = EEP_S_COPY;
                memcpy(bd + 16, data, nb);
                ff12_eep_sub = es;
            }
            if (r) q_publish(&q1, rec_bytes(pb));
            data += nb;
            n -= k;
        }
        return 1;
    }
    while (n) {
        uint32_t k = n < Q_CHUNK / 16 ? n : Q_CHUNK / 16;
        uint8_t *bd = bat_item(&q1, &b1, R_DATA, ca, 16 * k, (uint64_t)(uintptr_t)data, hle_frame);
        if (bd) {                                  /* (--vif1fast: the copy's content named, in the item's pad) */
            uint8_t es = ff12_eep_sub;
            ff12_eep_sub = EEP_S_COPY;
            ring_cpy(bd, data, 16 * (size_t)k);
            ff12_eep_sub = es;
            if (k == n) { EEP_SUB(EEP_S_NOTE); ((Item *)bd - 1)->pad = ff12_chunk_note(data, bd, 16 * k); EEP_SUB_END(); }
            data += 16 * (size_t)k;
            n -= k;
            continue;
        }
        Rec *r = q_reserve(&q1, rec_bytes(16 * k));
        r->kind = R_DATA; r->a = ca; r->nb = 16 * k; r->frame = hle_frame; r->b = (uint64_t)(uintptr_t)data;
        uint8_t es = ff12_eep_sub;
        ff12_eep_sub = EEP_S_COPY;
        ring_cpy(r + 1, data, 16 * (size_t)k);
        ff12_eep_sub = es;
        { EEP_SUB(EEP_S_NOTE); r->pad = k == n ? ff12_chunk_note(data, (const uint8_t *)(r + 1), 16 * k) : 0; EEP_SUB_END(); }
        q_publish(&q1, rec_bytes(16 * k));
        data += 16 * (size_t)k;
        n -= k;
    }
    return 1;
}

/* --dmaimg: a writer of guest RAM waits until the VIF1 thread has run serial ser (the game thread) */
void ff12_gfxq_di_wait(uint32_t ser)
{
    uint8_t s = ff12_eep_sub;
    ff12_eep_sub = EEP_S_QWAIT;                    /* (--eeprof: "ring wait / wake") */
    bat_flush(&q1, &b1);                           /* (the record may sit in the open batch) */
    for (unsigned spin = 0; (int32_t)(ser - ff12_di_done) > 0; spin++) {
        if (spin < 4000) cpu_yield();
        else sceKernelDelayThread(50);
    }
    ff12_eep_sub = s;
}

/* --sweepfast 4 (ff12_shufhle.c): a sweep run's data - the VIF codes' quadword, then n copy packets equal to tmpl but for
   BITBLTBUF and TRXPOS (pr) - as one ring-1 record of 16 + 112 + 16 n bytes; the VIF1 side makes the data again
   (sweep1_do) and handles it as the R_DATA record it was. 1 = queued */
int ff12_gfxq_sweep1(const uint8_t *codes, const uint8_t *tmpl, const uint64_t *pr, uint32_t n)
{
    if (!ff12_gfxq_on || !gq_start() || !n || n > 256u) return 0;
    const uint32_t nb = 128u + 16u * n;
    const uint32_t ca = 1u | (uint32_t)ff12_prod_g << 16 | (ff12_pinkfb && ff12_pink_this ? PINK_A : 0u);
    uint8_t *o = bat_item(&q1, &b1, R_SWEEP1, ca, nb, 0, hle_frame);
    Rec *r = NULL;
    if (!o) {
        r = q_reserve(&q1, rec_bytes(nb));
        r->kind = R_SWEEP1; r->a = ca; r->nb = nb; r->frame = hle_frame; r->b = 0; r->pad = 0;
        o = (uint8_t *)(r + 1);
    }
    memcpy(o, codes, 16);
    memcpy(o + 16, tmpl, 112);
    memcpy(o + 128, pr, 16u * n);
    if (r) q_publish(&q1, rec_bytes(nb));
    put_by_id[put_id] += 16ull * (1u + 7u * n);
    return 1;
}
/* (the VIF1 thread) an R_SWEEP1 record's data made again and handled as its R_DATA record */
static void sweep1_do(uint32_t a, const uint8_t *d, uint32_t nb, uint64_t frame)
{
    static uint8_t buf[16 + 112 * 256] __attribute__((aligned(16)));
    const uint32_t n = (nb - 128u) / 16u;
    const uint64_t *pr = (const uint64_t *)(const void *)(d + 128);
    memcpy(buf, d, 16);
    for (uint32_t i = 0; i < n; i++) {
        uint8_t *o = buf + 16 + 112 * (size_t)i;
        memcpy(o, d + 16, 112);
        memcpy(o + 32, &pr[2 * i], 8); memcpy(o + 48, &pr[2 * i + 1], 8);
    }
    extern ptrdiff_t ff12_gfx_src_delta;
    ff12_gfx_src_delta = 0;
    ff12_prod_v = (uint8_t)(a >> 16);
    ff12_gfx_do((int)(a & 0xFF), NULL, buf, 1u + 7u * n, frame);
}

/* --cenv: a record of the game's thread for the VIF1 side, behind the transfers before it; 1 = queued */
int ff12_gfxq_cenv(const void *rec, uint32_t nb)
{
    if (!ff12_gfxq_on || !started) return 0;
    uint8_t *bd = bat_item(&q1, &b1, R_CENV, (uint32_t)ff12_prod_g << 16, nb, 0, hle_frame);   /* (census2: producer) */
    if (bd) { memcpy(bd, rec, nb); return 1; }
    Rec *r = q_reserve(&q1, rec_bytes(nb));
    r->kind = R_CENV; r->a = (uint32_t)ff12_prod_g << 16; r->nb = nb; r->frame = hle_frame; r->b = 0;
    memcpy(r + 1, rec, nb);
    q_publish(&q1, rec_bytes(nb));
    return 1;
}

/* --uinring (H4): need bytes of the open R_UIN item (one opened if none or full); NULL: not possible (the caller copies
   as before). ff12_gfxq_uin_end closes it (its bytes then go to the VIF1 side with the batch) */
#define UIN_CAP (B_CAP / 4 - 64u)
uint8_t *ff12_gfxq_uin_alloc(uint32_t need)
{
    if (!ff12_gfxq_on || !started || need > UIN_CAP) return NULL;
    if (uin_it && uin_used + need > UIN_CAP) uin_end_(0);
    if (!uin_it) {
        uint8_t *d = bat_item(&q1, &b1, R_UIN, (uint32_t)ff12_prod_g << 16, UIN_CAP, 0, hle_frame);
        if (!d) return NULL;
        uin_it = (Item *)d - 1;
        uin_used = 0;
        ff12_gfxq_uin_live = 1;
    }
    uint8_t *p = (uint8_t *)(uin_it + 1) + uin_used;
    uin_used += need;
    return p;
}
void ff12_gfxq_uin_end(void) { uin_end_(0); }
void ff12_gfxq_uin_stats(void)
{
    if (uin_st[0]) LOG("UINRING f%llu: items %llu (%llu KB written in place), closed by another writer %llu\n", (unsigned long long)hle_frame,
                       (unsigned long long)uin_st[0], (unsigned long long)(uin_st[1] >> 10), (unsigned long long)uin_st[2]);
}
/* --prec (ff12_prec.c): the particle flush's sprite packets written straight into an R_PREC item of ring 1's open
   batch (prec_it, prec_used bytes so far; closed by ff12_gfxq_prec_end, or by any other ring-1 writer: bat_item /
   bat_flush), for the VIF1 side in DMA order. NULL: not possible (the caller keeps them itself) */
#define PREC_CAP (B_CAP / 4 - 64u)
uint8_t *ff12_gfxq_prec_alloc(uint32_t need)
{
    if (!ff12_gfxq_on || !started || need > PREC_CAP) return NULL;
    if (prec_it && prec_used + need > PREC_CAP) prec_end_();
    if (!prec_it) {
        uint8_t *d = bat_item(&q1, &b1, R_PREC, (uint32_t)ff12_prod_g << 16, PREC_CAP, 0, hle_frame);
        if (!d) return NULL;
        prec_it = (Item *)d - 1;
        prec_used = 0;
    }
    uint8_t *p = (uint8_t *)(prec_it + 1) + prec_used;
    prec_used += need;
    return p;
}
void ff12_gfxq_prec_end(void) { prec_end_(); }
/* --uinat: the 2D module's items for the VIF1 side, behind the transfers before it; 1 = queued */
int ff12_gfxq_uin(const void *rec, uint32_t nb)
{
    if (!ff12_gfxq_on || !started) return 0;
    uint8_t *bd = bat_item(&q1, &b1, R_UIN, (uint32_t)ff12_prod_g << 16, nb, 0, hle_frame);
    if (bd) { memcpy(bd, rec, nb); return 1; }
    Rec *r = q_reserve(&q1, rec_bytes(nb));
    r->kind = R_UIN; r->a = (uint32_t)ff12_prod_g << 16; r->nb = nb; r->frame = hle_frame; r->b = 0;
    memcpy(r + 1, rec, nb);
    q_publish(&q1, rec_bytes(nb));
    return 1;
}

/* --sndmask -1 (batch 9 MX1; the core's adaptive mixer placement): once a present, over the last 16 presents - the GS thread
   (core 2) is the wall (idle share <= MX_GS %) while the VIF1 thread has slack (idle share >= MX_VIF %): the mixer runs on
   cores 0-1 only (0x30000); else on cores 0-2 (0x70000; 0x50000 cost g13 5 pt, and a VIF1-bound scene needs core 1).
   Timing only (the mixer's work is the same wherever it runs); the core limits a change to once a second */
#define MX_GS 8
#define MX_VIF 25
int hle_vita_snd_place(int mask);                  /* (core, hle_vita_audio.c: 0 when --sndmask is not -1) */
static void mx_tick(void)
{
    static int off;
    static uint32_t pos;
    static uint64_t ts[16], vi[16], gi[16];
    if (off) return;
    const uint64_t t = now_us(), v = st_vif.idle, g = st_gs.idle;
    const uint32_t k = pos++ & 15;
    const uint64_t dt = t - ts[k], dv = v - vi[k], dg = g - gi[k];
    const int ok = ts[k] && dt > 0;
    ts[k] = t; vi[k] = v; gi[k] = g;
    if (!ok) return;
    const int vp = (int)(dv * 100u / dt), gp = (int)(dg * 100u / dt);
    if (!hle_vita_snd_place(gp <= MX_GS && vp >= MX_VIF ? 0x30000 : 0x70000) && pos > 64) off = 1;
}

extern int ff12_pskip;                             /* --pskip N (pack_main.c) */
extern uint32_t ff12_pskip_n;
/* the platform's present (every second vblank): queued with the display registers as they are now; 1 = queued */
static void present_queue(Pst *pe);
int hle_pack_present_async(void (*fn)(void))
{
    if (!ff12_gfxq_on || !started) return 0;       /* (no graphics yet: the platform presents itself) */
    Pst *pe = NULL;                                /* (--pstl: this present's timeline entry) */
    if (__builtin_expect(ff12_pstl_f0 >= 0 || ff12_psrh_n, 0)) {
        static int rh_k;
        while (rh_k < ff12_psrh_n && (long long)hle_frame >= ff12_psrh_at[rh_k]) {   /* --psrh: the in-step check */
            uint64_t h = 1469598103934665603ull, hs = h;
            for (uint32_t i = 0; i < hle_ram_end; i += 8) { uint64_t w; memcpy(&w, hle_ram + i, 8); h = (h ^ w) * 1099511628211ull; }
            for (uint32_t i = 0; i < 0x4000u; i += 8) { uint64_t w; memcpy(&w, hle_spr + i, 8); hs = (hs ^ w) * 1099511628211ull; }
            LOG("PSRH f%llu (asked f%lld): ram %016llx spr %016llx vtime %llu\n", (unsigned long long)hle_frame,
                ff12_psrh_at[rh_k], (unsigned long long)h, (unsigned long long)hs, (unsigned long long)hle_vtime);
            rh_k++;
        }
        if (ff12_pstl_f0 >= 0) {
            if (pst_k0 < 0 && !pst && (long long)hle_frame >= ff12_pstl_f0) {
                if (ff12_pstl_n < 2) ff12_pstl_n = 2;
                if (ff12_pstl_n > 1024) ff12_pstl_n = 1024;
                pst = (Pst *)calloc((size_t)ff12_pstl_n, sizeof(Pst));
                if (pst) { mb(); pst_k0 = (int)pst_gseq; LOG("PSTL: window from f%llu, %d presents (present %u)\n", (unsigned long long)hle_frame, ff12_pstl_n, pst_gseq); }
                else ff12_pstl_f0 = -1;
            }
            pe = pst_at(pst_gseq);
            if (pe) {
                pe->g0 = sceKernelGetProcessTimeWide();
                pe->grun0 = pst_runclk();
                pe->frame = (uint32_t)hle_frame; pe->pq = (uint32_t)gq_presents;
                pe->q1f = q1.head - q1.tail; pe->q2f = q2.head - q2.tail;
                pe->wpres = game_wait_present; pe->wring1 = q1.wait_all; pe->wstore = game_wait_store;
                pe->diw = ff12_di_st[4]; pe->dvb = ff12_di_st[23];
            }
            if (pst_done == 1) {                   /* the GS thread drew the window's last present: the lines */
                pst_done = 2;
                const uint64_t t = pst[0].g0;
#define PR(x) (long long)((x) ? (int64_t)((x) - t) : -1)
                LOG("PSTL fields: i frame g0 g1 g2 v s0 s1 (us from the first entry) grun0 grun2 (game run clock, us) pq q1KB q2KB "
                    "gsidle vifidle wpres wring1 wstore diw dvb (cumulative us)\n");
                for (int i = 0; i < ff12_pstl_n; i++) {
                    const Pst *e = &pst[i];
                    LOG("PSTL %d %u %lld %lld %lld %lld %lld %lld %llu %llu %u %u %u %llu %llu %llu %llu %llu %llu %llu\n", i, e->frame,
                        PR(e->g0), PR(e->g1), PR(e->g2), PR(e->v), PR(e->s0), PR(e->s1), (unsigned long long)e->grun0,
                        (unsigned long long)e->grun2, e->pq, e->q1f >> 10, e->q2f >> 10, (unsigned long long)e->gsidle,
                        (unsigned long long)e->vifidle, (unsigned long long)e->wpres, (unsigned long long)e->wring1,
                        (unsigned long long)e->wstore, (unsigned long long)e->diw, (unsigned long long)e->dvb);
                }
#undef PR
                LOG("PSTL end\n");
            }
            pst_gseq++;
        }
    }
    { extern int ff12_m30_active; if (ff12_m30_active) { present_fn = fn; return 1; } }   /* (--menu30: the pack presents the
                                                      drawn menu frames itself, ff12_gfxq_m30_present) */
    /* --pskip (CATCHUP2, work/frameskip/CATCHUP2.md; default 1 = with --rtclock only): no present when the game drew no
       new frame since the last one - its pacer (fn_00219000) has not returned (0x56BF00 total VBlanks - 0x56BF10 VBlanks
       since the pacer's return unchanged) and the display registers are as presented. Under --rtclock the platform's
       present every second REAL vblank came 30 times a second while the game drew 15-18 frames: each repeat cost the GS
       thread a present and the game a present-slot wait. The pacer silent for 30+ vblanks (movies, loads): as before */
    if (ff12_pskip == 2 || (ff12_pskip == 1 && hle_rtpace_mode == 2)) {
        static const uint32_t da[5] = {0x12000000u, 0x12000070u, 0x12000080u, 0x12000090u, 0x120000A0u};
        static uint64_t last_d;
        static uint32_t last_x, have;
        uint32_t tot, cnt;
        memcpy(&tot, hle_ram + 0x56BF00u, 4);
        memcpy(&cnt, hle_ram + 0x56BF10u, 4);
        uint64_t d = 1469598103934665603ull;
        for (int k = 0; k < 5; k++) d = (d ^ hle_mem_read(NULL, da[k], 8)) * 1099511628211ull;
        const uint32_t x = tot - cnt;
        const int same = have && x == last_x && d == last_d && cnt < 30;
        last_x = x, last_d = d, have = 1;
        if (same) { ff12_pskip_n++; return 1; }    /* (handled: the platform does not present itself) */
    }
    present_fn = fn;
    present_queue(pe);
    return 1;
}
/* --menu30 (pack_main.c ff12_m30_check, the game thread): ring 1's R_M30 marker / a present of the frame the display
   registers show now (a drawn menu frame, just flipped); 0 = not possible (no threads, no platform present seen yet) */
int ff12_gfxq_m30_ok(void) { return ff12_gfxq_on && started && present_fn != NULL; }
int ff12_gfxq_m30(int drop)
{
    if (!ff12_gfxq_m30_ok()) return 0;
    bat_flush(&q1, &b1);
    Rec *r = q_reserve(&q1, rec_bytes(0));
    r->kind = R_M30; r->a = (uint32_t)drop; r->nb = 0; r->frame = hle_frame;
    q_publish(&q1, rec_bytes(0));
    return 1;
}
/* --c3gt (pack_main.c): a shadow-call marker into ring 1 behind the transfers before it; 0 = no threads (call directly) */
int ff12_gfxq_c3gt(uint32_t a)
{
    if (!ff12_gfxq_on || !started) return 0;
    bat_flush(&q1, &b1);
    Rec *r = q_reserve(&q1, rec_bytes(0));
    r->kind = R_C3GT; r->a = a; r->nb = 0; r->frame = hle_frame; r->b = 0;
    q_publish(&q1, rec_bytes(0));
    return 1;
}
int ff12_gfxq_m30_present(void)
{
    if (!ff12_gfxq_m30_ok()) return 0;
    present_queue(NULL);
    return 1;
}
static void present_queue(Pst *pe)
{
    bat_flush(&q1, &b1);                           /* the frame's transfers on their way before the present */
    static uint64_t waits, wait_us;
    if (gq_presents >= GQ_AHEAD) {                 /* the game waits for the drawing */
        SceUInt64 t0 = sceKernelGetProcessTimeWide();
        ff12_eep_wait = EEP_W_PRESENT;             /* (--eeprof) */
        for (;;) {
            present_wait = 1;
            mb();
            if (gq_presents < GQ_AHEAD) { present_wait = 0; break; }
            sceKernelWaitSema(sem_present, 1, NULL);
            if (gq_presents < GQ_AHEAD) break;
        }
        waits++;
        uint64_t dt = (uint64_t)(sceKernelGetProcessTimeWide() - t0);
        wait_us += dt;
        game_wait_present += dt;
        ff12_eep_wait = 0;
    }
    if (__builtin_expect(pe != NULL, 0)) pe->g1 = sceKernelGetProcessTimeWide();
    static unsigned np;
    if (++np % 600 == 0) {                         /* every 600 presents: who waited for whom */
        LOG("GS threads: stacks used: VIF1 %u KB, GS %u KB of %u KB (--gfxstack)\n", stk_used_kb(&stk_vif),
            stk_used_kb(&stk_gs), (unsigned)ff12_gfxstack_kb);
        LOG("GS threads: the game waited for the drawing %llu times, %llu ms; queued %llu MB in %llu records; VIF1 "
            "thread -> GS thread %llu MB in %llu records, the VIF1 thread waited for room %llu times, %llu ms\n",
            (unsigned long long)waits, (unsigned long long)(wait_us / 1000), (unsigned long long)(q1.bytes >> 20),
            (unsigned long long)q1.recs, (unsigned long long)(q2.bytes >> 20), (unsigned long long)q2.recs,
            (unsigned long long)q2.waits, (unsigned long long)(q2.wait_us / 1000));
        if (ff12_gfxq_batch)
            LOG("GS threads: --gfxbatch: %llu batch records, %llu items\n", (unsigned long long)bat_recs,
                (unsigned long long)bat_items);
        LOG("GS threads: queued data by the tag before it (MB): refe %llu cnt %llu next %llu ref %llu refs %llu call %llu ret %llu end %llu\n",
            (unsigned long long)(put_by_id[0] >> 20), (unsigned long long)(put_by_id[1] >> 20), (unsigned long long)(put_by_id[2] >> 20),
            (unsigned long long)(put_by_id[3] >> 20), (unsigned long long)(put_by_id[4] >> 20), (unsigned long long)(put_by_id[5] >> 20),
            (unsigned long long)(put_by_id[6] >> 20), (unsigned long long)(put_by_id[7] >> 20));
        LOG("GS threads: REF data by the tag's VIF code (MB): DIRECT %llu, UNPACK %llu, other %llu\n",
            (unsigned long long)(put_ref_kind[0] >> 20), (unsigned long long)(put_ref_kind[1] >> 20),
            (unsigned long long)(put_ref_kind[2] >> 20));
        memset(put_by_id, 0, sizeof put_by_id);
        memset(put_ref_kind, 0, sizeof put_ref_kind);
        for (int k = 0; k < 128; k++)
            if ((put_ref_cmd[k][0] | put_ref_cmd[k][1] | put_ref_cmd[k][2]) >> 20)
                LOG("GS threads: REF data, tag VIF code %02x: %llu MB\n", k, (unsigned long long)(put_ref_cmd[k][0] >> 20));
        memset(put_ref_cmd, 0, sizeof put_ref_cmd);
        tst_log("VIF1", &st_vif);
        if (ff12_gs_fwd) tst_log("GS", &st_gs);
        waits = wait_us = 0;
        q1.bytes = q1.recs = q2.bytes = q2.recs = q2.waits = q2.wait_us = 0;
    }
    mx_tick();
    Rec *r = q_reserve(&q1, rec_bytes(40));
    r->kind = R_PRESENT; r->a = 0; r->nb = 40; r->frame = hle_frame;
    static const uint32_t a[5] = {0x12000000u, 0x12000070u, 0x12000080u, 0x12000090u, 0x120000A0u};
    uint64_t *regs = (uint64_t *)(r + 1);
    for (int k = 0; k < 5; k++) regs[k] = hle_mem_read(NULL, a[k], 8);
    __sync_fetch_and_add(&gq_presents, 1);
    q_publish(&q1, rec_bytes(40));
    if (__builtin_expect(pe != NULL, 0)) { pe->g2 = sceKernelGetProcessTimeWide(); pe->grun2 = pst_runclk(); }
}

/* sceGsExecStoreImage with the threads running (pack_main.c ff12_gs_storeimage): a record behind every transfer the
   game sent before the call, done where the GS work is done; the game waits until it is (the destination is the
   game's memory). -1: the threads are not running - the caller reads GS memory itself */
/* --storelag N (licboard, default 0; NOT exact - an effect a frame late): a capture the game repeats every frame (the
   same rectangle into the same buffer within N vblanks of the last: the party-change message's blurred, desaturated
   background is a 128 x 112 CT24 copy of the frame read back at 2e00 each present, the EE then filters and re-uploads
   it) gets the previous one's pixels at once and the new read is queued behind the GS work without the game waiting
   for it (into a buffer of its own, waited for at the next capture). The wait it saves drained the whole pipeline each
   present (device party replay f6550-7050: the game waited 7.9 ms a present, the VIF1 / GS threads idle after each).
   A capture that is not such a repeat (a scene transition's) or is small (< 16 KB: pixel probes) stays synchronous and exact */
extern int ff12_storelag;                          /* (pack_main.c) */
static struct { uint64_t bb, pos, rg, frame; size_t cap; uint8_t *buf; long res; int ok, nser, snap; uint8_t *dst; } sls[4];   /* (by rectangle:
                                                      the message captures two each present, 256 x 224 and 128 x 112) */
static int sl_pend;                                /* reads queued without a wait (each signals sem_store once) */
extern int ff12_qkgs;                              /* --qkgs N (lane QKGS; pack_main.c) */
static uint64_t qk_n[2];                           /* (--qkgs 2: GPU copies read; not ready in time - the old pixels) */
static uint64_t sl_lag, sl_sync;
FF12_FB(slsync, "storelag: synchronous capture", sl_sync)
long ff12_gfxq_store(uint64_t bb, uint64_t pos, uint64_t rg, uint8_t *dst, size_t cap)
{
    if (!ff12_gfxq_on || !started) return -1;
    if (sem_store < 0) sem_store = sceKernelCreateSema("ff12_store", 0, 0, 8, NULL);
    if (sem_store < 0) return -1;
    if (sl_pend) {                                 /* (--storelag: the last captures' reads, done by now as a rule) */
        SceUInt64 t0 = sceKernelGetProcessTimeWide();
        ff12_eep_wait = EEP_W_STORE;
        while (sl_pend) { sceKernelWaitSema(sem_store, 1, NULL); sl_pend--; }
        ff12_eep_wait = 0;
        game_wait_store += (uint64_t)(sceKernelGetProcessTimeWide() - t0);
        mb();
    }
    int si = -1;
    if (ff12_storelag > 0 || (ff12_qkgs & 1))
        for (int k = 0; k < 4; k++) {
            if (sls[k].buf && hle_frame - sls[k].frame > 60u) {   /* (a slot unused for a second: its copy freed - the
                                                      Vita's heap has ~2 MB to spare in golden 5; slots kept for every
                                                      transition capture ran it out at a map load) */
                free(sls[k].buf); sls[k].buf = NULL; sls[k].ok = 0;
            }
            if (sls[k].bb == bb && sls[k].pos == pos && sls[k].rg == rg && sls[k].cap == cap && sls[k].frame) si = k;
        }
    /* --qkgs bit 0 (lane QKGS): a repeat also within --qkgs >> 8 vblanks (default 16) once the same capture INTO THE SAME
       DESTINATION came twice in a row inside that window (the quickening's screen layer type 12 captures once a DRAWN
       frame into one buffer, 4-13 vblanks apart under frameskip, so --storelag 3 never took them: 284 synchronous
       captures, ~40-55 ms each). Captures into other buffers (the menu-open pair, the party message's alternating
       buffers: the same rectangle) keep the --storelag rule only. Bit 1: such a series' new capture copied on the GPU
       (store_do), read here at the next one - no read-back wait on the GS thread either */
    const uint64_t qk_win = (ff12_qkgs & 1) ? (uint64_t)((ff12_qkgs >> 8) ? (ff12_qkgs >> 8) : 16) : 0;
    const uint64_t lagw = qk_win > (uint64_t)ff12_storelag ? qk_win : (uint64_t)ff12_storelag;
    const int qk_ser = si >= 0 && qk_win && sls[si].dst == dst && sls[si].nser >= 2 && hle_frame - sls[si].frame <= qk_win;
    if (si >= 0 && sls[si].ok && sls[si].res > 0 && (hle_frame - sls[si].frame <= (uint64_t)ff12_storelag || qk_ser)) {
        int got = 0;
        if (sls[si].snap && qk_ep[si]) {           /* (--qkgs 2: the GPU's copy, waited for by its epoch only) */
            SceUInt64 t0 = sceKernelGetProcessTimeWide();
            ff12_eep_wait = EEP_W_STORE;
            got = ff12_gpu_store_fetch(qk_snap[si], qk_ep[si], bb, rg, dst, cap, 200000);
            ff12_eep_wait = 0;
            game_wait_store += (uint64_t)(sceKernelGetProcessTimeWide() - t0);
            qk_n[got ? 0 : 1]++;
        }
        if (!got) memcpy(dst, sls[si].buf, cap);   /* the previous capture now; this one's read behind the GS work */
        sls[si].frame = hle_frame;
        sls[si].nser = sls[si].dst == dst ? sls[si].nser + 1 : 0;
        sls[si].dst = dst;
        sls[si].snap = (ff12_qkgs & 2) && qk_ser;
        qk_ep[si] = 0;
        bat_flush(&q1, &b1);
        StoreReq q = {bb, pos, rg, (uint64_t)(uintptr_t)sls[si].buf, (uint64_t)cap, sls[si].snap ? (uint64_t)(si + 1) : 0};
        Rec *r = q_reserve(&q1, rec_bytes(sizeof q));
        r->kind = R_STORE; r->a = 0; r->nb = sizeof q; r->frame = hle_frame; r->b = 0;
        memcpy(r + 1, &q, sizeof q);
        q_publish(&q1, rec_bytes(sizeof q));
        sl_pend++;
        if ((++sl_lag & 1023) == 1 || (ff12_qkgs && (sl_lag & 63) == 1))
            LOG("STORELAG f%llu: %llu captures a frame late, %llu synchronous; --qkgs %d: GPU copies read %llu, not ready %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)sl_lag, (unsigned long long)sl_sync, ff12_qkgs,
                (unsigned long long)qk_n[0], (unsigned long long)qk_n[1]);
        return sls[si].res;
    }
    gs_store_split.t_enq = ff12_split_now();
    bat_flush(&q1, &b1);                           /* the transfers before it on their way first */
    StoreReq q = {bb, pos, rg, (uint64_t)(uintptr_t)dst, (uint64_t)cap, 0};
    Rec *r = q_reserve(&q1, rec_bytes(sizeof q));
    r->kind = R_STORE; r->a = 0; r->nb = sizeof q; r->frame = hle_frame; r->b = 0;
    memcpy(r + 1, &q, sizeof q);
    q_publish(&q1, rec_bytes(sizeof q));
    SceUInt64 t0 = sceKernelGetProcessTimeWide();
    ff12_eep_wait = EEP_W_STORE;                   /* (--eeprof) */
    sceKernelWaitSema(sem_store, 1, NULL);
    ff12_eep_wait = 0;
    game_wait_store += (uint64_t)(sceKernelGetProcessTimeWide() - t0);
    mb();
    if ((ff12_storelag > 0 || (ff12_qkgs & 1)) && store_res > 0 && cap >= 16384 && cap <= (256u << 10)) {   /* (--storelag: kept for a repeat;
                                                      not the small probes: golden 4's 8 x 8 reads at 1c00, several a
                                                      frame) */
        if (si < 0) {                              /* a slot: free, else the oldest */
            si = 0;
            for (int k = 0; k < 4; k++) {
                if (!sls[k].frame) { si = k; break; }
                if (sls[k].frame < sls[si].frame) si = k;
            }
        }
        /* a copy only for a repeat (the same rectangle again within N vblanks): the first of a kind keeps its key */
        int rep = sls[si].frame && sls[si].bb == bb && sls[si].pos == pos && sls[si].rg == rg && sls[si].cap == cap &&
                  hle_frame - sls[si].frame <= lagw;
        sls[si].nser = rep && sls[si].dst == dst ? sls[si].nser + 1 : 0;
        sls[si].dst = dst;
        sls[si].snap = 0;
        qk_ep[si] = 0;
        if (!rep) { free(sls[si].buf); sls[si].buf = NULL; sls[si].ok = 0; }
        else {
            if (!sls[si].buf || sls[si].cap < cap) { free(sls[si].buf); sls[si].buf = malloc(cap); }
            sls[si].ok = sls[si].buf != NULL;
            if (sls[si].ok) memcpy(sls[si].buf, dst, cap);
        }
        sls[si].bb = bb; sls[si].pos = pos; sls[si].rg = rg; sls[si].cap = cap; sls[si].res = store_res;
        sls[si].frame = hle_frame;
        sl_sync++;
    }
    return store_res;
}

/* the end of the run (the platform's exit, on the game's thread): the rings drained, the threads stopped; graphics go
   back to the calling thread */
void hle_pack_gfx_quiesce(void)
{
    if (!started) return;
    SceUID me = sceKernelGetThreadId();
    if (me == th_vif || me == th_gs) return;
    bat_flush(&q1, &b1);
    while (q1.tail != q1.head || (ff12_gs_fwd && q2.tail != q2.head)) sceKernelDelayThread(1000);
    q_stop = 1;
    mb();
    sceKernelSignalSema(q1.sem_data, 1);
    sceKernelWaitThreadEnd(th_vif, NULL, NULL);
    if (ff12_gs_fwd) { sceKernelSignalSema(q2.sem_data, 1); sceKernelWaitThreadEnd(th_gs, NULL, NULL); }
    started = 0;
    failed = 1;
    ff12_gfxq_on = ff12_gs_fwd = 0;
}

/* ------------------------------------------------------------------ the VIF1 thread -> the GS thread (--gsthread 2) */
FF12_HOT void ff12_gsq_gif(int path, const uint8_t *d, uint32_t nq)
{
    NP_PEND();
    while (nq) {
        uint32_t k = nq < Q_CHUNK / 16 ? nq : Q_CHUNK / 16;
        uint8_t *bd = bat_item(&q2, &b2, R_GIF, (uint32_t)path, 16 * k, 0, 0);
        if (bd) { memcpy(bd, d, 16 * (size_t)k); d += 16 * (size_t)k; nq -= k; continue; }
        Rec *r = q_reserve(&q2, rec_bytes(16 * k));
        r->kind = R_GIF; r->a = (uint32_t)path; r->nb = 16 * k; r->pad = GSRC();
        memcpy(r + 1, d, 16 * (size_t)k);
        q_publish(&q2, rec_bytes(16 * k));
        d += 16 * (size_t)k;
        nq -= k;
    }
}

/* --sweepq: n light-mask sweep copy packets (pack_main.c to_gif_copy: d's packets equal but for BITBLTBUF and TRXPOS) as
   one compact record: the first packet, then 16 bytes a copy */
void ff12_gsq_sweep(const uint8_t *d, uint32_t n)
{
    NP_PEND();
    while (n) {
        uint32_t k = n < (Q_CHUNK - 112) / 16 ? n : (Q_CHUNK - 112) / 16;
        uint32_t nb = 112 + 16 * k;
        uint8_t *o = bat_item(&q2, &b2, R_SWEEP, 2, nb, 0, 0);
        Rec *r = NULL;
        if (!o) {
            r = q_reserve(&q2, rec_bytes(nb));
            r->kind = R_SWEEP; r->a = 2; r->nb = nb; r->pad = GSRC();
            o = (uint8_t *)(r + 1);
        }
        memcpy(o, d, 112);
        uint8_t *p = o + 112;
        for (uint32_t i = 0; i < k; i++, p += 16) {
            const uint8_t *s = d + 112 * (size_t)i;
            memcpy(p, s + 32, 8);
            memcpy(p + 8, s + 48, 8);
        }
        if (r) q_publish(&q2, rec_bytes(nb));
        d += 112 * (size_t)k;
        n -= k;
    }
}

/* --texmgr 2: GIF data that are a cached copy's, by reference (the caller's reference goes with the record) */
FF12_HOT void ff12_gsq_gifref(int path, TmBuf *b, uint32_t off, uint32_t nq)
{
    NP_PEND();
    GifRef x = {(uint64_t)(uintptr_t)b, off, nq};
    uint8_t *bd = bat_item(&q2, &b2, R_GIFREF, (uint32_t)path, sizeof x, 0, 0);
    if (bd) { memcpy(bd, &x, sizeof x); return; }
    Rec *r = q_reserve(&q2, rec_bytes(sizeof x));
    r->kind = R_GIFREF; r->a = (uint32_t)path; r->nb = sizeof x; r->pad = GSRC();
    memcpy(r + 1, &x, sizeof x);
    q_publish(&q2, rec_bytes(sizeof x));
}

/* a PATH1 packet: its GIF tags walked to the EOP in VU1 memory (wrapping at 1024 quadwords, as gs_path1_kick reads
   it), copied out from quadword 0 */
/* --p1cbulk 4 (batch 11 PK1b): a compact PATH1 packet right after another in the open batch (that R_P1C item its last,
   the same flags and source tag) is appended to that item (a | P1C_MULTI: several packets, each walked as its own -
   gs_path1_kick_c per packet, the same calls in the same order as separate items), so g9's one-tag particle kicks
   reach the GS thread as one item, not ~250 a vblank. Items up to P1C_MCAP bytes */
FF12_HOT void ff12_gsq_path1(const uint8_t *vu1mem, uint32_t qw)
{
    NP_PEND();
    extern int ff12_vif1_ui_kick, ff12_vif1_hud;   /* (--uinative: a UI expander's kick; --hudcut: H's) */
    uint32_t n = 0, ra = (uint32_t)(ff12_vif1_ui_kick & 1) | (uint32_t)ff12_vif1_hud << 1 | (ff12_vif1_ui_kick == 2 ? 8u : 0u);   /* (bit 3: --hudfam3's) */
    if (!ff12_vif1_ui_kick && ff12_ring2_on() && gs_p1c_scan(vu1mem, qw, &n)) {   /* (--ring2: compact) */
        extern int ff12_p1cbulk;
        int one = 0;                               /* (--p1cbulk 4: a one-tag packet, its tag the EOP one) */
        if (__builtin_expect(ff12_p1cbulk & 4, 0)) {
            uint64_t t;
            memcpy(&t, vu1mem + 16 * (qw & 0x3FF), 8);
            uint32_t nl = (uint32_t)(t & 0x7FFF), nr = (uint32_t)(t >> 60) & 15;
            if (!nr) nr = 16;
            one = ((t >> 15) & 1) && ((t >> 58) & 3) == 0 && 1 + nl * nr == n;
        }
        if (one) {
            Item *pi = p1m.it;                     /* (the batch's last item, made or grown here: append) */
            if (pi && p1m.r == b2.r && b2.r && p1m.end == b2.used &&
                (uint8_t *)pi + item_bytes(pi->nb) == (uint8_t *)(b2.r + 1) + b2.used && pi->kind == R_P1C && (pi->a & ~P1C_MULTI) == ra &&
                pi->pad == GSRC() && pi->nb + 16 * n <= P1C_MCAP && b2.used - item_bytes(pi->nb) + item_bytes(pi->nb + 16 * n) <= B_CAP) {
                uint8_t *o = (uint8_t *)(pi + 1) + pi->nb;
                uint32_t nb;
                if (ff12_ring2 & 8) {
                    static uint8_t stage[16 * 1024] __attribute__((aligned(64)));
                    nb = gs_p1c_pack(vu1mem, qw, n, stage);
                    memcpy(o, stage, nb);
                } else nb = gs_p1c_pack(vu1mem, qw, n, o);
                b2.used += item_bytes(pi->nb + nb) - item_bytes(pi->nb);
                pi->nb += nb;
                pi->a |= P1C_MULTI;
                p1m.end = b2.used;
                p1m_st[0]++;
                return;
            }
        }
        uint8_t *o = bat_item(&q2, &b2, R_P1C, ra, 16 * n, 0, 0);
        if (o) {
            uint32_t nb;
            if (ff12_ring2 & 8) {                  /* (bit 8: packed in a cached buffer, then one copy into the ring -
                                                      whole lines written, not 24-byte pieces each reading its line
                                                      from memory first) */
                static uint8_t stage[16 * 1024] __attribute__((aligned(64)));
                nb = gs_p1c_pack(vu1mem, qw, n, stage);
                memcpy(o, stage, nb);
            } else nb = gs_p1c_pack(vu1mem, qw, n, o);
            Item *it = (Item *)(void *)o - 1;      /* (the open batch's last item: shrunk to what was written) */
            b2.used -= item_bytes(16 * n) - item_bytes(nb);
            it->nb = nb;
            if (one) {                             /* (--p1cbulk 4) */
                p1m.r = b2.r; p1m.it = it; p1m.end = b2.used; p1m_st[1]++;
                static uint64_t said;
                if (hle_frame >= said + 600) {
                    said = hle_frame;
                    LOG("P1CMERGE f%llu: one-tag packets appended to the item before %llu, items begun %llu\n",
                        (unsigned long long)hle_frame, (unsigned long long)p1m_st[0], (unsigned long long)p1m_st[1]);
                }
            } else p1m.it = NULL;
            return;
        }
        Rec *r = q_reserve(&q2, rec_bytes(16 * 1024));
        r->kind = R_P1C; r->a = ra; r->pad = GSRC();
        r->nb = gs_p1c_pack(vu1mem, qw, n, (uint8_t *)(r + 1));
        q_publish(&q2, rec_bytes(r->nb));
        return;
    }
    n = 0;
    for (int guard = 0; guard < 1024 && n < 1024; guard++) {
        uint64_t t;
        memcpy(&t, vu1mem + 16 * ((qw + n) & 0x3FF), 8);
        uint32_t nloop = (uint32_t)(t & 0x7FFF), eop = (uint32_t)(t >> 15) & 1, flg = (uint32_t)(t >> 58) & 3;
        uint32_t nreg = (uint32_t)(t >> 60) & 15;
        if (!nreg) nreg = 16;
        uint32_t data = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
        n += 1 + data;
        if (eop) break;
    }
    if (n > 1024) n = 1024;
    uint32_t s = qw & 0x3FF, first = 1024 - s < n ? 1024 - s : n;
    uint8_t *o = bat_item(&q2, &b2, R_PATH1, ra, 16 * n, 0, 0);
    if (o) {
        memcpy(o, vu1mem + 16 * s, 16 * (size_t)first);
        if (first < n) memcpy(o + 16 * first, vu1mem, 16 * (size_t)(n - first));
        return;
    }
    Rec *r = q_reserve(&q2, rec_bytes(16 * 1024));
    r->kind = R_PATH1; r->a = ra; r->nb = 16 * n; r->pad = GSRC();
    o = (uint8_t *)(r + 1);
    memcpy(o, vu1mem + 16 * s, 16 * (size_t)first);
    if (first < n) memcpy(o + 16 * first, vu1mem, 16 * (size_t)(n - first));
    q_publish(&q2, rec_bytes(16 * n));
}

/* --uinat2 bit 2 (uinat3 S2a): a pre-walked UI-family packet for gs_uip_rec (a: gs_hud << 1 | gs_ui_kick for the GPU layer) */
FF12_HOT void ff12_gsq_uip(const uint8_t *rec, uint32_t nb, int a)
{
    NP_PEND();
    uint8_t *o = bat_item(&q2, &b2, R_UIP, (uint32_t)a, nb, 0, 0);
    if (o) { memcpy(o, rec, nb); return; }
    Rec *r = q_reserve(&q2, rec_bytes(nb));
    r->kind = R_UIP; r->a = (uint32_t)a; r->nb = nb; r->pad = GSRC();
    memcpy(r + 1, rec, nb);
    q_publish(&q2, rec_bytes(nb));
}
/* --uinat2 bit 0 (uinat3 S1a): a native sprite batch's record for gs_uis_rec (hud: gs_hud's value, as R_PATH1's a) */
FF12_HOT void ff12_gsq_uis(const uint8_t *rec, uint32_t nb, int hud)
{
    NP_PEND();
    uint8_t *o = bat_item(&q2, &b2, R_UIS, (uint32_t)hud << 1, nb, 0, 0);
    if (o) { memcpy(o, rec, nb); return; }
    Rec *r = q_reserve(&q2, rec_bytes(nb));
    r->kind = R_UIS; r->a = (uint32_t)hud << 1; r->nb = nb; r->pad = GSRC();
    memcpy(r + 1, rec, nb);
    q_publish(&q2, rec_bytes(nb));
}

FF12_HOT void ff12_gsq_native_vs(uint64_t prim, const void *u, const void *v, int nv)
{
    NP_PEND();
    uint32_t nb = (uint32_t)(sizeof(BeNative) + (size_t)nv * sizeof(VtxN));
    uint8_t *bd = bat_item(&q2, &b2, R_NVS, (uint32_t)nv, nb, prim, 0);
    if (bd) { memcpy(bd, u, sizeof(BeNative)); memcpy(bd + sizeof(BeNative), v, (size_t)nv * sizeof(VtxN)); return; }
    Rec *r = q_reserve(&q2, rec_bytes(nb));
    r->kind = R_NVS; r->a = (uint32_t)nv; r->nb = nb; r->b = prim; r->pad = GSRC();
    memcpy(r + 1, u, sizeof(BeNative));
    memcpy((uint8_t *)(r + 1) + sizeof(BeNative), v, (size_t)nv * sizeof(VtxN));
    q_publish(&q2, rec_bytes(nb));
}

FF12_HOT void ff12_gsq_native_vs2(uint64_t prim, const void *u, const void *v, int nv, const uint16_t *idx, int ni)
{
    NP_PEND();
    uint32_t nb = (uint32_t)(sizeof(BeNative2) + (size_t)nv * sizeof(VtxN2) + (size_t)ni * 2);
    uint8_t *p = bat_item(&q2, &b2, R_NVS2, (uint32_t)nv, nb, prim, 0);
    Rec *r = NULL;
    if (!p) {
        r = q_reserve(&q2, rec_bytes(nb));
        r->kind = R_NVS2; r->a = (uint32_t)nv; r->nb = nb; r->b = prim; r->pad = GSRC();
        p = (uint8_t *)(r + 1);
    }
    memcpy(p, u, sizeof(BeNative2));
    memcpy(p + sizeof(BeNative2), v, (size_t)nv * sizeof(VtxN2));
    memcpy(p + sizeof(BeNative2) + (size_t)nv * sizeof(VtxN2), idx, (size_t)ni * 2);
    if (r) q_publish(&q2, rec_bytes(nb));
}

void ff12_gsq_frame(uint64_t prev, uint64_t frame)
{
    NP_PEND();
    if (bat_item(&q2, &b2, R_FRAME, 0, 0, prev, frame)) return;
    Rec *r = q_reserve(&q2, rec_bytes(0));
    r->kind = R_FRAME; r->a = 0; r->nb = 0; r->b = prev; r->frame = frame;
    q_publish(&q2, rec_bytes(0));
}

/* --vif1fast: a B2 record written in place - in the open batch when small (published with the batch), else alone */
static Rec *b2_lone;
FF12_HOT void *ff12_gsq_b2_begin(uint32_t nb)
{
    NP_PEND();
    uint8_t *bd = bat_item(&q2, &b2, R_B2, 0, nb, 0, 0);
    b2_lone = NULL;
    if (bd) return bd;
    Rec *r = q_reserve(&q2, rec_bytes(nb));
    r->kind = R_B2; r->a = 0; r->nb = nb; r->b = 0; r->pad = GSRC();
    b2_lone = r;
    return r + 1;
}
FF12_HOT void ff12_gsq_b2_end(void)
{
    if (!b2_lone) return;
    q_publish(&q2, rec_bytes(b2_lone->nb));
    b2_lone = NULL;
}

/* --cenv: a cached mesh's definition (or the reset) for the GS side */
void ff12_gsq_cenv(const void *rec, uint32_t nb)
{
    NP_PEND();
    uint8_t *bd = bat_item(&q2, &b2, R_CENV2, 0, nb, 0, 0);
    if (bd) { memcpy(bd, rec, nb); return; }
    Rec *r = q_reserve(&q2, rec_bytes(nb));
    r->kind = R_CENV2; r->a = 0; r->nb = nb; r->b = 0; r->pad = GSRC();
    memcpy(r + 1, rec, nb);
    q_publish(&q2, rec_bytes(nb));
}

/* --b2: a batch record of render mode 1's calls (ff12_b2.c): in the open batch when small, else alone */
FF12_HOT void ff12_gsq_b2(const void *rec, uint32_t nb)
{
    NP_PEND();
    uint8_t *bd = bat_item(&q2, &b2, R_B2, 0, nb, 0, 0);
    if (bd) { memcpy(bd, rec, nb); return; }
    Rec *r = q_reserve(&q2, rec_bytes(nb));
    r->kind = R_B2; r->a = 0; r->nb = nb; r->b = 0; r->pad = GSRC();
    memcpy(r + 1, rec, nb);
    q_publish(&q2, rec_bytes(nb));
}

/* --sv7 (pack_main.c ff12_to_e4_begin): an E4 record written in place - in the open batch when small, else alone */
static Rec *e4_lone;
FF12_HOT void *ff12_gsq_e4_begin(uint32_t nb)
{
    NP_PEND();
    uint8_t *bd = bat_item(&q2, &b2, R_E4, 0, nb, 0, 0);
    e4_lone = NULL;
    if (bd) return bd;
    Rec *r = q_reserve(&q2, rec_bytes(nb));
    r->kind = R_E4; r->a = 0; r->nb = nb; r->b = 0; r->pad = ff12_gsp_src;
    e4_lone = r;
    return r + 1;
}
FF12_HOT void ff12_gsq_e4_end(void)
{
    if (!e4_lone) return;
    q_publish(&q2, rec_bytes(e4_lone->nb));
    e4_lone = NULL;
}
/* --e4rec: an E4 record (ff12_e4rec.h): in the open batch when small, else alone */
FF12_HOT void ff12_gsq_e4(const void *rec, uint32_t nb)
{
    NP_PEND();
    uint8_t *bd = bat_item(&q2, &b2, R_E4, 0, nb, 0, 0);
    if (bd) { memcpy(bd, rec, nb); return; }
    Rec *r = q_reserve(&q2, rec_bytes(nb));
    r->kind = R_E4; r->a = 0; r->nb = nb; r->b = 0; r->pad = ff12_gsp_src;
    memcpy(r + 1, rec, nb);
    q_publish(&q2, rec_bytes(nb));
}

/* the core's freeze detector (hle_vita_hitch.c, its own thread, in a stall of 500 ms+): one line of the workers' state.
   Reads only (other threads' counters as they are), integers only. rings: bytes waiting; thr: the VIF1 / GS threads'
   scheduler state (1 run, 2 ready, 8 wait ...) and what the GS thread waits on */
extern volatile int ff12_gpu_state;
int ff12_gpu_hitch_heap(char *buf, unsigned n);
int ff12_fmv_playing(void);
int hle_pack_hitch_info(char *buf, unsigned n)
{
    int o = snprintf(buf, n, "gpu=%d fmv=%d", ff12_gpu_state, ff12_fmv_playing());
    if (started && o > 0 && (unsigned)o < n) {
        SceKernelThreadInfo ti;
        const char *nm[2] = {"vif1", "gs"};
        SceUID t[2] = {th_vif, th_gs};
        o += snprintf(buf + o, n - (unsigned)o, " ring1=%uB ring2=%uB presentsq=%d", (unsigned)(q1.head - q1.tail),
                      (unsigned)(q2.head - q2.tail), (int)gq_presents);
        for (int k = 0; k < 2 && o > 0 && (unsigned)o < n; k++) {
            memset(&ti, 0, sizeof ti);
            ti.size = sizeof ti;
            if (t[k] >= 0 && sceKernelGetThreadInfo(t[k], &ti) >= 0) {
                const char *w = "";
                if (ti.waitId == q1.sem_data) w = "q1.data"; else if (ti.waitId == q1.sem_space) w = "q1.space";
                else if (ti.waitId == q2.sem_data) w = "q2.data"; else if (ti.waitId == q2.sem_space) w = "q2.space";
                else if (ti.waitId == sem_present) w = "present"; else if (ti.waitId == sem_store) w = "store";
                o += snprintf(buf + o, n - (unsigned)o, " %s=state%u%s%s cpu%d", nm[k], (unsigned)ti.status, *w ? "/" : "", w, (int)ti.currentCpuId);
            }
        }
        o += snprintf(buf + o, n - (unsigned)o, " gamewait_present=%llums gamewait_store=%llums ring1wait=%llums",
                      (unsigned long long)(game_wait_present / 1000u), (unsigned long long)(game_wait_store / 1000u),
                      (unsigned long long)(q1.wait_all / 1000u));
    }
    if (o > 0 && (unsigned)o < n) o += snprintf(buf + o, n - (unsigned)o, " ");
    if (o > 0 && (unsigned)o < n) o += ff12_gpu_hitch_heap(buf + o, n - (unsigned)o);
    return o;
}
