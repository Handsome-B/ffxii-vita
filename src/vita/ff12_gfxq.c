/* ff12_gfxq.c - the graphics thread (--gsthread 1): VIF1 / VU1 / GS / GPU work on its own core.
 *
 * The game's thread copies each VIF1 / GIF DMA transfer (hle_pack_gfx, channels 1 and 2) into a ring and goes on; a
 * thread on core 1 takes the transfers in order and does what hle_pack_gfx did with them (ff12_gfx_do), and the
 * screen's present: the vblank that presents queues a record with the display registers as they are then, and the
 * graphics thread presents when it reaches it (the platform's present function, called back). Nothing flows back to
 * the game: its DMA completes at once as before and the VIF / GIF status reads idle. VIF0 (VU0 micro programs and
 * data, used by the game's own code) stays on the game's thread.
 * Back-pressure: the game's thread waits when the ring is full, or when it is more than GQ_AHEAD presents ahead.
 * The ring holds records of 64-byte units: a header (kind, channel, quadwords, the vblank) then the data. */
#include <stdlib.h>
#include <malloc.h>
#include <string.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include "hle.h"

#define GQ_BYTES (16u << 20)
#define GQ_CHUNK 16384u                            /* quadwords per record at most (256 KB) */
#define GQ_AHEAD 2                                 /* presents the game may queue before it waits */
enum { GQ_WRAP, GQ_DATA, GQ_TAG, GQ_PRESENT };
typedef struct { uint32_t kind, ch, nq, pad; uint64_t frame; uint64_t regs[5]; } GqHdr;   /* 64 bytes */

extern int ff12_gfxq_on;                           /* --gsthread (pack_main.c) */
void ff12_gfx_do(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n, uint64_t frame);
extern uint64_t ff12_disp_snap[5];                 /* PMODE, DISPFB1, DISPLAY1, DISPFB2, DISPLAY2 for the present */
extern int ff12_disp_snap_on;

static uint8_t *gq;
static volatile uint32_t gq_head, gq_tail;         /* bytes written / taken, modulo 2^32 (GQ_BYTES divides it) */
static volatile int gq_presents;                   /* presents queued, not yet done */
static volatile int cons_sleep, prod_sleep, gq_stop;
static SceUID sem_data = -1, sem_space = -1, gq_thread = -1;
static void (*present_fn)(void);
static uint64_t st_waits_full, st_waits_ahead, st_wait_us, st_bytes, st_recs;

static inline void mb(void) { __sync_synchronize(); }

static int gq_main(SceSize args, void *argp)
{
    (void)args; (void)argp;
    LOG("GS thread: running on core 1\n");
    for (;;) {
        uint32_t h = gq_head, t = gq_tail;
        if (h == t) {
            for (int spin = 0; spin < 2000 && gq_head == t; spin++) __asm__ volatile("yield");
            if (gq_head == t) {
                if (gq_stop) break;
                cons_sleep = 1;
                mb();
                if (gq_head == t && !gq_stop) sceKernelWaitSema(sem_data, 1, NULL);
                cons_sleep = 0;
            }
            continue;
        }
        mb();                                      /* the record's bytes after its head */
        const GqHdr *r = (const GqHdr *)(gq + (t % GQ_BYTES));
        uint32_t len = 64;
        switch (r->kind) {
        case GQ_WRAP: len = GQ_BYTES - t % GQ_BYTES; break;
        case GQ_DATA:
            ff12_gfx_do((int)r->ch, NULL, (const uint8_t *)(r + 1), r->nq, r->frame);
            len += 16 * r->nq;
            break;
        case GQ_TAG:
            ff12_gfx_do((int)r->ch, (const uint8_t *)(r + 1), NULL, 0, r->frame);
            len += 16;
            break;
        case GQ_PRESENT:
            memcpy(ff12_disp_snap, r->regs, sizeof ff12_disp_snap);
            ff12_disp_snap_on = 1;
            if (present_fn) present_fn();
            ff12_disp_snap_on = 0;
            __sync_fetch_and_sub(&gq_presents, 1);
            break;
        }
        len = (len + 63) & ~63u;
        mb();                                      /* done with the bytes before the tail moves */
        gq_tail = t + len;
        mb();
        if (prod_sleep) { prod_sleep = 0; sceKernelSignalSema(sem_space, 1); }
    }
    LOG("GS thread: stopped\n");
    return 0;
}

static int gq_start(void)
{
    if (gq_thread >= 0) return 1;
    gq = memalign(64, GQ_BYTES);
    sem_data = sceKernelCreateSema("ff12_gq_data", 0, 0, 1, NULL);
    sem_space = sceKernelCreateSema("ff12_gq_space", 0, 0, 1, NULL);
    if (gq && sem_data >= 0 && sem_space >= 0)
        gq_thread = sceKernelCreateThread("ff12_gs", gq_main, 0x10000100, 4 << 20, 0, SCE_KERNEL_CPU_MASK_USER_1, NULL);
    if (gq_thread < 0 || sceKernelStartThread(gq_thread, 0, NULL) < 0) {
        LOG("GS thread: NOT started (%08x); graphics stay on the game's thread\n", (unsigned)gq_thread);
        ff12_gfxq_on = 0;
        return 0;
    }
    return 1;
}

/* the game's thread waits for the graphics thread while cond() holds */
static int full_for(uint32_t need) { return GQ_BYTES - (gq_head - gq_tail) < need; }
static void wait_while(int ahead, uint32_t need)
{
    SceUInt64 t0 = 0;
    for (;;) {
        int c = ahead ? gq_presents >= GQ_AHEAD : full_for(need);
        if (!c) break;
        if (!t0) { t0 = sceKernelGetProcessTimeWide(); if (ahead) st_waits_ahead++; else st_waits_full++; }
        prod_sleep = 1;
        mb();
        c = ahead ? gq_presents >= GQ_AHEAD : full_for(need);
        if (!c) { prod_sleep = 0; break; }
        sceKernelWaitSema(sem_space, 1, NULL);
    }
    if (t0) st_wait_us += sceKernelGetProcessTimeWide() - t0;
}

/* room for a record of `bytes` (a multiple of 64) at the head, contiguous */
static GqHdr *reserve(uint32_t bytes)
{
    uint32_t to_end = GQ_BYTES - gq_head % GQ_BYTES;
    if (to_end < bytes) {                          /* the rest of the ring is skipped */
        wait_while(0, to_end);
        GqHdr *w = (GqHdr *)(gq + gq_head % GQ_BYTES);
        w->kind = GQ_WRAP;
        mb();
        gq_head += to_end;
        mb();
        if (cons_sleep) sceKernelSignalSema(sem_data, 1);
    }
    wait_while(0, bytes);
    return (GqHdr *)(gq + gq_head % GQ_BYTES);
}
static void publish(uint32_t bytes)
{
    mb();
    gq_head += bytes;
    mb();
    if (cons_sleep) sceKernelSignalSema(sem_data, 1);
    st_bytes += bytes;
    st_recs++;
}

/* hle_pack_gfx's channels 1 and 2 when the thread is on: 1 = queued */
int ff12_gfxq_put(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    if (!ff12_gfxq_on || !gq_start()) return 0;
    if (tag) {
        GqHdr *r = reserve(128);
        r->kind = GQ_TAG; r->ch = (uint32_t)ch; r->nq = 1; r->frame = hle_frame;
        memcpy(r + 1, tag, 16);
        publish(128);
        return 1;
    }
    while (n) {
        uint32_t k = n < GQ_CHUNK ? n : GQ_CHUNK, bytes = (64 + 16 * k + 63) & ~63u;
        GqHdr *r = reserve(bytes);
        r->kind = GQ_DATA; r->ch = (uint32_t)ch; r->nq = k; r->frame = hle_frame;
        memcpy(r + 1, data, 16 * (size_t)k);
        publish(bytes);
        data += 16 * (size_t)k;
        n -= k;
    }
    return 1;
}

/* the platform's present (every second vblank): queued with the display registers as they are now; 1 = queued */
int hle_pack_present_async(void (*fn)(void))
{
    if (!ff12_gfxq_on || gq_thread < 0) return 0;  /* (no graphics yet: the platform presents itself) */
    present_fn = fn;
    wait_while(1, 0);
    GqHdr *r = reserve(64);
    r->kind = GQ_PRESENT; r->ch = 0; r->nq = 0; r->frame = hle_frame;
    static const uint32_t a[5] = {0x12000000u, 0x12000070u, 0x12000080u, 0x12000090u, 0x120000A0u};
    for (int k = 0; k < 5; k++) r->regs[k] = hle_mem_read(NULL, a[k], 8);
    __sync_fetch_and_add(&gq_presents, 1);
    publish(64);
    {   /* every 600 presents: how much the game's thread waited for the graphics thread */
        static unsigned np;
        if (++np % 600 == 0) {
            LOG("GS thread: %llu MB queued in %llu records; the game waited %llu ms (ring full %llu, %d presents ahead "
                "%llu)\n", (unsigned long long)(st_bytes >> 20), (unsigned long long)st_recs,
                (unsigned long long)(st_wait_us / 1000), (unsigned long long)st_waits_full, GQ_AHEAD,
                (unsigned long long)st_waits_ahead);
            st_bytes = st_recs = st_wait_us = st_waits_full = st_waits_ahead = 0;
        }
    }
    return 1;
}

/* the end of the run (the platform's exit, on the game's thread): the queue drained, the thread stopped; graphics go
   back to the calling thread */
void hle_pack_gfx_quiesce(void)
{
    if (gq_thread < 0 || sceKernelGetThreadId() == gq_thread) return;
    while (gq_tail != gq_head) sceKernelDelayThread(1000);
    gq_stop = 1;
    mb();
    sceKernelSignalSema(sem_data, 1);
    sceKernelWaitThreadEnd(gq_thread, NULL, NULL);
    gq_thread = -1;
    ff12_gfxq_on = 0;
}
