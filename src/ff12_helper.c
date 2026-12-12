/* ff12_helper.c - (lane GTHREAD) the data-parallel helper thread (ff12_helper.h). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_helper.h"
#ifdef HLE_VITA
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/processmgr.h>
#endif

#ifdef HLE_VITA
int ff12_hp_on = 1;
#else
int ff12_hp_on = 0;
#endif
/* --hpprio / --hpmask: the helper's priority (default 0x10000107: above the VIF1 / GS threads' 0x108 so a started
   chunk is not held up by them - chunks are short; below the game thread and the boosted mixer) and its cores
   (default core 1, the VIF1 thread's: in the play-args battles VIF1 is 50-60 % busy, the GS core is the busier) */
int ff12_hp_prio = 0x10000107, ff12_hp_mask = 0x20000;

static struct {
    ff12_hp_fn fn;
    void *ctx;
    uint32_t n;
    volatile uint32_t next, done, gen, busy;       /* busy: the helper is inside a job (set before it reads gen) */
} J;
static uint64_t st_jobs, st_chunks, st_help, st_wait_us, st_wait_n, st_wait_max;
/* (lane NREC) the asynchronous side: one registered function that runs queued work until there is none (it keeps its
   own queue, order and lock: ff12_nchar.c nr_helper); ff12_hp_kick wakes the helper when it sleeps. The helper spins a
   little (--hpspin us, default 40) for more before it sleeps: posts come in bursts (one a character object). */
static int (*volatile hp_afn)(void);
static volatile int hp_sleep = 1;
int ff12_hp_spin = 40;
static uint64_t st_kicks, st_wakes, st_aruns;
void ff12_hp_async(int (*fn)(void)) { hp_afn = fn; }

static inline uint32_t claim(void) { return __atomic_fetch_add(&J.next, 1, __ATOMIC_ACQ_REL); }

#ifdef HLE_VITA
static SceUID hp_sem = -1, hp_th = -1;
static int hp_main(SceSize args, void *argp)
{
    (void)args; (void)argp;
    uint32_t fpscr;                                /* the game thread's VFP mode (hle_vita.c): RZ + FZ */
    __asm__ volatile("vmrs %0, fpscr" : "=r"(fpscr));
    fpscr |= (3u << 22) | (1u << 24);
    __asm__ volatile("vmsr fpscr, %0" : : "r"(fpscr));
    uint32_t seen = 0;
    for (;;) {
        __atomic_store_n(&hp_sleep, 1, __ATOMIC_SEQ_CST);
        if (!(hp_afn && hp_afn())) sceKernelWaitSema(hp_sem, 1, NULL);   /* (a post between the store and the check: run) */
        __atomic_store_n(&hp_sleep, 0, __ATOMIC_SEQ_CST);
        st_wakes++;
        __atomic_store_n(&J.busy, 1, __ATOMIC_SEQ_CST);
        const uint32_t g = __atomic_load_n(&J.gen, __ATOMIC_SEQ_CST);
        if (g != seen && __atomic_load_n(&J.n, __ATOMIC_ACQUIRE)) {
            seen = g;
            for (;;) {
                const uint32_t k = claim();
                if (k >= __atomic_load_n(&J.n, __ATOMIC_ACQUIRE)) break;
                J.fn(J.ctx, k, 1);
                st_help++;
                __atomic_add_fetch(&J.done, 1, __ATOMIC_RELEASE);
            }
        }
        __atomic_store_n(&J.busy, 0, __ATOMIC_SEQ_CST);
        if (hp_afn) {                              /* (the async side: run, then spin a little for the next post) */
            for (;;) {
                if (hp_afn()) { st_aruns++; continue; }
                const SceUInt64 t0 = sceKernelGetProcessTimeWide();
                int more = 0;
                while (sceKernelGetProcessTimeWide() - t0 < (SceUInt64)ff12_hp_spin)
                    if (hp_afn()) { st_aruns++; more = 1; break; }
                if (!more) break;
            }
        }
    }
    return 0;
}
static int hp_start(void)
{
    static int tried;
    if (tried) return hp_th >= 0;
    tried = 1;
    hp_sem = sceKernelCreateSema("ff12_hp", 0, 0, 1, NULL);
    if (hp_sem < 0) return 0;
    hp_th = sceKernelCreateThread("ff12_helper", hp_main, ff12_hp_prio, 64 << 10, 0, ff12_hp_mask, NULL);
    if (hp_th < 0 || sceKernelStartThread(hp_th, 0, NULL) < 0) { hp_th = -1; return 0; }
    { extern void hle_vita_thr_note(const char *, SceUID) __attribute__((weak)); if (hle_vita_thr_note) hle_vita_thr_note("helper", hp_th); }
    LOG("HELPER: thread started (priority %#x, cores %#x)\n", (unsigned)ff12_hp_prio, (unsigned)ff12_hp_mask);
    return 1;
}
#endif

uint32_t ff12_hp_par(ff12_hp_fn fn, void *ctx, uint32_t n)
{
    if (!n) return 0;
    st_jobs++; st_chunks += n;
#ifdef HLE_VITA
    if (ff12_hp_on && n > 1 && hp_start()) {
        const uint64_t h0 = st_help;
        while (__atomic_load_n(&J.busy, __ATOMIC_SEQ_CST)) { }   /* (a helper woken by an old count: leaving at once) */
        J.fn = fn; J.ctx = ctx;
        __atomic_store_n(&J.done, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&J.next, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&J.n, n, __ATOMIC_RELEASE);
        __atomic_add_fetch(&J.gen, 1, __ATOMIC_SEQ_CST);
        sceKernelSignalSema(hp_sem, 1);            /* (a count of 1 at most: a late wake finds no chunk and sleeps) */
        uint32_t mine = 0;
        for (;;) {
            const uint32_t k = claim();
            if (k >= n) break;
            fn(ctx, k, 0);
            mine++;
            __atomic_add_fetch(&J.done, 1, __ATOMIC_RELEASE);
        }
        if (__atomic_load_n(&J.done, __ATOMIC_ACQUIRE) < n || __atomic_load_n(&J.busy, __ATOMIC_SEQ_CST)) {
            const uint64_t t0 = sceKernelGetProcessTimeWide();   /* (the helper's last chunk: short) */
            while (__atomic_load_n(&J.done, __ATOMIC_ACQUIRE) < n) { }
            const uint64_t d = sceKernelGetProcessTimeWide() - t0;
            st_wait_us += d; st_wait_n++; if (d > st_wait_max) st_wait_max = d;
        }
        __atomic_store_n(&J.n, 0, __ATOMIC_SEQ_CST);   /* (no more claims; a helper still in the loop leaves) */
        while (__atomic_load_n(&J.busy, __ATOMIC_SEQ_CST)) { }
        (void)mine;
        return (uint32_t)(st_help - h0);
    }
#endif
    {
        static int rev = -1;
#ifndef HLE_VITA
        if (rev < 0) { const char *e = getenv("FF12_HP_REV"); rev = e && *e == '1'; }
#else
        rev = 0;
#endif
        for (uint32_t i = 0; i < n; i++) fn(ctx, rev ? n - 1 - i : i, 0);
    }
    return 0;
}

void ff12_hp_kick(void)                            /* (lane NREC) work was posted for the async side */
{
#ifdef HLE_VITA
    if (!ff12_hp_on || !hp_start()) return;
    st_kicks++;
    if (__atomic_load_n(&hp_sleep, __ATOMIC_SEQ_CST)) sceKernelSignalSema(hp_sem, 1);
#endif
}
void ff12_hp_report(void)
{
    if (st_kicks) LOG("HELPER: async: %llu kicks, %llu wakes, %llu runs with work\n", (unsigned long long)st_kicks,
                      (unsigned long long)st_wakes, (unsigned long long)st_aruns);
    if (!st_jobs) return;
    LOG("HELPER: %llu jobs, %llu chunks, %llu on the helper (%.1f %%); the game thread waited %llu times, %.1f us each "
        "(max %llu us)\n", (unsigned long long)st_jobs, (unsigned long long)st_chunks, (unsigned long long)st_help,
        st_chunks ? 100.0 * st_help / st_chunks : 0.0, (unsigned long long)st_wait_n,
        st_wait_n ? (double)st_wait_us / st_wait_n : 0.0, (unsigned long long)st_wait_max);
}
