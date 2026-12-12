/* ff12_helper.h - (lane GTHREAD, 2026-12-11) a helper thread for data-parallel native work on the game thread.

   Why: under the play args (--rtclock 1 --catchup 2) the battles are walled by the game thread while cores 1-2 sit
   20-30 % idle each (work/gthread/GTHREAD.md section 1). A job is split into chunks; the game thread signals the
   helper and claims chunks itself (an atomic counter), so it never waits for work it would not have done: if the
   helper gets no CPU the game thread runs every chunk (cost: one signal). After its last claim it waits only for the
   chunk the helper is running. The helper runs below the VIF1 / GS threads (idle time only) on cores 1-2, with the
   game thread's VFP mode (round toward zero + flush-to-zero: the same float results).

   Rules for a chunk function: it may read guest RAM and write only memory no other chunk writes (its own output slots,
   per-item caches of its own items); no guest calls, no HLE state, no logging. Host builds run the chunks on the
   game thread (in reverse order under FF12_HP_REV=1: a chunk-order dependence shows as a difference). */
#ifndef FF12_HELPER_H
#define FF12_HELPER_H
#include <stdint.h>
typedef void (*ff12_hp_fn)(void *ctx, uint32_t chunk, int helper);   /* helper: 1 on the helper thread */
/* run fn(ctx, 0..n-1) on the game thread and the helper; returns when every chunk is done. Returns the number of
   chunks the helper ran. */
uint32_t ff12_hp_par(ff12_hp_fn fn, void *ctx, uint32_t n);
extern int ff12_hp_on;                             /* --hp 0/1: the helper thread (default 1 on the Vita) */
void ff12_hp_report(void);
/* (lane NREC) the asynchronous side: fn runs queued work until there is none and returns 1 if it ran any (it owns its
   queue, order and lock); ff12_hp_kick after a post wakes the helper if it sleeps (host: nothing - the poster's joins run it) */
void ff12_hp_async(int (*fn)(void));
void ff12_hp_kick(void);
extern int ff12_hp_spin;                           /* --hpspin us */
#endif
