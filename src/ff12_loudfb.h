/* ff12_loudfb.h - --loudfb N: loud fallbacks. A registry of named counters, one per fallback event ("a native path did
 * not take this, so it went somewhere slower or different"); the counters are the ones the stats lines already keep,
 * registered by address (no second count, nothing on the hot paths). Once a second (the Vita's status block; the host
 * every 60 vblanks) ff12_loudfb.c compares them with the last look:
 *   --loudfb 0 (host default): nothing.
 *   --loudfb 1 (Vita default): a counter that moved shows on the Vita's screen in magenta for ~5 s ("FALLBACK <name>
 *              +<count in this sighting>"), the most recent first, at most 3 lines; each sighting's first move is
 *              logged with its frames ("LOUDFB f<frame> (moved after f<frame>): <name> +n, total t"), so it can be
 *              found in the log and replayed from the input recording; LOUDFB summary lines at the end.
 *   --loudfb 2: as 1, and the screen lists every counter that is not 0 (total, + this sighting).
 * Display only: no guest state, no virtual time; the scan reads integers once a second.
 *
 * Registering a counter (any integer of 1, 2, 4 or 8 bytes with a fixed address):
 *   FF12_FB(id, "nchar: left to original (extra chain)", nc[N_FB_C8])   at file scope, after the counter;
 * for a function-local counter, move it to file scope first. Names: the Vita's 3x5 font has 0-9 A-Z . % : / - ( ) + = ,
 * _ and the blank (lower case is shown as upper case); keep them under ~45 characters.
 * ff12_fb_hot(id) says whether a counter moved in the current sighting window.
 *
 * --pinkfb N (default 0: off, nothing changes - not a pixel, not a cycle on the draw paths): the draws a fallback made
 * are tinted magenta (c.rgb = 0.35 c.rgb + 0.65 magenta, alpha kept: the shapes stay readable) by the GPU back-ends.
 * N is a bit mask of what is marked: PK_BE (1) decisions made in the GPU layer / the sceGxm back-end (exact, per draw or
 * batch: texfilt's 4 taps, the env run table, ...), PK_ORIG (2) decisions made on the VIF1 side, where the plain path
 * ran instead of the native one (the draws of the record being handled, see below).
 * A new conversion adds its own with ONE line beside its counter bump, by where the decision is made:
 *   FF12_PINK_XFER();    the game's thread, inside pack_gfx (a helper path that declines a VIF1 transfer): that
 *                        transfer - the data the plain path then sends - is tinted. Decisions made earlier by a
 *                        hook that lets the original game code run (nchar, nenv, nanim, shufhle ...) cannot be
 *                        attributed to draws this way: the display list is built ahead of its kick.
 *   FF12_PINK_NOW();     the VIF1 thread (ff12_gfx_do and what it calls): the rest of the record being handled -
 *                        the draws its original / plain path makes from here on.
 *   FF12_PINK_BATCH();   the GPU layer (ff12_gpu.c, the GS thread): the batch flushed next.
 * and in a back-end, where a draw takes a slower form: set its own flag (ff12_gpu_gxm.c: variant_of sets V_PINK). */
#ifndef FF12_LOUDFB_H
#define FF12_LOUDFB_H
#include <stdint.h>

extern int ff12_loudfb;                            /* --loudfb N (FF12_DEF_LOUDFB) */
int ff12_fb_add(const char *name, const volatile void *ctr, int bytes);   /* the counter's id, -1 if the table is full */
int ff12_fb_hot(int id);                           /* 1: it moved within the last ~5 s */
void ff12_fb_tick(void);                           /* (the host: from the VIF1 side's vblank; the Vita: the status block) */
void ff12_fb_report(void);                         /* (end of run: LOUDFB summary) */

#define FF12_FB(id, name, ctr) \
    static void __attribute__((constructor)) ff12_fb_reg_##id(void) { ff12_fb_add(name, &(ctr), (int)sizeof(ctr)); }

#define PK_BE 1
#define PK_ORIG 2
#define PK_TEST 4                                  /* (a test: every 40th VIF1 data transfer is marked - proves the path from the
                                                      game's thread through the rings to the back-end; bit 2 takes it to the GPU) */
extern int ff12_pinkfb;                            /* --pinkfb N (FF12_DEF_PINKFB) */
extern volatile uint8_t ff12_pink_pend;            /* game thread: a decision waits for the transfer being queued */
extern volatile uint8_t ff12_pink_v;               /* VIF1 thread: the record being handled is marked */
extern volatile uint8_t ff12_pink_cur;             /* the thread that draws: the GS work now is marked */
extern int ff12_gs_fwd;                            /* 1: --gsthread 2 (the GS work on its own thread) */
int ff12_pink_xfer(int ch, const uint8_t *tag);    /* game thread, each VIF1 transfer queued: 1 if marked */
static inline void ff12_pink_set_v(int x) { ff12_pink_v = (uint8_t)x; if (!ff12_gs_fwd) ff12_pink_cur = (uint8_t)x; }
#define FF12_PINK_XFER() do { if (ff12_pinkfb & PK_ORIG) ff12_pink_pend = 1; } while (0)
#define FF12_PINK_NOW() do { if (ff12_pinkfb & PK_ORIG) ff12_pink_set_v(1); } while (0)
extern uint8_t ff12_pink_this;                     /* (game thread: the transfer being queued is marked, for ff12_gfxq_put) */
extern uint8_t ff12_pink_fl;                       /* (GPU layer: the next flush) */
#define FF12_PINK_BATCH() do { if (ff12_pinkfb & PK_BE) ff12_pink_fl = 1; } while (0)

#endif
