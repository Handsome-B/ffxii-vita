/* ff12_loudfb.c - --loudfb N: the fallback counters' registry, the Vita's magenta banner (hle_pack_alert_lines, drawn
 * by the core's status block once a second) and the LOUDFB log lines. See ff12_loudfb.h. Counters kept as globals by
 * other modules are registered here; file-static ones by FF12_FB in their own file. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_defaults.h"
#include "ff12_loudfb.h"

int ff12_loudfb = -1;
int ff12_pinkfb = FF12_DEF_PINKFB;
volatile uint8_t ff12_pink_pend, ff12_pink_v, ff12_pink_cur;
uint8_t ff12_pink_fl, ff12_pink_this;

/* --pinkfb, the game's thread: a VIF1 transfer is about to be queued. A decision made while it was being handled
   (FF12_PINK_XFER: ff12_pink_pend) marks that transfer alone: 1. A decision made before it is no use: the game builds
   its lists ahead of the kick, so "the next transfer" is not the draws of the item that fell back (tried: it tinted
   the minimap and the post-effect pass) - pack_gfx clears the flag at each transfer's start */
int ff12_pink_xfer(int ch, const uint8_t *tag)
{
    (void)tag;
    if (ch != 1) return 0;
    int r = ff12_pink_pend;
    ff12_pink_pend = 0;
    static unsigned seq;
    if ((ff12_pinkfb & PK_TEST) && !tag && ++seq % 40 == 0) r = 1;   /* (--pinkfb 4: a test of the path to the back-end) */
    return r;
}
#define FB_MAX 128
#define FB_WIN 5                                   /* a sighting lasts until the counter has been still this many ticks */
#define FB_LINES 3                                 /* --loudfb 1: banner lines */
#define FB_LINES2 14                               /* --loudfb 2: lines (the core's ALERT_MAX) */
typedef struct {
    const char *name;
    const volatile void *p;
    int bytes;
    uint64_t last;                                 /* the value at the last tick */
    uint64_t base;                                 /* the value before this sighting's first move */
    uint32_t t_move;                               /* the tick it last moved (0: never) */
    uint32_t t_start;                              /* the tick this sighting began */
    uint32_t sightings;
} Fb;
static Fb fb[FB_MAX];
static int nfb, fb_full;
static uint32_t tick;                              /* ticks so far (1 a second); a sighting is live while tick - t_move < FB_WIN */
static uint64_t tick_frame;                        /* hle_frame at the last tick */

int ff12_fb_add(const char *name, const volatile void *ctr, int bytes)
{
    if (nfb >= FB_MAX || !ctr) { fb_full += nfb >= FB_MAX; return -1; }
    fb[nfb].name = name, fb[nfb].p = ctr, fb[nfb].bytes = bytes;
    return nfb++;
}
static uint64_t rd(const Fb *e)
{
    switch (e->bytes) {
    case 1: return *(const volatile uint8_t *)e->p;
    case 2: return *(const volatile uint16_t *)e->p;
    case 4: return *(const volatile uint32_t *)e->p;
    default: return *(const volatile uint64_t *)e->p;   /* (32-bit ARM: two loads; a torn read shows as one move) */
    }
}
static int level(void)
{
    if (ff12_loudfb < 0) {
        const char *e = getenv("FF12_LOUDFB");
        ff12_loudfb = e ? atoi(e) : FF12_DEF_LOUDFB;
    }
    return ff12_loudfb;
}
int ff12_fb_hot(int id) { return id >= 0 && id < nfb && fb[id].t_move && tick - fb[id].t_move < FB_WIN; }

/* the core's heap counters (hle_vita_heap.c; weak: a core without them leaves them out) */
#ifdef HLE_VITA
extern volatile uint32_t hle_heap_low_events __attribute__((weak));
extern volatile uint32_t hle_heap_fail_count __attribute__((weak));
#endif
extern uint64_t ff12_vu1_stats[8];                 /* ff12_vif1.c: [2] not translated (skipped), [6] runaway */
extern uint64_t ff12_nanim_orig[6];                /* ff12_nanim.c: the original ran: [1] flags .. [5] VU0 image */
#include "ff12_cenv.h"                             /* ff12_cenv_cnt[CC_*]: the VIF1 side's fallbacks */
static void reg_globals(void)
{
    static int done;
    if (done) return;
    done = 1;
#ifdef HLE_VITA
    if (&hle_heap_low_events) ff12_fb_add("heap: low-heap guard (under --heaplow)", &hle_heap_low_events, 4);
    if (&hle_heap_fail_count) ff12_fb_add("heap: allocation FAILED", &hle_heap_fail_count, 4);
#endif
    ff12_fb_add("vu1: program not translated (skipped)", &ff12_vu1_stats[2], 8);
    ff12_fb_add("vu1: runaway program stopped", &ff12_vu1_stats[6], 8);
    static const char *const an[6] = {NULL, "nanim: original ran (flags / no anim)", "nanim: original ran (a1 0x30)",
                                      "nanim: original ran (time 0)", "nanim: original ran (rate)",
                                      "nanim: original ran (VU0 image)"};
    for (int k = 1; k < 6; k++) ff12_fb_add(an[k], &ff12_nanim_orig[k], 8);
    ff12_fb_add("cenv: native path off (strip by strip)", &ff12_cenv_cnt[CC_FB_NATIVE], 8);
    ff12_fb_add("cenv: VIF MODE (strip by strip)", &ff12_cenv_cnt[CC_FB_MODE], 8);
    ff12_fb_add("cenv: PRMODECONT attributes (strips)", &ff12_cenv_cnt[CC_FB_ATTR], 8);
    ff12_fb_add("cenv: B2 refused (strip by strip)", &ff12_cenv_cnt[CC_FB_B2], 8);
    ff12_fb_add("cenv: no mesh", &ff12_cenv_cnt[CC_NOMESH], 8);
    ff12_fb_add("cenvn: native texture lost (strips)", &ff12_cenv_cnt[CC_NTEX_LOST], 8);
}

/* once a tick: what moved. A counter's first move after FB_WIN still ticks starts a sighting: logged with the frames */
void ff12_fb_tick(void)
{
    if (level() <= 0) return;
    reg_globals();
    tick++;
    uint64_t f = hle_frame;
    if (tick == 1) LOG("LOUDFB: --loudfb %d, %d fallback counters%s\n", ff12_loudfb, nfb, fb_full ? " (TABLE FULL)" : "");
    for (int i = 0; i < nfb; i++) {
        Fb *e = &fb[i];
        uint64_t v = rd(e);
        if (v == e->last) continue;
        if (!e->t_move || tick - e->t_move >= FB_WIN) {    /* a new sighting */
            e->base = e->last;
            e->t_start = tick;
            e->sightings++;
            LOG("LOUDFB f%llu (moved after f%llu): %s +%llu, total %llu\n", (unsigned long long)f,
                (unsigned long long)tick_frame, e->name, (unsigned long long)(v - e->last), (unsigned long long)v);
        }
        e->t_move = tick;
        e->last = v;
    }
    tick_frame = f;
}

/* the Vita's status block (once a second): the banner's lines, the most recent sighting first */
int hle_pack_alert_lines(const char **lines, int max)
{
    ff12_fb_tick();
    int lv = level();
    if (lv <= 0) return 0;
    static char buf[FB_LINES2][72];
    int lim = lv >= 2 ? FB_LINES2 : FB_LINES, n = 0;
    if (lim > max) lim = max;
    static uint8_t used[FB_MAX];
    memset(used, 0, sizeof used);
    while (n < lim) {                              /* live sightings, the newest first (a steady one does not hide a
                                                      new one), then the larger count */
        int best = -1;
        for (int i = 0; i < nfb; i++) {
            const Fb *e = &fb[i];
            if (used[i] || !e->t_move || tick - e->t_move >= FB_WIN) continue;
            if (best < 0 || e->t_start > fb[best].t_start ||
                (e->t_start == fb[best].t_start && e->last - e->base > fb[best].last - fb[best].base)) best = i;
        }
        if (best < 0) break;
        used[best] = 1;
        snprintf(buf[n], sizeof buf[n], "FALLBACK %s +%llu", fb[best].name,
                 (unsigned long long)(fb[best].last - fb[best].base));
        lines[n] = buf[n];
        n++;
    }
    for (int i = 0; lv >= 2 && i < nfb && n < lim; i++)   /* --loudfb 2: every other counter that is not 0 */
        if (!used[i] && fb[i].last) {
            snprintf(buf[n], sizeof buf[n], "FB %s %llu", fb[i].name, (unsigned long long)fb[i].last);
            lines[n] = buf[n];
            n++;
        }
    return n;
}

/* end of run: every counter that moved, with its total and sightings */
void ff12_fb_report(void)
{
    if (level() <= 0) return;
    reg_globals();
    int moved = 0;
    for (int i = 0; i < nfb; i++) {
        uint64_t v = rd(&fb[i]);
        if (!v) continue;
        moved++;
        LOG("LOUDFB summary: %s: total %llu in %u sightings\n", fb[i].name, (unsigned long long)v, fb[i].sightings);
    }
    LOG("LOUDFB summary: %d of %d fallback counters moved (frame %llu)\n", moved, nfb, (unsigned long long)hle_frame);
}
