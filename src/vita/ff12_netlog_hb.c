/* ff12_netlog_hb.c - the pack's fields of the --netlog heartbeat (the core's hle_vita_netlog.c, once a second, on
 * its own thread - so they keep coming when the game's thread hangs). Counters that exist anyway, read as they are
 * (another thread's: an odd value is possible, never a lock), as rates over the last heartbeat:
 *   vu1=  VU1 micro program starts (MSCAL)     vu1run= translated runs     xgk= XGKICKs
 *   prims= GS primitives                        gsKB= GS transfer KB
 *   vifbusy= / gsbusy= the VIF1 / GS threads' busy share (%)   pq= presents queued (the game waits at 2)
 *   gpu= the GPU back-end's state (0 not started, 1 starting, 2 on, -1 failed)
 * With --catchup / --gamespeed (frameskip; pack_main.c ff12_speedb_update):
 *   fps= rendered frames per second   steps= logic steps per rendered frame (1.00: no frames skipped)
 *   game= game speed: VBlanks of game logic per real VBlank (100 % = full speed; under it once K steps per frame
 *         are not enough, and outside the field, where no extra steps run)
 *   ffwd= rendered frames with --ffwd's fast-forward on in the last heartbeat (only when some were) */
#include <stdio.h>
#include "hle.h"

extern uint64_t ff12_vu1_stats[8];                 /* MSCAL, translated runs, skipped, XGKICK, ... (ff12_vif1.c) */
extern uint64_t gs_stats[16];                      /* [0] primitives, [2] transfer bytes (ff12_gs.c) */
extern volatile int ff12_gpu_state;
extern int ff12_speedb_live;
extern volatile uint32_t ff12_fsk_frames, ff12_fsk_steps100, ff12_fsk_lvbl100;   /* (pack_main.c) */
extern volatile uint32_t ff12_fsk_iv100, ff12_fsk_k100;
extern int ff12_catchup;
extern volatile uint32_t ff12_ffwd_frames;         /* --ffwd (pack_main.c) */
int ff12_gfxq_hb(uint64_t *vif_busy, uint64_t *gs_busy, int *presents);

int hle_pack_netlog_hb(char *buf, unsigned n, unsigned dt_us)
{
    static uint64_t l_ms, l_run, l_xgk, l_prim, l_gsb, l_vb, l_gb;
    static uint32_t l_ff, l_fs, l_fl, l_fw, l_iv, l_kk;
    uint32_t fw = ff12_ffwd_frames;
    uint32_t iv = ff12_fsk_iv100, kk = ff12_fsk_k100;
    uint32_t ff = ff12_fsk_frames, fs = ff12_fsk_steps100, fl = ff12_fsk_lvbl100;
    uint64_t ms = ff12_vu1_stats[0], run = ff12_vu1_stats[1], xgk = ff12_vu1_stats[3], prim = gs_stats[0];
    uint64_t gsb = gs_stats[2], vb = 0, gb = 0;
    int pq = -1, thr = ff12_gfxq_hb(&vb, &gb, &pq);
    int o;
    if (!dt_us) dt_us = 1000000u;
#define RATE(x, l) ((unsigned long long)((x) - (l)) * 1000000ull / dt_us)
    o = snprintf(buf, n, "vu1=%llu vu1run=%llu xgk=%llu prims=%llu gsKB=%llu", RATE(ms, l_ms), RATE(run, l_run),
                 RATE(xgk, l_xgk), RATE(prim, l_prim), RATE(gsb, l_gsb) >> 10);
    if (thr && o > 0 && (unsigned)o < n)
        o += snprintf(buf + o, n - (unsigned)o, " vifbusy=%u%% gsbusy=%u%% pq=%d", (unsigned)((vb - l_vb) * 100u / dt_us),
                      (unsigned)((gb - l_gb) * 100u / dt_us), pq);
    if (o > 0 && (unsigned)o < n) o += snprintf(buf + o, n - (unsigned)o, " gpu=%d", ff12_gpu_state);
    if (ff12_speedb_live && ff > l_ff && o > 0 && (unsigned)o < n) {   /* integers only (see the core's make_hb) */
        unsigned fps10 = (unsigned)((uint64_t)(ff - l_ff) * 10000000ull / dt_us);
        unsigned st100 = (fs - l_fs) / (ff - l_ff);
        unsigned game = (unsigned)((uint64_t)(fl - l_fl) * 1000000000ull / ((uint64_t)dt_us * 5994u));   /* per mille */
        o += snprintf(buf + o, n - (unsigned)o, " fps=%u.%u steps=%u.%02u game=%u%%", fps10 / 10, fps10 % 10,
                      st100 / 100, st100 % 100, (game + 5) / 10);
        if (fw != l_fw && o > 0 && (unsigned)o < n) o += snprintf(buf + o, n - (unsigned)o, " ffwd=%u", fw - l_fw);
        /* at the END of the line: drawn=<fps drawn>/<fps the game asks for> nofs=<speed without frameskip %> skip=<mean k> */
        unsigned tgt10 = (unsigned)(59940ull * (ff - l_ff) / (iv - l_iv ? iv - l_iv : 1));
        unsigned nofs = (unsigned)((uint64_t)(iv - l_iv) * 100000000ull / ((uint64_t)dt_us * 5994u));
        unsigned sk100 = (kk - l_kk) / (ff - l_ff);
        if (o > 0 && (unsigned)o < n) {
            o += snprintf(buf + o, n - (unsigned)o, " drawn=%u.%u/%u.%u nofs=%u%%", fps10 / 10, fps10 % 10, tgt10 / 10,
                          tgt10 % 10, nofs);
            if (ff12_catchup > 0 && o > 0 && (unsigned)o < n)
                o += snprintf(buf + o, n - (unsigned)o, " skip=%u.%02u", sk100 / 100, sk100 % 100);
        }
    }
    {   /* --menu30: drawn menu frames presented per second (mdrawn=), and undrawn calls per second (mskip=) */
        extern int ff12_menu30; extern uint32_t ff12_m30_st[8];
        static uint32_t l_p, l_u;
        uint32_t p = ff12_m30_st[2], u = ff12_m30_st[1];
        if (ff12_menu30 > 0 && (p != l_p || u != l_u) && o > 0 && (unsigned)o < n)
            o += snprintf(buf + o, n - (unsigned)o, " mdrawn=%llu mskip=%llu", RATE(p, l_p), RATE(u, l_u));
        l_p = p, l_u = u;
    }
#undef RATE
    l_ms = ms, l_run = run, l_xgk = xgk, l_prim = prim, l_gsb = gsb, l_vb = vb, l_gb = gb;
    l_ff = ff, l_fs = fs, l_fl = fl, l_fw = fw, l_iv = iv, l_kk = kk;
    return o;
}

/* (lane GTHREAD 2026-12-11) S10's mode by load (core x_iopcore1, hle_iop_rt.c asks at each vblank step): the IOP
 * worker pays where the game thread is the wall next to an idle core (play-args MQ +7-12 %, g9 / Mateus p1 +2-5 %) and
 * costs where the VIF1 / GS threads are near full (Garuda -3 %, Mateus' flush window -4 %): it runs above them. Over
 * each ~1 s: max(VIF1, GS busy) >= --iopc1hi % (default 80; measured with the worker on) -> in line (2); < --iopc1lo %
 * (default 72; measured in line) -> the worker (1). Modes 1 and 2 have the same game semantics, so switching is free
 * of guest effects. --iopc1auto 0: no opinion (the core's x_iopcore1 alone). */
#include <psp2/kernel/processmgr.h>
int ff12_iopc1auto = 1, ff12_iopc1hi = 80, ff12_iopc1lo = 72;
static int ia_mode = 1;
static uint64_t ia_t, ia_vb, ia_gb, ia_n[2];
int hle_pack_iopc1_mode(void)
{
    if (!ff12_iopc1auto) return 0;
    const uint64_t t = sceKernelGetProcessTimeWide();
    if (!ia_t) { int pq; ia_t = t; ff12_gfxq_hb(&ia_vb, &ia_gb, &pq); return ia_mode; }
    if (t - ia_t < 1000000u) return ia_mode;
    uint64_t vb = 0, gb = 0; int pq = -1;
    if (!ff12_gfxq_hb(&vb, &gb, &pq)) return ia_mode;
    const uint64_t dt = t - ia_t;
    const unsigned v = (unsigned)((vb - ia_vb) * 100u / dt), g = (unsigned)((gb - ia_gb) * 100u / dt), m = v > g ? v : g;
    ia_t = t; ia_vb = vb; ia_gb = gb;
    const int was = ia_mode;
    if (ia_mode == 1 && m >= (unsigned)ff12_iopc1hi) ia_mode = 2;
    else if (ia_mode == 2 && m < (unsigned)ff12_iopc1lo) ia_mode = 1;
    ia_n[ia_mode - 1]++;
    if (was != ia_mode) { static unsigned lg; if (lg++ < 40) LOG("IOPC1AUTO f%llu: vif %u %% gs %u %% -> %s\n", (unsigned long long)hle_frame, v, g, ia_mode == 1 ? "worker" : "in line"); }
    return ia_mode;
}
void ff12_iopc1auto_report(void)
{
    if (ia_n[0] + ia_n[1]) LOG("IOPC1AUTO: seconds on the worker %llu, in line %llu\n", (unsigned long long)ia_n[0], (unsigned long long)ia_n[1]);
}
