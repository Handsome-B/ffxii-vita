/* ff12_netlog_hb.c - the pack's fields of the --netlog heartbeat (the core's hle_vita_netlog.c, once a second, on
 * its own thread - so they keep coming when the game's thread hangs). Counters that exist anyway, read as they are
 * (another thread's: an odd value is possible, never a lock), as rates over the last heartbeat:
 *   vu1=  VU1 micro program starts (MSCAL)     vu1run= translated runs     xgk= XGKICKs
 *   prims= GS primitives                        gsKB= GS transfer KB
 *   vifbusy= / gsbusy= the VIF1 / GS threads' busy share (%)   pq= presents queued (the game waits at 2)
 *   gpu= the GPU back-end's state (0 not started, 1 starting, 2 on, -1 failed) */
#include <stdio.h>
#include "hle.h"

extern uint64_t ff12_vu1_stats[8];                 /* MSCAL, translated runs, skipped, XGKICK, ... (ff12_vif1.c) */
extern uint64_t gs_stats[16];                      /* [0] primitives, [2] transfer bytes (ff12_gs.c) */
extern volatile int ff12_gpu_state;
int ff12_gfxq_hb(uint64_t *vif_busy, uint64_t *gs_busy, int *presents);

int hle_pack_netlog_hb(char *buf, unsigned n, unsigned dt_us)
{
    static uint64_t l_ms, l_run, l_xgk, l_prim, l_gsb, l_vb, l_gb;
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
#undef RATE
    l_ms = ms, l_run = run, l_xgk = xgk, l_prim = prim, l_gsb = gsb, l_vb = vb, l_gb = gb;
    return o;
}
