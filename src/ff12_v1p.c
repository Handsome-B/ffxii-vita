/* ff12_v1p.c - debug: --vif1prof (ff12_v1p.h): the VIF1 thread's wall time over frame windows by zone and VU1 program */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_v1p.h"
#include "ff12_prod.h"
#ifdef HLE_VITA
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#endif

int ff12_v1p_act, ff12_v1p_nwin;
uint64_t ff12_v1p_frame;
#define WMAX 16
static struct { long long from, n; } win[WMAX];
static int wcur;                                   /* the next window to open / the open one */

/* debug --v1mem N (Vita): the VIF1 thread's memory behaviour (vita/ff12_gfxq.c: ring stats, touch; here: the PMU).
   ff12_pmu_init (on the VIF1 thread's core): PMUSERENR read (PL0 may always read it); when it lets user mode use the
   PMU, the cycle counter and 6 event counters (PMU_EV) are set up on this core and ff12_pmu_ok = 1. With --v1mem 4 and
   the PMU usable, --vif1prof's zones run on the cycle counter (444 MHz) and also sum the events per zone (VIF1PMU). */
int ff12_v1mem, ff12_pmu_ok;
uint64_t ff12_v1mem_b[5];
uint32_t ff12_pmu_user;                            /* PMUSERENR as read */
#ifdef HLE_VITA
static const uint32_t pmu_ev[FF12_PMU_NEV] = {0x61, 0x60, 0x03, 0x68, 0x81, 0x80};
static const char *const pmu_evname[FF12_PMU_NEV] = {"D-stall", "I-stall", "L1D refill", "instr", "write stall", "PLD stall"};
uint32_t ff12_pmu_init(void)
{
    uint32_t u, pmcr;
    __asm__ volatile("mrc p15, 0, %0, c9, c14, 0" : "=r"(u));
    ff12_pmu_user = u;
    if (!(u & 1)) return u;
    __asm__ volatile("mrc p15, 0, %0, c9, c12, 0" : "=r"(pmcr));
    uint32_t n = (pmcr >> 11) & 31;
    for (uint32_t k = 0; k < FF12_PMU_NEV && k < n; k++) {
        __asm__ volatile("mcr p15, 0, %0, c9, c12, 5" :: "r"(k));
        __asm__ volatile("isb");
        __asm__ volatile("mcr p15, 0, %0, c9, c13, 1" :: "r"(pmu_ev[k]));
    }
    uint32_t en = 0x80000000u | ((1u << (n < FF12_PMU_NEV ? n : FF12_PMU_NEV)) - 1);
    __asm__ volatile("mcr p15, 0, %0, c9, c12, 1" :: "r"(en));
    pmcr = (pmcr & ~8u) | 1u | 2u | 4u;            /* E, P / C reset, D off (every cycle) */
    __asm__ volatile("mcr p15, 0, %0, c9, c12, 0" :: "r"(pmcr));
    __asm__ volatile("isb");
    uint32_t c0 = ff12_pmu_cc(), c1;
    for (volatile int k = 0; k < 1000; k++) {}
    c1 = ff12_pmu_cc();
    uint32_t e[FF12_PMU_NEV];
    ff12_pmu_read(e);
    LOG("V1MEM PMU: PMUSERENR %x PMCR %x (%u counters), cycle counter %u -> %u, events %u %u %u %u %u %u\n", u, pmcr, n,
        c0, c1, e[0], e[1], e[2], e[3], e[4], e[5]);
    ff12_pmu_ok = c1 != c0 && n >= FF12_PMU_NEV;
    return u;
}
const char *ff12_pmu_name(int k) { return pmu_evname[k]; }
static int v1p_pmu;                                /* this window runs on the PMU */
static uint64_t cc_ext;
static uint32_t cc_last;
static uint32_t ev_last[FF12_PMU_NEV];
#endif

/* the clock: ns (Vita: the process time, 1 us steps; --v1mem 4 with the PMU: the cycle counter) */
static inline uint64_t now_ns(void)
{
#ifdef HLE_VITA
    if (v1p_pmu) { uint32_t c = ff12_pmu_cc(); cc_ext += (uint32_t)(c - cc_last); cc_last = c; return cc_ext * 9 / 4; }
    return (uint64_t)sceKernelGetProcessTimeWide() * 1000u;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
#endif
}

static const char *const zname[V1P_NFIXED] = {
    "outside (Vita: idle, waiting for the game's records; host: the game's own work)", "record loop / dispatch",
    "VIF code parsing", "UNPACK", "MPG upload", "MSCAL setup (hash, lookup, native checks)",
    "DIRECT to GS side", "PATH3 to GS side", "intake scan", "PATH1 kick to GS side", "native batch submit",
    "B2 record building", "GS ring full: waiting", "vblank / present / store", "mode2 setup", "mode2 skinning",
    "mode2 strip loop", "gfx_do own", "cchar3b record own", "cchar3 replay own", "cchar M1 hooks", "cenv record",
    "nenv lit lighting", "nenv degenerate tests", "nenv emit", "nenv defines", "B2 record write (send)"};
#define PMAX 192                                   /* programs per window (more: the rest in one slot) */
#define ZMAX (V1P_NFIXED + PMAX + 1)
typedef struct { uint64_t self, incl, n, nat, nat_incl, img; uint32_t addr, prod; uint64_t ev[FF12_PMU_NEV]; } Z;
static Z z[ZMAX];
static int nprog;
static uint16_t ptab[1024];                        /* (img, addr) -> slot + 1 */
#define SMAX 48
static struct { int zone; uint64_t t0; } stk[SMAX];
static int depth;
static volatile int cur;                           /* (volatile: --v1mem 16's sampler reads it from another core) */
/* --v1mem 16 (Vita): the window sampled, not timed - zones change `cur` alone (no clock read), a thread on core 0
   counts `cur` every ~0.37 ms (sceKernelDelayThread's least sleep): the shares without the clock reads' distortion */
static int v1p_samp;
static volatile uint32_t samp[ZMAX], samp_n;
static volatile uint32_t samp_p[PR_N][V1P_NFIXED + 1];   /* (census2: by producer x zone; [V1P_NFIXED] = the programs) */
static uint64_t time_p[PR_N][V1P_NFIXED + 1];      /* (census2, timed windows: ns by producer x zone) */
/* --rtprof 1 (rthreads, Vita debug): with --vif1prof windows, the sampler below also counts the GS thread (the record /
   batch item kind it works on or idle, ff12_gz.c's zone, ff12_bt.h's flush stage, all sampled: no clock reads on that
   thread), the VIF1 thread's record / item kind, and the game thread's waits (ff12_eep.h); RTPROF lines at the window's
   end, with both threads' run time (runClocks: what preemption took). --rtprof implies --v1mem 16 (the VIF1 zones
   sampled too) and runs the sampler on core 1 (the VIF1 thread's: the one with idle time) */
int ff12_rtprof;
#ifdef HLE_VITA
#include "ff12_bt.h"
#include "ff12_gz.h"                              /* (GZ_MAX) */
#include "ff12_eep.h"
#define RTK 32
extern volatile uint8_t ff12_rt_v1_kind, ff12_rt_gs_kind, ff12_rt_gs_prod;
extern int ff12_gz_cur(void);
extern const char *ff12_gz_name(int slot);
extern const char *ff12_rt_kind_name(int k);
extern const char *ff12_bt_stage_name(int s);
extern int ff12_gfxq_runclk(uint64_t v[6]);
extern int ff12_gfxq_gsstate(unsigned *status, unsigned *wtype, const char **wname, int *cpu, unsigned *intr, unsigned *tpre);
/* --rtprof 2 (P1, batch 4): at each sample where the GS thread is not idle, its scheduler state (status, wait type and
   object) by zone: where the "busy" thread is not on the CPU */
#define GST_W 12
static volatile uint32_t rs_gst[4][GZ_MAX], rs_gst_cpu[4], rs_gw_n[GST_W][GZ_MAX];
static volatile uint32_t rs_gx[2][2], rs_gl[8], rs_gi, rs_gt; static uint32_t rs_pi, rs_pt, rs_rl;   /* (ready x interrupt-since-last-sample; ready run lengths; interrupts, thread preemptions seen) */
#include <psp2/kernel/threadmgr.h>
extern SceUID hle_vita_thr_id[16] __attribute__((weak));
extern int hle_vita_thr_n __attribute__((weak));
extern const char *hle_vita_thr_name[16] __attribute__((weak));
static volatile uint32_t rs_pre[17];                /* GS ready samples: the noted thread [i] running on core 2 (16: none of them) */
static uint32_t rs_gw_ty[GST_W]; static const char *rs_gw_nm[GST_W]; static volatile int rs_gw_k;
static volatile uint32_t rs_gp[PR_N + 1][RTK], rs_gs[RTK][GZ_MAX], rs_bt[BT_NCLS][BT_N + 2], rs_v1[RTK], rs_v1z[RTK][4], rs_game[4][3], rs_n, rs_doz[GZ_MAX];
static volatile uint32_t rs_m30[RTK][GZ_MAX];       /* (M30GS) samples while the GS side works on an undrawn menu call */
static uint64_t rs_run0[6], rs_sc0;
extern uint64_t ff12_gxm_nscenes(void);
static void rt_sample(void)
{
    unsigned k = ff12_rt_gs_kind & (RTK - 1), z = (unsigned)ff12_gz_cur() & (GZ_MAX - 1);
    rs_gs[k][z]++;
    { extern volatile int ff12_m30_gs; if (ff12_m30_gs) rs_m30[k][z]++; }   /* (M30GS: --menu30's undrawn calls' GS work) */
    if (ff12_rtprof >= 2) {                        /* (P1: one thread-info call per sample) */
        unsigned st, wt, in, tp; const char *wn; int cpu;
        if (ff12_gfxq_gsstate(&st, &wt, &wn, &cpu, &in, &tp)) {
            unsigned c = st == 1 ? 0 : st == 2 ? 1 : st == 8 ? 2 : 3;
            if (rs_pi == ~0u) { rs_pi = in; rs_pt = tp; }   /* (a window's first sample) */
            unsigned di = in - rs_pi; rs_pi = in; rs_gi += di; rs_gt += tp - rs_pt; rs_pt = tp;
            rs_gx[c == 1][di > 0]++;
            if (c == 1 && &hle_vita_thr_n) {        /* (who is on the GS thread's core: the noted threads, each running there?) */
                int any = 0;
                for (int i = 0; i < hle_vita_thr_n && i < 16; i++) {
                    SceKernelThreadInfo ti;
                    memset(&ti, 0, sizeof ti);
                    ti.size = sizeof ti;
                    if (sceKernelGetThreadInfo(hle_vita_thr_id[i], &ti) >= 0 && ti.status == 1 && ti.currentCpuId == 2) { rs_pre[i]++; any = 1; }
                }
                if (!any) rs_pre[16]++;
            }
            if (c == 1) rs_rl++; else if (rs_rl) { rs_gl[rs_rl < 4 ? rs_rl - 1 : rs_rl < 6 ? 3 : rs_rl < 10 ? 4 : 5]++; rs_rl = 0; }
            if (k != 31) { rs_gst[c][z]++; rs_gst_cpu[cpu & 3]++; }
            if (c == 2 && k != 31) {
                int i = 0;
                for (; i < rs_gw_k; i++) if (rs_gw_ty[i] == wt && rs_gw_nm[i] == wn) break;
                if (i == rs_gw_k && i < GST_W) { rs_gw_ty[i] = wt; rs_gw_nm[i] = wn; rs_gw_k = i + 1; }
                if (i < GST_W) rs_gw_n[i][z]++;
            }
        }
    }
    { unsigned p = ff12_rt_gs_prod; rs_gp[p < PR_N ? p : PR_N][k]++; }
    if (k != 31) rs_bt[ff12_bt_scls & (BT_NCLS - 1)][ff12_bt_sl < BT_N + 2 ? ff12_bt_sl : BT_N + 1]++;
    if (k != 31 && ff12_bt_sl == BT_D_OUT) rs_doz[z]++;   /* (batch 7 P1: d_out by zone) */
    unsigned v = ff12_rt_v1_kind & (RTK - 1);
    rs_v1[v]++;
    int c = cur;                                   /* (the VIF1 kind by a coarse zone: VU1 program / ring wait / other) */
    rs_v1z[v][c >= V1P_NFIXED ? 1 : c == V1P_RINGWAIT ? 2 : c == V1P_OUT ? 3 : 0]++;
    unsigned w = ff12_eep_wait & 3, sb = ff12_eep_sub;
    rs_game[w][sb == EEP_S_QWAIT ? 1 : sb == EEP_S_COPY ? 2 : 0]++;
    rs_n++;
}
static void rt_open(void)
{
    memset((void *)rs_gs, 0, sizeof rs_gs); memset((void *)rs_m30, 0, sizeof rs_m30); memset((void *)rs_gp, 0, sizeof rs_gp); memset((void *)rs_bt, 0, sizeof rs_bt); memset((void *)rs_doz, 0, sizeof rs_doz); memset((void *)rs_v1, 0, sizeof rs_v1);
    memset((void *)rs_gst, 0, sizeof rs_gst); memset((void *)rs_gst_cpu, 0, sizeof rs_gst_cpu);
    memset((void *)rs_gx, 0, sizeof rs_gx); memset((void *)rs_gl, 0, sizeof rs_gl); rs_gi = rs_gt = rs_rl = 0; rs_pi = ~0u; memset((void *)rs_pre, 0, sizeof rs_pre);
    memset((void *)rs_gw_n, 0, sizeof rs_gw_n); rs_gw_k = 0;
    memset((void *)rs_v1z, 0, sizeof rs_v1z); memset((void *)rs_game, 0, sizeof rs_game); rs_n = 0;
    if (!ff12_gfxq_runclk(rs_run0)) memset(rs_run0, 0, sizeof rs_run0);
    rs_sc0 = ff12_gxm_nscenes();
}
static void rt_report(long long from, long long n, uint64_t wall_ns)
{
    uint64_t run[6] = {0}, N = rs_n ? rs_n : 1;
    ff12_gfxq_runclk(run);
    const double ms_v = wall_ns / 1e6 / (double)n / (double)N;   /* ms per vblank of the window per sample */
    uint64_t gidle = 0, v1idle = rs_v1[31];
    for (int z = 0; z < GZ_MAX; z++) gidle += rs_gs[31][z];
    LOG("RTPROF f%lld-%lld: %u samples over %.1f ms (%.2f ms per vblank); GS thread busy %.1f%% (%.2f ms/vblank), VIF1 "
        "thread busy %.1f%% (%.2f ms/vblank); run time (runClocks) VIF1 %.2f ms/vblank (preempted %llu by threads, %llu by "
        "interrupts), GS %.2f ms/vblank (%llu, %llu)\n", from, from + n, (unsigned)rs_n, wall_ns / 1e6, wall_ns / 1e6 / n,
        100.0 * (N - gidle) / N, (N - gidle) * ms_v, 100.0 * (N - v1idle) / N, (N - v1idle) * ms_v,
        (run[0] - rs_run0[0]) / 1e3 / n, (unsigned long long)(run[1] - rs_run0[1]), (unsigned long long)(run[2] - rs_run0[2]),
        (run[3] - rs_run0[3]) / 1e3 / n, (unsigned long long)(run[4] - rs_run0[4]), (unsigned long long)(run[5] - rs_run0[5]));
    if (ff12_rtprof >= 2) {                        /* P1: the GS thread's busy samples by scheduler state */
        static const char *const cn2[4] = {"running", "ready (not scheduled)", "waiting", "other"};
        char l2[1400];
        int q = snprintf(l2, sizeof l2, "RTPROF f%lld P1 GS busy samples by state (ms/vblank):", from);
        for (int c = 0; c < 4; c++) {
            uint64_t t = 0;
            for (int zz = 0; zz < GZ_MAX; zz++) t += rs_gst[c][zz];
            q += snprintf(l2 + q, sizeof l2 - (size_t)q, " %s %.3f;", cn2[c], t * ms_v);
        }
        q += snprintf(l2 + q, sizeof l2 - (size_t)q, " cpu: %u %u %u %u samples", rs_gst_cpu[0], rs_gst_cpu[1], rs_gst_cpu[2], rs_gst_cpu[3]);
        LOG("%s\n", l2);
        {
            uint64_t rdy = 0, sc = ff12_gxm_nscenes() - rs_sc0;
            for (int zz = 0; zz < GZ_MAX; zz++) rdy += rs_gst[1][zz];
            double rdy_ms = rdy * ms_v * (double)n;   /* (ready ms over the window) */
            LOG("RTPROF f%lld P1 GPU scenes begun %.2f per vblank; GS ready ms per interrupt %.3f, per scene %.3f\n", from,
                (double)sc / (double)n, rs_gi ? rdy_ms / (double)rs_gi : 0.0, sc ? rdy_ms / (double)sc : 0.0);
        }
        LOG("RTPROF f%lld P1 GS thread per sample (all samples, idle too): ready & interrupt since the last sample %u, ready & none %u, "
            "not ready & interrupt %u, not ready & none %u; interrupts seen %u (%.2f per vblank), thread preemptions %u; ready runs by length "
            "(samples of ~%.2f ms): 1: %u, 2: %u, 3: %u, 4-5: %u, 6-9: %u, 10+: %u\n", from, rs_gx[1][1], rs_gx[1][0], rs_gx[0][1],
            rs_gx[0][0], rs_gi, (double)rs_gi / (double)n, rs_gt, wall_ns / 1e6 / (double)N, rs_gl[0], rs_gl[1], rs_gl[2], rs_gl[3], rs_gl[4], rs_gl[5]);
        if (&hle_vita_thr_n) {
            q = snprintf(l2, sizeof l2, "RTPROF f%lld P1 GS ready samples: threads running on core 2 then (samples; %u ready samples; each ~%.2f ms):", from, rs_gx[1][0] + rs_gx[1][1], wall_ns / 1e6 / (double)N);
            for (int i = 0; i < hle_vita_thr_n && i < 16; i++) if (rs_pre[i]) q += snprintf(l2 + q, sizeof l2 - (size_t)q, " %s %u;", hle_vita_thr_name[i], rs_pre[i]);
            q += snprintf(l2 + q, sizeof l2 - (size_t)q, " none of them %u", rs_pre[16]);
            LOG("%s\n", l2);
        }
        for (int c = 1; c < 4; c++) {              /* not running: by zone */
            uint64_t t = 0, zt[GZ_MAX];
            for (int zz = 0; zz < GZ_MAX; zz++) t += (zt[zz] = rs_gst[c][zz]);
            if (!t) continue;
            q = snprintf(l2, sizeof l2, "RTPROF f%lld P1 %s by zone (ms/vblank):", from, cn2[c]);
            for (int r = 0; r < 14; r++) {
                int b = -1;
                for (int zz = 0; zz < GZ_MAX; zz++) if (zt[zz] && (b < 0 || zt[zz] > zt[b])) b = zz;
                if (b < 0) break;
                q += snprintf(l2 + q, sizeof l2 - (size_t)q, " %s %.3f;", ff12_gz_name(b), zt[b] * ms_v);
                zt[b] = 0;
            }
            LOG("%s\n", l2);
        }
        for (int i = 0; i < rs_gw_k && i < GST_W; i++) {
            uint64_t t = 0, zt[GZ_MAX];
            for (int zz = 0; zz < GZ_MAX; zz++) t += (zt[zz] = rs_gw_n[i][zz]);
            q = snprintf(l2, sizeof l2, "RTPROF f%lld P1 waiting type %x on %s %.3f ms/vblank; zones:", from, rs_gw_ty[i], rs_gw_nm[i], t * ms_v);
            for (int r = 0; r < 8; r++) {
                int b = -1;
                for (int zz = 0; zz < GZ_MAX; zz++) if (zt[zz] && (b < 0 || zt[zz] > zt[b])) b = zz;
                if (b < 0) break;
                q += snprintf(l2 + q, sizeof l2 - (size_t)q, " %s %.3f;", ff12_gz_name(b), zt[b] * ms_v);
                zt[b] = 0;
            }
            LOG("%s\n", l2);
        }
    }
    static const char *const gw[4] = {"working", "present slot", "ring 1 room", "store"};
    static const char *const gs[3] = {"", " / ring wake or --dmaimg wait", " / ring copy"};
    char line[1600];
    int o = snprintf(line, sizeof line, "RTPROF f%lld game thread (ms/vblank):", from);
    for (int w = 0; w < 4; w++) for (int q = 0; q < 3; q++)
        if (rs_game[w][q]) o += snprintf(line + o, sizeof line - (size_t)o, " %s%s %.2f;", gw[w], gs[q], rs_game[w][q] * ms_v);
    LOG("%s\n", line);
    o = snprintf(line, sizeof line, "RTPROF f%lld VIF1 by kind (ms/vblank: all = other + VU1 programs + GS ring wait):", from);
    for (int k = 0; k < RTK; k++)
        if (rs_v1[k] * 500 >= N)
            o += snprintf(line + o, sizeof line - (size_t)o, " %s %.2f = %.2f + %.2f + %.2f;", ff12_rt_kind_name(k),
                          rs_v1[k] * ms_v, (rs_v1z[k][0] + rs_v1z[k][3]) * ms_v, rs_v1z[k][1] * ms_v, rs_v1z[k][2] * ms_v);
    LOG("%s\n", line);
    o = snprintf(line, sizeof line, "RTPROF f%lld GS by kind (ms/vblank):", from);
    for (int k = 0; k < RTK; k++) {
        uint64_t t = 0;
        for (int z = 0; z < GZ_MAX; z++) t += rs_gs[k][z];
        if (t * 500 >= N) o += snprintf(line + o, sizeof line - (size_t)o, " %s %.2f;", ff12_rt_kind_name(k), t * ms_v);
    }
    LOG("%s\n", line);
    for (unsigned p = 0; p <= PR_N; p++) {         /* the GS side by the VIF1 side's producer (ring 2's pad) */
        uint64_t t = 0;
        for (int k = 0; k < RTK; k++) if (k != 31 && k != 30) t += rs_gp[p][k];
        if (t * 500 < N) continue;
        o = snprintf(line, sizeof line, "RTPROF f%lld GS producer %s %.2f ms/vblank:", from, p < PR_N ? ff12_prod_name(p) : "?",
                     t * ms_v);
        for (int k = 0; k < RTK; k++)
            if (k != 31 && k != 30 && rs_gp[p][k] * 1000 >= N)
                o += snprintf(line + o, sizeof line - (size_t)o, " %s %.2f;", ff12_rt_kind_name(k), rs_gp[p][k] * ms_v);
        LOG("%s\n", line);
    }
    {   /* the GS zones (self), all kinds together, then the top kind x zone cells */
        uint64_t zt[GZ_MAX] = {0};
        for (int k = 0; k < RTK; k++) if (k != 31) for (int z = 0; z < GZ_MAX; z++) zt[z] += rs_gs[k][z];
        o = snprintf(line, sizeof line, "RTPROF f%lld GS zones busy (self ms/vblank):", from);
        uint8_t dn[GZ_MAX] = {0};
        for (int r = 0; r < 40 && o < (int)sizeof line - 80; r++) {
            int b = -1;
            for (int z = 0; z < GZ_MAX; z++) if (!dn[z] && zt[z] && (b < 0 || zt[z] > zt[b])) b = z;
            if (b < 0 || zt[b] * 1000 < N) break;
            dn[b] = 1;
            o += snprintf(line + o, sizeof line - (size_t)o, " %s %.2f;", ff12_gz_name(b), zt[b] * ms_v);
        }
        LOG("%s\n", line);
        static uint8_t dc[RTK][GZ_MAX];
        memset(dc, 0, sizeof dc);
        o = snprintf(line, sizeof line, "RTPROF f%lld GS kind x zone (ms/vblank):", from);
        for (int r = 0; r < 30 && o < (int)sizeof line - 90; r++) {
            int bk = -1, bz = -1;
            for (int k = 0; k < RTK; k++) if (k != 31) for (int z = 0; z < GZ_MAX; z++)
                if (!dc[k][z] && rs_gs[k][z] && (bk < 0 || rs_gs[k][z] > rs_gs[bk][bz])) bk = k, bz = z;
            if (bk < 0 || rs_gs[bk][bz] * 1000 < N) break;
            dc[bk][bz] = 1;
            o += snprintf(line + o, sizeof line - (size_t)o, " %s/%s %.2f;", ff12_rt_kind_name(bk), ff12_gz_name(bz),
                          rs_gs[bk][bz] * ms_v);
        }
        LOG("%s\n", line);
    }
    {   /* (M30GS) the undrawn menu calls' share: by kind, then the top kind x zone cells */
        uint64_t t = 0, kt[RTK] = {0};
        for (int k = 0; k < RTK; k++) for (int z = 0; z < GZ_MAX; z++) { kt[k] += rs_m30[k][z]; t += rs_m30[k][z]; }
        if (t) {
            o = snprintf(line, sizeof line, "RTPROF f%lld GS while undrawn (--menu30) %.2f ms/vblank by kind:", from, t * ms_v);
            for (int k = 0; k < RTK; k++) if (kt[k] * 1000 >= N) o += snprintf(line + o, sizeof line - (size_t)o, " %s %.2f;", ff12_rt_kind_name(k), kt[k] * ms_v);
            LOG("%s\n", line);
            static uint8_t dc[RTK][GZ_MAX];
            memset(dc, 0, sizeof dc);
            o = snprintf(line, sizeof line, "RTPROF f%lld GS while undrawn kind x zone (ms/vblank):", from);
            for (int r = 0; r < 30 && o < (int)sizeof line - 90; r++) {
                int bk = -1, bz = -1;
                for (int k = 0; k < RTK; k++) for (int z = 0; z < GZ_MAX; z++)
                    if (!dc[k][z] && rs_m30[k][z] && (bk < 0 || rs_m30[k][z] > rs_m30[bk][bz])) bk = k, bz = z;
                if (bk < 0 || rs_m30[bk][bz] * 1000 < N) break;
                dc[bk][bz] = 1;
                o += snprintf(line + o, sizeof line - (size_t)o, " %s/%s %.2f;", ff12_rt_kind_name(bk), ff12_gz_name(bz), rs_m30[bk][bz] * ms_v);
            }
            LOG("%s\n", line);
        }
    }
    static const char *const cn[BT_NCLS] = {"gs", "hud", "char", "nat", "gs/b2", "hud/b2", "char/b2", "nat/b2"};
    for (int c = 0; c < BT_NCLS; c++) {
        uint64_t t = 0;
        for (int st = 0; st < BT_N + 2; st++) t += rs_bt[c][st];
        if (t * 500 < N) continue;
        o = snprintf(line, sizeof line, "RTPROF f%lld GS flush stages, class %s %.2f ms/vblank (after the mark):", from, cn[c],
                     t * ms_v);
        for (int st = 0; st < BT_N + 2; st++)
            if (rs_bt[c][st] * 1000 >= N)
                o += snprintf(line + o, sizeof line - (size_t)o, " %s %.2f;", ff12_bt_stage_name(st), rs_bt[c][st] * ms_v);
        LOG("%s\n", line);
    }
    {   /* (batch 7 P1: the d_out stage's samples by zone, largest first) */
        uint64_t t = 0;
        for (int z = 0; z < GZ_MAX; z++) t += rs_doz[z];
        if (t * 1000 >= N) {
            uint8_t dn[GZ_MAX] = {0};
            o = snprintf(line, sizeof line, "RTPROF f%lld GS d_out by zone %.2f ms/vblank:", from, t * ms_v);
            for (int r = 0; r < 16 && o < (int)sizeof line - 60; r++) {
                int bz = -1;
                for (int z = 0; z < GZ_MAX; z++) if (!dn[z] && rs_doz[z] && (bz < 0 || rs_doz[z] > rs_doz[bz])) bz = z;
                if (bz < 0 || rs_doz[bz] * 2000 < N) break;
                dn[bz] = 1;
                o += snprintf(line + o, sizeof line - (size_t)o, " %s %.2f;", ff12_gz_name(bz), rs_doz[bz] * ms_v);
            }
            LOG("%s\n", line);
        }
    }
}
int ff12_v1p_samp_main(SceSize args, void *argp)
{
    (void)args; (void)argp;
    for (;;) {
        sceKernelDelayThread(100);
        if (ff12_v1p_act && v1p_samp) {
            int c = cur;
            if (c >= 0 && c < ZMAX) {
                samp[c]++; samp_n++;
                unsigned p = ff12_prod_v;
                if (p < PR_N) samp_p[p][c < V1P_NFIXED ? c : V1P_NFIXED]++;
            }
            if (ff12_rtprof) rt_sample();
        }
    }
    return 0;
}
#endif
static uint64_t t_last, t_open, reads;
static int nat_flag;
static uint64_t read_ns;                           /* the clock read's own cost (measured at a window's opening) */

int ff12_v1p_depth(void) { return depth; }

int ff12_v1p_parse(const char *s)
{
    ff12_v1p_nwin = 0;
    while (s && *s && ff12_v1p_nwin < WMAX) {
        char *e;
        long long a = strtoll(s, &e, 10), b = 600;
        if (e == s) return 0;
        if (*e == ':') { s = e + 1; b = strtoll(s, &e, 10); if (e == s) return 0; }
        win[ff12_v1p_nwin].from = a;
        win[ff12_v1p_nwin++].n = b > 0 ? b : 1;
        s = *e == ',' ? e + 1 : e;
        if (*e && *e != ',') return 0;
    }
    for (int i = 0; i < ff12_v1p_nwin; i++)        /* in order */
        for (int j = i + 1; j < ff12_v1p_nwin; j++)
            if (win[j].from < win[i].from) { long long f = win[i].from, n = win[i].n; win[i] = win[j]; win[j].from = f; win[j].n = n; }
    return ff12_v1p_nwin > 0;
}

static inline uint64_t tick_to(int next)           /* the interval so far to the zone running; `next` runs from now */
{
    if (v1p_samp) { cur = next; return 0; }
    uint64_t t = now_ns();
    reads++;
    z[cur].self += t - t_last;
    { unsigned p_ = FF12_PROD_V; if (p_ < PR_N && cur >= 0) time_p[p_][cur < V1P_NFIXED ? cur : V1P_NFIXED] += t - t_last; }
#ifdef HLE_VITA
    if (v1p_pmu) {
        uint32_t e[FF12_PMU_NEV];
        ff12_pmu_read(e);
        for (int k = 0; k < FF12_PMU_NEV; k++) { z[cur].ev[k] += (uint32_t)(e[k] - ev_last[k]); ev_last[k] = e[k]; }
    }
#endif
    t_last = t;
    cur = next;
    return t;
}

int ff12_v1p_enter(int zone)
{
    if (depth >= SMAX) return -1;
    int prev = cur;
    uint64_t t = tick_to(zone);
    stk[depth].zone = zone;
    stk[depth++].t0 = t;
    z[zone].n++;
    return prev;
}

void ff12_v1p_leave(int prev)
{
    if (!ff12_v1p_act || depth <= 0) return;       /* (the window closed under it: nothing to close) */
    int me = cur;
    uint64_t t = tick_to(prev);
    depth--;
    z[me].incl += t - stk[depth].t0;
}

void ff12_v1p_switch(int zone)
{
    if (!ff12_v1p_act || depth <= 0) return;
    int me = cur;
    uint64_t t = tick_to(zone);
    z[me].incl += t - stk[depth - 1].t0;
    stk[depth - 1].zone = zone;
    stk[depth - 1].t0 = t;
    z[zone].n++;
}

int ff12_v1p_prog_enter(uint64_t img, uint32_t addr)
{
    const uint32_t pr = FF12_PROD_V;              /* (census2: slots by producer too) */
    unsigned h = (unsigned)((img ^ (img >> 29) ^ (addr + 0x10000u * pr) * 0x9E3779B1u) & 1023);
    int s = -1;
    for (int j = 0; j < 1024; j++, h = (h + 1) & 1023) {
        if (!ptab[h]) {
            s = nprog < PMAX ? V1P_NFIXED + nprog++ : V1P_NFIXED + PMAX;   /* (the overflow slot: img 0) */
            if (s < V1P_NFIXED + PMAX) { ptab[h] = (uint16_t)(s + 1); z[s].img = img; z[s].addr = addr; z[s].prod = pr; }
            break;
        }
        int k = ptab[h] - 1;
        if (z[k].img == img && z[k].addr == addr && z[k].prod == pr) { s = k; break; }
    }
    if (s < 0) s = V1P_NFIXED + PMAX;
    nat_flag = 0;
    return ff12_v1p_enter(s);
}
void ff12_v1p_prog_native(void) { nat_flag = 1; }
void ff12_v1p_prog_leave(int prev)
{
    if (prev < 0 || !ff12_v1p_act || depth <= 0) return;
    int me = cur;
    uint64_t t0 = stk[depth - 1].t0;
    ff12_v1p_leave(prev);
    if (nat_flag) { z[me].nat++; z[me].nat_incl += t_last - t0; nat_flag = 0; }
}

static void report(long long from, long long n, uint64_t frames)
{
    uint64_t wall = t_last - t_open, sum = 0, progs = 0, progs_incl = 0, ncalls = 0, nnat = 0;
    for (int i = 0; i < ZMAX; i++) sum += z[i].self;
    for (int i = V1P_NFIXED; i < ZMAX; i++) { progs += z[i].self; progs_incl += z[i].incl; ncalls += z[i].n; nnat += z[i].nat; }
    double w = wall ? (double)wall : 1;
    LOG("VIF1PROF f%lld-%lld (%llu vblanks with VIF1 data): wall %.1f ms (%.2f ms per vblank of the window), parts sum "
        "%.1f ms; busy %.1f ms (%.1f%%); %llu clock reads, %.2f us each -> ~%.1f ms (%.1f%%) of the wall is this profile\n", from, from + n,
        (unsigned long long)frames, wall / 1e6, wall / 1e6 / (double)n, sum / 1e6,
        (wall - z[V1P_OUT].self) / 1e6, 100.0 * (double)(wall - z[V1P_OUT].self) / w, (unsigned long long)reads,
        read_ns / 1e3, (double)reads * read_ns / 1e6, 100.0 * (double)reads * read_ns / w);
    char line[1600];
    int o = snprintf(line, sizeof line, "VIF1PROF f%lld zones (self ms, %% of wall, entries): VU1 programs' own code %.1f "
                     "(%.1f%%, %llu calls, %llu native)", from, progs / 1e6, 100.0 * progs / w, (unsigned long long)ncalls,
                     (unsigned long long)nnat);
    int done[V1P_NFIXED] = {0};
    for (int k = 0; k < V1P_NFIXED && o < (int)sizeof line - 160; k++) {   /* the costliest first */
        int b = -1;
        for (int i = 0; i < V1P_NFIXED; i++) if (!done[i] && (b < 0 || z[i].self > z[b].self)) b = i;
        done[b] = 1;
        if (!z[b].self && !z[b].n) continue;
        o += snprintf(line + o, sizeof line - (size_t)o, "; %s %.1f (%.1f%%, %llu)", zname[b], z[b].self / 1e6,
                      100.0 * z[b].self / w, (unsigned long long)z[b].n);
    }
    LOG("%s\n", line);
    if (1) {                                  /* (census2: --v1mem 16's samples by producer, ff12_prod.h) */
        uint64_t ns = samp_n; const int sm = samp_n != 0;
        for (unsigned p = 0; p < PR_N; p++) {
            uint64_t tot = 0;
            for (int i = 0; i < V1P_NFIXED + 1; i++) if (i != V1P_OUT) tot += sm ? samp_p[p][i] : time_p[p][i];
            if (!tot) continue;
            int q = snprintf(line, sizeof line, "VIF1PROF f%lld PRODUCER %s: %.2f ms per vblank (%.1f%% of the wall)", from,
                             ff12_prod_name(p), (sm ? (double)tot * w / ns : (double)tot) / 1e6 / (double)n, 100.0 * (sm ? tot / (double)ns : tot / w));
            uint8_t dz[V1P_NFIXED + 1] = {0};
            for (int k = 0; k < V1P_NFIXED + 1 && q < (int)sizeof line - 120; k++) {
                int b = -1;
                for (int i = 0; i < V1P_NFIXED + 1; i++)
                    if (!dz[i] && i != V1P_OUT && (b < 0 || (sm ? samp_p[p][i] > samp_p[p][b] : time_p[p][i] > time_p[p][b]))) b = i;
                uint64_t vb = b < 0 ? 0 : sm ? samp_p[p][b] : time_p[p][b];
                if (!vb) break;
                dz[b] = 1;
                if (vb * 200 < tot) break;   /* (zones under 0.5 % of the producer's left out) */
                q += snprintf(line + q, sizeof line - (size_t)q, "; %s %.2f", b == V1P_NFIXED ? "VU1 programs" : zname[b],
                              (sm ? (double)vb * w / ns : (double)vb) / 1e6 / (double)n);
            }
            LOG("%s\n", line);
        }
    }
#ifdef HLE_VITA
    if (v1p_pmu) {                                 /* per zone (and the programs together): the events */
        uint64_t pe[FF12_PMU_NEV] = {0}, pc = 0;
        for (int i = V1P_NFIXED; i < ZMAX; i++) { pc += z[i].self; for (int k = 0; k < FF12_PMU_NEV; k++) pe[k] += z[i].ev[k]; }
        for (int i = -1; i < V1P_NFIXED; i++) {
            const uint64_t *e = i < 0 ? pe : z[i].ev;
            uint64_t ns = i < 0 ? pc : z[i].self, cyc = ns * 4 / 9;
            if (!cyc || ns < wall / 1000) continue;
            LOG("VIF1PMU f%lld %s: %.1f ms; D-stall %.1f%% I-stall %.1f%% write-stall %.1f%% PLD-stall %.1f%%; L1D refills %llu "
                "(%.1f stall cycles each); instr %llu (IPC %.2f)\n", from, i < 0 ? "VU1 programs" : zname[i], ns / 1e6,
                100.0 * e[0] / cyc, 100.0 * e[1] / cyc, 100.0 * e[4] / cyc, 100.0 * e[5] / cyc, (unsigned long long)e[2],
                e[2] ? (double)e[0] / e[2] : 0.0, (unsigned long long)e[3], (double)e[3] / cyc);
        }
    }
#endif
    LOG("VIF1PROF f%lld programs: %d (with what they call: %.1f ms, %.1f%%); per program (image@entry, T translated / N "
        "native / NT both): calls, native calls, incl ms (%%), self ms, us/call incl\n", from, nprog, progs_incl / 1e6,
        100.0 * progs_incl / w);
    static uint8_t pd[PMAX + 1];
    memset(pd, 0, sizeof pd);
    for (int k = 0; k <= PMAX; k++) {
        int b = -1;
        for (int i = 0; i <= PMAX; i++) {
            const Z *p = &z[V1P_NFIXED + i];
            if (!pd[i] && p->n && (b < 0 || p->incl > z[V1P_NFIXED + b].incl)) b = i;
        }
        if (b < 0) break;
        pd[b] = 1;
        const Z *p = &z[V1P_NFIXED + b];
        if (k >= 40 && p->incl < wall / 1000) continue;   /* (the long tail under 0.1% left out after 40) */
        LOG("VIF1PROF f%lld prog %016llx@%x [%s] %s: calls %llu native %llu incl %.1f ms (%.1f%%) self %.1f ms, %.1f us/call%s\n",
            from, (unsigned long long)p->img, p->addr, ff12_prod_name(p->prod), !p->nat ? "T" : p->nat == p->n ? "N" : "NT",
            (unsigned long long)p->n, (unsigned long long)p->nat, p->incl / 1e6, 100.0 * p->incl / w, p->self / 1e6,
            p->incl / 1e3 / (double)p->n, b == PMAX ? " (other programs: table full)" : "");
    }
}

static uint64_t w_frames, w_last;
void ff12_v1p_tick(uint64_t frame)
{
    if (wcur >= ff12_v1p_nwin) return;
    long long f = (long long)frame, from = win[wcur].from, end = from + win[wcur].n;
    if (ff12_v1p_act) {
        if (frame != w_last) { w_last = frame; w_frames++; }
        if (f < end || depth) return;
        tick_to(V1P_OUT);                          /* the window's end */
        ff12_v1p_act = 0;
        if (v1p_samp) {                            /* (sampled: the shares of the wall) */
            t_last = now_ns();
            uint64_t wall = t_last - t_open, n = samp_n ? samp_n : 1;
            for (int i = 0; i < ZMAX; i++) z[i].self = z[i].incl = samp[i] * wall / n;
            LOG("VIF1PROF f%lld: SAMPLED (--v1mem 16): %u samples, zone times = sample shares of the wall; entry counts "
                "are exact; incl = self\n", from, (unsigned)samp_n);
            v1p_samp = 0;
        }
        report(from, win[wcur].n, w_frames);
#ifdef HLE_VITA
        if (ff12_rtprof) rt_report(from, win[wcur].n, t_last - t_open);
#endif
        wcur++;
        while (wcur < ff12_v1p_nwin && win[wcur].from + win[wcur].n <= f) wcur++;   /* (windows passed: skipped) */
        from = wcur < ff12_v1p_nwin ? win[wcur].from : -1;
        if (wcur >= ff12_v1p_nwin) return;
        end = from + win[wcur].n;
    }
    if (f < from || f >= end) return;
#ifdef HLE_VITA
    v1p_pmu = ff12_pmu_ok && (ff12_v1mem & 4);     /* (--v1mem 4: the window on the PMU) */
    if (v1p_pmu) { cc_last = ff12_pmu_cc(); ff12_pmu_read(ev_last); }
#endif
#ifdef HLE_VITA
    if ((ff12_v1mem & 16) || ff12_rtprof) {
        static SceUID th = -1;
        extern int ff12_v1p_samp_main(SceSize, void *);
        if (th < 0) {
            th = sceKernelCreateThread("ff12_v1samp", ff12_v1p_samp_main, 0x10000100, 0x4000, 0,
                                       ff12_rtprof ? SCE_KERNEL_CPU_MASK_USER_1 : SCE_KERNEL_CPU_MASK_USER_0, NULL);
            if (th >= 0) sceKernelStartThread(th, 0, NULL);
        }
        if (th >= 0) { memset((void *)samp, 0, sizeof samp); memset((void *)samp_p, 0, sizeof samp_p); samp_n = 0; v1p_samp = 1; }
        if (th >= 0 && ff12_rtprof) rt_open();
    }
#endif
    memset(z, 0, sizeof z);                        /* a window opens */
    memset(time_p, 0, sizeof time_p);
    memset(ptab, 0, sizeof ptab);
    nprog = depth = 0;
    cur = V1P_OUT;
    reads = 0;
    uint64_t a = now_ns(), b = a;
    for (int k = 0; k < 1000; k++) b = now_ns();
    read_ns = (b - a) / 1000;
    t_open = t_last = now_ns();
    w_frames = 1;
    w_last = frame;
    ff12_v1p_act = 1;
    LOG("VIF1PROF f%lld: window open (to f%lld) at frame %llu\n", from, end, (unsigned long long)frame);
}

/* the window now or next, for the Vita's status line (as ff12_gsp_where) */
int ff12_v1p_where(int *idx, long long *from, long long *n)
{
    *idx = wcur;
    if (wcur < ff12_v1p_nwin) *from = win[wcur].from, *n = win[wcur].n;
    return ff12_v1p_nwin;
}
#ifndef HLE_VITA
void ff12_v1mem_touch(const void *p, uint32_t n) { (void)p; (void)n; }   /* (--v1mem 32: the Vita's, vita/ff12_gfxq.c) */
#endif
