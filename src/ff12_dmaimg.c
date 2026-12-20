/* ff12_dmaimg.c - --dmaimg N: REF'd DIRECT payloads by reference (ff12_dmaimg.h; the ring side: vita/ff12_gfxq.c) */
#if !defined(HLE_VITA) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE                                /* (host debug FF12_DMAIMG_WATCH: REG_EFL) */
#endif
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_dmaimg.h"
#include "ff12_defaults.h"
#ifdef HLE_VITA
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/processmgr.h>
#endif

int ff12_dmaimg = -1;
int ff12_dmaimg_min = -1;
int ff12_dmaimg_verify = -1;
int ff12_dmaimg_q = -1;
int ff12_dmaimg_slack;                             /* --dmaimgslack N (batch 5 D2, vita/ff12_gfxq.c di_room; default 0 = off) */
static int di_state = -1;
uint32_t ff12_di_ref[DI_NBLK];
uint32_t ff12_di_ser;
volatile uint32_t ff12_di_done;
int ff12_di_tagdirect;
int ff12_di_cur;
/* stats: [0] records by reference, [1] their bytes, [2] writer calls, [3] writer calls that waited, [4] wait us,
   [5] max wait us, [6] compares, [7] compared bytes, [8] MISMATCHES, [9] writer calls off the game thread that would
   have waited, [10..16] lag histogram (vblanks: 0, 1, 2, 3-4, 5-8, 9-16, more), [17] max lag;
   host checker: [18] ranges checked to the end, [19] changed, covered by a waiting writer, [20] HAZARDS (changed, no
   waiting writer), [21] hashed bytes; [22] vblank starts that waited (--dmaimgage), [23] their us, [24] transfers
   copied as the VIF1 thread was behind; --dmaimgres (vita/ff12_gfxq.c): [25] records rescued, [26] their bytes, [27] waits
   for a record the VIF1 thread had taken, [28] waits as the arena was full, [29] copied at the hand-on as the rescue
   list was full, [30] rescue us (deadline + writers), [31] arena high-water bytes */
uint64_t ff12_di_st[48];
int ff12_dmaimg_resvif = FF12_DEF_DMAIMGRESVIF;                            /* --dmaimgresvif N (batch 8 GT2): --dmaimgres only while VIF1's idle share is N % or more */
int ff12_dmaimg_res = FF12_DEF_DMAIMGRES;
static void core_writing(uint32_t pa, uint32_t n) { ff12_di_writing(pa, n); }

int ff12_dmaimg_on(void)
{
    if (di_state >= 0) return di_state;
    if (ff12_dmaimg < 0) { const char *e = getenv("FF12_DMAIMG"); ff12_dmaimg = e ? atoi(e) : FF12_DEF_DMAIMG; }
    if (ff12_dmaimg_min < 0) { const char *e = getenv("FF12_DMAIMG_MIN"); ff12_dmaimg_min = e ? atoi(e) : 1040; }
    if (ff12_dmaimg_verify < 0) { const char *e = getenv("FF12_DMAIMG_VERIFY"); ff12_dmaimg_verify = e ? atoi(e) : 64; }
    if (ff12_dmaimg_q < 0) { const char *e = getenv("FF12_DMAIMG_Q"); ff12_dmaimg_q = e ? atoi(e) : 256; }
    if (ff12_dmaimg_age < 0) { const char *e = getenv("FF12_DMAIMG_AGE"); ff12_dmaimg_age = e ? atoi(e) : 2; }
    di_state = ff12_dmaimg > 0 ? (ff12_dmaimg > 2 ? 2 : ff12_dmaimg) : 0;
    if (di_state) {
        hle_ram_writing_hook = core_writing;
        LOG("GS: --dmaimg %d (REF'd DIRECT data of %d bytes or more by reference%s), --dmaimgverify %d, --dmaimgage %d, --dmaimgq %d, --dmaimgbehind %d\n",
            di_state, ff12_dmaimg_min, di_state == 2 ? "; CHECK: copied as before and compared with EE memory when run" : "",
            ff12_dmaimg_verify, ff12_dmaimg_age, ff12_dmaimg_q, ff12_dmaimg_behind);
        if (ff12_dmaimg_res) LOG("GS: --dmaimgres %d: every transfer by reference; rescue copies (arena %d KB) instead of the waits\n",
                                 ff12_dmaimg_res, ff12_dmaimg_res == 1 ? 4096 : ff12_dmaimg_res);
    }
    return di_state;
}

/* --dmaimgres: the serials given by callers other than ring 1's rescue list (ff12_uinat.c's UI references): the rescue
   cannot copy those, it waits for them (the newest DI_FS) */
uint32_t ff12_di_fs[DI_FS], ff12_di_fs_n;
static uint32_t di_mark_(uint32_t pa, uint32_t nb, int listed);
uint32_t ff12_di_mark(uint32_t pa, uint32_t nb) { return di_mark_(pa, nb, 0); }
uint32_t ff12_di_mark_listed(uint32_t pa, uint32_t nb) { return di_mark_(pa, nb, 1); }
static uint32_t di_mark_(uint32_t pa, uint32_t nb, int listed)
{
    uint32_t s = ++ff12_di_ser;
    if (!s) s = ++ff12_di_ser;                     /* (0: never a record's) */
    if (!listed && ff12_dmaimg_res) ff12_di_fs[ff12_di_fs_n++ & (DI_FS - 1)] = s;
    uint32_t b = pa >> DI_SHIFT, e = (pa + nb - 1) >> DI_SHIFT;
    for (; b <= e && b < DI_NBLK; b++) ff12_di_ref[b] = s;
    ff12_di_st[0]++;
    ff12_di_st[1] += nb;
    return s;
}

#ifndef HLE_VITA
/* ------------------------------------------------------------------ host debug FF12_DMAIMG_WATCH=1: who writes
   by-reference ranges. After each hand-on its pages are read-only for 16 vblanks; a store into them faults: logged
   (the host backtrace: the writer's translated function), the page opened, the store retried. Waiting writers open
   the pages first (ff12_di_writing). Debug only: slow */
#include <signal.h>
#include <sys/mman.h>
#include <execinfo.h>
#include <unistd.h>
#include <ucontext.h>
#define WPG 8192                                   /* 32 MB / 4 KB */
static uint32_t w_until[WPG];                      /* a page read-only until that vblank (0: open) */
static int w_on = -1;
static struct sigaction w_old;
static unsigned w_logs;
static int32_t w_step = -1;                        /* the page opened for one single-stepped store (-1: none) */
static struct sigaction w_oldtrap;
static void w_trap(int sig, siginfo_t *si, void *uc)
{
    if (w_step >= 0) {                             /* the store done: the page read-only again (its window still open) */
        if (w_until[w_step]) mprotect(hle_ram + ((size_t)w_step << 12), 4096, PROT_READ);
        w_step = -1;
        ((ucontext_t *)uc)->uc_mcontext.gregs[REG_EFL] &= ~0x100LL;
        return;
    }
    if (w_oldtrap.sa_flags & SA_SIGINFO) w_oldtrap.sa_sigaction(sig, si, uc);
    else if (w_oldtrap.sa_handler != SIG_DFL && w_oldtrap.sa_handler != SIG_IGN) w_oldtrap.sa_handler(sig);
}
static void w_open(uint32_t pg) { if (w_until[pg]) { w_until[pg] = 0; mprotect(hle_ram + ((size_t)pg << 12), 4096, PROT_READ | PROT_WRITE); } }
static uint32_t w_lastput[DI_NBLK];                /* the vblank of each block's last hand-on (+1; 0 never) */
#define WR 8192
static uint32_t wr_pa[WR], wr_nb[WR], wr_f[WR], wr_n;   /* the last hand-ons' exact ranges */
static uint32_t w_inrange(uint32_t pa)             /* vblanks since the newest hand-on whose range holds pa (0: none) */
{
    uint32_t now = (uint32_t)hle_frame, best = 0;
    for (uint32_t i = 0; i < WR && i < wr_n; i++) {
        uint32_t k = (wr_n - 1 - i) & (WR - 1);
        if (now - wr_f[k] > 16u) break;
        if (pa - wr_pa[k] < wr_nb[k]) { best = now - wr_f[k] + 1u; break; }
    }
    return best;
}
#define WF 64
static char w_fn[WF][40];
static uint64_t w_fcnt[WF], w_fnoise;
static void w_fault(int sig, siginfo_t *si, void *uc)
{
    uint8_t *a = (uint8_t *)si->si_addr;
    if (a >= hle_ram && a < hle_ram + (32u << 20) && w_until[(uint32_t)(a - hle_ram) >> 12]) {
        uint32_t pa = (uint32_t)(a - hle_ram), b = pa >> DI_SHIFT, lp = w_lastput[b];
        if (lp && (uint32_t)hle_frame + 1u - lp <= 16u && (lp = w_inrange(pa)) != 0) {   /* inside a range handed on in
                                                      the last 16 vblanks */
            void *bt[12];
            int k = backtrace(bt, 12);
            char **sy = backtrace_symbols(bt, k);
            const char *fn = "?";
            for (int i = 1; sy && i < k; i++) { const char *q = strstr(sy[i], "fn_"); if (q) { fn = q; break; } }
            char key[40];
            snprintf(key, sizeof key, "%.12s", fn);
            int j = 0;
            while (j < WF && w_fn[j][0] && strcmp(w_fn[j], key)) j++;
            if (j < WF && !w_fn[j][0]) snprintf(w_fn[j], sizeof w_fn[j], "%s", key);
            if (j < WF && w_fcnt[j]++ < 4) {
                LOG("DMAIMG WATCH f%llu: store to EE %08x, inside a range handed on %u vblanks ago, by %s:\n",
                    (unsigned long long)hle_frame, (unsigned)pa, (unsigned)(lp - 1u), key);
                for (int i = 1; sy && i < k; i++) LOG("DMAIMG WATCH   %s\n", sy[i]);
            }
            free(sy);
        } else w_fnoise++;
        mprotect(hle_ram + ((size_t)(pa >> 12) << 12), 4096, PROT_READ | PROT_WRITE);   /* this store only: */
        w_step = (int32_t)(pa >> 12);                                                       /* single-stepped */
        ((ucontext_t *)uc)->uc_mcontext.gregs[REG_EFL] |= 0x100LL;
        return;
    }
    if (w_old.sa_flags & SA_SIGINFO) w_old.sa_sigaction(sig, si, uc);
    else if (w_old.sa_handler != SIG_DFL && w_old.sa_handler != SIG_IGN) w_old.sa_handler(sig);
    else { signal(sig, SIG_DFL); raise(sig); }
}
static void w_report(void)
{
    if (w_on <= 0) return;
    char b[1200];
    int m = snprintf(b, sizeof b, "DMAIMG WATCH writers of blocks handed on <= 16 vblanks before (page neighbours %llu):",
                     (unsigned long long)w_fnoise);
    for (int j = 0; j < WF && w_fn[j][0] && m < (int)sizeof b - 60; j++)
        m += snprintf(b + m, sizeof b - (size_t)m, " %s %llu", w_fn[j], (unsigned long long)w_fcnt[j]);
    LOG("%s\n", b);
}
static void w_put(uint32_t pa, uint32_t nb)
{
    if (w_on < 0) {
        const char *e = getenv("FF12_DMAIMG_WATCH");
        w_on = e && atoi(e) > 0 && ((uintptr_t)hle_ram & 4095) == 0;
        if (w_on) {
            struct sigaction act;
            memset(&act, 0, sizeof act);
            act.sa_sigaction = w_fault;
            act.sa_flags = SA_SIGINFO | SA_NODEFER;
            sigaction(SIGSEGV, &act, &w_old);
            act.sa_sigaction = w_trap;
            sigaction(SIGTRAP, &act, &w_oldtrap);
            LOG("DMAIMG WATCH: on\n");
        }
    }
    if (!w_on) return;
    for (uint32_t b = pa >> DI_SHIFT; b <= (pa + nb - 1) >> DI_SHIFT; b++) w_lastput[b] = (uint32_t)hle_frame + 1u;
    { uint32_t k = wr_n++ & (WR - 1); wr_pa[k] = pa; wr_nb[k] = nb; wr_f[k] = (uint32_t)hle_frame; }
    for (uint32_t pg = pa >> 12; pg <= (pa + nb - 1) >> 12 && pg < WPG; pg++) {
        if (!w_until[pg]) mprotect(hle_ram + ((size_t)pg << 12), 4096, PROT_READ);
        w_until[pg] = (uint32_t)hle_frame + 16u;
    }
}
static void w_tick(void)
{
    if (w_on <= 0) return;
    static uint32_t scan;
    for (int k = 0; k < 256; k++, scan = (scan + 1) & (WPG - 1))   /* (a slice per vblank: all pages every 32) */
        if (w_until[scan] && (int32_t)((uint32_t)hle_frame - w_until[scan]) > 0) w_open(scan);
}

/* ------------------------------------------------------------------ the host checker (simulated VIF1 lag) */
static uint32_t hw_seq;                            /* hand-ons so far */
static uint32_t di_hw[DI_NBLK];                    /* hw_seq at each block's last waiting-writer write */
#define HS 6
static const uint32_t lag_v[HS] = {1, 2, 3, 4, 8, 16};   /* checked at the start of the vblank this many after the hand-on */
typedef struct { uint32_t pa, nb, f0, seq; uint64_t h; } HEnt;
#define HQ 65536
static HEnt hq[HS][HQ];
static uint32_t hq_h[HS], hq_t[HS];
static uint64_t hz_stage[HS][2];                   /* changed by stage: covered, hazard */
static uint64_t hhash(const uint8_t *p, uint32_t n)
{
    uint64_t h = 1469598103934665603ull;
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 1099511628211ull; }
    for (; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    ff12_di_st[21] += n;
    return h;
}
void ff12_di_host_put(const uint8_t *data, uint32_t nb)
{
    uint32_t pa = (uint32_t)(data - hle_ram);
    ff12_di_mark(pa, nb);
    hw_seq++;
    w_put(pa, nb);
    if (hq_h[0] - hq_t[0] >= HQ) return;
    HEnt *e = &hq[0][hq_h[0]++ & (HQ - 1)];
    e->pa = pa; e->nb = nb; e->f0 = (uint32_t)hle_frame; e->seq = hw_seq; e->h = hhash(data, nb);
}
static void di_tick(void)                          /* (hle_pack_vblank: at the start of each vblank) */
{
    uint32_t now = (uint32_t)hle_frame;
    {   /* (host debug, ICONS: FF12_WATCHEE=<hex addr>:<bytes> - that range watched all the time, with FF12_DMAIMG_WATCH=1) */
        static int we = -1; static unsigned wa, wn;
        if (we < 0) { const char *e = getenv("FF12_WATCHEE"); we = e && sscanf(e, "%x:%u", &wa, &wn) == 2; }
        if (we) w_put(wa, wn);
    }
    w_tick();
    for (int s = 0; s < HS; s++) {
        while (hq_t[s] != hq_h[s]) {
            HEnt *e = &hq[s][hq_t[s] & (HQ - 1)];
            if (now - e->f0 < lag_v[s]) break;
            hq_t[s]++;
            if (hhash(hle_ram + e->pa, e->nb) == e->h) {
                if (s + 1 < HS && hq_h[s + 1] - hq_t[s + 1] < HQ) hq[s + 1][hq_h[s + 1]++ & (HQ - 1)] = *e;
                else if (s + 1 >= HS) ff12_di_st[18]++;
                continue;
            }
            int cov = 0;
            for (uint32_t b = e->pa >> DI_SHIFT, x = (e->pa + e->nb - 1) >> DI_SHIFT; b <= x; b++)
                if ((int32_t)(di_hw[b] - e->seq) >= 0) cov = 1;
            hz_stage[s][!cov]++;
            ff12_di_st[cov ? 19 : 20]++;
            static unsigned nlog;
            if (!cov && nlog++ < 60)
                LOG("DMAIMG HAZARD f%u: EE %08x (%u bytes) handed on at f%u changed before the start of vblank +%u, no "
                    "waiting writer\n",
                    now, (unsigned)e->pa, (unsigned)e->nb, (unsigned)e->f0, (unsigned)lag_v[s]);
        }
    }
}
#endif

void ff12_di_writing(uint32_t pa, uint32_t n)
{
    if (!n || pa >= (DI_NBLK << DI_SHIFT)) return;
    uint32_t b = pa >> DI_SHIFT, e = (n > (DI_NBLK << DI_SHIFT) - pa ? (DI_NBLK << DI_SHIFT) - 1 : pa + n - 1) >> DI_SHIFT;
    ff12_di_st[2]++;
#ifndef HLE_VITA
    if (w_on > 0) for (uint32_t pg = pa >> 12; pg <= (pa + n - 1) >> 12 && pg < WPG; pg++) w_open(pg);
    for (; b <= e; b++) di_hw[b] = hw_seq;
#else
    uint32_t done = ff12_di_done, need = done;
    if (ff12_di_ser == done) return;               /* (nothing outstanding) */
    int any = 0;
    for (; b <= e; b++) {
        uint32_t r = ff12_di_ref[b];
        if ((int32_t)(r - need) > 0) { need = r; any = 1; }
    }
    if (!any) return;
    static SceUID game = -1;
    if (game < 0) game = sceKernelGetThreadId();   /* (the first writer that must wait: the game thread, see .h) */
    if (sceKernelGetThreadId() != game || !ff12_gfxq_di_wait) { ff12_di_st[9]++; return; }
    uint64_t t0 = sceKernelGetProcessTimeWide();
    if (ff12_dmaimg_res && ff12_gfxq_di_rescue) ff12_gfxq_di_rescue(need, pa, n);   /* (--dmaimgres: copies, no wait) */
    else ff12_gfxq_di_wait(need);
    uint64_t dt = sceKernelGetProcessTimeWide() - t0;
    ff12_di_st[3]++;
    ff12_di_st[4] += dt;
    if (dt > ff12_di_st[5]) ff12_di_st[5] = dt;
#endif
}

/* the start of each vblank (core hle_pack_vblank, the game thread): every reference handed on --dmaimgage vblanks ago
   or earlier is run first (the Vita: waits for the VIF1 thread); the host checker's tick */
int ff12_dmaimg_age = -1;                          /* --dmaimgage N (default 2; 0: no vblank waits) */
static uint32_t di_ser_at[16];                     /* ff12_di_ser at the start of each of the last 16 vblanks */
/* the game thread: 1 = a record handed on before this vblank is not run yet (the VIF1 thread more than this vblank
   behind): --dmaimg copies instead (a copy needs no wait; with the VIF1 thread the limit, a reference only adds waits) */
/* --dmaimgcool N[,U] (bazaar): a vblank wait longer than U us (default 3000: the VIF1 thread far behind - a VIF1-bound
   scene, where a reference only adds waits that drain the pipeline) makes the next N vblanks copy (default 0: off) */
int ff12_dmaimg_cool = 0, ff12_dmaimg_coolus = 3000;   /* (off: device g5 dissolve 78.7 vs 78.2, g6 East End 81.8 vs 80.7 with it) */
static uint32_t di_cool_until;
/* --dmaimgbehind N (batch 3 I1, default 0 = as before): "behind" counts only records handed on before vblank v - N (N
   0..14), so a VIF1 thread less than N + 1 vblanks behind still takes references. A speed rule only: the writer waits
   and the vblank-age wait (--dmaimgage) keep every read ahead of every write whatever N is */
int ff12_dmaimg_behind;
int ff12_di_behind(void)
{
    if ((int32_t)((uint32_t)hle_frame - di_cool_until) < 0) { ff12_di_st[24]++; return 1; }
    uint32_t s = di_ser_at[((uint32_t)hle_frame - (uint32_t)ff12_dmaimg_behind) & 15];
    if ((int32_t)(s - ff12_di_done) <= 0) return 0;
    ff12_di_st[24]++;
    return 1;
}
int ff12_eespin_us, ff12_gsspin_us;                /* (gthread) --eespin US / --gsspin US (pack_main.c; gsspin: vita/ff12_gfxq.c) */
void hle_pack_vblank(void)
{
    { void ff12_nrec_point(int); ff12_nrec_point(5); }   /* (lane NREC: the deferred records joined before the handlers) */
    { void ff12_pref_vblank(void); ff12_pref_vblank(); }   /* (lane PREF census, ff12_pref.c) */
#ifdef HLE_VITA
    if (ff12_eespin_us > 0) {                      /* (gthread) --eespin US: a measurement, the game thread made slower by
                                                      US a vblank (virtual time does not move: same route) */
        uint64_t t0 = sceKernelGetProcessTimeWide();
        while (sceKernelGetProcessTimeWide() - t0 < (uint64_t)ff12_eespin_us) { }
    }
#endif
    if (di_state <= 0) return;
    uint32_t v = (uint32_t)hle_frame;
    di_ser_at[v & 15] = ff12_di_ser;               /* (the serials handed on before vblank v) */
#ifdef HLE_VITA
    int age = ff12_dmaimg_age;
    if (age <= 0 || age > 15) return;
    uint32_t need = di_ser_at[(v - (uint32_t)age + 1u) & 15];   /* (age 2: before vblank v - 1 began) */
    if ((int32_t)(need - ff12_di_done) <= 0 || !ff12_gfxq_di_wait) return;
    uint64_t t0 = sceKernelGetProcessTimeWide();
    if (ff12_dmaimg_res && ff12_gfxq_di_rescue) ff12_gfxq_di_rescue(need, 0, 0);   /* (--dmaimgres: copies, no wait) */
    else ff12_gfxq_di_wait(need);
    uint64_t dt = sceKernelGetProcessTimeWide() - t0;
    ff12_di_st[22]++;
    ff12_di_st[23] += dt;
    if (ff12_dmaimg_cool > 0 && dt > (uint64_t)ff12_dmaimg_coolus) {
        di_cool_until = v + (uint32_t)ff12_dmaimg_cool;
        static unsigned nlog;
        if (nlog++ < 20) LOG("DMAIMG f%u: vblank wait %llu us: copies for %d vblanks\n", v, (unsigned long long)dt, ff12_dmaimg_cool);
    }
#else
    di_tick();
#endif
}

void ff12_di_check(const uint8_t *copy, const uint8_t *ee, uint32_t nb, uint32_t frame)
{
    ff12_di_st[6]++;
    ff12_di_st[7] += nb;
    if (!memcmp(copy, ee, nb)) return;
    ff12_di_st[8]++;
    static unsigned nlog;
    if (nlog++ < 40) {
        uint32_t o = 0;
        while (o < nb && copy[o] == ee[o]) o++;
        LOG("DMAIMG MISMATCH: EE %08x (%u bytes) handed on at f%u, run at ~f%llu: first difference at +%u\n",
            (unsigned)(ee - hle_ram), (unsigned)nb, (unsigned)frame, (unsigned long long)hle_frame, (unsigned)o);
    }
}

void ff12_di_log(void)
{
    if (!di_state) return;
#ifdef HLE_VITA
    { void ff12_pref_log(void); ff12_pref_log(); }   /* (--prefcen, vita/ff12_gfxq.c) */
#endif
    uint64_t *s = ff12_di_st;
    LOG("DMAIMG f%llu: by reference %llu (%llu MB), copied (VIF1 behind) %llu; vblank waits %llu (%llu ms); writers %llu, waited %llu (%llu ms, max %llu us), off-thread %llu; "
        "compared %llu (%llu MB), MISMATCHES %llu; lag 0/1/2/3-4/5-8/9-16/more %llu/%llu/%llu/%llu/%llu/%llu/%llu, max %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)s[0], (unsigned long long)(s[1] >> 20),
        (unsigned long long)s[24], (unsigned long long)s[22], (unsigned long long)(s[23] / 1000), (unsigned long long)s[2], (unsigned long long)s[3], (unsigned long long)(s[4] / 1000), (unsigned long long)s[5],
        (unsigned long long)s[9], (unsigned long long)s[6], (unsigned long long)(s[7] >> 20), (unsigned long long)s[8],
        (unsigned long long)s[10], (unsigned long long)s[11], (unsigned long long)s[12], (unsigned long long)s[13],
        (unsigned long long)s[14], (unsigned long long)s[15], (unsigned long long)s[16], (unsigned long long)s[17]);
    if (ff12_dmaimg_res)
        LOG("DMAIMG f%llu: --dmaimgres: rescued %llu (%llu KB), %llu ms; waited for a taken record %llu, arena full %llu; "
            "copied as the list was full %llu; arena high-water %llu KB\n", (unsigned long long)hle_frame,
            (unsigned long long)s[25], (unsigned long long)(s[26] >> 10), (unsigned long long)(s[30] / 1000),
            (unsigned long long)s[27], (unsigned long long)s[28], (unsigned long long)s[29], (unsigned long long)(s[31] >> 10));
    if (ff12_dmaimg_res && ff12_dmaimg_resvif > 0)
        LOG("DMAIMG f%llu: --dmaimgresvif %d: transfers by the rescue rule %llu, as without it %llu; VIF1 idle share over 16 vblanks, observations 0-9/10-19/.../90+ %%: "
            "%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n", (unsigned long long)hle_frame, ff12_dmaimg_resvif,
            (unsigned long long)s[42], (unsigned long long)s[43], (unsigned long long)s[32], (unsigned long long)s[33], (unsigned long long)s[34],
            (unsigned long long)s[35], (unsigned long long)s[36], (unsigned long long)s[37], (unsigned long long)s[38], (unsigned long long)s[39],
            (unsigned long long)s[40], (unsigned long long)s[41]);
#ifndef HLE_VITA
    w_report();
    LOG("DMAIMG host check f%llu: unchanged to +16 %llu, changed: covered %llu, HAZARDS %llu (changed before vblank "
        "+1/+2/+3/+4/+8/+16: covered %llu/%llu/%llu/%llu/%llu/%llu, hazard %llu/%llu/%llu/%llu/%llu/%llu); hashed %llu MB\n",
        (unsigned long long)hle_frame, (unsigned long long)s[18], (unsigned long long)s[19], (unsigned long long)s[20],
        (unsigned long long)hz_stage[0][0], (unsigned long long)hz_stage[1][0], (unsigned long long)hz_stage[2][0],
        (unsigned long long)hz_stage[3][0], (unsigned long long)hz_stage[4][0], (unsigned long long)hz_stage[5][0],
        (unsigned long long)hz_stage[0][1], (unsigned long long)hz_stage[1][1], (unsigned long long)hz_stage[2][1],
        (unsigned long long)hz_stage[3][1], (unsigned long long)hz_stage[4][1], (unsigned long long)hz_stage[5][1],
        (unsigned long long)(s[21] >> 20));
#endif
}
