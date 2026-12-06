/* ff12_pref.c - lane PREF (batch 23, 2026-12-05): the particle flush's REF vertex data by reference.
 *
 * Census (DEBUG, changes nothing):
 *  - host FF12_PREFCEN=f0:f1: every REF data piece the flush (ff12_prec_in) hands to pack_gfx in [f0, f1) is watched
 *    until its first rewrite: the 4 KB pages it lies in are made read-only; a store into a handed-on 16-byte unit is the
 *    piece's first rewrite (logged: delay in vblanks from the hand-on, vblank boundaries crossed, the writer's function),
 *    then the page is opened; a store into a page's other bytes is single-stepped with the page kept closed. Also the
 *    hand-ons' address regions, position inside the vblank, and pages handed on again before any write. PREFCEN lines.
 *  - Vita --prefcen 1 (vita/ff12_gfxq.c): the VIF1 thread's lag behind the flush's by-reference records (guest cycles
 *    from hand-on to run) and the --dmaimgres rescues split (copies, waits for a taken record and what the VIF1 thread was
 *    doing, waits for unlisted serials, flush records vs others, records still in the open batch).
 */
#if !defined(HLE_VITA) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"

int ff12_prefcen;                                  /* --prefcen N (Vita census, vita/ff12_gfxq.c) */
/* --pref N (default 0): bit 0 the flush's REF data pieces (ff12_prec_in, channel 1, in EE RAM) by reference under the
   --dmaimg / --dmaimgres rules (pack_main.c pack_gfx di_ok); bit 1 not those whose tag's VIF code is DIRECT / DIRECTHL;
   bit 2 the UI paths' (--uiup / --upall, ff12_uinat.c) by-reference ranges go on --dmaimgres's rescue list whenever it has room,
   so a vblank deadline copies them instead of waiting for the VIF1 thread to reach an unlisted serial; bit 3 the deadline
   rescue passes over a record the VIF1 thread is running, copies the later ones, then waits (vita/ff12_gfxq.c) */
#ifdef HLE_VITA
int ff12_pref = 13;   /* 2026-12-06 Vita default (lane PREF: deadline rescue copies instead of waits; g9 fight +0.74, Mateus f4500-6000 +1.6, Undying +1.2, g16 fight +1.4, g13 +0.2; exact, shots byte-identical, verify 0 mismatches) */
#else
int ff12_pref;
#endif

#ifndef HLE_VITA
#include <signal.h>
#include <sys/mman.h>
#include <execinfo.h>
#include <ucontext.h>

#define PG 8192u                                   /* 32 MB / 4 KB */
typedef struct { uint64_t vt_new, vt_old; uint32_t f_new, f_old, fl_new; uint32_t bits[8]; uint8_t armed; } Pg;
static Pg *pg;
static long long c_f0 = -2, c_f1;
static int c_on, c_done;
static uint64_t vb_vt0, vb_cyc = 4920000;          /* the current vblank's start (vtime), cycles a vblank (measured) */
static uint32_t c_flushes;                          /* flush calls with REF data seen (a flush = a hand-on burst) */
static uint64_t c_lastvt_burst;
static struct sigaction c_old, c_oldtrap;
static int32_t c_step = -1;
/* stats */
static uint64_t s_ho, s_hob, s_rehand, s_rehand_new, s_first, s_neigh, s_vbs;
static uint64_t s_lagq[40];                         /* first write: quarter-vblank buckets from the NEWEST hand-on (0..9.75, then >=10) */
static uint64_t s_lagq_old[40];                     /* ... from the OLDEST unwritten hand-on in the page */
static uint64_t s_dvb[8];                           /* vblank boundaries crossed (newest hand-on): 0..6, 7+ */
static uint64_t s_posq[8];                          /* hand-on position inside its vblank (eighths) */
static uint64_t s_par[2];                           /* hand-on bytes by vblank parity */
static uint64_t s_reg[512], s_regb[512];            /* by 64 KB region: hand-ons, bytes */
static uint64_t s_period[16];                       /* page handed on again: vblanks since its previous hand-on */
static uint64_t s_unwritten;                        /* pages still armed at f1 */
#define WF 48
static char w_fn[WF][24];
static uint64_t w_n[WF], w_lag[WF], w_dvb2[WF];
static uint64_t s_flfirst[16];                      /* first write: flush bursts since the newest hand-on */

static void c_trap(int sig, siginfo_t *si, void *uc)
{
    if (c_step >= 0) {
        if (pg[c_step].armed) mprotect(hle_ram + ((size_t)c_step << 12), 4096, PROT_READ);
        c_step = -1;
        ((ucontext_t *)uc)->uc_mcontext.gregs[REG_EFL] &= ~0x100LL;
        return;
    }
    if (c_oldtrap.sa_flags & SA_SIGINFO) c_oldtrap.sa_sigaction(sig, si, uc);
    else if (c_oldtrap.sa_handler != SIG_DFL && c_oldtrap.sa_handler != SIG_IGN) c_oldtrap.sa_handler(sig);
}
static void c_disarm(uint32_t p)
{
    if (!pg[p].armed) return;
    pg[p].armed = 0;
    memset(pg[p].bits, 0, sizeof pg[p].bits);
    mprotect(hle_ram + ((size_t)p << 12), 4096, PROT_READ | PROT_WRITE);
}
static void c_fault(int sig, siginfo_t *si, void *uc)
{
    uint8_t *a = (uint8_t *)si->si_addr;
    if (pg && a >= hle_ram && a < hle_ram + (32u << 20) && pg[(uint32_t)(a - hle_ram) >> 12].armed) {
        const uint32_t pa = (uint32_t)(a - hle_ram), p = pa >> 12, u = (pa & 4095) >> 4;
        Pg *g = &pg[p];
        if (g->bits[u >> 5] & (1u << (u & 31))) {  /* a handed-on unit: its first rewrite */
            const uint64_t now = hle_vtime;
            uint64_t q = (now - g->vt_new) * 4 / (vb_cyc ? vb_cyc : 1); if (q > 39) q = 39;
            uint64_t qo = (now - g->vt_old) * 4 / (vb_cyc ? vb_cyc : 1); if (qo > 39) qo = 39;
            uint32_t dv = (uint32_t)hle_frame - g->f_new; if (dv > 7) dv = 7;
            uint32_t df = c_flushes - g->fl_new; if (df > 15) df = 15;
            s_lagq[q]++; s_lagq_old[qo]++; s_dvb[dv]++; s_flfirst[df]++; s_first++;
            void *bt[10];
            int k = backtrace(bt, 10);
            char **sy = backtrace_symbols(bt, k);
            const char *fn = "?";
            for (int i = 1; sy && i < k; i++) { const char *x = strstr(sy[i], "fn_"); if (x) { fn = x; break; } }
            char key[24];
            snprintf(key, sizeof key, "%.11s", fn);
            int j = 0;
            while (j < WF && w_fn[j][0] && strcmp(w_fn[j], key)) j++;
            if (j < WF) {
                if (!w_fn[j][0]) snprintf(w_fn[j], sizeof w_fn[j], "%s", key);
                w_n[j]++; w_lag[j] += q; if (dv >= 2) w_dvb2[j]++;
            }
            static unsigned nlog;
            if (nlog++ < 24)
                LOG("PREFCEN f%llu: first write to EE %08x by %s, %.2f vblanks after its hand-on at f%u (+%u boundaries, %u flush bursts)\n",
                    (unsigned long long)hle_frame, pa, key, (double)(now - g->vt_new) / (double)vb_cyc, g->f_new, dv, df);
            free(sy);
            c_disarm(p);
            return;
        }
        s_neigh++;                                 /* another byte of the page: this store only, single-stepped */
        mprotect(hle_ram + ((size_t)p << 12), 4096, PROT_READ | PROT_WRITE);
        c_step = (int32_t)p;
        ((ucontext_t *)uc)->uc_mcontext.gregs[REG_EFL] |= 0x100LL;
        return;
    }
    if (c_old.sa_flags & SA_SIGINFO) c_old.sa_sigaction(sig, si, uc);
    else if (c_old.sa_handler != SIG_DFL && c_old.sa_handler != SIG_IGN) c_old.sa_handler(sig);
    else { signal(sig, SIG_DFL); raise(sig); }
}
static int c_init(void)
{
    if (c_f0 == -2) {
        const char *e = getenv("FF12_PREFCEN");
        c_f0 = e ? atoll(e) : -1; c_f1 = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 0;
        if (c_f0 >= 0 && ((uintptr_t)hle_ram & 4095) == 0) {
            pg = calloc(PG, sizeof *pg);
            struct sigaction act;
            memset(&act, 0, sizeof act);
            act.sa_sigaction = c_fault;
            act.sa_flags = SA_SIGINFO | SA_NODEFER;
            sigaction(SIGSEGV, &act, &c_old);
            act.sa_sigaction = c_trap;
            sigaction(SIGTRAP, &act, &c_oldtrap);
            LOG("PREFCEN: on, f%lld-%lld\n", c_f0, c_f1);
        } else c_f0 = -1;
    }
    return c_f0 >= 0;
}
static void c_report(void)
{
    const double vb = (double)s_vbs ? (double)s_vbs : 1.0;
    for (uint32_t p = 0; p < PG; p++) if (pg[p].armed) { s_unwritten++; c_disarm(p); }
    LOG("PREFCEN f%lld-%lld: %.0f cycles/vblank; flush REF hand-ons %.1f/vb (%.1f KB/vb), flush bursts %.2f/vb; pages handed on "
        "again before a write %llu (%llu of them by a newer hand-on); first writes %llu, neighbour stores %llu, pages unwritten at the end %llu\n",
        c_f0, c_f1, (double)vb_cyc, s_ho / vb, s_hob / 1024.0 / vb, c_flushes / vb, (unsigned long long)s_rehand,
        (unsigned long long)s_rehand_new, (unsigned long long)s_first, (unsigned long long)s_neigh, (unsigned long long)s_unwritten);
    char b[2400]; int m;
    m = snprintf(b, sizeof b, "PREFCEN first write after the NEWEST hand-on (quarter vblanks 0..9.75, 10+):");
    for (int i = 0; i < 40; i++) m += snprintf(b + m, sizeof b - m, " %llu", (unsigned long long)s_lagq[i]);
    LOG("%s\n", b);
    m = snprintf(b, sizeof b, "PREFCEN first write after the OLDEST unwritten hand-on (quarter vblanks):");
    for (int i = 0; i < 40; i++) m += snprintf(b + m, sizeof b - m, " %llu", (unsigned long long)s_lagq_old[i]);
    LOG("%s\n", b);
    LOG("PREFCEN first write: vblank boundaries crossed 0/1/2/3/4/5/6/7+: %llu %llu %llu %llu %llu %llu %llu %llu\n",
        (unsigned long long)s_dvb[0], (unsigned long long)s_dvb[1], (unsigned long long)s_dvb[2], (unsigned long long)s_dvb[3],
        (unsigned long long)s_dvb[4], (unsigned long long)s_dvb[5], (unsigned long long)s_dvb[6], (unsigned long long)s_dvb[7]);
    m = snprintf(b, sizeof b, "PREFCEN first write: flush bursts since the hand-on 0..15+:");
    for (int i = 0; i < 16; i++) m += snprintf(b + m, sizeof b - m, " %llu", (unsigned long long)s_flfirst[i]);
    LOG("%s\n", b);
    LOG("PREFCEN hand-on position in its vblank (eighths): %llu %llu %llu %llu %llu %llu %llu %llu; bytes by vblank parity even/odd %llu / %llu\n",
        (unsigned long long)s_posq[0], (unsigned long long)s_posq[1], (unsigned long long)s_posq[2], (unsigned long long)s_posq[3],
        (unsigned long long)s_posq[4], (unsigned long long)s_posq[5], (unsigned long long)s_posq[6], (unsigned long long)s_posq[7],
        (unsigned long long)s_par[0], (unsigned long long)s_par[1]);
    m = snprintf(b, sizeof b, "PREFCEN page handed on again, vblanks since its previous hand-on 0..14, 15+:");
    for (int i = 0; i < 16; i++) m += snprintf(b + m, sizeof b - m, " %llu", (unsigned long long)s_period[i]);
    LOG("%s\n", b);
    m = snprintf(b, sizeof b, "PREFCEN writers (count, mean quarter-vblank lag, >= 2 boundaries):");
    for (int j = 0; j < WF && w_fn[j][0] && m < (int)sizeof b - 60; j++)
        m += snprintf(b + m, sizeof b - m, " %s %llu %.1f %llu;", w_fn[j], (unsigned long long)w_n[j], w_n[j] ? (double)w_lag[j] / w_n[j] : 0.0,
                      (unsigned long long)w_dvb2[j]);
    LOG("%s\n", b);
    m = snprintf(b, sizeof b, "PREFCEN regions (64 KB: base hand-ons/vb KB/vb):");
    for (int r = 0; r < 512 && m < (int)sizeof b - 40; r++)
        if (s_regb[r] > 16 * 1024 * vb / 100) m += snprintf(b + m, sizeof b - m, " %06x %.1f %.1f;", r << 16, s_reg[r] / vb, s_regb[r] / 1024.0 / vb);
    LOG("%s\n", b);
}
void ff12_pref_vblank(void)                        /* (hle_pack_vblank, the game thread) */
{
    if (!c_init() || c_done) return;
    static uint64_t lastvt;
    if (lastvt && hle_vtime > lastvt) vb_cyc = (vb_cyc * 15 + (hle_vtime - lastvt)) / 16;
    lastvt = hle_vtime;
    vb_vt0 = hle_vtime;
    if ((long long)hle_frame >= c_f0 && (long long)hle_frame < c_f1) s_vbs++;
    if ((long long)hle_frame >= c_f1 && !c_done) { c_done = 1; c_report(); }
}
void ff12_pref_handon(const uint8_t *data, uint32_t nb)   /* (pack_gfx: a REF data piece of the flush) */
{
    if (!c_init() || c_done || (long long)hle_frame < c_f0 || data < hle_ram) return;
    const uint32_t pa = (uint32_t)(data - hle_ram);
    if (pa + nb > (32u << 20) || !nb) return;
    const uint64_t now = hle_vtime;
    if (now - c_lastvt_burst > 20000) c_flushes++;   /* (a gap of > ~4 % of a vblank since the last piece: a new burst) */
    c_lastvt_burst = now;
    s_ho++; s_hob += nb;
    s_reg[(pa >> 16) & 511]++; s_regb[(pa >> 16) & 511] += nb;
    { uint64_t o = (now - vb_vt0) * 8 / (vb_cyc ? vb_cyc : 1); s_posq[o > 7 ? 7 : o]++; }
    s_par[hle_frame & 1] += nb;
    for (uint32_t p = pa >> 12; p <= (pa + nb - 1) >> 12; p++) {
        Pg *g = &pg[p];
        if (g->vt_new) { uint32_t d = (uint32_t)hle_frame - g->f_new; s_period[d > 15 ? 15 : d]++; }
        if (g->armed) { s_rehand++; if (g->vt_new != now) s_rehand_new++; }
        else { g->vt_old = now; g->f_old = (uint32_t)hle_frame; }
        g->vt_new = now; g->f_new = (uint32_t)hle_frame; g->fl_new = c_flushes;
        const uint32_t lo = p == pa >> 12 ? (pa & 4095) >> 4 : 0, hi = p == (pa + nb - 1) >> 12 ? ((pa + nb - 1) & 4095) >> 4 : 255;
        for (uint32_t u = lo; u <= hi; u++) g->bits[u >> 5] |= 1u << (u & 31);
        if (!g->armed) { g->armed = 1; mprotect(hle_ram + ((size_t)p << 12), 4096, PROT_READ); }
    }
}
#else
void ff12_pref_vblank(void) {}
void ff12_pref_handon(const uint8_t *data, uint32_t nb) { (void)data; (void)nb; }
#endif
