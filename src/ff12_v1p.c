/* ff12_v1p.c - debug: --vif1prof (ff12_v1p.h): the VIF1 thread's wall time over frame windows by zone and VU1 program */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_v1p.h"
#ifdef HLE_VITA
#include <psp2/kernel/processmgr.h>
#endif

int ff12_v1p_act, ff12_v1p_nwin;
uint64_t ff12_v1p_frame;
#define WMAX 16
static struct { long long from, n; } win[WMAX];
static int wcur;                                   /* the next window to open / the open one */

/* the clock: ns (Vita: the process time, 1 us steps) */
static inline uint64_t now_ns(void)
{
#ifdef HLE_VITA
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
    "mode2 strip loop"};
#define PMAX 192                                   /* programs per window (more: the rest in one slot) */
#define ZMAX (V1P_NFIXED + PMAX + 1)
typedef struct { uint64_t self, incl, n, nat, nat_incl, img; uint32_t addr; } Z;
static Z z[ZMAX];
static int nprog;
static uint16_t ptab[1024];                        /* (img, addr) -> slot + 1 */
#define SMAX 48
static struct { int zone; uint64_t t0; } stk[SMAX];
static int depth, cur;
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
    uint64_t t = now_ns();
    reads++;
    z[cur].self += t - t_last;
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
    unsigned h = (unsigned)((img ^ (img >> 29) ^ addr * 0x9E3779B1u) & 1023);
    int s = -1;
    for (int j = 0; j < 1024; j++, h = (h + 1) & 1023) {
        if (!ptab[h]) {
            s = nprog < PMAX ? V1P_NFIXED + nprog++ : V1P_NFIXED + PMAX;   /* (the overflow slot: img 0) */
            if (s < V1P_NFIXED + PMAX) { ptab[h] = (uint16_t)(s + 1); z[s].img = img; z[s].addr = addr; }
            break;
        }
        int k = ptab[h] - 1;
        if (z[k].img == img && z[k].addr == addr) { s = k; break; }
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
        LOG("VIF1PROF f%lld prog %016llx@%x %s: calls %llu native %llu incl %.1f ms (%.1f%%) self %.1f ms, %.1f us/call%s\n",
            from, (unsigned long long)p->img, p->addr, !p->nat ? "T" : p->nat == p->n ? "N" : "NT",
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
        report(from, win[wcur].n, w_frames);
        wcur++;
        while (wcur < ff12_v1p_nwin && win[wcur].from + win[wcur].n <= f) wcur++;   /* (windows passed: skipped) */
        from = wcur < ff12_v1p_nwin ? win[wcur].from : -1;
        if (wcur >= ff12_v1p_nwin) return;
        end = from + win[wcur].n;
    }
    if (f < from || f >= end) return;
    memset(z, 0, sizeof z);                        /* a window opens */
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
