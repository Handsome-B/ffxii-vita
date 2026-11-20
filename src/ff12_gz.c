/* ff12_gz.c - the GS thread's zone profile (ff12_gz.h): self time by zone, a stack of open zones, one thread */
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_gz.h"

int ff12_gz_on;                                    /* --gsprof 1 (set by the GS thread when it starts) */
static const char *gz_name[GZ_MAX] = {"(outside zones, idle included)"};
static uint64_t gz_us[GZ_MAX], gz_n[GZ_MAX], gz_base[GZ_MAX];
static int gz_nslots = 1;
static volatile int gz_cur;                        /* (volatile: --rtprof's sampler reads it from another core) */
int ff12_gz_samp;                                  /* --rtprof 1 (rthreads): zones change gz_cur alone (no clock read); the
                                                      --vif1prof sampler (ff12_v1p.c) counts it */
int ff12_gz_cur(void) { return gz_cur; }
static uint64_t gz_t;

#ifndef HLE_VITA
/* host debug FF12_GZ_IC=1 (with FF12_GSPROF_AT): user-mode instructions instead of microseconds (a perf counter read
   at each zone change, its own cost taken off); the GL back-end's calls (icb_begin / icb_end in ff12_gpu.c) are a zone
   of their own, "(back-end)" */
#include <linux/perf_event.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>
int ff12_gz_ic;
static int gz_fd = -1;
static uint64_t gz_pair;
static uint64_t ic_read(void)
{
    uint64_t v = 0;
    if (read(gz_fd, &v, 8) != 8) v = 0;
    return v;
}
void ff12_gz_ic_init(void)
{
    const char *e = getenv("FF12_GZ_IC");
    if (!e || atoi(e) <= 0) return;
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = PERF_COUNT_HW_INSTRUCTIONS;
    a.exclude_kernel = 1; a.exclude_hv = 1;
    gz_fd = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
    if (gz_fd < 0) { LOG("GSPROF: FF12_GZ_IC: no perf counter\n"); return; }
    uint64_t t0 = ic_read();
    for (int i = 0; i < 1000; i++) (void)ic_read();
    gz_pair = (ic_read() - t0) / 1001;
    ff12_gz_ic = 1;
    LOG("GSPROF: FF12_GZ_IC: instructions by zone (a read counts %llu)\n", (unsigned long long)gz_pair);
}
uint64_t ff12_gz_ic_now(void) { return gz_fd >= 0 ? ic_read() : 0; }   /* (--gsprog's clock under FF12_GZ_IC) */
static int be_slot = -1, be_prev = -1;
void ff12_gz_be(int on)
{
    if (!ff12_gz_on || !ff12_gz_ic) return;
    if (on) { if (be_slot < 0) be_slot = ff12_gz_slot("(back-end)"); be_prev = ff12_gz_begin(be_slot); }
    else if (be_prev >= 0) { ff12_gz_end(&be_prev); be_prev = -1; }
}
#endif

static uint64_t now_us(void)
{
#ifndef HLE_VITA
    if (ff12_gz_ic) { static uint64_t n; n++; return ic_read() - n * gz_pair; }   /* (the reads' own cost off) */
#endif
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

int ff12_gz_slot(const char *name)
{
    for (int i = 1; i < gz_nslots; i++) if (!strcmp(gz_name[i], name)) return i;
    if (gz_nslots == GZ_MAX) {                     /* (batch 5 U0: say so once - such zones are billed to slot 0) */
        static int said;
        if (!said) { said = 1; LOG("GSPROF: all %d zone slots taken: zone %s (and later new ones) billed to slot 0\n", GZ_MAX, name); }
        return 0;
    }
    gz_name[gz_nslots] = name;
    return gz_nslots++;
}

const char *ff12_gz_name(int slot) { return slot >= 0 && slot < gz_nslots ? gz_name[slot] : "?"; }
#include "ff12_gsp.h"
static inline void gz_tag(int slot, uint64_t us) { if ((ff12_gspbe & 2) && ff12_gsp_act) ff12_gsp_zone_add(slot, us); }
void ff12_gz_flush(void)                           /* (--gspbe 2: a source switch: the open zone's time so far is the old one's) */
{
    if (!ff12_gz_on || !gz_t || ff12_gz_samp) return;
    uint64_t t = now_us();
    gz_us[gz_cur] += t - gz_t;
    gz_tag(gz_cur, t - gz_t);
    gz_t = t;
}
int ff12_gz_begin(int slot)
{
    if (ff12_gz_samp) { int p = gz_cur; gz_cur = slot; return p; }
    uint64_t t = now_us();
    if (gz_t) { gz_us[gz_cur] += t - gz_t; gz_tag(gz_cur, t - gz_t); }
    gz_t = t;
    int prev = gz_cur;
    gz_cur = slot;
    gz_n[slot]++;
    return prev;
}

void ff12_gz_end(const int *prev)
{
    if (*prev < 0) return;
    if (ff12_gz_samp) { gz_cur = *prev; return; }
    uint64_t t = now_us();
    gz_us[gz_cur] += t - gz_t;
    gz_tag(gz_cur, t - gz_t);
    gz_t = t;
    gz_cur = *prev;
}

void ff12_gz_report(void)
{
    if (!ff12_gz_on || ff12_gz_samp) return;
    uint64_t t = now_us();                         /* the open zone's time so far */
    if (gz_t) { gz_us[gz_cur] += t - gz_t; gz_tag(gz_cur, t - gz_t); }
    gz_t = t;
    uint64_t d[GZ_MAX], all = 0;
    for (int i = 0; i < gz_nslots; i++) { d[i] = gz_us[i] - gz_base[i]; gz_base[i] = gz_us[i]; all += d[i]; }
    char line[1200];
#ifndef HLE_VITA
    const char *unit = ff12_gz_ic ? "K instructions" : "ms";
#else
    const char *unit = "ms";
#endif
    int o = snprintf(line, sizeof line, "GSPROF %llu %s (self time by zone):", (unsigned long long)(all / 1000), unit);
    for (int n = 0; n < gz_nslots && o < (int)sizeof line - 80; n++) {
        int best = -1;
        for (int i = 0; i < gz_nslots; i++) if (d[i] && (best < 0 || d[i] > d[best])) best = i;
        if (best < 0 || d[best] < 1000) break;
        o += snprintf(line + o, sizeof line - (size_t)o, " %s %llu %s (%.1f%%, %llu calls);", gz_name[best],
                      (unsigned long long)(d[best] / 1000), unit, all ? 100.0 * d[best] / all : 0.0,
                      (unsigned long long)gz_n[best]);
        d[best] = 0;
    }
    memset(gz_n, 0, sizeof gz_n);
    LOG("%s\n", line);
}

/* ------------------------------------------------------------------ P2 (batch 4): counters, --p2cnt 1 (ff12_gz.h) */
int ff12_p2cnt;
uint64_t ff12_p2[P2_N];
static struct { uint64_t prog; int path; uint64_t tags, loops; } p2_gd[160];
static int p2_gdn;
void ff12_p2_gd(uint64_t prog, int path, uint32_t nloop)
{
    int i = 0;
    for (; i < p2_gdn; i++) if (p2_gd[i].prog == prog && p2_gd[i].path == path) break;
    if (i == p2_gdn) { if (p2_gdn == 160) return; p2_gd[p2_gdn].prog = prog; p2_gd[p2_gdn].path = path; p2_gdn++; }
    p2_gd[i].tags++; p2_gd[i].loops += nloop;
}
void ff12_p2_report(void)
{
    if (!ff12_p2cnt) return;
    const uint64_t *c = ff12_p2;
#define PCT(a, b) ((b) ? 100.0 * (double)(a) / (double)(b) : 0.0)
    LOG("P2 f%llu: M10 whole blocks named %llu, name equal to the one before %llu (%.1f%%); B3 character palettes %llu, equal to "
        "the previous sub-draw's %llu (%.1f%%)\n", (unsigned long long)hle_frame, (unsigned long long)c[P2_M10_ALL],
        (unsigned long long)c[P2_M10_EQ], PCT(c[P2_M10_EQ], c[P2_M10_ALL]), (unsigned long long)c[P2_B3_ALL],
        (unsigned long long)c[P2_B3_EQ], PCT(c[P2_B3_EQ], c[P2_B3_ALL]));
    char line[600];
    int o = snprintf(line, sizeof line, "P2 f%llu: B2 records by kind (all / same key / same key and uniforms):", (unsigned long long)hle_frame);
    for (int k = 1; k <= 5; k++)
        if (c[P2_B2_ALL + k])
            o += snprintf(line + o, sizeof line - (size_t)o, " kind %d: %llu / %llu (%.1f%%) / %llu (%.1f%%);", k,
                          (unsigned long long)c[P2_B2_ALL + k], (unsigned long long)c[P2_B2_KEY + k], PCT(c[P2_B2_KEY + k], c[P2_B2_ALL + k]),
                          (unsigned long long)c[P2_B2_UNI + k], PCT(c[P2_B2_UNI + k], c[P2_B2_ALL + k]));
    LOG("%s\n", line);
    LOG("P2 f%llu: E2 e4g_draw groups %llu (strips in them %llu): ended by ALPHA write %llu, TEST write %llu, other A+D %llu, PRIM / "
        "context change %llu, ring full %llu, end of record %llu\n", (unsigned long long)hle_frame, (unsigned long long)c[P2_E4_NGRP],
        (unsigned long long)c[P2_E4_STRIPS], (unsigned long long)c[P2_E4_ALPHA], (unsigned long long)c[P2_E4_TEST],
        (unsigned long long)c[P2_E4_OTHER], (unsigned long long)c[P2_E4_PRIM], (unsigned long long)c[P2_E4_FULL],
        (unsigned long long)c[P2_E4_END]);
    for (int i = 0; i < p2_gdn; i++)
        LOG("P2 f%llu: E1 A+D loop tags declined by the fast walks: program %llx PATH %d: %llu tags, %llu loops\n",
            (unsigned long long)hle_frame, (unsigned long long)p2_gd[i].prog, p2_gd[i].path, (unsigned long long)p2_gd[i].tags,
            (unsigned long long)p2_gd[i].loops);
#undef PCT
}
