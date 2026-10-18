/* ff12_gz.c - the GS thread's zone profile (ff12_gz.h): self time by zone, a stack of open zones, one thread */
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_gz.h"

int ff12_gz_on;                                    /* --gsprof 1 (set by the GS thread when it starts) */
#define GZ_MAX 48
static const char *gz_name[GZ_MAX] = {"(outside zones, idle included)"};
static uint64_t gz_us[GZ_MAX], gz_n[GZ_MAX], gz_base[GZ_MAX];
static int gz_nslots = 1, gz_cur;
static uint64_t gz_t;

static uint64_t now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

int ff12_gz_slot(const char *name)
{
    for (int i = 1; i < gz_nslots; i++) if (!strcmp(gz_name[i], name)) return i;
    if (gz_nslots == GZ_MAX) return 0;
    gz_name[gz_nslots] = name;
    return gz_nslots++;
}

int ff12_gz_begin(int slot)
{
    uint64_t t = now_us();
    if (gz_t) gz_us[gz_cur] += t - gz_t;
    gz_t = t;
    int prev = gz_cur;
    gz_cur = slot;
    gz_n[slot]++;
    return prev;
}

void ff12_gz_end(const int *prev)
{
    if (*prev < 0) return;
    uint64_t t = now_us();
    gz_us[gz_cur] += t - gz_t;
    gz_t = t;
    gz_cur = *prev;
}

void ff12_gz_report(void)
{
    if (!ff12_gz_on) return;
    uint64_t t = now_us();                         /* the open zone's time so far */
    if (gz_t) gz_us[gz_cur] += t - gz_t;
    gz_t = t;
    uint64_t d[GZ_MAX], all = 0;
    for (int i = 0; i < gz_nslots; i++) { d[i] = gz_us[i] - gz_base[i]; gz_base[i] = gz_us[i]; all += d[i]; }
    char line[1200];
    int o = snprintf(line, sizeof line, "GSPROF %llu ms (self time by zone):", (unsigned long long)(all / 1000));
    for (int n = 0; n < gz_nslots && o < (int)sizeof line - 80; n++) {
        int best = -1;
        for (int i = 0; i < gz_nslots; i++) if (d[i] && (best < 0 || d[i] > d[best])) best = i;
        if (best < 0 || d[best] < 1000) break;
        o += snprintf(line + o, sizeof line - (size_t)o, " %s %llu ms (%.1f%%, %llu calls);", gz_name[best],
                      (unsigned long long)(d[best] / 1000), all ? 100.0 * d[best] / all : 0.0,
                      (unsigned long long)gz_n[best]);
        d[best] = 0;
    }
    memset(gz_n, 0, sizeof gz_n);
    LOG("%s\n", line);
}
