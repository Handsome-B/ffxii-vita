/* ff12_hprof.c - host debug FF12_HPROF=<file>[:<us>]: the EE thread's host PC sampled every <us> (default 200) of its
 * own CPU time (a POSIX CPU-time timer, SIGPROF to that thread); at exit the samples' PCs as text (one per line, hex)
 * after a line "base <address of ff12_hprof_start>" - mapped to functions with nm (work/nanim/tools/hprof.py).
 * Started by ff12_hprof_start() on the EE thread (ff12_nanim.c). Host only.
 * FF12_HPROF_WIN=f0-f1[,f0-f1...] (crowd2): only samples while hle_frame is inside a window; each sample line then
 * starts with the window's index ("<w> <pc>"). */
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <stdint.h>

void ff12_hprof_start(void);
#define HP_MAX (1u << 22)
static uintptr_t *hp;
static volatile unsigned hn;
static char hp_file[512];
static uint8_t *hw;                                /* (FF12_HPROF_WIN) the sample's window */
static uint64_t win_lo[16], win_hi[16];
static int nwin;
extern uint64_t hle_frame;
extern volatile uint8_t ff12_eep_sub;
static int hp_zone = -1;
static int hp_part = -1;
extern int ff12_ui_part;
static int hp_prod = -1;                          /* (hudc FF12_HPROF_PROD=n: only samples while producer n runs, ff12_prod.h) */
extern volatile uint8_t ff12_prod_g;                           /* (FF12_HPROF_ZONE=n: only samples inside eeprof zone n) */

static void hp_sig(int s, siginfo_t *si, void *uc)
{
    (void)s; (void)si;
    int w = 0;
    if (hp_zone >= 0 && ff12_eep_sub != hp_zone) return;
    if (hp_prod >= 0 && ff12_prod_g != hp_prod) return;
    if (hp_part >= 0 && hp_part != 99 && ff12_ui_part != hp_part) return;
    if (hp_part == 99) w = ff12_ui_part;               /* (99: every part, the part as the sample's window index) */   /* (uinat5 FF12_HPROF_PART=n: only while UI stage part n runs; with --uiskipm 64) */
    if (nwin) {
        const uint64_t f = hle_frame;
        for (w = 0; w < nwin; w++) if (f >= win_lo[w] && f < win_hi[w]) break;
        if (w == nwin) return;
    }
    if (hn < HP_MAX) { if (hw) hw[hn] = (uint8_t)w; hp[hn++] = (uintptr_t)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP]; }
}
void ff12_hprof_dump(void)
{
    FILE *f = fopen(hp_file, "w");
    if (!f) return;
    fprintf(f, "base %llx\n", (unsigned long long)(uintptr_t)&ff12_hprof_start);
    for (unsigned i = 0; i < hn; i++) {
        if (hw) fprintf(f, "%u %llx\n", hw[i], (unsigned long long)hp[i]);
        else fprintf(f, "%llx\n", (unsigned long long)hp[i]);
    }
    FILE *m = fopen("/proc/self/maps", "r");          /* (crowd2) the shared objects, for samples outside the binary */
    if (m) {
        char l[1024];
        while (fgets(l, sizeof l, m)) if (strstr(l, " r-xp ") || strstr(l, " r-xs ")) fprintf(f, "map %s", l);
        fclose(m);
    }
    fclose(f);
}
void ff12_hprof_start(void)
{
    static int done;
    if (done) return;
    done = 1;
    const char *e = getenv("FF12_HPROF");
    if (!e || !*e) return;
    snprintf(hp_file, sizeof hp_file, "%s", e);
    long us = 200;
    char *col = strrchr(hp_file, ':');
    if (col) { us = atol(col + 1); *col = 0; if (us < 20) us = 20; }
    hp = malloc(sizeof *hp * HP_MAX);
    if (!hp) return;
    { const char *z = getenv("FF12_HPROF_ZONE"); if (z) hp_zone = atoi(z); }
    { const char *z = getenv("FF12_HPROF_PROD"); if (z) hp_prod = atoi(z); }
    { const char *z = getenv("FF12_HPROF_PART"); if (z) hp_part = atoi(z); }
    const char *wv = getenv("FF12_HPROF_WIN");
    for (const char *q = wv; q && *q && nwin < 16;) {
        char *e1, *e2;
        unsigned long long a = strtoull(q, &e1, 10);
        if (*e1 != '-') break;
        unsigned long long b = strtoull(e1 + 1, &e2, 10);
        win_lo[nwin] = a; win_hi[nwin] = b; nwin++;
        q = *e2 == ',' ? e2 + 1 : e2;
        if (*e2 != ',') break;
    }
    if (nwin || hp_part == 99) hw = malloc(HP_MAX);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = hp_sig;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGPROF, &sa, NULL);
    struct sigevent sev;
    memset(&sev, 0, sizeof sev);
    sev.sigev_notify = SIGEV_THREAD_ID;
    sev.sigev_signo = SIGPROF;
    sev._sigev_un._tid = (pid_t)syscall(SYS_gettid);
    timer_t t;
    if (timer_create(CLOCK_THREAD_CPUTIME_ID, &sev, &t)) { perror("hprof timer_create"); return; }
    struct itimerspec it;
    memset(&it, 0, sizeof it);
    it.it_interval.tv_nsec = us * 1000;
    it.it_value.tv_nsec = us * 1000;
    timer_settime(t, 0, &it, NULL);
    atexit(ff12_hprof_dump);
}
