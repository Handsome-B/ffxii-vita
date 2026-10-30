/* ff12_hprof.c - host debug FF12_HPROF=<file>[:<us>]: the EE thread's host PC sampled every <us> (default 200) of its
 * own CPU time (a POSIX CPU-time timer, SIGPROF to that thread); at exit the samples' PCs as text (one per line, hex)
 * after a line "base <address of ff12_hprof_start>" - mapped to functions with nm (work/nanim/tools/hprof.py).
 * Started by ff12_hprof_start() on the EE thread (ff12_nanim.c). Host only. */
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

static void hp_sig(int s, siginfo_t *si, void *uc)
{
    (void)s; (void)si;
    if (hn < HP_MAX) hp[hn++] = (uintptr_t)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP];
}
void ff12_hprof_dump(void)
{
    FILE *f = fopen(hp_file, "w");
    if (!f) return;
    fprintf(f, "base %llx\n", (unsigned long long)(uintptr_t)&ff12_hprof_start);
    for (unsigned i = 0; i < hn; i++) fprintf(f, "%llx\n", (unsigned long long)hp[i]);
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
