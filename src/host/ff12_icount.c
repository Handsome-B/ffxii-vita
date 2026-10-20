/* ff12_icount.c - host debug FF12_ICOUNT=<first vblank>:<vblanks>: exact user-mode instructions of the work the Vita's
 * graphics threads split between them (--gsthread 2), counted on the host's one thread by a perf counter read around
 * each piece:
 *   GS thread:   the GS model's intake (gs_gif, gs_path1_kick, gs_native_vs / vs2, B2 records), the vblank block and the
 *                display's picture (hle_pack_display_tex);
 *   VIF1 thread: every VIF1 / GIF transfer's work (ff12_gfx_do) less the GS work inside it.
 * (Not counted: the Vita's ring copies and record handling between the threads.) One line at the window's end. */
#include <linux/perf_event.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "hle.h"

int ff12_ic_on = -1;                               /* -1 not read, 0 off / done, 1 in the window, 2 before it */
uint64_t ff12_ic_gs, ff12_ic_all, ff12_ic_disp, ff12_ic_pair;
uint64_t ff12_ic_n_gs, ff12_ic_n_all, ff12_ic_n_disp, ff12_ic_be, ff12_ic_n_be;
static int fd = -1;
static long long from, n;
static uint64_t f_start;

uint64_t ff12_ic_read(void)
{
    uint64_t v = 0;
    if (read(fd, &v, 8) != 8) v = 0;
    return v;
}

/* the window's state for this vblank (called before each counted piece) */
int ff12_ic_state(void)
{
    if (ff12_ic_on < 0) {
        ff12_ic_on = 0;
        const char *e = getenv("FF12_ICOUNT");
        if (!e) return 0;
        from = atoll(e);
        const char *c = strchr(e, ':');
        n = c ? atoll(c + 1) : 300;
        struct perf_event_attr a;
        memset(&a, 0, sizeof a);
        a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = PERF_COUNT_HW_INSTRUCTIONS;
        a.disabled = 0; a.exclude_kernel = 1; a.exclude_hv = 1;
        fd = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
        if (fd < 0) { LOG("ICOUNT: no perf counter\n"); return 0; }
        uint64_t t0 = ff12_ic_read();              /* the cost of an empty pair (taken off each piece) */
        for (int i = 0; i < 1000; i++) { uint64_t x = ff12_ic_read(); (void)x; }
        ff12_ic_pair = (ff12_ic_read() - t0) / 1001;
        LOG("ICOUNT: vblanks %lld+%lld (a read counts %llu instructions)\n", from, n, (unsigned long long)ff12_ic_pair);
        ff12_ic_on = 2;
    }
    if (ff12_ic_on == 0) return 0;
    if ((long long)hle_frame < from) return 0;
    if ((long long)hle_frame >= from + n) {
        if (ff12_ic_on == 1) {
            double nf = (double)(hle_frame - f_start);
            /* the back-end's (GL driver) instructions are inside the GS pieces: taken out (with their reads) */
            uint64_t be = ff12_ic_be, gs = ff12_ic_gs + ff12_ic_disp - be - ff12_ic_n_be * ff12_ic_pair,
                     vif = ff12_ic_all - ff12_ic_gs - ff12_ic_n_gs * ff12_ic_pair;
            LOG("ICOUNT vblanks %llu-%llu (%.0f): back-end (GL driver) %.2f M instructions a vblank in %llu calls; GS thread "
                "without it %.2f M a vblank (intake with it %.2f M in %llu calls, display %.2f M in %llu); VIF1 thread %.2f M "
                "a vblank (%llu transfers); both %.2f M\n",
                (unsigned long long)f_start, (unsigned long long)hle_frame, nf, be / nf / 1e6, (unsigned long long)ff12_ic_n_be,
                gs / nf / 1e6, ff12_ic_gs / nf / 1e6,
                (unsigned long long)ff12_ic_n_gs, ff12_ic_disp / nf / 1e6, (unsigned long long)ff12_ic_n_disp,
                vif / nf / 1e6, (unsigned long long)ff12_ic_n_all, (gs + vif) / nf / 1e6);
        }
        ff12_ic_on = 0;
        return 0;
    }
    if (ff12_ic_on == 2) { ff12_ic_on = 1; f_start = hle_frame; }
    return 1;
}
