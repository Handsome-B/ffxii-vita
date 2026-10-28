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
#include "ff12_icount.h"

int ff12_ic_on = -1;                               /* -1 not read, 0 off / done, 1 in the window, 2 before it */
uint64_t ff12_ic_gs, ff12_ic_all, ff12_ic_disp, ff12_ic_pair;
uint64_t ff12_ic_n_gs, ff12_ic_n_all, ff12_ic_n_disp, ff12_ic_be, ff12_ic_n_be;
uint64_t ff12_ic_cenv, ff12_ic_n_cenv, ff12_ic_note, ff12_ic_n_note, ff12_ic_pg, ff12_ic_n_pg, ff12_ic_vif0, ff12_ic_n_vif0, ff12_ic_cenvdo, ff12_ic_n_cenvdo;
static int fd = -1;
static long long from, n;
static uint64_t f_start, t_start;

uint64_t ff12_ic_read(void)
{
    uint64_t v = 0;
    if (read(fd, &v, 8) != 8) v = 0;
    return v;
}

/* the window's state for this vblank (called before each counted piece) */
static uint64_t ic_zero(void) { return 0; }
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
            /* the game thread's own part (pack dmaoff): everything counted since the window opened less the graphics
               threads' pieces; the DMA model = the kicks (core hle_dma_icread) less the VIF1 / GS work inside them */
            hle_dma_icread = ic_zero;                 /* (not NULL: this may run inside a kick, which reads it again) */
            uint64_t total = ff12_ic_read() - t_start, pr = ff12_ic_pair,
                     cdo = ff12_ic_cenvdo + ff12_ic_n_cenvdo * pr,   /* (--cenv records done here: VIF1-side work) */
                     dma = hle_dma_ic - hle_dma_ic_n * pr - ff12_ic_all - ff12_ic_n_all * pr - cdo,
                     game = total - ff12_ic_all - ff12_ic_disp - ff12_ic_cenvdo
                            - (ff12_ic_n_all + ff12_ic_n_disp + ff12_ic_n_cenvdo + hle_dma_ic_n) * pr;
            LOG("ICOUNT vblanks %llu-%llu: game thread %.2f M instructions a vblank, of it the DMA model %.2f M (%.1f%%) in "
                "%.0f kicks a vblank\n", (unsigned long long)f_start, (unsigned long long)hle_frame, game / nf / 1e6,
                dma / nf / 1e6, game ? 100.0 * dma / game : 0.0, hle_dma_ic_n / nf);
            /* the DMA model's calls into the pack (hle_pack_gfx) less the VIF1 work and the pieces inside them */
            uint64_t pgi = ff12_ic_pg - ff12_ic_n_pg * pr - ff12_ic_all - ff12_ic_n_all * pr - cdo,
                     cenv = ff12_ic_cenv > cdo ? ff12_ic_cenv - cdo : 0,
                     pg = pgi - cenv - ff12_ic_n_cenv * pr - ff12_ic_note - ff12_ic_n_note * pr - ff12_ic_vif0 - ff12_ic_n_vif0 * pr;
            LOG("ICOUNT vblanks %llu-%llu: the DMA model: core (chain walks, scratchpad copies) %.2f M a vblank; pack calls "
                "%.0f a vblank: --cenv %.2f M (its records' VIF1-side work %.2f M left out), --vif1fast chunk notes %.2f M "
                "(%.0f), VIF0 (VU0 programs) %.2f M (%.0f), the rest %.2f M\n",
                (unsigned long long)f_start, (unsigned long long)hle_frame, (double)(dma - pgi) / nf / 1e6, ff12_ic_n_pg / nf,
                cenv / nf / 1e6, cdo / nf / 1e6, ff12_ic_note / nf / 1e6, ff12_ic_n_note / nf, ff12_ic_vif0 / nf / 1e6,
                ff12_ic_n_vif0 / nf, pg / nf / 1e6);
        }
        ff12_ic_on = 0;
        return 0;
    }
    if (ff12_ic_on == 2) {
        ff12_ic_on = 1;
        f_start = hle_frame;
        hle_dma_ic = hle_dma_ic_n = 0;
        hle_dma_icread = ff12_ic_read;
        t_start = ff12_ic_read();
    }
    return 1;
}
