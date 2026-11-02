/* ff12_natx.c - --natx N: the "locals mode" natives of hot translated EE functions (tools/ff12_natgen.py writes them
 * into the patch dir as ff12_natx_gen.c - game-derived, local only; pack.toml [build] natives lists them, so the core's
 * prepare_gen makes each fn_<addr> call y_nat_<addr> and keeps the translated body as fn_<addr>__ynguest).
 *   0 (default): the translated bodies (y_nat_<addr> calls fn_<addr>__ynguest).
 *   1: the natives (registers in C locals, float operands clamped only when not known clean; same operations, same
 *      order: bit-identical guest results).
 *   2: check: at each outermost native call, the native's check variant runs first (its stores logged with the old
 *      bytes, its loop safe points only counted, natives it calls in their check variants too), the context, the VU0
 *      data memory and the stored bytes are kept, everything is undone, the translated body runs from the same state
 *      (natives it calls run translated as well), and the two outcomes are compared: the whole register context
 *      (GPR, HI / LO / SA, FPR, FCR31, VU0 VF / ACC / VI), the VU0 data memory, every byte the native stored, the
 *      number of loop back-edges and the last one's address. The translated outcome is kept. Natives that reach a
 *      non-native call (rc_dispatch, a translated function) are not checkable: they just run translated.
 *      Lines "NATX check fn_<addr> ..." for the first differences, and at exit "NATX (--natx 2): checked X, DIFFERENT Y".
 * Without the generated unit (no natives in pack.toml) this module is inert. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_defaults.h"

int ff12_nat_on = FF12_DEF_NATX;                                   /* --natx N */
int ff12_nat_phase;                                /* 0 normal, 1 a check's native run, 2 its translated run */
uint32_t ff12_nat_be_n, ff12_nat_where;            /* the check run's back-edges (counted, no safe point) */
static uint64_t n_checked, n_diff, n_unchk, n_ovf;

#define UNDO_MAX 65536
typedef struct { uint32_t a; uint8_t n; uint8_t old[16]; } Undo;
static Undo *undo;                                 /* (heap 2026-11-01: allocated by the first check, was 2.5 MB static) */
static int nundo, undo_ovf;

void ff12_nat_undo(R5900Ctx *c, uint32_t a, unsigned n)
{
    if (!undo || nundo >= UNDO_MAX) { undo_ovf = 1; return; }
    Undo *u = &undo[nundo++];
    u->a = a;
    u->n = (uint8_t)n;
    memcpy(u->old, c->ram + (a & c->ram_mask), n);
}

static R5900Ctx c0, cn;
static uint8_t vm0[4096], vmn[4096];
static uint8_t (*newb)[16];

/* the register context without the host pointers (ram, ram_mask) */
static int ctx_diff(const R5900Ctx *a, const R5900Ctx *b, char *why, size_t wn)
{
    for (int i = 0; i < 32; i++)
        if (memcmp(&a->r[i], &b->r[i], 16)) { snprintf(why, wn, "r%d %016llx:%016llx vs %016llx:%016llx", i,
                                                (unsigned long long)a->r[i].d[1], (unsigned long long)a->r[i].d[0],
                                                (unsigned long long)b->r[i].d[1], (unsigned long long)b->r[i].d[0]); return 1; }
    if (memcmp(&a->hi, &b->hi, 16) || memcmp(&a->lo, &b->lo, 16) || a->sa != b->sa) { snprintf(why, wn, "hi/lo/sa"); return 1; }
    for (int i = 0; i < 32; i++)
        if (a->fpr[i].u != b->fpr[i].u) { snprintf(why, wn, "f%d %08x vs %08x", i, a->fpr[i].u, b->fpr[i].u); return 1; }
    if (a->acc.u != b->acc.u || a->fcr31 != b->fcr31) { snprintf(why, wn, "fpu acc / fcr31 %08x vs %08x", a->fcr31, b->fcr31); return 1; }
    for (int i = 0; i < 32; i++)
        if (memcmp(&a->vu0.vf[i], &b->vu0.vf[i], 16)) { snprintf(why, wn, "vf%d %08x %08x %08x %08x vs %08x %08x %08x %08x", i,
                                                         a->vu0.vf[i].w[0], a->vu0.vf[i].w[1], a->vu0.vf[i].w[2], a->vu0.vf[i].w[3],
                                                         b->vu0.vf[i].w[0], b->vu0.vf[i].w[1], b->vu0.vf[i].w[2], b->vu0.vf[i].w[3]); return 1; }
    if (memcmp(&a->vu0.acc, &b->vu0.acc, 16)) { snprintf(why, wn, "vu0 acc"); return 1; }
    for (int i = 0; i < 32; i++)
        if (a->vu0.vi[i] != b->vu0.vi[i]) { snprintf(why, wn, "vi%d %08x vs %08x", i, a->vu0.vi[i], b->vu0.vi[i]); return 1; }
    if (a->vu_backedges != b->vu_backedges) { snprintf(why, wn, "vu_backedges"); return 1; }
    return 0;
}

void ff12_nat_check(R5900Ctx *c, uint32_t addr, int leaf, void (*nat)(R5900Ctx *), void (*guest)(R5900Ctx *))
{
    if (!leaf) { n_unchk++; guest(c); return; }
    if (!undo) {
        undo = malloc(UNDO_MAX * sizeof *undo), newb = malloc(UNDO_MAX * sizeof *newb);
        if (!undo || !newb) { free(undo); free(newb); undo = NULL; newb = NULL; n_unchk++; guest(c); return; }
    }
    c0 = *c;
    if (rt_vu0_mem) memcpy(vm0, rt_vu0_mem, 4096);
    nundo = 0;
    undo_ovf = 0;
    ff12_nat_be_n = 0;
    ff12_nat_where = hle_where;
    ff12_nat_phase = 1;
    nat(c);                                        /* the native (check variant) */
    ff12_nat_phase = 0;
    cn = *c;
    if (rt_vu0_mem) memcpy(vmn, rt_vu0_mem, 4096);
    uint32_t be_n = ff12_nat_be_n, where_n = ff12_nat_where;
    for (int i = 0; i < nundo; i++) memcpy(newb[i], c->ram + (undo[i].a & c->ram_mask), undo[i].n);
    for (int i = nundo - 1; i >= 0; i--) memcpy(c->ram + (undo[i].a & c->ram_mask), undo[i].old, undo[i].n);
    *c = c0;
    if (rt_vu0_mem) memcpy(rt_vu0_mem, vm0, 4096);
    uint64_t sb0 = hle_stat_backedges;
    uint32_t bc0 = hle_backedge_count;
    ff12_nat_phase = 2;
    guest(c);                                      /* the translated body: its outcome is kept */
    ff12_nat_phase = 0;
    if (undo_ovf) { n_ovf++; return; }
    n_checked++;
    char why[200];
    why[0] = 0;
    int bad = ctx_diff(&cn, c, why, sizeof why);
    if (!bad && rt_vu0_mem && memcmp(vmn, rt_vu0_mem, 4096)) { bad = 1; snprintf(why, sizeof why, "VU0 data memory"); }
    if (!bad)
        for (int i = 0; i < nundo; i++)
            if (memcmp(newb[i], c->ram + (undo[i].a & c->ram_mask), undo[i].n)) {
                bad = 1;
                snprintf(why, sizeof why, "store %08x (%u bytes)", undo[i].a, undo[i].n);
                break;
            }
    /* back-edges: the translated run's count (exact when its slow path did not run in between) */
    uint64_t be_g = hle_stat_backedges == sb0 ? (uint64_t)(hle_backedge_count - bc0) : (uint64_t)be_n;
    if (!bad && (be_g != be_n || hle_where != where_n)) {
        bad = 1;
        snprintf(why, sizeof why, "back-edges %u (last %08x) vs %llu (last %08x)", be_n, where_n, (unsigned long long)be_g, hle_where);
    }
    if (bad) {
        n_diff++;
        if (n_diff <= 20) LOG("NATX check fn_%08x DIFFERENT (native vs translated): %s\n", addr, why);
    }
}

/* fallbacks when the generated unit is not in the build (the patch dir without ff12_natx_gen.c): the translated body */
#define NATX(a) void fn_##a##__ynguest(R5900Ctx *c); \
    void __attribute__((weak)) y_nat_##a(R5900Ctx *c) { fn_##a##__ynguest(c); }
#include "ff12_natx_list.h"
#undef NATX

void ff12_nat_report(void)
{
    if (ff12_nat_on >= 2)
        LOG("NATX (--natx %d): checked %llu, DIFFERENT %llu, not checkable %llu, undo log full %llu\n", ff12_nat_on,
            (unsigned long long)n_checked, (unsigned long long)n_diff, (unsigned long long)n_unchk, (unsigned long long)n_ovf);
}
