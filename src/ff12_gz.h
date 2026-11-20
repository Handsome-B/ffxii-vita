/* ff12_gz.h - the GS thread's own zone profile (--gsprof 1 with --gsthread 2): the GS-side files' PZ_SCOPE zones also
 * time themselves here (self time by zone name). With --gsthread 2 those zones run on the GS thread alone, so a plain
 * global stack is enough; the core's profiler (--prof) is single-threaded and stays as it was. */
#ifndef FF12_GZ_H
#define FF12_GZ_H

#include <stdint.h>
#include "hle_prof.h"

/* zone slots (slot 0: outside zones); 64 until batch 3, whose zones took the pack past 63 names: later zones were
   billed to slot 0 (--gsprof / --rtprof). --gspbe 2's per-source zone times (GspRow.zus) keep the first 64 */
#define GZ_MAX 128
extern int ff12_gz_on;
extern int ff12_gz_samp;                     /* (ff12_gz.c: --rtprof 1 samples the zones, no clock reads) */
int ff12_gz_slot(const char *name);                /* a zone's slot (by name; made on first use) */
int ff12_gz_begin(int slot);                       /* the zone open before (for gz_end) */
void ff12_gz_end(const int *prev);
void ff12_gz_report(void);                         /* the self times since the last report, to the log */
#ifndef HLE_VITA
extern int ff12_gz_ic;                             /* host FF12_GZ_IC=1: instructions, not microseconds (ff12_gz.c) */
void ff12_gz_ic_init(void);
void ff12_gz_be(int on);                           /* (the back-end's calls: a zone of their own) */
#endif

/* P2 (batch 4, debug): --p2cnt 1 counts (cumulative; ff12_gz.c prints them every 600 presents and at the end of the run):
   M10 whole blocks named by an upload / of them equal to the name before; B3 character sub-draw palettes / equal to the
   previous sub-draw's; B2 batch records by kind / same key (frame..texa, r0, fog, tf) as the previous record of that kind /
   and the same uniforms too; E2 e4g_draw groups by cause / strips in them; E1 A+D loop tags the fast walks decline, by
   program and PATH. Off: one predicted branch at each site. */
enum { P2_M10_ALL, P2_M10_EQ, P2_B3_ALL, P2_B3_EQ, P2_B2_ALL, P2_B2_KEY = P2_B2_ALL + 6, P2_B2_UNI = P2_B2_KEY + 6,
       P2_E4_ALPHA = P2_B2_UNI + 6, P2_E4_TEST, P2_E4_OTHER, P2_E4_PRIM, P2_E4_FULL, P2_E4_END, P2_E4_STRIPS, P2_E4_NGRP, P2_N };
extern int ff12_p2cnt;
extern uint64_t ff12_p2[P2_N];
void ff12_p2_gd(uint64_t prog, int path, uint32_t nloop);   /* (E1: an A+D loop tag the fast walks decline) */
void ff12_p2_report(void);

static inline int ff12_gz_enter(int *slot, const char *name)
{
    if (!ff12_gz_on) return -1;
    if (*slot < 0) *slot = ff12_gz_slot(name);
    return ff12_gz_begin(*slot);
}

#undef PZ_SCOPE
#define PZ_SCOPE(id)                                                                                                  \
    hle_pz_scope pz_scope_##id __attribute__((cleanup(hle_pz_scope_end))) = hle_pz_scope_begin(PZ_##id);              \
    static int gz_slot_##id = -1;                                                                                     \
    int gz_prev_##id __attribute__((cleanup(ff12_gz_end))) = ff12_gz_enter(&gz_slot_##id, #id)
/* a zone of the pack's own (no core zone) */
#define GZ_SCOPE(id)                                                                                                  \
    static int gz_slot_##id = -1;                                                                                     \
    int gz_prev_##id __attribute__((cleanup(ff12_gz_end))) = ff12_gz_enter(&gz_slot_##id, #id)

#endif
