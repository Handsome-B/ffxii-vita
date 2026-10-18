/* ff12_gz.h - the GS thread's own zone profile (--gsprof 1 with --gsthread 2): the GS-side files' PZ_SCOPE zones also
 * time themselves here (self time by zone name). With --gsthread 2 those zones run on the GS thread alone, so a plain
 * global stack is enough; the core's profiler (--prof) is single-threaded and stays as it was. */
#ifndef FF12_GZ_H
#define FF12_GZ_H

#include <stdint.h>
#include "hle_prof.h"

extern int ff12_gz_on;
int ff12_gz_slot(const char *name);                /* a zone's slot (by name; made on first use) */
int ff12_gz_begin(int slot);                       /* the zone open before (for gz_end) */
void ff12_gz_end(const int *prev);
void ff12_gz_report(void);                         /* the self times since the last report, to the log */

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
