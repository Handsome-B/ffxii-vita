/* ff12_g9.c - lane G9 (2026-11-24): game-thread items for the Firemane fight (golden 9). work/g9lane/G9.md.
 *
 * --g9 N (default 0): bits, one item each (see the items' comments where they act):
 *   bit 0 (1) G9a: the other producer's REF data of any VIF code by reference (pack_main.c pack_gfx; device bound +0.13 pt:
 *     dropped at the gate - most records are rescued at the vblank deadline in g9, the VIF1 thread lags 1-2 vblanks)
 *   bit 1 (2) G9b: --nfcatch's routed fn_00370bc8 calls prefetch their item (ff12_nfam.c j0; exact)
 *   bit 2 (4) G9c: the routed calls' fast leaves with direct VFP loads / stores (ff12_nfast_fam_g9.c; same RAM)
 *   bit 3 (8) G9d: the same leaves for the nfam route (every character's chain items, ff12_nfam.c)
 * --g9dbg N (default 0; debug / measurement only):
 *   bit 0 (1): timing of --nfcatch's routed fn_00370bc8 calls (ff12_nfam.c j0): per leaf, logged as G9T lines
 *   bit 1 (2): bound - those calls' leaves run twice (the second on a saved copy of the RAM they write: see ff12_nfam.c)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_defaults.h"

int ff12_g9 = FF12_DEF_G9, ff12_g9dbg;   /* --g9: Vita default 14 (ff12_defaults.h) */

int ff12_g9_arg(const char *a, const char *v)
{
    int *p;
    if (!strcmp(a, "--g9")) p = &ff12_g9;
    else if (!strcmp(a, "--g9dbg")) p = &ff12_g9dbg;
    else return 0;
    *p = atoi(v);
    LOG("G9: %s %d\n", a, *p);
    return 1;
}
