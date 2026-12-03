/* ff12_texgen.c - --texgen N: the write stamps of EE memory by 1 KB block (ff12_texgen.h; the use: ff12_intake.c) */
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_defaults.h"
#include "ff12_texgen.h"

int ff12_texgen = -1;
int ff12_texgen_min = -1;
int ff12_texgen_verify = -1;
static int tg_state = -1;
uint32_t ff12_tg_blk[TG_NBLK];
volatile uint32_t ff12_tg_floor;
uint32_t ff12_tg_rseq;
uint64_t ff12_tg_st[24];

void ff12_tg_wrote(uint32_t pa, uint32_t n)
{
    if (!n || pa >= (TG_NBLK << TG_SHIFT)) return;
    uint32_t s = (uint32_t)hle_frame + 3u;        /* (the vblank after this one: see ff12_texgen.h) */
    uint32_t b = pa >> TG_SHIFT, e = (n > (TG_NBLK << TG_SHIFT) - pa ? (TG_NBLK << TG_SHIFT) - 1 : pa + n - 1) >> TG_SHIFT;
    for (; b <= e; b++) ff12_tg_blk[b] = s;
    ff12_tg_st[7]++;
    ff12_tg_st[8] += n;
}
void ff12_tg_wrote_all(void)
{
    ff12_tg_floor = (uint32_t)hle_frame + 3u;
    ff12_tg_st[9]++;
}
static void core_wrote(uint32_t pa, uint32_t n) { ff12_tg_wrote(pa, n); }

int ff12_texgen_on(void)
{
    if (tg_state >= 0) return tg_state;
    if (ff12_texgen < 0) {
        const char *e = getenv("FF12_TEXGEN");
        ff12_texgen = !e ? FF12_DEF_TEXGEN : !strcmp(e, "check") ? 2 : atoi(e);
    }
    if (ff12_texgen_min < 0) { const char *e = getenv("FF12_TEXGEN_MIN"); ff12_texgen_min = e ? atoi(e) : 1024; }
    if (ff12_texgen_verify < 0) { const char *e = getenv("FF12_TEXGEN_VERIFY"); ff12_texgen_verify = e ? atoi(e) : FF12_DEF_TEXGENVERIFY; }
    tg_state = ff12_texgen > 0 ? (ff12_texgen > 2 ? 2 : ff12_texgen) : 0;
    if (tg_state) {
        hle_ram_written_hook = core_wrote;
        LOG("GS: --texgen %d (uploads of unwritten EE data skip --intake's compare%s), --texgenmin %d, --texgenverify %d\n",
            tg_state, tg_state == 2 ? "; CHECK: every skip compared anyway" : "", ff12_texgen_min, ff12_texgen_verify);
    }
    return tg_state;
}

/* lane DONUT (2026-12-03): fn_002c9ee8, the effect-data parser, stores the effects' texture data (the three 16 KB REF'd
   buffers the Undying cutscene's particles upload every frame, EE 01c8ec80 / 01c93200 / 01c97780) with plain game
   stores, which no stamp sees: --texgen then took the next uploads as unchanged and the Vita kept sending the old
   texture into the particles' slot (the black rings; the host checker --texgen 2: "CHANGED WITHOUT A STAMPED WRITE").
   After each call every stamp is void (ff12_tg_wrote_all): the next upload of every key is compared once. Exact. */
void GUEST_FN(ff12_fxparse)(R5900Ctx *c);
uint64_t ff12_fxparse_n;
HLE_FN(ff12_fxparse)                               /* fn_002c9ee8 */
{
    GUEST_FN(ff12_fxparse)(c);
    ff12_fxparse_n++;
    if (tg_state > 0) ff12_tg_wrote_all();
}
