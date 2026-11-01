/* ff12_ui.c - the UI sprite expander family (--uinative, ff12_gs.c ui_kick; work/c_research/COVERAGE.md items 5 / 10):
 * the 2D module's VU1 expander image 8983eb83 (fn_0032b308 <- fn_0032cea8: battle HUD @a10, text and panels @0 / @800 /
 * @d50 ...), its copies 4da02bd9 (text), 11208db0 (minimap), 2eacafa2, and the menu overlay's 44d07874 / 9c3ea5fb (the
 * same entries a10 / 800 / 0 / 18b0). The VIF1 side marks their XGKICKs (ff12_vif1.c -> the GS side: gs_ui_kick, with
 * --gsthread 2 in the PATH1 record's a field); the GS side takes those packets in one go and owes their CLUT loads by
 * name (ff12_gs.c, the --uinative block before clut_load).
 *
 * The packets (host FF12_UIDUMP, license board f2500): per element an A+D tag TEX0_1 (CLD 1: a CLUT load each element),
 * TEX2_1 (CLD 0; the board's tiles: PSM T8 -> T4 CSA 0, the 256-entry load then read as its first slice), TEX1_1 (0 /
 * 0x60 bilinear); then one PRE tag PRIM 0x15c (TRI_STRIP, IIP, TME, ABE, FST) of A+D CLAMP_1 (REGION_CLAMP to the
 * element's cell) and four (RGBAQ, UV, XYZF2) vertices with ADC 1 1 0 0: a quad as two triangles. TEST 0x1001 /
 * ALPHA 0x44 once per packet. Other entries: @800 the same strip without the A+D (PRIM 0x154), @18b0 ST RGBAQ XYZF2
 * triangles, a 3-A+D variant (UV RGBAQ XYZF2).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_gs.h"

static const uint64_t ui_imgs[] = {
    0x8983eb83972d05c9ull, 0x4da02bd9483a62fbull, 0x11208db05ce07ac4ull, 0x2eacafa2b4675e34ull,
    0x44d07874070f6707ull, 0x9c3ea5fbcdc39148ull,
};
/* --uifam2 1 (licboard, default 0): the menu overlay's expander as the current build loads it (device / host menu replay
   2026-11-01: the main menu, equipment and license board kick 21a536f5 / eef70ba7 / 22fe38ef - the same entries a10 /
   800 / 0 / 18b0 - not 9c3ea5fb / 44d07874, so --uinative no longer took the menu's packets) */
#ifdef HLE_VITA
int ff12_uifam2 = 1;                           /* licboard 2026-11-01: Vita default */
#else
int ff12_uifam2 = 0;
#endif
static const uint64_t ui_imgs2[] = { 0x21a536f5b946d525ull, 0xeef70ba7f51c1bb6ull, 0x22fe38efc443aa70ull };
int ff12_ui_family(uint64_t img)                   /* 1 + its index, 0: not of the family */
{
    for (unsigned i = 0; i < sizeof ui_imgs / sizeof ui_imgs[0]; i++) if (ui_imgs[i] == img) return (int)i + 1;
    if (ff12_uifam2 > 0)
        for (unsigned i = 0; i < sizeof ui_imgs2 / sizeof ui_imgs2[0]; i++) if (ui_imgs2[i] == img) return (int)(i + 1 + sizeof ui_imgs / sizeof ui_imgs[0]);
    return 0;
}

/* debug (host): FF12_UIDUMP=<from frame>:<kicks>: the family's GIF packets, decoded (the A+D registers, the vertices'
   quadwords) */
void ff12_ui_dump(uint64_t img, uint32_t entry, const uint8_t *data, uint32_t qw)
{
    static int init, left;
    static uint64_t from;
    if (!init) {
        init = 1;
        const char *e = getenv("FF12_UIDUMP");
        unsigned long long f = 0; int n = 0;
        if (e && sscanf(e, "%llu:%d", &f, &n) == 2) { from = f; left = n; }
    }
    if (left <= 0 || hle_frame < from || !ff12_ui_family(img)) return;
    left--;
    LOG("UIK f%llu %016llx@%x qw %03x\n", (unsigned long long)hle_frame, (unsigned long long)img, entry, qw);
    uint32_t q = qw;
    for (int pk = 0; pk < 64; pk++) {
        uint64_t t[2];
        memcpy(t, data + 16 * (q & 0x3FF), 16);
        q++;
        uint32_t nloop = (uint32_t)(t[0] & 0x7FFF), eop = (uint32_t)(t[0] >> 15) & 1, pre = (uint32_t)(t[0] >> 46) & 1;
        uint32_t prim = (uint32_t)(t[0] >> 47) & 0x7FF, flg = (uint32_t)(t[0] >> 58) & 3, nreg = (uint32_t)(t[0] >> 60) & 15;
        if (!nreg) nreg = 16;
        LOG("UIK  tag nloop %u eop %u pre %u prim %03x flg %u nreg %u regs %016llx\n", nloop, eop, pre, prim, flg, nreg,
            (unsigned long long)t[1]);
        if (flg == 0) {
            for (uint32_t l = 0; l < nloop; l++) {
                char line[1024]; int o = 0;
                for (uint32_t r = 0; r < nreg; r++) {
                    uint32_t w[4];
                    memcpy(w, data + 16 * (q & 0x3FF), 16);
                    q++;
                    uint32_t reg = (uint32_t)(t[1] >> (4 * r)) & 15;
                    if (reg == 14) o += snprintf(line + o, sizeof line - o, " AD[%02x]=%08x%08x", w[2] & 0xFF, w[1], w[0]);
                    else o += snprintf(line + o, sizeof line - o, " r%x=%08x,%08x,%08x,%08x", reg, w[0], w[1], w[2], w[3]);
                    if (o > 900) break;
                }
                if (l < 40) LOG("UIK   %s\n", line);
            }
        } else {
            uint32_t d = flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
            q += d;
        }
        if (eop) break;
    }
}
