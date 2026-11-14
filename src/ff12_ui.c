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
/* --hudfam 1 (hudnat 2026-11-12, default 0): the battle loads of the expanders join the family - c6c487a7 (the HUD's
   image in golden 9's fight on the device and the host: the image hash covers all 16 KB of VU1 micro memory, whose
   other programs differ from the menu's), 9f428089, 4c948917 (the hud branch's hashes). Without it the battle HUD's
   packets take the general GIF walk (device g9: no UINATIVE packets after f1801) */
int ff12_hudfam;
static const uint64_t ui_imgs3[] = { 0xc6c487a7b4dcf4cfull, 0x9f428089b18ae702ull, 0x4c94891701722e12ull };
/* --hudcut N (hudnat 2026-11-12; debug census, default 0): the battle HUD's sheets (H: the expander image c6c487a7 or
   8983eb83 at entries a10 / d50 / 800 - TBP 3550..3700, the census's tbp:3400-3900; not @0's text) cut at one stage,
   for a bound per stage: 1 the GPU entry (draws dropped as --gspskip drops them), 3 the flush (H's batches keyed and
   queued, then dropped at the flush before its target / texture work and the back-end), 4 the back-end (the flush's
   work done, the back-end's draw call not made), 5 the GS parse (the GS thread drops H's PATH1 records unread),
   6 the ring (the VIF1 side sends no record for H's kicks), 7 the VU1 program (H's MSCALs not run). A visual check
   only: the HUD is missing. */
int ff12_hudcut;
int ff12_hud_prog(uint64_t img, uint32_t addr)
{
    if (addr != 0xa10 && addr != 0xd50 && addr != 0x800) return 0;
    return img == 0xc6c487a7b4dcf4cfull || img == 0x8983eb83972d05c9ull;
}
int ff12_ui_family(uint64_t img)                   /* 1 + its index, 0: not of the family */
{
    for (unsigned i = 0; i < sizeof ui_imgs / sizeof ui_imgs[0]; i++) if (ui_imgs[i] == img) return (int)i + 1;
    if (ff12_hudfam > 0)
        for (unsigned i = 0; i < sizeof ui_imgs3 / sizeof ui_imgs3[0]; i++) if (ui_imgs3[i] == img) return (int)(i + 20);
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

/* --bt 1 (ff12_bt.h): the per-batch timers' sums and their report */
#include "ff12_bt.h"
int ff12_bt, ff12_bt_in, ff12_bt_cls;
uint64_t ff12_bt_t, ff12_bt_acc[BT_NCLS][BT_N], ff12_bt_nb[BT_NCLS];
uint64_t ff12_bt_now(void)
{
#ifdef HLE_VITA
    extern long long sceKernelGetProcessTimeWide(void);
    return (uint64_t)sceKernelGetProcessTimeWide();
#else
    extern uint64_t ff12_mono_us(void);
    return ff12_mono_us();
#endif
}
static struct { uint64_t tex0, n, us; const char *how; } bt_sl[16];
static uint64_t bt_sl_n, bt_sl_us;
void ff12_bt_slow(uint64_t tex0, uint64_t us, const char *how)   /* (--bt: a texture lookup >= 50 us) */
{
    bt_sl_n++; bt_sl_us += us;
    int k = 0;
    while (k < 16 && bt_sl[k].n && (bt_sl[k].tex0 != (tex0 & 0x3FFFFFFFFull) || bt_sl[k].how != how)) k++;
    if (k == 16) return;
    bt_sl[k].tex0 = tex0 & 0x3FFFFFFFFull; bt_sl[k].how = how; bt_sl[k].n++; bt_sl[k].us += us;
}
static uint64_t bt_tgp[8], bt_tgn[8];
void ff12_bt_tgpart(int k, uint64_t us) { bt_tgp[k] += us; bt_tgn[k]++; }
void ff12_bt_report(void)
{
    if (bt_tgn[0]) {                               /* (slow tex_get calls: up to checkpoint k from the one before) */
        static const char *tn[8] = {"after cp7 (page loop / decode)", "b2tex", "dirty scan", "mem read", "versions",
                                    "lookup / hit", "ctag..pool / setup", "pending transfers (gs_mem_need / fc2)"};
        char line[700]; int o2 = 0;
        o2 += snprintf(line, sizeof line, "BT f%llu slow tex_get parts (us):", (unsigned long long)hle_frame);
        for (int k = 1; k < 8; k++) o2 += snprintf(line + o2, sizeof line - o2, " %s %llu/%llu;", tn[k], (unsigned long long)bt_tgp[k], (unsigned long long)bt_tgn[k]);
        snprintf(line + o2, sizeof line - o2, " %s %llu/%llu", tn[0], (unsigned long long)bt_tgp[0], (unsigned long long)bt_tgn[0]);
        LOG("%s\n", line);
        memset(bt_tgp, 0, sizeof bt_tgp); memset(bt_tgn, 0, sizeof bt_tgn);
        extern uint64_t tg_sub[4], tg_subn[4];    /* (fontx: the pending-transfer step's parts) */
        LOG("BT f%llu pending-transfer step parts (us): fc2 signatures %llu; texsnap %llu; gs_mem_need %llu (%llu bytes "
            "swizzled); --fcname names %llu\n", (unsigned long long)hle_frame, (unsigned long long)tg_sub[0],
            (unsigned long long)tg_sub[1], (unsigned long long)tg_sub[2], (unsigned long long)tg_subn[2],
            (unsigned long long)tg_sub[3]);
        memset(tg_sub, 0, sizeof tg_sub); memset(tg_subn, 0, sizeof tg_subn);
    }
    if (bt_sl_n) {
        LOG("BT f%llu slow texture lookups (>= 50 us): %llu, %llu us\n", (unsigned long long)hle_frame,
            (unsigned long long)bt_sl_n, (unsigned long long)bt_sl_us);
        for (int k = 0; k < 16 && bt_sl[k].n; k++)
            LOG("BT   TEX0 %09llx %s: %llu, %llu us\n", (unsigned long long)bt_sl[k].tex0, bt_sl[k].how ? bt_sl[k].how : "?",
                (unsigned long long)bt_sl[k].n, (unsigned long long)bt_sl[k].us);
        memset(bt_sl, 0, sizeof bt_sl); bt_sl_n = bt_sl_us = 0;
    }
    static const char *nm[BT_N] = {"head", "rt", "zb", "tex", "state", "be", "mark", "b2fast", "d_entry", "d_scene",
                                   "d_prog", "d_texf", "d_setup", "d_uni", "d_draw", "d_p2", "d_tail", "cal", "texa", "texrt", "texget", "texp", "d_sc1", "d_sc2", "d_arena"};
    static const char *cn[BT_NCLS] = {"gs", "hud", "char", "nat", "gs/b2", "hud/b2", "char/b2", "nat/b2"};
    if (ff12_bt <= 0) return;
    for (int c = 0; c < BT_NCLS; c++) {
        if (!ff12_bt_nb[c]) continue;
        char line[900]; int o = 0; uint64_t tot = 0;
        for (int s = 0; s < BT_N; s++) if (s != BT_CAL) tot += ff12_bt_acc[c][s];
        o += snprintf(line + o, sizeof line - o, "BT f%llu %s: batches %llu, us %llu (%.2f a batch):",
                      (unsigned long long)hle_frame, cn[c], (unsigned long long)ff12_bt_nb[c], (unsigned long long)tot,
                      (double)tot / (double)ff12_bt_nb[c]);
        for (int s = 0; s < BT_N && o < 850; s++)
            if (ff12_bt_acc[c][s]) o += snprintf(line + o, sizeof line - o, " %s %.2f", nm[s], (double)ff12_bt_acc[c][s] / (double)ff12_bt_nb[c]);
        LOG("%s\n", line);
    }
    memset(ff12_bt_acc, 0, sizeof ff12_bt_acc);
    memset(ff12_bt_nb, 0, sizeof ff12_bt_nb);
}
