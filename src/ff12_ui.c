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
#include "ff12_defaults.h"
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
#include "ff12_prod.h"
int ff12_hud_prog(uint64_t img, uint32_t addr)
{
    if (addr != 0xa10 && addr != 0xd50 && addr != 0x800) return 0;
    /* hudc 2026-11-14: the image hash covers all of VU1 micro memory and changes with the other programs loaded (golden
       13's fight: aaf815da); the UI stage's producer at these entries is the same expander */
    return img == 0xc6c487a7b4dcf4cfull || img == 0x8983eb83972d05c9ull || FF12_PROD_V == PR_UI;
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
/* --uifam3 1 (lboard2 2026-11-16, default 0): the menu overlay's expander kicks known by their PROGRAM, not by the image
   hash. The image hash covers all 16 KB of VU1 micro memory, so it changes whenever any other program left in micro
   memory differs: by 2026-11-16 the main menu / license board image was 950cbc89a09beff3 (host and device menu
   replay), neither --uifam2's 21a536f5 / eef70ba7 / 22fe38ef nor the older 44d07874 / 9c3ea5fb, and the board's 500
   per-tile CLUT loads a vblank were real again. Here a kick belongs to the family when the translated unit running it
   (its id: the hash of the program words it requires) is one of the menu expander's programs at its entries a10 / 800
   / 0 / 18b0 / 8c8, and the kick is not the UI stage's (PR_UI: the battle / field HUD, which --hudfam decides). The
   family path (ff12_gs.c ui_kick) is exact by construction for any packet; this only chooses which packets take it.
   Host FF12_UIFAM3_LOG=1: each new (unit, image, entry, producer) of a kick logged (the first 64). */
#ifndef FF12_DEF_UIFAM3
#define FF12_DEF_UIFAM3 0
#endif
int ff12_uifam3 = FF12_DEF_UIFAM3;
static const uint64_t ui_units3[] = { 0xe7e539383e275ec3ull, 0x70250a650bab062full, 0xc5ddb277332693ceull };   /* @800 a10 8c8 ba0; @0; @18b0 1a20 */
/* --hudfam3 1 (batch 3 H1, default 0; needs --uifam3): the same rule for the UI stage's own kicks (PR_UI: battle / field
   HUD text, gauges, panels) - a kick whose translated unit is one of the HUD expander's programs takes ui_kick (A+D runs
   and vertex runs in one go, CLUT loads owed by name) instead of path1_walk -> vertex_kick -> gpu_draw_. The units are
   the PR_UI ones host FF12_UIFAM3_LOG=1 lists in goldens 13 / 9 / 12 */
int ff12_hudfam3 = FF12_DEF_HUDFAM3;
static const uint64_t hud_units3[] = { 0x2077ea1fb75788c6ull, 0x48660b367f82a314ull, 0x64bb13016891159cull, 0x70250a650bab062full, 0x79467bb47a79cfe4ull, 0x857785301a9d5f5dull, 0x90a123661d5bec72ull, 0xafd75566ee8b1c66ull, 0xe305812b98a6493full, 0xe7e539383e275ec3ull, 0xf76477fcebdeba79ull };
int ff12_ui_family_unit(uint64_t unit, uint64_t img, uint32_t entry)
{
#ifndef HLE_VITA
    static int lg = -1, nl;
    static uint64_t seen[64][3];
    if (lg < 0) { const char *e = getenv("FF12_UIFAM3_LOG"); lg = e ? atoi(e) : 0; }   /* (2: the UI stage's kicks only, by unit) */
    if (lg && nl < 64 && (lg != 2 || FF12_PROD_V == PR_UI)) {
        int k;
        for (k = 0; k < nl && !(seen[k][0] == unit && (lg == 2 || (seen[k][1] == img && seen[k][2] == ((uint64_t)entry << 8 | FF12_PROD_V)))); k++) {}
        if (k == nl) { seen[nl][0] = unit; seen[nl][1] = img; seen[nl][2] = (uint64_t)entry << 8 | FF12_PROD_V; nl++;
            LOG("UIFAM3 f%llu: unit %016llx img %016llx @%x prod %u\n", (unsigned long long)hle_frame, (unsigned long long)unit,
                (unsigned long long)img, entry, (unsigned)FF12_PROD_V); }
    }
#endif
    (void)img; (void)entry;
    if (!unit) return 0;
    if (FF12_PROD_V == PR_UI) {                    /* (--hudfam3, batch 3 H1: the UI stage's HUD expander programs) */
        if (ff12_hudfam3 > 0)
            for (unsigned i = 0; i < sizeof hud_units3 / sizeof hud_units3[0]; i++) if (hud_units3[i] == unit) return 2;   /* (2: ui_kick
                                                      only - the GPU layer sees a plain kick: no --uicull, its bulk path kept) */
        return 0;
    }
    for (unsigned i = 0; i < sizeof ui_units3 / sizeof ui_units3[0]; i++) if (ui_units3[i] == unit) return 1;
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
int ff12_bt_samp;                                  /* (--rtprof 1: sampled, ff12_bt.h) */
volatile uint8_t ff12_bt_sl = BT_N + 1, ff12_bt_scls;
const char *ff12_bt_stage_name(int s)              /* (--rtprof's report) */
{
    static const char *nm[BT_N + 2] = {"head", "rt", "zb", "tex", "state", "be", "mark", "b2fast", "d_entry", "d_scene",
                                       "d_prog", "d_texf", "d_setup", "d_uni", "d_draw", "d_p2", "d_tail", "cal", "texa",
                                       "texrt", "texget", "texp", "d_sc1", "d_sc2", "d_arena", "d_cb", "d_cchar", "d_eb", "d_end",
                                       "d_ret", "d_out", "d_mscomp", "d_mswr", "(flush head)", "(no flush)"};
    return s >= 0 && s < BT_N + 2 ? nm[s] : "?";
}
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
        extern uint64_t tg5_sub[8];               /* (ui6 S0: CP5..6's parts) */
        LOG("BT f%llu cp5-6 parts (us): ctag %llu, ctag loop %llu, pick %llu, cid %llu, pool_find %llu, miss log %llu, flush %llu, pending rect %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)tg5_sub[0], (unsigned long long)tg5_sub[1], (unsigned long long)tg5_sub[2],
            (unsigned long long)tg5_sub[3], (unsigned long long)tg5_sub[4], (unsigned long long)tg5_sub[5], (unsigned long long)tg5_sub[6],
            (unsigned long long)tg5_sub[7]);
        memset(tg5_sub, 0, sizeof tg5_sub);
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
                                   "d_prog", "d_texf", "d_setup", "d_uni", "d_draw", "d_p2", "d_tail", "cal", "texa", "texrt", "texget", "texp", "d_sc1", "d_sc2", "d_arena",
                                   "d_cb", "d_cchar", "d_eb", "d_end", "d_ret", "d_out", "d_mscomp", "d_mswr", "d_tf4", "d_tvm", "d_txs"};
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

#ifndef HLE_VITA
/* host debug FF12_HUDC_STAT=<stages> (hudc 2026-11-14): the UI stage's VIF1 DMA pieces (tags and data blocks) per stage
   call, each hashed; at the stage's end compared with the previous stage call's list (same index / found anywhere), in
   pieces and bytes; summed over <stages> stage calls and logged */
typedef struct { uint64_t h; uint32_t n; uint8_t tag, ref; uint32_t w[4]; uint32_t addr; } hs_ent;
static hs_ent *hs_cur, *hs_prev; static int hs_ncur, hs_nprev, hs_cap, hs_on = -1, hs_in;
static uint64_t hs_acc[16];
static uint64_t kh_cur[4096], kh_prev[4096]; static int kn_cur, kn_prev;
void ff12_hudc_stat_kick(int up, uint32_t qwc);
void ff12_hudc_stat_kick2(uint64_t h, int up, uint32_t qwc)
{
    if (hs_on <= 0 || !hs_in) return;
    int i = kn_cur; if (kn_cur < 4096) kh_cur[kn_cur++] = h;
    if (i < kn_prev && kh_prev[i] == h) { hs_acc[15]++; }
    else for (int j = 0; j < kn_prev; j++) if (kh_prev[j] == h) { hs_acc[15]++; break; }
    ff12_hudc_stat_kick(up, qwc);
}
void ff12_hudc_stat_kick(int up, uint32_t qwc) { if (hs_on > 0 && hs_in) { hs_acc[12]++; hs_acc[13] += (uint64_t)up; hs_acc[14] += qwc; } }
static uint64_t hs_hash(const uint8_t *p, size_t n) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull; return h ^ n; }
void ff12_hudc_stat_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n, int ref)
{
    if (hs_on < 0) { const char *e = getenv("FF12_HUDC_STAT"); hs_on = e ? atoi(e) : 0; }
    if (!hs_on || !hs_in) return;
    if (hs_ncur >= hs_cap) { hs_cap = hs_cap ? hs_cap * 2 : 4096; hs_cur = realloc(hs_cur, hs_cap * sizeof *hs_cur); hs_prev = realloc(hs_prev, hs_cap * sizeof *hs_prev); }
    hs_ent *e = &hs_cur[hs_ncur++];
    e->tag = tag != NULL; e->ref = (uint8_t)ref; e->n = tag ? 1 : n;
    e->h = tag ? hs_hash(tag, 16) : hs_hash(data, 16u * n);
    if (tag) memcpy(e->w, tag, 16); else { memcpy(e->w, data, 16); e->addr = data >= hle_ram && data < hle_ram + hle_ram_end ? (uint32_t)(data - hle_ram) : 0; }
}
static int hs_cmp(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
void ff12_hudc_stat_stage(int end)
{
    if (hs_on < 0) { const char *e = getenv("FF12_HUDC_STAT"); hs_on = e ? atoi(e) : 0; }
    if (!hs_on) return;
    if (!end) { hs_in = 1; hs_ncur = 0; memcpy(kh_prev, kh_cur, sizeof kh_cur); kn_prev = kn_cur; kn_cur = 0; return; }
    hs_in = 0;
    /* 0 stages, 1 tags, 2 data blocks, 3 data qw, 4 ref blocks, 5 ref qw, 6 same-index blocks, 7 same-index qw,
       8 found-anywhere blocks, 9 found-anywhere qw, 10 same-index tags, 11 whole stage identical */
    uint64_t *a = hs_acc; a[0]++;
    uint64_t *ph = malloc((size_t)(hs_nprev + 1) * 8);
    int np = 0; for (int i = 0; i < hs_nprev; i++) if (!hs_prev[i].tag) ph[np++] = hs_prev[i].h;
    qsort(ph, np, 8, hs_cmp);
    int same_all = hs_ncur == hs_nprev;
    for (int i = 0; i < hs_ncur; i++) {
        hs_ent *e = &hs_cur[i]; int si = i < hs_nprev && hs_prev[i].h == e->h && hs_prev[i].tag == e->tag;
        if (!si) same_all = 0;
        if (e->tag) { a[1]++; a[10] += si; continue; }
        a[2]++; a[3] += e->n; if (e->ref) { a[4]++; a[5] += e->n; }
        if (si) { a[6]++; a[7] += e->n; }
        if (np && bsearch(&e->h, ph, np, 8, hs_cmp)) { a[8]++; a[9] += e->n; }
    }
    a[11] += same_all;
    free(ph);
    {   /* FF12_HUDC_DUMP=<frame>: the first stage call at or after it, piece by piece */
        static int dinit; static uint64_t dfrom = ~0ull;
        if (!dinit) { dinit = 1; const char *e = getenv("FF12_HUDC_DUMP"); if (e) dfrom = strtoull(e, NULL, 0); }
        if (hle_frame >= dfrom) {
            dfrom = ~0ull;
            for (int i = 0; i < hs_ncur; i++) {
                hs_ent *e = &hs_cur[i]; int si = i < hs_nprev && hs_prev[i].h == e->h && hs_prev[i].tag == e->tag;
                LOG("HUDCD f%llu %4d %c n %5u ref %d %c %08x %08x %08x %08x @%06x h %016llx\n", (unsigned long long)hle_frame, i,
                    e->tag ? 'T' : 'D', e->n, e->ref, si ? '=' : '*', e->w[0], e->w[1], e->w[2], e->w[3], e->addr, (unsigned long long)e->h);
            }
        }
    }
    hs_ent *t = hs_prev; hs_prev = hs_cur; hs_cur = t; hs_nprev = hs_ncur;
    if (a[0] >= (uint64_t)hs_on) {
        double s = (double)a[0];
        LOG("HUDCSTAT f%llu: per UI stage: tags %.1f (same index %.1f), data blocks %.1f (%.1f qw; REF'd %.1f / %.1f qw); same index as the last stage %.1f (%.1f qw), found in the last stage %.1f (%.1f qw); whole stage identical %llu of %llu; kicks %.1f (uploads %.1f, chunk qw %.1f; chunks found in the last stage %.1f)\n",
            (unsigned long long)hle_frame, a[1] / s, a[10] / s, a[2] / s, a[3] / s, a[4] / s, a[5] / s, a[6] / s, a[7] / s, a[8] / s, a[9] / s,
            (unsigned long long)a[11], (unsigned long long)a[0], a[12] / s, a[13] / s, a[14] / s, a[15] / s);
        memset(hs_acc, 0, sizeof hs_acc);
    }
}
#endif

#ifndef HLE_VITA
/* host debug FF12_UIUP_STAT=<vblanks> (uiup 2026-11-16): the UI stage's pure image-upload chunks (ff12_c_kick) - per
   present: chunks, REF'd bytes, CNT bytes; chunks whose tags AND REF'd bytes equal the last chunk of the same key (ra,
   first BITBLTBUF) - the EE-side elision candidates. FF12_UIUP_DUMP=<frame>: every upload chunk of that vblank */
#include "ff12_prod.h"
typedef struct { uint32_t key_ra; uint64_t key_bb, th, dh; uint64_t last_f; } uu_ent;
static uu_ent uu_tab[512]; static int uu_n;
static uint64_t uu_acc[12], uu_f0;
static long long uu_on = -2, uu_dump = -1;
static uint64_t uu_h(uint64_t h, const uint8_t *p, size_t n) { for (size_t i = 0; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 1099511628211ull; } return h; }
void ff12_uiup_stat(R5900Ctx *c, uint32_t st, uint32_t qwc)
{
    if (uu_on == -2) { const char *e = getenv("FF12_UIUP_STAT"); uu_on = e ? atoll(e) : 0; e = getenv("FF12_UIUP_DUMP"); uu_dump = e ? atoll(e) : -1; uu_f0 = hle_frame; }
    if (uu_on <= 0) return;
    uint32_t ra = (uint32_t)c->r[31].d[0];
    uint64_t th = 1469598103934665603ull, dh = th, bb0 = ~0ull, refb = 0, cntb = 0; int tags = 0, refs = 0;
    int dump = (long long)hle_frame == uu_dump;
    uint64_t bb = 0, rg = 0;
    for (uint32_t q = 0; q < qwc;) {
        uint8_t t[16]; for (int k = 0; k < 16; k++) t[k] = (uint8_t)hle_mem_read(c, st + 16 * q + k, 1);
        th = uu_h(th, t, 16); tags++;
        uint32_t w0, w1; memcpy(&w0, t, 4); memcpy(&w1, t + 4, 4);
        uint32_t id = (w0 >> 28) & 7, n = w0 & 0xFFFFu;
        if (id == 1) {
            for (uint32_t k = 0; k < n; k++) {   /* inline: A+D pairs (data, reg) after a GIF tag */
                uint64_t d = hle_mem_read(c, st + 16 * (q + 1 + k), 8), r = hle_mem_read(c, st + 16 * (q + 1 + k) + 8, 8);
                uint8_t b[16]; memcpy(b, &d, 8); memcpy(b + 8, &r, 8); th = uu_h(th, b, 16);
                if ((r & 0xFF) == 0x50) { bb = d; if (bb0 == ~0ull) bb0 = d; }
                if ((r & 0xFF) == 0x52) rg = d;
            }
            cntb += 16ull * n; q += 1 + n;
        } else {
            uint32_t a = w1 & 0x01FFFFF0u; uint64_t nb = 16ull * n;
            if (a + nb <= hle_ram_end) dh = uu_h(dh, hle_ram + a, nb);
            if (dump) LOG("UIUP f%llu ra %08x ref %08x %6llu B -> dbp %04llx dbw %llu psm %02llx %llux%llu\n", (unsigned long long)hle_frame, ra, a, (unsigned long long)nb,
                          (unsigned long long)((bb >> 32) & 0x3FFF), (unsigned long long)((bb >> 48) & 0x3F), (unsigned long long)((bb >> 56) & 0x3F),
                          (unsigned long long)(rg & 0xFFF), (unsigned long long)((rg >> 32) & 0xFFF));
            refb += nb; refs++; q += 1;
        }
    }
    int k = 0; while (k < uu_n && !(uu_tab[k].key_ra == ra && uu_tab[k].key_bb == bb0)) k++;
    int seen = k < uu_n, same_t = seen && uu_tab[k].th == th, same_d = same_t && uu_tab[k].dh == dh;
    if (!seen && uu_n < 512) { uu_n++; uu_tab[k].key_ra = ra; uu_tab[k].key_bb = bb0; }
    if (k < 512) { uu_tab[k].th = th; uu_tab[k].dh = dh; uu_tab[k].last_f = hle_frame; }
    uu_acc[0]++; uu_acc[1] += (uint64_t)tags; uu_acc[2] += refb; uu_acc[3] += cntb; uu_acc[4] += (uint64_t)refs;
    uu_acc[5] += (uint64_t)same_t; uu_acc[6] += (uint64_t)same_d; if (same_d) uu_acc[7] += refb;
    if (ra == 0x00329f48u) { uu_acc[8]++; uu_acc[9] += (uint64_t)same_d; uu_acc[10] += refb; }
    if (dump) LOG("UIUP f%llu ra %08x chunk qwc %u tags %d refs %d ref %llu B cnt %llu B bb0 %016llx %s\n", (unsigned long long)hle_frame, ra, qwc, tags, refs,
                  (unsigned long long)refb, (unsigned long long)cntb, (unsigned long long)bb0, same_d ? "SAME" : same_t ? "tags-same data-diff" : seen ? "tags-diff" : "new");
    if (hle_frame - uu_f0 >= (uint64_t)uu_on) {
        double p = (double)(hle_frame - uu_f0) / 2.0;
        LOG("UIUPSTAT f%llu per present: upload chunks %.1f (tags %.1f, REFs %.1f, REF'd KB %.1f, CNT KB %.2f); same tags+data as the last of its key %.1f (%.1f KB), same tags only %.1f; fn_00329910 chunks %.1f (same %.1f, KB %.1f); keys %d\n",
            (unsigned long long)hle_frame, uu_acc[0] / p, uu_acc[1] / p, uu_acc[4] / p, uu_acc[2] / 1024.0 / p, uu_acc[3] / 1024.0 / p, uu_acc[6] / p, uu_acc[7] / 1024.0 / p,
            (uu_acc[5] - uu_acc[6]) / p, uu_acc[8] / p, uu_acc[9] / p, uu_acc[10] / 1024.0 / p, uu_n);
        memset(uu_acc, 0, sizeof uu_acc); uu_f0 = hle_frame;
    }
}
#endif
