/* ff12_gs.c - the GS model of the pack's renderer boundary (see ff12_gs.h) and its software rasteriser (host debug
 * view and reference: nearest texel, no fog, no dithering, no anti-aliasing). The swizzle tables are the GS local
 * memory layouts (64-word blocks, 2048-word pages). */
#if !defined(HLE_VITA) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE                                /* (dladdr: the census draw log) */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include "ff12_e4rec.h"
#include "ff12_gs.h"
#include "ff12_hot.h"
#include "hle.h"
#include "ff12_defaults.h"
#include "hle_prof.h"
#include "ff12_gz.h"
#include "ff12_gpu.h"
#include "ff12_intake.h"
#include "ff12_b2.h"
#include "ff12_gsp.h"

/* ------------------------------------------------------------------ batch 1, lane C: the switches (each default 0 =
   today's code; args.txt / host argv --name N, or host env FF12_NAME=N; read once, at the first use)
   --pendix N   C2 pend_add: older pending transfers tested by their pages (only those touching the new one's pages
                are scanned; 2: the old scan, with a LOUD line if it changed one the filter would have skipped)
   --clutrep N  C1 clut_load: the last plain CSM1 load again (same CBP / CPSM / CSA / size, CLUT buffer unchanged,
                its blocks unwritten since) changes nothing: no name, no memo, no compare (2: both, LOUD on mismatch)
   --kickfast N C4 vertex_kick: the context / attribute / XYOFFSET of the last kick kept while no register they come
                from was written (2: both, LOUD on mismatch)
   --gifjt N    C3 the GIF walk's PACKED / REGLIST registers by a jump table, XYZF2 / ST / RGBAQ inline (2: both
                decodes compared, LOUD on mismatch)
   --gfxspin2 N C5 ring 2's consumer (the GS thread) spins N times before it sleeps (0 = unset: 2000, today's);
                ring 1's (the VIF1 thread) is the existing --gfxspin N
   --vifjt N    R2 (ff12_vif1.c) VIF codes by a dispatch table */
int ff12_pendix = -1, ff12_clutrep = -1, ff12_kickfast = -1, ff12_gifjt = -1, ff12_gfxq_spin2 = -1;
/* batch 2 lane G, --keyver N (F7 with C4): reg_write bumps gs_key_ver (ff12_gpu.c's key cache) only when a key register's
   value changes (a UI sprite re-sends TEX0 / CLAMP / ... with the same values); key_of reads only those registers, so the
   cached key is the same. 2: also check mode in ff12_gpu.c's key_cur (each cache hit rebuilt and compared, LOUD) */
int ff12_keyver = -1;
extern int ff12_vifjt;
/* ------------------------------------------------------------------ batch 3, lane F: the switches (default 0; set as
   batch 1 lane C's: args.txt / host argv --name N, or FF12_NAME=N)
   --capborrow N F1 trx_data: a transfer whose data all come in one call, and that is skipped (--upskip) or taken now
                 (not pending, not --b2tex), is read from the caller's bytes (cap_bp), not copied into cap first
   --usk1chk N   F2 usk_finish: the second ff12_gpu_upskip_ok is left out when nothing GS-side ran since the TRXDIR's
                 (complete) check - the invariant list is at usk_finish; 2: both, LOUD on a disagreement
   --sighash N   F3 sig_ver: bit 0, a by-reference pending transfer whose cached copy (TmBuf, pinned) and offset are the
                 last compared ones' has their bytes: no compare (exact); bit 1 (2), a pending transfer whose producer hash
                 (--intake) is the last compared one's: no compare (the --upskip assumption: a 64-bit hash)
   --pendslab N  F4 pend_add / pend_remove: Pend objects and their page / node arrays from free lists, not malloc / free
   --owebits N   F5 ui_owe_hit: the last answer kept while FRAME / ZBUF of the context and the owed loads are unchanged
   --tmsegs N    F6 (ff12_intake.c) the IMAGE runs a GIF call may pass by reference: N (max 256) instead of 64
   --tmpart N    F6b (ff12_intake.c) an IMAGE run that goes on past its transfer's last byte (FF12's menu uploads: the
                 run is longer than the transfer) passes the transfer's part by reference when it equals the cached
                 copy (a multiple of 16 bytes), the rest of the run as before: the GS side's GIF stream is the same
                 bytes in the same order, in one more piece; such a transfer is then captured by reference (pending:
                 no copy into a capture buffer, no ring copy)
   --b3fwin F[:N] P4 (debug) lane F's counters over frames F .. F+N (N default 140): B3FWIN lines at the end */
/* batch 4 lane M, --clutfast2 1 (M8): clut_load's three cuts - a changing load with a queued batch flushes first and patches the
   buffer in place (no 4-5 KB stack copies; the old path stays when --gpureint holds entries, gcl_to_cpu writes the buffer),
   the --gpureint "gold" test is one range call, the 600-frame report tests use a stored window instead of a 64-bit divide */
int ff12_clutfast2 = -1;
int ff12_capborrow = -1, ff12_usk1chk = -1, ff12_sighash = -1, ff12_pendslab = -1, ff12_owebits = -1;
extern int ff12_tmsegs, ff12_tmpart;               /* (ff12_intake.c) */
long long ff12_b3fwin = -1, ff12_b3fwin_n = 140;
uint64_t ff12_b3c[B3C_N];
static void b3f_tick_(void)                        /* (--b3fwin: the window's start and end, at a TRXDIR) */
{
    static uint64_t snap[B3C_N];
    static int st;                                 /* 0 before, 1 in, 2 done */
    if (st == 0 && (long long)hle_frame >= ff12_b3fwin) { memcpy(snap, ff12_b3c, sizeof snap); st = 1; return; }
    if (st != 1 || (long long)hle_frame < ff12_b3fwin + ff12_b3fwin_n) return;
    st = 2;
    uint64_t d[B3C_N];
    for (int i = 0; i < B3C_N; i++) d[i] = ff12_b3c[i] - snap[i];
    double nv = (double)ff12_b3fwin_n;
#define KB(i) (double)d[i] / 1024.0 / nv
    LOG("B3FWIN f%lld-%lld (per vblank): TRXDIR %.1f; captures (n, KB): ref %.1f %.1f, copied whole: skipped %.1f %.1f, "
        "taken now %.1f %.1f, pending %.1f %.1f, b2tex %.1f %.1f; in pieces %.1f %.1f; borrowed (F1) %.1f %.1f\n",
        ff12_b3fwin, ff12_b3fwin + ff12_b3fwin_n, d[B3C_TRX] / nv, d[B3C_CAP_REF] / nv, KB(B3C_CAP_REF_B), d[B3C_CAP_USK] / nv,
        KB(B3C_CAP_USK_B), d[B3C_CAP_NOW] / nv, KB(B3C_CAP_NOW_B), d[B3C_CAP_DEF] / nv, KB(B3C_CAP_DEF_B), d[B3C_CAP_B2T] / nv,
        KB(B3C_CAP_B2T_B), d[B3C_CAP_PCS] / nv, KB(B3C_CAP_PCS_B), d[B3C_CAP_BOR] / nv, KB(B3C_CAP_BOR_B));
    LOG("B3FWIN IMAGE runs (VIF1 side; n, KB): by reference %.1f %.1f, asked / none %.1f %.1f, small %.1f %.1f, segments full "
        "%.1f %.1f, not asked (off) %.1f %.1f\n", d[B3C_ASK_GOT] / nv, KB(B3C_ASK_GOT_B), d[B3C_ASK_NO] / nv, KB(B3C_ASK_NO_B),
        d[B3C_ASK_SMALL] / nv, KB(B3C_ASK_SMALL_B), d[B3C_ASK_FULL] / nv, KB(B3C_ASK_FULL_B), d[B3C_ASK_OFF] / nv,
        KB(B3C_ASK_OFF_B));
    LOG("B3FWIN IMAGE runs asked / none by why (n, KB): no transfer on %.1f %.1f, no equal copy %.1f %.1f, differs %.1f %.1f, "
        "not all of the rest %.1f %.1f, backed off %.1f %.1f\n", d[B3C_NO_OFF] / nv, KB(B3C_NO_OFF_B), d[B3C_NO_NOE] / nv,
        KB(B3C_NO_NOE_B), d[B3C_NO_DIFF] / nv, KB(B3C_NO_DIFF_B), d[B3C_NO_PART] / nv, KB(B3C_NO_PART_B),
        d[B3C_NO_BOFF] / nv, KB(B3C_NO_BOFF_B));
    LOG("B3FWIN sig_ver (n, KB): same transfer %.1f; compared equal %.1f %.1f, differ %.1f %.1f, new %.1f %.1f; of the "
        "compares by reference %.1f %.1f; left out (F3) %.1f %.1f; gs_sig_cmp_bytes KB %.1f\n", d[B3C_SIG_HIT] / nv,
        d[B3C_SIG_EQ] / nv, KB(B3C_SIG_EQ_B), d[B3C_SIG_DIF] / nv, KB(B3C_SIG_DIF_B), d[B3C_SIG_NEW] / nv, KB(B3C_SIG_NEW_B),
        d[B3C_SIG_REF] / nv, KB(B3C_SIG_REF_B), d[B3C_SIG_PTR] / nv, KB(B3C_SIG_PTR_B),
        (double)(d[B3C_SIG_EQ_B] + d[B3C_SIG_DIF_B]) / 1024.0 / nv);
    LOG("B3FWIN upskip ends %.1f, nothing ran since the check %.1f, one check (F2) %.1f, disagreements (2) %llu; pend_add "
        "%.1f, pend_remove %.1f, slab (F4) %.1f; ui_owe_hit %.1f, kept (F5) %.1f\n", d[B3C_USK_FIN] / nv, d[B3C_USK_INV] / nv,
        d[B3C_USK_ONE] / nv, (unsigned long long)d[B3C_USK_BAD], d[B3C_PEND_ADD] / nv, d[B3C_PEND_REM] / nv,
        d[B3C_PEND_SLAB] / nv, d[B3C_OWE_CALL] / nv, d[B3C_OWE_MEMO] / nv);
#undef KB
}
#define B3F_TICK() do { if (__builtin_expect(ff12_b3fwin >= 0, 0)) b3f_tick_(); } while (0)
#ifdef HLE_VITA
#define B1C_D(n) FF12_DEF_##n
#else
#define B1C_D(n) 0
#endif
/* batch 11 PK (lane PK, b11pk): --p1cbulk N (default 0; see path1_kick_c): bit 16 the P1C census (PK0, debug) */
int ff12_p1cbulk = -1;
int ff12_fxbox = -1;                               /* batch 11 EB (b11eb): --fxbox N (ff12_e4rec.h) */
uint64_t ff12_fxbox_gs[4];
static const struct { const char *name, *env; int *v; int def; } b1c_sw[] = {
    {"--pendix", "FF12_PENDIX", &ff12_pendix, B1C_D(PENDIX)},     {"--clutrep", "FF12_CLUTREP", &ff12_clutrep, B1C_D(CLUTREP)},
    {"--kickfast", "FF12_KICKFAST", &ff12_kickfast, 0}, {"--gifjt", "FF12_GIFJT", &ff12_gifjt, B1C_D(GIFJT)},
    {"--gfxspin2", "FF12_GFXSPIN2", &ff12_gfxq_spin2, 0}, {"--vifjt", "FF12_VIFJT", &ff12_vifjt, B1C_D(VIFJT)},
    {"--keyver", "FF12_KEYVER", &ff12_keyver, B1C_D(KEYVER)},
    {"--capborrow", "FF12_CAPBORROW", &ff12_capborrow, 0}, {"--usk1chk", "FF12_USK1CHK", &ff12_usk1chk, B1C_D(USK1CHK)},
    {"--sighash", "FF12_SIGHASH", &ff12_sighash, B1C_D(SIGHASH)},       {"--pendslab", "FF12_PENDSLAB", &ff12_pendslab, B1C_D(PENDSLAB)},
    {"--clutfast2", "FF12_CLUTFAST2", &ff12_clutfast2, B1C_D(CLUTFAST2)},
    {"--owebits", "FF12_OWEBITS", &ff12_owebits, 0},       {"--tmsegs", "FF12_TMSEGS", &ff12_tmsegs, 0},
    {"--tmpart", "FF12_TMPART", &ff12_tmpart, B1C_D(TMPART)},
    {"--p1cbulk", "FF12_P1CBULK", &ff12_p1cbulk, B1C_D(P1CBULK)},
    {"--fxbox", "FF12_FXBOX", &ff12_fxbox, 0},
};
int ff12_b1c_arg(const char *a, const char *v)
{
    if (!strcmp(a, "--b3fwin")) {
        const char *c = strchr(v, ':');
        ff12_b3fwin = atoll(v);
        if (c) ff12_b3fwin_n = atoll(c + 1);
        return 1;
    }
    for (size_t k = 0; k < sizeof b1c_sw / sizeof b1c_sw[0]; k++)
        if (!strcmp(a, b1c_sw[k].name)) { *b1c_sw[k].v = atoi(v); return 1; }
    return 0;
}
static int gjt_cur;                                /* (--gifjt: the walks take gjt_run now) */
#ifndef HLE_VITA
static int gjt_rec;                                /* (--gifjt 2, host: record mode - draws, CLUT loads, transfers hashed) */
static uint64_t gjt_h;
static inline void gjt_mix(uint64_t v) { gjt_h = (gjt_h ^ v) * 0x100000001B3ull; gjt_h ^= gjt_h >> 29; }
#define GJT_REC() gjt_rec
#else
#define GJT_REC() 0
static inline void gjt_mix(uint64_t v) { (void)v; }
#endif
static int b1c_done;
void ff12_b1c_resolve(void)                        /* (first use: env for the unset ones, then 0; one CONFIG line) */
{
    if (b1c_done) return;
    b1c_done = 1;
    for (size_t k = 0; k < sizeof b1c_sw / sizeof b1c_sw[0]; k++)
        if (*b1c_sw[k].v < 0) { const char *e = getenv(b1c_sw[k].env); *b1c_sw[k].v = e ? atoi(e) : b1c_sw[k].def; }
    gjt_cur = ff12_gifjt > 0;
    LOG("CONFIG: b1c pendix=%d clutrep=%d kickfast=%d gifjt=%d gfxspin2=%d vifjt=%d keyver=%d\n", ff12_pendix, ff12_clutrep,
        ff12_kickfast, ff12_gifjt, ff12_gfxq_spin2, ff12_vifjt, ff12_keyver);
    if (ff12_tmsegs > 256) ff12_tmsegs = 256;
    LOG("CONFIG: b3f capborrow=%d usk1chk=%d sighash=%d pendslab=%d owebits=%d tmsegs=%d tmpart=%d b3fwin=%lld:%lld\n",
        ff12_capborrow, ff12_usk1chk, ff12_sighash, ff12_pendslab, ff12_owebits, ff12_tmsegs, ff12_tmpart, ff12_b3fwin,
        ff12_b3fwin_n);
}
#define B1C() (b1c_done || (ff12_b1c_resolve(), 1))

uint32_t *gs_mem;
GsRegs gs_regs;
uint32_t gs_clut[256];
uint8_t gs_clut16[256];
/* the CLUT entry of a 4-bit texture's index 0: TEX0.CSA * 16 (texel_conv, gs_clut_rgba: the caller sets it) */
int gs_clut_off;
uint64_t gs_stats[16];
uint64_t gs_fbp_pixels[512], gs_reject[8];        /* debug: pixels per FRAME page, rejects by cause */
/* debug: pixels by the VU1 program that drew them (ff12_vif1.c sets ff12_cur_prog; 0 = PATH2/3) */
uint64_t ff12_cur_prog;
uint32_t ff12_cur_entry;                           /* (host, FF12_B1*: its MSCAL address) */
/* ------------------------------------------------------------------ draw log (host debug, census branch)
   FF12_DRAWLOG=<file>:<first frame>:<frames>: every GS primitive (gs_draw / gs_native_tris runs) and transfer start in
   that window, consecutive ones with the same state merged into one line, with the GS state, box, z / alpha ranges, the
   first primitive's vertices and the guest call stack at the time (host backtrace of the translated code: the EE
   function that built / kicked the packet). Lines: "K<n> <stack>" once per stack, "D ..." draws, "X ..." transfers. */
#ifndef HLE_VITA
#include <execinfo.h>
#include <dlfcn.h>
static FILE *dl_f;
const char *ff12_gsp_tag_name(uint16_t tag, char *b, size_t n);
static long long dl_a = -1, dl_b;
static int dl_init, dl_spr;                        /* dl_spr (4th field 1): PATH2 sprites one line each */
static int dl_on(void)
{
    if (!dl_init) {
        dl_init = 1;
        const char *e = getenv("FF12_DRAWLOG");
        char fn[512];
        long long a, b;
        int sp = 0;
        if (e && sscanf(e, "%511[^:]:%lld:%lld:%d", fn, &a, &b, &sp) >= 3) { dl_f = fopen(fn, "w"); dl_a = a; dl_b = a + b; dl_spr = sp; }
    }
    return dl_f && (long long)hle_frame >= dl_a && (long long)hle_frame < dl_b;
}
static struct { void *ra; const char *nm; } dl_nc[8192];
static const char *dl_name(void *ra)
{
    uint32_t h = (uint32_t)(((uintptr_t)ra >> 2) * 2654435761u) & 8191;
    for (int k = 0; k < 8192; k++) {
        uint32_t s = (h + k) & 8191;
        if (dl_nc[s].ra == ra) return dl_nc[s].nm;
        if (!dl_nc[s].ra) {
            Dl_info di;
            const char *nm = "";
            if (dladdr(ra, &di) && di.dli_sname) nm = strdup(di.dli_sname);
            dl_nc[s].ra = ra; dl_nc[s].nm = nm;
            return nm;
        }
    }
    return "";
}
#define DL_NSIG 4096
static uint64_t dl_sh[DL_NSIG];
static int dl_nsig = 1;
static int dl_sig(void)
{
    void *fr[64];
    int n = backtrace(fr, 64);
    char buf[640];
    int o = 0, g = 0;
    buf[0] = 0;
    for (int i = 1; i < n && g < 10; i++) {
        const char *nm = dl_name(fr[i]);
        const char *f = strstr(nm, "fn_");
        if (!f) continue;
        o += snprintf(buf + o, sizeof buf - o, "%s%s", g ? "<" : "", f + 3);
        g++;
        if (o > 600) break;
    }
    uint64_t h = 0xCBF29CE484222325ull;
    for (int i = 0; buf[i]; i++) h = (h ^ (uint8_t)buf[i]) * 0x100000001B3ull;
    for (int i = 1; i < dl_nsig; i++) if (dl_sh[i] == h) return i;
    if (dl_nsig == DL_NSIG) return 0;
    dl_sh[dl_nsig] = h;
    fprintf(dl_f, "K%d %s\n", dl_nsig, buf);
    return dl_nsig++;
}
static struct {
    int on, sig, ctxt;
    uint16_t tag;
    uint32_t prim;
    uint64_t prog, frame, zbuf, test, alpha, tex0, fba, clamp, tex1, frm;
    long long n, nv;
    int x0, y0, x1, y1, a0, a1;
    uint32_t z0, z1;
    char first[400];
} dl;
static void dl_flush(void)
{
    if (!dl.on) return;
    fprintf(dl_f, "D f%lld K%d n%lld v%lld prim %03x c%d prog %llx FRAME %llx ZBUF %llx TEST %llx ALPHA %llx FBA %llx TEX0 %llx "
            "TEX1 %llx CLAMP %llx | box %d,%d-%d,%d z %x-%x a %d-%d | %s\n", dl.frm, dl.sig, dl.n, dl.nv, dl.prim, dl.ctxt,
            (unsigned long long)dl.prog, (unsigned long long)dl.frame, (unsigned long long)dl.zbuf,
            (unsigned long long)dl.test, (unsigned long long)dl.alpha, (unsigned long long)dl.fba,
            (unsigned long long)dl.tex0, (unsigned long long)dl.tex1, (unsigned long long)dl.clamp, dl.x0 >> 4,
            dl.y0 >> 4, (dl.x1 + 15) >> 4, (dl.y1 + 15) >> 4, dl.z0, dl.z1, dl.a0, dl.a1, dl.first);
    if (ff12_gsp_on) { char nb[128]; fprintf(dl_f, "S %s\n", ff12_gsp_tag_name(dl.tag, nb, sizeof nb)); }
    dl.on = 0;
}
/* FF12_DRAWLOG_MEM=<hex addr>:<bytes>,...: those guest RAM ranges printed once per frame in the window ("M" lines) */
static void dl_mem(void)
{
    static long long last = -1;
    if ((long long)hle_frame == last) return;
    last = (long long)hle_frame;
    const char *e = getenv("FF12_DRAWLOG_MEM");
    while (e && *e) {
        unsigned a = 0, n = 0;
        if (sscanf(e, "%x:%u", &a, &n) != 2) break;
        fprintf(dl_f, "M f%lld %08x:", last, a);
        for (unsigned k = 0; k + 4 <= n && a + k + 4 <= HLE_RAM_SIZE; k += 4) {
            uint32_t w; float f;
            memcpy(&w, hle_ram + a + k, 4); memcpy(&f, &w, 4);
            fprintf(dl_f, " %08x(%g)", w, (double)f);
        }
        fputc('\n', dl_f);
        e = strchr(e, ',');
        if (e) e++;
    }
}
/* FF12_POKE=<hex addr>:<hex word>: that guest word forced at every GS draw (an A/B switch for an engine flag, e.g. the
   DOF struct's disable word) */
static void dl_poke(void)
{
    static int init;
    static unsigned a, w;
    if (!init) { init = 1; const char *e = getenv("FF12_POKE"); if (!e || sscanf(e, "%x:%x", &a, &w) != 2) a = 0; }
    if (a && a + 4 <= HLE_RAM_SIZE) memcpy(hle_ram + a, &w, 4);
}
static void dl_draw(uint32_t prim, int ctxt, const GsVertex *v, int nv, int nprim)
{
    if (!dl_on()) { if (dl.on) dl_flush(); return; }
    dl_mem();
    int sig = dl_sig();
    const GsRegs *r = &gs_regs;
    uint64_t te = (prim & 0x10) ? r->tex0[ctxt] : 0;
    if (dl.on && (dl.sig != sig || dl.prim != prim || dl.ctxt != ctxt || dl.prog != ff12_cur_prog ||
                  dl.frame != r->frame[ctxt] || dl.zbuf != r->zbuf[ctxt] || dl.test != r->test[ctxt] ||
                  dl.alpha != r->alpha[ctxt] || dl.tex0 != te || dl.fba != r->fba[ctxt] || dl.frm != (long long)hle_frame || dl.tag != ff12_gsp_tag ||
                  (dl_spr && (prim & 7) == 6 && ff12_cur_prog == 2)))
        dl_flush();
    if (!dl.on) {
        memset(&dl, 0, sizeof dl);
        dl.on = 1; dl.sig = sig; dl.prim = prim; dl.ctxt = ctxt; dl.prog = ff12_cur_prog; dl.frame = r->frame[ctxt];
        dl.zbuf = r->zbuf[ctxt]; dl.test = r->test[ctxt]; dl.alpha = r->alpha[ctxt]; dl.tex0 = te; dl.fba = r->fba[ctxt];
        dl.clamp = r->clamp[ctxt]; dl.tex1 = r->tex1[ctxt]; dl.frm = (long long)hle_frame; dl.tag = ff12_gsp_tag;
        dl.x0 = dl.y0 = 1 << 30; dl.x1 = dl.y1 = -(1 << 30); dl.z0 = 0xFFFFFFFFu; dl.a0 = 999; dl.a1 = -1;
        int o = 0;
        for (int i = 0; i < nv && i < 3; i++)
            o += snprintf(dl.first + o, sizeof dl.first - o, "(%.1f,%.1f z%x rgba %d %d %d %d uv %.1f,%.1f st %g,%g q %g) ",
                          v[i].x / 16.0, v[i].y / 16.0, v[i].z, v[i].r, v[i].g, v[i].b, v[i].a, v[i].u / 16.0,
                          v[i].v / 16.0, (double)v[i].s, (double)v[i].t, (double)v[i].q);
    }
    dl.n += nprim; dl.nv += nv;
    for (int i = 0; i < nv; i++) {
        if (v[i].x < dl.x0) dl.x0 = v[i].x;
        if (v[i].x > dl.x1) dl.x1 = v[i].x;
        if (v[i].y < dl.y0) dl.y0 = v[i].y;
        if (v[i].y > dl.y1) dl.y1 = v[i].y;
        if (v[i].z < dl.z0) dl.z0 = v[i].z;
        if (v[i].z > dl.z1) dl.z1 = v[i].z;
        if (v[i].a < dl.a0) dl.a0 = v[i].a;
        if (v[i].a > dl.a1) dl.a1 = v[i].a;
    }
}
/* a TEX0 write with CLD != 0 (a CLUT load request): "C" line with TEX0 and the source */
static void dl_clut(uint64_t v)
{
    if (!((v >> 61) & 7) || !dl_on()) return;
    dl_flush();
    int sig = dl_sig();
    char nb[128];
    fprintf(dl_f, "C f%lld K%d TEX0 %llx CBP %04llx CPSM %llx CSM %llu CSA %llu CLD %llu | %s\n", (long long)hle_frame, sig,
            (unsigned long long)v, (unsigned long long)((v >> 37) & 0x3FFF), (unsigned long long)((v >> 51) & 15),
            (unsigned long long)((v >> 55) & 1), (unsigned long long)((v >> 56) & 31), (unsigned long long)((v >> 61) & 7),
            ff12_gsp_on ? ff12_gsp_tag_name(ff12_gsp_tag, nb, sizeof nb) : "-");
}
static void dl_trx(void)
{
    if (!dl_on()) return;
    dl_flush();
    int sig = dl_sig();
    const GsRegs *r = &gs_regs;
    fprintf(dl_f, "X f%lld K%d dir %llu BITBLTBUF %llx TRXPOS %llx TRXREG %llx prog %llx\n", (long long)hle_frame, sig,
            (unsigned long long)(r->trxdir & 3), (unsigned long long)r->bitbltbuf, (unsigned long long)r->trxpos,
            (unsigned long long)r->trxreg, (unsigned long long)ff12_cur_prog);
    if (ff12_gsp_on) { char nb[128]; fprintf(dl_f, "S %s\n", ff12_gsp_tag_name(ff12_gsp_tag, nb, sizeof nb)); }
}
#else
#define dl_draw(p, c, v, n, np) ((void)0)
#define dl_on() 0
#define dl_trx() ((void)0)
#define dl_clut(v) ((void)0)
#define dl_poke() ((void)0)
#endif
static int seq_off;                                /* FF12_SEQTRACE not set (known after ff12_seq's first call) */
FF12_HOT int ff12_seq(void)
{
    static long long f = -2;
    static int n;
    if (f == -2) {
        const char *e = getenv("FF12_SEQTRACE");
        f = e ? atoll(e) : -1;
        LOG("SEQ trace frame %lld\n", f);
        seq_off = f < 0;
    }
    return f >= 0 && (long long)hle_frame >= f && n++ < 3000;
}
#define SEQ() (!seq_off && ff12_seq())            /* (no call once known off: ff12_seq is then 0 with no side effect) */
static struct { uint64_t prog, drawn, zrej, prims; uint32_t zmin, zmax, zbmin, zbmax; uint64_t test, zbuf, frame, tex0, vsum, tsum, osum, nt; } pst[64];
static int npst;
static int pst_slot(void)
{
    for (int k = 0; k < npst; k++) if (pst[k].prog == ff12_cur_prog) return k;
    if (npst == 64) return 63;
    pst[npst].prog = ff12_cur_prog;
    pst[npst].zmin = pst[npst].zbmin = 0xFFFFFFFFu;
    return npst++;
}
void ff12_prog_stats_dump(void)
{
    for (int k = 0; k < npst; k++)
        LOG("  prog %016llx: prims %llu drawn %llu zrej %llu vrgb %llu tex %llu out %llu TEX0 %llx | z %08x..%08x zbuf %08x..%08x TEST %llx ZBUF %llx FRAME %llx\n",
            (unsigned long long)pst[k].prog, (unsigned long long)pst[k].prims, (unsigned long long)pst[k].drawn,
            (unsigned long long)pst[k].zrej, (unsigned long long)(pst[k].nt ? pst[k].vsum / pst[k].nt : 0),
            (unsigned long long)(pst[k].nt ? pst[k].tsum / pst[k].nt : 0),
            (unsigned long long)(pst[k].drawn ? pst[k].osum / pst[k].drawn : 0), (unsigned long long)pst[k].tex0,
            pst[k].zmin, pst[k].zmax, pst[k].zbmin, pst[k].zbmax,
            (unsigned long long)pst[k].test, (unsigned long long)pst[k].zbuf, (unsigned long long)pst[k].frame);
    npst = 0;
}
int gs_raster = 1;                                 /* 0: primitives are counted, not drawn (host speed) */

/* ------------------------------------------------------------------ swizzle tables */
static const uint8_t bt32[4][8] = {{0, 1, 4, 5, 16, 17, 20, 21}, {2, 3, 6, 7, 18, 19, 22, 23},
                                   {8, 9, 12, 13, 24, 25, 28, 29}, {10, 11, 14, 15, 26, 27, 30, 31}};
static const uint8_t ct32[8][8] = {{0, 1, 4, 5, 8, 9, 12, 13}, {2, 3, 6, 7, 10, 11, 14, 15},
                                   {16, 17, 20, 21, 24, 25, 28, 29}, {18, 19, 22, 23, 26, 27, 30, 31},
                                   {32, 33, 36, 37, 40, 41, 44, 45}, {34, 35, 38, 39, 42, 43, 46, 47},
                                   {48, 49, 52, 53, 56, 57, 60, 61}, {50, 51, 54, 55, 58, 59, 62, 63}};
static const uint8_t bt16[8][4] = {{0, 2, 8, 10}, {1, 3, 9, 11}, {4, 6, 12, 14}, {5, 7, 13, 15},
                                   {16, 18, 24, 26}, {17, 19, 25, 27}, {20, 22, 28, 30}, {21, 23, 29, 31}};
static const uint8_t bt16s[8][4] = {{0, 2, 16, 18}, {1, 3, 17, 19}, {8, 10, 24, 26}, {9, 11, 25, 27},
                                    {4, 6, 20, 22}, {5, 7, 21, 23}, {12, 14, 28, 30}, {13, 15, 29, 31}};
static const uint8_t ct16[8][16] = {
    {0, 2, 8, 10, 16, 18, 24, 26, 1, 3, 9, 11, 17, 19, 25, 27},
    {4, 6, 12, 14, 20, 22, 28, 30, 5, 7, 13, 15, 21, 23, 29, 31},
    {32, 34, 40, 42, 48, 50, 56, 58, 33, 35, 41, 43, 49, 51, 57, 59},
    {36, 38, 44, 46, 52, 54, 60, 62, 37, 39, 45, 47, 53, 55, 61, 63},
    {64, 66, 72, 74, 80, 82, 88, 90, 65, 67, 73, 75, 81, 83, 89, 91},
    {68, 70, 76, 78, 84, 86, 92, 94, 69, 71, 77, 79, 85, 87, 93, 95},
    {96, 98, 104, 106, 112, 114, 120, 122, 97, 99, 105, 107, 113, 115, 121, 123},
    {100, 102, 108, 110, 116, 118, 124, 126, 101, 103, 109, 111, 117, 119, 125, 127}};
static const uint8_t ct8[16][16] = {
    {0, 4, 16, 20, 32, 36, 48, 52, 2, 6, 18, 22, 34, 38, 50, 54},
    {8, 12, 24, 28, 40, 44, 56, 60, 10, 14, 26, 30, 42, 46, 58, 62},
    {33, 37, 49, 53, 1, 5, 17, 21, 35, 39, 51, 55, 3, 7, 19, 23},
    {41, 45, 57, 61, 9, 13, 25, 29, 43, 47, 59, 63, 11, 15, 27, 31},
    {96, 100, 112, 116, 64, 68, 80, 84, 98, 102, 114, 118, 66, 70, 82, 86},
    {104, 108, 120, 124, 72, 76, 88, 92, 106, 110, 122, 126, 74, 78, 90, 94},
    {65, 69, 81, 85, 97, 101, 113, 117, 67, 71, 83, 87, 99, 103, 115, 119},
    {73, 77, 89, 93, 105, 109, 121, 125, 75, 79, 91, 95, 107, 111, 123, 127},
    {128, 132, 144, 148, 160, 164, 176, 180, 130, 134, 146, 150, 162, 166, 178, 182},
    {136, 140, 152, 156, 168, 172, 184, 188, 138, 142, 154, 158, 170, 174, 186, 190},
    {161, 165, 177, 181, 129, 133, 145, 149, 163, 167, 179, 183, 131, 135, 147, 151},
    {169, 173, 185, 189, 137, 141, 153, 157, 171, 175, 187, 191, 139, 143, 155, 159},
    {224, 228, 240, 244, 192, 196, 208, 212, 226, 230, 242, 246, 194, 198, 210, 214},
    {232, 236, 248, 252, 200, 204, 216, 220, 234, 238, 250, 254, 202, 206, 218, 222},
    {193, 197, 209, 213, 225, 229, 241, 245, 195, 199, 211, 215, 227, 231, 243, 247},
    {201, 205, 217, 221, 233, 237, 249, 253, 203, 207, 219, 223, 235, 239, 251, 255}};
static const uint16_t ct4h[8][32] = {        /* rows 0..7; rows 8..15 are these + 256 */
    {0, 8, 32, 40, 64, 72, 96, 104, 2, 10, 34, 42, 66, 74, 98, 106, 4, 12, 36, 44, 68, 76, 100, 108, 6, 14, 38, 46,
     70, 78, 102, 110},
    {16, 24, 48, 56, 80, 88, 112, 120, 18, 26, 50, 58, 82, 90, 114, 122, 20, 28, 52, 60, 84, 92, 116, 124, 22, 30,
     54, 62, 86, 94, 118, 126},
    {65, 73, 97, 105, 1, 9, 33, 41, 67, 75, 99, 107, 3, 11, 35, 43, 69, 77, 101, 109, 5, 13, 37, 45, 71, 79, 103,
     111, 7, 15, 39, 47},
    {81, 89, 113, 121, 17, 25, 49, 57, 83, 91, 115, 123, 19, 27, 51, 59, 85, 93, 117, 125, 21, 29, 53, 61, 87, 95,
     119, 127, 23, 31, 55, 63},
    {192, 200, 224, 232, 128, 136, 160, 168, 194, 202, 226, 234, 130, 138, 162, 170, 196, 204, 228, 236, 132, 140,
     164, 172, 198, 206, 230, 238, 134, 142, 166, 174},
    {208, 216, 240, 248, 144, 152, 176, 184, 210, 218, 242, 250, 146, 154, 178, 186, 212, 220, 244, 252, 148, 156,
     180, 188, 214, 222, 246, 254, 150, 158, 182, 190},
    {129, 137, 161, 169, 193, 201, 225, 233, 131, 139, 163, 171, 195, 203, 227, 235, 133, 141, 165, 173, 197, 205,
     229, 237, 135, 143, 167, 175, 199, 207, 231, 239},
    {145, 153, 177, 185, 209, 217, 241, 249, 147, 155, 179, 187, 211, 219, 243, 251, 149, 157, 181, 189, 213, 221,
     245, 253, 151, 159, 183, 191, 215, 223, 247, 255}};

#define W20(a) ((a) & 0xFFFFFu)
uint32_t gs_addr32(uint32_t bp, uint32_t bw, int x, int y)
{
    uint32_t page = (uint32_t)(y >> 5) * bw + (uint32_t)(x >> 6);
    return W20((bp + page * 32 + bt32[(y >> 3) & 3][(x >> 3) & 7]) * 64 + ct32[y & 7][x & 7]);
}
uint32_t gs_addr16(uint32_t bp, uint32_t bw, int x, int y)
{
    uint32_t page = (uint32_t)(y >> 6) * bw + (uint32_t)(x >> 6);
    return ((bp + page * 32 + bt16[(y >> 3) & 7][(x >> 4) & 3]) * 128 + ct16[y & 7][x & 15]) & 0x1FFFFFu;
}
static uint32_t addr16s(uint32_t bp, uint32_t bw, int x, int y)
{
    uint32_t page = (uint32_t)(y >> 6) * bw + (uint32_t)(x >> 6);
    return ((bp + page * 32 + bt16s[(y >> 3) & 7][(x >> 4) & 3]) * 128 + ct16[y & 7][x & 15]) & 0x1FFFFFu;
}
uint32_t gs_addr8(uint32_t bp, uint32_t bw, int x, int y)
{
    uint32_t pw = bw >> 1 ? bw >> 1 : 1;
    uint32_t page = (uint32_t)(y >> 6) * pw + (uint32_t)(x >> 7);
    return ((bp + page * 32 + bt32[(y >> 4) & 3][(x >> 4) & 7]) * 256 + ct8[y & 15][x & 15]) & 0x3FFFFFu;
}
uint32_t gs_addr4(uint32_t bp, uint32_t bw, int x, int y)
{
    uint32_t pw = bw >> 1 ? bw >> 1 : 1;
    uint32_t page = (uint32_t)(y >> 7) * pw + (uint32_t)(x >> 7);
    return ((bp + page * 32 + bt16[(y >> 4) & 7][(x >> 5) & 3]) * 512 + ct4h[y & 7][x & 31] + ((y & 8) ? 256 : 0))
           & 0x7FFFFFu;
}

/* ------------------------------------------------------------------ pixels by PSM */
enum { CT32 = 0, CT24 = 1, CT16 = 2, CT16S = 10, T8 = 19, T4 = 20, T8H = 27, T4HL = 36, T4HH = 44,
       Z32 = 48, Z24 = 49, Z16 = 50, Z16S = 58 };

static uint32_t rd_pix(int psm, uint32_t bp, uint32_t bw, int x, int y)
{
    uint16_t *h = (uint16_t *)gs_mem;
    uint8_t *b = (uint8_t *)gs_mem;
    switch (psm) {
    case CT32: case Z32: return gs_mem[gs_addr32(bp, bw, x, y)];
    case CT24: case Z24: return gs_mem[gs_addr32(bp, bw, x, y)] & 0xFFFFFFu;
    case CT16: case Z16: return h[gs_addr16(bp, bw, x, y)];
    case CT16S: case Z16S: return h[addr16s(bp, bw, x, y)];
    case T8: return b[gs_addr8(bp, bw, x, y)];
    case T4: { uint32_t a = gs_addr4(bp, bw, x, y); return (b[a >> 1] >> ((a & 1) * 4)) & 15; }
    case T8H: return gs_mem[gs_addr32(bp, bw, x, y)] >> 24;
    case T4HL: return (gs_mem[gs_addr32(bp, bw, x, y)] >> 24) & 15;
    case T4HH: return gs_mem[gs_addr32(bp, bw, x, y)] >> 28;
    default: return 0;
    }
}

static void wr_pix(int psm, uint32_t bp, uint32_t bw, int x, int y, uint32_t v)
{
    uint16_t *h = (uint16_t *)gs_mem;
    uint8_t *b = (uint8_t *)gs_mem;
    uint32_t a;
    switch (psm) {
    case CT32: case Z32: gs_mem[gs_addr32(bp, bw, x, y)] = v; break;
    case CT24: case Z24: a = gs_addr32(bp, bw, x, y); gs_mem[a] = (gs_mem[a] & 0xFF000000u) | (v & 0xFFFFFFu); break;
    case CT16: case Z16: h[gs_addr16(bp, bw, x, y)] = (uint16_t)v; break;
    case CT16S: case Z16S: h[addr16s(bp, bw, x, y)] = (uint16_t)v; break;
    case T8: b[gs_addr8(bp, bw, x, y)] = (uint8_t)v; break;
    case T4: a = gs_addr4(bp, bw, x, y); b[a >> 1] = (uint8_t)((b[a >> 1] & (0xF0 >> ((a & 1) * 4))) |
                                                              ((v & 15) << ((a & 1) * 4))); break;
    case T8H: a = gs_addr32(bp, bw, x, y); gs_mem[a] = (gs_mem[a] & 0x00FFFFFFu) | (v << 24); break;
    case T4HL: a = gs_addr32(bp, bw, x, y); gs_mem[a] = (gs_mem[a] & 0xF0FFFFFFu) | ((v & 15) << 24); break;
    case T4HH: a = gs_addr32(bp, bw, x, y); gs_mem[a] = (gs_mem[a] & 0x0FFFFFFFu) | ((v & 15) << 28); break;
    default: break;
    }
}

/* ------------------------------------------------------------------ --dofrt check (host FF12_DOFRT_CHECK=1)
   With --dofrt the depth of field's downsample is drawn into a private target: GS memory under it (FBP 150, 2a00 ..
   2e00) keeps what it had, where the PS2 would hold the DOF's pixels. The proof that no one sees the difference: the
   nibbles the DOF drew are marked here ("the PS2 holds DOF pixels"), a transfer's destination (taken or skipped by
   --upskip) clears what it covers, and every read of GS memory - a texture a batch samples (its texel rectangle), a
   CLUT load, a copy's or store image's source - that meets a marked nibble is counted, as is a draw onto marked
   pixels (blend or partial cover: counted, never cleared) (DOFCHK lines, the first 30 logged). 0 = exact. One bit
   per nibble of the 4 MB (1 MB, allocated on first use). */
int gs_dofchk = -1;
uint64_t gs_dofchk_live;                           /* marked nibbles now */
uint8_t gs_dofchk_ctaint[256];
int gs_dofchk_ctany;
uint64_t gs_dofchk_st[12];                          /* [0] nibbles marked, [1] reads meeting marked nibbles, [2] those
                                                      nibbles, [3] covering writes, [4] nibbles cleared, [5] draws onto
                                                      marked pixels, [6] reads checked, [7] copies carrying marked
                                                      pixels (their destination marked), [8] CLUT loads of marked
                                                      entries, [9] draws with marked CLUT entries */
static uint8_t *dck_map;
static uint32_t dck_pg[512];                       /* marked nibbles a page (the quick test) */
int gs_dofchk_on(void)
{
    if (gs_dofchk < 0) { const char *e = getenv("FF12_DOFRT_CHECK"); gs_dofchk = e ? atoi(e) : 0; }
    return gs_dofchk > 0;
}
/* the nibbles of pixel (x, y): first nibble address, count (0: no memory) */
static int dck_nib(int psm, uint32_t bp, uint32_t bw, int x, int y, uint32_t *a)
{
    switch (psm) {
    case CT32: case Z32: *a = gs_addr32(bp, bw, x, y) * 8; return 8;
    case CT24: case Z24: *a = gs_addr32(bp, bw, x, y) * 8; return 6;
    case CT16: case Z16: *a = gs_addr16(bp, bw, x, y) * 4; return 4;
    case CT16S: case Z16S: *a = addr16s(bp, bw, x, y) * 4; return 4;
    case T8: *a = gs_addr8(bp, bw, x, y) * 2; return 2;
    case T4: *a = gs_addr4(bp, bw, x, y); return 1;
    case T8H: *a = gs_addr32(bp, bw, x, y) * 8 + 6; return 2;
    case T4HL: *a = gs_addr32(bp, bw, x, y) * 8 + 6; return 1;
    case T4HH: *a = gs_addr32(bp, bw, x, y) * 8 + 7; return 1;
    default: return 0;
    }
}
/* a rectangle meets a page with marked nibbles (pages are 64 x 32 pixels at least: one pixel every 32 x 32, and the
   last row / column) */
static int dck_any(int psm, uint32_t bp, uint32_t bw, int x0, int y0, int w, int h)
{
    if (w > 2048) w = 2048;
    if (h > 2048) h = 2048;
    for (int y = y0;; y += 32) {
        int yy = y < y0 + h - 1 ? y : y0 + h - 1;
        for (int x = x0;; x += 32) {
            int xx = x < x0 + w - 1 ? x : x0 + w - 1;
            uint32_t a;
            if (dck_nib(psm, bp, bw, xx & 2047, yy & 2047, &a) && dck_pg[(a >> 14) & 511]) return 1;
            if (xx == x0 + w - 1) break;
        }
        if (yy == y0 + h - 1) return 0;
    }
}
/* op 0: mark (the PS2 holds DOF pixels there), 1: a covering write (cleared), 2: a read, 3: a draw onto them, 4: a
   test only (not counted); returns the marked nibbles met (ops 1-4) */
uint64_t gs_dofchk_rect(int op, const char *what, uint32_t bp, uint32_t bw, int psm, int x0, int y0, int w, int h)
{
    if (!gs_dofchk_on() || w <= 0 || h <= 0) return 0;
    if (op == 2) gs_dofchk_st[6]++;
    if (op && !gs_dofchk_live) return 0;
    if (!dck_map) { dck_map = calloc(1, (8u << 20) / 8); if (!dck_map) { gs_dofchk = 0; return 0; } }
    if (w > 2048) w = 2048;
    if (h > 2048) h = 2048;
    uint64_t met = 0;
    if (op && !dck_any(psm, bp, bw, x0, y0, w, h)) { if (op == 1) gs_dofchk_st[3]++; return 0; }
    for (int y = y0; y < y0 + h; y++)
        for (int x = x0; x < x0 + w; x++) {
            uint32_t a;
            int n = dck_nib(psm, bp, bw, x & 2047, y & 2047, &a);
            for (int k = 0; k < n; k++) {
                uint32_t b = (a + (uint32_t)k) & ((8u << 20) - 1);
                uint8_t m = (uint8_t)(1u << (b & 7)), *p = &dck_map[b >> 3];
                if (op == 0) { if (!(*p & m)) { *p |= m; gs_dofchk_live++; gs_dofchk_st[0]++; dck_pg[b >> 14]++; } }
                else if (*p & m) {
                    met++;
                    if (op == 1) { *p &= (uint8_t)~m; gs_dofchk_live--; dck_pg[b >> 14]--; }
                }
            }
        }
    if (op == 1) { gs_dofchk_st[3]++; gs_dofchk_st[4] += met; }
    if (op == 4) return met;
    if ((op == 2 || op == 3) && met) {
        gs_dofchk_st[op == 2 ? 1 : 5]++;
        if (op == 2) gs_dofchk_st[2] += met;
        static int lim = 30;
        if (lim > 0) {
            lim--;
            LOG("DOFCHK f%llu: %s %s bp %04x bw %u psm %d rect %d,%d %dx%d meets %llu DOF nibbles (%llu marked now)\n",
                (unsigned long long)hle_frame, op == 2 ? "READ" : "DRAW onto", what, (unsigned)bp, (unsigned)bw, psm, x0,
                y0, w, h, (unsigned long long)met, (unsigned long long)gs_dofchk_live);
        }
    }
    return met;
}
/* a transfer's rectangles (TRXDIR): the source read (dir 1, 2), the destination written (dir 0, 2); the queued batch
   is drawn first when the write meets marked nibbles (it samples memory as it is when drawn) */
static void dck_trx(uint32_t dir, uint64_t bb, uint64_t pos, uint64_t rg)
{
    int w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
    uint32_t sbp = (uint32_t)(bb & 0x3FFF), sbw = (uint32_t)((bb >> 16) & 63);
    int spsm = (int)((bb >> 24) & 63), sx = (int)(pos & 2047), sy = (int)((pos >> 16) & 2047);
    uint32_t dbp = (uint32_t)((bb >> 32) & 0x3FFF), dbw = (uint32_t)((bb >> 48) & 63);
    int dpsm = (int)((bb >> 56) & 63), dx = (int)((pos >> 32) & 2047), dy = (int)((pos >> 48) & 2047);
    if (dir == 1) gs_dofchk_rect(2, "read-back", sbp, sbw, spsm, sx, sy, w, h);
    if ((dir != 0 && dir != 2) || !gs_dofchk_live) return;
    extern void ff12_gpu_flush(void);
    if (ff12_gpu_on) ff12_gpu_flush();
    if (dir == 0) { gs_dofchk_rect(1, "transfer", dbp, dbw, dpsm, dx, dy, w, h); return; }
    /* a copy: the destination holds DOF-derived data where its source pixel did (pixel by pixel, in order), else
       what the PS2 holds too; counted (a read later of the destination counts as a read) */
    if (!dck_map || w <= 0 || h <= 0) return;
    if (!dck_any(spsm, sbp, sbw, sx, sy, w, h) && !dck_any(dpsm, dbp, dbw, dx, dy, w, h)) return;
    uint64_t met = 0;
    for (int y = 0; y < h && y < 2048; y++)
        for (int x = 0; x < w && x < 2048; x++) {
            uint32_t a, b;
            int ns = dck_nib(spsm, sbp, sbw, (sx + x) & 2047, (sy + y) & 2047, &a), any = 0;
            for (int k = 0; k < ns; k++) { uint32_t q = (a + (uint32_t)k) & ((8u << 20) - 1); any |= (dck_map[q >> 3] >> (q & 7)) & 1; }
            int nd = dck_nib(dpsm, dbp, dbw, (dx + x) & 2047, (dy + y) & 2047, &b);
            for (int k = 0; k < nd; k++) {
                uint32_t q = (b + (uint32_t)k) & ((8u << 20) - 1);
                uint8_t m = (uint8_t)(1u << (q & 7)), *p = &dck_map[q >> 3];
                if (any && !(*p & m)) { *p |= m; gs_dofchk_live++; dck_pg[q >> 14]++; }
                else if (!any && (*p & m)) { *p &= (uint8_t)~m; gs_dofchk_live--; dck_pg[q >> 14]--; }
            }
            met += (uint64_t)any;
        }
    if (met) {
        gs_dofchk_st[7]++;
        static int lim = 10;
        if (lim > 0) {
            lim--;
            LOG("DOFCHK f%llu: copy %04x bw %u psm %d (%d,%d) -> %04x bw %u psm %d (%d,%d) %dx%d carries %llu DOF pixels "
                "(the destination marked)\n", (unsigned long long)hle_frame, (unsigned)sbp, (unsigned)sbw, spsm, sx, sy,
                (unsigned)dbp, (unsigned)dbw, dpsm, dx, dy, w, h, (unsigned long long)met);
        }
    }
}

/* for the GPU back-end (ff12_gpu.c) */
uint32_t gs_c16_rgba(uint32_t p, uint64_t ta)
{
    uint32_t a = (p & 0x8000) ? (uint32_t)((ta >> 32) & 255) : (uint32_t)(ta & 255);
    return ((p & 31) << 3) | (((p >> 5) & 31) << 11) | (((p >> 10) & 31) << 19) | (a << 24);
}
/* a texel's raw value -> RGBA8 (CLUT, TEXA as the GS applies them) */
static inline uint32_t texel_conv(int psm, uint32_t c, uint64_t ta)
{
    /* a CLUT entry's format is the load's, not guessed from its value: a CT32 entry 8000xxxx (alpha 0x80, blue 0) is
       a colour of its own (the storybook's dark tones read as 16-bit were lime green) */
    if (psm == T8 || psm == T8H) { c &= 255; return gs_clut16[c] ? gs_c16_rgba(gs_clut[c], ta) : gs_clut[c]; }
    if (psm == T4 || psm == T4HL || psm == T4HH) {
        c = (gs_clut_off + c) & 255;
        return gs_clut16[c] ? gs_c16_rgba(gs_clut[c], ta) : gs_clut[c];
    }
    if (psm == CT16 || psm == CT16S) return gs_c16_rgba(c, ta);
    if (psm == CT24) c = (c & 0xFFFFFFu) | ((uint32_t)(ta & 255) << 24);
    return c;
}
/* a rectangle of a CLUT texture -> its indices, 8 bits each (out[y * stride + x]); block-wise as gs_decode_rgba */
void gs_decode_index(int psm, uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, uint8_t *out, int stride)
{
    uint8_t *b8 = (uint8_t *)gs_mem;
    uint32_t pw = bw >> 1 ? bw >> 1 : 1;
    for (int yy = 0; yy < h; yy++) {
        int y = y0 + yy;
        uint8_t *o = out + (size_t)yy * stride;
        for (int x = x0; x < x0 + w;) {
            int xe;
            if (psm == T8) {
                xe = (x | 15) + 1;
                uint32_t base = (bp + ((uint32_t)(y >> 6) * pw + (uint32_t)(x >> 7)) * 32 + bt32[(y >> 4) & 3][(x >> 4) & 7]) * 256;
                const uint8_t *row = ct8[y & 15];
                for (; x < xe && x < x0 + w; x++) o[x - x0] = b8[(base + row[x & 15]) & 0x3FFFFFu];
            } else if (psm == T4) {
                xe = (x | 31) + 1;
                uint32_t base = (bp + ((uint32_t)(y >> 7) * pw + (uint32_t)(x >> 7)) * 32 + bt16[(y >> 4) & 7][(x >> 5) & 3]) * 512 +
                                ((y & 8) ? 256u : 0u);
                const uint16_t *row = ct4h[y & 7];
                for (; x < xe && x < x0 + w; x++) {
                    uint32_t a = (base + row[x & 31]) & 0x7FFFFFu;
                    o[x - x0] = (uint8_t)((b8[a >> 1] >> ((a & 1) * 4)) & 15);
                }
            } else {                                       /* T8H / T4HL / T4HH: in the top byte of 32-bit pixels */
                xe = (x | 7) + 1;
                uint32_t base = (bp + ((uint32_t)(y >> 5) * bw + (uint32_t)(x >> 6)) * 32 + bt32[(y >> 3) & 3][(x >> 3) & 7]) * 64;
                const uint8_t *row = ct32[y & 7];
                for (; x < xe && x < x0 + w; x++) {
                    uint32_t c = gs_mem[W20(base + row[x & 7])];
                    o[x - x0] = (uint8_t)(psm == T8H ? c >> 24 : psm == T4HL ? (c >> 24) & 15 : c >> 28);
                }
            }
        }
    }
}
/* the CLUT buffer as 256 RGBA8 entries, as a CLUT texture of that format looks them up (TEXA for 16-bit entries) */
void gs_clut_rgba(int psm, uint64_t ta, uint32_t *out)
{
    for (int i = 0; i < 256; i++) out[i] = texel_conv(psm, (uint32_t)i, ta);
}
/* --t4pal16: the first n entries only, the rest 0 */
void gs_clut_rgba_n(int psm, uint64_t ta, uint32_t *out, int n)
{
    for (int i = 0; i < n; i++) out[i] = texel_conv(psm, (uint32_t)i, ta);
    if (n < 256) memset(out + n, 0, (size_t)(256 - n) * sizeof out[0]);
}
/* a rectangle of a texture -> RGBA8 rows (out[y * stride + x]); one block address per run of a block row, as the
   IMAGE upload path */
void gs_decode_rgba(int psm, uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, uint64_t ta, uint32_t *out,
                    int stride)
{
    uint8_t *b8 = (uint8_t *)gs_mem;
    uint16_t *h16 = (uint16_t *)gs_mem;
    uint32_t pw = bw >> 1 ? bw >> 1 : 1;
    for (int yy = 0; yy < h; yy++) {
        int y = y0 + yy;
        uint32_t *o = out + (size_t)yy * stride;
        for (int x = x0; x < x0 + w;) {
            int xe;
            switch (psm) {
            case CT32: case CT24: case Z32: case Z24: case T8H: case T4HL: case T4HH: {
                xe = (x | 7) + 1;
                uint32_t base = (bp + ((uint32_t)(y >> 5) * bw + (uint32_t)(x >> 6)) * 32 + bt32[(y >> 3) & 3][(x >> 3) & 7]) * 64;
                const uint8_t *row = ct32[y & 7];
                for (; x < xe && x < x0 + w; x++) {
                    uint32_t c = gs_mem[W20(base + row[x & 7])];
                    if (psm == T8H) c >>= 24; else if (psm == T4HL) c = (c >> 24) & 15; else if (psm == T4HH) c >>= 28;
                    o[x - x0] = texel_conv(psm, c, ta);
                }
                break;
            }
            case CT16: case Z16: case CT16S: case Z16S: {
                xe = (x | 15) + 1;
                const uint8_t (*bt)[4] = (psm == CT16S || psm == Z16S) ? bt16s : bt16;
                uint32_t base = (bp + ((uint32_t)(y >> 6) * bw + (uint32_t)(x >> 6)) * 32 + bt[(y >> 3) & 7][(x >> 4) & 3]) * 128;
                const uint8_t *row = ct16[y & 7];
                for (; x < xe && x < x0 + w; x++) o[x - x0] = texel_conv(psm, h16[(base + row[x & 15]) & 0x1FFFFFu], ta);
                break;
            }
            case T8: {
                xe = (x | 15) + 1;
                uint32_t base = (bp + ((uint32_t)(y >> 6) * pw + (uint32_t)(x >> 7)) * 32 + bt32[(y >> 4) & 3][(x >> 4) & 7]) * 256;
                const uint8_t *row = ct8[y & 15];
                for (; x < xe && x < x0 + w; x++) o[x - x0] = texel_conv(psm, b8[(base + row[x & 15]) & 0x3FFFFFu], ta);
                break;
            }
            case T4: {
                xe = (x | 31) + 1;
                uint32_t base = (bp + ((uint32_t)(y >> 7) * pw + (uint32_t)(x >> 7)) * 32 + bt16[(y >> 4) & 7][(x >> 5) & 3]) * 512 +
                                ((y & 8) ? 256u : 0u);
                const uint16_t *row = ct4h[y & 7];
                for (; x < xe && x < x0 + w; x++) {
                    uint32_t a = (base + row[x & 31]) & 0x7FFFFFu;
                    o[x - x0] = texel_conv(psm, (b8[a >> 1] >> ((a & 1) * 4)) & 15, ta);
                }
                break;
            }
            default:
                o[x - x0] = 0;
                x++;
                break;
            }
        }
    }
}
uint32_t gs_addr16s(uint32_t bp, uint32_t bw, int x, int y) { return addr16s(bp, bw, x, y); }   /* (ff12_b1.c) */
/* (ff12_gs.h) the read-back's pixels into memory: one block address per 8x8 block, its rows by the column table (the
   64 words of a block are contiguous: W20 wraps at block boundaries only) */
void gs_put_rect32(uint32_t bp, uint32_t bw, int x0, int y0, int w, int h, const uint32_t *px, int stride, uint32_t skip,
                   const uint8_t *amap)
{
    for (int by = 0; by < h; by += 8) {
        int y = y0 + by;
        for (int bx = 0; bx < w; bx += 8) {
            int x = x0 + bx, bn = bt32[(y >> 3) & 3][(x >> 3) & 7];
            if ((skip >> bn) & 1) continue;
            uint32_t *blk = gs_mem + W20((bp + ((uint32_t)(y >> 5) * bw + (uint32_t)(x >> 6)) * 32 + (uint32_t)bn) * 64);
            const uint32_t *s = px + (size_t)by * stride + bx;
            if (amap)                              /* the top byte through amap */
                for (int r = 0; r < 8; r++, s += stride) {
                    const uint8_t *col = ct32[(y + r) & 7];
                    for (int c = 0; c < 8; c++) blk[col[c]] = (s[c] & 0xFFFFFFu) | (uint32_t)amap[s[c] >> 24] << 24;
                }
            else
                for (int r = 0; r < 8; r++, s += stride) {
                    const uint8_t *col = ct32[(y + r) & 7];
                    for (int c = 0; c < 8; c++) blk[col[c]] = s[c];
                }
        }
    }
}
uint32_t gs_rd_pix(int psm, uint32_t bp, uint32_t bw, int x, int y) { return rd_pix(psm, bp, bw, x, y); }
void gs_wr_pix(int psm, uint32_t bp, uint32_t bw, int x, int y, uint32_t v) { wr_pix(psm, bp, bw, x, y, v); }
uint32_t gs_clut_ver;                              /* bumped when the CLUT buffer changes */
/* --clutatlas 2 (lboard): each 16-entry slice of the CLUT buffer named by the load that wrote it (the --clutfast memo
   key of its values - content name, CPSM, size, CSA - mixed with the slice), 0: unnamed (a load without a key, GPU
   entries). Equal names: equal entries and 16-bit flags (the memo already takes its values by that key) */
uint64_t gs_clut_sname[16];

static int psm_bits(int psm)
{
    switch (psm) {
    case CT32: case Z32: return 32;
    case CT24: case Z24: return 24;
    case CT16: case CT16S: case Z16: case Z16S: return 16;
    case T8: case T8H: return 8;
    default: return 4;
    }
}

/* ------------------------------------------------------------------ transfers */
static int trx_x, trx_y, trx_active;
static uint64_t trx_bits;                          /* a partial 24-bit pixel's bits */
static int trx_nbits;

static uint8_t *cap;
static size_t cap_len, cap_n, cap_max;
static uint64_t cap_bb, cap_pos, cap_rg;
static int cap_defer;                              /* this transfer is not swizzled into memory now (pending) */
/* --texmgr 2: the data gs_gif reads are a cached copy's (gs_gif_ref); a transfer whose data all come in one piece from
   it is captured by reference (cap_ref, cap_rp), not copied */
static TmBuf *gif_ref;
static TmBuf *cap_ref;
static const uint8_t *cap_rp;
/* --capborrow (F1): the data of the capture are the caller's bytes (trx_data's p), whole; they are read before that call
   returns (ff12_gpu_image, or usk_finish / usk_abort) - NULL otherwise */
static const uint8_t *cap_bp;
/* --intake: which transfer of which PATH the capture is (TRXDIR writes of PATH2 / PATH3 counted as ff12_intake.c
   counts them), and whether all its data came from that PATH's IMAGE stream */
static int gif_cur_path;                           /* the PATH whose GIF data is being taken (0: none) */
static int trx_feed;                               /* the PATH feeding trx_data now (-1: HWREG) */
static uint32_t trx_ord[4];
static int cap_path, cap_pure;
static uint32_t cap_ord;
int ff12_img_hint_ok;                              /* (ff12_gpu.c) the hash of the data ff12_gpu_image gets */
uint64_t ff12_img_hint;
static void trx_data_mem(const uint8_t *p, uint32_t nbytes);
static void cap_grow(size_t n);
/* --b2tex (below trx_dir0): deferred transfers; the hooks of the GS model's readers and writers of memory */
int gs_b2t_ndef;                                   /* deferred transfers (0: the hooks do nothing) */
static int def_cap;                                /* the transfer being taken now is to be deferred */
int gs_b2t_why;                                    /* who asks (gs_b2t_by: 0 memory reader, 1 transfer / copy, 2 texture
                                                      lookup, 3 CLUT, 4 render target, 5 all (dump, display), 6 cap,
                                                      7 memory read / name) */
void gs_b2t_need(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, int why);
void gs_b2t_need_all(int why);
#define B2T_LIVE() (gs_b2t_ndef | def_cap)

/* ---- lazy uploads (GPU back-end): a host -> local transfer whose data the GPU's textures got directly is kept as it
   came, "pending", instead of being swizzled into GS memory; whatever reads GS memory on the CPU side asks for the
   pages it reads first (gs_mem_need) and the pending transfers are swizzled in then, oldest first. A later transfer
   that covers all of an older one's pages replaces it (FF12 reuses its texture slots every frame). */
#define PEND_PAGES 64
typedef struct {
    uint64_t bb, pos, rg;
    uint8_t *data;
    TmBuf *ref;                                    /* --texmgr 2: data is this copy's (a reference), else malloc'd */
    size_t len;
    uint16_t left[PEND_PAGES];                     /* its pages no later transfer has rewritten entirely */
    int nleft;                                     /* -1: too many pages to track (never dropped) */
    uint16_t *pg;                                  /* its pages (made when it became pending) */
    int npg;
    uint32_t seq;                                  /* --gsmem: its place in the order of writes (blk_mseq) */
    int nlb;                                       /* --gsmem: its blocks not yet put into memory (an upper bound) */
    uint64_t pgm[8];                               /* --gsmem: its pages as a bit set */
    struct PNode *pn;                              /* --pendix: its nodes in the page lists (one per pg[i]; NULL: none) */
    uint32_t mark;                                 /* --pendix: the scan stamp it was found with */
    uint32_t gmark;                                /* --bui bit 2: gsm_flush's stamp it was found with */
    int slab;                                      /* --pendslab: a PendSlab's (pg, pn its arrays) */
    size_t dsz;                                    /* --pendslab: data's allocation (0: not known) */
    uint64_t H;                                    /* --sighash 2: the producer's hash of data (hok) */
    int hok;
} Pend;
typedef struct PNode { Pend *e; struct PNode *prev, *next; } PNode;   /* (--pendix) a pending transfer on a page */
/* --pendslab (F4): a pending transfer of up to PEND_PAGES pages with its page list and page-list nodes in one object,
   from a free list (PS_KEEP kept), and capture buffers by power-of-two class (4 KB .. 256 KB, CB_KEEP kept a class)
   from free lists, instead of malloc / free each time: memory management only */
typedef struct PendSlab { Pend e; uint16_t pg[PEND_PAGES]; PNode pn[PEND_PAGES]; struct PendSlab *next; } PendSlab;
#define PS_KEEP 256
static PendSlab *ps_free;
static int ps_nfree;
#define CB_MIN 12
#define CB_MAX 18
#define CB_KEEP 4
static void *cb_pool[CB_MAX - CB_MIN + 1][CB_KEEP];
static int cb_n[CB_MAX - CB_MIN + 1];
static void cb_put(void *p, size_t sz)             /* (a capture buffer back: kept when it is a class's) */
{
    if (!p) return;
    for (int c = CB_MIN; c <= CB_MAX; c++)
        if (sz == (size_t)1 << c) {
            int i = c - CB_MIN;
            if (cb_n[i] < CB_KEEP) { cb_pool[i][cb_n[i]++] = p; return; }
            break;
        }
    free(p);
}
static void *cb_take(size_t n, size_t *sz)
{
    int c = CB_MIN;
    while (c <= CB_MAX && ((size_t)1 << c) < n) c++;
    if (c > CB_MAX) { *sz = n; return malloc(n); }
    int i = c - CB_MIN;
    *sz = (size_t)1 << c;
    if (cb_n[i]) { B3C_ADD(B3C_PEND_SLAB, 1); return cb_pool[i][--cb_n[i]]; }
    return malloc(*sz);
}
static void cap_grow(size_t n)                     /* (cap holds at least n bytes, or NULL) */
{
    if (ff12_pendslab > 0) {
        size_t sz;
        cb_put(cap, cap_max);
        cap = cb_take(n, &sz);
        cap_max = cap ? sz : 0;
        return;
    }
    free(cap); cap = malloc(n); cap_max = cap ? n : 0;
}
#define MAX_PEND 1024
static Pend *pend[MAX_PEND];
static PNode *page_head[512];                      /* (--pendix) the pending transfers on each page (their nodes) */
static int pend_nopg;                              /* (--pendix) pending transfers outside the index: no pages, more
                                                      than rect_pages lists, or no nodes - a scan takes them all */
static int npend;
static size_t pend_bytes;
static uint16_t page_pend[512];                    /* pending transfers touching each page */
static int lazy_on = -1;
uint64_t gs_lazy_stats[3];                         /* transfers deferred, swizzled later, dropped (replaced) */
int gs_need_why;                                   /* debug: who asks (0 other, 1 texture, 2 RT sync, 3 CLUT, 4 copy, 5 display) */
uint64_t gs_need_by[9];                            /* transfers swizzled by each asker (6 small upload, 7 queue full, 8 write-through) */
uint64_t gs_need_bytes[10];                        /* ... their bytes; [9]: bytes swizzled as they came (not pending) */
/* reader inventory (both modes): calls of gs_mem_need by asker, those that found pending transfers on their pages, and
   the bytes of the rectangles they read (w x h at the format's depth) */
uint64_t gs_rq_calls[10], gs_rq_hit[10], gs_rq_bytes[10];
uint64_t gs_plin[4];                               /* gs_pending_rect answers: hits, their bytes, refused by --gsmem */

/* ---- --gsmem 1 (host FF12_GSMEM=1; default 0): GS memory as a lazily made backing store, block by block.
   Every 256-byte block of GS memory has a write sequence number blk_mseq: the newest write memory holds there. Each
   transfer gets a number (gseq) when it becomes pending or is written at once. A pending transfer's write to a block is
   still owed while its number is above the block's. So:
   - a reader asks for the blocks of its rectangle only: the pending transfers that touch those blocks are swizzled into
     those blocks only (oldest first, each block in the order of its writers), not whole and not with every older
     transfer that overlaps them (the page-wise rule's chains);
   - a transfer written at once (a small one past the queue limit) needs from the pending transfers only the blocks it
     writes in part; the blocks it writes whole take its number, and the older pending transfers skip them for good;
   - a transfer is swizzled whole (as before) when none of its blocks was taken by a newer write.
   Pending transfers must have a block table and no wrapping or aliasing (bgeo precise); others are written at once. */
int ff12_gsmem = -1;
static int gsm_state = -1;
static int gsmem_on(void)
{
    if (gsm_state >= 0) return gsm_state;
    if (ff12_gsmem < 0) { const char *e = getenv("FF12_GSMEM"); ff12_gsmem = e ? atoi(e) : FF12_DEF_GSMEM; }
    gsm_state = ff12_gsmem > 0;
    if (gsm_state) LOG("GS: --gsmem %d (GS memory written block by block when read)\n", ff12_gsmem);
    return gsm_state;
}
static uint32_t blk_mseq[16384], gseq = 1;
/* [0] blocks swizzled for readers, [1] transfers swizzled whole, [2] in part, [3] blocks a write at once wrote whole
   (nothing owed swizzled there), [4] its blocks written in part that needed pending data, [5] a reader while a write at
   once was incomplete, [6] a write at once never completed, [7] transfers written at once without a block table */
uint64_t gs_gsmem_stats[8];
uint64_t gs_pend_scan[6];                         /* ... [4] most pending transfers, [5] most pending bytes */                         /* pending transfers scanned: by flushes, flushes, by pend_add, adds */
typedef struct { uint32_t bp, pw; int psm, bxs, bys, wide, s16, bx0, bx1, by0, by1, x, y, w, h, bits, precise; } BGeo;
static int psm_bits(int psm);
/* the block geometry of a rectangle of a buffer (0: a format without a block table); precise: every block it touches is
   at one place of its block grid (no wrap, nothing past the buffer's width) */
static int bgeo(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, BGeo *g)
{
    g->bp = bp; g->psm = psm; g->x = x; g->y = y; g->w = w; g->h = h; g->precise = 0; g->s16 = 0;
    switch (psm) {
    case CT32: case CT24: case Z32: case Z24: case T8H: case T4HL: case T4HH: g->bxs = 3; g->bys = 3; g->wide = 1; g->pw = bw; break;
    case T8: g->bxs = 4; g->bys = 4; g->wide = 1; g->pw = bw >> 1 ? bw >> 1 : 1; break;
    case T4: g->bxs = 5; g->bys = 4; g->wide = 0; g->pw = bw >> 1 ? bw >> 1 : 1; break;
    case CT16S: case Z16S: g->s16 = 1; /* fall through */
    case CT16: case Z16: g->bxs = 4; g->bys = 3; g->wide = 0; g->pw = bw; break;
    default: return 0;
    }
    g->bits = psm_bits(psm);
    if (w <= 0 || h <= 0) { g->bx0 = g->by0 = 0; g->bx1 = g->by1 = -1; return 1; }
    g->bx0 = x >> g->bxs; g->bx1 = (x + w - 1) >> g->bxs; g->by0 = y >> g->bys; g->by1 = (y + h - 1) >> g->bys;
    int bpr = g->wide ? 8 : 4, bpc = g->wide ? 4 : 8;
    g->precise = g->pw > 0 && g->bx1 < (int)g->pw * bpr;
    if (g->precise && bp + ((uint32_t)(g->by1 / bpc) * g->pw + (uint32_t)(g->bx1 / bpr)) * 32u + 31u >= 16384u) {
        /* near the top of memory: no block of its last page row past it (unwrapped addresses) */
        uint32_t top = 0;
        for (int by = g->by1 - (g->by1 % bpc); by <= g->by1; by++)
            for (int bx = g->bx0; bx <= g->bx1; bx++) {
                uint32_t a = g->wide ? bp + ((uint32_t)(by >> 2) * g->pw + (uint32_t)(bx >> 3)) * 32u + bt32[by & 3][bx & 7]
                                     : bp + ((uint32_t)(by >> 3) * g->pw + (uint32_t)(bx >> 2)) * 32u +
                                           (g->s16 ? bt16s : bt16)[by & 7][bx & 3];
                if (a > top) top = a;
            }
        g->precise = top < 16384u;
    }
    return 1;
}
static inline uint32_t bg_at(const BGeo *g, int bx, int by)
{
    return (g->wide ? g->bp + ((uint32_t)(by >> 2) * g->pw + (uint32_t)(bx >> 3)) * 32u + bt32[by & 3][bx & 7]
                    : g->bp + ((uint32_t)(by >> 3) * g->pw + (uint32_t)(bx >> 2)) * 32u + (g->s16 ? bt16s : bt16)[by & 7][bx & 3])
           & 16383u;
}
/* block a -> its place in a precise geometry's grid; 1 if the rectangle touches it */
static int bg_inv(const BGeo *g, uint32_t a, int *bx, int *by)
{
    static int8_t inv[3][32][2];                   /* bt32, bt16, bt16s: block number -> column, row in the page */
    static int ok;
    if (!ok) {
        for (int r = 0; r < 4; r++) for (int c = 0; c < 8; c++) { inv[0][bt32[r][c]][0] = (int8_t)c; inv[0][bt32[r][c]][1] = (int8_t)r; }
        for (int r = 0; r < 8; r++) for (int c = 0; c < 4; c++) {
            inv[1][bt16[r][c]][0] = (int8_t)c; inv[1][bt16[r][c]][1] = (int8_t)r;
            inv[2][bt16s[r][c]][0] = (int8_t)c; inv[2][bt16s[r][c]][1] = (int8_t)r;
        }
        ok = 1;
    }
    uint32_t rel = (a - g->bp) & 16383u, pg = rel >> 5;
    const int8_t *t = inv[g->wide ? 0 : g->s16 ? 2 : 1][rel & 31];
    int X = (int)(pg % g->pw) * (g->wide ? 8 : 4) + t[0], Y = (int)(pg / g->pw) * (g->wide ? 4 : 8) + t[1];
    *bx = X; *by = Y;
    return X >= g->bx0 && X <= g->bx1 && Y >= g->by0 && Y <= g->by1;
}
static void wr_pix(int psm, uint32_t bp, uint32_t bw, int x, int y, uint32_t v);
/* a pending transfer's pixels inside block (bx, by) of its grid, from its linear data into memory (the addresses of
   trx_data_mem / wr_pix); returns the bytes */
static size_t blk_swz(const Pend *e, const BGeo *g, int bx, int by)
{
    int X0 = bx << g->bxs, Y0 = by << g->bys, X1 = X0 + (1 << g->bxs), Y1 = Y0 + (1 << g->bys);
    if (X0 < g->x) X0 = g->x;
    if (Y0 < g->y) Y0 = g->y;
    if (X1 > g->x + g->w) X1 = g->x + g->w;
    if (Y1 > g->y + g->h) Y1 = g->y + g->h;
    if (X1 <= X0 || Y1 <= Y0) return 0;
    const uint8_t *d = e->data;
    uint32_t blk = bg_at(g, bx, by);
    uint8_t *b8 = (uint8_t *)gs_mem;
    uint16_t *h16 = (uint16_t *)gs_mem;
    uint32_t bw = (uint32_t)((e->bb >> 48) & 63);
    for (int y = Y0; y < Y1; y++) {
        size_t i = (size_t)(y - g->y) * (size_t)g->w + (size_t)(X0 - g->x);
        switch (g->psm) {
        case CT32: case Z32: {
            const uint8_t *row = ct32[y & 7];
            for (int x = X0; x < X1; x++, i++) { uint32_t v; memcpy(&v, d + i * 4, 4); gs_mem[blk * 64 + row[x & 7]] = v; }
            break;
        }
        case CT16: case Z16: case CT16S: case Z16S: {
            const uint8_t *row = ct16[y & 7];
            for (int x = X0; x < X1; x++, i++) { uint16_t v; memcpy(&v, d + i * 2, 2); h16[blk * 128 + row[x & 15]] = v; }
            break;
        }
        case T8: {
            const uint8_t *row = ct8[y & 15];
            for (int x = X0; x < X1; x++, i++) b8[blk * 256 + row[x & 15]] = d[i];
            break;
        }
        case T4: {
            const uint16_t *row = ct4h[y & 7];
            uint32_t base = blk * 512 + ((y & 8) ? 256u : 0u);
            for (int x = X0; x < X1; x++, i++) {
                uint32_t a = base + row[x & 31], v = (d[i >> 1] >> ((i & 1) * 4)) & 15u;
                b8[a >> 1] = (uint8_t)((b8[a >> 1] & (0xF0 >> ((a & 1) * 4))) | (v << ((a & 1) * 4)));
            }
            break;
        }
        default:                                   /* 24-bit and the high-bit formats: the generic writer */
            for (int x = X0; x < X1; x++, i++) {
                uint32_t v;
                if (g->bits == 24) v = (uint32_t)d[i * 3] | (uint32_t)d[i * 3 + 1] << 8 | (uint32_t)d[i * 3 + 2] << 16;
                else if (g->bits == 8) v = d[i];
                else v = (d[i >> 1] >> ((i & 1) * 4)) & 15u;
                wr_pix(g->psm, g->bp, bw, x, y, v);
            }
            break;
        }
    }
    gs_stats[2] += (uint64_t)(X1 - X0) * (uint64_t)(Y1 - Y0) * (uint64_t)g->bits / 8;
    return (size_t)(X1 - X0) * (size_t)(Y1 - Y0) * (size_t)g->bits / 8;
}
static void pend_bgeo(const Pend *e, BGeo *g)
{
    bgeo((uint32_t)((e->bb >> 32) & 0x3FFF), (uint32_t)((e->bb >> 48) & 63), (int)((e->bb >> 56) & 63),
         (int)((e->pos >> 32) & 2047), (int)((e->pos >> 48) & 2047), (int)(e->rg & 4095), (int)((e->rg >> 32) & 4095), g);
}
/* the wanted blocks of a --gsmem materialisation */
static uint8_t gw_b[16384], gw_p[512], gw_done[16384];
static uint64_t gw_pm[8];                          /* gw_p as a bit set */
static uint16_t gw_l[16384];
static int gw_n;
static void gw_add(uint32_t a) { a &= 16383u; if (!gw_b[a]) { gw_b[a] = 1; gw_p[a >> 5] = 1; gw_pm[a >> 11] |= 1ull << ((a >> 5) & 63); gw_l[gw_n++] = (uint16_t)a; } }
static void gw_clear(void) { for (int i = 0; i < gw_n; i++) { gw_b[gw_l[i]] = 0; gw_p[gw_l[i] >> 5] = 0; gw_done[gw_l[i]] = 0; } gw_n = 0; memset(gw_pm, 0, sizeof gw_pm); }
static int rect_pages(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, uint16_t *out, uint8_t *full, int max);
static void gw_rect(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)   /* a rectangle's blocks */
{
    BGeo g;
    if (w <= 0 || h <= 0) return;
    if (bgeo(bp, bw, psm, x, y, w, h, &g)) {
        for (int by = g.by0; by <= g.by1; by++) for (int bx = g.bx0; bx <= g.bx1; bx++) gw_add(bg_at(&g, bx, by));
        return;
    }
    uint16_t pg[1024];                             /* no table: every block of its pages */
    int n = rect_pages(bp, bw, psm, x, y, w, h, pg, NULL, 1024);
    for (int i = 0; i < n; i++) for (uint32_t b = 0; b < 32; b++) gw_add((uint32_t)pg[i] * 32 + b);
}
static void pend_remove(int k);
static int dw_on;                                  /* a transfer written at once is in progress (--gsmem) */
/* the wanted blocks into memory: every pending transfer that still owes one of them writes its part of it, oldest
   first; then they are memory's (a number newer than any pending transfer) */
/* blk_owed[a]: pending transfers that still owe block a (number above blk_mseq[a], not yet written there). A writer
   that puts its part of a block into memory sets the block's number to its own, so it no longer owes it. */
static uint16_t blk_owed[16384];
static uint8_t ow_b[16384];
static uint16_t ow_l[16384];
static uint64_t ow_pm[8];
extern int ff12_bui;                               /* (lane BUI / BUI2 levers, ff12_gpu.c) */
extern int ff12_pendix;
static int pend_at(uint32_t seq);
static Pend *gsm_cand[MAX_PEND];
static uint32_t gsm_stamp;
static int gsm_flush(void)                         /* 1 if something was owed there */
{
    int no = 0;
    unsigned owed = 0;
    for (int i = 0; i < gw_n; i++) {
        uint32_t a = gw_l[i];
        if (!blk_owed[a]) continue;
        owed += blk_owed[a];
        ow_b[a] = 1;
        ow_l[no++] = (uint16_t)a;
        ow_pm[a >> 11] |= 1ull << ((a >> 5) & 63);
    }
    if (!no) return 0;
    if (dw_on) gs_gsmem_stats[5]++;
    gs_pend_scan[1]++;
    int w = gs_need_why < 9 ? gs_need_why : 0;
    /* --bui bit 2 (lane BUI2): the pending transfers on the owed blocks' pages from the page index (--pendix), oldest
       first - the same transfers in the same order as the scan of pend[] takes (those whose page set meets ow_pm: pgm and
       the page lists are both made from pg[]), without reading every pending transfer (~89 cold ones a call in Garuda for
       ~3 that touch the owed pages); the full scan when a transfer is outside the index */
    const int gix = (ff12_bui & 4) && ff12_pendix > 0 && !pend_nopg;
    int ncand = 0;
    if (gix) {
        uint32_t st = ++gsm_stamp;
        for (int i = 0; i < 8; i++)
            for (uint64_t m = ow_pm[i]; m; m &= m - 1) {
                const int p = i * 64 + __builtin_ctzll(m);
                for (PNode *d = page_head[p]; d; d = d->next)
                    if (d->e->gmark != st) { d->e->gmark = st; gsm_cand[ncand++] = d->e; }
            }
        for (int a = 1; a < ncand; a++) {          /* (by seq, ascending: few) */
            Pend *x = gsm_cand[a];
            int b = a - 1;
            while (b >= 0 && gsm_cand[b]->seq > x->seq) { gsm_cand[b + 1] = gsm_cand[b]; b--; }
            gsm_cand[b + 1] = x;
        }
    }
    for (int k = 0, c = 0; gix ? c < ncand && owed : k < npend && owed; k++) {
        Pend *e = gix ? gsm_cand[c++] : pend[k];
        gs_pend_scan[0]++;
        if (!gix) {
            uint64_t hit = 0;
            for (int i = 0; i < 8; i++) hit |= e->pgm[i] & ow_pm[i];
            if (!hit) continue;
        }
        BGeo g;
        pend_bgeo(e, &g);
        size_t bytes = 0;
        int nb = (g.bx1 - g.bx0 + 1) * (g.by1 - g.by0 + 1);
        if (no < nb) {
            for (int i = 0; i < no; i++) {
                uint32_t a = ow_l[i];
                int bx, by;
                if (blk_mseq[a] >= e->seq || !bg_inv(&g, a, &bx, &by)) continue;
                bytes += blk_swz(e, &g, bx, by);
                blk_mseq[a] = e->seq;
                if (blk_owed[a]) blk_owed[a]--;
                owed--;
                gw_done[a] = 1;
                e->nlb--;
            }
        } else {
            for (int by = g.by0; by <= g.by1; by++)
                for (int bx = g.bx0; bx <= g.bx1; bx++) {
                    uint32_t a = bg_at(&g, bx, by);
                    if (!ow_b[a] || blk_mseq[a] >= e->seq) continue;
                    bytes += blk_swz(e, &g, bx, by);
                    blk_mseq[a] = e->seq;
                    if (blk_owed[a]) blk_owed[a]--;
                    owed--;
                    gw_done[a] = 1;
                    e->nlb--;
                }
        }
        if (bytes) {
            gs_need_by[w]++;
            gs_need_bytes[w] += bytes;
            gs_gsmem_stats[2]++;
            if (ff12_gspbe & 2) { GSP_ADD(pend_n, 1); GSP_ADD(pend_bytes, bytes); }   /* (--gspbe 2) */
        }
        if (e->nlb <= 0) {
            if (gix) pend_remove(pend_at(e->seq));
            else { pend_remove(k); k--; }
            gs_lazy_stats[1]++;
        }
    }
    for (int i = 0; i < no; i++) {
        uint32_t a = ow_l[i];
        gs_gsmem_stats[0] += gw_done[a];
        ow_b[a] = 0;
        blk_owed[a] = 0;                           /* (all of them wrote it) */
    }
    memset(ow_pm, 0, sizeof ow_pm);
    return 1;
}
/* --gsmem bookkeeping of a pending transfer: its blocks owed (delta +1 when it becomes pending, -1 when it leaves the
   queue: only those it still owes) */
static void pend_owe(const Pend *e, int delta)
{
    BGeo g;
    pend_bgeo(e, &g);
    for (int by = g.by0; by <= g.by1; by++)
        for (int bx = g.bx0; bx <= g.bx1; bx++) {
            uint32_t a = bg_at(&g, bx, by);
            if (delta > 0) blk_owed[a]++;
            else if (blk_mseq[a] < e->seq && blk_owed[a]) blk_owed[a]--;
        }
}

static void gpage_dims(int psm, int *pw, int *ph)
{
    switch (psm) {
    case CT16: case CT16S: case Z16: case Z16S: *pw = 64; *ph = 64; break;
    case T8: *pw = 128; *ph = 64; break;
    case T4: *pw = 128; *ph = 128; break;
    default: *pw = 64; *ph = 32; break;
    }
}
/* the pages of a rectangle of a buffer (conservative for a base off a page boundary); full[i]: page i entirely
   inside the rectangle */
static int rect_pages(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, uint16_t *out, uint8_t *full, int max)
{
    if (w <= 0 || h <= 0) return 0;
    int pw, ph, n = 0;
    gpage_dims(psm, &pw, &ph);
    uint32_t bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
    int aligned = (bp & 31) == 0;
    for (int py = y / ph; py <= (y + h - 1) / ph; py++)
        for (int px = x / pw; px <= (x + w - 1) / pw + !aligned; px++) {
            if (n >= max) return n;
            out[n] = (uint16_t)(((bp >> 5) + (uint32_t)py * bwp + (uint32_t)px) & 511);
            if (full) full[n] = aligned && x <= px * pw && x + w >= (px + 1) * pw && y <= py * ph && y + h >= (py + 1) * ph;
            n++;
        }
    return n;
}
static int pend_rect_pages(const Pend *e, uint16_t *out, uint8_t *full, int max)
{
    return rect_pages((uint32_t)((e->bb >> 32) & 0x3FFF), (uint32_t)((e->bb >> 48) & 63), (int)((e->bb >> 56) & 63),
                      (int)((e->pos >> 32) & 2047), (int)((e->pos >> 48) & 2047), (int)(e->rg & 4095),
                      (int)((e->rg >> 32) & 4095), out, full, max);
}
static void pend_count(const Pend *e, int delta)
{
    for (int i = 0; i < e->npg; i++) page_pend[e->pg[i]] = (uint16_t)(page_pend[e->pg[i]] + delta);
}
static void pend_remove(int k)
{
    Pend *e = pend[k];
    if (e->pn) {                                   /* (--pendix: out of its pages' lists) */
        for (int i = 0; i < e->npg; i++) {
            PNode *d = &e->pn[i];
            if (d->prev) d->prev->next = d->next; else page_head[e->pg[i]] = d->next;
            if (d->next) d->next->prev = d->prev;
        }
        if (!e->slab) free(e->pn);
    } else if (ff12_pendix > 0) pend_nopg--;
    if (gsmem_on()) pend_owe(e, -1);
    pend_count(e, -1);
    pend_bytes -= e->len;
    B3C_ADD(B3C_PEND_REM, 1);
    if (e->ref) ff12_tm_unref(e->ref);
    else if (e->dsz) cb_put(e->data, e->dsz);
    else free(e->data);
    if (e->slab) {                                 /* (--pendslab) */
        PendSlab *o = (PendSlab *)e;
        if (ps_nfree < PS_KEEP) { o->next = ps_free; ps_free = o; ps_nfree++; }
        else free(o);
    } else {
        free(e->pg);
        free(e);
    }
    memmove(&pend[k], &pend[k + 1], (size_t)(npend - k - 1) * sizeof *pend);
    npend--;
}
/* swizzle one pending transfer into memory and drop it */
static void pend_apply_one(int k)
{
    Pend e = *pend[k];
    if (ff12_gspbe & 2) { GSP_ADD(pend_n, 1); GSP_ADD(pend_bytes, e.len); }   /* (--gspbe 2) */
    {   /* debug: FF12_SWZDBG=<from frame>: why pending transfers are swizzled (first 30), with the asker's transfer */
        static long long from = -2;
        static int lim = 30;
        if (from == -2) { const char *ev = getenv("FF12_SWZDBG"); from = ev ? atoll(ev) : -1; }
        if (from >= 0 && (long long)hle_frame >= from && lim > 0 && gs_need_why == 6) {
            lim--;
            uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg, pos = gs_regs.trxpos;
            LOG("SWZDBG f%llu: small upload dbp %04llx dbw %llu psm %llu at %llu,%llu %llux%llu forces pending dbp %04llx dbw %llu psm %llu at %llu,%llu %llux%llu\n",
                (unsigned long long)hle_frame, (unsigned long long)((bb >> 32) & 0x3FFF), (unsigned long long)((bb >> 48) & 63),
                (unsigned long long)((bb >> 56) & 63), (unsigned long long)((pos >> 32) & 2047),
                (unsigned long long)((pos >> 48) & 2047), (unsigned long long)(rg & 4095), (unsigned long long)((rg >> 32) & 4095),
                (unsigned long long)((e.bb >> 32) & 0x3FFF), (unsigned long long)((e.bb >> 48) & 63),
                (unsigned long long)((e.bb >> 56) & 63), (unsigned long long)((e.pos >> 32) & 2047),
                (unsigned long long)((e.pos >> 48) & 2047), (unsigned long long)(e.rg & 4095),
                (unsigned long long)((e.rg >> 32) & 4095));
        }
    }
    if (gsmem_on()) {                              /* the blocks no newer write took; whole when that is all of them */
        BGeo g;
        pend_bgeo(&e, &g);
        int taken = 0;
        for (int by = g.by0; by <= g.by1 && !taken; by++)
            for (int bx = g.bx0; bx <= g.bx1; bx++) if (blk_mseq[bg_at(&g, bx, by)] >= e.seq) { taken = 1; break; }
        if (taken) {
            size_t bytes = 0;
            for (int by = g.by0; by <= g.by1; by++)
                for (int bx = g.bx0; bx <= g.bx1; bx++)
                    if (blk_mseq[bg_at(&g, bx, by)] < e.seq) bytes += blk_swz(&e, &g, bx, by);
            pend_remove(k);
            gs_lazy_stats[1]++;
            gs_gsmem_stats[2]++;
            gs_need_by[gs_need_why < 9 ? gs_need_why : 0]++;
            gs_need_bytes[gs_need_why < 9 ? gs_need_why : 0] += bytes;
            return;
        }
        gs_gsmem_stats[1]++;
    }
    uint64_t sbb = gs_regs.bitbltbuf, spos = gs_regs.trxpos, srg = gs_regs.trxreg, sdir = gs_regs.trxdir;
    int sx = trx_x, sy = trx_y, sa = trx_active, snb = trx_nbits;
    uint64_t sbits = trx_bits;
    gs_regs.bitbltbuf = e.bb; gs_regs.trxpos = e.pos; gs_regs.trxreg = e.rg; gs_regs.trxdir = 0;
    trx_x = (int)((e.pos >> 32) & 2047); trx_y = (int)((e.pos >> 48) & 2047); trx_active = 1; trx_nbits = 0; trx_bits = 0;
    trx_data_mem(e.data, (uint32_t)e.len);
    gs_regs.bitbltbuf = sbb; gs_regs.trxpos = spos; gs_regs.trxreg = srg; gs_regs.trxdir = sdir;
    trx_x = sx; trx_y = sy; trx_active = sa; trx_nbits = snb; trx_bits = sbits;
    pend_remove(k);
    gs_lazy_stats[1]++;
    gs_need_by[gs_need_why < 9 ? gs_need_why : 0]++;
    gs_need_bytes[gs_need_why < 9 ? gs_need_why : 0] += e.len;
}
/* the oldest `n` pending transfers, oldest first */
static void pend_apply(int n)
{
    PZ_SCOPE(gstrx);
    for (int k = 0; k < n && npend; k++) pend_apply_one(0);
}
/* the CPU side reads GS memory in this rectangle: the pending transfers that touch it go in, with every older one that
   overlaps them (so that each page receives its transfers in order); unrelated ones stay pending */
void gs_mem_need(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h)
{
    if (B2T_LIVE()) gs_b2t_need(bp, bw, psm, x, y, w, h, 0);   /* --b2tex: deferred transfers there first */
    int why = gs_need_why < 10 ? gs_need_why : 0;
    extern int ff12_rbd_live;
    if (ff12_rbd_live) {                           /* (--rbdefer: readers of owed elements) */
        extern void ff12_gpu_rbd_need(uint32_t, uint32_t, int, int, int, int, int, int);
        ff12_gpu_rbd_need(bp, bw, psm, x, y, w, h, why);
    }
    gs_rq_calls[why]++;
    if (w > 0 && h > 0) gs_rq_bytes[why] += (uint64_t)w * (uint64_t)h * (uint64_t)psm_bits(psm) / 8;
    if (!npend) return;
    static uint8_t want[512];
    uint16_t pg[1024];
    int n = rect_pages(bp, bw, psm, x, y, w, h, pg, NULL, 1024), hit = 0;
    for (int i = 0; i < n && !hit; i++) hit = page_pend[pg[i]] != 0;
    if (!hit) return;
    PZ_SCOPE(gstrx);
    static int gz_w[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};   /* (--gsprof: a zone per reason, trx_need<why>) */
    static const char *const gz_wn[10] = {"trx_need0", "trx_need1", "trx_need2", "trx_need3", "trx_need4", "trx_need5",
                                          "trx_need6", "trx_need7", "trx_need8", "trx_need9"};
    int gz_wprev __attribute__((cleanup(ff12_gz_end))) = ff12_gz_enter(&gz_w[why], gz_wn[why]);
    if (gsmem_on()) {                              /* block by block (--gsmem) */
        gw_rect(bp, bw, psm, x, y, w, h);
#ifndef HLE_VITA
        {   /* debug (host): FF12_NEEDLOG=<frame>: that frame's readers that swizzle (reason, rectangle, bytes, source) */
            static long long nf = -2;
            if (nf == -2) { const char *ev = getenv("FF12_NEEDLOG"); nf = ev ? atoll(ev) : -1; }
            if (nf >= 0 && (long long)hle_frame == nf) {
                uint64_t b0 = gs_need_bytes[why < 9 ? why : 0];
                gs_rq_hit[why] += (uint64_t)gsm_flush();
                char nm[96];
                extern const char *ff12_gsp_tag_name(uint16_t tag, char *b, size_t n);
                LOG("NEEDLOG f%llu why %d bp %04x bw %u psm %d %d,%d %dx%d: %llu bytes swizzled (%s)\n", (unsigned long long)hle_frame,
                    why, bp, bw, psm, x, y, w, h, (unsigned long long)(gs_need_bytes[why < 9 ? why : 0] - b0),
                    ff12_gsp_tag_name(ff12_gsp_tag, nm, sizeof nm));
                gw_clear();
                return;
            }
        }
#endif
        gs_rq_hit[why] += (uint64_t)gsm_flush();
        gw_clear();
        return;
    }
    gs_rq_hit[why]++;
    memset(want, 0, sizeof want);
    for (int i = 0; i < n; i++) want[pg[i]] = 1;
    static uint8_t sel[MAX_PEND];
    memset(sel, 0, sizeof sel);
    /* newest to oldest: a transfer on a wanted page is selected and its pages become wanted, so older transfers that
       overlap it are selected too */
    for (int k = npend - 1; k >= 0; k--) {
        const uint16_t *q = pend[k]->pg;
        int m = pend[k]->npg;
        for (int i = 0; i < m && !sel[k]; i++) if (want[q[i]]) sel[k] = 1;
        if (sel[k]) for (int i = 0; i < m; i++) want[q[i]] = 1;
    }
    int idx[MAX_PEND], ni = 0;
    for (int k = 0; k < npend; k++) if (sel[k]) idx[ni++] = k;
    for (int i = 0; i < ni; i++) pend_apply_one(idx[i] - i);   /* oldest first; each removal shifts the rest */
}
void gs_mem_need_all(void)
{
    if (B2T_LIVE()) gs_b2t_need_all(5);
    pend_apply(npend);
    extern void ff12_gpu_debt_all(void);
    ff12_gpu_debt_all();                           /* (--rbdefer: the debts into memory) */
}

/* --fontcache 2 (ff12_gs.h): page p's bytes from the pending transfers alone? With --gsmem: the pending transfers on p,
   oldest first, are others and then only "own" ones - host -> local, the buffer's format (one that writes whole bytes)
   and width, page-aligned, no wrap - whose parts of p together cover all of it, and none of p's 32 blocks holds a write
   as new as the oldest own one (blk_mseq: no write since, at once or by a reader's swizzle, and none of theirs put in
   yet). Each block then ends as the own transfers write it, in order, over whatever was there: the page is a function
   of their registers and bytes. Their bytes are named by a version (sig_ver): a kept copy per registers, compared byte
   for byte once per pending transfer (its number); the version changes when the bytes do. */
uint64_t gs_sig_why[12], gs_sig_cmp_bytes;         /* [0] yes; no: 1 off / no pending, 2 format, 3 a newer other
                                                      write, 4 too many, 5 placement, 6 none own, 7 a block's write
                                                      newer, 8 not covered, 9 no copy memory; [10] own transfers
                                                      with data by reference, [11] without */
#define SIGC_N 32
/* --sighash (F3): an entry whose copy holds a by-reference transfer's bytes keeps that cached copy (pin: a reference
   held, so it stays immutable - ff12_intake.h's TmBuf - and its memory is not reused) and where they were in it (pdat).
   A later transfer of the same registers reading the same bytes of the same copy has the same bytes: the copy's version,
   no compare. Pinned only up to SIGC_PIN bytes a transfer (32 entries: at most 32 x 128 KB held) */
#define SIGC_PIN (128u << 10)
static struct { uint64_t bb, pos, rg; uint32_t len, ver, vseq, used; uint8_t *copy; TmBuf *pin; const uint8_t *pdat;
               uint64_t H; int hok; } sigc[SIGC_N];
static uint32_t sigc_ver, sigc_clock;
static void sigc_pin(int i, const Pend *e)         /* (--sighash: the copy now holds e's bytes) */
{
    TmBuf *n = (ff12_sighash & 1) && e->ref && e->len <= SIGC_PIN ? e->ref : NULL;
    if (n) ff12_tm_ref(n);
    if (sigc[i].pin) ff12_tm_unref(sigc[i].pin);
    sigc[i].pin = n;
    sigc[i].pdat = n ? e->data : NULL;
    sigc[i].hok = (ff12_sighash & 2) && e->hok;    /* (2: the copy's bytes are the ones hashed to H) */
    sigc[i].H = e->H;
}
static uint32_t sig_ver(const Pend *e)
{
    int f = -1, v = 0;
    for (int i = 0; i < SIGC_N; i++) {
        if (sigc[i].copy && sigc[i].bb == e->bb && sigc[i].pos == e->pos && sigc[i].rg == e->rg && sigc[i].len == e->len) { f = i; break; }
        if (sigc[i].used < sigc[v].used) v = i;    /* (the least recently used, for a new one) */
    }
    if (f >= 0) {
        sigc[f].used = ++sigc_clock;
        if (sigc[f].vseq == e->seq) { B3C_ADD(B3C_SIG_HIT, 1); return sigc[f].ver; }
        sigc[f].vseq = e->seq;
        if (((ff12_sighash & 1) && e->ref && sigc[f].pin == e->ref && sigc[f].pdat == e->data) ||
            ((ff12_sighash & 2) && e->hok && sigc[f].hok && sigc[f].H == e->H)) {
            B3C_PAIR(B3C_SIG_PTR, e->len);         /* (the same bytes of the same immutable copy; 2: the same hash) */
            return sigc[f].ver;
        }
        gs_sig_cmp_bytes += e->len;
        if (e->ref) B3C_PAIR(B3C_SIG_REF, e->len);
        if (memcmp(sigc[f].copy, e->data, e->len)) {
            B3C_PAIR(B3C_SIG_DIF, e->len);
            memcpy(sigc[f].copy, e->data, e->len);
            if (!++sigc_ver) ++sigc_ver;
            sigc[f].ver = sigc_ver;
        } else B3C_PAIR(B3C_SIG_EQ, e->len);
        if (ff12_sighash > 0) sigc_pin(f, e);
        return sigc[f].ver;
    }
    if (e->len > (1u << 20)) return 0;
    B3C_PAIR(B3C_SIG_NEW, e->len);
    uint8_t *c = realloc(sigc[v].copy, e->len);
    if (!c) {
        free(sigc[v].copy);
        if (sigc[v].pin) ff12_tm_unref(sigc[v].pin);
        memset(&sigc[v], 0, sizeof sigc[v]);
        return 0;
    }
    memcpy(c, e->data, e->len);
    sigc[v].copy = c; sigc[v].bb = e->bb; sigc[v].pos = e->pos; sigc[v].rg = e->rg; sigc[v].len = (uint32_t)e->len;
    sigc[v].vseq = e->seq; sigc[v].used = ++sigc_clock;
    if (ff12_sighash > 0 || sigc[v].pin) sigc_pin(v, e);
    if (!++sigc_ver) ++sigc_ver;
    return sigc[v].ver = sigc_ver;
}
/* --texsnap: page p's whole pending sequence (ff12_gs.h) */
uint64_t gs_ts_why[8];                             /* [0] yes; no: 1 off / B2T, 2 too many, 3 a transfer without data,
                                                      4 no version */
static int ts_owes(const Pend *e, int p, BGeo *g)  /* e still owes a block of page p */
{
    pend_bgeo(e, g);
    for (uint32_t a = (uint32_t)p * 32; a < (uint32_t)p * 32 + 32; a++) {
        int bx, by;
        if (blk_mseq[a] < e->seq && bg_inv(g, a, &bx, &by)) return 1;
    }
    return 0;
}
int gs_ts_sig(int p, GsTs *s)
{
    s->n = 0;
    if (!gsmem_on() || B2T_LIVE() || p < 0 || p > 511) { gs_ts_why[1]++; return 0; }
    if (!page_pend[p]) { gs_ts_why[0]++; return 1; }   /* (nothing pending there) */
    for (int k = 0; k < npend; k++) {              /* (by the page bit set, as gsm_flush finds a reader's writers) */
        const Pend *e = pend[k];
        if (!(e->pgm[p >> 6] & (1ull << (p & 63)))) continue;
        BGeo g;
        if (!ts_owes(e, p, &g)) continue;          /* (all of its part of p is in memory already) */
        if (!e->data) { gs_ts_why[3]++; return 0; }
        if (s->n == GS_TS_MAX) { gs_ts_why[2]++; s->n = 0; return 0; }
        GsTsEnt *t = &s->e[s->n];
        t->bb = e->bb; t->pos = e->pos; t->rg = e->rg; t->len = (uint32_t)e->len;
        t->ref = e->ref; t->data = e->ref ? e->data : NULL; t->ver = 0;
        if (!e->ref && !(t->ver = sig_ver(e))) { gs_ts_why[4]++; s->n = 0; return 0; }
        s->n++;
    }
    gs_ts_why[0]++;
    return 1;
}
void gs_ts_settle(int p)
{
    for (int k = 0; k < npend; k++) {
        Pend *e = pend[k];
        if (!(e->pgm[p >> 6] & (1ull << (p & 63)))) continue;
        BGeo g;
        pend_bgeo(e, &g);
        for (uint32_t a = (uint32_t)p * 32; a < (uint32_t)p * 32 + 32; a++) {
            int bx, by;
            if (blk_mseq[a] >= e->seq || !bg_inv(&g, a, &bx, &by)) continue;
            blk_mseq[a] = e->seq;                  /* (as gsm_flush leaves a block it swizzled) */
            if (blk_owed[a]) blk_owed[a]--;
            e->nlb--;
        }
        if (e->nlb <= 0) { pend_remove(k); k--; gs_lazy_stats[1]++; }   /* (nothing owed anywhere: gone, as gsm_flush drops it) */
    }
}
#define SIG_NO(r) do { gs_sig_why[r]++; s->n = 0; if (lg) LOG("SIGLOG   no (%d)\n", r); return 0; } while (0)
int gs_page_sig(uint32_t bp, uint32_t bw, int psm, int p, GsSig *s)
{
    s->n = 0;
    static long long lf = -2;                      /* debug: FF12_SIGLOG=<frame>: that frame's pages (200 lines) */
    static int llim = 200;
    if (lf == -2) { const char *ev = getenv("FF12_SIGLOG"); lf = ev ? atoll(ev) : -1; }
    int lg = lf >= 0 && (long long)hle_frame == lf && llim > 0;
    if (lg) { llim--; LOG("SIGLOG f%llu page %03x of %04x bw %u psm %d: %d pending there\n", (unsigned long long)hle_frame, p, bp, bw, psm, p >= 0 && p < 512 ? page_pend[p] : -1); }
    if (!gsmem_on() || B2T_LIVE() || !npend || (bp & 31) || p < 0 || p > 511 || !page_pend[p]) SIG_NO(1);
    if (psm != T4 && psm != T8 && psm != CT32 && psm != CT16 && psm != CT16S) SIG_NO(2);
    int pw, ph;
    gpage_dims(psm, &pw, &ph);
    uint32_t bwp = (psm == T8 || psm == T4) ? (bw >> 1 ? bw >> 1 : 1) : (bw ? bw : 1);
    int rx0[GS_SIG_MAX], ry0[GS_SIG_MAX], rx1[GS_SIG_MAX], ry1[GS_SIG_MAX];
    const Pend *own_e[GS_SIG_MAX];
    uint32_t s0 = 0;
    int left = page_pend[p];
    for (int k = 0; k < npend && left; k++) {
        const Pend *e = pend[k];
        if (!(e->pgm[p >> 6] & (1ull << (p & 63)))) continue;
        left--;
        uint32_t dbp = (uint32_t)((e->bb >> 32) & 0x3FFF), dbw = (uint32_t)((e->bb >> 48) & 63);
        int dpsm = (int)((e->bb >> 56) & 63);
        int dx = (int)((e->pos >> 32) & 2047), dy = (int)((e->pos >> 48) & 2047), w = (int)(e->rg & 4095),
            h = (int)((e->rg >> 32) & 4095);
        int own = e->data && dpsm == psm && dbw == bw && !(dbp & 31) && w > 0 && h > 0 && dx + w <= (int)bwp * pw &&
                  dy + h <= 2048;
        if (lg) LOG("SIGLOG   seq %u dbp %04x dbw %u psm %d at %d,%d %dx%d len %zu%s: %s\n", e->seq, dbp, dbw, dpsm, dx, dy,
                    w, h, e->len, e->ref ? " (by reference)" : "", own ? "own" : "other");
        if (!own) {
            if (s->n) SIG_NO(3);                   /* a newer write of another kind */
            continue;
        }
        if (s->n == GS_SIG_MAX) SIG_NO(4);
        uint32_t rel = ((uint32_t)p - (dbp >> 5)) & 511;   /* p in the transfer's buffer: page row, column */
        int prow = (int)(rel / bwp), pcol = (int)(rel % bwp);
        int x0 = dx - pcol * pw, y0 = dy - prow * ph, x1 = x0 + w, y1 = y0 + h;
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > pw) x1 = pw;
        if (y1 > ph) y1 = ph;
        if (x1 <= x0 || y1 <= y0) SIG_NO(5);       /* (on p by its page list, not by this: not trusted) */
        rx0[s->n] = x0; ry0[s->n] = y0; rx1[s->n] = x1; ry1[s->n] = y1;
        if (!s->n) s0 = e->seq;
        own_e[s->n++] = e;
    }
    if (left || !s->n) SIG_NO(6);
    for (uint32_t a = (uint32_t)p * 32; a < (uint32_t)p * 32 + 32; a++)
        if (blk_mseq[a] >= s0) { if (lg) LOG("SIGLOG   block %u holds write %u\n", a, blk_mseq[a]); SIG_NO(7); }
    /* all of p covered: each band between two rectangle edges (y) covered from 0 to pw (x) */
    int ys[2 * GS_SIG_MAX + 2], ny = 0;
    ys[ny++] = 0; ys[ny++] = ph;
    for (int i = 0; i < s->n; i++) { ys[ny++] = ry0[i]; ys[ny++] = ry1[i]; }
    for (int b = 0; b < ny; b++) {
        int y = ys[b];                             /* the band starting at y up to the next edge */
        if (y >= ph) continue;
        int x = 0, moved = 1;
        while (x < pw && moved) {                  /* extend 0 .. x by any rectangle over row y that starts within it */
            moved = 0;
            for (int i = 0; i < s->n; i++)
                if (ry0[i] <= y && y < ry1[i] && rx0[i] <= x && rx1[i] > x) { x = rx1[i]; moved = 1; }
        }
        if (x < pw) SIG_NO(8);
    }
    for (int i = 0; i < s->n; i++) {               /* the transfers' registers and the versions of their bytes */
        const Pend *e = own_e[i];
        GsSigEnt *g = &s->e[i];
        g->bb = e->bb; g->pos = e->pos; g->rg = e->rg; g->len = (uint32_t)e->len;
        gs_sig_why[e->ref ? 10 : 11]++;
        if (!(g->ver = sig_ver(e))) SIG_NO(9);
    }
    gs_sig_why[0]++;
    if (lg) LOG("SIGLOG   yes: %d transfers\n", s->n);
    return 1;
}

/* --lazyrd (default 2; 0 or FF12_LAZYRD=0: off; 1: only CLUT-shaped small transfers): small transfers stay pending as well, and a reader that wants a
   rectangle at the origin of a buffer takes it from a pending transfer's linear data when that transfer alone holds it
   (gs_pending_rect), instead of swizzling it and every older transfer under it into memory. FF12 puts CLUTs and small
   tiles over the first blocks of texture slots it is done with: each such upload forced the textures below into
   memory, ~60% of the swizzles in gameplay. */
int gs_lazyrd = -1;
static int lazyrd_on(void)
{
    if (gs_lazyrd < 0) { const char *e = getenv("FF12_LAZYRD"); gs_lazyrd = e ? atoi(e) : 2; }
    return gs_lazyrd;
}
uint64_t gs_lazyrd_stats[4];                       /* rectangles read from pending data, not (another transfer is
                                                      newer there / it does not cover), small transfers kept pending */
/* (bp, bw, psm) w x h at (0, 0): the newest pending transfer that touches its pages, if it wrote exactly there - at
   (0, 0) of the same base and format, covering w x h, the same width or the rectangle inside the first page - else
   NULL (memory: gs_mem_need first). *stride: its row length in pixels. Memory never holds anything newer than a
   pending transfer on its pages (every writer of memory asks for the pending transfers there first). */
const uint8_t *gs_pending_rect(uint32_t bp, uint32_t bw, int psm, int w, int h, int *stride)
{
    if (B2T_LIVE()) gs_b2t_need(bp, bw, psm, 0, 0, w, h, 0);
    if (!npend || !lazyrd_on() || w <= 0 || h <= 0) return NULL;
    static uint8_t mine[512];
    uint16_t pg[1024];
    int n = rect_pages(bp, bw, psm, 0, 0, w, h, pg, NULL, 1024), hit = 0;
    for (int i = 0; i < n && !hit; i++) hit = page_pend[pg[i]] != 0;
    if (!hit) return NULL;
    const uint8_t *r = NULL;
    int found = 0;
    const Pend *ix = NULL;                         /* --bui bit 3: the newest pending transfer on its pages, by the page
                                                      index (--pendix) - the one the scan below stops at */
    const int pix = (ff12_bui & 8) && ff12_pendix > 0 && !pend_nopg;
    if (pix) {
        for (int i = 0; i < n; i++)
            for (PNode *d = page_head[pg[i]]; d; d = d->next)
                if (!ix || d->e->seq > ix->seq) ix = d->e;
    } else {
        for (int i = 0; i < n; i++) mine[pg[i]] = 1;
    }
    for (int k = npend - 1; k >= 0 && !found; k--) {
        const Pend *e = pix ? ix : pend[k];
        if (pix) found = 1;
        else for (int i = 0; i < e->npg && !found; i++) found = mine[e->pg[i]];
        if (!found) continue;
        uint32_t ebp = (uint32_t)((e->bb >> 32) & 0x3FFF), ebw = (uint32_t)((e->bb >> 48) & 63);
        int epsm = (int)((e->bb >> 56) & 63), ex = (int)((e->pos >> 32) & 2047), ey = (int)((e->pos >> 48) & 2047);
        int ew = (int)(e->rg & 4095), eh = (int)((e->rg >> 32) & 4095), pw, ph;
        gpage_dims(psm, &pw, &ph);
        if (ebp == bp && epsm == psm && ex == 0 && ey == 0 && ew >= w && eh >= h && (ebw == bw || (w <= pw && h <= ph))) {
            r = e->data;
            *stride = ew;
            if (gsmem_on()) {                      /* --gsmem: no newer write in memory on any of its blocks */
                BGeo g;
                bgeo(bp, bw, psm, 0, 0, w, h, &g);
                for (int by = g.by0; by <= g.by1 && r; by++)
                    for (int bx = g.bx0; bx <= g.bx1; bx++)
                        if (blk_mseq[bg_at(&g, bx, by)] >= e->seq) { r = NULL; gs_plin[2]++; break; }
            }
        }
    }
    if (!pix) for (int i = 0; i < n; i++) mine[pg[i]] = 0;
    gs_lazyrd_stats[r ? 0 : 1]++;
    if (r) { gs_plin[0]++; gs_plin[1] += (uint64_t)w * (uint64_t)h * (uint64_t)psm_bits(psm) / 8; }
    return r;
}
/* --pendix 1 (C2): a page -> pending-transfer index (page_head: each transfer's node per page, linked when it becomes
   pending, unlinked when it leaves). The scan of older transfers visits only those on the new one's pages (both of
   its actions need a page in common: a page this one rewrites entirely, or (--lazyrd) a rectangle of the same buffer
   inside this one's - its pages a subset of this one's), in the same order (newest first: by seq, the pend[] order).
   A transfer outside the index (no pages, a page list rect_pages cut at 1024, no nodes) or a new one with no pages /
   a cut list: the full scan, as before. The full-page flags set for its own pages and cleared after (no 512-byte
   clear). 2: the old scan, and a LOUD line for each transfer it changed that the index did not name */
static uint8_t pix_full[512];                      /* (--pendix: the full-page flags, all 0 between calls) */
static uint32_t pix_stamp;
static Pend *pix_cand[MAX_PEND];
uint64_t gs_pix_st[4];                             /* --pendix: adds scanned through the index, full scans, transfers
                                                      visited through the index, misses (2) */
/* one older transfer pend[k] against the new one: 1 if it changed (dropped or pages taken) */
/* (k < 0: o's index in pend[] found only when it is dropped - --bui bit 1) */
static int pend_older_(int k, Pend *o, uint64_t bb, int lzr, int nx, int ny, int nw, int nh, const uint8_t *fullpage)
{
    const uint64_t DST = 0x3FFFFFFFull << 32;     /* DBP DBW DPSM */
    if (lzr && ((o->bb ^ bb) & DST) == 0) {       /* (--lazyrd) a rectangle of the same buffer this one covers: replaced */
        int ox = (int)((o->pos >> 32) & 2047), oy = (int)((o->pos >> 48) & 2047);
        int ow = (int)(o->rg & 4095), oh = (int)((o->rg >> 32) & 4095);
        if (nx <= ox && ny <= oy && nx + nw >= ox + ow && ny + nh >= oy + oh) {
            pend_remove(k >= 0 ? k : pend_at(o->seq)); gs_lazy_stats[2]++; return 1;
        }
    }
    if (o->nleft <= 0) return 0;
    int w = 0, n0 = o->nleft;
    for (int i = 0; i < o->nleft; i++) if (!fullpage[o->left[i]]) o->left[w++] = o->left[i];
    o->nleft = w;
    if (!w) { pend_remove(k >= 0 ? k : pend_at(o->seq)); gs_lazy_stats[2]++; return 1; }
    return w != n0;
}
static int pend_older(int k, uint64_t bb, int lzr, int nx, int ny, int nw, int nh, const uint8_t *fullpage)
{
    return pend_older_(k, pend[k], bb, lzr, nx, ny, nw, nh, fullpage);
}
static int pend_at(uint32_t seq)                   /* (--pendix) pend[]'s index of the transfer with this seq */
{
    int lo = 0, hi = npend - 1;
    while (lo < hi) { int m = (lo + hi) >> 1; if (pend[m]->seq < seq) lo = m + 1; else hi = m; }
    return lo;
}
static size_t pend_dsz;                            /* (--pendslab: the next pend_add's data allocation, 0: not known) */
static uint64_t pend_H;                            /* (--sighash 2: the next pend_add's data hash, if pend_hok) */
static int pend_hok;
static void pend_add(uint64_t bb, uint64_t pos, uint64_t rg, uint8_t *data, size_t len, TmBuf *ref)
{
    GZ_SCOPE(pendadd);
    (void)B1C();
    B3C_ADD(B3C_PEND_ADD, 1);
    const int pix = ff12_pendix;
    Pend e;
    size_t dsz = pend_dsz;
    pend_dsz = 0;
    uint64_t dH = pend_H;
    int dhok = pend_hok;
    pend_hok = 0;
    if (pix > 0) {                                 /* (the fields pend_rect_pages / pend_bgeo read; the rest below) */
        e.bb = bb; e.pos = pos; e.rg = rg; e.data = data; e.len = len; e.ref = ref;
        e.pg = NULL; e.npg = 0; e.seq = 0; e.nlb = 0; e.pn = NULL; e.mark = 0; e.gmark = 0;
        e.slab = 0; e.dsz = 0; e.H = 0; e.hok = 0;
        memset(e.pgm, 0, sizeof e.pgm);
    } else {
        memset(&e, 0, sizeof e);
        e.bb = bb; e.pos = pos; e.rg = rg; e.data = data; e.len = len; e.ref = ref;
    }
    uint16_t pg[1024];
    uint8_t full[1024], fullpage_[512];
    uint8_t *fullpage = pix > 0 ? pix_full : fullpage_;
    int n = pend_rect_pages(&e, pg, full, 1024);
    e.nleft = n <= PEND_PAGES ? n : -1;
    if (e.nleft > 0) memcpy(e.left, pg, (size_t)n * sizeof pg[0]);
    if (pix <= 0) memset(fullpage, 0, 512);
    for (int j = 0; j < n; j++) if (full[j]) fullpage[pg[j]] = 1;
    /* older transfers: the pages this one rewrites entirely are not needed from them any more; one with none left is
       dropped (an older transfer always goes into memory before a newer one that overlaps it, so the result is the same) */
    int lzr = lazyrd_on(), nx = (int)((pos >> 32) & 2047), ny = (int)((pos >> 48) & 2047);
    int nw = (int)(rg & 4095), nh = (int)((rg >> 32) & 4095);
    gs_pend_scan[2] += (uint64_t)npend; gs_pend_scan[3]++;
    const int idx = pix > 0 && n > 0 && n < 1024 && !pend_nopg;   /* (--pendix: the index names every candidate) */
    int nc = 0;
    if (idx) {                                     /* the transfers on its pages, once each, newest first */
        uint32_t st = ++pix_stamp;
        for (int j = 0; j < n; j++)
            for (PNode *d = page_head[pg[j]]; d; d = d->next)
                if (d->e->mark != st) { d->e->mark = st; pix_cand[nc++] = d->e; }
        for (int a = 1; a < nc; a++) {             /* (by seq, descending: few) */
            Pend *x = pix_cand[a];
            int b = a - 1;
            while (b >= 0 && pix_cand[b]->seq < x->seq) { pix_cand[b + 1] = pix_cand[b]; b--; }
            pix_cand[b + 1] = x;
        }
    }
    if (idx && pix == 1) {
        gs_pix_st[0]++;
        gs_pix_st[2] += (uint64_t)nc;
        if (ff12_bui & 2)                          /* --bui bit 1 (lane BUI2): pend[]'s index looked up only for a transfer
                                                      dropped (a binary search of cold transfers per candidate before) */
            for (int c = 0; c < nc; c++) pend_older_(-1, pix_cand[c], bb, lzr, nx, ny, nw, nh, fullpage);
        else for (int c = 0; c < nc; c++) pend_older(pend_at(pix_cand[c]->seq), bb, lzr, nx, ny, nw, nh, fullpage);
    } else {
        if (pix == 1) gs_pix_st[1]++;
        for (int k = npend - 1; k >= 0; k--) {
            int named = idx && pend[k]->mark == pix_stamp;   /* (--pendix 2: the index found it) */
            if (pend_older(k, bb, lzr, nx, ny, nw, nh, fullpage) && idx && !named) {
                gs_pix_st[3]++;
                static int lim = 20;
                if (lim > 0) { lim--; LOG("PENDIX MISMATCH f%llu: the scan changed a pending transfer the page index did not name\n",
                                          (unsigned long long)hle_frame); }
            }
        }
    }
    if (pix > 0) {
        for (int j = 0; j < n; j++) fullpage[pg[j]] = 0;   /* (--pendix: back to all 0) */
        static uint64_t said;
        if (hle_frame / 600 != said) {
            said = hle_frame / 600;
            LOG("PENDIX f%llu: adds through the index %llu, full scans %llu, transfers visited by the index %llu, mismatches %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)gs_pix_st[0], (unsigned long long)gs_pix_st[1],
                (unsigned long long)gs_pix_st[2], (unsigned long long)gs_pix_st[3]);
        }
    }
    while (npend && (npend >= MAX_PEND || pend_bytes + len > (24u << 20))) {
        static int shown;
        if (shown < 40) {
            shown++;
            Pend *o = pend[0];
            LOG("LAZY cap (%d pending, %lu bytes): oldest dbp %04llx dbw %llu psm %llu at %llu,%llu %llux%llu, %d pages left\n", npend,
                (unsigned long)pend_bytes, (unsigned long long)((o->bb >> 32) & 0x3FFF), (unsigned long long)((o->bb >> 48) & 63),
                (unsigned long long)((o->bb >> 56) & 63), (unsigned long long)((o->pos >> 32) & 2047),
                (unsigned long long)((o->pos >> 48) & 2047), (unsigned long long)(o->rg & 4095),
                (unsigned long long)((o->rg >> 32) & 4095), o->nleft);
        }
        int w0 = gs_need_why;
        gs_need_why = 7;
        pend_apply(1);
        gs_need_why = w0;
    }
    Pend *ne;
    uint16_t *npg;
    PendSlab *sl = NULL;
    if (ff12_pendslab > 0 && n > 0 && n <= PEND_PAGES) {   /* (--pendslab) */
        if (ps_free) { sl = ps_free; ps_free = sl->next; ps_nfree--; B3C_ADD(B3C_PEND_SLAB, 1); }
        else sl = malloc(sizeof *sl);
    }
    if (sl) { ne = &sl->e; npg = sl->pg; }
    else {
        ne = malloc(sizeof *ne);
        npg = n > 0 ? malloc((size_t)n * sizeof *npg) : NULL;
    }
    if (!ne || (n > 0 && !npg)) {                  /* no memory: swizzled now */
        if (!sl) { free(ne); free(npg); }
        uint64_t sbb = gs_regs.bitbltbuf, spos = gs_regs.trxpos, srg = gs_regs.trxreg;
        int sx = trx_x, sy = trx_y, sa = trx_active, snb = trx_nbits;
        uint64_t sbits = trx_bits;
        gs_regs.bitbltbuf = bb; gs_regs.trxpos = pos; gs_regs.trxreg = rg;
        trx_x = nx; trx_y = ny; trx_active = 1; trx_nbits = 0; trx_bits = 0;
        trx_data_mem(data, (uint32_t)len);
        gs_regs.bitbltbuf = sbb; gs_regs.trxpos = spos; gs_regs.trxreg = srg;
        trx_x = sx; trx_y = sy; trx_active = sa; trx_nbits = snb; trx_bits = sbits;
        if (ref) ff12_tm_unref(ref);
        else free(data);
        return;
    }
    if (n > 0) memcpy(npg, pg, (size_t)n * sizeof *npg);
    e.pg = npg;
    e.npg = n;
    e.slab = sl != NULL;
    e.dsz = ref ? 0 : dsz;
    e.H = dH; e.hok = dhok;
    e.seq = ++gseq;
    for (int i = 0; i < n; i++) e.pgm[pg[i] >> 6] |= 1ull << (pg[i] & 63);
    {
        BGeo g;
        pend_bgeo(&e, &g);
        e.nlb = (g.bx1 - g.bx0 + 1) * (g.by1 - g.by0 + 1);
    }
    *ne = e;
    if (pix > 0) {                                 /* (--pendix: into its pages' lists) */
        ne->pn = sl ? sl->pn : n > 0 && n < 1024 ? malloc((size_t)n * sizeof(PNode)) : NULL;
        if (ne->pn)
            for (int i = 0; i < n; i++) {
                PNode *d = &ne->pn[i];
                d->e = ne; d->prev = NULL; d->next = page_head[pg[i]];
                if (d->next) d->next->prev = d;
                page_head[pg[i]] = d;
            }
        else pend_nopg++;
    }
    pend[npend++] = ne;
    if (gsmem_on()) pend_owe(ne, +1);
    pend_bytes += len;
    if ((uint64_t)npend > gs_pend_scan[4]) gs_pend_scan[4] = (uint64_t)npend;
    if ((uint64_t)pend_bytes > gs_pend_scan[5]) gs_pend_scan[5] = (uint64_t)pend_bytes;
    pend_count(&e, +1);
    gs_lazy_stats[0]++;
}

/* debug: FF12_UPSRC=<first frame>[:<frames>]: each host -> local transfer with the EE address its data came from */
static int src_pending, src_path;
static void src_log(const uint8_t *p)
{
    static long long from = -2, upto;
    if (from == -2) {
        const char *e = getenv("FF12_UPSRC"), *c = e ? strchr(e, ':') : NULL;
        from = e ? atoll(e) : -1;
        upto = c ? from + atoll(c + 1) : from + 2;
    }
    src_pending = 0;
    if (from < 0 || (long long)hle_frame < from || (long long)hle_frame >= upto) return;
    uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg, pos = gs_regs.trxpos;
    extern const uint8_t *ff12_direct_buf, *ff12_direct_src;
    if (src_path == 2 && ff12_direct_buf && ff12_direct_src) p = ff12_direct_src + (p - ff12_direct_buf);
    long long ea = p >= hle_ram && p < hle_ram + HLE_RAM_SIZE ? (long long)(p - hle_ram) : -1;
    LOG("UPSRC f%llu path %d: dst %04x bw %u psm %u (%u,%u) %ux%u <- EE %08llx%s\n", (unsigned long long)hle_frame, src_path,
        (unsigned)((bb >> 32) & 0x3FFF), (unsigned)((bb >> 48) & 63), (unsigned)((bb >> 56) & 63),
        (unsigned)((pos >> 32) & 2047), (unsigned)((pos >> 48) & 2047), (unsigned)(rg & 4095), (unsigned)((rg >> 32) & 4095),
        ea < 0 ? 0ull : (unsigned long long)ea, ea < 0 ? " (not EE RAM)" : "");
}

/* small transfers stay pending while fewer than this are (FF12_LAZYQ; the queue holds MAX_PEND) */
static int lazyq(void)
{
    static int q = -1;
    if (q < 0) { const char *e = getenv("FF12_LAZYQ"); q = e ? atoi(e) : 128; }
    return q;
}
/* a host -> local transfer begins (TRXDIR): the destination becomes memory's, and the capture of its data for the
   GPU (pending or written at once); tpath / tord: its PATH and number there (--b2tex: also run late for a deferred
   transfer, its registers set as they were) */
static int usk_try(int tpath, uint32_t tord);
/* debug: FF12_USKLOG=<first frame>:<frames>[,...] (up to 4 windows): each host -> local transfer's end with its
   --upskip verdict (USKLOG lines: the source tag, PATH, destination, hash, the check's verdict ff12_usk_why (-1: not
   checked), the record's and the block's generations, the generation it wrote) */
static int usk_lw = -1;
static uint32_t usk_lrG, usk_lwG;
static int usk_logon(void)
{
    static int nw = -1;
    static long long from[4], upto[4];
    if (nw < 0) {
        const char *e = getenv("FF12_USKLOG");
        for (nw = 0; e && *e && nw < 4; nw++) {
            const char *c = strchr(e, ':'), *n = strchr(e, ',');
            from[nw] = atoll(e);
            upto[nw] = from[nw] + (c && (!n || c < n) ? atoll(c + 1) : 2);
            e = n ? n + 1 : NULL;
        }
    }
    for (int i = 0; i < nw; i++)
        if ((long long)hle_frame >= from[i] && (long long)hle_frame < upto[i]) return 1;
    return 0;
}
static void usk_log(const char *what, uint64_t bb, uint64_t pos, uint64_t rg, int path, int hk, uint64_t H, uint32_t G)
{
    if (!usk_logon()) return;
    extern const char *ff12_gsp_tag_name(uint16_t tag, char *b, size_t n);
    char nm[96];
    LOG("USKLOG f%llu %s %s p%d dst %04x bw %u psm %u (%u,%u) %ux%u H %016llx%s why %d rG %u wG %u G %u\n",
        (unsigned long long)hle_frame, what, ff12_gsp_on ? ff12_gsp_tag_name(ff12_gsp_tag, nm, sizeof nm) : "-", path,
        (unsigned)((bb >> 32) & 0x3FFF), (unsigned)((bb >> 48) & 63), (unsigned)((bb >> 56) & 63),
        (unsigned)((pos >> 32) & 2047), (unsigned)((pos >> 48) & 2047), (unsigned)(rg & 4095), (unsigned)((rg >> 32) & 4095),
        (unsigned long long)H, hk ? "" : "?", usk_lw, usk_lrG, usk_lwG, G);
}
static int usk_live;                               /* --upskip: the transfer in progress is skipped (data captured only) */
/* --upskip 3: the transfer in progress would be skipped (as 2): it is taken, and its result compared with what was
   there before (the skip's prediction: nothing changes); usk_cH: the record's hash (a skip needs it at the end) */
static int usk_chk, usk_cn;
static uint64_t usk_cH;
static uint32_t *usk_cpre, *usk_cpost;
#define USK_CMAX (1 << 20)
uint64_t ff12_usk_cst[4];                          /* [0] compared, [1] mismatches, [2] not compared (other data at the
                                                      end: no skip), [3] not compared (incomplete, too large) */
int ff12_gpu_usk_snap(uint64_t bb, uint64_t pos, uint64_t rg, uint32_t *px, int max, int pre);
static void usk_check_end(uint64_t bb, uint64_t pos, uint64_t rg, int hok, uint64_t H)
{
    usk_chk = 0;
    if (!hok || H != usk_cH) { ff12_usk_cst[2]++; return; }
    int n = ff12_gpu_usk_snap(bb, pos, rg, usk_cpost, USK_CMAX, 0);
    if (n < 0) { ff12_usk_cst[3]++; return; }
    ff12_usk_cst[0]++;
    if (n == usk_cn && !memcmp(usk_cpre, usk_cpost, (size_t)n * 4)) return;
    int at = 0;
    while (at < n && at < usk_cn && usk_cpre[at] == usk_cpost[at]) at++;
    if (ff12_usk_cst[1]++ < 20)
        LOG("GS upskip check f%llu: MISMATCH dst %04x bw %u psm %u (%u,%u) %ux%u: %d / %d words, first at %d (%08x -> %08x)\n",
            (unsigned long long)hle_frame, (unsigned)((bb >> 32) & 0x3FFF), (unsigned)((bb >> 48) & 63),
            (unsigned)((bb >> 56) & 63), (unsigned)((pos >> 32) & 2047), (unsigned)((pos >> 48) & 2047),
            (unsigned)(rg & 4095), (unsigned)((rg >> 32) & 4095), usk_cn, n, at, at < usk_cn ? usk_cpre[at] : 0u,
            at < n ? usk_cpost[at] : 0u);
}
static uint32_t cap_G;                             /* --upskip: the write generation of the capture's TRXDIR (0: none) */
static void trx_dir0(int tpath, uint32_t tord)
{
    GZ_SCOPE(updir0);
    B3F_TICK();
    B3C_ADD(B3C_TRX, 1);
    uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg;
    cap_G = 0;
    usk_lw = -1;
    if (usk_chk) { usk_chk = 0; ff12_usk_cst[3]++; }   /* (--upskip 3: the one before never completed) */
    if (usk_try(tpath, tord)) return;
    ff12_gpu_mem_written((uint32_t)((bb >> 32) & 0x3FFF), (uint32_t)((bb >> 48) & 63), (int)((bb >> 56) & 63), trx_x,
                         trx_y, (int)(rg & 4095), (int)((rg >> 32) & 4095));
    {
        extern uint32_t ff12_gpu_upskip_gen(void);
        cap_G = ff12_gpu_upskip_gen();
    }
    cap_len = 0;
    if (ff12_gpu_on) {                         /* capture the data linearly for the GPU's textures */
        size_t n = ((size_t)(rg & 4095) * (size_t)((rg >> 32) & 4095) * (size_t)psm_bits((int)((bb >> 56) & 63)) + 7) / 8;
        if (n && n <= (8u << 20)) {
            if (n > cap_max) cap_grow(n);
            if (cap) {
                cap_len = n; cap_n = 0; cap_bb = bb; cap_rg = rg; cap_pos = gs_regs.trxpos;
                cap_path = tpath; cap_ord = tord; cap_pure = tord != 0;
                ff12_in_trx[1] += n;
            }
        }
    }
    ff12_in_trx[0]++;
    if (lazy_on < 0) lazy_on = getenv("FF12_NO_LAZY") == NULL;
    /* GPU on: kept as it comes, swizzled when memory is read; small ones (CLUTs, which never cover whole pages and
       are read at once) go in now */
    int rw_ = (int)(rg & 4095), rh_ = (int)((rg >> 32) & 4095), rp_ = (int)((bb >> 56) & 63);
    int clut_shape = (rp_ == CT32 || rp_ == CT16 || rp_ == CT16S) && ((rw_ == 16 && rh_ == 16) || (rw_ == 8 && rh_ == 2));
    cap_defer = cap_len && lazy_on && (cap_len >= 4096 ||
                (npend < lazyq() && lazyrd_on() && (clut_shape || gs_lazyrd == 2)));
    /* (--lazyrd 1: CLUTs pending too; 2: every small transfer; while the queue is less than half full - a re-sent
       one is usually replaced before anything reads it) */
    BGeo wg;
    int wtab = 0;
    if (gsmem_on()) {                          /* --gsmem: only transfers with a precise block grid stay pending */
        wtab = bgeo((uint32_t)((bb >> 32) & 0x3FFF), (uint32_t)((bb >> 48) & 63), rp_, trx_x, trx_y, rw_, rh_, &wg);
        if ((!wtab || !wg.precise) && cap_defer) {
            static int lim = -1;               /* debug: FF12_GSMEM_LOG: transfers kept from pending (40) */
            if (lim < 0) lim = getenv("FF12_GSMEM_LOG") ? 40 : 0;
            if (lim > 0) {
                lim--;
                LOG("GSMEM f%llu: not pending (no precise grid): dbp %04llx dbw %llu psm %d at %d,%d %dx%d\n",
                    (unsigned long long)hle_frame, (unsigned long long)((bb >> 32) & 0x3FFF),
                    (unsigned long long)((bb >> 48) & 63), rp_, trx_x, trx_y, rw_, rh_);
            }
            cap_defer = 0;
        }
    }
    if (cap_defer && cap_len < 4096) gs_lazyrd_stats[2]++;
    if (!cap_defer && gsmem_on()) {            /* written now: the blocks it writes in part get what is owed there
                                                  first; those it writes whole are its own (older writes skip them) */
        if (npend) {
            int keeps = rp_ == CT24 || rp_ == Z24 || rp_ == T8H || rp_ == T4HL || rp_ == T4HH;
            if (wtab && wg.precise) {
                for (int by = wg.by0; by <= wg.by1; by++)
                    for (int bx = wg.bx0; bx <= wg.bx1; bx++) {
                        int whole = !keeps && (bx << wg.bxs) >= trx_x && ((bx + 1) << wg.bxs) <= trx_x + rw_ &&
                                    (by << wg.bys) >= trx_y && ((by + 1) << wg.bys) <= trx_y + rh_;
                        if (whole) gs_gsmem_stats[3]++;
                        else gw_add(bg_at(&wg, bx, by));
                    }
            } else {
                gs_gsmem_stats[7]++;
                gw_rect((uint32_t)((bb >> 32) & 0x3FFF), (uint32_t)((bb >> 48) & 63), rp_, trx_x, trx_y, rw_, rh_);
            }
            gs_gsmem_stats[4] += (uint64_t)gw_n;
            gs_need_why = 6;
            gs_rq_calls[6]++;
            gsm_flush();
            gs_need_why = 0;
            gw_clear();
        }
        if (wtab && wg.precise) {              /* its blocks: its number (after what the flush gave) */
            uint32_t s = ++gseq;
            for (int by = wg.by0; by <= wg.by1; by++)
                for (int bx = wg.bx0; bx <= wg.bx1; bx++) {
                    uint32_t a = bg_at(&wg, bx, by);
                    blk_mseq[a] = s;
                    blk_owed[a] = 0;           /* (what was owed in part went in above; whole: skipped for good) */
                }
        }
        dw_on = 1;
    } else if (!cap_defer) {                   /* written now: older pending transfers on those pages go in first */
        gs_need_why = 6;
        gs_mem_need((uint32_t)((bb >> 32) & 0x3FFF), (uint32_t)((bb >> 48) & 63), (int)((bb >> 56) & 63), trx_x, trx_y,
                    (int)(rg & 4095), (int)((rg >> 32) & 4095));
        gs_need_why = 0;
    }
}

/* ---- --b2tex N (host FF12_B2TEX=N; default 0; work/b2tex/B2TEX.md): host -> local transfers kept as they came - not
   written into memory, named, versioned or tracked by the GS model - until something of the GS model reads or writes
   their pages ("deferred"). A batch that samples a T8 / T4 texture whose sampled blocks were all written whole by
   deferred transfers takes a GPU texture named by those transfers' identity (their data's hash and layout: ff12_gpu.c
   b2t_tex, decoded once from their bytes, by the sampling TEX0); a CLUT load whose entries one deferred transfer wrote
   reads them from its bytes. Any other reader or writer of those pages - a texture lookup by the GS model, a CLUT load
   from elsewhere, a copy, another transfer, a new render target, a memory dump, the display - first has them run
   through the GS model's own transfer path (trx_dir0 + trx_data), oldest first, as if they came then ("materialised").
   Exact: the GS model sees, page by page, the same writes in the same order; only their time moves past work that does
   not touch those pages. The flush a transfer makes when it begins (ff12_gpu_mem_written: queued draws first) is made
   when it comes, so batches and draws are unchanged. A deferred transfer that a newer one of the same buffer covers is
   dropped (memory ends the same). Eligible: PATH2 / PATH3 IMAGE data, CT32 / CT16 / CT16S / T8 / T4 with a precise block
   grid, pages that no render target owns or covers, no GPU copy pending, no write-through pending (ff12_gpu_b2t_ok). */
int ff12_b2tex = -1;                               /* --b2tex N (pack_main.c); -1: host FF12_B2TEX */
int gs_b2t_state = -1;                             /* 0 off, 1 on */
int ff12_b2t_noflush;                              /* ff12_gpu.c: mem_written leaves the queued batch (its flush was made
                                                      when the transfer came) */
static int b2t_busy;                               /* materialising: the hooks do nothing */
static int b2t_chk;                                /* FF12_B2TEX_CHECK=1[:<from frame>] */
static long long b2t_chk_from;
int gs_b2t_dbg;                                    /* host debug FF12_B2TEX_DBG bits: 1 no textures by identity, 2 no
                                                      CLUT from deferred data, 4 nothing dropped */
static int b2t_hforce, b2t_hok;                    /* materialising: the producer's hash as taken when it came */
static uint64_t b2t_hH;
typedef struct {
    uint64_t bb, pos, rg;
    uint8_t *data;                                 /* its bytes, linear, as they came */
    TmBuf *ref;                                    /* --texmgr 2: data is this copy's (a reference held); else malloc'd */
    size_t len;
    int path;
    uint32_t ord;
    int hok;                                       /* H is the producer's hash of data (--intake) */
    int hset;                                      /* H known (hok, or hashed here when first needed) */
    uint64_t H;
    uint64_t pm[8];                                /* its pages */
    int slot;                                      /* its number in blk_def (1 .. MAX_DEF) */
    int kind;                                      /* 0 a T8 / T4 texture, 1 a CLUT (CT32 / CT16 16 x 16 or 8 x 2), 2 a CT32 /
                                                      CT16 image up to 256 x 256 */
    int used;                                      /* its data were taken by identity (a texture, a CLUT load) */
    uint32_t mark;                                 /* (b2t_finish: met already) */
    int aligned;                                   /* its rectangle is whole blocks of its grid */
    int left;                                      /* its blocks no newer one has written whole (while it was the
                                                      newest there; 0: dropped) */
    int lost;                                      /* its blocks a newer one has written (whole or in part) */
    BGeo g;
} Def;
#define MAX_DEF 256
static Def *defs[MAX_DEF];                         /* oldest first */
static Def *def_slot[MAX_DEF + 1];
static int def_free_n = -1;
static uint16_t def_free_l[MAX_DEF];
static uint16_t blk_def[16384];                    /* the newest deferred transfer that writes each block (slot; 0 none) */
static uint64_t def_pm[8];                         /* their pages */
static uint16_t def_pgc[512];                      /* deferred transfers on each page (def_pm: the pages with some) */
static Def *def_spare;                             /* Def structures to reuse (a list through ->data) */
/* --b2tex adapts (exact either way): per kind, the outcome of the last deferred transfers - dropped or taken by identity
   (worth it) against taken into the GS model unused (the GS model's path plus the deferral's cost). When most are
   unused, transfers of that kind are not deferred for a while (the intro's storybook, menus), then tried again. */
static struct { uint32_t good, bad, streak; uint64_t until; } b2t_ad[3];
#define B2T_AD_N 256                               /* outcomes judged at a time */
#define B2T_AD_PAUSE 64                            /* vblanks that kind is not deferred after a bad judgement (doubled
                                                      for each further one in a row, up to 8 x) */
static size_t def_own;                             /* bytes of their own copies (not references) */
static uint32_t def_gen;                           /* bumped when the deferred transfers change (gs_b2t_query's memo) */
static uint64_t defc_pm[8];                        /* the transfer being taken: its pages and grid */
static BGeo defc_g;
static int defc_kind;
/* [0] deferred, [1] their bytes, [2] dropped (a newer one covered them), [3] materialised, [4] their bytes, [5] taken
   whole after all (incomplete, other data), [6] not eligible: pages (render target, copy, write-through), [7] not
   eligible: format / grid / size / path, [8] CLUT loads from deferred data, [9] GS-side hashes (bytes), [10] decodes
   from deferred data (texels), [11] most deferred, [12] most own bytes */
uint64_t gs_b2t_st[16];
uint64_t gs_b2t_by[8];                             /* transfers materialised by asker (gs_b2t_why) */
uint64_t gs_b2t_ad[6];                             /* adaptation: pauses (T8 / T4, CLUTs, CT images), transfers not
                                                      deferred while paused (the same kinds) */
static void trx_data(const uint8_t *p, uint32_t nbytes);
static void b2t_need_pm(const uint64_t *want, int why);

static int b2t_on(void)
{
    if (gs_b2t_state >= 0) return gs_b2t_state;
    if (ff12_b2tex < 0) { const char *e = getenv("FF12_B2TEX"); ff12_b2tex = e ? atoi(e) : 0; }
    gs_b2t_state = ff12_b2tex > 0;
    b2t_chk = getenv("FF12_B2TEX_CHECK") != NULL;
    if (b2t_chk && strchr(getenv("FF12_B2TEX_CHECK"), ':')) b2t_chk_from = atoll(strchr(getenv("FF12_B2TEX_CHECK"), ':') + 1);
    { const char *e = getenv("FF12_B2TEX_DBG"); gs_b2t_dbg = e ? atoi(e) : 0; }
    if (gs_b2t_state)
        LOG("GS: --b2tex %d: transfers kept as they came until the GS model needs their pages; T8 / T4 textures of their "
            "data by their identity%s\n", ff12_b2tex, b2t_chk ? " (FF12_B2TEX_CHECK: each compared with GS memory's)" : "");
    return gs_b2t_state;
}
int gs_b2t_check(void) { return b2t_chk && (long long)hle_frame >= b2t_chk_from; }
static void pm_rect(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, uint64_t pm[8])
{
    memset(pm, 0, 8 * sizeof pm[0]);
    uint16_t pg[1024];
    int n = rect_pages(bp, bw, psm, x, y, w, h, pg, NULL, 1024);
    if (n >= 1024) { memset(pm, 0xFF, 8 * sizeof pm[0]); return; }   /* (conservative) */
    for (int i = 0; i < n; i++) pm[pg[i] >> 6] |= 1ull << (pg[i] & 63);
}
static int pm_any(const uint64_t *a, const uint64_t *b)
{
    uint64_t r = 0;
    for (int i = 0; i < 8; i++) r |= a[i] & b[i];
    return r != 0;
}
static void def_pm_add(const Def *d, int delta)  /* its pages into / out of def_pgc and def_pm */
{
    for (int i = 0; i < 8; i++)
        for (uint64_t m = d->pm[i]; m; m &= m - 1) {
            int p = i * 64 + __builtin_ctzll(m);
            def_pgc[p] = (uint16_t)(def_pgc[p] + delta);
            if (def_pgc[p]) def_pm[i] |= 1ull << (p & 63);
            else def_pm[i] &= ~(1ull << (p & 63));
        }
}
/* the outcome of a deferred transfer that leaves (dropped: 2, taken into the GS model: 1) for the adaptation */
static void def_outcome(const Def *d, int dropped)
{
    int k = d->kind;
    if (dropped || d->used) b2t_ad[k].good++;
    else b2t_ad[k].bad++;
    if (b2t_ad[k].good + b2t_ad[k].bad >= B2T_AD_N) {
        if (b2t_ad[k].bad * 8 > (b2t_ad[k].good + b2t_ad[k].bad) * 7 && !(gs_b2t_dbg & 256)) {   /* (7 in 8 unused) */
            /* longer after each bad judgement in a row: a scene with nothing to gain probes rarely; by time, so that a
               new scene is tried within ~8 s */
            b2t_ad[k].until = hle_frame + ((uint64_t)B2T_AD_PAUSE << (b2t_ad[k].streak < 3 ? b2t_ad[k].streak : 3));
            b2t_ad[k].streak++;
            gs_b2t_ad[k]++;
        } else b2t_ad[k].streak = 0;
        b2t_ad[k].good = b2t_ad[k].bad = 0;
    }
}
/* its blocks no longer its (it leaves) */
static void def_unmark(const Def *d)
{
    const BGeo *g = &d->g;
    for (int by = g->by0; by <= g->by1; by++)
        for (int bx = g->bx0; bx <= g->bx1; bx++) {
            uint32_t a = bg_at(g, bx, by);
            if (blk_def[a] == d->slot) blk_def[a] = 0;
        }
    def_slot[d->slot] = NULL;
    def_free_l[def_free_n++] = (uint16_t)d->slot;
    def_pm_add(d, -1);
}
static void def_release(Def *d)
{
    if (d->ref) ff12_tm_unref(d->ref);
    else { free(d->data); def_own -= d->len; }
    d->data = (uint8_t *)def_spare;                /* (kept for the next one) */
    def_spare = d;
}
/* the GS model takes one deferred transfer now (it has left the list): its TRXDIR as trx_start does it for a transfer
   to memory, then its data; everything of the transfer in progress (if any) kept aside */
static void def_apply(Def *d)
{
    uint64_t sr[4] = {gs_regs.bitbltbuf, gs_regs.trxpos, gs_regs.trxreg, gs_regs.trxdir};
    int sx = trx_x, sy = trx_y, sa = trx_active, snb = trx_nbits, sdw = dw_on, sgp = gif_cur_path, sfeed = trx_feed;
    uint64_t sbits = trx_bits;
    uint8_t *scap = cap;
    size_t slen = cap_len, sn = cap_n, smax = cap_max;
    uint64_t sbb = cap_bb, spos = cap_pos, srg = cap_rg;
    int sdefer = cap_defer, spath = cap_path, spure = cap_pure, sdcap = def_cap;
    uint32_t sord = cap_ord;
    TmBuf *sref = cap_ref, *sgref = gif_ref;
    const uint8_t *srp = cap_rp, *sbp = cap_bp;
    static uint8_t *spare;                         /* (a capture buffer kept for the next one) */
    static size_t spare_max;
    cap = spare; cap_max = spare_max; spare = NULL; spare_max = 0;
    cap_len = 0; cap_ref = NULL; cap_bp = NULL; def_cap = 0;
    b2t_busy++;
    ff12_b2t_noflush = 1;
    gs_regs.bitbltbuf = d->bb; gs_regs.trxpos = d->pos; gs_regs.trxreg = d->rg; gs_regs.trxdir = 0;
    trx_x = (int)((d->pos >> 32) & 2047); trx_y = (int)((d->pos >> 48) & 2047);
    trx_active = 1; trx_nbits = 0; trx_bits = 0; cap_defer = 0; dw_on = 0;
    gif_cur_path = d->path;
    trx_dir0(d->path, d->ord);
    b2t_hforce = 1; b2t_hok = d->hok; b2t_hH = d->H;
    gif_ref = d->ref; trx_feed = d->path;
    trx_data(d->data, (uint32_t)d->len);
    b2t_hforce = 0;
    spare = cap; spare_max = cap ? cap_max : 0;    /* (its capture buffer, unless a pending transfer took it) */
    ff12_b2t_noflush = 0;
    b2t_busy--;
    gs_regs.bitbltbuf = sr[0]; gs_regs.trxpos = sr[1]; gs_regs.trxreg = sr[2]; gs_regs.trxdir = sr[3];
    trx_x = sx; trx_y = sy; trx_active = sa; trx_nbits = snb; trx_bits = sbits; dw_on = sdw; gif_cur_path = sgp;
    trx_feed = sfeed;
    cap = scap; cap_len = slen; cap_n = sn; cap_max = smax; cap_bb = sbb; cap_pos = spos; cap_rg = srg;
    cap_defer = sdefer; cap_path = spath; cap_pure = spure; cap_ord = sord; cap_ref = sref; gif_ref = sgref; cap_rp = srp;
    cap_bp = sbp;
    def_cap = sdcap;
    gs_b2t_st[3]++;
    gs_b2t_st[4] += d->len;
    gs_b2t_by[gs_b2t_why & 7]++;
    def_release(d);
}
/* the deferred transfer being taken did not come whole as one (another TRXDIR, data of another PATH or HWREG, a reader
   in between): the GS model takes it now as a transfer begun here, with the data so far (then the rest as it comes) */
static void b2t_abort(void)
{
    def_cap = 0;
    size_t n = cap_n < cap_len ? cap_n : cap_len;
    uint8_t *tmp = n ? malloc(n) : NULL;
    if (tmp) memcpy(tmp, cap, n);
    else n = 0;
    uint64_t sr[4] = {gs_regs.bitbltbuf, gs_regs.trxpos, gs_regs.trxreg, gs_regs.trxdir};
    TmBuf *sgref = gif_ref;
    int sfeed = trx_feed, sgp = gif_cur_path, path = cap_path;
    b2t_need_pm(defc_pm, 1);                       /* older deferred transfers on its pages before it */
    gs_regs.bitbltbuf = cap_bb; gs_regs.trxpos = cap_pos; gs_regs.trxreg = cap_rg; gs_regs.trxdir = 0;
    trx_x = (int)((cap_pos >> 32) & 2047); trx_y = (int)((cap_pos >> 48) & 2047);
    trx_active = 1; trx_nbits = 0; trx_bits = 0; cap_defer = 0;
    cap_len = 0;
    gif_cur_path = path;
    b2t_busy++;
    ff12_b2t_noflush = 1;
    trx_dir0(path, cap_ord);
    ff12_b2t_noflush = 0;
    b2t_busy--;
    gif_ref = NULL; trx_feed = path;
    if (n) trx_data(tmp, (uint32_t)n);
    free(tmp);
    gs_regs.bitbltbuf = sr[0]; gs_regs.trxpos = sr[1]; gs_regs.trxreg = sr[2]; gs_regs.trxdir = sr[3];
    gif_ref = sgref; trx_feed = sfeed; gif_cur_path = sgp;
    gs_b2t_st[5]++;
}
/* the deferred transfers on these pages (and, oldest first, every older one that shares a page with them) into the GS
   model */
static void b2t_need_pm(const uint64_t *want, int why)
{
    if (def_cap) b2t_abort();
    if (!gs_b2t_ndef || b2t_busy || !pm_any(want, def_pm)) return;
    uint64_t w[8];
    memcpy(w, want, sizeof w);
    static uint8_t sel[MAX_DEF];
    for (int k = gs_b2t_ndef - 1; k >= 0; k--) {
        sel[k] = (uint8_t)pm_any(defs[k]->pm, w);
        if (sel[k]) for (int i = 0; i < 8; i++) w[i] |= defs[k]->pm[i];
    }
    Def *todo[MAX_DEF];
    int nt = 0, m = 0;
    for (int k = 0; k < gs_b2t_ndef; k++) {
        if (sel[k]) { todo[nt++] = defs[k]; def_unmark(defs[k]); def_outcome(defs[k], 0); }
        else defs[m++] = defs[k];
    }
    gs_b2t_ndef = m;
    def_gen++;
    int sw = gs_b2t_why;
    gs_b2t_why = why;
    for (int i = 0; i < nt; i++) def_apply(todo[i]);
    gs_b2t_why = sw;
}
void gs_b2t_need(uint32_t bp, uint32_t bw, int psm, int x, int y, int w, int h, int why)
{
    if (b2t_busy) return;
    if (def_cap) b2t_abort();
    if (!gs_b2t_ndef || w <= 0 || h <= 0) return;
    uint64_t pm[8];
    pm_rect(bp, bw, psm, x, y, w, h, pm);
    extern void ff12_gpu_b2t_rtpm(uint64_t *pm);
    ff12_gpu_b2t_rtpm(pm);                         /* (a target there may be read back: synced from memory first) */
    b2t_need_pm(pm, why);
}
void gs_b2t_need_pm(const uint64_t *pm, int why)
{
    if (b2t_busy) return;
    b2t_need_pm(pm, why);
}
void gs_b2t_need_all(int why)
{
    if (b2t_busy) return;
    uint64_t pm[8];
    memset(pm, 0xFF, sizeof pm);
    b2t_need_pm(pm, why);
}
/* ---- --upskip 1 (host FF12_UPSKIP=1; default 0): a host -> local transfer whose bytes its destination holds already
   (the same destination and size, the same --intake hash as the transfer that last wrote it there, and nothing has
   written those blocks or pages since: ff12_gpu_upskip_ok) is skipped whole - no flush of the queued draws, no page
   versions (no texture invalidation, no render-target page re-uploads), no swizzle, no pending transfer. Its data are
   captured only; at the end the hint is taken (all of the data from that PATH) and everything checked again with the
   hash (at the TRXDIR the hint is often not there yet: the producer has not seen the data), else (and when
   another TRXDIR comes first) the GS model takes it as b2t_abort does: as a transfer begun then, with its data.
   --upskip 2: as 1, and the destination's record may hold on a render target's page (whole blocks written through)
   and the records are set-associative (ff12_gpu.c). --upskip 3 (host check of 2; it reads targets back, slow): every
   transfer 2 would skip is taken, and
   memory's blocks it writes, the target pages it writes and those pages' bookkeeping (owner, page_mblk / page_pblk)
   are compared before and after with what the skip would leave (GS upskip 3 line: MISMATCHES, first 20 logged). The
   content hint is --intake's hash of the bytes (made on the producer side; for a --cchar3 / --uicache REF hit the
   producer hashes - or, --intake 2, compares with its copy - the bytes the VIF1 side replays from its store). */
int ff12_upskip = -1;
uint64_t ff12_usk_st[6];                           /* [0] skipped, [1] their bytes, [2] taken late (end: other data),
                                                      [3] taken late (incomplete) */
int ff12_gpu_upskip_ok(uint64_t bb, uint64_t pos, uint64_t rg, uint64_t H, int hk);
uint32_t ff12_gpu_upskip_gen(void);
extern uint32_t ff12_gs_ev;
extern uint64_t ff12_usk_tgt;
static int usk_k_ok;                               /* (--usk1chk, usk_finish) the TRXDIR's check passed, the hash known */
static uint64_t usk_k_H, usk_k_tgt;
static uint32_t usk_k_ev, usk_k_rec, usk_k_G;
uint32_t gs_b3_rec;                                /* GS-side records that do not bump ff12_gs_ev (B2, E4) */
static int usk_on(void)
{
    if (ff12_upskip < 0) { const char *e = getenv("FF12_UPSKIP"); ff12_upskip = e ? atoi(e) : FF12_DEF_UPSKIP; }
    return ff12_upskip > 0;
}
static int usk_try(int tpath, uint32_t tord)
{
    GZ_SCOPE(usk);
    if (!ff12_gpu_on || !usk_on() || !tord || (tpath != 2 && tpath != 3) || b2t_on() || !ff12_intake_on()) return 0;
    uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg, pos = gs_regs.trxpos;
    size_t n = ((size_t)(rg & 4095) * (size_t)((rg >> 32) & 4095) * (size_t)psm_bits((int)((bb >> 56) & 63)) + 7) / 8;
    uint64_t H = 0;
    if (!n || n > (8u << 20)) return 0;
    ff12_usk_st[4]++;
    /* the hint is there when the producer has the whole transfer already; else the data's hash is checked at the end */
    int hk = ff12_intake_take(tpath, tord, bb, pos, rg, n, &H);
    if (!hk) ff12_usk_st[5]++;
    if (n > cap_max) cap_grow(n);
    if (!cap) return 0;
    uint64_t tgt0 = ff12_usk_tgt;
    usk_k_ok = 0;
    if (!ff12_gpu_upskip_ok(bb, pos, rg, H, hk)) {
        extern int ff12_usk_why;
        extern uint32_t ff12_usk_wG, ff12_usk_rG;
        usk_lw = ff12_usk_why; usk_lrG = ff12_usk_rG; usk_lwG = ff12_usk_wG;
        return 0;
    }
    if (ff12_upskip == 3) {                        /* the check: taken, the result compared at its end */
        extern uint64_t ff12_usk_rH;
        usk_cH = ff12_usk_rH;
        if (!usk_cpre) { usk_cpre = malloc((size_t)USK_CMAX * 4); usk_cpost = malloc((size_t)USK_CMAX * 4); }
        usk_cn = usk_cpre && usk_cpost ?ff12_gpu_usk_snap(bb, pos, rg, usk_cpre, USK_CMAX, 1) : -1;
        if (usk_cn < 0) ff12_usk_cst[3]++;
        else usk_chk = 1;
        usk_lw = 0;
        return 0;
    }
    cap_len = n; cap_n = 0; cap_bb = bb; cap_rg = rg; cap_pos = pos;
    cap_path = tpath; cap_ord = tord; cap_pure = 1;
    cap_defer = 0;
    usk_live = 1;
    if (hk && ff12_usk1chk > 0) {                  /* (--usk1chk: what the end may take this check as) */
        usk_k_ok = 1; usk_k_H = H; usk_k_ev = ff12_gs_ev; usk_k_rec = gs_b3_rec; usk_k_G = ff12_gpu_upskip_gen();
        usk_k_tgt = ff12_usk_tgt - tgt0;
    }
    return 1;
}
/* a skipped transfer is not (another TRXDIR before its end; or at its end, the hint does not hold): the GS model takes
   it now as a transfer begun here, with the data so far (then the rest as it comes) */
static void usk_abort(void)
{
    usk_live = 0;
    size_t n = cap_n < cap_len ? cap_n : cap_len;
    uint8_t *tmp = n ? malloc(n) : NULL;
    if (tmp) memcpy(tmp, cap_ref ? cap_rp : cap_bp ? cap_bp : cap, n);
    else n = 0;
    cap_bp = NULL;
    if (cap_ref) { ff12_tm_unref(cap_ref); cap_ref = NULL; }
    uint64_t sr[4] = {gs_regs.bitbltbuf, gs_regs.trxpos, gs_regs.trxreg, gs_regs.trxdir};
    TmBuf *sgref = gif_ref;
    int sfeed = trx_feed, sgp = gif_cur_path, path = cap_path, pure = cap_pure;
    gs_regs.bitbltbuf = cap_bb; gs_regs.trxpos = cap_pos; gs_regs.trxreg = cap_rg; gs_regs.trxdir = 0;
    trx_x = (int)((cap_pos >> 32) & 2047); trx_y = (int)((cap_pos >> 48) & 2047);
    trx_active = 1; trx_nbits = 0; trx_bits = 0; cap_defer = 0;
    cap_len = 0;
    gif_cur_path = path;
    int son = ff12_upskip;
    ff12_upskip = 0;                               /* (not skipped again) */
    trx_dir0(path, cap_ord);
    ff12_upskip = son;
    gif_ref = NULL; trx_feed = pure ? path : -1;
    if (n) trx_data(tmp, (uint32_t)n);
    free(tmp);
    gs_regs.bitbltbuf = sr[0]; gs_regs.trxpos = sr[1]; gs_regs.trxreg = sr[2]; gs_regs.trxdir = sr[3];
    gif_ref = sgref; trx_feed = sfeed; gif_cur_path = sgp;
}
/* a skipped transfer's data are all here.
   --usk1chk (F2): the end's ff12_gpu_upskip_ok is the TRXDIR's again when that one was complete (the hash known then:
   it bumped ff12_gs_ev and counted the pass) and none of its inputs can have changed since. Its inputs (ff12_gpu.c):
   the write-through queue (wt_n), the shuffle queue (shuf_n), the destination's record (us_rec: written only at a
   transfer's end - another TRXDIR ends this one first), the queued batch (nbv / nnv, bkey), the lazy copies (ncpy_live,
   page_cpy), the targets (page_rt, rts), the block / page write generations (us_bgen, us_pgen), --mkdefer's pending
   page marks (MK_SYNC: made by flushes / draws), --c3's segments (c3_before_page: made by draws), the --upskip mode.
   Every one is changed only by GS-side work: a draw, a flush, a transfer or copy, a CLUT load, a read of GS memory, a
   target or display operation. Those all run through an ff12_gpu.c entry that bumps ff12_gs_ev, except B2 records
   (gs_b2_native) and E4 records (gs_e4_rec), which bump gs_b3_rec here; a memory write also bumps the upskip
   generation (ff12_gpu_upskip_gen). So with ff12_gs_ev, gs_b3_rec and the generation as the check left them, and the
   producer's hash the same, nothing ran in between: the check would give the same answer with the same side effects
   (the target-page lists rebuilt the same) - replayed here: ff12_gs_ev++, the pass counted, its target pages counted.
   2: both, the end's check made as before, LOUD when it disagrees */
static void usk_finish(void)
{
    uint64_t H2;
    B3C_ADD(B3C_USK_FIN, 1);
    int hok = cap_pure && ff12_intake_take(cap_path, cap_ord, cap_bb, cap_pos, cap_rg, cap_len, &H2);
    int one = 0;
    if (usk_k_ok) {
        usk_k_ok = 0;
        extern uint32_t ff12_gs_ev;
        one = hok && H2 == usk_k_H && ff12_gs_ev == usk_k_ev && gs_b3_rec == usk_k_rec && ff12_gpu_upskip_gen() == usk_k_G;
        if (one) B3C_ADD(B3C_USK_INV, 1);
    }
    int ok;
    if (one && ff12_usk1chk == 1) {                /* (the check's side effects, as it would make them) */
        extern uint32_t ff12_gs_ev;
        extern uint64_t ff12_usk_gst[4];
        extern int ff12_usk_why;
        ff12_gs_ev++;
        ff12_usk_gst[0]++;
        ff12_usk_tgt += usk_k_tgt;
        ff12_usk_why = 0;
        B3C_ADD(B3C_USK_ONE, 1);
        ok = 1;
    } else {
        GZ_SCOPE(usk2);
        ok = hok && ff12_gpu_upskip_ok(cap_bb, cap_pos, cap_rg, H2, 1);   /* (checked again: anything in between counts) */
        if (one && !ok) {
            B3C_ADD(B3C_USK_BAD, 1);
            static int lim = 20;
            if (lim > 0) { lim--; LOG("LOUD USK1CHK f%llu: the end's upskip check refused what the one check would pass\n",
                                      (unsigned long long)hle_frame); }
        }
    }
    if (ok) {
        extern void ff12_gpu_upskip_apply(void);
        if (ff12_upskip >= 2) ff12_gpu_upskip_apply();
        usk_live = 0;
        ff12_usk_st[0]++;
        ff12_usk_st[1] += cap_len;
        usk_lw = 0;
        usk_log("skip", cap_bb, cap_pos, cap_rg, cap_path, 1, H2, 0);
        cap_len = 0;
        cap_bp = NULL;
        if (cap_ref) { ff12_tm_unref(cap_ref); cap_ref = NULL; }
        trx_active = 0;
        return;
    }
    ff12_usk_st[2]++;
    usk_abort();
}
/* TRXDIR of a host -> local transfer: deferred (1), or 0 (the caller runs trx_dir0) */
static int b2t_defer(int tpath, uint32_t tord)
{
    if (!b2t_on() || !ff12_gpu_on || b2t_busy) return 0;
    if (lazy_on < 0) lazy_on = getenv("FF12_NO_LAZY") == NULL;
    uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg;
    int psm = (int)((bb >> 56) & 63), w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
    uint32_t dbp = (uint32_t)((bb >> 32) & 0x3FFF), dbw = (uint32_t)((bb >> 48) & 63);
    size_t n = ((size_t)w * (size_t)h * (size_t)psm_bits(psm) + 7) / 8;
    BGeo g;
    /* what can be taken by identity: T8 / T4 textures, CLUTs (16 x 16 or 8 x 2 at a buffer's origin), CT32 / CT16 images
       up to 256 x 256 (sampled as T8 / T4 in 3D); not larger ones (frames, FMV: only the GS model reads those) */
    int ct = psm == CT32 || psm == CT16 || psm == CT16S;
    int kind = psm == T8 || psm == T4 ? 0 : ct && trx_x == 0 && trx_y == 0 && ((w == 16 && h == 16) || (w == 8 && h == 2)) ? 1
             : ct && w <= 256 && h <= 256 ? 2 : -1;   /* (2: a CT32 / CT16 image a T8 / T4 texture may sample - adapted
                                                         like the rest; never a frame-sized one: FMV, the storybook) */
    if (!lazy_on || (tpath != 2 && tpath != 3) || !tord || w <= 0 || h <= 0 || n > (8u << 20) || kind < 0) { gs_b2t_st[7]++; return 0; }
    if (hle_frame < b2t_ad[kind].until) { gs_b2t_ad[3 + kind]++; return 0; }   /* (adapting: not now) */
    if (!bgeo(dbp, dbw, psm, trx_x, trx_y, w, h, &g) || !g.precise) { gs_b2t_st[7]++; return 0; }
    uint64_t pm[8];
    pm_rect(dbp, dbw, psm, trx_x, trx_y, w, h, pm);
    extern int ff12_gpu_b2t_ok(const uint64_t *pm);
    if (!ff12_gpu_b2t_ok(pm)) { gs_b2t_st[6]++; return 0; }
    if (n > cap_max) cap_grow(n);
    if (!cap) return 0;
    extern void ff12_gpu_b2t_begin(void);
    ff12_gpu_b2t_begin();                          /* as ff12_gpu_mem_written begins: the queued draws first */
    if (!ff12_gpu_b2t_ok(pm)) {                    /* those draws took one of its pages: the GS model takes it now (as
                                                      trx_start would, its flush made) */
        gs_b2t_st[6]++;
        gs_b2t_need(dbp, dbw, psm, trx_x, trx_y, w, h, 1);
        ff12_b2t_noflush = 1;
        trx_dir0(tpath, tord);
        ff12_b2t_noflush = 0;
        return 1;
    }
    cap_len = n; cap_n = 0; cap_bb = bb; cap_rg = rg; cap_pos = gs_regs.trxpos;
    cap_path = tpath; cap_ord = tord; cap_pure = 1;
    ff12_in_trx[1] += n;
    ff12_in_trx[0]++;
    cap_defer = 1;                                 /* (trx_data: captured, not written) */
    def_cap = 1;
    memcpy(defc_pm, pm, sizeof pm);
    defc_g = g;
    defc_kind = kind;
    return 1;
}
/* the deferred transfer's data are all here: into the list */
static void b2t_finish(void)
{
    if (def_free_n < 0) { for (int i = 0; i < MAX_DEF; i++) def_free_l[i] = (uint16_t)(MAX_DEF - i); def_free_n = MAX_DEF; }
    Def *d = NULL;
    if (def_free_n) {
        if (def_spare) { d = def_spare; def_spare = (Def *)d->data; memset(d, 0, sizeof *d); }
        else d = calloc(1, sizeof *d);
    }
    if (!d) { b2t_abort(); return; }               /* (no memory, no number: the GS model takes it now) */
    uint64_t bb = cap_bb, rg = cap_rg, pos = cap_pos;
    size_t len = cap_len;
    def_cap = 0;
    if (ff12_intake_on()) {                        /* the producer's hash, taken now (as trx_data would) */
        d->hok = cap_pure && ff12_intake_take(cap_path, cap_ord, bb, pos, rg, len, &d->H);
        ff12_in_trx[d->hok ? 3 : 4]++;
    }
    d->hset = d->hok;
    if (cap_ref) { d->ref = cap_ref; d->data = (uint8_t *)cap_rp; cap_ref = NULL; }
    else { d->data = cap; cap = NULL; cap_max = 0; def_own += len; }
    d->bb = bb; d->pos = pos; d->rg = rg; d->len = len; d->path = cap_path; d->ord = cap_ord;
    memcpy(d->pm, defc_pm, sizeof d->pm);
    d->g = defc_g;
    d->kind = defc_kind;
    {
        const BGeo *g = &d->g;
        int bwid = 1 << g->bxs, bhgt = 1 << g->bys;
        d->aligned = !(g->x & (bwid - 1)) && !(g->y & (bhgt - 1)) && !(g->w & (bwid - 1)) && !(g->h & (bhgt - 1));
    }
    cap_len = 0; cap_defer = 0; trx_active = 0;
    /* the blocks it writes whole: an older one that was the newest there has one block less of its own; the older ones
       met (the newest on one of its blocks) are then dropped when none is left or when they are a rectangle of the same
       buffer inside this one's (memory ends the same without them) - no walk of the whole list */
    static uint32_t mk;
    Def *met[64];
    int nmet = 0, metfull = 0;
    mk++;
    {
        const BGeo *g = &d->g;
        int bwid = 1 << g->bxs, bhgt = 1 << g->bys;
        d->left = (g->bx1 - g->bx0 + 1) * (g->by1 - g->by0 + 1);
        for (int by = g->by0; by <= g->by1; by++)
            for (int bx = g->bx0; bx <= g->bx1; bx++) {
                uint32_t a = bg_at(g, bx, by);
                int X0 = bx * bwid, Y0 = by * bhgt;
                Def *o = blk_def[a] ? def_slot[blk_def[a]] : NULL;
                if (!o) continue;
                o->lost++;
                if (X0 >= g->x && Y0 >= g->y && X0 + bwid <= g->x + g->w && Y0 + bhgt <= g->y + g->h) o->left--;
                if (o->mark != mk) { o->mark = mk; if (nmet < 64) met[nmet++] = o; else metfull = 1; }
            }
    }
    const uint64_t DST = 0x3FFFFFFFull << 32;
    int nx = d->g.x, ny = d->g.y, nw = d->g.w, nh = d->g.h, ndrop = 0;
    for (int i = 0; i < nmet; i++) {
        Def *o = met[i];
        if (!(gs_b2t_dbg & 4) && (o->left <= 0 || (((o->bb ^ bb) & DST) == 0 && nx <= o->g.x && ny <= o->g.y &&
                                                   nx + nw >= o->g.x + o->g.w && ny + nh >= o->g.y + o->g.h))) {
            o->mark = ~0u;                         /* (dropped below) */
            ndrop++;
        }
    }
    (void)metfull;
    int m = 0;
    if (ndrop) {                                   /* (the list compacted only when something leaves) */
        for (int k = 0; k < gs_b2t_ndef; k++) {
            Def *o = defs[k];
            if (o->mark == ~0u) {
                def_unmark(o);
                def_outcome(o, 1);
                def_release(o);
                gs_b2t_st[2]++;
                continue;
            }
            defs[m++] = o;
        }
    } else m = gs_b2t_ndef;
    gs_b2t_ndef = m;
    d->slot = def_free_l[--def_free_n];
    def_slot[d->slot] = d;
    for (int by = d->g.by0; by <= d->g.by1; by++)
        for (int bx = d->g.bx0; bx <= d->g.bx1; bx++) blk_def[bg_at(&d->g, bx, by)] = (uint16_t)d->slot;
    defs[gs_b2t_ndef++] = d;
    def_pm_add(d, +1);
    def_gen++;
    gs_b2t_st[0]++;
    gs_b2t_st[1] += len;
    while (gs_b2t_ndef >= MAX_DEF - 8 || def_own > (16u << 20)) {   /* the oldest into the GS model */
        uint64_t pm[8];
        memcpy(pm, defs[0]->pm, sizeof pm);
        b2t_need_pm(pm, 6);
    }
    if ((uint64_t)gs_b2t_ndef > gs_b2t_st[11]) gs_b2t_st[11] = (uint64_t)gs_b2t_ndef;
    if ((uint64_t)def_own > gs_b2t_st[12]) gs_b2t_st[12] = (uint64_t)def_own;
}
static uint64_t b2t_mix(uint64_t a, uint64_t b) { a ^= b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2); return a * 0xFF51AFD7ED558CCDull; }
/* its identity: the data's hash and the transfer's layout (destination, rectangle) */
static uint64_t def_ident(Def *d)
{
    if (!d->hset) { d->H = ff12_img_hash(d->data, d->len); d->hset = 1; gs_b2t_st[9] += d->len; }
    return b2t_mix(b2t_mix(b2t_mix(d->H, d->bb & (0x3FFFFFFFull << 32)), d->pos & (0xFFFFFFFFull << 32)),
                   d->rg ^ (uint64_t)d->len << 13);
}
/* block (bx, by) of its grid: its pixels from its data into a 256-byte block as memory would hold them (blk_swz's
   places within the block) */
static void def_blk(const Def *e, int bx, int by, uint8_t *dst)
{
    const BGeo *g = &e->g;
    int X0 = bx << g->bxs, Y0 = by << g->bys, X1 = X0 + (1 << g->bxs), Y1 = Y0 + (1 << g->bys);
    if (X0 < g->x) X0 = g->x;
    if (Y0 < g->y) Y0 = g->y;
    if (X1 > g->x + g->w) X1 = g->x + g->w;
    if (Y1 > g->y + g->h) Y1 = g->y + g->h;
    const uint8_t *d = e->data;
    for (int y = Y0; y < Y1; y++) {
        size_t i = (size_t)(y - g->y) * (size_t)g->w + (size_t)(X0 - g->x);
        switch (g->psm) {
        case CT32: { const uint8_t *row = ct32[y & 7]; for (int x = X0; x < X1; x++, i++) memcpy(dst + 4 * row[x & 7], d + i * 4, 4); break; }
        case CT16: case CT16S: { const uint8_t *row = ct16[y & 7]; for (int x = X0; x < X1; x++, i++) memcpy(dst + 2 * row[x & 15], d + i * 2, 2); break; }
        case T8: { const uint8_t *row = ct8[y & 15]; for (int x = X0; x < X1; x++, i++) dst[row[x & 15]] = d[i]; break; }
        default: {                                 /* T4 */
            const uint16_t *row = ct4h[y & 7];
            uint32_t base = (y & 8) ? 256u : 0u;
            for (int x = X0; x < X1; x++, i++) {
                uint32_t a = base + row[x & 31], v = (d[i >> 1] >> ((i & 1) * 4)) & 15u;
                dst[a >> 1] = (uint8_t)((dst[a >> 1] & (0xF0 >> ((a & 1) * 4))) | (v << ((a & 1) * 4)));
            }
            break;
        }
        }
    }
}
/* block a of memory: the deferred transfer that writes it whole and is the newest there (NULL: none, or not whole) */
static Def *blk_whole(uint32_t a)
{
    Def *d = blk_def[a] ? def_slot[blk_def[a]] : NULL;
    if (!d) return NULL;
    int bx, by;
    if (!bg_inv(&d->g, a, &bx, &by)) return NULL;
    const BGeo *g = &d->g;
    int X0 = bx << g->bxs, Y0 = by << g->bys;
    if (X0 < g->x || Y0 < g->y || X0 + (1 << g->bxs) > g->x + g->w || Y0 + (1 << g->bys) > g->y + g->h) return NULL;
    return d;
}
/* block a's name as --texpool's texpool_image gives a block that transfer d writes whole (ff12_gpu.c tag_mix) */
static uint64_t def_bname(Def *d, uint32_t a)
{
    (void)def_ident(d);                            /* (its data's hash known) */
    uint64_t hb = b2t_mix(b2t_mix((uint64_t)((d->bb >> 48) & 63) | (uint64_t)((d->bb >> 56) & 63) << 8 |
                                  (uint64_t)d->g.x << 16 | (uint64_t)d->g.y << 32, (uint64_t)d->g.w | (uint64_t)d->g.h << 16),
                          d->H);
    return b2t_mix(hb, (a - (uint32_t)((d->bb >> 32) & 0x3FFF)) & 16383u) & ~(1ull << 63);
}
/* the whole texture's --texpool content name (ff12_gpu.c tex_cid, kta 0) when every block of it is written whole by
   deferred transfers (each the newest there), else 0 */
static uint64_t b2t_cid(uint32_t tbp, uint32_t tbw, int psm, int tw, int th)
{
    BGeo g;
    if (!bgeo(tbp, tbw, psm, 0, 0, tw, th, &g)) return 0;
    uint64_t h = b2t_mix((uint64_t)psm | (uint64_t)tbw << 8 | (uint64_t)tw << 16 | (uint64_t)th << 32, 0);
    for (int by = 0; by <= (th - 1) >> g.bys; by++)
        for (int bx = 0; bx <= (tw - 1) >> g.bxs; bx++) {
            uint32_t a = bg_at(&g, bx, by);
            Def *d = blk_whole(a);
            if (!d) return 0;
            h = b2t_mix(h, def_bname(d, a));
        }
    return h ? h : 1;
}
static Def *q_fast;                                /* gs_b2t_query's answer for gs_b2t_decode: one transfer of the same
                                                      layout (its data are the texels), else NULL (block by block) */
/* the blocks of rectangle C of a texture (tbp, tbw, psm) all written whole by deferred transfers, each the newest there:
   1 and *h their identity (each block's transfer and its place in it), 0 none of them deferred, -1 some only */
static int b2t_owned(uint32_t tbp, uint32_t tbw, int psm, const int *C, uint64_t *h)
{
    BGeo g;
    if (!bgeo(tbp, tbw, psm, C[0], C[1], C[2] - C[0], C[3] - C[1], &g) || !g.precise) return -1;
    int none = 0, some = 0;
    uint64_t x = *h;
    for (int by = g.by0; by <= g.by1; by++)
        for (int bx = g.bx0; bx <= g.bx1; bx++) {
            uint32_t a = bg_at(&g, bx, by);
            if (!blk_def[a]) { if (some) return -1; none++; continue; }
            if (none) return -1;
            some++;
            Def *d = blk_whole(a);
            if (!d) return -1;
            d->used = 1;
            x = b2t_mix(b2t_mix(x, def_ident(d)), (a - (uint32_t)((d->bb >> 32) & 0x3FFF)) & 16383u);
        }
    *h = x;
    return some ? 1 : 0;
}
/* the texels [c0, c1) x [r0, r1) of a T8 / T4 texture (tbp, tbw, tw x th): 0 none of their blocks deferred (the GS
   model has them), 1 all of them written whole by deferred transfers (the newest there): *key the identity of the
   texels of rectangle C (x0 y0 x1 y1, containing the asked one) that a decode by that key holds, -1 some only (the
   caller has the GS model take them). C is chosen to be the same for the batches that sample a texture: the one
   transfer of the texture's layout under it whole (its rectangle), else the whole texture, else the pages sampled,
   else the blocks sampled. */
int gs_b2t_query(uint32_t tbp, uint32_t tbw, int psm, int tw, int th, int c0, int c1, int r0, int r1, uint64_t *key, int *C,
                 uint64_t *cid)
{
    q_fast = NULL;
    *cid = 0;
    if (!gs_b2t_ndef || c1 <= c0 || r1 <= r0) return 0;
    uint64_t pm[8];
    pm_rect(tbp, tbw, psm, c0, r0, c1 - c0, r1 - r0, pm);
    if (!pm_any(pm, def_pm)) return 0;
    uint64_t tk = (uint64_t)tbp | (uint64_t)tbw << 14 | (uint64_t)psm << 20 | (uint64_t)tw << 26 | (uint64_t)th << 40;
    static struct { uint64_t tk, key, cid; int S[4], C[4], q; Def *fast; uint32_t gen; } memo[64];
    unsigned mi = (unsigned)((tk * 0x9E3779B97F4A7C15ull) >> 58);
    if (memo[mi].gen == def_gen && memo[mi].tk == tk && def_gen && !(gs_b2t_dbg & 16)) {
        int *M = memo[mi].C, *S = memo[mi].S;
        if (memo[mi].q == 1 && c0 >= M[0] && r0 >= M[1] && c1 <= M[2] && r1 <= M[3]) {
            memcpy(C, M, 4 * sizeof *C); *key = memo[mi].key; *cid = memo[mi].cid; q_fast = memo[mi].fast; gs_b2t_st[13]++;
            return 1;
        }
        if (memo[mi].q != 1 && S[0] == c0 && S[1] == r0 && S[2] == c1 && S[3] == r1) { gs_b2t_st[13]++; return memo[mi].q; }
    }
    gs_b2t_st[14]++;
    int q = -1;
    BGeo g;
    if (bgeo(tbp, tbw, psm, c0, r0, c1 - c0, r1 - r0, &g) && g.precise) {
        uint32_t a0 = bg_at(&g, g.bx0, g.by0);
        Def *d0 = blk_def[a0] ? def_slot[blk_def[a0]] : NULL;
        if (d0 && !(gs_b2t_dbg & 64) && !d0->lost && d0->aligned && (uint32_t)((d0->bb >> 32) & 0x3FFF) == tbp &&
            (uint32_t)((d0->bb >> 48) & 63) == tbw && (int)((d0->bb >> 56) & 63) == psm && d0->g.x <= c0 &&
            d0->g.y <= r0 && d0->g.x + d0->g.w >= c1 && d0->g.y + d0->g.h >= r1) {
            /* one transfer of this layout under all of it, no block of it written since: its rectangle */
            C[0] = d0->g.x; C[1] = d0->g.y;
            C[2] = d0->g.x + d0->g.w < tw ? d0->g.x + d0->g.w : tw;
            C[3] = d0->g.y + d0->g.h < th ? d0->g.y + d0->g.h : th;
            *key = b2t_mix(b2t_mix(def_ident(d0), tk), (uint64_t)C[0] | (uint64_t)C[1] << 16 | (uint64_t)C[2] << 32 |
                                                       (uint64_t)C[3] << 48);
            q_fast = d0;
            d0->used = 1;
            q = 1;
        } else {
            int pw, ph;
            gpage_dims(psm, &pw, &ph);
            int cand[3][4] = {{0, 0, tw, th},
                              {c0 / pw * pw, r0 / ph * ph, (c1 + pw - 1) / pw * pw, (r1 + ph - 1) / ph * ph},
                              {c0 >> g.bxs << g.bxs, r0 >> g.bys << g.bys, ((c1 - 1) >> g.bxs << g.bxs) + (1 << g.bxs),
                               ((r1 - 1) >> g.bys << g.bys) + (1 << g.bys)}};
            for (int k = 0; k < 3 && q != 1 && !(gs_b2t_dbg & 128); k++) {
                int *K = cand[k];
                if (K[2] > tw) K[2] = tw;
                if (K[3] > th) K[3] = th;
                if (k == 0 && (size_t)tw * (size_t)th > (512u * 512u)) continue;   /* (a large declared size: not whole) */
                uint64_t h = b2t_mix(tk, (uint64_t)K[0] | (uint64_t)K[1] << 16 | (uint64_t)K[2] << 32 | (uint64_t)K[3] << 48);
                int r = b2t_owned(tbp, tbw, psm, K, &h);
                if (r == 1) { memcpy(C, K, 4 * sizeof *C); *key = b2t_mix(h, 0xB2B2ull); q = 1; }
                else if (k == 2) q = r;            /* the blocks sampled: none deferred (0) or some (-1) */
            }
        }
    }
    if (q == 1 && C[0] == 0 && C[1] == 0 && C[2] == tw && C[3] == th) *cid = b2t_cid(tbp, tbw, psm, tw, th);
    memo[mi].tk = tk; memo[mi].gen = def_gen; memo[mi].q = q; memo[mi].fast = q_fast; memo[mi].cid = *cid;
    memo[mi].S[0] = c0; memo[mi].S[1] = r0; memo[mi].S[2] = c1; memo[mi].S[3] = r1;
    if (q == 1) { memcpy(memo[mi].C, C, 4 * sizeof *C); memo[mi].key = *key; }
    return q;
}
/* the indices of C (as gs_b2t_query answered just before) into out (stride bytes a row): T8 a byte, T4 0..15 */
void gs_b2t_decode(int psm, uint32_t tbp, uint32_t tbw, const int *C, uint8_t *out, int stride)
{
    int w = C[2] - C[0], h = C[3] - C[1];
    gs_b2t_st[10] += (uint64_t)w * (uint64_t)h;
    if (q_fast) {                                  /* the transfer's data are the texels */
        const Def *d = q_fast;
        for (int y = 0; y < h; y++) {
            uint8_t *o = out + (size_t)y * stride;
            size_t i = (size_t)(C[1] + y - d->g.y) * (size_t)d->g.w + (size_t)(C[0] - d->g.x);
            if (psm == T8) memcpy(o, d->data + i, (size_t)w);
            else for (int x = 0; x < w; x++, i++) o[x] = (uint8_t)((d->data[i >> 1] >> ((i & 1) * 4)) & 15);
        }
        return;
    }
    /* block by block: each block from its transfer's data as memory would hold it, then read as the texture */
    BGeo g;
    bgeo(tbp, tbw, psm, C[0], C[1], w, h, &g);
    int nb = (g.bx1 - g.bx0 + 1) * (g.by1 - g.by0 + 1);
    static uint8_t *ar;
    static int arn;
    static uint16_t amap[16384];
    if (nb > arn) { free(ar); ar = malloc((size_t)nb * 256); arn = ar ? nb : 0; }
    if (!ar) { memset(out, 0, (size_t)h * (size_t)stride); return; }
    int k = 0;
    for (int by = g.by0; by <= g.by1; by++)
        for (int bx = g.bx0; bx <= g.bx1; bx++) {
            uint32_t a = bg_at(&g, bx, by);
            Def *d = blk_whole(a);
            int dbx, dby;
            if (!d || amap[a] || !bg_inv(&d->g, a, &dbx, &dby)) continue;
            def_blk(d, dbx, dby, ar + (size_t)k * 256);
            amap[a] = (uint16_t)++k;
        }
    uint32_t pw = tbw >> 1 ? tbw >> 1 : 1;
    for (int yy = 0; yy < h; yy++) {
        int y = C[1] + yy;
        uint8_t *o = out + (size_t)yy * stride;
        for (int x = C[0]; x < C[2]; x++) {
            if (psm == T8) {
                uint32_t addr = ((tbp + ((uint32_t)(y >> 6) * pw + (uint32_t)(x >> 7)) * 32 + bt32[(y >> 4) & 3][(x >> 4) & 7]) * 256 +
                                 ct8[y & 15][x & 15]) & 0x3FFFFFu;
                uint16_t s = amap[(addr >> 8) & 16383u];
                o[x - C[0]] = s ? ar[(size_t)(s - 1) * 256 + (addr & 255)] : 0;
            } else {
                uint32_t a = ((tbp + ((uint32_t)(y >> 7) * pw + (uint32_t)(x >> 7)) * 32 + bt16[(y >> 4) & 7][(x >> 5) & 3]) * 512 +
                              ct4h[y & 7][x & 31] + ((y & 8) ? 256u : 0u)) & 0x7FFFFFu;
                uint16_t s = amap[(a >> 9) & 16383u];
                o[x - C[0]] = s ? (uint8_t)((ar[(size_t)(s - 1) * 256 + ((a & 511) >> 1)] >> ((a & 1) * 4)) & 15) : 0;
            }
        }
    }
    for (int by = g.by0; by <= g.by1; by++)
        for (int bx = g.bx0; bx <= g.bx1; bx++) amap[bg_at(&g, bx, by)] = 0;
}
int gs_b2t_fastq(void) { return q_fast != NULL; }
/* debug: the deferred transfers that own C's blocks */
void gs_b2t_describe(uint32_t tbp, uint32_t tbw, int psm, const int *C)
{
    BGeo g;
    if (!bgeo(tbp, tbw, psm, C[0], C[1], C[2] - C[0], C[3] - C[1], &g)) return;
    Def *seen[16];
    int ns = 0, nb = 0, none = 0;
    for (int by = g.by0; by <= g.by1; by++)
        for (int bx = g.bx0; bx <= g.bx1; bx++) {
            uint32_t a = bg_at(&g, bx, by);
            Def *d = blk_def[a] ? def_slot[blk_def[a]] : NULL;
            nb++;
            if (!d) { none++; continue; }
            int k = 0;
            while (k < ns && seen[k] != d) k++;
            if (k == ns && ns < 16) {
                seen[ns++] = d;
                LOG("  B2TEXLOG owner: dbp %04llx dbw %llu psm %llu at %d,%d %dx%d len %lu H %016llx hok %d lost %d left %d aligned %d path %d ord %u\n",
                    (unsigned long long)((d->bb >> 32) & 0x3FFF), (unsigned long long)((d->bb >> 48) & 63),
                    (unsigned long long)((d->bb >> 56) & 63), d->g.x, d->g.y, d->g.w, d->g.h, (unsigned long)d->len,
                    (unsigned long long)d->H, d->hok, d->lost, d->left, d->aligned, d->path, d->ord);
            }
        }
    LOG("  B2TEXLOG %d blocks, %d without a deferred transfer, %d deferred transfers in all\n", nb, none, gs_b2t_ndef);
}
/* debug (FF12_B2TEX_CHECK=2): C's indices from a scratch memory holding only the deferred transfers (oldest first,
   whole blocks as blk_swz writes them), read by gs_decode_index; how many differ from out */
uint64_t gs_b2t_selfcheck(int psm, uint32_t tbp, uint32_t tbw, const int *C, const uint8_t *out, int stride)
{
    static uint32_t *scr;
    if (!scr && !(scr = malloc(4u << 20))) return 0;
    memset(scr, 0, 4u << 20);
    for (int k = 0; k < gs_b2t_ndef; k++) {
        Def *d = defs[k];
        for (int by = d->g.by0; by <= d->g.by1; by++)
            for (int bx = d->g.bx0; bx <= d->g.bx1; bx++) def_blk(d, bx, by, (uint8_t *)scr + (size_t)bg_at(&d->g, bx, by) * 256);
    }
    int w = C[2] - C[0], h = C[3] - C[1];
    uint8_t *m = malloc((size_t)w * h);
    if (!m) return 0;
    uint32_t *keep = gs_mem;
    gs_mem = scr;
    gs_decode_index(psm, tbp, tbw, C[0], C[1], w, h, m, w);
    gs_mem = keep;
    uint64_t bad = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) bad += m[(size_t)y * w + x] != out[(size_t)y * stride + x];
    free(m);
    return bad;
}
/* a CLUT load (not CSM2) of w x h at cbp, format rpsm: its entries from a deferred transfer's data when that one wrote
   them all and is the newest on their blocks (*lin, *lst its row length; 1), else the deferred transfers on those pages
   into the GS model (0) */
static int b2t_clut(uint32_t cbp, int rpsm, int w, int h, const uint8_t **lin, int *lst, uint64_t *idk)
{
    if (def_cap) b2t_abort();
    if (!gs_b2t_ndef || b2t_busy) return 0;
    uint64_t pm[8];
    pm_rect(cbp, 1, rpsm, 0, 0, w, h, pm);
    if (!pm_any(pm, def_pm)) return 0;
    BGeo g;
    Def *d = NULL;
    int ok = bgeo(cbp, 1, rpsm, 0, 0, w, h, &g);
    for (int by = g.by0; ok && by <= g.by1; by++)
        for (int bx = g.bx0; ok && bx <= g.bx1; bx++) {
            uint32_t a = bg_at(&g, bx, by);
            Def *e = blk_def[a] ? def_slot[blk_def[a]] : NULL;
            if (!e || (d && e != d)) ok = 0;
            d = e;
        }
    int pw, ph;
    gpage_dims(rpsm, &pw, &ph);
    if (ok && d && !(gs_b2t_dbg & 2) && (uint32_t)((d->bb >> 32) & 0x3FFF) == cbp && (int)((d->bb >> 56) & 63) == rpsm && d->g.x == 0 &&
        d->g.y == 0 && d->g.w >= w && d->g.h >= h && ((uint32_t)((d->bb >> 48) & 63) == 1 || (w <= pw && h <= ph))) {
        *lin = d->data;
        *lst = d->g.w;
        *idk = b2t_mix(def_ident(d), 0xC1D7B2ull) | 1;   /* (a name for the CLUT memo: these bytes, this layout) */
        d->used = 1;
        gs_b2t_st[8]++;
        return 1;
    }
    b2t_need_pm(pm, 3);
    return 0;
}

#ifndef HLE_VITA
/* debug (lane QKGS): FF12_TRXCEN=f0-f1[,f2-f3...]: every image transfer (GIF TRXDIR 0/1/2) and StoreImage read-back
   (kind 'S', ff12_trxcen_add from pack_main.c) in each frame window, summed by kind / buffer / format / size; one
   TRXCEN table at each window's end */
#define TXC_N 1024
static struct { uint32_t key_bp, psm, w, h, path, dir; uint64_t n, bytes; } txc[TXC_N];
static int txc_used, txc_w = -1, txc_nw;
static long long txc_a[8], txc_b[8];
static void txc_dump(void)
{
    LOG("TRXCEN window f%lld-%lld (%lld frames): kind path bp psm wxh | count bytes per-frame-count per-frame-KB\n",
        txc_a[txc_w], txc_b[txc_w], txc_b[txc_w] - txc_a[txc_w]);
    const double nf = (double)(txc_b[txc_w] - txc_a[txc_w]);
    for (int k = 0; k < txc_used; k++)
        LOG("TRXCEN %c p%u %04x psm %u %ux%u | %llu %llu %.2f %.1f\n", "UCRS"[txc[k].dir & 3], txc[k].path, txc[k].key_bp,
            txc[k].psm, txc[k].w, txc[k].h, (unsigned long long)txc[k].n, (unsigned long long)txc[k].bytes,
            (double)txc[k].n / nf, (double)txc[k].bytes / 1024.0 / nf);
    txc_used = 0;
    memset(txc, 0, sizeof txc);
}
void ff12_trxcen_add(unsigned dir, unsigned path, uint64_t bb, uint64_t rg)
{
    if (txc_w == -1) {
        txc_w = -2;
        const char *e = getenv("FF12_TRXCEN");
        while (e && *e && txc_nw < 8) {
            char *q;
            txc_a[txc_nw] = strtoll(e, &q, 10);
            if (*q != '-') break;
            txc_b[txc_nw] = strtoll(q + 1, &q, 10);
            txc_nw++;
            e = *q == ',' ? q + 1 : NULL;
        }
        if (txc_nw) txc_w = 0;
    }
    if (txc_w < 0) return;
    while (txc_w < txc_nw && (long long)hle_frame >= txc_b[txc_w]) { txc_dump(); txc_w++; }
    if (txc_w >= txc_nw) { txc_w = -2; return; }
    if ((long long)hle_frame < txc_a[txc_w]) return;
    uint32_t bp = dir == 0 ? (uint32_t)((bb >> 32) & 0x3FFF) : (uint32_t)(bb & 0x3FFF);
    uint32_t psm = dir == 0 ? (uint32_t)((bb >> 56) & 63) : (uint32_t)((bb >> 24) & 63);
    uint32_t w = (uint32_t)(rg & 4095), h = (uint32_t)((rg >> 32) & 4095);
    if (dir == 2) bp |= (uint32_t)((bb >> 32) & 0x3FFF) << 16;   /* (a copy: source and destination) */
    int k;
    for (k = 0; k < txc_used; k++)
        if (txc[k].dir == dir && txc[k].path == path && txc[k].key_bp == bp && txc[k].psm == psm && txc[k].w == w && txc[k].h == h) break;
    if (k == txc_used) {
        if (txc_used == TXC_N) k = TXC_N - 1;
        else txc_used++;
        txc[k].dir = dir, txc[k].path = path, txc[k].key_bp = bp, txc[k].psm = psm, txc[k].w = w, txc[k].h = h;
    }
    txc[k].n++;
    txc[k].bytes += ((uint64_t)w * h * (uint64_t)psm_bits((int)psm) + 7) / 8;
}
#endif

static void trx_start(void)
{
    if (def_cap) b2t_abort();                      /* (--b2tex: the transfer before never completed) */
#ifndef HLE_VITA
    if (__builtin_expect(txc_w != -2, 0)) ff12_trxcen_add((uint32_t)gs_regs.trxdir & 3, (unsigned)gif_cur_path, gs_regs.bitbltbuf, gs_regs.trxreg);
#endif
    if (usk_live) { ff12_usk_st[3]++; usk_abort(); }   /* (--upskip: the skipped one before never completed) */
    cap_G = 0;
    uint64_t pos = gs_regs.trxpos;
    int tpath = gif_cur_path;
    uint32_t tord = tpath == 2 || tpath == 3 ? ++trx_ord[tpath] : 0;
    trx_x = (int)((pos >> 32) & 2047);
    trx_y = (int)((pos >> 48) & 2047);
    trx_active = 1;
    trx_nbits = 0;
    trx_bits = 0;
    cap_defer = 0;
    if (dw_on) { gs_gsmem_stats[6]++; dw_on = 0; }   /* (--gsmem) the last write at once never completed */
    uint32_t dir = (uint32_t)gs_regs.trxdir & 3;
    src_pending = dir == 0;
    {   /* --fmv: where the game's movie picture is uploaded (ff12_gpu.c: its macroblocks' rectangle). --fmvskipup: a
           macroblock the decoded picture stands in for is not written (its data goes nowhere): the in-game movies
           left the GS thread 100 % busy on them (device 1104: game 50-73 %, 11-16 fps) */
        extern int ff12_mov_live;
        int ff12_gpu_mov_upload(uint64_t bb, int x, int y, uint64_t rg);
        if (ff12_mov_live && dir == 0 && ff12_gpu_mov_upload(gs_regs.bitbltbuf, trx_x, trx_y, gs_regs.trxreg)) {
            trx_active = 0;
            src_pending = 0;
            cap_len = 0;
            cap_defer = 0;
            return;
        }
    }
    {   /* debug: FF12_TRXLOG=<frame>[:<dbp hex>]: transfers from that frame on (to that base only) */
        static long long from = -2;
        static uint32_t only = ~0u;
        static int n;
        if (from == -2) {
            const char *e = getenv("FF12_TRXLOG"), *c = e ? strchr(e, ':') : NULL;
            from = e ? atoll(e) : -1;
            if (c) only = (uint32_t)strtoul(c + 1, NULL, 16);
        }
        uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg;
        if (from >= 0 && (long long)hle_frame >= from && n < 400 &&
            (only == ~0u || only == (uint32_t)((bb >> 32) & 0x3FFF) || (only == 0xFFFFu && dir != 0))) {   /* :ffff - copies and reads only */
            n++;
            LOG("TRX f%llu dir %u: src %04x bw %u psm %u (%u,%u) -> dst %04x bw %u psm %u (%d,%d) %ux%u\n",
                (unsigned long long)hle_frame, dir, (unsigned)(bb & 0x3FFF), (unsigned)((bb >> 16) & 63),
                (unsigned)((bb >> 24) & 63), (unsigned)(pos & 2047), (unsigned)((pos >> 16) & 2047),
                (unsigned)((bb >> 32) & 0x3FFF), (unsigned)((bb >> 48) & 63), (unsigned)((bb >> 56) & 63), trx_x, trx_y,
                (unsigned)(rg & 4095), (unsigned)((rg >> 32) & 4095));
        }
    }
    if (ff12_gpu_on && (dir == 0 || dir == 2)) {   /* --dofrt: a write into the DOF's private target's pages */
        extern void ff12_gpu_dof_trx(uint64_t bb, uint64_t pos, uint64_t rg);
        ff12_gpu_dof_trx(gs_regs.bitbltbuf, pos, gs_regs.trxreg);
    }
    if (gs_dofchk > 0 || (gs_dofchk < 0 && gs_dofchk_on())) dck_trx(dir, gs_regs.bitbltbuf, pos, gs_regs.trxreg);
    {   /* --gspskip I[:KB] (MN0 bound; debug, wrong picture): a big host -> local transfer goes nowhere */
        extern int ff12_gsp_skimg;
        static uint64_t n_skimg, kb_skimg;
        if (__builtin_expect(ff12_gsp_skimg, 0) && dir == 0 && (tpath == 2 || tpath == 3)) {
            uint64_t rg = gs_regs.trxreg;
            uint64_t nb = ((uint64_t)(rg & 4095) * ((rg >> 32) & 4095) * (uint64_t)psm_bits((int)((gs_regs.bitbltbuf >> 56) & 63)) + 7) / 8;
            if (nb >= (uint64_t)ff12_gsp_skimg * 1024u) {
                n_skimg++; kb_skimg += nb >> 10;
                if ((n_skimg & (n_skimg - 1)) == 0)
                    LOG("GSPSKIP I f%llu: IMAGE transfers dropped %llu (%llu KB); this one dst %04x bw %u psm %u %ux%u\n",
                        (unsigned long long)hle_frame, (unsigned long long)n_skimg, (unsigned long long)kb_skimg,
                        (unsigned)((gs_regs.bitbltbuf >> 32) & 0x3FFF), (unsigned)((gs_regs.bitbltbuf >> 48) & 63),
                        (unsigned)((gs_regs.bitbltbuf >> 56) & 63), (unsigned)(rg & 4095), (unsigned)((rg >> 32) & 4095));
                trx_active = 0;
                src_pending = 0;
                cap_len = 0;
                cap_defer = 0;
                return;
            }
        }
    }
    if (dir == 0 && b2t_defer(tpath, tord)) return;   /* --b2tex: kept as it came (B2TEX.md) */
    if (gs_b2t_ndef && !b2t_busy) {                /* --b2tex: deferred transfers where this one reads or writes first */
        uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg;
        int w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
        if (dir == 0 || dir == 2)
            gs_b2t_need((uint32_t)((bb >> 32) & 0x3FFF), (uint32_t)((bb >> 48) & 63), (int)((bb >> 56) & 63), trx_x, trx_y,
                        w, h, 1);
        if (dir == 2)
            gs_b2t_need((uint32_t)(bb & 0x3FFF), (uint32_t)((bb >> 16) & 63), (int)((bb >> 24) & 63), (int)(pos & 2047),
                        (int)((pos >> 16) & 2047), w, h, 1);
        if (dir == 1 || dir == 3) gs_b2t_need_all(1);
    }
    if (dir == 0) trx_dir0(tpath, tord);
    if (dir == 1) {                                /* local -> host through the GIF: the data would leave by BUSDIR and a
                                                      VIF1 read, which only sceGsExecStoreImage does (hooked: it never
                                                      gets here). Logged in case another caller turns up */
        static int n1;
        if (n1++ < 8) {
            uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg;
            LOG("GS: TRXDIR 1 (local -> host) through the GIF, nothing read: f%llu src %04x bw %u psm %u (%u,%u) %ux%u\n",
                (unsigned long long)hle_frame, (unsigned)(bb & 0x3FFF), (unsigned)((bb >> 16) & 63),
                (unsigned)((bb >> 24) & 63), (unsigned)(pos & 2047), (unsigned)((pos >> 16) & 2047), (unsigned)(rg & 4095),
                (unsigned)((rg >> 32) & 4095));
        }
    }
    if (dir == 2) {                                /* local -> local */
        uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg;
        int spsm = (int)((bb >> 24) & 63), dpsm = (int)((bb >> 56) & 63);
        uint32_t sbp = (uint32_t)(bb & 0x3FFF), sbw = (uint32_t)((bb >> 16) & 63);
        uint32_t dbp = (uint32_t)((bb >> 32) & 0x3FFF), dbw = (uint32_t)((bb >> 48) & 63);
        int sx = (int)(pos & 2047), sy = (int)((pos >> 16) & 2047), w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
        if (ff12_gpu_on) {                         /* older pending transfers there land before the copy */
            extern int gs_need_dst;
            gs_need_why = 4; gs_need_dst = 1;
            gs_mem_need(dbp, dbw, dpsm, trx_x, trx_y, w, h);
            gs_need_why = 0; gs_need_dst = 0;
        }
        if (ff12_gpu_on && ff12_gpu_copy(sbp, sbw, spsm, sx, sy, dbp, dbw, dpsm, trx_x, trx_y, w, h)) {
            trx_active = 0;                        /* taken on the GPU (memory gets it when something needs it) */
            gs_stats[3]++;
            return;
        }
        gs_need_why = 4;
        gs_mem_need(sbp, sbw, spsm, sx, sy, w, h);
        extern int gs_need_dst;
        gs_need_dst = 1;
        gs_mem_need(dbp, dbw, dpsm, trx_x, trx_y, w, h);
        gs_need_dst = 0;
        gs_need_why = 0;
        {
            extern void ff12_gpu_why(const char *);
            ff12_gpu_why("copy");
            extern void ff12_gpu_why_key(uint64_t);
            ff12_gpu_why_key(sbp | (uint64_t)spsm << 14 | (uint64_t)dpsm << 20 | (uint64_t)(w & 4095) << 26 |
                             (uint64_t)(h & 4095) << 38);
            ff12_gpu_mem_read(sbp, sbw, spsm, sx, sy, w, h);
            ff12_gpu_why("?");
        }
        ff12_gpu_mem_written(dbp, dbw, dpsm, trx_x, trx_y, w, h);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                wr_pix(dpsm, dbp, dbw, trx_x + x, trx_y + y, rd_pix(spsm, sbp, sbw, sx + x, sy + y));
        if (ff12_gpu_on) ff12_gpu_image(dbp, dbw, dpsm, trx_x, trx_y, w, h, NULL, 0);   /* blocks it writes through */
        trx_active = 0;
        gs_stats[3]++;
    }
}

/* the GPU back-end gets each host -> local transfer's data linearly as well (ff12_gpu_image): a texture of that layout
   is updated from it without decoding GS memory */
static void trx_data_mem(const uint8_t *p, uint32_t nbytes);
static void trx_data(const uint8_t *p, uint32_t nbytes)
{
    if (def_cap && trx_feed != cap_path) b2t_abort();   /* (--b2tex: data from elsewhere: the GS model takes it now) */
    if (cap_len && cap_n < cap_len) {
        size_t k = nbytes < cap_len - cap_n ? nbytes : cap_len - cap_n;
        if (trx_feed != cap_path) cap_pure = 0;
        if (gif_ref && cap_n == 0 && k == cap_len && p >= gif_ref->data && p + k <= gif_ref->data + gif_ref->len) {
            cap_ref = gif_ref;                     /* (--texmgr 2) all of it from the cached copy: by reference */
            ff12_tm_ref(cap_ref);
            cap_rp = p;
            ff12_tm_st[5]++;
            ff12_tm_st[6] += k;
            B3C_PAIR(B3C_CAP_REF, k);
        } else {
            if (gif_ref) ff12_tm_st[7]++;
            int whole = cap_n == 0 && k == cap_len;
            if (__builtin_expect(ff12_b3fwin >= 0, 0))
                B3C_PAIR(!whole ? B3C_CAP_PCS : def_cap ? B3C_CAP_B2T : usk_live ? B3C_CAP_USK : cap_defer ? B3C_CAP_DEF :
                         B3C_CAP_NOW, k);
            if (whole && ff12_capborrow > 0 && !def_cap && (usk_live || !cap_defer)) {
                cap_bp = p;                        /* F1: all of it in this call, read before it returns: borrowed */
                B3C_PAIR(B3C_CAP_BOR, k);
            } else {
                GZ_SCOPE(gscap);
                memcpy(cap + cap_n, p, k);
            }
        }
        cap_n += k;
    }
    if (!cap_defer && !usk_live) {
        trx_data_mem(p, nbytes);
        gs_need_bytes[9] += nbytes;
        if (dw_on && trx_y >= (int)((gs_regs.trxpos >> 48) & 2047) + (int)((gs_regs.trxreg >> 32) & 4095)) dw_on = 0;
    }
    if (cap_len && cap_n >= cap_len) {
        if (def_cap) { b2t_finish(); return; }     /* --b2tex: deferred, whole */
        if (usk_live) { usk_finish(); return; }    /* --upskip: skipped (or taken late) */
        uint64_t bb = cap_bb, rg = cap_rg, pos = cap_pos;
        size_t len = cap_len;
        cap_len = 0;
        if (b2t_hforce) { ff12_img_hint_ok = b2t_hok; ff12_img_hint = b2t_hH; }   /* (--b2tex: taken when it came) */
        else if (ff12_intake_on()) {               /* the hash the producer made of these bytes, if it did */
            ff12_img_hint_ok = cap_pure && ff12_intake_take(cap_path, cap_ord, bb, pos, rg, len, &ff12_img_hint);
            ff12_in_trx[ff12_img_hint_ok ? 3 : 4]++;
            usk_log(usk_chk ? "chk" : "take", bb, pos, rg, cap_path, ff12_img_hint_ok, ff12_img_hint, cap_G);
            if (ff12_img_hint_ok && cap_G && ff12_upskip > 0 && !b2t_on()) {   /* --upskip: what the destination holds */
                extern void ff12_gpu_upskip_note(uint64_t bb, uint64_t pos, uint64_t rg, uint64_t H, uint32_t G);
                ff12_gpu_upskip_note(bb, pos, rg, ff12_img_hint, cap_G);
            }
        }
        TmBuf *ref = cap_ref;
        const uint8_t *cd = ref ? cap_rp : cap_bp ? cap_bp : cap;
        cap_ref = NULL;
        cap_bp = NULL;
        ff12_gpu_image((uint32_t)((bb >> 32) & 0x3FFF), (uint32_t)((bb >> 48) & 63), (int)((bb >> 56) & 63),
                       (int)((pos >> 32) & 2047), (int)((pos >> 48) & 2047), (int)(rg & 4095), (int)((rg >> 32) & 4095), cd,
                       len);
        int chk_hok = cap_pure && ff12_img_hint_ok;    /* (--upskip 3) */
        if (cap_defer && (ff12_sighash & 2)) { pend_hok = chk_hok; pend_H = ff12_img_hint; }   /* (--sighash 2) */
        ff12_img_hint_ok = 0;
        if (cap_defer) {                          /* the data becomes a pending transfer (a new capture buffer; by
                                                      reference: the copy's reference goes with it) */
            cap_defer = 0;
            trx_active = 0;
            if (ref) pend_add(bb, pos, rg, (uint8_t *)cd, len, ref);
            else {
                pend_dsz = ff12_pendslab > 0 ? cap_max : 0;
                pend_add(bb, pos, rg, cap, len, NULL);
                cap = NULL;
                cap_max = 0;
            }
        } else if (ref) ff12_tm_unref(ref);
        ff12_gpu_trx_done();
        if (usk_chk) usk_check_end(bb, pos, rg, chk_hok, ff12_img_hint);   /* (--upskip 3) */
    }
}
static void trx_data_mem(const uint8_t *p, uint32_t nbytes)
{
    PZ_SCOPE(gstrx);
    if (!trx_active || (gs_regs.trxdir & 3) != 0) return;
    uint64_t bb = gs_regs.bitbltbuf, rg = gs_regs.trxreg, pos = gs_regs.trxpos;
    int dpsm = (int)((bb >> 56) & 63), bits = psm_bits(dpsm);
    uint32_t dbp = (uint32_t)((bb >> 32) & 0x3FFF), dbw = (uint32_t)((bb >> 48) & 63);
    int x0 = (int)((pos >> 32) & 2047), w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
    int y0 = (int)((pos >> 48) & 2047);
    /* fast path (no partial pixel pending; PSMT4 rows of an even width): one block address per run of a block row,
       the in-block offsets from the column tables - the same addresses as wr_pix */
    static int slow = -1;                                  /* FF12_TRX_SLOW=1: the per-pixel path only (checks) */
    if (slow < 0) slow = getenv("FF12_TRX_SLOW") != NULL;
    if (!slow && trx_nbits == 0 && (dpsm == CT32 || dpsm == Z32 || dpsm == T8 || dpsm == CT16 || dpsm == Z16 ||
                           (dpsm == T4 && !(w & 1)))) {
        uint8_t *b8 = (uint8_t *)gs_mem;
        uint16_t *h16 = (uint16_t *)gs_mem;
        uint32_t i = 0, pw = dbw >> 1 ? dbw >> 1 : 1;
        while (trx_y < y0 + h) {
            int y = trx_y, x = trx_x, xe;
            if (dpsm == CT32 || dpsm == Z32) {
                if (i + 4 > nbytes) break;
                xe = (x | 7) + 1;
                if (xe > x0 + w) xe = x0 + w;
                uint32_t base = (dbp + ((uint32_t)(y >> 5) * dbw + (uint32_t)(x >> 6)) * 32 + bt32[(y >> 3) & 3][(x >> 3) & 7]) * 64;
                const uint8_t *row = ct32[y & 7];
                for (; x < xe && i + 4 <= nbytes; x++, i += 4) {
                    uint32_t v;
                    memcpy(&v, p + i, 4);
                    gs_mem[W20(base + row[x & 7])] = v;
                }
            } else if (dpsm == T8) {
                if (i + 1 > nbytes) break;
                xe = (x | 15) + 1;
                if (xe > x0 + w) xe = x0 + w;
                uint32_t base = (dbp + ((uint32_t)(y >> 6) * pw + (uint32_t)(x >> 7)) * 32 + bt32[(y >> 4) & 3][(x >> 4) & 7]) * 256;
                const uint8_t *row = ct8[y & 15];
                for (; x < xe && i < nbytes; x++, i++) b8[(base + row[x & 15]) & 0x3FFFFFu] = p[i];
            } else if (dpsm == T4) {
                if (i + 1 > nbytes) break;
                xe = (x | 31) + 1;
                if (xe > x0 + w) xe = x0 + w;
                uint32_t base = (dbp + ((uint32_t)(y >> 7) * pw + (uint32_t)(x >> 7)) * 32 + bt16[(y >> 4) & 7][(x >> 5) & 3]) * 512 +
                                ((y & 8) ? 256u : 0u);
                const uint16_t *row = ct4h[y & 7];
                for (; x < xe && i < nbytes; x += 2, i++) {
                    for (int k = 0; k < 2; k++) {
                        uint32_t a = (base + row[(x + k) & 31]) & 0x7FFFFFu, v = (p[i] >> (4 * k)) & 15u;
                        b8[a >> 1] = (uint8_t)((b8[a >> 1] & (0xF0 >> ((a & 1) * 4))) | (v << ((a & 1) * 4)));
                    }
                }
            } else {                                       /* CT16 / Z16 */
                if (i + 2 > nbytes) break;
                xe = (x | 15) + 1;
                if (xe > x0 + w) xe = x0 + w;
                uint32_t base = (dbp + ((uint32_t)(y >> 6) * dbw + (uint32_t)(x >> 6)) * 32 + bt16[(y >> 3) & 7][(x >> 4) & 3]) * 128;
                const uint8_t *row = ct16[y & 7];
                for (; x < xe && i + 2 <= nbytes; x++, i += 2) {
                    uint16_t v;
                    memcpy(&v, p + i, 2);
                    h16[(base + row[x & 15]) & 0x1FFFFFu] = v;
                }
            }
            trx_x = x;
            if (trx_x >= x0 + w) { trx_x = x0; trx_y++; }
            else if (x < xe) break;                          /* out of data in the middle of a run */
        }
        gs_stats[2] += nbytes;
        return;
    }
    for (uint32_t i = 0; i < nbytes && trx_y < y0 + h; i++) {
        trx_bits |= (uint64_t)p[i] << trx_nbits;
        trx_nbits += 8;
        while (trx_nbits >= bits && trx_y < y0 + h) {
            uint32_t v = (uint32_t)(trx_bits & ((bits == 32) ? 0xFFFFFFFFull : ((1ull << bits) - 1)));
            trx_bits >>= bits;
            trx_nbits -= bits;
            wr_pix(dpsm, dbp, dbw, trx_x, trx_y, v);
            if (++trx_x >= x0 + w) { trx_x = x0; trx_y++; }
        }
    }
    gs_stats[2] += nbytes;
}

/* ------------------------------------------------------------------ CLUT */
static uint64_t clut_tex0_cbp = ~0ull;
uint64_t gs_clut_noflush;                          /* CLUT loads that left the queued draws queued */
#define CLUT_MEMO 256
typedef struct { uint64_t key, nkey; uint32_t v[256]; } ClutMemo;
static ClutMemo clut_memo[CLUT_MEMO];
uint64_t gs_clut_memo[2];                          /* --texpool: CLUT loads remembered, not */
/* --clutfast 1 (host FF12_CLUTFAST=1, default 0), two parts, both exact:
   - a remembered load (memo key: content name, CPSM, size, CSA) that the CLUT buffer took, or held already, while no
     load changed the buffer since (gs_clut_ver as then) holds the buffer as that load leaves it: the same load again
     changes nothing - no copy, no compare of its entries (the last CLF_N such loads are kept);
   - a CSM1 load (CT32 / CT24 / CT16 / CT16S) read from GS memory is kept by its place (CBP, CPSM, size: clut_loc) with
     the write generation after it (ff12_gpu_gen_now); a load from that place whose blocks are still memory's, with no
     pending copy and nothing written since (ff12_gpu_clut_loc_ok) reads the same entries: taken from the record, no
     probe, no memory read (the CLUTs on a target's pages: their blocks get no content name, every frame's draws there
     make the memo miss). The memo is filled as the read would fill it.
   2: both done as before as well and checked against it (CLUTFAST line: mismatches must stay 0) */
int ff12_clutfast = -1;
#define CLF_N 8
static uint64_t clf_key[CLF_N];
static uint32_t clf_ver[CLF_N];
static unsigned clf_next;
#define CLOC_N 1024
typedef struct { uint32_t G, cbp; int cpsm, n; uint32_t v[256]; } ClutLoc;
static ClutLoc clut_loc[CLOC_N];
uint64_t gs_clf[8];                                /* --clutfast: loads known the same, compared, checked, mismatches;
                                                      taken by place, checked, mismatches */
static const uint8_t clut16_is[2][256] = {{0}, {[0 ... 255] = 1}};   /* (a load's 16-bit flags: 0 or 1 for all) */
/* --csm2ovl 1 (host FF12_CSM2OVL=1, default 0): a CSM2 CLUT load draws the queued batch first only when that batch may
   draw on the pages the load reads (the CSM1 loads' rule; the light masks' casters load a CSM2 CLUT with each TEX0),
   else the batch stays and is drawn first only if the CLUT then changes; default 0: every CSM2 load draws it first */
int ff12_csm2ovl = -1;
/* --clutbox 1 (host FF12_CLUTBOX; default 0): a CSM1 CLUT load draws the queued batch first only when the CLUT's pages
   are ones the batch can draw (its scissor and box, ff12_gpu_pending_overlaps_box, as --csm2ovl does for CSM2), not
   anywhere in its target's 512 lines. The light masks' silhouettes (1fc / 1f0 / 1c0, 64..256 lines) sit in the lines
   above the CLUTs uploaded at the top of GS memory (pages 1fe / 1ff): every caster's mesh broke at each material's CLUT
   load though the silhouettes are untextured. Exact (the GPU draws nothing outside the scissor) */
int ff12_clutbox = -1;
int ff12_lmask = -1;                               /* --lmask N (host FF12_LMASK=N), default 0 */
uint64_t ff12_lmask_noread;                        /* --lmask 1: CLUT loads that read no memory */
uint64_t ff12_csm2ovl_kept, ff12_csm2ovl_why[5];
/* ------------------------------------------------------------------ --uinative: the UI expanders' CLUT loads owed
   --uinative 1 (host FF12_UINATIVE=1, default 0; exact): the PATH1 packets of the UI sprite expander family (VU1
   8983eb83 and its copies, ff12_ui.c: the VIF1 side marks the kicks) are taken by ui_kick (below, at gs_path1_kick):
   each GIF tag decoded in one go (A+D state registers, PRE PRIM, the vertex registers: a triangle run as gif_fast_any
   draws it), and their CLUT loads (a TEX0 with CLD per element: the license board loads a 256-entry CLUT for each of
   its ~500 tiles a frame, the battle HUD a 16-entry slice per element) owed instead of done: the load is due (CLD, CBP0
   as clut_load checks them), its entries are named by GS memory's content name (the --texpool name of the 16 x 16 /
   8 x 2 CLUT, as clut_load's memo; by the pages' epochs where the blocks have no transfer's name, as the memo too), and
   a run of draws that reads exactly those entries (a T8 draw after an owed 256-entry load and nothing else owed; a T4
   draw whose CSA slice an owed 16-entry load wrote, or an owed 256-entry one when no 16-entry load wrote it since: TEX2
   makes the board's T8 tiles T4) takes its palette's atlas row by that name (--clutatlas: ff12_gpu_ui_row_get, the row
   the first such run found after the loads were done for real; ff12_gpu_ui_can: the run's draws take atlas palettes).
   Anything else settles the owed loads - done for real, in their order (the last per slice: the buffer, CBP0, the
   slices' names and the CLUT version end as the loads in sequence leave them): a name not known yet, other draws
   reading owed entries, a run whose target (FRAME / ZBUF of its context, 16 page rows) holds an owed CLUT's page, a load
   that cannot be owed, a tag this path does not take, and any other GS-side work - every GS-side entry (GIF PATH2 / 3,
   other PATH1 packets, native draws, B2 / cenv records, the vblank block, stores, the Vita's present) starts with
   GS_UI_SETTLE, so owed loads stay owed only across the family's consecutive packets. Not owed: CSM2, 16-entry loads
   at CSA >= 16, a CLUT a queued batch may still draw on (clut_load's own test), no --texpool name, --b2tex deferred
   transfers, --dofrt check. --uinative 2 (host check): a named row found is not forced - the loads are settled, the run
   finds its own row and the two rows' palettes are compared (UINATIVE line: check / bad, bad must stay 0).
   Debug: FF12_UI_NORUN=1 vertex by vertex, FF12_UI_NODEFER=1 nothing owed, FF12_UIDBG=<n> tags left to the general walk;
   FF12_UIDUMP (ff12_ui.c) the packets. */
int ff12_uinative = -1;
int gs_ui_kick;                                    /* the PATH1 packet being taken is a UI-family program's */
int gs_hud;                                        /* ... is the battle HUD's sheets' (--hudcut, ff12_ui.c) */
extern int ff12_hudcut;
static int ui_defer, ui_force;                     /* in ui_kick: loads may be owed; settling: CLD / CBP0 not tested */
typedef struct { uint64_t tex0, nm; uint32_t seq; } UiOwe;
static UiOwe ui_ow8, ui_ow4[16];                   /* an owed 256-entry load; owed 16-entry loads by slice (tex0 0: none) */
static uint32_t ui_owe_ser = 1;                    /* (--owebits: bumped by every change of ui_ow8 / ui_ow4) */
int gs_ui_nowe;                                    /* owed loads (they stay owed between the family's packets;
                                                      any other GS-side work settles them first: GS_UI_SETTLE) */
static uint32_t ui_seq;
uint64_t gs_ui_st[16];                             /* packets taken, tags taken, tags left to the general walk (packets),
                                                      loads owed, loads settled, runs with a named row, runs settled for
                                                      a row (name unknown), runs settled (other entries), loads not owed
                                                      (format, a queued batch, no name), runs settled for their target,
                                                      loads owed by page epochs */
static void clut_load(uint64_t tex0);
/* --texloop (dissolve 2026-11-03; ff12_defaults.h): the last CLUT load's TEX0, whether loading it again changes
   nothing while GS memory at its CBP is unchanged (tl_ok), and the CLUT buffer's version it left (tl_ver) */
static uint64_t tl_tex0;
static int tl_ok;
static uint32_t tl_ver;
static int ui_clut_defer(uint64_t tex0)
{
    uint32_t cbp = (uint32_t)(tex0 >> 37) & 0x3FFF;
    int psm = (int)((tex0 >> 20) & 63), cpsm = (int)((tex0 >> 51) & 15), csm = (int)((tex0 >> 55) & 1);
    int csa = (int)((tex0 >> 56) & 31), n = (psm == T8 || psm == T8H) ? 256 : 16;
    if (csm || gs_dofchk > 0 || B2T_LIVE() || (n == 16 && csa >= 16) ||
        !(cpsm == CT32 || cpsm == CT24 || cpsm == CT16 || cpsm == CT16S)) { gs_ui_st[8]++; return 0; }
    uint32_t pg = (cbp >> 5) & 511;
    extern int ff12_gpu_pending_overlaps(uint32_t page, int npages);
    extern int ff12_gpu_pending_overlaps_box(uint32_t page, int npages, int *why);
    int why = 0;
    if (ff12_clutbox < 0) { const char *e = getenv("FF12_CLUTBOX"); ff12_clutbox = e ? atoi(e) : FF12_DEF_CLUTBOX; }
    if (ff12_clutbox > 0 ? ff12_gpu_pending_overlaps_box(pg, 2, &why) : ff12_gpu_pending_overlaps(cbp >> 5, 2)) {
        gs_ui_st[9]++;
        return 0;
    }
    extern uint64_t ff12_gpu_mem_name(uint32_t bp, uint32_t bw, int psm, int w, int h);
    extern int ff12_gpu_mem_unnamed(void);
    extern uint32_t ff12_gpu_name_gen(void);
    int rpsm = cpsm == CT32 || cpsm == CT24 ? CT32 : cpsm;
    static struct { uint64_t key, nm; uint32_t gen; int unnamed; } nc[8];   /* (names made since no block name changed) */
    static unsigned ncn;
    uint64_t ck = (uint64_t)cbp | (uint64_t)rpsm << 14 | (uint64_t)n << 20 | 1ull << 40;
    uint32_t gen = ff12_gpu_name_gen();
    uint64_t nm = 0;
    int unnamed = 0;
    for (int i = 0; i < 8 && !nm; i++)
        if (nc[i].key == ck && nc[i].gen == gen) { nm = nc[i].nm; unnamed = nc[i].unnamed; }
    if (!nm) {
        nm = ff12_gpu_mem_name(cbp, 1, rpsm, n == 256 ? 16 : 8, n == 256 ? 16 : 2);
        unnamed = ff12_gpu_mem_unnamed();
        if (nm && ff12_gpu_name_gen() == gen) {
            unsigned i = ncn++ & 7;
            nc[i].key = ck; nc[i].nm = nm; nc[i].gen = gen; nc[i].unnamed = unnamed;
        }
    }
    if (!nm) { gs_ui_st[10]++; return 0; }
    if (unnamed) gs_ui_st[12]++;    /* (named by its pages' epochs, as clut_load's memo) */
    UiOwe o = {tex0, nm, ++ui_seq};
    ui_owe_ser++;                                  /* (--owebits) */
    if (n == 256) { ui_ow8 = o; memset(ui_ow4, 0, sizeof ui_ow4); gs_ui_nowe = 1; }
    else { if (!ui_ow4[csa].tex0) gs_ui_nowe++; ui_ow4[csa] = o; }
    gs_ui_st[3]++;
    return 1;
}
static void ui_settle(void);
void gs_ui_settle_now(void)
{
#ifndef HLE_VITA
    {   /* (host census FF12_SETTLEWHY=1: who settles owed loads - by return address) */
        static int on = -1; if (on < 0) { const char *e = getenv("FF12_SETTLEWHY"); on = e && atoi(e); }
        if (on && !ui_defer) {
            static struct { void *ra; uint64_t n, l; } h[24]; static uint64_t said;
            void *ra = __builtin_return_address(0);
            int k = 0; while (k < 24 && h[k].n && h[k].ra != ra) k++;
            if (k < 24) { h[k].ra = ra; h[k].n++; h[k].l += (uint64_t)gs_ui_nowe; }
            if (hle_frame / 1200 != said) { said = hle_frame / 1200;
                for (int i = 0; i < 24 && h[i].n; i++) LOG("SETTLEWHY f%llu gs_init%+lld: %llu calls, %llu owed\n", (unsigned long long)hle_frame, (long long)((char *)h[i].ra - (char *)gs_init),
                                                         (unsigned long long)h[i].n, (unsigned long long)h[i].l); }
        }
    }
#endif
    if (!ui_defer) ui_settle();
}   /* (GS_UI_SETTLE: GS-side work other than ui_kick) */
static void ui_settle(void)                        /* the owed loads done, in their order */
{
    if (!gs_ui_nowe) return;
    GZ_SCOPE(uisettle);
    UiOwe l[17];
    int k = 0;
    if (ui_ow8.tex0) l[k++] = ui_ow8;
    for (int s = 0; s < 16; s++) if (ui_ow4[s].tex0) l[k++] = ui_ow4[s];
    for (int i = 1; i < k; i++)                    /* (by sequence) */
        for (int j = i; j > 0 && l[j].seq < l[j - 1].seq; j--) { UiOwe t = l[j]; l[j] = l[j - 1]; l[j - 1] = t; }
    ui_ow8.tex0 = 0;
    memset(ui_ow4, 0, sizeof ui_ow4);
    gs_ui_nowe = 0;
    ui_owe_ser++;                                  /* (--owebits) */
    int d = ui_defer;
    ui_defer = 0; ui_force = 1;
    for (int i = 0; i < k; i++) clut_load(l[i].tex0);
    ui_force = 0; ui_defer = d;
    gs_ui_st[4] += (uint64_t)k;
}
/* before a run of draws with attribute attr in context ctxt: the palette they read, if owed - a named row (forced for
   the run) or the loads settled (*note: the row the run finds is that name's afterwards) */
extern int ff12_gpu_ui_row;
int ff12_gpu_ui_row_get(uint64_t key);
void ff12_gpu_ui_row_note(uint64_t key);
void ff12_gpu_ui_row_mark(void);
int ff12_gpu_ui_can(uint32_t attr, int ctxt);
extern uint64_t ff12_gpu_ui_cnt[8];
/* --owebits (F5): ui_owe_hit's last answer, valid while the context's FRAME / ZBUF and the owed loads (ui_owe_ser: bumped
   by every change of ui_ow8 / ui_ow4 - ui_clut_defer, ui_settle) are what it read */
static struct { uint64_t frame, zbuf; uint32_t ser; int r; } uom[2];
static int ui_owe_hit_(int ctxt);
static int ui_owe_hit(int ctxt)
{
    B3C_ADD(B3C_OWE_CALL, 1);
    if (ff12_owebits <= 0) return ui_owe_hit_(ctxt);
    if (uom[ctxt].ser == ui_owe_ser && uom[ctxt].frame == gs_regs.frame[ctxt] && uom[ctxt].zbuf == gs_regs.zbuf[ctxt]) {
        B3C_ADD(B3C_OWE_MEMO, 1);
        return uom[ctxt].r;
    }
    uom[ctxt].ser = ui_owe_ser; uom[ctxt].frame = gs_regs.frame[ctxt]; uom[ctxt].zbuf = gs_regs.zbuf[ctxt];
    return uom[ctxt].r = ui_owe_hit_(ctxt);
}
static int ui_owe_hit_(int ctxt)                   /* an owed CLUT on a page the run may draw (FRAME / ZBUF, 16 rows) */
{
    uint32_t fbw = (uint32_t)((gs_regs.frame[ctxt] >> 16) & 63), span = 16 * (fbw ? fbw : 1);
    uint32_t f0 = (uint32_t)(gs_regs.frame[ctxt] & 511), z0 = (uint32_t)(gs_regs.zbuf[ctxt] & 511);
    for (int s = -1; s < 16; s++) {
        const UiOwe *o = s < 0 ? &ui_ow8 : &ui_ow4[s];
        if (!o->tex0) continue;
        uint32_t pg = (uint32_t)(o->tex0 >> 42) & 511;   /* (CBP >> 5: the CLUT's page; and the next) */
        for (uint32_t p = pg; p <= pg + 1; p++)
            if (((p - f0) & 511) < span || ((p - z0) & 511) < span) return 1;
    }
    return 0;
}
static void ui_pal(uint32_t attr, int ctxt, uint64_t *note)
{
    *note = 0;
    ff12_gpu_ui_row = -1;
    if (gs_ui_nowe && ui_owe_hit(ctxt)) { ui_settle(); gs_ui_st[11]++; }   /* (its draws may write an owed CLUT: read first) */
    if (!gs_ui_nowe || !(attr & 16)) return;
    uint64_t t0 = gs_regs.tex0[ctxt];
    int psm = (int)((t0 >> 20) & 63);
    int p8 = psm == T8 || psm == T8H, p4 = psm == T4 || psm == T4HL || psm == T4HH;
    if (!p8 && !p4) return;                        /* (no CLUT entries read) */
    const UiOwe *o = NULL;
    int s = 0;                                     /* a T4 draw's slice (of a 256-entry load, or a 16-entry load's own) */
    if (p8) { if (ui_ow8.tex0 && gs_ui_nowe == 1) o = &ui_ow8; }
    else {
        s = (int)((t0 >> 56) & 31);
        if (s < 16 && ui_ow4[s].tex0) o = &ui_ow4[s];
        else if (s < 16 && ui_ow8.tex0) o = &ui_ow8;   /* (the slice of the owed 256: the T8 load, TEX2 to T4) */
        else if (s < 16) return;                   /* (its slice is the buffer's) */
    }
    if (!o) {
        ui_settle(); gs_ui_st[7]++; return;
    }
    int cpsm = (int)((o->tex0 >> 51) & 15), psml = (int)((o->tex0 >> 20) & 63);
    int n8 = psml == T8 || psml == T8H, base = n8 ? 0 : (int)((o->tex0 >> 56) & 31);
    uint64_t key = (o->nm ^ ((uint64_t)cpsm << 1 | (uint64_t)p8 << 6 | (uint64_t)n8 << 7 | (uint64_t)base << 8 |
                             (uint64_t)s << 16) * 0x9E3779B97F4A7C15ull) ^ (gs_regs.texa * 0xD6E8FEB86659FD93ull);
    key = key ? key : 1;
    int r = ff12_gpu_ui_row_get(key);
    if (r >= 0 && ff12_gpu_ui_can(attr, ctxt)) {
        if (ff12_uinative == 2) {                  /* (check: settled; the draw's own row compared with this one) */
            extern int ff12_gpu_ui_chk;
            extern uint64_t ff12_gpu_ui_chk_key, ff12_gpu_ui_chk_t0;
            ui_settle();
            ff12_gpu_ui_chk = r; ff12_gpu_ui_chk_key = key; ff12_gpu_ui_chk_t0 = t0;
            gs_ui_st[5]++;
            return;
        }
        ff12_gpu_ui_row = r; gs_ui_st[5]++; return;
    }
    ui_settle();
    *note = key;
    ff12_gpu_ui_row_mark();
    gs_ui_st[6]++;
}
static void ui_pal_done(uint64_t note)
{
    if (note) ff12_gpu_ui_row_note(note);
    ff12_gpu_ui_row = -1;
    extern int ff12_gpu_ui_chk;                    /* (--uinative 2: the run's check ends with it too - a run whose draws
                                                      never reached the palette lookup, e.g. --uicull's, left it set for
                                                      the next, unrelated draw: a false "bad") */
    ff12_gpu_ui_chk = -1;
}
/* --clutrep (C1): the last load whose outcome was plain (tl_ok, CSM1, a colour CPSM, no --b2tex data): its CLUT fields
   and size (cr_f), the CLUT buffer's version it left, the write generation after it (ff12_gpu_clut_loc_ok: its blocks
   unwritten since, memory's), its memo key and whether it named the slices */
static int cr_valid, cr_nmok;
static uint64_t cr_f, cr_ckey;
static uint32_t cr_ver, cr_G;
uint64_t gs_cr_st[3];                              /* --clutrep: repeats taken, refused by the blocks, mismatches (2) */
static int ff12_gpu_clut_gpu_n_(void) { extern int ff12_gpu_clut_gpu_n(void); return ff12_gpu_clut_gpu_n(); }
static void cr_report(void)
{
    static uint64_t said, lo;
    if (ff12_clutfast2 > 0) {                      /* (--clutfast2: the same test against the window said / 600 spans) */
        if (hle_frame >= lo && hle_frame < lo + 600) return;
        lo = hle_frame / 600 * 600;
    } else {
        if (hle_frame / 600 == said) return;
        said = hle_frame / 600;
    }
    LOG("CLUTREP f%llu: repeats taken %llu, refused by the blocks %llu, mismatches %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)gs_cr_st[0], (unsigned long long)gs_cr_st[1], (unsigned long long)gs_cr_st[2]);
}
static void clut_load(uint64_t tex0)
{
    PZ_SCOPE(gsclut);
    if (ff12_clutfast < 0) { const char *e = getenv("FF12_CLUTFAST"); ff12_clutfast = e ? atoi(e) : FF12_DEF_CLUTFAST; }
    uint32_t cld = (uint32_t)(tex0 >> 61) & 7, cbp = (uint32_t)(tex0 >> 37) & 0x3FFF;
    int psm = (int)((tex0 >> 20) & 63), cpsm = (int)((tex0 >> 51) & 15), csm = (int)((tex0 >> 55) & 1);
    int csa = (int)((tex0 >> 56) & 31);
    tl_tex0 = tex0;                                /* (--texloop: this load's outcome, below) */
    tl_ok = 0;
    if (!ui_force) {                               /* (--uinative: an owed load done now - it was due then) */
        if (cld == 0) { tl_ok = 1; tl_ver = gs_clut_ver; return; }
        if ((cld == 4 || cld == 5) && clut_tex0_cbp == cbp) { tl_ok = 1; tl_ver = gs_clut_ver; return; }
    }
    clut_tex0_cbp = cbp;
    if (ui_defer && ui_clut_defer(tex0)) return;   /* --uinative: owed (its palette by name), else after the owed ones */
    if (gs_ui_nowe && !ui_force) { ui_settle(); clut_tex0_cbp = cbp; }
    GSP_ADD(clut_loads, 1);                        /* (--gsprog) */
    int n = (psm == T8 || psm == T8H) ? 256 : 16;
    if (gs_dofchk > 0) {                           /* (--dofrt check: the entries it loads, marked or not) */
        int base = n == 16 ? csa * 16 : 0, any = 0;
        for (int i = 0; i < n; i++) {
            int x, y;
            if (csm) { x = (int)(gs_regs.texclut & 63) * 16 + i; y = (int)((gs_regs.texclut >> 12) & 1023); }
            else if (n == 256) { int p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1); x = p & 15; y = p >> 4; }
            else { x = i & 7; y = i >> 3; }
            int t = gs_dofchk_rect(4, "CLUT", cbp, csm ? (uint32_t)(gs_regs.texclut & 63) : 1, cpsm, x, y, 1, 1) != 0;
            gs_dofchk_ctaint[(base + i) & 255] = (uint8_t)t;
            any |= t;
        }
        int k = 0;
        for (int i = 0; i < 256; i++) k |= gs_dofchk_ctaint[i];
        gs_dofchk_ctany = k;
        if (any) {
            gs_dofchk_st[8]++;
            static int lim = 5;
            if (lim > 0) {
                lim--;
                LOG("DOFCHK f%llu: CLUT load cbp %04x cpsm %d csm %d, %d entries at %d: some hold DOF pixels on the PS2 "
                    "(a draw with them counts as a read)\n", (unsigned long long)hle_frame, (unsigned)cbp, cpsm, csm, n,
                    base);
            }
        }
    }
    /* --lmask 1: a CSM2 load whose CPSM is no colour format (rd_pix reads no memory for it: every entry 0x80000000;
       the light-mask passes' TEX0 has CBP 0 - the frame buffer - CPSM 15, CSM 1) reads no GS memory: no read-back of
       the frame buffer's page (a wait for the GPU) and no flush for the pages it would have read */
    if (ff12_lmask < 0) { const char *e = getenv("FF12_LMASK"); ff12_lmask = e ? atoi(e) : FF12_DEF_LMASK; }
    const int noread = ff12_lmask >= 1 && csm && !(cpsm == CT32 || cpsm == CT24 || cpsm == CT16 || cpsm == CT16S);
    if (noread) {
        ff12_lmask_noread++;
        static uint64_t said, lo;
        int due;
        if (ff12_clutfast2 > 0) { due = !(hle_frame >= lo && hle_frame < lo + 600); if (due) lo = hle_frame / 600 * 600; }
        else { due = hle_frame / 600 != said; if (due) said = hle_frame / 600; }
        if (due) {
            LOG("LMASK f%llu: CLUT loads that read no memory (CSM2, no colour CPSM) %llu\n", (unsigned long long)hle_frame,
                (unsigned long long)ff12_lmask_noread);
        }
    }
    /* queued draws decode their textures with the CLUT they had: they are drawn first when the CLUT changes, or when
       they may draw where the CLUT is read (FF12_CLUTFLUSH=1: always, as before) */
    int pend = 0;
    if (ff12_gpu_on) {
        static int always = -1;
        if (always < 0) { const char *e = getenv("FF12_CLUTFLUSH"); always = e && !strcmp(e, "1"); }
        extern int ff12_gpu_pending_overlaps(uint32_t page, int npages);
        extern void ff12_gpu_flush_r(int why);
        if (ff12_csm2ovl < 0) { const char *e = getenv("FF12_CSM2OVL"); ff12_csm2ovl = e ? atoi(e) : FF12_DEF_CSM2OVL; }
        if (noread && !always) pend = 1;
        else if (always || (csm && ff12_csm2ovl <= 0)) ff12_gpu_flush_r(3);
        else if (csm) {                            /* --csm2ovl 1: the pages the loop below reads, as a CSM1 load's */
            uint64_t tc = gs_regs.texclut;     /* x y bw as rd_pix gets them below: CT32 / CT24 bw 1, 64 x 32 pages; */
            int c32 = cpsm == CT32 || cpsm == CT24;   /* CT16 / CT16S bw TEXCLUT.CBW, 64 x 64 pages */
            int x0 = (int)(tc & 63) * 16, x1 = x0 + n - 1, y = (int)((tc >> 12) & 1023);
            uint32_t bw = c32 ? 1 : (uint32_t)(tc & 63), row = (uint32_t)(y >> (c32 ? 5 : 6)) * bw;
            uint32_t p0 = row + (uint32_t)(x0 >> 6), p1 = row + (uint32_t)(x1 >> 6);
            int np = (int)(p1 - p0) + 1 + ((cbp & 31) != 0);   /* (a base inside a page: the next one too) */
            extern int ff12_gpu_pending_overlaps_box(uint32_t page, int npages, int *why);
            int why = 4;
            /* the pages read: the 16 x 16 at CBP ff12_gpu_mem_read takes below (as a CSM1 load's two pages), and the
               line rd_pix reads for a CPSM it reads (another CPSM, e.g. 15: rd_pix reads no memory, the entries are 0) */
            int rdfmt = c32 || cpsm == CT16 || cpsm == CT16S;
            if (np > 16 || ff12_gpu_pending_overlaps_box((cbp >> 5) & 511, 2, &why) ||
                (rdfmt && ff12_gpu_pending_overlaps_box(((cbp >> 5) + p0) & 511, np, &why)))
                ff12_gpu_flush_r(3);
            else { pend = 1; ff12_csm2ovl_kept++; }
            ff12_csm2ovl_why[why]++;
            static uint64_t said;
            if (hle_frame / 600 != said) {
                said = hle_frame / 600;
                LOG("CSM2OVL f%llu: CSM2 CLUT loads drawn first: two-pass without a box %llu, the batch samples its target "
                    "%llu, under its scissor / box %llu, other %llu; not drawn first %llu (no overlap %llu)\n", (unsigned long long)hle_frame,
                    (unsigned long long)ff12_csm2ovl_why[1], (unsigned long long)ff12_csm2ovl_why[2],
                    (unsigned long long)ff12_csm2ovl_why[3], (unsigned long long)ff12_csm2ovl_why[4],
                    (unsigned long long)ff12_csm2ovl_kept, (unsigned long long)ff12_csm2ovl_why[0]);
            }
        }
        else {
            if (ff12_clutbox < 0) { const char *e = getenv("FF12_CLUTBOX"); ff12_clutbox = e ? atoi(e) : FF12_DEF_CLUTBOX; }
            extern int ff12_gpu_pending_overlaps_box(uint32_t page, int npages, int *why);
            int why = 0;
            if (ff12_clutbox > 0 ? ff12_gpu_pending_overlaps_box((cbp >> 5) & 511, 2, &why)
                                 : ff12_gpu_pending_overlaps(cbp >> 5, 2)) ff12_gpu_flush_r(1);
            else pend = 1;
        }
    }
    int rpsm = cpsm == CT32 || cpsm == CT24 ? CT32 : cpsm, lst = 0, gpu = 0;
    extern int ff12_gpu_reint_on(void);
    const int reint = ff12_gpu_on && ff12_gpu_reint_on();   /* --gpureint (else none of its work per load) */
    int base = (n == 16) ? csa * 16 : 0;
    /* --clutrep (C1): the last plain load again (cr: below, at the end) - the flush rule above as always, then the
       outcome that load had: nothing changes (same), its slice names, the soft boundary where it lies */
    (void)B1C();
    const uint64_t crf = (tex0 & (0x3FFFull << 37 | 15ull << 51 | 1ull << 55 | 31ull << 56)) | (uint64_t)(n == 256);
    int crhit = 0;
    if (ff12_clutrep > 0 && cr_valid && cr_f == crf && cr_ver == gs_clut_ver && !csm && !noread && !B2T_LIVE() &&
        gs_dofchk <= 0 && !ui_defer && !gs_ui_nowe && ff12_gpu_on &&
        !(reint && ff12_gpu_clut_gpu_n_())) {
        uint32_t la[4];
        int lnb = n == 16 ? 1 : (cpsm == CT32 || cpsm == CT24) ? 4 : 2;
        for (int k = 0; k < lnb; k++) la[k] = (cbp + (uint32_t)k) & 0x3FFFu;
        extern int ff12_gpu_clut_loc_ok(const uint32_t *a, int nb, uint32_t G);
        crhit = ff12_gpu_clut_loc_ok(la, lnb, cr_G);
        gs_cr_st[crhit ? 0 : 1]++;
    }
    if (crhit && ff12_clutrep == 1) {
        if (cr_nmok)
            for (int s = (base & 255) >> 4; s <= ((base & 255) + n - 1) >> 4; s++)
                gs_clut_sname[s] = (cr_ckey ^ (uint64_t)(s + 1) * 0xD6E8FEB86659FD93ull) | 1;
        if (pend) {
            extern void ff12_gpu_soft_boundary(void);
            ff12_gpu_soft_boundary();
            gs_clut_noflush++;
        }
        if (ff12_clutfast > 0 && cr_ckey) {        /* (--clutfast's table as the load would leave it) */
            int k = 0;
            while (k < CLF_N && clf_key[k] != cr_ckey) k++;
            if (k == CLF_N) k = (int)(clf_next++ % CLF_N);
            clf_key[k] = cr_ckey;
            clf_ver[k] = gs_clut_ver;
        }
        tl_ok = 1;
        tl_ver = gs_clut_ver;
        cr_report();
        return;
    }
    /* the entries this load writes: b0 .. b0 + n - 1 of the CLUT buffer (a 4-bit load's CSA slice never wraps), all of
       them 16-bit or not (f16); ne: their new values. The buffer's other entries stay as they are, so only this range
       is compared (and the buffer copied whole only when it changes) */
    const int b0 = base & 255;
    const uint8_t f16 = !(cpsm == CT32 || cpsm == CT24);
    uint32_t ne[256];
    const uint32_t *src = ne;                        /* the new values (ne, or the memo's own) */
    uint64_t ckey = 0;                               /* --clutfast: the memo key of the values (0: none) */
    /* --texpool: GS memory's blocks there have content names; a load from the same contents with the same layout gives
       the same entries (remembered): no read, so no swizzle of the pending transfers below */
    extern uint64_t ff12_gpu_mem_name(uint32_t bp, uint32_t bw, int psm, int w, int h);
    /* --b2tex: entries a deferred transfer wrote, from its data (no name, no memory read); else it goes in first */
    const uint8_t *dlin = NULL;
    int dlst = 0;
    uint64_t dk = 0;
    if (B2T_LIVE() && !csm) b2t_clut(cbp, rpsm, n == 256 ? 16 : 8, n == 256 ? 16 : 2, &dlin, &dlst, &dk);
    uint64_t nm = csm ? 0 : dlin ? dk : ff12_gpu_mem_name(cbp, 1, rpsm, n == 256 ? 16 : 8, n == 256 ? 16 : 2);
    ClutMemo *cm = NULL;
    if (nm) {
        uint64_t key = nm ^ ((uint64_t)cpsm << 1 | (uint64_t)n << 8 | (uint64_t)base << 20) * 0x9E3779B97F4A7C15ull;
        cm = &clut_memo[(key >> 40) & (CLUT_MEMO - 1)];
        if (cm->key == key) {
            src = cm->v;
            ckey = key;
            gs_clut_memo[0]++;
            goto have;
        }
        cm->key = 0;
        cm->nkey = key;
        gs_clut_memo[1]++;
    }
    ClutLoc *L = NULL;                               /* --clutfast: the load's place (its record) */
    int lhit = 0;
    if (ff12_clutfast > 0 && ff12_gpu_on && !csm && !dlin && (n == 256 || n == 16) &&
        (cpsm == CT32 || cpsm == CT24 || cpsm == CT16 || cpsm == CT16S)) {
        uint32_t la[4];                              /* its blocks: CT32 16 x 16 cbp + 0 .. 3, CT16 16 x 16 cbp + 0 .. 1,
                                                        8 x 2 cbp (bt32 / bt16 / bt16s at the origin) */
        int lnb = n == 16 ? 1 : f16 ? 2 : 4;
        for (int k = 0; k < lnb; k++) la[k] = (cbp + (uint32_t)k) & 0x3FFFu;
        extern int ff12_gpu_clut_loc_ok(const uint32_t *a, int nb, uint32_t G);
        L = &clut_loc[(((cbp ^ (uint32_t)cpsm << 14 ^ (uint32_t)n << 18) * 0x9E3779B1u) >> 22) % CLOC_N];
        lhit = L->G && L->cbp == cbp && L->cpsm == cpsm && L->n == n && ff12_gpu_clut_loc_ok(la, lnb, L->G);
        if (lhit && ff12_clutfast == 1) {
            src = L->v;
            gs_clf[4]++;
            if (cm) { memcpy(cm->v, L->v, (size_t)n * sizeof L->v[0]); cm->key = cm->nkey; ckey = cm->key; }
            goto have;
        }
    }
    extern void ff12_gpu_why(const char *);
    ff12_gpu_why("clut");
    extern void ff12_gpu_why_key(uint64_t);
    ff12_gpu_why_key(cbp | (uint64_t)cpsm << 16 | (uint64_t)psm << 24 | (uint64_t)csm << 30 | (uint64_t)csa << 32);
    /* --gpureint 1: entries only a render target holds are looked up on the GPU (no read-back; their values here are
       placeholders, the load always counts as a change) */
    extern int ff12_gpu_clut_probe(uint32_t cbp, int cpsm, int csm, int n, int base, int cx, int cy);
    gpu = reint && !noread ? ff12_gpu_clut_probe(cbp, cpsm, csm, n, base, (int)(gs_regs.texclut & 63) * 16,
                                                (int)((gs_regs.texclut >> 12) & 1023)) : 0;
    extern int ff12_gpu_uppart_on(void);           /* --uppart: a 16-entry load reads its 8 x 2 only */
    const int r8x2 = !csm && n == 16 && ff12_gpu_uppart_on();
    if (!gpu && !dlin && !noread) ff12_gpu_mem_read(cbp, 1, cpsm == CT32 || cpsm == CT24 ? CT32 : cpsm, 0, 0, r8x2 ? 8 : 16, r8x2 ? 2 : 16);
    const uint8_t *lin = dlin ? dlin : csm ? NULL : gs_pending_rect(cbp, 1, rpsm, n == 256 ? 16 : 8, n == 256 ? 16 : 2, &lst);
    if (dlin) lst = dlst;
    gs_need_why = 3;
    if (lin) ;                                       /* the transfer that wrote it, still pending (--lazyrd) */
    else if (noread) ;                                /* (--lmask 1: no memory read below) */
    else if (csm && gsmem_on())                      /* (--gsmem) CSM2: the pixels the loop below reads */
        gs_mem_need(cbp, (uint32_t)(gs_regs.texclut & 63), cpsm, (int)(gs_regs.texclut & 63) * 16,
                    (int)((gs_regs.texclut >> 12) & 1023), n, 1);
    else if (csm) gs_mem_need(cbp, (uint32_t)(gs_regs.texclut & 63), cpsm, 0, 0, 1024, 1024);   /* CSM2: anywhere on a line */
    else gs_mem_need(cbp, 1, rpsm, 0, 0, 16, 16);
    gs_need_why = 0;
    ff12_gpu_why("?");
    for (int i = 0; i < n; i++) {
        int x, y;
        if (csm == 0) {
            if (n == 256) {
                int p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
                x = p & 15;
                y = p >> 4;
            } else {
                x = i & 7;
                y = i >> 3;
            }
        } else {
            uint64_t tc = gs_regs.texclut;
            x = (int)(tc & 63) * 16 + i;                          /* CSM2: a line of CT16 */
            y = (int)((tc >> 12) & 1023);
        }
        uint32_t v;
        if (lin && rpsm == CT32) memcpy(&v, lin + ((size_t)y * (size_t)lst + (size_t)x) * 4, 4);
        else if (lin) { uint16_t h16v; memcpy(&h16v, lin + ((size_t)y * (size_t)lst + (size_t)x) * 2, 2); v = 0x80000000u | h16v; }
        else v = (cpsm == CT32 || cpsm == CT24) ? rd_pix(CT32, cbp, 1, x, y)
                                                : 0x80000000u | rd_pix(cpsm, cbp, csm ? (uint32_t)((gs_regs.texclut >> 0) & 63) : 1, x, y);
        ne[i] = v;
    }
    if (cm && !gpu) { memcpy(cm->v, ne, (size_t)n * sizeof ne[0]); cm->key = cm->nkey; ckey = cm->key; }
    if (lhit) { gs_clf[5]++; gs_clf[6] += gpu || memcmp(ne, L->v, (size_t)n * sizeof ne[0]) != 0; }   /* (2: the check) */
    if (L && !gpu) {                                 /* (--clutfast: the place's record, at the generation after it) */
        extern uint32_t ff12_gpu_gen_now(void);
        L->cbp = cbp; L->cpsm = cpsm; L->n = n;
        memcpy(L->v, ne, (size_t)n * sizeof ne[0]);
        L->G = ff12_gpu_gen_now();
    } else if (L) L->G = 0;
have:;
    int gold = 0;                                    /* --gpureint: entries of this load the GPU held (placeholders) */
    extern int ff12_gpu_clut_gpu(int e);
    extern int ff12_gpu_clut_gpu_n(void);
    extern int ff12_gpu_clut_gpu_any(int base, int n);
    if (reint && ff12_gpu_clut_gpu_n()) {
        if (ff12_clutfast2 > 0) gold = ff12_gpu_clut_gpu_any(base, n);
        else for (int i = 0; i < n && !gold; i++) gold = ff12_gpu_clut_gpu(base + i);
    }
    const int clf = ff12_clutfast > 0 && ckey && !gpu && !gold;   /* (--clutfast: a load it may know) */
    int known = 0, same;
    if (clf)
        for (int i = 0; i < CLF_N && !known; i++) known = clf_key[i] == ckey && clf_ver[i] == gs_clut_ver;
    if (known && ff12_clutfast == 1) { same = 1; gs_clf[0]++; }
    else {
        same = !gpu && !gold && !memcmp(src, gs_clut + b0, (size_t)n * sizeof src[0]) &&
               !memcmp(gs_clut16 + b0, clut16_is[f16], (size_t)n);
        if (clf) gs_clf[1]++;
        if (known) { gs_clf[2]++; gs_clf[3] += !same; }   /* (--clutfast 2: the check) */
    }
    if (crhit) {                                     /* (--clutrep 2: the short path's answer against this one) */
        const int nmok = ckey && !gpu && !gold;
        if (!same || gpu || gold || nmok != cr_nmok || (nmok && ckey != cr_ckey)) {
            gs_cr_st[2]++;
            static int lim = 30;
            if (lim > 0) {
                lim--;
                LOG("CLUTREP MISMATCH f%llu: tex0 %016llx same %d gpu %d gold %d key %016llx / %016llx nmok %d / %d\n",
                    (unsigned long long)hle_frame, (unsigned long long)tex0, same, gpu, gold, (unsigned long long)ckey,
                    (unsigned long long)cr_ckey, nmok, cr_nmok);
            }
        }
    }
    {   /* (--clutatlas 2: the slices this load writes, named by its key or unnamed; a load that changes nothing keeps
           the names, or names them when it has a key) */
        const int nmok = ckey && !gpu && !gold;
        if (!same || nmok)
            for (int s = b0 >> 4; s <= (b0 + n - 1) >> 4; s++)
                gs_clut_sname[s] = nmok ? (ckey ^ (uint64_t)(s + 1) * 0xD6E8FEB86659FD93ull) | 1 : 0;
    }
    if (!same) {
        extern void ff12_gpu_flush_r(int why);
        extern int ff12_gpu_pending_clut(void);
        if (pend && ff12_gpu_pending_clut() && ff12_clutfast2 > 0 && !(reint && ff12_gpu_clut_gpu_n())) {
            ff12_gpu_flush_r(2);                     /* (--clutfast2: the draws first with the old buffer, then the entries in place) */
            memcpy(gs_clut + b0, src, (size_t)n * sizeof src[0]);
            memset(gs_clut16 + b0, f16, (size_t)n);
        } else if (pend && ff12_gpu_pending_clut()) {       /* (--keynorm 1: a batch without a CLUT stays) */
            uint32_t nc[256];                        /* the buffer as it is now with this load's entries (the flush */
            uint8_t nc16[256];                       /* draws with the old one) */
            memcpy(nc, gs_clut, sizeof nc);
            memcpy(nc16, gs_clut16, sizeof nc16);
            memcpy(nc + b0, src, (size_t)n * sizeof nc[0]);
            memset(nc16 + b0, f16, (size_t)n);
            ff12_gpu_flush_r(2);
            memcpy(gs_clut, nc, sizeof nc);
            memcpy(gs_clut16, nc16, sizeof nc16);
        } else {                                     /* (no flush between: the entries in place) */
            memcpy(gs_clut + b0, src, (size_t)n * sizeof src[0]);
            memset(gs_clut16 + b0, f16, (size_t)n);
        }
        extern void ff12_gpu_clut_commit(int n, int base, int gpu);
        if (reint) ff12_gpu_clut_commit(n, base, gpu);
        gs_clut_ver++;
    } else if (pend) {
        extern void ff12_gpu_soft_boundary(void);
        ff12_gpu_soft_boundary();
        gs_clut_noflush++;
    }
    if (clf) {                                       /* the buffer holds this load's entries now (at this version) */
        int k = 0;
        while (k < CLF_N && clf_key[k] != ckey) k++;
        if (k == CLF_N) k = (int)(clf_next++ % CLF_N);
        clf_key[k] = ckey;
        clf_ver[k] = gs_clut_ver;
    }
    /* (--texloop: the same load again, with GS memory there unchanged, leaves everything as this one did - when this
       one read plain memory: CSM1, no GPU-held entries, no --uinative owed loads, not the debug checks) */
    tl_ok = !csm && !gpu && !gold && !noread && !ui_defer && !gs_ui_nowe && gs_dofchk <= 0 && ff12_gpu_on;
    tl_ver = gs_clut_ver;
    if (ff12_clutrep > 0) {                          /* (--clutrep: this load as the one to repeat, when plain) */
        cr_valid = tl_ok && !dlin && !B2T_LIVE() && (cpsm == CT32 || cpsm == CT24 || cpsm == CT16 || cpsm == CT16S);
        if (cr_valid) {
            extern uint32_t ff12_gpu_gen_now(void);
            cr_f = crf;
            cr_ver = gs_clut_ver;
            cr_G = ff12_gpu_gen_now();
            cr_ckey = ckey;
            cr_nmok = ckey && !gpu && !gold;
        }
        cr_report();
    }
}

/* ------------------------------------------------------------------ vertices and primitives */
static GsVertex vq[4];
static int vn, vstrip;

static void vertex_kick(int draw)
{
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((gs_regs.prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    GsVertex v;
    uint64_t xyz = gs_regs.rgbaq;
    (void)xyz;
    v.r = (uint8_t)gs_regs.rgbaq;
    v.g = (uint8_t)(gs_regs.rgbaq >> 8);
    v.b = (uint8_t)(gs_regs.rgbaq >> 16);
    v.a = (uint8_t)(gs_regs.rgbaq >> 24);
    union { uint32_t u; float f; } s, t, q;
    s.u = (uint32_t)gs_regs.st;
    t.u = (uint32_t)(gs_regs.st >> 32);
    q.u = (uint32_t)(gs_regs.rgbaq >> 32);
    v.s = s.f;
    v.t = t.f;
    v.q = q.f;
    v.u = (uint16_t)(gs_regs.uv & 0x3FFF);
    v.v = (uint16_t)((gs_regs.uv >> 16) & 0x3FFF);
    v.f = (uint8_t)gs_regs.fog;
    extern uint64_t gs_xyz_cur;
    extern uint32_t gs_z_cur;
    v.x = (int32_t)(gs_xyz_cur & 0xFFFF) - (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF);
    v.y = (int32_t)((gs_xyz_cur >> 16) & 0xFFFF) - (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    v.z = gs_z_cur;
    uint32_t type = (uint32_t)gs_regs.prim & 7;
    int need = type == 0 ? 1 : (type == 1 || type == 2 || type == 6) ? 2 : 3;
    if (vn < 4) vq[vn++] = v;
    if (vn < need) return;
    if (draw) {
        uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)gs_regs.prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
        if (GJT_REC()) {                           /* (--gifjt 2: the draw hashed, not done) */
            gjt_mix(0xD0 | (uint64_t)(attr | (type & 7)) << 8);
            for (int i = 0; i < need; i++) {
                const GsVertex *x = &vq[i];
                uint32_t fs, ft, fq;
                memcpy(&fs, &x->s, 4); memcpy(&ft, &x->t, 4); memcpy(&fq, &x->q, 4);
                gjt_mix((uint64_t)(uint32_t)x->x | (uint64_t)(uint32_t)x->y << 32);
                gjt_mix((uint64_t)x->z | (uint64_t)x->r << 32 | (uint64_t)x->g << 40 | (uint64_t)x->b << 48 | (uint64_t)x->a << 56);
                gjt_mix((uint64_t)fs | (uint64_t)ft << 32);
                gjt_mix((uint64_t)fq | (uint64_t)x->u << 32 | (uint64_t)x->v << 48);
                gjt_mix(x->f);
            }
        } else
        gs_draw(attr | (type & 7), vq, need);
        gs_stats[0]++;
    }
    switch (type) {
    case 0: case 1: case 3: case 6: vn = 0; break;                         /* lists */
    case 2: vq[0] = vq[1]; vn = 1; break;                                 /* line strip */
    case 4: vq[0] = vq[1]; vq[1] = vq[2]; vn = 2; break;                   /* triangle strip */
    case 5: vq[1] = vq[2]; vn = 2; break;                                 /* fan: keep the centre */
    default: vn = 0; break;
    }
    (void)vstrip;
}

uint64_t gs_xyz_cur;
uint32_t gs_z_cur;

uint32_t gs_key_ver;                               /* bumped by writes of the registers in the GPU's batch key */
/* --ui6 bit 2 (U3): TEX1 writes bump gs_key_ver only for a new value, as --keyver does for the key's other registers
   (every UI sprite record re-sends TEX1 with the value it had: each made ff12_gpu.c's key cache rebuild the key); the
   key reads TEX1's value only. Checked by --keyver 2 (KEYVER MISMATCH) */
static int u6_kv = -1;
static void reg_write(int reg, uint64_t v)
{
    GsRegs *r = &gs_regs;
    /* the registers in the GPU's batch key: 06-09, 16, 17, 3b, 40-43, 46-4f (a bit each; reg is A+D's byte, or < 0x10) */
    static const uint64_t keyreg[2] = {0x0800000000C003C0ull, 0xFFCFull};
    if ((unsigned)reg < 0x80 && (keyreg[reg >> 6] >> (reg & 63) & 1)) {
        if (ff12_keyver > 0) {                     /* --keyver: only a new value (the field the case below writes) */
            const uint64_t *f; uint64_t nv = v;
            switch (reg) {
            case 0x06: case 0x07: f = &r->tex0[reg - 6]; break;
            case 0x08: case 0x09: f = &r->clamp[reg - 8]; break;
            case 0x16: case 0x17: {
                uint64_t m = (63ull << 20) | (0x3FFFull << 37) | (15ull << 51) | (1ull << 55) | (31ull << 56) | (7ull << 61);
                f = &r->tex0[reg - 0x16]; nv = (*f & ~m) | (v & m); break;
            }
            case 0x3b: f = &r->texa; break;
            case 0x40: case 0x41: f = &r->scissor[reg - 0x40]; break;
            case 0x42: case 0x43: f = &r->alpha[reg - 0x42]; break;
            case 0x46: f = &r->colclamp; break;
            case 0x47: case 0x48: f = &r->test[reg - 0x47]; break;
            case 0x49: f = &r->pabe; break;
            case 0x4a: case 0x4b: f = &r->fba[reg - 0x4a]; break;
            case 0x4c: case 0x4d: f = &r->frame[reg - 0x4c]; break;
            default: f = &r->zbuf[reg - 0x4e]; break;   /* (0x4e, 0x4f) */
            }
            if (*f != nv) gs_key_ver++;
        } else gs_key_ver++;
    }
    switch (reg) {
    case 0x00: r->prim = v; vn = 0; break;
    case 0x01: r->rgbaq = v; break;
    case 0x02: r->st = v; break;
    case 0x03: r->uv = v; break;
    case 0x04: case 0x0c:                            /* XYZF2 / XYZF3 */
        gs_xyz_cur = v & 0xFFFFFFFFull;
        gs_z_cur = (uint32_t)((v >> 32) & 0xFFFFFF);
        r->fog = v >> 56;
        vertex_kick(reg == 0x04);
        break;
    case 0x05: case 0x0d:                            /* XYZ2 / XYZ3 */
        gs_xyz_cur = v & 0xFFFFFFFFull;
        gs_z_cur = (uint32_t)(v >> 32);
        vertex_kick(reg == 0x05);
        break;
    case 0x06: case 0x07:
        {   /* debug: FF12_PRIMDBG program: its texture register writes */
            static uint64_t dbg_prog;
            static int dbg_init, dbg_n;
            if (!dbg_init) { const char *e = getenv("FF12_PRIMDBG"); dbg_prog = e ? strtoull(e, 0, 16) : 0; dbg_init = 1; }
            if (dbg_prog && ff12_cur_prog == dbg_prog && dbg_n < 80) {
                dbg_n++;
                LOG("REGDBG TEX0_%d = %016llx (CLAMP %llx)\n", reg - 5, (unsigned long long)v,
                    (unsigned long long)r->clamp[reg - 6]);
            }
        }
        if (GJT_REC()) { r->tex0[reg - 6] = v; gjt_mix(0x60 | (uint64_t)reg << 8); gjt_mix(v); break; }   /* (--gifjt 2) */
        if (SEQ()) LOG("SEQ   TEX0_%d %016llx (prog %llx)\n", reg - 5, (unsigned long long)v,
                            (unsigned long long)ff12_cur_prog);
        r->tex0[reg - 6] = v; dl_clut(v); clut_load(v); break;
    case 0x08: case 0x09: r->clamp[reg - 8] = v; break;
    case 0x0a: r->fog = v >> 56; if (ff12_fog > 0) gs_key_ver++; break;   /* (--fog: FOG, FOGCOL in an FGE draw's key) */
    case 0x14: case 0x15:                            /* (--texfilt: in the key; --ui6 bit 2: as --keyver, a new value only) */
        if (__builtin_expect(u6_kv < 0, 0)) { extern int ff12_ui6_on(void); u6_kv = ff12_ui6_on(); }
        if (ff12_texfilt > 0 && (!(u6_kv & 4) || r->tex1[reg - 0x14] != v)) gs_key_ver++;
        r->tex1[reg - 0x14] = v; break;
    case 0x16: case 0x17: {                          /* TEX2: the TEX0 fields PSM, CBP, CPSM, CSM, CSA, CLD */
        uint64_t m = 0xFFFFFFE0000FFFFFull & ~(63ull << 14);
        m = (63ull << 20) | (0x3FFFull << 37) | (15ull << 51) | (1ull << 55) | (31ull << 56) | (7ull << 61);
        r->tex0[reg - 0x16] = (r->tex0[reg - 0x16] & ~m) | (v & m);
        if (GJT_REC()) { gjt_mix(0x16 | (uint64_t)reg << 8); gjt_mix(r->tex0[reg - 0x16]); break; }   /* (--gifjt 2) */
        clut_load(r->tex0[reg - 0x16]);
        break;
    }
    case 0x18: case 0x19: r->xyoffset[reg - 0x18] = v; break;
    case 0x1a: r->prmodecont = v; break;
    case 0x1b: r->prmode = v; break;
    case 0x1c: r->texclut = v; break;
    case 0x22: r->scanmsk = v; break;
    case 0x34: case 0x35: r->miptbp1[reg - 0x34] = v; break;
    case 0x36: case 0x37: r->miptbp2[reg - 0x36] = v; break;
    case 0x3b: r->texa = v; break;
    case 0x3d: r->fogcol = v; if (ff12_fog > 0) gs_key_ver++; break;
    case 0x40: case 0x41: r->scissor[reg - 0x40] = v; break;
    case 0x42: case 0x43: r->alpha[reg - 0x42] = v; break;
    case 0x44: r->dimx = v; break;
    case 0x45: r->dthe = v; break;
    case 0x46: r->colclamp = v; break;
    case 0x47: case 0x48: r->test[reg - 0x47] = v; break;
    case 0x49: r->pabe = v; break;
    case 0x4a: case 0x4b: r->fba[reg - 0x4a] = v; break;
    case 0x4c: case 0x4d: r->frame[reg - 0x4c] = v; break;
    case 0x4e: case 0x4f: r->zbuf[reg - 0x4e] = v; break;
    case 0x50: r->bitbltbuf = v; break;
    case 0x51: r->trxpos = v; break;
    case 0x52: r->trxreg = v; break;
    case 0x53: r->trxdir = v;
        if (GJT_REC()) { gjt_mix(0x53); gjt_mix(v); break; }   /* (--gifjt 2) */
        if (SEQ()) LOG("SEQ   IMAGE dbp %llx dpsm %llx dir %llu (prog %llx)\n",
                            (unsigned long long)((r->bitbltbuf >> 32) & 0x3FFF),
                            (unsigned long long)((r->bitbltbuf >> 56) & 63), (unsigned long long)(v & 3),
                            (unsigned long long)ff12_cur_prog);
        dl_trx(); trx_start(); break;
    case 0x54: trx_feed = -1; if (GJT_REC()) { gjt_mix(0x54); gjt_mix(v); break; } trx_data((const uint8_t *)&v, 8); break;      /* HWREG */
    default: break;
    }
}

/* ------------------------------------------------------------------ GIF packets */
typedef struct { int active; uint32_t nloop, nreg, flg, eop, regi; uint64_t regs; } GifPath;
static GifPath gp[4];

static void gif_qword(int path, const uint8_t *q)
{
    GifPath *g = &gp[path];
    gif_cur_path = path;
    uint64_t lo, hi;
    memcpy(&lo, q, 8);
    memcpy(&hi, q + 8, 8);
    if (!g->active) {                                /* a GIFtag */
        {   /* debug: FF12_TAGHIST=<from frame>: tags by path, mode, registers and PRIM type, weighted by NLOOP (every 600
               frames; those the fast path takes do not come here) */
            static long long from = -2;
            static struct { uint64_t key, n, loops; } th[64];
            static uint64_t last;
            if (from == -2) { const char *e = getenv("FF12_TAGHIST"); from = e ? atoll(e) : -1; }
            if (from >= 0 && (long long)hle_frame >= from) {
                uint64_t pr = ((lo >> 46) & 1) ? (lo >> 47) & 7 : 8 | (gs_regs.prim & 7);
                uint64_t key = (uint64_t)path << 60 | ((lo >> 58) & 3) << 56 | ((lo >> 60) & 15) << 52 |
                               (hi & 0xFFFFFFFFFFull) << 8 | pr;
                int k = 0;
                while (k < 64 && th[k].n && th[k].key != key) k++;
                if (k < 64) { th[k].key = key; th[k].n++; th[k].loops += lo & 0x7FFF; }
                if (hle_frame >= last + 600) {
                    last = hle_frame;
                    for (int r = 0; r < 12; r++) {
                        int b = -1;
                        for (int i = 0; i < 64; i++) if (th[i].n && (b < 0 || th[i].loops > th[b].loops)) b = i;
                        if (b < 0) break;
                        uint64_t x = th[b].key;
                        LOG("TAGHIST f%llu: path %llu flg %llu nreg %llu regs %010llx prim %s%llu: %llu tags, %llu loops\n",
                            (unsigned long long)hle_frame, (unsigned long long)(x >> 60), (unsigned long long)((x >> 56) & 3),
                            (unsigned long long)((x >> 52) & 15), (unsigned long long)((x >> 8) & 0xFFFFFFFFFFull),
                            (x & 8) ? "cur " : "", (unsigned long long)(x & 7), (unsigned long long)th[b].n,
                            (unsigned long long)th[b].loops);
                        th[b].loops = 0;
                    }
                    memset(th, 0, sizeof th);
                }
            }
        }
        g->nloop = (uint32_t)(lo & 0x7FFF);
        g->eop = (uint32_t)(lo >> 15) & 1;
        g->flg = (uint32_t)(lo >> 58) & 3;
        g->nreg = (uint32_t)(lo >> 60) & 15;
        if (!g->nreg) g->nreg = 16;
        g->regs = hi;
        g->regi = 0;
        if ((lo >> 46) & 1) reg_write(0x00, (lo >> 47) & 0x7FF);           /* PRE: PRIM */
        g->active = g->nloop != 0;
        gs_stats[1]++;
        return;
    }
    if (g->flg == 0) {                               /* PACKED */
        int r = (int)((g->regs >> (4 * g->regi)) & 15);
        uint32_t w[4];
        memcpy(w, q, 16);
        switch (r) {
        case 0x0: reg_write(0x00, lo & 0x7FF); break;
        case 0x1:
            gs_regs.rgbaq = (uint64_t)(w[0] & 255) | ((uint64_t)(w[1] & 255) << 8) | ((uint64_t)(w[2] & 255) << 16) |
                            ((uint64_t)(w[3] & 255) << 24) | ((uint64_t)(*(uint32_t *)&gs_regs.q) << 32);
            break;
        case 0x2: {
            gs_regs.st = (uint64_t)w[0] | ((uint64_t)w[1] << 32);
            memcpy(&gs_regs.q, &w[2], 4);
            gs_regs.rgbaq = (gs_regs.rgbaq & 0xFFFFFFFFull) | ((uint64_t)w[2] << 32);
            break;
        }
        case 0x3: gs_regs.uv = (uint64_t)(w[0] & 0x3FFF) | ((uint64_t)(w[1] & 0x3FFF) << 16); break;
        case 0x4: {                                  /* XYZF2: X, Y 16 bits, Z 24, F 8; ADC bit 111 -> no kick */
            uint64_t v = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16) |
                         ((uint64_t)((w[2] >> 4) & 0xFFFFFF) << 32) | ((uint64_t)((w[3] >> 4) & 0xFF) << 56);
            reg_write((hi >> 47) & 1 ? 0x0c : 0x04, v);
            break;
        }
        case 0x5: {                                  /* XYZ2: X, Y 16 bits, Z 32; ADC bit 111 */
            uint64_t v = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16) | ((uint64_t)w[2] << 32);
            reg_write((hi >> 47) & 1 ? 0x0d : 0x05, v);
            break;
        }
        case 0xa: gs_regs.fog = (w[3] >> 4) & 0xFF; if (ff12_fog > 0) gs_key_ver++; break;
        case 0xc: case 0xd: reg_write(r, lo); break;
        case 0xe: reg_write((int)(hi & 0xFF), lo); break;                  /* A+D */
        case 0xf: break;
        default: reg_write(r, lo); break;            /* TEX0 / CLAMP: the register value in the low 64 bits */
        }
        if (++g->regi == g->nreg) {
            g->regi = 0;
            if (--g->nloop == 0) g->active = 0;
        }
    } else if (g->flg == 1) {                        /* REGLIST: two 64-bit values per quadword */
        for (int k = 0; k < 2 && g->active; k++) {
            int r = (int)((g->regs >> (4 * g->regi)) & 15);
            uint64_t v = k ? hi : lo;
            if (r != 0xe && r != 0xf) reg_write(r, v);
            if (++g->regi == g->nreg) {
                g->regi = 0;
                if (--g->nloop == 0) g->active = 0;
            }
        }
    } else {                                         /* IMAGE */
        if (GJT_REC()) { gjt_mix(0x1A); gjt_mix(lo); gjt_mix(hi); if (--g->nloop == 0) g->active = 0; return; }   /* (--gifjt 2) */
        if (src_pending) { src_path = path; src_log(q); }
        trx_feed = path;
        ff12_in_img[path & 3] += 16;
        GSP_ADD(img_bytes, 16);
        trx_data(q, 16);
        if (--g->nloop == 0) g->active = 0;
    }
}

/* --gifjt 1 (C3): a tag's PACKED / REGLIST data quadwords decoded in one loop - the register of each from the tag's
   list (made once per REGS value), RGBAQ / ST / UV / XYZF2 / XYZ2 / NOP inline as gif_qword and reg_write do them,
   A+D and the other registers through reg_write (its switch). The same writes in the same order: pure decode, a
   vertex_kick per vertex as before (no runs). Tags themselves and IMAGE data stay gif_qword's / gif_walk's.
   2 (host): every walk done both ways first in a record mode (draws, CLUT loads, transfers hashed, not done) from the
   same state, the hashes and the GS registers / vertex queue / GIF state compared (LOUD on a mismatch), then done. */
static uint8_t gjt_rl[4][16];
static uint64_t gjt_rlk[4];
static int gjt_rlok[4];
uint64_t gs_gjt_st[4];                             /* --gifjt: quadwords taken, runs, checked walks, mismatches */
static uint32_t gjt_run(int path, GifPath *g, const uint8_t *q, uint32_t m)
{
    if (!gjt_rlok[path] || gjt_rlk[path] != g->regs) {
        for (int k = 0; k < 16; k++) gjt_rl[path][k] = (uint8_t)((g->regs >> (4 * k)) & 15);
        gjt_rlk[path] = g->regs;
        gjt_rlok[path] = 1;
    }
    const uint8_t *rl = gjt_rl[path];
    gif_cur_path = path;
    uint32_t k = 0, regi = g->regi, nreg = g->nreg, nloop = g->nloop;
    GsRegs *R = &gs_regs;
    if (g->flg == 0) {                               /* PACKED */
        for (; k < m; k++) {
            const uint8_t *p = q + 16 * k;
            uint32_t w[4];
            memcpy(w, p, 16);
            switch (rl[regi]) {
            case 0x1:
                R->rgbaq = (uint64_t)(w[0] & 255) | ((uint64_t)(w[1] & 255) << 8) | ((uint64_t)(w[2] & 255) << 16) |
                           ((uint64_t)(w[3] & 255) << 24) | ((uint64_t)(*(uint32_t *)&R->q) << 32);
                break;
            case 0x2:
                R->st = (uint64_t)w[0] | ((uint64_t)w[1] << 32);
                memcpy(&R->q, &w[2], 4);
                R->rgbaq = (R->rgbaq & 0xFFFFFFFFull) | ((uint64_t)w[2] << 32);
                break;
            case 0x3: R->uv = (uint64_t)(w[0] & 0x3FFF) | ((uint64_t)(w[1] & 0x3FFF) << 16); break;
            case 0x4:                                /* (reg_write 0x04 / 0x0c: no key register) */
                gs_xyz_cur = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16);
                gs_z_cur = (w[2] >> 4) & 0xFFFFFF;
                R->fog = (w[3] >> 4) & 0xFF;
                vertex_kick(!((w[3] >> 15) & 1));
                break;
            case 0x5:                                /* (reg_write 0x05 / 0x0d) */
                gs_xyz_cur = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16);
                gs_z_cur = w[2];
                vertex_kick(!((w[3] >> 15) & 1));
                break;
            case 0xf: break;
            case 0xe: { uint64_t lo, hi; memcpy(&lo, p, 8); memcpy(&hi, p + 8, 8); reg_write((int)(hi & 0xFF), lo); break; }
            default:                                 /* PRIM, FOG, TEX0, CLAMP, XYZF3 / XYZ3, ...: gif_qword's own */
                g->regi = regi; g->nloop = nloop;
                gif_qword(path, p);
                regi = g->regi; nloop = g->nloop;
                if (!g->active) { k++; goto done; }
                continue;
            }
            if (++regi == nreg) {
                regi = 0;
                if (--nloop == 0) { g->active = 0; k++; break; }
            }
        }
    } else {                                         /* REGLIST: two 64-bit values a quadword */
        for (; k < m; k++) {
            const uint8_t *p = q + 16 * k;
            for (int h = 0; h < 2; h++) {
                uint64_t v;
                memcpy(&v, p + 8 * h, 8);
                switch (rl[regi]) {
                case 0x1: R->rgbaq = v; break;
                case 0x2: R->st = v; break;
                case 0x3: R->uv = v; break;
                case 0x4: gs_xyz_cur = v & 0xFFFFFFFFull; gs_z_cur = (uint32_t)((v >> 32) & 0xFFFFFF); R->fog = v >> 56; vertex_kick(1); break;
                case 0x5: gs_xyz_cur = v & 0xFFFFFFFFull; gs_z_cur = (uint32_t)(v >> 32); vertex_kick(1); break;
                case 0xe: case 0xf: break;
                default: reg_write(rl[regi], v); break;
                }
                if (++regi == nreg) {
                    regi = 0;
                    if (--nloop == 0) { g->active = 0; k++; goto done; }
                }
            }
        }
    }
done:
    g->regi = regi;
    g->nloop = nloop;
    gs_gjt_st[0] += k;
    gs_gjt_st[1]++;
    return k;
}

/* --shufsweep (ff12_gpu.c): FF12's block-shuffle copy packet - one DIRECT, an A+D tag (NLOOP 6, EOP) with TEXFLUSH,
   BITBLTBUF (CT16, the source its destination), TRXPOS (0,0) -> (8,0), TRXREG 8 x 8, TRXDIR 2, TEXFLUSH; ~1024 of them a
   frame for the ground shadow - taken without the general GIF walk: the tag's state, the four register writes and
   trx_start as gif_qword leaves and calls them (TEXFLUSH writes nothing here). Off while a GIF / transfer trace is on */
uint64_t gs_shs_st[2];                             /* copy packets taken; look-alikes (a TRXDIR in the 6th quadword)
                                                      left to the general walk */
static int shs_fast(void)
{
    static int on = -1;
    if (on < 0) {
        extern int ff12_gpu_shufsweep_on(void);
        on = ff12_gpu_shufsweep_on() > 0 && !getenv("FF12_TAGHIST") && !getenv("FF12_TRXLOG");
        if (on) { ff12_seq(); on = seq_off; }
    }
    return on;
}
static int shs_took;                               /* the last shs_packet's copy: taken by --c3 2's atlas (--shuffast) */
/* --shufrun (ff12_gpu.c ff12_gpu_shuf_again): after a taken copy p0, the run's next m packets that are the same copy
   but for the block (BITBLTBUF's SBP = DBP, TRXPOS) are taken as shs_packet + ff12_gpu_shuf_fast would take them
   (the GIF path's tag state, the transfer registers, the path's transfer order, the counters); returns how many */
static inline int shs_again1(uint64_t b2, uint64_t p3)   /* one such copy (its BITBLTBUF, TRXPOS): 1 taken */
{
    extern int ff12_gpu_shuf_again(uint32_t bp);
    if ((uint32_t)b2 != (uint32_t)(b2 >> 32) || (int)((b2 >> 24) & 63) != CT16) return 0;
    if (!ff12_gpu_shuf_again((uint32_t)(b2 & 0x3FFF))) return 0;
    gs_stats[1]++;
    gs_regs.bitbltbuf = b2;
    gs_regs.trxpos = p3;
    ++trx_ord[2];
    trx_x = (int)((p3 >> 32) & 2047);
    trx_y = (int)((p3 >> 48) & 2047);
    gs_stats[3]++;
    gs_shs_st[0]++;
    return 1;
}
static uint32_t shs_again(const uint8_t *p0, const uint8_t *d, uint32_t m)
{
    uint32_t k = 0;
    for (; k < m; k++, d += 112) {
        uint64_t b2, p3;
        if (memcmp(d, p0, 32) || memcmp(d + 40, p0 + 40, 8) || memcmp(d + 56, p0 + 56, 56)) break;
        memcpy(&b2, d + 32, 8); memcpy(&p3, d + 48, 8);
        if (!shs_again1(b2, p3)) break;
    }
    return k;
}
static int shs_packet(const uint8_t *d)
{
    shs_took = 0;
    uint64_t lo[7], hi[7];
    for (int i = 0; i < 7; i++) { memcpy(&lo[i], d + 16 * i, 8); memcpy(&hi[i], d + 16 * i + 8, 8); }
    if ((hi[5] & 0xFF) != 0x53) return 0;
    if (lo[0] != 0x1000000000008006ull || hi[0] != 0xE || (hi[1] & 0xFF) != 0x3F || (hi[2] & 0xFF) != 0x50 ||
        lo[3] != 0x0000000800000000ull || (hi[3] & 0xFF) != 0x51 || lo[4] != 0x0000000800000008ull ||
        (hi[4] & 0xFF) != 0x52 || lo[5] != 2 || (hi[6] & 0xFF) != 0x3F || (uint32_t)lo[2] != (uint32_t)(lo[2] >> 32) ||
        (int)((lo[2] >> 24) & 63) != CT16) {
        gs_shs_st[1]++;
        return 0;
    }
    GifPath *g = &gp[2];
    gs_stats[1]++;                                 /* the tag, as gif_qword counts it and leaves it */
    g->nloop = 0; g->eop = 1; g->flg = 0; g->nreg = 1; g->regs = hi[0]; g->regi = 0; g->active = 0;
    gif_cur_path = 2;
    gs_regs.bitbltbuf = lo[2];
    gs_regs.trxpos = lo[3];
    gs_regs.trxreg = lo[4];
    gs_regs.trxdir = lo[5];
    if (ff12_gpu_on && !def_cap && !usk_live && !gs_b2t_ndef && (gs_dofchk == 0 || (gs_dofchk < 0 && !gs_dofchk_on()))) {
        /* --shuffast 1 (ff12_gpu.c ff12_gpu_shuf_fast): a copy --c3 2's atlas takes, without trx_start's bookkeeping.
           What trx_start does for it first, kept: the path's transfer order, the transfer registers' state, the DOF
           target's page check; left out: the destination's pending transfers applied before the copy (the copy writes
           no GS memory: they land unchanged, in order, when a reader needs them). */
        extern int ff12_gpu_shuf_fast(uint32_t sbp, uint32_t dbp);
        extern void ff12_gpu_dof_trx(uint64_t bb, uint64_t pos, uint64_t rg);
        extern int ff12_shuffast;
        if (ff12_shuffast > 0 || ff12_shuffast < 0) {
            uint32_t bp = (uint32_t)(lo[2] & 0x3FFF);
            cap_G = 0;
            ++trx_ord[2];
            trx_x = (int)((lo[3] >> 32) & 2047);
            trx_y = (int)((lo[3] >> 48) & 2047);
            trx_nbits = 0;
            trx_bits = 0;
            cap_defer = 0;
            if (dw_on) { gs_gsmem_stats[6]++; dw_on = 0; }
            src_pending = 0;
            ff12_gpu_dof_trx(gs_regs.bitbltbuf, gs_regs.trxpos, gs_regs.trxreg);
            if (ff12_gpu_shuf_fast(bp, bp)) {
                trx_active = 0;
                gs_stats[3]++;
                gs_shs_st[0]++;
                shs_took = 1;
                return 1;
            }
            --trx_ord[2];                          /* (not taken: trx_start makes all of it again) */
        }
    }
    trx_start();
    gs_shs_st[0]++;
    return 1;
}

#ifdef HLE_VITA
extern int ff12_gspf;                              /* (vita/ff12_gfxq.c: --gspf) */
#endif
/* gs_gif's general walk: the GIF quadwords one by one, IMAGE runs in one transfer call */
static void gif_walk(int path, GifPath *g, const uint8_t *data, uint32_t n);
static int gif_fast_direct(const uint8_t *d, uint32_t n, uint32_t i);
int ff12_dfast = -1;                                /* --dfast (gif_fast_direct) */
uint64_t ff12_dfast_st[4];                         /* tags taken, vertices, tags declined, packets walked */
#ifndef HLE_VITA
/* --gifjt 2 (host): the walk of data done with gif_qword's decode and with gjt_run's from the same state in record
   mode; the hashes of what they did and the state they leave must match (then restored for the real walk) */
typedef struct { int path; GifPath *g; const uint8_t *data; uint32_t n, qw; int kind; } GjtJob;
static void gjt_do(const GjtJob *j);
static void gjt_check_job(const GjtJob *j);
static void gjt_check(int path, GifPath *g, const uint8_t *data, uint32_t n)
{
    GjtJob j = {path, g, data, n, 0, 0};
    gjt_check_job(&j);
}
static void gjt_check_job(const GjtJob *j)
{
    int path = j->path;
    GifPath *g = j->g;
    uint32_t n = j->n;
    GsRegs r0 = gs_regs;
    GifPath g0 = *g;
    GsVertex vq0[4];
    memcpy(vq0, vq, sizeof vq);
    int vn0 = vn, gcp0 = gif_cur_path, tf0 = trx_feed;
    uint64_t x0 = gs_xyz_cur, st0[16], gj0[4];
    uint32_t z0 = gs_z_cur, kv0 = gs_key_ver;
    memcpy(st0, gs_stats, sizeof st0);
    memcpy(gj0, gs_gjt_st, sizeof gj0);
    uint64_t h[2], xr[2];
    uint32_t zr[2], kv[2];
    GsRegs rr[2];
    GifPath gr[2];
    GsVertex vr[2][4];
    int vnr[2];
    for (int pass = 0; pass < 2; pass++) {
        gs_regs = r0; *g = g0; memcpy(vq, vq0, sizeof vq); vn = vn0; gs_xyz_cur = x0; gs_z_cur = z0; gs_key_ver = kv0;
        gjt_rec = 1; gjt_h = 0xCBF29CE484222325ull; gjt_cur = pass;
        gjt_do(j);
        gjt_rec = 0;
        h[pass] = gjt_h; rr[pass] = gs_regs; gr[pass] = *g; xr[pass] = gs_xyz_cur; zr[pass] = gs_z_cur; kv[pass] = gs_key_ver;
        vnr[pass] = vn;
        memset(vr[pass], 0, sizeof vr[pass]);
        for (int i = 0; i < vn && i < 4; i++) vr[pass][i] = vq[i];
    }
    gjt_cur = 1;
    int bad = h[0] != h[1] || memcmp(&rr[0], &rr[1], offsetof(GsRegs, q) + 4) || xr[0] != xr[1] || zr[0] != zr[1] ||
              kv[0] != kv[1] || vnr[0] != vnr[1] || gr[0].active != gr[1].active || gr[0].nloop != gr[1].nloop ||
              gr[0].regi != gr[1].regi || gr[0].flg != gr[1].flg || gr[0].nreg != gr[1].nreg;
    for (int i = 0; i < vnr[0] && i < 4 && !bad; i++) {
        const GsVertex *a = &vr[0][i], *b = &vr[1][i];
        bad = a->x != b->x || a->y != b->y || a->z != b->z || a->r != b->r || a->g != b->g || a->b != b->b ||
              a->a != b->a || memcmp(&a->s, &b->s, 4) || memcmp(&a->t, &b->t, 4) || memcmp(&a->q, &b->q, 4) ||
              a->u != b->u || a->v != b->v || a->f != b->f;
    }
    gs_gjt_st[2]++;
    if (bad) {
        gs_gjt_st[3]++;
        static int lim = 30;
        if (lim > 0) {
            lim--;
            LOG("GIFJT MISMATCH f%llu: path %d, %u quadwords: hash %016llx / %016llx, regs %d, vn %d / %d, gif %d %u %u / %d %u %u\n",
                (unsigned long long)hle_frame, path, n, (unsigned long long)h[0], (unsigned long long)h[1],
                memcmp(&rr[0], &rr[1], offsetof(GsRegs, q) + 4) != 0, vnr[0], vnr[1], gr[0].active, gr[0].nloop,
                gr[0].regi, gr[1].active, gr[1].nloop, gr[1].regi);
        }
    }
    gs_regs = r0; *g = g0; memcpy(vq, vq0, sizeof vq); vn = vn0; gs_xyz_cur = x0; gs_z_cur = z0; gs_key_ver = kv0;
    gif_cur_path = gcp0; trx_feed = tf0;
    memcpy(gs_stats, st0, sizeof st0);
    memcpy(gj0 + 2, gs_gjt_st + 2, 2 * sizeof gj0[0]);
    memcpy(gs_gjt_st, gj0, sizeof gj0);
    static uint64_t said;
    if (hle_frame / 600 != said) {
        said = hle_frame / 600;
        LOG("GIFJT f%llu: walks checked %llu, mismatches %llu; quadwords taken %llu in %llu runs\n", (unsigned long long)hle_frame,
            (unsigned long long)gs_gjt_st[2], (unsigned long long)gs_gjt_st[3], (unsigned long long)gs_gjt_st[0],
            (unsigned long long)gs_gjt_st[1]);
    }
}
#endif
static void gif_walk(int path, GifPath *g, const uint8_t *data, uint32_t n)
{
    for (uint32_t i = 0; i < n;) {
#ifdef HLE_VITA
        if (!(i & 1) && ff12_gspf > 0) __builtin_prefetch(data + 16 * (size_t)i + 256);   /* (--gspf: the walk's next lines) */
#endif
        if (g->active && g->flg >= 2) {              /* IMAGE data: the whole run in one transfer call */
            uint32_t m = n - i < g->nloop ? n - i : g->nloop;
#ifndef HLE_VITA
            if (gjt_rec) {                           /* (--gifjt 2: hashed, as gif_qword's IMAGE does it) */
                for (uint32_t j = 0; j < m; j++) { uint64_t a, b; memcpy(&a, data + 16 * (i + j), 8); memcpy(&b, data + 16 * (i + j) + 8, 8); gjt_mix(0x1A); gjt_mix(a); gjt_mix(b); }
                g->nloop -= m; if (!g->nloop) g->active = 0; i += m; continue;
            }
#endif
            if (src_pending) { src_path = path & 3; src_log(data + 16 * i); }
            gif_cur_path = trx_feed = path & 3;
            ff12_in_img[path & 3] += 16 * (uint64_t)m;
            GSP_ADD(img_bytes, 16 * (uint64_t)m);
            trx_data(data + 16 * i, 16 * m);
            g->nloop -= m;
            if (!g->nloop) g->active = 0;
            i += m;
            continue;
        }
        if (gjt_cur && g->active) { i += gjt_run(path & 3, g, data + 16 * i, n - i); continue; }   /* (--gifjt) */
        if (!g->active && path == 2 && ff12_dfast) {   /* --dfast: a DIRECT vertex tag in one go (as path1_walk's gif_fast_tris) */
            if (ff12_dfast < 0) { const char *e = getenv("FF12_DFAST"); ff12_dfast = e ? atoi(e) : FF12_DEF_DFAST; }
            if (ff12_dfast && !GJT_REC()) {
                uint32_t took = gif_fast_direct(data, n, i);
                if (took) { i += took; continue; }
            }
        }
        gif_qword(path & 3, data + 16 * i);
        i++;
    }
}

/* --uinat2 bit 3 (uinat3 S1c): a GIF transfer of PACKED A+D tags whose registers neither read nor load the CLUT, touch
   GS memory nor draw (no PRIM, TEX0 / TEX2, TEXCLUT, transfer, vertex, SIGNAL / FINISH / LABEL registers: SCISSOR,
   TEST, ALPHA, FRAME, ... - the UI's scissor chunks) does not settle the owed CLUT loads: ui_kick keeps them owed over
   the same A+D writes inside the family's packets; the loads stay in their order for the next settle */
static uint64_t gs_ros_st[2];                      /* transfers that kept the loads owed, that settled them (bit 3 on) */
uint64_t *gs_ros_stats(void) { return gs_ros_st; }
static int gif_regonly(const GifPath *g, const uint8_t *d, uint32_t n)
{
    if (g->active || !n) return 0;
    for (uint32_t i = 0; i < n;) {
        uint64_t lo, hi;
        memcpy(&lo, d + 16 * i, 8); memcpy(&hi, d + 16 * i + 8, 8);
        const uint32_t nloop = (uint32_t)(lo & 0x7FFF), nreg = (uint32_t)(lo >> 60) & 15;
        if (((lo >> 58) & 3) != 0 || ((lo >> 46) & 1) || nreg != 1 || (hi & 15) != 0xE) return 0;   /* (PACKED, no PRE, A+D only) */
        if (i + 1 + nloop > n) return 0;
        for (uint32_t k = 0; k < nloop; k++) {
            const int a = d[16 * (i + 1 + k) + 8];
            if (!((a >= 0x08 && a <= 0x0b) || (a >= 0x14 && a <= 0x15) || (a >= 0x18 && a <= 0x1b) || a == 0x22 ||
                  (a >= 0x34 && a <= 0x3b) || a == 0x3d || (a >= 0x40 && a <= 0x4f) || a == 0x7f)) return 0;
        }
        i += 1 + nloop;
        if ((lo >> 15) & 1) return i == n;
    }
    return 0;
}
void gs_gif(int path, const uint8_t *data, uint32_t n)
{
    {
        static int ros = -1;
        if (ros < 0) { extern int ff12_uinat2(void); ros = (ff12_uinat2() & 8) != 0; }
        if (ros && gs_ui_nowe && path == 2 && gif_regonly(&gp[2], data, n)) gs_ros_st[0]++;
        else { if (ros && gs_ui_nowe) gs_ros_st[1]++; GS_UI_SETTLE(); }
    }
    PZ_SCOPE(gs);
    uint64_t prog = ff12_cur_prog;                   /* debug attribution: PATH2 / PATH3 draws count as program 2 / 3 */
    ff12_cur_prog = (uint64_t)(path & 3);
    GifPath *g = &gp[path & 3];
    ff12_in_gif[path & 3] += 16 * (uint64_t)n;
    if (path == 2 && n >= 7 && n % 7 == 0 && !g->active && shs_fast()) {
        uint32_t i = 0;                              /* (--shufrec: a run of copy packets in one DIRECT, each taken so) */
        while (i < n && shs_packet(data + 16 * (size_t)i)) {
            i += 7;
            if (shs_took && i < n) i += 7 * shs_again(data + 16 * (size_t)(i - 7), data + 16 * (size_t)i, (n - i) / 7);
        }
        if (i == n) {
            gif_cur_path = 0;
            ff12_cur_prog = prog;
            return;
        }
        data += 16 * (size_t)i;                      /* (the rest: the general walk) */
        n -= i;
    }
#ifndef HLE_VITA
    if (ff12_gifjt == 2) gjt_check(path, g, data, n);   /* (--gifjt 2: both decodes first, in record mode) */
#endif
    gif_walk(path, g, data, n);
    gif_cur_path = 0;
    ff12_cur_prog = prog;
}

/* --sweepq 1 (shadow2; host FF12_SWEEPQ; default 1, exact): gs_gif(2, ...) on n light-mask sweep copy packets that came
   compact (pack_main.c to_gif_copy, the Vita's ring 2: R_SWEEP) - the first packet's 7 quadwords (tmpl) and per copy
   its BITBLTBUF and TRXPOS (pr[2 i], pr[2 i + 1]: the low halves of its quadwords 2 and 3); every other byte of every
   packet is tmpl's. The same work in the same order as gs_gif on the packets in a row: the sweep fast path (shs_packet,
   then shs_again's per-copy part), and where it stops the general walk on the packets made again (64 at a time). The
   GS thread reads 16 bytes a copy instead of 112 (golden 5's fights: ~1100 copies a frame, read from memory the VIF1
   thread wrote: ~1.9 ms a presented frame on the device's GS thread) */
void gs_gif_sweep(const uint8_t *tmpl, const uint64_t *pr, uint32_t n)
{
    GS_UI_SETTLE();
    PZ_SCOPE(gs);
    uint64_t prog = ff12_cur_prog;
    ff12_cur_prog = 2;
    GifPath *g = &gp[2];
    ff12_in_gif[2] += 112 * (uint64_t)n;
    static uint8_t pk[64 * 112] __attribute__((aligned(16)));   /* (the GS side's thread only) */
    memcpy(pk, tmpl, 112);
    uint32_t i = 0;
    if (!g->active && shs_fast()) {
        while (i < n) {
            memcpy(pk + 32, &pr[2 * i], 8); memcpy(pk + 48, &pr[2 * i + 1], 8);
            if (!shs_packet(pk)) break;
            i++;
            if (shs_took)                          /* (shs_again: the next packets equal pk but for those two words) */
                while (i < n && shs_again1(pr[2 * i], pr[2 * i + 1])) i++;
        }
    }
    while (i < n) {                                /* (the rest: the general walk, as gs_gif goes on with it) */
        uint32_t k = n - i < 64 ? n - i : 64;
        for (uint32_t j = 0; j < k; j++) {
            uint8_t *o = pk + 112 * (size_t)j;
            memcpy(o, tmpl, 112);
            memcpy(o + 32, &pr[2 * (i + j)], 8); memcpy(o + 48, &pr[2 * (i + j) + 1], 8);
        }
        gif_walk(2, g, pk, 7 * k);
        i += k;
    }
    gif_cur_path = 0;
    ff12_cur_prog = prog;
}

/* --texmgr 2: GIF data that are a cached copy's (the producer compared them equal to the stream's); the reference is
   dropped after (a pending transfer captured by reference keeps its own) */
void gs_gif_ref(int path, TmBuf *b, uint32_t off, uint32_t nq)
{
    gif_ref = b;
    gs_gif(path, b->data + off, nq);
    gif_ref = NULL;
    ff12_tm_unref(b);
}

/* ------------------------------------------------------------------ software rasteriser (host debug view) */
static uint32_t tex_sample(int ctxt, float u, float v)
{
    uint64_t t0 = gs_regs.tex0[ctxt], cl = gs_regs.clamp[ctxt], ta = gs_regs.texa;
    uint32_t tbp = (uint32_t)(t0 & 0x3FFF), tbw = (uint32_t)((t0 >> 14) & 63);
    int psm = (int)((t0 >> 20) & 63), tw = 1 << ((t0 >> 26) & 15), th = 1 << ((t0 >> 30) & 15);
    int x = (int)u, y = (int)v;
    int wms = (int)(cl & 3), wmt = (int)((cl >> 2) & 3);
    int minu = (int)((cl >> 4) & 1023), maxu = (int)((cl >> 14) & 1023), minv = (int)((cl >> 24) & 1023),
        maxv = (int)((cl >> 34) & 1023);
    if (wms == 0) x &= tw - 1;                     /* REPEAT, CLAMP, REGION_CLAMP, REGION_REPEAT */
    else if (wms == 1) x = x < 0 ? 0 : x >= tw ? tw - 1 : x;
    else if (wms == 2) x = x < minu ? minu : x > maxu ? maxu : x;
    else x = (x & minu) | maxu;
    if (wmt == 0) y &= th - 1;
    else if (wmt == 1) y = y < 0 ? 0 : y >= th ? th - 1 : y;
    else if (wmt == 2) y = y < minv ? minv : y > maxv ? maxv : y;
    else y = (y & minv) | maxv;
    uint32_t c = rd_pix(psm, tbp, tbw, x, y);
    if (psm == T8 || psm == T8H) { c &= 255; return gs_clut16[c] ? gs_c16_rgba(gs_clut[c], ta) : gs_clut[c]; }
    if (psm == T4 || psm == T4HL || psm == T4HH) {
        c = ((uint32_t)((t0 >> 56) & 31) * 16 + c) & 255;                     /* CSA */
        return gs_clut16[c] ? gs_c16_rgba(gs_clut[c], ta) : gs_clut[c];
    }
    if (psm == CT16 || psm == CT16S) return gs_c16_rgba(c, ta);
    if (psm == CT24) c = (c & 0xFFFFFFu) | ((uint32_t)(ta & 255) << 24);
    return c;
}

static int clamp8(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

extern uint8_t gs_owner[2][512 * 448];
static void put_pixel(int ctxt, uint32_t prim, int x, int y, uint32_t z, int r, int g, int b, int a, float s,
                      float t, float q, int u, int v)
{
    uint64_t fr = gs_regs.frame[ctxt], zb = gs_regs.zbuf[ctxt], te = gs_regs.test[ctxt], sc = gs_regs.scissor[ctxt];
    if (x < (int)(sc & 2047) || x > (int)((sc >> 16) & 2047) || y < (int)((sc >> 32) & 2047) ||
        y > (int)((sc >> 48) & 2047)) { gs_reject[0]++; return; }
    int pixdbg = 0;
    {   /* debug: FF12_PIXDBG=<frame>:<x>:<y>: in that frame, every primitive that reaches the pixel (any target) */
        static long long pf = -2;
        static int px_, py_, n;
        if (pf == -2) { const char *e = getenv("FF12_PIXDBG"); pf = -1; if (e) sscanf(e, "%lld:%d:%d", &pf, &px_, &py_); }
        if (pf >= 0 && (long long)hle_frame == pf && x == px_ && y == py_ && n++ < 400) {
            pixdbg = 1;
            uint32_t zo = rd_pix(CT32, (uint32_t)(zb & 511) * 32, (uint32_t)((fr >> 16) & 63), x, y);
            LOG("PIXDBG f%lld prog %016llx prim %x FRAME %llx ZBUF %llx TEST %llx z %08x (buffer %08x) rgba %d %d %d %d%s\n",
                pf, (unsigned long long)ff12_cur_prog, prim, (unsigned long long)fr, (unsigned long long)zb,
                (unsigned long long)te, z, zo, r, g, b, a, prim & 16 ? " tex" : "");
        }
    }
    uint32_t fbp = (uint32_t)(fr & 511) * 32, fbw = (uint32_t)((fr >> 16) & 63), fpsm = (uint32_t)((fr >> 24) & 63);
    if (prim & 16) {                                 /* texture */
        float tu, tv;
        uint64_t t0 = gs_regs.tex0[ctxt];
        if (prim & 256) { tu = u / 16.0f; tv = v / 16.0f; }
        else {
            float qq = q != 0.0f ? q : 1.0f;
            tu = s / qq * (float)(1 << ((t0 >> 26) & 15));
            tv = t / qq * (float)(1 << ((t0 >> 30) & 15));
        }
        uint32_t c = tex_sample(ctxt, tu, tv);
        int tr = c & 255, tg = (c >> 8) & 255, tb = (c >> 16) & 255, tav = c >> 24;
        { int ps = pst_slot(); pst[ps].vsum += r + g + b; pst[ps].tsum += tr + tg + tb; pst[ps].nt++; pst[ps].tex0 = t0; }
        {   /* debug: FF12_PRIMDBG program: the textures it samples (TEX0, count, mean texel, a sample) */
            static uint64_t dbg_prog, tx[24], tn[24], ts[24];
            static float tuv[24][5];
            static uint64_t tcl[24], tpr[24];
            static int dbg_init, ntx;
            static uint64_t calls;
            if (!dbg_init) { const char *e = getenv("FF12_PRIMDBG"); dbg_prog = e ? strtoull(e, 0, 16) : 0; dbg_init = 1; }
            if (dbg_prog && ff12_cur_prog == dbg_prog) {
                int k = 0;
                while (k < ntx && tx[k] != t0) k++;
                if (k == ntx && ntx < 24) { tx[ntx] = t0; tuv[ntx][0] = tu; tuv[ntx][1] = tv; tuv[ntx][2] = s; tuv[ntx][3] = t; tuv[ntx][4] = q; tcl[ntx] = gs_regs.clamp[ctxt]; tpr[ntx] = prim; ntx++; }
                if (k < 24) { tn[k]++; ts[k] += tr + tg + tb; }
                if (++calls % 2000000 == 0)
                    for (int j = 0; j < ntx; j++)
                        LOG("TEXDBG TEX0 %016llx: %llu texels, mean rgb sum %llu, first uv %.1f %.1f stq %g %g %g prim %llx CLAMP %llx\n",
                            (unsigned long long)tx[j], (unsigned long long)tn[j],
                            (unsigned long long)(tn[j] ? ts[j] / tn[j] : 0), (double)tuv[j][0], (double)tuv[j][1],
                            (double)tuv[j][2], (double)tuv[j][3], (double)tuv[j][4], (unsigned long long)tpr[j],
                            (unsigned long long)tcl[j]);
            }
        }
        int tfx = (int)((t0 >> 35) & 3), tcc = (int)((t0 >> 34) & 1);
        switch (tfx) {
        case 0: r = tr * r >> 7; g = tg * g >> 7; b = tb * b >> 7; a = tcc ? tav * a >> 7 : a; break;
        case 1: r = tr; g = tg; b = tb; a = tcc ? tav : a; break;
        case 2: r = (tr * r >> 7) + a; g = (tg * g >> 7) + a; b = (tb * b >> 7) + a; a = tcc ? tav + a : a; break;
        default: r = (tr * r >> 7) + a; g = (tg * g >> 7) + a; b = (tb * b >> 7) + a; a = tcc ? tav : a; break;
        }
        r = clamp8(r); g = clamp8(g); b = clamp8(b); a = clamp8(a);
        if (pixdbg) LOG("PIXDBG   texel %08x TEX0 %016llx -> rgba %d %d %d %d\n", c, (unsigned long long)t0, r, g, b, a);
    }
    int zwrite = !((zb >> 32) & 1), fwrite_ = 1, rgb_only = 0;
    if (te & 1) {                                    /* alpha test */
        int aref = (int)((te >> 4) & 255), pass;
        switch ((te >> 1) & 7) {
        case 0: pass = 0; break;
        case 1: pass = 1; break;
        case 2: pass = a < aref; break;
        case 3: pass = a <= aref; break;
        case 4: pass = a == aref; break;
        case 5: pass = a >= aref; break;
        case 6: pass = a > aref; break;
        default: pass = a != aref; break;
        }
        if (!pass) {
            switch ((te >> 12) & 3) {
            case 0: gs_reject[1]++; return;                   /* KEEP */
            case 1: zwrite = 0; break;                        /* FB_ONLY */
            case 2: fwrite_ = 0; break;                       /* ZB_ONLY */
            default: zwrite = 0; rgb_only = 1; break;         /* RGB_ONLY: the destination alpha is kept */
            }
        }
    }
    if (((te >> 14) & 1) && fpsm != CT24) {          /* destination alpha test: DATM = the alpha MSB a pixel needs */
        uint32_t d = rd_pix((int)fpsm == CT16 ? CT16 : CT32, fbp, fbw, x, y);
        int msb = fpsm == CT16 || fpsm == CT16S ? (int)((d >> 15) & 1) : (int)(d >> 31);
        if (msb != (int)((te >> 15) & 1)) { gs_reject[1]++; return; }
    }
    uint32_t zbp = (uint32_t)(zb & 511) * 32;
    if ((te >> 16) & 1) {                            /* depth test (Z stored as CT32 at ZBP here) */
        uint32_t zo = rd_pix(CT32, zbp, fbw, x, y);
        int ps = pst_slot();
        if (z < pst[ps].zmin) pst[ps].zmin = z;
        if (z > pst[ps].zmax) pst[ps].zmax = z;
        if (zo < pst[ps].zbmin) pst[ps].zbmin = zo;
        if (zo > pst[ps].zbmax) pst[ps].zbmax = zo;
        pst[ps].test = te; pst[ps].zbuf = zb; pst[ps].frame = fr;
        switch ((te >> 17) & 3) {
        case 0: gs_reject[2]++; return;
        case 2: if (z < zo) { gs_reject[3]++; pst[ps].zrej++; return; } break;
        case 3: if (z <= zo) { gs_reject[3]++; pst[ps].zrej++; return; } break;
        default: break;
        }
    }
    if (fwrite_) {
        uint32_t d = rd_pix((int)fpsm == CT16 ? CT16 : CT32, fbp, fbw, x, y);
        int dr, dg, db, da;
        if (fpsm == CT16 || fpsm == CT16S) {
            dr = (d & 31) << 3; dg = ((d >> 5) & 31) << 3; db = ((d >> 10) & 31) << 3; da = (d & 0x8000) ? 0x80 : 0;
        } else {
            dr = d & 255; dg = (d >> 8) & 255; db = (d >> 16) & 255; da = d >> 24;
        }
        if (prim & 64) {                             /* alpha blend: ((A - B) * C >> 7) + D */
            uint64_t al = gs_regs.alpha[ctxt];
            int sa = a, fix = (int)((al >> 32) & 255);
            int cs[3] = {r, g, b}, cd[3] = {dr, dg, db}, out[3];
            int cc = ((al >> 4) & 3) == 0 ? sa : ((al >> 4) & 3) == 1 ? da : fix;
            for (int k = 0; k < 3; k++) {
                int A = (al & 3) == 0 ? cs[k] : (al & 3) == 1 ? cd[k] : 0;
                int B = ((al >> 2) & 3) == 0 ? cs[k] : ((al >> 2) & 3) == 1 ? cd[k] : 0;
                int D = ((al >> 6) & 3) == 0 ? cs[k] : ((al >> 6) & 3) == 1 ? cd[k] : 0;
                out[k] = (((A - B) * cc) >> 7) + D;
                out[k] = (gs_regs.colclamp & 1) ? clamp8(out[k]) : (out[k] & 255);
            }
            r = out[0]; g = out[1]; b = out[2];
        }
        uint32_t msk = (uint32_t)(fr >> 32);
        if (gs_regs.fba[ctxt] & 1) a |= 0x80;        /* FBA: the alpha MSB written as 1 (after the blend) */
        if (fpsm == CT16 || fpsm == CT16S) {
            uint32_t p = (uint32_t)((r >> 3) | ((g >> 3) << 5) | ((b >> 3) << 10) | ((a & 0x80) << 8));
            if (rgb_only) p = (p & 0x7FFFu) | (d & 0x8000u);
            wr_pix((int)fpsm, fbp, fbw, x, y, p);
        } else {
            uint32_t p = (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
            if (fpsm == CT24) p = (p & 0xFFFFFFu) | (d & 0xFF000000u);
            if (rgb_only) msk |= 0xFF000000u;
            p = (p & ~msk) | (d & msk);
            wr_pix(CT32, fbp, fbw, x, y, p);
        }
    }
    if (zwrite && ((te >> 16) & 1)) wr_pix(CT32, zbp, fbw, x, y, z);
    gs_stats[4]++;
    if (pixdbg) LOG("PIXDBG   written %08x (fwrite %d zwrite %d ALPHA %llx)\n", rd_pix(CT32, fbp, fbw, x, y), fwrite_, zwrite,
                    (unsigned long long)gs_regs.alpha[ctxt]);
    if (fwrite_) gs_fbp_pixels[fr & 511]++;
    { int ps = pst_slot(); pst[ps].drawn++; pst[ps].osum += r + g + b;
#ifndef HLE_VITA                                   /* (heap 2026-11-01: the owner map is host debug, 448 KB) */
      if (fwrite_ && ((te >> 16) & 1) && ((fr & 511) == 0 || (fr & 511) == 0x70) && x >= 0 && x < 512 && y >= 0 && y < 448)
          gs_owner[(fr & 511) ? 1 : 0][y * 512 + x] = (uint8_t)(ps + 1);
#endif
    }
}

/* debug: the program (pst slot + 1) that last wrote each pixel of the two draw buffers, as colours; the legend is
   ff12_prog_stats_dump's order (slot k = colour k + 1) */
#ifdef HLE_VITA
void gs_owner_rgb(uint8_t *rgb, int buf) { (void)buf; memset(rgb, 0, 512 * 448 * 3); }
#else
uint8_t gs_owner[2][512 * 448];
void gs_owner_rgb(uint8_t *rgb, int buf)
{
    static const uint8_t pal[16][3] = {{0, 0, 0}, {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 0}, {255, 0, 255},
                                       {0, 255, 255}, {255, 128, 0}, {128, 0, 255}, {0, 128, 64}, {128, 128, 128},
                                       {255, 255, 255}, {128, 64, 0}, {255, 128, 192}, {64, 64, 160}, {160, 255, 128}};
    for (int i = 0; i < 512 * 448; i++) {
        int o = gs_owner[buf][i];
        const uint8_t *c = pal[o == 0 ? 0 : 1 + (o - 1) % 15];
        rgb[3 * i] = c[0]; rgb[3 * i + 1] = c[1]; rgb[3 * i + 2] = c[2];
    }
    memset(gs_owner[buf], 0, sizeof gs_owner[buf]);
}
#endif

static float edge(float ax, float ay, float bx, float by, float px, float py)
{
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

/* a run of triangle vertices (PRIM 3 list, 4 strip, 5 fan) as their kicks would draw them: the GPU takes the run
   whole, the software GS one primitive at a time. set_prim: PRIM written first (a GIF tag's PRE; the queue starts
   empty), else the queue must be empty already. adc: per vertex, its kick draws nothing (NULL: none). The queue and
   the vertex registers are left as the kicks leave them. v[] in GS terms (XYOFFSET applied). */
static int uik_live;                               /* (batch 3 P2: inside ui_kick, for its zones; read only with ff12_gz_on) */
/* (P2) a pack zone whose closing costs no call while the zones are off (ff12_gz_end returns at once for prev < 0) */
static inline void gzq_end(const int *prev) { if (__builtin_expect(*prev >= 0, 0)) ff12_gz_end(prev); }
#define GZQ_SCOPE(id)                                                                                                 \
    static int gz_slot_##id = -1;                                                                                     \
    int gz_prev_##id __attribute__((cleanup(gzq_end))) = ff12_gz_enter(&gz_slot_##id, #id)
void gs_native_tris(uint64_t prim, int set_prim, const GsVertex *v, int nv, const uint8_t *adc)
{
    GS_UI_SETTLE();                                /* (not in ui_kick's own runs) */
    if (set_prim) gs_regs.prim = prim;
    prim = gs_regs.prim;
    vn = 0;
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    uint32_t type = (uint32_t)prim & 7;
    uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
    if (nv <= 0) return;
    int ntri = type == 3 ? nv / 3 : nv - 2;
    if (ntri > 0) {
        dl_draw(attr | type, ctxt, v, nv, ntri);
        if (ff12_gpu_on && __builtin_expect(ff12_gz_on && uik_live, 0)) {   /* (P2: ui_kick's draws, their own zone) */
            GZQ_SCOPE(uk_gsdraw);
            extern int ff12_gpu_uiz, ff12_gz_samp; /* (batch 5 U0: its sub-zones and counters, ff12_gpu.c; only with timed zones,
                                                      --gsprof: under --rtprof's sampled zones they cost the board ~1 ms/vblank of GS
                                                      that main's rounds did not pay, batch 6 merge) */
            ff12_gpu_uiz = !ff12_gz_samp;
            ff12_gpu_tris(attr | type, ctxt, v, nv, adc);
            ff12_gpu_uiz = 0;
        } else if (ff12_gpu_on) {
            PZ_SCOPE(gsdraw);
            ff12_gpu_tris(attr | type, ctxt, v, nv, adc);
        } else
            for (int t = 0; t < ntri; t++) {
                int e = type == 3 ? 3 * t + 2 : t + 2;
                if (adc && adc[e]) continue;
                GsVertex tv[3] = {type == 3 ? v[e - 2] : type == 5 ? v[0] : v[e - 2], v[e - 1], v[e]};
                gs_draw(attr | type, tv, 3);
            }
        for (int t = 0; t < ntri; t++) gs_stats[0] += !(adc && adc[type == 3 ? 3 * t + 2 : t + 2]);
    }
    if (type == 3) {                               /* the queue: a list's leftover, a strip's last two, a fan's centre */
        vn = nv % 3;
        for (int i = 0; i < vn; i++) vq[i] = v[nv - vn + i];
    } else if (nv < 3) {
        vn = nv;
        for (int i = 0; i < vn; i++) vq[i] = v[i];
    } else {
        vq[0] = type == 5 ? v[0] : v[nv - 2];
        vq[1] = v[nv - 1];
        vn = 2;
    }
    const GsVertex *l = &v[nv - 1];                /* the registers as the last vertex leaves them */
    union { float f; uint32_t u; } s, t, q;
    s.f = l->s; t.f = l->t; q.f = l->q;
    gs_regs.st = s.u | (uint64_t)t.u << 32;
    gs_regs.rgbaq = l->r | (uint64_t)l->g << 8 | (uint64_t)l->b << 16 | (uint64_t)l->a << 24 | (uint64_t)q.u << 32;
    gs_regs.fog = l->f;
    memcpy(&gs_regs.q, &q.f, 4);
}

/* a run of triangles in clip space (PRIM written first; the GPU clips them); 0 = not possible (no GPU): the caller
   draws them another way. The vertex queue is left empty. */
int gs_native_tris_h(uint64_t prim, const GsHVertex *v, int nv)
{
    GS_UI_SETTLE();
    if (!ff12_gpu_on) return 0;
    gs_regs.prim = prim;
    vn = 0;
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    uint32_t type = (uint32_t)prim & 7;
    uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
    if (nv >= 3) {
        PZ_SCOPE(gsdraw);
        ff12_gpu_tris_h(attr | type, ctxt, v, nv);
        gs_stats[0] += (uint64_t)(type == 3 ? nv / 3 : nv - 2);
    }
    return 1;
}

/* a run of a native render mode's vertices for the native vertex shader (PRIM written first); 0 = not possible */
uint32_t ff12_np_tag;                              /* --npart 1024 (ff12_vflush.c np_flush): a tag in PRIM's high word - bit 31
                                                      set, the frame-sampling class in bits 0-7, the 7bae calls in the item
                                                      in bits 8-23; ff12_gpu.c gpu_native_tris_ reads it */
int gs_native_vs(uint64_t prim, const void *u, const void *v, int nv)
{
    GS_UI_SETTLE();
    const int quads = (int)((prim >> 62) & 1);     /* (--nrot 2048: a quad list, 4 vertices a quad) */
    ff12_np_tag = (uint32_t)(prim >> 32) & ~0x40000000u;
    prim &= 0xFFFFFFFFull;
    if (!ff12_gpu_on || !ff12_gpu_native_ok()) { ff12_np_tag = 0; return 0; }
    gs_regs.prim = prim;
    vn = 0;
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    uint32_t type = (uint32_t)prim & 7;
    uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
    if (nv >= 3) {
        PZ_SCOPE(gsdraw);
        extern int ff12_gpu_nq;
        ff12_gpu_nq = quads;
        ff12_gpu_native_tris(attr | type, ctxt, (const BeNative *)u, (const VtxN *)v, nv);
        ff12_gpu_nq = 0;
        gs_stats[0] += (uint64_t)(type == 3 ? (quads ? nv / 2 : nv / 3) : nv - 2);
    }
    ff12_np_tag = 0;
    return 1;
}

/* render mode 2's triangles for its vertex shader (PRIM written first); 0 = not possible */
int gs_native_vs2(uint64_t prim, const void *u, const void *v, int nv, const uint16_t *idx, int ni)
{
    GS_UI_SETTLE();
    if (!ff12_gpu_on || !ff12_gpu_native2_ok()) return 0;
    gs_regs.prim = prim;
    vn = 0;
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    uint32_t type = (uint32_t)prim & 7;
    uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
    if (ni >= 3) {
        PZ_SCOPE(gsdraw);
        ff12_gpu_native2_tris(attr | type, ctxt, (const BeNative2 *)u, (const VtxN2 *)v, nv, idx, ni);
        gs_stats[0] += (uint64_t)(ni / 3);
    }
    return 1;
}

/* B2 (ff12_b2.h): a batch record of render mode 1's calls from the VIF1 side - the GS registers as the calls left them
   (PRIM, the vertex queue), its triangles drawn at once */
void gs_b2_native(const void *rec)
{
    gs_b3_rec++;                                   /* (--usk1chk: GS-side work that does not bump ff12_gs_ev) */
    GS_UI_SETTLE();
    const B2Hdr *h = (const B2Hdr *)rec;
    gs_regs.prim = h->last_prim;
    vn = 0;
    if (!ff12_gpu_on || !(h->kind == 2 ? ff12_gpu_native2_ok() : h->kind == 4 ? ff12_gpu_char_ok() : ff12_gpu_native_ok())) return;
    GZ_SCOPE(b2draw);
    const uint8_t *p = (const uint8_t *)rec + b2_hdr_bytes(h->kind);   /* (--b2hdr: the kind's header) */
    if (h->kind == 3 || h->kind == 4) { ff12_gpu_b2_native(h, NULL, p, NULL); gs_stats[0] += h->ntri; return; }   /* (--cenv:
                                                      refs; --cchar: sub-draws) */
    const B2Soft *s = (const B2Soft *)p;
    const uint8_t *v = p + h->nsoft * sizeof(B2Soft);
    const uint16_t *idx = (const uint16_t *)(v + h->nv * b2_vtx_bytes(h->kind));
    ff12_gpu_b2_native(h, s, v, idx);
    gs_stats[0] += h->ntri;
}

/* --e4rec (ff12_e4rec.h): a record of E4's packets from the VIF1 side - the registers and the vertex queue as
   path1_walk / gif_fast_any / gs_native_tris leave them, the strips drawn by ff12_gpu_e4: consecutive strips of one
   PRIM and one state (A+D writes between them that change nothing in between) at once */
#define E4G_V 4096
#define E4G_S 64
static GsVertex e4g_v[E4G_V];
static uint8_t e4g_adc[E4G_V];
static const GsVertex *e4g_sv[E4G_S];
static const uint8_t *e4g_sa[E4G_S];
static int e4g_snv[E4G_S], e4g_ns, e4g_nv, e4g_ctxt;
static uint32_t e4g_prim;
/* --fxbox 2 (ff12_e4rec.h): the queued strips' sources; e4g_lz: GS vertices not made yet (strips e4g_lz0..e4g_ns-1) */
static E4RStrip e4g_rs[E4G_S];
static int e4g_lz;
const E4RStrip *ff12_e4_rs;
void (*ff12_e4_mat)(void);
/* one strip's GS vertices and ADC flags from its record vertices (gs_e4_rec's conversion; *fogp: FOG in and out) */
static inline void e4g_conv(GsVertex *g, uint8_t *ad, const E4RVtx *vx, const E4RVtxT *vt, int nv, int32_t ox, int32_t oy,
                            uint32_t s0, uint32_t t0, uint32_t qr, uint16_t uu, uint16_t uv, uint64_t *fogp)
{
    uint64_t fog = *fogp;
    for (int i = 0; i < nv; i++) {
        E4RVtx wt;
        const E4RVtx *w = &vx[i];
        GsVertex *o = &g[i];
        if (vt) {
            wt.xy = vt[i].xy; wt.z = vt[i].z; wt.rgba = vt[i].rgba; wt.fl = vt[i].fl; w = &wt;
            o->s = vt[i].s; o->t = vt[i].t; o->q = vt[i].q;
        } else {
        memcpy(&o->s, &s0, 4); memcpy(&o->t, &t0, 4); memcpy(&o->q, &qr, 4);
        }
        o->r = (uint8_t)w->rgba; o->g = (uint8_t)(w->rgba >> 8); o->b = (uint8_t)(w->rgba >> 16); o->a = (uint8_t)(w->rgba >> 24);
        o->u = uu; o->v = uv;
        if (w->fl & 2) fog = (w->fl >> 8) & 0xFF;
        o->f = (uint8_t)fog;
        o->x = (int32_t)(w->xy & 0xFFFF) - ox;
        o->y = (int32_t)(w->xy >> 16) - oy;
        o->z = w->z;
        ad[i] = (uint8_t)(w->fl & 1);
    }
    *fogp = fog;
}
static void e4g_mat(void)                          /* (--fxbox 2: the GS vertices of the queued strips, once) */
{
    if (!e4g_lz) return;
    for (int s = 0; s < e4g_ns; s++) {
        const E4RStrip *r = &e4g_rs[s];
        uint64_t fog = r->fog;
        e4g_conv((GsVertex *)e4g_sv[s], &e4g_adc[e4g_sv[s] - e4g_v], (const E4RVtx *)r->v, NULL, e4g_snv[s], r->ox, r->oy,
                 r->s0, r->t0, r->qr, r->uu, r->uv, &fog);
    }
    e4g_lz = 0;
}
static void e4g_draw(void)
{
    if (!e4g_ns) return;
    if (__builtin_expect(ff12_p2cnt, 0)) { ff12_p2[P2_E4_NGRP]++; ff12_p2[P2_E4_STRIPS] += (uint64_t)e4g_ns; }   /* (P2) */
    if (ff12_fxbox & 16) ff12_fxbox_gs[1]++;      /* (--fxbox census) */
    if (ff12_gpu_on) {
        PZ_SCOPE(gsdraw);
        if (e4g_lz) { ff12_e4_rs = e4g_rs; ff12_e4_mat = e4g_mat; }
        ff12_gpu_e4(e4g_prim, e4g_ctxt, e4g_ns, e4g_sv, e4g_snv, e4g_sa);
        ff12_e4_rs = NULL;
        e4g_lz = 0;
    } else {
        e4g_mat();
        uint32_t type = e4g_prim & 7;
        for (int s = 0; s < e4g_ns; s++) {
            const GsVertex *v = e4g_sv[s];
            int nv = e4g_snv[s], ntri = type == 3 ? nv / 3 : nv - 2;
            for (int t = 0; t < ntri; t++) {
                int e = type == 3 ? 3 * t + 2 : t + 2;
                if (e4g_sa[s] && e4g_sa[s][e]) continue;
                GsVertex tv[3] = {type == 3 ? v[e - 2] : type == 5 ? v[0] : v[e - 2], v[e - 1], v[e]};
                gs_draw(e4g_prim, tv, 3);
            }
        }
    }
    e4g_ns = 0;
    e4g_nv = 0;
}
static int e4g_same(uint64_t r, uint64_t v)        /* an A+D write that changes nothing the queued strips draw with */
{
    switch (r) {
    case 0x42: case 0x43: return gs_regs.alpha[r - 0x42] == v;
    case 0x47: case 0x48: return gs_regs.test[r - 0x47] == v;
    default: return 0;
    }
}
/* --prec (ff12_prec.c): an A+D write of the record that changes nothing - a CLAMP equal to the register; a TEX0 equal to
   the register whose CLUT load (if CLD asks) would load the same palette: the last load was of this TEX0 with a plain
   outcome and the CLUT buffer is as it left it (tl_*, as --texloop), and GS memory at CBP is unchanged since: no queued
   strip of this record (they draw into FRAME / ZBUF) and no pending GPU draw can write the CLUT's pages */
uint64_t gs_prec_st[2];                            /* writes left out, strip groups ended by a write */
static int prec_pages(uint32_t pg, uint64_t frame_or_zbuf, int z)   /* CLUT page pg inside the buffer's first pages? */
{
    const uint32_t bp = (uint32_t)(frame_or_zbuf & 0x1FF);
    const uint32_t bw = z ? (uint32_t)((gs_regs.frame[0] >> 16) & 0x3F) : (uint32_t)((frame_or_zbuf >> 16) & 0x3F);
    const uint32_t np = (bw ? bw : 10u) * 16u;     /* (a 512-line buffer of 32-bit pages, more than any target here) */
    return pg >= bp && pg < bp + np;
}
static int prec_same(uint64_t r, uint64_t v)
{
    switch (r) {
    case 0x08: case 0x09: return gs_regs.clamp[r - 8] == v;
    case 0x06: case 0x07: {
        const int k = (int)r - 6;
        if (gs_regs.tex0[k] != v) return 0;
        const uint32_t cld = (uint32_t)(v >> 61) & 7, cbp = (uint32_t)(v >> 37) & 0x3FFF;
        if (cld == 0) return 1;
        if (!(v == tl_tex0 && tl_ok && tl_ver == gs_clut_ver)) return 0;
        if ((cld == 4 || cld == 5) && clut_tex0_cbp == cbp) return 1;
        extern int ff12_gpu_pending_overlaps(uint32_t page, int npages);
        extern int ff12_gpu_soft_noop(void);
        const uint32_t pg = cbp >> 5;
        if (e4g_ns) for (int c = 0; c < 2; c++) if (prec_pages(pg, gs_regs.frame[c], 0) || prec_pages(pg, gs_regs.zbuf[c], 1)) return 0;
        if (ff12_gpu_on && (ff12_gpu_pending_overlaps(pg, 2) || !ff12_gpu_soft_noop())) return 0;
        return 1;
    }
    default: return 0;
    }
}
extern int ff12_gfuse;                             /* (ff12_gpu.c, lane GFUSE) */
/* --gfuse 128 (census): E4 records whose A+D items write ALPHA 0x44 / 0x48 - their items (type, n, prim, A+D writes), once
   per source tag (60 at most) */
const char *ff12_gsp_tag_name(uint16_t tag, char *b, size_t n);
static void gf_e4_diag(const E4RHdr *h)
{
    static uint16_t seen[60]; static int ns;
    const uint8_t *p = (const uint8_t *)h + sizeof *h, *end = (const uint8_t *)h + h->nb;
    int has = 0;
    for (uint32_t it = 0; it < h->nitem && p + sizeof(E4RItem) <= end; it++) {
        const E4RItem *x = (const E4RItem *)p;
        if (x->type != E4R_AD) break;
        const uint64_t *pr = (const uint64_t *)(x + 1);
        for (int j = 0; j < x->n; j++) if ((pr[2 * j] & 0xFE) == 0x42 && ((pr[2 * j + 1] & 0xFF) == 0x44 || (pr[2 * j + 1] & 0xFF) == 0x48)) has = 1;
        p += sizeof *x + 16u * x->n;
    }
    if (!has && h->nitem > 1) {                    /* (only leading A+D items are walked cheaply; else the first item's type) */
        const E4RItem *x = (const E4RItem *)((const uint8_t *)h + sizeof *h);
        has = x->type != E4R_AD && (x->prim & 0x50) == 0x50;
    }
    if (!has) return;
    for (int i = 0; i < ns; i++) if (seen[i] == (uint16_t)h->gsp) return;
    if (ns >= 60) return;
    seen[ns++] = (uint16_t)h->gsp;
    char b[1000], nm[96]; int o = 0;
    p = (const uint8_t *)h + sizeof *h;
    for (uint32_t it = 0; it < h->nitem && it < 10 && p + sizeof(E4RItem) <= end && o < 900; it++) {
        const E4RItem *x = (const E4RItem *)p;
        o += snprintf(b + o, sizeof b - (size_t)o, " [t%u n%u prim %03x", x->type, x->n, x->prim);
        if (x->type == E4R_AD) {
            const uint64_t *pr = (const uint64_t *)(x + 1);
            for (int j = 0; j < x->n && j < 8 && o < 900; j++) o += snprintf(b + o, sizeof b - (size_t)o, " r%02x=%llx", (unsigned)pr[2 * j], (unsigned long long)pr[2 * j + 1]);
            p += sizeof *x + 16u * x->n;
        } else if (x->type == E4R_STRIP) p += sizeof *x + sizeof(E4RVtx) * x->n;
        else if (x->type == E4R_STRIPT) p += sizeof *x + sizeof(E4RVtxT) * x->n;
        else { o += snprintf(b + o, sizeof b - (size_t)o, " ...]"); break; }
        o += snprintf(b + o, sizeof b - (size_t)o, "]");
    }
    LOG("GFUSE f%llu e4 record src %s items %u:%s\n", (unsigned long long)hle_frame,
        ff12_gsp_on ? ff12_gsp_tag_name((uint16_t)h->gsp, nm, sizeof nm) : "-", h->nitem, b);
}
void gs_e4_rec(const void *rec);
/* --gfuse 1 (ff12_gfuse.c gfu_loops): a fused strip whose TEST was not checked on the VIF1 side (E4RHdr.pad 2). Under a TEST
   where one draw is not both passes (DATE, an alpha test other than NEVER + FB_ONLY, depth GREATER) it is drawn as the two
   passes' strips (pass 2's ALPHA in vertex 0's pad): exact. 1 = drawn so */
static uint8_t gf_fb_buf[48u << 10] __attribute__((aligned(16)));
static uint64_t gf_fb_n[2];
static int gf_fallback(const E4RItem *x, const E4RVtxF *vf, int nv)
{
    const uint64_t prim = x->prim;
    const int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    const uint64_t te = gs_regs.test[ctxt];
    gf_fb_n[0]++;
    const int ok = !(te & 0xC000u) && (!(te & 1) ? !(((te >> 16) & 1) && ((te >> 17) & 3) == 3) : (te & 0x300Eu) == 0x1000u);
    if (ok) return 0;
    gf_fb_n[1]++;
    static uint64_t lf;
    if (hle_frame >= lf + 600) { lf = hle_frame; LOG("GFUSE f%llu: loop-form strips %llu, drawn as two passes (TEST %llx) %llu\n",
                                                     (unsigned long long)hle_frame, (unsigned long long)gf_fb_n[0], (unsigned long long)te,
                                                     (unsigned long long)gf_fb_n[1]); }
    const size_t need = sizeof(E4RHdr) + 2 * (sizeof(E4RItem) + sizeof(E4RVtxT) * (size_t)nv) + sizeof(E4RItem) + 16;
    if (need > sizeof gf_fb_buf) return 0;
    E4RHdr *hd = (E4RHdr *)(void *)gf_fb_buf;
    hd->nb = (uint32_t)need; hd->nitem = 3; hd->gsp = 0; hd->pad = 0;
    uint8_t *o = gf_fb_buf + sizeof *hd;
    for (int ps = 0; ps < 2; ps++) {
        if (ps) {
            E4RItem *a = (E4RItem *)(void *)o;
            a->type = E4R_AD; a->n = 1; a->prim = 0; a->adc = 0; a->pad = 0;
            uint64_t *ad = (uint64_t *)(a + 1); ad[0] = 0x42u + (uint64_t)ctxt; ad[1] = (uint64_t)vf[0].pad[0] | (uint64_t)vf[0].pad[1] << 32;
            o += sizeof *a + 16;
        }
        E4RItem *it = (E4RItem *)(void *)o;
        it->type = E4R_STRIPT; it->n = (uint16_t)nv; it->prim = (uint32_t)prim; it->adc = x->adc;
        it->pad = ps ? vf[nv - 1].rgba2 : vf[nv - 1].rgba1;
        E4RVtxT *v = (E4RVtxT *)(it + 1);
        for (int i = 0; i < nv; i++) {
            v[i].xy = vf[i].xy; v[i].z = vf[i].z; v[i].fl = vf[i].fl; v[i].rgba = ps ? vf[i].rgba2 : vf[i].rgba1;
            v[i].s = ps ? vf[i].s2 : vf[i].s1; v[i].t = ps ? vf[i].t2 : vf[i].t1; v[i].q = vf[i].q; v[i].pad = 0;
        }
        o += sizeof *it + sizeof(E4RVtxT) * (size_t)nv;
    }
    gs_e4_rec(gf_fb_buf);
    return 1;
}
void gs_e4_rec(const void *rec)
{
    gs_b3_rec++;                                   /* (--usk1chk) */
    GS_UI_SETTLE();
    (void)B1C();                                   /* (--fxbox resolved) */
    const int fxcen = ff12_fxbox & 16, fxlz = (ff12_fxbox & 3) == 3 && ff12_gpu_on;
    if (fxcen) ff12_fxbox_gs[0]++;
    const E4RHdr *h = (const E4RHdr *)rec;
    const int prec = h->pad == 1;                  /* (--prec, ff12_prec.c: the particle flush's sprite packets) */
    if (__builtin_expect(ff12_gfuse & 128, 0)) gf_e4_diag(h);   /* (--gfuse 128: records writing ALPHA 0x44 / 0x48, once a source) */
    const uint8_t *p = (const uint8_t *)rec + sizeof *h, *end = (const uint8_t *)rec + h->nb;
    for (uint32_t it = 0; it < h->nitem && p + sizeof(E4RItem) <= end; it++) {
        const E4RItem *x = (const E4RItem *)p;
        p += sizeof *x;
        if (x->type == E4R_AD && prec) {           /* (--prec: write by write - a TEX0 that is the same CLUT load again and
                                                      a CLAMP equal to the register are left out; a write that changes
                                                      what the queued strips draw with draws them first) */
            const uint64_t *pr = (const uint64_t *)p;
            p += 16u * x->n;
            for (int j = 0; j < x->n; j++) {
                const uint64_t r = pr[2 * j], v = pr[2 * j + 1];
                if (prec_same(r, v)) { gs_prec_st[0]++; continue; }
                if (e4g_ns && !e4g_same(r, v)) { gs_prec_st[1]++; e4g_draw(); }
                reg_write((int)r, v);
            }
            continue;
        }
        if (x->type == E4R_AD) {
            const uint64_t *pr = (const uint64_t *)p;
            p += 16u * x->n;
            if (fxcen) {                           /* (census: A+D items, those writing more than ALPHA_1 / TEST_1) */
                int oth = 0;
                for (int j = 0; j < x->n; j++) oth |= pr[2 * j] != 0x42 && pr[2 * j] != 0x47;
                ff12_fxbox_gs[2]++; ff12_fxbox_gs[3] += (uint64_t)oth;
            }
            int same = 1;
            for (int j = 0; j < x->n && same; j++) same = e4g_same(pr[2 * j], pr[2 * j + 1]);
            if (!same) {
                if (__builtin_expect(ff12_p2cnt, 0) && e4g_ns) {   /* (P2: by the first register that changed) */
                    int c = P2_E4_OTHER;
                    for (int j = 0; j < x->n; j++) if (!e4g_same(pr[2 * j], pr[2 * j + 1])) { c = pr[2 * j] == 0x42 || pr[2 * j] == 0x43 ? P2_E4_ALPHA : pr[2 * j] == 0x47 || pr[2 * j] == 0x48 ? P2_E4_TEST : P2_E4_OTHER; break; }
                    ff12_p2[c]++;
                }
                e4g_draw();
            }
            for (int j = 0; j < x->n; j++) reg_write((int)pr[2 * j], pr[2 * j + 1]);
            continue;
        }
        if (x->type == E4R_WATER) {                /* --wgpu 1: a water surface call for the GPU (ff12_nwater.c) */
            const E4RWater *wr = (const E4RWater *)p;
            const int rows = wr->rows, cols = wr->cols;
            p += sizeof *wr + 16u * (size_t)rows * (size_t)cols;
            if (e4g_ns) e4g_draw();
            uint64_t prim = x->prim;
            int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
            uint32_t type = (uint32_t)prim & 7;
            uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
            gs_regs.prim = prim;
            vn = 0;
            if (!rows) { ff12_gs_ev++; continue; }  /* (--wg2 4: culled on the VIF1 side - the GS side's entry as its cull) */
            if (ff12_gpu_on && ff12_gpu_water_ok() && rows >= 2 && cols >= 2) {
                PZ_SCOPE(gsdraw);
                { extern unsigned ff12_wg2_vdec; ff12_wg2_vdec = wr->pad[2]; }   /* (host FF12_WG2CHK: the VIF1 side's cull) */
                float hm;                          /* (--wg2 2: the height maximum from the VIF1 side) */
                if (wr->pad[1]) memcpy(&hm, &wr->pad[0], 4);
                ff12_gpu_water(attr | type, ctxt, &wr->u, &wr->w, (const uint32_t *)(wr + 1), rows, cols, wr->pad[1] ? &hm : NULL);
                gs_stats[0] += (uint64_t)(2 * (rows - 1) * (cols - 1));
            }
            continue;
        }
        if (x->type == E4R_STRIP7) {               /* --sv7 1: a call of unit 7429 (strip vertices) for the GPU (ff12_nfx.c) */
            const E4RStrip7 *c7 = (const E4RStrip7 *)p;
            const int nv = x->n, ni = (int)x->adc;
            const uint8_t *v7 = (const uint8_t *)(c7 + 1);
            const uint16_t *i7 = (const uint16_t *)(const void *)(v7 + (size_t)E4R_S7_VB * (size_t)nv);
            p += sizeof *c7 + (size_t)E4R_S7_VB * (size_t)nv + ((2u * (size_t)ni + 15u) & ~(size_t)15u);
            if (e4g_ns) e4g_draw();
            uint64_t prim = x->prim;
            int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
            uint32_t type = (uint32_t)prim & 7;
            uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
            gs_regs.prim = prim;
            vn = 0;
            if (ni > 0 && ff12_gpu_on) {
                PZ_SCOPE(gsdraw);
                ff12_gpu_strip7(attr | type, ctxt, c7, v7, nv, i7, ni);
                gs_stats[0] += (uint64_t)(ni / 3);
            } else ff12_gs_ev++;                   /* (nothing drawn: the entry as its GS-side work) */
            continue;
        }
        if (x->type == E4R_STRIPF || x->type == E4R_STRIPF2) {   /* --mflush 16: b78e's two passes as one strip (ff12_nfx.c pb78_run) */
            const E4RFu2 *xb = NULL;
            if (x->type == E4R_STRIPF2) { xb = (const E4RFu2 *)p; p += sizeof *xb; }   /* (--mflush 128: pass 2's TEX0) */
            const E4RVtxF *vf = (const E4RVtxF *)p;
            const int nv = x->n;
            p += sizeof(E4RVtxF) * (size_t)nv;
            if (e4g_ns) e4g_draw();
            if (h->pad == 2 && !xb && gf_fallback(x, vf, nv)) continue;   /* (--gfuse 1's loop form under an unsafe TEST) */
            uint64_t prim = x->prim;
            int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
            uint32_t type = (uint32_t)prim & 7;
            uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
            gs_regs.prim = prim;
            vn = 0;
            if (nv < 3) continue;
            int nt = 0;
            for (int i = 2; i < nv; i++) nt += !(vf[i].fl & 1);
            if (xb) {                              /* (--mflush 128) pass 1's palette row from the CLUT buffer now (pass 1's
                                                      header loaded it), then pass 2's CLUT load - the one its header does
                                                      right after this record (nothing between: that one then repeats it) -
                                                      and its row; the fused draw takes both palettes per batch */
                int g1 = 0, g2 = 0;
                const int r1 = nt && ff12_gpu_on ? ff12_gpu_fuse2_row(gs_regs.tex0[ctxt], &g1) : -1;
                clut_load(xb->tex0b);
                const int r2 = r1 >= 0 ? ff12_gpu_fuse2_row(xb->tex0b, &g2) : -1;
                if (nt && ff12_gpu_on) {
                    PZ_SCOPE(gsdraw);
                    ff12_gpu_fuse2(attr | type, ctxt, vf, nv, xb->tex0b, r1, g1, r2, g2);
                    gs_stats[0] += (uint64_t)nt;
                    gs_stats[1]++;
                } else ff12_gs_ev++;
            } else
            if (nt && ff12_gpu_on) {
                PZ_SCOPE(gsdraw);
                ff12_gpu_fuse(attr | type, ctxt, vf, nv);   /* (with pass 1's registers: the header before this record) */
                gs_stats[0] += (uint64_t)nt;
                gs_stats[1]++;
            } else ff12_gs_ev++;
            /* the registers and the vertex queue as pass 2's strip leaves them (its header follows this record) */
            int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
            uint64_t fog = gs_regs.fog;
            for (int i = 0; i < nv - 2; i++) if (vf[i].fl & 2) fog = (vf[i].fl >> 8) & 0xFF;
            E4RVtxT lt[2];
            for (int i = 0; i < 2; i++) {
                const E4RVtxF *e = &vf[nv - 2 + i];
                lt[i].xy = e->xy; lt[i].z = e->z; lt[i].rgba = e->rgba2; lt[i].fl = e->fl;
                lt[i].s = e->s2; lt[i].t = e->t2; lt[i].q = e->q; lt[i].pad = 0;
            }
            uint8_t adt[2];
            e4g_conv(vq, adt, (const E4RVtx *)(const void *)lt, lt, 2, ox, oy, 0, 0, 0, (uint16_t)(gs_regs.uv & 0x3FFF),
                     (uint16_t)((gs_regs.uv >> 16) & 0x3FFF), &fog);
            vn = 2;
            const E4RVtxF *e = &vf[nv - 1];
            uint32_t su, tu, qr;
            memcpy(&su, &e->s2, 4); memcpy(&tu, &e->t2, 4); memcpy(&qr, &e->q, 4);
            gs_regs.st = (uint64_t)su | ((uint64_t)tu << 32);
            memcpy(&gs_regs.q, &e->q, 4);
            gs_regs.rgbaq = (uint64_t)x->pad | ((uint64_t)qr << 32);
            gs_regs.fog = fog;
            gs_xyz_cur = e->xy;
            gs_z_cur = e->z;
            continue;
        }
        const E4RVtx *vx = (const E4RVtx *)p;
        const E4RVtxT *vt = x->type == E4R_STRIPT ? (const E4RVtxT *)p : NULL;   /* (--v1rec: S T Q a vertex) */
        int nv = x->n;
        p += (vt ? sizeof(E4RVtxT) : sizeof(E4RVtx)) * (size_t)nv;
        uint64_t prim = x->prim;                   /* (PRE: the tag's PRIM) */
        int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
        uint32_t type = (uint32_t)prim & 7;
        uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
        if (e4g_ns && ((attr | type) != e4g_prim || ctxt != e4g_ctxt || e4g_ns == E4G_S || e4g_nv + nv > E4G_V)) {
            if (__builtin_expect(ff12_p2cnt, 0)) ff12_p2[(attr | type) != e4g_prim || ctxt != e4g_ctxt ? P2_E4_PRIM : P2_E4_FULL]++;   /* (P2) */
            e4g_draw();
        }
        gs_regs.prim = prim;
        vn = 0;
        if (nv <= 0) continue;
        if (nv > E4G_V) nv = E4G_V;
        int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
        uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
        memcpy(&qr, &gs_regs.q, 4);
        uint16_t uu = (uint16_t)(gs_regs.uv & 0x3FFF), uv = (uint16_t)((gs_regs.uv >> 16) & 0x3FFF);
        uint64_t fog = gs_regs.fog;
        GsVertex *g = &e4g_v[e4g_nv];
        uint8_t *ad = &e4g_adc[e4g_nv];
        int ntri = type == 3 ? nv / 3 : nv - 2;
        /* --fxbox 2: a plain strip that is queued keeps its record vertices; its GS vertices wait (e4g_mat) */
        int lazy = fxlz && !vt && ntri > 0 && (e4g_lz || !e4g_ns);
        if (lazy && !dl_on()) {
            E4RStrip *rs = &e4g_rs[e4g_ns];
            rs->v = vx; rs->ox = ox; rs->oy = oy; rs->s0 = s0; rs->t0 = t0; rs->qr = qr; rs->uu = uu; rs->uv = uv;
            rs->fog = (uint8_t)fog; rs->adc = x->adc != 0;
            uint32_t na = 0;
            for (int i = 0; i < nv; i++) {         /* (FOG as the strip leaves it; the triangles ADC drops) */
                uint32_t fl = vx[i].fl;
                if (fl & 2) fog = (fl >> 8) & 0xFF;
                if (x->adc && (type == 3 ? i % 3 == 2 : i >= 2)) na += fl & 1;
            }
            gs_stats[0] += (uint64_t)ntri - na;
            gs_stats[1]++;
            dl_draw(attr | type, ctxt, g, nv, ntri);   /* (dl off: it reads no vertex) */
            e4g_sv[e4g_ns] = g; e4g_snv[e4g_ns] = nv; e4g_sa[e4g_ns] = x->adc ? ad : NULL;
            e4g_ns++;
            e4g_nv += nv;
            e4g_prim = attr | type; e4g_ctxt = ctxt;
            e4g_lz = 1;
            /* the queue as below, from the vertices it keeps (made one by one: the same values) */
            int k0 = type == 3 ? nv - nv % 3 : nv < 3 ? 0 : -1;
            uint8_t adt;
            if (k0 >= 0) {
                vn = nv - k0;
                for (int i = 0; i < vn; i++) { uint64_t f0 = rs->fog; for (int j = 0; j < k0 + i; j++) if (vx[j].fl & 2) f0 = (vx[j].fl >> 8) & 0xFF;
                                               e4g_conv(&vq[i], &adt, &vx[k0 + i], NULL, 1, ox, oy, s0, t0, qr, uu, uv, &f0); }
            } else {
                int ia = type == 5 ? 0 : nv - 2;
                uint64_t f0 = rs->fog;
                for (int j = 0; j < ia; j++) if (vx[j].fl & 2) f0 = (vx[j].fl >> 8) & 0xFF;
                e4g_conv(&vq[0], &adt, &vx[ia], NULL, 1, ox, oy, s0, t0, qr, uu, uv, &f0);
                f0 = rs->fog;
                for (int j = 0; j < nv - 1; j++) if (vx[j].fl & 2) f0 = (vx[j].fl >> 8) & 0xFF;
                e4g_conv(&vq[1], &adt, &vx[nv - 1], NULL, 1, ox, oy, s0, t0, qr, uu, uv, &f0);
                vn = 2;
            }
        } else {
        if (e4g_lz) e4g_mat();                     /* (--fxbox 2: a strip of the other kind joins: all made now) */
        e4g_conv(g, ad, vx, vt, nv, ox, oy, s0, t0, qr, uu, uv, &fog);
        gs_stats[1]++;
        if (ntri > 0) {
            dl_draw(attr | type, ctxt, g, nv, ntri);
            e4g_sv[e4g_ns] = g; e4g_snv[e4g_ns] = nv; e4g_sa[e4g_ns] = x->adc ? ad : NULL;
            e4g_ns++;
            e4g_nv += nv;
            e4g_prim = attr | type; e4g_ctxt = ctxt;
            for (int t = 0; t < ntri; t++) gs_stats[0] += !(x->adc && ad[type == 3 ? 3 * t + 2 : t + 2]);
        }
        if (type == 3) {                           /* the queue and the registers as gs_native_tris / gif_fast_any leave them */
            vn = nv % 3;
            for (int i = 0; i < vn; i++) vq[i] = g[nv - vn + i];
        } else if (nv < 3) {
            vn = nv;
            for (int i = 0; i < vn; i++) vq[i] = g[i];
        } else {
            vq[0] = type == 5 ? g[0] : g[nv - 2];
            vq[1] = g[nv - 1];
            vn = 2;
        }
        }
        E4RVtx lt;
        const E4RVtx *l = &vx[nv - 1];
        if (vt) {                                  /* (STRIPT: ST and Q as the last vertex's) */
            const E4RVtxT *e = &vt[nv - 1];
            lt.xy = e->xy; lt.z = e->z; l = &lt;
            uint32_t su, tu; memcpy(&su, &e->s, 4); memcpy(&tu, &e->t, 4); memcpy(&qr, &e->q, 4);
            gs_regs.st = (uint64_t)su | ((uint64_t)tu << 32);
            memcpy(&gs_regs.q, &e->q, 4);
        }
        gs_regs.rgbaq = (uint64_t)x->pad | ((uint64_t)qr << 32);   /* (the packet's last RGBAQ) */
        gs_regs.fog = fog;
        gs_xyz_cur = l->xy;
        gs_z_cur = l->z;
    }
    if (__builtin_expect(ff12_p2cnt, 0) && e4g_ns) ff12_p2[P2_E4_END]++;   /* (P2) */
    e4g_draw();
    if (ff12_gpu_on) ff12_gpu_e4_end();
}

static int gif_fast_tex(const uint8_t *mem, uint32_t *qw, uint32_t nloop, uint32_t nreg, const uint8_t *rl, uint32_t pre,
                        uint64_t prim);
/* --texloop N (host FF12_TEXLOOP; default ff12_defaults.h; dissolve 2026-11-03): a packed tag whose loops also write
   TEX0_1 / TEX0_2 (a sprite per loop, each with its own TEX0 and CLUT load: the title / new-game dissolve's 1,200
   smoke sprites a frame, program 91fd67ac, wrote the same TEX0 with CLD 1 before every sprite) goes through the fast
   path too. Each TEX0 is written in order (the vertices before it drawn first, the strip carried over); a TEX0 equal
   to the register, after a load in this packet whose outcome was plain (tl_ok), is the same load again: GS memory at
   its CBP is unchanged when the queued batch cannot draw on those pages (the load's own flush rule,
   ff12_gpu_pending_overlaps) and its soft boundary does nothing (ff12_gpu_soft_noop) - then the write changes nothing
   and is left out, so the packet's sprites become one run. 0: such tags take the general path (a register at a time,
   a GPU draw per triangle, a CLUT load per sprite). Exact. */
int ff12_texloop = -1;
uint64_t gs_tl[6];                                 /* packets, TEX0 writes done, left out (the same load), decided no:
                                                      the batch may draw on the CLUT's pages / soft boundary, no batch */
static int texloop_on(void)
{
    if (ff12_texloop < 0) { const char *e = getenv("FF12_TEXLOOP"); ff12_texloop = e ? atoi(e) : FF12_DEF_TEXLOOP; }
#ifdef HLE_VITA
    if (ff12_texloop <= 0) ff12_texloop = 1;       /* (the Vita: the fast path only - no per-register path for these tags) */
#endif
    return ff12_texloop > 0;
}
#ifndef HLE_VITA
static struct { uint64_t prog, pk, left; } tl_by[16];   /* (host: by VU1 program, the report) */
#endif
void gs_texloop_report(void)
{
    if (!gs_tl[0]) return;
    LOG("TEXLOOP (--texloop %d): packets %llu, TEX0 writes done %llu, left out as the same load %llu; kept: the batch may "
        "draw on the CLUT's pages %llu, soft boundary %llu, no batch %llu\n", ff12_texloop, (unsigned long long)gs_tl[0],
        (unsigned long long)gs_tl[1], (unsigned long long)gs_tl[2], (unsigned long long)gs_tl[3],
        (unsigned long long)gs_tl[4], (unsigned long long)gs_tl[5]);
#ifndef HLE_VITA
    for (int i = 0; i < 16 && tl_by[i].pk; i++)
        LOG("TEXLOOP   program %016llx: packets %llu, loads left out %llu\n", (unsigned long long)tl_by[i].prog,
            (unsigned long long)tl_by[i].pk, (unsigned long long)tl_by[i].left);
#endif
}

/* --gspath N (gspath 2026-11-05; default ff12_defaults.h): a PACKED tag of vertex triples - ST RGBAQ XYZF2 (or ST
   RGBAQ XYZ2), the same in every loop (one or more a loop: nv vertices from quadword base) - for triangles goes straight
   into the GPU run (ff12_gpu_pk_run reads the quadwords) instead of GsVertex that ff12_gpu_tris then converts: the same
   Vtx (converted as gpu_tris_ converts the GsVertex gif_fast_tris / gif_fast_any build), key, batch, counts and
   profile; the GS queue and registers left as gs_native_tris leaves them (setxyz: gif_fast_any's XYZ too). 0: not
   taken (no GPU, a debug log on, the GPU side's own conditions): the caller's GsVertex path. Bits: 1 on; 4 prefetch 4
   vertices ahead; 8 prefetch the first vertices during the key's work, 8 vertices ahead and the next tag (the ring's
   data come from DRAM: device g9 water, read + convert 654 -> 385 (4) -> 304 ns a vertex (4 + 8)); 32 IIP strips and
   lists written straight into the batch's memory with their box and extents, no cv copy; 16 (debug) the GS-thread time
   per vertex (GSPATH split lines). Exact by construction; qc. */
uint64_t ff12_split_now(void);                     /* (pack_main.c: CLOCK_MONOTONIC ns) */
int ff12_gspath_on(void)
{
    if (ff12_gspath < 0) { const char *e = getenv("FF12_GSPATH"); ff12_gspath = e ? atoi(e) : FF12_DEF_GSPATH; }
    return ff12_gspath & 1;
}
/* --ring2 N (ring2 2026-11-06; default ff12_defaults.h): PATH1 packets travel from the VIF1 thread to the GS thread with
   their vertex-triple tags compact (gs_p1c_pack: 24 bytes + an ADC byte a vertex instead of 48; the bits the GS reads,
   no others), gs_path1_kick_c takes them. A compact tag goes to gif_fast_tris as the original would, with p1c set: the
   --gspath run reads the compact vertices; any other way (a decline, the GsVertex paths, gif_qword) has the tag's data
   expanded back first (p1c_need: quadwords whose every bit the GS model reads are the original's, the bits it ignores
   zero). Bit 1 on; 8 (Vita) packed in a cached buffer, then copied into the ring; 2 / 4 (Vita) ring 2 of 1 / 2 MB.
   Exact: qc. */
int ff12_ring2 = -1;
int ff12_ring2_on(void)
{
    if (ff12_ring2 < 0) { const char *e = getenv("FF12_RING2"); ff12_ring2 = e ? atoi(e) : FF12_DEF_RING2; }
    return ff12_ring2 & 1;
}
static uint8_t p1c_scr[16 * 1024] __attribute__((aligned(64)));   /* a compact tag as GIF data: its tag at quadword 0 */
static struct { const uint8_t *v, *adc; uint32_t nq; int x2, on, exp; } p1c;
uint64_t gs_p1c_st[6];                             /* tags compact, expanded; vertices compact; bytes before; packets
                                                      packed; bytes after (the producer's counts read as they are) */
static void p1c_need(void)
{
    if (!p1c.on || p1c.exp) return;
    p1c.exp = 1;
    gs_p1c_st[1]++;
    uint32_t nv = p1c.nq / 3;
    for (uint32_t k = 0; k < nv; k++) {
        uint32_t c[6], q[12];
        memcpy(c, p1c.v + 24 * k, 24);
        uint32_t a = (uint32_t)p1c.adc[k] << 15;
        q[0] = c[0]; q[1] = c[1]; q[2] = c[2]; q[3] = 0;
        q[4] = c[3] & 255; q[5] = (c[3] >> 8) & 255; q[6] = (c[3] >> 16) & 255; q[7] = c[3] >> 24;
        q[8] = c[4] & 0xFFFF; q[9] = c[4] >> 16;
        if (p1c.x2) { q[10] = c[5]; q[11] = a; }
        else { q[10] = (c[5] & 0xFFFFFF) << 4; q[11] = (c[5] >> 24) << 4 | a; }
        memcpy(p1c_scr + 16 * (1 + 3 * k), q, 48);
    }
}
#define P1C_PAD(n) (((n) + 15u) & ~15u)
/* the GIF tag at t: a vertex-triple tag gs_p1c_pack makes compact (PACKED, all ST RGBAQ XYZF2 or all ST RGBAQ XYZ2, its
   data in one packet) */
static int p1c_tag_ok(uint64_t lo, uint64_t hi)
{
    uint32_t nloop = (uint32_t)(lo & 0x7FFF), nreg = (uint32_t)(lo >> 60) & 15;
    if (!nreg) nreg = 16;
    if (!nloop || ((lo >> 58) & 3) || nreg % 3 || nloop * nreg > 1023) return 0;
    uint32_t x = (uint32_t)(hi >> 8) & 15;
    if (x != 4 && x != 5) return 0;
    for (uint32_t j = 0; j < nreg; j += 3)
        if (((hi >> (4 * j)) & 0xFFF) != (0x012u | x << 8)) return 0;
    return 1;
}
/* the PATH1 packet at quadword qw of VU1 memory (as ff12_gsq_path1 walks it): its quadwords (*n), 1: it has tags to
   make compact (none with bit 16 set - the compact mark - and within 1024 quadwords) */
int gs_p1c_scan(const uint8_t *vu1mem, uint32_t qw, uint32_t *n_out)
{
    uint32_t n = 0;
    int cand = 0, bad = 0;
    for (int guard = 0; guard < 1024 && n < 1024; guard++) {
        uint64_t t, h;
        memcpy(&t, vu1mem + 16 * ((qw + n) & 0x3FF), 8);
        memcpy(&h, vu1mem + 16 * ((qw + n) & 0x3FF) + 8, 8);
        uint32_t nloop = (uint32_t)(t & 0x7FFF), eop = (uint32_t)(t >> 15) & 1, flg = (uint32_t)(t >> 58) & 3;
        uint32_t nreg = (uint32_t)(t >> 60) & 15;
        if (!nreg) nreg = 16;
        uint32_t data = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
        bad |= (int)((t >> 16) & 1);
        cand |= p1c_tag_ok(t, h);
        n += 1 + data;
        if (eop) break;
    }
    if (n > 1024) { n = 1024; bad = 1; }
    *n_out = n;
    return cand && !bad;
}
/* the packet (n quadwords from qw, gs_p1c_scan) into o, its vertex-triple tags compact - the tag (bit 16 set), the ADC
   bytes (padded to 16), the vertices (24 bytes each, padded to 16); other tags as they are. The bytes written (at most
   16 n) */
uint32_t gs_p1c_pack(const uint8_t *vu1mem, uint32_t qw, uint32_t n, uint8_t *o)
{
    uint8_t *o0 = o;
    uint32_t i = 0;
    gs_p1c_st[4]++;
    while (i < n) {
        uint64_t t, h;
        const uint8_t *tq = vu1mem + 16 * ((qw + i) & 0x3FF);
        memcpy(&t, tq, 8);
        memcpy(&h, tq + 8, 8);
        uint32_t nloop = (uint32_t)(t & 0x7FFF), eop = (uint32_t)(t >> 15) & 1, flg = (uint32_t)(t >> 58) & 3;
        uint32_t nreg = (uint32_t)(t >> 60) & 15;
        if (!nreg) nreg = 16;
        uint32_t data = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
        if (i + 1 + data <= n && p1c_tag_ok(t, h)) {
            uint32_t nv = nloop * nreg / 3, x2 = ((h >> 8) & 15) == 5;
            uint64_t tm = t | 1ull << 16;
            memcpy(o, &tm, 8);
            memcpy(o + 8, &h, 8);
            uint8_t *ad = o + 16, *cv = ad + P1C_PAD(nv);
            uint32_t b = qw + i + 1;
            if ((b & 0x3FF) + 3 * nv <= 1024) {    /* (no wrap: straight through VU1 memory) */
                const uint8_t *p = vu1mem + 16 * (b & 0x3FF);
                uint8_t *d = cv;
#define P1C_LD(o) ({ uint32_t v_; memcpy(&v_, p + (o), 4); v_; })   /* (word loads and stores, no stack copies) */
#define P1C_ST(o, v) do { uint32_t v_ = (v); memcpy(d + (o), &v_, 4); } while (0)
                for (uint32_t k = 0; k < nv; k++, p += 48, d += 24) {
                    uint32_t z = P1C_LD(40), f = P1C_LD(44);
                    P1C_ST(0, P1C_LD(0));
                    P1C_ST(4, P1C_LD(4));
                    P1C_ST(8, P1C_LD(8));
                    P1C_ST(12, (P1C_LD(16) & 255) | (P1C_LD(20) & 255) << 8 | (P1C_LD(24) & 255) << 16 | P1C_LD(28) << 24);
                    P1C_ST(16, (P1C_LD(32) & 0xFFFF) | P1C_LD(36) << 16);
                    P1C_ST(20, x2 ? z : ((z >> 4) & 0xFFFFFF) | ((f >> 4) & 0xFF) << 24);
                    ad[k] = (uint8_t)((f >> 15) & 1);
                }
#undef P1C_LD
#undef P1C_ST
                b = ~0u;                           /* (the general loop below skipped) */
            }
            for (uint32_t k = 0; b != ~0u && k < nv; k++, b += 3) {
                uint32_t st[4], c[4], xyz[4], w[6];
                memcpy(st, vu1mem + 16 * (b & 0x3FF), 16);
                memcpy(c, vu1mem + 16 * ((b + 1) & 0x3FF), 16);
                memcpy(xyz, vu1mem + 16 * ((b + 2) & 0x3FF), 16);
                w[0] = st[0]; w[1] = st[1]; w[2] = st[2];
                w[3] = (c[0] & 255) | (c[1] & 255) << 8 | (c[2] & 255) << 16 | c[3] << 24;
                w[4] = (xyz[0] & 0xFFFF) | xyz[1] << 16;
                w[5] = x2 ? xyz[2] : ((xyz[2] >> 4) & 0xFFFFFF) | ((xyz[3] >> 4) & 0xFF) << 24;
                ad[k] = (uint8_t)((xyz[3] >> 15) & 1);
                memcpy(cv + 24 * k, w, 24);
            }
            for (uint32_t k = nv; k < P1C_PAD(nv); k++) ad[k] = 0;
            o = cv + P1C_PAD(24 * nv);
            gs_p1c_st[0]++;
            gs_p1c_st[2] += nv;
        } else {
            uint32_t m = 1 + data, s = (qw + i) & 0x3FF, first = 1024 - s < m ? 1024 - s : m;
            memcpy(o, vu1mem + 16 * s, 16 * (size_t)first);
            if (first < m) memcpy(o + 16 * first, vu1mem, 16 * (size_t)(m - first));
            o += 16 * m;
        }
        i += 1 + data;
        if (eop) break;
    }
    gs_p1c_st[3] += 16 * (uint64_t)n;
    gs_p1c_st[5] += (uint64_t)(o - o0);
    return (uint32_t)(o - o0);
}
static void pk_gsv(const uint8_t *mem, uint32_t b, int xyz2, int32_t ox, int32_t oy, GsVertex *g)   /* one as GsVertex */
{
    uint32_t st[4], c[4], xyz[4];
    memcpy(st, mem + 16 * (b & 0x3FF), 16);
    memcpy(c, mem + 16 * ((b + 1) & 0x3FF), 16);
    memcpy(xyz, mem + 16 * ((b + 2) & 0x3FF), 16);
    memcpy(&g->s, &st[0], 4);
    memcpy(&g->t, &st[1], 4);
    memcpy(&g->q, &st[2], 4);
    g->r = (uint8_t)c[0]; g->g = (uint8_t)c[1]; g->b = (uint8_t)c[2]; g->a = (uint8_t)c[3];
    g->x = (int32_t)(xyz[0] & 0xFFFF) - ox;
    g->y = (int32_t)(xyz[1] & 0xFFFF) - oy;
    if (xyz2) { g->z = xyz[2]; g->f = (uint8_t)gs_regs.fog; }
    else { g->z = (xyz[2] >> 4) & 0xFFFFFF; g->f = (uint8_t)(xyz[3] >> 4); }
    g->u = (uint16_t)(gs_regs.uv & 0x3FFF); g->v = (uint16_t)((gs_regs.uv >> 16) & 0x3FFF);
}
/* vertex i of the tag as GsVertex (from quadword base, or --ring2's compact vertices) */
static void pk_gsvi(const uint8_t *mem, uint32_t base, int i, int xyz2, int32_t ox, int32_t oy, GsVertex *g)
{
    if (!p1c.on) { pk_gsv(mem, base + 3 * (uint32_t)i, xyz2, ox, oy, g); return; }
    uint32_t c[6];
    memcpy(c, p1c.v + 24 * (uint32_t)i, 24);
    memcpy(&g->s, &c[0], 4);
    memcpy(&g->t, &c[1], 4);
    memcpy(&g->q, &c[2], 4);
    g->r = (uint8_t)c[3]; g->g = (uint8_t)(c[3] >> 8); g->b = (uint8_t)(c[3] >> 16); g->a = (uint8_t)(c[3] >> 24);
    g->x = (int32_t)(c[4] & 0xFFFF) - ox;
    g->y = (int32_t)(c[4] >> 16) - oy;
    if (xyz2) { g->z = c[5]; g->f = (uint8_t)gs_regs.fog; }
    else { g->z = c[5] & 0xFFFFFF; g->f = (uint8_t)(c[5] >> 24); }
    g->u = (uint16_t)(gs_regs.uv & 0x3FFF); g->v = (uint16_t)((gs_regs.uv >> 16) & 0x3FFF);
}
static int p1k_took, p1k_sx;                       /* (--p1cbulk: set by gif_pk_triples' runs) */
static int gif_pk_triples(const uint8_t *mem, uint32_t base, int nv, int xyz2, uint64_t prim, int pre, int setxyz)
{
    if (!ff12_gpu_on || nv <= 0 || nv > 1024 || dl_on()) return 0;
    GS_UI_SETTLE();                                /* (as gs_native_tris: first) */
    uint64_t p = pre ? prim : gs_regs.prim;        /* (gs_native_tris: PRIM written first; the queue is empty) */
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((p >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    uint32_t type = (uint32_t)p & 7;
    uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)p : (((uint32_t)gs_regs.prmode & ~7u) | type);
    int ntri = type == 3 ? nv / 3 : nv - 2;
    if (ntri <= 0) return 0;
    if (pre) gs_regs.prim = prim;
    vn = 0;
    int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    int spl = (ff12_gspath & 16) != 0, ndraw = 0;
    uint64_t t0 = spl ? ff12_split_now() : 0, t1 = 0;
    {
        PZ_SCOPE(gsdraw);
        FF12PkIn in = {mem, base, nv, xyz2, ox, oy, (float)(uint16_t)(gs_regs.uv & 0x3FFF) / 16.0f,
                       (float)(uint16_t)((gs_regs.uv >> 16) & 0x3FFF) / 16.0f, (float)(uint8_t)gs_regs.fog,
                       p1c.on ? p1c.v : NULL, p1c.on ? p1c.adc : NULL};
        if (!ff12_gpu_pk_run(attr | type, ctxt, &in, &ndraw)) return 0;
        dl_draw(attr | type, ctxt, NULL, nv, ntri);   /* (no log: its pending record flushed) */
        if (spl) t1 = ff12_split_now();
    }
    gs_stats[0] += (uint64_t)ndraw;
    GsVertex l;                                    /* the queue and registers as gs_native_tris leaves them */
    if (type == 3) {
        vn = nv % 3;
        for (int i = 0; i < vn; i++) pk_gsvi(mem, base, nv - vn + i, xyz2, ox, oy, &vq[i]);
    } else {
        pk_gsvi(mem, base, type == 5 ? 0 : nv - 2, xyz2, ox, oy, &vq[0]);
        pk_gsvi(mem, base, nv - 1, xyz2, ox, oy, &vq[1]);
        vn = 2;
    }
    pk_gsvi(mem, base, nv - 1, xyz2, ox, oy, &l);
    union { float f; uint32_t u; } fs_, ft_, fq_;
    fs_.f = l.s; ft_.f = l.t; fq_.f = l.q;
    gs_regs.st = fs_.u | (uint64_t)ft_.u << 32;
    gs_regs.rgbaq = l.r | (uint64_t)l.g << 8 | (uint64_t)l.b << 16 | (uint64_t)l.a << 24 | (uint64_t)fq_.u << 32;
    gs_regs.fog = l.f;
    memcpy(&gs_regs.q, &fq_.f, 4);
    if (setxyz) {                                  /* (gif_fast_any: XYZ as the last vertex's) */
        uint32_t xyz[4];
        if (p1c.on) { uint32_t xy; memcpy(&xy, p1c.v + 24 * (uint32_t)(nv - 1) + 16, 4); xyz[0] = xy & 0xFFFF; xyz[1] = xy >> 16; }
        else memcpy(xyz, mem + 16 * ((base + 3 * (uint32_t)(nv - 1) + 2) & 0x3FF), 16);
        gs_xyz_cur = (uint64_t)(xyz[0] & 0xFFFF) | ((uint64_t)(xyz[1] & 0xFFFF) << 16);
        gs_z_cur = l.z;
    }
    gs_stats[1]++;
    p1k_took = 1;                                  /* (--p1cbulk: the tag went into the GPU run; how its queue / registers end) */
    p1k_sx = setxyz;
    if (spl) {                                     /* (--gspath bit 16, debug: the run's time by stage) */
        static uint64_t sp[4], spf;
        uint64_t t2 = ff12_split_now();
        sp[0]++; sp[1] += (uint64_t)nv; sp[2] += t1 - t0; sp[3] += t2 - t1;
        if (hle_frame >= spf + 600) {
            spf = hle_frame;
            LOG("GSPATH split f%llu: runs %llu, vertices %llu, ns per vertex: the GPU run %.1f, queue + registers %.1f "
                "(ns per run %.0f %.0f)\n", (unsigned long long)hle_frame, (unsigned long long)sp[0],
                (unsigned long long)sp[1], (double)sp[2] / (double)sp[1], (double)sp[3] / (double)sp[1],
                (double)sp[2] / (double)sp[0], (double)sp[3] / (double)sp[0]);
            memset(sp, 0, sizeof sp);
        }
    }
    return 1;
}

/* PATH1 fast path, any packed layout of ST / RGBAQ / UV / XYZF2 / XYZ2 (one or more XYZ a loop) for triangles: the
   registers as gif_qword would set them, a vertex at each XYZ (as vertex_kick builds it), drawn as one run; the GS
   registers are left as the general path leaves them. 0 = not such a tag (FF12_GIFFAST=1: only ST RGBAQ XYZF2).
   --texloop: TEX0_1 / TEX0_2 in the loops as well (above). */
static int gif_fast_any(const uint8_t *mem, uint32_t *qw, uint64_t lo, uint64_t hi)
{
    static int lvl = -1;
    if (lvl < 0) { const char *e = getenv("FF12_GIFFAST"); lvl = e ? atoi(e) : 2; }
    if (lvl < 2) return 0;
    uint32_t nloop = (uint32_t)(lo & 0x7FFF), pre = (uint32_t)(lo >> 46) & 1, nreg = (uint32_t)(lo >> 60) & 15;
    if (!nreg) nreg = 16;
    uint8_t rl[16];
    uint32_t nxyz = 0, ntex = 0;
    for (uint32_t j = 0; j < nreg; j++) {
        rl[j] = (uint8_t)((hi >> (4 * j)) & 15);
        if ((rl[j] == 6 || rl[j] == 7) && texloop_on()) { ntex++; continue; }
        if (rl[j] < 1 || rl[j] > 5) { if (__builtin_expect(ff12_p2cnt, 0) && rl[j] == 0xe) ff12_p2_gd(ff12_cur_prog, gif_cur_path, nloop); return 0; }   /* (P2: E1's A+D loops) */
        nxyz += rl[j] >= 4;
    }
    if (!nxyz || nloop * nreg > 1024) return 0;
    uint64_t prim = pre ? (lo >> 47) & 0x7FF : gs_regs.prim;
    uint32_t type = (uint32_t)prim & 7;
    if (type < 3 || type > 5 || (!pre && vn != 0)) return 0;
    if (ntex) return gif_fast_tex(mem, qw, nloop, nreg, rl, pre, prim);
    if (nreg % 3 == 0 && ff12_gspath_on()) {       /* (--gspath: vertex triples) */
        int ok = 1, x2 = rl[2] == 5;
        for (uint32_t j = 0; j < nreg && ok; j += 3) ok = rl[j] == 2 && rl[j + 1] == 1 && rl[j + 2] == (x2 ? 5 : 4);
        if (ok && gif_pk_triples(mem, *qw + 1, (int)(nloop * nreg / 3), x2, prim, (int)pre, 1)) {
            *qw += 1 + nloop * nreg;
            return 1;
        }
    }
    p1c_need();                                    /* (--ring2: a compact tag's data as GIF data from here) */
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    static GsVertex gv[1024];
    static uint8_t adc[1024];
    int any_adc = 0, nv = 0;
    uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;   /* ST, the Q register (gs_regs.q) */
    memcpy(&qr, &gs_regs.q, 4);
    uint64_t rgbaq = gs_regs.rgbaq, uv = gs_regs.uv, fog = gs_regs.fog, xyz = gs_xyz_cur;
    uint32_t z = gs_z_cur;
    uint32_t base = *qw + 1;
    for (uint32_t i = 0; i < nloop; i++)
        for (uint32_t j = 0; j < nreg; j++, base++) {
            uint32_t w[4];
            memcpy(w, mem + 16 * (base & 0x3FF), 16);
            switch (rl[j]) {
            case 1:
                rgbaq = (uint64_t)(w[0] & 255) | ((uint64_t)(w[1] & 255) << 8) | ((uint64_t)(w[2] & 255) << 16) |
                        ((uint64_t)(w[3] & 255) << 24) | ((uint64_t)qr << 32);
                break;
            case 2: s0 = w[0]; t0 = w[1]; qr = w[2]; rgbaq = (rgbaq & 0xFFFFFFFFull) | ((uint64_t)w[2] << 32); break;
            case 3: uv = (uint64_t)(w[0] & 0x3FFF) | ((uint64_t)(w[1] & 0x3FFF) << 16); break;
            default: {
                xyz = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16);
                if (rl[j] == 4) { z = (w[2] >> 4) & 0xFFFFFF; fog = (w[3] >> 4) & 0xFF; }
                else z = w[2];
                GsVertex *g = &gv[nv];
                uint32_t qq = (uint32_t)(rgbaq >> 32);
                memcpy(&g->s, &s0, 4);
                memcpy(&g->t, &t0, 4);
                memcpy(&g->q, &qq, 4);
                g->r = (uint8_t)rgbaq; g->g = (uint8_t)(rgbaq >> 8); g->b = (uint8_t)(rgbaq >> 16); g->a = (uint8_t)(rgbaq >> 24);
                g->u = (uint16_t)(uv & 0x3FFF); g->v = (uint16_t)((uv >> 16) & 0x3FFF);
                g->f = (uint8_t)fog;
                g->x = (int32_t)(w[0] & 0xFFFF) - ox;
                g->y = (int32_t)(w[1] & 0xFFFF) - oy;
                g->z = z;
                adc[nv] = (uint8_t)((w[3] >> 15) & 1);
                any_adc |= adc[nv];
                nv++;
            }
            }
        }
    gs_stats[1]++;
    gs_native_tris(prim, (int)pre, gv, nv, any_adc ? adc : NULL);
    gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);              /* the registers as the general path leaves them */
    memcpy(&gs_regs.q, &qr, 4);
    gs_regs.rgbaq = rgbaq;
    gs_regs.uv = uv;
    gs_regs.fog = fog;
    gs_xyz_cur = xyz;
    gs_z_cur = z;
    *qw += 1 + nloop * nreg;
    return 1;
}

/* --dfast 1 (MAPSCR): a DIRECT (PATH2) PACKED vertex tag whose data lie inside the packet, taken as path1_walk's
   gif_fast_any takes a PATH1 one: its vertices decoded in order (RGBAQ / ST / UV / XYZF2 / XYZ2 as gif_qword writes
   them) into GsVertex, one gs_native_tris call, the registers as the general walk leaves them. Declined (0): not
   PACKED, no vertex register, an A+D / PRIM / TEX0 register in the list, not a triangle type, a queued vertex without
   PRE, more than 1024 quadwords, or the data run past the packet. Returns the quadwords taken. */
static int gif_fast_direct(const uint8_t *d, uint32_t n, uint32_t i)
{
    uint64_t lo, hi;
    memcpy(&lo, d + 16 * (size_t)i, 8);
    memcpy(&hi, d + 16 * (size_t)i + 8, 8);
    uint32_t nloop = (uint32_t)(lo & 0x7FFF), pre = (uint32_t)(lo >> 46) & 1, nreg = (uint32_t)(lo >> 60) & 15;
    if (!nloop || ((lo >> 58) & 3) != 0) return 0;
    if (!nreg) nreg = 16;
    if (nloop * nreg > 1024 || (uint64_t)i + 1 + (uint64_t)nloop * nreg > n) return 0;
    uint8_t rl[16];
    uint32_t nxyz = 0;
    for (uint32_t j = 0; j < nreg; j++) {
        rl[j] = (uint8_t)((hi >> (4 * j)) & 15);
        if (rl[j] < 1 || rl[j] > 5) { ff12_dfast_st[2]++; return 0; }
        nxyz += rl[j] >= 4;
    }
    if (!nxyz) return 0;
    uint64_t prim = pre ? (lo >> 47) & 0x7FF : gs_regs.prim;
    uint32_t type = (uint32_t)prim & 7;
    if (type < 3 || type > 5 || (!pre && vn != 0)) { ff12_dfast_st[2]++; return 0; }
    gif_cur_path = 2;
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    static GsVertex gv[1024];
    static uint8_t adc[1024];
    int any_adc = 0, nv = 0;
    uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
    memcpy(&qr, &gs_regs.q, 4);
    uint64_t rgbaq = gs_regs.rgbaq, uv = gs_regs.uv, fog = gs_regs.fog, xyz = gs_xyz_cur;
    uint32_t z = gs_z_cur;
    const uint8_t *q = d + 16 * ((size_t)i + 1);
    for (uint32_t k = 0; k < nloop; k++)
        for (uint32_t j = 0; j < nreg; j++, q += 16) {
            uint32_t w[4];
            memcpy(w, q, 16);
            switch (rl[j]) {
            case 1:
                rgbaq = (uint64_t)(w[0] & 255) | ((uint64_t)(w[1] & 255) << 8) | ((uint64_t)(w[2] & 255) << 16) |
                        ((uint64_t)(w[3] & 255) << 24) | ((uint64_t)qr << 32);
                break;
            case 2: s0 = w[0]; t0 = w[1]; qr = w[2]; rgbaq = (rgbaq & 0xFFFFFFFFull) | ((uint64_t)w[2] << 32); break;
            case 3: uv = (uint64_t)(w[0] & 0x3FFF) | ((uint64_t)(w[1] & 0x3FFF) << 16); break;
            default: {
                xyz = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16);
                if (rl[j] == 4) { z = (w[2] >> 4) & 0xFFFFFF; fog = (w[3] >> 4) & 0xFF; }
                else z = w[2];
                GsVertex *g = &gv[nv];
                uint32_t qq = (uint32_t)(rgbaq >> 32);
                memcpy(&g->s, &s0, 4);
                memcpy(&g->t, &t0, 4);
                memcpy(&g->q, &qq, 4);
                g->r = (uint8_t)rgbaq; g->g = (uint8_t)(rgbaq >> 8); g->b = (uint8_t)(rgbaq >> 16); g->a = (uint8_t)(rgbaq >> 24);
                g->u = (uint16_t)(uv & 0x3FFF); g->v = (uint16_t)((uv >> 16) & 0x3FFF);
                g->f = (uint8_t)fog;
                g->x = (int32_t)(w[0] & 0xFFFF) - ox;
                g->y = (int32_t)(w[1] & 0xFFFF) - oy;
                g->z = z;
                adc[nv] = (uint8_t)((w[3] >> 15) & 1);
                any_adc |= adc[nv];
                nv++;
            }
            }
        }
    gs_stats[1]++;
    gs_native_tris(prim, (int)pre, gv, nv, any_adc ? adc : NULL);
    gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);
    memcpy(&gs_regs.q, &qr, 4);
    gs_regs.rgbaq = rgbaq;
    gs_regs.uv = uv;
    gs_regs.fog = fog;
    gs_xyz_cur = xyz;
    gs_z_cur = z;
    ff12_dfast_st[0]++; ff12_dfast_st[1] += (uint64_t)nv;
    return (int)(1 + nloop * nreg);
}

/* --texloop: gif_fast_any's loop with TEX0 writes among the registers (the tag checked there: triangles, PRE or an
   empty queue). The vertices since the last TEX0 written go to gs_native_tris as a part, the GS queue's vertices
   (gs_native_tris leaves them in vq) carried in front of the next part with their triangles already drawn, so the
   strip / fan / list goes on as the kicks would continue it. */
static int gif_fast_tex(const uint8_t *mem, uint32_t *qw, uint32_t nloop, uint32_t nreg, const uint8_t *rl, uint32_t pre,
                        uint64_t prim)
{
    extern int ff12_gpu_pending_overlaps(uint32_t page, int npages);
    extern int ff12_gpu_soft_noop(void);
    extern int ff12_gpu_pending_any(void);
    if (pre) { gs_regs.prim = prim; vn = 0; }     /* (the tag's PRE, as gif_qword writes it) */
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    static GsVertex gv[1024 + 4];
    static uint8_t adc[1024 + 4];
    int nv = 0, any_adc = 0, ndone = 0, dec = -1; /* dec: the same load again may be left out (-1: not decided) */
    uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
    memcpy(&qr, &gs_regs.q, 4);
    uint64_t rgbaq = gs_regs.rgbaq, uv = gs_regs.uv, fog = gs_regs.fog, xyz = gs_xyz_cur;
    uint32_t z = gs_z_cur;
    uint32_t base = *qw + 1;
    gs_tl[0]++;
#ifndef HLE_VITA
    int bi = 0;
    while (bi < 15 && tl_by[bi].pk && tl_by[bi].prog != ff12_cur_prog) bi++;
    tl_by[bi].prog = ff12_cur_prog;
    tl_by[bi].pk++;
#endif
    /* the part since the last TEX0 (gv[0 .. nv), its first ncar vertices the queue carried in) to the GS model */
    int ncar = 0;
#define TL_PART()                                                                                                    \
    do {                                                                                                             \
        if (nv > ncar) {                                                                                             \
            gs_native_tris(prim, 0, gv, nv, any_adc ? adc : NULL);                                                   \
            for (int c_ = 0; c_ < vn; c_++) { gv[c_] = vq[c_]; adc[c_] = 0; }                                         \
            nv = ncar = vn;                                                                                          \
            any_adc = 0;                                                                                             \
        }                                                                                                            \
    } while (0)
    for (int c_ = 0; c_ < vn; c_++) { gv[c_] = vq[c_]; adc[c_] = 0; }   /* (the queue as the tag found it: none if PRE) */
    nv = ncar = vn;
    for (uint32_t i = 0; i < nloop; i++)
        for (uint32_t j = 0; j < nreg; j++, base++) {
            uint32_t w[4];
            memcpy(w, mem + 16 * (base & 0x3FF), 16);
            switch (rl[j]) {
            case 1:
                rgbaq = (uint64_t)(w[0] & 255) | ((uint64_t)(w[1] & 255) << 8) | ((uint64_t)(w[2] & 255) << 16) |
                        ((uint64_t)(w[3] & 255) << 24) | ((uint64_t)qr << 32);
                break;
            case 2: s0 = w[0]; t0 = w[1]; qr = w[2]; rgbaq = (rgbaq & 0xFFFFFFFFull) | ((uint64_t)w[2] << 32); break;
            case 3: uv = (uint64_t)(w[0] & 0x3FFF) | ((uint64_t)(w[1] & 0x3FFF) << 16); break;
            case 6: case 7: {
                uint64_t t;
                memcpy(&t, w, 8);
                int k = rl[j] - 6;
                if (ndone && t == gs_regs.tex0[k] && t == tl_tex0 && tl_ok && tl_ver == gs_clut_ver && dec != 0) {
                    if (dec < 0) {                 /* (once a packet: the batch in this state is queued now) */
                        TL_PART();
                        uint32_t cld = (uint32_t)(t >> 61) & 7, cbp = (uint32_t)(t >> 37) & 0x3FFF;
                        if (cld == 0 || ((cld == 4 || cld == 5) && clut_tex0_cbp == cbp)) dec = 1;
                        else if (!ff12_gpu_pending_any()) { dec = 0; gs_tl[5]++; }
                        else if (ff12_gpu_pending_overlaps(cbp >> 5, 2)) { dec = 0; gs_tl[3]++; }
                        else if (!ff12_gpu_soft_noop()) { dec = 0; gs_tl[4]++; }
                        else dec = 1;
                    }
                    if (dec > 0) {
                        gs_tl[2]++;
#ifndef HLE_VITA
                        tl_by[bi].left++;
#endif
                        break;
                    }
                }
                TL_PART();                         /* the write itself, in order (a CLUT load when CLD asks) */
                reg_write(6 + k, t);
                ndone++;
                gs_tl[1]++;
                if (dec == 0) dec = -1;            /* (the next equal one decided again) */
                break;
            }
            default: {
                xyz = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16);
                if (rl[j] == 4) { z = (w[2] >> 4) & 0xFFFFFF; fog = (w[3] >> 4) & 0xFF; }
                else z = w[2];
                GsVertex *g = &gv[nv];
                uint32_t qq = (uint32_t)(rgbaq >> 32);
                memcpy(&g->s, &s0, 4);
                memcpy(&g->t, &t0, 4);
                memcpy(&g->q, &qq, 4);
                g->r = (uint8_t)rgbaq; g->g = (uint8_t)(rgbaq >> 8); g->b = (uint8_t)(rgbaq >> 16); g->a = (uint8_t)(rgbaq >> 24);
                g->u = (uint16_t)(uv & 0x3FFF); g->v = (uint16_t)((uv >> 16) & 0x3FFF);
                g->f = (uint8_t)fog;
                g->x = (int32_t)(w[0] & 0xFFFF) - ox;
                g->y = (int32_t)(w[1] & 0xFFFF) - oy;
                g->z = z;
                adc[nv] = (uint8_t)((w[3] >> 15) & 1);
                any_adc |= adc[nv];
                nv++;
            }
            }
        }
    gs_stats[1]++;
    if (nv > ncar) gs_native_tris(prim, 0, gv, nv, any_adc ? adc : NULL);
#undef TL_PART
    gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);              /* the registers as the general path leaves them */
    memcpy(&gs_regs.q, &qr, 4);
    gs_regs.rgbaq = rgbaq;
    gs_regs.uv = uv;
    gs_regs.fog = fog;
    gs_xyz_cur = xyz;
    gs_z_cur = z;
    *qw += 1 + nloop * nreg;
    return 1;
}

/* PATH1 fast path: a GIF tag of triangles in the usual packed layout (ST RGBAQ XYZF2) decoded in one loop and drawn as
   one run; 0 = not such a tag (the general path takes it) */
static int gif_fast_tris(const uint8_t *mem, uint32_t *qw)
{
    static int off = -1;                           /* debug: FF12_GIFFAST=0 turns it off */
    if (off < 0) { const char *e = getenv("FF12_GIFFAST"); off = e && !strcmp(e, "0"); }
    if (off) return 0;
    const uint8_t *tq = mem + 16 * (*qw & 0x3FF);
    uint64_t lo, hi;
    memcpy(&lo, tq, 8);
    memcpy(&hi, tq + 8, 8);
    uint32_t nloop = (uint32_t)(lo & 0x7FFF), pre = (uint32_t)(lo >> 46) & 1;
    if (!nloop || nloop > 1024 || ((lo >> 58) & 3) != 0) return 0;
    if ((lo >> 60) != 3 || ((hi & 0xFFF) != 0x412 && (hi & 0xFFF) != 0x512)) return gif_fast_any(mem, qw, lo, hi);
    int xyz2 = (hi & 0xFFF) == 0x512;              /* ST RGBAQ XYZ2: Z 32 bits, the fog register unchanged */
    if (xyz2) {
        static int lvl = -1;
        if (lvl < 0) { const char *e = getenv("FF12_GIFFAST"); lvl = e ? atoi(e) : 2; }
        if (lvl < 2) return 0;
    }
    uint64_t prim = pre ? (lo >> 47) & 0x7FF : gs_regs.prim;
    uint32_t type = (uint32_t)prim & 7;
    if (type < 3 || type > 5 || (!pre && vn != 0)) return 0;
    if (ff12_gspath_on() && gif_pk_triples(mem, *qw + 1, (int)nloop, xyz2, prim, (int)pre, 0)) {   /* (--gspath) */
        *qw += 1 + 3 * nloop;
        return 1;
    }
    p1c_need();                                    /* (--ring2: a compact tag's data as GIF data from here) */
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    static GsVertex gv[1024];
    static uint8_t adc[1024];
    int any_adc = 0;
    uint16_t u = (uint16_t)(gs_regs.uv & 0x3FFF), vv = (uint16_t)((gs_regs.uv >> 16) & 0x3FFF);
    for (uint32_t i = 0; i < nloop; i++) {
        uint32_t st[4], c[4], xyz[4], base = *qw + 1 + 3 * i;
#ifdef HLE_VITA
        if (ff12_gspf > 1) {                       /* (--gspf 2: 6 vertices ahead) */
            __builtin_prefetch(mem + 16 * ((base + 18) & 0x3FF));
            __builtin_prefetch(mem + 16 * ((base + 20) & 0x3FF));
        }
#endif
        memcpy(st, mem + 16 * (base & 0x3FF), 16);
        memcpy(c, mem + 16 * ((base + 1) & 0x3FF), 16);
        memcpy(xyz, mem + 16 * ((base + 2) & 0x3FF), 16);
        GsVertex *g = &gv[i];
        memcpy(&g->s, &st[0], 4);
        memcpy(&g->t, &st[1], 4);
        memcpy(&g->q, &st[2], 4);
        g->r = (uint8_t)c[0]; g->g = (uint8_t)c[1]; g->b = (uint8_t)c[2]; g->a = (uint8_t)c[3];
        g->x = (int32_t)(xyz[0] & 0xFFFF) - ox;
        g->y = (int32_t)(xyz[1] & 0xFFFF) - oy;
        if (xyz2) { g->z = xyz[2]; g->f = (uint8_t)gs_regs.fog; }
        else { g->z = (xyz[2] >> 4) & 0xFFFFFF; g->f = (uint8_t)(xyz[3] >> 4); }
        g->u = u; g->v = vv;
        adc[i] = (uint8_t)((xyz[3] >> 15) & 1);
        any_adc |= adc[i];
    }
    gs_stats[1]++;
    gs_native_tris(prim, (int)pre, gv, (int)nloop, any_adc ? adc : NULL);
    *qw += 1 + 3 * nloop;
    return 1;
}

void gs_draw(uint32_t prim, const GsVertex *v, int nv)
{
    PZ_SCOPE(gsdraw);
    dl_draw(prim, (int)((prim >> 9) & 1), v, nv, 1);
    dl_poke();
    if (ff12_gpu_on) { ff12_gpu_draw(prim, (int)((prim >> 9) & 1), v, nv); return; }
    if (!gs_raster) return;
    pst[pst_slot()].prims++;
    int ctxt = (int)((prim >> 9) & 1), type = (int)(prim & 7);
    {   /* debug: FF12_SEQTRACE: a line whenever the (program, prim, texture) of the draws changes */
        static uint64_t lp, lt;
        static uint32_t lpr;
        if ((ff12_cur_prog != lp || gs_regs.tex0[ctxt] != lt || prim != lpr) && SEQ()) {
            LOG("SEQ   DRAW prog %llx prim %x TEX0_%d %016llx\n", (unsigned long long)ff12_cur_prog, prim, ctxt + 1,
                (unsigned long long)gs_regs.tex0[ctxt]);
            lp = ff12_cur_prog; lt = gs_regs.tex0[ctxt]; lpr = prim;
        }
    }
    {   /* debug: FF12_PRIMDBG=<program hash, hex> logs that program's first primitives and the GS state */
        static uint64_t dbg_prog;
        static int dbg_init, dbg_n;
        if (!dbg_init) { const char *e = getenv("FF12_PRIMDBG"); dbg_prog = e ? strtoull(e, 0, 16) : 0; dbg_init = 1; }
        if (dbg_prog && ff12_cur_prog == dbg_prog && dbg_n < 40 && (prim & 0x60) == 0x20) {
            dbg_n++;
            LOG("PRIMDBG prim %03x ctxt %d nv %d: (%d,%d,%08x) (%d,%d,%08x) (%d,%d,%08x) rgba %d %d %d %d st %g %g q %g | "
                "SCISSOR %llx XYOFFSET %llx FRAME %llx ZBUF %llx TEST %llx\n",
                prim, ctxt, nv, v[0].x, v[0].y, v[0].z, nv > 1 ? v[1].x : 0, nv > 1 ? v[1].y : 0, nv > 1 ? v[1].z : 0,
                nv > 2 ? v[2].x : 0, nv > 2 ? v[2].y : 0, nv > 2 ? v[2].z : 0, v[0].r, v[0].g, v[0].b, v[0].a,
                (double)v[0].s, (double)v[0].t, (double)v[0].q, (unsigned long long)gs_regs.scissor[ctxt],
                (unsigned long long)gs_regs.xyoffset[ctxt], (unsigned long long)gs_regs.frame[ctxt],
                (unsigned long long)gs_regs.zbuf[ctxt], (unsigned long long)gs_regs.test[ctxt]);
        }
    }
    if (type == 6) {                                 /* sprite */
        int x0 = v[0].x >> 4, y0 = v[0].y >> 4, x1 = v[1].x >> 4, y1 = v[1].y >> 4;
        int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
        (void)sx; (void)sy;
        if (x0 > x1) { int t = x0; x0 = x1; x1 = t; }
        if (y0 > y1) { int t = y0; y0 = y1; y1 = t; }
        float w = (float)(x1 - x0 ? x1 - x0 : 1), h = (float)(y1 - y0 ? y1 - y0 : 1);
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++) {
                float fx = (x - x0) / w, fy = (y - y0) / h;
                int u = (int)(v[0].u + (v[1].u - v[0].u) * fx), vv = (int)(v[0].v + (v[1].v - v[0].v) * fy);
                float s = v[0].s + (v[1].s - v[0].s) * fx, t = v[0].t + (v[1].t - v[0].t) * fy;
                put_pixel(ctxt, prim, x, y, v[1].z, v[1].r, v[1].g, v[1].b, v[1].a, s, t, v[1].q, u, vv);
            }
        return;
    }
    if (type == 0) {
        put_pixel(ctxt, prim, v[0].x >> 4, v[0].y >> 4, v[0].z, v[0].r, v[0].g, v[0].b, v[0].a, v[0].s, v[0].t,
                  v[0].q, v[0].u, v[0].v);
        return;
    }
    if (type == 1 || type == 2) {                    /* lines: DDA */
        float x0 = v[0].x / 16.0f, y0 = v[0].y / 16.0f, x1 = v[1].x / 16.0f, y1 = v[1].y / 16.0f;
        float dx = x1 - x0, dy = y1 - y0, n = (dx < 0 ? -dx : dx) > (dy < 0 ? -dy : dy) ? (dx < 0 ? -dx : dx) : (dy < 0 ? -dy : dy);
        int steps = (int)n + 1;
        for (int k = 0; k < steps; k++) {
            float f = steps > 1 ? (float)k / (steps - 1) : 0;
            const GsVertex *c = (prim & 8) ? (f < 0.5f ? &v[0] : &v[1]) : &v[1];
            put_pixel(ctxt, prim, (int)(x0 + dx * f), (int)(y0 + dy * f), c->z, c->r, c->g, c->b, c->a, c->s, c->t,
                      c->q, c->u, c->v);
        }
        return;
    }
    /* triangles */
    float ax = v[0].x / 16.0f, ay = v[0].y / 16.0f, bx = v[1].x / 16.0f, by = v[1].y / 16.0f;
    float cx = v[2].x / 16.0f, cy = v[2].y / 16.0f;
    float area = edge(ax, ay, bx, by, cx, cy);
    if (area == 0.0f) return;
    int minx = (int)(ax < bx ? (ax < cx ? ax : cx) : (bx < cx ? bx : cx));
    int maxx = (int)(ax > bx ? (ax > cx ? ax : cx) : (bx > cx ? bx : cx)) + 1;
    int miny = (int)(ay < by ? (ay < cy ? ay : cy) : (by < cy ? by : cy));
    int maxy = (int)(ay > by ? (ay > cy ? ay : cy) : (by > cy ? by : cy)) + 1;
    {   /* only the part inside the scissor rectangle (large polygons reach far outside the screen) */
        uint64_t sc = gs_regs.scissor[ctxt];
        int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
        if (minx < sx0) minx = sx0;
        if (maxx > sx1) maxx = sx1;
        if (miny < sy0) miny = sy0;
        if (maxy > sy1) maxy = sy1;
        if (minx > maxx || miny > maxy) return;
    }
    for (int y = miny; y <= maxy; y++)
        for (int x = minx; x <= maxx; x++) {
            float px = x + 0.5f, py = y + 0.5f;
            float w0 = edge(bx, by, cx, cy, px, py) / area, w1 = edge(cx, cy, ax, ay, px, py) / area;
            float w2 = 1.0f - w0 - w1;
            if (w0 < 0 || w1 < 0 || w2 < 0) continue;
            int r, g, b, a;
            if (prim & 8) {
                r = (int)(w0 * v[0].r + w1 * v[1].r + w2 * v[2].r);
                g = (int)(w0 * v[0].g + w1 * v[1].g + w2 * v[2].g);
                b = (int)(w0 * v[0].b + w1 * v[1].b + w2 * v[2].b);
                a = (int)(w0 * v[0].a + w1 * v[1].a + w2 * v[2].a);
            } else {
                r = v[2].r; g = v[2].g; b = v[2].b; a = v[2].a;
            }
            uint32_t z = (uint32_t)(w0 * v[0].z + w1 * v[1].z + w2 * v[2].z);
            float s = w0 * v[0].s + w1 * v[1].s + w2 * v[2].s, t = w0 * v[0].t + w1 * v[1].t + w2 * v[2].t;
            float q = w0 * v[0].q + w1 * v[1].q + w2 * v[2].q;
            int u = (int)(w0 * v[0].u + w1 * v[1].u + w2 * v[2].u), vv = (int)(w0 * v[0].v + w1 * v[1].v + w2 * v[2].v);
            put_pixel(ctxt, prim, x, y, z, r, g, b, a, s, t, q, u, vv);
        }
}

void gs_init(void)
{
    ff12_b1c_resolve();                            /* (batch 1 lane C switches) */
    ff12_gsp_init();                               /* (--gsprog / --gspskip: the host's environment) */
    if (!gs_mem) {
        gs_mem = calloc(GS_MEM_WORDS, 4);
#ifdef HLE_VITA
        ff12_gpu_init();                           /* the Vita draws on its GPU */
#else
        if (getenv("FF12_GPU")) ff12_gpu_init();   /* host: FF12_GPU=1 checks the GPU back-end (EGL + Mesa) */
#endif
    }
    memset(&gs_regs, 0, sizeof gs_regs);
    gs_regs.prmodecont = 1;
    memset(gp, 0, sizeof gp);
}

/* the display buffer as RGB (host debug view): FRAME_1's buffer, 512 x 448 at most */
int gs_display_rgb(uint8_t *rgb, int maxw, int maxh, int *w, int *h)
{
    extern uint64_t ff12_dispfb, ff12_display;
    int best = -1;                                   /* the page this frame drew most into (the game's draw buffer) */
    for (int k = 0; k < 512; k++)
        if (gs_fbp_pixels[k] && (best < 0 || gs_fbp_pixels[k] > gs_fbp_pixels[best])) best = k;
    if (best >= 0) ff12_dispfb = (ff12_dispfb & ~511ull) | (uint64_t)best;
    uint64_t fb = ff12_dispfb ? ff12_dispfb : gs_regs.frame[0];
    uint32_t fbp = ff12_dispfb ? (uint32_t)(fb & 511) * 32 : (uint32_t)(fb & 511) * 32;
    uint32_t fbw = ff12_dispfb ? (uint32_t)((fb >> 9) & 63) : (uint32_t)((fb >> 16) & 63);
    uint32_t psm = ff12_dispfb ? (uint32_t)((fb >> 15) & 31) : (uint32_t)((fb >> 24) & 63);
    int W = (int)fbw * 64, H = 448;
    if (ff12_display) {
        int dw = (int)((ff12_display >> 32) & 4095) + 1, magh = (int)((ff12_display >> 23) & 15) + 1;
        int dh = (int)((ff12_display >> 44) & 2047) + 1;
        W = dw / magh;
        H = dh > 600 ? dh / 2 : dh;                  /* interlaced frame mode: two fields */
    }
    if (!fbw) return 0;
    if (W > maxw) W = maxw;
    if (H > maxh) H = maxh;
    int dbx = ff12_dispfb ? (int)((fb >> 32) & 2047) : 0, dby = ff12_dispfb ? (int)((fb >> 43) & 2047) : 0;
    if (ff12_dispfb && ff12_gpu_display_rgb(ff12_dispfb, rgb, W, H)) { *w = W; *h = H; return 1; }
    if (ff12_gpu_on) {                                 /* GPU-drawn pages back to memory */
        extern void ff12_gpu_why(const char *);
        ff12_gpu_why("display");
        ff12_gpu_mem_read(fbp, fbw, (int)psm, dbx, dby, W, H);
        ff12_gpu_why("?");
    }
    gs_need_why = 5;
    gs_mem_need(fbp, fbw, (int)psm, dbx, dby, W, H);
    gs_need_why = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            uint32_t c = rd_pix(psm == CT16 || psm == CT16S ? (int)psm : CT32, fbp, fbw, x + dbx, y + dby);
            uint8_t *o = rgb + 3 * (y * W + x);
            if (psm == CT16 || psm == CT16S) {
                o[0] = (uint8_t)((c & 31) << 3); o[1] = (uint8_t)(((c >> 5) & 31) << 3); o[2] = (uint8_t)(((c >> 10) & 31) << 3);
            } else {
                o[0] = (uint8_t)c; o[1] = (uint8_t)(c >> 8); o[2] = (uint8_t)(c >> 16);
            }
        }
    *w = W;
    *h = H;
    return 1;
}

/* --uinative (see ui_clut_defer): the A+D registers ui_kick writes itself (reg_write: no vertex kick, transfer) */
static int ui_ad_ok(int a)
{
    return a == 0x00 || (a >= 0x06 && a <= 0x4f && a != 0x0c && a != 0x0d) || a == 0x7f;   /* (PRIM and the state
                                                      registers; not XYZ, transfers, SIGNAL / FINISH / LABEL) */
}
static int ui_on(void)
{
    if (ff12_uinative < 0) {
        const char *e = getenv("FF12_UINATIVE");
        ff12_uinative = e ? atoi(e) : FF12_DEF_UINATIVE;
        if (ff12_uinative > 0) LOG("GS: --uinative %d: the UI expanders' packets taken in one go, CLUT loads owed by name\n",
                                   ff12_uinative);
    }
    return ff12_uinative > 0 && ff12_gpu_on;
}
static void path1_walk(const uint8_t *vu1mem, uint32_t qw);
/* --m30gs N (lane M30GS, host FF12_M30GS; ff12_defaults.h): in --menu30's undrawn calls (ff12_m30_gs: every GS draw is
   dropped at ff12_gpu_tris' entry, ff12_gsp_skipped) the native UI records' triangle runs (gs_uis_rec's sprites, gs_uip_rec's
   UIP_RUN, ui_verts' runs: UIP_RAW items and the sprites not of the record's run shape) leave only the state
   gs_native_tris leaves: the vertex queue (vq / vn) and the counters - no GsVertex array, no
   draw call. The register writes (TEST / ALPHA / TEX0 with its CLUT load / TEX1 / PRIM / CLAMP ...) and the registers the
   run leaves are done as before. Bit 1: that; bit 2: also no palette lookup for the run (ui_pal / ui_pal_done): owed CLUT
   loads stay owed - they are settled by the next run that reads them, the next load that cannot be owed or the next
   other GS-side work (GS_UI_SETTLE), and owed loads in sequence end as the loads done in sequence (the --uinative rule);
   the atlas row lookups / notes of a run that draws nothing are not made. Host check: FF12_M30GSH=f0:f1 logs a hash of
   the GS registers, the CLUT buffer, CBP0 and the vertex queue at each vblank (after its settle) - compare 0 vs N. */
int ff12_m30gs = -1;
uint64_t ff12_m30gs_st[8];                         /* sprites, other runs taken by the state-only path, their vertices; (census)
                                                      UIS records, UIP records, UIP runs, undrawn UIS records, undrawn UIP records */
static inline int m30gs_on(void)
{
    if (__builtin_expect(ff12_m30gs < 0, 0)) { const char *e = getenv("FF12_M30GS"); ff12_m30gs = e ? atoi(e) : FF12_DEF_M30GS; }
    return ff12_m30_gs && ff12_m30gs > 0 && !dl_on();
}
#ifndef HLE_VITA
/* (host check FF12_M30GSH) the GS state an undrawn call's records leave: registers, CLUT buffer, CBP0, vertex queue */
uint64_t gs_m30_statehash(void)
{
    uint64_t h = 1469598103934665603ull;
#define M30H(p, n) do { const uint8_t *b_ = (const uint8_t *)(p); for (size_t i_ = 0; i_ < (size_t)(n); i_++) h = (h ^ b_[i_]) * 1099511628211ull; } while (0)
    M30H(&gs_regs, sizeof gs_regs); M30H(gs_clut, sizeof gs_clut); M30H(gs_clut16, sizeof gs_clut16);
    M30H(&clut_tex0_cbp, sizeof clut_tex0_cbp); M30H(&vn, sizeof vn); M30H(&gs_xyz_cur, sizeof gs_xyz_cur); M30H(&gs_z_cur, sizeof gs_z_cur);
    for (int i = 0; i < vn && i < 4; i++) {        /* (field by field: GsVertex has padding) */
        const GsVertex *v = &vq[i];
        M30H(&v->x, 4); M30H(&v->y, 4); M30H(&v->z, 4); M30H(&v->r, 4); M30H(&v->s, 12); M30H(&v->u, 4); M30H(&v->f, 1);
    }
#undef M30H
    return h;
}
#endif
static inline void uis_gv(GsVertex *o, const GsUisV *x, uint32_t s0, uint32_t t0, uint32_t qr, int32_t ox, int32_t oy)
{
    memcpy(&o->s, &s0, 4);
    memcpy(&o->t, &t0, 4);
    memcpy(&o->q, &qr, 4);
    o->r = (uint8_t)x->rgba; o->g = (uint8_t)(x->rgba >> 8); o->b = (uint8_t)(x->rgba >> 16); o->a = (uint8_t)(x->rgba >> 24);
    o->u = (uint16_t)(x->uv & 0x3FFF); o->v = (uint16_t)((x->uv >> 16) & 0x3FFF);
    o->f = (uint8_t)(x->zf >> 24);
    o->x = (int32_t)(x->xy & 0xFFFF) - ox;
    o->y = (int32_t)(x->xy >> 16) - oy;
    o->z = x->zf & 0xFFFFFF;
}
/* gs_native_tris' vertex queue after a run of nv vertices of type `type` whose first / second-last / last vertices are
   v0 / va / vb (v0 read only for a fan of >= 3; va only for nv >= 2); the caller writes the registers as the run leaves them */
static inline void m30_queue(uint32_t type, int nv, const GsVertex *v0, const GsVertex *va, const GsVertex *vb)
{
    vn = 0;
    if (nv <= 0) return;
    if (type == 3) {
        vn = nv % 3;
        if (vn == 1) vq[0] = *vb;
        else if (vn == 2) { vq[0] = *va; vq[1] = *vb; }
    } else if (nv < 3) {
        vn = nv;
        if (nv == 1) vq[0] = *vb;
        else { vq[0] = *va; vq[1] = *vb; }
    } else {
        vq[0] = type == 5 ? *v0 : *va;
        vq[1] = *vb;
        vn = 2;
    }
}
/* the vertex registers of a PACKED tag (rl[0..nr): 1 RGBAQ, 2 ST, 3 UV, 4 XYZF2, 5 XYZ2), nloop loops from quadword
   b: a triangle run as gif_fast_any draws it (PRE, or no vertex queued), else vertex by vertex as gif_qword; the
   palette first (ui_pal). The registers end as the general walk leaves them */
static void ui_verts(const uint8_t *mem, uint32_t b, uint32_t nloop, uint32_t nr, const uint8_t *rl, int pre)
{
    uint64_t prim = gs_regs.prim;
    uint32_t type = (uint32_t)prim & 7;
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
    uint64_t note;
    static int norun = -1;                         /* (debug: FF12_UI_NORUN=1: vertex by vertex always) */
    if (norun < 0) norun = getenv("FF12_UI_NORUN") != NULL;
    int nxyz = 0;
    for (uint32_t j = 0; j < nr; j++) nxyz += rl[j] >= 4;
    int run = !norun && nxyz && type >= 3 && type <= 5 && (pre || vn == 0) && nloop * nr <= 1024;
    const int m30f = run && m30gs_on() ? ff12_m30gs : 0;   /* (--m30gs: an undrawn call's run - its state only) */
    if (m30f & 2) { note = 0; ff12_gpu_ui_row = -1; }
    else { GZQ_SCOPE(uk_pal); ui_pal(attr, ctxt, &note); }   /* (P2: the owed CLUT loads) */
    if (m30f) {                                    /* (as the run below, the vertex queue's vertices only; no draw call) */
        int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
        const int n = (int)(nloop * (uint32_t)nxyz);
        GsVertex q3[3];
        uint64_t ntri = 0;
        int nv = 0;
        uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
        memcpy(&qr, &gs_regs.q, 4);
        uint64_t rgbaq = gs_regs.rgbaq, uv = gs_regs.uv, fog = gs_regs.fog, xyz = gs_xyz_cur;
        uint32_t z = gs_z_cur;
        for (uint32_t i = 0; i < nloop; i++)
            for (uint32_t j = 0; j < nr; j++, b++) {
                uint32_t w[4];
                memcpy(w, mem + 16 * (b & 0x3FF), 16);
                switch (rl[j]) {
                case 1:
                    rgbaq = (uint64_t)(w[0] & 255) | ((uint64_t)(w[1] & 255) << 8) | ((uint64_t)(w[2] & 255) << 16) |
                            ((uint64_t)(w[3] & 255) << 24) | ((uint64_t)qr << 32);
                    break;
                case 2: s0 = w[0]; t0 = w[1]; qr = w[2]; rgbaq = (rgbaq & 0xFFFFFFFFull) | ((uint64_t)w[2] << 32); break;
                case 3: uv = (uint64_t)(w[0] & 0x3FFF) | ((uint64_t)(w[1] & 0x3FFF) << 16); break;
                default: {
                    xyz = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16);
                    if (rl[j] == 4) { z = (w[2] >> 4) & 0xFFFFFF; fog = (w[3] >> 4) & 0xFF; }
                    else z = w[2];
                    if (type == 3 ? nv % 3 == 2 : nv >= 2) ntri += !((w[3] >> 15) & 1);   /* (gs_native_tris' count) */
                    const int k = nv == n - 1 ? 2 : nv == n - 2 ? 1 : nv == 0 ? 0 : -1;
                    nv++;
                    if (k < 0) break;
                    GsVertex *g = &q3[k];
                    uint32_t qq = (uint32_t)(rgbaq >> 32);
                    memcpy(&g->s, &s0, 4);
                    memcpy(&g->t, &t0, 4);
                    memcpy(&g->q, &qq, 4);
                    g->r = (uint8_t)rgbaq; g->g = (uint8_t)(rgbaq >> 8); g->b = (uint8_t)(rgbaq >> 16); g->a = (uint8_t)(rgbaq >> 24);
                    g->u = (uint16_t)(uv & 0x3FFF); g->v = (uint16_t)((uv >> 16) & 0x3FFF);
                    g->f = (uint8_t)fog;
                    g->x = (int32_t)(w[0] & 0xFFFF) - ox;
                    g->y = (int32_t)(w[1] & 0xFFFF) - oy;
                    g->z = z;
                }
                }
            }
        m30_queue(type, nv, &q3[0], &q3[1], &q3[2]);
        if ((type == 3 ? nv / 3 : nv - 2) > 0) gs_stats[0] += ntri;
        gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);
        memcpy(&gs_regs.q, &qr, 4);
        gs_regs.rgbaq = rgbaq;
        gs_regs.uv = uv;
        gs_regs.fog = fog;
        gs_xyz_cur = xyz;
        gs_z_cur = z;
        ui_pal_done(note);
        ff12_m30gs_st[1]++; ff12_m30gs_st[2] += (uint64_t)nv;
        return;
    }
    GZQ_SCOPE(uk_vx);                               /* (P2: the vertices; the draw nests as uk_gsdraw) */
    if (__builtin_expect(ff12_gz_on, 0) && !ff12_gz_samp) {   /* (batch 5 U0: vertices by path; the line every 600 frames; timed zones only) */
        static uint64_t uvc[4], said;
        uvc[run ? 0 : 1]++; uvc[run ? 2 : 3] += (uint64_t)nloop * (uint64_t)nxyz;
        if (hle_frame / 600 != said) {
            said = hle_frame / 600;
            LOG("UIVTX f%llu: ui_verts runs %llu (vertices %llu), vertex by vertex %llu (vertices %llu)\n",
                (unsigned long long)hle_frame, (unsigned long long)uvc[0], (unsigned long long)uvc[2],
                (unsigned long long)uvc[1], (unsigned long long)uvc[3]);
            memset(uvc, 0, sizeof uvc);
        }
    }
    if (run) {
        int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
        static GsVertex gv[1024];
        static uint8_t adc[1024];
        int any_adc = 0, nv = 0;
        uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
        memcpy(&qr, &gs_regs.q, 4);
        uint64_t rgbaq = gs_regs.rgbaq, uv = gs_regs.uv, fog = gs_regs.fog, xyz = gs_xyz_cur;
        uint32_t z = gs_z_cur;
        for (uint32_t i = 0; i < nloop; i++)
            for (uint32_t j = 0; j < nr; j++, b++) {
                uint32_t w[4];
                memcpy(w, mem + 16 * (b & 0x3FF), 16);
                switch (rl[j]) {
                case 1:
                    rgbaq = (uint64_t)(w[0] & 255) | ((uint64_t)(w[1] & 255) << 8) | ((uint64_t)(w[2] & 255) << 16) |
                            ((uint64_t)(w[3] & 255) << 24) | ((uint64_t)qr << 32);
                    break;
                case 2: s0 = w[0]; t0 = w[1]; qr = w[2]; rgbaq = (rgbaq & 0xFFFFFFFFull) | ((uint64_t)w[2] << 32); break;
                case 3: uv = (uint64_t)(w[0] & 0x3FFF) | ((uint64_t)(w[1] & 0x3FFF) << 16); break;
                default: {
                    xyz = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16);
                    if (rl[j] == 4) { z = (w[2] >> 4) & 0xFFFFFF; fog = (w[3] >> 4) & 0xFF; }
                    else z = w[2];
                    GsVertex *g = &gv[nv];
                    uint32_t qq = (uint32_t)(rgbaq >> 32);
                    memcpy(&g->s, &s0, 4);
                    memcpy(&g->t, &t0, 4);
                    memcpy(&g->q, &qq, 4);
                    g->r = (uint8_t)rgbaq; g->g = (uint8_t)(rgbaq >> 8); g->b = (uint8_t)(rgbaq >> 16); g->a = (uint8_t)(rgbaq >> 24);
                    g->u = (uint16_t)(uv & 0x3FFF); g->v = (uint16_t)((uv >> 16) & 0x3FFF);
                    g->f = (uint8_t)fog;
                    g->x = (int32_t)(w[0] & 0xFFFF) - ox;
                    g->y = (int32_t)(w[1] & 0xFFFF) - oy;
                    g->z = z;
                    adc[nv] = (uint8_t)((w[3] >> 15) & 1);
                    any_adc |= adc[nv];
                    nv++;
                }
                }
            }
        gs_native_tris(prim, 0, gv, nv, any_adc ? adc : NULL);
        gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);   /* the registers as the general path leaves them */
        memcpy(&gs_regs.q, &qr, 4);
        gs_regs.rgbaq = rgbaq;
        gs_regs.uv = uv;
        gs_regs.fog = fog;
        gs_xyz_cur = xyz;
        gs_z_cur = z;
        ui_pal_done(note);
        return;
    }
    for (uint32_t i = 0; i < nloop; i++)           /* (gif_qword's PACKED vertex registers) */
        for (uint32_t j = 0; j < nr; j++, b++) {
            uint32_t w[4];
            uint64_t hi;
            memcpy(w, mem + 16 * (b & 0x3FF), 16);
            memcpy(&hi, mem + 16 * (b & 0x3FF) + 8, 8);
            switch (rl[j]) {
            case 1:
                gs_regs.rgbaq = (uint64_t)(w[0] & 255) | ((uint64_t)(w[1] & 255) << 8) | ((uint64_t)(w[2] & 255) << 16) |
                                ((uint64_t)(w[3] & 255) << 24) | ((uint64_t)(*(uint32_t *)&gs_regs.q) << 32);
                break;
            case 2:
                gs_regs.st = (uint64_t)w[0] | ((uint64_t)w[1] << 32);
                memcpy(&gs_regs.q, &w[2], 4);
                gs_regs.rgbaq = (gs_regs.rgbaq & 0xFFFFFFFFull) | ((uint64_t)w[2] << 32);
                break;
            case 3: gs_regs.uv = (uint64_t)(w[0] & 0x3FFF) | ((uint64_t)(w[1] & 0x3FFF) << 16); break;
            case 4: {
                uint64_t v = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16) |
                             ((uint64_t)((w[2] >> 4) & 0xFFFFFF) << 32) | ((uint64_t)((w[3] >> 4) & 0xFF) << 56);
                reg_write((hi >> 47) & 1 ? 0x0c : 0x04, v);
                break;
            }
            default: {
                uint64_t v = (uint64_t)(w[0] & 0xFFFF) | ((uint64_t)(w[1] & 0xFFFF) << 16) | ((uint64_t)w[2] << 32);
                reg_write((hi >> 47) & 1 ? 0x0d : 0x05, v);
                break;
            }
            }
        }
    ui_pal_done(note);
}
/* --uinative: a UI-family packet - each PACKED tag of A+D registers (ui_ad_ok), vertex registers, or leading A+D then
   one loop of vertex registers, taken in one go; anything else settles the owed loads and the general walk takes the
   rest of the packet. The tag state ends as gif_qword leaves it */
static void ui_kick(const uint8_t *mem, uint32_t qw)
{
    GZ_SCOPE(uikick);                              /* (P2: its self time = the tag parse and loop) */
    if (gs_ui_kick == 2) gs_ui_kick = 0;           /* (--hudfam3, H1: ui_kick's walk, but the GPU layer sees a plain kick) */
    uik_live = 1;
    GifPath *g = &gp[1];
    g->active = 0;
    gs_ui_st[0]++;
    static int nodefer = -1;                       /* (debug: FF12_UI_NODEFER=1: no load owed) */
    if (nodefer < 0) nodefer = getenv("FF12_UI_NODEFER") != NULL;
    ui_defer = !nodefer;
    for (int guard = 0; guard < 1024; guard++) {
        uint64_t lo, hi;
        memcpy(&lo, mem + 16 * (qw & 0x3FF), 8);
        memcpy(&hi, mem + 16 * (qw & 0x3FF) + 8, 8);
        uint32_t nloop = (uint32_t)(lo & 0x7FFF), eop = (uint32_t)(lo >> 15) & 1, pre = (uint32_t)(lo >> 46) & 1;
        uint32_t nreg = (uint32_t)(lo >> 60) & 15;
        if (!nreg) nreg = 16;
        uint8_t rl[16];
        int ok = ((lo >> 58) & 3) == 0 && nloop > 0 && nloop * nreg <= 1024, nad = 0, nvx = 0;
        for (uint32_t j = 0; ok && j < nreg; j++) {
            rl[j] = (uint8_t)((hi >> (4 * j)) & 15);
            if (rl[j] == 0xE) { if (nvx) ok = 0; nad++; }
            else if (rl[j] >= 1 && rl[j] <= 5) nvx++;
            else ok = 0;
        }
        if (ok && nvx && nad && nloop != 1) ok = 0;
        uint32_t b = qw + 1;
        if (ok && nad)
            for (uint32_t i = 0; ok && i < (nvx ? 1u : nloop); i++)
                for (int j = 0; ok && j < nad; j++)
                    ok = ui_ad_ok(mem[16 * ((b + i * nreg + (uint32_t)j) & 0x3FF) + 8]);
        if (!ok) {                                 /* the general walk from this tag on */
            static int dbg = -1;                   /* (debug: FF12_UIDBG=<n>: the first n such tags) */
            if (dbg < 0) { const char *e = getenv("FF12_UIDBG"); dbg = e ? atoi(e) : 0; }
            if (dbg > 0) {
                dbg--;
                uint64_t a0 = 0;
                memcpy(&a0, mem + 16 * (b & 0x3FF) + 8, 8);
                LOG("UIDBG f%llu general walk: tag %016llx %016llx (first A+D register %02llx)\n",
                    (unsigned long long)hle_frame, (unsigned long long)lo, (unsigned long long)hi,
                    (unsigned long long)(a0 & 0xFF));
            }
            ui_settle();
            ui_defer = 0;
            gs_ui_st[2]++;
            uik_live = 0;
            { GZQ_SCOPE(uk_walk); path1_walk(mem, qw); }   /* (P2: the general walk's part) */
            return;
        }
        gs_stats[1]++;                             /* the tag, as gif_qword counts it */
        if (pre) reg_write(0x00, (lo >> 47) & 0x7FF);
        if (!nvx) {
            GZQ_SCOPE(uk_ad);                       /* (P2: A+D register writes) */
            for (uint32_t i = 0; i < nloop * nreg; i++) {
                uint64_t a, d;
                memcpy(&d, mem + 16 * ((b + i) & 0x3FF), 8);
                memcpy(&a, mem + 16 * ((b + i) & 0x3FF) + 8, 8);
                reg_write((int)(a & 0xFF), d);
            }
        } else {
            { GZQ_SCOPE(uk_ad);
            for (int j = 0; j < nad; j++) {
                uint64_t a, d;
                memcpy(&d, mem + 16 * ((b + (uint32_t)j) & 0x3FF), 8);
                memcpy(&a, mem + 16 * ((b + (uint32_t)j) & 0x3FF) + 8, 8);
                reg_write((int)(a & 0xFF), d);
            } }
            ui_verts(mem, b + (uint32_t)nad, nloop, nreg - (uint32_t)nad, rl + nad, (int)pre);
        }
        gs_ui_st[1]++;
        g->nloop = 0; g->eop = eop; g->flg = 0; g->nreg = nreg; g->regs = hi; g->regi = 0; g->active = 0;
        qw = b + nloop * nreg;
        if (eop) break;
    }
    ui_defer = 0;                                  /* (the owed loads stay owed: the next packet may be the family's) */
    uik_live = 0;
    static uint64_t said;
    if (hle_frame / 600 != said) {
        said = hle_frame / 600;
        LOG("UINATIVE f%llu: packets %llu, tags %llu (general walk %llu); CLUT loads owed %llu, settled %llu, not owed %llu; "
            "runs with a named row %llu, settled for a row %llu, settled (other entries) %llu; GPU: forced rows %llu "
            "(refused %llu), rows noted %llu, found %llu of %llu; check %llu bad %llu; not owed: format %llu, a queued "
            "batch %llu, no name %llu; settled for the target %llu; owed by page epochs %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)gs_ui_st[0], (unsigned long long)gs_ui_st[1],
            (unsigned long long)gs_ui_st[2], (unsigned long long)gs_ui_st[3], (unsigned long long)gs_ui_st[4],
            (unsigned long long)(gs_ui_st[8] + gs_ui_st[9] + gs_ui_st[10]), (unsigned long long)gs_ui_st[5], (unsigned long long)gs_ui_st[6],
            (unsigned long long)gs_ui_st[7], (unsigned long long)ff12_gpu_ui_cnt[0], (unsigned long long)ff12_gpu_ui_cnt[1],
            (unsigned long long)ff12_gpu_ui_cnt[2], (unsigned long long)ff12_gpu_ui_cnt[4],
            (unsigned long long)ff12_gpu_ui_cnt[3], (unsigned long long)ff12_gpu_ui_cnt[5],
            (unsigned long long)ff12_gpu_ui_cnt[6], (unsigned long long)gs_ui_st[8], (unsigned long long)gs_ui_st[9],
            (unsigned long long)gs_ui_st[10], (unsigned long long)gs_ui_st[11], (unsigned long long)gs_ui_st[12]);
    }
}

int gs_ui_on(void) { return ui_on(); }
/* --uinat2 bit 0 (uinat3 S1a): a native sprite batch's record (ff12_gs.h GsUisHdr, n GsUisSpr) as ui_kick takes the
   a10 expander's packet for it (tags: TEST / ALPHA by A+D; per sprite TEX0, TEX2 or NOP, TEX1 by A+D, then PRE PRIM,
   CLAMP by A+D and the 4 vertices RGBAQ UV XYZF2 - ui_verts' run): the same register writes, owed CLUT loads, runs
   and counters in the same order, without the GIF walk or the quadword decode. The caller (ff12_uinat.c) sends it only
   while ui_on() (else the packet goes as before). */
void gs_uis_rec(const uint8_t *rec)
{
    if (gs_hud && ff12_hudcut == 5) return;        /* (--hudcut 5) */
    GZ_SCOPE(uikick);
    GsUisHdr h;
    memcpy(&h, rec, sizeof h);
    const GsUisSpr *sp = (const GsUisSpr *)(const void *)(rec + sizeof h);
    gs_ui_kick = 1;                                /* (as the UI-family kick: ff12_gpu.c reads it) */
    uik_live = 1;
    GifPath *g = &gp[1];
    g->active = 0;
    gs_ui_st[0]++;
    static int nodefer = -1;
    if (nodefer < 0) nodefer = getenv("FF12_UI_NODEFER") != NULL;
    ui_defer = !nodefer;
    gs_stats[1]++;
    { GZQ_SCOPE(uk_ad); reg_write(0x47, h.test); reg_write(0x42, h.alpha); }
    gs_ui_st[1]++;
    static int norun = -1;
    if (norun < 0) norun = getenv("FF12_UI_NORUN") != NULL;
    static int uis_b1 = -1;                        /* --uinat2 bit 1 (S1b): 1, or 2 with the host check FF12_UINAT2_CHECK=2 */
    if (uis_b1 < 0) {
        extern int ff12_uinat2(void);
        uis_b1 = (ff12_uinat2() & 2) ? 1 : 0;
#ifndef HLE_VITA
        { const char *c = getenv("FF12_UINAT2_CHECK"); if (uis_b1 && c && atoi(c) == 2) uis_b1 = 2; }
#endif
    }
    const int m30f = m30gs_on() ? ff12_m30gs : 0;   /* (--m30gs) */
    ff12_m30gs_st[3]++; ff12_m30gs_st[6] += ff12_m30_gs != 0;
    for (uint32_t i = 0; i < h.n; i++) {
        const GsUisSpr *s = &sp[i];
        gs_stats[1]++;
        { GZQ_SCOPE(uk_ad); reg_write(0x06, s->tex0); reg_write((int)s->q1r, s->q1d); reg_write(0x14, s->tex1); }
        gs_ui_st[1]++;
        gs_stats[1]++;
        reg_write(0x00, h.prim);
        { GZQ_SCOPE(uk_ad); reg_write(0x08, s->clamp); }
        /* ui_verts(mem, b, 1, 12, {1, 3, 4} x 4, pre 1): its run */
        uint64_t prim = gs_regs.prim;
        uint32_t type = (uint32_t)prim & 7;
        int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
        uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
        if (norun || type < 3 || type > 5) {       /* (not the run: never for PRIM 0x154 / 0x15c; debug FF12_UI_NORUN) */
            static uint8_t pk[16 * 13];
            for (int v = 0; v < 4; v++) {
                const GsUisV *x = &s->v[v];
                uint32_t w[12] = {x->rgba & 255, (x->rgba >> 8) & 255, (x->rgba >> 16) & 255, x->rgba >> 24,
                                  x->uv & 0xFFFF, x->uv >> 16, 0, 0,
                                  x->xy & 0xFFFF, x->xy >> 16, (x->zf & 0xFFFFFF) << 4, ((x->zf >> 24) << 4) | ((s->adc >> v) & 1u) << 15};
                memcpy(pk + 16 * (3 * v), w, 16); memcpy(pk + 16 * (3 * v + 1), w + 4, 16); memcpy(pk + 16 * (3 * v + 2), w + 8, 16);
            }
            static const uint8_t rl[12] = {1, 3, 4, 1, 3, 4, 1, 3, 4, 1, 3, 4};
            ui_verts(pk, 0, 1, 12, rl, 1);
            gs_ui_st[1]++;
            continue;
        }
        uint64_t note;
        if (m30f) {                                /* (--m30gs: an undrawn call's sprite - its state only) */
            if (m30f & 2) { note = 0; ff12_gpu_ui_row = -1; }
            else { GZQ_SCOPE(uk_pal); ui_pal(attr, ctxt, &note); }
            int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
            uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
            memcpy(&qr, &gs_regs.q, 4);
            GsVertex q0, qa, qb;
            if (type == 5) uis_gv(&q0, &s->v[0], s0, t0, qr, ox, oy);
            uis_gv(&qa, &s->v[2], s0, t0, qr, ox, oy);
            uis_gv(&qb, &s->v[3], s0, t0, qr, ox, oy);
            m30_queue(type, 4, &q0, &qa, &qb);     /* (gs_native_tris' draw dropped: ff12_gsp_skipped) */
            gs_stats[0] += type == 3 ? !((s->adc >> 2) & 1u) : !((s->adc >> 2) & 1u) + !((s->adc >> 3) & 1u);
            const GsUisV *l = &s->v[3];
            gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);
            memcpy(&gs_regs.q, &qr, 4);
            gs_regs.rgbaq = (uint64_t)l->rgba | ((uint64_t)qr << 32);
            gs_regs.uv = (uint64_t)(l->uv & 0x3FFF) | ((uint64_t)((l->uv >> 16) & 0x3FFF) << 16);
            gs_regs.fog = l->zf >> 24;
            gs_xyz_cur = (uint64_t)(l->xy & 0xFFFF) | ((uint64_t)(l->xy >> 16) << 16);
            gs_z_cur = l->zf & 0xFFFFFF;
            ui_pal_done(note);
            ff12_m30gs_st[0]++;
            gs_ui_st[1]++;
            continue;
        }
        { GZQ_SCOPE(uk_pal); ui_pal(attr, ctxt, &note); }
        GZQ_SCOPE(uk_vx);
        int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
        GsVertex gv[4];
        uint8_t adc[4];
        uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
        memcpy(&qr, &gs_regs.q, 4);
        for (int v = 0; v < 4; v++) {
            const GsUisV *x = &s->v[v];
            GsVertex *o = &gv[v];
            memcpy(&o->s, &s0, 4);
            memcpy(&o->t, &t0, 4);
            memcpy(&o->q, &qr, 4);
            o->r = (uint8_t)x->rgba; o->g = (uint8_t)(x->rgba >> 8); o->b = (uint8_t)(x->rgba >> 16); o->a = (uint8_t)(x->rgba >> 24);
            o->u = (uint16_t)(x->uv & 0x3FFF); o->v = (uint16_t)((x->uv >> 16) & 0x3FFF);
            o->f = (uint8_t)(x->zf >> 24);
            o->x = (int32_t)(x->xy & 0xFFFF) - ox;
            o->y = (int32_t)(x->xy >> 16) - oy;
            o->z = x->zf & 0xFFFFFF;
            adc[v] = (uint8_t)((s->adc >> v) & 1u);
        }
        if (uis_b1)                                /* (--uinat2 bit 1: a strip's ADC on its first two vertices ends no triangle -
                                                      the run without it draws the same) */
            gs_native_tris(prim, 0, gv, 4, (type == 4 && !(s->adc & 12u)) ? NULL : s->adc ? adc : NULL);
        else
        gs_native_tris(prim, 0, gv, 4, s->adc ? adc : NULL);
        const GsUisV *l = &s->v[3];
        gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);   /* the registers as ui_verts' run leaves them */
        memcpy(&gs_regs.q, &qr, 4);
        gs_regs.rgbaq = (uint64_t)l->rgba | ((uint64_t)qr << 32);
        gs_regs.uv = (uint64_t)(l->uv & 0x3FFF) | ((uint64_t)((l->uv >> 16) & 0x3FFF) << 16);
        gs_regs.fog = l->zf >> 24;
        gs_xyz_cur = (uint64_t)(l->xy & 0xFFFF) | ((uint64_t)(l->xy >> 16) << 16);
        gs_z_cur = l->zf & 0xFFFFFF;
        ui_pal_done(note);
        gs_ui_st[1]++;
    }
    g->nloop = 0; g->eop = 1; g->flg = 0; g->nreg = 13; g->regs = 0x000431431431431eull; g->regi = 0; g->active = 0;
    ui_defer = 0;
    uik_live = 0;
    gs_ui_kick = 0;
}

/* --uinat2 bit 2 (uinat3 S2a): a UI-family packet pre-walked (VIF1 side) into a record of items, each 16-byte aligned:
   UIP_AD   {kind, n, pre, prim} n x {reg, value}: a tag of A+D registers only (PRE's PRIM first when pre)
   UIP_RUN  {kind, nad, pre, prim, nv, fl, 0, 0} nad x {reg, value}, nv x UipV: a tag of leading A+D then one loop of
            vertex registers that ui_verts takes as one run (PRE, type 3..5, each loop iteration's registers RGBAQ / ST /
            UV at most once each, then its XYZF2 / XYZ2 last): the vertices' decoded fields; fl bits: 1 RGBAQ, 2 ST, 4 UV
            in the loop (the others come from the registers at the run's start), 8 XYZF2 (else XYZ2), 16 an ADC set
   UIP_RAW  {kind, nad, pre, prim, nloop, nr, 0, 0} rl[16], nad x {reg, value}, nloop x nr quadwords: another vertex tag
            ui_kick takes (ui_verts on the quadwords)
   UIP_WALK {kind, nq, 0, 0} nq quadwords: the rest of the packet from a tag ui_kick does not take (the general walk)
   UIP_END  {kind, eop, nreg, 0, regs lo, regs hi}: the last tag's state (ui_kick's g-> fields) */
enum { UIP_AD = 1, UIP_RUN, UIP_RAW, UIP_WALK, UIP_END };
typedef struct { uint32_t rgba, st[3], uv, xy, zf, pad; } UipV;   /* RGBA bytes; S T Q bits; U | V << 16; X | Y << 16;
                                                      Z (XYZF2: 24 bits | F << 24; XYZ2: 32 bits in pad, F unchanged) */
#define UIP_HDR(o, a, b, c, d) do { uint32_t h_[4] = {(a), (b), (c), (d)}; memcpy((o), h_, 16); (o) += 16; } while (0)
uint32_t gs_uip_build(const uint8_t *mem, uint32_t qw, uint8_t *out, uint32_t cap)
{
    static int norun = -1;
    if (norun < 0) norun = getenv("FF12_UI_NORUN") != NULL;
    uint8_t *o = out, *end = out + cap - 64;
    uint64_t lo = 0, hi = 0;
    for (int guard = 0; guard < 1024; guard++) {
        memcpy(&lo, mem + 16 * (qw & 0x3FF), 8);
        memcpy(&hi, mem + 16 * (qw & 0x3FF) + 8, 8);
        uint32_t nloop = (uint32_t)(lo & 0x7FFF), eop = (uint32_t)(lo >> 15) & 1, pre = (uint32_t)(lo >> 46) & 1;
        uint32_t nreg = (uint32_t)(lo >> 60) & 15, prim = (uint32_t)(lo >> 47) & 0x7FF;
        if (!nreg) nreg = 16;
        uint8_t rl[16];
        int ok = ((lo >> 58) & 3) == 0 && nloop > 0 && nloop * nreg <= 1024, nad = 0, nvx = 0;
        for (uint32_t j = 0; ok && j < nreg; j++) {
            rl[j] = (uint8_t)((hi >> (4 * j)) & 15);
            if (rl[j] == 0xE) { if (nvx) ok = 0; nad++; }
            else if (rl[j] >= 1 && rl[j] <= 5) nvx++;
            else ok = 0;
        }
        if (ok && nvx && nad && nloop != 1) ok = 0;
        uint32_t b = qw + 1;
        if (ok && nad)
            for (uint32_t i = 0; ok && i < (nvx ? 1u : nloop); i++)
                for (int j = 0; ok && j < nad; j++)
                    ok = ui_ad_ok(mem[16 * ((b + i * nreg + (uint32_t)j) & 0x3FF) + 8]);
        if (!ok) {                                 /* the rest of the packet raw: ui_kick's general walk */
            uint32_t n = 0;
            for (int g2 = 0; g2 < 1024 && n < 1024; g2++) {
                uint64_t t;
                memcpy(&t, mem + 16 * ((qw + n) & 0x3FF), 8);
                uint32_t nl = (uint32_t)(t & 0x7FFF), ep = (uint32_t)(t >> 15) & 1, fl = (uint32_t)(t >> 58) & 3;
                uint32_t nr = (uint32_t)(t >> 60) & 15;
                if (!nr) nr = 16;
                n += 1 + (fl == 0 ? nl * nr : fl == 1 ? (nl * nr + 1) / 2 : nl);
                if (ep) break;
            }
            if (n > 1024) n = 1024;
            if (o + 16 + 16 * (size_t)n > end) return 0;
            UIP_HDR(o, UIP_WALK, n, 0, 0);
            for (uint32_t k = 0; k < n; k++, o += 16) memcpy(o, mem + 16 * ((qw + k) & 0x3FF), 16);
            UIP_HDR(o, 0, 0, 0, 0);                /* (no UIP_END: the walk leaves the tag state) */
            return (uint32_t)(o - out);
        }
        if (!nvx) {
            const uint32_t n = nloop * nreg;
            if (o + 16 + 16 * (size_t)n > end) return 0;
            UIP_HDR(o, UIP_AD, n, pre, prim);
            for (uint32_t i = 0; i < n; i++, o += 16) {
                uint64_t a, d;
                memcpy(&d, mem + 16 * ((b + i) & 0x3FF), 8);
                memcpy(&a, mem + 16 * ((b + i) & 0x3FF) + 8, 8);
                a &= 0xFF;
                memcpy(o, &a, 8); memcpy(o + 8, &d, 8);
            }
        } else {
            const uint32_t nr = nreg - (uint32_t)nad, type = prim & 7;
            /* the run's shape: PRE, type 3..5, nloop x nr <= 1024 (ui_verts' run test with pre: vn not read), each
               iteration's XYZ last and RGBAQ / ST / UV at most once */
            int shape = pre && !norun && type >= 3 && type <= 5 && nloop * nr <= 1024 && (rl[nreg - 1] == 4 || rl[nreg - 1] == 5);
            uint32_t fl = 0;
            for (uint32_t j = (uint32_t)nad; shape && j + 1 < nreg; j++) {
                const uint32_t bit = rl[j] == 1 ? 1u : rl[j] == 2 ? 2u : rl[j] == 3 ? 4u : 0u;
                if (!bit || (fl & bit)) shape = 0;
                fl |= bit;
            }
            if (shape && rl[nreg - 1] == 4) fl |= 8;
            const size_t need = shape ? 32 + 16 * (size_t)nad + sizeof(UipV) * nloop : 48 + 16 * (size_t)nad + 16 * (size_t)nloop * nr;
            if (o + need > end) return 0;
            if (shape) { UIP_HDR(o, UIP_RUN, (uint32_t)nad, pre, prim); UIP_HDR(o, nloop, fl, 0, 0); }
            else { UIP_HDR(o, UIP_RAW, (uint32_t)nad, pre, prim); UIP_HDR(o, nloop, nr, 0, 0); memcpy(o, rl + nad, nr); memset(o + nr, 0, 16 - nr); o += 16; }
            uint8_t *ft = shape ? o - 16 : NULL;   /* (the run's fl word: its ADC bit set below) */
            for (int j = 0; j < nad; j++, o += 16) {
                uint64_t a, d;
                memcpy(&d, mem + 16 * ((b + (uint32_t)j) & 0x3FF), 8);
                memcpy(&a, mem + 16 * ((b + (uint32_t)j) & 0x3FF) + 8, 8);
                a &= 0xFF;
                memcpy(o, &a, 8); memcpy(o + 8, &d, 8);
            }
            uint32_t vb = b + (uint32_t)nad;
            if (shape) {
                for (uint32_t i = 0; i < nloop; i++) {
                    UipV v;
                    memset(&v, 0, sizeof v);
                    for (uint32_t j = 0; j < nr; j++, vb++) {
                        uint32_t w[4];
                        memcpy(w, mem + 16 * (vb & 0x3FF), 16);
                        switch (rl[nad + j]) {
                        case 1: v.rgba = (w[0] & 255) | (w[1] & 255) << 8 | (w[2] & 255) << 16 | (w[3] & 255) << 24; break;
                        case 2: v.st[0] = w[0]; v.st[1] = w[1]; v.st[2] = w[2]; break;
                        case 3: v.uv = (w[0] & 0x3FFF) | (w[1] & 0x3FFF) << 16; break;
                        case 4: v.xy = (w[0] & 0xFFFF) | (w[1] & 0xFFFF) << 16; v.zf = ((w[2] >> 4) & 0xFFFFFF) | ((w[3] >> 4) & 0xFF) << 24;
                                v.pad = (w[3] >> 15) & 1; break;
                        default: v.xy = (w[0] & 0xFFFF) | (w[1] & 0xFFFF) << 16; v.zf = w[2]; v.pad = (w[3] >> 15) & 1; break;
                        }
                    }
                    if (v.pad) ft[4] |= 16;            /* (fl's ADC bit: little-endian low byte) */
                    memcpy(o, &v, sizeof v); o += sizeof v;
                }
                o = out + (((size_t)(o - out) + 15) & ~(size_t)15);
            } else {
                for (uint32_t k = 0; k < nloop * nr; k++, o += 16) memcpy(o, mem + 16 * ((vb + k) & 0x3FF), 16);
            }
        }
        qw = b + nloop * nreg;
        if (eop) break;
    }
    if (o + 32 > end + 64) return 0;
    UIP_HDR(o, UIP_END, (uint32_t)(lo >> 15) & 1, (uint32_t)(lo >> 60) & 15, 0);
    memcpy(o, &hi, 8); memset(o + 8, 0, 8); o += 16;
    UIP_HDR(o, 0, 0, 0, 0);
    return (uint32_t)(o - out);
}
void gs_uip_rec(const uint8_t *rec, int uik)
{
    if (gs_hud && ff12_hudcut == 5) return;        /* (--hudcut 5) */
    GZ_SCOPE(uikick);
    gs_ui_kick = uik;
    uik_live = 1;
    GifPath *g = &gp[1];
    g->active = 0;
    gs_ui_st[0]++;
    static int nodefer = -1;
    if (nodefer < 0) nodefer = getenv("FF12_UI_NODEFER") != NULL;
    ui_defer = !nodefer;
    const uint8_t *p = rec;
    ff12_m30gs_st[4]++; ff12_m30gs_st[7] += ff12_m30_gs != 0;
    for (;;) {
        uint32_t h[4];
        memcpy(h, p, 16); p += 16;
        if (h[0] == UIP_AD) {
            gs_stats[1]++;
            if (h[2]) reg_write(0x00, h[3]);
            { GZQ_SCOPE(uk_ad);
            for (uint32_t i = 0; i < h[1]; i++, p += 16) { uint64_t a, d; memcpy(&a, p, 8); memcpy(&d, p + 8, 8); reg_write((int)a, d); } }
            gs_ui_st[1]++;
        } else if (h[0] == UIP_RUN || h[0] == UIP_RAW) {
            uint32_t h2[4];
            memcpy(h2, p, 16); p += 16;
            uint8_t rl[16];
            if (h[0] == UIP_RAW) { memcpy(rl, p, 16); p += 16; }
            gs_stats[1]++;
            if (h[2]) reg_write(0x00, h[3]);
            { GZQ_SCOPE(uk_ad);
            for (uint32_t i = 0; i < h[1]; i++, p += 16) { uint64_t a, d; memcpy(&a, p, 8); memcpy(&d, p + 8, 8); reg_write((int)a, d); } }
            if (h[0] == UIP_RAW) {
                ui_verts(p, 0, h2[0], h2[1], rl, (int)h[2]);
                p += 16 * (size_t)h2[0] * h2[1];
            } else {                               /* ui_verts' run on the decoded vertices */
                const uint32_t nv = h2[0], fl = h2[1];
                uint64_t prim = gs_regs.prim;
                uint32_t type = (uint32_t)prim & 7;
                int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
                uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
                uint64_t note;
                const int m30f = m30gs_on() ? ff12_m30gs : 0;   /* (--m30gs: an undrawn call's run - its state only) */
                ff12_m30gs_st[5]++;
                if (m30f) {
                    if (m30f & 2) { note = 0; ff12_gpu_ui_row = -1; }
                    else { GZQ_SCOPE(uk_pal); ui_pal(attr, ctxt, &note); }
                    int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
                    uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
                    memcpy(&qr, &gs_regs.q, 4);
                    uint64_t rgbaq = gs_regs.rgbaq, uv = gs_regs.uv, fog = gs_regs.fog, xyz = gs_xyz_cur;
                    uint32_t z = gs_z_cur;
                    const UipV *vv = (const UipV *)(const void *)p;
                    GsVertex q3[3];                /* (the first (used for a fan of >= 3), second-last and last vertices:
                                                      what the queue may take) */
                    const int n = (int)nv;
                    uint64_t ntri = 0;
                    for (int i = 0; i < n; i++) {
                        const UipV *x = &vv[i];
                        if (fl & 2) { s0 = x->st[0]; t0 = x->st[1]; qr = x->st[2]; rgbaq = (rgbaq & 0xFFFFFFFFull) | ((uint64_t)qr << 32); }
                        if (fl & 1) rgbaq = (uint64_t)x->rgba | ((uint64_t)qr << 32);
                        if (fl & 4) uv = x->uv;
                        xyz = x->xy;
                        if (fl & 8) { z = x->zf & 0xFFFFFF; fog = x->zf >> 24; } else z = x->zf;
                        if (type == 3 ? i % 3 == 2 : i >= 2) ntri += !((fl & 16) && x->pad);   /* (gs_native_tris' count) */
                        const int k = i == n - 1 ? 2 : i == n - 2 ? 1 : i == 0 ? 0 : -1;
                        if (k < 0) continue;
                        GsVertex *o = &q3[k];
                        uint32_t qq = (uint32_t)(rgbaq >> 32);
                        memcpy(&o->s, &s0, 4); memcpy(&o->t, &t0, 4); memcpy(&o->q, &qq, 4);
                        o->r = (uint8_t)rgbaq; o->g = (uint8_t)(rgbaq >> 8); o->b = (uint8_t)(rgbaq >> 16); o->a = (uint8_t)(rgbaq >> 24);
                        o->u = (uint16_t)(uv & 0x3FFF); o->v = (uint16_t)((uv >> 16) & 0x3FFF);
                        o->f = (uint8_t)fog;
                        o->x = (int32_t)(x->xy & 0xFFFF) - ox;
                        o->y = (int32_t)(x->xy >> 16) - oy;
                        o->z = z;
                    }
                    m30_queue(type, n, &q3[0], &q3[1], &q3[2]);
                    if ((type == 3 ? n / 3 : n - 2) > 0) gs_stats[0] += ntri;
                    gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);
                    memcpy(&gs_regs.q, &qr, 4);
                    gs_regs.rgbaq = rgbaq;
                    gs_regs.uv = uv;
                    gs_regs.fog = fog;
                    gs_xyz_cur = xyz;
                    gs_z_cur = z;
                    ui_pal_done(note);
                    ff12_m30gs_st[1]++; ff12_m30gs_st[2] += (uint64_t)n;
                    p += ((sizeof(UipV) * nv + 15) & ~(size_t)15);
                    gs_ui_st[1]++;
                    continue;
                }
                { GZQ_SCOPE(uk_pal); ui_pal(attr, ctxt, &note); }
                GZQ_SCOPE(uk_vx);
                int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
                static GsVertex gv[1024];
                static uint8_t adc[1024];
                uint32_t s0 = (uint32_t)gs_regs.st, t0 = (uint32_t)(gs_regs.st >> 32), qr;
                memcpy(&qr, &gs_regs.q, 4);
                uint64_t rgbaq = gs_regs.rgbaq, uv = gs_regs.uv, fog = gs_regs.fog, xyz = gs_xyz_cur;
                uint32_t z = gs_z_cur;
                const UipV *vv = (const UipV *)(const void *)p;
                for (uint32_t i = 0; i < nv; i++) {
                    const UipV *x = &vv[i];
                    if (fl & 2) { s0 = x->st[0]; t0 = x->st[1]; qr = x->st[2]; rgbaq = (rgbaq & 0xFFFFFFFFull) | ((uint64_t)qr << 32); }
                    if (fl & 1) rgbaq = (uint64_t)x->rgba | ((uint64_t)qr << 32);
                    if (fl & 4) uv = x->uv;
                    xyz = x->xy;
                    if (fl & 8) { z = x->zf & 0xFFFFFF; fog = x->zf >> 24; } else z = x->zf;
                    GsVertex *o = &gv[i];
                    uint32_t qq = (uint32_t)(rgbaq >> 32);
                    memcpy(&o->s, &s0, 4); memcpy(&o->t, &t0, 4); memcpy(&o->q, &qq, 4);
                    o->r = (uint8_t)rgbaq; o->g = (uint8_t)(rgbaq >> 8); o->b = (uint8_t)(rgbaq >> 16); o->a = (uint8_t)(rgbaq >> 24);
                    o->u = (uint16_t)(uv & 0x3FFF); o->v = (uint16_t)((uv >> 16) & 0x3FFF);
                    o->f = (uint8_t)fog;
                    o->x = (int32_t)(x->xy & 0xFFFF) - ox;
                    o->y = (int32_t)(x->xy >> 16) - oy;
                    o->z = z;
                    adc[i] = (uint8_t)x->pad;
                }
                gs_native_tris(prim, 0, gv, (int)nv, (fl & 16) ? adc : NULL);
                gs_regs.st = (uint64_t)s0 | ((uint64_t)t0 << 32);
                memcpy(&gs_regs.q, &qr, 4);
                gs_regs.rgbaq = rgbaq;
                gs_regs.uv = uv;
                gs_regs.fog = fog;
                gs_xyz_cur = xyz;
                gs_z_cur = z;
                ui_pal_done(note);
                p += ((sizeof(UipV) * nv + 15) & ~(size_t)15);
            }
            gs_ui_st[1]++;
        } else if (h[0] == UIP_WALK) {
            static uint8_t pk[16 * 1024] __attribute__((aligned(64)));
            memcpy(pk, p, 16 * (size_t)h[1]);
            p += 16 * (size_t)h[1];
            ui_settle();
            ui_defer = 0;
            gs_ui_st[2]++;
            uik_live = 0;
            { GZQ_SCOPE(uk_walk); path1_walk(pk, 0); }
            gs_ui_kick = 0;
            return;
        } else if (h[0] == UIP_END) {
            uint64_t regs;
            memcpy(&regs, p, 8); p += 16;
            g->nloop = 0; g->eop = h[1]; g->flg = 0; g->nreg = h[2] ? h[2] : 16; g->regs = regs; g->regi = 0; g->active = 0;
        } else break;
    }
    ui_defer = 0;
    uik_live = 0;
    gs_ui_kick = 0;
}

/* PATH1 (XGKICK): the GIF packet at quadword qw of VU1 memory (16 KB, wrapping), up to the end of its EOP tag */
void gs_path1_kick(const uint8_t *vu1mem, uint32_t qw)
{
    if (gs_hud && ff12_hudcut == 5) return;        /* (--hudcut 5: H's records dropped unread) */
    if (gs_ui_kick == 2 && !ui_on()) gs_ui_kick = 0;   /* (--hudfam3's kick without --uinative: a plain one) */
    if (gs_ui_kick && ui_on()) { ui_kick(vu1mem, qw); return; }
#ifndef HLE_VITA
    if (ff12_gifjt == 2) { GjtJob j = {1, &gp[1], vu1mem, 0, qw, 1}; gjt_check_job(&j); }   /* (--gifjt 2) */
#endif
    path1_walk(vu1mem, qw);
}
static void path1_walk(const uint8_t *vu1mem, uint32_t qw)
{
    GS_UI_SETTLE();
    GifPath *g = &gp[1];
    g->active = 0;
    for (int guard = 0; guard < 1024; guard++) {
#ifdef HLE_VITA
        if (ff12_gspf > 1) {                       /* (--gspf 2: the packet's next lines) */
            __builtin_prefetch(vu1mem + 16 * ((qw + 16) & 0x3FF));
            __builtin_prefetch(vu1mem + 16 * ((qw + 18) & 0x3FF));
        }
#endif
        if (!g->active && !GJT_REC()) {            /* the common triangle tags in one go (--gifjt 2's record: no) */
            uint64_t tlo;
            memcpy(&tlo, vu1mem + 16 * (qw & 0x3FF), 8);
            if (gif_fast_tris(vu1mem, &qw)) {
                if ((tlo >> 15) & 1) break;        /* EOP */
                continue;
            }
        }
        const uint8_t *q = vu1mem + 16 * (qw & 0x3FF);
        int was_tag = !g->active;
        if (gjt_cur && !was_tag && g->flg < 2) {   /* (--gifjt: data quadwords up to the wrap / the guard in one loop) */
            uint32_t m = 1024 - (qw & 0x3FF), gl = (uint32_t)(1024 - guard);
            uint32_t k = gjt_run(1, g, q, m < gl ? m : gl);
            qw += k;
            guard += (int)k - 1;
            if (!g->active && g->eop) break;       /* the EOP tag's data done */
            continue;
        }
        gif_qword(1, q);
        qw++;
        if (was_tag && !g->active && g->eop) break;          /* an EOP tag with no data */
        if (!was_tag && !g->active && g->eop) break;         /* the EOP tag's data done */
    }
}

/* --p1cbulk bit 16 (batch 11 PK0, debug census): the compact tags of P1C packets - per packet, and whether a tag
   could join the previous compact tag's GPU run: in the same packet (the previous tag compact, taken by the GPU run,
   the same tag but NLOOP / EOP, PRE) or across packets (that and no GS-side work between: ff12_gs_ev, gs_b3_rec, the key
   and CLUT versions, gs_hud and the GS registers as that run left them). The host also counts the program
   7fcf628bb0fc2a81 (g9's particle strips) apart (ff12_cur_prog: the GS work is inline there). Every 600 frames */
static struct { uint64_t lo, hi; uint32_t ev, b3, kv, cv; int hud, ok; GsRegs regs; } p1k;
static uint64_t p1k_st[2][12], p1k_ch[2][6], p1k_said;   /* [all, the program]: packets, one-tag packets, tags, compact,
                                                      taken by the run, vertices, triangles, joins in the packet, joins
                                                      across packets, ...; chain lengths 1, 2-3, 4-7, 8-15, 16-31, 32+ */
static uint32_t p1k_chain[2];
static void p1k_chain_end(int w)
{
    uint32_t n = p1k_chain[w];
    if (!n) return;
    p1k_ch[w][n < 2 ? 0 : n < 4 ? 1 : n < 8 ? 2 : n < 16 ? 3 : n < 32 ? 4 : 5]++;
    p1k_chain[w] = 0;
}
static void p1k_tag(int first, int cross, int ntags, uint64_t lo, uint64_t hi, int compact, int took, uint32_t nv)
{
    int prog = 0;
#ifndef HLE_VITA
    prog = ff12_cur_prog == 0x7fcf628bb0fc2a81ull;
#endif
    for (int w = 0; w <= prog; w++) {
        uint64_t *c = p1k_st[w];
        if (first) { c[0]++; c[1] += ntags == 1; }
        c[2]++;
        if (!compact) { p1k_chain_end(w); continue; }
        c[3]++;
        if (!took) { p1k_chain_end(w); continue; }
        uint32_t type = (uint32_t)(lo >> 47) & 7;
        c[4]++; c[5] += nv; c[6] += type == 3 ? nv / 3 : nv - 2;
        int same = p1k.ok && !((lo ^ p1k.lo) & ~0x1FFFFull) && hi == p1k.hi && ((lo >> 46) & 1);
        int join = 0;
        if (same && !first) { c[7]++; join = 1; }
        else if (same && first && cross) { c[8]++; join = 1; }
        if (!join) p1k_chain_end(w);
        p1k_chain[w]++;
    }
    p1k.ok = compact && took;                      /* (the snapshot after this tag) */
    if (p1k.ok) {
        p1k.lo = lo; p1k.hi = hi; p1k.ev = ff12_gs_ev; p1k.b3 = gs_b3_rec; p1k.kv = gs_key_ver; p1k.cv = gs_clut_ver;
        p1k.hud = gs_hud; p1k.regs = gs_regs;
    }
}
static int p1k_cross(void)                         /* (at a packet's start: nothing on the GS side since the snapshot) */
{
    return p1k.ok && p1k.ev == ff12_gs_ev && p1k.b3 == gs_b3_rec && p1k.kv == gs_key_ver && p1k.cv == gs_clut_ver &&
           p1k.hud == gs_hud && !memcmp(&p1k.regs, &gs_regs, sizeof gs_regs);
}
static void p1k_report(void)
{
    if (hle_frame < p1k_said + 600) return;
    p1k_said = hle_frame;
    for (int w = 0; w < 2; w++) {
        const uint64_t *c = p1k_st[w], *h = p1k_ch[w];
        if (!c[0]) continue;
        LOG("P1CCEN f%llu %s: packets %llu (one tag %llu), tags %llu, compact %llu, in the GPU run %llu (vertices %llu, "
            "triangles %llu); could join the run before: in the packet %llu, across packets %llu; chains 1:%llu 2-3:%llu "
            "4-7:%llu 8-15:%llu 16-31:%llu 32+:%llu\n", (unsigned long long)hle_frame, w ? "7fcf628b" : "all",
            (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[2], (unsigned long long)c[3],
            (unsigned long long)c[4], (unsigned long long)c[5], (unsigned long long)c[6], (unsigned long long)c[7],
            (unsigned long long)c[8], (unsigned long long)h[0], (unsigned long long)h[1], (unsigned long long)h[2],
            (unsigned long long)h[3], (unsigned long long)h[4], (unsigned long long)h[5]);
    }
    memset(p1k_st, 0, sizeof p1k_st);
    memset(p1k_ch, 0, sizeof p1k_ch);
}

/* --p1cbulk 1 (batch 11 PK1): a compact tag with PRE whose tag (but NLOOP / EOP) is the one of the last compact tag
   gif_pk_triples drew (so gif_fast_tris / gif_fast_any route it there the same way) goes straight to the GPU run as
   gif_pk_triples sends it, with the last run's key when ff12_gpu_pk_cont finds nothing changed since (no GS-side entry
   between, the key's state as it was: g9's particle strips are one tag a kick, ~200 kicks a vblank under one key). The
   GS queue, registers and counts as gif_pk_triples leaves them. 0: not taken, nothing done (the usual path). --p1cbulk
   2: the check (ff12_gpu.c); 16: the census (PK0) */
static struct { uint64_t lo, hi; int ok, sx; } p1b;
static int p1b_kick(uint64_t lo, uint64_t hi, uint32_t nv)
{
    if (!p1b.ok || ((lo ^ p1b.lo) & ~0xFFFFull) || hi != p1b.hi || !((lo >> 46) & 1) || !ff12_gpu_on || !nv || nv > 1024 ||
        (ff12_gspath & 16) || dl_on())
        return 0;
    uint64_t prim = (lo >> 47) & 0x7FF;
    uint32_t type = (uint32_t)prim & 7;
    int ntri = type == 3 ? (int)nv / 3 : (int)nv - 2;
    if (ntri <= 0) return 0;
    GS_UI_SETTLE();                                /* (as gif_pk_triples: first) */
    int ctxt = (gs_regs.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((gs_regs.prmode >> 9) & 1);
    uint32_t attr = (gs_regs.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)gs_regs.prmode & ~7u) | type);
    int32_t ox = (int32_t)(gs_regs.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((gs_regs.xyoffset[ctxt] >> 32) & 0xFFFF);
    int xyz2 = p1c.x2, ndraw = 0;
    {
        PZ_SCOPE(gsdraw);
        FF12PkIn in = {p1c_scr, 1, (int)nv, xyz2, ox, oy, (float)(uint16_t)(gs_regs.uv & 0x3FFF) / 16.0f,
                       (float)(uint16_t)((gs_regs.uv >> 16) & 0x3FFF) / 16.0f, (float)(uint8_t)gs_regs.fog, p1c.v, p1c.adc};
        gs_regs.prim = prim;                       /* (gif_pk_triples: PRE's PRIM, the queue emptied - before the run; the
                                                      usual path after a refusal writes them the same way) */
        vn = 0;
        if (!ff12_gpu_pk_cont(attr | type, ctxt, &in, &ndraw)) return 0;
        dl_draw(attr | type, ctxt, NULL, (int)nv, ntri);
    }
    gs_stats[0] += (uint64_t)ndraw;
    GsVertex l;                                    /* the queue and registers as gif_pk_triples leaves them */
    const uint8_t *mem = p1c_scr;
    uint32_t base = 1;
    if (type == 3) {
        vn = (int)nv % 3;
        for (int i = 0; i < vn; i++) pk_gsvi(mem, base, (int)nv - vn + i, xyz2, ox, oy, &vq[i]);
    } else {
        pk_gsvi(mem, base, type == 5 ? 0 : (int)nv - 2, xyz2, ox, oy, &vq[0]);
        pk_gsvi(mem, base, (int)nv - 1, xyz2, ox, oy, &vq[1]);
        vn = 2;
    }
    pk_gsvi(mem, base, (int)nv - 1, xyz2, ox, oy, &l);
    union { float f; uint32_t u; } fs_, ft_, fq_;
    fs_.f = l.s; ft_.f = l.t; fq_.f = l.q;
    gs_regs.st = fs_.u | (uint64_t)ft_.u << 32;
    gs_regs.rgbaq = l.r | (uint64_t)l.g << 8 | (uint64_t)l.b << 16 | (uint64_t)l.a << 24 | (uint64_t)fq_.u << 32;
    gs_regs.fog = l.f;
    memcpy(&gs_regs.q, &fq_.f, 4);
    if (p1b.sx) {                                  /* (gif_fast_any's: XYZ as the last vertex's) */
        uint32_t xy;
        memcpy(&xy, p1c.v + 24 * (nv - 1) + 16, 4);
        gs_xyz_cur = (uint64_t)(xy & 0xFFFF) | ((uint64_t)(xy >> 16) << 16);
        gs_z_cur = l.z;
    }
    gs_stats[1]++;
    return 1;
}

/* --ring2: a PATH1 packet gs_p1c_pack made (nb bytes), as path1_walk would walk the original: each tag tried by
   gif_fast_tris first, else its quadwords through gif_qword; a compact tag through p1c (above) */
static void path1_kick_c(const uint8_t *s, uint32_t nb);
void gs_path1_kick_c(const uint8_t *s, uint32_t nb)
{
    if (gs_hud && ff12_hudcut == 5) return;        /* (--hudcut 5) */
    GS_UI_SETTLE();
#ifndef HLE_VITA
    if (ff12_gifjt == 2) { GjtJob j = {1, &gp[1], s, nb, 0, 2}; gjt_check_job(&j); }   /* (--gifjt 2) */
#endif
    path1_kick_c(s, nb);
}
/* --p1cbulk 4 (the Vita's ring, ff12_gfxq.c): packets gs_p1c_pack made, one after another (nb bytes) - each as its own
   gs_path1_kick_c, as separate records would be taken */
void gs_path1_kick_cm(const uint8_t *s, uint32_t nb)
{
    uint32_t off = 0;
    while (off + 16 <= nb) {
        uint32_t o = off;
        for (;;) {                                 /* (the packet: its tags to the EOP) */
            uint64_t l0;
            memcpy(&l0, s + o, 8);
            uint32_t nl = (uint32_t)(l0 & 0x7FFF), fl = (uint32_t)(l0 >> 58) & 3, nr = (uint32_t)(l0 >> 60) & 15;
            if (!nr) nr = 16;
            if ((l0 >> 16) & 1) { uint32_t nvv = nl * nr / 3; o += 16 + P1C_PAD(nvv) + P1C_PAD(24 * nvv); }
            else o += 16 * (1 + (fl == 0 ? nl * nr : fl == 1 ? (nl * nr + 1) / 2 : nl));
            if (((l0 >> 15) & 1) || o + 16 > nb) break;
        }
        if (o > nb) o = nb;
        gs_path1_kick_c(s + off, o - off);
        off = o;
    }
}
static void path1_kick_c(const uint8_t *s, uint32_t nb)
{
    GifPath *g = &gp[1];
    g->active = 0;
    uint32_t off = 0;
    const int cen = (ff12_p1cbulk & 16) != 0;      /* (--p1cbulk bit 16: the census, PK0) */
    int cfirst = 1, ccross = cen && p1k_cross(), cntags = 0;
    if (cen) {                                     /* (the packet's tags counted first) */
        for (uint32_t o = 0; o + 16 <= nb;) {
            uint64_t l0, h0;
            memcpy(&l0, s + o, 8);
            memcpy(&h0, s + o + 8, 8);
            uint32_t nl = (uint32_t)(l0 & 0x7FFF), fl = (uint32_t)(l0 >> 58) & 3, nr = (uint32_t)(l0 >> 60) & 15;
            if (!nr) nr = 16;
            cntags++;
            if ((l0 >> 16) & 1) { uint32_t nvv = nl * nr / 3; o += 16 + P1C_PAD(nvv) + P1C_PAD(24 * nvv); }
            else o += 16 * (1 + (fl == 0 ? nl * nr : fl == 1 ? (nl * nr + 1) / 2 : nl));
            if ((l0 >> 15) & 1) break;
        }
    }
    while (off + 16 <= nb) {
        const uint8_t *t = s + off;
        uint64_t lo, hi;
        memcpy(&lo, t, 8);
        memcpy(&hi, t + 8, 8);
        uint32_t nloop = (uint32_t)(lo & 0x7FFF), eop = (uint32_t)(lo >> 15) & 1, flg = (uint32_t)(lo >> 58) & 3;
        uint32_t nreg = (uint32_t)(lo >> 60) & 15;
        if (!nreg) nreg = 16;
        uint32_t q = 0;
        if ((lo >> 16) & 1) {                      /* compact */
            uint32_t nq = nloop * nreg, nv = nq / 3;
            uint64_t l0 = lo & ~(1ull << 16);
            memcpy(p1c_scr, &l0, 8);
            memcpy(p1c_scr + 8, &hi, 8);
            p1c.adc = t + 16;
            p1c.v = t + 16 + P1C_PAD(nv);
            p1c.nq = nq;
            p1c.x2 = ((hi >> 8) & 15) == 5;
            p1c.on = 1;
            p1c.exp = 0;
            p1k_took = 0;
            if (__builtin_expect(ff12_p1cbulk & 1, 0) && !g->active && !GJT_REC() && p1b_kick(lo, hi, nv))
                p1k_took = 1, p1k_sx = p1b.sx;     /* (--p1cbulk 1) */
            else if (g->active || GJT_REC() || !gif_fast_tris(p1c_scr, &q)) {
                p1c_need();
                for (uint32_t k = 0; k <= nq; k++) gif_qword(1, p1c_scr + 16 * k);
                p1k_took = 0;
            }
            if (__builtin_expect(ff12_p1cbulk & 3, 0)) { p1b.ok = p1k_took; p1b.lo = lo; p1b.hi = hi; p1b.sx = p1k_sx; }
            if (cen) { p1k_tag(cfirst, ccross, cntags, lo, hi, 1, p1k_took, nv); cfirst = 0; }
            p1c.on = 0;
            off += 16 + P1C_PAD(nv) + P1C_PAD(24 * nv);
            static uint64_t said;
            if (hle_frame >= said + 600) {
                said = hle_frame;
                LOG("RING2 f%llu: tags compact %llu (expanded again %llu), vertices %llu, packets %llu, bytes %llu -> %llu "
                    "(%.1f %%)\n", (unsigned long long)hle_frame, (unsigned long long)gs_p1c_st[0],
                    (unsigned long long)gs_p1c_st[1], (unsigned long long)gs_p1c_st[2], (unsigned long long)gs_p1c_st[4],
                    (unsigned long long)gs_p1c_st[3], (unsigned long long)gs_p1c_st[5],
                    gs_p1c_st[3] ? 100.0 * (double)gs_p1c_st[5] / (double)gs_p1c_st[3] : 0.0);
            }
        } else {
            uint32_t data = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
            if (g->active || GJT_REC() || !gif_fast_tris(t, &q)) {
                if (gjt_cur && !g->active && flg < 2) {   /* (--gifjt: the tag, then its data in one loop) */
                    gif_qword(1, t);
                    for (uint32_t k = 1; k <= data && g->active;) k += gjt_run(1, g, t + 16 * k, data + 1 - k);
                } else
                    for (uint32_t k = 0; k <= data; k++) gif_qword(1, t + 16 * k);
            }
            if (cen) { p1k_tag(cfirst, ccross, cntags, lo, hi, 0, 0, 0); cfirst = 0; }
            off += 16 * (1 + data);
        }
        if (eop) break;
    }
    if (cen) p1k_report();
    if (__builtin_expect(ff12_p1cbulk & 3, 0)) {   /* (--p1cbulk: its counts every 600 frames) */
        static uint64_t said;
        if (hle_frame >= said + 600) {
            said = hle_frame;
            uint64_t v[6];
            ff12_gpu_pk_stats(v);
            LOG("P1CBULK f%llu: runs with the kept key %llu, refused %llu; check: compared %llu, MISMATCHES %llu (must be 0), "
                "refused %llu\n", (unsigned long long)hle_frame, (unsigned long long)v[0], (unsigned long long)v[1],
                (unsigned long long)v[2], (unsigned long long)v[3], (unsigned long long)v[4]);
        }
    }
}

/* debug: one 32-bit frame buffer page (FBP in 2048-word units, width fbw * 64) as RGB, h lines */
void gs_page_rgb(uint8_t *rgb, uint32_t page, uint32_t fbw, int h)
{
    for (int y = 0; y < h; y++)
        for (int x = 0; x < (int)fbw * 64; x++) {
            uint32_t c = rd_pix(CT32, page * 32, fbw, x, y);
            uint8_t *o = rgb + 3 * (y * (int)fbw * 64 + x);
            o[0] = (uint8_t)c; o[1] = (uint8_t)(c >> 8); o[2] = (uint8_t)(c >> 16);
        }
}

/* ------------------------------------------------------------------ local -> host (TRXDIR 1)
   sceGsExecStoreImage (pack_main.c ff12_gs_storeimage): the rectangle of BITBLTBUF's source buffer (SBP / SBW / SPSM)
   at TRXPOS (SSAX, SSAY), TRXREG wide and high, in the order a host transfer of that format carries it (rows of w
   pixels; 32 bits a pixel for CT32 / Z32, 24 packed for CT24 / Z24, 16 for the 16-bit formats, a byte for T8 / T8H,
   two pixels a byte (the first in the low nibble) for the 4-bit ones). Called on the GS side, in order with the GS
   work queued before it: pending uploads there go in, render-target pages drawn by the GPU are read back (the GPU's
   queued draws flushed first: rt_readback). Returns the bytes written (0: nothing - an empty or too large rectangle). */
uint64_t gs_store_stats[4];                        /* calls, bytes, pixels, calls refused */
GsStoreSplit gs_store_split;
size_t gs_store_image(uint64_t bb, uint64_t pos, uint64_t rg, uint8_t *dst, size_t cap)
{
    GS_UI_SETTLE();
    GsStoreSplit *sp = &gs_store_split;
    uint64_t t0 = ff12_split_now(), t1, t2;
    sp->need = sp->gpu = sp->pack = 0;
    sp->rb_flush = sp->rb_up = sp->rb_read1 = sp->rb_read = sp->rb_swz = 0;
    sp->rb_pages = sp->rb_calls = 0;
    if (!gs_mem) gs_init();
    ff12_gs_ev++;                                  /* (B2: GS-side work) */
    int spsm = (int)((bb >> 24) & 63);
    uint32_t sbp = (uint32_t)(bb & 0x3FFF), sbw = (uint32_t)((bb >> 16) & 63);
    int sx = (int)(pos & 2047), sy = (int)((pos >> 16) & 2047), w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
    int bits = psm_bits(spsm);
    size_t n = ((size_t)w * (size_t)h * (size_t)bits + 7) / 8;
    gs_store_stats[0]++;
#ifndef HLE_VITA
    {
        extern void ff12_gpu_sct_note(const char *);
        char nb[96];
        snprintf(nb, sizeof nb, "store image sbp %04x sbw %u spsm %d at %d,%d %dx%d", (unsigned)sbp, (unsigned)sbw, spsm,
                 sx, sy, w, h);
        ff12_gpu_sct_note(nb);
    }
#endif
    if (!w || !h || n > cap) { gs_store_stats[3]++; return 0; }
    {
        PZ_SCOPE(gstrx);
        gs_need_why = 4;                           /* (counted with the copies' reads) */
        gs_mem_need(sbp, sbw, spsm, sx, sy, w, h);
        gs_need_why = 0;
    }
    t1 = ff12_split_now();
    sp->need = t1 - t0;
    if (ff12_gpu_on) {
        extern void ff12_gpu_why(const char *);
        uint64_t rb0[5];
        uint32_t pg0 = ff12_rb_pages, nc0 = ff12_rb_calls;
        memcpy(rb0, ff12_rb_ns, sizeof rb0);
        ff12_gpu_why("store image");
        ff12_gpu_flush();                          /* the queued batch first: a draw there may make the target the
                                                      read needs (the menu's 2:1 copy of the frame into a new target
                                                      just before the capture: menufx, 2026-10-26) */
        if (gs_dofchk > 0) gs_dofchk_rect(2, "store image", sbp, sbw, spsm, sx, sy, w, h);   /* (--dofrt check) */
        ff12_gpu_mem_read(sbp, sbw, spsm, sx, sy, w, h);
        ff12_gpu_why("?");
        sp->rb_flush = ff12_rb_ns[0] - rb0[0]; sp->rb_up = ff12_rb_ns[1] - rb0[1];
        sp->rb_read1 = ff12_rb_ns[2] - rb0[2]; sp->rb_read = ff12_rb_ns[3] - rb0[3]; sp->rb_swz = ff12_rb_ns[4] - rb0[4];
        sp->rb_pages = ff12_rb_pages - pg0; sp->rb_calls = ff12_rb_calls - nc0;
    }
    t2 = ff12_split_now();
    sp->gpu = t2 - t1;
    uint8_t *o = dst;
    if (spsm == CT32 || spsm == CT24 || spsm == Z32 || spsm == Z24) {
        /* the 32-bit layouts: one block address per run of 8 pixels of a row (rd_pix's address, the same words) */
        int nb = bits / 8, xend = sx + w;
        for (int yy = 0; yy < h; yy++) {
            int y = sy + yy;
            const uint8_t *col = ct32[y & 7];
            uint32_t rowp = (uint32_t)(y >> 5) * sbw, rowb = (uint32_t)((y >> 3) & 3);
            for (int x = sx; x < xend;) {
                int xe = (x | 7) + 1;
                if (xe > xend) xe = xend;
                uint32_t base = (sbp + (rowp + (uint32_t)(x >> 6)) * 32 + bt32[rowb][(x >> 3) & 7]) * 64;
                if (!(x & 7) && xe - x == 8) {     /* a whole run: the block row's 8 words */
                    const uint32_t *blk = gs_mem + W20(base);
                    if (nb == 4)
                        for (int k = 0; k < 8; k++, o += 4) {
                            uint32_t v = blk[col[k]];
                            o[0] = (uint8_t)v; o[1] = (uint8_t)(v >> 8); o[2] = (uint8_t)(v >> 16); o[3] = (uint8_t)(v >> 24);
                        }
                    else {                         /* 8 pixels' 24 bytes as 6 little-endian words */
                        uint32_t v0 = blk[col[0]], v1 = blk[col[1]], v2 = blk[col[2]], v3 = blk[col[3]];
                        uint32_t v4 = blk[col[4]], v5 = blk[col[5]], v6 = blk[col[6]], v7 = blk[col[7]];
                        uint32_t wd[6] = {(v0 & 0xFFFFFFu) | v1 << 24, (v1 >> 8 & 0xFFFFu) | v2 << 16,
                                          (v2 >> 16 & 0xFFu) | v3 << 8, (v4 & 0xFFFFFFu) | v5 << 24,
                                          (v5 >> 8 & 0xFFFFu) | v6 << 16, (v6 >> 16 & 0xFFu) | v7 << 8};
                        memcpy(o, wd, 24);         /* (host and Vita are little-endian) */
                        o += 24;
                    }
                    x = xe;
                } else if (nb == 4)
                    for (; x < xe; x++, o += 4) {
                        uint32_t v = gs_mem[W20(base + col[x & 7])];
                        o[0] = (uint8_t)v; o[1] = (uint8_t)(v >> 8); o[2] = (uint8_t)(v >> 16); o[3] = (uint8_t)(v >> 24);
                    }
                else
                    for (; x < xe; x++, o += 3) {
                        uint32_t v = gs_mem[W20(base + col[x & 7])];
                        o[0] = (uint8_t)v; o[1] = (uint8_t)(v >> 8); o[2] = (uint8_t)(v >> 16);
                    }
            }
        }
    } else if (bits == 4) {
        size_t k = 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++, k++) {
                uint32_t v = rd_pix(spsm, sbp, sbw, sx + x, sy + y) & 15;
                if (k & 1) o[k >> 1] = (uint8_t)(o[k >> 1] | (v << 4));
                else o[k >> 1] = (uint8_t)v;
            }
    } else {
        int nb = bits / 8;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                uint32_t v = rd_pix(spsm, sbp, sbw, sx + x, sy + y);
                for (int b = 0; b < nb; b++) *o++ = (uint8_t)(v >> (8 * b));
            }
    }
    gs_store_stats[1] += n;
    gs_store_stats[2] += (uint64_t)w * (uint64_t)h;
    sp->pack = ff12_split_now() - t2;
    return n;
}

#ifndef HLE_VITA
static void gjt_do(const GjtJob *j)                /* (--gifjt 2: the walk the job names) */
{
    if (j->kind == 0) gif_walk(j->path, j->g, j->data, j->n);
    else if (j->kind == 1) path1_walk(j->data, j->qw);
    else path1_kick_c(j->data, j->n);
}
#endif
