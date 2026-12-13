/* ff12_vif1.c - VIF1 and VU1 of the pack's renderer boundary: the VIF1 command stream (from hle_pack_gfx) unpacks
 * into VU1 data memory, uploads micro programs and starts them; a started program runs as its port-time
 * translation (work/patch/ff12_vu1.c: micro_gen --vu 1 units, each keyed by its entries and the uploaded code it
 * needs - address, size, hash of the bytes - whatever else micro memory holds; see vu1_find) or, for an entry no
 * unit matches, is captured to vu1img_<hash>.bin (+ vu1_entries.txt, + vu1_uploads.txt: the MPG uploads live in that
 * image) in the run directory for the next port step (tools/ff12_vu1_build.py), and skipped. DIRECT data goes to the
 * GS model (PATH2), XGKICK to PATH1. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef CLOCK_THREAD_CPUTIME_ID                     /* (Vita: no thread clock; the debug profiles time by the wall) */
#define CLOCK_THREAD_CPUTIME_ID CLOCK_MONOTONIC
#endif
#include <stddef.h>
#include "hle.h"
#include "ff12_defaults.h"
#include "ff12_fxp.h"
#include "ff12_hot.h"
#include "hle_prof.h"
#include "ff12_gs.h"
#include "ff12_intake.h"
#include "ff12_v1p.h"
#include "ff12_gsp.h"
#include "ff12_v1f.h"
#include "ff12_cobs.h"
#include "ff12_cenv.h"
#include "ff12_nenv.h"
#include "ff12_cchar3.h"
#include "ff12_loudfb.h"

extern int ff12_split_on, ff12_split_src;          /* debug: FF12_VIF1SPLIT (pack_main.c) */
extern uint64_t ff12_split_mscal[2], ff12_split_unpack_qw[2];

/* generated (work/patch/ff12_vu1.c): the units' requirements (micro memory holds `size` bytes at `addr` whose
   hash64w is `hash`), the units (their requirements are ff12_vu1_unit_reqs[req0 .. req0 + nreq)) and the index
   entry -> unit, sorted by entry, the most specific unit (most bytes required) first */
typedef struct { uint16_t addr, size; uint64_t hash; } Ff12Vu1Req;
typedef struct { int (*run)(R5900Ctx *c, uint32_t addr); uint64_t id; uint16_t req0, nreq; } Ff12Vu1Unit;
typedef struct { uint16_t entry, unit; } Ff12Vu1Ent;
extern const Ff12Vu1Req ff12_vu1_reqs[] __attribute__((weak));
extern const uint16_t ff12_vu1_unit_reqs[] __attribute__((weak));
extern const Ff12Vu1Unit ff12_vu1_units[] __attribute__((weak));
extern const Ff12Vu1Ent ff12_vu1_ents[] __attribute__((weak));
extern const unsigned ff12_vu1_nents __attribute__((weak)), ff12_vu1_nreqs __attribute__((weak));

static R5900Ctx vu1;                               /* VU1 registers (its .vu0 member) */
static uint8_t *micro, *data;                      /* VU1 micro (16 KB) and data (16 KB) memory */
uint8_t *rt_vu1_micro_mem(void) { return micro; }      /* (host debug: ff12_nfx.c FF12_NFXDUMP) */
static uint64_t img_hash;
static int img_dirty = 1;
uint64_t ff12_vu1_stats[8];                        /* MSCAL, translated runs, skipped, XGKICK, UNPACK qw, MPG,
                                                      runaways, most back-edges in one call */

/* VIF1 registers */
static uint32_t cl = 1, wl = 1, mode, mask, row[4], col[4], base, ofst, tops, top, itops, itop, dbf;

static uint32_t *fifo;
static size_t fifo_n, fifo_cap;
extern uint32_t ff12_vif1_mgen;                    /* (--nchar 3: ff12_vif1_nc_*) */

static int cap_kick3c;                             /* debug (FF12_VU1CAP): this call kicked a PRIM 0x3c packet */
/* debug: FF12_KICKPROF=<first frame>:<frames>: per VU1 program (image hash, MSCAL address) the calls, XGKICKs, GIF
   quadwords, primitives' vertices (NLOOP of PRE packed tags) and the PRIM types, logged once at the window's end */
static uint32_t kp_addr;                           /* the MSCAL address of the call in progress */
static uint64_t kp_unit;                           /* (--uifam3) the translated unit of that call (its id: the program's identity), 0 none */

#ifndef HLE_VITA
#include "ff12_prod.h"

/* host debug FF12_UIT=<from frame>:<frames> (uinat 2026-11-15): the UI stage's VIF1 commands and its expanders' GIF
   packets, decoded (work/uinat/UINAT.md) */
static long long uit_from = -2, uit_n;
static int uit_on(void)
{
    if (uit_from == -2) {
        const char *e = getenv("FF12_UIT");
        uit_from = e ? atoll(e) : -1;
        uit_n = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 1;
    }
    return uit_from >= 0 && (long long)hle_frame >= uit_from && (long long)hle_frame < uit_from + uit_n && FF12_PROD_V == PR_UI;
}
static void uit_gif(const char *what, const uint8_t *base, uint32_t qw, uint32_t wrap, uint32_t maxq)
{
    uint32_t q = qw, end = qw + maxq;
    for (int pk = 0; pk < 256 && q < end; pk++) {
        uint64_t t[2];
        memcpy(t, base + 16 * (wrap ? (q & wrap) : q), 16);
        q++;
        uint32_t nloop = (uint32_t)(t[0] & 0x7FFF), eop = (uint32_t)(t[0] >> 15) & 1, pre = (uint32_t)(t[0] >> 46) & 1;
        uint32_t prim = (uint32_t)(t[0] >> 47) & 0x7FF, flg = (uint32_t)(t[0] >> 58) & 3, nreg = (uint32_t)(t[0] >> 60) & 15;
        if (!nreg) nreg = 16;
        LOG("UIT  %s tag nloop %u eop %u pre %u prim %03x flg %u nreg %u regs %016llx\n", what, nloop, eop, pre, prim, flg,
            nreg, (unsigned long long)t[1]);
        if (flg == 0) {
            for (uint32_t l = 0; l < nloop; l++) {
                char line[1200]; int o = 0;
                for (uint32_t r = 0; r < nreg; r++) {
                    uint32_t w[4];
                    memcpy(w, base + 16 * (wrap ? (q & wrap) : q), 16);
                    q++;
                    uint32_t reg = (uint32_t)(t[1] >> (4 * r)) & 15;
                    if (o > 1100) continue;
                    if (reg == 14) o += snprintf(line + o, sizeof line - o, " AD[%02x]=%08x%08x", w[2] & 0xFF, w[1], w[0]);
                    else o += snprintf(line + o, sizeof line - o, " r%x=%08x,%08x,%08x,%08x", reg, w[0], w[1], w[2], w[3]);
                }
                if (l < 64) LOG("UIT   %s\n", line);
            }
        } else {
            uint32_t d = flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
            if (flg == 2) { const uint32_t *w = (const uint32_t *)(base + 16 * (wrap ? (q & wrap) : q));
                LOG("UIT   image %u qw: %08x %08x %08x %08x\n", d, w[0], w[1], w[2], w[3]); }
            q += d;
        }
        if (eop) break;
    }
}
#else
#define uit_on() 0
#define uit_gif(a, b, c, d, e) ((void)0)
#endif
typedef struct { uint64_t img; uint32_t addr; uint64_t calls, kicks, qw, verts, prims[8], ns, nat; } Kp;   /* ns, nat: b4diag */
static Kp kp[64];
static int nkp, kp_state = -1;
static long long kp_from, kp_n;
static Kp *kp_cur(void)
{
    if (kp_state < 0) {
        extern const char *ff12_kickprof_arg;     /* (--kickprof: the Vita has no environment) */
        const char *e = getenv("FF12_KICKPROF");
        if (!e) e = ff12_kickprof_arg;
        kp_state = e != NULL;
        if (e) { kp_from = atoll(e); const char *c = strchr(e, ':'); kp_n = c ? atoll(c + 1) : 600; }
    }
    if (kp_state != 1 || (long long)hle_frame < kp_from) return NULL;
    if ((long long)hle_frame >= kp_from + kp_n) {
        kp_state = 2;                              /* the table, the most quadwords first */
        for (int i = 0; i < nkp; i++)
            for (int j = i + 1; j < nkp; j++) if (kp[j].qw > kp[i].qw) { Kp t = kp[i]; kp[i] = kp[j]; kp[j] = t; }
        for (int i = 0; i < nkp; i++)
            LOG("KICKPROF %016llx@%x: calls %llu native %llu us %llu kicks %llu qw %llu verts %llu; prim types pt/ln/ls/tri/strip/fan/spr: "
                "%llu %llu %llu %llu %llu %llu %llu\n", (unsigned long long)kp[i].img, kp[i].addr,
                (unsigned long long)kp[i].calls, (unsigned long long)kp[i].nat, (unsigned long long)(kp[i].ns / 1000),
                (unsigned long long)kp[i].kicks, (unsigned long long)kp[i].qw,
                (unsigned long long)kp[i].verts, (unsigned long long)kp[i].prims[0], (unsigned long long)kp[i].prims[1],
                (unsigned long long)kp[i].prims[2], (unsigned long long)kp[i].prims[3], (unsigned long long)kp[i].prims[4],
                (unsigned long long)kp[i].prims[5], (unsigned long long)kp[i].prims[6]);
        return NULL;
    }
    for (int i = 0; i < nkp; i++) if (kp[i].img == img_hash && kp[i].addr == kp_addr) return &kp[i];
    if (nkp == 64) return NULL;
    memset(&kp[nkp], 0, sizeof kp[nkp]);
    kp[nkp].img = img_hash; kp[nkp].addr = kp_addr;
    return &kp[nkp++];
}
static void kp_kick(uint32_t qw)
{
    Kp *k = kp_cur();
    if (!k) return;
    k->kicks++;
    for (int guard = 0, n = 0; guard < 1024 && n < 1024; guard++) {
        uint64_t t;
        memcpy(&t, data + 16 * ((qw + n) & 0x3FF), 8);
        uint32_t nloop = (uint32_t)(t & 0x7FFF), eop = (uint32_t)(t >> 15) & 1, pre = (uint32_t)(t >> 46) & 1;
        uint32_t flg = (uint32_t)(t >> 58) & 3, nreg = (uint32_t)(t >> 60) & 15, prim = (uint32_t)(t >> 47) & 7;
        if (!nreg) nreg = 16;
        uint32_t d = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
        if (flg == 0 && pre) { k->verts += nloop; k->prims[prim]++; }
        n += 1 + d;
        k->qw += 1 + d;
        if (eop) break;
    }
}
void (*ff12_vu1_kick_hook)(uint32_t qw);           /* set: kicks recorded there instead of sent (FF12_NATIVE6E8=check) */
static int v1rec_cur;                              /* (--v1rec: this translated call's kicks go to E4 records) */
int ff12_v1rec_kick(const uint8_t *data, uint32_t qw);
void ff12_v1rec_end(void);
int ff12_v1rec_unit(uint64_t unit);
extern int ff12_gfuse;                             /* (--gfuse, ff12_gpu.c / ff12_gfuse.c) */
int ff12_gfu_kick(const uint8_t *d, uint32_t qw);
void ff12_gfu_end(void);
static int gfu_call;                               /* (--gfuse 1: a translated call is running - natives' kicks are not held) */
int ff12_vifjt = -1;                               /* --vifjt N (R2, batch 1 lane C; switch block in ff12_gs.c) */
int ff12_vif1_ui_kick;                             /* the kick being handed on is a UI expander's (--uinative) */
int ff12_vif1_hud;                                 /* ... and of the battle HUD's sheets (--hudcut: ff12_ui.c) */
extern int ff12_hudcut;
int ff12_hud_prog(uint64_t img, uint32_t addr);
static int vif_hud;                                /* (--hudcut) the call in progress is H's */
static uint64_t hud_st[2];                         /* (--hudcut) H's calls, kicks */
uint64_t ff12_fxp_kicks[8];                       /* (--fxp: VU1 kicks by class, the census) */
FF12_HOT void rt_vu1_xgkick(R5900Ctx *c, uint32_t qw)
{
    (void)c;
    if (ff12_vu1_kick_hook) { ff12_vu1_kick_hook(qw); return; }
    ff12_vu1_stats[3]++;
    if (__builtin_expect(ff12_fxp_v, 0)) ff12_fxp_kicks[ff12_fxp_v & 7]++;   /* (--fxp census) */
    COBS(ff12_cobs_xgkick(data, qw));              /* (host FF12_COBS: the packet, with its builder) */
    if (kp_state) kp_kick(qw);
#ifndef HLE_VITA
    { extern void ff12_ui_dump(uint64_t img, uint32_t entry, const uint8_t *data, uint32_t qw);
      ff12_ui_dump(img_hash, kp_addr, data, qw); }   /* (host debug FF12_UIDUMP) */
    { int ff12_uin_check_kick(const uint8_t *vu, uint32_t qw, uint32_t entry); ff12_uin_check_kick(data, qw, kp_addr); }   /* (FF12_UINAT_CHECK) */
#endif
    {
        const uint32_t *t = (const uint32_t *)(data + 16 * (qw & 0x3FF));
        if (((t[1] >> 14) & 1) && ((t[1] >> 15) & 0x7FF) == 0x3c) cap_kick3c = 1;
    }
    {   /* debug: FF12_KICKDBG=<program hash>: the first kicks of a raster window whose PRIM is 0x3c, raw */
        static uint64_t dbg_prog;
        static int dbg_init, dbg_n;
        if (!dbg_init) { const char *e = getenv("FF12_KICKDBG"); dbg_prog = e ? strtoull(e, 0, 16) : 0; dbg_init = 1; }
        extern int gs_raster;
        const uint32_t *t = (const uint32_t *)(data + 16 * (qw & 0x3FF));
        if (dbg_prog && img_hash == dbg_prog && gs_raster && dbg_n < 3 && ((t[1] >> 14) & 1) && ((t[1] >> 15) & 0x7FF) == 0x3c) {
            dbg_n++;
            LOG("KICKDBG qw %03x, ITOP %03x TOP %03x VI:", qw, itop, top);
            for (int k = 0; k < 16; k++) LOG(" %x", c->vu0.vi[k]);
            LOG("\n");
            for (int k = 0; k < 14; k++) {
                const uint32_t *w = (const uint32_t *)(data + 16 * ((qw + k) & 0x3FF));
                LOG("KICKDBG  +%02d %08x %08x %08x %08x  (%g %g %g %g)\n", k, w[0], w[1], w[2], w[3], (double)*(const float *)&w[0],
                    (double)*(const float *)&w[1], (double)*(const float *)&w[2], (double)*(const float *)&w[3]);
            }
        }
    }
    extern void ff12_native_kick(const uint8_t *data, uint32_t qw);
    extern void ff12_native2_kick(const uint8_t *data, uint32_t qw);
    extern void ff12_native6e8_kick(const uint8_t *data, uint32_t qw);
    ff12_native_kick(data, qw);                    /* FF12_NATIVE=check */
    { extern void ff12_nfx_kick(const uint8_t *data, uint32_t qw); ff12_nfx_kick(data, qw); }   /* FF12_NFX=check */
    ff12_native2_kick(data, qw);                   /* FF12_NATIVE2=check */
    ff12_native6e8_kick(data, qw);                 /* FF12_NATIVE6E8=check */
    PZ_SCOPE(path1);                               /* the GS's intake of the packet (apart from the VU1 code) */
    V1P_SCOPE(V1P_PATH1);
    if (v1rec_cur && ff12_v1rec_kick(data, qw)) return;   /* (--v1rec: the packet in an E4 record) */
    {   /* --uinative: the UI expander family's kicks are marked for the GS side (ff12_ui.c) */
        static uint64_t ui_img = ~0ull;
        static int ui_fam;
        if (img_hash != ui_img) { extern int ff12_ui_family(uint64_t img); ui_img = img_hash; ui_fam = ff12_ui_family(img_hash) != 0; }
        extern int ff12_uifam3;
        if (!ui_fam && ff12_uifam3 > 0) { extern int ff12_ui_family_unit(uint64_t unit, uint64_t img, uint32_t entry);
                                          ff12_vif1_ui_kick = ff12_ui_family_unit(kp_unit, img_hash, kp_addr); }
        else ff12_vif1_ui_kick = ui_fam;
    }
    hud_st[1] += (uint64_t)vif_hud;
    if (vif_hud && ff12_hudcut == 6) { ff12_vif1_ui_kick = 0; return; }   /* (--hudcut 6: no record) */
    ff12_vif1_hud = vif_hud;
#ifndef HLE_VITA
    if (uit_on()) { LOG("UIT xgkick qw %03x entry %x img %016llx\n", qw, kp_addr, (unsigned long long)img_hash); uit_gif("K", data, qw, 0x3FF, 1024); }
#endif
    if (__builtin_expect(gfu_call, 0)) {           /* --gfuse 1 (lane GFUSE): pass-1 / pass-2 twins of translated calls fused (ff12_gfuse.c) */
        if (ff12_vif1_ui_kick || vif_hud) ff12_gfu_end();
        else if (ff12_gfu_kick(data, qw)) { ff12_vif1_ui_kick = 0; ff12_vif1_hud = 0; return; }
    }
    ff12_to_path1(data, qw);
    ff12_vif1_ui_kick = 0;
    ff12_vif1_hud = 0;
}

static void vu1_init(void)
{
    uint8_t *vumem = rt_vu0_mem - 0x4000;          /* the core's VU memory, 0x11000000 */
    micro = vumem + 0x8000;
    data = vumem + 0xC000;
    rt_vu1_mem = data;
    gs_init();
}

static uint64_t fnv(const uint8_t *p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t k = 0; k < n; k++) h = (h ^ p[k]) * 0x100000001B3ull;
    return h;
}

/* the image hash after MPG uploads, remembered: (the hash before, then each upload's address and data hash) -> the
   hash after (FF12 swaps the same programs in and out; the 16 KB are hashed once per new combination) */
static uint64_t mpg_chain;
static int mpg_chain_ok;
static struct { uint64_t key, hash; } mpg_memo[1024];
static uint64_t hash64w(const uint8_t *p, size_t n)  /* the memo key's data hash: 8 bytes a step (MPG data is in 8s) */
{
    uint64_t h = 0xCBF29CE484222325ull, v;
    size_t k = 0;
    for (; k + 8 <= n; k += 8) { memcpy(&v, p + k, 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; }
    for (; k < n; k++) h = (h ^ p[k]) * 0x100000001B3ull;
    return h;
}
/* --vif1cut 2 (ff12_cchar3.h): the uploads micro memory holds, each named by its chunk (serial, offset) */
static struct { uint32_t a, nb, ser, off; } mpgn[32];
static int mpgn_n;
static int mpgn_same(uint32_t a, uint32_t nb, uint32_t ser, uint32_t off)
{
    for (int k = 0; k < mpgn_n; k++)
        if (mpgn[k].a == a && mpgn[k].nb == nb && mpgn[k].ser == ser && mpgn[k].off == off) return 1;
    return 0;
}
static void mpgn_set(uint32_t a, uint32_t nb, uint32_t ser, uint32_t off)   /* [a, a + nb) now holds these bytes */
{
    for (int k = 0; k < mpgn_n; k++)
        if (mpgn[k].a < a + nb && a < mpgn[k].a + mpgn[k].nb) mpgn[k--] = mpgn[--mpgn_n];   /* (overwritten) */
    if (!ser) return;
    if (mpgn_n == 32) mpgn[0] = mpgn[--mpgn_n];
    mpgn[mpgn_n].a = a; mpgn[mpgn_n].nb = nb; mpgn[mpgn_n].ser = ser; mpgn[mpgn_n].off = off;
    mpgn_n++;
}
FF12_HOT static void mpg_note(uint32_t a, const void *d, uint32_t nb, int contiguous)
{
    if (!img_dirty) { mpg_chain = img_hash; mpg_chain_ok = 1; }
    if (!contiguous) mpg_chain_ok = 0;
    if (mpg_chain_ok) mpg_chain = (mpg_chain ^ hash64w(d, nb) ^ ((uint64_t)a << 32 | nb)) * 0x100000001B3ull + 0x9E3779B97F4A7C15ull;
    img_dirty = 1;
}
static uint64_t rh_st[3];                          /* (host stats) image rehashes: memo hits, misses, chain broken */
#ifndef HLE_VITA
#define RH_ST(k) (rh_st[k]++)
#else
#define RH_ST(k) ((void)0)
#endif
FF12_HOT static void img_rehash(void)
{
    if (!img_dirty) return;
    uint32_t slot = (uint32_t)(mpg_chain >> 54);
    if (mpg_chain_ok && mpg_memo[slot].key == mpg_chain && mpg_memo[slot].hash) { img_hash = mpg_memo[slot].hash; RH_ST(0); }
    else {
        RH_ST(mpg_chain_ok ? 1 : 2);
        img_hash = fnv(micro, 16384);
        if (mpg_chain_ok) { mpg_memo[slot].key = mpg_chain; mpg_memo[slot].hash = img_hash; }
    }
    img_dirty = 0;
    mpg_chain_ok = 0;
}

/* --v1uskip <unit hex>[@<entry hex>][,...] (lane B16V, DEBUG bound, wrong picture): the calls of those translated
   units (at that entry, or any) are not run - no VU1 work, no XGKICKs */
int ff12_btldrop;                                  /* (--btldrop, pack_main.c pack_gfx) */
static uint64_t v1uskip_u[8];
static int v1uskip_from[8], v1uskip_n;
static uint64_t v1uskip_cnt;
void ff12_v1uskip_parse(const char *e)
{
    while (e && *e && v1uskip_n < 8) {
        unsigned long long u; unsigned a; int n = 0;
        if (sscanf(e, "%llx%n", &u, &n) != 1) break;
        v1uskip_u[v1uskip_n] = u; v1uskip_from[v1uskip_n] = -1;
        if (e[n] == '@' && sscanf(e + n + 1, "%x", &a) == 1) v1uskip_from[v1uskip_n] = (int)a;
        LOG("--v1uskip: unit %016llx entry %d skipped (DEBUG bound)\n", u, v1uskip_from[v1uskip_n]);
        v1uskip_n++;
        e = strchr(e, ',');
        if (e) e++;
    }
}
uint64_t ff12_v1uskip_count(void) { return v1uskip_cnt; }

/* the translation of an entry on the current micro memory: the first unit of that entry (most specific first) whose
   requirements micro memory holds. Memoised by (image hash, entry) - the image hash names the whole of micro memory,
   so a memo entry stays true for good - and each requirement's result by the image it was checked on: an MSCAL
   costs a hash-table probe; a new (image, entry) hashes the required ranges once. */
static struct { uint64_t img; uint32_t addr; const Ff12Vu1Unit *u; } vu1_memo[1024];
static uint64_t *req_img;                          /* per requirement: the image hash it was last checked on ... */
static uint8_t *req_ok;                            /* ... and the result */
FF12_HOT static const Ff12Vu1Unit *vu1_find(uint32_t addr)
{
    if (&ff12_vu1_nents == NULL) {                 /* no generated table linked: said once, loudly */
        static int said;
        if (!said++)
            LOG("VU1: WARNING no translated-program table (work/patch/ff12_vu1.c from another ff12_vu1_build.py?): "
                "every VU1 program is skipped\n");
        return NULL;
    }
    unsigned s = (unsigned)((img_hash ^ (img_hash >> 31) ^ addr * 0x9E3779B1u) & 1023);
    if (vu1_memo[s].img == img_hash && vu1_memo[s].addr == addr + 1) return vu1_memo[s].u;
    if (!req_img) {
        req_img = calloc(ff12_vu1_nreqs + 1, sizeof *req_img);
        req_ok = calloc(ff12_vu1_nreqs + 1, 1);
    }
    unsigned lo = 0, hi = ff12_vu1_nents;          /* the first index entry of addr */
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (ff12_vu1_ents[mid].entry < addr) lo = mid + 1; else hi = mid;
    }
    const Ff12Vu1Unit *found = NULL;
    for (; lo < ff12_vu1_nents && ff12_vu1_ents[lo].entry == addr && !found; lo++) {
        const Ff12Vu1Unit *u = &ff12_vu1_units[ff12_vu1_ents[lo].unit];
        int ok = 1;
        for (unsigned k = 0; k < u->nreq && ok; k++) {
            unsigned r = ff12_vu1_unit_reqs[u->req0 + k];
            if (req_img[r] != img_hash || !req_ok[r]) {   /* req_ok: 0 not checked on this image, 1 no, 2 yes */
                const Ff12Vu1Req *q = &ff12_vu1_reqs[r];
                req_img[r] = img_hash;
                req_ok[r] = q->addr + q->size <= 16384 && hash64w(micro + q->addr, q->size) == q->hash ? 2 : 1;
            }
            ok = req_ok[r] == 2;
        }
        if (ok) found = u;
    }
    vu1_memo[s].img = img_hash;
    vu1_memo[s].addr = addr + 1;
    vu1_memo[s].u = found;
    return found;
}

/* the MPG uploads live in micro memory (an overlapping upload clips the older ones), written with a captured image
   (vu1_uploads.txt): the pieces tools/ff12_vu1_build.py keys that capture's translation by. An MPG only logs its range
   (mpg_log: the last 64); the live table is worked out from the log when an image is captured (older uploads are not
   in it: the build tool then finds them as ELF packets) */
static struct { uint16_t a, n; } mpg_ring[64], live[32];
static uint32_t mpg_ring_n;
static int nlive;
static inline void mpg_log(uint32_t a, uint32_t n)
{
    mpg_ring[mpg_ring_n & 63].a = (uint16_t)a;
    mpg_ring[mpg_ring_n++ & 63].n = (uint16_t)n;
}
static void live_note(uint32_t a, uint32_t n)
{
    uint32_t e = a + n;
    for (int i = 0; i < nlive; i++) {
        uint32_t la = live[i].a, le = la + live[i].n;
        if (le <= a || la >= e) continue;
        if (la == a && le == e) return;            /* the same upload again */
        if (la < a && le > e && nlive < 32) {      /* split: the part after the new one is a piece of its own */
            live[nlive].a = (uint16_t)e;
            live[nlive++].n = (uint16_t)(le - e);
        }
        if (la < a) live[i].n = (uint16_t)(a - la);
        else if (le > e) { live[i].a = (uint16_t)e; live[i].n = (uint16_t)(le - e); }
        else { live[i--] = live[--nlive]; }        /* covered: removed */
    }
    if (nlive == 32) { live[0] = live[--nlive]; } /* full: one goes (a capture then keys by ELF packets) */
    live[nlive].a = (uint16_t)a;
    live[nlive++].n = (uint16_t)n;
}

/* debug (FF12_VU1PROF): a program's run, timed (with the GS work its XGKICKs do), by unit and entry */
static int vu1_prof_run(const Ff12Vu1Unit *p, uint32_t addr, const struct timespec *t0)
{
    static struct { uint64_t hash; uint32_t addr; uint64_t ns, n; } tab[64];
    static uint64_t last;
    int r = p->run(&vu1, addr);
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    uint64_t ns = (uint64_t)(t1.tv_sec - t0->tv_sec) * 1000000000ull + (uint64_t)(t1.tv_nsec - t0->tv_nsec);
    int k = 0;
    while (k < 64 && tab[k].n && !(tab[k].hash == p->id && tab[k].addr == addr)) k++;
    if (k < 64) { tab[k].hash = p->id; tab[k].addr = addr; tab[k].ns += ns; tab[k].n++; }
    if (hle_frame >= last + 600) {
        last = hle_frame;
        LOG("VU1PROF f%llu:", (unsigned long long)hle_frame);
        for (int j = 0; j < 8; j++) {
            int b = -1;
            for (int i = 0; i < 64; i++) if (tab[i].n && (b < 0 || tab[i].ns > tab[b].ns)) b = i;
            if (b < 0) break;
            LOG(" %016llx@%x %.0f ms/%llu", (unsigned long long)tab[b].hash, tab[b].addr, tab[b].ns / 1e6,
                (unsigned long long)tab[b].n);
            tab[b].ns = 0;
            tab[b].n = 0;
        }
        LOG("\n");
        memset(tab, 0, sizeof tab);
    }
    return r;
}

FF12_HOT static void native_kick(uint32_t qw)
{
    COBS(ff12_cobs_natk = 1);                      /* (host FF12_COBS: the P event's "native" mark) */
    rt_vu1_xgkick(&vu1, qw);
    COBS(ff12_cobs_natk = 0);
}

/* a translated program's result: 0 ended, 3 ended at a JR to a target with no translation (logged), 2 ended by
   the translator's runaway guard (more backward jumps in one call than its limit: the program would have looped
   forever, e.g. on VU memory a skipped program left unprepared) - logged (the first 20, then every power of two)
   and counted, the frame goes on; 1 = entry not translated. Every
   call's count of backward jumps feeds the maximum (stats[7]); debug FF12_VU1BK=1 logs each image / entry's new
   maximum (the measure of the legitimate counts). */
static uint64_t vu1_bk_sum, vu1_bk_calls;          /* debug (FF12_VU1BK): back-edges and calls in all */
static int vu1_ran(int r, uint32_t addr)
{
    uint32_t n = vu1.vu_backedges;
    if (r == 3) {                                  /* a JR / JALR to a value with no translation (micro_gen, guard
                                                      on): the program ended at that jump, the frame goes on. The
                                                      translator missed a target: loud, the program and the target */
        static uint64_t nj;
        if (++nj <= 20 || !(nj & (nj - 1)))
            LOG("VU1 WARNING: JR to an untranslated target: image %016llx entry 0x%x target 0x%x (byte 0x%x), f%llu "
                "(#%llu) - the program ended there; re-make work/patch with a micro_gen that finds that target\n",
                (unsigned long long)img_hash, addr, vu1.vu0.vi[26] & 0xFFFFu, (vu1.vu0.vi[26] & 0xFFFFu) * 8,
                (unsigned long long)hle_frame, (unsigned long long)nj);
        return 1;
    }
    if (r != 0 && r != 2) return 0;
    if (n > ff12_vu1_stats[7]) ff12_vu1_stats[7] = n;
    if (r == 2) {
        uint64_t k = ++ff12_vu1_stats[6];
        if (k <= 20 || !(k & (k - 1)))
            LOG("VU1 runaway: image %016llx entry 0x%x after %u back-edges (TPC 0x%x, f%llu, runaway #%llu)\n",
                (unsigned long long)img_hash, addr, n, vu1.vu0.vi[26], (unsigned long long)hle_frame,
                (unsigned long long)k);
    }
    static int bk = -1;
    if (bk < 0) bk = getenv("FF12_VU1BK") != NULL;
    if (bk) {
        vu1_bk_sum += n;
        vu1_bk_calls++;
        static struct { uint64_t img; uint32_t addr, max; } t[1024];
        unsigned h = (unsigned)((img_hash ^ (img_hash >> 29) ^ addr * 0x9E3779B1u) & 1023), j = 0;
        while (j < 1024 && t[h].max && !(t[h].img == img_hash && t[h].addr == addr)) { h = (h + 1) & 1023; j++; }
        if (j < 1024 && n > t[h].max) {
            t[h].img = img_hash; t[h].addr = addr; t[h].max = n;
            LOG("VU1BK %016llx@%x max %u f%llu\n", (unsigned long long)img_hash, addr, n, (unsigned long long)hle_frame);
        }
    }
    return 1;
}

static int kp_last_nat;                           /* b4diag: the call just made was a native render mode */
static void mscal_body(uint32_t addr);
FF12_HOT static void mscal(uint32_t addr)                  /* b4diag: FF12_KICKPROF also times each call (native or not) */
{
    if (kp_state != 1) { mscal_body(addr); return; }
    struct timespec a, b;
    kp_last_nat = 0;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &a);
    mscal_body(addr);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &b);
    Kp *k = kp_cur();
    if (k) { k->ns += (uint64_t)(b.tv_sec - a.tv_sec) * 1000000000ull + (uint64_t)(b.tv_nsec - a.tv_nsec); k->nat += kp_last_nat; }
}
FF12_HOT static void mscal_body(uint32_t addr)
{
    PZ_SCOPE(vu1);
    V1P_SCOPE(V1P_MSCAL);                          /* (--vif1prof) */
    top = tops;
    itop = itops;
    dbf ^= 1;
    tops = base + (dbf ? ofst : 0);
    rt_vu1_top = top;
    rt_vu1_itop = itop;
    ff12_vu1_stats[0]++;
    if (ff12_split_on == 1) ff12_split_mscal[ff12_split_src]++;   /* debug: FF12_VIF1SPLIT (pack_main.c) */
    img_rehash();
    kp_addr = addr;
    if (kp_state) { Kp *k = kp_cur(); if (k) k->calls++; }
    extern int ff12_bt;
    if (ff12_hudcut > 0 || ff12_bt > 0) {          /* (--hudcut / --bt: ff12_ui.c) */
        vif_hud = ff12_hud_prog(img_hash, addr);
        hud_st[0] += (uint64_t)vif_hud;
        static uint64_t said;
        if (hle_frame / 1200 != said) {
            said = hle_frame / 1200;
            LOG("HUDCUT f%llu: --hudcut %d, H calls %llu, kicks %llu\n", (unsigned long long)hle_frame, ff12_hudcut,
                (unsigned long long)hud_st[0], (unsigned long long)hud_st[1]);
        }
        if (vif_hud && ff12_hudcut == 7) { vif_hud = 0; return; }   /* (--hudcut 7: the program not run) */
    }
    extern uint64_t ff12_cur_prog;                   /* debug: the GS counts pixels by program */
    ff12_cur_prog = img_hash;
    COBS(ff12_cobs_mscal(img_hash, addr));         /* (host FF12_COBS: the call, with its builder) */
    ff12_gsp_mscal(img_hash, addr);                /* (--gsprog: the GS work handed on from here is this program's) */
#ifndef HLE_VITA
    { extern uint32_t ff12_cur_entry; ff12_cur_entry = addr; }   /* (host debug, FF12_B1*) */
#endif
    /* debug: FF12_VU1CAP=<program hash>:<dir> saves the state before and after the first call of that program in a
       raster window that kicks a PRIM 0x3c packet (oracle input: micro.bin data_in.bin regs.bin data_out.bin meta.txt) */
    static uint64_t cap_prog;
    static char cap_dir[256];
    static int cap_init, cap_done;
    if (!cap_init) {
        const char *e = getenv("FF12_VU1CAP");
        if (e && sscanf(e, "%llx:%255s", (unsigned long long *)&cap_prog, cap_dir) != 2) cap_prog = 0;
        cap_init = 1;
    }
    extern int gs_raster;
    int capturing = cap_prog && img_hash == cap_prog && gs_raster && !cap_done;
    static uint8_t cap_data[16384];
    static R5900VU0 cap_regs;
    if (capturing) { memcpy(cap_data, data, sizeof cap_data); cap_regs = vu1.vu0; cap_kick3c = 0; }
    const Ff12Vu1Unit *lp = vu1_find(addr);        /* the translation of this entry on this micro memory */
    kp_unit = lp ? lp->id : 0;
    if (__builtin_expect(ff12_fxp, 0)) ff12_fxp_set_v(lp ? ff12_fxp_class(lp->id) : 0);   /* (--fxp: this unit's kicks) */
#ifndef HLE_VITA
    {   /* host debug FF12_UCEN=1 (lane B16V census): calls of the strip-family units per 300 frames */
        static int on = -1; static uint64_t cnt[5], b0;
        static const uint64_t uu[4] = {0x7429be93ae017716ull, 0x66fa02c6e8e24dfdull, 0xf42fc409326647a5ull, 0xcbec3854be3b506dull};
        if (on < 0) on = getenv("FF12_UCEN") != NULL;
        if (on) {
            if (hle_frame >= b0 + 300) {
                if (cnt[0] | cnt[1] | cnt[2] | cnt[3]) LOG("UCEN f%llu-%llu 7429 %llu 66fa %llu f42f %llu cbec %llu (all MSCAL %llu)\n", (unsigned long long)b0, (unsigned long long)(b0 + 300),
                    (unsigned long long)cnt[0], (unsigned long long)cnt[1], (unsigned long long)cnt[2], (unsigned long long)cnt[3], (unsigned long long)cnt[4]);
                memset(cnt, 0, sizeof cnt); b0 = hle_frame - hle_frame % 300;
            }
            cnt[4]++;
            for (int k = 0; k < 4; k++) if (lp && lp->id == uu[k]) cnt[k]++;
        }
    }
#endif
    if (__builtin_expect(v1uskip_n, 0) && lp) {   /* (--v1uskip, DEBUG bound: these units' calls not run) */
        for (int k = 0; k < v1uskip_n; k++)
            if (v1uskip_u[k] == lp->id && (v1uskip_from[k] < 0 || v1uskip_from[k] == (int)addr)) { if (!(++v1uskip_cnt & (v1uskip_cnt - 1))) LOG("--v1uskip: %llu calls skipped (f%llu)\n", (unsigned long long)v1uskip_cnt, (unsigned long long)hle_frame); return; }
    }
#ifndef HLE_VITA
    {   /* host debug FF12_V1DUMP=<img hex>@<entry hex>:<calls>[:<from frame>]: VU 0..23 and VF01..31 at those calls (water) */
        static uint64_t dimg; static uint32_t dent, dn; static long long df; static int di;
        if (!di) { const char *e = getenv("FF12_V1DUMP"); di = 1; df = 0;
            if (!e || sscanf(e, "%llx@%x:%u:%lld", (unsigned long long *)&dimg, &dent, &dn, &df) < 3) dn = 0; }
        if (dn == 0 && getenv("FF12_V1LIST") && hle_frame >= 4500) { static uint64_t sh[64]; static uint32_t sa[64]; static int sn; int k;
            for (k = 0; k < sn && !(sh[k] == (lp ? lp->id : 0) && sa[k] == addr); k++) {}
            if (k == sn && sn < 64) { sh[sn] = lp ? lp->id : 0; sa[sn++] = addr; LOG("V1LIST f%llu unit %016llx img %016llx @%x\n", (unsigned long long)hle_frame, (unsigned long long)(lp ? lp->id : 0), (unsigned long long)img_hash, addr); } }
        if (dn && ((lp && lp->id == dimg) || img_hash == dimg) && addr == dent && (long long)hle_frame >= df) {
            dn--;
            LOG("V1DUMP f%llu %016llx@%x top %u\n", (unsigned long long)hle_frame, (unsigned long long)img_hash, addr, top);
            for (int q = 0; q < 64; q += (q == 23 ? 21 : 1)) { const uint32_t *w = (const uint32_t *)(data + 16 * q); float f[4]; memcpy(f, w, 16);
                LOG("V1DUMP  VU %2d: %08x %08x %08x %08x | %g %g %g %g\n", q, w[0], w[1], w[2], w[3], f[0], f[1], f[2], f[3]); }
            for (int r = 1; r < 32; r++) { float f[4]; memcpy(f, &vu1.vu0.vf[r], 16);
                LOG("V1DUMP  VF%02d: %g %g %g %g\n", r, f[0], f[1], f[2], f[3]); }
            for (int q = 0; q < 8; q++) { const uint32_t *w = (const uint32_t *)(data + 16 * (top + q)); LOG("V1DUMP  T+%d: %08x %08x %08x %08x\n", q, w[0], w[1], w[2], w[3]); }
        }
    }
#endif

    extern int ff12_native_pre(const R5900VU0 *r, const uint8_t *micro, const uint8_t *data, uint64_t img,
                               uint32_t addr, uint32_t top);
    extern void ff12_native_post(const uint8_t *data);
    int nchk = ff12_native_pre(&vu1.vu0, micro, data, img_hash, addr, top);   /* FF12_NATIVE=check */
    extern int ff12_native2_pre(const R5900VU0 *r, const uint8_t *micro, const uint8_t *data, uint64_t img, uint32_t addr);
    extern void ff12_native2_post(const R5900VU0 *r, const uint8_t *data);
    extern int ff12_native2_run(R5900VU0 *r, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr,
                                void (*kick)(uint32_t qw));
    int n2chk = ff12_native2_pre(&vu1.vu0, micro, data, img_hash, addr);      /* FF12_NATIVE2=check */
    extern int ff12_native6e8_pre(R5900Ctx *c, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr,
                                  uint32_t top, int (*prog)(R5900Ctx *, uint32_t));
    extern void ff12_native6e8_post(const R5900VU0 *r, const uint8_t *data);
    extern int ff12_native6e8_run(R5900Ctx *c, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr,
                                  uint32_t top, void (*kick)(uint32_t qw), int (*prog)(R5900Ctx *, uint32_t));
    int n6chk = ff12_native6e8_pre(&vu1, micro, data, img_hash, addr, top, lp ? lp->run : NULL);   /* FF12_NATIVE6E8=check */
    extern int ff12_native_run(R5900VU0 *r, const uint8_t *micro, uint8_t *data, uint64_t img, uint32_t addr,
                               uint32_t top, void (*kick)(uint32_t qw));
    V1P_PROG(img_hash, addr);                      /* (--vif1prof: the program's slot from here) */
    int nat;
    {
        PZ_SCOPE(native);
        extern int ff12_nfx_run(R5900Ctx *c, uint64_t unit, uint64_t img, uint32_t addr, uint8_t *data, void (*kick)(uint32_t qw));
        v1rec_cur = lp && ff12_v1rec_unit(lp->id);   /* (--v1rec: a native run's kicks too) */
        gfu_call = (ff12_gfuse & 1) && !(ff12_gfuse & 8);   /* (--gfuse: natives' kicks too; 8: translated calls only) */
        extern int ff12_v1bench_call(R5900Ctx *c, uint64_t unit, int (*run)(R5900Ctx *, uint32_t), uint32_t addr, uint8_t *data,
                                     void (*kick)(uint32_t qw));
        nat = lp && ff12_v1bench_call(&vu1, lp->id, lp->run, addr, data, native_kick);   /* (--v1bench: debug timing) */
        if (!nat) nat = lp && ff12_nfx_run(&vu1, lp->id, img_hash, addr, data, native_kick);   /* --nfx: by the translated unit */
        if (v1rec_cur && nat) { v1rec_cur = 0; ff12_v1rec_end(); }
        if (!nat) nat = ff12_native_run(&vu1.vu0, micro, data, img_hash, addr, top, native_kick);
        if (!nat) nat = ff12_native2_run(&vu1.vu0, micro, data, img_hash, addr, native_kick);   /* --native2 */
        if (!nat) nat = ff12_native6e8_run(&vu1, micro, data, img_hash, addr, top, native_kick, lp ? lp->run : NULL);
    }
    if (gfu_call) { gfu_call = 0; ff12_gfu_end(); }   /* (--gfuse: a held kick at the native call's end) */
    if (nat) {                                     /* a native render mode (FF12_NATIVE) */
        ff12_vu1_stats[1]++;
        kp_last_nat = 1;                           /* b4diag */
        if (ff12_gsp_on) ff12_gsp_prog_native(ff12_gsp_last);
        if (ff12_v1p_act) ff12_v1p_prog_native();
        return;
    }
    { void ff12_nchar_vif_translated(void); ff12_nchar_vif_translated(); }
#ifndef HLE_VITA
    { void ff12_ncut_dbg_tr(uint64_t); static int on = -1; if (on < 0) on = getenv("FF12_NCUTDBG") != NULL; if (on) ff12_ncut_dbg_tr(img_hash); }
#endif   /* (--nchartex: this model's draws need GS memory) */
    static int vprof = -1;                         /* debug: FF12_VU1PROF: time by program (every 600 frames) */
    if (vprof < 0) { extern int ff12_vu1prof_opt; vprof = ff12_vu1prof_opt || getenv("FF12_VU1PROF") != NULL; }
    struct timespec vt0;
    if (vprof) clock_gettime(CLOCK_MONOTONIC, &vt0);
    /* test: FF12_VU1SKIP=<image hash>:<entry>[,...] runs those entries as if they were not translated (skipped), to
       reproduce a program started on VU memory a skipped one left unprepared (the runaway guard's host test) */
    static uint64_t skip_img[8];
    static uint32_t skip_addr[8];
    static int nskip = -1;
    if (nskip < 0) {
        nskip = 0;
        const char *e = getenv("FF12_VU1SKIP");
        while (e && nskip < 8) {
            unsigned long long h; unsigned a;
            if (sscanf(e, "%llx:%x", &h, &a) != 2) break;
            skip_img[nskip] = h; skip_addr[nskip++] = a;
            e = strchr(e, ',');
            if (e) e++;
        }
    }
    int skip = 0;
    for (int k = 0; k < nskip; k++) if (skip_img[k] == img_hash && skip_addr[k] == addr) skip = 1;
    if (v1rec_cur && skip) { v1rec_cur = 0; ff12_v1rec_end(); }   /* (v1rec_cur: set above for this unit) */
    gfu_call = (ff12_gfuse & 1) && lp && !skip;
    if (lp && !skip)
        for (const Ff12Vu1Unit *p = lp; p == lp; p++)
            if (vu1_ran(vprof ? vu1_prof_run(p, addr, &vt0) : p->run(&vu1, addr), addr)) {
                if (gfu_call) { gfu_call = 0; ff12_gfu_end(); }   /* (--gfuse: a held pass-1 kick at the call's end) */
                if (v1rec_cur) { v1rec_cur = 0; ff12_v1rec_end(); }
                ff12_vu1_stats[1]++;
                if (nchk) ff12_native_post(data);
                if (n2chk) ff12_native2_post(&vu1.vu0, data);
                if (n6chk) ff12_native6e8_post(&vu1.vu0, data);
                { extern void ff12_nfx_post(R5900Ctx *c); ff12_nfx_post(&vu1); }   /* FF12_NFX=check */
                if (capturing && cap_kick3c) {
                    char path[400];
                    const struct { const char *n; const void *p; size_t len; } fl[] = {
                        {"micro.bin", micro, 16384}, {"data_in.bin", cap_data, 16384}, {"regs.bin", &cap_regs, sizeof cap_regs},
                        {"data_out.bin", data, 16384}, {"regs_out.bin", &vu1.vu0, sizeof vu1.vu0}};
                    for (unsigned k = 0; k < sizeof fl / sizeof fl[0]; k++) {
                        snprintf(path, sizeof path, "%s/%s", cap_dir, fl[k].n);
                        FILE *f = fopen(path, "wb");
                        if (f) { fwrite(fl[k].p, 1, fl[k].len, f); fclose(f); }
                    }
                    snprintf(path, sizeof path, "%s/meta.txt", cap_dir);
                    FILE *f = fopen(path, "w");
                    if (f) { fprintf(f, "entry %u\ntop %u\nitop %u\nregs_size %u\n", addr, top, itop, (unsigned)sizeof cap_regs); fclose(f); }
                    LOG("VU1 capture of %016llx entry 0x%x -> %s\n", (unsigned long long)img_hash, addr, cap_dir);
                    cap_done = 1;
                }
                return;
            }
    if (gfu_call) { gfu_call = 0; ff12_gfu_end(); }
    if (v1rec_cur) { v1rec_cur = 0; ff12_v1rec_end(); }
    ff12_vu1_stats[2]++;
    static uint64_t seen[256][2];
    static int nseen;
    for (int k = 0; k < nseen; k++)
        if (seen[k][0] == img_hash && seen[k][1] == addr) return;
    if (nseen < 256) {
        seen[nseen][0] = img_hash;
        seen[nseen++][1] = addr;
        char name[64];
        snprintf(name, sizeof name, "vu1img_%016llx.bin", (unsigned long long)img_hash);
        int saved = hle_plat_write_file(name, micro, 16384) == 0;
        static FILE *ents;
        if (!ents) ents = fopen("vu1_entries.txt", "a");
        if (ents) { fprintf(ents, "%016llx 0x%x\n", (unsigned long long)img_hash, addr); fflush(ents); }
        static FILE *ups;                          /* the live uploads of the image (the pieces of its translation) */
        if (!ups) ups = fopen("vu1_uploads.txt", "a");
        if (ups) {
            fprintf(ups, "%016llx", (unsigned long long)img_hash);
            nlive = 0;
            for (uint32_t k = mpg_ring_n > 64 ? mpg_ring_n - 64 : 0; k < mpg_ring_n; k++)
                live_note(mpg_ring[k & 63].a, mpg_ring[k & 63].n);
            for (int k = 0; k < nlive; k++) fprintf(ups, " %x:%x", live[k].a, live[k].n);
            fprintf(ups, "\n");
            fflush(ups);
        }
        LOG("VU1 image %016llx entry 0x%x not translated -> %s: %s\n", (unsigned long long)img_hash, addr, name,
            saved ? "saved" : "NOT saved");
    }
}

/* ------------------------------------------------------------------ --cenv (ff12_cenv.h): a plain env mesh's DRAW */
int ff12_native_m1_vs_ok(const R5900VU0 *r, const uint8_t *micro, uint64_t img, uint32_t addr);
int ff12_native_m1_degenerate(const R5900VU0 *r, const float pick[3][4], uint32_t n);
void ff12_native_m1_uniforms(const R5900VU0 *r, BeNative *u);
void ff12_to_native_m1(uint64_t prim, const void *u, const void *v, int nv);
void ff12_cenv_chk_begin(uint32_t qwc);
void ff12_cenv_chk_push(uint64_t prim, const BeNative *u, const VtxN *v, int nv);
extern int ff12_b2_live;
void ff12_vif1_data(const uint8_t *p, uint32_t nwords);
/* the state the mesh's VIF codes leave (STCYCL; per MSCNT the TOP / TOPS / DBF bookkeeping; run_vs's VI01) */
typedef struct { uint32_t cl, wl, top, tops, itop, dbf, vi1, tpc; } CenvSt;
static CenvSt cenv_pred;
static void cenv_after(const CenvMesh *m, CenvSt *s)
{
    s->cl = m->cl; s->wl = m->wl;
    for (uint32_t k = 0; k < m->nb; k++) {
        s->top = s->tops;
        s->itop = itops;
        s->dbf ^= 1;
        s->tops = base + (s->dbf ? ofst : 0);
    }
    s->vi1 = 0x114;                                /* (ff12_native.c M1_LOOP_A: run_vs sets it for every batch) */
}
static void cenv_replay(const CenvRec *r)          /* the mesh's VIF codes run as before (from EE memory) */
{
    if (r->pad && !(r->pad & CENV_NTEX_CHECK)) ff12_cenv_cnt[CC_NTEX_LOST]++;   /* (--cenvn: its upload was cut) */
    extern ptrdiff_t ff12_gfx_src_delta;
    ptrdiff_t was = ff12_gfx_src_delta;
    ff12_gfx_src_delta = 0;
    extern uint32_t ff12_tg_rseq;                  /* (--texgen: EE memory read now, on this thread: no stamp) */
    uint32_t tgr = ff12_tg_rseq;
    ff12_tg_rseq = 0;
    if (ff12_v1mem) ff12_v1mem_b[1] += 16u * r->qwc;   /* (debug --v1mem) */
    ff12_vif1_data(hle_ram + (r->addr & 0x1FFFFFF0u), 4 * r->qwc);
    ff12_tg_rseq = tgr;
    ff12_gfx_src_delta = was;
}
FF12_HOT void ff12_vif1_cenv(const CenvRec *r)
{
    V1P_SCOPE(V1P_CENV);                           /* (--vif1prof) */
    if (r->kind == CR_NENV) { ff12_nenv_vif((const NenvHdr *)r); return; }   /* (--nenv) */
    if (r->kind != CR_DRAW) { ff12_cenv_vif(r); return; }
    if (!micro) vu1_init();
    int chk = ff12_cenv_mode() == 2;
    const CenvMesh *m = ff12_cenv_mesh(r->id);
    ff12_cenv_cnt[CC_DRAW]++;
    if (!m || m->addr != r->addr || m->qwc != r->qwc) { ff12_cenv_cnt[CC_NOMESH]++; FF12_PINK_NOW(); if (!chk) cenv_replay(r); return; }
    img_rehash();
    uint32_t addr = vu1.vu0.vi[26] * 8u;           /* where each MSCNT starts the program (TPC) */
    if (fifo_n) { ff12_cenv_cnt[CC_FB_MODE]++; FF12_PINK_NOW(); if (!chk) cenv_replay(r); return; }   /* (an unfinished command: never) */
    if (mode) { ff12_cenv_cnt[CC_FB_MODE]++; FF12_PINK_NOW(); if (!chk) cenv_replay(r); return; }
    if (!ff12_native_m1_vs_ok(&vu1.vu0, micro, img_hash, addr)) { ff12_cenv_cnt[CC_FB_NATIVE]++; FF12_PINK_NOW(); if (!chk) cenv_replay(r); return; }
    BeNative u;
    ff12_native_m1_uniforms(&vu1.vu0, &u);
    if (ff12_nenv_chk_n) ff12_nenv_chk_draw(r, &u);   /* (--nenv 2) */
    /* the batches drawn (runs of them) and what they add up to */
    CenvRef ref[CENV_MAX_BATCH];
    int nref = 0;
    uint32_t nv = 0, ni = 0, ndeg = 0;
    uint64_t prim0 = 0, primN = 0;
    float ext[4] = {1e30f, -1e30f, 1e30f, -1e30f};
    static uint8_t drawn[CENV_MAX_BATCH];
    for (uint32_t k = 0; k < m->nb; k++) {
        const CenvBatch *b = &m->b[k];
        drawn[k] = !ff12_native_m1_degenerate(&vu1.vu0, b->pick, b->nv);
        if (!drawn[k]) { ndeg++; continue; }
        if (nref && ref[nref - 1].b0 + ref[nref - 1].nb == k) ref[nref - 1].nb++;
        else { ref[nref].id = (uint16_t)r->id; ref[nref].b0 = (uint16_t)k; ref[nref].nb = 1; ref[nref].pad = 0; nref++; }
        nv += b->nv;
        ni += b->ni;
        if (!prim0) prim0 = m->s[b->s0].prim | (1ull << 32);
        primN = m->s[b->s0 + b->ns - 1].prim;
        if (b->ext[0] < ext[0]) ext[0] = b->ext[0];
        if (b->ext[1] > ext[1]) ext[1] = b->ext[1];
        if (b->ext[2] < ext[2]) ext[2] = b->ext[2];
        if (b->ext[3] > ext[3]) ext[3] = b->ext[3];
    }
    prim0 &= 0x7FF;
    ff12_cenv_cnt[CC_BATCH] += m->nb;
    ff12_cenv_cnt[CC_DEGEN] += ndeg;
    if (chk) {                                     /* --cenv 2: predicted; the REF's own codes follow */
        ff12_cenv_chk_begin(r->qwc);
        for (uint32_t k = 0; k < m->nb; k++) {
            if (!drawn[k]) continue;
            const CenvBatch *b = &m->b[k];
            uint32_t v0 = b->v0;
            for (uint32_t s = b->s0; s < (uint32_t)b->s0 + b->ns; s++) {
                ff12_cenv_chk_push(m->s[s].prim, &u, m->v + v0, m->s[s].nloop);
                v0 += m->s[s].nloop;
            }
        }
        cenv_pred.cl = cl; cenv_pred.wl = wl; cenv_pred.top = top; cenv_pred.tops = tops; cenv_pred.itop = itop;
        cenv_pred.dbf = dbf; cenv_pred.vi1 = vu1.vu0.vi[1]; cenv_pred.tpc = vu1.vu0.vi[26];
        cenv_after(m, &cenv_pred);
        return;
    }
    {   /* the VIF / VU1 state the MSCNTs leave */
        CenvSt s = {cl, wl, top, tops, itop, dbf, vu1.vu0.vi[1], vu1.vu0.vi[26]};
        cenv_after(m, &s);
        cl = s.cl; wl = s.wl; top = s.top; tops = s.tops; itop = s.itop; dbf = s.dbf; vu1.vu0.vi[1] = s.vi1;
        rt_vu1_top = top;
        rt_vu1_itop = itop;
        ff12_vu1_stats[0] += m->nb;
        ff12_vu1_stats[1] += m->nb;
        extern uint64_t ff12_cur_prog;
        ff12_cur_prog = img_hash;
        ff12_gsp_mscal(img_hash, addr);            /* (--gsprog: the draws are f66ab@118's, as the batches' would be) */
        if (ff12_gsp_on) ff12_gsp_prog_native(ff12_gsp_last);
    }
    if (!nref) return;
    if (ff12_b2_live) {
        if ((ff12_b2_prmodecont() & 1) && !(m->flags & CF_ATTR_SAME)) { ff12_cenv_cnt[CC_FB_ATTR]++; FF12_PINK_NOW(); }
        else if (ff12_b2_cenv(&u, ref, nref, nv, ni, prim0, primN, ext, r->pad)) {
            ff12_cenv_cnt[CC_ITEMS_B2]++;
            if (r->pad) ff12_cenv_cnt[CC_NTEX_B2]++;
            return;
        }
        else { ff12_cenv_cnt[CC_FB_B2]++; FF12_PINK_NOW(); }
    }
    ff12_cenv_cnt[CC_ITEMS_STRIP]++;               /* strip by strip, as run_vs hands them on */
    if (!m->v) { void ff12_cenv_novert(void); ff12_cenv_novert(); return; }   /* (the Vita keeps no vertices here) */
    if (r->pad && !(r->pad & CENV_NTEX_CHECK)) ff12_cenv_cnt[CC_NTEX_LOST]++;   /* (--cenvn: its upload was cut) */
    for (uint32_t k = 0; k < m->nb; k++) {
        if (!drawn[k]) continue;
        const CenvBatch *b = &m->b[k];
        uint32_t v0 = b->v0;
        for (uint32_t s = b->s0; s < (uint32_t)b->s0 + b->ns; s++) {
            ff12_to_native_m1(m->s[s].prim, &u, m->v + v0, m->s[s].nloop);
            v0 += m->s[s].nloop;
        }
    }
}
/* --cenv 2: the mesh's own codes have run - the state they left against the prediction */
void ff12_vif1_cenv_chk_end(void)
{
    CenvSt a = {cl, wl, top, tops, itop, dbf, vu1.vu0.vi[1], vu1.vu0.vi[26]};
    if (!memcmp(&a, &cenv_pred, sizeof a)) return;
    static unsigned n;
    ff12_cenv_cnt[CC_CHK_STATE_BAD]++;
    if (n++ < 10)
        LOG("CENV check f%llu: VIF / VU state after the mesh: cl %u/%u wl %u/%u top %x/%x tops %x/%x itop %x/%x dbf %u/%u "
            "vi01 %x/%x tpc %x/%x (actual/predicted)\n", (unsigned long long)hle_frame, a.cl, cenv_pred.cl, a.wl,
            cenv_pred.wl, a.top, cenv_pred.top, a.tops, cenv_pred.tops, a.itop, cenv_pred.itop, a.dbf, cenv_pred.dbf,
            a.vi1, cenv_pred.vi1, a.tpc, cenv_pred.tpc);
}

/* UNPACK: the number of 32-bit words of data for `num` vectors of this format (with the write cycle) */
static uint32_t unpack_words(uint32_t cmd, uint32_t num)
{
    uint32_t vn = (cmd >> 2) & 3, vl = cmd & 3, n = num ? num : 256;
    uint32_t bits = (vn == 3 && vl == 3) ? 16 : (32 >> vl) * (vn + 1);
    uint32_t nvec = wl <= cl ? n : cl * (n / wl) + (n % wl < cl ? n % wl : cl);
    return (nvec * bits + 31) / 32;
}

static void unpack_slow(uint32_t cmd, uint32_t num, uint32_t imm, const uint32_t *w);
static void mat0fix(uint32_t cmd, uint32_t n, uint32_t addr);
int ff12_vif1_unpk_slow;                           /* --vif1unpk 0: the old UNPACK only */
static int unpk_chk = -1;                          /* FF12_UNPACKCHK: both, compared */

#define UP_AI2 static inline __attribute__((always_inline))
/* one vector of format f (cmd & 15; not the 4-bit forms 3 / 7 / 11) from s, as the old UNPACK makes it */
UP_AI2 void up_decode(uint32_t f, uint32_t usn, const uint8_t *s, uint32_t c[4])
{
    uint32_t a;
    uint16_t h[4];
    switch (f) {
    case 0: memcpy(&a, s, 4); c[0] = c[1] = c[2] = c[3] = a; break;                         /* S-32 */
    case 1: memcpy(h, s, 2); c[0] = c[1] = c[2] = c[3] = usn ? h[0] : (uint32_t)(int32_t)(int16_t)h[0]; break;
    case 2: c[0] = c[1] = c[2] = c[3] = usn ? s[0] : (uint32_t)(int32_t)(int8_t)s[0]; break;
    case 4: memcpy(c, s, 8); c[2] = c[0]; c[3] = c[1]; break;                               /* V2-32 */
    case 5: memcpy(h, s, 4);
        for (int k = 0; k < 2; k++) c[k] = usn ? h[k] : (uint32_t)(int32_t)(int16_t)h[k];
        c[2] = c[0]; c[3] = c[1]; break;
    case 6: for (int k = 0; k < 2; k++) c[k] = usn ? s[k] : (uint32_t)(int32_t)(int8_t)s[k];
        c[2] = c[0]; c[3] = c[1]; break;
    case 8: memcpy(c, s, 12); c[3] = 0; break;                                              /* V3-32 */
    case 9: memcpy(h, s, 6);
        for (int k = 0; k < 3; k++) c[k] = usn ? h[k] : (uint32_t)(int32_t)(int16_t)h[k];
        c[3] = 0; break;
    case 10: for (int k = 0; k < 3; k++) c[k] = usn ? s[k] : (uint32_t)(int32_t)(int8_t)s[k];
        c[3] = 0; break;
    case 12: memcpy(c, s, 16); break;                                                       /* V4-32 */
    case 13: memcpy(h, s, 8);
        for (int k = 0; k < 4; k++) c[k] = usn ? h[k] : (uint32_t)(int32_t)(int16_t)h[k];
        break;
    case 14: for (int k = 0; k < 4; k++) c[k] = usn ? s[k] : (uint32_t)(int32_t)(int8_t)s[k]; break;
    default: memcpy(h, s, 2);                                                               /* V4-5 */
        c[0] = (h[0] & 31) << 3; c[1] = ((h[0] >> 5) & 31) << 3; c[2] = ((h[0] >> 10) & 31) << 3; c[3] = (h[0] >> 15) << 7;
        break;
    }
}

/* UNPACK without filling writes (WL <= CL): each vector's bytes at a fixed stride, the format decoded by one switch;
   the mask, ROW / COL and the modes as the old form applies them */
/* the loops for one format (f constant once inlined: the decode switch folds away) */
#define UP_AI static inline __attribute__((always_inline))
UP_AI uint32_t up_vb(uint32_t f) { return f == 15 ? 2 : ((f >> 2) + 1) * (4u >> (f & 3)); }
UP_AI void up_plain(uint32_t f, uint32_t usn, uint32_t addr, uint32_t n, const uint8_t *src)
{
    for (uint32_t i = 0; i < n; i++) {
        uint32_t c[4];
        up_decode(f, usn, src + up_vb(f) * i, c);
        memcpy(data + 16 * ((addr + i) & 0x3FF), c, 16);
    }
}
UP_AI void up_general(uint32_t f, uint32_t usn, uint32_t addr, uint32_t n, uint32_t m, const uint8_t *src)
{
    uint32_t c_cl = cl ? cl : 1, c_wl = wl ? wl : 1;
    uint8_t sel[4][4];                             /* per write cycle (0..3) and field: 0 data, 1 ROW, 2 COL, 3 protected */
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) sel[r][k] = (uint8_t)(m ? (mask >> (2 * (4 * r + k))) & 3 : 0);
    for (uint32_t i = 0, cyc = 0, qa = addr; i < n; i++) {
        uint32_t c[4];
        up_decode(f, usn, src + up_vb(f) * i, c);
        uint8_t *q = data + 16 * (qa & 0x3FF);
        uint32_t ri = cyc < 3 ? cyc : 3;
        for (int k = 0; k < 4; k++) {
            uint32_t sk = sel[ri][k], v;
            if (sk == 3) continue;
            if (sk == 1) v = row[k];
            else if (sk == 2) v = col[ri];
            else {
                v = c[k];
                if (mode == 1) v += row[k];
                else if (mode == 2) { v += row[k]; row[k] = v; }
            }
            memcpy(q + 4 * k, &v, 4);
        }
        if (++cyc == c_wl) { cyc = 0; qa += c_cl - c_wl + 1; } else qa++;
    }
}
#define UP_FORMATS(X) X(0) X(1) X(2) X(4) X(5) X(6) X(8) X(9) X(10) X(12) X(13) X(14) X(15)
/* --vif1fast (V1F_UNPK): up_general without MODE (the masked and the skipping write forms): per write cycle row the
   fields as three 16-byte masks made once per UNPACK - data, ROW / COL (their values), protected - so a vector is a
   decode, two ANDs and ORs and one 16-byte store (a load of the old quadword only when a field is protected); the same
   values as up_general's per-field selection with MODE 0 */
typedef uint32_t up_v4 __attribute__((vector_size(16)));
UP_AI void up_blend(uint32_t f, uint32_t usn, uint32_t addr, uint32_t n, uint32_t m, const uint8_t *src)
{
    uint32_t c_cl = cl ? cl : 1, c_wl = wl ? wl : 1;
    up_v4 dm[4], km[4], cv[4];
    uint32_t keep = 0;
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) {
            uint32_t sk = m ? (mask >> (2 * (4 * r + k))) & 3 : 0;
            dm[r][k] = sk == 0 ? ~0u : 0;
            km[r][k] = sk == 3 ? ~0u : 0;
            cv[r][k] = sk == 1 ? row[k] : sk == 2 ? col[r] : 0;
            keep |= sk == 3;
        }
    for (uint32_t i = 0, cyc = 0, qa = addr; i < n; i++) {
        uint32_t c[4];
        up_decode(f, usn, src + up_vb(f) * i, c);
        up_v4 x, o;
        memcpy(&x, c, 16);
        uint32_t ri = cyc < 3 ? cyc : 3;
        uint8_t *q = data + 16 * (qa & 0x3FF);
        o = (x & dm[ri]) | cv[ri];
        if (keep) { up_v4 old; memcpy(&old, q, 16); o = (o & ~km[ri]) | (old & km[ri]); }
        memcpy(q, &o, 16);
        if (++cyc == c_wl) { cyc = 0; qa += c_cl - c_wl + 1; } else qa++;
    }
}

/* UNPACK without filling writes (WL <= CL): each vector's bytes at a fixed stride, a loop per format (and sign
   extension); the mask, ROW / COL and the modes as the old form applies them */
FF12_HOT static void unpack_fast(uint32_t f, uint32_t usn, uint32_t addr, uint32_t n, uint32_t m, const uint8_t *src)
{
    if (!m && !mode && cl == wl) {                 /* one vector after another */
        if (f == 12 && (addr & 0x3FF) + n <= 1024) { memcpy(data + 16 * (addr & 0x3FF), src, 16 * (size_t)n); return; }
        switch (f) {
#define X(k) case k: if (usn) up_plain(k, 1, addr, n, src); else up_plain(k, 0, addr, n, src); break;
        UP_FORMATS(X)
#undef X
        }
        return;
    }
    if (!mode && ff12_v1f(V1F_UNPK)) {             /* --vif1fast: masked / skipping writes without MODE */
        switch (f) {
#define X(k) case k: if (usn) up_blend(k, 1, addr, n, m, src); else up_blend(k, 0, addr, n, m, src); break;
        UP_FORMATS(X)
#undef X
        }
        return;
    }
    switch (f) {
#define X(k) case k: if (usn) up_general(k, 1, addr, n, m, src); else up_general(k, 0, addr, n, m, src); break;
    UP_FORMATS(X)
#undef X
    }
}

static int up_dbg = -1;                           /* an UNPACK debug variable is set */
/* --vif1cut 16 (ff12_cchar3.h): a V4-32 UNPACK without mask, MODE or skipping writes copied in vif1_cmd, without
   unpack()'s checks of the debug variables (only when none is set: they are read here as unpack() reads them) */
static int up_fast = -1;
static int up_fast_init(void)
{
    if (up_dbg < 0)
        up_dbg = getenv("FF12_UPDBG") || getenv("FF12_PRIMDBG") || getenv("FF12_UNPACKHIST") || getenv("FF12_SEQTRACE") ||
                 getenv("FF12_MAT0FIX");
    if (unpk_chk < 0) unpk_chk = getenv("FF12_UNPACKCHK") != NULL;
    up_fast = (ff12_vif1cut() & VC_UNPK) && !up_dbg && !unpk_chk && !ff12_vif1_unpk_slow;
#ifndef HLE_VITA
    if (getenv("FF12_COBS") || getenv("FF12_V1STAT")) up_fast = 0;
#endif
    return up_fast;
}
FF12_HOT static void unpack(uint32_t cmd, uint32_t num, uint32_t imm, const uint32_t *w)
{
    uint32_t vn = (cmd >> 2) & 3, vl = cmd & 3, n = num ? num : 256, m = (cmd >> 4) & 1;
    uint32_t usn = (imm >> 14) & 1, addr = (imm & 0x3FF) + ((imm >> 15) & 1 ? tops : 0);
    const uint8_t *src = (const uint8_t *)w;
    uint32_t c_cl = cl ? cl : 1, c_wl = wl ? wl : 1;
    if (up_dbg < 0)                                /* any of the debug variables below (read once) */
        up_dbg = getenv("FF12_UPDBG") || getenv("FF12_PRIMDBG") || getenv("FF12_UNPACKHIST") || getenv("FF12_SEQTRACE") ||
                 getenv("FF12_MAT0FIX");
    if (ff12_split_on == 1) ff12_split_unpack_qw[ff12_split_src] += n;
    if (up_dbg) {
    {   /* debug: FF12_UPDBG=<frame>:<qw>: in that frame, the UNPACKs whose range covers VU1 qword qw (and the data) */
        static long long uf = -2;
        static uint32_t uq;
        if (uf == -2) { const char *e = getenv("FF12_UPDBG"); uf = -1; if (e) sscanf(e, "%lld:%x", &uf, &uq); }
        uint32_t span = c_wl <= c_cl ? n : c_cl * (n / c_wl) + n % c_wl;   /* rough: the qwords written */
        if (uf >= 0 && (long long)hle_frame == uf && uq >= addr && uq < addr + span + 8) {
            LOG("UPDBG f%llu: UNPACK %02x num %u addr %03x (tops %03x) cl %u wl %u m %u mode %u mask %08x usn %u; ROW %08x %08x %08x %08x; data",
                (unsigned long long)hle_frame, cmd, n, addr, tops, cl, wl, m, mode, mask, usn, row[0], row[1], row[2], row[3]);
            for (uint32_t k = 0; k < (vn == 3 && vl == 0 ? n * 4 : 16) && k < 128; k++) LOG("%s %08x", k % 4 ? "" : " |", w[k]);
            LOG("\n");
        }
    }
    {   /* debug: FF12_PRIMDBG=<program hash> also logs the UNPACKs made while that image is loaded */
        static uint64_t dbg_prog;
        static int dbg_init, dbg_n;
        if (!dbg_init) { const char *e = getenv("FF12_PRIMDBG"); dbg_prog = e ? strtoull(e, 0, 16) : 0; dbg_init = 1; }
        img_rehash();
        extern int gs_raster;
        if (ff12_seq() && addr < 0x40)
            LOG("SEQ VIF1 UNPACK %02x num %u -> %03x (cl %u wl %u m %u) first %08x %08x %08x %08x (prog %llx) src %s %08x\n", cmd,
                n, addr, cl, wl, m, w[0], w[1], w[2], w[3], (unsigned long long)img_hash,
                ((const uint8_t *)w >= hle_ram && (const uint8_t *)w < hle_ram + HLE_RAM_SIZE) ? "ram" : "other",
                (unsigned)((const uint8_t *)w - hle_ram));
        if (dbg_prog && img_hash == dbg_prog && gs_raster && cmd == 0x6c && n == 4 && addr < 0x80 && dbg_n < 40) {
            dbg_n++;
            for (int k = 0; k < 4; k++)
                LOG("UNPACKDBG mat @%03x row %d: %08x %08x %08x %08x (%g %g %g %g)\n", addr, k, w[4 * k], w[4 * k + 1],
                    w[4 * k + 2], w[4 * k + 3], (double)*(const float *)&w[4 * k], (double)*(const float *)&w[4 * k + 1],
                    (double)*(const float *)&w[4 * k + 2], (double)*(const float *)&w[4 * k + 3]);
        }
        if (dbg_prog && img_hash == dbg_prog && dbg_n < 0) {
            dbg_n++;
            LOG("UNPACKDBG cmd %02x num %u addr %03x (imm %04x usn %u flg %u tops %03x) cl %u wl %u mode %u m %u mask %08x "
                "row %08x %08x %08x %08x | data %08x %08x %08x %08x\n", cmd, n, addr, imm, usn, (imm >> 15) & 1, tops, cl,
                wl, mode, m, mask, row[0], row[1], row[2], row[3], w[0], w[1], w[2], w[3]);
        }
    }
    {   /* debug: FF12_UNPACKHIST=<from frame>: vectors by format, mask, mode, write cycle (logged every 600 frames) */
        static long long from = -2;
        static uint64_t hist[256], last;
        if (from == -2) { const char *e = getenv("FF12_UNPACKHIST"); from = e ? atoll(e) : -1; }
        if (from >= 0 && (long long)hle_frame >= from) {
            hist[(cmd & 15) | m << 4 | (mode ? 1u : 0u) << 5 | (c_wl == c_cl ? 0u : 1u) << 6 | (usn << 7)] += n;
            if (hle_frame >= last + 300) {
                last = hle_frame;
                LOG("UNPACKHIST f%llu:", (unsigned long long)hle_frame);
                for (int k = 0; k < 256; k++)
                    if (hist[k]) LOG(" [V%u-%u%s%s%s%s] %llu", (k >> 2 & 3) + 1, 32 >> (k & 3), k & 16 ? " m" : "",
                                     k & 32 ? " mode" : "", k & 64 ? " skip" : "", k & 128 ? " u" : "", (unsigned long long)hist[k]);
                LOG("\n");
                memset(hist, 0, sizeof hist);
            }
        }
    }
    }
    if (!ff12_vif1_unpk_slow && (vl != 3 || vn == 3) && c_wl <= c_cl) {
        if (unpk_chk < 0) unpk_chk = getenv("FF12_UNPACKCHK") != NULL;
        if (unpk_chk) {                            /* debug: the fast form against the old one on every call */
            static uint8_t mem0[16384], mem1[16384];
            uint32_t row0[4], row1[4];
            memcpy(mem0, data, 16384);
            memcpy(row0, row, 16);
            unpack_fast(cmd & 15, usn, addr, n, m, src);
            memcpy(mem1, data, 16384);
            memcpy(row1, row, 16);
            memcpy(data, mem0, 16384);
            memcpy(row, row0, 16);
            unpack_slow(cmd, num, imm, w);
            static uint64_t calls, bad;
            calls++;
            if (memcmp(mem1, data, 16384) || memcmp(row1, row, 16)) {
                if (bad++ < 20)
                    LOG("UNPACKCHK: differs: cmd %02x num %u addr %03x cl %u wl %u mode %u mask %08x\n", cmd, n, addr, cl, wl, mode, mask);
            }
            if (calls % 200000 == 0) LOG("UNPACKCHK: %llu calls, %llu differ\n", (unsigned long long)calls, (unsigned long long)bad);
        } else unpack_fast(cmd & 15, usn, addr, n, m, src);
    } else unpack_slow(cmd, num, imm, w);
    if (up_dbg) mat0fix(cmd, n, addr);
    ff12_vu1_stats[4] += n;
}

/* the old UNPACK (--vif1unpk 0, and the formats the fast one leaves: filling writes, the 4-bit forms) */
static void unpack_slow(uint32_t cmd, uint32_t num, uint32_t imm, const uint32_t *w)
{
    uint32_t vn = (cmd >> 2) & 3, vl = cmd & 3, n = num ? num : 256, m = (cmd >> 4) & 1;
    uint32_t usn = (imm >> 14) & 1, addr = (imm & 0x3FF) + ((imm >> 15) & 1 ? tops : 0);
    const uint8_t *src = (const uint8_t *)w;
    uint32_t bitpos = 0;
    uint32_t c_cl = cl ? cl : 1, c_wl = wl ? wl : 1;
    if (!m && !mode && c_wl == c_cl && vn == 3) {   /* the common V4 forms, one vector after another */
        if (vl == 0) {                                       /* V4-32 */
            for (uint32_t i = 0; i < n; i++) memcpy(data + 16 * ((addr + i) & 0x3FF), src + 16 * i, 16);
            return;
        }
        if (vl == 1) {                                       /* V4-16 */
            for (uint32_t i = 0; i < n; i++) {
                int16_t h[4];
                uint32_t v[4];
                memcpy(h, src + 8 * i, 8);
                for (int k = 0; k < 4; k++) v[k] = usn ? (uint16_t)h[k] : (uint32_t)(int32_t)h[k];
                memcpy(data + 16 * ((addr + i) & 0x3FF), v, 16);
            }
            return;
        }
        if (vl == 2) {                                       /* V4-8 */
            for (uint32_t i = 0; i < n; i++) {
                const uint8_t *b = src + 4 * i;
                uint32_t v[4];
                for (int k = 0; k < 4; k++) v[k] = usn ? b[k] : (uint32_t)(int32_t)(int8_t)b[k];
                memcpy(data + 16 * ((addr + i) & 0x3FF), v, 16);
            }
            return;
        }
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t cyc = i % c_wl, blk = i / c_wl;
        uint32_t qa = (addr + blk * (c_cl >= c_wl ? c_cl : c_wl) + cyc) & 0x3FF;
        int fill = c_wl > c_cl && cyc >= c_cl;                   /* filling write: no data consumed */
        uint32_t comp[4] = {0, 0, 0, 0};
        if (!fill) {
            if (vn == 3 && vl == 3) {                            /* V4-5: RGBA 5551 */
                uint16_t p;
                memcpy(&p, src + bitpos / 8, 2);
                bitpos += 16;
                comp[0] = (p & 31) << 3; comp[1] = ((p >> 5) & 31) << 3; comp[2] = ((p >> 10) & 31) << 3;
                comp[3] = (p >> 15) << 7;
            } else {
                uint32_t eb = 32 >> vl;
                for (uint32_t k = 0; k <= vn; k++) {
                    uint32_t v = 0;
                    if (eb == 32) memcpy(&v, src + bitpos / 8, 4);
                    else if (eb == 16) { uint16_t h; memcpy(&h, src + bitpos / 8, 2); v = usn ? h : (uint32_t)(int32_t)(int16_t)h; }
                    else { uint8_t b = src[bitpos / 8]; v = usn ? b : (uint32_t)(int32_t)(int8_t)b; }
                    bitpos += eb;
                    comp[k] = v;
                }
                if (vn == 0) comp[1] = comp[2] = comp[3] = comp[0];   /* V1: every field */
                else if (vn == 1) { comp[2] = comp[0]; comp[3] = comp[1]; }
            }
        }
        uint8_t *q = data + 16 * qa;
        uint32_t ri = cyc < 3 ? cyc : 3;
        for (int k = 0; k < 4; k++) {
            uint32_t sel = m ? (mask >> (2 * (4 * ri + k))) & 3 : 0;
            if (fill && !m) sel = 1;                             /* filling write without a mask: ROW (approx.) */
            uint32_t v;
            if (sel == 3) continue;                              /* write protect */
            if (sel == 1) v = row[k];
            else if (sel == 2) v = col[ri];
            else {
                v = comp[k];
                if (vn != 3 || k < vn + 1 || 1) {
                    if (mode == 1) v += row[k];
                    else if (mode == 2) { v += row[k]; row[k] = v; }
                }
            }
            memcpy(q + 4 * k, &v, 4);
        }
    }
}

static void mat0fix(uint32_t cmd, uint32_t n, uint32_t addr)
{
    {   /* experiment: FF12_MAT0FIX=<program hash>: a V4-32 block of 4 at VU 0x000 whose rows 0-2 are zero gets the
           identity there (tests whether that block is the transform that collapses the vertices) */
        static uint64_t fx;
        static int fx_init;
        if (!fx_init) { const char *e = getenv("FF12_MAT0FIX"); fx = e ? strtoull(e, 0, 16) : 0; fx_init = 1; }
        if (fx && img_hash == fx && cmd == 0x6c && n == 4 && addr == 0) {
            uint32_t *q = (uint32_t *)data;
            int zero = 1;
            for (int k = 0; k < 12; k++) if (q[k]) zero = 0;
            if (zero) for (int k = 0; k < 3; k++) q[4 * k + k] = 0x3f800000u;
        }
    }
}

/* debug (FF12_UPSRC): where the FIFO's words came from - runs of words, each with its source pointer */
static size_t seg_at[64];
static const uint8_t *seg_src[64];
static int nseg;
/* --direct0 1 (uiupload, default 0; exact): a one-quadword DIRECT holding an empty GIF tag (NLOOP 0, EOP, no PRE) while
   PATH2 is between packets is dropped on the VIF1 side - no intake scan, no hand-off, no GS-side record (golden 3
   cutscene: 250 of 838 DIRECTs a present). The GS model's state after such a tag is the state before it */
int ff12_direct0 = FF12_DEF_DIRECT0;
uint64_t ff12_direct0_n;
const uint8_t *ff12_direct_buf, *ff12_direct_src;      /* the DIRECT data in progress, and where it came from */
extern ptrdiff_t ff12_gfx_src_delta;                   /* (pack_main.c) */
static const uint8_t *fifo_src(size_t i)
{
    for (int k = nseg - 1; k >= 0; k--)
        if (i >= seg_at[k]) return seg_src[k] ? seg_src[k] + 4 * (i - seg_at[k]) : NULL;
    return NULL;
}

/* the VIF1 commands in buf[0..n) (src: where buf[0] came from in EE memory, NULL: the FIFO's own runs); the words
   used up (a command whose data has not all arrived stops it) */
static size_t cmd_need(uint32_t w)
{
    uint32_t cmd = (w >> 24) & 0x7F, num = (w >> 16) & 0xFF, imm = w & 0xFFFF;
    if (cmd == 0x20) return 2;
    if (cmd == 0x30 || cmd == 0x31) return 5;
    if (cmd == 0x4A) return 1 + 2 * (size_t)(num ? num : 256);
    if (cmd == 0x50 || cmd == 0x51) return 1 + 4 * (size_t)(imm ? imm : 65536);
    if (cmd >= 0x60) return 1 + unpack_words(cmd, num);
    return 1;
}

#ifndef HLE_VITA
/* host debug FF12_V1STAT=1: VIF1 commands by code; UNPACKs by source (a --vif1cut named payload or not) and size */
static int v1s = -1;
static uint64_t v1s_cmd[128], v1s_unp[2][2], v1s_unpn[2][5];
#endif

FF12_HOT static void vif1_cmd(uint32_t w, const uint32_t *d, const uint8_t *dsrc)
{
    uint32_t cmd = (w >> 24) & 0x7F, num = (w >> 16) & 0xFF, imm = w & 0xFFFF;
#ifndef HLE_VITA
    if (uit_on()) {
        uint32_t o = 0, ser = ff12_chunk_at((const uint8_t *)d, 4, &o);
        extern int ff12_ui_part;
        LOG("UIT f%llu p%d cmd %02x num %u imm %04x src %08x ser %u+%u img %016llx", (unsigned long long)hle_frame, ff12_ui_part, cmd, num, imm,
            dsrc ? (unsigned)(dsrc - hle_ram) : 0xFFFFFFFFu, ser, o, (unsigned long long)img_hash);
        if (cmd >= 0x60) {
            uint32_t nw = unpack_words(cmd, num);
            LOG(" UNPACK vn %u vl %u addr %03x flg %u usn %u cl %u wl %u mode %u:", (cmd >> 2) & 3, cmd & 3, imm & 0x3FF,
                (imm >> 15) & 1, (imm >> 14) & 1, cl, wl, mode);
            for (uint32_t k = 0; k < nw && k < 24; k++) LOG(" %08x", d[k]);
        }
        LOG("\n");
        if (cmd == 0x50 || cmd == 0x51) uit_gif("D", (const uint8_t *)d, 0, 0, imm ? imm : 65536);
    }
#endif
#ifndef HLE_VITA
    if (v1s < 0) { const char *e = getenv("FF12_V1STAT"); v1s = e && atoi(e); }
    if (v1s) {
        v1s_cmd[cmd]++;
        if (cmd >= 0x60) {
            uint32_t o, k = (ff12_chunk_at((const uint8_t *)d, 4, &o) >> 31) & 1, n = num ? num : 256;
            v1s_unp[k][0]++; v1s_unp[k][1] += n;
            v1s_unpn[k][n <= 1 ? 0 : n <= 4 ? 1 : n <= 16 ? 2 : n <= 64 ? 3 : 4]++;
        }
    }
#endif
    {
        switch (cmd) {
        case 0x00: break;                                        /* NOP */
        case 0x01: cl = imm & 0xFF; wl = (imm >> 8) & 0xFF; break;
        case 0x02: ofst = imm & 0x3FF; dbf = 0; tops = base; break;
        case 0x03: base = imm & 0x3FF; break;
        case 0x04: itops = imm & 0x3FF; break;
        case 0x05: mode = imm & 3; break;
        case 0x06: if (ff12_seq()) LOG("SEQ VIF1 MSKPATH3 %u\n", (imm >> 15) & 1); break;
        case 0x07: break;                                        /* MARK */
        case 0x10: case 0x11: case 0x13:                         /* FLUSHE / FLUSH / FLUSHA: synchronous here */
            if (ff12_seq()) LOG("SEQ VIF1 FLUSH%s\n", cmd == 0x13 ? "A" : cmd == 0x11 ? "" : "E");
            break;
        case 0x14: case 0x15:                                    /* MSCAL / MSCALF */
            if (ff12_seq()) LOG("SEQ VIF1 MSCAL %x\n", imm * 8u);
            mscal(imm * 8u); break;
        case 0x17: mscal(vu1.vu0.vi[26] * 8u); break;            /* MSCNT: from TPC */
        case 0x20: mask = d[0]; break;
        case 0x30: memcpy(row, d, 16); break;
        case 0x31: memcpy(col, d, 16); break;
        case 0x4A: {
            PZ_SCOPE(vifmpg);
            V1P_SCOPE(V1P_MPG);
            ff12_vif1_mgen++;                    /* (--nchar 3: micro memory written by a stream's MPG) */
            uint32_t a = (imm * 8u) & 0x3FFF, nb = 8u * (num ? num : 256);
            if (ff12_v1mem) ff12_v1mem_b[4] += nb;   /* (debug --v1mem) */
            if (a + nb <= 0x4000) {                              /* the same program again: nothing to hash */
                uint32_t coff = 0, ser = (ff12_vif1cut() & VC_MPGSER) ? ff12_chunk_at((const uint8_t *)d, nb, &coff) : 0;
                if (ser && mpgn_same(a, nb, ser, coff)) {        /* (--vif1cut 2: micro memory holds these bytes) */
                    ff12_vc_st[2]++;
                    ff12_vc_st[3] += nb;
#ifndef HLE_VITA
                    static int vck = -1;
                    if (vck < 0) { const char *e = getenv("FF12_VIF1CUT_CHECK"); vck = e && atoi(e); }
                    if (vck && memcmp(micro + a, d, nb)) ff12_vc_st[6]++;
#endif
                } else {
                    if (memcmp(micro + a, d, nb)) { memcpy(micro + a, d, nb); mpg_note(a, d, nb, 1); }
                    mpgn_set(a, nb, ser, coff);
                }
                mpg_log(a, nb);
            } else {
                mpgn_n = 0;
                for (uint32_t k = 0; k < nb; k++) micro[(a + k) & 0x3FFF] = ((const uint8_t *)d)[k];
                mpg_note(a, d, nb, 0);
                mpg_log(a, 0x4000 - a);
                mpg_log(0, a + nb - 0x4000);
            }
            ff12_vu1_stats[5]++;
            break;
        }
        case 0x50: case 0x51:
            if (ff12_seq()) LOG("SEQ VIF1 DIRECT %u qw\n", imm ? imm : 65536);
            if (ff12_direct0 > 0 && imm == 1 && ff12_intake_on() && ff12_intake_idle(2) && !(d[0] & 0x7FFF) && (d[0] & 0x8000) &&
                !(d[1] & 0x4000)) {                          /* --direct0: an empty EOP tag (no PRE) between packets: nothing */
                ff12_direct0_n++;
                break;
            }
            if (ff12_v1mem) ff12_v1mem_b[2] += 16u * (imm ? imm : 65536);   /* (debug --v1mem) */
#ifndef HLE_VITA
            {   /* host debug FF12_DIRLOG=<from frame>:<frames> (vu1fx): each DIRECT - quadwords, EE source, the first
                   GIF tag and the quadword after it */
                static long long dl_from = -2, dl_n;
                if (dl_from == -2) {
                    const char *e = getenv("FF12_DIRLOG");
                    dl_from = e ? atoll(e) : -1;
                    dl_n = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 1;
                }
                if (dl_from >= 0 && (long long)hle_frame >= dl_from && (long long)hle_frame < dl_from + dl_n) {
                    LOG("DIRLOG f%llu nq %u src %08x tag %08x%08x %08x%08x q1 %08x %08x %08x %08x\n",
                        (unsigned long long)hle_frame, imm ? imm : 65536,
                        dsrc ? (unsigned)(dsrc - hle_ram) : 0xFFFFFFFFu, d[1], d[0], d[3], d[2], d[4], d[5], d[6], d[7]);
                    uint32_t nq = imm ? imm : 65536;
                    if (nq <= 12 && !((d[1] >> 26) & 3) && (d[2] & 0xF) == 0xE && ((d[1] >> 28) & 15) == 1) {
                        char l[600]; int o = 0;             /* (PACKED A+D: the registers and their data) */
                        for (uint32_t k = 1; k < nq; k++)
                            o += snprintf(l + o, sizeof l - o, " %02x=%08x%08x", d[4 * k + 2] & 0xFF, d[4 * k + 1], d[4 * k]);
                        LOG("DIRLOG  ad%s\n", l);
                    }
                }
            }
#endif
            ff12_direct_buf = (const uint8_t *)d; ff12_direct_src = dsrc;
            ff12_to_gif(2, (const uint8_t *)d, imm ? imm : 65536);
            ff12_direct_buf = ff12_direct_src = NULL;
            break;
        default:
            if (cmd >= 0x60) {
                /* (host FF12_COBS: the UNPACK - VU address, format, EE source, data - with its builder) */
                COBS(ff12_cobs_unpack(cmd, num, (imm & 0x3FF) + ((imm >> 15) & 1 ? tops : 0), d,
                                      4 * unpack_words(cmd, num), dsrc));
                if (ff12_v1mem) ff12_v1mem_b[3] += 4u * unpack_words(cmd, num);   /* (debug --v1mem) */
                if (cmd == 0x6C && !mode && cl == wl && (up_fast > 0 || (up_fast < 0 && up_fast_init())) &&
                    ff12_split_on != 1) {          /* --vif1cut 16: V4-32 unmasked, one vector after another */
                    uint32_t n = num ? num : 256, a = ((imm & 0x3FF) + ((imm >> 15) & 1 ? tops : 0)) & 0x3FF;
                    if (a + n <= 1024) {           /* (unpack_fast's memcpy case: the same bytes) */
                        V1P_SCOPE(V1P_UNPACK);
                        const uint8_t *s = (const uint8_t *)d;
                        uint8_t *q = data + 16 * a;
                        for (uint32_t k = 0; k < n; k++) { up_v4 v; memcpy(&v, s + 16 * k, 16); memcpy(q + 16 * k, &v, 16); }
                        ff12_vu1_stats[4] += n;
                        break;
                    }
                }
                PZ_SCOPE(vifunpk); V1P_SCOPE(V1P_UNPACK); unpack(cmd, num, imm, d);
            }
            break;
        }
    }
}

/* --vif1fast (V1F_PF): the VIF1 thread's input read ahead. Its records were written by the game's core up to frames
   before (MBs: out of the caches), and the commands, UNPACK and DIRECT data are read once, in order: each command asks
   for the lines from where the last one stopped to ff12_v1f_pfdist bytes past its own data (at most PF_MAX past the
   command: a large DIRECT's IMAGE data is left to --intake's compare, which reads ahead itself). A hint only: no fault
   past the end of a buffer, nothing changes but the time. */
int ff12_v1f_pfdist = 512;                         /* --vif1pf N (bytes) */
#define PF_MAX 4096u
static const uint8_t *pf_at;                       /* the next line not asked for yet */
static int pf_dcap = -1;                           /* --vif1cut 4: a DIRECT's data asked for up to PF_DCAP bytes */
#define PF_DCAP 256u
/* the words at pos (nb bytes) of a command whose code word is w (it may be elsewhere: the FIFO) */
static inline void pf_cmdw(uint32_t w, const void *at, size_t nb)
{
    if (pf_dcap && nb > PF_DCAP && ((w >> 24) & 0x7E) == 0x50) {   /* (DIRECT / DIRECTHL: its IMAGE data are read by
                                                      --intake's compare, which reads ahead itself, or not at all - a
                                                      named upload, --vif1cut 1) */
        if (pf_dcap < 0) pf_dcap = (ff12_vif1cut() & VC_PFDIR) != 0;
        if (pf_dcap) nb = PF_DCAP;
    }
    const uint8_t *pos = (const uint8_t *)at, *lim = pos + nb + ff12_v1f_pfdist, *a = pf_at;
    if (lim > pos + PF_MAX) lim = pos + PF_MAX;
    if (a < pos || a > pos + PF_MAX) a = (const uint8_t *)((uintptr_t)pos & ~(uintptr_t)31);   /* (another buffer) */
    for (; a < lim; a += 32) __builtin_prefetch(a);
    pf_at = a;
}
static inline void pf_cmd(const uint32_t *cmd, size_t need) { pf_cmdw(cmd[0], cmd, 4 * need); }

/* --vif1cut 8: the one-word commands that only set a register or do nothing here (NOP, STCYCL, OFFSET, BASE, ITOP,
   STMOD, MSKPATH3, MARK, FLUSHE / FLUSH / FLUSHA: ~55 % of FF12's VIF1 codes) done in the parse loop, without the
   generic path's size decode and call (vif1_cmd's cases, the same register writes). Not while a debug trace or
   count wants every code (host FF12_SEQTRACE, FF12_V1STAT). */
#define TRIV_MASK 0x000B00FFu                      /* codes 0x00-0x07, 0x10, 0x11, 0x13 */
static int triv_on = -1;
static int triv_init(void)
{
    triv_on = (ff12_vif1cut() & VC_FASTCMD) != 0;
#ifndef HLE_VITA
    if (getenv("FF12_SEQTRACE") || getenv("FF12_V1STAT")) triv_on = 0;
#endif
    return triv_on;
}
static inline int vif1_triv(uint32_t w)            /* 1: done here */
{
    uint32_t cmd = (w >> 24) & 0x7F, imm = w & 0xFFFF;
    if (cmd > 0x13 || !((TRIV_MASK >> cmd) & 1)) return 0;
    switch (cmd) {
    case 0x01: cl = imm & 0xFF; wl = (imm >> 8) & 0xFF; break;
    case 0x02: ofst = imm & 0x3FF; dbf = 0; tops = base; break;
    case 0x03: base = imm & 0x3FF; break;
    case 0x04: itops = imm & 0x3FF; break;
    case 0x05: mode = imm & 3; break;
    default: break;                                /* NOP, MSKPATH3, MARK, FLUSHE / FLUSH / FLUSHA */
    }
    return 1;
}
/* --vifjt 1 (R2, batch 1 lane C; host FF12_VIFJT): the parse loop dispatches by a table of the codes - the one-word
   codes as --vif1cut 8 does them, MSCAL / MSCALF straight to mscal, UNPACK's size without cmd_need's chain of tests,
   the rest as before. The same register writes and calls in the same order. Off while a host trace or count wants
   every code through vif1_cmd (FF12_UIT..., FF12_V1STAT, FF12_SEQTRACE: as --vif1cut 8) */
static uint8_t vjt_kind[128];                      /* 0 generic, 1 one-word (TRIV_MASK), 2 MSCAL / MSCALF, 3 UNPACK */
static int vjt_on = -1;
static int vjt_init(void)
{
    extern void ff12_b1c_resolve(void);
    ff12_b1c_resolve();
    vjt_on = ff12_vifjt > 0;
#ifndef HLE_VITA
    if (getenv("FF12_SEQTRACE") || getenv("FF12_V1STAT") || uit_on()) vjt_on = 0;
#endif
    for (int c = 0; c < 128; c++)
        vjt_kind[c] = (uint8_t)(c <= 0x13 && ((TRIV_MASK >> c) & 1) ? 1 : (c == 0x14 || c == 0x15) ? 2 : c >= 0x60 ? 3 : 0);
    return vjt_on;
}
FF12_HOT static size_t vif1_exec(const uint32_t *buf, size_t n, const uint8_t *src)
{
    size_t i = 0;
    int pf = src && ff12_v1f(V1F_PF);              /* (not the FIFO: src NULL) */
    int triv = triv_on < 0 ? triv_init() : triv_on;
    if (vjt_on < 0 ? vjt_init() : vjt_on) {        /* (--vifjt) */
        while (i < n) {
            uint32_t w = buf[i], cmd = (w >> 24) & 0x7F;
            size_t need;
            switch (vjt_kind[cmd]) {
            case 1:
                if (!triv) goto gen;
                switch (cmd) {                     /* (vif1_triv's writes) */
                case 0x01: cl = w & 0xFF; wl = (w >> 8) & 0xFF; break;
                case 0x02: ofst = w & 0x3FF; dbf = 0; tops = base; break;
                case 0x03: base = w & 0x3FF; break;
                case 0x04: itops = w & 0x3FF; break;
                case 0x05: mode = w & 3; break;
                default: break;
                }
                if (pf) pf_cmd(buf + i, 1);
                i++;
                continue;
            case 2:                                /* (vif1_cmd's MSCAL / MSCALF) */
                if (pf) pf_cmd(buf + i, 1);
                if (ff12_seq()) LOG("SEQ VIF1 MSCAL %x\n", (w & 0xFFFF) * 8u);
                mscal((w & 0xFFFF) * 8u);
                i++;
                continue;
            case 3: need = 1 + unpack_words(cmd, (w >> 16) & 0xFF); break;
            default: gen: need = cmd_need(w); break;
            }
            if (i + need > n) break;
            if (pf) pf_cmd(buf + i, need);
            vif1_cmd(w, buf + i + 1, src ? src + 4 * (i + 1) : fifo_src(i + 1));
            i += need;
        }
        return i;
    }
    while (i < n) {
        if (triv && vif1_triv(buf[i])) {
            if (pf) pf_cmd(buf + i, 1);
            i++;
            continue;
        }
        size_t need = cmd_need(buf[i]);
        if (i + need > n) break;
        if (pf) pf_cmd(buf + i, need);
        vif1_cmd(buf[i], buf + i + 1, src ? src + 4 * (i + 1) : fifo_src(i + 1));
        i += need;
    }
    return i;
}

/* the VIF1 commands in the FIFO; returns when the next command's data has not arrived */
FF12_HOT static void vif1_run(void)
{
    extern uint32_t ff12_tg_rseq;                  /* (--texgen: data from the FIFO's copies are not EE data in place) */
    uint32_t tgr = ff12_tg_rseq;
    ff12_tg_rseq = 0;
    size_t i = vif1_exec(fifo, fifo_n, NULL);
    ff12_tg_rseq = tgr;
    memmove(fifo, fifo + i, (fifo_n - i) * 4);
    fifo_n -= i;
    int keep = 0;                                  /* the runs still in the FIFO, moved down by i words */
    for (int k = 0; k < nseg; k++) {
        size_t end = k + 1 < nseg ? seg_at[k + 1] : (size_t)-1;
        if (end <= i) continue;
        seg_src[keep] = seg_src[k] && seg_at[k] < i ? seg_src[k] + 4 * (i - seg_at[k]) : seg_src[k];
        seg_at[keep++] = seg_at[k] > i ? seg_at[k] - i : 0;
    }
    nseg = keep;
}

int ff12_vif1_fifo_copy;                           /* --vif1fifo 1: the old way (a transfer after an unfinished command copied
                                                      into the FIFO whole) */
FF12_HOT void ff12_vif1_data(const uint8_t *p, uint32_t nwords)
{
    PZ_SCOPE(vif1);
    V1P_SCOPE(V1P_VIF);
    if (!micro) vu1_init();
    if (fifo_n && nwords && !((uintptr_t)p & 3) && !ff12_vif1_fifo_copy) {
        /* the FIFO holds the start of one command (vif1_run leaves no more): when only its code is there (a DMA tag's
           VIF code, the data REF'd), it runs with its data where they are; else its missing words go into the FIFO */
        size_t need = cmd_need(fifo[0]);
        /* (--texmgr: where p came from in EE memory - the ring copy's address is not a key on the Vita's threads) */
        static int tmk = -1;
        if (tmk < 0) tmk = ff12_texmgr_on();
        const uint8_t *psrc = tmk ? p + ff12_gfx_src_delta : p;
        if (fifo_n == 1 && need - 1 <= nwords) {
            if (ff12_v1f(V1F_PF)) pf_cmdw(fifo[0], p, 4 * (need - 1));   /* (its data where they are) */
            vif1_cmd(fifo[0], (const uint32_t *)p, psrc);
            p += 4 * (need - 1);
            nwords -= (uint32_t)(need - 1);
            fifo_n = 0;
            nseg = 0;
        } else if (need > fifo_n) {
            size_t take = need - fifo_n < nwords ? need - fifo_n : nwords;
            if (fifo_n + take > fifo_cap) {
                fifo_cap = (fifo_n + take) * 2 + 4096;
                fifo = realloc(fifo, fifo_cap * 4);
            }
            memcpy(fifo + fifo_n, p, take * 4);
            if (nseg == 64) { memmove(seg_at, seg_at + 1, 63 * sizeof *seg_at); memmove(seg_src, seg_src + 1, 63 * sizeof *seg_src); nseg--; }
            seg_at[nseg] = fifo_n; seg_src[nseg++] = psrc;
            fifo_n += take;
            p += 4 * take;
            nwords -= (uint32_t)take;
            vif1_run();
        }
        if (!nwords) return;
    }
    if (!fifo_n && !((uintptr_t)p & 3)) {          /* nothing pending: the commands straight from the DMA data, only an
                                                      unfinished one's words into the FIFO */
        size_t used = vif1_exec((const uint32_t *)p, nwords, p + ff12_gfx_src_delta);
        p += 4 * used;
        nwords -= (uint32_t)used;
        if (!nwords) return;
    }
    if (fifo_n + nwords > fifo_cap) {
        fifo_cap = (fifo_n + nwords) * 2 + 4096;
        fifo = realloc(fifo, fifo_cap * 4);
    }
    memcpy(fifo + fifo_n, p, (size_t)nwords * 4);
    if (nseg == 64) { memmove(seg_at, seg_at + 1, 63 * sizeof *seg_at); memmove(seg_src, seg_src + 1, 63 * sizeof *seg_src); nseg--; }
    seg_at[nseg] = fifo_n; seg_src[nseg++] = p + ff12_gfx_src_delta;
    fifo_n += nwords;
    vif1_run();
}

/* --cchar3b (ff12_cchar3.h): a run of DMA items as one stream of VIF words w[0, n), made of segments (sg[k].at: the
   first word of item k; sg[k].src: where the item's words came from, its EE source - what ff12_vif1_data would get as
   p + ff12_gfx_src_delta - or NULL: the words themselves, a tag copy's). The commands run as the items one by one would
   run them, with the same data and the same source pointer per command: a command and its data's start in one item ->
   that item's source; a command at an item's last word whose data start in the next item -> that item's source when
   cross (host, or --texmgr: ff12_vif1_data's FIFO path takes p + delta then), else its words (p, the Vita's copy). An
   unfinished command at the end, or a FIFO not empty at the start, goes the items' way (ff12_vif1_data per item piece
   with its delta: exactly the calls the items would have made). */
static inline const uint8_t *seg_base(const uint32_t *w, const Ff12VSeg *sg, int k)
{
    return sg[k].src ? sg[k].src : (const uint8_t *)(w + sg[k].at);
}
FF12_HOT static void stream_items(const uint32_t *w, uint32_t from, uint32_t n, const Ff12VSeg *sg, int ns)
{
    for (int k = 0; k < ns; k++) {
        uint32_t a = sg[k].at, b = k + 1 < ns ? sg[k + 1].at : n;
        if (b <= from || a == b) continue;
        if (a < from) a = from;
        ptrdiff_t was = ff12_gfx_src_delta;
        ff12_gfx_src_delta = seg_base(w, sg, k) - (const uint8_t *)(w + sg[k].at);
        ff12_vif1_data((const uint8_t *)(w + a), b - a);
        ff12_gfx_src_delta = was;
    }
}
FF12_HOT static void vif1_stream_(const uint32_t *w, uint32_t n, const Ff12VSeg *sg, int ns, int cross);
FF12_HOT void ff12_vif1_stream(const uint32_t *w, uint32_t n, const Ff12VSeg *sg, int ns, int cross)
{
    extern uint32_t ff12_tg_rseq;                  /* (--texgen: --cchar3b's copies: no read stamp) */
    uint32_t tgr = ff12_tg_rseq;
    ff12_tg_rseq = 0;
    vif1_stream_(w, n, sg, ns, cross);
    ff12_tg_rseq = tgr;
}
static void vif1_stream_(const uint32_t *w, uint32_t n, const Ff12VSeg *sg, int ns, int cross)
{
    if (!n) return;
    if (fifo_n || !ns || sg[0].at) { stream_items(w, 0, n, sg, ns); return; }
    PZ_SCOPE(vif1);
    V1P_SCOPE(V1P_VIF);
    if (!micro) vu1_init();
    int pf = ff12_v1f(V1F_PF), k = 0;
    int triv = triv_on < 0 ? triv_init() : triv_on;
    uint32_t i = 0;
    while (i < n) {
        if (triv && vif1_triv(w[i])) {             /* (--vif1cut 8; its data: none) */
            if (pf) pf_cmd(w + i, 1);
            i++;
            continue;
        }
        size_t need = cmd_need(w[i]);
        if (i + need > n) break;
        while (k + 1 < ns && sg[k + 1].at <= i) k++;
        int kd = k;                                /* the segment of the data's first word */
        while (kd + 1 < ns && sg[kd + 1].at <= i + 1) kd++;
        const uint8_t *ds;
        if (kd == k) ds = seg_base(w, sg, k) + 4 * (size_t)(i + 1 - sg[k].at);
        else ds = (cross ? seg_base(w, sg, kd) : (const uint8_t *)(w + sg[kd].at)) + 4 * (size_t)(i + 1 - sg[kd].at);
        if (pf) pf_cmd(w + i, need);
        vif1_cmd(w[i], w + i + 1, ds);
        i += (uint32_t)need;
    }
    if (i < n) stream_items(w, i, n, sg, ns);
}

/* --nchar 3 (ff12_cchar.c, the character records): a batch's VIF codes are not run; what they would have left in the
   VIF1 / VU1 state is made here. mgen: bumped by every MPG of a stream (micro memory changed under the records' uploads) */
uint32_t ff12_vif1_mgen;
void ff12_vif1_nc_regs(uint32_t *o)            /* cl wl mask mode row[4] col[4] */
{
    o[0] = cl; o[1] = wl; o[2] = mask; o[3] = mode;
    memcpy(o + 4, row, 16); memcpy(o + 8, col, 16);
}
void ff12_vif1_nc_set(const uint32_t *s)
{
    cl = s[0]; wl = s[1]; mask = s[2]; mode = s[3];
    memcpy(row, s + 4, 16); memcpy(col, s + 8, 16);
}
/* an MSCAL's double-buffer and counter bookkeeping, the program itself made by the caller */
void ff12_vif1_nc_mscal(void)
{
    if (!micro) vu1_init();
    top = tops;
    itop = itops;
    dbf ^= 1;
    tops = base + (dbf ? ofst : 0);
    rt_vu1_top = top;
    rt_vu1_itop = itop;
    ff12_vu1_stats[0]++;
    ff12_vu1_stats[1]++;
}
void ff12_vif1_nc_kick(uint32_t qw) { native_kick(qw); }
/* an MPG of a static microcode chain (the builder's skin / strip modules) into micro memory, as vif1_cmd's 0x4A */
void ff12_vif1_nc_mpg(uint32_t a, const uint8_t *d, uint32_t nb)
{
    if (!micro) vu1_init();
    a &= 0x3FFF;
    if (a + nb > 0x4000) return;
    if (memcmp(micro + a, d, nb)) { memcpy(micro + a, d, nb); mpg_note(a, d, nb, 1); }
    mpgn_set(a, nb, 0, 0);
    ff12_vu1_stats[5]++;
}
const uint8_t *ff12_vif1_micro(void) { if (!micro) vu1_init(); return micro; }
/* a chunk's VIF codes run on a scratch copy of VU1 data memory (the registers as now; nothing else changes): only
   NOP / STCYCL / STMOD / MSKPATH3 / MARK / FLUSH* / STMASK / STROW / STCOL / UNPACK without FLG are taken. st: the
   registers they leave (ff12_vif1_nc_regs' layout). 1 = done; 0 = a code it does not take (st unchanged) */
int ff12_vif1_nc_scratch(const uint32_t *w, uint32_t n, uint8_t *scratch, uint32_t *st)
{
    if (!micro) vu1_init();
    uint32_t save[12];
    ff12_vif1_nc_regs(save);
    uint8_t *was = data;
    int ok = 1;
    data = scratch;
    for (uint32_t i = 0; i < n;) {
        uint32_t c = (w[i] >> 24) & 0x7F;
        int take = c == 0x00 || c == 0x01 || c == 0x05 || c == 0x06 || c == 0x07 || c == 0x10 || c == 0x11 || c == 0x13 ||
                   c == 0x20 || c == 0x30 || c == 0x31 || (c >= 0x60 && !((w[i] >> 15) & 1));
        if (!take) { ok = 0; break; }
        size_t need = cmd_need(w[i]);
        if (i + need > n) { ok = 0; break; }
        vif1_cmd(w[i], w + i + 1, (const uint8_t *)(w + i + 1));
        i += (uint32_t)need;
    }
    data = was;
    if (ok) ff12_vif1_nc_regs(st);
    ff12_vif1_nc_set(save);
    return ok;
}

/* --ncharskip (ff12_cchar.c): VU1 data memory, micro memory and the image hash as an MSCAL now would see them */
uint8_t *ff12_vif1_vu1data(void) { if (!micro) vu1_init(); return data; }
uint64_t ff12_vif1_img_now(const uint8_t **m) { if (!micro) vu1_init(); img_rehash(); *m = micro; return img_hash; }
/* --cchar (ff12_cchar.h): MASK and MODE, which the next UNPACKs apply */
uint32_t ff12_vif1_mask(int *m) { *m = (int)mode; return mask; }

void ff12_vif1_report(void)
{
#ifndef HLE_VITA
    if (v1s > 0) {
        LOG("V1STAT image rehash: memo hits %llu, misses %llu (16 KB hashed), chain broken %llu\n",
            (unsigned long long)rh_st[0], (unsigned long long)rh_st[1], (unsigned long long)rh_st[2]);
        char l[1200];
        int o = snprintf(l, sizeof l, "V1STAT commands:");
        for (int c = 0; c < 128; c++) if (v1s_cmd[c] && c < 0x60) o += snprintf(l + o, sizeof l - o, " %02x:%llu", c, (unsigned long long)v1s_cmd[c]);
        LOG("%s\n", l);
        for (int k = 0; k < 2; k++)
            LOG("V1STAT UNPACK %s: calls %llu vectors %llu; by vectors 1 / 2-4 / 5-16 / 17-64 / more: %llu %llu %llu %llu %llu\n",
                k ? "from named payloads" : "other", (unsigned long long)v1s_unp[k][0], (unsigned long long)v1s_unp[k][1],
                (unsigned long long)v1s_unpn[k][0], (unsigned long long)v1s_unpn[k][1], (unsigned long long)v1s_unpn[k][2],
                (unsigned long long)v1s_unpn[k][3], (unsigned long long)v1s_unpn[k][4]);
    }
#endif
    if (vu1_bk_calls)
        LOG("VU1BK: %llu back-edges in %llu translated calls\n", (unsigned long long)vu1_bk_sum,
            (unsigned long long)vu1_bk_calls);
    LOG("VU1: MSCAL %llu (translated %llu, skipped %llu, runaway %llu, back-edges max %llu), XGKICK %llu, UNPACK %llu "
        "vectors, MPG %llu; GS: %llu primitives, %llu GIF tags, %llu image bytes, %llu pixels\n",
        (unsigned long long)ff12_vu1_stats[0], (unsigned long long)ff12_vu1_stats[1],
        (unsigned long long)ff12_vu1_stats[2], (unsigned long long)ff12_vu1_stats[6],
        (unsigned long long)ff12_vu1_stats[7], (unsigned long long)ff12_vu1_stats[3],
        (unsigned long long)ff12_vu1_stats[4], (unsigned long long)ff12_vu1_stats[5],
        (unsigned long long)gs_stats[0], (unsigned long long)gs_stats[1], (unsigned long long)gs_stats[2],
        (unsigned long long)gs_stats[4]);
}

/* --uinat (ff12_uinat.c): a sprite batch made on the game thread, on this side in the original chunk's place */
void ff12_vif1_uin_mscal_at(uint32_t addr);
void ff12_vif1_uin_mscal(void) { ff12_vif1_uin_mscal_at(0xa10); }   /* MSCAL 0xa10's effects on the VIF / VU1 state (mscal_body) */
void ff12_vif1_uin_mscal_at(uint32_t addr)         /* (--uinat bit 9: 0x800 for the single sprites) */
{
    if (!micro) vu1_init();
    top = tops;
    itop = itops;
    dbf ^= 1;
    tops = base + (dbf ? ofst : 0);
    rt_vu1_top = top;
    rt_vu1_itop = itop;
    ff12_vu1_stats[0]++;
    img_rehash();
    kp_addr = addr;
    extern uint64_t ff12_cur_prog;
    ff12_cur_prog = img_hash;
    ff12_gsp_mscal(img_hash, addr);
}
void ff12_vif1_uin_kick(const uint8_t *pk, uint32_t qw)   /* the GIF packet as rt_vu1_xgkick hands it on */
{
    ff12_vu1_stats[3]++;
    PZ_SCOPE(path1);
    V1P_SCOPE(V1P_PATH1);
    static uint64_t ui_img = ~0ull;
    static int ui_fam;
    if (img_hash != ui_img) { extern int ff12_ui_family(uint64_t img); ui_img = img_hash; ui_fam = ff12_ui_family(img_hash) != 0; }
    extern int ff12_uinat(void);
    ff12_vif1_ui_kick = ui_fam || (ff12_uinat() & 32);   /* (--uinat bit 5: as a UI-family kick, --uinative's way) */
    extern int ff12_bt;
    ff12_vif1_hud = (ff12_bt > 0 || ff12_hudcut > 0) ? 1 : (ff12_uinat() & 128) ? 2 : 0;   /* (--bt / --hudcut: the plain sprites
                                                      are H's; --uinat bit 7: 2 marks them for the GPU layer) */
    ff12_to_path1(pk, qw);
    ff12_vif1_hud = 0;
    ff12_vif1_ui_kick = 0;
}
/* --uinat2 bit 0 (uinat3 S1a): a native sprite batch's record (ff12_gs.h GsUisHdr) handed on as ff12_vif1_uin_kick
   hands on its packet (the same counters and flags; ff12_to_uis instead of ff12_to_path1). ok: the kick would be a
   UI-family one (ui_kick on the GS side) */
int ff12_vif1_uis_ok(void)
{
    static uint64_t ui_img = ~0ull;
    static int ui_fam;
    if (img_hash != ui_img) { extern int ff12_ui_family(uint64_t img); ui_img = img_hash; ui_fam = ff12_ui_family(img_hash) != 0; }
    extern int ff12_uinat(void);
    return ui_fam || (ff12_uinat() & 32);
}
void ff12_to_uis(const uint8_t *rec, uint32_t nb, int hud);   /* pack_main.c */
void ff12_vif1_uis_kick(const uint8_t *rec, uint32_t nb)
{
    ff12_vu1_stats[3]++;
    PZ_SCOPE(path1);
    V1P_SCOPE(V1P_PATH1);
    extern int ff12_uinat(void);
    extern int ff12_bt;
    ff12_to_uis(rec, nb, (ff12_bt > 0 || ff12_hudcut > 0) ? 1 : (ff12_uinat() & 128) ? 2 : 0);
}
/* micro memory holds the a10 program the expander copies (micro words 0x142 .. 0x204, by hash; once per image) */
#define UIN_A10_HASH 0xed179c6a874de9d1ull         /* (the host log's "UINAT: a10 program" line: the same under every image seen) */
int ff12_vif1_a10_ok(void)
{
    if (!micro) vu1_init();
    img_rehash();
    static uint64_t seen = ~0ull;
    static int ok;
    if (img_hash != seen) {
        seen = img_hash;
        uint64_t h = fnv(micro + 0xa10, 0x1028 - 0xa10);
        ok = h == UIN_A10_HASH;
        static int said;
        if (said++ < 8) LOG("UINAT: a10 program hash %016llx under image %016llx: %s\n", (unsigned long long)h,
                            (unsigned long long)img_hash, ok ? "the expander's" : "not the expander's (VIF codes)");
    }
    return ok;
}
/* --uinat bit 9 (lane BOARD800): micro memory holds the @800 single-sprite program the expander copies - its entry
   words 0x800 .. 0x8c0 (micro 0x100 .. 0x117) by hash, and the a10 range (its vertex subroutine at 0xf10 .. 0x1018) */
#define UIN_800_HASH 0x8ffcb1aeae0ce183ull         /* (the host log's "UINAT: 800 program" line: the same under images eef70ba7, e31f12c1, c6c487a7) */
int ff12_vif1_800_ok(void)
{
    if (!ff12_vif1_a10_ok()) return 0;
    static uint64_t seen = ~0ull;
    static int ok;
    if (img_hash != seen) {
        seen = img_hash;
        uint64_t h = fnv(micro + 0x800, 0x8c0 - 0x800);
        ok = UIN_800_HASH ? h == UIN_800_HASH : 0;
        static int said;
        if (said++ < 8) LOG("UINAT: 800 program hash %016llx under image %016llx: %s\n", (unsigned long long)h,
                            (unsigned long long)img_hash, ok ? "the expander's" : "not the expander's (VIF codes)");
    }
    return ok;
}
#ifndef HLE_VITA
/* host FF12_U800_POISON=1 (lane BOARD800 proof): after a native @800 sprite, the VU1 registers the program would have
   written and its VU1 data (inputs at TOPS, outputs at TOP + 0x100) set to garbage - any later reader shows in frames */
void ff12_vif1_u800_poison(void)
{
    static int on = -1; if (on < 0) { const char *e = getenv("FF12_U800_POISON"); on = e && atoi(e); }
    if (!on) return;
    if (!micro) vu1_init();
    static const int vf[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
    for (unsigned k = 0; k < sizeof vf / sizeof vf[0]; k++) for (int l = 0; l < 4; l++) vu1.vu0.vf[vf[k]].w[l] = 0x7f3a5a5au ^ (uint32_t)(k * 77 + l);
    for (int l = 0; l < 4; l++) vu1.vu0.acc.w[l] = 0x7e123456u + (uint32_t)l;
    static const int vi[] = {1, 2, 3, 4, 5, 7, 8, 9, 10, 15};
    for (unsigned k = 0; k < sizeof vi / sizeof vi[0]; k++) vu1.vu0.vi[vi[k]] = 0x3a5u + k;
    vu1.vu0.vi[21] = 0x7f00dead; vu1.vu0.vi[22] = 0x7e00beef;   /* (I, Q) */
    const uint32_t t = top;                        /* (the program's TOP: the MSCAL already applied) */
    for (uint32_t q = 0; q < 18; q++) memset(data + 16 * ((t + q) & 0x3FF), 0x5a, 16);
    for (uint32_t q = 0; q < 20; q++) memset(data + 16 * ((t + 0x100 + q) & 0x3FF), 0xa5, 16);
}
#endif
