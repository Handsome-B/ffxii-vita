/* ff12_nenv.c - --nenv N: the environment pass drawn natively from the map object (design: ff12_nenv.h). The item
 * loop below follows fn_002694f8 (work/c_research/d_2694f8.txt; helpers work/cenv/d_*.txt): which items it draws, the
 * VU1 inputs each one leaves for the render mode 1 header (0x3438) and entry 0xf0, and the GS registers fn_002677e0
 * writes. Game-derived addresses are the engine's (ENGINE_MAP 3); nothing of the game's data is in this file. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "ff12_gpu.h"
#include "ff12_gsp.h"
#include "ff12_b2.h"
#include "ff12_nenv.h"
#include "ff12_eep.h"
#include "ff12_loudfb.h"
#include "ff12_v1p.h"
#if defined(HLE_VITA) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#define LIT_NEON 1
#endif
#ifdef HLE_VITA
#define NE(x) (ff12_eep_sub = (x))
#else                                              /* host: the parts' time (the NENV time line) */
#include <time.h>
static uint64_t ne_ns[EEP_NSUB], ne_t0;
static int ne_cur;
static uint64_t ne_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
static void ne_zone(int x) { uint64_t t = ne_now(); if (ne_cur) ne_ns[ne_cur] += t - ne_t0; ne_t0 = t; ne_cur = x; }
#define NE(x) (ff12_eep_sub = (x), ne_zone(x))
#endif
#ifdef HLE_VITA
#define NE0(x) (ff12_eep_sub = (x))
#else
#define NE0(x) (ff12_eep_sub = (x), ne_zone(0))
#endif

int ff12_nenv_opt = -1;
static int n_state = -1;
int ff12_nenv_mode(void)
{
    if (n_state >= 0) return n_state;
    const char *e = getenv("FF12_NENV");
    int m = ff12_nenv_opt >= 0 ? ff12_nenv_opt : e ? atoi(e) : FF12_DEF_NENV;
    if (m > 0 && (ff12_cenv_mode() != 1 || ff12_cenvn_mode() != 1)) {
        LOG("NENV: --nenv %d needs --cenv 1 --cenvn 1 (the mesh and texture caches): off\n", m);
        m = 0;
    }
    n_state = m <= 0 ? 0 : m >= 2 ? 2 : 1;
    if (n_state)
        LOG("NENV: --nenv %d: the environment pass %s\n", n_state, n_state == 2
            ? "predicted from the map object and checked against the original's draws (check, nothing changes)"
            : "drawn natively from the map object (fn_002694f8 not run)");
    return n_state;
}

static int ram_ok2(uint32_t a, uint32_t n) { return a && (a & (HLE_RAM_SIZE - 1)) + (uint64_t)n <= HLE_RAM_SIZE; }
static float f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t u32f(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t gd(uint32_t a) { return (uint64_t)gw(a) | (uint64_t)gw(a + 4) << 32; }
static void g16f(float *o, uint32_t a, int n) { for (int k = 0; k < n; k++) o[k] = f32(gw(a + 4u * (uint32_t)k)); }

/* ------------------------------------------------------------------ statistics */
enum { S_CALLS, S_NATIVE, S_FALLBACK, S_EMPTY, S_ITEMS, S_DRAWN, S_FB_SPECIAL, S_FB_ENTRY, S_FB_MESH, S_FB_TEX,
       S_MATS, S_AGAIN, S_CHK_CALLS, S_HYBRID, S_N };
static uint64_t st[S_N];
FF12_FB(pass, "nenv: pass left to original", st[S_FALLBACK])
FF12_FB(spec, "nenv: item to original (special mesh)", st[S_FB_SPECIAL])
FF12_FB(entry, "nenv: item to original (VU1 entry)", st[S_FB_ENTRY])
FF12_FB(mesh, "nenv: item to original (mesh)", st[S_FB_MESH])
FF12_FB(tex, "nenv: item to original (texture)", st[S_FB_TEX])
static uint64_t vt_sum, vt_n, be_sum, vt_items, vt_drawn;   /* --nenv 2: the original's cost */
static uint64_t ent_why[3];
static uint64_t hs_st[4];                          /* hybrid passes in order, segments native, left; passes over HS_MAX */
static uint64_t sp_why[9];                         /* morph items: 0 drawn (type 0 / 1), left: 1 type, 2 decode, 3 a part
                                                      missing, 4 room, 5 flag bit 7 / 8, 6 no texture; 7 / 8 drawn type 2 / 3 */
static uint32_t dyn_peak;
static uint64_t mst[4];
static uint32_t mk_bytes, mk_peak;                  /* (kept morph meshes: bytes now, the peak) */                            /* morph draws: kept, defined, direct; define bytes */
enum { G_ITEMS, G_DEFS, G_VERTS, G_STRIPS, G_FB_FORMAT, G_FB_ROOM, G_POINT, G_GLOSS, G_GLOSS29, G_N };
static uint64_t gst[G_N];
FF12_FB(gfmt, "nenv: lit item to original (format)", gst[G_FB_FORMAT])
FF12_FB(groom, "nenv: lit item to original (room)", gst[G_FB_ROOM])
static void st_log(void)
{
    static uint64_t last;
    if (hle_frame < last + 600) return;
    last = hle_frame;
    LOG("NENV f%llu: game side: passes %llu (native %llu, with items left to the original %llu, original %llu, empty %llu), items listed %llu, drawn %llu, "
        "matrix sets %llu, rebuilt after a cache reset %llu; items left to the original: special mesh %llu, VU1 "
        "entry %llu, mesh %llu, texture %llu\n", (unsigned long long)hle_frame, (unsigned long long)st[S_CALLS],
        (unsigned long long)st[S_NATIVE], (unsigned long long)st[S_HYBRID], (unsigned long long)st[S_FALLBACK], (unsigned long long)st[S_EMPTY],
        (unsigned long long)st[S_ITEMS], (unsigned long long)st[S_DRAWN], (unsigned long long)st[S_MATS],
        (unsigned long long)st[S_AGAIN], (unsigned long long)st[S_FB_SPECIAL], (unsigned long long)st[S_FB_ENTRY],
        (unsigned long long)st[S_FB_MESH], (unsigned long long)st[S_FB_TEX]);
    LOG("NENV f%llu: morph items drawn: type 0/1 %llu, type 2 %llu, type 3 %llu; left: type %llu, decode %llu, part missing %llu, "
        "room %llu, flag bit 7/8 %llu, texture %llu; dynamic section peak %u bytes; drawn kept %llu, defined %llu, direct %llu (%llu KB sent); kept now %u KB (peak %u KB)\n", (unsigned long long)hle_frame,
        (unsigned long long)sp_why[0], (unsigned long long)sp_why[7], (unsigned long long)sp_why[8], (unsigned long long)sp_why[1],
        (unsigned long long)sp_why[2], (unsigned long long)sp_why[3], (unsigned long long)sp_why[4], (unsigned long long)sp_why[5],
        (unsigned long long)sp_why[6], dyn_peak, (unsigned long long)mst[0], (unsigned long long)mst[1], (unsigned long long)mst[2],
        (unsigned long long)(mst[3] >> 10), mk_bytes >> 10, mk_peak >> 10);
    LOG("NENV f%llu: items left for their VU1 entry: flag bit 7 %llu, bit 8 %llu, a type-5 light (flag 0x8000) %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)ent_why[0], (unsigned long long)ent_why[1], (unsigned long long)ent_why[2]);
    if (hs_st[0] || hs_st[3])
        LOG("NENV f%llu: --hybord: hybrid passes drawn in list order %llu (native parts %llu, original runs %llu), too many segments %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)hs_st[0], (unsigned long long)hs_st[1], (unsigned long long)hs_st[2],
            (unsigned long long)hs_st[3]);
    if (gst[G_GLOSS] || gst[G_GLOSS29])
        LOG("NENV f%llu: gloss (flag bit 8) items drawn natively: entry 0x480 %llu, entry 0x600 %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)gst[G_GLOSS], (unsigned long long)gst[G_GLOSS29]);
    if (gst[G_ITEMS] || gst[G_FB_FORMAT] || gst[G_FB_ROOM])
        LOG("NENV f%llu: lit (flag bit 7 / type-5 light) items drawn natively %llu (of them point-lit %llu; meshes defined %llu: %llu vertices, %llu strips), left to the original: format %llu, room %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)gst[G_ITEMS], (unsigned long long)gst[G_POINT], (unsigned long long)gst[G_DEFS], (unsigned long long)gst[G_VERTS], (unsigned long long)gst[G_STRIPS],
            (unsigned long long)gst[G_FB_FORMAT], (unsigned long long)gst[G_FB_ROOM]);
#ifndef HLE_VITA
    LOG("NENV f%llu: host time (ms): begin %.1f, textures %.1f, meshes %.1f, items %.1f, record %.1f, side %.1f, nvis %.1f\n",
        (unsigned long long)hle_frame, ne_ns[EEP_S_NE_BEGIN] / 1e6, ne_ns[EEP_S_NE_TEX] / 1e6, ne_ns[EEP_S_NE_MESH] / 1e6,
        ne_ns[EEP_S_NE_ITEM] / 1e6, ne_ns[EEP_S_NE_EMIT] / 1e6, ne_ns[EEP_S_NE_SIDE] / 1e6, ne_ns[EEP_S_NE_VIS] / 1e6);
#endif
    if (vt_n)
        LOG("NENV f%llu: the original's cost: %llu passes, vtime %.0f cycles / pass, back-edges %.0f / pass; items "
            "listed %.1f, drawn %.1f / pass\n", (unsigned long long)hle_frame, (unsigned long long)vt_n,
            (double)vt_sum / vt_n, (double)be_sum / vt_n, (double)vt_items / vt_n, (double)vt_drawn / vt_n);
}

/* ------------------------------------------------------------------ the record being built */
static uint8_t *rb;
static size_t rcap;
static uint32_t r_n, r_nm;
static NenvItem *r_it;
#define DYN_CAP (1024u << 10)
static uint8_t *dyn_buf;                           /* (the record's dynamic section: morph meshes' vertices) */
static uint32_t dyn_n;
static NenvMat *r_mat;
static NenvMtl *r_mtl;
static uint32_t r_nl;
#define MTN 1024                                   /* the pass's (material, product) -> NenvMtl index */
static uint32_t mt_key[MTN], mt_val[MTN], mt_gen[MTN], mt_g;
#define MAXI 3072                                  /* (drawn items a pass: the field ~700; more: left to the original) */
#define MAXM 3072
#define MAXL 512
static void r_init(void)
{
    if (!rb) {
        rcap = sizeof(NenvHdr) + (size_t)MAXI * sizeof(NenvItem) + (size_t)MAXM * sizeof(NenvMat) + (size_t)MAXL * sizeof(NenvMtl);
        r_mtl = malloc((size_t)MAXL * sizeof(NenvMtl));
        dyn_buf = malloc(DYN_CAP);
        rcap += DYN_CAP;
        rb = malloc(rcap);
        r_it = malloc((size_t)MAXI * sizeof(NenvItem));
        r_mat = malloc((size_t)MAXM * sizeof(NenvMat));
        if (!rb || !r_it || !r_mat || !r_mtl) { LOG("NENV: no memory\n"); abort(); }
    }
}

/* the costs of the original (--nenv 2 fits; charged as back-edges in --nenv 1) */
/* fit over golden 4 to f5400 (3848 passes, --nenv 2, vtfit.py): vtime = 3096 + 6.405 listed + 17.80 drawn cycles a pass
   (back-edges, MMIO accesses and syscalls together); charged as back-edges of 8 cycles, in 1/1000 */
#define NENV_VT_BASE 3096000u
#define NENV_VT_LISTED 6405u
#define NENV_VT_DRAWN 17800u
static uint64_t vt_frac;                           /* (the fractions carried: the total stays the fit's) */
static void charge_n(R5900Ctx *c, uint64_t milli)
{
    vt_frac += milli;
    uint64_t n = vt_frac / 8000u;
    vt_frac -= n * 8000u;
    hle_where = 0x002694f8u;
    for (uint64_t k = 0; k < n; k++) RC_BACKEDGE(c);
}
static void charge(R5900Ctx *c, uint32_t listed, uint32_t drawn)
{
#ifndef HLE_VITA
    {   /* host debug FF12_NENV_CHARGEALL=1: every listed item charged as drawn (runs whose visibility differs keep step) */
        static int ca = -1;
        if (ca < 0) { const char *e = getenv("FF12_NENV_CHARGEALL"); ca = e ? atoi(e) : 0; }
        if (ca) drawn = listed;
    }
#endif
    charge_n(c, NENV_VT_BASE + (uint64_t)NENV_VT_LISTED * listed + (uint64_t)NENV_VT_DRAWN * drawn);
}
static void charge_items(R5900Ctx *c, uint32_t drawn) { charge_n(c, (uint64_t)NENV_VT_DRAWN * drawn); }

void fn_0026d298(R5900Ctx *c);
static uint32_t f_i[MAXI], f_n;                   /* the items left to the original (pass-list positions) */
static uint32_t h_addr[65536 / 8 + 1], h_old[65536 / 8 + 1], h_n;   /* the visibility halfwords hidden from it */
/* --hybord N (lane HYBORD 2026-12-09): a pass with items left to the original (texture / mesh / special / entry
   fallbacks) drawn in the game's list order: 1 the native record split at each run of left items, the original run
   once per run with only that run visible (ff12_nenv_seg); 0 the old order (the original's items after every native
   item of the pass - the misorder that made the floor gloss white, NGLOSS). Host debug FF12_HYBORD_DBG=<frame>: the
   hybrid passes' segments logged (HYBSEG lines) */
int ff12_hybord_opt = -1;
static int hybord_on(void)
{
    static int s = -1;
    if (s < 0) {
        const char *e = getenv("FF12_HYBORD");
        s = ff12_hybord_opt >= 0 ? ff12_hybord_opt : e ? atoi(e) : FF12_DEF_HYBORD;
        LOG("NENV: --hybord %d: items left to the original drawn %s%s\n", s, (s & 1) ? "in the pass's list order (the record split around them)" : "after the pass's native items",
            (s & 2) ? "; T8 / T4 textures narrower than TEX0 native (columns past the upload: index 0)" : "");
    }
    return s;
}
int ff12_nenv_hybord(void) { return ff12_nenv_mode() == 1 ? hybord_on() : 0; }   /* (ff12_cenv.c: bit 2) */
static uint16_t *r_pos;                            /* (--hybord: each native item's pass-list position) */
#define HS_MAX 512
static uint32_t hs_n, hs_kind[HS_MAX], hs_a[HS_MAX], hs_b[HS_MAX];   /* the segments: 0 native r_it[a, b), 1 left f_i[a, b) */
static uint32_t hs_codes, hs_count, hs_bytes;
static uint8_t *pb;                                /* (a part record) */
static size_t pcap;
enum { FX_TRIG, FX_GRP, FX_LOG, FX_BIND, FX_LEV, FX_HDR, FX_CLUT, FX_COL, FX_UV, FX_N };
static uint32_t fx[FX_N], lfx[FX_N];   /* the pass's counts of the original's parts (its cost's fit) */
#define IM_N 8192
typedef struct { uint64_t gen; uint32_t addr, qwc, id, call; uint8_t tex; } IMemo;
static IMemo imemo[IM_N];
static uint32_t serial, last_count, last_drawn, last_pass;

/* --- morph (special) meshes, types 0 - 3 (VU1 entry 0x228: fn_002692b8, NENV.md 2.5): the item's vertices for this
   frame, made here (two keyframe blocks blended by the controller's time: type 1 positions, type 2 colours - Barheim
   Passage's lit walls -, type 3 both) - a NenvDyn in the record's dynamic section, kept by the VIF1 side while its
   (mesh, keyframe, weights) hold, drawn strip by strip (B2 kind 1 with the native texture) */
static uint32_t mv[1024][4], mw[1024];             /* VU1 data memory relative to TOPS, the stamp of the part that wrote it */
static uint32_t m_gen;                             /* (the last stamp given) */
static int m_why;                                  /* (the last morph refusal: 1 type, 2 decode, 3 a part missing, 4 room) */
#define MK_SUBS 256                                /* (sub-chunks a morph mesh: golden 12's Barheim walls have up to 183) */
static int m_unpack(const uint8_t *p, uint32_t qwc, uint32_t ser)
{
    const uint32_t *w = (const uint32_t *)p;
    uint32_t nw = 4 * qwc, i = 0, cl = 0, wl = 0, cyc = 0;
    while (i < nw) {
        uint32_t c = w[i], cmd = (c >> 24) & 0xFF, num = (c >> 16) & 0xFF, imm = c & 0xFFFF;
        if (cmd == 0x00 || cmd == 0x10 || cmd == 0x11 || cmd == 0x13 || cmd == 0x17) { i++; continue; }   /* (MSCNT: the batch's end) */
        if (cmd == 0x01) { cl = imm & 0xFF; wl = (imm >> 8) & 0xFF; cyc = 1; i++; continue; }
        uint32_t f = cmd & 0x6F;
        if (cmd < 0x60 || cmd > 0x7F || (cmd & 0x10) || (f != 0x6C && f != 0x6D && f != 0x6E) || !cyc || cl != wl || !cl ||
            !(imm & 0x8000)) return 0;
        uint32_t n = num ? num : 256, usn = (imm >> 14) & 1, a = imm & 0x3FF;
        uint32_t vb = f == 0x6C ? 16 : f == 0x6D ? 8 : 4, words = (n * vb + 3) / 4;
        if (i + 1 + words > nw || a + n > 1024) return 0;
        const uint8_t *src = (const uint8_t *)(w + i + 1);
        for (uint32_t k = 0; k < n; k++) {
            uint32_t *q = mv[a + k];
            if (f == 0x6C) memcpy(q, src + 16 * k, 16);
            else if (f == 0x6D) { int16_t h[4]; memcpy(h, src + 8 * k, 8); for (int e = 0; e < 4; e++) q[e] = usn ? (uint16_t)h[e] : (uint32_t)(int32_t)h[e]; }
            else { const uint8_t *b = src + 4 * k; for (int e = 0; e < 4; e++) q[e] = usn ? b[e] : (uint32_t)(int32_t)(int8_t)b[e]; }
            mw[a + k] = ser;
        }
        i += 1 + words;
    }
    return 1;
}
/* the morph meshes the VIF1 side keeps (barheim 2026-11-10: Barheim Passage's ~300 type-2 items a frame, whose weights
   stay put for long stretches): by (mesh, keyframe pair, weights) in 4-way sets, a define riding in the pass record of its
   first draw (as the lit meshes'), checked by a sample of the mesh's data per draw, dropped at a --cenv cache reset */
typedef struct { uint32_t mesh, s5, w1, w3, st, last, clast, bytes; uint64_t h; } MkEnt;   /* st: 0 free, 1 defined in this
                                                      pass's record, 2 kept; last: drawn (this pass included), clast: the last
                                                      sent pass that drew it (the VIF1 side's MkDef.last) */
static MkEnt mk[NENV_MORPH_IDS];
static uint32_t mk_pend[NENV_MORPH_IDS], mk_np, mk_reset, mk_rsent, mk_hit[4096], mk_nh;
static uint64_t mk_gen = ~0ull;
static void mk_attempt(void)
{
    for (uint32_t k = 0; k < mk_np; k++) { MkEnt *e = &mk[mk_pend[k]]; if (e->st) mk_bytes -= e->bytes; e->st = 0; }
    mk_np = mk_nh = 0; mk_rsent = 0;
}
static void mk_commit(void)
{
    for (uint32_t k = 0; k < mk_np; k++) { mk[mk_pend[k]].st = 2; mk[mk_pend[k]].clast = serial; }
    for (uint32_t k = 0; k < mk_nh; k++) mk[mk_hit[k]].clast = serial;
    mk_np = mk_nh = 0; if (mk_rsent) mk_reset = 0; mk_rsent = 0;
    if (mk_bytes > mk_peak) mk_peak = mk_bytes;
}
/* barheim2: kept meshes not drawn by a sent pass for NENV_MORPH_AGE passes are dropped here and (the same rule on the same
   serials) on the VIF1 side, which frees them; new defines past NENV_MORPH_BUDGET bytes kept go direct (golden 12: the
   kept set without either filled the Vita's heap) */
static void mk_sweep(void)
{
    for (uint32_t k = 0; k < NENV_MORPH_IDS; k++)
        if (mk[k].st == 2 && serial - mk[k].clast > NENV_MORPH_AGE) { mk[k].st = 0; mk_bytes -= mk[k].bytes; }
}
static uint64_t lt_hash(uint32_t addr, uint32_t qwc);
/* --morphpf 1 (batch 3 J2): the item loop's cache hints for the next drawn items' meshes (reads only: exact). Kept
   morph meshes cost their lt_hash sample (17 scattered quadwords of cold data) on every draw. Per drawn item i, of
   the next three candidates (codes < 2) j1 < j2 < j3: j3's item record is prefetched, j2's record (prefetched one
   item ago) gives its mesh, whose header line is prefetched, and j1's header (prefetched one item ago) says whether
   it is a morph mesh: then lt_hash's sample lines are prefetched. */
extern int ff12_morphpf;
static void morph_pf(uint32_t i, uint32_t count, uint32_t codes, uint32_t items, uint32_t itab, uint32_t mtab)
{
    uint32_t j[3], n = 0;
    for (uint32_t k = i + 1; k < count && k < i + 24 && n < 3; k++)
        if (((gh(codes + 2 * (k >> 3)) >> (2 * (k & 7))) & 3) < 2) j[n++] = k;
    if (n > 2) __builtin_prefetch(hle_ram + ((itab + 48 * gh(items + 2 * j[2])) & (HLE_RAM_SIZE - 1)));
    for (uint32_t q = 0; q < n && q < 2; q++) {
        const uint32_t item = itab + 48 * gh(items + 2 * j[q]);
        const int32_t mi = (int16_t)gh(item);
        const uint32_t t0 = gw(mtab + 4 * (uint32_t)(mi + 1)) & 0xFFFFFF, mesh = mtab + 16 * t0;
        if (q == 1) { __builtin_prefetch(hle_ram + ((mesh + 0x30) & (HLE_RAM_SIZE - 1))); continue; }
        if (!gw(mesh + 0x30)) continue;
        const uint32_t t1 = gw(mtab + 4 * (uint32_t)(mi + 2)) & 0xFFFFFF, qwc = t1 - t0 - 4;
        if (!qwc || qwc > 0x100000u || !ram_ok2(mesh + 0x40, 16 * qwc)) continue;
        const uint8_t *p = hle_ram + ((mesh + 0x40) & (HLE_RAM_SIZE - 1));
        const uint32_t step = qwc > 16 ? qwc / 16 : 1;
        for (uint32_t k = 0; k < qwc; k += step) __builtin_prefetch(p + 16u * k);
        __builtin_prefetch(p + 16u * (qwc - 1));
    }
}
/* --morphpf 2: the current item's morph mesh sample lines asked for as soon as the mesh is known (its header is read
   here a little earlier than morph_dyn reads it), so the texture lookup in between overlaps them */
static inline void morph_pf_cur(uint32_t mesh, uint32_t qwc)
{
    if (!gw(mesh + 0x30) || !qwc || qwc > 0x100000u || !ram_ok2(mesh + 0x40, 16 * qwc)) return;
    const uint8_t *p = hle_ram + ((mesh + 0x40) & (HLE_RAM_SIZE - 1));
    const uint32_t step = qwc > 16 ? qwc / 16 : 1;
    for (uint32_t k = 0; k < qwc; k += step) __builtin_prefetch(p + 16u * k);
    __builtin_prefetch(p + 16u * (qwc - 1));
}
/* the NenvDyn of a morph item into dyn_buf (its offset; ~0u: not this path's); keep 0: never kept (--nenv 2) */
static uint32_t morph_dyn(uint32_t mesh, uint32_t ctrl, uint32_t qwc, int keep)
{
    const uint32_t type = gw(mesh + 0x30), nfr = gw(mesh + 0x34);
    if (type > 3 || !nfr) { m_why = 1; return ~0u; }
    float f12 = 0.0f;
    if (ctrl) { uint32_t p = gw(ctrl + 0x9c); f12 = p ? f32(gw(p)) : 0.0f; f12 = f12 * f32(0x3c23d70au); }
    int32_t s5 = f12 != f12 ? 0 : f12 >= 2147483520.0f ? 0x7FFFFFFF : f12 <= -2147483648.0f ? (int32_t)0x80000000 : (int32_t)f12;
    if (s5 < 0) s5 = 0;
    if (!((uint32_t)s5 < nfr)) s5 = (int32_t)nfr - 1;
    f12 = f12 - (float)s5;
    if (s5 & 1) f12 = 1.0f - f12;
    /* fn_002692b8: type 1 f20 = t (positions), type 2 f22 = t (colours), type 3 both; the weights (1 - f22, f22, 1 - f20,
       f20) at TOPS+0. Type 2's keyframe blocks are colours (V4-8 to T+8 / T+24, block b at T+8 + 16 (b & 1)), its common
       stream has the positions (T+40) and no T+56: posB's weight is 0 */
    const float f20 = (type == 1 || type == 3) ? f12 : 0.0f, f22 = (type == 2 || type == 3) ? f12 : 0.0f;
    const uint32_t wq[4] = {u32f(1.0f - f22), u32f(f22), u32f(1.0f - f20), u32f(f20)};
    const int cplain = wq[0] == 0x3F800000u && wq[1] == 0, pplain = wq[2] == 0x3F800000u && wq[3] == 0;
    {
        const uint64_t gen = ff12_cenv_resets();
        if (gen != mk_gen) { memset(mk, 0, sizeof mk); mk_gen = gen; mk_reset = 1; mk_np = mk_nh = 0; mk_bytes = 0; }
    }
    uint32_t id = ~0u, flags = MF_DIRECT;
    MkEnt *e = NULL;
    const uint64_t h = keep && qwc && ram_ok2(mesh + 0x40, 16 * qwc) ? lt_hash(mesh + 0x40, qwc) : 0;
    if (h) {
        const uint32_t set = ((mesh >> 4) * 0x9E3779B1u ^ wq[1] * 0x85EBCA6Bu ^ wq[3] * 0xC2B2AE35u ^ (uint32_t)s5 * 0x27D4EB2Fu) >> 23;   /* (NENV_MORPH_SETS 512) */
        MkEnt *w4 = &mk[4 * set];
        int wy = -1;
        for (int w = 0; w < 4; w++) {
            MkEnt *x = &w4[w];
            if (x->st && x->mesh == mesh && x->s5 == (uint32_t)s5 && x->w1 == wq[1] && x->w3 == wq[3]) {
                if (x->h == h) {                   /* kept: the header alone */
                    if (dyn_n + sizeof(NenvDyn) > DYN_CAP) { m_why = 4; return ~0u; }
                    NenvDyn *d = (NenvDyn *)(dyn_buf + dyn_n);
                    memset(d, 0, sizeof *d);
                    d->id = 4 * set + (uint32_t)w; d->bytes = (uint32_t)sizeof *d;
                    x->last = serial;
                    if (mk_nh < 4096) mk_hit[mk_nh++] = 4 * set + (uint32_t)w;
                    mst[0]++;
                    const uint32_t off = dyn_n;
                    dyn_n += (uint32_t)sizeof *d;
                    return off;
                }
                if (x->st == 1) { m_why = 2; return ~0u; }   /* (changed within the pass: left to the original) */
                wy = w;                            /* (changed data: the same id defined again) */
                break;
            }
        }
        const int matched = wy >= 0;
        for (int w = 0; wy < 0 && w < 4; w++) if (!w4[w].st) wy = w;
        for (int w = 0; !matched && w < 4; w++)    /* (else the least recently drawn kept one not drawn in this pass) */
            if (w4[w].st == 2 && w4[w].last != serial && (wy < 0 || (w4[wy].st && w4[w].last < w4[wy].last))) wy = w;
        /* (a new key is kept only once it was drawn a few frames before too: a fade's weights change every frame, and
           keeping each step filled the budget with meshes drawn once - golden 12's lights: 16 MB) */
        typedef struct { uint32_t mesh, s5, w1, w3, ser; } MkCand;
        static MkCand cand[4096];
        MkCand *c = &cand[((mesh >> 4) * 0x2545F491u ^ wq[1] * 0x9E3779B1u ^ wq[3] * 0x7FEB352Du ^ (uint32_t)s5 * 0x846CA68Bu) >> 20];
        int stable = matched;
        if (c->mesh == mesh && c->s5 == (uint32_t)s5 && c->w1 == wq[1] && c->w3 == wq[3]) stable |= (uint32_t)hle_frame - c->ser <= 4u;   /* (by game frames: a frame has several env passes) */
        else { c->mesh = mesh; c->s5 = (uint32_t)s5; c->w1 = wq[1]; c->w3 = wq[3]; }
        c->ser = (uint32_t)hle_frame;
        if (wy >= 0 && stable) { id = 4 * set + (uint32_t)wy; flags = MF_DEFINE; e = &w4[wy]; }
    }
    NE(EEP_S_NE_MORPH);
    const uint32_t a2 = mesh + 0x40, cnt = gw(a2);
    if (!cnt || cnt > MK_SUBS || !dyn_buf) { m_why = 2; return ~0u; }
    NenvDyn *d = (NenvDyn *)(dyn_buf + dyn_n);
    uint32_t off = dyn_n, nb = 0, ns = 0, nv = 0;
    static CenvBatch mb[MK_SUBS]; static CenvStrip ms[MK_SUBS * 16]; static VtxN mvx[MK_SUBS * 64];
    for (uint32_t k = 0; k < cnt; k++) {
        const uint32_t sub = a2 + 16 * (gw(a2 + 4 + 4 * k) & 0xFFFFFF), s4 = gw(sub), s2 = gw(sub + 4), s3 = gw(sub + 12);
        if (s2 <= s4 || !s3 || s3 > 1024) { m_why = 2; return ~0u; }
        const uint32_t fa = sub + 16 * (s3 * (uint32_t)s5 + s2), ca = sub + 16 * s4;
        if (!ram_ok2(fa, 32 * s3) || !ram_ok2(ca, 16 * (s2 - s4))) { m_why = 2; return ~0u; }
        if (m_gen >= 0xFFFFFFF0u) { memset(mw, 0, sizeof mw); m_gen = 0; }
        const uint32_t g0 = m_gen + 1;             /* (this sub-chunk's stamps: blocks g0, common g0 + 1) */
        m_gen += 2;
        if (!m_unpack(hle_ram + fa, 2 * s3, g0) || !m_unpack(hle_ram + ca, s2 - s4, g0 + 1)) { m_why = 2; return ~0u; }
#define MW(x) (mw[x] >= g0)
        const uint32_t T = 2, n = mv[T][3] & 0xFFFF;
        if (!MW(T) || !n || n > 64 || nb >= MK_SUBS) { m_why = 2; return ~0u; }
        CenvBatch *b = &mb[nb];
        b->v0 = (uint16_t)nv; b->nv = (uint16_t)n; b->s0 = (uint16_t)ns;
        uint32_t jj = 0;
        for (uint32_t kk = 0; jj < n; kk++) {      /* the strip tags (as cenv's dec_batch) */
            if (T + kk >= 1024 || !MW(T + kk) || ns >= MK_SUBS * 16) { m_why = 2; return ~0u; }
            const uint32_t *tag = mv[T + kk];
            uint32_t nloop = tag[0] & 0x7FFF, prim = (tag[1] >> 15) & 0x7FF, ty = prim & 7;
            if (!nloop || nloop > 1000 || !((tag[1] >> 14) & 1) || ((tag[1] >> 26) & 3) != 0 || (tag[1] >> 28) != 3 ||
                (tag[2] & 0xFFF) != 0x412 || nloop < 3 || ty < 3 || ty > 5) { m_why = 2; return ~0u; }
            ms[ns].nloop = (uint16_t)nloop; ms[ns].prim = (uint16_t)prim; ns++;
            jj += nloop;
        }
        if (jj != n || nv + n > MK_SUBS * 64 || T + 104 + n > 1024) { m_why = 2; return ~0u; }
        b->ns = (uint16_t)(ns - b->s0);
        b->ext[0] = b->ext[2] = 1e30f; b->ext[1] = b->ext[3] = -1e30f;
        for (uint32_t j = 0; j < n; j++) {         /* module 0x3a5 (colour ftoi0(cA w.x + cB w.y), position posA w.z +
                                                      posB w.w; a part not unpacked must have weight 0), then the loop's
                                                      inputs as run_vs reads them */
            const uint32_t *pc = mv[T + 8 + j], *pcb = mv[T + 24 + j], *pa = mv[T + 40 + j], *pb = mv[T + 56 + j], *ps = mv[T + 104 + j];
            if (!MW(T + 8 + j) || !MW(T + 40 + j) || !MW(T + 104 + j) || (int32_t)ps[2] != 4096) { m_why = 3; return ~0u; }
            const int hb = MW(T + 56 + j), hcb = MW(T + 24 + j);
            if ((!hb && wq[3]) || (!hcb && wq[1])) { m_why = 3; return ~0u; }
            VtxN *o = &mvx[nv + j];
            if (pplain) { o->x = f32(pa[0]); o->y = f32(pa[1]); o->z = f32(pa[2]); o->w = f32(pa[3]); }
            else {
                float pos[4];
                for (int q = 0; q < 4; q++) {
                    uint32_t acc = vu0_fmac1(VU0_MUL, 0, pa[q], wq[2], 0, 0);
                    pos[q] = f32(hb ? vu0_fmac1(VU0_MADD, acc, pb[q], wq[3], 0, 0) : acc);
                }
                o->x = pos[0]; o->y = pos[1]; o->z = pos[2]; o->w = pos[3];
            }
            if (cplain) for (int q = 0; q < 4; q++) { int32_t cc = (int32_t)pc[q]; o->c[q] = (uint8_t)(cc < 0 ? 0 : cc > 255 ? 255 : cc); }
            else
                for (int q = 0; q < 4; q++) {      /* (itof0, MULAx, MADDy, ftoi0: truncation) */
                    uint32_t acc = vu0_fmac1(VU0_MUL, 0, u32f((float)(int32_t)pc[q]), wq[0], 0, 0);
                    float cf = f32(hcb ? vu0_fmac1(VU0_MADD, acc, u32f((float)(int32_t)pcb[q]), wq[1], 0, 0) : acc);
                    int32_t cc = cf >= 2147483520.0f ? 0x7FFFFFFF : cf <= -2147483648.0f ? (int32_t)0x80000000 : (int32_t)cf;
                    o->c[q] = (uint8_t)(cc < 0 ? 0 : cc > 255 ? 255 : cc);
                }
            o->s = (float)(int32_t)ps[0] / 4096.0f; o->t = (float)(int32_t)ps[1] / 4096.0f; o->q = (float)(int32_t)ps[2] / 4096.0f;
            if (o->s < b->ext[0]) b->ext[0] = o->s;
            if (o->s > b->ext[1]) b->ext[1] = o->s;
            if (o->t < b->ext[2]) b->ext[2] = o->t;
            if (o->t > b->ext[3]) b->ext[3] = o->t;
        }
#undef MW
        uint32_t pk[3];
        cenv_picks(&mvx[nv].x, sizeof(VtxN), n, pk);
        for (int q = 0; q < 3; q++) memcpy(b->pick[q], &mvx[nv + pk[q]].x, 16);
        nv += n;
        nb++;
    }
    uint32_t bytes = (uint32_t)((sizeof(NenvDyn) + nb * sizeof(CenvBatch) + ns * sizeof(CenvStrip) + nv * sizeof(VtxN) + 15u) & ~15u);
    if (dyn_n + bytes > DYN_CAP) { m_why = 4; return ~0u; }
    memset(d, 0, sizeof *d);
    d->nb = nb; d->ns = ns; d->nv = nv; d->id = id; d->flags = flags; d->bytes = bytes;
    if (e && mk_bytes - (e->st ? e->bytes : 0) + bytes > NENV_MORPH_BUDGET) {   /* (over the budget: sent whole, not kept) */
        if (e->st == 2) { mk_bytes -= e->bytes; e->st = 0; }   /* (a changed or evicted entry is gone either way) */
        e = NULL; d->flags = MF_DIRECT; d->id = ~0u;
    }
    if (mk_reset && !mk_rsent) { d->flags |= MF_RESET; mk_rsent = 1; }   /* (the pass's first morph define) */
    if (e) {
        if (e->st) mk_bytes -= e->bytes;
        e->bytes = bytes; mk_bytes += bytes;
        e->mesh = mesh; e->s5 = (uint32_t)s5; e->w1 = wq[1]; e->w3 = wq[3]; e->h = h; e->st = 1; e->last = serial;
        mk_pend[mk_np++] = id;
    }
    mst[e ? 1 : 2]++;
    mst[3] += bytes;
    uint8_t *o = (uint8_t *)(d + 1);
    memcpy(o, mb, nb * sizeof(CenvBatch)); o += nb * sizeof(CenvBatch);
    memcpy(o, ms, ns * sizeof(CenvStrip)); o += ns * sizeof(CenvStrip);
    memcpy(o, mvx, nv * sizeof(VtxN));
    dyn_n += bytes;
    return off;
}

/* --- glow1: items with flag bit 7 (and not 8; VU1 entry 0x300 = f66ab's module 0x21b, then the clipper 0x4d1): the
   plain loop with a lit colour instead of VF11 x the vertex colour. Per vertex (the module's own order and operations):
     n'   = VF05..07 x itof15(normal.xyz) (MULAx, MADDAy, MADDz), n'.w = itof15(normal.w)     (normal at T+72+j, V4-16)
     l    = max(n', 0); l.w = (l.w * |n'.x|)^2
     c    = VF08 l.x + VF09 l.y + VF10 l.z + VF11 l.w                                         (VF08..11 = VU 0..3)
     RGBA = ftoi0(min(max(c * itof0(vertex colour), 0), I))
   VF05..07 = the header 0x3438's VU 56..58 x the world rows (VU 48..50); VU 56..58 = matrix 0x004d06c0 with column 0
   the camera's row 2 (0x004a7a50 + 32, the pass's copy); VU 0..2 = 0x004d06c0's rows 0, 1 and row 2 or the type-5
   light (its +0x20 xyz times its +0x1c squared, w 0); VU 3 = the item's colour (NenvItem.cs). The positions, S T, fog,
   the strips and the clipping are the plain loop's (module 0x114): the item is drawn as a per-draw mesh (NenvDyn, as the
   morph meshes) whose vertex colours are the lit ones and whose colour scale is 1 (c x 1.0 = c exactly).
   --nglow 0: those items left to the original pass (as before glow1).
   --- water (2026-11-04): items lit by a type-5 light (a point light in the light list, e.g. a fire; item flag 0x8000:
   VU1 entry 0x798 = module 0x443, then the clipper 0x4d1; golden 9's Firemane fight: ~100 items a present). The same
   vertex layout and loop as 0x21b; per vertex the light direction replaces VF05..07's z column:
     d    = position - VF18 (VU 5 = the light's +0x20: its position; ERLENG P = 1 / |d.xyz|), e = d.xyz * P^3
     VF05.z = -e.x, VF06.z = -e.y, VF07.z = -e.z; n' = VF05..07 x itof15(normal.xyz)  (n'.z = -n.d / |d|^3)
     l    = max(n'.xyz, 0); l.w = itof15(normal.w)        (no glow term)
     c    = VF08 l.x + VF09 l.y + VF10 l.z + VF11 l.w; RGBA = ftoi0(min(max(c * vertex colour, 0), I))
   VU 2 (VF10) = the light's +0x10 xyz times its +0xc squared, w 0 (host V1DUMP at entry 0x798, golden 9: VU 2 =
   (28.6, 2.6, 0.25, 0), VU 5 = the light's +0x20). (glow1's first form read +0x20 / +0x1c for VU 2: wrong for passes
   with a type-5 light, none of which glow1's goldens had.)
   --nglow bits: 1 the bit-7 glows, 2 the type-5-light items; default FF12_DEF_NGLOW. */
int ff12_nglow_opt = -1;
/* --nenvtex1 N (water 2026-11-04; FF12_DEF_NENVTEX1, host FF12_NENVTEX1): 1 the native env pass sets TEX1 bilinear (the
   original's materials' class: every env TEX1 the original sends is MMAG / MMIN linear) before its items; 0 as before (the
   items' batches keyed by whatever TEX1 the GS registers held: often point) */
int ff12_nenvtex1_opt = -1;
static int nenvtex1_on(void)
{
    static int s = -1;
    if (s < 0) {
        const char *e = getenv("FF12_NENVTEX1");
        s = ff12_nenvtex1_opt >= 0 ? ff12_nenvtex1_opt : e ? atoi(e) : FF12_DEF_NENVTEX1;
        LOG("NENV: --nenvtex1 %d: the native env pass's TEX1 %s\n", s, s ? "set bilinear (as the original's materials)" : "left as the GS registers hold it");
    }
    return s;
}
static int nglow_on(void)
{
    static int s = -1;
    if (s < 0) {
#ifdef HLE_VITA
        extern const char ff12_nenv_pad[];         /* (the text pad at the end of this file kept by --gc-sections) */
        static const char *volatile keep;
        keep = ff12_nenv_pad;
#endif
        const char *e = getenv("FF12_NGLOW");
        s = ff12_nglow_opt >= 0 ? ff12_nglow_opt : e ? atoi(e) : FF12_DEF_NGLOW;
        LOG("NENV: --nglow %d: flag bit 7 items (VU1 entry 0x300, the lit plain loop) %s; items lit by a type-5 light "
            "(entry 0x798, module 0x443) %s\n", s, (s & 1) ? "drawn natively (lit on the VIF1 side)" : "left to the original pass",
            (s & 2) ? "drawn natively (lit on the VIF1 side)" : "left to the original pass");
    }
    return s;
}
static uint32_t lv2[2][1024][4], lw2[2][1024];    /* VU1 data memory relative to TOPS per buffer, the batch that wrote it */
#define LV_OK(x) (lw2[b1][x] != 0 && lw2[b1][x] <= ser)
#define LMAXV 4096
static uint32_t l_nb, l_ns, l_nv;
#define LMAXB 512                                  /* (water: a 5569-qw floor mesh has more than 64 batches) */
static CenvBatch l_b[LMAXB];
static CenvStrip l_s[LMAXB * 16];
static uint32_t l_pos[LMAXV][4], l_nrm[LMAXV][4], l_col[LMAXV][4], l_st[LMAXV][3];
static uint32_t g_l[3][4], g_c56[3][4];           /* VU 0..2; VU 56..58 (the pass's) */
static uint32_t g_lp[4];                           /* VU 5: the type-5 light's position (0x00269774-0x00269784) */
static int l_why;                                  /* (debug: the last decode refusal's place) */
static int l_batch(uint32_t ser, int st_opt)
{
    const uint32_t T = 2, b1 = (ser - 1) & 1;
    if (!LV_OK(T)) { l_why = 1; return 0; }
    const uint32_t n = lv2[b1][T][3] & 0xFFFF;
    if (!n || l_nb >= LMAXB || l_nv + n > LMAXV) { l_why = l_nb >= LMAXB ? 2 : 13; return 0; }
    CenvBatch *b = &l_b[l_nb];
    b->v0 = (uint16_t)l_nv; b->nv = (uint16_t)n; b->s0 = (uint16_t)l_ns;
    uint32_t jj = 0;
    for (uint32_t kk = 0; jj < n; kk++) {          /* the strip tags (as cenv's dec_batch / run_vs) */
        if (T + kk >= 1024 || !LV_OK(T + kk) || l_ns >= LMAXB * 16) { l_why = 3; return 0; }
        const uint32_t *tag = lv2[b1][T + kk];
        uint32_t nloop = tag[0] & 0x7FFF, prim = (tag[1] >> 15) & 0x7FF, ty = prim & 7;
        if (!nloop || nloop > 1000 || !((tag[1] >> 14) & 1) || ((tag[1] >> 26) & 3) != 0 || (tag[1] >> 28) != 3 ||
            (tag[2] & 0xFFF) != 0x412 || nloop < 3 || ty < 3 || ty > 5) { l_why = 4; return 0; }
        l_s[l_ns].nloop = (uint16_t)nloop; l_s[l_ns].prim = (uint16_t)prim; l_ns++;
        jj += nloop;
    }
    if (jj != n || T + 104 + n > 1024) { l_why = 5; return 0; }
    b->ns = (uint16_t)(l_ns - b->s0);
    b->ext[0] = b->ext[2] = 1e30f; b->ext[1] = b->ext[3] = -1e30f;
    for (uint32_t j = 0; j < n; j++) {
        if (!LV_OK(T + 8 + j) || !LV_OK(T + 40 + j) || !LV_OK(T + 72 + j)) { l_why = 6; return 0; }
        uint32_t *o = l_st[l_nv + j];
        if (LV_OK(T + 104 + j)) memcpy(o, lv2[b1][T + 104 + j], 12);
        else if (st_opt) { o[0] = o[1] = 0; o[2] = 4096; }   /* (no S T: an untextured item's) */
        else { l_why = 7; return 0; }
        memcpy(l_col[l_nv + j], lv2[b1][T + 8 + j], 16);
        for (int q = 0; q < 4; q++)                /* (they travel as int16: a stream whose values do not fit is not this path's) */
            if ((int32_t)lv2[b1][T + 8 + j][q] != (int16_t)lv2[b1][T + 8 + j][q] || (int32_t)lv2[b1][T + 72 + j][q] != (int16_t)lv2[b1][T + 72 + j][q]) { l_why = 8; return 0; }
        memcpy(l_pos[l_nv + j], lv2[b1][T + 40 + j], 16);
        memcpy(l_nrm[l_nv + j], lv2[b1][T + 72 + j], 16);
        float s = (float)(int32_t)o[0] / 4096.0f, t = (float)(int32_t)o[1] / 4096.0f;
        if (s < b->ext[0]) b->ext[0] = s;
        if (s > b->ext[1]) b->ext[1] = s;
        if (t < b->ext[2]) b->ext[2] = t;
        if (t > b->ext[3]) b->ext[3] = t;
    }
    uint32_t pk[3];
    cenv_picks(l_pos[l_nv], 16, n, pk);
    for (int q = 0; q < 3; q++) memcpy(b->pick[q], l_pos[l_nv + pk[q]], 16);
    l_nv += n;
    l_nb++;
    return 1;
}
/* the mesh's VIF stream (STCYCL, UNPACK V4-32 / V4-16 / V4-8 to TOPS, an MSCNT a batch): 0 = not this path's */
static int l_decode(uint32_t addr, uint32_t qwc, int untex)
{
    if (!ram_ok2(addr, 16 * qwc)) { l_why = 9; return 0; }
    const uint32_t *w = (const uint32_t *)(hle_ram + (addr & (HLE_RAM_SIZE - 1)));
    uint32_t nw = 4 * qwc, i = 0, ser = 1, cl = 0, wl = 0, cyc = 0;
    l_nb = l_ns = l_nv = 0;
    memset(lw2, 0, sizeof lw2);
    while (i < nw) {
        uint32_t c = w[i], cmd = (c >> 24) & 0xFF, num = (c >> 16) & 0xFF, imm = c & 0xFFFF;
        if (cmd == 0x00 || cmd == 0x10 || cmd == 0x11 || cmd == 0x13) { i++; continue; }
        if (cmd == 0x01) { cl = imm & 0xFF; wl = (imm >> 8) & 0xFF; cyc = 1; i++; continue; }
        if (cmd == 0x17) { if (!l_batch(ser, untex)) { l_why += 100; return 0; } ser++; i++; continue; }
        uint32_t f = cmd & 0x6F;
        if (cmd < 0x60 || cmd > 0x7F || (cmd & 0x10) || (f != 0x6C && f != 0x6D && f != 0x6E) || !cyc || cl != wl || !cl ||
            !(imm & 0x8000)) { l_why = 11; return 0; }
        uint32_t n = num ? num : 256, usn = (imm >> 14) & 1, a = imm & 0x3FF, b1 = (ser - 1) & 1;
        uint32_t vb = f == 0x6C ? 16 : f == 0x6D ? 8 : 4, words = (n * vb + 3) / 4;
        if (i + 1 + words > nw || a + n > 1024) { l_why = 12; return 0; }
        const uint8_t *src = (const uint8_t *)(w + i + 1);
        for (uint32_t k = 0; k < n; k++) {
            uint32_t *q = lv2[b1][a + k];
            if (f == 0x6C) memcpy(q, src + 16 * k, 16);
            else if (f == 0x6D) { int16_t h[4]; memcpy(h, src + 8 * k, 8); for (int e = 0; e < 4; e++) q[e] = usn ? (uint16_t)h[e] : (uint32_t)(int32_t)h[e]; }
            else { const uint8_t *bb = src + 4 * k; for (int e = 0; e < 4; e++) q[e] = usn ? bb[e] : (uint32_t)(int32_t)(int8_t)bb[e]; }
            lw2[b1][a + k] = ser;
        }
        i += 1 + words;
    }
    return l_nb != 0;
}
static uint32_t l_bytes(void)                      /* (a define's) */
{
    return (uint32_t)((sizeof(NenvLit) + l_nb * sizeof(CenvBatch) + l_ns * sizeof(CenvStrip) + 15u) & ~15u) +
           l_nv * (uint32_t)sizeof(NenvLitV);
}
/* the lit meshes the VIF1 side keeps (by id; a define rides in the pass record of its first draw): the game thread's
   table, dropped at a --cenv cache reset (map loads, changed data) and checked by a sample of each stream per draw */
typedef struct { uint32_t addr, qwc, gen, st; uint64_t h; } LtEnt;   /* st: 0 free, 1 defined in this pass's record, 2 kept */
static LtEnt lt[NENV_LIT_IDS];
static uint32_t lt_n, lt_pend[NENV_LIT_IDS], lt_np, lt_reset, lt_rsent;
static uint64_t lt_gen = ~0ull;
static uint64_t lt_hash(uint32_t addr, uint32_t qwc)
{
    const uint8_t *p = hle_ram + (addr & (HLE_RAM_SIZE - 1));
    uint64_t h = 1469598103934665603ull ^ qwc;
    const uint32_t step = qwc > 16 ? qwc / 16 : 1;
    for (uint32_t k = 0; k < qwc; k += step) { uint64_t w[2]; memcpy(w, p + 16u * k, 16); h = (h ^ w[0]) * 1099511628211ull; h = (h ^ w[1]) * 1099511628211ull; }
    uint64_t w[2]; memcpy(w, p + 16u * (qwc - 1), 16);
    return ((h ^ w[0]) * 1099511628211ull) ^ w[1];
}
static void lt_attempt(void)                       /* (a pass's item loop starts again: its defines are not sent) */
{
    for (uint32_t k = 0; k < lt_np; k++) lt[lt_pend[k]].st = 0;
    lt_np = 0;
    lt_rsent = 0;
}
static void lt_commit(void) { for (uint32_t k = 0; k < lt_np; k++) lt[lt_pend[k]].st = 2; lt_np = 0; if (lt_rsent) lt_reset = 0; lt_rsent = 0; }
/* the item's mesh: its id (*def 1: to be defined - l_decode ran), ~0u: not this path's */
#define LTH 4096                                   /* (water: the ids by address, open addressing; stale slots skipped) */
static uint16_t lt_h[LTH];                         /* id + 1 */
static uint32_t lt_hn;
static inline uint32_t lt_hs(uint32_t addr) { return ((addr >> 4) * 0x9E3779B1u) >> 20; }
static void lt_hput(uint32_t addr, uint32_t k)
{
    if (lt_hn >= LTH / 2) {                        /* (rebuild from the live ids) */
        memset(lt_h, 0, sizeof lt_h); lt_hn = 0;
        for (uint32_t j = 0; j < lt_n; j++) if (lt[j].st && j != k) { uint32_t s = lt_hs(lt[j].addr); while (lt_h[s]) s = (s + 1) & (LTH - 1); lt_h[s] = (uint16_t)(j + 1); lt_hn++; }
    }
    uint32_t s = lt_hs(addr);
    while (lt_h[s]) s = (s + 1) & (LTH - 1);
    lt_h[s] = (uint16_t)(k + 1); lt_hn++;
}
static uint32_t lt_get(uint32_t addr, uint32_t qwc, int untex, int *def)
{
    uint64_t gen = ff12_cenv_resets();
    if (gen != lt_gen) { memset(lt, 0, sizeof lt); memset(lt_h, 0, sizeof lt_h); lt_hn = 0; lt_n = 0; lt_np = 0; lt_gen = gen; lt_reset = 1; }
    if (!ram_ok2(addr, 16 * qwc) || !qwc) return ~0u;
    uint64_t h = lt_hash(addr, qwc);
    for (uint32_t s = lt_hs(addr); lt_h[s]; s = (s + 1) & (LTH - 1)) {
        const uint32_t k = lt_h[s] - 1u;
        if (lt[k].st && lt[k].addr == addr && lt[k].qwc == qwc && lt[k].gen == (uint32_t)untex) {
            if (lt[k].h == h) { *def = 0; return k; }
            if (lt[k].st == 1) return ~0u;         /* (changed within the pass: left to the original) */
            if (!l_decode(addr, qwc, untex)) { lt[k].st = 0; return ~0u; }
            lt[k].h = h; lt[k].st = 1; lt_pend[lt_np++] = k; *def = 1;   /* (the same id defined again) */
            return k;
        }
    }
    uint32_t k = 0;
    while (k < lt_n && lt[k].st) k++;              /* (a free slot, else a new one) */
    if (k >= NENV_LIT_IDS || !l_decode(addr, qwc, untex)) return ~0u;
    if (k == lt_n) lt_n++;
    lt[k].addr = addr; lt[k].qwc = qwc; lt[k].gen = (uint32_t)untex; lt[k].h = h; lt[k].st = 1;
    lt_hput(addr, k);
    lt_pend[lt_np++] = k;
    *def = 1;
    return k;
}
#define VMUL(a, b) vu0_fmac1(VU0_MUL, 0, (a), (b), 0, 0)
#define VMADD(acc, a, b) vu0_fmac1(VU0_MADD, (acc), (a), (b), 0, 0)
/* --ngloss (lane NGLOSS 2026-12-09): the flag-bit-8 items (VU1 entries 0x480 / 0x600 = f66ab's modules 0x29e / 0x30d,
   then the clipper 0x4d1: the floors' gloss / reflection layer, drawn over the item's own floor) on the native path.
   The positions, the colour (VF11 x the vertex colour), fog, strips and clipping are the plain loop's (module 0x114: the
   same vertex shader and matrix as the floor under it, so the same depth by construction - the GS path's integer Z made
   the gloss fail its Z GEQUAL in patches, bug FLOOR); only S T Q differ, made per vertex on the VIF1 side (draw_lit):
     0x29e (bit 29 clear): n = itof15(normal.xyz); st = VF08 n.x + VF09 n.y + VF10 n.z (MULAx, MADDAy, MADDz) + VF08.w,
           clamped to 0..1; Q = 1                                          (a sphere map of the view-space normal)
     0x30d (bit 29 set):   n' = VF08..10 x n; d = VF19 . n' ((x y) + z); r = 2n' d - VF19, r.y += 1; P = 1 / |r| (ERLENG);
           s = 0.5 + 0.5 r.x P, t = 0.5 + 0.5 r.z P (VF08.w = 0.5); Q = 1  (the camera's z axis VF19 = VU 12 reflected)
   VU 0..2 (VF08..10) as the item loop writes them (0x00269ea8-0x0026a07c): on a node change of a bit-8 item, bias
   0x004d0700 x (view 0x004a7a10 x the world rows) (bit 29: the world rows; VU 12 = the camera's row 2, 0x004a7a50 + 32),
   row 0's w := 0.5, three rows to VU 0; the next item without bit 8 puts the pass's VU 0..3 back (0x004d06c0's rows /
   the light, VU 3 = the tint). Plain floats on the VIF1 side (the VU's ERLENG / round-toward-zero not reproduced: S T
   within a small fraction of a texel). Bits: 1 entry 0x480 items, 2 entry 0x600 items; 0 = left to the original. */
int ff12_ngloss_opt = -1;
static int ngloss_on(void)
{
    static int s = -1;
    if (s < 0) {
        const char *e = getenv("FF12_NGLOSS");
        s = ff12_ngloss_opt >= 0 ? ff12_ngloss_opt : e ? atoi(e) : FF12_DEF_NGLOSS;
        LOG("NENV: --ngloss %d: flag bit 8 items (the gloss: entry 0x480 %s, entry 0x600 %s)\n", s,
            (s & 1) ? "native" : "original", (s & 2) ? "native" : "original");
    }
    return s;
}
static uint32_t g_vu[3][4], g_v12[4];             /* VU 0..2 as the item loop leaves them; VU 12 (bit 29) */
static int g_mod;                                  /* (the original's 460(sp): VU 0..2 hold a bit-8 item's rows) */
static void gl_vu0(int b29, uint32_t wp)
{
    uint32_t W[4][4];
    for (int r = 0; r < 4; r++) for (int q = 0; q < 4; q++) W[r][q] = gw(wp + 16u * (uint32_t)r + 4u * (uint32_t)q);
    if (b29) { for (int r = 0; r < 3; r++) for (int q = 0; q < 4; q++) g_vu[r][q] = W[r][q]; }
    else {
        uint32_t V[4][4], B[4][4], M[4][4];
        for (int r = 0; r < 4; r++) for (int q = 0; q < 4; q++) {
            V[r][q] = gw(0x004a7a10u + 16u * (uint32_t)r + 4u * (uint32_t)q);
            B[r][q] = gw(0x004d0700u + 16u * (uint32_t)r + 4u * (uint32_t)q);
        }
        for (int r = 0; r < 4; r++) for (int q = 0; q < 4; q++)   /* (VMULAx, VMADDAy, VMADDAz, VMADDw) */
            M[r][q] = VMADD(VMADD(VMADD(VMUL(V[0][q], W[r][0]), V[1][q], W[r][1]), V[2][q], W[r][2]), V[3][q], W[r][3]);
        for (int r = 0; r < 3; r++) for (int q = 0; q < 4; q++)
            g_vu[r][q] = VMADD(VMADD(VMADD(VMUL(B[0][q], M[r][0]), B[1][q], M[r][1]), B[2][q], M[r][2]), B[3][q], M[r][3]);
    }
    g_vu[0][3] = 0x3f000000u;                      /* (0x0026a018: 0.5) */
}
/* the decoded mesh with the item's lighting constants (its colour = VU 3, its world rows w = VU 48..50): a NenvLit in
   dyn_buf (its offset). The vertices are lit on the VIF1 side (draw_lit): the game thread binds Rabanastre. */
static uint32_t l_emit(const float cs[4], const float *wm, uint32_t id, int def, uint32_t mode)
{
    NenvLit *d = (NenvLit *)(dyn_buf + dyn_n);
    const uint32_t off = dyn_n;
    memset(d, 0, sizeof *d);
    d->id = id;
    d->flags = def ? LF_DEFINE : 0;
    d->mode = mode;
    if (mode == 1) { for (int q = 0; q < 4; q++) d->lp[q] = f32(g_lp[q]); gst[G_POINT]++; }
    if (mode >= 2) { for (int q = 0; q < 4; q++) d->lp[q] = f32(g_v12[q]); gst[mode == 3 ? G_GLOSS29 : G_GLOSS]++; }
    if (lt_reset && !lt_rsent) { d->flags |= LF_RESET; lt_rsent = 1; }   /* (the pass's first lit item) */
    for (int r = 0; r < 3; r++)                    /* VF05..07: MULAx / MADDAy / MADDz of VU 56..58 by world row r */
        for (int q = 0; q < 4; q++)
            d->n[r][q] = f32(VMADD(VMADD(VMUL(g_c56[0][q], u32f(wm[4 * r])), g_c56[1][q], u32f(wm[4 * r + 1])), g_c56[2][q], u32f(wm[4 * r + 2])));
    for (int r = 0; r < 3; r++) for (int q = 0; q < 4; q++) d->l[r][q] = f32(mode >= 2 ? g_vu[r][q] : g_l[r][q]);
    memcpy(d->l[3], cs, 16);
    gst[G_ITEMS]++;
    if (!def) { dyn_n += (uint32_t)sizeof *d; return off; }
    d->nb = l_nb; d->ns = l_ns; d->nv = l_nv;
    uint8_t *o = (uint8_t *)(d + 1);
    memcpy(o, l_b, l_nb * sizeof(CenvBatch)); o += l_nb * sizeof(CenvBatch);
    memcpy(o, l_s, l_ns * sizeof(CenvStrip)); o += l_ns * sizeof(CenvStrip);
    o = dyn_buf + ((o - dyn_buf + 15) & ~(ptrdiff_t)15);
    NenvLitV *v = (NenvLitV *)o;
    for (uint32_t j = 0; j < l_nv; j++) {
        NenvLitV *x = &v[j];
        memcpy(&x->x, l_pos[j], 16);
        for (int q = 0; q < 4; q++) { x->n[q] = (int16_t)l_nrm[j][q]; x->c[q] = (int16_t)l_col[j][q]; }
        x->s = (float)(int32_t)l_st[j][0] / 4096.0f; x->t = (float)(int32_t)l_st[j][1] / 4096.0f; x->q = (float)(int32_t)l_st[j][2] / 4096.0f;
        x->pad = 0.0f;
    }
    dyn_n += l_bytes();
    gst[G_DEFS]++;
    gst[G_VERTS] += l_nv;
    gst[G_STRIPS] += l_ns;
    return off;
}
/* the pass's constants of the lit loop (0x00269648-0x002697c4) */
static void l_pass(uint32_t light)
{
    for (int r = 0; r < 3; r++)
        for (int q = 0; q < 4; q++) {
            g_l[r][q] = gw(0x004d06c0u + 16u * (uint32_t)r + 4u * (uint32_t)q);
            g_c56[r][q] = q ? g_l[r][q] : gw(0x004a7a50u + 32u + 4u * (uint32_t)r);
        }
    if (light) {                                   /* fn_0039ad48's result (the entry + 0x10): VU 2 = (+0x10) xyz * (+0xc)^2,
                                                      w 0 (0x00269768, 0x0026978c-0x002697a8); VU 5 = (+0x20) (0x00269784) */
        uint32_t f2 = fpu_mul(gw(light + 0x0c), gw(light + 0x0c));
        for (int q = 0; q < 3; q++) g_l[2][q] = VMUL(gw(light + 0x10 + 4u * (uint32_t)q), f2);
        g_l[2][3] = 0;
        for (int q = 0; q < 4; q++) g_lp[q] = gw(light + 0x20 + 4u * (uint32_t)q);
    }
}

/* the pass: 1 = drawn here (--nenv 1), 0 = the original runs (a fallback, or --nenv 2) */
extern int ff12_nvis;
/* --ncdbg 16 (lane NENVLOOP, debug, measurement only): the item loop run again with its DECISIONS (texture, mesh,
   morph, lit lookups and the fallbacks) replayed from the first run: the build part alone made twice (the price of
   moving it); lit defines and morph vertices are not made again */
typedef struct { uint32_t fb, ntex, desc, id, dyn, lid, lmode, addr; int32_t lit, ldef, skip; } NDec;
static NDec *ndec;
void ff12_nvis_begin(R5900Ctx *c, uint32_t obj);
int ff12_nvis_fast(uint32_t ix, uint32_t item, uint32_t inst, uint32_t mtab, uint32_t mats);
long long ff12_nvisprof;
uint64_t ff12_mono_us(void);   /* (pack_main.c; was the pacing clock) */
uint32_t ff12_nvis_cs(void);
int ff12_nenv_draw(R5900Ctx *c, uint32_t obj, uint32_t pass)
{
    int mode = ff12_nenv_mode();
#ifndef HLE_VITA
    {   /* (host: draws of a pass per cull) */
        static uint32_t lcs[2], lobj[2], again, tot; static uint64_t lra;
        uint32_t cs = ff12_nvis_cs();
        tot++;
        if (pass < 2 && cs && lcs[pass] == cs && lobj[pass] == obj && again++ < 10)
            LOG("NENV f%llu: pass %u of obj %08x drawn again without a cull (ra %08llx, before %08llx; %u of %u)\n", (unsigned long long)hle_frame, pass, obj,
                (unsigned long long)c->r[31].d[0], (unsigned long long)lra, again, tot);
        if (pass < 2) { lcs[pass] = cs; lobj[pass] = obj; }
        lra = c->r[31].d[0];
    }
#endif
#ifndef HLE_VITA
    {   /* host debug FF12_NENV_DUMP=<frame>:<dir>: guest RAM and the scratchpad at the first env pass from that frame */
        static long long df = -2; static char dd[256];
        if (df == -2) { const char *e = getenv("FF12_NENV_DUMP"); df = -1; if (e && sscanf(e, "%lld:%255s", &df, dd) != 2) df = -1; }
        if (df >= 0 && (long long)hle_frame >= df) {
            char pth[300]; snprintf(pth, sizeof pth, "%s/ram_%lld.bin", dd, df);
            FILE *f = fopen(pth, "wb"); if (f) { fwrite(hle_ram, 1, hle_ram_end, f); fwrite(hle_spr, 1, HLE_SPR_SIZE, f); fclose(f); }
            LOG("NENV: RAM dump at frame %llu -> %s\n", (unsigned long long)hle_frame, pth);
            df = -1;
        }
    }
#endif
    if (!mode || pass > 1 || !obj) return 0;
    st_log();
    r_init();
    st[S_CALLS]++;
    serial++;
    mk_sweep();
    const uint32_t list = obj + 0x160 + 16 * pass;
    uint32_t count = gw(list + 8);
    if (!gw(obj + 0x114) || !gw(obj + 0x19c) || !count) {   /* (the original returns at once) */
        if (mode != 1) return 0;
        st[S_EMPTY]++;
        charge(c, 0, 0);
        return 1;
    }
    if (count > 65536) return 0;
    uint8_t eep0 = ff12_eep_sub;
    NE(EEP_S_NE_BEGIN);
    ff12_cenv_nenv_begin(obj);
    NE(EEP_S_NE_ITEM);
    /* the pass's constants (0x002694f8-0x0026997c) */
    float tint[4];
    g16f(tint, 0x004a7ee0u, 4);                    /* G + 0xe0: the global tint (fn_002663a0) */
    const float w0 = tint[3];
    const int32_t aref0 = (int32_t)(w0 * 64.0f);   /* fn_00267648: 0x00576284, 0x00576290, 0x00576298 */
    const uint32_t prbase = w0 < f32(0x3f7fbe76u) ? 72u : 8u;
    const float fscale = w0;
    const uint32_t fogen = gw(0x004a7decu);
    uint32_t light5 = 0, lightp = 0;               /* fn_0039ad48: a type-5 entry in the list at [0x00581d88] */
    for (uint32_t e = gw(0x00581d88u), k = 0; e && k < 4096; e = gw(e + 0x0c), k++)
        if (gb(e + 0x13) == 5) { light5 = 1; lightp = e + 0x10; break; }
#ifndef HLE_VITA
    if (light5 && getenv("FF12_V1DUMP")) { static int nl; if (nl++ < 4)   /* (water: the type-5 light's entry) */
        for (int q = -1; q < 4; q++) LOG("V1DUMP light f%llu lightp %08x %+d: %08x %08x %08x %08x | %g %g %g %g\n", (unsigned long long)hle_frame, lightp, 16 * q,
            gw(lightp + 16 * q), gw(lightp + 16 * q + 4), gw(lightp + 16 * q + 8), gw(lightp + 16 * q + 12),
            f32(gw(lightp + 16 * q)), f32(gw(lightp + 16 * q + 4)), f32(gw(lightp + 16 * q + 8)), f32(gw(lightp + 16 * q + 12))); }
#endif
    const int glow = mode == 1 ? nglow_on() : 0;
    const int gloss = mode == 1 ? ngloss_on() : 0;
    const int hyb = mode == 1 ? hybord_on() : 0;
    if (hyb && !r_pos && !(r_pos = malloc((size_t)MAXI * sizeof *r_pos))) { LOG("NENV: no memory\n"); abort(); }
    if (glow || gloss) l_pass(lightp);
    for (int q = 0; q < 4; q++) g_v12[q] = gw(0x004a7a70u + 4u * (uint32_t)q);   /* (the pass's camera copy, row 2) */
    uint64_t gmask = 0;                            /* fn_00266730 */
    {
        const uint32_t G = 0x004a7e00u;
        if (gw(G + 0x398)) {
            gmask = gd(G + 0x3a8);
            if (gw(G + 0x414)) gmask = (gmask | gd(G + 0x3b8)) & ~gd(G + 0x3b0);
            gmask = (gmask | gd(G + 0x3e0)) & ~gd(G + 0x3d8);
        }
    }
    const uint32_t items = gw(list), codes = gw(list + 4);
    const uint32_t itab = gw(obj + 0x12c), mtab = gw(obj + 0x130), itb = gw(obj + 0x150), mats = gw(obj + 0x158);
    const uint32_t ntab = gw(obj + 0x148), stab = gw(obj + 0x15c);
    uint32_t drawn = 0, why = ~0u;
    const int nv16 = (ff12_nvis & 16) != 0;       /* --nvis 16: the cull wrote no codes; visibility decided here */
    if (nv16) ff12_nvis_begin(c, obj);
    if (nv16 && ff12_nvisprof < 0 && (long long)hle_frame >= -ff12_nvisprof) {   /* --nvisprof -F (debug): one pass's calls
                                                      timed as a whole, cold then warm (no timer between calls) */
        ff12_nvisprof = 0;
        uint64_t t[4]; uint32_t nl = 0, cul = 0;
        for (int r = 0; r < 3; r++) {
            t[r] = ff12_mono_us();
            for (uint32_t i = 0; i < count; i++) {
                if (((gh(codes + 2 * (i >> 3)) >> (2 * (i & 7))) & 3) >= 2) continue;
                const uint32_t ix = gh(items + 2 * i);
                int v = ff12_nvis_fast(ix, itab + 48 * ix, itb + 96 * ix, mtab, mats);
                if (!r) { nl++; cul += !v; }
            }
        }
        t[3] = ff12_mono_us();
        LOG("NVISPROF2 f%llu: pass of %u listed (%u culled): run 1 (cold) %.3f us a call, run 2 %.3f, run 3 %.3f\n",
            (unsigned long long)hle_frame, nl, cul, (double)(t[1] - t[0]) / nl, (double)(t[2] - t[1]) / nl, (double)(t[3] - t[2]) / nl);
    }
    extern int ff12_ncdbg, ff12_nenvloop;
    const int nlp = ff12_nenvloop;
    int rep2 = 0;                                  /* (--ncdbg 16: this run replays the first run's decisions) */
    uint32_t dyn_end1 = 0;
    if ((ff12_ncdbg & 16) && !ndec && !(ndec = malloc(65536 * sizeof *ndec))) { LOG("NENV: no memory\n"); abort(); }
    for (int again = 0; again < 2; again++) {
        uint64_t resets = ff12_cenv_resets();
        if (!rep2) { lt_attempt(); mk_attempt(); }
        r_n = r_nm = r_nl = 0;
        dyn_n = rep2 ? dyn_end1 : 0;
        f_n = 0;
        if (!++mt_g) { memset(mt_gen, 0, sizeof mt_gen); mt_g = 1; }
        drawn = 0;
        why = ~0u;
        /* the item loop's state (the original's stack slots) */
        int32_t last_mat = -1, last_prod = -1, last_node = -1, last_s7 = -1;
        uint32_t last_bound = 0, last_var = 255, last_lod = 0;
        int32_t last_s1 = -1;
        int last_cond = 0, last_uv = 0;
        memcpy(g_vu, g_l, sizeof g_vu); g_mod = 0;
        memset(fx, 0, sizeof fx);
        float sp76 = w0;
        for (uint32_t i = 0; i < count; i++) {
            NE(EEP_S_NE_HEAD);
            if ((nlp & 2) && !(i & 7) && i + 8 <= count && (gh(codes + 2 * (i >> 3)) & 0xAAAAu) == 0xAAAAu) { i += 7; continue; }   /* (--nenvloop 2:
                                                      eight items not drawn - every code >= 2 - at once) */
            uint32_t code = (gh(codes + 2 * (i >> 3)) >> (2 * (i & 7))) & 3;
            if (code >= 2) continue;
            const uint32_t idx = gh(items + 2 * i), item = itab + 48 * idx, inst = itb + 96 * idx;
            if (nv16) {
                NE(EEP_S_NE_VIS);
                if (ff12_nvisprof > 0 && (long long)hle_frame >= ff12_nvisprof) {   /* --nvisprof F (debug): 200 passes' calls timed */
                    static uint64_t pus, pn, pz, pcul, pass0;
                    static uint32_t lastser;
                    uint64_t t0 = ff12_mono_us();
                    int v = ff12_nvis_fast(idx, item, inst, mtab, mats);
                    uint64_t t1 = ff12_mono_us();
                    uint64_t t2 = ff12_mono_us();
                    pus += t1 - t0; pz += t2 - t1; pn++; pcul += !v;
                    if (serial != lastser) { lastser = serial; if (++pass0 > 100) {
                        LOG("NVISPROF f%llu: %llu calls (culled %llu) in 100 passes: %.3f us a call (timer pair %.3f us)\n",
                            (unsigned long long)hle_frame, (unsigned long long)pn, (unsigned long long)pcul, (double)(pus - pz) / pn, (double)pz / pn);
                        ff12_nvisprof = 0; } }
                    if (!v) continue;
                } else
                if (!ff12_nvis_fast(idx, item, inst, mtab, mats)) continue;
            }
            drawn++;
            for (uint32_t j = i + 1; j < count && j < i + 16; j++)   /* (the next drawn item's records, ahead of use) */
                if (((gh(codes + 2 * (j >> 3)) >> (2 * (j & 7))) & 3) < 2) {
                    uint32_t nx = gh(items + 2 * j);
                    __builtin_prefetch(hle_ram + ((itab + 48 * nx) & (HLE_RAM_SIZE - 1)));
                    __builtin_prefetch(hle_ram + ((itb + 96 * nx) & (HLE_RAM_SIZE - 1)));
                    __builtin_prefetch(hle_ram + ((itb + 96 * nx + 64) & (HLE_RAM_SIZE - 1)));
                    break;
                }
            if ((ff12_morphpf & 1) && mode == 1) morph_pf(i, count, codes, items, itab, mtab);   /* (--morphpf 1, batch 3 J2) */
            const uint32_t flags = gw(item + 0x0c);
            const int32_t mi = (int16_t)gh(item);
            const uint32_t t0 = gw(mtab + 4 * (uint32_t)(mi + 1)) & 0xFFFFFF, t1 = gw(mtab + 4 * (uint32_t)(mi + 2)) & 0xFFFFFF;
            const uint32_t mesh = mtab + 16 * t0, qwc = t1 - t0 - 4;
            if ((ff12_morphpf & 2) && mode == 1) morph_pf_cur(mesh, qwc);   /* (--morphpf 2, batch 3 J2) */
            if ((nlp & 4) && !rep2 && (flags & ((1u << 7) | (1u << 8) | 0x8000u)) && qwc && qwc <= 0x100000u && ram_ok2(mesh + 0x40, 16 * qwc)) {
                /* (--nenvloop 4: a lit / gloss candidate's lt_hash sample lines asked for now - before its texture -
                   as --morphpf 2 does for the morph meshes; reads only) */
                const uint8_t *lp = hle_ram + ((mesh + 0x40) & (HLE_RAM_SIZE - 1));
                const uint32_t step = qwc > 16 ? qwc / 16 : 1;
                for (uint32_t k = 0; k < qwc; k += step) __builtin_prefetch(lp + 16u * k);
                __builtin_prefetch(lp + 16u * (qwc - 1));
            }
            if (nlp & 8) {                         /* (--nenvloop 8: this item's output slots asked for: r_it, r_mat, dyn) */
                const char *pi = (const char *)&r_it[r_n < MAXI ? r_n : 0], *pm = (const char *)&r_mat[r_nm < MAXM ? r_nm : 0];
                for (int q = 0; q < (int)sizeof(NenvItem); q += 32) __builtin_prefetch(pi + q);
                for (int q = 0; q < (int)sizeof(NenvMat); q += 32) __builtin_prefetch(pm + q);
                if (dyn_n + 192 <= DYN_CAP) for (int q = 0; q < 192; q += 32) __builtin_prefetch(dyn_buf + dyn_n + q);
            }
            /* an item this path does not draw is left to the original (the pass's other items hidden from it); the
               state below still follows it, as the original's own loop does */
            uint32_t fb = 0, desc = 0, ntex = 0, id = ~0u;
            uint32_t dyn = ~0u;
            int lit = 0, ldef = 0;
            uint32_t lmode = 0;
            uint32_t lid = ~0u;
            NDec *dd = (ff12_ncdbg & 16) ? &ndec[i] : NULL;
            if (rep2) {
                if (dd->skip) continue;
                fb = dd->fb; desc = dd->desc; ntex = dd->ntex; id = dd->id; dyn = dd->dyn; lid = dd->lid; lmode = dd->lmode;
                lit = dd->lit; ldef = dd->ldef;
            } else {
            if (dd) dd->skip = 1;
            NE(EEP_S_NE_TEX);
            ntex = ff12_cenv_item_tex(obj, item, inst, &desc);
            NE(EEP_S_NE_MESH);
            if (gw(mesh + 0x30)) {                 /* a morph mesh: entry 0x228 only (bits 7 / 8: 0x3c0 / 0x540) */
                m_why = (flags & ((1u << 7) | (1u << 8))) ? 5 : 6;
                if (!(flags & ((1u << 7) | (1u << 8))) && ntex != ~0u) {
                    if (r_n < MAXI) { NE(EEP_S_NE_MHASH); dyn = morph_dyn(mesh, gw(inst + 0x50), qwc, mode == 1); NE(EEP_S_NE_MESH); }
                    else m_why = 4;
                }
                if (dyn == ~0u) { fb = S_FB_SPECIAL; sp_why[m_why]++; }
                else { sp_why[gw(mesh + 0x30) == 2 ? 7 : gw(mesh + 0x30) == 3 ? 8 : 0]++; id = NENV_DYN; }
            }
            else if (((glow & 1) && (flags & (1u << 7)) && !(flags & (1u << 8)) && !(light5 && (flags & 0x8000)) && ntex != ~0u) ||
                     ((glow & 2) && light5 && (flags & 0x8000) && ntex != ~0u)) {
                lmode = light5 && (flags & 0x8000);     /* (water: entry 0x798, module 0x443 - before bits 7 / 8) */
                NE(EEP_S_NE_LIT); lid = lt_get(mesh + 0x40, qwc, ntex == 0, &ldef); NE(EEP_S_NE_MESH);   /* (glow1: entry 0x300) */
                if (lid == ~0u) { fb = S_FB_ENTRY; gst[G_FB_FORMAT]++;
                    static unsigned nw; if (nw++ < 20) LOG("NENV f%llu: lit mesh %08x qwc %u not decoded (why %d)\n", (unsigned long long)hle_frame, mesh + 0x40, qwc, l_why); }
                else if (r_n >= MAXI || dyn_n + (ldef ? l_bytes() : (uint32_t)sizeof(NenvLit)) > DYN_CAP) {
                    fb = S_FB_ENTRY; gst[G_FB_ROOM]++;
                    if (ldef) { lt[lid].st = 0; lt_np--; }   /* (not sent: its define with it) */
                }
                else { lit = 1; id = NENV_LIT; }
            }
            else if ((flags & (1u << 8)) && !(light5 && (flags & 0x8000)) && (gloss & ((flags >> 29) & 1 ? 2 : 1)) && ntex != ~0u) {
                lmode = 2 + ((flags >> 29) & 1);   /* (--ngloss: entry 0x480 / 0x600; no S T in the stream) */
                NE(EEP_S_NE_LIT); lid = lt_get(mesh + 0x40, qwc, 1, &ldef); NE(EEP_S_NE_MESH);
                if (lid == ~0u) { fb = S_FB_ENTRY; gst[G_FB_FORMAT]++; ent_why[1]++;
                    static unsigned nw; if (nw++ < 20) LOG("NENV f%llu: gloss mesh %08x qwc %u not decoded (why %d)\n", (unsigned long long)hle_frame, mesh + 0x40, qwc, l_why); }
                else if (r_n >= MAXI || dyn_n + (ldef ? l_bytes() : (uint32_t)sizeof(NenvLit)) > DYN_CAP) {
                    fb = S_FB_ENTRY; gst[G_FB_ROOM]++; ent_why[1]++;
                    if (ldef) { lt[lid].st = 0; lt_np--; }
                }
                else { lit = 1; id = NENV_LIT; }
            }
            else if ((flags & ((1u << 7) | (1u << 8))) || (light5 && (flags & 0x8000))) {
                fb = S_FB_ENTRY;
                ent_why[(flags >> 7) & 1 ? 0 : (flags >> 8) & 1 ? 1 : 2]++;   /* (bit 7: entry 0x300 - glow1 draws those unless --nglow 0 -, bit 8: 0x480 / 0x600, the type-5 light: 0x798) */
#ifndef HLE_VITA
                static int drop = -1;                  /* (host debug FF12_C4_DROP7=1: those items not drawn at all - what are they?) */
                if (drop < 0) { const char *e = getenv("FF12_C4_DROP7"); drop = e && atoi(e); }
                if (drop) { NE(EEP_S_NE_ITEM); continue; }
#endif
            }
            else if (dyn != ~0u) {}
            else if (ntex == ~0u) fb = S_FB_TEX;
            else {                                 /* the item's mesh id: its memo (same cache generation, looked up
                                                      through the cache - its sample check - within 16 passes) */
                IMemo *im = idx < IM_N ? &imemo[idx] : NULL;
                uint64_t gen = ff12_cenv_resets();
                if (im && im->gen == gen + 1 && im->addr == mesh + 0x40 && im->qwc == qwc && im->tex == (ntex != 0) &&
                    serial - im->call < 16u) id = im->id;
                else {
                    id = ff12_cenv_mesh_id(mesh + 0x40, qwc, ntex != 0);
                    if (im && id != ~0u) { im->gen = gen + 1; im->addr = mesh + 0x40; im->qwc = qwc; im->tex = ntex != 0; im->id = id; im->call = serial; }
                }
                if (id == ~0u) fb = S_FB_MESH;
            }
            if (fb) {}
            else if (r_n >= MAXI) fb = S_FB_MESH;
            if (dd) { dd->skip = 0; dd->fb = fb; dd->desc = desc; dd->ntex = ntex; dd->id = id; dd->dyn = dyn; dd->lid = lid;
                      dd->lmode = lmode; dd->lit = lit; dd->ldef = ldef; }
            }
            NE(EEP_S_NE_ITEM);
            NenvItem tmp, *it = fb ? &tmp : &r_it[r_n++];
            if (hyb && !fb) r_pos[r_n - 1] = (uint16_t)i;
            memset(it, 0, sizeof *it);
            if (fb) {
                st[fb]++;
                if (f_n < MAXI) f_i[f_n++] = i;
                static unsigned nl;
                if (nl++ < 30)
                    LOG("NENV f%llu: pass %u item %u (#%u) to the original: %s (mesh %08x +0x30 %08x, flags %08x, "
                        "descriptor %08x: PSM %02x %ux%u of %ux%u)\n", (unsigned long long)hle_frame, pass, idx, i,
                        fb == S_FB_SPECIAL ? "special mesh" : fb == S_FB_ENTRY ? "VU1 entry" : fb == S_FB_TEX ?
                        "texture" : "mesh", mesh, gw(mesh + 0x30), flags, desc, desc ? gb(desc) : 0,
                        desc ? gh(desc + 6) : 0, desc ? gh(desc + 8) : 0, desc ? 1u << (gb(desc + 3) & 15) : 0,
                        desc ? 1u << (gb(desc + 4) & 15) : 0);
            }
            it->id = id; it->ntex = ntex; it->addr = dyn != ~0u ? dyn : mesh + 0x40; it->qwc = qwc; it->idx = idx;
            /* the material, the product, the node: the header's inputs (0x00269bcc-0x00269c98, 0x00269ea8-0x0026a050) */
            const uint32_t matidx = gh(item + 0x14), mat = mats + 208 * matidx;
            int trig = 0;
            if ((int32_t)matidx != last_mat) { last_mat = (int32_t)matidx; last_prod = -1; trig = 1; }
            const int32_t prod = (int32_t)gb(item + 0x1e) * (int32_t)gb(item + 0x1f);
            if (prod != last_prod) { last_prod = prod; trig = 1; }
            if (last_bound != desc) last_node = -1;
            const int32_t node = (int16_t)gh(item + 2);
            int g_rest = 0;
            if (gloss) {                           /* (0x00269ea8-0x0026a07c: VU 0..2 for the bit-8 items) */
                const int b8 = (flags >> 8) & 1;
                if (b8 && node != last_node) { gl_vu0((flags >> 29) & 1, gw(inst + 0x58)); g_mod = 1; }
                if (g_mod && !b8) { memcpy(g_vu, g_l, sizeof g_vu); g_mod = 0; g_rest = 1; }
            }
            if (node != last_node) { last_node = node; trig = 1; }
            NE(EEP_S_NE_MAT);
            if (trig || !r_nm) {
                if (r_nm >= MAXM) { why = S_FB_MESH; break; }   /* (never: one a drawn item at most) */
                NenvMat *m = &r_mat[r_nm++];
                uint32_t key = matidx << 16 ^ (uint32_t)prod, s = (key * 0x9E3779B1u) >> 22;
                while (mt_gen[s] == mt_g && mt_key[s] != key) s = (s + 1) & (MTN - 1);
                if (mt_gen[s] != mt_g) {           /* (a new (material, product) in this pass) */
                    if (r_nl >= MAXL || r_nl >= MTN / 2) { why = S_FB_MESH; break; }
                    NenvMtl *l = &r_mtl[r_nl];
                    g16f(l->m44, mat + 0x80, 16);
                    l->m44[14] = l->m44[14] + (float)prod;   /* (VU 47.z: row 3 z + the product, an FPU add) */
                    g16f(l->m60, mat + 0x40, 16);
                    mt_gen[s] = mt_g; mt_key[s] = key; mt_val[s] = r_nl++;
                }
                m->mtl = mt_val[s];
                g16f(m->w, gw(inst + 0x58), 16);
                st[S_MATS]++;
            }
            it->mat = r_nm - 1;
            NE(EEP_S_NE_ITEM);
            /* the UV scroll and the controller's colour (0x00269c9c-0x00269d14) */
            const uint32_t ctrl = gw(inst + 0x50);
            int cctl = 0;
            if (ctrl) {
                uint32_t v1 = gw(ctrl + 0x40), p;
                if (v1 & 0x400) { p = gw(ctrl + 0x94); it->uv[0] = p ? f32(gw(p)) : 0.0f; }
                if (v1 & 0x800) { p = gw(ctrl + 0x98); it->uv[1] = p ? -f32(gw(p)) : 0.0f; }
                cctl = (v1 & 0x2f000) != 0;
            }
            /* the mode, the visibility group, the node scalar (0x00269bd0, 0x00269d40-0x00269e60) */
            uint32_t s6 = (flags >> 1) & 7, a4 = gb(item + 0x17);
            int hidden = 0;
            const uint32_t grp = gb(item + 0x1c);
            if (grp != 255 && grp != 0 && !((gmask >> (grp & 63)) & 1)) { hidden = 1; if (!s6) s6 = 1; }
            int32_t s7 = -1;
            if (flags & (1u << 30)) s7 = (int16_t)gh(ntab + 16 * (uint32_t)node + 2);
            int nodechg = 0;
            if (s7 != last_s7) {
                sp76 = s7 >= 0 ? f32(gw(stab + 12 * (uint32_t)s7 + 8)) : w0;
                last_s7 = s7;
                nodechg = 1;
            }
            if (s7 >= 0 && sp76 < 1.0f) { s6 = 1; a4 = 1; }
            /* fn_002677e0(ctx, s6, bit 6, bit 28 | bit 10, desc != 0, bit 12, bits 16-17, clamp, a4) */
            const uint32_t a2 = (flags >> 6) & 1, a3 = ((flags >> 28) & 1) | ((flags >> 10) & 1), t1b = (flags >> 12) & 1;
            const uint32_t t2 = (flags >> 16) & 3, nf = ~flags;
            const uint32_t clamp = ((nf & 0x10) ? 1u : 0u) | ((nf & 0x20) ? 4u : 0u);
            uint32_t test = a3 ? 0x30000u : 0x50000u, prmode = prbase;
            int32_t aref = a4 ? (int32_t)((float)(int32_t)a4 * fscale) : (int32_t)(fscale * 96.0f);
            if (t2 == 2) { prmode |= 0x40; test |= 0x1001; }
            if (a3) test |= 0x1001;
            else if (s6) test |= ((uint32_t)aref << 4) | 0x100b;
            else if (t2 == 0) test |= ((uint32_t)aref0 << 4) | 0xb;
            if (fogen && t1b) prmode |= 0x20;
            if (desc) prmode |= 0x10;
            if (s6) prmode |= 0x40;
            if (a2) prmode |= 0x80;
            it->prmode = prmode; it->test = test; it->clamp = clamp;
            it->alpha = gd(0x004d0678u + 8 * s6);
            if (desc)                              /* TEX0 as fn_0026c7b0 makes it, TBP / CBP the env slots' base, no CLD */
                it->tex0 = (uint64_t)gb(desc + 2) << 14 | (uint64_t)gb(desc) << 20 | (uint64_t)gb(desc + 3) << 26 |
                           (uint64_t)gb(desc + 4) << 30 | 1ull << 34;
            if (trig) fx[FX_TRIG]++;
            if (grp != 255 && grp != 0) fx[FX_GRP]++;
            if (desc) {                            /* the bind (0x0026a228-0x0026a5c4): its count, levels, uploads */
                uint32_t lod = gb(item + 0x16), var = gb(item + 0x1d);
                int32_t s1b = (int32_t)(nf & 0x200);
                if (lod != last_lod) { last_lod = lod; if (lod) fx[FX_LOG]++; last_bound = 0; }
                if (last_bound == desc && (var != last_var || s1b != last_s1)) last_bound = 0;
                if (last_bound != desc) {
                    fx[FX_BIND]++;
                    int32_t lv = (int8_t)gb(desc + 5);
                    if (lv >= 8) lv = 7;
                    if (lv > 0) fx[FX_LEV] += (uint32_t)lv;
                    if (gw(desc + 0x1c)) fx[FX_HDR] += lv > 0 ? (uint32_t)lv : 0;
                    if (gb(desc) == 0x13 || gb(desc) == 0x14) fx[FX_CLUT]++;
                    last_var = var; last_s1 = s1b;
                }
                last_bound = desc;
            }
            /* VU 3: the colour when the item asks for one, else the tint (0x0026a054-0x0026a1c0) */
            float tw[4] = {tint[0], tint[1], tint[2], sp76};
            int cond = ((flags >> 13) & 1) || cctl || hidden || nodechg;
            const int sent3 = cond || last_cond;
            if (sent3) fx[FX_COL]++;
            last_cond = cond;
            { int uvs = ctrl && (gw(ctrl + 0x40) & 0xc00); if (uvs || last_uv) fx[FX_UV]++; last_uv = uvs; }
            NE(EEP_S_NE_COL);
            if (cond) {
                float col[4];
                g16f(col, inst + 0x40, 4);
                if (cctl)
                    for (int q = 0; q < 4; q++) {
                        uint32_t p = gw(ctrl + 0xa0 + 4 * (uint32_t)q);
                        float cv = p ? f32(gw(p)) : f32(gw(ctrl + 0x50 + 4 * (uint32_t)q));
                        col[q] = f32(vu0_fmac1(VU0_MUL, 0, u32f(col[q]), u32f(cv), 0, 0));
                    }
                for (int q = 0; q < 4; q++) col[q] = f32(vu0_fmac1(VU0_MUL, 0, u32f(col[q]), u32f(tw[q]), 0, 0));
                if (hidden) col[3] = col[3] * f32(gw(0x004a82d8u + 4 * grp));
                memcpy(it->cs, col, 16);
            } else if (g_rest && !sent3) memcpy(it->cs, tint, 16);   /* (VU 3 put back with VU 0..2: the tint) */
            else memcpy(it->cs, tw, 16);
            if (lit && lmode >= 2) it->uv[0] = it->uv[1] = 0.0f;   /* (the gloss modules do not add VF24) */
#ifndef HLE_VITA
            if (lit && lmode >= 2) { static int zt = -1; if (zt < 0) { const char *e = getenv("FF12_NGLOSS_ZT"); zt = e ? atoi(e) : 0; }
                if (zt == 1) it->test = (it->test & ~0x60000u) | 0x20000u;   /* (host debug: the gloss's depth test ALWAYS) */
                if (zt == 2) it->test &= ~1u; }                               /* (host debug: no alpha test) */
#endif
            if (lit) {                             /* glow1: the lit colours made here, the colour scale 1 */
                NE(EEP_S_NE_LEMIT);
                if (rep2 && (ldef || dyn_n + (uint32_t)sizeof(NenvLit) > DYN_CAP)) it->addr = dd->addr;   /* (--ncdbg 16: a define not made again) */
                else it->addr = l_emit(it->cs, r_mat[it->mat].w, lid, ldef, lmode);
                if (dd && !rep2) dd->addr = it->addr;
                for (int q = 0; q < 4; q++) it->cs[q] = 1.0f;
            }
            NE(EEP_S_NE_ITEM);
        }
        if ((ff12_ncdbg & 4) && !again && why == ~0u) continue;   /* (--ncdbg 4, lane NC: the loop again) */
        if ((ff12_ncdbg & 16) && !again && why == ~0u && ff12_cenv_resets() == resets) { rep2 = 1; dyn_end1 = dyn_n; continue; }
        if (why != ~0u || ff12_cenv_resets() == resets) break;
        st[S_AGAIN]++;                             /* (a cache reset on the way dropped ids named above: again) */
    }
    NE(EEP_S_NE_EMIT);
    if (why != ~0u || (!r_n && f_n)) { lt_attempt(); mk_attempt(); NE0(eep0); st[S_FALLBACK]++; if (why != ~0u) st[why]++; return 0; }
    st[S_ITEMS] += count;
    last_count = count; last_drawn = drawn; last_pass = pass;
    memcpy(lfx, fx, sizeof fx);
    st[S_DRAWN] += drawn;
    /* the record */
    NenvHdr *h = (NenvHdr *)rb;
    memset(h, 0, sizeof *h);
    h->kind = CR_NENV; h->n = r_n; h->nmat = r_nm; h->nmtl = r_nl; h->pass = pass; h->serial = serial;
    h->flags = (mode == 2 ? NF_CHECK : 0) | (gw(obj + 0xe0) == 1 ? NF_ZMSK : 0) | (fogen ? NF_FOG : 0);
    h->zbuf = gd(0x004a7b78u);
    h->fogcol = gw(0x004a7dd4u);
    {   /* --fog: render mode 1's VF13 (VU1 qw 8) as fn_0025ea68 makes it from the fog block at 0x004a7dc8: x = 255 - FOGCOL's
           top byte, y 0, z = 255 / (far - near), w = far (far, near: the block's words +8, +4); BeNative.fog's y 1 = set */
        int32_t fa = (int32_t)gw(0x004a7dd0u), ne = (int32_t)gw(0x004a7dccu);
        h->fog[0] = (float)(255 - (int32_t)gb(0x004a7dd7u));
        h->fog[1] = 1.0f;
        h->fog[2] = fa != ne ? 255.0f / (float)(fa - ne) : 3.40282347e38f;   /* (the EE's division by 0: the largest float -
                                                      host check against the VU's VF13: exact, 256586 calls) */
        h->fog[3] = (float)fa;
    }
    h->tbp = gw(0x004a84d4u) & 0x3FFF;
    for (uint32_t k = 0; k < r_n; k++) r_it[k].tex0 |= (uint64_t)h->tbp | (uint64_t)h->tbp << 37;
    uint8_t *o = rb + sizeof *h;
    memcpy(o, r_it, r_n * sizeof(NenvItem)); o += r_n * sizeof(NenvItem);
    memcpy(o, r_mat, r_nm * sizeof(NenvMat)); o += r_nm * sizeof(NenvMat);
    memcpy(o, r_mtl, r_nl * sizeof(NenvMtl)); o += r_nl * sizeof(NenvMtl);
    h->ndyn = dyn_n;
    if (dyn_n > dyn_peak) dyn_peak = dyn_n;
    memcpy(o, dyn_buf, dyn_n); o += dyn_n;
    int segd = 0;
    if (hyb && f_n && mode == 1) {                 /* (--hybord: the segments in list order; the parts go out in ff12_nenv_seg) */
        hs_n = 0;
        for (uint32_t a = 0, b = 0; a < r_n || b < f_n;) {
            const int left = b < f_n && (a >= r_n || f_i[b] < r_pos[a]);
            if (!hs_n || hs_kind[hs_n - 1] != (uint32_t)left) {
                if (hs_n >= HS_MAX) { hs_n = 0; break; }
                hs_kind[hs_n] = (uint32_t)left; hs_a[hs_n] = hs_b[hs_n] = left ? b : a; hs_n++;
            }
            hs_b[hs_n - 1]++;
            if (left) b++; else a++;
        }
        if (hs_n) {
            segd = 1;
            hs_codes = codes; hs_count = count; hs_bytes = (uint32_t)(o - rb);
            hs_st[0]++;
            for (uint32_t k = 0; k < hs_n; k++) hs_st[1 + hs_kind[k]]++;
        } else hs_st[3]++;
#ifndef HLE_VITA
        static long long dbg = -2; static unsigned np;
        if (dbg == -2) { const char *e = getenv("FF12_HYBORD_DBG"); dbg = e ? atoll(e) : -1; }
        if (dbg >= 0 && (long long)hle_frame >= dbg && np < 400) {
            np++;
            char ln[1024]; int lo = 0;
            for (uint32_t k = 0; k < hs_n && lo < 900; k++)
                lo += snprintf(ln + lo, sizeof ln - (size_t)lo, " %c%u-%u", hs_kind[k] ? 'L' : 'N',
                               hs_kind[k] ? f_i[hs_a[k]] : r_pos[hs_a[k]], hs_kind[k] ? f_i[hs_b[k] - 1] : r_pos[hs_b[k] - 1]);
            LOG("HYBSEG f%llu pass %u (serial %u): %u listed, native %u, left %u:%s\n", (unsigned long long)hle_frame, pass, serial,
                count, r_n, f_n, ln);
        }
#endif
    }
    if (!segd) ff12_cenv_emit(rb, (uint32_t)(o - rb));
    lt_commit();
    mk_commit();
    NE(EEP_S_NE_SIDE);
    if (mode == 2) { NE0(eep0); st[S_CHK_CALLS]++; return 0; }
    if (f_n) goto hybrid;                          /* (the original runs: it makes its own set-up) */
    /* what the original leaves that the game can read (ff12_nenv.h) */
    sw_(0x004a84d8u, gw(0x004a84d4u));             /* fn_0026e188: the GS slot allocator's reset */
    sw_(0x004a84dcu, 0);
    sw_(0x004a84e0u, 0);
    {
        int32_t nb = (int32_t)gw(obj + 0x190);     /* the bind cache's reset */
        uint32_t bc = gw(obj + 0x184);
        for (int32_t k = 0; k < nb && k < 4096; k++) { sb_(bc + 40u * (uint32_t)k + 0x20, 0xff); sw_(bc + 40u * (uint32_t)k, 0); sw_(bc + 40u * (uint32_t)k + 4, 0); }
    }
    fn_0026d298(c);                                /* the LOD TEX1 template 0x004a8498 */
hybrid:
    if (f_n) {                                     /* the original draws the rest: the natively drawn items hidden from it
                                                      (visibility code 2), put back by ff12_nenv_restore */
        st[S_HYBRID]++;
        if (segd) { charge_items(c, drawn - f_n); NE0(eep0); return 3; }   /* (--hybord: ff12_nenv_seg hides per segment) */
        h_n = 0;
        for (uint32_t k = 0, j = 0; k < count; k++) {
            uint32_t a = codes + 2 * (k >> 3), sh = 2 * (k & 7), v = gh(a), code = (v >> sh) & 3;
            if (code >= 2) continue;
            if (j < f_n && f_i[j] == k) { j++; continue; }
            if (!h_n || h_addr[h_n - 1] != a) { h_addr[h_n] = a; h_old[h_n] = v; h_n++; }
            sh_(a, (uint16_t)((gh(a) & ~(3u << sh)) | (2u << sh)));
        }
        charge_items(c, drawn - f_n);
        NE0(eep0);
        return 2;
    }
    st[S_NATIVE]++;
    charge(c, count, drawn);
    NE0(eep0);
#ifndef HLE_VITA
    {   /* host debug FF12_NCULL_SCRAMBLE=<bits>: after this pass's native draw, the cull's outputs changed (who else reads
           them?): 1 this pass's list (index ^ 1), 2 its items' instance +0x58 (^ 0x40: the next node matrix), 4 the LOD
           cache (obj +340, all groups: -2), 8 the last item seen per node group (G + 1076: ^ 1), 16 the node depth
           bytes (material +192 tables of this pass's items: ^ 3), 32 this pass's count (+0x08 of the list: 0) */
        static int sm = -1;
        if (sm < 0) { const char *e = getenv("FF12_NCULL_SCRAMBLE"); sm = e ? atoi(e) : 0; }
        if (sm) {
            if (sm & 2) for (uint32_t i = 0; i < count; i++) { uint32_t ix = gh(items + 2 * i); sw_(itb + 96 * ix + 0x58, gw(itb + 96 * ix + 0x58) ^ 0x40); }
            if (sm & 16) for (uint32_t i = 0; i < count; i++) {   /* (as the cull indexes them: fl bit 30 items) */
                uint32_t ix = gh(items + 2 * i), it = itab + 48 * ix, mt = mats + 208 * gh(it + 20), tb = gw(mt + 192);
                if (!(gw(it + 12) & 0x40000000u) || !tb) continue;
                int32_t a3 = (int16_t)gh(gw(obj + 328) + ((uint32_t)gh(it + 2) << 4) + 2);
                if (a3 >= 0) sb_(tb + (uint32_t)a3, gb(tb + (uint32_t)a3) ^ 3);
            }
            if (sm & 64) for (uint32_t i = 0; i < count; i++) {   /* (the instance's own matrix: animated, billboards) */
                uint32_t ix = gh(items + 2 * i), in = itb + 96 * ix;
                if (gw(in + 0x58) == in) sw_(in + 48, u32f(f32(gw(in + 48)) + 1.0f));
            }
            if (sm & 1) for (uint32_t i = 0; i < count; i++) sh_(items + 2 * i, gh(items + 2 * i) ^ 1);
            if (sm & 4) { int32_t nl = (int32_t)gw(obj + 292); uint32_t p = gw(obj + 340); for (int32_t k = 0; k < nl && k < 4096; k++) sw_(p + 4 * (uint32_t)k, 0xFFFFFFFEu); }
            if (sm & 8) for (uint32_t k = 0; k < 32; k++) sh_(0x004a7e00u + 1076 + 2 * k, gh(0x004a7e00u + 1076 + 2 * k) ^ 1);
            if (sm & 32) sw_(list + 8, 0);
        }
    }
#endif
#ifndef HLE_VITA
    {   /* host debug FF12_NENV_SCRAMBLE=1: the pass's visibility halfwords overwritten after use (who else reads them?) */
        static int sc = -1;
        if (sc < 0) { const char *e = getenv("FF12_NENV_SCRAMBLE"); sc = e ? atoi(e) : 0; }
        if (sc) for (uint32_t k = 0; k < (count + 7) / 8; k++) sh_(codes + 2 * k, 0x5555);
    }
#endif
    return 1;
}
void ff12_nenv_restore(void)
{
    for (uint32_t k = 0; k < h_n; k++) sh_(h_addr[k], (uint16_t)h_old[k]);
    h_n = 0;
}
/* --hybord: the segments of the pass ff12_nenv_draw returned 3 for, in list order. A native one: its part of the record
   (the items r_it[a, b), every matrix set, material and the dynamic section, as the whole record has them) goes to the
   VIF1 side now; returns 0. A left one: every listed item but f_i[a, b) hidden from the original (visibility code 2);
   returns 1: run the original, then ff12_nenv_restore */
int ff12_nenv_nseg(void) { return (int)hs_n; }
int ff12_nenv_seg(int k)
{
    if (k < 0 || (uint32_t)k >= hs_n) return 0;
    const uint32_t a = hs_a[k], b = hs_b[k];
    if (!hs_kind[k]) {
        const NenvHdr *h = (const NenvHdr *)rb;
        if (a == 0 && b == h->n) { ff12_cenv_emit(rb, hs_bytes); return 0; }
        const size_t ib = sizeof(NenvHdr) + (size_t)h->n * sizeof(NenvItem), rest = hs_bytes - ib;
        const size_t nb = sizeof(NenvHdr) + (size_t)(b - a) * sizeof(NenvItem) + rest;
        if (nb > pcap) { free(pb); pcap = nb + 65536; pb = malloc(pcap); if (!pb) { LOG("NENV: no memory\n"); abort(); } }
        memcpy(pb, rb, sizeof(NenvHdr));
        ((NenvHdr *)pb)->n = b - a;
        memcpy(pb + sizeof(NenvHdr), rb + sizeof(NenvHdr) + (size_t)a * sizeof(NenvItem), (size_t)(b - a) * sizeof(NenvItem));
        memcpy(pb + sizeof(NenvHdr) + (size_t)(b - a) * sizeof(NenvItem), rb + ib, rest);
        ff12_cenv_emit(pb, (uint32_t)nb);
        return 0;
    }
#ifndef HLE_VITA
    { static int drop = -1; if (drop < 0) { const char *e = getenv("FF12_HYBORD_DROP"); drop = e && atoi(e); }
      if (drop) return 0; }                        /* (host debug FF12_HYBORD_DROP=1: the left items not drawn - where are they?) */
#endif
    h_n = 0;
    for (uint32_t i = 0, j = a; i < hs_count; i++) {
        uint32_t ad_ = hs_codes + 2 * (i >> 3), sh = 2 * (i & 7), v = gh(ad_), code = (v >> sh) & 3;
        if (code >= 2) continue;
        while (j < b && f_i[j] < i) j++;
        if (j < b && f_i[j] == i) continue;
        if (!h_n || h_addr[h_n - 1] != ad_) { h_addr[h_n] = ad_; h_old[h_n] = v; h_n++; }
        sh_(ad_, (uint16_t)((gh(ad_) & ~(3u << sh)) | (2u << sh)));
    }
    return 1;
}

/* --nenv 2: the original ran for a pass whose record went ahead: its cost */
extern uint64_t hle_stat_backedges;
extern uint64_t hle_stat_syscalls, hle_stat_mmio, hle_stat_intr;
static uint64_t mm0, sy0, in0;
void ff12_nenv_before_guest(void) { mm0 = hle_stat_mmio; sy0 = hle_stat_syscalls; in0 = hle_stat_intr; }
void ff12_nenv_after_guest(R5900Ctx *c, uint64_t vt0, uint64_t be0)
{
    (void)c;
    uint64_t dv = hle_vtime - vt0, db = hle_stat_backedges + hle_backedge_count - be0;
    vt_sum += dv;
    be_sum += db;
    vt_items += last_count;
    vt_drawn += last_drawn;
    vt_n++;
    static FILE *f;                                /* host FF12_NENV_VTLOG=<file>: one line a pass (the fit's data) */
    static int on = -1;
    if (on < 0) { const char *e = getenv("FF12_NENV_VTLOG"); on = e != NULL; if (e) f = fopen(e, "w"); }
    if (f) {
        fprintf(f, "%llu %u %u %u %llu %llu %llu %llu %llu", (unsigned long long)hle_frame, last_pass, last_count,
                last_drawn, (unsigned long long)dv, (unsigned long long)db, (unsigned long long)(hle_stat_mmio - mm0),
                (unsigned long long)(hle_stat_syscalls - sy0), (unsigned long long)(hle_stat_intr - in0));
        for (int k = 0; k < FX_N; k++) fprintf(f, " %u", lfx[k]);
        fprintf(f, "\n");
    }
    last_count = last_drawn = 0;
}

/* ================================================================== the VIF1 side */
void ff12_to_gif(int path, const uint8_t *d, uint32_t nq);
void ff12_to_native_m1(uint64_t prim, const void *u, const void *v, int nv);
enum { V_PASSES, V_ITEMS, V_B2, V_STRIP, V_DYN, V_DEGEN, V_NOMESH, V_CHK_OK, V_CHK_BAD, V_CHK_SKIP, V_CHK_LEFT, V_N };
static uint64_t vs[V_N];
int ff12_nenv_chk_n;

/* debug --nenvt N (envrec 2026-11-11): the VIF1 side's env pass timed by part, clock reads at the parts' edges only (a
   few an item), NENVT lines every N frames; with --vif1prof the same parts are V1P zones (V1P_NE_*: switched in place
   of the pass's V1P_CENV, so that zone's entry count includes the switches) */
long long ff12_nenvt;
uint64_t ff12_mono_us(void);
enum { NT_OWN, NT_LIGHT, NT_DEGEN, NT_EMIT, NT_DEF, NT_N };
enum { NC_PASS, NC_ITEM, NC_LIT, NC_LITV, NC_DYN, NC_PLAIN, NC_BATCH, NC_DRAWNV, NC_N };
static uint64_t nt_us[NT_N], nt_t, nt_c[NC_N], nt_f0;
static int nt_cur;
static const int nt_zone[NT_N] = {V1P_CENV, V1P_NE_LIGHT, V1P_NE_DEGEN, V1P_NE_EMIT, V1P_NE_DEF};
static inline void nt_sw(int part)
{
    if (ff12_v1p_act) ff12_v1p_switch(nt_zone[part]);
    if (ff12_nenvt) { uint64_t t = ff12_mono_us(); nt_us[nt_cur] += t - nt_t; nt_t = t; nt_cur = part; }
}
static void nt_log(void)
{
    if (!nt_f0) { nt_f0 = hle_frame ? hle_frame : 1; return; }
    if (hle_frame < nt_f0 + (uint64_t)ff12_nenvt) return;
    const double f = (double)(hle_frame - nt_f0), k = 1.0 / (1000.0 * f);
    uint64_t all = 0;
    for (int i = 0; i < NT_N; i++) all += nt_us[i];
    LOG("NENVT f%llu-%llu: per vblank %.2f ms (own %.2f, lighting %.2f, degenerate tests %.2f, emit %.2f, defines %.2f); "
        "passes %.2f, items %.1f (lit %.1f with %.0f verts, morph %.1f, plain %.1f), batches tested %.0f, lit verts "
        "drawn %.0f\n", (unsigned long long)nt_f0, (unsigned long long)hle_frame, all * k, nt_us[NT_OWN] * k,
        nt_us[NT_LIGHT] * k, nt_us[NT_DEGEN] * k, nt_us[NT_EMIT] * k, nt_us[NT_DEF] * k, nt_c[NC_PASS] / f,
        nt_c[NC_ITEM] / f, nt_c[NC_LIT] / f, nt_c[NC_LITV] / f, nt_c[NC_DYN] / f, nt_c[NC_PLAIN] / f,
        nt_c[NC_BATCH] / f, nt_c[NC_DRAWNV] / f);
    memset(nt_us, 0, sizeof nt_us);
    memset(nt_c, 0, sizeof nt_c);
    nt_f0 = hle_frame;
}

/* A+D writes to the GS model (and B2's shadow), as a PATH2 DIRECT */
static uint64_t ad_buf[2 * 16 + 2];
static int ad_n;
static void ad(int r, uint64_t v) { ad_buf[2 + 2 * ad_n] = v; ad_buf[3 + 2 * ad_n] = (uint64_t)r; ad_n++; }
static void ad_send(void)
{
    if (!ad_n) return;
    ad_buf[0] = (uint64_t)ad_n | 1ull << 15 | 1ull << 60;   /* NLOOP, EOP, PACKED, NREG 1 */
    ad_buf[1] = 0xE;                               /* A+D */
    ff12_to_gif(2, (const uint8_t *)ad_buf, (uint32_t)ad_n + 1);
    ad_n = 0;
}

/* the header 0x3438's transform (VF01..04 = M44 x (M60 x W), columns; the VU's products and sums in its order) */
static void col_mul(float *o, const float *A, const float *b)   /* o = A b: A's columns A[0..3], A[4..7] .. */
{
    for (int q = 0; q < 4; q++) {
        uint32_t acc = vu0_fmac1(VU0_MUL, 0, u32f(A[q]), u32f(b[0]), 0, 0);
        acc = vu0_fmac1(VU0_MADD, acc, u32f(A[4 + q]), u32f(b[1]), 0, 0);
        acc = vu0_fmac1(VU0_MADD, acc, u32f(A[8 + q]), u32f(b[2]), 0, 0);
        acc = vu0_fmac1(VU0_MADD, acc, u32f(A[12 + q]), u32f(b[3]), 0, 0);
        o[q] = f32(acc);
    }
}
static void header(float *m, const NenvMat *s, const NenvMtl *mtls)
{
    float t[16];
    const NenvMtl *l = &mtls[s->mtl];
    for (int i = 0; i < 4; i++) col_mul(t + 4 * i, l->m60, s->w + 4 * i);
    for (int i = 0; i < 4; i++) col_mul(m + 4 * i, l->m44, t + 4 * i);
}
static int degenerate(const float *m, const float pick[3][4], uint32_t n)   /* (ff12_native_m1_degenerate's arithmetic) */
{
    if (n < 2) return 0;
    float sx[3], sy[3];
    for (int i = 0; i < 3; i++) {
        float p[4];
        for (int q = 0; q < 4; q++)
            p[q] = m[q] * pick[i][0] + m[4 + q] * pick[i][1] + m[8 + q] * pick[i][2] + m[12 + q] * pick[i][3];
        if (!(fabsf(p[3]) > 1e-20f)) return 0;
        sx[i] = p[0] / p[3];
        sy[i] = p[1] / p[3];
    }
    for (int i = 1; i < 3; i++)
        if (!(fabsf(sx[i] - sx[0]) < 0.1f && fabsf(sy[i] - sy[0]) < 0.1f)) return 0;
    return 1;
}

/* --nenv 2: the predicted items, matched in order with --cenv's DRAWs */
static NenvItem *cq;
static float (*cq_m)[16];
static int cq_cap, cq_i;
static uint32_t cq_serial;

typedef struct { NenvDyn *p; uint32_t cap, last; } MkDef;   /* last: the serial of the last pass that drew it */
static uint32_t mk_vser;                           /* (the pass being drawn) */
static MkDef mkd[NENV_MORPH_IDS];                  /* (the VIF1 side's kept morph meshes: header and data as defined) */
static void draw_dyn(const NenvItem *it, const BeNative *u, const uint8_t *dynsec)
{
    const NenvDyn *d = (const NenvDyn *)(dynsec + it->addr);
    if (d->flags & MF_RESET)
        for (int k = 0; k < NENV_MORPH_IDS; k++) { free(mkd[k].p); mkd[k].p = NULL; mkd[k].cap = 0; }
    nt_c[NC_DYN]++;
    nt_sw(NT_DEF);
    if (!(d->flags & MF_DIRECT)) {
        if (d->id >= NENV_MORPH_IDS) { vs[V_NOMESH]++; return; }
        MkDef *m = &mkd[d->id];
        if (d->flags & MF_DEFINE) {
            if (m->cap < d->bytes) {               /* (grown only: no churn while ids are redefined) */
                free(m->p);
                m->cap = (d->bytes + 1023u) & ~1023u;
                m->p = malloc(m->cap);
                if (!m->p) { m->cap = 0; vs[V_NOMESH]++; return; }
            }
            memcpy(m->p, d, d->bytes);
        }
        if (!m->p) { vs[V_NOMESH]++; return; }
        m->last = mk_vser;
        d = m->p;
    }
    const CenvBatch *b = (const CenvBatch *)(d + 1);
    const CenvStrip *s = (const CenvStrip *)(b + d->nb);
    const VtxN *v = (const VtxN *)(s + d->ns);
    extern uint32_t ff12_b2_m1_ntex;
    ff12_b2_m1_ntex = it->ntex;
    if (ff12_gsp_on) { ff12_gsp_mscal(0xf66ab18b703c7c57ull, 0x118); ff12_gsp_prog_native(ff12_gsp_last); }
    vs[V_DYN]++;
    nt_sw(NT_EMIT);                                /* (morph: tests and strips together) */
    nt_c[NC_BATCH] += d->nb;
    for (uint32_t k = 0; k < d->nb; k++) {
        if (degenerate(u->m, b[k].pick, b[k].nv)) { vs[V_DEGEN]++; continue; }
        uint32_t v0 = b[k].v0;
        for (uint32_t j = b[k].s0; j < (uint32_t)b[k].s0 + b[k].ns; j++) {
            ff12_to_native_m1(s[j].prim, u, v + v0, s[j].nloop);
            v0 += s[j].nloop;
        }
    }
    ff12_b2_m1_ntex = 0;
}
/* --m1list N (water 2026-11-04; FF12_DEF_M1LIST, host FF12_M1LIST): 1 a lit item's strips go to B2 as triangle lists
   (one render mode 1 call a run of strips with the same PRIM attributes, up to 3 x 1024 vertices) instead of one call a
   strip: the same triangles in the same order (a strip's triangle i = vertices i, i+1, i+2; a fan's 0, i+1, i+2) */
int ff12_m1list_opt = -1;
static int m1list_on(void)
{
    static int s = -1;
    if (s < 0) { const char *e = getenv("FF12_M1LIST"); s = ff12_m1list_opt >= 0 ? ff12_m1list_opt : e ? atoi(e) : FF12_DEF_M1LIST;
                 LOG("NENV: --m1list %d\n", s); }
    return s;
}
#define ML_MAX (3 * 1024)
static VtxN ml_v[ML_MAX] __attribute__((aligned(16)));
static uint32_t ml_n, ml_attr = ~0u;
static void ml_flush(const BeNative *u)
{
    if (ml_n) ff12_to_native_m1((uint64_t)((ml_attr & ~7u) | 3u), u, ml_v, (int)ml_n);
    ml_n = 0;
    ml_attr = ~0u;
}
static void ml_add(uint32_t prim, const BeNative *u, const VtxN *v, uint32_t nv)
{
    const uint32_t type = prim & 7, attr = prim & ~7u;
    if (type < 3 || type > 5 || nv < 3) { ml_flush(u); ff12_to_native_m1(prim, u, v, (int)nv); return; }
    const uint32_t ntri = type == 3 ? nv / 3 : nv - 2;
    if (ml_n && (attr != ml_attr || ml_n + 3 * ntri > ML_MAX)) ml_flush(u);
    if (3 * ntri > ML_MAX) { ff12_to_native_m1(prim, u, v, (int)nv); return; }
    ml_attr = attr;
    for (uint32_t t = 0; t < ntri; t++) {
        const uint32_t a = type == 3 ? 3 * t : type == 5 ? 0 : t, b = type == 3 ? 3 * t + 1 : t + 1, c = b + 1;
        ml_v[ml_n++] = v[a]; ml_v[ml_n++] = v[b]; ml_v[ml_n++] = v[c];
    }
}
/* glow1: a lit item (NENV_LIT): module 0x21b's colour per vertex, in plain floats (an effect: the VU's clamping and
   rounding are not reproduced - host frames within a few levels of the original's), then drawn as a per-draw mesh */
typedef struct { uint32_t nb, ns, nv; CenvBatch *b; CenvStrip *s; NenvLitV *v;
                 float (*sext)[4], sp1, sp2; int sok;
                 uint32_t gser, gvoff, *gni; int gok; } LtDef;   /* (--envgpu: the lit arena's generation it was sent in (0:
                                                      not there), its first vertex there, each batch's index count; gok 1 its
                                                      strips' attributes are the same (kind 5 can take it), -1 not, 0 unknown) */   /* sext: --litfast 2's texel extents a strip, for UV
                                                      scroll (sp1, sp2) */
/* --litfast N (envrec 2026-11-11; default FF12_DEF_LITFAST, host FF12_LITFAST): the lit env items' VIF1 work.
   8: (with 4) the kept mesh's vertices prefetched ahead (PLD);
   4: (Vita) the whole per-vertex lighting four vertices at a time (lit4: NEON, the point light's 1 / |d| by VRSQRTE + two
      Newton steps);
   1: the colour of each vertex (VF08..11 x l, x the vertex colour, clamped, FTOI0) as one 4-lane NEON chain (Vita; the
      same products and sums in the same order, round to nearest instead of the VFP's round toward zero: within a level);
   2: the strips handed to B2 as runs (consecutive strips with the same PRIM, triangle types, contiguous vertices): one
      call a run with its triangles' indices and the texels' extents kept per strip of the kept mesh (made again when
      the UV scroll changes): the same vertices, triangles, order, keys and registers as a call a strip (exact) */
int ff12_litfast_opt = -1;
static int litfast_on(void)
{
    static int s = -1;
    if (s < 0) { const char *e = getenv("FF12_LITFAST"); s = ff12_litfast_opt >= 0 ? ff12_litfast_opt : e ? atoi(e) : FF12_DEF_LITFAST;
                 LOG("NENV: --litfast %d\n", s); }
    return s;
}
static inline void lit_col(VtxN *o, const float (*L)[4], float l0, float l1, float l2, float lw, const int16_t *pc, int neon)
{
#ifdef LIT_NEON
    if (neon) {
        float32x4_t c = vmulq_n_f32(vld1q_f32(L[0]), l0);
        c = vmlaq_n_f32(c, vld1q_f32(L[1]), l1);   /* (VMLA: not fused, the product rounded first, as the scalar sum) */
        c = vmlaq_n_f32(c, vld1q_f32(L[2]), l2);
        c = vmlaq_n_f32(c, vld1q_f32(L[3]), lw);
        c = vmulq_f32(c, vcvtq_f32_s32(vmovl_s16(vld1_s16(pc))));
        c = vmaxq_f32(vminq_f32(c, vdupq_n_f32(255.0f)), vdupq_n_f32(0.0f));
        uint16x4_t h = vmovn_u32(vcvtq_u32_f32(c));
        uint8x8_t b = vmovn_u16(vcombine_u16(h, h));
        vst1_lane_u32((uint32_t *)(void *)o->c, vreinterpret_u32_u8(b), 0);
        return;
    }
#else
    (void)neon;
#endif
    for (int q = 0; q < 4; q++) {
        float c = (L[0][q] * l0 + L[1][q] * l1 + L[2][q] * l2 + L[3][q] * lw) * (float)pc[q];
        o->c[q] = (uint8_t)(c > 255.0f ? 255 : c > 0.0f ? (int)c : 0);   /* MAX 0, MINI I, FTOI0 */
    }
}
#ifdef LIT_NEON
/* --litfast 4 (Vita): four vertices a step - the module's normal products, the point light's 1 / |d| (VRSQRTE and two
   Newton steps: within a few ulps of 1 / sqrtf) and the colours, per channel across the four (stored RGBA by VST4) */
static inline float32x4_t lit4_ld(const NenvLitV *p, int off)
{
    float32x4_t r = vdupq_n_f32(0.0f);
    r = vsetq_lane_f32(*(const float *)((const uint8_t *)&p[0] + off), r, 0);
    r = vsetq_lane_f32(*(const float *)((const uint8_t *)&p[1] + off), r, 1);
    r = vsetq_lane_f32(*(const float *)((const uint8_t *)&p[2] + off), r, 2);
    r = vsetq_lane_f32(*(const float *)((const uint8_t *)&p[3] + off), r, 3);
    return r;
}
static inline float32x4_t lit4_i16(const NenvLitV *p, int k, int c)   /* n[k] (c 0) or c[k] (c 1) of the four, as floats */
{
    int16x4_t r = vdup_n_s16(0);
    r = vset_lane_s16(c ? p[0].c[k] : p[0].n[k], r, 0);
    r = vset_lane_s16(c ? p[1].c[k] : p[1].n[k], r, 1);
    r = vset_lane_s16(c ? p[2].c[k] : p[2].n[k], r, 2);
    r = vset_lane_s16(c ? p[3].c[k] : p[3].n[k], r, 3);
    return vcvtq_f32_s32(vmovl_s16(r));
}
static void lit4(VtxN *o, const NenvLitV *p, const float (*L)[4], const float (*N)[4], const float *lp, int mode)
{
    const float32x4_t k15 = vdupq_n_f32(1.0f / 32768.0f), z = vdupq_n_f32(0.0f);
    const float32x4_t nx = vmulq_f32(lit4_i16(p, 0, 0), k15), ny = vmulq_f32(lit4_i16(p, 1, 0), k15), nz = vmulq_f32(lit4_i16(p, 2, 0), k15);
    const float32x4_t nw = vmulq_f32(lit4_i16(p, 3, 0), k15);
    float32x4_t n0 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(nx, N[0][0]), ny, N[1][0]), nz, N[2][0]);
    float32x4_t n1 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(nx, N[0][1]), ny, N[1][1]), nz, N[2][1]);
    float32x4_t n2, lw;
    if (mode == 1) {
        const float32x4_t dx = vsubq_f32(lit4_ld(p, 0), vdupq_n_f32(lp[0]));
        const float32x4_t dy = vsubq_f32(lit4_ld(p, 4), vdupq_n_f32(lp[1]));
        const float32x4_t dz = vsubq_f32(lit4_ld(p, 8), vdupq_n_f32(lp[2]));
        const float32x4_t dd = vmlaq_f32(vmlaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
        float32x4_t r = vrsqrteq_f32(dd);
        r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(dd, r), r));
        r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(dd, r), r));
        r = vbslq_f32(vcgtq_f32(dd, z), r, z);    /* (dd > 0, else 0) */
        const float32x4_t p3 = vmulq_f32(vmulq_f32(r, r), r);
        n2 = vmulq_f32(vnegq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(dx, nx), dy, ny), dz, nz)), p3);
        lw = nw;
    } else {
        n2 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(nx, N[0][2]), ny, N[1][2]), nz, N[2][2]);
        lw = vbslq_f32(vcgtq_f32(nw, z), vmulq_f32(nw, vabsq_f32(n0)), z);
        lw = vmulq_f32(lw, lw);
    }
    const float32x4_t l0 = vmaxq_f32(n0, z), l1 = vmaxq_f32(n1, z), l2 = vmaxq_f32(n2, z);
    uint8x8x4_t rgba;
    for (int q = 0; q < 4; q++) {
        float32x4_t c = vmlaq_n_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(l0, L[0][q]), l1, L[1][q]), l2, L[2][q]), lw, L[3][q]);
        c = vmulq_f32(c, lit4_i16(p, q, 1));
        c = vmaxq_f32(vminq_f32(c, vdupq_n_f32(255.0f)), z);
        uint16x4_t h = vmovn_u32(vcvtq_u32_f32(c));
        rgba.val[q] = vmovn_u16(vcombine_u16(h, h));
    }
    for (int i = 0; i < 4; i++) memcpy(&o[i].x, &p[i].x, 16);
    vst4_lane_u8(o[0].c, rgba, 0);
    vst4_lane_u8(o[1].c, rgba, 1);
    vst4_lane_u8(o[2].c, rgba, 2);
    vst4_lane_u8(o[3].c, rgba, 3);
    for (int i = 0; i < 4; i++) { o[i].s = p[i].s; o[i].t = p[i].t; o[i].q = p[i].q; }
}
#endif
/* --litfast 2: a strip's texels (S/Q, T/Q with the UV scroll), as m1_add makes them per vertex (ff12_b2.c) */
static void lit_sext(LtDef *m, float p1, float p2)
{
    if (m->sok && m->sp1 == p1 && m->sp2 == p2) return;
    for (uint32_t k = 0; k < m->nb; k++) {
        uint32_t v0 = m->b[k].v0;
        for (uint32_t j = m->b[k].s0; j < (uint32_t)m->b[k].s0 + m->b[k].ns; j++) {
            float *e = m->sext[j];
            e[0] = e[2] = 1e30f; e[1] = e[3] = -1e30f;
            for (uint32_t i = v0; i < v0 + m->s[j].nloop; i++) {
                const NenvLitV *x = &m->v[i];
                float q = x->q != 0.0f ? x->q : 1.0f, ss = (x->s + p1) / q, tt = (x->t + p2) / q;
                if (ss < e[0]) e[0] = ss;
                if (ss > e[1]) e[1] = ss;
                if (tt < e[2]) e[2] = tt;
                if (tt > e[3]) e[3] = tt;
            }
            v0 += m->s[j].nloop;
        }
    }
    m->sp1 = p1; m->sp2 = p2; m->sok = 1;
}
#define LR_MAXI (3 * 6144)
static uint16_t lr_ix[LR_MAXI];
/* --litfast 2: the drawn batches' strips as runs (see above); strips that cannot join one go as before */
static void lit_runs(const LtDef *m, const uint8_t *drawn, const VtxN *v, const BeNative *u)
{
    const CenvStrip *s = m->s;
    uint32_t r0 = 0, rv = 0, rn = 0, ri = 0;     /* the run: first vertex, vertices, strips; indices */
    uint32_t rprim = 0;
    float re[4] = {1e30f, -1e30f, 1e30f, -1e30f};
    static uint16_t rnl[LMAXB * 16];              /* (the run's strips' lengths: B2 refusing it, they go one by one) */
#define LR_FLUSH() do { if (rn && !ff12_b2_m1_ix(rprim, u, v + r0, (int)rv, lr_ix, (int)ri, re)) \
                            for (uint32_t q_ = 0, w_ = r0; q_ < rn; w_ += rnl[q_++]) ff12_to_native_m1(rprim, u, v + w_, (int)rnl[q_]); \
                        rn = rv = ri = 0; re[0] = re[2] = 1e30f; re[1] = re[3] = -1e30f; } while (0)
    for (uint32_t k = 0; k < m->nb; k++) {
        if (!drawn[k]) continue;
        uint32_t v0 = m->b[k].v0;
        for (uint32_t j = m->b[k].s0; j < (uint32_t)m->b[k].s0 + m->b[k].ns; j++) {
            const uint32_t prim = s[j].prim, type = prim & 7, nl = s[j].nloop;
            const uint32_t ntri = type == 3 ? nl / 3 : nl - 2;
            if (type < 3 || type > 5 || nl < 3 || ntri == 0 || nl > 6144) { LR_FLUSH(); ff12_to_native_m1(prim, u, v + v0, (int)nl); v0 += nl; continue; }
            if (rn && (prim != rprim || r0 + rv != v0 || rv + nl > 6144 || ri + 3 * ntri > LR_MAXI)) LR_FLUSH();
            if (!rn) { r0 = v0; rprim = prim; }
            uint16_t *o = lr_ix + ri;
            const uint32_t b = rv;
            for (uint32_t t = 0; t < ntri; t++, o += 3) {
                if (type == 3) { o[0] = (uint16_t)(b + 3 * t); o[1] = (uint16_t)(b + 3 * t + 1); o[2] = (uint16_t)(b + 3 * t + 2); }
                else if (type == 5) { o[0] = (uint16_t)b; o[1] = (uint16_t)(b + t + 1); o[2] = (uint16_t)(b + t + 2); }
                else { o[0] = (uint16_t)(b + t); o[1] = (uint16_t)(b + t + 1); o[2] = (uint16_t)(b + t + 2); }
            }
            ri += 3 * ntri;
            rv += nl;
            rnl[rn++] = (uint16_t)nl;
            const float *e = m->sext[j];
            if (e[0] < re[0]) re[0] = e[0];
            if (e[1] > re[1]) re[1] = e[1];
            if (e[2] < re[2]) re[2] = e[2];
            if (e[3] > re[3]) re[3] = e[3];
            v0 += nl;
        }
    }
    LR_FLUSH();
#undef LR_FLUSH
}
/* --envgpu N (envgpu2 2026-11-12; default FF12_DEF_ENVGPU, host FF12_ENVGPU): 1 the lit env items drawn from meshes kept
   in the GPU's lit arena and lit in the vertex shader (vs_nlit: the lighting below in plain floats, the light's position
   and colour matrix as uniforms): no per-vertex lighting on the VIF1 side, no vertices in the B2 records (kind 5 names
   the mesh's drawn batches, as --cenv's kind 3), none copied on the GS side. A mesh goes to the GS side (CR_LDEF: its
   vertices as kept here, its batches' triangles) at its first draw in each arena generation, at the arena's next free
   vertex; the arena full (--envgpumb, default FF12_DEF_ENVGPUMB MB) or a --cenv cache reset (LF_RESET: a map load, changed
   data) starts a new generation (CR_LRESET: every lit mesh dropped there, the GPU's reads of the old ones waited for):
   the meshes still drawn are sent again as they are drawn, the rest expire. Items the path cannot take go as before (a
   counted fallback, the first ones logged): strips whose B2 key attributes differ, a mesh larger than the arena, B2 or
   the GS side refusing, --cenv 2's checks. The same vertices, triangles, order, keys and registers as --litfast 2's runs;
   the colours within float rounding of the CPU's (a GPU float path; its 1 / sqrt is the GPU's) */
_Static_assert(sizeof(VtxL) == sizeof(NenvLitV), "VtxL is NenvLitV");
int ff12_envgpu_opt = -1;
static int envgpu_on(void)
{
    static int s = -1;
    if (s < 0) {
        const char *e = getenv("FF12_ENVGPU");
        s = ff12_envgpu_opt >= 0 ? ff12_envgpu_opt : e ? atoi(e) : FF12_DEF_ENVGPU;
        LOG("NENV: --envgpu %d: lit env items %s\n", s, (s & 1) ? "drawn from kept GPU meshes, lit in the vertex shader"
                                                                 : "lit on the VIF1 side");
    }
    return s;
}
static uint32_t eg_gen = 1, eg_top;                /* the lit arena's generation, its next free vertex */
enum { EG_ITEMS, EG_SENT, EG_SENTV, EG_RESET_FULL, EG_RESET_CACHE, EG_FB_ATTR, EG_FB_BIG, EG_FB_B2, EG_FB_GS, EG_N };
static uint64_t egs[EG_N];
FF12_FB(egattr, "envgpu: lit item lit on the CPU (strip attributes differ)", egs[EG_FB_ATTR])
FF12_FB(egbig, "envgpu: lit item lit on the CPU (mesh larger than the arena)", egs[EG_FB_BIG])
FF12_FB(egb2, "envgpu: lit item lit on the CPU (B2 refused it)", egs[EG_FB_B2])
FF12_FB(eggs, "envgpu: lit item lit on the CPU (GS side cannot draw it)", egs[EG_FB_GS])
static void eg_fb(int why, uint32_t id)            /* (a fallback: counted, the first ones logged) */
{
    static int n;
    egs[why]++;
    if (n < 16) {
        n++;
        static const char *const w[EG_N] = {"", "", "", "", "", "strip attributes differ", "mesh larger than the arena",
                                            "B2 refused it", "GS side cannot draw it"};
        LOG("NENV f%llu: --envgpu: lit mesh %u lit on the CPU instead (%s)\n", (unsigned long long)hle_frame, id, w[why]);
    }
}
static void eg_log(void)
{
    static uint64_t last;
    if (!(envgpu_on() & 1) || hle_frame < last + 600) return;
    last = hle_frame;
    LOG("NENV f%llu: --envgpu: lit items from the GPU %llu; meshes sent %llu (%llu vertices), arena %u of %u vertices in "
        "generation %u (new generations: arena full %llu, cache reset %llu); lit on the CPU: attributes %llu, too big %llu, "
        "B2 %llu, GS side %llu\n", (unsigned long long)hle_frame, (unsigned long long)egs[EG_ITEMS],
        (unsigned long long)egs[EG_SENT], (unsigned long long)egs[EG_SENTV], eg_top,
        (unsigned)(((uint64_t)ff12_envgpu_mb << 20) / sizeof(VtxL)), eg_gen, (unsigned long long)egs[EG_RESET_FULL],
        (unsigned long long)egs[EG_RESET_CACHE], (unsigned long long)egs[EG_FB_ATTR], (unsigned long long)egs[EG_FB_BIG],
        (unsigned long long)egs[EG_FB_B2], (unsigned long long)egs[EG_FB_GS]);
}
extern int ff12_gs_fwd;
void ff12_b2_sync(void);
static void eg_to_gs(const void *rec, uint32_t nb)
{
    { extern int ff12_gfu_held; void ff12_gfu_end(void); if (ff12_gfu_held) ff12_gfu_end(); }   /* (--gfuse: a held kick first) */
    if (ff12_gs_fwd && ff12_gsq_cenv) ff12_gsq_cenv(rec, nb);
    else ff12_gpu_cenv_rec(rec);
}
static void eg_reset(int why)                      /* a new generation: every lit mesh dropped on the GS side */
{
    ff12_b2_sync();                                /* (a queued kind-5 batch names meshes of the old one) */
    CenvGsDef g;
    memset(&g, 0, sizeof g);
    g.kind = CR_LRESET;
    eg_to_gs(&g, sizeof g);
    eg_gen++;
    eg_top = 0;
    egs[why]++;
}
static uint8_t *eg_buf;
static size_t eg_cap;
static int eg_send(uint32_t id, LtDef *m)          /* the mesh to the GS side (1: there now) */
{
    const uint32_t cap = (uint32_t)(((uint64_t)ff12_envgpu_mb << 20) / sizeof(VtxL));
    if (m->nv > cap) { eg_fb(EG_FB_BIG, id); return 0; }
    if (!m->gni && !(m->gni = malloc((size_t)m->nb * 4 + 4))) return 0;
    uint32_t ni = 0;
    for (uint32_t k = 0; k < m->nb; k++) {
        uint32_t bi = 0;
        for (uint32_t j = m->b[k].s0; j < (uint32_t)m->b[k].s0 + m->b[k].ns; j++) {
            const uint32_t type = m->s[j].prim & 7, nl = m->s[j].nloop;
            bi += 3u * (type == 3 ? nl / 3 : nl - 2);
        }
        m->gni[k] = bi;
        ni += bi;
    }
    if (eg_top + m->nv > cap) eg_reset(EG_RESET_FULL);
    const size_t nb = (sizeof(CenvGsDef) + 8u * m->nb + m->nv * sizeof(VtxL) + 2u * ni + 15u) & ~(size_t)15;
    if (nb > eg_cap) { free(eg_buf); eg_cap = nb + 65536; eg_buf = malloc(eg_cap); if (!eg_buf) { eg_cap = 0; return 0; } }
    ff12_b2_sync();                                /* (a queued kind-5 batch may name this id's old definition) */
    CenvGsDef *g = (CenvGsDef *)eg_buf;
    memset(g, 0, sizeof *g);
    g->kind = CR_LDEF; g->id = id; g->voff = eg_top; g->nv = m->nv; g->ni = ni; g->nb = m->nb;
    uint32_t *rg = (uint32_t *)(g + 1);
    uint8_t *o = (uint8_t *)(rg + 2 * m->nb);
    memcpy(o, m->v, m->nv * sizeof(VtxL)); o += m->nv * sizeof(VtxL);
    uint16_t *ix = (uint16_t *)o;
    uint32_t i = 0;
    for (uint32_t k = 0; k < m->nb; k++) {         /* each batch's strips as triangles (lit_runs' order), mesh-local */
        rg[2 * k] = i; rg[2 * k + 1] = m->gni[k];
        uint32_t v0 = m->b[k].v0;
        for (uint32_t j = m->b[k].s0; j < (uint32_t)m->b[k].s0 + m->b[k].ns; j++) {
            const uint32_t type = m->s[j].prim & 7, nl = m->s[j].nloop, ntri = type == 3 ? nl / 3 : nl - 2;
            for (uint32_t t = 0; t < ntri; t++, i += 3) {
                if (type == 3) { ix[i] = (uint16_t)(v0 + 3 * t); ix[i + 1] = (uint16_t)(v0 + 3 * t + 1); ix[i + 2] = (uint16_t)(v0 + 3 * t + 2); }
                else if (type == 5) { ix[i] = (uint16_t)v0; ix[i + 1] = (uint16_t)(v0 + t + 1); ix[i + 2] = (uint16_t)(v0 + t + 2); }
                else { ix[i] = (uint16_t)(v0 + t); ix[i + 1] = (uint16_t)(v0 + t + 1); ix[i + 2] = (uint16_t)(v0 + t + 2); }
            }
            v0 += nl;
        }
    }
    o += 2u * ni;
    memset(o, 0, (size_t)(eg_buf + nb - o));
    eg_to_gs(g, (uint32_t)nb);
    m->gser = eg_gen;
    m->gvoff = eg_top;
    eg_top += m->nv;
    egs[EG_SENT]++;
    egs[EG_SENTV] += m->nv;
    return 1;
}
/* the item from the lit arena (1: drawn so; 0: the caller lights it on the CPU) */
static int eg_draw(const NenvItem *it, const BeNative *u, const NenvLit *d, LtDef *m, const uint8_t *drawn)
{
    if (!m->gok) {                                 /* (once a definition: the strips' B2 key attributes the same) */
        m->gok = 1;
        for (uint32_t j = 1; j < m->ns; j++)
            if ((m->s[j].prim ^ m->s[0].prim) & (16 | 32 | 64 | 256 | 512)) m->gok = -1;
        for (uint32_t j = 0; j < m->ns; j++) {
            const uint32_t type = m->s[j].prim & 7, nl = m->s[j].nloop;
            if (type < 3 || type > 5 || nl < 3) m->gok = -1;
        }
    }
    if (m->gok < 0) { eg_fb(EG_FB_ATTR, d->id); return 0; }
    if (!ff12_gpu_lit_ok()) { eg_fb(EG_FB_GS, d->id); return 0; }
    if (m->gser != eg_gen && !eg_send(d->id, m)) return 0;
    static CenvRef ref[LMAXB];
    int nref = 0;
    uint32_t nv = 0, ni = 0, prim0 = ~0u, primN = 0;
    float ext[4] = {1e30f, -1e30f, 1e30f, -1e30f};
    lit_sext(m, u->par[1], u->par[2]);
    for (uint32_t k = 0; k < m->nb; k++) {
        if (!drawn[k]) continue;
        if (nref && ref[nref - 1].b0 + ref[nref - 1].nb == k) ref[nref - 1].nb++;
        else { ref[nref].id = (uint16_t)d->id; ref[nref].b0 = (uint16_t)k; ref[nref].nb = 1; ref[nref].pad = 0; nref++; }
        nv += m->b[k].nv;
        ni += m->gni[k];
        if (prim0 == ~0u) prim0 = m->s[m->b[k].s0].prim;
        primN = m->s[m->b[k].s0 + m->b[k].ns - 1].prim;
        for (uint32_t j = m->b[k].s0; j < (uint32_t)m->b[k].s0 + m->b[k].ns; j++) {
            const float *e = m->sext[j];
            if (e[0] < ext[0]) ext[0] = e[0];
            if (e[1] > ext[1]) ext[1] = e[1];
            if (e[2] < ext[2]) ext[2] = e[2];
            if (e[3] > ext[3]) ext[3] = e[3];
        }
    }
    if (!nref) return 1;                           /* (every batch degenerate: nothing drawn, as the CPU path) */
    BeLit l;
    memcpy(l.n, d->n, sizeof l.n);
    memcpy(l.l, d->l, sizeof l.l);
    memcpy(l.lp, d->lp, sizeof l.lp);
    l.lp[3] = d->mode == 1 ? 1.0f : 0.0f;
    for (int q = 0; q < nref; q++) ref[q].pad = 0;
    if (!ff12_b2_lit(u, &l, ref, nref, nv, ni, prim0, primN, ext, it->ntex)) { eg_fb(EG_FB_B2, d->id); return 0; }
    egs[EG_ITEMS]++;
    return 1;
}
static LtDef ltd[NENV_LIT_IDS];                    /* (the VIF1 side's kept lit meshes) */
static void draw_lit(const NenvItem *it, const BeNative *u, const uint8_t *dynsec)
{
    const NenvLit *d = (const NenvLit *)(dynsec + it->addr);
    if (d->flags & LF_RESET) {
        for (int k = 0; k < NENV_LIT_IDS; k++) { free(ltd[k].b); free(ltd[k].gni); memset(&ltd[k], 0, sizeof ltd[k]); }
        if (eg_top) eg_reset(EG_RESET_CACHE);      /* (--envgpu: the GS side's copies too; a map load reuses the ids) */
    }
    if (d->id >= NENV_LIT_IDS) return;
    LtDef *m = &ltd[d->id];
    nt_c[NC_LIT]++;
    if (d->flags & LF_DEFINE) {
        nt_sw(NT_DEF);
        const CenvBatch *b0 = (const CenvBatch *)(d + 1);
        const CenvStrip *s0 = (const CenvStrip *)(b0 + d->nb);
        const NenvLitV *v0 = (const NenvLitV *)(dynsec + ((it->addr + sizeof *d + d->nb * sizeof(CenvBatch) + d->ns * sizeof(CenvStrip) + 15u) & ~15u));
        free(m->b);
        free(m->gni);                              /* (--envgpu: sent again at its next draw) */
        size_t bb = d->nb * sizeof(CenvBatch), sb = (d->ns * sizeof(CenvStrip) + 15u) & ~(size_t)15, vb = d->nv * sizeof(NenvLitV);
        size_t eb = d->ns * 16u;                   /* (--litfast 2: the strips' extents) */
        uint8_t *mem = malloc(bb + sb + vb + eb);
        memset(m, 0, sizeof *m);
        if (!mem) return;
        m->b = (CenvBatch *)mem; m->s = (CenvStrip *)(mem + bb); m->v = (NenvLitV *)(mem + bb + sb);
        m->sext = (float (*)[4])(void *)(mem + bb + sb + vb);
        memcpy(m->b, b0, bb); memcpy(m->s, s0, d->ns * sizeof(CenvStrip)); memcpy(m->v, v0, vb);
        m->nb = d->nb; m->ns = d->ns; m->nv = d->nv;
    }
    if (!m->b || m->nv > LMAXV) { vs[V_NOMESH]++; return; }
    if ((envgpu_on() & 1) && d->mode < 2 && ff12_b2_live && !ff12_cenv_chk_n && m->sext) {   /* --envgpu: the tests, then the lit arena */
        static uint8_t gdr[LMAXB];
        if (ff12_gsp_on) { ff12_gsp_mscal(NENV_LIT_GSP, 0x798); ff12_gsp_prog_native(ff12_gsp_last); }
        vs[V_DYN]++;
        nt_sw(NT_DEGEN);
        nt_c[NC_BATCH] += m->nb;
        for (uint32_t k = 0; k < m->nb; k++) {
            gdr[k] = !degenerate(u->m, m->b[k].pick, m->b[k].nv);
            if (!gdr[k]) vs[V_DEGEN]++;
            else nt_c[NC_DRAWNV] += m->b[k].nv;
        }
        nt_sw(NT_EMIT);
        if (eg_draw(it, u, d, m, gdr)) return;
        vs[V_DYN]--;                               /* (lit on the CPU below: counted there again) */
        nt_c[NC_BATCH] -= m->nb;
    }
    const CenvBatch *b = m->b;
    const CenvStrip *s = m->s;
    const NenvLitV *in = m->v;
    static VtxN v[LMAXV] __attribute__((aligned(16)));
    const float (*L)[4] = d->l, (*N)[4] = d->n;
    nt_sw(NT_LIGHT);
    nt_c[NC_LITV] += m->nv;
    const int lf = litfast_on(), lneon = lf & 1;
    uint32_t j4 = 0;                               /* (--litfast 4: the vertices lit four at a time; the rest below) */
#ifdef LIT_NEON
    if ((lf & 4) && d->mode < 2) for (; j4 + 4 <= m->nv; j4 += 4) {
        if (lf & 8)                                /* (--litfast 8: the kept mesh's vertices 16 ahead, PLD a 32-byte line) */
            for (uint32_t o = 0; o < 4u * sizeof(NenvLitV); o += 32) __builtin_prefetch((const uint8_t *)&in[j4 + 16] + o);
        lit4(&v[j4], &in[j4], L, N, d->lp, d->mode == 1);
    }
#endif
    if (d->mode == 2) {                            /* --ngloss: module 0x29e, the normal's sphere map (see --ngloss) */
        const float (*G)[4] = d->l;
        for (uint32_t j = 0; j < m->nv; j++) {
            const NenvLitV *p = &in[j];
            const float nx = p->n[0] * (1.0f / 32768.0f), ny = p->n[1] * (1.0f / 32768.0f), nz = p->n[2] * (1.0f / 32768.0f);
            float s0 = G[0][0] * nx; s0 = s0 + G[1][0] * ny; s0 = s0 + G[2][0] * nz; s0 = s0 + G[0][3];
            float t0 = G[0][1] * nx; t0 = t0 + G[1][1] * ny; t0 = t0 + G[2][1] * nz; t0 = t0 + G[0][3];
            s0 = s0 > 0.0f ? s0 : 0.0f; s0 = s0 < 1.0f ? s0 : 1.0f;
            t0 = t0 > 0.0f ? t0 : 0.0f; t0 = t0 < 1.0f ? t0 : 1.0f;
            VtxN *o = &v[j];
            memcpy(&o->x, &p->x, 16);
            for (int q = 0; q < 4; q++) {
                float c = G[3][q] * (float)p->c[q];
                o->c[q] = (uint8_t)(c > 255.0f ? 255 : c > 0.0f ? (int)c : 0);   /* MAX 0, MINI I, FTOI0 */
            }
            o->s = s0; o->t = t0; o->q = 1.0f;
#ifndef HLE_VITA
            { static int dbg = -1; static unsigned nd; if (dbg < 0) { const char *e = getenv("FF12_NGLOSS_DBG"); dbg = e ? atoi(e) : 0; }
              if (dbg && nd < 24 && hle_frame >= (unsigned)dbg) { nd++;
                { const float *M = u->m; float pz = M[2] * p->x + M[6] * p->y + M[10] * p->z + M[14] * p->w, pw = M[3] * p->x + M[7] * p->y + M[11] * p->z + M[15] * p->w;
                  float px = M[0] * p->x + M[4] * p->y + M[8] * p->z + M[12] * p->w;
                  LOG("NGLOSSDBG   screen x %g z %g w %g z/w %.3f (xf %g %g %g %g)\n", px / pw, pz, pw, pz / pw, u->xf[0], u->xf[1], u->xf[2], u->xf[3]); }
                LOG("NGLOSSDBG f%llu id %u v%u: pos %g %g %g %g n %d %d %d %d c %d %d %d %d -> st %g %g col %u %u %u %u | G0 %g %g %g %g G1 %g %g %g G2 %g %g %g cs %g %g %g %g\n",
                    (unsigned long long)hle_frame, d->id, j, p->x, p->y, p->z, p->w, p->n[0], p->n[1], p->n[2], p->n[3], p->c[0], p->c[1], p->c[2], p->c[3],
                    s0, t0, o->c[0], o->c[1], o->c[2], o->c[3], G[0][0], G[0][1], G[0][2], G[0][3], G[1][0], G[1][1], G[1][2], G[2][0], G[2][1], G[2][2],
                    G[3][0], G[3][1], G[3][2], G[3][3]); } }
#endif
        }
    } else
    if (d->mode == 3) {                            /* --ngloss: module 0x30d, the camera's z axis reflected (see --ngloss) */
        const float (*G)[4] = d->l, *c19 = d->lp;
        for (uint32_t j = 0; j < m->nv; j++) {
            const NenvLitV *p = &in[j];
            const float nx = p->n[0] * (1.0f / 32768.0f), ny = p->n[1] * (1.0f / 32768.0f), nz = p->n[2] * (1.0f / 32768.0f);
            float w[3];
            for (int k = 0; k < 3; k++) { float a = G[0][k] * nx; a = a + G[1][k] * ny; w[k] = a + G[2][k] * nz; }
            float dd = c19[0] * w[0]; dd = dd + c19[1] * w[1]; dd = dd + c19[2] * w[2];
            float r[3];
            for (int k = 0; k < 3; k++) r[k] = (w[k] + w[k]) * dd - c19[k];
            r[1] = r[1] + 1.0f;
            const float l2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            const float pr = l2 > 0.0f ? 1.0f / sqrtf(l2) : 0.0f;
            VtxN *o = &v[j];
            memcpy(&o->x, &p->x, 16);
            for (int q = 0; q < 4; q++) {
                float c = G[3][q] * (float)p->c[q];
                o->c[q] = (uint8_t)(c > 255.0f ? 255 : c > 0.0f ? (int)c : 0);
            }
            o->s = (r[0] * pr) * G[0][3] + G[0][3]; o->t = (r[2] * pr) * G[0][3] + G[0][3]; o->q = 1.0f;
        }
    } else
    if (d->mode == 1) {                            /* water: module 0x443, a point light (see the comment at --nglow) */
        const float lx = d->lp[0], ly = d->lp[1], lz = d->lp[2];
        for (uint32_t j = j4; j < m->nv; j++) {
            const NenvLitV *p = &in[j];
            const float nx = p->n[0] * (1.0f / 32768.0f), ny = p->n[1] * (1.0f / 32768.0f), nz = p->n[2] * (1.0f / 32768.0f);
            const float dx = p->x - lx, dy = p->y - ly, dz = p->z - lz, dd = dx * dx + dy * dy + dz * dz;
            const float pr = dd > 0.0f ? 1.0f / sqrtf(dd) : 0.0f, p3 = pr * pr * pr;
            const float n0 = N[0][0] * nx + N[1][0] * ny + N[2][0] * nz;
            const float n1 = N[0][1] * nx + N[1][1] * ny + N[2][1] * nz;
            const float n2 = -(dx * nx + dy * ny + dz * nz) * p3;
            const float l0 = n0 > 0.0f ? n0 : 0.0f, l1 = n1 > 0.0f ? n1 : 0.0f, l2 = n2 > 0.0f ? n2 : 0.0f;
            const float lw = p->n[3] * (1.0f / 32768.0f);
            VtxN *o = &v[j];
            memcpy(&o->x, &p->x, 16);
            lit_col(o, L, l0, l1, l2, lw, p->c, lneon);
            o->s = p->s; o->t = p->t; o->q = p->q;
        }
    } else
    for (uint32_t j = j4; j < m->nv; j++) {
        const NenvLitV *p = &in[j];
        const float nx = p->n[0] * (1.0f / 32768.0f), ny = p->n[1] * (1.0f / 32768.0f), nz = p->n[2] * (1.0f / 32768.0f);
        const float n0 = N[0][0] * nx + N[1][0] * ny + N[2][0] * nz;
        const float n1 = N[0][1] * nx + N[1][1] * ny + N[2][1] * nz;
        const float n2 = N[0][2] * nx + N[1][2] * ny + N[2][2] * nz;
        const float l0 = n0 > 0.0f ? n0 : 0.0f, l1 = n1 > 0.0f ? n1 : 0.0f, l2 = n2 > 0.0f ? n2 : 0.0f;
        float lw = p->n[3] > 0 ? p->n[3] * (1.0f / 32768.0f) * fabsf(n0) : 0.0f;
        lw = lw * lw;
        VtxN *o = &v[j];
        memcpy(&o->x, &p->x, 16);
        lit_col(o, L, l0, l1, l2, lw, p->c, lneon);
        o->s = p->s; o->t = p->t; o->q = p->q;
    }
    extern uint32_t ff12_b2_m1_ntex;
    ff12_b2_m1_ntex = it->ntex;
    if (ff12_gsp_on) { ff12_gsp_mscal(NENV_LIT_GSP, 0x798); ff12_gsp_prog_native(ff12_gsp_last); }
    vs[V_DYN]++;
    nt_sw(NT_DEGEN);                               /* (envrec: the tests first, then the strips: same results) */
    static uint8_t ldr[LMAXB];
    nt_c[NC_BATCH] += m->nb;
    for (uint32_t k = 0; k < m->nb; k++) {
        ldr[k] = !degenerate(u->m, b[k].pick, b[k].nv);
        if (!ldr[k]) vs[V_DEGEN]++;
        else nt_c[NC_DRAWNV] += b[k].nv;
    }
    nt_sw(NT_EMIT);
    if ((lf & 2) && d->mode < 2 && ff12_b2_live && !ff12_cenv_chk_n && m->sext) {   /* (--litfast 2; not with --cenv 2's checks; not the gloss: its S T change) */
        lit_sext(m, u->par[1], u->par[2]);
        lit_runs(m, ldr, v, u);
    } else
    if (m1list_on()) {                             /* (water: one triangle list a run of strips, not a call a strip) */
        for (uint32_t k = 0; k < m->nb; k++) {
            if (!ldr[k]) continue;
            uint32_t v0 = b[k].v0;
            for (uint32_t j = b[k].s0; j < (uint32_t)b[k].s0 + b[k].ns; j++) {
                ml_add(s[j].prim, u, v + v0, s[j].nloop);
                v0 += s[j].nloop;
            }
        }
        ml_flush(u);
    } else
    for (uint32_t k = 0; k < m->nb; k++) {
        if (!ldr[k]) continue;
        uint32_t v0 = b[k].v0;
        for (uint32_t j = b[k].s0; j < (uint32_t)b[k].s0 + b[k].ns; j++) {
            ff12_to_native_m1(s[j].prim, u, v + v0, s[j].nloop);
            v0 += s[j].nloop;
        }
    }
    ff12_b2_m1_ntex = 0;
}
static void draw_item(const NenvItem *it, const BeNative *u)
{
    const CenvMesh *m = ff12_cenv_mesh(it->id);
    if (!m || m->addr != it->addr || m->qwc != it->qwc) { vs[V_NOMESH]++; return; }
    CenvRef ref[CENV_MAX_BATCH];
    int nref = 0;
    uint32_t nv = 0, ni = 0;
    uint64_t prim0 = 0, primN = 0;
    float ext[4] = {1e30f, -1e30f, 1e30f, -1e30f};
    static uint8_t dr[CENV_MAX_BATCH];
    nt_c[NC_PLAIN]++;
    nt_c[NC_BATCH] += m->nb;
    nt_sw(NT_DEGEN);
    for (uint32_t k = 0; k < m->nb; k++) {
        const CenvBatch *b = &m->b[k];
        dr[k] = !degenerate(u->m, b->pick, b->nv);
        if (!dr[k]) { vs[V_DEGEN]++; continue; }
        if (nref && ref[nref - 1].b0 + ref[nref - 1].nb == k) ref[nref - 1].nb++;
        else { ref[nref].id = (uint16_t)it->id; ref[nref].b0 = (uint16_t)k; ref[nref].nb = 1; ref[nref].pad = 0; nref++; }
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
    nt_sw(NT_EMIT);
    if (!nref) return;
    if (ff12_gsp_on) { ff12_gsp_mscal(0xf66ab18b703c7c57ull, 0x118); ff12_gsp_prog_native(ff12_gsp_last); }
    static int strip = -1;                         /* (host debug FF12_NENV_STRIP=1: every item strip by strip) */
    if (strip < 0) { const char *e = getenv("FF12_NENV_STRIP"); strip = e && atoi(e); }
    if (!strip && ff12_b2_live && ff12_b2_cenv(u, ref, nref, nv, ni, prim0, primN, ext, it->ntex)) { vs[V_B2]++; return; }
    vs[V_STRIP]++;                                 /* strip by strip through the GS model: its registers first */
    if (!m->v) { void ff12_cenv_novert(void); ff12_cenv_novert(); return; }   /* (the Vita keeps no vertices here) */
    ad(0x1b, it->prmode); ad(0x47, it->test); ad(0x42, it->alpha); ad(0x08, it->clamp);
    if (it->ntex) ad(0x06, it->tex0);
    ad_send();
    extern uint32_t ff12_b2_m1_ntex;
    ff12_b2_m1_ntex = it->ntex;                    /* (B2's kind-1 records name the native texture) */
    for (uint32_t k = 0; k < m->nb; k++) {
        if (!dr[k]) continue;
        const CenvBatch *b = &m->b[k];
        uint32_t v0 = b->v0;
        for (uint32_t s = b->s0; s < (uint32_t)b->s0 + b->ns; s++) {
            ff12_to_native_m1(m->s[s].prim, u, m->v + v0, m->s[s].nloop);
            v0 += m->s[s].nloop;
        }
    }
    ff12_b2_m1_ntex = 0;
}

static void vlog(void)
{
    static uint64_t last;
    if (hle_frame < last + 600) return;
    last = hle_frame;
    LOG("NENV f%llu: VIF1 side: passes %llu, items %llu (B2 kind 3 %llu, strip by strip %llu, no mesh %llu), degenerate "
        "batches %llu, morph items %llu%s", (unsigned long long)hle_frame, (unsigned long long)vs[V_PASSES], (unsigned long long)vs[V_ITEMS],
        (unsigned long long)vs[V_B2], (unsigned long long)vs[V_STRIP], (unsigned long long)vs[V_NOMESH],
        (unsigned long long)vs[V_DEGEN], (unsigned long long)vs[V_DYN], ff12_nenv_mode() == 2 ? "" : "\n");
    if (ff12_nenv_mode() == 2)
        LOG("; check: items equal %llu, differ %llu, predicted not drawn by --cenv %llu, left at the next pass %llu\n",
            (unsigned long long)vs[V_CHK_OK], (unsigned long long)vs[V_CHK_BAD], (unsigned long long)vs[V_CHK_SKIP],
            (unsigned long long)vs[V_CHK_LEFT]);
}

FF12_HOT void ff12_nenv_vif(const NenvHdr *h)
{
    vlog();
    eg_log();
    vs[V_PASSES]++;
    if (ff12_nenvt) { nt_log(); nt_t = ff12_mono_us(); nt_cur = NT_OWN; nt_c[NC_PASS]++; }
    const NenvItem *items = (const NenvItem *)(h + 1);
    const NenvMat *mats = (const NenvMat *)(items + h->n);
    const NenvMtl *mtls = (const NenvMtl *)(mats + h->nmat);
    const uint8_t *dynsec = (const uint8_t *)(mtls + h->nmtl);
    if (!(h->flags & NF_CHECK)) {                  /* barheim2: the kept morph meshes the game side dropped by age (mk_sweep) */
        nt_sw(NT_DEF);
        mk_vser = h->serial;
        for (uint32_t k = 0; k < NENV_MORPH_IDS; k++)
            if (mkd[k].p && mk_vser - mkd[k].last > NENV_MORPH_AGE) { free(mkd[k].p); mkd[k].p = NULL; mkd[k].cap = 0; }
        nt_sw(NT_OWN);
    }
    if (h->flags & NF_CHECK) {                     /* --nenv 2: queued for the DRAWs of the original's pass */
        if (cq_i < ff12_nenv_chk_n) vs[V_CHK_LEFT] += (uint64_t)(ff12_nenv_chk_n - cq_i);
        if ((int)h->n > cq_cap) {
            free(cq); free(cq_m);
            cq_cap = (int)h->n + 1024;
            cq = malloc((size_t)cq_cap * sizeof *cq);
            cq_m = malloc((size_t)cq_cap * sizeof *cq_m);
            if (!cq || !cq_m) abort();
        }
        int32_t lm = -1;
        float m[16];
        for (uint32_t k = 0; k < h->n; k++) {
            cq[k] = items[k];
            if ((int32_t)items[k].mat != lm) { lm = (int32_t)items[k].mat; header(m, &mats[lm], mtls); }
            memcpy(cq_m[k], m, sizeof m);
        }
        ff12_nenv_chk_n = (int)h->n;
        cq_i = 0;
        cq_serial = h->serial;
        nt_sw(NT_OWN);
        return;
    }
    /* the pass's set-up as the original sends it: ZBUF without Z writes, FOGCOL, COLCLAMP, PRMODECONT 0 */
    if (nenvtex1_on()) {                           /* water: TEX1 bilinear, as every material's TEX1 of the original's pass
                                                      (fn_0026c7b0's block: MMAG / MMIN linear, 0x60 or 0x124 with its LOD K;
                                                      host golden 9 TEX1LOG); the batches' key took a stale TEX1 before */
        ad(0x14, 0x60);
        ff12_b2_reg(0x14, 0x60);
    }
    if (h->flags & NF_ZMSK) ad(0x4e, h->zbuf | 1ull << 32);
    if (h->flags & NF_FOG) ad(0x3d, h->fogcol);
    ad(0x46, 1);
    ad(0x1a, 0);
    ad_send();
    int32_t lm = -1;
    BeNative u;
    memset(&u, 0, sizeof u);
    u.par[0] = 255.0f;
    memcpy(u.fog, h->fog, sizeof u.fog);           /* (--fog) */
    const NenvItem *last = NULL, *lastt = NULL;
    int glast = 0;
#ifndef HLE_VITA
    { static int gl = -1; if (gl < 0) { const char *e = getenv("FF12_NGLOSS_LAST"); gl = e ? atoi(e) : 0; } glast = gl;
      static int dbg = -1; static unsigned np; if (dbg < 0) { const char *e = getenv("FF12_NGLOSS_DBG"); dbg = e ? atoi(e) : 0; }
      if (dbg && hle_frame >= (unsigned)dbg && np < 6) {
          int any = 0; for (uint32_t k = 0; k < h->n; k++) if (items[k].id == NENV_LIT && ((const NenvLit *)(dynsec + items[k].addr))->mode >= 2) any = 1;
          if (any) { np++;
              for (uint32_t k = 0; k < h->n; k++) { const NenvItem *it = &items[k]; int g = it->id == NENV_LIT ? ((const NenvLit *)(dynsec + it->addr))->mode : -1;
                  LOG("NGLOSSORD f%llu pass %u item %u/%u idx %u kind %d test %llx alpha %llx prmode %x tex0 %09llx\n", (unsigned long long)hle_frame, h->pass, k, h->n, it->idx, g,
                      (unsigned long long)it->test, (unsigned long long)it->alpha, it->prmode, (unsigned long long)it->tex0); } } } }
#endif
    for (uint32_t k = 0; k < h->n * (glast ? 2u : 1u); k++) {
        const NenvItem *it = &items[k % h->n];
        if (glast) { int g = it->id == NENV_LIT && ((const NenvLit *)(dynsec + it->addr))->mode >= 2; if ((k < h->n) == g) continue; }
        vs[V_ITEMS]++;
        nt_c[NC_ITEM]++;
        if ((int32_t)it->mat != lm) { lm = (int32_t)it->mat; header(u.m, &mats[lm], mtls); }
        memcpy(u.cs, it->cs, 16);
        u.par[1] = it->uv[0];
        u.par[2] = it->uv[1];
        ff12_b2_reg(0x1b, it->prmode);
        ff12_b2_reg(0x47, it->test);
        ff12_b2_reg(0x42, it->alpha);
        ff12_b2_reg(0x08, it->clamp);
        if (it->ntex) { ff12_b2_reg(0x06, it->tex0); lastt = it; }
        if (it->id == NENV_DYN) draw_dyn(it, &u, dynsec);
        else if (it->id == NENV_LIT) draw_lit(it, &u, dynsec);
        else draw_item(it, &u);
        nt_sw(NT_OWN);
        last = it;
    }
    /* what the pass leaves in the GS (its last item's state; TEST_1, PRMODECONT and ZBUF as the original's end) */
    if (last) { ad(0x1b, last->prmode); ad(0x42, last->alpha); ad(0x08, last->clamp); }
    if (lastt) ad(0x06, lastt->tex0);
    ad(0x47, 0x50000);
    ad(0x1a, 1);
    if (h->flags & NF_ZMSK) ad(0x4e, h->zbuf);
    ad_send();
    nt_sw(NT_OWN);                                 /* (--nenvt: the pass's last part counted) */
}

/* --nenv 2: a --cenv DRAW of the original's pass (u: the uniforms from the VU1 registers) against the prediction */
void ff12_nenv_chk_draw(const CenvRec *r, const BeNative *u)
{
    while (cq_i < ff12_nenv_chk_n && (cq[cq_i].addr != r->addr || cq[cq_i].qwc != r->qwc)) { cq_i++; vs[V_CHK_SKIP]++; }
    if (cq_i >= ff12_nenv_chk_n) return;
    const NenvItem *p = &cq[cq_i];
    const float *pm = cq_m[cq_i];
    cq_i++;
    uint64_t sh[8];
    ff12_b2_shadow(sh);
    const uint64_t tmask = (0x3Full << 14) | (0x3Full << 20) | (0xFull << 26) | (0xFull << 30) | (7ull << 34);
    uint32_t pad = r->pad & ~CENV_NTEX_CHECK;
    int bad = p->id != r->id ? 1 : pad != p->ntex ? 2 : memcmp(pm, u->m, 64) ? 3 : memcmp(p->cs, u->cs, 16) ? 4 :
              (u32f(p->uv[0]) != u32f(u->par[1]) || u32f(p->uv[1]) != u32f(u->par[2])) ? 5 :
              sh[0] != p->prmode ? 6 : sh[2] != p->test ? 7 : sh[3] != p->alpha ? 8 : sh[4] != p->clamp ? 9 :
              ((p->prmode & 0x10) && (sh[5] & tmask) != (p->tex0 & tmask)) ? 10 : 0;
    if (!bad) { vs[V_CHK_OK]++; return; }
    vs[V_CHK_BAD]++;
    static unsigned n;
    if (n++ >= 40) return;
    static const char *const what[11] = {"", "mesh id", "texture", "transform", "colour", "UV scroll", "PRMODE", "TEST",
                                         "ALPHA", "CLAMP", "TEX0"};
    LOG("NENV check f%llu: pass %u item %u (#%d): %s differs: id %u/%u ntex %u/%u PRMODE %llx/%x TEST %llx/%x ALPHA "
        "%llx/%llx CLAMP %llx/%x TEX0 %llx/%llx\n", (unsigned long long)hle_frame, cq_serial, p->idx, cq_i - 1, what[bad],
        r->id, p->id, pad, p->ntex, (unsigned long long)sh[0], p->prmode, (unsigned long long)sh[2], p->test,
        (unsigned long long)sh[3], (unsigned long long)p->alpha, (unsigned long long)sh[4], p->clamp,
        (unsigned long long)(sh[5] & tmask), (unsigned long long)(p->tex0 & tmask));
    if (bad == 3 || bad == 4 || bad == 5) {
        LOG("NENV check   m (actual / predicted):");
        for (int q = 0; q < 16; q++) LOG(" %08x/%08x", u32f(u->m[q]), u32f(pm[q]));
        LOG("\nNENV check   cs %g %g %g %g / %g %g %g %g, uv %g %g / %g %g\n", u->cs[0], u->cs[1], u->cs[2], u->cs[3],
            p->cs[0], p->cs[1], p->cs[2], p->cs[3], u->par[1], u->par[2], p->uv[0], p->uv[1]);
    }
}

#ifdef HLE_VITA
/* (build workaround: mk/Makefile.vita's text/data gap check uses gawk's strtonum, absent with mawk on the build box,
   so its 8 KB relink pad never comes; this pad moves the text end away from the data segment's boundary instead) */
__asm__(".section .text.zz_nenv_pad,\"ax\"\n\t.global ff12_nenv_pad\nff12_nenv_pad:\n\t.space 8192\n\t.text\n");
/* (glow1: --gc-sections dropped the unreferenced pad - and mk/Makefile.vita's own relink pad - so they never moved
   anything; nglow_on references this one, which keeps it) */
#endif
