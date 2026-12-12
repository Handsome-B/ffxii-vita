/* ff12_nchar.c - option C proper (agent nchar, 2026-10-29): the character builder off the game thread's packet path.
 * work/nchar/NCHAR.md.
 *
 * --nchar N (default 0; host FF12_NCHAR):
 *   1 replace: fn_0019e198 (the character builder: obj, obj2, root, rec, bones, t1, pass) runs as native C. It reads the
 *     same scene data (@FOR draw lists, @FDM skin groups / materials / batches, @FTE / @FCT, the bone set, the actor and
 *     root flags), keeps every guest-visible side effect (the bone-set word [bones + 0x284], the caster flag, the texture
 *     slot table / VRAM allocator / obj2+0xe0 slot cache through the game's own helpers called as guest code, the locals
 *     on the guest stack the helpers and the next calls read), counts the same loop back-edges, and makes the chain of
 *     DMA tags and inline data the builder would have written - into a C buffer, not the scratchpad: no packet writes, no
 *     kicks (no MMIO, no DMA walk, no ring copy). The chain - led by the packets already in the half (fn_0019ce60's
 *     lights and constants), which are taken out of the half - goes to the VIF1 side as one record in --cchar3b's CR_C3B
 *     format (the VIF1 side, --cchar3's stored payloads, M1's GPU skinning and the GS side unchanged).
 *     Left to the original (counted): an extra chain (obj+0x1c8), animated CLUTs, another C state open.
 *   2 check (host): each call is predicted first (the native builder with its side effects), the side-effect areas saved,
 *     restored to before; then the original runs and its chunks (copied at the kicks) are compared with the prediction
 *     (tags + inline data, the kicks' CNT 0 terminators dropped) and the side-effect areas with the prediction's.
 *     Needs --cchar3b 0 (the chunks as written).
 * --ncharx N (MEASUREMENT ONLY, default 0, changes the picture): bit 0: fn_0019e198 called from fn_001a01d0 returns at
 *   once; bit 1: fn_001a01d0 returns at once; bit 2: the shadow casters' builder calls return at once; with --nchar 1:
 *   bit 3 the texture / CLUT uploads left out of the chain, bit 4 no record at all (the native builder still runs). */
#include "ff12_defaults.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_loudfb.h"
#include "r5900_rt.h"
#include "ff12_cenv.h"
#include "ff12_cchar3.h"
#include "ff12_eep.h"
#include "ff12_prod.h"
#ifndef HLE_VITA
#include <time.h>
static uint64_t tns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
static uint64_t t_run, t_emit;
uint64_t ff12_nchar_tbuild, ff12_nchar_ttake;
#define TNS() tns()
#else
#define TNS() 0
#endif

typedef uint32_t u32;
typedef uint64_t u64;

int ff12_ncharx_opt = -1;
int ff12_nchartex_opt = -1;                        /* --nchartex N (pack_main.c); -1: host FF12_NCHARTEX */
static int nt_mode = -1;
static int nchartex(void)
{
    if (nt_mode >= 0) return nt_mode;
    const char *e = getenv("FF12_NCHARTEX");
    nt_mode = ff12_nchartex_opt >= 0 ? ff12_nchartex_opt : e ? atoi(e) : FF12_DEF_NCHARTEX;
    int ff12_cenvn_mode(void);
    if (nt_mode && !ff12_cenvn_mode()) { LOG("NCHAR: --nchartex needs --cenvn 1: off\n"); nt_mode = 0; }
    if (nt_mode) LOG("NCHAR: --nchartex %d: character textures native (decoded once, named by their pixels and CLUT; no "
                     "uploads, no CLUT loads)\n", nt_mode);
    return nt_mode;
}
/* --nchartex: the native texture table of the object being built (game thread) and of the record being run (VIF1 side) */
#define NT_MAX 64
typedef struct { uint64_t tex0; uint32_t id, pad; } NtPair;
static NtPair nt_bld[NT_MAX + 1];
static u32 nt_bn, nt_cur_key;
const void *ff12_nchar_emit_nt;
uint32_t ff12_nchar_emit_ntn;
static NtPair nt_run[NT_MAX];
static u32 nt_rn;
int ff12_nchar_nt_on;
#define TEX0_KEY(v) ((v) & ~(7ull << 61))           /* (CLD left out: the chain's copy has it cleared) */
/* the models whose draws all go native (their uploads may be cut): learnt on the VIF1 side per model key - the first
   records of a key keep their uploads (a probe); a record in which a VU1 program ran translated (an image native2 does
   not take: its packets read GS memory) marks the key bad for good. The VIF1 side writes, the game thread reads (a
   stale read only keeps the uploads once more). */
#ifndef FF12_NCREC_ONLY                            /* (the Vita: records draw every model natively; no probes) */
/* host debug FF12_NCVITA=1: the records as the Vita makes them - a record with a batch of an image the records do not
   draw is made all the same (the VIF1 side runs that batch as VIF codes), no texture probes */
static int ncvita(void) { static int v = -1; if (v < 0) { const char *e = getenv("FF12_NCVITA"); v = e ? atoi(e) : 0; } return v; }
#define KS_N 8192
static volatile uint32_t ks_key[KS_N];
static volatile uint8_t ks_st[KS_N];               /* 0 free, 1 good, 2 bad */
static int ks_get(uint32_t key)
{
    for (uint32_t k = 0, s = (key * 0x9E3779B1u) >> 19; k < KS_N; k++, s = (s + 1) & (KS_N - 1)) {
        uint8_t st = ks_st[s];
        if (!st) return 0;
        if (ks_key[s] == key) return st;
    }
    return 0;
}
static void ks_set(uint32_t key, int st)
{
    for (uint32_t k = 0, s = (key * 0x9E3779B1u) >> 19; k < KS_N; k++, s = (s + 1) & (KS_N - 1)) {
        if (!ks_st[s]) { ks_key[s] = key; __sync_synchronize(); ks_st[s] = (uint8_t)st; return; }
        if (ks_key[s] == key) { if (ks_st[s] != 2) ks_st[s] = (uint8_t)st; return; }
    }
}
#else
static void ks_set(uint32_t key, int st) { (void)key; (void)st; }
#endif
static uint32_t nt_key, nt_keyon, nt_bad;
uint64_t ff12_nchar_vst[4];                        /* VIF1 side: keys good, bad, records with a table */
void ff12_nchar_ntab(const void *pairs, uint32_t n)
{
    if (!pairs) {                                  /* (the record's end) */
        if (nt_keyon) { ks_set(nt_key, nt_bad ? 2 : 1); ff12_nchar_vst[nt_bad ? 1 : 0]++; }
        nt_keyon = 0; nt_rn = 0; ff12_nchar_nt_on = 0;
        return;
    }
    const NtPair *q = (const NtPair *)pairs;
    if (n && q[0].id == 0xFFFFFFFFu) { nt_key = (uint32_t)q[0].tex0; nt_keyon = 1; nt_bad = 0; q++; n--; }
    if (n > NT_MAX) n = NT_MAX;
    if (n) memcpy(nt_run, q, n * sizeof(NtPair));
    nt_rn = n;
    ff12_nchar_nt_on = nt_rn > 0;
    if (n) ff12_nchar_vst[2]++;
}
void ff12_nchar_vif_translated(void) { if (nt_keyon) nt_bad = 1; }   /* ff12_vif1.c: a VU1 program ran translated */
uint32_t ff12_nchar_ntex(uint64_t tex0)
{
    uint64_t k = TEX0_KEY(tex0);
    for (u32 i = 0; i < nt_rn; i++) if (nt_run[i].tex0 == k) return nt_run[i].id;
    { static unsigned nl; if (nl++ < 30) { char b[512]; int o = 0; for (u32 i = 0; i < nt_rn && o < 480; i++) o += snprintf(b + o, sizeof b - o, " %llx", (unsigned long long)nt_run[i].tex0);
        LOG("NCHARTEX miss f%llu: tex0 %llx not in%s\n", (unsigned long long)hle_frame, (unsigned long long)tex0, b); } }
    return 0;
}
static u32 nt_find(uint64_t tex0)
{
    uint64_t k = TEX0_KEY(tex0);
    for (u32 i = 0; i < nt_bn; i++) if (nt_bld[i].tex0 == k) return nt_bld[i].id;
    return 0;
}
int ff12_nchar_opt = -1;
int ff12_nchar_k4join;                             /* --ncharjoin N (default 1 with --nchar 1): a kind-4 batch is not ended by a
                                                      pass's empty PRIM tag (ff12_b2.c) */
int ff12_ncharjoin_opt = -1;
int ff12_ncharring_opt = -1;
int ff12_ncharwords_opt = -1;
int ff12_ncharpal_opt = -1;                        /* --ncharpal N (default 1): bone matrices once per record */                      /* --ncharwords N (default 1): CNTs and small REFs as one VIF word run */                       /* --ncharring N (default 1): the chain copied into the MFIFO ring first */
int ff12_nchar_depth;                              /* inside fn_001a01d0 */
int ff12_ncharx(void)
{
    static int v = -1;
    if (v >= 0) return v;
    const char *e = getenv("FF12_NCHARX");
    v = ff12_ncharx_opt >= 0 ? ff12_ncharx_opt : e ? atoi(e) : 0;
    if (v) LOG("NCHAR: --ncharx %d (MEASUREMENT: character builder calls skipped, the picture is wrong)\n", v);
    return v;
}
static int n_state = -1;
static int nc_mark;                                /* (--nchar 3: below) */
int ff12_nchar_mode(void)
{
    if (n_state >= 0) return n_state;
    const char *e = getenv("FF12_NCHAR");
    int m = ff12_nchar_opt >= 0 ? ff12_nchar_opt : e ? atoi(e) : FF12_DEF_NCHAR;
    n_state = m <= 0 ? 0 : m >= 3 ? 3 : m;
    { const char *j = getenv("FF12_NCHARJOIN"); ff12_nchar_k4join = n_state == 1 && (ff12_ncharjoin_opt >= 0 ? ff12_ncharjoin_opt : j ? atoi(j) : 1); }
#ifdef FF12_NCREC_ONLY                             /* (the Vita: records only; 0 the original builder, measurement) */
    if (n_state) n_state = 3;
#endif
    { const char *j = getenv("FF12_NCHARJOIN"); ff12_nchar_k4join = n_state != 2 && (ff12_ncharjoin_opt >= 0 ? ff12_ncharjoin_opt : j ? atoi(j) : 1); }
    nc_mark = n_state == 3;
    if (n_state)
        LOG("NCHAR: --nchar %d: the character builder fn_0019e198 %s\n", n_state,
            n_state == 2 ? "predicted natively and checked against the original (check, nothing changes)"
                         : n_state == 3 ? "run natively: no packets, no kicks; each object goes to the VIF1 side as a draw "
                                          "record (no VIF replay)"
                                        : "run natively: no packets, no kicks; its chain goes to the VIF1 side as one record");
    return n_state;
}

/* ------------------------------------------------------------------ counters */
enum { N_CALLS, N_NATIVE, N_FB_C8, N_FB_ANIM, N_FB_STATE, N_BATCH, N_QW, N_TEX, N_CLUT, N_HALFQW, N_KICKS,
       N_CHK, N_CHK_OK, N_CHK_CHAIN, N_CHK_SIDE, N_CHK_SKIP, N_BE, N_GBE, N_GMMIO, N_GVT, N_GKICK, N_PBE, N_EXTRA, N_EXTRAQW, N_DEFER, N_NTX, N_NTX_KEPT, N_NTX_CUTQW, N_NTX_PROBE, N_NTX_BADKEY, N_NTX_UNKOBJ, N_N };
static u64 nc[N_N];
FF12_FB(fbc8, "nchar: left to original (extra chain)", nc[N_FB_C8])
FF12_FB(fbanim, "nchar: left to original (animated CLUT)", nc[N_FB_ANIM])
FF12_FB(fbstate, "nchar: left to original (state)", nc[N_FB_STATE])

/* ------------------------------------------------------------------ the chain being made */
static uint8_t *vq;
static u32 vn, vcap;
static uint8_t *vput(void)
{
    if (vn == vcap) {
        vcap = vcap ? 2 * vcap : 4096;
        vq = realloc(vq, 16u * (size_t)vcap);
        if (!vq) { LOG("NCHAR: no memory for the chain\n"); abort(); }
    }
    return vq + 16u * vn++;
}
static void q4(u32 a, u32 b, u32 c, u32 d) { u32 w[4] = {a, b, c, d}; memcpy(vput(), w, 16); }
static void q2(u64 lo, u64 hi) { uint8_t *p = vput(); memcpy(p, &lo, 8); memcpy(p + 8, &hi, 8); }

/* the original's room checks on a virtual half (the real one's start, end and capacity): the kicks it would have made */
static u32 h_cur, h_end, h_cap, h_kicks;
static void room(u32 need)
{
    if (h_cur + need >= h_end) { h_kicks++; h_cur = h_end - h_cap; }
}
static inline void adv(u32 bytes) { h_cur += bytes; }

/* --nchar 3: the batch sections of the chain (ff12_ncobj_emit makes them NI_BAT items) */
typedef struct { u32 q0, q1, sk, stp, msc, m0, nm, addr, qwc; } BMark;
static BMark *bmk;
static u32 nbm, bmk_cap, *bmat, nbmat, bmat_cap;   /* (nc_mark, at the top: 1 = nb_run notes the sections) */

/* ------------------------------------------------------------------ guest state */
static R5900Ctx *C;
static int count_be;                               /* 1: back-edges counted (replace), 0: check's prediction */
static inline void BE(u32 a)
{
    nc[N_BE]++;
    if (!count_be) return;
    hle_where = a;
    if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(C);
}
static inline u64 gd(u32 a) { u64 v; memcpy(&v, hle_ram + (a & (HLE_RAM_SIZE - 1)), 8); return v; }
static inline void sd_(u32 a, u64 v) { memcpy(hle_ram + (a & (HLE_RAM_SIZE - 1)), &v, 8); }
static inline int32_t sbv(u32 a) { return (int8_t)gb(a); }
static inline int32_t shv(u32 a) { return (int16_t)gh(a); }
static uint64_t t_gcall, n_gcall, t_tex;
static u32 gcall(u32 fn, int n, u32 a0, u32 a1, u32 a2)
{
#ifndef HLE_VITA
    uint64_t t0 = tns(); u32 r = hle_call(C, fn, n, a0, a1, a2); t_gcall += tns() - t0; n_gcall++; return r;
#else
    EEP_SUB(EEP_S_NCH_HELP);
    u32 r = hle_call(C, fn, n, a0, a1, a2);
    EEP_SUB_END();
    return r;
#endif
}

/* the game's small helpers without loops or calls out, as native C (the same reads and writes; no back-edges) */
static u32 h_1a0870(u32 a0)                        /* slot table lookup: the entry of slot id a0, else 0 */
{
    a0 &= 0xffff;
    u32 e = gw(0x475ac0u) + 48u * (a0 & 0xff);
    return gh(e) == a0 ? e : 0;
}
static u32 h_1a0ad0(u32 a0, u32 a1)                /* room in allocator a0 for a1 bytes */
{
    u32 b = 0x475ad0u + 4u * a0;
    return a1 < gw(b + 8) - gw(b) ? 1u : 0u;
}
static u32 h_1a0af8(u32 a0, u32 a1, u32 a2)        /* allocate a1 bytes from the bottom (a2 0) or the top (1) */
{
    if (!h_1a0ad0(a0, a1)) return 0;
    if (a2 == 0) { u32 p = 0x475ad0u + 4u * a0, s = gw(p); sw_(p, s + a1); return s; }
    if (a2 == 1) { u32 p = 0x475ad8u + 4u * a0, v = gw(p) - a1; sw_(p, v); return v; }
    return 0;
}
static u32 h_19b488(u32 o2, u32 c)                 /* a CLUT's source address */
{
    u32 a2 = gw(o2 + 0x1ec);
    if (a2 == 0xffffffffu) return 0;
    a2 += gw(o2 + 0x1d0);
    if (!(c < gw(a2 + 12))) return 0;
    u32 v1 = a2 + 48 + 16 * c;
    return a2 + gw(v1 + 12) + (u32)((int32_t)gh(v1 + 2) * (int32_t)sbv(o2 + 0xaa));
}
static int nat_help = -1;
#define NH() (nat_help < 0 ? (nat_help = getenv("FF12_NCHARHELP") ? atoi(getenv("FF12_NCHARHELP")) : 1) : nat_help)
#define H870(x) (NH() ? h_1a0870(x) : gcall(0x001a0870, 1, (x), 0, 0))
#define HAD0(a, b) (NH() ? h_1a0ad0(a, b) : gcall(0x001a0ad0, 2, (a), (b), 0))
#define HAF8(a, b, c2) (NH() ? h_1a0af8(a, b, c2) : gcall(0x001a0af8, 3, (a), (b), (c2)))
#define H488(a, b) (NH() ? h_19b488(a, b) : gcall(0x0019b488, 2, (a), (b), 0))                          /* (FF12_NCHARHELP=0: the helpers as guest calls, for A/B) */

/* ------------------------------------------------------------------ fn_0019d868: the skin group's header (VU 65-66, TEST) */
static void nb_d868(u32 obj, u32 s4, u32 pair, u32 pass)
{
    room(64);
    q4(0x10000002u, 0, 0x01000404u, 0x6c020041u); adv(16);
    u32 p0 = gw(pair), p1 = gw(pair + 4), w4 = gw(s4 + 4);
    q4(w4 & 1, (p0 || p1) ? 1u : 0u, p1, p0); adv(16);
    q4((u32)sbv(s4 + 8), (u32)sbv(s4 + 9), (w4 >> 28) & 1, (w4 >> 29) & 1); adv(16);
    room(96);
    q4(0x10000003u, 0, 0, 0x50000003u); adv(16);
    q2(0x1000000000008002ull, 14); adv(16);
    float f1;
    if (pass && (gd(obj + 0x200) & (1ull << 37))) f1 = (float)(int32_t)gb(obj + 0xac);
    else f1 = (float)(int32_t)((w4 >> 1) & 0x7f);
    float f0;
    u32 fw = gw(0x474e4c);
    memcpy(&f0, &fw, 4);
    f1 = f1 * f0;
    int32_t s1;
    if (f1 >= 2147483648.0f) s1 = 0x7fffffff;
    else if (f1 <= -2147483648.0f) s1 = (int32_t)0x80000000u;
    else s1 = (int32_t)f1;                         /* (cvt.w.s: towards zero) */
    u32 a0 = gw(obj + 0xdc);
    if (a0) {
        u64 sp = C->r[29].d[0];
        C->r[29].d[0] = sp - 64;                   /* (d868's frame) */
        u32 v0 = gcall(0x0018b288, 1, a0, 0, 0);
        C->r[29].d[0] = sp;
        if (v0 && (gw(v0 + 0x134) & 8)) {
            int32_t m = (int32_t)gw(0x475ab0);
            if (!(m < s1)) s1 = m;
        }
    }
    int caster = (gw(obj + 8) & 8) != 0;
    q2(caster ? 0x34000ull : (((u64)(int64_t)s1 << 4) | 0x5100dull), 71);
    q2(caster ? 0x34000ull : (((u64)(int64_t)s1 << 4) | 0x51001ull), 72);
    adv(32);
}

/* ------------------------------------------------------------------ fn_0019dc40: the material (ALPHA, CLAMP, VU 70-71) */
static u32 dcare[4096], ndc;                     /* chain quadwords whose upper 8 bytes are stale stack (check) */
/* --nchartex with --nchar 3: the TEX0 quadwords whose CLD was cleared (their place in the chain and the words as the
   builder made them), put back when the object keeps its uploads (nt_cut_end) */
#define CS_MAX 4096
static u32 cs_pos[CS_MAX], cs_n;
static u64 cs_lo[CS_MAX], cs_hi[CS_MAX];
static u32 dc_loc;                                 /* its frame's two TEX0 words on the guest stack (read uninitialised
                                                      when the material names no texture: kept in guest memory) */
static void nb_dc40(u32 m, u32 nib, u32 tex0, u32 pass)
{
    room(160);
    q4(0x10000008u, 0, 0, 0x50000005u); adv(16);
    q2(0x1000000000008004ull, 14); adv(16);
    u64 al1 = pass ? 0x800000004aull : 0x8000000044ull, al2 = al1;
    u32 h0 = gh(m), cnt = gb(m + 2), t1 = m + 12;
    if (!pass && (h0 & 1)) {
        for (u32 k = 0; k < cnt; k++) {
            u64 v = (u64)gb(t1) | ((u64)gb(t1 + 1) << 32);
            if (k == 0) al1 = v; else if (k == 1) al2 = v;
            t1 += 2;
            if (k + 1 < cnt) BE(0x19ddd0);
        }
    }
    q2(al1, 66); q2(al2, 67); adv(32);
    u64 cl1 = 0, cl2 = 0;
    if (h0 & 4) {
        for (u32 k = 0; k < cnt; k++) {
            u32 b = gb(t1);
            u64 v = (u64)((b & 1) | (((b >> 1) & 1) << 2));
            if (k == 0) cl1 = v; else if (k == 1) cl2 = v;
            t1 += 2;
            if (k + 1 < cnt) BE(0x19de60);
        }
    }
    q2(cl1, 8); q2(cl2, 9); adv(32);
    for (u32 k = 0; k < cnt; k++) {
        u32 i = gw(nib + 4 * k);
        sd_(dc_loc + 8 * k, gd(tex0 + 8 * i));
        if (k + 1 < cnt) BE(0x19dec8);
    }
    q4(0, 0, 0x01000101u, 0x6c020046u); adv(16);
    u32 h2 = gh(m + 2);
    q4((h2 >> 8) & 1, (h2 >> 9) & 1, 0, 0); adv(16);
    if (cnt < 2 && ndc < 4096) dcare[ndc++] = vn;   /* (the second word: stale stack, unused - check masks it) */
    {
        u64 lo = gd(dc_loc), hi = gd(dc_loc + 8);
        if (nt_bn && cs_n < CS_MAX) {              /* (--nchartex: a native texture's TEX0 without its CLUT load) */
            u64 l0 = lo, h0 = hi;
            if (nt_find(lo)) lo = TEX0_KEY(lo);
            if (cnt >= 2 && nt_find(hi)) hi = TEX0_KEY(hi);
            if (lo != l0 || hi != h0) { cs_pos[cs_n] = vn; cs_lo[cs_n] = l0; cs_hi[cs_n] = h0; cs_n++; }
        }
        q2(lo, hi); adv(16);
    }
}

/* ------------------------------------------------------------------ the extra chains (obj+0x1c4 / 0x1c8) */
/* fn_0036d760 says how many quadwords, then fn_0036d298 / fn_0036d520 (guest code) write them at a packet pointer and
   return its end: the guest writes them into the scratchpad's free room (after the half's packets, else the other
   half: both hold nothing the drain still needs - it walked them inside the kick), copied into the chain from there */
static void nb_extra(u32 obj, u32 writer)
{
    u32 a0 = gw(obj + 0x1c4), a1 = gw(obj + 0x1c8);
    u32 nq = gcall(0x0036d760, 2, a0, a1, 0);
    room(16u * nq + 16u);
    u32 idx = gw(0x4a7bc0u), half = 0x4a7ba0u + 16u * idx, cap = 16u * gw(half + 8), at = gw(half + 4);
    if (at + 16u * nq + 16u > gw(half) + cap) at = gw(0x4a7ba0u + 16u * (1u - idx));
    u32 end = gcall(writer, 3, a0, a1, at);
    nc[N_EXTRA]++;
    if (end > at && end - at < 0x4000u) {
        u32 n = (end - at) / 16u;
        for (u32 k = 0; k < n; k++) memcpy(vput(), hle_ram + ((at + 16u * k) & (HLE_RAM_SIZE - 1)), 16);
        adv(end - at);
        nc[N_EXTRAQW] += n;
    }
}

/* ------------------------------------------------------------------ fn_0019e198 */
typedef struct { u32 obj, obj2, root, rec, bones, t1, pass; } NbArgs;
uint32_t ff12_cenv_tex_char(uint32_t pix, uint32_t clut, int psm, int w, int h, int tw, int th, uint32_t call, int dpsm,
                            int dbw, int tbw, uint32_t cbytes);   /* ff12_cenv.c */
static u32 tx_pix[256], tx_r0[256], tx_r1[256], cl_src[256], cl_bytes[256], cl_r0[256], cl_r1[256];
static uint16_t tx_w[256], tx_h[256];
static uint8_t tx_dpsm[256], tx_on[256], tx_keep[256], tx_nat[256], cl_on[256], cl_keep[256], cl_nat[256];
/* --b3j8 bit 0 (1; batch 3 J8): the indices where any of the six flag arrays above is set, so the builder's clears and
   its cut loop walk those instead of 256 entries (the same flags: exact) */
extern int ff12_b3j8;
static uint8_t fl_in[256], fl_ix[256];
static u32 fl_n;
static inline void flm(u32 k) { if (ff12_b3j8 & 1) { k &= 255; if (!fl_in[k]) { fl_in[k] = 1; fl_ix[fl_n++] = (uint8_t)k; } } }
static inline void fl_clr(u32 k) { tx_on[k] = tx_keep[k] = tx_nat[k] = 0; cl_on[k] = cl_keep[k] = cl_nat[k] = 0; }
/* --nchartex's cut of the uploads no native draw needs: with --nchar 3 decided at the draw list's end (nt_cut_end), when
   the batches' images are known - a batch whose image the record does not draw runs as VIF codes on the VIF1 side
   (ff12_cchar.c nc_unknown) and its draws read GS memory: that object keeps every upload and CLUT load (the Viera
   village cutscene's noise-textured characters, 2026-11-14) */
static uint8_t *nt_drop;
static u32 nt_dcap, nt_dat, nt_dpend;
static int nc_gkind(u32 sk, u32 stp);
static void nt_cut_end(void)
{
    nt_dpend = 0;
    for (u32 i = 0; i < nbm; i++)
        if (bmk[i].msc && !nc_gkind(bmk[i].sk, bmk[i].stp)) {
            for (u32 k = 0; k < cs_n; k++) {       /* (the CLUT loads back: the TEX0 words as the builder made them) */
                uint8_t *p = vq + 16u * cs_pos[k];
                memcpy(p, &cs_lo[k], 8);
                memcpy(p + 8, &cs_hi[k], 8);
            }
            nc[N_NTX_UNKOBJ]++;
            return;
        }
    u32 w = 0;
    for (u32 r = 0; r < vn; r++) {
        if (r < nt_dat && nt_drop[r]) { nc[N_NTX_CUTQW]++; continue; }
        if (w != r) memcpy(vq + 16u * w, vq + 16u * r, 16);
        w++;
    }
    u32 d = vn - w;                                /* (every place noted since lies after the cut quadwords) */
    vn = w;
    for (u32 i = 0; i < nbm; i++) { bmk[i].q0 -= d; bmk[i].q1 -= d; }
    for (u32 k = 0; k < ndc; k++) if (dcare[k] >= nt_dat) dcare[k] -= d;
}
/* 0: left to the original (nothing done); 1: done (vq / vn: the chain) */
static int nb_run(const NbArgs *A, u32 spb)
{
    const int noup = (ff12_ncharx() & 8) != 0;
    int ntx = nchartex() > 0 && count_be;          /* (replace only) */
    nt_bn = 0;
    nt_cur_key = 0;
    nt_dpend = 0;
    cs_n = 0;
    const u32 obj = A->obj, obj2 = A->obj2, root = A->root, rec = A->rec, bones = A->bones, t1 = A->t1 & 1,
              pass = A->pass;
    vn = 0;
    ndc = 0;
    h_kicks = 0;
    nbm = 0;
    nbmat = 0;
    const u32 T0 = spb + 0, SLOT = spb + 304, CLA = spb + 432, NIB = spb + 560, PAIR = spb + 576, TL = spb + 592,
              CL = spb + 624, ARR = spb + 256;
    int32_t act_i = shv(rec + 0xa8);
    int32_t lod = sbv(obj + 0xab), var2 = sbv(obj2 + 0xa9);
    u32 rec_a6 = gb(rec + 0xa6);
    u32 actor = 0;
    if (act_i != -1) {
        u32 a = gw(0x475b84) + 0x680u * (u32)act_i;
        actor = gw(a + 0x264) ? a : 0;
    }
    u32 c1d0 = gw(obj2 + 0x1d0), o1d0 = gw(obj + 0x1d0), r1d0 = gw(root + 0x1d0);
    u32 FOR = 0, FDM = 0, FTE = 0, FCT = 0, s0f = 0;
    if (c1d0 && o1d0 && r1d0) {
        u32 fdm = gw(obj2 + 0x1dc), ofor = gw(obj + 0x1d8), cfor = gw(obj2 + 0x1d8), fte = gw(obj2 + 0x1e8),
            fct = gw(obj2 + 0x1ec);
        if (fdm != 0xffffffffu && ofor != 0xffffffffu && cfor != 0xffffffffu && fte != 0xffffffffu && fct != 0xffffffffu) {
            FDM = c1d0 + fdm; FOR = o1d0 + ofor; s0f = c1d0 + cfor; FTE = c1d0 + fte; FCT = c1d0 + fct;
        }
    }
    if (FOR && gw(FOR) != 0x524f4640u) FOR = 0;
    u32 osfl = gw(obj + 8);
    int caster = (osfl & 8) != 0;
    u32 vsel = (u32)sbv(obj + 0xa8);
    if (FOR && FTE && FCT && !caster) {            /* animated CLUTs: left to the original (fn_0039f368 writes them) */
        u32 eb = FOR + gh(FOR + 0x38), n = gb(FOR + 0x30), e = 0;
        for (u32 k = 0; k < n; k++) if (gb(eb + 0xe0 * k) == vsel) { e = eb + 0xe0 * k; break; }
        if (e && sbv(root + 0xaa) != 3) {
            u32 s5 = t1 ? e + 128 : e + (u32)lod * 32 + 32, s3 = t1 ? gb(e + 0x1c) : gb(e + 5 + (u32)lod);
            u32 sp812 = s0f + gh(s0f + 0x34), sp816 = s0f + gh(s0f + 0x36), str = gb(FOR + 0x32);
            for (u32 k = 0; k < s3; k++) {
                u32 it = gb(s5 + k), t0 = gb(it * 3 + sp812 + (u32)lod);
                u32 c = gb(sp816 + 2 * (str * (u32)var2 + t0) + 1);
                if (gw(obj2 + 0x120 + 4 * c) != 0xffffffffu) { nc[N_FB_ANIM]++; return 0; }
            }
        }
    }
#ifndef FF12_NCREC_ONLY
    if (ntx && !ncvita()) {                        /* (--nchartex: the model's key; its state learnt on the VIF1 side) */
        uint32_t ab = actor ? (uint32_t)((gd(actor + 0x488) >> 27) & 1) : (uint32_t)((gd(0x488) >> 27) & 1);
        uint32_t k = c1d0 * 0x9E3779B1u ^ (vsel & 0xff) * 0x85EBCA77u ^ ((u32)lod & 0xff) * 0xC2B2AE3Du ^ t1 * 0x27D4EB2Fu ^
                     ab * 0x165667B1u ^ (u32)((gd(root + 0x200) >> 32) & 1) * 0xD3A2646Cu ^ rec_a6 * 0xFD7046C5u ^ obj2;
        nt_cur_key = k ? k : 1;
        int st = ks_get(nt_cur_key);
        if (st != 1) { ntx = 0; nc[st == 2 ? N_NTX_BADKEY : N_NTX_PROBE]++; }
    }
#endif
    /* ---- from here the original's effects */
    u32 set = (gd(rec + 0xa0) & (0xfull << 56)) ? bones + 64 : bones;
    sw_(bones + 0x284, set);
    const u32 sp768 = set;
    gcall(0x0045ea54, 3, SLOT, 0, 128);            /* (memset of the slot words) */
    u32 sp736 = 0;
    if (caster) {
        u64 f = gd(obj + 0x200);
        sp736 = ((f >> 32) & 1) ? 0xffffffffu : 0;
        sd_(obj + 0x200, f & ~(1ull << 32));
    }
    if (!FOR || !FTE || !FCT) goto restore;
    {
        u32 sp812 = s0f + gh(s0f + 0x34), sp816 = s0f + gh(s0f + 0x36), entries = FOR + gh(FOR + 0x38);
        u32 half = 0x4a7ba0u + 16u * gw(0x4a7bc0u);
        h_cap = 16u * gw(half + 8); h_end = gw(half) + h_cap; h_cur = gw(half + 4);
        room(32);
        q2(gd(0x004efc90u), 0); adv(16);
        u32 n = gb(FOR + 0x30), e = entries, s4 = 0;
        if (!n) goto tail;
        if (gb(e) != vsel) {
            for (;;) {
                s4++;
                e += 0xe0;
                if (!((int32_t)s4 < (int32_t)n)) goto tail;
                if (gb(e) == vsel) break;
                BE(0x19e4d0);
            }
        }
        u32 s5 = t1 ? e + 128 : e + (u32)lod * 32 + 32;
        u32 s3 = t1 ? gb(e + 0x1c) : gb(e + 5 + (u32)lod);
        u32 str = gb(FOR + 0x32);
        ff12_eep_sub = EEP_S_NCH_TEX;                 /* (crowd2: the textures / CLUTs part) */
        if (!caster) {
            u32 s8 = 0, nclut = 0;
            if (ff12_b3j8 & 1) { for (u32 q = 0; q < fl_n; q++) { fl_clr(fl_ix[q]); fl_in[fl_ix[q]] = 0; } fl_n = 0; }
            else {
            memset(tx_on, 0, sizeof tx_on); memset(tx_keep, 0, sizeof tx_keep); memset(tx_nat, 0, sizeof tx_nat);
            memset(cl_on, 0, sizeof cl_on); memset(cl_keep, 0, sizeof cl_keep); memset(cl_nat, 0, sizeof cl_nat);
            }
            u32 ntex = gb(FTE + 0x30);
            for (u32 k = 0; k < ntex; k++) {
                sb_(TL + s8, gb(FTE + 0x31 + k));
                s8 = (s8 + 1) & 0xff;
                if (k + 1 < ntex) BE(0x19e588);
            }
            for (u32 k = 0; k < s3; k++) {
                u32 it = gb(s5 + k), t0 = gb(it * 3 + sp812 + (u32)lod);
                u32 p = sp816 + 2 * (str * (u32)var2 + t0);
                u32 cl = gb(p + 1), tx = gb(p);
                u32 j = 0;
                if (s8 && tx != gb(TL)) {
                    for (j = 1; j < s8; j++) { if (gb(TL + j) == tx) break; BE(0x19e630); }
                }
                if (j == s8) { sb_(TL + j, tx); s8 = (j + 1) & 0xff; }
                j = 0;
                if (nclut && cl != gb(CL)) {
                    for (j = 1; j < nclut; j++) { if (gb(CL + j) == cl) break; BE(0x19e698); }
                }
                if (j == nclut) { sb_(CL + j, cl); nclut = (j + 1) & 0xff; }
                if (k + 1 < s3) BE(0x19e5c8);
            }
            u32 tot = 0;
            for (u32 k = 0; k < s8; k++) { tot += gw(FTE + 32 * gb(TL + k) + 0x40); if (k + 1 < s8) BE(0x19e6f8); }
            for (u32 k = 0; k < nclut; k++) { tot += gh(FCT + 16 * gb(CL + k) + 0x30); if (k + 1 < nclut) BE(0x19e730); }
            if (!HAD0(1, tot)) {
                gcall(0x001a0a30, 2, 1, 0, 0);
                gcall(0x001a0a30, 2, 1, 1, 0);
                gcall(0x001a08e8, 0, 0, 0, 0);
            }
            for (u32 k = 0; k < s8; k++) {
                u32 t = gb(TL + k), s1 = FTE + 32 * t + 0x40;
                u32 sl = H870(gh(obj2 + 0xe0 + 2 * t));
                if (!sl) {
                    gcall(0x0019b920, 3, obj2, t, s1);
                    sl = gcall(0x001a08a0, 1, gw(s1 + 0x1c), 0, 0);
                    if (!sl) { if (k + 1 < s8) BE(0x19e798); continue; }
                    sh_(obj2 + 0xe0 + 2 * t, gh(sl));
                } else if (gw(sl + 4) != gw(s1 + 0x1c)) {
                    gcall(0x0019b920, 3, obj2, t, s1);
                    sl = gcall(0x001a08a0, 1, gw(s1 + 0x1c), 0, 0);
                    sh_(obj2 + 0xe0 + 2 * t, gh(sl));
                }
                u32 pix = gw(sl + 0x10) + FTE, w = gh(sl + 0x26), h = gh(sl + 0x28), psm = gh(sl + 0x2a);
                tx_pix[t] = pix; tx_w[t] = (uint16_t)w; tx_h[t] = (uint16_t)h; tx_dpsm[t] = (uint8_t)psm; tx_r0[t] = vn;
                u32 sz = gw(sl + 0x18);
                u32 va = HAF8(1, gw(s1), 0);
                sw_(sl + 0x14, va);
                sh_(sl + 0x1c, (uint16_t)(gh(sl + 0x1c) | 1));
                sw_(SLOT + 4 * t, gh(sl));
                u32 vsave = vn;
                room(112);
                q4(0x10000005u, 0, 0, 0x50000005u); adv(16);
                q2(0x1000000000000004ull, 14); adv(16);
                u32 dbw = w >> 6;
                u64 bb = ((u64)(gw(sl + 0x14) >> 8) << 32) | ((u64)psm << 56) | (dbw ? (u64)dbw << 48 : 1ull << 48);
                q2(bb, 0x50); adv(16);
                q2(0, 0x51); adv(16);
                q2((u64)w | ((u64)h << 32), 0x52); adv(16);
                q2(0, 0x53); adv(16);
                if ((int32_t)sz > 0x3ffff) {
                    int32_t left = (int32_t)sz;
                    u32 a = pix;
                    while (left > 0) {
                        room(64);
                        int32_t piece = left > 0x3ffff ? 0x40000 : left;
                        left -= piece;
                        u32 nq = (u32)(piece >> 4);
                        q4(0x10000001u, 0, 0, 0x50000001u); adv(16);
                        q2((u64)(nq | 0x8000) | (1ull << 59), 0); adv(16);
                        q4(nq | 0x30000000u, a, 0, nq | 0x50000000u); adv(16);
                        a += (u32)piece;
                        if (left > 0) BE(0x19ea70);
                    }
                } else {
                    room(64);
                    u32 nq = (u32)((int32_t)(sz + (((int32_t)sz < 0) ? 15 : 0)) >> 4);
                    q4(0x10000001u, 0, 0, 0x50000001u); adv(16);
                    q2((u64)(nq | 0x8000) | (1ull << 59), 0); adv(16);
                    q4(nq | 0x30000000u, pix, 0, nq | 0x50000000u); adv(16);
                }
                nc[N_TEX]++;
                tx_r1[t] = vn; tx_on[t] = 1; flm(t);
                if (noup) vn = vsave;                 /* (--ncharx 8: measurement, the upload left out) */
                if (k + 1 < s8) BE(0x19e798);
            }
            for (u32 k = 0; k < nclut; k++) {
                u32 c = gb(CL + k), cs = FCT + 16 * c + 0x30;
                u32 va = HAF8(1, gh(cs), 1);
                sw_(CLA + 4 * c, va);
                cl_r0[c] = vn;
                u32 vsave = vn;
                room(144);
                q4(0x10000006u, 0, 0, 0x50000006u); adv(16);
                q2(0x1000000000000004ull, 14); adv(16);
                u32 dbw = gb(cs + 4) >> 6;
                int32_t vs = (int32_t)va;
                u64 bb = ((u64)(u32)((vs + (vs < 0 ? 255 : 0)) >> 8) << 32) | (dbw ? (u64)dbw << 48 : 1ull << 48);
                q2(bb, 0x50); adv(16);
                q2(0, 0x51); adv(16);
                q2((u64)gb(cs + 4) | ((u64)gh(cs + 6) << 32), 0x52); adv(16);
                q2(0, 0x53); adv(16);
                u32 nq = gh(cs + 2) >> 4;
                q2((u64)(nq | 0x8000) | (1ull << 59), 0); adv(16);
                u32 src = H488(obj2, c);
                q4(nq | 0x30000000u, src, 0, nq | 0x50000000u); adv(16);
                nc[N_CLUT]++;
                cl_src[c] = src; cl_bytes[c] = 16u * nq; cl_r1[c] = vn; cl_on[c] = 1; flm(c);
                if (noup) vn = vsave;
                if (k + 1 < nclut) BE(0x19ed00);
            }
            /* the TEX0 per draw-list texture item (the builder's sp + 8 * item) */
            for (u32 k = 0; k < s3; k++) {
                u32 it = gb(s5 + k), t0 = gb(it * 3 + sp812 + (u32)lod);
                u32 p = sp816 + 2 * (str * (u32)var2 + t0);
                u32 tx = gb(p), cl = gb(p + 1);
                u32 sl = H870(gh(SLOT + 4 * tx));
                if (sl) {
                    u64 cbp = (u64)(int64_t)(int32_t)gw(CLA + 4 * cl) >> 8;
                    u64 tbp = gw(sl + 0x14) >> 8;
                    u32 tbw = (u32)gh(sl + 0x1e) >> 6;
                    u64 psm = gh(sl + 0x22), tw = gb(sl + 0x2e), th = gb(sl + 0x2f);
                    u64 base = tbp | (1ull << 61) | (tw << 26) | (1ull << 34) | (th << 30) | (cbp << 37) | (psm << 20);
                    u64 tex0v = tbw < 2 ? base | 0x8000ull : base | ((u64)tbw << 14);
                    sd_(T0 + 8 * it, tex0v);
                    if (ntx) {                         /* (--nchartex: (pixels, CLUT) as a native texture) */
                        u32 id = 0;
                        int clutted = psm == 0x13 || psm == 0x14;
                        if (tx_on[tx] && (!clutted || (cl_on[cl] && (cl_bytes[cl] == (psm == 0x13 ? 1024u : 64u) ||
                                                                       (psm == 0x13 && cl_bytes[cl] == 512u)))))
                            { uint64_t q0 = TNS(); id = ff12_cenv_tex_char(tx_pix[tx], clutted ? cl_src[cl] : 0, (int)psm, tx_w[tx], tx_h[tx],
                                                    1 << (tw & 15), 1 << (th & 15), (u32)(hle_frame >> 6), tx_dpsm[tx],
                                                    tx_w[tx] >> 6 ? tx_w[tx] >> 6 : 1, tbw < 2 ? 2 : (int)tbw, clutted ? cl_bytes[cl] : 0);
#ifndef HLE_VITA
                              t_tex += TNS() - q0;
#else
                              (void)q0;
#endif
                            }
                        if (id && !nt_find(tex0v) && nt_bn < NT_MAX) { nt_bld[nt_bn].tex0 = TEX0_KEY(tex0v); nt_bld[nt_bn].id = id; nt_bn++; }
                        if (!id) {
                            static unsigned nl;
                            if (nl++ < 20) LOG("NCHAR tex not native: tx %u on %d dpsm %u psm %u w %u h %u tw %u th %u clut %u on %d bytes %u\n",
                                               tx, tx_on[tx], tx_dpsm[tx], (u32)psm, tx_w[tx], tx_h[tx], 1u << (tw & 15), 1u << (th & 15),
                                               cl, cl_on[cl], cl_bytes[cl]);
                        }
                        if (!id || nt_bn >= NT_MAX) { tx_keep[tx] = 1; if (clutted) cl_keep[cl] = 1; nc[N_NTX_KEPT]++; }
                        else { tx_nat[tx] = 1; if (clutted) cl_nat[cl] = 1; nc[N_NTX]++; }
                        flm(tx); if (clutted) flm(cl);
                    }
                } else if (ntx) { tx_keep[tx] = 1; cl_keep[cl] = 1; flm(tx); flm(cl); }
                if (k + 1 < s3) BE(0x19f150);
            }
        }
        if (ntx) {                                 /* (--nchartex: the uploads no draw of this object needs) */
            if (vn > nt_dcap) { nt_dcap = vn + 4096; nt_drop = realloc(nt_drop, nt_dcap); if (!nt_drop) abort(); }
            uint8_t *drop = nt_drop;
            memset(drop, 0, vn);
            u32 any = 0;
            const u32 nk = (ff12_b3j8 & 1) ? fl_n : 256;
            for (u32 q = 0; q < nk; q++) {
                const u32 k = (ff12_b3j8 & 1) ? fl_ix[q] : q;
                if (tx_on[k] && !tx_keep[k] && tx_r0[k] < tx_r1[k] && tx_r1[k] <= vn) { memset(drop + tx_r0[k], 1, tx_r1[k] - tx_r0[k]); any = 1; }
                if (cl_on[k] && !cl_keep[k] && cl_r0[k] < cl_r1[k] && cl_r1[k] <= vn) { memset(drop + cl_r0[k], 1, cl_r1[k] - cl_r0[k]); any = 1; }
            }
            if (any && nc_mark) { nt_dpend = 1; nt_dat = vn; }   /* (--nchar 3: cut at the draw list's end, nt_cut_end) */
            else if (any) {
                u32 w = 0;
                for (u32 r = 0; r < vn; r++) {
                    if (drop[r]) { nc[N_NTX_CUTQW]++; continue; }
                    if (w != r) memcpy(vq + 16u * w, vq + 16u * r, 16);
                    w++;
                }
                vn = w;
            }
            if (ff12_b3j8 & 1) {                   /* (the entries cleared leave the list; keep / nat-only ones stay) */
                u32 w = 0;
                for (u32 q = 0; q < fl_n; q++) {
                    const u32 k = fl_ix[q];
                    if (tx_on[k] || cl_on[k]) { fl_clr(k); fl_in[k] = 0; } else fl_ix[w++] = (uint8_t)k;
                }
                fl_n = w;
            } else
            for (u32 k = 0; k < 256; k++) if (tx_on[k] || cl_on[k]) { tx_on[k] = tx_keep[k] = tx_nat[k] = 0; cl_on[k] = cl_keep[k] = cl_nat[k] = 0; }
        }
        /* 0x19f258: TEXFLUSH */
        room(64);
        q4(0x10000002u, 0, 0, 0x50000002u); adv(16);
        q2(0x1000000000008001ull, 14); adv(16);
        q2(1, 63); adv(16);
        if (gw(obj + 0x1c8)) nb_extra(obj, 0x0036d298);
        /* the draw list */
        u32 lst = (t1 ? gh(e + 0xe) : gh(e + 8 + 2 * (u32)lod)) + entries;
        u32 cnt = t1 ? gh(e + 0x16) : gh(e + 0x10 + 2 * (u32)lod);
        if (!cnt) goto tail;
        ff12_eep_sub = EEP_S_NCH_BAT;                 /* (crowd2: the batches) */
        u32 i5 = lst, i6 = lst, i7 = lst;
        u32 last_sg = 0, last_m = 0, last_skin = 0, last_strip = 0, g = 0, mi = 0;
        for (u32 left = cnt; left; left--) {
            u32 mode = t1 ? gb(e + 1) : gb(e + 2 + (u32)lod);
            if (mode == 1) {
                u32 b1 = gb(i7 + 1), b0 = gb(i7);
                sw_(NIB, b1 & 15); sw_(NIB + 4, b1 >> 4); mi = b0 >> 5; g = b0 & 31;
            } else if (mode == 2) {
                u32 b2 = gb(i6 + 2);
                g = gb(i6); sw_(NIB, b2 & 15); mi = gb(i6 + 1); sw_(NIB + 4, b2 >> 4);
            } else if (mode == 3) {
                g = gb(i5); sw_(NIB, gb(i5 + 2)); mi = gb(i5 + 1); sw_(NIB + 4, gb(i5 + 3));
            }
            u32 tab = gw(FDM + 4 + 4 * (u32)lod + 0x30) + FDM;
            u32 sg = gh(tab + 2 * g + 4) + FDM;
            u32 mat = gh(sg + 2 * mi + 0xc) + FDM;
            if (sg != last_sg) {
                sw_(PAIR, 0); sw_(PAIR + 4, 0);
                if (gw(rec) & 0x1000) {
                    u32 w4 = gw(sg + 4), a1 = (w4 >> 8) & 0x3ff;
                    if (a1 != 1023) {
                        u32 v = gcall(0x001b0bc8, 2, rec, a1, 0);
                        sw_(PAIR, v == 32767 ? (u32)sbv(sg + 2) : v);
                        w4 = gw(sg + 4);
                    }
                    a1 = (w4 >> 18) & 0x3ff;
                    if (a1 != 1023) {
                        u32 v = gcall(0x001b0bc8, 2, rec, a1, 0);
                        sw_(PAIR + 4, v == 32767 ? (u32)sbv(sg + 3) : v);
                    }
                } else {
                    sw_(PAIR, (u32)sbv(sg + 2)); sw_(PAIR + 4, (u32)sbv(sg + 3));
                }
                ff12_eep_sub = EEP_S_NCH_D868; nb_d868(obj, sg, PAIR, pass); ff12_eep_sub = EEP_S_NCH_BAT;
                last_sg = sg;
            }
            if (mat != last_m) {
                ff12_eep_sub = EEP_S_NCH_DC40; nb_dc40(mat, NIB, T0, pass); ff12_eep_sub = EEP_S_NCH_BAT;
                last_m = mat;
            }
            if (mode >= 1 && mode <= 3) {          /* (the original's dead loads: its back-edges and stack bytes) */
                u32 a0, a1;
                if (mode == 1) { u32 v = gb(i7 + 1); a0 = v & 15; a1 = v >> 4; }
                else if (mode == 2) { u32 v = gb(i6 + 2); a0 = v & 15; a1 = v >> 4; }
                else { a0 = gb(i5 + 2); a1 = gb(i5 + 3); }
                sw_(ARR, a0); sw_(ARR + 4, a1);
                u32 nn = gb(mat + 2);
                for (u32 j = 0; j < nn; j++) {
                    u32 x = gw(ARR + 4 * j), t0 = gb(x * 3 + sp812 + (u32)lod), q = sp816 + 2 * t0;
                    sw_(ARR + 16 + 4 * j, gb(q)); sw_(ARR + 32 + 4 * j, gb(q + 1));
                    if (j + 1 < nn) BE(mode == 1 ? 0x19f700 : mode == 2 ? 0x19f7a0 : 0x19f830);
                }
            }
            u32 bl = gh(mat + 4) + FDM, nbat = gh(mat + 6);
            for (u32 s8 = 0; s8 < nbat; s8++) {
                u32 sp724 = 1;
                u32 b = gh(bl + 2 * s8) + FDM;
                u32 bq0 = vn, bm0 = nbmat;
                room(80);
                q4(0x10000003u, 0, 0x01000404u, 0x6c03004bu); adv(16);
                u32 bc = gw(b + 0xc), b10 = gw(b + 0x10);
                q4(bc & 0x3ff, (bc >> 10) & 0x3ff, (bc >> 20) & 0x3ff, b10 & 0x3ff); adv(16);
                q4(gb(b + 0x1a), gh(b + 0x14), gh(b + 0x16), gb(b + 0x1b)); adv(16);
                q4((b10 >> 10) & 0x3ff, (b10 >> 20) & 0x3ff, 100, gb(b + 0x18)); adv(16);
                u32 a2 = gw(b + 0x18), sk;
                if (gd(actor + 0x488) & 0x08000000ull) sk = gw(0x475a30u + 0x20 + ((a2 >> 6) & 0x3c));
                else sk = gw(0x475a30u + 4 * ((a2 >> 8) & 15) + (rec_a6 ? 16 : 0));
                u32 stp = gw(0x475a70u + 4 * ((a2 >> 12) & 15) + ((gd(root + 0x200) & (1ull << 32)) ? 32 : 0));
                if (!sk || !stp) sp724 = 0;
                if (sk != last_skin && sk) { room(32); last_skin = sk; q2(gd(sk), 0); adv(16); }
                if (stp != last_strip && stp) { room(32); last_strip = stp; q2(gd(stp), 0); adv(16); }
                u32 w4 = gw(sg + 4), nm = gb(b + 0x18);
                room(((nm << (w4 & 1)) * 16) + 16);
                u32 np = (w4 & 1) ? 2 : 1, bt = FDM + gw(b + 4), vo = 0;
                ff12_eep_sub = EEP_S_NCH_MTAG;
                for (u32 p = 0; p < np; p++) {
                    for (u32 j = 0; j < nm; j++) {
                        u32 idx = gh(bt);
                        bt += 2;
                        u32 addr = sp768 + (u32)(656 * (int32_t)idx);
                        q4(0x30000004u, addr, 0x01000404u, (vo + 100) | 0x6c040000u); adv(16);
                        if (nc_mark) {
                            if (nbmat == bmat_cap) { bmat_cap = bmat_cap * 2 + 256; bmat = realloc(bmat, 4u * bmat_cap); if (!bmat) abort(); }
                            bmat[nbmat++] = addr;
                        }
                        vo += 4;
                        if (j + 1 < nm) BE(0x19fd20);
                    }
                    if (p + 1 < np) BE(0x19fd08);
                }
                ff12_eep_sub = EEP_S_NCH_BAT;
                room(96);
                q4(gw(b + 8) | 0x30000000u, gw(b) + FDM, 0, 0); adv(16);
                q4(0x10000003u, 0, sp724 ? 0x15000000u : 0, 0); adv(16);
                q4(0, 0, 0x11000000u, 0x50000001u); adv(16);
                q4(0x8000, 0, 0, 0); adv(16);
                q4(0x13000000u, 0, 0, 0); adv(16);
                if (nc_mark) {
                    if (nbm == bmk_cap) { bmk_cap = bmk_cap * 2 + 64; bmk = realloc(bmk, sizeof *bmk * bmk_cap); if (!bmk) abort(); }
                    BMark *m = &bmk[nbm++];
                    m->q0 = bq0; m->q1 = vn; m->sk = sk; m->stp = stp; m->msc = sp724; m->m0 = bm0; m->nm = nbmat - bm0;
                    m->addr = gw(b) + FDM; m->qwc = gw(b + 8) & 0xFFFF;
                }
                if (gd(root + 0x200) & (1ull << 32)) {
                    nb_d868(obj, sg, PAIR, pass);
                    nb_dc40(mat, NIB, T0, pass);
                    last_sg = 0; last_m = 0;
                }
                nc[N_BATCH]++;
                if (s8 + 1 < nbat) BE(0x19f8b8);
            }
            i5 += 4; i6 += 3; i7 += 2;
            if (left > 1) BE(0x19f470);
        }
    }
tail:
    if (gw(obj + 0x1c8)) nb_extra(obj, 0x0036d520);
    room(64);
    q4(0x10000002u, 0, 0x11000000u, 0x50000001u); adv(16);
    q4(0x8000, 0, 0, 0); adv(16);
    q4(0x13000000u, 0, 0, 0); adv(16);
    h_kicks++;                                     /* (the builder's own final kick) */
    if (nt_dpend) nt_cut_end();
restore:
    if (caster) {
        u64 f = gd(obj + 0x200);
        sd_(obj + 0x200, (f & ~(1ull << 32)) | ((u64)(sp736 & 1) << 32));
    }
    return 1;
}

/* the normalised walk of a chain: tags and CNT data, the kicks' "CNT 0, NOP NOP" terminators dropped */
static u32 norm(const uint8_t *q, u32 n, uint8_t *out)
{
    u32 o = 0;
    for (u32 p = 0; p < n;) {
        u64 t;
        u32 hi[2];
        memcpy(&t, q + 16u * p, 8); memcpy(hi, q + 16u * p + 8, 8);
        u32 id = (u32)(t >> 28) & 7, c = (u32)(t & 0xFFFF);
        if (id == 1 && c == 0 && !hi[0] && !hi[1] && (u32)(t >> 32) == 0) { p++; continue; }
        memcpy(out + 16u * o++, q + 16u * p, 16);
        p++;
        if (id == 1) for (u32 k = 0; k < c && p < n; k++, p++) memcpy(out + 16u * o++, q + 16u * p, 16);
    }
    return o;
}

/* ------------------------------------------------------------------ check mode (host): the original's chunks */
int ff12_nchar_capture;                            /* 1: the kick hook copies chunks here */
#ifndef HLE_VITA
static double fit[5];
static uint8_t *ck_chain;
static u32 ck_n, ck_cap, ck_skip, ck_kicks;
void ff12_nchar_kick(void)                         /* fn_00266c98's hook (room said yes): [D8_SADR, + D8_QWC) */
{
    if (!ff12_nchar_capture) return;
    ck_kicks++;
    u32 qwc = (u32)hle_mem_read(NULL, 0x1000d020u, 4) & 0xFFFF, sadr = (u32)hle_mem_read(NULL, 0x1000d080u, 4) & 0x3FF0u;
    for (u32 p = 0; p < qwc; p++) {
        if (ck_skip) { ck_skip--; continue; }
        if (ck_n == ck_cap) { ck_cap = ck_cap ? 2 * ck_cap : 4096; ck_chain = realloc(ck_chain, 16u * (size_t)ck_cap); }
        memcpy(ck_chain + 16u * ck_n++, hle_spr + sadr + 16u * p, 16);
    }
}
#else
void ff12_nchar_kick(void) { }
#endif

void ff12_cchar3b_emit_chain(const uint8_t *q, uint32_t nq, uint32_t ea);   /* ff12_cchar3b.c */

/* ------------------------------------------------------------------ --nchar 3: the draw record (ff12_cchar.h) */
#include "ff12_cchar.h"
/* fixed buffers (not the newlib heap): a record over NC_OB bytes goes as several, each after the first a continuation
   (NcHdr.flags 1: the VIF1 side keeps the palette; the texture table is sent again) */
#define NC_OB (64u << 10)
#define NC_OW (8u << 10)
/* the game thread's mesh chunks: (EE address, quadwords) -> fingerprint, version; DEF'd in the current epoch */
#define GT_N 4096
typedef struct { u32 addr, qwc, fp, ver, ep, uses, vb; uint64_t full; } GtEnt;   /* (vb: the vblank + 1 it was last
                                                      checked in: not read again in that vblank, as --cchar3's entries) */
/* (lane NREC) the record build's own state, one context per builder: the game thread's (nr_main: --nrec 0 / 1, and
   --nrec 2's reference) and --nrec 2's deferred copy (nr_chk, heap). One executor holds a context at a time (the exec
   lock); X is the context of the build running now. */
typedef struct NrJob NrJob;
typedef struct NrCtx {
    uint8_t ob_[NC_OB] __attribute__((aligned(16)));
    size_t obn_;
    u32 onit_;
    const NtPair *ob_em_;
    u32 ob_en_;
    u64 ob_cont_;
    uint8_t ad_last_[2][16 * 8];
    u32 ad_n_[2];
    u64 ad_skip_;
    uint64_t ob_bytes_;
    u32 ow_[NC_OW];
    size_t own_;
    GtEnt gt_[GT_N];
    u32 gt_ep_, gt_vep_, gt_ver_;
    u64 gst_[8];                                    /* defs, uses, changed (sample), changed (whole), full checks, fallbacks,
                                                      CNT tags as items, checked in this vblank */
    uint64_t gt_fullq_, gt_probe_;
    /* per build: */
    u64 frame;                                     /* hle_frame at the builder call (gt_get's per-vblank stamp) */
    u32 vep;                                       /* ff12_ncobj_vep at the builder call */
    int gthread;                                   /* 1: on the game thread (the --eeprof stage stores) */
    int sink;                                      /* NR_SINK_*: where ob_send puts a record */
    NrJob *job;                                    /* the job being run (sinks RD / CHECK / CENV+ref) */
} NrCtx;
enum { NR_SINK_CENV, NR_SINK_RD, NR_SINK_CHECK };
static NrCtx nr_main = {.gt_ep_ = 1, .gthread = 1};
static NrCtx *X = &nr_main;
#define ob (X->ob_)
#define obn (X->obn_)
#define onit (X->onit_)
#define ob_em (X->ob_em_)
#define ob_en (X->ob_en_)
#define ob_cont (X->ob_cont_)
#define ad_last (X->ad_last_)
#define ad_n (X->ad_n_)
#define ad_skip (X->ad_skip_)
#define ob_bytes (X->ob_bytes_)
#define ow (X->ow_)
#define own (X->own_)
#define gt (X->gt_)
#define gt_ep (X->gt_ep_)
#define gt_vep (X->gt_vep_)
#define gt_ver (X->gt_ver_)
#define gst (X->gst_)
#define gt_fullq (X->gt_fullq_)
#define gt_probe (X->gt_probe_)
#define EEPS(v) do { if (X->gthread) ff12_eep_sub = (v); } while (0)
static void nr_sink(const uint8_t *rec, u32 nb);  /* (below: ring D / the check) */
static void ob_item(u32 t, u32 n, u32 a, u32 b, const void *p1, size_t l1, const void *p2, size_t l2);
static void ob_start(u32 flags)
{
    if (!flags) ad_n[0] = ad_n[1] = 0;             /* (a new object: other producers ran since) */
    NcHdr h0 = {CR_NCOBJ, 0, 0, flags};
    memcpy(ob, &h0, 16);
    obn = 16;
    onit = 0;
    if (ob_en) ob_item(NI_NTEX, ob_en, 0, 0, ob_em, 16u * ob_en, NULL, 0);
}
#ifndef HLE_VITA
static uint64_t ob_tsend;                          /* (host: the time in ff12_cenv_emit - the VIF1 side's, on the host) */
#endif
static int ob_dry;                                 /* (--ncdbg 8: the record made again, not sent) */
static void ob_send(void)
{
    if (ob_dry) return;
    NcHdr *h = (NcHdr *)ob;
    h->nb = (u32)obn;
    h->nit = onit;
#ifndef HLE_VITA
    uint64_t t0 = TNS();
    if (X->sink == NR_SINK_CENV) ff12_cenv_emit(ob, (uint32_t)obn);
    ob_tsend += TNS() - t0;
    ob_bytes += obn;
#else
    if (X->sink == NR_SINK_CENV) ff12_cenv_emit(ob, (uint32_t)obn);
#endif
    if (X->sink != NR_SINK_CENV || X->job) nr_sink(ob, (u32)obn);
}
static void ob_room(size_t k)                      /* k more bytes: else the record so far goes, a continuation starts */
{
    if (obn + k <= NC_OB) return;
    ob_send();
    ob_cont++;
    ob_start(1);
    if (obn + k > NC_OB) { LOG("NCOBJ: an item of %u bytes is larger than a record\n", (unsigned)k); abort(); }
}
/* the skin group's TEST pair / the material's ALPHA + CLAMP packets: not sent again when the same as the last sent in
   this record (root+0x200 bit 32 sends the headers after every batch; nothing between writes those registers - words
   items forget it); the VIF1 side checks the same again (ff12_cchar.c NI_AD) */
static void ob_item(u32 t, u32 n, u32 a, u32 b, const void *p1, size_t l1, const void *p2, size_t l2)
{
    size_t len = (l1 + l2 + 15u) & ~(size_t)15u;
    if (t == NI_WORDS) ad_n[0] = ad_n[1] = 0;
    else if (t == NI_AD && n >= 2 && n <= 8 && !l2) {
        u32 r = ((const uint8_t *)p1)[16 + 8];
        int sl = r == 0x47 || r == 0x48 ? 0 : r == 0x42 || r == 0x43 || r == 0x08 || r == 0x09 ? 1 : -1;
        if (sl >= 0) {
            if (ad_n[sl] == n && !memcmp(ad_last[sl], p1, 16u * n)) { ad_skip++; return; }
            ad_n[sl] = n; memcpy(ad_last[sl], p1, 16u * n);
        }
    }
    ob_room(16 + len);
    NcIt h = {t, n, a, b};
    memcpy(ob + obn, &h, 16);
    if (l1) memcpy(ob + obn + 16, p1, l1);
    if (l2) memcpy(ob + obn + 16 + l1, p2, l2);
    memset(ob + obn + 16 + l1 + l2, 0, len - l1 - l2);
    obn += 16 + len;
    onit++;
}
static void ow_flush(void)
{
    if (own) ob_item(NI_WORDS, (u32)own, 0, 0, ow, 4 * own, NULL, 0);
    own = 0;
}
static void ow_add(const void *w, size_t n)
{
    const u32 *s = (const u32 *)w;
    while (n) {
        if (own == NC_OW) ow_flush();
        size_t k = NC_OW - own < n ? NC_OW - own : n;
        memcpy(ow + own, s, 4 * k);
        own += k; s += k; n -= k;
    }
}
FF12_FB(gst5, "ncobj: left to chain (image not in record)", nr_main.gst_[5])
static NrCtx *nr_chk;                              /* (--nrec 2: the deferred builds' context) */
void ff12_nrec_join(void);
void ff12_ncobj_mapload(void) { ff12_nrec_join(); nr_main.gt_ep_++; if (nr_chk) nr_chk->gt_ep_++; }
static uint64_t gt_full(const uint8_t *p, u32 qwc)
{
    gt_fullq += qwc;
    uint64_t h = 0x84222325CBF29CE4ull ^ qwc, v;
    for (u32 k = 0; k < 16u * qwc; k += 8) { memcpy(&v, p + k, 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; }
    return h;
}
static GtEnt *gt_get(u32 addr, u32 qwc, int *def)
{
    *def = 0;
    if (gt_vep != X->vep) { gt_vep = X->vep; gt_ep++; }
    u32 a = addr & (HLE_RAM_SIZE - 1);
    if (a + 16u * qwc > HLE_RAM_SIZE || !qwc) return NULL;
    const uint8_t *p = hle_ram + a;
    gst[1]++;
    GtEnt *e = NULL;
    for (u32 k = 0, s = ((a >> 4) * 0x9E3779B1u ^ qwc) & (GT_N - 1); k < 64; k++, s = (s + 1) & (GT_N - 1)) {
        gt_probe++;
        if (gt[s].addr == a && gt[s].qwc == qwc) { e = &gt[s]; break; }
        if (!gt[s].qwc || gt[s].ep != gt_ep) { if (!e) e = &gt[s]; if (!gt[s].qwc) break; }
    }
    if (!e) { e = &gt[((a >> 4) * 0x9E3779B1u ^ qwc) & (GT_N - 1)]; }
    if (e->addr == a && e->qwc == qwc && e->ep == gt_ep && e->vb == (u32)X->frame + 1u) { gst[7]++; return e; }
    u32 fp = nc_fp(p, qwc);
    if (e->addr == a && e->qwc == qwc && e->ep == gt_ep) {
        int chg = e->fp != fp;
        if (chg) gst[2]++;
        else if ((++e->uses & 15) == 0) {          /* (a write the sample missed: the whole bytes every 16th use) */
            gst[4]++;
            if (gt_full(p, qwc) != e->full) { chg = 1; gst[3]++; }
        }
        if (!chg) { e->vb = (u32)X->frame + 1u; return e; }
    }
    e->addr = a; e->qwc = qwc; e->fp = fp; e->ver = ++gt_ver; e->ep = gt_ep; e->uses = 0; e->full = gt_full(p, qwc);
    e->vb = (u32)X->frame + 1u;
    *def = 1;
    gst[0]++;
    return e;
}
/* render mode 2's kind of the micro memory the chains make (no setup check: VIF1's); --ncunkt (ff12_cchar.c): 0 */
static int nc_gkind_(u32 sk, u32 stp);
extern int ff12_ncunkt_opt;
int ff12_ncunkt_hit(uint32_t sk);
static int nc_gkind(u32 sk, u32 stp)
{
    int v = nc_gkind_(sk, stp);
    return v && ff12_ncunkt_opt && ff12_ncunkt_hit(sk) ? 0 : v;
}
static int nc_gkind_(u32 sk, u32 stp)
{
    static struct { u32 sk, stp; int kind; } kt[64];
    static int ktn;
    for (int k = 0; k < ktn; k++) if (kt[k].sk == sk && kt[k].stp == stp) return kt[k].kind;
    static uint8_t m[16384];
    memset(m, 0, sizeof m);
    for (int c = 0; c < 2; c++) {
        u32 tag = c ? stp : sk;
        if (!tag) continue;
        u64 t = gd(tag & ~7u);
        u32 qwc = (u32)(t & 0xFFFF), a = (u32)(t >> 32) & (HLE_RAM_SIZE - 1) & ~15u;
        const u32 *w = (const u32 *)(hle_ram + a);
        for (u32 i = 0, n = 4 * qwc; i < n;) {
            u32 cmd = (w[i] >> 24) & 0x7F, num = (w[i] >> 16) & 0xFF, imm = w[i] & 0xFFFF;
            if (cmd == 0x4A) {
                u32 nb = 8u * (num ? num : 256), at = (imm * 8u) & 0x3FFF;
                if (i + 1 + nb / 4 > n || at + nb > sizeof m) break;
                memcpy(m + at, w + i + 1, nb);
                i += 1 + nb / 4;
            } else i++;
        }
    }
    int v = ff12_native2_kind(m, 0);
    if (ktn < 64) { kt[ktn].sk = sk; kt[ktn].stp = stp; kt[ktn].kind = v; ktn++; }
    return v;
}
/* a CNT tag's VIF codes and data (tq: the tag, n quadwords after it) as NI_VU / NI_AD items when they are only NOP,
   STCYCL (CL = WL), unmasked UNPACK V4-32 without TOPS and DIRECT of a PACKED A+D packet, each piece inside the data;
   1 = made (the tag's two words already went to ow: NOPs or one of those codes, made again as an item here) */
static int nc_semantic(const uint8_t *tq, u32 n)
{
    const u32 *w2 = (const u32 *)(tq + 8), *d = (const u32 *)(tq + 16);
    u32 cmds[2 + 64], nw = 2 + 4 * n;
    if (n > 15 || own < 2) return 0;
    for (u32 i = 0; i < nw; i++) cmds[i] = i < 2 ? w2[i] : d[i - 2];
    /* first pass: check */
    u32 cl = 0, wl = 0;
    for (u32 i = 0; i < nw;) {
        u32 c = cmds[i], cmd = (c >> 24) & 0x7F, num = (c >> 16) & 0xFF, imm = c & 0xFFFF;
        if (cmd == 0) { i++; continue; }
        if (cmd == 1) { cl = imm & 0xFF; wl = imm >> 8; i++; continue; }
        if (cmd == 0x6C && !((imm >> 15) & 1) && cl && cl == wl) {
            u32 nq = num ? num : 256;
            if (((i + 1) & 3) != 2 || i + 1 + 4 * nq > nw) return 0;   /* (its data whole quadwords of the tag's data) */
            i += 1 + 4 * nq;
            continue;
        }
        if (cmd == 0x50 && imm) {
            if (((i + 1) & 3) != 2 || i + 1 + 4 * imm > nw) return 0;
            const u32 *g = cmds + i + 1;           /* PACKED, A+D only (REGS 0xE, NREG 1), EOP, NLOOP = the rest */
            if (((g[1] >> 26) & 3) || ((g[1] >> 28) & 15) != 1 || (g[2] & 0xF) != 0xE || (g[0] & 0x7FFF) != imm - 1) return 0;
            i += 1 + 4 * imm;
            continue;
        }
        return 0;
    }
    own -= 2;                                      /* (the tag's words: made below) */
    cl = wl = 0;
    for (u32 i = 0; i < nw;) {
        u32 c = cmds[i], cmd = (c >> 24) & 0x7F, num = (c >> 16) & 0xFF, imm = c & 0xFFFF;
        if (cmd == 0) { i++; continue; }
        if (cmd == 1) { cl = imm & 0xFF; wl = imm >> 8; i++; continue; }
        if (cmd == 0x6C) {
            u32 nq = num ? num : 256;
            ow_flush();
            ob_item(NI_VU, nq, cl | wl << 8, imm & 0x3FF, cmds + i + 1, 16u * nq, NULL, 0);
            i += 1 + 4 * nq;
            continue;
        }
        ow_flush();
        ob_item(NI_AD, imm, 0, 0, cmds + i + 1, 16u * imm, NULL, 0);
        i += 1 + 4 * imm;
    }
    gst[6]++;
    return 1;
}

/* the chain (vq: the half's packets first, `shift` quadwords; nb_run's batch marks after them) as a CR_NCOBJ record;
   0 = not made (a batch of an image the record does not draw: the chain goes as before) */
struct NrJob {                                     /* (lane NREC) a deferred record build: nb_run's chain and marks */
    uint8_t *vq; u32 vn, vcap;
    BMark *bmk; u32 nbm, bmk_cap;
    u32 *bmat; u32 nbmat, bmat_cap;
    NtPair em[NT_MAX + 1]; u32 en, shift;
    u64 frame; u32 vep, seq;
    uint8_t *ref; u32 refn, refcap, refo;          /* (--nrec 2: the reference records; the check's offset) */
    u32 bad;
};
static int ncobj_emit_(const NrJob *J, u32 shift, const NtPair *em, u32 en);
static NrJob nr_now;                               /* (the immediate build: the globals as a job) */
static const NrJob *nr_view(void) { nr_now.vq = vq; nr_now.vn = vn; nr_now.bmk = bmk; nr_now.nbm = nbm; nr_now.bmat = bmat; nr_now.nbmat = nbmat; return &nr_now; }
static int ncobj_emit(u32 shift, const NtPair *em, u32 en)
{
#ifndef HLE_VITA
    uint64_t t0 = TNS(), s0 = ob_tsend;
    int r = ncobj_emit_(nr_view(), shift, em, en);
    ff12_nchar_tbuild += TNS() - t0 - (ob_tsend - s0);   /* (the game thread's part, as --nchar 1's build time) */
    return r;
#else
    return ncobj_emit_(nr_view(), shift, em, en);
#endif
}
int ff12_ncpf = FF12_DEF_NCPF;                                      /* --ff12_ncpf N (raba): 1 prefetch the next batch section's chunk
                                                      samples, its chunk's table slot and its bone matrices (no effect on
                                                      what is read or made: exact) */
static void nc_prefetch(const NrJob *J, const BMark *m)
{
    u32 a = m->addr & (HLE_RAM_SIZE - 1), nb = 16u * m->qwc;
    if (m->qwc && a + nb <= HLE_RAM_SIZE) {        /* (nc_fp's four 64-byte samples) */
        u32 step = nb > 64 ? ((nb - 64) / 3) & ~63u : 0;
        for (u32 k = 0; k < 4; k++) {
            const uint8_t *l = hle_ram + a + k * step;
            __builtin_prefetch(l); __builtin_prefetch(l + 32);
        }
        __builtin_prefetch(&gt[((a >> 4) * 0x9E3779B1u ^ m->qwc) & (GT_N - 1)]);
    }
    u32 nm = m->nm < 24 ? m->nm : 24;
    for (u32 k = 0; k < nm; k++) {
        const uint8_t *q = hle_ram + (J->bmat[m->m0 + k] & (HLE_RAM_SIZE - 1) & ~15u);
        __builtin_prefetch(q); __builtin_prefetch(q + 32);
    }
}

static int nr_mode = -1;                           /* (--nrec: below; -1 not read yet) */
/* ------------------------------------------------------------------ (lane NREC) host FF12_NRECSTAB=1: input stability
   census of the record build (ncobj_emit_): every guest range it reads (mesh chunks, bone matrices, REF words, MPG) is
   hashed when read and checked again at the record pipeline's candidate join points (ff12_nrec_point): the next
   builder call, the object's end, the character pass's / caster's end, a new vblank. NRECSTAB lines: which class went
   stale before which point (a deferred build must join before it), and how many survived a whole vblank. */
#ifndef HLE_VITA
typedef struct { u32 a, n; uint64_t h; uint8_t cls, gone; u32 pass; uint64_t f0; } NsRg;
static NsRg *ns_rg; static u32 ns_n, ns_cap; static int ns_on = -1; static u32 ns_pass = 1;
static uint64_t ns_st[4][6], ns_reg[4];          /* [class][point at which first seen changed: 0 next build, 1 object end,
                                                    2 pass end, 3 vblank, 4 survived 2 vblanks, 5 (unused)] */
static uint64_t ns_hash(u32 a, u32 n) { uint64_t h = 0xCBF29CE484222325ull; const uint8_t *p = hle_ram + a;
    for (u32 k = 0; k < n; k++) { h ^= p[k]; h *= 0x100000001B3ull; } return h; }
static void ns_add(u32 a, u32 n, int cls)
{
    if (ns_on < 0) { const char *e = getenv("FF12_NRECSTAB"); ns_on = e && atoi(e); }
    if (!ns_on || !n) return;
    a &= HLE_RAM_SIZE - 1;
    if (a + n > HLE_RAM_SIZE) return;
    if (ns_n == ns_cap) { ns_cap = ns_cap * 2 + 4096; ns_rg = realloc(ns_rg, sizeof *ns_rg * ns_cap); if (!ns_rg) abort(); }
    NsRg *r = &ns_rg[ns_n++];
    r->a = a; r->n = n; r->h = ns_hash(a, n); r->cls = (uint8_t)cls; r->gone = 0; r->pass = ns_pass; r->f0 = hle_frame;
    ns_reg[cls]++;
}
static const char *const ns_cn[4] = {"chunk", "matrix", "REF words", "MPG"};
static void nr_point(int where);
void ff12_nrec_point(int where)                    /* 0 builder call, 1 object end, 2 pass / caster end, 3 any output */
{
    if (nr_mode > 0) nr_point(where);
    if (ns_on <= 0 || !ns_n) { if (where == 2) ns_pass++; return; }
    static uint64_t lastf, nlog, nrep;
    int vb = hle_frame != lastf;
    static int every = -1;
    if (every < 0) { const char *e = getenv("FF12_NRECSTAB"); every = e && atoi(e) >= 2; }   /* (2: every output too) */
    static unsigned lastp = 255;
    if (where == 3 && !vb && (!every || ff12_prod_g == lastp)) return;   /* (2: at each producer change of the outputs) */
    lastp = ff12_prod_g;
    lastf = hle_frame;
    u32 w = 0;
    for (u32 i = 0; i < ns_n; i++) {
        NsRg *r = &ns_rg[i];
        int lvl = where == 0 ? (r->pass == ns_pass ? 0 : 2) : where == 1 ? (r->pass == ns_pass ? 1 : 2) : where == 2 ? 2 :
                  r->pass == ns_pass ? 2 : 5;      /* (5: an output after the pass's end, same vblank) */
        if (vb && hle_frame > r->f0) lvl = 3;
        if (ns_hash(r->a, r->n) != r->h) {
            ns_st[r->cls][lvl]++;
            if (nlog++ < 40) LOG("NRECSTAB f%llu: %s %08x +%u changed before point %d (lvl %d, read f%llu, prod %u, pass %+d)\n",
                                 (unsigned long long)hle_frame, ns_cn[r->cls], r->a, r->n, where, lvl,
                                 (unsigned long long)r->f0, (unsigned)ff12_prod_g, (int)(ns_pass - r->pass));
            continue;
        }
        if (hle_frame >= r->f0 + 2) { ns_st[r->cls][4]++; continue; }
        ns_rg[w++] = *r;
    }
    ns_n = w;
    if (where == 2) ns_pass++;
    if (vb && ++nrep % 600 == 0)
        for (int k = 0; k < 4; k++)
            LOG("NRECSTAB f%llu: %-9s read %llu; changed before: next build %llu, object end %llu, pass end %llu, a later output "
                "in the vblank %llu, vblank %llu; unchanged 2 vblanks %llu\n", (unsigned long long)hle_frame, ns_cn[k], (unsigned long long)ns_reg[k],
                (unsigned long long)ns_st[k][0], (unsigned long long)ns_st[k][1], (unsigned long long)ns_st[k][2],
                (unsigned long long)ns_st[k][5], (unsigned long long)ns_st[k][3], (unsigned long long)ns_st[k][4]);
}
#define NS_ADD(a, n, c) ns_add((a), (n), (c))
#else
static void nr_point(int where);
void ff12_nrec_point(int where) { if (nr_mode > 0) nr_point(where); }
#define NS_ADD(a, n, c) ((void)0)
#endif
static int ncobj_emit_(const NrJob *J, u32 shift, const NtPair *em, u32 en)
{
    for (u32 i = 0; i < J->nbm; i++)
        if (J->bmk[i].msc && !nc_gkind(J->bmk[i].sk, J->bmk[i].stp)) {
            gst[5]++;
#ifndef FF12_NCREC_ONLY
            if (!ncvita()) return 0;               /* (the host: the chain goes as before; FF12_NCVITA=1: as the Vita) */
#endif
            static unsigned nl;                    /* (the Vita: the record all the same; the VIF1 side counts it) */
            if (nl++ < 8) LOG("NCOBJ: chains skin %08x strip %08x: no render mode 2 image this record draws\n", J->bmk[i].sk, J->bmk[i].stp);
            break;
        }
    own = 0;
    ob_em = em; ob_en = en;
    if (ff12_ncpf && J->nbm) nc_prefetch(J, &J->bmk[0]);
    ob_start(0);
    static u32 pa[1024], pgen[2048], pgn;          /* the record's palette: matrix EE address -> index */
    static uint16_t pix[2048];
    static uint8_t newm[64 * 256];
    static uint16_t bix[512];
    u32 pn = 0;
    pgn++;
    u32 bi = 0;
    for (u32 p = 0; p < J->vn;) {
        if (bi < J->nbm && p == J->bmk[bi].q0 + shift) {   /* a batch section */
            const BMark *m = &J->bmk[bi++];
            if (ff12_ncpf && bi < J->nbm) nc_prefetch(J, &J->bmk[bi]);   /* (--ff12_ncpf 1: the next section's reads on their way) */
            ow_flush();
            NcBat b;
            memcpy(b.vu, J->vq + 16u * (m->q0 + shift + 1), 48);
            b.addr = m->addr; b.qwc = m->qwc; b.sk = m->sk; b.stp = m->stp; b.msc = m->msc;
            b.kind = m->msc ? (u32)nc_gkind(m->sk, m->stp) : 0;
            int def = 0;
            EEPS(EEP_S_NCH_GT);               /* (raba: --eeprof stages of the record) */
            GtEnt *g = gt_get(m->addr, m->qwc, &def);
            NS_ADD(m->addr, 16u * m->qwc, 0);
            EEPS(EEP_S_NCH_PAL);
            b.fp = g ? g->fp : 0; b.ver = g ? g->ver : 0;
            if (def && 16u * m->qwc + 1024u > NC_OB / 2) def = 0;   /* (never seen: a chunk too large for a record - the
                                                      VIF1 side reads its bytes from RAM, checked by the fingerprint) */
            ob_room((def ? 16u + 16u * m->qwc : 0u) + 16u + 64u * (m->nm < 256 ? m->nm : 256) + 16u + sizeof b + 2u * m->nm + 16u);   /* (DEF, PAL, BAT in one record) */
            if (def) ob_item(NI_DEF, m->qwc, g->addr, g->fp, hle_ram + g->addr, 16u * m->qwc, NULL, 0);
            u32 nn = 0, nm = m->nm < 512 ? m->nm : 512;
            for (u32 k = 0; k < nm; k++) {
                u32 a = J->bmat[m->m0 + k] & (HLE_RAM_SIZE - 1) & ~15u, ix = ~0u, hs = ((a >> 4) * 0x9E3779B1u) >> 21;
                for (u32 j = 0; j < 2048; j++, hs = (hs + 1) & 2047) {
                    if (pgen[hs] != pgn) break;
                    if (pa[pix[hs]] == a) { ix = pix[hs]; break; }
                }
                if (ix == ~0u) {
                    if (pn >= 1024 || nn >= 256) { if (nn) { ob_item(NI_PAL, nn, 0, 0, newm, 64u * nn, NULL, 0); nn = 0; } }
                    if (pn >= 1024) { ix = 0; }
                    else {
                        ix = pn; pa[pn++] = a;
                        pgen[hs] = pgn; pix[hs] = (uint16_t)ix;
                        memcpy(newm + 64u * nn, hle_ram + a, 64); nn++;
                        NS_ADD(a, 64, 1);
                    }
                }
                bix[k] = (uint16_t)ix;
            }
            if (nn) ob_item(NI_PAL, nn, 0, 0, newm, 64u * nn, NULL, 0);
            ob_item(NI_BAT, nm, 0, 0, &b, sizeof b, bix, 2u * nm);
            EEPS(EEP_S_NCH_REC);
            p = m->q1 + shift;
            continue;
        }
        const uint8_t *tq = J->vq + 16u * p;
        u64 t;
        memcpy(&t, tq, 8);
        u32 id = (u32)(t >> 28) & 7, n = (u32)(t & 0xFFFF);
#ifndef HLE_VITA
        { static int dbg = -1; static long long cnt; if (dbg < 0) dbg = getenv("FF12_NCWDBG") ? atoi(getenv("FF12_NCWDBG")) : 0;
          if (dbg && hle_frame >= (u64)dbg && cnt < 400) { cnt++; const u32 *wq = (const u32 *)(tq + 8);
            LOG("NCWDBG f%llu p %u/%u (shift %u) id %u n %u vif %08x %08x addr %08x\n", (unsigned long long)hle_frame, p, J->vn, shift, id, n, wq[0], wq[1], (u32)(t >> 32)); } }
#endif
        ow_add(tq + 8, 2);
        if (id == 1 && p + 1 + n <= J->vn && nc_semantic(tq, n)) { p += 1 + n; continue; }   /* (headers as items) */
        if (id == 1 || id == 7 || id == 2) {       /* CNT (END / NEXT: never seen; their data follow too) */
            u32 nd = p + 1 + n > J->vn ? J->vn - p - 1 : n;
            ow_add(tq + 16, 4 * (size_t)nd);
            p += 1 + nd;
            if (id != 1) { static unsigned nl; if (nl++ < 8) LOG("NCOBJ: chain tag id %u in an object's chain\n", id); }
        } else {                                   /* REF / REFS / REFE: their data from RAM, read now */
            u32 a = (u32)(t >> 32) & (HLE_RAM_SIZE - 1) & ~15u;
            if (id == 3 && n >= 8 && !((const u32 *)tq)[2] && !((const u32 *)tq)[3] && a < 0x00600000u && a + 16u * n <= HLE_RAM_SIZE) {
                const u32 *w = (const u32 *)(hle_ram + a);   /* (static microcode in the ELF: only NOP / MPG) */
                int code = 1;
                for (u32 i = 0; i < 4 * n && code;) {
                    u32 c = (w[i] >> 24) & 0x7F, num = (w[i] >> 16) & 0xFF;
                    if (c == 0x4A) i += 1 + 2 * (num ? num : 256); else if (c == 0) i++; else code = 0;
                }
                if (code) { NS_ADD(a, 16u * n, 3); ow_flush(); ob_item(NI_MPG, n, a, 0, NULL, 0, NULL, 0); p += 1; continue; }
            }
            if (n && a + 16u * n <= HLE_RAM_SIZE) {
                NS_ADD(a, 16u * n, 2);
                if (n >= 8) {                      /* (with its EE source; a large one in 8 KB pieces) */
                    ow_flush();
                    for (u32 o = 0; o < n;) {
                        u32 k = n - o < 512u ? n - o : 512u;
                        ob_item(NI_WORDS, 4 * k, a + 16u * o, 0, hle_ram + a + 16u * o, 16u * k, NULL, 0);
                        o += k;
                    }
                } else ow_add(hle_ram + a, 4 * (size_t)n);
            }
            p += 1;
        }
    }
    ow_flush();
    EEPS(EEP_S_NCH_SEND);
    ob_send();
    EEPS(EEP_S_NCH_REC);
    return 1;
}

/* ------------------------------------------------------------------ (lane NREC) --nrec N: the record build deferred
   (work/nrec/NREC.md). The builder call (nb_run, the half, the charge) stays on the game thread; ncobj_emit becomes a
   job: nb_run's buffers move into a job slot (pointer swaps), a CR_NDEF placeholder goes to the VIF1 side at the
   record's place, and the job runs later - on the helper thread (ff12_helper.c's async side), on the VIF1 thread when
   it reaches the placeholder first, or on the game thread at a join point - strictly in submission order, one at a
   time (the exec lock): the chunk table's DEF decisions follow the same sequence as today. Its records go to ring D
   (appended in execution order); the placeholder feeds them to the VIF1 side's record path. Joins: the end of the
   character pass / a caster, any output outside the character producers, a new vblank, the map load.
   2 = check: the record is made at once as before (the reference, sent), the job is posted too and run with its own
   chunk table as late as the join; its records must equal the reference byte for byte (NREC CHECK). */
int ff12_nrec_opt = -1, ff12_nreckb;                    /* --nrec N / --nreckb KB (pack_main.c / ff12_ncull.c args); host FF12_NREC */
#define NR_SLOTS 64u
static NrJob nr_job[NR_SLOTS];
static volatile u32 nr_post, nr_done;              /* jobs posted / run (sequence numbers; job s in slot s % NR_SLOTS) */
static volatile int nr_lock;                       /* the exec lock: 0 free, 1 game thread, 2 helper, 3 VIF1 */
static volatile int nr_joinreq;                    /* the game thread waits for the lock: the helper leaves after its job */
static u64 nr_st[16];                              /* jobs by executor (game, helper, VIF1), join calls with work, join waits
                                                      (us), max (us), slot-full runs, ring D waits, ring D high water,
                                                      check mismatches, checked jobs, records, placeholder waits (us) */
enum { NS_GAME = 0, NS_HELP, NS_VIF, NS_JOINS, NS_JWAIT, NS_JMAX, NS_FULL, NS_RDW, NS_RDHI, NS_BAD, NS_CHK, NS_RECS, NS_PHW, NS_JOINRUN, NS_INL };
/* --nrecauto N (default 1; lane GTHREAD's S10 gate, vita/ff12_netlog_hb.c): once a second, max(VIF1, GS busy) >= --nrechi %
   (default 80) -> records built in line (at once, as --nrec 0: the helper shares core 1 with VIF1 above it, and Garuda has
   no idle core), < --nreclo % (default 72) -> deferred again. Same records either way (the queue is joined first). */
int ff12_nrecauto = 1, ff12_nrechi = 80, ff12_nreclo = 72;
static int na_inl;
static uint64_t na_t, na_vb, na_gb, na_n[2];
#ifdef HLE_VITA
#include <psp2/kernel/processmgr.h>
int ff12_gfxq_hb(uint64_t *vb, uint64_t *gb, int *pq) __attribute__((weak));
#endif
static int nr_inline_now(void)
{
#ifdef HLE_VITA
    if (!ff12_nrecauto || !ff12_gfxq_hb) return 0;
    const uint64_t t = sceKernelGetProcessTimeWide();
    if (!na_t) { int pq; na_t = t; ff12_gfxq_hb(&na_vb, &na_gb, &pq); return na_inl; }
    if (t - na_t < 1000000u) return na_inl;
    uint64_t vb = 0, gb = 0; int pq = -1;
    if (!ff12_gfxq_hb(&vb, &gb, &pq)) return na_inl;
    const uint64_t dt = t - na_t;
    const unsigned v = (unsigned)((vb - na_vb) * 100u / dt), g = (unsigned)((gb - na_gb) * 100u / dt), m = v > g ? v : g;
    na_t = t; na_vb = vb; na_gb = gb;
    const int was = na_inl;
    if (!na_inl && m >= (unsigned)ff12_nrechi) na_inl = 1;
    else if (na_inl && m < (unsigned)ff12_nreclo) na_inl = 0;
    na_n[na_inl]++;
    if (was != na_inl) { static unsigned lg; if (lg++ < 40) LOG("NRECAUTO f%llu: vif %u %% gs %u %% -> %s\n", (unsigned long long)hle_frame, v, g, na_inl ? "in line" : "deferred"); }
    return na_inl;
#else
    static int per = -1; static unsigned cnt;      /* (host FF12_NRECINL=N: in line N builds out of every 2N - the toggle path) */
    if (per < 0) { const char *e = getenv("FF12_NRECINL"); per = e ? atoi(e) : 0; }
    if (!per) return 0;
    const int inl = (cnt++ / (unsigned)per) & 1;
    na_n[inl]++;
    return inl;
#endif
}
static int nr_on(void)
{
    if (nr_mode >= 0) return nr_mode;
    const char *e = getenv("FF12_NREC");
    nr_mode = ff12_nrec_opt >= 0 ? ff12_nrec_opt : e ? atoi(e) : FF12_DEF_NREC;
    if (nr_mode && n_state != 3 && ff12_nchar_mode() != 3) { LOG("NREC: needs --nchar 3: off\n"); nr_mode = 0; }
    if (nr_mode) LOG("NREC: --nrec %d: the character records built %s\n", nr_mode,
                     nr_mode == 2 ? "at once and again deferred (check)" : "deferred (helper / VIF1 / joins)");
    return nr_mode;
}
#include <malloc.h>
#ifdef HLE_VITA
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/processmgr.h>
static u64 nr_us(void) { return sceKernelGetProcessTimeWide(); }
static void nr_yield(void) { sceKernelDelayThread(30); }
#else
static u64 nr_us(void) { return TNS() / 1000; }
static void nr_yield(void) { }
#endif
static int nr_trylock(int who) { int z = 0; return __atomic_compare_exchange_n(&nr_lock, &z, who, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED); }
static void nr_unlock(void) { __atomic_store_n(&nr_lock, 0, __ATOMIC_RELEASE); }

/* ring D: [u32 bytes, u32 seq, u32 kind (1 record, 2 job end), 0] then the record, 16-aligned; kind 3: wrap */
static uint8_t *rd_buf;
static u32 rd_size;
static volatile u32 rd_head, rd_tail;
static u32 rd_room(void) { return rd_size - (rd_head - rd_tail); }
static void rd_put(u32 kind, u32 seq, const uint8_t *p, u32 n)
{
    u32 need = 16u + ((n + 15u) & ~15u), to_end = rd_size - rd_head % rd_size;
    if (to_end < need) {
        while (rd_room() < to_end) { nr_st[NS_RDW]++; nr_yield(); }
        u32 *w = (u32 *)(rd_buf + rd_head % rd_size);
        w[0] = to_end; w[1] = seq; w[2] = 3; w[3] = 0;
        __atomic_store_n(&rd_head, rd_head + to_end, __ATOMIC_RELEASE);
    }
    while (rd_room() < need) { nr_st[NS_RDW]++; nr_yield(); }
    uint8_t *d = rd_buf + rd_head % rd_size;
    u32 *w = (u32 *)d;
    w[0] = n; w[1] = seq; w[2] = kind; w[3] = 0;
    if (n) memcpy(d + 16, p, n);
    __atomic_store_n(&rd_head, rd_head + need, __ATOMIC_RELEASE);
    u32 used = rd_head - rd_tail;
    if (used > nr_st[NS_RDHI]) nr_st[NS_RDHI] = used;
}
static void nr_sink(const uint8_t *rec, u32 nb)
{
    NrJob *J = X->job;
    if (X->sink == NR_SINK_RD) { rd_put(1, J->seq, rec, nb); nr_st[NS_RECS]++; return; }
    if (X->sink == NR_SINK_CENV) {                 /* (--nrec 2's reference: kept for the check) */
        if (J->refn + nb > J->refcap) { J->refcap = (J->refn + nb) * 2; J->ref = realloc(J->ref, J->refcap); if (!J->ref) abort(); }
        memcpy(J->ref + J->refn, rec, nb); J->refn += nb;
        return;
    }
    if (J->refo + nb > J->refn || memcmp(J->ref + J->refo, rec, nb)) {   /* NR_SINK_CHECK */
        if (!J->bad++) {                           /* (the first difference of the job: where, what) */
            static unsigned nl;
            u32 k = 0, lim = J->refo + nb > J->refn ? (J->refn > J->refo ? J->refn - J->refo : 0) : nb;
            while (k < lim && J->ref[J->refo + k] == rec[k]) k++;
            k &= ~15u;
            if (nl++ < 24) {
                u32 a[4] = {0}, b[4] = {0}, h[4], hr[4];
                memcpy(h, rec, 16); memcpy(hr, J->ref + J->refo, 16);
                if (k + 16 <= nb) memcpy(b, rec + k, 16);
                if (J->refo + k + 16 <= J->refn) memcpy(a, J->ref + J->refo + k, 16);
                LOG("NREC CHECK job %u f%llu (now f%llu) vep %u (now %u): record at %u of %u bytes, %u vs %u bytes (nit %u vs %u), first "
                    "difference at +%u: ref %08x %08x %08x %08x, deferred %08x %08x %08x %08x\n", J->seq, (unsigned long long)J->frame,
                    (unsigned long long)hle_frame, J->vep, (unsigned)ff12_ncobj_vep, J->refo, J->refn, hr[1], h[1], hr[2], h[2], k,
                    a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
            }
        }
    }
    J->refo += nb;
}
static void nr_run_head(int who)                   /* (the lock held) run job nr_done */
{
    const u32 sq = nr_done;
    NrJob *J = &nr_job[sq % NR_SLOTS];
    NrCtx *c = nr_mode == 2 ? nr_chk : &nr_main;
    NrCtx *sv = X;
    X = c;
    c->frame = J->frame; c->vep = J->vep; c->gthread = who == 1; c->job = J;
    c->sink = nr_mode == 2 ? NR_SINK_CHECK : NR_SINK_RD;
    J->refo = 0; J->bad = 0;
    if (who == 1) EEPS(EEP_S_NCH_REC);
    ncobj_emit_(J, J->shift, J->em, J->en);
    if (nr_mode == 2) {
        if (J->refo != J->refn) J->bad++;
        nr_st[NS_CHK]++;
        if (J->bad) nr_st[NS_BAD]++;
    } else rd_put(2, sq, NULL, 0);
    c->job = NULL;
    X = sv;
    nr_st[who == 1 ? NS_GAME : who == 2 ? NS_HELP : NS_VIF]++;
    __atomic_store_n(&nr_done, sq + 1, __ATOMIC_RELEASE);
}
void ff12_nrec_join(void)                          /* the game thread: every posted job run before it goes on */
{
    if (__atomic_load_n(&nr_done, __ATOMIC_ACQUIRE) == nr_post) return;
    const u64 t0 = nr_us();
    __atomic_store_n(&nr_joinreq, 1, __ATOMIC_SEQ_CST);
    while (!nr_trylock(1)) { }                     /* (the holder leaves after its job) */
    const u64 dt = nr_us() - t0;
    nr_st[NS_JOINS]++; nr_st[NS_JWAIT] += dt; if (dt > nr_st[NS_JMAX]) nr_st[NS_JMAX] = dt;
    const uint8_t e0 = ff12_eep_sub;
    while (nr_done != nr_post) { nr_run_head(1); nr_st[NS_JOINRUN]++; }
    ff12_eep_sub = e0;
    nr_unlock();
    __atomic_store_n(&nr_joinreq, 0, __ATOMIC_SEQ_CST);
}
/* the helper's side (ff12_helper.c ff12_hp_async): run jobs while there are any and no join waits */
static int nr_helper(void)
{
    int did = 0;
    while (__atomic_load_n(&nr_done, __ATOMIC_ACQUIRE) != __atomic_load_n(&nr_post, __ATOMIC_ACQUIRE) &&
           !__atomic_load_n(&nr_joinreq, __ATOMIC_ACQUIRE)) {
        if (!nr_trylock(2)) break;                 /* (the VIF1 thread or the game thread has it: they run the rest) */
        if (nr_done != nr_post && !nr_joinreq) { nr_run_head(2); did = 1; }
        nr_unlock();
    }
    return did;
}
#include "ff12_helper.h"
static void nr_submit(u32 shift, const NtPair *em, u32 en)   /* the game thread: the record of the call just made */
{
    if (!rd_buf && nr_mode == 1) {
        rd_size = 1u << 20;
        { const char *e = getenv("FF12_NRECKB"); if (ff12_nreckb) rd_size = (u32)ff12_nreckb << 10; else if (e) rd_size = (u32)atoi(e) << 10; }
        rd_buf = memalign(64, rd_size);
        if (!rd_buf) { LOG("NREC: no memory for ring D (%u KB): off\n", rd_size >> 10); nr_mode = 0; return; }
        ff12_hp_async(nr_helper);
        LOG("NREC: ring D %u KB\n", rd_size >> 10);
    }
    if (nr_mode == 2 && !nr_chk) {
        nr_chk = calloc(1, sizeof *nr_chk);
        if (!nr_chk) { LOG("NREC: no memory: off\n"); nr_mode = 0; return; }
        nr_chk->gt_ep_ = nr_main.gt_ep_;
        ff12_hp_async(nr_helper);
    }
    while (nr_post - __atomic_load_n(&nr_done, __ATOMIC_ACQUIRE) >= NR_SLOTS) {   /* (every slot waiting: the oldest here) */
        nr_st[NS_FULL]++;
        if (nr_trylock(1)) { if (nr_post - nr_done >= NR_SLOTS) nr_run_head(1); nr_unlock(); }
    }
    const u32 sq = nr_post;
    NrJob *J = &nr_job[sq % NR_SLOTS];
    { uint8_t *t = J->vq; u32 c = J->vcap; J->vq = vq; J->vn = vn; J->vcap = vcap; vq = t; vcap = c; vn = 0; }
    { BMark *t = J->bmk; u32 c = J->bmk_cap; J->bmk = bmk; J->nbm = nbm; J->bmk_cap = bmk_cap; bmk = t; bmk_cap = c; nbm = 0; }
    { u32 *t = J->bmat; u32 c = J->bmat_cap; J->bmat = bmat; J->nbmat = nbmat; J->bmat_cap = bmat_cap; bmat = t; bmat_cap = c; nbmat = 0; }
    memcpy(J->em, em, en * sizeof *em); J->en = en; J->shift = shift;
    J->frame = nr_mode == 2 ? nr_main.frame : hle_frame; J->vep = nr_mode == 2 ? nr_main.vep : ff12_ncobj_vep; J->seq = sq;   /* (2: the reference's) */
    __atomic_store_n(&nr_post, sq + 1, __ATOMIC_RELEASE);
    if (nr_mode == 1) {
        u32 ph[4] = {CR_NDEF, sq, 0, 0};
        ff12_cenv_emit(ph, sizeof ph);
    }
    ff12_hp_kick();
}
/* the VIF1 side (pack_main.c ff12_cenv_do): a placeholder: its job's records, run here first if no one has yet */
void ff12_cenv_do(const void *rec, uint32_t nb, uint64_t frame);
int ff12_nrec_vif(const void *rec, uint32_t nb, uint64_t frame)
{
    const u32 *ph = (const u32 *)rec;
    if (nb != 16 || ph[0] != CR_NDEF) return 0;
    const u32 sq = ph[1];
    if ((int32_t)(__atomic_load_n(&nr_done, __ATOMIC_ACQUIRE) - sq) <= 0) {
        const u64 t0 = nr_us();
        while ((int32_t)(__atomic_load_n(&nr_done, __ATOMIC_ACQUIRE) - sq) <= 0) {
            if ((int32_t)(__atomic_load_n(&nr_post, __ATOMIC_ACQUIRE) - sq) > 0 && nr_trylock(3)) {
                while ((int32_t)(nr_done - sq) <= 0) nr_run_head(3);
                nr_unlock();
            } else nr_yield();
        }
        nr_st[NS_PHW] += nr_us() - t0;
    }
    for (;;) {                                     /* (its records: from the tail; everything before was consumed) */
        const uint8_t *d = rd_buf + rd_tail % rd_size;
        const u32 *w = (const u32 *)d;
        const u32 n = w[0], k = w[2];
        if (k == 3) { __atomic_store_n(&rd_tail, rd_tail + n, __ATOMIC_RELEASE); continue; }
        if (w[1] != sq) { LOG("NREC: ring D out of step (job %u, found %u kind %u)\n", sq, w[1], k); abort(); }
        if (k == 1) ff12_cenv_do(d + 16, n, frame);
        __atomic_store_n(&rd_tail, rd_tail + 16u + ((n + 15u) & ~15u), __ATOMIC_RELEASE);
        if (k == 2) break;
    }
    return 1;
}
/* the join points (pack_main.c hooks): 0 a builder call, 1 an object's end, 2 the character pass's / a caster's end,
   3 any output (DMA start / record) */
static u64 nr_lastf;
/* --nrecjoin N: 1 (default) join at the char pass's / a caster's end, at any output outside the char producers and at a
   new vblank; 2 only at the start of a game main-loop iteration (hle_pack_frame_tick: before any logic step) and of a
   vblank (hle_pack_vblank: before its handlers) - the census (FF12_NRECSTAB=2) found no write to the build's inputs
   between a pass's end and those points - UNSAFE: host check mismatches at golden 2's scene transitions / Mateus);
   3 as 1 without the pass-end join (the next output outside the char producers joins) */
int ff12_nrecjoin = 1;
int ff12_nrecvb = 1;                               /* --nrecvb 0 (debug): no joins at an iteration / vblank start */
void hle_pack_frame_tick(void) { if (nr_mode > 0) nr_point(4); }
static u64 nr_jwhy[16];                            /* joins with jobs pending by reason: 1 pass / caster end, 2 a new vblank,
                                                      3 + producer: an output outside the character producers */
static void nr_point(int where)
{
    if (nr_post == __atomic_load_n(&nr_done, __ATOMIC_ACQUIRE)) { nr_lastf = hle_frame; return; }
    if (where >= 4 && !ff12_nrecvb) return;
    int j = where == 4 ? 15 : where == 5 ? 2 : ff12_nrecjoin == 2 ? 0 : where == 2 ? (ff12_nrecjoin == 3 ? 0 : 1) : hle_frame != nr_lastf ? 2 : 0;
    if (!j && where == 3 && ff12_nrecjoin != 2) { const unsigned pg = ff12_prod_g; if (pg != PR_CHAR && pg != PR_CPASS && pg != PR_CASTER) j = 3 + (pg < 12 ? pg : 0); }
    if (j) { nr_jwhy[j]++; ff12_nrec_join(); }
    nr_lastf = hle_frame;
}
void ff12_nrec_report(void)
{
    if (!nr_mode || (!nr_st[NS_GAME] && !nr_st[NS_HELP] && !nr_st[NS_VIF] && !nr_st[NS_CHK])) return;
    const u64 tot = nr_st[NS_GAME] + nr_st[NS_HELP] + nr_st[NS_VIF];
    LOG("NREC f%llu: jobs %llu (helper %llu = %.1f %%, VIF1 %llu, game thread %llu: at joins %llu, slot-full %llu); joins with work "
        "%llu, lock waits %.1f us each (max %llu); ring D high %llu KB, waits %llu; placeholder waits %llu us; records %llu; "
        "check: %llu jobs, %llu mismatched\n", (unsigned long long)hle_frame, (unsigned long long)tot,
        (unsigned long long)nr_st[NS_HELP], tot ? 100.0 * nr_st[NS_HELP] / tot : 0.0, (unsigned long long)nr_st[NS_VIF],
        (unsigned long long)nr_st[NS_GAME], (unsigned long long)nr_st[NS_JOINRUN], (unsigned long long)nr_st[NS_FULL],
        (unsigned long long)nr_st[NS_JOINS], nr_st[NS_JOINS] ? (double)nr_st[NS_JWAIT] / nr_st[NS_JOINS] : 0.0,
        (unsigned long long)nr_st[NS_JMAX], (unsigned long long)(nr_st[NS_RDHI] >> 10), (unsigned long long)nr_st[NS_RDW],
        (unsigned long long)nr_st[NS_PHW], (unsigned long long)nr_st[NS_RECS], (unsigned long long)nr_st[NS_CHK],
        (unsigned long long)nr_st[NS_BAD]);
    LOG("NREC f%llu: --nrecauto: seconds deferred %llu, in line %llu; builds in line %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)na_n[0], (unsigned long long)na_n[1], (unsigned long long)nr_st[NS_INL]);
    ff12_hp_report();
    LOG("NREC f%llu: joins with work by reason: iteration %llu, pass end %llu, vblank %llu, output of other %llu env0 %llu env1 %llu lmask %llu proj %llu "
        "ui %llu fx %llu envcull %llu pflush %llu\n", (unsigned long long)hle_frame, (unsigned long long)nr_jwhy[15], (unsigned long long)nr_jwhy[1],
        (unsigned long long)nr_jwhy[2], (unsigned long long)nr_jwhy[3], (unsigned long long)nr_jwhy[4], (unsigned long long)nr_jwhy[5],
        (unsigned long long)nr_jwhy[7], (unsigned long long)nr_jwhy[9], (unsigned long long)nr_jwhy[10], (unsigned long long)nr_jwhy[11],
        (unsigned long long)nr_jwhy[13], (unsigned long long)nr_jwhy[14]);
}
void ff12_ncobj_gstats(void)
{
    if (n_state != 3) return;
    ff12_nrec_report();
    LOG("NCOBJ f%llu: game thread: chunk uses %llu, DEFs %llu (changed: sample %llu, whole %llu; whole checks %llu); calls "
        "left to the chain (an image the record does not draw) %llu; continuation records %llu; header tags as items %llu; "
        "chunk checks skipped (checked in this vblank) %llu; record bytes %llu; header A+D packets the same again %llu; whole-hash quadwords %llu, probe steps %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)gst[1], (unsigned long long)gst[0], (unsigned long long)gst[2], (unsigned long long)gst[3],
        (unsigned long long)gst[4], (unsigned long long)gst[5], (unsigned long long)ob_cont, (unsigned long long)gst[6], (unsigned long long)gst[7], (unsigned long long)ob_bytes, (unsigned long long)ad_skip, (unsigned long long)gt_fullq, (unsigned long long)gt_probe);
}

/* the hook (pack_main.c, fn_0019e198): 1 = done here (the original must not run) */
static uint8_t *pre;
static u32 pre_cap;
static int vt_a = -1, vt_b;
int ff12_ncharvt[2];                               /* --ncharvt A,B (pack_main.c): A + 1, B */
static void vt_init(void)
{
    const char *e = getenv("FF12_NCHARVT");
    if (ff12_ncharvt[0]) { vt_a = ff12_ncharvt[0] - 1; vt_b = ff12_ncharvt[1]; }
    else if (e) { vt_a = atoi(e); const char *k = strchr(e, ','); vt_b = k ? atoi(k + 1) : 0; }
    else { vt_a = 5900; vt_b = 5190; }
    LOG("NCHAR: virtual time charged per native call: %d + %d per kick saved\n", vt_a, vt_b);
}
int ff12_nchar_build(R5900Ctx *c, void (*guest)(R5900Ctx *))
{
    int mode = n_state >= 0 ? n_state : ff12_nchar_mode();
    if (!mode) return 0;
    nc[N_CALLS]++;
    ff12_nrec_point(0);
    extern int ff12_uicache_depth;
    if (ff12_uicache_depth > 0 || !ff12_cenv_quiet()) { nc[N_FB_STATE]++; return 0; }
    C = c;
    NbArgs A = {ARG(0), ARG(1), ARG(2), ARG(3), ARG(4), ARG(5), ARG(6)};
    u32 sp0 = (u32)c->r[29].d[0], spb = sp0 - 960;
    dc_loc = spb - 80;
    if (mode == 1 || mode == 3) {
        u64 sp_save = c->r[29].d[0];
        c->r[29].d[0] = (u64)(int64_t)(int32_t)spb;   /* (the helpers' frames below the builder's) */
        count_be = 1;
        uint64_t ta = TNS();
        int ok;
        { EEP_SUB(EEP_S_NCH_BUILD); ok = nb_run(&A, spb); EEP_SUB_END(); }
        uint64_t tb = TNS();
#ifndef HLE_VITA
        t_run += tb - ta;
#endif
        c->r[29].d[0] = sp_save;
        if (!ok) return 0;
        /* the virtual time of what the original also did and this does not (its kicks: the half's begin / kick code,
           the MMIO accesses, the DMA interrupt's handler): check mode's fit on golden 4 (FF12_NCHAR=2 "beyond" line),
           a + b per kick of the original's room checks; --ncharvt A,B overrides (0,0: nothing charged) */
        if (vt_a < 0) vt_init();
        u64 cost = (u64)vt_a + (u64)vt_b * h_kicks;
        if (cost) hle_safe_point(c, cost);
        u32 half = 0x4a7ba0u + 16u * gw(0x4a7bc0u), hs = gw(half), hc = gw(half + 4);
        u32 np = hc > hs ? (hc - hs) / 16u : 0;
        u32 shift = 0;
        if (np && vn) {                            /* the half's packets (fn_0019ce60's) lead; the half is emptied */
            shift = np;
            if (np > pre_cap) { pre_cap = np + 256; pre = realloc(pre, 16u * (size_t)pre_cap); }
            memcpy(pre, hle_ram + (hs & (HLE_RAM_SIZE - 1)), 16u * np);
            u32 keep = vn;
            for (u32 k = 0; k < np; k++) vput();
            memmove(vq + 16u * np, vq, 16u * (size_t)keep);
            memcpy(vq, pre, 16u * np);
            sw_(half + 4, hs);
            nc[N_HALFQW] += np;
        }
#ifndef HLE_VITA
        { /* debug (host, FF12_NCUTDBG=from:to): one line per native builder call in the frames */
            static long long dbf = -2, dbt; static u64 db_b;
            if (dbf == -2) { const char *e = getenv("FF12_NCUTDBG"); dbf = -1; if (e) { dbf = atoll(e); const char *q = strchr(e, ':'); dbt = q ? atoll(q + 1) : dbf + 4; } }
            if (dbf >= 0 && (long long)hle_frame >= dbf && (long long)hle_frame < dbt)
                LOG("NCUTDBG f%llu obj %08x obj2 %08x root %08x rec %08x cont %08x lod %d var %d vsel %d t1 %u pass %u caster %u ra %08x: batches %llu qw %u kicks %u\n",
                    (unsigned long long)hle_frame, A.obj, A.obj2, A.root, A.rec, gw(A.obj2 + 0x1d0), sbv(A.obj + 0xab), sbv(A.obj2 + 0xa9), sbv(A.obj + 0xa8),
                    A.t1, A.pass, (gw(A.obj + 8) & 8) != 0, (u32)c->r[31].d[0], (unsigned long long)(nc[N_BATCH] - db_b), vn, h_kicks);
            db_b = nc[N_BATCH];
            { void ff12_ncut_dbg_counts(uint64_t *, uint64_t *, uint64_t *); uint64_t a, b, c2; ff12_ncut_dbg_counts(&a, &b, &c2);
              if (dbf >= 0 && (long long)hle_frame >= dbf && (long long)hle_frame < dbt) LOG("NCUTDBG   (VIF1 side so far: M1 calls %llu, all out %llu, drawn %llu)\n", (unsigned long long)a, (unsigned long long)b, (unsigned long long)c2); }
        }
#endif
        nc[N_NATIVE]++;
        nc[N_QW] += vn;
        nc[N_KICKS] += h_kicks;
        if (vn && !(ff12_ncharx() & 16)) {          /* (--ncharx 16: measurement, no record) */
            int on3 = ff12_cchar3_mode() > 0;
            if (on3) ff12_cchar3_enter(A.obj, A.obj2);
            static NtPair em[NT_MAX + 1];
            u32 en = 0;
            if (nt_cur_key) { em[0].tex0 = nt_cur_key; em[0].id = 0xFFFFFFFFu; en = 1; }
            memcpy(em + en, nt_bld, nt_bn * sizeof(NtPair)); en += nt_bn;
            ff12_nchar_emit_nt = em; ff12_nchar_emit_ntn = en;
            int done = 0;
            const int nrm = mode == 3 ? nr_on() : 0;
            int nrc = nrm == 1;
#ifndef FF12_NCREC_ONLY
            if (nrc && !ncvita())                  /* (host: a record ncobj_emit_ would refuse - chain only - not deferred) */
                for (u32 i = 0; i < nbm; i++) if (bmk[i].msc && !nc_gkind(bmk[i].sk, bmk[i].stp)) { nrc = 0; break; }
#endif
            if (nrc && nr_inline_now()) { ff12_nrec_join(); nrc = 0; nr_st[NS_INL]++; }   /* (--nrecauto: VIF1 / GS near full) */
            if (nrc) { EEP_SUB(EEP_S_NCH_REC); nr_submit(shift, em, en); done = 1; EEP_SUB_END(); }
            else if (nrm == 2) {               /* (the reference, sent; then the job, for the check) */
                EEP_SUB(EEP_S_NCH_REC);
                while (!nr_trylock(1)) { }
                NrJob *J = &nr_job[nr_post % NR_SLOTS];
                while (nr_post - nr_done >= NR_SLOTS) nr_run_head(1);
                J->refn = 0; nr_main.job = J;
                nr_main.frame = hle_frame; nr_main.vep = ff12_ncobj_vep; nr_main.gthread = 1; nr_main.sink = NR_SINK_CENV;
                done = ncobj_emit(shift, em, en);
                nr_main.job = NULL;
                nr_unlock();
                if (done) nr_submit(shift, em, en);   /* (J->refn kept: the helper may run it at once) */
                EEP_SUB_END();
            }
            else if (mode == 3 && !nrc) { EEP_SUB(EEP_S_NCH_REC);
                /* (in line - --nrec 0, or --nrecauto's in-line seconds after a join: the context as the game thread's,
                   sent at once; 1211-1351 kept the helper's ring-D sink here and crashed when the gate went in line) */
                nr_main.frame = hle_frame; nr_main.vep = ff12_ncobj_vep; nr_main.gthread = 1; nr_main.sink = NR_SINK_CENV; nr_main.job = NULL;
                done = ncobj_emit(shift, em, en);
                extern int ff12_ncdbg; if ((ff12_ncdbg & 8) && done) { ob_dry = 1; ncobj_emit(shift, em, en); ob_dry = 0; }   /* (--ncdbg 8) */
                EEP_SUB_END(); }
#ifndef FF12_NCREC_ONLY
            if (!done) { EEP_SUB(EEP_S_NCH_REC); ff12_cchar3b_emit_chain(vq, vn, 0x00100000u); EEP_SUB_END(); }
#else
            (void)done;
#endif
            ff12_nchar_emit_ntn = 0;
            if (on3) ff12_cchar3_leave();
        }
#ifndef HLE_VITA
        t_emit += TNS() - tb;
#endif
        return 1;
    }
#ifndef HLE_VITA
    static uint8_t *snap, *post, *pn, *gn;
    static u32 pn_cap, gn_cap;
    const u32 tab = gw(0x475ac0u);
    struct { u32 a, n; } ar[] = {{tab, 256 * 48}, {0x475ac0u, 32}, {A.obj2 + 0xe0, 64}, {A.bones + 0x284, 4},
                                 {A.obj + 0x200, 8}, {spb, 256}, {spb + 304, 128}, {spb + 432, 128},
                                 {A.obj2 + 0x120, 64}};
    const int nar = (int)(sizeof ar / sizeof ar[0]);
    if (!snap) { snap = malloc(256 * 48 + 16384); post = malloc(256 * 48 + 16384); }
    size_t o = 0;
    for (int k = 0; k < nar; k++) { memcpy(snap + o, hle_ram + (ar[k].a & (HLE_RAM_SIZE - 1)), ar[k].n); o += ar[k].n; }
    u32 bec = hle_backedge_count, wh = hle_where;
    R5900Reg128 rsave[32];
    memcpy(rsave, c->r, sizeof rsave);              /* (the helpers' calls clobber the argument registers) */
    u64 sp_save = c->r[29].d[0];
    c->r[29].d[0] = (u64)(int64_t)(int32_t)spb;
    count_be = 0;
    u64 be0 = nc[N_BE];
    u64 e0 = hle_vtime + 8ull * hle_backedge_count;
    int ok = nb_run(&A, spb);
    u64 pcost = hle_vtime + 8ull * hle_backedge_count - e0 + 8ull * (nc[N_BE] - be0);
    c->r[29].d[0] = sp_save;
    hle_backedge_count = bec; hle_where = wh;
    memcpy(c->r, rsave, sizeof rsave);
    if (!ok) { nc[N_CHK_SKIP]++; return 0; }
    nc[N_PBE] += nc[N_BE] - be0;
    u32 pkicks = h_kicks;
    o = 0;
    for (int k = 0; k < nar; k++) {
        memcpy(post + o, hle_ram + (ar[k].a & (HLE_RAM_SIZE - 1)), ar[k].n);
        memcpy(hle_ram + (ar[k].a & (HLE_RAM_SIZE - 1)), snap + o, ar[k].n);
        o += ar[k].n;
    }
    if (vn + 64 > pn_cap) { pn_cap = vn + 4096; pn = realloc(pn, 16u * (size_t)pn_cap); }
    static uint8_t *dmask;
    static u32 dm_cap;
    if (vn > dm_cap) { dm_cap = vn + 4096; dmask = realloc(dmask, dm_cap); }
    memset(dmask, 0, vn);
    for (u32 k = 0; k < ndc; k++) if (dcare[k] < vn) dmask[dcare[k]] = 1;
    u32 npn = norm(vq, vn, pn), pvn = vn;
    u32 half = 0x4a7ba0u + 16u * gw(0x4a7bc0u);
    ck_skip = (gw(half + 4) - gw(half)) / 16u;
    ck_n = 0; ck_kicks = 0;
    ff12_nchar_capture = 1;
    u64 be1 = hle_stat_backedges + hle_backedge_count, mm1 = hle_stat_mmio, vt1 = hle_vtime;
    u64 g0 = hle_vtime + 8ull * hle_backedge_count;
    guest(c);
    {   /* the original's cost the native builder does not make (virtual time): fit d = a + b * kicks */
        double d = (double)(int64_t)(hle_vtime + 8ull * hle_backedge_count - g0 - pcost), k = (double)ck_kicks;
        fit[0] += 1; fit[1] += k; fit[2] += k * k; fit[3] += d; fit[4] += k * d;
    }
    ff12_nchar_capture = 0;
    nc[N_GBE] += hle_stat_backedges + hle_backedge_count - be1;
    nc[N_GMMIO] += hle_stat_mmio - mm1;
    nc[N_GVT] += hle_vtime - vt1;
    nc[N_GKICK] += ck_kicks;
    if (ck_n + 64 > gn_cap) { gn_cap = ck_n + 4096; gn = realloc(gn, 16u * (size_t)gn_cap); }
    u32 ngn = norm(ck_chain, ck_n, gn);
    nc[N_CHK]++;
    if (ngn == npn) {                              /* the masked words (chain and norm positions agree: same tags) */
        u32 o2 = 0;
        for (u32 p = 0; p < pvn && o2 < npn;) {    /* (map the chain's quadwords to norm's: norm drops only terminators) */
            u64 tg; memcpy(&tg, vq + 16u * p, 8);
            u32 hw[2]; memcpy(hw, vq + 16u * p + 8, 8);
            u32 id = (u32)(tg >> 28) & 7, cc = (u32)(tg & 0xFFFF);
            if (id == 1 && cc == 0 && !hw[0] && !hw[1] && (u32)(tg >> 32) == 0) { p++; continue; }
            o2++; p++;
            if (id == 1) for (u32 k = 0; k < cc && p < pvn; k++, p++, o2++) if (dmask[p]) memcpy(gn + 16u * o2 + 8, pn + 16u * o2 + 8, 8);
        }
    }
    int bad = 0;
    if (ngn != npn || memcmp(gn, pn, 16u * npn)) {
        nc[N_CHK_CHAIN]++;
        bad = 1;
        static unsigned nl;
        if (nl++ < 16) {
            u32 k = 0;
            while (k < npn && k < ngn && !memcmp(gn + 16u * k, pn + 16u * k, 16)) k++;
            const u32 *g = (const u32 *)(gn + 16u * k), *p = (const u32 *)(pn + 16u * k);
            LOG("NCHAR check f%llu: obj %08x obj2 %08x t1 %u pass %u: chain differs at quadword %u of %u / %u: original "
                "%08x %08x %08x %08x, native %08x %08x %08x %08x\n", (unsigned long long)hle_frame, A.obj, A.obj2, A.t1,
                A.pass, k, ngn, npn, k < ngn ? g[0] : 0, k < ngn ? g[1] : 0, k < ngn ? g[2] : 0, k < ngn ? g[3] : 0,
                k < npn ? p[0] : 0, k < npn ? p[1] : 0, k < npn ? p[2] : 0, k < npn ? p[3] : 0);
        }
    }
    o = 0;
    for (int k = 0; k < nar; k++) {
        if (memcmp(post + o, hle_ram + (ar[k].a & (HLE_RAM_SIZE - 1)), ar[k].n)) {
            static unsigned nl;
            if (!bad) nc[N_CHK_SIDE]++;
            bad = 1;
            if (nl++ < 16) {
                u32 i = 0;
                while (i < ar[k].n && post[o + i] == hle_ram[(ar[k].a + i) & (HLE_RAM_SIZE - 1)]) i++;
                LOG("NCHAR check f%llu: obj %08x: side-effect area %d (%08x, %u bytes) differs at +%u\n",
                    (unsigned long long)hle_frame, A.obj, k, ar[k].a, ar[k].n, i);
            }
        }
        o += ar[k].n;
    }
    if (!bad) nc[N_CHK_OK]++;
    if (pkicks != ck_kicks) {
        static unsigned nl;
        if (nl++ < 8) LOG("NCHAR check f%llu: obj %08x: kicks predicted %u, made %u\n", (unsigned long long)hle_frame,
                          A.obj, pkicks, ck_kicks);
    }
    return 1;
#else
    (void)guest;
    return 0;
#endif
}

/* fn_0025d518's hook inside fn_001a01d0: fn_0019ce60's final kick (fn_001b58f8 from 0x19d828) is not made - its packet
   stays in the half and leads the native builder's chain (ff12_nchar_build takes the half); when the builder does not
   run natively the half goes as before (the builder's own kicks or fn_001a01d0's). 1 = the kick is left out */
int ff12_nchar_defer(R5900Ctx *c)
{
    if ((n_state != 1 && n_state != 3) || (u32)c->r[31].d[0] != 0x0019d830u) return 0;
    nc[N_DEFER]++;
    if (vt_a < 0) vt_init();
    if (vt_b > 0) hle_safe_point(c, (u64)vt_b);
    return 1;
}

void ff12_nchar_stats(void)
{
    static u64 last;
    if (n_state <= 0 || hle_frame < last + 600) return;
    last = hle_frame;
    { void ff12_b2_c4e_log(void); ff12_b2_c4e_log(); }
    { void ff12_ncobj_gstats(void); ff12_ncobj_gstats(); }
    { void ff12_cchar3b_kinds_log(void); ff12_cchar3b_kinds_log(); }
    LOG("NCHAR f%llu: builder calls %llu, native %llu (left to the original: extra chain %llu, animated CLUT %llu, "
        "state %llu); batches %llu, textures %llu, CLUTs %llu, chain qw %llu (+%llu from the half), kicks saved %llu, "
        "back-edges %llu; extra chains %llu (%llu qw); light kicks deferred %llu; native textures: items %llu (kept GS's %llu), upload qw cut %llu, objects with an unknown image (uploads kept) %llu; model keys: probes %llu, bad %llu (VIF1 side: good %llu, bad %llu)\n",
        (unsigned long long)hle_frame, (unsigned long long)nc[N_CALLS], (unsigned long long)nc[N_NATIVE],
        (unsigned long long)nc[N_FB_C8], (unsigned long long)nc[N_FB_ANIM], (unsigned long long)nc[N_FB_STATE],
        (unsigned long long)nc[N_BATCH], (unsigned long long)nc[N_TEX], (unsigned long long)nc[N_CLUT],
        (unsigned long long)nc[N_QW], (unsigned long long)nc[N_HALFQW], (unsigned long long)nc[N_KICKS],
        (unsigned long long)nc[N_BE], (unsigned long long)nc[N_EXTRA], (unsigned long long)nc[N_EXTRAQW],
        (unsigned long long)nc[N_DEFER], (unsigned long long)nc[N_NTX], (unsigned long long)nc[N_NTX_KEPT],
        (unsigned long long)nc[N_NTX_CUTQW], (unsigned long long)nc[N_NTX_UNKOBJ], (unsigned long long)nc[N_NTX_PROBE], (unsigned long long)nc[N_NTX_BADKEY],
        (unsigned long long)ff12_nchar_vst[0], (unsigned long long)ff12_nchar_vst[1]);
#ifndef HLE_VITA
    LOG("NCHAR f%llu: host time: guest helper calls %llu, %.1f ms; texture ids %.1f ms\n", (unsigned long long)hle_frame, (unsigned long long)n_gcall, t_gcall / 1e6, t_tex / 1e6);
    LOG("NCHAR f%llu: host time: native builder %.1f ms, record %.1f ms (of which built %.1f, cchar3 takes %.1f; total so far)\n", (unsigned long long)hle_frame,
        t_run / 1e6, t_emit / 1e6, ff12_nchar_tbuild / 1e6, ff12_nchar_ttake / 1e6);
#endif
#ifndef HLE_VITA
    if (n_state == 2 && fit[0] > 1) {
        double det = fit[0] * fit[2] - fit[1] * fit[1];
        double b = det ? (fit[0] * fit[4] - fit[1] * fit[3]) / det : 0, a = (fit[3] - b * fit[1]) / fit[0];
        LOG("NCHAR check f%llu: cycles the original costs beyond the native builder: mean %.1f per call, fit %.1f + %.1f per "
            "kick (kicks per call %.2f)\n", (unsigned long long)hle_frame, fit[3] / fit[0], a, b, fit[1] / fit[0]);
    }
#endif
    if (n_state == 2)
        LOG("NCHAR check f%llu: calls compared %llu: equal %llu, chain differs %llu, side effects differ %llu, not "
            "predicted %llu; original: back-edges %llu (predicted own %llu), MMIO %llu, kicks %llu, vtime %llu cycles\n",
            (unsigned long long)hle_frame, (unsigned long long)nc[N_CHK], (unsigned long long)nc[N_CHK_OK],
            (unsigned long long)nc[N_CHK_CHAIN], (unsigned long long)nc[N_CHK_SIDE], (unsigned long long)nc[N_CHK_SKIP],
            (unsigned long long)nc[N_GBE], (unsigned long long)nc[N_PBE], (unsigned long long)nc[N_GMMIO],
            (unsigned long long)nc[N_GKICK], (unsigned long long)nc[N_GVT]);
}
