/* ff12_nrot.c - lane NROT (2026-12-06): unit e1149e2d206fe36f ("rotating sprites", a generic VU1 particle system: Hall of the
 * Wroth God esper, Mateus, Daedalus, the Venat cutscene) drawn as batched native triangles (--nrot).
 *
 * The unit (ff12_nfx.c pe11_run is the exact reference): per particle a random direction / speed / spread, an angle turned
 * into (cos, sin), a frame from a key table, four corners rotated / scaled / projected and box-tested (a corner outside
 * drops the sprite), then one PACKED loop [TEX0_1, ST, RGBAQ, XYZF2, ST, XYZF2, ST, XYZF2, ST, XYZF2] (a 4-vertex strip, ADC
 * on the first two vertices, the frame's own TEX0 with CLD) after a header [A+D tag, one A+D write (CLAMP_1)] - 30 sprites a
 * packet. Here the same arithmetic runs on plain floats (VU semantics kept: operands clamped, products rounded before adds,
 * the FPU's RZ + FTZ), nothing is written to VU memory or registers (only TPC), no packet is kicked: each sprite becomes two
 * triangles appended to a pending batch per (header write, TEX0, PRIM). The batches go to the GS side as native triangles
 * (ff12_to_native_vs: identity transform, GS window units, w 1 = the GS's screen-linear interpolation) when anything else is
 * about to go to the GS side (ff12_np_hook, NPART's hook in every VIF1-side hand-off, the VIF1 thread's idle point,
 * presents, stores), when full, or when a fifth key opens. A flush hands on, per batch in opening order: [A+D: the header
 * write, TEX0] (when not the state handed on last), the triangles; then a closing [A+D: PRIM] (and TEX0 of the call's last
 * sprite where another batch was last) - the registers as the translation leaves them. Consecutive calls of one key join
 * into one draw; the order against every other draw is kept; inside one key the sprites keep their order (exact). Only
 * sprites of different TEX0 inside one run reorder (census: NRCEN "multi-key calls").
 * --nrot N: 1 on; 2 census (NRCEN every 600 frames); 4 DEBUG each call flushed alone (no joining); 8 host check (the
 * translation also runs, its kicked packets compared with the native sprites, then dropped: VU state exact);
 * 16 frame-sampling calls (TEX0 CT32 / 24 / 16) NOT drawn alone (default: alone, in order); 32 joining across repeated DIRECT
 * writes (no gain on the device: other sprites are drawn between calls); 64 TRY the batches as --fxp class 2 (lean shaders);
 * 256 (lane WROTH, NROT2; effects rule, not bit-exact) the corners' lean form: the two matrices multiplied once a call (the
 * sprite's centre = (P M) v, one 4x3 product), the corners = centre + ox A + oy B (A, B: the rotated / scaled columns of P),
 * one 1/w a sprite where P's w and z rows ignore the offsets (a view-space billboard: then the four corners share w and z
 * exactly), the box test on the floats' bits, FTOI by a plain conversion (the values are inside the box); with 8 the host
 * check reports the position drift (1/16 px) instead of word equality; 2048 a sprite's four corners
 * handed on as a quad (PRIM bit 62: the GS side's native path makes the indices 0 1 2, 1 2 3) instead of six vertices.
 * Effects rule: not bit-exact by contract (VU memory / registers not written), the picture should be. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_nfx_vu.h"
#include "ff12_gpu_be.h"
#include "ff12_fxp.h"

#ifdef HLE_VITA
int ff12_nrot = 2305;   /* 2026-12-06 Vita default 1 (lane NROT: Wroth God +3.4, Mateus +1.1, Daedalus +0.7, 3/3; exact sprites);
                           2026-12-07 + 256 + 2048 (lane WROTH: lean corners, quads; positions within 1/16 px) */
#else
int ff12_nrot;
#endif
//                                     /* --nrot N (pack_main.c) */
extern void (*ff12_np_hook)(void);                 /* pack_main.c: set while native batches are pending (NPART's hook) */
void ff12_to_native_vs(uint64_t prim, const void *u, const void *v, int nv);   /* pack_main.c */
void ff12_to_path1(const uint8_t *vu1mem, uint32_t qw);                        /* pack_main.c */
int ff12_vu1_e1149e2d206fe36f(R5900Ctx *c, uint32_t addr);                     /* the translation (check mode) */
extern void (*ff12_vu1_kick_hook)(uint32_t qw);    /* ff12_vif1.c */

#define NR_UNIT 0xe1149e2d206fe36full
#define NR_NB 4
#define NR_CAP 3072                                /* vertices a batch (512 sprites) */
#define NR_ITEM 1536                               /* vertices a ring item (<= BATCH_V) */
typedef struct { uint32_t hdr[4]; uint64_t tex0; uint32_t prim; int n; VtxN *v; } NrBat;
static NrBat nrb[NR_NB];
static int nrn;                                    /* batches open */
static VtxN *nr_pool;
static BeNative nr_u;
static uint8_t nr_cb[16 * 8] __attribute__((aligned(64)));   /* (the state / closing packets) */
static uint32_t nr_last_hdr[4], nr_last_prim;      /* (the state handed on last; nr_last_ok 0 = none since the flush began) */
static uint64_t nr_last_tex0, nr_end_tex0;         /* (nr_end_tex0: the last sprite's TEX0 in call order) */
static int nr_last_ok, nr_end_ok;
static uint64_t nr_st[32];                         /* census: see nr_log */
static uint64_t nr_run_calls;
static uint64_t nr_tx[16], nr_txn[16];             /* (census: distinct TEX0 values seen, their sprites) */
static int nr_ntx;

static void nr_state(uint32_t prim, const uint32_t *hdr, uint64_t tex0)   /* [tag A+D x2 EOP][header write][TEX0_1] */
{
    uint32_t *q = (uint32_t *)(void *)nr_cb;
    q[0] = 0x8000u | 2u; q[1] = 0x10000000u; q[2] = 0xEu; q[3] = 0;
    memcpy(q + 4, hdr, 16);
    q[8] = (uint32_t)tex0; q[9] = (uint32_t)(tex0 >> 32); q[10] = 0x06u; q[11] = 0;
    ff12_to_path1(nr_cb, 0);
    nr_st[13]++;
    (void)prim;
}
#define NR_MAPN 48
static uint8_t nr_ma[NR_MAPN];                     /* (the A+D writes handed on since the last flush / other hand-off) */
static uint64_t nr_mv[NR_MAPN];
static int nr_mn, nr_ref_ok;
static void nr_hook(void);
static void nr_flush(int why)
{
    if (ff12_np_hook == nr_hook) ff12_np_hook = NULL;   /* (NPART's own pending batches keep their hook) */
    if (!nrn) { if (ff12_nrot & 32) ff12_np_hook = nr_hook; return; }
    const uint8_t fxwas = ff12_fxp_v;              /* (the batches are this unit's: its --fxp class, whoever's hand-off this is) */
    if (__builtin_expect(ff12_fxp, 0)) ff12_fxp_set_v((ff12_nrot & 64) ? 2 : ff12_fxp_class(NR_UNIT));   /* (--nrot 64 TRY: as the fan class 2 - --fxp 512's lean native shaders; effects rule) */
    nr_st[20 + why]++;
    nr_st[16] += nr_run_calls; nr_run_calls = 0;
    nr_last_ok = 0;
    for (int b = 0; b < nrn; b++) {
        NrBat *p = &nrb[b];
        if (!p->n) continue;
        if (!nr_last_ok || p->tex0 != nr_last_tex0 || memcmp(p->hdr, nr_last_hdr, 16)) {
            nr_state(p->prim, p->hdr, p->tex0);
            memcpy(nr_last_hdr, p->hdr, 16); nr_last_tex0 = p->tex0; nr_last_ok = 1;
        }
        for (int o = 0; o < p->n; o += NR_ITEM) {
            const int k = p->n - o < NR_ITEM ? p->n - o : NR_ITEM;
            ff12_to_native_vs(((p->prim & ~7u) | 3u) | ((ff12_nrot & 2048) ? 1ull << 62 : 0), &nr_u, p->v + o, k);   /* (--nrot 2048: quads) */
            nr_st[12]++;
        }
        nr_st[14]++;
        nr_last_prim = p->prim;
        p->n = 0;
    }
    {   /* closing: PRIM as the packet's tag left it (and the last sprite's TEX0 if another batch went last) */
        uint32_t *q = (uint32_t *)(void *)nr_cb;
        const int t = nr_end_ok && nr_last_ok && nr_end_tex0 != nr_last_tex0;
        q[0] = 0x8000u | (t ? 2u : 1u); q[1] = 0x10000000u; q[2] = 0xEu; q[3] = 0;
        q[4] = nr_last_prim; q[5] = 0; q[6] = 0x00u; q[7] = 0;
        if (t) { q[8] = (uint32_t)nr_end_tex0; q[9] = (uint32_t)(nr_end_tex0 >> 32); q[10] = 0x06u; q[11] = 0; nr_st[15]++; }
        ff12_to_path1(nr_cb, 0);
    }
    nrn = 0;
    if (__builtin_expect(ff12_fxp, 0)) ff12_fxp_set_v(fxwas);
    nr_mn = 0; nr_ref_ok = 0;
    if (ff12_nrot & 32) ff12_np_hook = nr_hook;
}
/* --nrot 32: runs joined across a DIRECT / PATH3 packet that only repeats the register writes handed on right before the
   run's first call (nothing else in between): such a packet passes while the batches stay pending (the registers it writes
   already hold its values; the batches' own state packet follows it). The hook then stays set (a watch): any other
   hand-off with nothing pending forgets the reference. */
extern int (*ff12_np_gifok)(int path, const uint8_t *d, uint32_t nq);   /* pack_main.c */
static void nr_hook(void)
{
    nr_ref_ok = 0; nr_mn = 0;
    if (nrn) nr_flush(0);
    if (ff12_nrot & 32) ff12_np_hook = nr_hook;
}
/* the A+D writes of a packet of only A+D register writes that draw / transfer / signal nothing (PACKED tags, every
   register descriptor A+D, no PRE): up to max of them into a[] / v[]; -1 = not such a packet */
static int nr_writes(const uint8_t *d, uint32_t nq, uint8_t *a, uint64_t *v, int max)
{
    uint32_t i = 0;
    int n = 0;
    while (i < nq) {
        const uint32_t *t = (const uint32_t *)(const void *)(d + 16 * i);
        const uint32_t nloop = t[0] & 0x7FFFu, eop = (t[0] >> 15) & 1u, flg = (t[1] >> 26) & 3u, nreg = (t[1] >> 28) ? (t[1] >> 28) : 16u;
        if (flg != 0 || (t[1] & 0x4000u)) return -1;
        const uint64_t regs = (uint64_t)t[2] | (uint64_t)t[3] << 32;
        for (uint32_t r = 0; r < nreg; r++) if (((regs >> (4 * r)) & 0xFu) != 0xEu) return -1;
        const uint32_t nd = nloop * nreg;
        if (i + 1 + nd > nq) return -1;
        for (uint32_t k = 0; k < nd; k++) {
            const uint32_t *w = (const uint32_t *)(const void *)(d + 16 * (i + 1 + k));
            const uint32_t ad = w[2] & 0xFFu;
            if (ad == 0x00 || ad == 0x04 || ad == 0x05 || ad == 0x0c || ad == 0x0d || (ad >= 0x50 && ad <= 0x54) || (ad >= 0x60 && ad <= 0x62)) return -1;
            if (n == max) return -1;
            a[n] = (uint8_t)ad; v[n++] = (uint64_t)w[0] | (uint64_t)w[1] << 32;
        }
        i += 1 + nd;
        if (eop) break;
    }
    return i == nq ? n : -1;
}
static int nr_gifok(int path, const uint8_t *d, uint32_t nq)
{
    (void)path;
#ifndef HLE_VITA
    {   static int dn = -1; if (dn < 0) { const char *e = getenv("FF12_NRGIF"); dn = e ? atoi(e) : 0; }
        if (dn > 0 && hle_frame > 4600) { dn--; LOG("NRGIF f%llu path %d nq %u pend %d:", (unsigned long long)hle_frame, path, nq, nrn);
            for (uint32_t i = 0; i < nq && i < 12; i++) { const uint32_t *w = (const uint32_t *)(const void *)(d + 16 * i); LOG(" [%08x %08x %02x]", w[0], w[1], w[2] & 0xFF); }
            LOG("\n"); } }
#endif
    uint8_t wa[32];
    uint64_t wv[32];
    const int nw = nq <= 64 ? nr_writes(d, nq, wa, wv, 32) : -1;
    if (nrn && nw >= 0 && nr_ref_ok) {             /* every write already in the map with that value: passes */
        int all = 1;
        for (int k = 0; k < nw && all; k++) {
            int m = 0;
            while (m < nr_mn && nr_ma[m] != wa[k]) m++;
            if (m == nr_mn || nr_mv[m] != wv[k]) all = 0;
        }
        if (all) { nr_st[18]++; return 1; }
    }
    if (nrn) nr_flush(0);
    if (nw < 0) { nr_ref_ok = 0; nr_mn = 0; }
    else {                                         /* the map: these writes (last value wins) */
        if (!nr_ref_ok) { nr_mn = 0; nr_ref_ok = 1; }
        for (int k = 0; k < nw; k++) {
            int m = 0;
            while (m < nr_mn && nr_ma[m] != wa[k]) m++;
            if (m == NR_MAPN) { nr_ref_ok = 0; nr_mn = 0; break; }
            if (m == nr_mn) { nr_ma[m] = wa[k]; nr_mn++; }
            nr_mv[m] = wv[k];
        }
        nr_st[19]++;
    }
    ff12_np_hook = nr_hook;
    return 1;                                      /* (flushed here: nothing for the caller to do) */
}
static NrBat *nr_bat(uint32_t prim, const uint32_t *hdr, uint64_t tex0, int need)
{
    for (int b = 0; b < nrn; b++) {
        NrBat *p = &nrb[b];
        if (p->tex0 == tex0 && p->prim == prim && !memcmp(p->hdr, hdr, 16)) {
            if (p->n + need <= NR_CAP) return p;
            nr_flush(1);
            break;
        }
    }
    if (nrn == NR_NB) nr_flush(2);
    if (nrn == 0) for (int b = 0; b < NR_NB; b++) nrb[b].v = nr_pool + NR_CAP * b;
    NrBat *p = &nrb[nrn++];
    memcpy(p->hdr, hdr, 16); p->tex0 = tex0; p->prim = prim; p->n = 0;
    nr_st[17]++;
    return p;
}

/* ---- the unit's arithmetic (pe11_run's fast forms, registers not kept) */
static inline uint32_t nr_rn(uint32_t r, int n)
{
    for (int k = 0; k < n; k++) r = (((r << 1) ^ ((r >> 4) & 1) ^ ((r >> 22) & 1)) & 0x7FFFFFu) | 0x3F800000u;
    return r;
}
/* RNEXT x n as a jump: the 23-bit LFSR is linear over GF(2), so n steps of a state are the XOR of n steps of its bytes */
static uint32_t nr_j10[3][256], nr_j5[3][256];
static int nr_jok;
static void nr_jinit(void)
{
    for (int b = 0; b < 3; b++)
        for (uint32_t v = 0; v < 256; v++) {
            const uint32_t x = (v << (8 * b)) & 0x7FFFFFu;
            nr_j10[b][v] = nr_rn(x, 10) & 0x7FFFFFu;
            nr_j5[b][v] = nr_rn(x, 5) & 0x7FFFFFu;
        }
    nr_jok = 1;
}
static inline uint32_t nr_jump(const uint32_t (*t)[256], uint32_t r)
{
    return (t[0][r & 255u] ^ t[1][(r >> 8) & 255u] ^ t[2][(r >> 16) & 127u]) | 0x3F800000u;
}
static inline float nr_div(float s, float t)       /* DIV (nv_div on computed operands) */
{
    if ((nv_fb(t) & 0x7FFFFFFFu) == 0) return nv_uf(((nv_fb(s) ^ nv_fb(t)) & 0x80000000u) | 0x7F7FFFFFu);
    return s / t;
}
static inline u32 nr_sg(float x) { return nv_fb(x) >> 31; }
static inline float nr_wrap(float x)               /* 0x1ee (pe11_wrap_f) */
{
    const float tp = nv_uf(0x40C90FDBu);
    const float s1 = x - tp, s2 = 0.0f - x, m26 = x * nv_uf(0x3E22F983u);
    const u32 i26 = nv_ftoi1(nv_fb(m26), 0);
    if (!nr_sg(s1)) { float f = (float)(int32_t)i26; f = f * tp; return x - f; }
    if (nr_sg(s2)) return x;
    const float s3 = x + tp;
    float f = (float)(int32_t)i26;
    f = f - 1.0f;
    if (!nr_sg(s3)) return x + tp;
    f = f * tp;
    return x - f;
}
static inline void nr_sincos(float x, float *p0, float *p1)   /* 0x169 (pe11_sincos_f): vf25.xy */
{
    const float k3h = nv_uf(0x4096CBE4u), tp = nv_uf(0x40C90FDBu), hp = nv_uf(0x3FC90FDBu);
    const float c0 = 0.0f + hp, c2 = 0.0f + k3h;
    if (nr_sg(x - k3h) == 0) x = x - tp;
    const u32 m176 = nr_sg(x - 0.0f), m177 = nr_sg(x - c0), m179 = nr_sg(x - c2);
    float a27[2] = {0.0f + x, 0.0f + x};
    const float a28 = 0.0f + c0, a290 = x - c0;
    if (m176) a27[1] = a27[1] + c0;
    else {
        const float a291 = a27[1] - c2;
        if (m177) a27[1] = a28 - a27[1];
        else {
            a27[0] = c0 - a290;
            if (m179) a27[1] = a28 - x;
            else a27[1] = 0.0f + a291;
        }
    }
    float out[2];
    for (int l = 0; l < 2; l++) {
        const float p29 = a27[l] * a27[l];
        float ac = a27[l] * 1.0f;
        float p25 = p29 * a27[l];
        float p28 = p25 * p29;
        ac = ac + p25 * nv_uf(0xBE2AAAA4u);
        p25 = p28 * p29;
        ac = ac + p28 * nv_uf(0x3C08873Eu);
        p28 = p25 * p29;
        ac = ac + p25 * nv_uf(0xB94FB21Fu);
        out[l] = ac + p28 * nv_uf(0x362E9C14u);
    }
    *p0 = out[0]; *p1 = out[1];
}
/* 0x1a1 (pe11_key): the frame from the key table. x y z = vf25 (x = 4.x + 3.w (R - 1), y = vf3.y, z = vf3.z) */
static inline u32 nr_key(uint8_t *d, float x, float y, float z, u32 k8, u32 k9, u32 k10)
{
    if (k9 == 1) return 0;
    if (!nr_sg(x - y)) {
        if (k10 != 0) {
            if (k8 == 0) return (k9 - 1) & 0xFFFFu;
            return nv_ilw(d, (0xd2u + k8 - 1u) & 0xFFFFu, 0);
        }
        float f = 0.0f + nr_div(x, y);
        f = (float)(int32_t)nv_ftoi1(nv_fb(f), 0);
        f = f * y;
        x = x - f;
    }
    if (k8 == 0) {
        const float q = 0.0f + nr_div(x, z);
        return nv_ftoi1(nv_fb(q), 0) & 0xFFFFu;
    }
    u32 a = 0xd2, r = nv_ftoi1(nv_fb(x), 0) & 0xFFFFu;
    do {
        const u32 c = nv_ilw(d, a, 1);
        r = (r - c) & 0xFFFFu;
        a = (a + 1) & 0xFFFFu;
    } while ((int16_t)r >= 0);
    return nv_ilw(d, (a - 1) & 0xFFFFu, 0);
}

/* ---- host check (--nrot 8): the native sprites as the translation writes them, compared with its kicks */
#ifndef HLE_VITA
#define NRC_MAX 2048
static u32 *nrc_img;                               /* (40 words a sprite) */
static int nrc_n, nrc_at;
static uint8_t *nrc_d;
static uint64_t nrc_ok, nrc_bad, nrc_cnt_bad, nrc_calls;
static u32 *nrc_tr;                                /* (--nrot 8 + 256: the translation's sprites, compared at the call's end) */
static int nrc_trn;
static uint64_t nrd_spr, nrd_diff, nrd_hist[6], nrd_cullcalls, nrd_other;
static int nrd_max[3];
static void nrc_kick(uint32_t qw)
{
    const u32 *t0 = nv_m(nrc_d, qw), *t1 = nv_m(nrc_d, qw + 2);
    const u32 n = t1[0] & 0x7FFFu;
    (void)t0;
    if (ff12_nrot & 256) {
        for (u32 i = 0; i < n; i++) {
            if (nrc_trn >= NRC_MAX) { nrc_cnt_bad++; return; }
            u32 *e = nrc_tr + 40 * nrc_trn++;
            for (u32 k = 0; k < 10; k++) memcpy(e + 4 * k, nv_m(nrc_d, qw + 3 + 10 * i + k), 16);
        }
        return;
    }
    for (u32 i = 0; i < n; i++) {
        const u32 *s = nv_m(nrc_d, qw + 3 + 10 * i);
        if (nrc_at >= nrc_n) { nrc_cnt_bad++; return; }
        const u32 *e = nrc_img + 40 * nrc_at++;
        int bad = 0;
        for (u32 k = 0; k < 10 && !bad; k++) if (memcmp(nv_m(nrc_d, qw + 3 + 10 * i + k), e + 4 * k, 16)) bad = 1 + (int)k;
        if (bad) {
            if (++nrc_bad <= 12) {
                const u32 k = (u32)bad - 1;
                const u32 *g = nv_m(nrc_d, qw + 3 + 10 * i + k);
                LOG("NRCHK f%llu sprite %d qw +%u: translation %08x %08x %08x %08x native %08x %08x %08x %08x\n", (unsigned long long)hle_frame,
                    nrc_at - 1, k, g[0], g[1], g[2], g[3], e[4 * k], e[4 * k + 1], e[4 * k + 2], e[4 * k + 3]);
            }
        } else nrc_ok++;
        (void)s;
    }
}
static void nrd_end(void)                          /* (--nrot 8 + 256: the call's native sprites against the translation's) */
{
    if (nrc_trn != nrc_n) { nrd_cullcalls++; return; }
    static const int ax[4] = {3, 5, 7, 9};
    for (int i = 0; i < nrc_n; i++) {
        const u32 *a = nrc_tr + 40 * i, *b = nrc_img + 40 * i;
        int m = 0, oth = 0;
        for (int k = 0; k < 10; k++) {
            int isx = 0;
            for (int j = 0; j < 4; j++) if (ax[j] == k) isx = 1;
            if (!isx) { if (memcmp(a + 4 * k, b + 4 * k, 16)) oth = 1; continue; }
            for (int l = 0; l < 3; l++) {
                const int32_t d = l < 2 ? (int32_t)(a[4 * k + l] & 0xFFFFu) - (int32_t)(b[4 * k + l] & 0xFFFFu)
                                        : (int32_t)(a[4 * k + 2] >> 4) - (int32_t)(b[4 * k + 2] >> 4);
                const int ad = d < 0 ? -d : d;
                if (ad > nrd_max[l]) nrd_max[l] = ad;
                if (l < 2 && ad > m) m = ad;
            }
            if (a[4 * k + 3] != b[4 * k + 3]) oth = 1;
        }
        nrd_spr++;
        if (m) nrd_diff++;
        nrd_hist[m == 0 ? 0 : m == 1 ? 1 : m <= 3 ? 2 : m <= 7 ? 3 : m <= 15 ? 4 : 5]++;
        if (oth) nrd_other++;
    }
}
#endif

/* 1 = the call taken (natively, batched); 0 = run the translation (pending batches flushed first) */
int ff12_nrot_call(R5900Ctx *c, uint32_t addr, uint8_t *d)
{
    if (addr != 0) { nr_flush(3); return 0; }
    if (!nr_pool) {
        nr_pool = malloc(sizeof(VtxN) * NR_CAP * NR_NB);
        if (!nr_pool) { ff12_nrot = 0; return 0; }
        memset(&nr_u, 0, sizeof nr_u);
        nr_u.m[0] = nr_u.m[5] = nr_u.m[10] = nr_u.m[15] = 1.0f;
        nr_u.cs[0] = nr_u.cs[1] = nr_u.cs[2] = nr_u.cs[3] = 1.0f;
        nr_u.par[0] = 255.0f;
        nr_jinit();
        LOG("NROT: --nrot %d: unit e1149e2d's rotated sprites as batched native triangles\n", ff12_nrot);
    }
    /* the shape: header [A+D tag NLOOP 1][one A+D write], strip tag PRE, NREG 10, regs TEX0 ST RGBAQ XYZF2 (ST XYZF2) x3, no fog,
       ADC on the first two vertices */
    const u32 *h0 = nv_m(d, 21), *h1 = nv_m(d, 22), *h2 = nv_m(d, 23);
    const u32 prim = (h2[1] >> 15) & 0x7FFu, adcw = nv_m(d, 1)[3];
    if ((h0[0] & 0xFFFFu) != 1u || (h0[1] >> 26) != 0x4u || (h0[1] & 0x4000u) || (h0[2] & 0xFu) != 0xEu ||
        (h2[1] >> 26) != 0x28u /* NREG 10, FLG 0 */ || !(h2[1] & 0x4000u) || h2[2] != 0x42424126u || (h2[3] & 0xFFu) != 0x42u ||
        (prim & 7u) != 4u || (prim & 0x20u) || !(adcw & 0x8000u) || (h1[2] & 0xFFu) == 0x00u || (h1[2] & 0xFFu) > 0x63u) {
        nr_st[3]++;
        { static int nl; if (nl < 8) { nl++; LOG("NROT f%llu shape refused: 21 %08x %08x %08x 22 .. %08x 23 %08x %08x %08x 1.w %08x\n", (unsigned long long)hle_frame,
              h0[0], h0[1], h0[2], h1[2], h2[1], h2[2], h2[3], adcw); } }
        nr_flush(3);
        return 0;
    }
    const int chk =
#ifndef HLE_VITA
        (ff12_nrot & 8) != 0;
#else
        0;
#endif
    /* ---- per call (0x000 .. 0x03a) */
    int16_t cnt = (int16_t)(nv_m(d, 0)[0] & 0xFFFFu);
    const u32 *m2 = nv_m(d, 2), *m3 = nv_m(d, 3), *m4 = nv_m(d, 4), *m5 = nv_m(d, 5), *m6 = nv_m(d, 6), *m8 = nv_m(d, 8);
    const u32 *m9 = nv_m(d, 9), *m10 = nv_m(d, 10), *m11 = nv_m(d, 11);
    const float c1x = nv_c(m2[0]) * nv_c(m4[3]);
    const float a1 = c1x * c1x;
    const float v22[3] = {nv_c(m11[0]) * a1, (nv_c(m11[1]) - nv_c(m11[3])) * a1, nv_c(m11[2]) * a1};
    u32 r = 0x3F800000u | (nv_m(d, 1)[0] & 0x7FFFFFu);
    float v3y = 0.0f + nv_c(m4[1]);
    const float v3z = nv_c(m4[2]);
    if (nv_ilw(d, 7, 0) == 0) v3y = 0.0f + nv_c(m4[2]) * (float)(int32_t)nv_m(d, 7)[1];
    const u32 m1y = nv_ilw(d, 1, 1), k8 = nv_ilw(d, 7, 0), k9 = nv_ilw(d, 7, 1), k10 = nv_ilw(d, 0, 1);
    const float c9[4] = {nv_c(m9[0]), nv_c(m9[1]), nv_c(m9[2]), nv_c(m9[3])};
    const float c2y = nv_c(m2[1]), c2z = nv_c(m2[2]), c10x = nv_c(m10[0]), c10y = nv_c(m10[1]);
    const float c5x = nv_c(m5[0]), c5y = nv_c(m5[1]), c5z = nv_c(m5[2]), c5w = nv_c(m5[3]);
    const float c3w = nv_c(m3[3]), c4x = nv_c(m4[0]);
    const float c6[3] = {nv_c(m8[0]), nv_c(m8[1]), nv_c(m8[2])};
    float M[4][4], P[4][4];
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) { M[j][l] = nv_c(nv_m(d, 13u + (u32)j)[l]); P[j][l] = nv_c(nv_m(d, 17u + (u32)j)[l]); }
    /* --nrot 256 (lean form): Q = the centre's matrix (P M: row i the x / y / z / 1 coefficients of the four outputs);
       billboard: P's z and w outputs take nothing from the offsets' x y */
    float Q[4][4];
    int lean = (ff12_nrot & 256) != 0, bill = 0;
    if (lean) {
        for (int l = 0; l < 4; l++) {
            for (int i = 0; i < 3; i++) Q[i][l] = M[i][0] * P[0][l] + M[i][1] * P[1][l] + M[i][2] * P[2][l];
            Q[3][l] = M[3][0] * P[0][l] + M[3][1] * P[1][l] + M[3][2] * P[2][l] + P[3][l];
        }
        bill = ((nv_fb(P[0][2]) | nv_fb(P[0][3]) | nv_fb(P[1][2]) | nv_fb(P[1][3])) & 0x7FFFFFFFu) == 0;
        nr_st[25 + bill]++;
    }
    const int32_t c6b[3] = {(int32_t)nv_fb(c6[0]), (int32_t)nv_fb(c6[1]), (int32_t)nv_fb(c6[2])};
    const int vps = (ff12_nrot & 2048) ? 4 : 6;    /* (vertices a sprite) */
    uint8_t col[4];
    u32 colw[4];
    for (int l = 0; l < 4; l++) {                  /* RGBAQ: FTOI0(max(min(itof(6), 8.w), 0)) */
        const u32 f5 = nv_fb((float)(int32_t)m6[l]);
        colw[l] = nv_ftoi1(vu0_max(vu0_mini(f5, m8[3]), 0u), 0);
        col[l] = (uint8_t)colw[l];
    }
    /* frame-sampling (a TEX0 of PSM CT32 / CT24 / CT16): drawn alone, in order (unless --nrot 16) */
    int strict = (ff12_nrot & 4) != 0;
#ifndef HLE_VITA
    if (chk) {
        if (!nrc_img) nrc_img = malloc(sizeof(u32) * 40 * NRC_MAX);
        if (!nrc_tr) nrc_tr = malloc(sizeof(u32) * 40 * NRC_MAX);
        nrc_n = nrc_at = nrc_trn = 0;
    }
#endif
    int ns = 0, ncull = 0, nkeys = 0;
    uint64_t last_tex = 0;
    NrBat *p = NULL;
    int opened = 0;
    while (cnt > 0) {
        cnt--;
        /* 0x03f .. 0x092 (pe11_dir) */
        const u32 rx = nr_jump(nr_j10, r), ry = nr_jump(nr_j10, rx), rz = nr_jump(nr_j10, ry);
        float d24[3] = {nv_uf(rx) - c9[0], nv_uf(ry) - c9[1], nv_uf(rz) - c9[2]};
        if (m1y & 4) d24[1] = 0.0f + 0.0f;
        if (m1y & 2) d24[1] = nv_uf(nv_fb(d24[1]) & 0x7FFFFFFFu);
        float aw = 1.0f * (d24[0] * d24[0]);
        aw = aw + 1.0f * (d24[1] * d24[1]);
        const float w25 = aw + 1.0f * (d24[2] * d24[2]);
        const float x25 = 0.0f + __builtin_sqrtf(nv_uf(nv_fb(w25) & 0x7FFFFFFFu));
        const float qd = nr_div(1.0f, x25);
        float v23[3], v24[3];
        for (int l = 0; l < 3; l++) v23[l] = d24[l] * qd;
        const u32 r27 = nr_jump(nr_j5, rz);
        const float z26 = c2z * (nv_uf(r27) - 1.0f);
        const float y26 = c2y + z26;
        for (int l = 0; l < 3; l++) v24[l] = v23[l] * y26;
        const u32 r26 = nr_jump(nr_j5, r27);
        const float x25b = c10x + c10y * (nv_uf(r26) - 1.0f);
        for (int l = 0; l < 3; l++) {
            v23[l] = v23[l] * x25b;
            v23[l] = v23[l] * c9[3];
            const float v25 = v23[l] * c1x;
            v24[l] = v24[l] + v25;
            v24[l] = v24[l] + v22[l];
        }
        const u32 r26b = nr_rn(r26, 1);
        const float ang = c5x + c5y * (nv_uf(r26b) - 1.0f);
        /* 0x093 .. 0x0ab: the angle, (cos, sin), the key */
        float p0, p1;
        nr_sincos(nr_wrap(ang), &p0, &p1);
        const u32 r25 = nr_jump(nr_j5, r26b);
        const float kx = c4x + c3w * (nv_uf(r25) - 1.0f);
        const u32 fr = nr_key(d, kx, 0.0f + v3y, 0.0f + v3z, k8, k9, k10);
        const u32 fq = (fr * 5u) & 0xFFFFu;
        /* 0x0ac .. 0x11e (pe11_corners) */
        const float f260 = 0.0f + (0.0f + p1), f261 = 0.0f + (0.0f + p0);
        const float f270 = 0.0f + ((0.0f + p0) * -1.0f), f271 = 0.0f + (0.0f + p1);
        r = nr_rn(r25, 1);
        const float f262 = c5z + c5w * (nv_uf(r) - 1.0f);
        u32 R[4][3];
        int out = 0;
        if (lean) {                                /* (--nrot 256: the centre, two offset columns, one 1/w) */
            const float b0 = v24[0], b1 = v24[1], b2 = v24[2];
            float c4[4];
            for (int l = 0; l < 4; l++) c4[l] = Q[0][l] * b0 + Q[1][l] * b1 + Q[2][l] * b2 + Q[3][l];
            const float ka = f262 * p1, kb = f262 * p0;   /* (A = ka P0 + kb P1, B = ka P1 - kb P0) */
            if (bill) {
                const float q = nr_div(1.0f, c4[3]);
                const float z = c4[2] * q;
                const int32_t zb = (int32_t)nv_fb(z);
                if (zb <= 0 || zb >= c6b[2]) { ncull++; continue; }
                const u32 zi = (u32)(int32_t)(z * 16.0f);
                const float bx = c4[0] * q, by = c4[1] * q, aq = ka * q, bq = kb * q;
                const float Ax = aq * P[0][0] + bq * P[1][0], Ay = aq * P[0][1] + bq * P[1][1];
                const float Bx = aq * P[1][0] - bq * P[0][0], By = aq * P[1][1] - bq * P[0][1];
                for (int k = 0; k < 4; k++) {
                    const u32 *o = nv_m(d, 50u + fq + (u32)k);
                    const float ox = nv_c(o[0]), oy = nv_c(o[1]);
                    const float x = bx + ox * Ax + oy * Bx, y = by + ox * Ay + oy * By;
                    const int32_t xb = (int32_t)nv_fb(x), yb = (int32_t)nv_fb(y);
                    out |= (xb <= 0) | (xb >= c6b[0]) | (yb <= 0) | (yb >= c6b[1]);
                    R[k][0] = (u32)(int32_t)(x * 16.0f); R[k][1] = (u32)(int32_t)(y * 16.0f); R[k][2] = zi;
                }
            } else {
                float A[4], B[4];
                for (int l = 0; l < 4; l++) { A[l] = ka * P[0][l] + kb * P[1][l]; B[l] = ka * P[1][l] - kb * P[0][l]; }
                for (int k = 0; k < 4; k++) {
                    const u32 *o = nv_m(d, 50u + fq + (u32)k);
                    const float ox = nv_c(o[0]), oy = nv_c(o[1]);
                    float t[4];
                    for (int l = 0; l < 4; l++) t[l] = c4[l] + ox * A[l] + oy * B[l];
                    const float q = nr_div(1.0f, t[3]);
                    for (int l = 0; l < 3; l++) {
                        const float x = t[l] * q;
                        const int32_t xb = (int32_t)nv_fb(x);
                        out |= (xb <= 0) | (xb >= c6b[l]);
                        R[k][l] = (u32)(int32_t)(x * 16.0f);
                    }
                }
            }
        }
        float t25[4];
        if (!lean) for (int l = 0; l < 4; l++) {
            float a = M[0][l] * (0.0f + v24[0]);
            a = a + M[1][l] * (0.0f + v24[1]);
            a = a + M[2][l] * (0.0f + v24[2]);
            t25[l] = a + M[3][l];
        }
        for (int k = 0; k < 4 && !out && !lean; k++) {
            const u32 *o = nv_m(d, 50u + fq + (u32)k);
            const float ox = nv_c(o[0]), oy = nv_c(o[1]);
            float rx_ = f260 * ox, ry_ = f261 * ox;
            rx_ = rx_ + f270 * oy;
            ry_ = ry_ + f271 * oy;
            rx_ = rx_ * f262;
            ry_ = ry_ * f262;
            const float cx = rx_ + t25[0], cy = ry_ + t25[1], cz = 0.0f + t25[2];
            float t[4];
            for (int l = 0; l < 4; l++) {
                float a = P[0][l] * cx;
                a = a + P[1][l] * cy;
                a = a + P[2][l] * cz;
                t[l] = a + P[3][l];
            }
            const float q = nr_div(1.0f, t[3]);
            for (int l = 0; l < 3; l++) {
                t[l] = t[l] * q;
                if (!nr_sg(0.0f - t[l]) || !nr_sg(t[l] - c6[l])) out = 1;
                R[k][l] = nv_ftoi1(nv_fb(t[l]), 4);
            }
        }
        if (out) { ncull++; continue; }
        /* 0x120 .. 0x145 (pe11_store): ST from the frame's corners, its TEX0 */
        const u32 ti = nv_ilw(d, 50u + ((fq + 4u) & 0xFFFFu), 0);
        const u32 *T = nv_m(d, 210u + ti);
        const u32 tx0 = nv_fb(0.0f + nv_c(T[2])), tx1 = nv_fb(0.0f + nv_c(T[3]));
        const uint64_t tex0 = (uint64_t)tx0 | (uint64_t)tx1 << 32;
        u32 S[4], Tt[4];
        for (int k = 0; k < 4; k++) {
            const u32 *o = nv_m(d, 50u + fq + (u32)k);
            S[k] = nv_fb(0.0f + nv_c(o[2])); Tt[k] = nv_fb(0.0f + nv_c(o[3]));
        }
#ifndef HLE_VITA
        if (chk && nrc_n < NRC_MAX) {
            u32 *e = nrc_img + 40 * nrc_n++;
            e[0] = tx0; e[1] = tx1; e[2] = T[2]; e[3] = T[3];
            static const int at[4] = {1, 4, 6, 8}, ax[4] = {3, 5, 7, 9};
            for (int k = 0; k < 4; k++) {
                const u32 *o = nv_m(d, 50u + fq + (u32)k);
                u32 *s = e + 4 * at[k];
                s[0] = S[k]; s[1] = Tt[k]; s[2] = 0x3F800000u; s[3] = o[3];
                u32 *x = e + 4 * ax[k];
                x[0] = R[k][0]; x[1] = R[k][1]; x[2] = R[k][2]; x[3] = k < 2 ? adcw : 0x3F800000u;
            }
            memcpy(e + 8, colw, 16);
        }
#endif
        if (!p || tex0 != last_tex) {
            if (!(ff12_nrot & 16) && ((tx0 >> 20) & 63u) <= 2u && !strict) { strict = 1; nr_flush(4); }   /* (CT32 / CT24 / CT16) */
            p = nr_bat(prim, h1, tex0, vps);
            if (opened && tex0 != last_tex) nkeys++;
            opened = 1;
            last_tex = tex0;
        } else if (p->n + vps > NR_CAP) p = nr_bat(prim, h1, tex0, vps);
        VtxN *v = p->v + p->n;
        VtxN q4[4];
        for (int k = 0; k < 4; k++) {
            VtxN *o = &q4[k];
            o->x = (float)(R[k][0] & 0xFFFFu) * (1.0f / 16.0f);
            o->y = (float)(R[k][1] & 0xFFFFu) * (1.0f / 16.0f);
            o->z = (float)((R[k][2] >> 4) & 0xFFFFFFu);
            o->w = 1.0f;
            memcpy(o->c, col, 4);
            o->s = nv_uf(S[k]); o->t = nv_uf(Tt[k]); o->q = 1.0f;
        }
        if (vps == 4) memcpy(v, q4, sizeof q4);     /* (--nrot 2048: the GS side makes the two triangles' indices) */
        else { v[0] = q4[0]; v[1] = q4[1]; v[2] = q4[2]; v[3] = q4[1]; v[4] = q4[2]; v[5] = q4[3]; }
        p->n += vps;
        ns++;
        nr_end_tex0 = tex0; nr_end_ok = 1;
        if (ff12_nrot & 2) {
            int k = 0;
            while (k < nr_ntx && nr_tx[k] != tex0) k++;
            if (k == nr_ntx && nr_ntx < 16) { nr_tx[nr_ntx] = tex0; nr_txn[nr_ntx++] = 0; }
            if (k < nr_ntx) nr_txn[k]++;
        }
    }
    nr_st[0]++; nr_st[4] += (uint64_t)ns; nr_st[5] += (uint64_t)ncull;
    if (nkeys) nr_st[6]++;
    if (strict) nr_st[7]++;
    nr_run_calls++;
    c->vu0.vi[26] = 0x169;                         /* (TPC as the program leaves it) */
#ifndef HLE_VITA
    if (chk) {                                     /* the translation too, its kicks compared and dropped */
        void (*was)(uint32_t) = ff12_vu1_kick_hook;
        nrc_d = d;
        ff12_vu1_kick_hook = nrc_kick;
        c->vu_backedges = 0;
        (void)ff12_vu1_e1149e2d206fe36f(c, addr);
        ff12_vu1_kick_hook = was;
        if (ff12_nrot & 256) nrd_end();
        else if (nrc_at != nrc_n) nrc_cnt_bad++;
        nrc_calls++;
        static uint64_t lf;
        if (hle_frame >= lf + 300) {
            lf = hle_frame;
            LOG("NRCHK f%llu: calls %llu, sprites equal %llu, differing %llu, count mismatches %llu\n", (unsigned long long)hle_frame,
                (unsigned long long)nrc_calls, (unsigned long long)nrc_ok, (unsigned long long)nrc_bad, (unsigned long long)nrc_cnt_bad);
            if (ff12_nrot & 256)
                LOG("NRDRIFT f%llu: sprites %llu, positions differing %llu; max |d| (1/16 px) x %d y %d, z %d; by max xy |d|: 0 %llu, 1 %llu, "
                    "2-3 %llu, 4-7 %llu, 8-15 %llu, 16+ %llu; other words differing %llu; calls with another sprite count (cull) %llu\n",
                    (unsigned long long)hle_frame, (unsigned long long)nrd_spr, (unsigned long long)nrd_diff, nrd_max[0], nrd_max[1], nrd_max[2],
                    (unsigned long long)nrd_hist[0], (unsigned long long)nrd_hist[1], (unsigned long long)nrd_hist[2], (unsigned long long)nrd_hist[3],
                    (unsigned long long)nrd_hist[4], (unsigned long long)nrd_hist[5], (unsigned long long)nrd_other, (unsigned long long)nrd_cullcalls);
        }
    }
#endif
    if (ff12_nrot & 32) { ff12_np_hook = nr_hook; ff12_np_gifok = nr_gifok; if (strict) nr_flush(4); }
    else nr_flush(strict ? 4 : 0);                 /* (default: the call's batch handed on now - a hand-off ends every call's run on the
                                                      device anyway, and NPART's batches keep the shared hook to themselves) */
    if (ff12_nrot & 2) {
        static uint64_t lf;
        if (hle_frame >= lf + 600) {
            lf = hle_frame;
            LOG("NRCEN f%llu: calls %llu (refused %llu), sprites %llu (culled %llu), multi-key calls %llu, alone %llu; flushes by hand-off %llu, "
                "full %llu, keys %llu, refused call %llu, alone %llu (calls in them %llu); items %llu, state packets %llu, batches %llu, "
                "keys opened %llu, closing TEX0 %llu; gif passed %llu, gif refs %llu; TEX0:", (unsigned long long)hle_frame,
                (unsigned long long)nr_st[0], (unsigned long long)nr_st[3], (unsigned long long)nr_st[4], (unsigned long long)nr_st[5],
                (unsigned long long)nr_st[6], (unsigned long long)nr_st[7], (unsigned long long)nr_st[20], (unsigned long long)nr_st[21],
                (unsigned long long)nr_st[22], (unsigned long long)nr_st[23], (unsigned long long)nr_st[24], (unsigned long long)nr_st[16],
                (unsigned long long)nr_st[12], (unsigned long long)nr_st[13], (unsigned long long)nr_st[14], (unsigned long long)nr_st[17],
                (unsigned long long)nr_st[15], (unsigned long long)nr_st[18], (unsigned long long)nr_st[19]);
            for (int k = 0; k < nr_ntx; k++) LOG(" %016llx:%llu", (unsigned long long)nr_tx[k], (unsigned long long)nr_txn[k]);
            LOG("\n");
            if (ff12_nrot & 256) LOG("NRCEN f%llu: --nrot 256 lean calls: billboard (one 1/w a sprite) %llu, general %llu\n", (unsigned long long)hle_frame,
                                     (unsigned long long)nr_st[26], (unsigned long long)nr_st[25]);
        }
    }
    return 1;
}
