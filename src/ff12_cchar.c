/* ff12_cchar.c - option C, stage C4 M1 (--cchar N): the characters' mesh chunks decoded once into a GPU arena and
 * skinned on the GPU. The design, the records and the fallbacks: ff12_cchar.h. This file is the VIF1 side: the chunk's
 * REF noted, the chunk decoded from VU1 memory, the ids and the arena room, the per-pass bound, the B2 records, and
 * the --cchar 2 check against native2's CPU path. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "r5900_rt.h"
#include "ff12_gpu.h"
#include "ff12_cenv.h"
#include "ff12_v1p.h"
#include "ff12_cchar.h"

typedef uint32_t u32;

int ff12_cchar_opt = -1;
int ff12_cchar_mb = 2;
static int c_state = -1;
int ff12_ncut_opt(void);
FF12_HOT int ff12_cchar_mode(void)
{
    if (c_state >= 0) return c_state;
    const char *e = getenv("FF12_CCHAR");
    int m = ff12_cchar_opt >= 0 ? ff12_cchar_opt : e ? atoi(e) : FF12_DEF_CCHAR;
    const char *mb = getenv("FF12_CCHARMB");
    if (mb) ff12_cchar_mb = atoi(mb);
    if (ff12_cchar_mb < 1) ff12_cchar_mb = 1;
    if (ff12_cchar_mb > 32) ff12_cchar_mb = 32;
    c_state = m <= 0 ? 0 : m >= 2 ? 2 : 1;
    if (c_state)
        LOG("CCHAR: --cchar %d: the characters' mesh chunks %s (arena %d MB)\n", c_state,
            c_state == 2 ? "decoded and checked against native2's CPU path (check, nothing changes)"
                         : "decoded once into a GPU arena and skinned on the GPU", ff12_cchar_mb);
    return c_state;
}

/* ------------------------------------------------------------------ VU1 memory as native2 reads it */
static inline u32 *qa(uint8_t *d, u32 qw) { return (u32 *)(d + 16 * (qw & 0x3FF)); }
static inline float uf(u32 u) { float f; memcpy(&f, &u, 4); return f; }
static inline float cf(u32 u) { return uf(vu0_clamp(u)); }
static inline u32 ilw(uint8_t *d, u32 qw, int lane) { return qa(d, qw)[lane] & 0xFFFFu; }

static uint64_t whash(const uint8_t *p, size_t n, uint64_t h)   /* 8 bytes a step */
{
    uint64_t v;
    size_t k = 0;
    for (; k + 8 <= n; k += 8) { memcpy(&v, p + k, 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; }
    for (; k < n; k++) h = (h ^ p[k]) * 0x100000001B3ull;
    return h;
}

/* ------------------------------------------------------------------ counters */
enum { K_CALLS, K_DRAWN, K_PASSES, K_FB_NOKEY, K_FB_CULL, K_FB_B2, K_FB_BAD, K_FB_BONES, K_FB_BOUND, K_DEF, K_RESET,
       K_HIT, K_REFS, K_CAND, K_CAND_MODE, K_CAND_SPLIT, K_FULLCHK, K_FULLBAD, K_CHK_CALLS, K_CHK_PASS, K_CHK_TRI_OK,
       K_CHK_TRI_BAD, K_CHK_TRI_SKIP, K_CHK_V, K_CHK_V_POS, K_CHK_V_NRM, K_CHK_V_COL, K_CHK_V_ST, K_CHK_MISS, K_OUT_PASS, K_OUT_CALL, K_CHK_OUT_OK, K_CHK_OUT_BAD, K_N };
static uint64_t cnt[K_N];
enum { D_COUNTS, D_INDEX, D_SLOT, D_MATS, D_WEIGHT, D_COLOUR, D_NORMAL, D_FLOAT, D_ROOM, D_NOTRI, D_N };
static uint64_t why[D_N];
static const char *const why_name[D_N] = {"counts", "index offsets", "bone slot", "more than 12 matrices", "weights",
                                          "colour", "normal", "position", "room", "no triangle"};

/* ------------------------------------------------------------------ the chunk's REF (ff12_gfx_do) */
extern uint64_t ff12_vu1_stats[8];                 /* ff12_vif1.c: [0] MSCALs, [4] UNPACK vectors */
int ff12_cchar_rp, ff12_cchar_rc;                  /* (ff12_cchar.h: the inline guards of --vif1cut 32) */
#define r_pend ff12_cchar_rp
#define r_cand ff12_cchar_rc
static u32 r_addr, r_qwc;
static uint64_t r_hash, r_full, r_st0;
static u32 r_mask;
static int r_has_full;
static int c_ok;                                   /* the last REF was a chunk and is the key of the next MSCAL */
static u32 c_addr, c_qwc, c_mask;
static uint64_t c_hash, c_full, c_unpk, c_mscal;
static int c_has_full;
static u32 full_turn;
FF12_HOT void ff12_cchar_tag(const uint8_t *tag)
{
    if (c_state <= 0 && ff12_cchar_mode() <= 0) return;
    uint64_t t;
    memcpy(&t, tag, 8);
    r_pend = 0;
    if (((t >> 28) & 7) != 3) return;              /* REF */
    u32 a = (u32)(t >> 32);
    if (a & 0x80000000u) return;                   /* (the scratchpad) */
    r_pend = 1;
    r_addr = a & (HLE_RAM_SIZE - 1) & ~15u;
    r_qwc = (u32)(t & 0xFFFF);
    cnt[K_REFS]++;
}
FF12_HOT void ff12_cchar_data_pre(const uint8_t *data, uint32_t n)
{
    r_cand = 0;
    if (!r_pend) return;
    r_pend = 0;
    if (n != r_qwc || n < 4) { if (n < r_qwc) cnt[K_CAND_SPLIT]++; return; }
    const u32 *w = (const u32 *)data;
    u32 c1 = (w[1] >> 24) & 0x7F;
    if (w[0] != 0x01000104u || (c1 != 0x68 && c1 != 0x6C)) return;   /* STCYCL 4/1, UNPACK V3-32 / V4-32 */
    int mode;
    u32 mask = ff12_vif1_mask(&mode);
    for (int f = 0; f < 16; f++) { u32 s = (mask >> (2 * f)) & 3; if (s == 1 || s == 2) mode = 1; }   /* (ROW / COL) */
    if (mode) { cnt[K_CAND_MODE]++; return; }
    uint64_t h = 0xCBF29CE484222325ull ^ n;
    for (u32 k = 0; k < 16; k++) {                 /* the sample: 16 quadwords spread over the chunk */
        u32 q = (u32)((uint64_t)k * (n - 1) / 15);
        h = whash(data + 16 * (size_t)q, 16, h);
    }
    r_hash = h;
    r_mask = mask;
    r_has_full = (++full_turn & 15) == 0;          /* every 16th chunk hashed whole (a load over a cached one) */
    if (r_has_full) r_full = whash(data, 16 * (size_t)n, 0x9E3779B97F4A7C15ull);
    r_st0 = ff12_vu1_stats[0];
    r_cand = 1;
}
/* --cchar3b: 1 if ff12_cchar_data_pre would read the VIF state for these data (a candidate chunk: it must see the
   commands before it run); 0: it only drops the pending REF */
FF12_HOT int ff12_cchar_data_wants(const uint8_t *data, uint32_t n)
{
    if (!r_pend || n != r_qwc || n < 4) return 0;
    const u32 *w = (const u32 *)data;
    u32 c1 = (w[1] >> 24) & 0x7F;
    return w[0] == 0x01000104u && (c1 == 0x68 || c1 == 0x6C);
}
FF12_HOT void ff12_cchar_data_post(void)
{
    if (!r_cand) return;
    r_cand = 0;
    if (ff12_vu1_stats[0] != r_st0) { c_ok = 0; return; }   /* (a program started inside it) */
    c_ok = 1;
    c_addr = r_addr; c_qwc = r_qwc; c_hash = r_hash; c_mask = r_mask; c_full = r_full; c_has_full = r_has_full;
    c_unpk = ff12_vu1_stats[4];
    c_mscal = ff12_vu1_stats[0];
    cnt[K_CAND]++;
}

/* ------------------------------------------------------------------ the chunks */
typedef struct {
    u32 addr, qwc, id, voff, nv, ni, ne;
    uint64_t key, full;
    uint8_t st, bones, nmat, has_full;             /* st: 0 empty, 1 defined, 2 not taken */
    float ext[4];
    float bc[BE_CHAR_MAXMAT][3], be[BE_CHAR_MAXMAT][3];   /* per slot: the model-space box (centre, half extent) */
    uint8_t bused[BE_CHAR_MAXMAT];
    uint16_t *corner;                              /* --cchar 2: strip entry -> vertex; the vertices; the triangles */
    VtxC *v;
    uint16_t *tri;
} CEnt;
#define CN 8192
static CEnt ct[CN];
static u32 g_next_id, g_next_v, g_cap_v;
static int g_any;
static void to_gs(const void *rec, uint32_t nb)
{
    extern int ff12_gs_fwd;
    if (ff12_gs_fwd && ff12_gsq_cenv) ff12_gsq_cenv(rec, nb);
    else ff12_gpu_cenv_rec(rec);
}
static void ent_free(CEnt *e) { free(e->corner); free(e->v); free(e->tri); }
static void g_reset(void)
{
    extern int ff12_b2_live;
    void ff12_b2_sync(void);
    if (ff12_b2_live) ff12_b2_sync();              /* (a queued kind-4 batch names ids the reset drops) */
    for (u32 k = 0; k < CN; k++) ent_free(&ct[k]);
    memset(ct, 0, sizeof ct);
    g_next_id = g_next_v = 0;
    g_any = 0;
    CcGsDef r;
    memset(&r, 0, sizeof r);
    r.kind = CR_CRESET;
    to_gs(&r, sizeof r);
    cnt[K_RESET]++;
}
static CEnt *c_find(uint64_t key, u32 addr, u32 qwc, CEnt **fr)
{
    *fr = NULL;
    for (u32 k = 0, s = (u32)(key >> 40) & (CN - 1); k < CN; k++, s = (s + 1) & (CN - 1)) {
        CEnt *e = &ct[s];
        if (!e->st) { *fr = e; return NULL; }
        if (e->key == key && e->addr == addr && e->qwc == qwc) return e;
    }
    return NULL;
}

/* the chunk in VU1 memory (75 / 76: its tables, as the setup and skinning read them), decoded: 0 = not taken (why) */
#define MAXE 1024
static VtxC d_v[MAXE];
static uint16_t d_tri[3 * MAXE], d_corner[MAXE];
static u32 d_nv, d_ni;
static uint16_t uw_key_j[2048], uw_key_c[2048], uw_key_u[2048], uw_id[2048];
static uint8_t uw_on[2048];
static int decode(uint8_t *d, int bones, CEnt *e)
{
    u32 n = ilw(d, 76, 0), nc = ilw(d, 76, 1), nu = ilw(d, 76, 2), ne = ilw(d, 76, 3);
    u32 in = ilw(d, 75, 0), cb = ilw(d, 75, 1), ub = ilw(d, 75, 2), ib = ilw(d, 75, 3);
    if (!n || n > 256 || ne < 3 || ne > MAXE) return D_COUNTS;
    u32 ncv = nc ? (nc + 3) & ~3u : 4, nuv = nu ? nu : 1;   /* the entries setup converts (its loops run once at least) */
    float bmin[BE_CHAR_MAXMAT][3], bmax[BE_CHAR_MAXMAT][3];
    for (int k = 0; k < BE_CHAR_MAXMAT; k++)
        for (int l = 0; l < 3; l++) { bmin[k][l] = 1e30f; bmax[k][l] = -1e30f; }
    memset(e->bused, 0, sizeof e->bused);
    memset(uw_on, 0, sizeof uw_on);
    d_nv = d_ni = 0;
    int nmat = 0;
    float ext[4] = {1e30f, -1e30f, 1e30f, -1e30f};
    for (u32 v = 0; v < ne; v++) {
        const u32 *x = qa(d, ib + v);
        u32 px = x[0] & 0xFFFF, cy = x[1] & 0xFFFF, uz = x[2] & 0xFFFF;
        if ((px & 1) || (px >> 1) >= n || cy >= ncv || uz >= nuv) return D_INDEX;
        u32 j = px >> 1;
        u32 h = (j * 0x9E3779B1u ^ cy * 0x85EBCA77u ^ uz * 0xC2B2AE3Du) & 2047, id = 0xFFFF;
        for (u32 k = 0; k < 2048; k++, h = (h + 1) & 2047) {
            if (!uw_on[h]) break;
            if (uw_key_j[h] == j && uw_key_c[h] == cy && uw_key_u[h] == uz) { id = uw_id[h]; break; }
        }
        if (id == 0xFFFF) {                        /* a new vertex */
            const u32 *P = qa(d, in + 4 * j), *N = qa(d, in + 4 * j + 1), *S = qa(d, in + 4 * j + 2), *W = qa(d, in + 4 * j + 3);
            const u32 *C = qa(d, cb + cy), *U = qa(d, ub + uz);
            VtxC *o = &d_v[d_nv];
            memset(o, 0, sizeof *o);
            float p[3] = {cf(P[0]), cf(P[1]), cf(P[2])};
            for (int l = 0; l < 3; l++) if (!(fabsf(p[l]) < 1e7f)) return D_FLOAT;
            o->x = p[0]; o->y = p[1]; o->z = p[2];
            int32_t nn[3] = {(int32_t)N[0], (int32_t)N[1], (int32_t)N[2]};
            for (int l = 0; l < 3; l++) if (nn[l] < -32768 || nn[l] > 32767) return D_NORMAL;
            o->nx = (int16_t)nn[0]; o->ny = (int16_t)nn[1]; o->nz = (int16_t)nn[2];
            for (int l = 0; l < 4; l++) { if (C[l] > 255) return D_COLOUR; o->c[l] = (uint8_t)C[l]; }
            o->s = uf(vu0_itof(U[0], 12));
            o->t = uf(vu0_itof(U[1], 12));
            u32 sl[4] = {0, 0, 0, 0};
            float wsum = 0.0f;
            for (int l = 0; l < bones; l++) {
                u32 off = S[l] & 0xFFFF;
#ifndef HLE_VITA
                if (!(off & 3) && (off >> 2) >= BE_CHAR_MAXMAT) { static unsigned mx[2]; unsigned m = (off >> 2) + 1; if (m > mx[bones == 4]) { mx[bones == 4] = m; LOG("NCUTDBG decode: %s-matrix chunk needs %u palette matrices\n", bones == 4 ? "four" : "1-3", m); } }
#endif
                if (off & 3 || (off >> 2) >= BE_CHAR_MAXMAT) return (off >> 2) >= BE_CHAR_MAXMAT && !(off & 3) ? D_MATS : D_SLOT;
                sl[l] = off >> 2;
                if (bones > 1) {
                    float w = cf(W[l]);
                    if (!(w >= 0.0f) || w > 1.0f) return D_WEIGHT;
                    if (l < 3) o->w[l] = w;   /* (--ncut 2, 4 matrices: the 4th is 1 - the others in the shader) */
                    wsum += w;
                }
            }
            if (bones > 1 && !(fabsf(wsum - 1.0f) <= 1e-5f)) return D_WEIGHT;   /* (the bound needs a convex combination) */
            if (bones == 1) { o->w[0] = 1.0f; sl[1] = sl[2] = sl[0]; }
            else if (bones == 2) sl[2] = sl[0];
            for (int l = 0; l < 4; l++) o->bi[l] = (uint8_t)sl[l];
            for (int l = 0; l < bones; l++) {
                u32 k = sl[l];
                if ((int)k + 1 > nmat) nmat = (int)k + 1;
                e->bused[k] = 1;
                for (int q = 0; q < 3; q++) {
                    if (p[q] < bmin[k][q]) bmin[k][q] = p[q];
                    if (p[q] > bmax[k][q]) bmax[k][q] = p[q];
                }
            }
            if (o->s < ext[0]) ext[0] = o->s;
            if (o->s > ext[1]) ext[1] = o->s;
            if (o->t < ext[2]) ext[2] = o->t;
            if (o->t > ext[3]) ext[3] = o->t;
            id = d_nv++;
            uw_on[h] = 1; uw_key_j[h] = (uint16_t)j; uw_key_c[h] = (uint16_t)cy; uw_key_u[h] = (uint16_t)uz; uw_id[h] = (uint16_t)id;
        }
        d_corner[v] = (uint16_t)id;
        if (v >= 2 && !(x[3] & 0x8000u)) {         /* the triangle ending here (the index table's strip starts) */
            d_tri[d_ni] = d_corner[v - 2]; d_tri[d_ni + 1] = d_corner[v - 1]; d_tri[d_ni + 2] = (uint16_t)id;
            d_ni += 3;
        }
    }
    if (!d_ni) return D_NOTRI;
    if (nmat <= 0) return D_SLOT;
    if (nmat > 8 && !(ff12_ncut_opt() & 2)) return D_MATS;   /* (9-12 palette matrices: --ncut 2) */
    e->nmat = (uint8_t)nmat;
    e->ne = ne;
    memcpy(e->ext, ext, sizeof ext);
    for (int k = 0; k < nmat; k++)
        for (int q = 0; q < 3; q++) {
            if (!e->bused[k]) { e->bc[k][q] = e->be[k][q] = 0.0f; continue; }
            e->bc[k][q] = 0.5f * (bmin[k][q] + bmax[k][q]);
            e->be[k][q] = 0.5f * (bmax[k][q] - bmin[k][q]) * 1.0001f + 1e-4f;   /* (rounding of the centre form) */
        }
    return -1;
}

/* the chunk at the key as an entry: decoded and defined the first time; NULL: not taken (counted) */
static CEnt *c_get(uint8_t *d, int bones, uint64_t key)
{
    CEnt *fr;
    CEnt *e = c_find(key, c_addr, c_qwc, &fr);
    if (e) {
        if (c_has_full) {                          /* the sampled whole hash: a write under an equal sample */
            cnt[K_FULLCHK]++;
            if (!e->has_full) { e->full = c_full; e->has_full = 1; }
            else if (e->full != c_full) {
                static unsigned nl;
                cnt[K_FULLBAD]++;
                if (nl++ < 20) LOG("CCHAR f%llu: chunk %08x (%u quadwords, id %u) changed under its sample: every id dropped\n",
                                   (unsigned long long)hle_frame, c_addr, c_qwc, e->id);
                g_reset();
                e = c_find(key, c_addr, c_qwc, &fr);
            }
        }
        if (e) {
            if (e->st == 2) { cnt[K_FB_BAD]++; return NULL; }
            cnt[K_HIT]++;
            return e;
        }
    }
    if (!fr) { g_reset(); c_find(key, c_addr, c_qwc, &fr); if (!fr) return NULL; }
    CEnt n;
    memset(&n, 0, sizeof n);
    n.addr = c_addr; n.qwc = c_qwc; n.key = key; n.bones = (uint8_t)bones;
    if (c_has_full) { n.full = c_full; n.has_full = 1; }
    int w = decode(d, bones, &n);
    if (w < 0) {
        if (!g_cap_v) g_cap_v = (u32)((size_t)ff12_cchar_mb * (1u << 20) / sizeof(VtxC));
        if (d_nv > g_cap_v) w = D_ROOM;
    }
    if (w >= 0) {
        why[w]++;
        n.st = 2;
        *fr = n;
        g_any = 1;
        cnt[K_FB_BAD]++;
        return NULL;
    }
    if (g_next_id >= CCHAR_MAX_ID || g_next_v + d_nv > g_cap_v) {
        g_reset();
        c_find(key, c_addr, c_qwc, &fr);
        if (!fr) return NULL;
    }
    n.st = 1;
    n.id = g_next_id++;
    n.voff = g_next_v;
    n.nv = d_nv;
    n.ni = d_ni;
    g_next_v += d_nv;
    if (c_state == 2) {                            /* (the check keeps the decode) */
        n.corner = malloc(n.ne * 2u);
        n.v = malloc(d_nv * sizeof(VtxC));
        n.tri = malloc(d_ni * 2u);
        if (n.corner) memcpy(n.corner, d_corner, n.ne * 2u);
        if (n.v) memcpy(n.v, d_v, d_nv * sizeof(VtxC));
        if (n.tri) memcpy(n.tri, d_tri, d_ni * 2u);
    }
    *fr = n;
    g_any = 1;
    static uint8_t *buf;
    static size_t cap;
    uint32_t nb = cc_def_bytes(d_nv, d_ni);
    if (nb > cap) { free(buf); cap = nb + 4096; buf = malloc(cap); if (!buf) abort(); }
    CcGsDef *r = (CcGsDef *)buf;
    memset(r, 0, sizeof *r);
    r->kind = CR_CDEF; r->id = n.id; r->voff = n.voff; r->nv = d_nv; r->ni = d_ni;
    uint8_t *o = (uint8_t *)(r + 1);
    memcpy(o, d_v, d_nv * sizeof(VtxC)); o += d_nv * sizeof(VtxC);
    memcpy(o, d_tri, d_ni * 2u); o += d_ni * 2u;
    memset(o, 0, (size_t)(buf + nb - o));
    to_gs(r, nb);
    cnt[K_DEF]++;
    return fr;
}

/* the pass's bound (pal: the slots' matrices, xs: the x scale, zoff: the depth offset): 1 = no vertex of the chunk can
   be outside the screen box or at w <= 0. For a linear test f(clip) > 0 and the slot's matrix C: f(T (C (xs x, y, z,
   1))_xyz) is linear in the model position, so its minimum over the slot's box is the centre's value minus the
   absolute coefficients times the half extents; a vertex of 2 / 3 matrices is a convex combination of its matrices'
   results (checked at decode), so f is at least the smallest of its slots' minima */
/* --ncut 1: the pass's vertices all dropped by native2 (each at w <= 0 or outside the box (0, mem 28) in x, y or z by
   the same test): for one of the 7 planes, the largest value over the chunk is below 0 with the rounding allowance -
   a vertex at w > 0 fails that plane's strict test (x / w <= 0, x / w >= box, ...), one at w <= 0 is behind. The
   largest value of a linear form over a slot's box is the centre's value plus the absolute coefficients times the half
   extents; a vertex of 2 / 3 matrices is a convex combination of its slots' results (checked at decode). 1 = all out */
int ff12_ncut_o = -1;
void ff12_ncut_dbg_counts(uint64_t *calls, uint64_t *out, uint64_t *drawn);
int ff12_ncut_opt(void)
{
    if (ff12_ncut_o < 0) { const char *e = getenv("FF12_NCUT"); ff12_ncut_o = e ? atoi(e) : FF12_DEF_NCUT; }
    return ff12_ncut_o;
}
static int out_all(float T[4][4], const float box[3], const CEnt *e, const float *pal, float xs, float zoff)
{
    static const float A[7][4] = {{1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0}, {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}};
    const float aw[7] = {0.0f, box[0], 0.0f, box[1], 0.0f, box[2], 0.0f};
    for (int t = 0; t < 7; t++) {
        float a[4] = {A[t][0], A[t][1], A[t][2], A[t][3] + aw[t] + A[t][2] * zoff};
        float h[4];
        for (int j = 0; j < 4; j++) h[j] = a[0] * T[j][0] + a[1] * T[j][1] + a[2] * T[j][2] + a[3] * T[j][3];
        int all = 1;
        for (int k = 0; k < e->nmat && all; k++) {
            if (!e->bused[k]) continue;
            const float *C = pal + 16 * k;
            float g[4];
            for (int i = 0; i < 4; i++) g[i] = h[0] * C[4 * i] + h[1] * C[4 * i + 1] + h[2] * C[4 * i + 2];
            g[3] += h[3];
            float cx = e->bc[k][0] * xs;
            float ab = fabsf(g[0]) * e->be[k][0] + fabsf(g[1]) * e->be[k][1] + fabsf(g[2]) * e->be[k][2];
            float v = g[0] * cx + g[1] * e->bc[k][1] + g[2] * e->bc[k][2] + g[3] + ab;   /* (the largest) */
            float err = 1e-5f * (fabsf(g[0] * cx) + fabsf(g[1] * e->bc[k][1]) + fabsf(g[2] * e->bc[k][2]) + fabsf(g[3]) + ab +
                                 fabsf(h[0]) + fabsf(h[1]) + fabsf(h[2]) + fabsf(h[3]));
            if (!(v < -err)) all = 0;
        }
        if (all) return 1;
    }
    return 0;
}
uint64_t ff12_ncut_bfail[8];
static int bound(uint8_t *d, const CEnt *e, const float *pal, float xs, float zoff)
{
    float T[4][4], box[3];
    for (int i = 0; i < 4; i++) for (int l = 0; l < 4; l++) T[i][l] = cf(qa(d, 57 + (u32)i)[l]);
    for (int l = 0; l < 3; l++) box[l] = cf(qa(d, 28)[l]);
    const float m = 0.5f, mz = 0.5f, wmin = 1e-6f;   /* (plus the rounding allowance below) */
    /* the tests on (x, y, z + zoff w, w): a . (x, y, z', w) > c */
    static const float A[7][4] = {{1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0}, {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}};
    float aw[7] = {-m, box[0] - m, -m, box[1] - m, -mz, box[2] - mz, 0.0f};
    float cmin[7] = {0, 0, 0, 0, 0, 0, wmin};
    for (int t = 0; t < 7; t++) {
        float a[4] = {A[t][0], A[t][1], A[t][2], A[t][3] + aw[t] + A[t][2] * zoff};
        float h[4];
        for (int j = 0; j < 4; j++) h[j] = a[0] * T[j][0] + a[1] * T[j][1] + a[2] * T[j][2] + a[3] * T[j][3];
        for (int k = 0; k < e->nmat; k++) {
            if (!e->bused[k]) continue;
            const float *C = pal + 16 * k;         /* columns C0..C3 (x y z w each) */
            float g[4];
            for (int i = 0; i < 4; i++) g[i] = h[0] * C[4 * i] + h[1] * C[4 * i + 1] + h[2] * C[4 * i + 2];
            g[3] += h[3];
            float cx = e->bc[k][0] * xs;
            float ab = fabsf(g[0]) * e->be[k][0] + fabsf(g[1]) * e->be[k][1] + fabsf(g[2]) * e->be[k][2];
            float v = g[0] * cx + g[1] * e->bc[k][1] + g[2] * e->bc[k][2] + g[3] - ab;
            /* the rounding allowance: this sum's and the VU's own (single precision, each a few ulps of the terms) */
            float err = 1e-5f * (fabsf(g[0] * cx) + fabsf(g[1] * e->bc[k][1]) + fabsf(g[2] * e->bc[k][2]) + fabsf(g[3]) + ab +
                                 fabsf(h[0]) + fabsf(h[1]) + fabsf(h[2]) + fabsf(h[3]));
            if (!(v > cmin[t] + err)) {
                { extern uint64_t ff12_ncut_bfail[8]; ff12_ncut_bfail[t]++; }
                if (ff12_ncut_opt() & 1) return out_all(T, box, e, pal, xs, zoff) ? 2 : 0;
                static unsigned nl;
                if (nl++ < 8)
                    LOG("CCHAR f%llu: bound: test %d slot %d: %g (box %g %g %g, zoff %g, centre %g %g %g, half %g %g %g, "
                        "h %g %g %g %g)\n", (unsigned long long)hle_frame, t, k, (double)v, (double)box[0], (double)box[1],
                        (double)box[2], (double)zoff, (double)cx, (double)e->bc[k][1], (double)e->bc[k][2],
                        (double)e->be[k][0], (double)e->be[k][1], (double)e->be[k][2], (double)h[0], (double)h[1],
                        (double)h[2], (double)h[3]);
                return 0;
            }
        }
    }
    return 1;
}

/* --cchar 2: the prediction of the call's passes */
static const CEnt *chk_e;
static float chk_pal[2][BE_CHAR_MAXMAT * 16];
static int chk_np, chk_pass, chk_bones, chk_bound[2];

extern int ff12_nchar_nt_on;
int ff12_cchar_run(uint8_t *d, int bones, int cull, void (*kick)(uint32_t qw))
{
    int mode = ff12_cchar_mode();
    if (!mode) return 0;
    chk_e = NULL;
    cnt[K_CALLS]++;
    if (!c_ok || ff12_vu1_stats[4] != c_unpk || ff12_vu1_stats[0] != c_mscal + 1) { c_ok = 0; cnt[K_FB_NOKEY]++; return 0; }
    c_ok = 0;
    if (cull) { cnt[K_FB_CULL]++; return 0; }
    if (mode == 1 && !ff12_b2_char_ok()) { cnt[K_FB_B2]++; return 0; }
    uint64_t key = c_hash ^ ((uint64_t)c_mask << 17);
    key = whash((const uint8_t *)qa(d, 75), 32, key);  /* (75 / 76: the tables' bases and counts) */
    key ^= (uint64_t)c_addr * 0x9E3779B97F4A7C15ull ^ (uint64_t)c_qwc << 48;
    CEnt *e = c_get(d, bones, key);
    if (!e) return 0;
    if (e->bones != bones) { cnt[K_FB_BONES]++; return 0; }
#ifndef HLE_VITA
    { extern uint64_t ff12_ncut_h[16]; ff12_ncut_h[bones & 3]++; ff12_ncut_h[4 + ((e->nmat > 8 ? 8 : e->nmat) & 7)]++; ff12_ncut_h[12] += e->nv; ff12_ncut_h[13] += e->ni / 3; }
#endif
    ff12_native2_setup_head(d);                    /* (mem 0-2: idempotent, native2's setup redoes them on a fallback) */
    int np = (int16_t)ilw(d, 65, 0) > 0 ? 2 : 1;
    u32 mb0 = ilw(d, 77, 2), step = 4 * ilw(d, 77, 3);
    float pal[2][BE_CHAR_MAXMAT * 16];
    int bok[2] = {1, 1};
    for (int p = 0; p < np; p++) {
        u32 mb = (mb0 + (u32)p * step) & 0xFFFF;
        for (int k = 0; k < e->nmat; k++)
            for (int c = 0; c < 4; c++)
                for (int l = 0; l < 4; l++) pal[p][16 * k + 4 * c + l] = cf(qa(d, mb + 4 * (u32)k + (u32)c)[l]);
        bok[p] = bound(d, e, pal[p], p ? -1.0f : 1.0f, cf(qa(d, 0)[p ? 2 : 3]));
    }
    if (mode == 2) {                               /* check: native2's CPU path runs, its passes are compared */
        chk_e = e; chk_np = np; chk_pass = 0; chk_bones = bones;
        memcpy(chk_pal, pal, sizeof pal);
        chk_bound[0] = bok[0]; chk_bound[1] = bok[1];
        cnt[K_CHK_CALLS]++;
        if (!bok[0] || (np > 1 && !bok[1])) cnt[K_FB_BOUND]++;
        return 0;
    }
    if (!bok[0] || (np > 1 && !bok[1])) { cnt[K_FB_BOUND]++; return 0; }
    if (bok[0] == 2 && (np < 2 || bok[1] == 2)) cnt[K_OUT_CALL]++;
    const u32 *tag = qa(d, 31);
    uint64_t prim = ((tag[1] >> 15) & 0x7FF & ~7u) | 3;
    for (int p = 0; p < np; p++) {
        if (p) {                                   /* the second pass's state, as native2's m2_exec leaves it */
            u32 *m0 = qa(d, 0), *m1 = qa(d, 1), *m77 = qa(d, 77);
            u32 v1x = qa(d, 71)[0];
            m0[0] = 0;
            float z = cf(m0[2]);
            memcpy(&m0[3], &z, 4);
            u32 w = m1[3];
            m1[2] = w;
            m1[3] = v1x;
            m77[2] = (ilw(d, 77, 2) + 4 * ilw(d, 77, 3)) & 0xFFFF;
            float mone = -1.0f;
            memcpy(&m1[0], &mone, 4);
            kick(0x22);
        }
        ff12_native2_pass_head(d);
        if (bok[p] == 2) { cnt[K_OUT_PASS]++; continue; }   /* (--ncut 1: native2 drops every triangle: nothing drawn) */
        BeNative2 u;
        /* the pass's depth offset (mem 0.w) and lighting flag (mem 1.z) go per sub-draw (skin z / w; the shader adds
           z * w to the clip z and keeps the vertex colour as the floor when w < 0.5): the passes of an object then share
           one batch's uniforms */
        u32 *m0 = qa(d, 0), *m1 = qa(d, 1);
        u32 zw = m0[3], kz = m1[2];
        float zoff = cf(zw);
        int keep = (int16_t)(kz & 0xFFFF) > 0;
        m0[3] = 0; m1[2] = 0;
        ff12_native2_uniforms(d, &u);
        m0[3] = zw; m1[2] = kz;
        float skin[4] = {p ? -1.0f : 1.0f, (float)bones, zoff, keep ? 1.0f : 0.0f};
        uint32_t ntex = 0;                         /* (--nchartex: the object's native texture for VU 71's TEX0) */
        if (ff12_nchar_nt_on) { uint32_t ff12_nchar_ntex(uint64_t); ntex = ff12_nchar_ntex((uint64_t)qa(d, 71)[0] | (uint64_t)qa(d, 71)[1] << 32); }
        ff12_b2_char(prim, &u, e->id, pal[p], e->nmat, skin, e->nv, e->ni, e->ext, ntex);
        cnt[K_PASSES]++;
    }
    cnt[K_DRAWN]++;
    return 1;
}

/* --ncharskip (ff12_cchar3.c, a mesh chunk's stored payload about to be replayed): when the chunk is decoded already and
   the MSCAL after it will draw it from the arena (the image, the B2 / shader, the matrices a vertex, the bound of both
   passes with the palette and VU state in place now - the same tests ff12_cchar_run makes), the chunk is not unpacked:
   the candidate is set as data_pre / data_post would set it (its sample hash memoised by store offset). 1 = skipped */
int ff12_cchar_skip_opt = -1;
static struct { u32 off, n; uint64_t h; } sk_h[4096];
static uint64_t sk_cnt[4];                         /* skipped, not decoded, would fall back, other */
void ff12_cchar_skip_reset(void) { memset(sk_h, 0, sizeof sk_h); }
int ff12_cchar_skip(const uint8_t *data, u32 addr, u32 n, u32 off)
{
    if (c_state != 1 || !r_pend) return 0;
    if (ff12_cchar_skip_opt < 0) { const char *e = getenv("FF12_NCHARSKIP"); ff12_cchar_skip_opt = e ? atoi(e) : 1; }
    if (!ff12_cchar_skip_opt) return 0;
    if (n != r_qwc || n < 4 || (addr & (HLE_RAM_SIZE - 1) & ~15u) != r_addr) { sk_cnt[3]++; return 0; }
    const u32 *w = (const u32 *)data;
    u32 c1 = (w[1] >> 24) & 0x7F;
    if (w[0] != 0x01000104u || (c1 != 0x68 && c1 != 0x6C)) { sk_cnt[3]++; return 0; }
    int vmode;
    u32 mask = ff12_vif1_mask(&vmode);
    for (int f = 0; f < 16; f++) { u32 s = (mask >> (2 * f)) & 3; if (s == 1 || s == 2) vmode = 1; }
    if (vmode) { sk_cnt[3]++; return 0; }
    const uint8_t *micro;
    uint64_t ff12_vif1_img_now(const uint8_t **m);
    int ff12_native2_cchar_image(const uint8_t *micro, uint64_t img);
    uint64_t img = ff12_vif1_img_now(&micro);
    int b = ff12_native2_cchar_image(micro, img);
    if (!b || !ff12_b2_char_ok()) { sk_cnt[3]++; return 0; }
    int bones = b & 15;
    u32 s = (off * 0x9E3779B1u ^ n) & 4095;
    uint64_t h;
    if (sk_h[s].off == off + 1 && sk_h[s].n == n) h = sk_h[s].h;
    else {
        h = 0xCBF29CE484222325ull ^ n;
        for (u32 k = 0; k < 16; k++) { u32 q = (u32)((uint64_t)k * (n - 1) / 15); h = whash(data + 16 * (size_t)q, 16, h); }
        sk_h[s].off = off + 1; sk_h[s].n = n; sk_h[s].h = h;
    }
    uint8_t *ff12_vif1_vu1data(void);
    uint8_t *d = ff12_vif1_vu1data();
    uint64_t key = h ^ ((uint64_t)mask << 17);
    key = whash((const uint8_t *)qa(d, 75), 32, key);
    key ^= (uint64_t)r_addr * 0x9E3779B97F4A7C15ull ^ (uint64_t)n << 48;
    CEnt *fr;
    CEnt *e = c_find(key, r_addr, n, &fr);
    if (!e || e->st != 1 || e->bones != bones) { sk_cnt[1]++; return 0; }
    ff12_native2_setup_head(d);                    /* (mem 0-2, as ff12_cchar_run makes them first: idempotent) */
    int np = (int16_t)ilw(d, 65, 0) > 0 ? 2 : 1;
    u32 mb0 = ilw(d, 77, 2), step = 4 * ilw(d, 77, 3);
    for (int p = 0; p < np; p++) {
        float pal[BE_CHAR_MAXMAT * 16];
        u32 mb = (mb0 + (u32)p * step) & 0xFFFF;
        for (int k = 0; k < e->nmat; k++)
            for (int c = 0; c < 4; c++)
                for (int l = 0; l < 4; l++) pal[16 * k + 4 * c + l] = cf(qa(d, mb + 4 * (u32)k + (u32)c)[l]);
        if (!bound(d, e, pal, p ? -1.0f : 1.0f, cf(qa(d, 0)[p ? 2 : 3]))) { sk_cnt[2]++; return 0; }
    }
    r_pend = 0;                                    /* (as data_pre / data_post with these data) */
    r_cand = 0;
    c_ok = 1;
    c_addr = r_addr; c_qwc = n; c_hash = h; c_mask = mask; c_has_full = 0;
    c_unpk = ff12_vu1_stats[4];
    c_mscal = ff12_vu1_stats[0];
    cnt[K_CAND]++;
    sk_cnt[0]++;
    return 1;
}
void ff12_cchar_skip_stats(void)
{
    if (sk_cnt[0] | sk_cnt[1] | sk_cnt[2])
        LOG("CCHAR f%llu: --ncharskip: mesh unpacks skipped %llu; unpacked: not decoded yet %llu, would fall back %llu, "
            "other %llu\n", (unsigned long long)hle_frame, (unsigned long long)sk_cnt[0], (unsigned long long)sk_cnt[1],
            (unsigned long long)sk_cnt[2], (unsigned long long)sk_cnt[3]);
}

/* --cchar 2: native2's pass against the prediction */
void ff12_cchar_chk_pass(const uint8_t *d0, const VtxN2 *vv, int n, const uint16_t *ix, int ni)
{
    (void)d0;
    if (!chk_e || chk_pass >= chk_np) return;
    const CEnt *e = chk_e;
    int p = chk_pass++;
    cnt[K_CHK_PASS]++;
    if (!e->corner || !e->v || !e->tri || (u32)n != e->ne) { cnt[K_CHK_MISS]++; return; }
    if (chk_bound[p] == 2) {                       /* (--ncut 1: all out, native2 must draw nothing) */
        if (ni) {
            static unsigned nl;
            cnt[K_CHK_OUT_BAD]++;
            if (nl++ < 12) LOG("CCHAR check f%llu: chunk %08x pass %d: predicted all out, native2 drew %d indices\n",
                               (unsigned long long)hle_frame, e->addr, p, ni);
        } else cnt[K_CHK_OUT_OK]++;
    } else if (!chk_bound[p]) cnt[K_CHK_TRI_SKIP]++;   /* (native2 may leave triangles out: not compared) */
    else {
        int bad = ni != (int)e->ni;
        for (int i = 0; !bad && i < ni; i++) if (e->corner[ix[i]] != e->tri[i]) bad = 1;
        if (bad) {
            static unsigned nl;
            cnt[K_CHK_TRI_BAD]++;
            if (nl++ < 12) LOG("CCHAR check f%llu: chunk %08x pass %d: triangles differ (%d indices drawn, %u predicted)\n",
                               (unsigned long long)hle_frame, e->addr, p, ni, e->ni);
        } else cnt[K_CHK_TRI_OK]++;
    }
    const float xs = p ? -1.0f : 1.0f, *pal = chk_pal[p];
    for (int v = 0; v < n; v++) {
        const VtxC *c = &e->v[e->corner[v]];
        float q[3] = {c->x * xs, c->y, c->z}, nq[3] = {(float)c->nx * xs / 32768.0f, (float)c->ny / 32768.0f, (float)c->nz / 32768.0f};
        float w[3] = {chk_bones == 1 ? 1.0f : c->w[0], chk_bones >= 2 ? c->w[1] : 0.0f, chk_bones >= 3 ? c->w[2] : 0.0f};
        float sp[3] = {0, 0, 0}, sn[3] = {0, 0, 0};
        for (int b = 0; b < 3; b++) {
            if (w[b] == 0.0f) continue;
            const float *C = pal + 16 * c->bi[b];
            for (int l = 0; l < 3; l++) {
                sp[l] += (C[l] * q[0] + C[4 + l] * q[1] + C[8 + l] * q[2] + C[12 + l]) * w[b];
                sn[l] += (C[l] * nq[0] + C[4 + l] * nq[1] + C[8 + l] * nq[2]) * w[b];
            }
        }
        const float vp[3] = {vv[v].x, vv[v].y, vv[v].z}, vn[3] = {vv[v].nx, vv[v].ny, vv[v].nz};
        int bp = 0, bn = 0, bc = 0, bs = 0;
        for (int l = 0; l < 3; l++) {
            if (!(fabsf(sp[l] - vp[l]) <= 1e-3f * (1.0f + fabsf(vp[l])))) bp = 1;
            if (!(fabsf(sn[l] - vn[l]) <= 1e-3f * (1.0f + fabsf(vn[l])))) bn = 1;
        }
        for (int l = 0; l < 4; l++) if (!(fabsf((float)c->c[l] / 255.0f - vv[v].c[l]) <= 1e-5f)) bc = 1;
        if (c->s != vv[v].s || c->t != vv[v].t) bs = 1;
        cnt[K_CHK_V]++;
        cnt[K_CHK_V_POS] += (uint64_t)bp; cnt[K_CHK_V_NRM] += (uint64_t)bn; cnt[K_CHK_V_COL] += (uint64_t)bc; cnt[K_CHK_V_ST] += (uint64_t)bs;
        if (bp || bn || bc || bs) {
            static unsigned nl;
            if (nl++ < 12)
                LOG("CCHAR check f%llu: chunk %08x pass %d vertex %d differs:%s%s%s%s pos %g %g %g / %g %g %g\n",
                    (unsigned long long)hle_frame, e->addr, p, v, bp ? " position" : "", bn ? " normal" : "",
                    bc ? " colour" : "", bs ? " S T" : "", (double)sp[0], (double)sp[1], (double)sp[2], (double)vp[0],
                    (double)vp[1], (double)vp[2]);
        }
    }
    if (chk_pass >= chk_np) chk_e = NULL;
}

#ifndef HLE_VITA
uint64_t ff12_ncut_h[16];
void ff12_ncut_dbg_tr(uint64_t img);
/* debug (host, FF12_NCUTDBG=from:to): per frame of the window, the VIF1 side's character counts (ff12_cchar3.c calls) */
void ff12_ncut_dbg_tick(uint64_t frame, int kind, int skipped)
{
    static long long dbf = -2, dbt; static uint64_t last_f, c0[K_N], ev[4];
    if (dbf == -2) { const char *e = getenv("FF12_NCUTDBG"); dbf = -1; if (e) { dbf = atoll(e); const char *q = strchr(e, ':'); dbt = q ? atoll(q + 1) : dbf + 4; } }
    if (dbf < 0) return;
    if (frame != last_f) {
        if ((long long)last_f >= dbf && (long long)last_f < dbt)
            LOG("NCUTDBG v%llu: C3 DEF %llu REF %llu (mesh skips %llu); M1 calls %llu drawn %llu passes %llu; fallbacks: cull %llu bound %llu nokey %llu bad %llu\n",
                (unsigned long long)last_f, (unsigned long long)ev[0], (unsigned long long)ev[1], (unsigned long long)ev[2],
                (unsigned long long)(cnt[K_CALLS] - c0[K_CALLS]), (unsigned long long)(cnt[K_DRAWN] - c0[K_DRAWN]),
                (unsigned long long)(cnt[K_PASSES] - c0[K_PASSES]), (unsigned long long)(cnt[K_FB_CULL] - c0[K_FB_CULL]),
                (unsigned long long)(cnt[K_FB_BOUND] - c0[K_FB_BOUND]), (unsigned long long)(cnt[K_FB_NOKEY] - c0[K_FB_NOKEY]),
                (unsigned long long)(cnt[K_FB_BAD] - c0[K_FB_BAD]));
        if ((long long)last_f >= dbf && (long long)last_f < dbt)
            LOG("NCUTDBG v%llu: all-out passes %llu calls %llu\n", (unsigned long long)last_f,
                (unsigned long long)(cnt[K_OUT_PASS] - c0[K_OUT_PASS]), (unsigned long long)(cnt[K_OUT_CALL] - c0[K_OUT_CALL]));
        if ((long long)last_f >= dbf && (long long)last_f < dbt)
            LOG("NCUTDBG v%llu: bound tests failed (cumulative) x>0 %llu x<box %llu y>0 %llu y<box %llu z>0 %llu z<box %llu w>0 %llu\n", (unsigned long long)last_f,
                (unsigned long long)ff12_ncut_bfail[0], (unsigned long long)ff12_ncut_bfail[1], (unsigned long long)ff12_ncut_bfail[2],
                (unsigned long long)ff12_ncut_bfail[3], (unsigned long long)ff12_ncut_bfail[4], (unsigned long long)ff12_ncut_bfail[5],
                (unsigned long long)ff12_ncut_bfail[6]);
        if ((long long)last_f >= dbf && (long long)last_f < dbt) {
            LOG("NCUTDBG v%llu: M1 chunks by matrices a vertex 1/2/3/4: %llu %llu %llu %llu; palette matrices a chunk 1-8+:", (unsigned long long)last_f,
                (unsigned long long)ff12_ncut_h[1], (unsigned long long)ff12_ncut_h[2], (unsigned long long)ff12_ncut_h[3], (unsigned long long)ff12_ncut_h[0]);
            for (int k = 1; k <= 8; k++) LOG(" %llu", (unsigned long long)ff12_ncut_h[4 + (k & 7)]);
            LOG("; vertices %llu, triangles %llu\n", (unsigned long long)ff12_ncut_h[12], (unsigned long long)ff12_ncut_h[13]);
            ff12_ncut_dbg_tr(0);
        }
        memset(ff12_ncut_h, 0, sizeof ff12_ncut_h);
        memcpy(c0, cnt, sizeof c0); memset(ev, 0, sizeof ev); last_f = frame;
    }
    if (kind >= 0 && kind < 2) ev[kind]++;
    ev[2] += (uint64_t)(skipped != 0);
}

#else
void ff12_ncut_dbg_tick(uint64_t frame, int kind, int skipped) { (void)frame; (void)kind; (void)skipped; }
#endif
void ff12_cchar_stats(void)
{
    static uint64_t last;
    if (!c_state || hle_frame < last + 600) return;
    last = hle_frame;
    ff12_silh_stats();
    { void ff12_n2rn_stats(void); ff12_n2rn_stats(); }
    LOG("CCHAR f%llu: calls %llu, drawn %llu (%llu passes); fallbacks: no chunk key %llu, culling image %llu, no B2 / shader "
        "%llu, chunk not taken %llu, matrices a vertex changed %llu, bound %llu; chunks defined %llu, hits %llu, resets %llu, "
        "whole-hash checks %llu (changed %llu); REFs %llu, chunk REFs %llu (VIF MODE / ROW %llu, split %llu); ids %u, arena "
        "vertices %u of %u\n", (unsigned long long)hle_frame, (unsigned long long)cnt[K_CALLS],
        (unsigned long long)cnt[K_DRAWN], (unsigned long long)cnt[K_PASSES], (unsigned long long)cnt[K_FB_NOKEY],
        (unsigned long long)cnt[K_FB_CULL], (unsigned long long)cnt[K_FB_B2], (unsigned long long)cnt[K_FB_BAD],
        (unsigned long long)cnt[K_FB_BONES], (unsigned long long)cnt[K_FB_BOUND], (unsigned long long)cnt[K_DEF],
        (unsigned long long)cnt[K_HIT], (unsigned long long)cnt[K_RESET], (unsigned long long)cnt[K_FULLCHK],
        (unsigned long long)cnt[K_FULLBAD], (unsigned long long)cnt[K_REFS], (unsigned long long)cnt[K_CAND],
        (unsigned long long)cnt[K_CAND_MODE], (unsigned long long)cnt[K_CAND_SPLIT], g_next_id, g_next_v, g_cap_v);
    ff12_cchar_skip_stats();
    if (ff12_ncut_opt())
        LOG("CCHAR f%llu: --ncut %d: passes with every vertex outside (nothing drawn) %llu, calls all outside %llu; check: "
            "all-out passes native2 drew nothing %llu, DREW %llu\n", (unsigned long long)hle_frame, ff12_ncut_opt(),
            (unsigned long long)cnt[K_OUT_PASS], (unsigned long long)cnt[K_OUT_CALL], (unsigned long long)cnt[K_CHK_OUT_OK],
            (unsigned long long)cnt[K_CHK_OUT_BAD]);
    if (ff12_ncut_opt() & 2) {
        void ff12_native2_b4(uint64_t *, uint64_t *);
        uint64_t t, l;
        ff12_native2_b4(&t, &l);
        LOG("CCHAR f%llu: --ncut 2: four-matrix calls drawn from the arena %llu, left to the microcode %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)t, (unsigned long long)l);
    }
    LOG("CCHAR f%llu: chunks not taken by reason:", (unsigned long long)hle_frame);
    for (int k = 0; k < D_N; k++) if (why[k]) LOG(" %s %llu", why_name[k], (unsigned long long)why[k]);
    LOG("\n");
    if (c_state == 2)
        LOG("CCHAR check f%llu: calls %llu, passes %llu (not found %llu); triangles equal %llu, differ %llu, not compared "
            "(bound) %llu; vertices %llu, differing: position %llu, normal %llu, colour %llu, S T %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)cnt[K_CHK_CALLS], (unsigned long long)cnt[K_CHK_PASS],
            (unsigned long long)cnt[K_CHK_MISS], (unsigned long long)cnt[K_CHK_TRI_OK], (unsigned long long)cnt[K_CHK_TRI_BAD],
            (unsigned long long)cnt[K_CHK_TRI_SKIP], (unsigned long long)cnt[K_CHK_V], (unsigned long long)cnt[K_CHK_V_POS],
            (unsigned long long)cnt[K_CHK_V_NRM], (unsigned long long)cnt[K_CHK_V_COL], (unsigned long long)cnt[K_CHK_V_ST]);
}

void ff12_ncut_dbg_counts(uint64_t *calls, uint64_t *out, uint64_t *drawn) { *calls = cnt[K_CALLS]; *out = cnt[K_OUT_CALL]; *drawn = cnt[K_DRAWN]; }

#ifndef HLE_VITA
/* debug (host, FF12_NCUTDBG): translated VU1 calls by image in the frame (img 0: log and clear) */
void ff12_ncut_dbg_tr(uint64_t img)
{
    static uint64_t im[32], n[32];
    if (!img) {
        LOG("NCUTDBG   translated VU1 calls:");
        for (int k = 0; k < 32 && im[k]; k++) LOG(" %016llx x%llu", (unsigned long long)im[k], (unsigned long long)n[k]);
        LOG("\n");
        memset(im, 0, sizeof im); memset(n, 0, sizeof n);
        return;
    }
    for (int k = 0; k < 32; k++) { if (im[k] == img) { n[k]++; return; } if (!im[k]) { im[k] = img; n[k] = 1; return; } }
}
#endif
