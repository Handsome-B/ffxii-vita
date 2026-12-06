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
#include "ff12_loudfb.h"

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
static inline u32 fb_(float f) { u32 u; memcpy(&u, &f, 4); return u; }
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
static int nc_dec;                                 /* --nchar 3's decode: up to NC_MAXSLOT palette matrices whatever --ncut
                                                      says (more than BE_CHAR_MAXMAT: not decodable, D_MATS); weights not
                                                      convex: nc_ncvx (drawn, every pass with the drop rule) */
#define NC_MAXSLOT 64
static int nc_ncvx;
enum { D_COUNTS, D_INDEX, D_SLOT, D_MATS, D_WEIGHT, D_COLOUR, D_NORMAL, D_FLOAT, D_ROOM, D_NOTRI, D_N };
static uint64_t why[D_N];
static const char *const why_name[D_N] = {"counts", "index offsets", "bone slot", "more than 24 matrices", "weights",
                                          "colour", "normal", "position", "room", "no triangle"};

/* ------------------------------------------------------------------ the chunk's REF (ff12_gfx_do) */
extern uint64_t ff12_vu1_stats[8];                 /* ff12_vif1.c: [0] MSCALs, [4] UNPACK vectors */
int ff12_cchar_rp, ff12_cchar_rc;                  /* (ff12_cchar.h: the inline guards of --vif1cut 32) */
#define r_pend ff12_cchar_rp
#define r_cand ff12_cchar_rc
#ifndef FF12_NCREC_ONLY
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

#else
FF12_HOT void ff12_cchar_tag(const uint8_t *tag) { (void)tag; }
FF12_HOT void ff12_cchar_data_pre(const uint8_t *data, uint32_t n) { (void)data; (void)n; }
FF12_HOT int ff12_cchar_data_wants(const uint8_t *data, uint32_t n) { (void)data; (void)n; return 0; }
FF12_HOT void ff12_cchar_data_post(void) { }
#endif
/* ------------------------------------------------------------------ the chunks */
typedef struct {
    u32 addr, qwc, id, voff, nv, ni, ne;
    u32 vregs[12];                                 /* --nchar 3: the VIF1 registers the chunk's codes leave */
    uint64_t key, full;
    uint8_t st, bones, nmat, has_full;             /* st: 0 empty, 1 defined, 2 not taken */
    uint8_t ncvx;                                  /* --nchar 3: weights not convex (the bound does not hold: every pass
                                                      with the drop rule, never taken as all-out) */
    float ext[4];
    uint32_t bo, bused;                            /* per palette slot: its model-space box in nb_pool[bo + slot] (centre
                                                      x y z, half extent x y z); bused: the slots a vertex names */
    uint16_t *corner;                              /* --cchar 2: strip entry -> vertex; the vertices; the triangles */
    VtxC *v;
    uint16_t *tri;
} CEnt;
#define CN 4096
static CEnt ct[CN];
static u32 g_next_id, g_next_v, g_cap_v;
/* the defined chunks' slot boxes (was 2 x 12 x 3 floats in each of the CN entries: 1.2 MB; now the slots the ids use,
   made with the ids and reset with them) */
#define NB_POOL 12288
static float nb_pool[NB_POOL][6];
static u32 nb_next, nb_high;
#define EB(e, k) (nb_pool[(e)->bo + (u32)(k)])
#define EBU(e, k) (((e)->bused >> (k)) & 1u)
typedef char nb_mask_fits[BE_CHAR_MAXMAT <= 32 ? 1 : -1];
static float d_bb[BE_CHAR_MAXMAT][6];             /* decode's slot boxes (centre, half extent): the caller keeps them */
static u32 d_bused;
static int g_any;
static void to_gs(const void *rec, uint32_t nb)
{
    extern int ff12_gs_fwd;
    { extern int ff12_gfu_held; void ff12_gfu_end(void); if (ff12_gfu_held) ff12_gfu_end(); }   /* (--gfuse: a held kick first) */
    if (ff12_gs_fwd && ff12_gsq_cenv) ff12_gsq_cenv(rec, nb);
    else ff12_gpu_cenv_rec(rec);
}
static void ent_free(CEnt *e) { free(e->corner); free(e->v); free(e->tri); }
static void nb_keep(CEnt *n)                       /* (a defined entry: decode's slot boxes into the pool; room checked) */
{
    n->bo = nb_next;
    memcpy(nb_pool[nb_next], d_bb, (size_t)n->nmat * sizeof nb_pool[0]);
    nb_next += n->nmat;
    if (nb_next > nb_high) nb_high = nb_next;
}
volatile uint32_t ff12_ncobj_vep;                  /* (--nchar 3: the game thread's chunk table follows these resets) */
static void g_reset(void)
{
    ff12_ncobj_vep++;
    extern int ff12_b2_live;
    void ff12_b2_sync(void);
    if (ff12_b2_live) ff12_b2_sync();              /* (a queued kind-4 batch names ids the reset drops) */
    for (u32 k = 0; k < CN; k++) ent_free(&ct[k]);
    memset(ct, 0, sizeof ct);
    g_next_id = g_next_v = 0;
    nb_next = 0;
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
    float bmin[NC_MAXSLOT][3], bmax[NC_MAXSLOT][3];
    const u32 lim = nc_dec ? NC_MAXSLOT : BE_CHAR_MAXMAT;
    nc_ncvx = 0;
    for (int k = 0; k < NC_MAXSLOT; k++)
        for (int l = 0; l < 3; l++) { bmin[k][l] = 1e30f; bmax[k][l] = -1e30f; }
    d_bused = 0;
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
                if (off & 3 || (off >> 2) >= lim) return (off >> 2) >= lim && !(off & 3) ? D_MATS : D_SLOT;
                sl[l] = off >> 2;
                if (bones > 1) {
                    float w = cf(W[l]);
                    if (!(w >= 0.0f) || w > 1.0f) return D_WEIGHT;
                    if (l < 3) o->w[l] = w;   /* (--ncut 2, 4 matrices: the 4th is 1 - the others in the shader) */
                    wsum += w;
                }
            }
            if (bones > 1 && !(fabsf(wsum - 1.0f) <= 1e-5f)) {   /* (the bound needs a convex combination) */
                if (!nc_dec) return D_WEIGHT;
                nc_ncvx = 1;
            }
            if (bones == 1) { o->w[0] = 1.0f; sl[1] = sl[2] = sl[0]; }
            else if (bones == 2) sl[2] = sl[0];
            for (int l = 0; l < 4; l++) o->bi[l] = (uint8_t)sl[l];
            for (int l = 0; l < bones; l++) {
                u32 k = sl[l];
                if ((int)k + 1 > nmat) nmat = (int)k + 1;
                if (k < BE_CHAR_MAXMAT) d_bused |= 1u << k;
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
    if (nmat > 8 && !(ff12_ncut_opt() & 2) && !nc_dec) return D_MATS;   /* (9-12 palette matrices: --ncut 2) */
    if (nmat > BE_CHAR_MAXMAT) return D_MATS;     /* (the shader's palette: --nchar 3 counts it, not drawn) */
    e->nmat = (uint8_t)nmat;
    e->ne = ne;
    e->ncvx = (uint8_t)nc_ncvx;
    e->bused = d_bused;
    memcpy(e->ext, ext, sizeof ext);
    for (int k = 0; k < nmat; k++)
        for (int q = 0; q < 3; q++) {
            if (!((d_bused >> k) & 1u)) { d_bb[k][q] = d_bb[k][3 + q] = 0.0f; continue; }
            d_bb[k][q] = 0.5f * (bmin[k][q] + bmax[k][q]);
            d_bb[k][3 + q] = 0.5f * (bmax[k][q] - bmin[k][q]) * 1.0001f + 1e-4f;   /* (rounding of the centre form) */
        }
    return -1;
}

#ifndef FF12_NCREC_ONLY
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
            if (e->st == 2) { cnt[K_FB_BAD]++; FF12_PINK_NOW(); return NULL; }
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
        FF12_PINK_NOW();
        return NULL;
    }
    if (g_next_id >= CCHAR_MAX_ID || g_next_v + d_nv > g_cap_v || nb_next + n.nmat > NB_POOL) {
        g_reset();
        c_find(key, c_addr, c_qwc, &fr);
        if (!fr) return NULL;
    }
    n.st = 1;
    nb_keep(&n);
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

#else
#endif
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
            if (!EBU(e, k)) continue;
            const float *C = pal + 16 * k;
            float g[4];
            for (int i = 0; i < 4; i++) g[i] = h[0] * C[4 * i] + h[1] * C[4 * i + 1] + h[2] * C[4 * i + 2];
            g[3] += h[3];
            float cx = EB(e, k)[0] * xs;
            float ab = fabsf(g[0]) * EB(e, k)[3] + fabsf(g[1]) * EB(e, k)[4] + fabsf(g[2]) * EB(e, k)[5];
            float v = g[0] * cx + g[1] * EB(e, k)[1] + g[2] * EB(e, k)[2] + g[3] + ab;   /* (the largest) */
            float err = 1e-5f * (fabsf(g[0] * cx) + fabsf(g[1] * EB(e, k)[1]) + fabsf(g[2] * EB(e, k)[2]) + fabsf(g[3]) + ab +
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
            if (!EBU(e, k)) continue;
            const float *C = pal + 16 * k;         /* columns C0..C3 (x y z w each) */
            float g[4];
            for (int i = 0; i < 4; i++) g[i] = h[0] * C[4 * i] + h[1] * C[4 * i + 1] + h[2] * C[4 * i + 2];
            g[3] += h[3];
            float cx = EB(e, k)[0] * xs;
            float ab = fabsf(g[0]) * EB(e, k)[3] + fabsf(g[1]) * EB(e, k)[4] + fabsf(g[2]) * EB(e, k)[5];
            float v = g[0] * cx + g[1] * EB(e, k)[1] + g[2] * EB(e, k)[2] + g[3] - ab;
            /* the rounding allowance: this sum's and the VU's own (single precision, each a few ulps of the terms) */
            float err = 1e-5f * (fabsf(g[0] * cx) + fabsf(g[1] * EB(e, k)[1]) + fabsf(g[2] * EB(e, k)[2]) + fabsf(g[3]) + ab +
                                 fabsf(h[0]) + fabsf(h[1]) + fabsf(h[2]) + fabsf(h[3]));
            if (!(v > cmin[t] + err)) {
                { extern uint64_t ff12_ncut_bfail[8]; ff12_ncut_bfail[t]++; }
                if (ff12_ncut_opt() & 1) return out_all(T, box, e, pal, xs, zoff) ? 2 : 0;
                static unsigned nl;
                if (nl++ < 8)
                    LOG("CCHAR f%llu: bound: test %d slot %d: %g (box %g %g %g, zoff %g, centre %g %g %g, half %g %g %g, "
                        "h %g %g %g %g)\n", (unsigned long long)hle_frame, t, k, (double)v, (double)box[0], (double)box[1],
                        (double)box[2], (double)zoff, (double)cx, (double)EB(e, k)[1], (double)EB(e, k)[2],
                        (double)EB(e, k)[3], (double)EB(e, k)[4], (double)EB(e, k)[5], (double)h[0], (double)h[1],
                        (double)h[2], (double)h[3]);
                return 0;
            }
        }
    }
    return 1;
}

#ifndef FF12_NCREC_ONLY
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
    if (!c_ok || ff12_vu1_stats[4] != c_unpk || ff12_vu1_stats[0] != c_mscal + 1) { c_ok = 0; cnt[K_FB_NOKEY]++; FF12_PINK_NOW(); return 0; }
    c_ok = 0;
    if (cull) { cnt[K_FB_CULL]++; FF12_PINK_NOW(); return 0; }
    if (mode == 1 && !ff12_b2_char_ok()) { cnt[K_FB_B2]++; FF12_PINK_NOW(); return 0; }
    uint64_t key = c_hash ^ ((uint64_t)c_mask << 17);
    key = whash((const uint8_t *)qa(d, 75), 32, key);  /* (75 / 76: the tables' bases and counts) */
    key ^= (uint64_t)c_addr * 0x9E3779B97F4A7C15ull ^ (uint64_t)c_qwc << 48;
    CEnt *e = c_get(d, bones, key);
    if (!e) return 0;
    if (e->bones != bones) { cnt[K_FB_BONES]++; FF12_PINK_NOW(); return 0; }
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
    if (!bok[0] || (np > 1 && !bok[1])) { cnt[K_FB_BOUND]++; FF12_PINK_NOW(); return 0; }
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
        ff12_b2_char(prim, &u, e->id, pal[p], e->nmat, skin, e->nv, e->ni, e->ext, ntex, NULL);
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

#else
int ff12_cchar_run(uint8_t *d, int bones, int cull, void (*kick)(uint32_t qw)) { (void)d; (void)bones; (void)cull; (void)kick; return 0; }
void ff12_cchar_skip_reset(void) { }
int ff12_cchar_skip(const uint8_t *data, u32 addr, u32 n, u32 off) { (void)data; (void)addr; (void)n; (void)off; return 0; }
void ff12_cchar_skip_stats(void) { }
void ff12_cchar_chk_pass(const uint8_t *d0, const VtxN2 *vv, int n, const uint16_t *ix, int ni) { (void)d0; (void)vv; (void)n; (void)ix; (void)ni; }
#endif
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

/* ================================================================== --nchar 3: the character records (ff12_cchar.h) */
#include "ff12_cchar3.h"
#include "ff12_loudfb.h"
uint8_t *ff12_vif1_vu1data(void);
void ff12_vif1_nc_regs(uint32_t *o);
void ff12_vif1_nc_set(const uint32_t *s);
void ff12_vif1_nc_mscal(void);
void ff12_vif1_nc_kick(uint32_t qw);
void ff12_vif1_nc_mpg(uint32_t a, const uint8_t *d, uint32_t nb);
const uint8_t *ff12_vif1_micro(void);
int ff12_vif1_nc_scratch(const uint32_t *w, uint32_t n, uint8_t *scratch, uint32_t *st);
extern uint32_t ff12_vif1_mgen;
void ff12_nchar_ntab(const void *pairs, uint32_t n);
uint32_t ff12_nchar_ntex(uint64_t tex0);
extern int ff12_nchar_nt_on;
int ff12_texmgr_on(void);
extern int ff12_gfxq_on;
extern int ff12_gfxq_put(int, const uint8_t *, const uint8_t *, uint32_t) __attribute__((weak));

enum { N_BCACHE, N_HDSKIP, N_ADSKIP, N_UCACHE, N_SCACHE, N_VUIT, N_ADIT, N_ENV, N_ENVPART, N_GCULL, N_NCVX, N_RECS, N_BATS, N_NOMSC, N_DRAWN, N_PASSES, N_OUTP, N_DROPP, N_ADCX, N_LOST, N_UNKNOWN, N_DEFS, N_DECB, N_DECR,
       N_DECBAD, N_RAMBAD, N_MPG, N_MPGSKIP, N_NOB2, N_STALEPAL, N_MATS, N_WORDS, N_XPASS, N_XDRAWN, N_NN };
static uint64_t ncs[N_NN];
FF12_FB(unk, "ncobj: unknown image (run as VIF codes)", ncs[N_UNKNOWN])
FF12_FB(lost, "ncobj: chunk lost", ncs[N_LOST])
FF12_FB(decbad, "ncobj: chunk not decodable", ncs[N_DECBAD])
FF12_FB(nob2, "ncobj: no B2 / character shader (pass not drawn)", ncs[N_NOB2])
FF12_FB(mats, "ncobj: chunk over 24 palette matrices (not drawn)", ncs[N_MATS])
FF12_FB(adcx, "ncobj: strip loop without ADC bit 15 (GPU rule approximate)", ncs[N_ADCX])
#ifndef FF12_NCREC_ONLY
FF12_FB(knokey, "cchar: no chunk key (microcode)", cnt[K_FB_NOKEY])
FF12_FB(kcull, "cchar: culling image (microcode)", cnt[K_FB_CULL])
FF12_FB(kb2, "cchar: no B2 / shader (microcode)", cnt[K_FB_B2])
FF12_FB(kbad, "cchar: chunk not taken (microcode)", cnt[K_FB_BAD])
FF12_FB(kbones, "cchar: matrices changed (microcode)", cnt[K_FB_BONES])
FF12_FB(kbound, "cchar: bound (microcode)", cnt[K_FB_BOUND])
#endif
static uint64_t nc_why[D_N];

/* the record's palette (NI_PAL) */
static u32 nc_pal[16 * 1024], nc_paln;              /* (a continuation record keeps it) */
/* the record's VIF words, run as one stream before each batch and at the end */
#define NC_W (16u << 10)                           /* (a record is at most 64 KB: ff12_nchar.c's NC_OB) */
static uint32_t nc_w[NC_W];
static size_t nc_wn;
static Ff12VSeg nc_sg[4096];
static int nc_sgn, nc_cross = -1;
static void nc_flush(void);
static void nc_words(const uint32_t *w, u32 n, const uint8_t *src)
{
    if (!n) return;
    if (nc_wn + n > NC_W || nc_sgn == 4096) nc_flush();
    if (n > NC_W) { LOG("NCOBJ: a word run of %u words\n", n); return; }
    nc_sg[nc_sgn].at = (uint32_t)nc_wn;
    nc_sg[nc_sgn].src = src;
    nc_sgn++;
    memcpy(nc_w + nc_wn, w, 4u * n);
    nc_wn += n;
}
static u32 nc_vgen = 1;                            /* VU1 data memory's state may have changed (words ran, a new record):
                                                      the uniform / setup caches below are made again */
static int nc_hdv;                                 /* (nc_head below: its last head is valid) */
static u32 nc_adn[2];                              /* the last TEST / ALPHA+CLAMP packets sent (A+D), 0: none */
static uint8_t nc_adl[2][16 * 8];
static void nc_flush(void)
{
    if (!nc_wn) return;
    nc_vgen++;
    nc_adn[0] = nc_adn[1] = 0;                     /* (words may write any register) */
    nc_hdv = 0;
    if (nc_cross < 0) nc_cross = ff12_texmgr_on() || !(ff12_gfxq_on && ff12_gfxq_put);
    ncs[N_WORDS] += nc_wn;
    ff12_vif1_stream(nc_w, (uint32_t)nc_wn, nc_sg, nc_sgn, nc_cross);
    nc_wn = 0;
    nc_sgn = 0;
}

/* the skin / strip chains: their MPGs into micro memory unless it holds them (no stream's MPG since) */
/* --ccull N (default 1; host FF12_CCULL): render mode 2's culling strip loop (L2) on the GPU - the sub-draw's
   back-face cull (each triangle's 2D cross product against mem[0].y, as the loop tests it); 0: no cull (back faces
   drawn: a check); 2: the sceGxm back-end's cull mode the other way round (a device check of the winding) */
int ff12_ccull_opt = -1;
static int nc_ccull(void)
{
    if (ff12_ccull_opt < 0) { const char *e = getenv("FF12_CCULL"); ff12_ccull_opt = e ? atoi(e) : 1; }
    return ff12_ccull_opt;
}
static struct { u32 tag, gen; } nc_held[3];
static void nc_mpgs(u32 a, u32 qwc, u32 key, int which)   /* (key: what nc_held names the upload by) */
{
    if (nc_held[which].tag == key && nc_held[which].gen == ff12_vif1_mgen) { ncs[N_MPGSKIP]++; return; }
    a &= (HLE_RAM_SIZE - 1) & ~15u;
    if (a + 16u * qwc > HLE_RAM_SIZE) return;
    const u32 *w = (const u32 *)(hle_ram + a);
    u32 n = 4 * qwc;
    for (u32 i = 0; i < n;) {
        u32 c = (w[i] >> 24) & 0x7F, num = (w[i] >> 16) & 0xFF, imm = w[i] & 0xFFFF;
        if (c == 0x4A) {
            u32 nb = 8u * (num ? num : 256);
            if (i + 1 + nb / 4 > n) break;
            ff12_vif1_nc_mpg(imm * 8u, (const uint8_t *)(w + i + 1), nb);
            i += 1 + nb / 4;
        } else i++;
    }
    nc_held[which].tag = key;
    nc_held[which].gen = ff12_vif1_mgen;
    ncs[N_MPG]++;
}
static void nc_chain(u32 tag, int which)
{
    if (!tag) return;
    uint64_t t;
    memcpy(&t, hle_ram + (tag & (HLE_RAM_SIZE - 1) & ~7u), 8);
    nc_mpgs((u32)(t >> 32), (u32)(t & 0xFFFF), tag, which);
}
/* render mode 2's kind of the micro memory the chains make (cached per pair; the setup module checked when a stream's
   MPG may have changed it) */
static struct { u32 sk, stp; int kind; } nc_kt[64];
static int nc_ktn;
int ff12_native2_setup_ok(const uint8_t *micro);
/* an unknown image's name for play logs: its chains' tags and a hash of micro memory as they leave it (16 KB) */
static void nc_unk_log(u32 sk, u32 stp, const char *why)
{
    static struct { u32 sk, stp, gen; uint64_t h; } seen[64];
    static int ns;
    for (int k = 0; k < ns; k++) if (seen[k].sk == sk && seen[k].stp == stp && seen[k].gen == ff12_vif1_mgen) return;
    if (ns >= 64) return;
    uint64_t h = whash(ff12_vif1_micro(), 16384, 0xCBF29CE484222325ull);   /* (once per pair and micro memory state) */
    for (int k = 0; k < ns; k++) if (seen[k].sk == sk && seen[k].stp == stp && seen[k].h == h) { seen[k].gen = ff12_vif1_mgen; return; }
    seen[ns].sk = sk; seen[ns].stp = stp; seen[ns].gen = ff12_vif1_mgen; seen[ns].h = h; ns++;
    LOG("NCOBJ f%llu: unknown image (run as VIF codes): skin %08x strip %08x, micro memory hash %016llx (%s)\n",
        (unsigned long long)hle_frame, sk, stp, (unsigned long long)h, why);
}
static int nc_kind(u32 sk, u32 stp)
{
    static u32 su_gen = ~0u;
    static int su_ok;
    if (su_gen != ff12_vif1_mgen) { su_gen = ff12_vif1_mgen; su_ok = ff12_native2_setup_ok(ff12_vif1_micro()); }
    if (!su_ok) { nc_unk_log(sk, stp, "setup module not render mode 2's"); return 0; }
    for (int k = 0; k < nc_ktn; k++) if (nc_kt[k].sk == sk && nc_kt[k].stp == stp) return nc_kt[k].kind;
    int v = ff12_native2_kind(ff12_vif1_micro(), 1);   /* (the chains are in micro memory now: nc_chain ran) */
    if (nc_ktn < 64) { nc_kt[nc_ktn].sk = sk; nc_kt[nc_ktn].stp = stp; nc_kt[nc_ktn].kind = v; nc_ktn++; }
    static unsigned nl;
    if (nl++ < 32) LOG("NCOBJ: chains skin %08x strip %08x: render mode 2 kind %d (%d matrices%s%s)\n", sk, stp, v, v & 15,
                       v & 16 ? ", culling" : "", v & 32 ? ", renormalising" : "");
    if (!v) nc_unk_log(sk, stp, "no render mode 2 image");
    return v;
}
/* --ncunkt N (DEBUG, default 0; host FF12_NCUNKT; changes the picture and the speed): the unknown-image path forced for
   images the records know, on both sides as for a real unknown image (the VIF1 side runs the batch as VIF codes,
   nc_unknown; the game thread's nc_gkind says 0): 1 every batch, else only the batches whose skin chain tag is N (e.g.
   0x4f0570). The repro of the Viera village cutscene's noise-textured characters (2026-11-14) */
int ff12_ncunkt_opt = -1;
int ff12_ncunkt_hit(uint32_t sk)
{
    if (ff12_ncunkt_opt < 0) { const char *e = getenv("FF12_NCUNKT"); ff12_ncunkt_opt = e ? (int)strtoul(e, NULL, 0) : 0;
                               if (ff12_ncunkt_opt) LOG("NCOBJ: --ncunkt 0x%x (DEBUG: known images run as VIF codes)\n", ff12_ncunkt_opt); }
    return ff12_ncunkt_opt && (ff12_ncunkt_opt == 1 || (uint32_t)ff12_ncunkt_opt == sk);
}

/* a chunk's bytes run through its VIF codes on a scratch copy of VU1 data memory (VU 75-77 the batch's) and decoded */
static uint8_t nc_scr[16384] __attribute__((aligned(16)));
static int nc_unpack(const NcBat *b, const uint8_t *bytes, const uint32_t *vr, uint32_t *vout)
{
    memcpy(nc_scr, ff12_vif1_vu1data(), sizeof nc_scr);
    memcpy(qa(nc_scr, 75), b->vu, 48);
    uint32_t save[12];
    ff12_vif1_nc_regs(save);
    ff12_vif1_nc_set(vr);
    int ok = ff12_vif1_nc_scratch((const uint32_t *)bytes, 4u * b->qwc, nc_scr, vout);
    ff12_vif1_nc_set(save);
    return ok;
}
static uint64_t nc_key(const NcBat *b, const uint32_t *vr, int bones)
{
    uint64_t k = whash((const uint8_t *)b->vu, 32, 0xCBF29CE484222325ull ^ ((uint64_t)b->fp << 20) ^ b->ver);
    k ^= ((uint64_t)vr[2] << 17) ^ ((uint64_t)vr[3] << 50) ^ ((uint64_t)bones << 60);
    return k ^ (uint64_t)b->addr * 0x9E3779B97F4A7C15ull ^ (uint64_t)b->qwc << 48;
}
/* the record's DEF items (this record only) */
static const NcIt *nc_def[64];
static int nc_ndef;
static const uint8_t *nc_bytes(const NcBat *b)   /* the chunk's bytes: the record's DEF, else RAM if it still holds them */
{
    for (int k = 0; k < nc_ndef; k++) {
        const NcIt *it = nc_def[k];
        if (it->a == b->addr && it->n == b->qwc && it->b == b->fp) return (const uint8_t *)(it + 1);
    }
    const uint8_t *p = hle_ram + (b->addr & (HLE_RAM_SIZE - 1));
    if ((b->addr & (HLE_RAM_SIZE - 1)) + 16u * b->qwc > HLE_RAM_SIZE || nc_fp(p, b->qwc) != b->fp) { ncs[N_RAMBAD]++; return NULL; }
    ncs[N_DECR]++;
    return p;
}
static CEnt *nc_get(const NcBat *b, const uint32_t *vr, int bones)
{
    uint64_t key = nc_key(b, vr, bones);
    CEnt *fr;
    CEnt *e = c_find(key, b->addr, b->qwc, &fr);
    if (e) return e->st == 1 ? e : NULL;
    if (!fr) { g_reset(); c_find(key, b->addr, b->qwc, &fr); if (!fr) return NULL; }
    V1P_SCOPE(V1P_UNPACK);                         /* (--vif1prof: a chunk's first sight: its codes run, decoded) */
    const uint8_t *bytes = nc_bytes(b);
    if (!bytes) { ncs[N_LOST]++; return NULL; }
    uint32_t vout[12];
    CEnt n;
    memset(&n, 0, sizeof n);
    n.addr = b->addr; n.qwc = b->qwc; n.key = key; n.bones = (uint8_t)bones;
    int w;
    if (!nc_unpack(b, bytes, vr, vout)) w = D_COUNTS;
    else {
        nc_dec = 1;
        w = decode(nc_scr, bones, &n);
        nc_dec = 0;
        if (!g_cap_v) g_cap_v = (u32)((size_t)ff12_cchar_mb * (1u << 20) / sizeof(VtxC));
        if (w < 0 && d_nv > g_cap_v) w = D_ROOM;
    }
    memcpy(n.vregs, vout, sizeof n.vregs);
    if (w >= 0) {
        nc_why[w]++;
        if (w == D_MATS) ncs[N_MATS]++;
        n.st = 2;
        *fr = n;
        g_any = 1;
        ncs[N_DECBAD]++;
        static unsigned nl;
        if (nl++ < 20) LOG("NCOBJ f%llu: chunk %08x (%u qw, %d matrices a vertex) not decoded: %s\n", (unsigned long long)hle_frame,
                           b->addr, b->qwc, bones, why_name[w]);
        return NULL;
    }
    if (g_next_id >= CCHAR_MAX_ID || g_next_v + d_nv > g_cap_v || nb_next + n.nmat > NB_POOL) {
        g_reset();
        c_find(key, b->addr, b->qwc, &fr);
        if (!fr) return NULL;
    }
    n.st = 1;
    nb_keep(&n);
    if (n.ncvx) ncs[N_NCVX]++;
    n.id = g_next_id++;
    n.voff = g_next_v;
    n.nv = d_nv;
    n.ni = d_ni;
    g_next_v += d_nv;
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
    ncs[N_DECB]++;
    return fr;
}

static void nc_uniforms(uint8_t *d, BeNative2 *u);
/* bound() for a record's pass, the same arithmetic, with the per-matrix part shared: g = h . C of each test for a
   palette matrix depends only on the matrix, the transform / box (VU 57-60, 28) and the depth offset, so it is made
   once per record (and depth offset) and matrix, not once per chunk slot that names that matrix */
static float nb_h[7][4], nb_g[1024][7][4];
static u32 nb_tag[1024], nb_gen = 1, nb_hv, nb_hz, nb_hok;
static int nc_bound(uint8_t *d, const CEnt *e, const float *pal, const uint16_t *ixp, u32 nm, float xs, float zoff)
{
    u32 zb;
    memcpy(&zb, &zoff, 4);
    float box[3];
    for (int l = 0; l < 3; l++) box[l] = cf(qa(d, 28)[l]);
    const float m = 0.5f, mz = 0.5f, wmin = 1e-6f;
    const float cmin[7] = {0, 0, 0, 0, 0, 0, wmin};
    if (!nb_hok || nb_hv != nc_vgen || nb_hz != zb) {
        float T[4][4];
        for (int i = 0; i < 4; i++) for (int l = 0; l < 4; l++) T[i][l] = cf(qa(d, 57 + (u32)i)[l]);
        static const float A[7][4] = {{1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0}, {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}};
        float aw[7] = {-m, box[0] - m, -m, box[1] - m, -mz, box[2] - mz, 0.0f};
        for (int t = 0; t < 7; t++) {
            float a[4] = {A[t][0], A[t][1], A[t][2], A[t][3] + aw[t] + A[t][2] * zoff};
            for (int j = 0; j < 4; j++) nb_h[t][j] = a[0] * T[j][0] + a[1] * T[j][1] + a[2] * T[j][2] + a[3] * T[j][3];
        }
        nb_hv = nc_vgen; nb_hz = zb; nb_hok = 1;
        nb_gen++;
    }
    float gl[7][4];
    for (int k = 0; k < e->nmat && k < BE_CHAR_MAXMAT; k++) {
        if (!EBU(e, k)) continue;
        const float *C = pal + 16 * k;
        float (*G)[4];
        u32 j = (u32)k < nm ? ixp[k] : 0xFFFFu;
        if (j < 1024 && nb_tag[j] == nb_gen) { G = nb_g[j]; ncs[N_BCACHE]++; }
        else {
            G = j < 1024 ? nb_g[j] : gl;
            for (int t = 0; t < 7; t++) {
                const float *h = nb_h[t];
                for (int i = 0; i < 4; i++) G[t][i] = h[0] * C[4 * i] + h[1] * C[4 * i + 1] + h[2] * C[4 * i + 2];
                G[t][3] += h[3];
            }
            if (j < 1024) nb_tag[j] = nb_gen;
        }
        float cx = EB(e, k)[0] * xs;
        for (int t = 0; t < 7; t++) {
            const float *g = G[t], *h = nb_h[t];
            float ab = fabsf(g[0]) * EB(e, k)[3] + fabsf(g[1]) * EB(e, k)[4] + fabsf(g[2]) * EB(e, k)[5];
            float v = g[0] * cx + g[1] * EB(e, k)[1] + g[2] * EB(e, k)[2] + g[3] - ab;
            float err = 1e-5f * (fabsf(g[0] * cx) + fabsf(g[1] * EB(e, k)[1]) + fabsf(g[2] * EB(e, k)[2]) + fabsf(g[3]) + ab +
                                 fabsf(h[0]) + fabsf(h[1]) + fabsf(h[2]) + fabsf(h[3]));
            if (!(v > cmin[t] + err)) {
                if (!(ff12_ncut_opt() & 1)) return 0;
                float T[4][4];
                for (int i = 0; i < 4; i++) for (int l = 0; l < 4; l++) T[i][l] = cf(qa(d, 57 + (u32)i)[l]);
                return out_all(T, box, e, pal, xs, zoff) ? 2 : 0;
            }
        }
    }
    return 1;
}

/* the env-mapped strip loop's pass (see nc_bat): its two draws from the arena */
void ff12_to_gif(int path, const uint8_t *d, uint32_t nq);
static void nc_env(uint8_t *d, CEnt *e, int bok, const float *pal, int p, int bones, int rn, int gcull, const float *clip)
{
    u32 *m0 = qa(d, 0), *m1 = qa(d, 1);
    float zoff = cf(m0[3]);
    int keep = (int16_t)(m1[2] & 0xFFFF) > 0;
    BeNative2 u;
    nc_uniforms(d, &u);
    u.par[1] = rn ? 1.0f : 0.0f;
    for (int l = 0; l < 3; l++) u.env[l] = cf(qa(d, 33)[l]);
    u.env[3] = 0.0f;
    const int sph = ilw(d, 70, 0) == 0;            /* (A: the sphere map when mem[70].x is 0, B the other) */
    const float sv = ilw(d, 70, 1) ? 2.0f : 1.0f, k = cf(qa(d, 2)[0]);
    float skin[4] = {p ? -1.0f : 1.0f, (float)bones, zoff, keep ? 1.0f : 0.0f};
    if (bok == 0) ncs[N_ENVPART]++;                /* (a vertex possibly outside the box: the drop rule on) */
    for (int h = 0; h < 2; h++) {
        if (h) ff12_vif1_nc_kick(0x22);
        uint8_t ad[32];
        memcpy(ad, qa(d, 30), 16);
        const u32 *t71 = qa(d, 71);
        u32 adq[4] = {t71[h ? 2 : 0], t71[h ? 3 : 1], h ? 7u : 6u, 0x3F800000u};
        memcpy(ad + 16, adq, 16);
        ff12_to_gif(1, ad, 2);
        if (bok == 2) continue;
        const u32 *tg = qa(d, h ? 32 : 31);
        uint64_t pr = ((tg[1] >> 15) & 0x7FF & ~7u) | 3;
        int s = h ? !sph : sph;
        u.par[2] = s ? sv : 0.0f;
        u.par[3] = s ? k : 0.0f;
        uint32_t ntex = ff12_nchar_nt_on ? ff12_nchar_ntex((uint64_t)t71[h ? 2 : 0] | (uint64_t)t71[h ? 3 : 1] << 32) : 0;
        { V1P_SCOPE(V1P_B2); ff12_b2_char(pr, &u, e->id, pal, e->nmat | ((gcull ? (p ? 2 : 1) : 0) << 8), skin, e->nv, e->ni, e->ext, ntex, clip); }
        ncs[N_PASSES]++;
        ncs[N_ENV]++;
    }
}

/* the pass's mode-2 uniforms without the depth offset and the lighting flag (they go per sub-draw): the same for every
   pass of a record until VIF words run (only VU 44-60 are read once those two are zero) */
static void nc_uniforms(uint8_t *d, BeNative2 *u)
{
    static BeNative2 c;
    static u32 g;
    if (g != nc_vgen) {
        u32 *m0 = qa(d, 0), *m1 = qa(d, 1);
        u32 zw = m0[3], kz = m1[2];
        m0[3] = 0; m1[2] = 0;
        ff12_native2_uniforms(d, &c);
        m0[3] = zw; m1[2] = kz;
        g = nc_vgen;
    } else ncs[N_UCACHE]++;
    *u = c;
}
/* setup's scalar writes (mem 0-2) from VU 65 / 66 and the context: made again only when those changed */
static void nc_setup(uint8_t *d)
{
    static uint8_t key[32], out[48];
    static u32 g;
    if (g == nc_vgen && !memcmp(key, qa(d, 65), 32)) { memcpy(qa(d, 0), out, 48); ncs[N_SCACHE]++; return; }
    ff12_native2_setup_head(d);
    memcpy(key, qa(d, 65), 32);
    memcpy(out, qa(d, 0), 48);
    g = nc_vgen;
}

/* a batch whose (skin, strip) modules make no render mode 2 image this file draws (none seen in goldens 2-5: e.g. the
   skin table's actor-flag modules, 0x475a50..5c): its VIF codes made from the record - the matrices' UNPACKs, the
   chunk's bytes, MSCALF 0 and the tail - and run as a stream, so the program runs as the microcode (translated) */
static void nc_unknown(const NcBat *b, const uint16_t *ix, u32 nix)
{
    FF12_PINK_NOW();                               /* (--pinkfb) */
#ifndef HLE_VITA
    {   /* host debug FF12_NCUNKDBG=N: the first N batches' VU state (the root-flag strip loop's inputs) */
        static long dbg = -2;
        if (dbg == -2) { const char *e = getenv("FF12_NCUNKDBG"); dbg = e ? atol(e) : 0; }
        if (dbg > 0) {
            dbg--;
            uint8_t *d = ff12_vif1_vu1data();
            char s[1600]; int o = 0;
            static const u32 qs[] = {0, 1, 2, 28, 29, 30, 31, 32, 33, 62, 63, 64, 65, 66, 70, 71, 75, 76, 77, 0x22, 0x23, 0x24, 0x25};
            for (unsigned i = 0; i < sizeof qs / sizeof *qs; i++) {
                const u32 *q = qa(d, qs[i]);
                o += snprintf(s + o, sizeof s - o, " [%x] %08x %08x %08x %08x", qs[i], q[0], q[1], q[2], q[3]);
            }
            LOG("NCUNK f%llu sk %08x stp %08x addr %08x qwc %u nix %u vu %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x:%s\n",
                (unsigned long long)hle_frame, b->sk, b->stp, b->addr, b->qwc, nix, b->vu[0], b->vu[1], b->vu[2], b->vu[3],
                b->vu[4], b->vu[5], b->vu[6], b->vu[7], b->vu[8], b->vu[9], b->vu[10], b->vu[11], s);
        }
    }
#endif
    static uint32_t w[18 * 512 + 16];
    u32 n = 0;
    for (u32 k = 0; k < nix && k < 512; k++) {
        w[n++] = 0x01000404u;                      /* STCYCL 4/4, UNPACK V4-32 x4 -> 100 + 4k, the matrix */
        w[n++] = 0x6c040000u | ((100 + 4 * k) & 0x3FFu);
        const u32 *m = ix[k] < nc_paln ? nc_pal + 16u * ix[k] : nc_pal;
        memcpy(w + n, m, 64);
        n += 16;
    }
    nc_words(w, n, NULL);
    const uint8_t *by = nc_bytes(b);
    if (by) nc_words((const uint32_t *)by, 4u * b->qwc, by >= hle_ram && by < hle_ram + HLE_RAM_SIZE ? by : NULL);
    static const uint32_t tail[14] = {0x15000000u, 0, 0, 0, 0x11000000u, 0x50000001u, 0x8000u, 0, 0, 0, 0x13000000u, 0, 0, 0};
    nc_words(tail, 14, NULL);                      /* (MSCALF 0, NOP; the tail's FLUSH, DIRECT 1 + EOP tag, MSKPATH3 0) */
    nc_flush();
    ncs[N_UNKNOWN]++;
}

/* --ncunk N (default 0; host FF12_NCUNK): 1 = the root-flag strip loop (the strip table's second half, picked by
   root+0x200 bit 32: 0x4f7e40, code [0x280, 0x3fa) = render mode 2's plain strip loop with one more pass after each
   pass's kick) taken as render mode 2 (ff12_native2_kind: kind | 128) - the batch drawn as the plain loop's passes, each
   followed by its extra pass (nc_xpass) - instead of running its VIF codes through the translated microcode. Golden 9:
   the Firemane fight's boss (21 batches an object, every other vblank). The culling (0x4f8a40) and env-mapped culling
   (0x4fb6a0) root-flag loops stay on the unknown-image path (not seen). */
int ff12_ncunk_opt = -1;
int ff12_ncunk_on(void)
{
    if (ff12_ncunk_opt < 0) { const char *e = getenv("FF12_NCUNK"); ff12_ncunk_opt = e ? atoi(e) : FF12_DEF_NCUNK; }
    return ff12_ncunk_opt;
}
/* the extra pass, after the pass's kick: the 0x22 packet; an A+D packet made from the tag at mem[30] (NLOOP mem[33].w
   + 4) with TEX0_2 = mem[62].xy, CLAMP_2 = mem[62].zw, ALPHA_2 = mem[63].xy, TEST_2 = mem[63].zw; the 0x22 packet
   again; then the pass's strip again (its XYZ2 - the same triangles dropped - behind the tag at mem[32]) with each
   vertex's ST RGBA made again: S T Q = (((x, y) / w - mem[29].xy) / 512 + mem[64].x * (R n).xy, y negated) / w, 1 / w
   (R: mem[24-26], n the skinned normal), RGBA = (128, 128, 128, mem[64].w * 128 clamped to 0..255, truncated). Drawn
   by the character shader's screen mode (u_par.z 3); the texture (golden 9: the other frame buffer, 512 x 512 CT24,
   region clamp) is the GS model's */
static void nc_xpass(uint8_t *d, const CEnt *e, int bok, const float *pal, int p, int bones, int rn, const float *clip)
{
    ff12_vif1_nc_kick(0x22);
    u32 ad[20];
    memcpy(ad, qa(d, 30), 16);
    ad[0] = (ilw(d, 33, 3) + 4u) & 0xFFFFu;        /* (ISW: the 16-bit sum, the word's upper half 0) */
    const u32 *m62 = qa(d, 62), *m63 = qa(d, 63);
    const u32 q[16] = {m62[0], m62[1], 7, 0, m62[2], m62[3], 9, 0, m63[0], m63[1], 0x43, 0, m63[2], m63[3], 0x48, 0};
    memcpy(ad + 4, q, sizeof q);
    ff12_to_gif(1, (const uint8_t *)ad, 5);
    ff12_vif1_nc_kick(0x22);
    ncs[N_XPASS]++;
    if (bok == 2) return;                          /* (every vertex outside / no character shader: nothing drawn) */
    BeNative2 u;
    nc_uniforms(d, &u);
    u.par[1] = rn ? 1.0f : 0.0f;
    u.par[2] = 3.0f;
    for (int l = 0; l < 4; l++) { u.l[l] = cf(qa(d, 24)[l]); u.l[4 + l] = cf(qa(d, 25)[l]); u.l[8 + l] = cf(qa(d, 26)[l]); }
    const u32 *m64 = qa(d, 64);
    float a = cf(m64[3]) * 128.0f;                 /* (MULi by 128, MINIi 255, MAX 0, FTOI0) */
    a = a < 255.0f ? a : 255.0f;
    a = a > 0.0f ? a : 0.0f;
    u.env[0] = cf(qa(d, 29)[0]); u.env[1] = cf(qa(d, 29)[1]); u.env[2] = cf(m64[0]); u.env[3] = (float)(int)a;
    float skin[4] = {p ? -1.0f : 1.0f, (float)bones, cf(qa(d, 0)[3]), 1.0f};
    const u32 *tg = qa(d, 32);
    uint64_t prim = ((tg[1] >> 15) & 0x7FF & ~7u) | 3;
    static const float ext[4] = {0.0f, 1.0f, 0.0f, 1.0f};   /* (the texture's whole size: S T are screen positions) */
    { V1P_SCOPE(V1P_B2); ff12_b2_char(prim, &u, e->id, pal, e->nmat, skin, e->nv, e->ni, ext, 0, clip); }
    ncs[N_XDRAWN]++;
}

/* the pass's packet head (A+D TEX0_1 = mem[71].xy behind the tag at mem[30]): not sent again when the same as the last
   head of this record and no CLUT load (CLD 0) - nothing else in a record writes TEX0_1 (headers: TEST / ALPHA /
   CLAMP; the 0x22 packet: PRIM); words, an env-mapped draw or a new record forget it */
static uint8_t nc_hd[32];
static void nc_head(uint8_t *d)
{
    uint8_t h[32];
    memcpy(h, qa(d, 30), 16);
    memcpy(h + 16, qa(d, 71), 8);
    memset(h + 24, 0, 8);
    if (nc_hdv && !((qa(d, 71)[1] >> 29) & 7) && !memcmp(h, nc_hd, 32)) { ncs[N_HDSKIP]++; return; }
    ff12_native2_pass_head(d);
    memcpy(nc_hd, h, 32);
    nc_hdv = 1;
}

static void nc_bat(const NcBat *b, const uint16_t *ix, u32 nix)
{
    ncs[N_BATS]++;
    uint8_t *d = ff12_vif1_vu1data();
    memcpy(qa(d, 75), b->vu, 48);
    nc_chain(b->sk, 0);
    nc_chain(b->stp, 1);
    uint32_t vr[12];
    ff12_vif1_nc_regs(vr);
    vr[0] = 4; vr[1] = 4;                          /* (the matrices' STCYCL 4/4: the chunk's codes run from it) */
    int kind = b->msc ? nc_kind(b->sk, b->stp) : 0;
    if (kind && ff12_ncunkt_opt && ff12_ncunkt_hit(b->sk)) kind = 0;   /* (--ncunkt: debug) */
#ifndef HLE_VITA
    { static int dbg = -1; if (dbg < 0) dbg = getenv("FF12_NCDBG") ? atoi(getenv("FF12_NCDBG")) : 0;
      if ((dbg & 4) && kind == 1) kind = 0; }      /* (debug: rigid batches as an image the record does not know) */
#endif
    if (b->msc && !kind) { nc_unknown(b, ix, nix); return; }
    int bones = kind & 15;
    CEnt *e = bones ? nc_get(b, vr, bones) : NULL;
    if (e) ff12_vif1_nc_set(e->vregs);
    else {                                         /* (no decode: the registers from a scratch run, or 4/4) */
        const uint8_t *by = bones ? NULL : nc_bytes(b);
        uint32_t vo[12];
        if (by && nc_unpack(b, by, vr, vo)) ff12_vif1_nc_set(vo);
        else ff12_vif1_nc_set(vr);
    }
    if (!b->msc) { ncs[N_NOMSC]++; return; }
    ff12_vif1_nc_mscal();
    if (!kind) return;
    if (!e) { ncs[N_LOST]++; return; }
    /* every pass on the GPU: render mode 2's strip loop with the ADC word at mem[33].w (bit 15 in every pass seen) drops
       a triangle with a corner outside the box or at w <= 0, and the culling loop's back faces: the sub-draw's drop
       rule (BeCharSub.clip, on when the bound cannot rule such a vertex out) and its back-face cull. Without bit 15
       the loop drops by a corner's place in its group of 4 (none seen in goldens 2-5): drawn with the same rules,
       counted loudly (N_ADCX) */
    int cull = (kind & 16) != 0, rn = (kind & 32) != 0, gpu = ff12_b2_char_ok();
    const int adc15 = (qa(d, 33)[3] & 0x8000u) != 0;
    int gcull = cull && nc_ccull();
    if (cull && !adc15) ncs[N_ADCX]++;
    V1P_SCOPE(V1P_N2SETUP);                        /* (--vif1prof: setup, palette, bound; the B2 sends and kicks switch
                                                      to their own zones) */
    nc_setup(d);
    int np = (int16_t)ilw(d, 65, 0) > 0 ? 2 : 1;
    u32 nm = b->vu[11] & 0xFFFF, mb0 = ilw(d, 77, 2), step = 4 * ilw(d, 77, 3);
    static float pal[2][NC_MAXSLOT * 16];
    int bok[2] = {1, 1};
    for (int p = 0; p < np; p++) {
        u32 mb = (mb0 + (u32)p * step) & 0xFFFF;
        for (int k = 0; k < e->nmat; k++) {
            u32 j = (u32)p * nm + (u32)k;
            if ((u32)k < nm && j < nix && ix[j] < nc_paln) {
                const u32 *m = nc_pal + 16u * ix[j];
                for (int q = 0; q < 16; q++) pal[p][16 * k + q] = cf(m[q]);
            } else {                               /* (a slot past the batch's matrices: what VU memory holds) */
                ncs[N_STALEPAL]++;
                for (int c = 0; c < 4; c++)
                    for (int l = 0; l < 4; l++) pal[p][16 * k + 4 * c + l] = cf(qa(d, mb + 4 * (u32)k + (u32)c)[l]);
            }
        }
        bok[p] = e->ncvx || !gpu ? 0 : nc_bound(d, e, pal[p], ix + (size_t)p * nm, (u32)p * nm + nm <= nix ? nm : 0,
                                                p ? -1.0f : 1.0f, cf(qa(d, 0)[p ? 2 : 3]));
        if (!bok[p] && !cull && !adc15) ncs[N_ADCX]++;
#ifndef HLE_VITA
        { static int dbg = -1; if (dbg < 0) dbg = getenv("FF12_NCDBG") ? atoi(getenv("FF12_NCDBG")) : 0;   /* (debug: 1 all-out passes, 2 every pass with the drop rule) */
          if ((dbg & 1) && bok[p] == 2) bok[p] = 0;
          if (dbg & 2) bok[p] = 0; }
#endif
    }
    const u32 *tag = qa(d, 31);
    uint64_t prim = ((tag[1] >> 15) & 0x7FF & ~7u) | 3;
    const int xp = (kind & 128) != 0;              /* --ncunk: the root-flag strip loop, each pass followed by its extra
                                                      pass (nc_xpass) */
    const int env = (kind & 64) != 0;              /* the env-mapped strip loop: each pass drawn twice, A with TEX0_1 =
                                                      mem[71].xy and the tag at mem[31], then (after the packet at 0x22) B
                                                      with TEX0_2 = mem[71].zw and the tag at mem[32]; one of them S T from
                                                      the UV table, the other from the sphere map (mem[70].x: which) */
    for (int p = 0; p < np; p++) {
        if (p) {                                   /* the second pass's state, as native2's m2_exec leaves it */
            u32 *m0 = qa(d, 0), *m1 = qa(d, 1), *m77 = qa(d, 77);
            u32 v1x = qa(d, 71)[0];
            if (cull) m0[1] = 0;
            m0[0] = 0;
            float z = cf(m0[2]);
            memcpy(&m0[3], &z, 4);
            u32 w = m1[3];
            m1[2] = w;
            m1[3] = v1x;
            m77[2] = (ilw(d, 77, 2) + 4 * ilw(d, 77, 3)) & 0xFFFF;
            float mone = -1.0f;
            memcpy(&m1[0], &mone, 4);
            ff12_vif1_nc_kick(0x22);
        }
        const float clip[4] = {cf(qa(d, 28)[0]), cf(qa(d, 28)[1]), cf(qa(d, 28)[2]), bok[p] ? 0.0f : 1.0f};
        if (!gpu) ncs[N_NOB2]++;                   /* (no character shader: the GS state as drawn, nothing drawn) */
        if (env) { nc_hdv = 0; nc_env(d, e, gpu ? bok[p] : 2, pal[p], p, bones, rn, gcull, clip); continue; }
        nc_head(d);
        if (gpu && bok[p] == 2) ncs[N_OUTP]++;
        else if (gpu) {
            if (!bok[p]) ncs[N_DROPP]++;
            BeNative2 u;
            u32 *m0 = qa(d, 0), *m1 = qa(d, 1);
            float zoff = cf(m0[3]);
            int keep = (int16_t)(m1[2] & 0xFFFF) > 0;
            nc_uniforms(d, &u);
            u.par[1] = rn ? 1.0f : 0.0f;
            float skin[4] = {p ? -1.0f : 1.0f, (float)bones, zoff, keep ? 1.0f : 0.0f};
            uint32_t ntex = ff12_nchar_nt_on ? ff12_nchar_ntex((uint64_t)qa(d, 71)[0] | (uint64_t)qa(d, 71)[1] << 32) : 0;
            { V1P_SCOPE(V1P_B2); ff12_b2_char(prim, &u, e->id, pal[p], e->nmat | ((gcull ? (p ? 2 : 1) : 0) << 8), skin, e->nv, e->ni, e->ext, ntex, clip); }
            ncs[N_PASSES]++;
            if (gcull) ncs[N_GCULL]++;
        }
        if (xp) nc_xpass(d, e, gpu ? bok[p] : 2, pal[p], p, bones, rn, clip);
    }
    ncs[N_DRAWN]++;
}

int ff12_ncobj_rec(const void *rec, uint32_t nb, uint64_t frame)
{
    const NcHdr *h = (const NcHdr *)rec;
    if (h->kind != CR_NCOBJ) return 0;
    (void)frame;
    V1P_SCOPE(V1P_C3B);                            /* (--vif1prof) */
    ncs[N_RECS]++;
    nc_vgen++;                                     /* (other producers ran since the last record) */
    nc_adn[0] = nc_adn[1] = 0;
    nc_hdv = 0;
    if (c_state <= 0) ff12_cchar_mode();
    if (!(h->flags & 1)) nc_paln = 0;
    nc_ndef = 0;
    nc_wn = 0;
    nc_sgn = 0;
    const uint8_t *p = (const uint8_t *)(h + 1), *end = (const uint8_t *)rec + nb;
    while (p + sizeof(NcIt) <= end) {
        const NcIt *it = (const NcIt *)p;
        const uint8_t *q = (const uint8_t *)(it + 1);
        size_t len;
        switch (it->t) {
        case NI_WORDS:
            len = 4u * (size_t)it->n;
            nc_words((const uint32_t *)q, it->n, it->a ? hle_ram + (it->a & (HLE_RAM_SIZE - 1)) : NULL);
            break;
        case NI_NTEX: len = 16u * (size_t)it->n; ff12_nchar_ntab(q, it->n); break;
        case NI_PAL:
            len = 64u * (size_t)it->n;
            if (nc_paln + it->n <= 1024) { memcpy(nc_pal + 16u * nc_paln, q, len); nc_paln += it->n; }
            break;
        case NI_VU: {                              /* STCYCL + UNPACK V4-32 (CL = WL): VU memory written as the codes would */
            len = 16u * (size_t)it->n;
            nc_flush();
            uint32_t r[12];
            ff12_vif1_nc_regs(r);
            r[0] = it->a & 0xFF; r[1] = it->a >> 8;
            ff12_vif1_nc_set(r);
            uint8_t *vd = ff12_vif1_vu1data();
            for (u32 k = 0; k < it->n; k++) memcpy(vd + 16u * ((it->b + k) & 0x3FF), q + 16u * k, 16);
            ff12_vu1_stats[4] += it->n;
            ncs[N_VUIT]++;
            break;
        }
        case NI_AD: {                              /* DIRECT: the A+D packet to the GIF as vif1_cmd hands it on */
            len = 16u * (size_t)it->n;
            nc_flush();
            /* the skin group's TEST pair and the material's ALPHA / CLAMP pairs again with the same values (sent after
               every batch when root+0x200 bit 32): nothing between them in a record writes those registers (the packet
               heads write TEX0, the 0x22 packet PRIM), so the GS's state is already these values - not sent */
            int sl = -1;
            if (it->n >= 2 && it->n <= 8) {
                u32 r = q[16 + 8];
                sl = r == 0x47 || r == 0x48 ? 0 : r == 0x42 || r == 0x43 || r == 0x08 || r == 0x09 ? 1 : -1;
            }
            if (sl >= 0 && nc_adn[sl] == it->n && !memcmp(nc_adl[sl], q, len)) { ncs[N_ADSKIP]++; break; }
            if (sl >= 0) { nc_adn[sl] = it->n; memcpy(nc_adl[sl], q, len); }
            extern const uint8_t *ff12_direct_buf, *ff12_direct_src;
            ff12_direct_buf = q; ff12_direct_src = q;
            ff12_to_gif(2, q, it->n);
            ff12_direct_buf = ff12_direct_src = NULL;
            ncs[N_ADIT]++;
            break;
        }
        case NI_MPG:
            len = 0;
            nc_flush();                            /* (in order with the words before it) */
            nc_mpgs(it->a, it->n, it->a, 2);
            break;
        case NI_DEF:
            len = 16u * (size_t)it->n;
            if (nc_ndef < 64) nc_def[nc_ndef++] = it;
            ncs[N_DEFS]++;
            break;
        case NI_BAT:
            len = sizeof(NcBat) + 2u * (size_t)it->n;
            nc_flush();
            nc_bat((const NcBat *)q, (const uint16_t *)(q + sizeof(NcBat)), it->n);
            break;
        default:
            LOG("NCOBJ: unknown item %u\n", it->t);
            return 1;
        }
        p = q + ((len + 15u) & ~(size_t)15u);
    }
    nc_flush();
    ff12_nchar_ntab(NULL, 0);
    return 1;
}

void ff12_ncobj_stats(void)
{
    static uint64_t last;
    if (!ncs[N_RECS] || hle_frame < last + 600) return;
    last = hle_frame;
    LOG("NCOBJ f%llu: records %llu, batches %llu (no MSCAL %llu), drawn %llu: GPU passes %llu, all-out passes %llu, "
        "passes with the drop rule (a vertex maybe outside) %llu (strip loop without ADC bit 15 %llu); unknown image (run as VIF codes) %llu, chunk lost %llu (RAM changed %llu); chunks: DEFs sent %llu, "
        "decoded from DEF %llu / RAM %llu, not decodable %llu; chain MPGs %llu (held %llu); stale palette slots %llu; no B2 %llu; "
        "VIF words %llu; chunks with weights not convex %llu; GPU-culled passes %llu; env-mapped draws %llu (a vertex maybe "
        "outside: %llu); header items: VU %llu, A+D %llu (the same again, not sent %llu); cached: uniforms %llu, setup %llu; "
        "packet heads the same again, not sent %llu; bound: matrix terms reused %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)ncs[N_RECS], (unsigned long long)ncs[N_BATS],
        (unsigned long long)ncs[N_NOMSC], (unsigned long long)ncs[N_DRAWN], (unsigned long long)ncs[N_PASSES],
        (unsigned long long)ncs[N_OUTP], (unsigned long long)ncs[N_DROPP], (unsigned long long)ncs[N_ADCX],
        (unsigned long long)ncs[N_UNKNOWN], (unsigned long long)ncs[N_LOST],
        (unsigned long long)ncs[N_RAMBAD], (unsigned long long)ncs[N_DEFS], (unsigned long long)ncs[N_DECB],
        (unsigned long long)ncs[N_DECR], (unsigned long long)ncs[N_DECBAD], (unsigned long long)ncs[N_MPG],
        (unsigned long long)ncs[N_MPGSKIP], (unsigned long long)ncs[N_STALEPAL], (unsigned long long)ncs[N_NOB2],
        (unsigned long long)ncs[N_WORDS], (unsigned long long)ncs[N_NCVX], (unsigned long long)ncs[N_GCULL],
        (unsigned long long)ncs[N_ENV], (unsigned long long)ncs[N_ENVPART], (unsigned long long)ncs[N_VUIT], (unsigned long long)ncs[N_ADIT], (unsigned long long)ncs[N_ADSKIP],
        (unsigned long long)ncs[N_UCACHE], (unsigned long long)ncs[N_SCACHE], (unsigned long long)ncs[N_HDSKIP], (unsigned long long)ncs[N_BCACHE]);
    if (ncs[N_XPASS]) LOG("NCOBJ f%llu: --ncunk: root-flag extra passes %llu, drawn %llu\n", (unsigned long long)hle_frame,
                          (unsigned long long)ncs[N_XPASS], (unsigned long long)ncs[N_XDRAWN]);
    LOG("NCOBJ f%llu: chunks not decodable by reason:", (unsigned long long)hle_frame);
    for (int k = 0; k < D_N; k++) if (nc_why[k]) LOG(" %s %llu", why_name[k], (unsigned long long)nc_why[k]);
    LOG("; ids %u, arena vertices %u of %u, slot boxes %u of %u (most %u)\n", g_next_id, g_next_v, g_cap_v, nb_next, NB_POOL, nb_high);
}
