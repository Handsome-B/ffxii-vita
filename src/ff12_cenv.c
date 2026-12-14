/* ff12_cenv.c - option C, stage C2-lite (--cenv N): the environment's plain meshes from geometry cached once per
 * area. The design, the records and the fallbacks: ff12_cenv.h. This file: the game's thread (the env draw's pass list,
 * the REF taken in hle_pack_gfx, the mesh decoded once, the ids and the arena room) and the VIF1 side's mesh store and
 * --cenv 2 check (the DRAW record itself is ff12_vif1.c's: it needs the VIF / VU state). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "ff12_gpu.h"
#include "ff12_cenv.h"
#include "ff12_loudfb.h"
#include "ff12_intake.h"
#include "ff12_eep.h"

int ff12_cenv_opt = -1;
int ff12_cenv_mb = 4;
static int c_state = -1;
FF12_HOT int ff12_cenv_mode(void)
{
    if (c_state >= 0) return c_state;
    const char *e = getenv("FF12_CENV");
    int m = ff12_cenv_opt >= 0 ? ff12_cenv_opt : e ? atoi(e) : FF12_DEF_CENV;
    const char *mb = getenv("FF12_CENVMB");
    if (mb) ff12_cenv_mb = atoi(mb);
    if (ff12_cenv_mb < 1) ff12_cenv_mb = 1;
    if (ff12_cenv_mb > 64) ff12_cenv_mb = 64;
    extern int ff12_native_vs_opt;
    if (m > 0 && ff12_native_vs_opt == 0) {        /* (the path stands for --nativevs's draws) */
        LOG("CENV: --cenv %d needs --nativevs 1: off\n", m);
        m = 0;
    }
    c_state = m <= 0 ? 0 : m >= 2 ? 2 : 1;
    if (c_state)
        LOG("CENV: --cenv %d: the environment's plain meshes %s (arena %d MB)\n", c_state,
            c_state == 2 ? "predicted and checked against the VU1 path (check, nothing changes)"
                         : "drawn from geometry cached once per area", ff12_cenv_mb);
    return c_state;
}

int ff12_cenvn_opt = -1;
static int n_state = -1;
int ff12_cenvn_mode(void)
{
    if (n_state >= 0) return n_state;
    const char *e = getenv("FF12_CENVN");
    int m = ff12_cenvn_opt >= 0 ? ff12_cenvn_opt : e ? atoi(e) : FF12_DEF_CENVN;
    if (m > 0 && ff12_cenv_mode() != 1) {
        LOG("CENVN: --cenvn %d needs --cenv 1 (the kind-3 DRAW path): off\n", m);
        m = 0;
    }
    n_state = m <= 0 ? 0 : m >= 2 ? 2 : 1;
    if (n_state)
        LOG("CENVN: --cenvn %d: the environment's textures %s\n", n_state,
            n_state == 2 ? "decoded from their descriptors and compared with the GS model's (check, nothing changes)"
                         : "native (decoded once per area from their descriptors; their uploads cut)");
    return n_state;
}

static uint64_t fnv64(const void *p, size_t n, uint64_t h)
{
    const uint8_t *b = p;
    for (size_t k = 0; k < n; k++) h = (h ^ b[k]) * 0x100000001B3ull;
    return h;
}

/* ================================================================== the game's thread */
/* --- the mesh's VIF stream, decoded (the batches as run_vs reads them from VU1 memory, T = TOP + 2) --------------- */
#define MAXV 65535u
static CenvBatch d_b[CENV_MAX_BATCH];
static CenvStrip d_s[CENV_MAX_BATCH * 8];
static VtxN d_v[16384];
static uint16_t d_i[3 * 16384];
static uint32_t d_nb, d_ns, d_nv, d_ni, d_flags, d_nost;
static uint16_t d_cl, d_wl;
static uint64_t g_why[8];                          /* why a mesh is not taken (the log) */
enum { W_FORMAT, W_TAGS, W_DATA, W_Q, W_ROOM, W_STRIP };
FF12_FB(wfmt, "cenv: mesh not taken (format)", g_why[W_FORMAT])
FF12_FB(wtags, "cenv: mesh not taken (tags)", g_why[W_TAGS])
FF12_FB(wdata, "cenv: mesh not taken (data)", g_why[W_DATA])
FF12_FB(wq, "cenv: mesh not taken (Q)", g_why[W_Q])
FF12_FB(wroom, "cenv: mesh not taken (room)", g_why[W_ROOM])
FF12_FB(wstrip, "cenv: mesh not taken (strip)", g_why[W_STRIP])

static uint32_t vm2[2][1024][4];                   /* VU1 data memory relative to TOPS, as the stream writes it: per
                                                      buffer (TOPS alternates at each MSCNT: batch s writes buffer s & 1) */
static uint32_t vw2[2][1024];                      /* the batch that wrote each quadword */
#define vm vm2[(ser - 1) & 1]
#define vw vw2[(ser - 1) & 1]
/* a quadword batch ser reads: written by it, or by an earlier batch of the same buffer (the double buffer's stale
   data the program reads again: a static mesh's own earlier batch, the same on every draw) */
#define VW_OK(x) (vw[x] != 0 && vw[x] <= ser)

static float f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* the batch the stream has unpacked (serial ser): its strips, vertices, triangles; 0 = not as run_vs takes it */
static int dec_batch(uint32_t ser)
{
    const uint32_t T = 2;
    if (!VW_OK(T)) { g_why[W_DATA]++; FF12_PINK_XFER(); return 0; }
    uint32_t n = vm[T][3] & 0xFFFF;
    if (!n || d_nb >= CENV_MAX_BATCH) { g_why[W_ROOM]++; FF12_PINK_XFER(); return 0; }
    uint32_t jj = 0, kk = 0, s0 = d_ns;
    for (; jj < n; kk++) {                         /* the strip tags (run_vs's test, and they add up to n exactly) */
        if (T + kk >= 1024 || !VW_OK(T + kk)) { g_why[W_DATA]++; FF12_PINK_XFER(); return 0; }
        const uint32_t *tag = vm[T + kk];
        uint32_t nloop = tag[0] & 0x7FFF;
        if (!nloop || nloop > 1000 || kk > 255 || !((tag[1] >> 14) & 1) || ((tag[1] >> 26) & 3) != 0 ||
            (tag[1] >> 28) != 3 || (tag[2] & 0xFFF) != 0x412) { g_why[W_TAGS]++; FF12_PINK_XFER(); return 0; }
        uint32_t prim = (tag[1] >> 15) & 0x7FF, type = prim & 7;
        if (nloop < 3 || type < 3 || type > 5) { g_why[W_STRIP]++; FF12_PINK_XFER(); return 0; }
        if (d_ns >= sizeof d_s / sizeof d_s[0]) { g_why[W_ROOM]++; FF12_PINK_XFER(); return 0; }
        d_s[d_ns].nloop = (uint16_t)nloop;
        d_s[d_ns].prim = (uint16_t)prim;
        d_ns++;
        jj += nloop;
    }
    if (jj != n) { g_why[W_TAGS]++; FF12_PINK_XFER(); return 0; }   /* (run_vs hands on nloop vertices of the last strip as they are) */
    if (d_nv + n > sizeof d_v / sizeof d_v[0] || d_nv + n > MAXV) { g_why[W_ROOM]++; FF12_PINK_XFER(); return 0; }
    CenvBatch *b = &d_b[d_nb];
    b->v0 = (uint16_t)d_nv; b->nv = (uint16_t)n; b->s0 = (uint16_t)s0; b->ns = (uint16_t)(d_ns - s0);
    b->ext[0] = b->ext[2] = 1e30f; b->ext[1] = b->ext[3] = -1e30f;
    for (uint32_t j = 0; j < n; j++) {
        uint32_t ac = T + 8 + j, ap = T + 40 + j, as = T + 104 + j;
        if (as >= 1024 || !VW_OK(ac) || !VW_OK(ap)) { g_why[W_DATA]++; FF12_PINK_XFER(); return 0; }
        static const uint32_t st0[4] = {0, 0, 4096, 0};   /* (no ST unpacked: an untextured mesh's - the item must be
                                                      untextured to be drawn from it, d_nost) */
        const uint32_t *pc = vm[ac], *pp = vm[ap], *ps = VW_OK(as) ? vm[as] : (d_nost = 1, st0);
        if ((int32_t)ps[2] != 4096) { g_why[W_Q]++; FF12_PINK_XFER(); return 0; }   /* Q = 1: the S / T extents need no division */
        VtxN *o = &d_v[d_nv + j];                  /* as run_vs (its scalar form) */
        o->x = f32(pp[0]); o->y = f32(pp[1]); o->z = f32(pp[2]); o->w = f32(pp[3]);
        for (int q = 0; q < 4; q++) {
            int32_t cc = (int32_t)pc[q];
            o->c[q] = (uint8_t)(cc < 0 ? 0 : cc > 255 ? 255 : cc);
        }
        o->s = (float)(int32_t)ps[0] / 4096.0f;
        o->t = (float)(int32_t)ps[1] / 4096.0f;
        o->q = (float)(int32_t)ps[2] / 4096.0f;
        if (o->s < b->ext[0]) b->ext[0] = o->s;
        if (o->s > b->ext[1]) b->ext[1] = o->s;
        if (o->t < b->ext[2]) b->ext[2] = o->t;
        if (o->t > b->ext[3]) b->ext[3] = o->t;
    }
    uint32_t pick[3];
    cenv_picks(vm[T + 40], 16, n, pick);
    for (int k = 0; k < 3; k++) memcpy(b->pick[k], vm[T + 40 + pick[k]], 16);
    b->i0 = d_ni;
    uint32_t base = d_nv;
    for (uint32_t s = s0; s < d_ns; s++) {         /* the triangles as B2 (m1_add) makes them, mesh-local */
        uint32_t nl = d_s[s].nloop, type = d_s[s].prim & 7, ntri = type == 3 ? nl / 3 : nl - 2;
        if (d_ni + 3 * ntri > sizeof d_i / sizeof d_i[0]) { g_why[W_ROOM]++; FF12_PINK_XFER(); return 0; }
        uint16_t *o = d_i + d_ni;
        for (uint32_t t = 0; t < ntri; t++, o += 3) {
            if (type == 3) { o[0] = (uint16_t)(base + 3 * t); o[1] = (uint16_t)(base + 3 * t + 1); o[2] = (uint16_t)(base + 3 * t + 2); }
            else if (type == 5) { o[0] = (uint16_t)base; o[1] = (uint16_t)(base + t + 1); o[2] = (uint16_t)(base + t + 2); }
            else { o[0] = (uint16_t)(base + t); o[1] = (uint16_t)(base + t + 1); o[2] = (uint16_t)(base + t + 2); }
        }
        d_ni += 3 * ntri;
        base += nl;
    }
    b->ni = d_ni - b->i0;
    d_nv += n;
    d_nb++;
    return 1;
}

/* the whole stream (qwc quadwords at p): STCYCL, UNPACK V4-32 / V4-16 / V4-8 (no mask, to TOPS) and one MSCNT per
   batch, FLUSHes and NOPs; 0 = something else */
static int dec_mesh(const uint8_t *p, uint32_t qwc)
{
    const uint32_t *w = (const uint32_t *)p;
    uint32_t nw = 4 * qwc, i = 0, ser = 1, cl = 0, wl = 0, cyc = 0;
    d_nb = d_ns = d_nv = d_ni = 0;
    memset(vw2, 0, sizeof vw2);
    d_nost = 0;
    while (i < nw) {
        uint32_t c = w[i], cmd = (c >> 24) & 0xFF, num = (c >> 16) & 0xFF, imm = c & 0xFFFF;
        switch (cmd) {
        case 0x00: case 0x10: case 0x11: case 0x13: i++; continue;   /* NOP, FLUSHE / FLUSH / FLUSHA */
        case 0x01: cl = imm & 0xFF; wl = (imm >> 8) & 0xFF; cyc = 1; i++; continue;
        case 0x17: if (!dec_batch(ser)) return 0; ser++; i++; continue;   /* MSCNT */
        default: break;
        }
        uint32_t f = cmd & 0x6F;                   /* (bit 4 is the mask: not taken) */
        if (cmd < 0x60 || cmd > 0x7F || (cmd & 0x10) || (f != 0x6C && f != 0x6D && f != 0x6E) || !cyc || cl != wl || !cl ||
            !(imm & 0x8000)) { g_why[W_FORMAT]++; FF12_PINK_XFER(); return 0; }
        uint32_t n = num ? num : 256, usn = (imm >> 14) & 1, a = imm & 0x3FF;
        uint32_t vb = f == 0x6C ? 16 : f == 0x6D ? 8 : 4, words = (n * vb + 3) / 4;
        if (i + 1 + words > nw || a + n > 1024) { g_why[W_FORMAT]++; FF12_PINK_XFER(); return 0; }
        const uint8_t *src = (const uint8_t *)(w + i + 1);
        for (uint32_t k = 0; k < n; k++) {         /* as ff12_vif1.c's UNPACK (MODE 0: checked on the VIF1 side) */
            uint32_t *q = vm[a + k];
            if (f == 0x6C) memcpy(q, src + 16 * k, 16);
            else if (f == 0x6D) {
                int16_t h[4];
                memcpy(h, src + 8 * k, 8);
                for (int e = 0; e < 4; e++) q[e] = usn ? (uint16_t)h[e] : (uint32_t)(int32_t)h[e];
            } else {
                const uint8_t *b = src + 4 * k;
                for (int e = 0; e < 4; e++) q[e] = usn ? b[e] : (uint32_t)(int32_t)(int8_t)b[e];
            }
            vw[a + k] = ser;
        }
        i += 1 + words;
    }
    if (!d_nb) { g_why[W_FORMAT]++; FF12_PINK_XFER(); return 0; }
    d_cl = (uint16_t)cl; d_wl = (uint16_t)wl;
    d_flags = CF_ATTR_SAME;
    for (uint32_t s = 1; s < d_ns; s++)
        if ((d_s[s].prim ^ d_s[0].prim) & (16 | 64 | 256 | 512)) d_flags &= ~(uint32_t)CF_ATTR_SAME;
    return 1;
}

/* --- the ids, the arena room, the meshes' identity ---------------------------------------------------------------- */
typedef struct { uint32_t addr, qwc, id, nv, hcall; uint64_t sh, fh; uint8_t st, nost; } GEnt;   /* nost: no ST data (untextured items only) */   /* st: 0 empty, 1 ok, 2 not taken, 3 gone */
#define GN 16384
static GEnt gt[GN];
/* --nenvloop 1 (lane NENVLOOP 2026-12-13): g_live[s] = (gt[s].st == 1), kept at every st change, so the rotating whole-data
   check walks 2048 bytes instead of 2048 GEnt slots (~96 KB of a mostly empty table, cold: the device's "nenv begin"
   ~0.3 ms a drawn frame in MQ). The same slots in the same order with the same k / done accounting: exact. */
static uint8_t g_live[GN];
extern int ff12_nenvloop;
static uint32_t g_next_id, g_next_v, g_cap_v, g_rot;
static uint64_t g_cnt[16];
enum { G_DEF, G_RESET, G_HIT, G_SAMPLE_CHG, G_FULL_CHG, G_BAD, G_DRAW, G_ITEMS, G_PLAIN, G_CALLS, G_LOST, G_SKIPBAD,
       G_MAPLOAD, G_AREA, G_STALE };
static int g_verify = -1;                          /* host FF12_CENV_VERIFY=1: every hit hashed whole (debug) */
static int g_any;                                  /* an entry made since the last RESET */
static uint64_t g_frame_items, g_frame_plain, g_frame_taken, g_frame_bad;
static uint32_t gslot(uint32_t addr, uint32_t qwc) { uint32_t k = addr * 0x9E3779B1u ^ qwc * 0x85EBCA77u; return (k ^ (k >> 15)) & (GN - 1); }
/* --dmaoff 1: the sample hash (a REF'd mesh / a texture unchanged?) cheap on the game thread - the same 16 quadwords,
   8 bytes a step instead of 1 (each step bijective: any one changed word changes the hash) and the sample positions in
   32-bit arithmetic (no 64-bit division: a library call on the Vita). Only ever compared with itself. */
int ff12_dmaoff = FF12_DEF_DMAOFF;
static uint64_t sample_hash_fast(const uint8_t *p, uint32_t qwc)
{
    uint64_t h = 0xCBF29CE484222325ull ^ qwc;
    uint32_t m = qwc > 1 ? qwc - 1 : 0;
    for (uint32_t k = 0; k < 16; k++) {
        uint64_t w[2];
        memcpy(w, p + 16 * (size_t)(k * m / 15u), 16);
        h = (h ^ w[0]) * 0x100000001B3ull;
        h = (h ^ w[1]) * 0x100000001B3ull;
    }
    return h ^ (h >> 31);
}
static uint64_t sample_hash(const uint8_t *p, uint32_t qwc)
{
    if (ff12_dmaoff) return sample_hash_fast(p, qwc);
    uint64_t h = 0xCBF29CE484222325ull ^ qwc;
    for (uint32_t k = 0; k < 16; k++) {
        uint32_t q = qwc > 1 ? (uint32_t)((uint64_t)k * (qwc - 1) / 15) : 0;
        h = fnv64(p + 16 * (size_t)q, 16, h);
    }
    return h;
}
static void t_reset(void);
static void g_reset(void)
{
    memset(gt, 0, sizeof gt);
    memset(g_live, 0, sizeof g_live);
    t_reset();
    g_next_id = g_next_v = 0;
    g_any = 0;
    CenvRec r;
    memset(&r, 0, sizeof r);
    r.kind = CR_RESET;
    ff12_cenv_emit(&r, sizeof r);
    g_cnt[G_RESET]++;
}
static GEnt *g_find(uint32_t addr, uint32_t qwc)
{
    for (uint32_t k = 0, s = gslot(addr, qwc); k < GN; k++, s = (s + 1) & (GN - 1)) {
        GEnt *e = &gt[s];
        if (!e->st) return NULL;
        if (e->st != 3 && e->addr == addr && e->qwc == qwc) return e;
    }
    return NULL;
}
static GEnt *g_new(uint32_t addr, uint32_t qwc)
{
    for (uint32_t k = 0, s = gslot(addr, qwc); k < GN; k++, s = (s + 1) & (GN - 1))
        if (gt[s].st == 0 || gt[s].st == 3) return &gt[s];
    return NULL;
}
static uint8_t *def_buf;
static size_t def_cap;
/* the mesh at addr (qwc quadwords) as an id: decoded and defined the first time (or after its data changed); NULL:
   not taken (its REF goes on) */
/* --nenv's game-thread cost: a cached mesh's / texture's 16-quadword sample hash (16 scattered reads: cache misses on the
   Vita) once every HASH_EVERY env draws, not at every use. What it guards against stays guarded: a map load drops every
   id (the set-up hook, the map object's tables), the rotating whole-data checks cover the rest; a sample-visible change
   is now seen up to HASH_EVERY draws (8 frames) later. Animated CLUTs are still compared every draw (a word hash). */
#define HASH_EVERY 16u
static uint64_t hash_words(const uint8_t *p, uint32_t n)
{
    uint64_t h = 0xCBF29CE484222325ull ^ n;
    for (uint32_t k = 0; k + 8 <= n; k += 8) { uint64_t w; memcpy(&w, p + k, 8); h = (h ^ w) * 0x100000001B3ull; h ^= h >> 29; }
    return h;
}
static GEnt *g_mesh(uint32_t addr, uint32_t qwc)
{
    const uint8_t *p = hle_ram + (addr & (HLE_RAM_SIZE - 1));
    if ((addr & (HLE_RAM_SIZE - 1)) + 16ull * qwc > HLE_RAM_SIZE || !qwc) return NULL;
    GEnt *e = g_find(addr, qwc);
    if (e && e->st == 1 && (uint32_t)g_cnt[G_CALLS] - e->hcall < HASH_EVERY) { g_cnt[G_HIT]++; return e; }   /* (its sample
                                                      hash checked within the last HASH_EVERY env draws: see below) */
    uint64_t sh = sample_hash(p, qwc);
    if (e) e->hcall = (uint32_t)g_cnt[G_CALLS];
    if (e && e->sh == sh) {
        if (e->st == 2) { g_cnt[G_SKIPBAD]++; return NULL; }
        if (g_verify < 0) { const char *v = getenv("FF12_CENV_VERIFY"); g_verify = v ? atoi(v) : 0; }
        if (!g_verify || ff12_img_hash(p, 16 * (size_t)qwc) == e->fh) {
            g_cnt[G_HIT]++;
            return e;
        }
        static unsigned n;                         /* (FF12_CENV_VERIFY: a hit that would have drawn stale geometry) */
        if (n++ < 40) LOG("CENV f%llu: VERIFY: mesh %08x (%u quadwords, id %u) changed under an equal sample: defined again\n",
                          (unsigned long long)hle_frame, addr, qwc, e->id);
        g_cnt[G_STALE]++;
        e->st = 3; g_live[e - gt] = 0;
    } else if (e) { g_cnt[G_SAMPLE_CHG]++; e->st = 3; g_live[e - gt] = 0; }   /* its data changed: defined again */
    if (!dec_mesh(p, qwc)) {
        g_cnt[G_BAD]++;
        GEnt *b = g_new(addr, qwc);
        if (b) { b->addr = addr; b->qwc = qwc; b->sh = sh; b->st = 2; b->id = ~0u; g_any = 1; }
        return NULL;
    }
    if (!g_cap_v) g_cap_v = (uint32_t)((size_t)ff12_cenv_mb * (1u << 20) / sizeof(VtxN));
    if (d_nv > g_cap_v) return NULL;
    if (g_next_id >= CENV_MAX_ID || g_next_v + d_nv > g_cap_v) g_reset();
    e = g_new(addr, qwc);
    if (!e) { g_reset(); e = g_new(addr, qwc); if (!e) return NULL; }
    e->addr = addr; e->qwc = qwc; e->sh = sh; e->fh = ff12_img_hash(p, 16 * (size_t)qwc); e->st = 1; g_live[e - gt] = 1; e->nost = (uint8_t)d_nost;
    e->hcall = (uint32_t)g_cnt[G_CALLS];
    e->id = g_next_id++; e->nv = d_nv;
    g_any = 1;
    uint32_t nb = cenv_def_bytes(d_nb, d_ns, d_nv, d_ni);
    if (nb > def_cap) { free(def_buf); def_cap = nb + 65536; def_buf = malloc(def_cap); if (!def_buf) abort(); }
    CenvRec *r = (CenvRec *)def_buf;
    memset(r, 0, sizeof *r);
    r->kind = CR_DEFINE; r->id = e->id; r->addr = addr; r->qwc = qwc; r->voff = g_next_v;
    r->nv = d_nv; r->ni = d_ni; r->nb = d_nb; r->ns = d_ns; r->flags = d_flags; r->cl = d_cl; r->wl = d_wl;
    uint8_t *o = (uint8_t *)(r + 1);
    memcpy(o, d_b, d_nb * sizeof *d_b); o += d_nb * sizeof *d_b;
    memcpy(o, d_s, d_ns * sizeof *d_s); o += d_ns * sizeof *d_s;
    memcpy(o, d_v, d_nv * sizeof *d_v); o += d_nv * sizeof *d_v;
    memcpy(o, d_i, d_ni * 2u); o += d_ni * 2u;
    memset(o, 0, (size_t)(def_buf + nb - o));
    g_next_v += d_nv;
    ff12_cenv_emit(r, nb);
    g_cnt[G_DEF]++;
    return e;
}
/* the defined meshes in turn, hashed whole, about 32 KB a call (TEXMGR's guard (c); ~1.5 MB of an area in ~50 calls):
   a write the samples missed. It drops every id, not only that one: what changes a mesh under its sample is a load
   over the area's meshes (the map set-up / table check below catches those first), and the rest of the area must not
   be drawn stale while the turn comes round to it. (One mesh a call took ~1000 calls, seconds on the device.) */
#define ROT_BYTES 32768u
/* --rotpf 1 (batch 3 J5): the rotating whole-data checks' hashes (g_rotate, t_rotate: ~32 KB of meshes and up to a
   whole texture per call, cold) with the lines 256-512 bytes ahead asked for first (ff12_intake.c's hash_pf): the same
   arithmetic, the same values */
extern int ff12_rotpf;
static uint64_t rot_hash(const uint8_t *p, size_t len)
{
    if (ff12_rotpf) {
        const size_t nw = len / 8;
        uint64_t H = FF12_IMG_H0;
        size_t i = 0;
        for (; i + 32 <= nw; i += 32) {
            for (int k = 256; k < 512; k += 32) __builtin_prefetch(p + 8 * i + k);
            H = ff12_img_hash_words(H, p + 8 * i, 32);
        }
        H = ff12_img_hash_words(H, p + 8 * i, nw - i);
        return ff12_img_hash_tail(H, p + (len & ~(size_t)7), len & 7);
    }
    return ff12_img_hash(p, len);
}
static void g_rotate(void)
{
    uint32_t done = 0;
    for (uint32_t k = 0; k < 2048 && done < ROT_BYTES; k++) {
        if (ff12_nenvloop & 1) {                   /* (the empty slots 4 at a time where aligned) */
            while (k + 4 <= 2048 && !(g_rot & 3)) { uint32_t w; memcpy(&w, &g_live[g_rot & (GN - 1)], 4); if (w) break; g_rot += 4; k += 4; }
            if (k >= 2048) break;
            if (!g_live[g_rot & (GN - 1)]) { g_rot++; continue; }
        }
        GEnt *e = &gt[g_rot++ & (GN - 1)];
        if (e->st != 1) continue;
        const uint8_t *p = hle_ram + (e->addr & (HLE_RAM_SIZE - 1));
        done += 16u * e->qwc;
        if (rot_hash(p, 16 * (size_t)e->qwc) != e->fh) {
            static unsigned n;
            g_cnt[G_FULL_CHG]++;
            if (n++ < 40) LOG("CENV f%llu: mesh %08x (%u quadwords, id %u) changed under its sample: every id dropped\n",
                              (unsigned long long)hle_frame, e->addr, e->qwc, e->id);
            g_reset();
            return;
        }
    }
}

/* --- the area: a map load drops every id (RESET) ---------------------------------------------------------------------
   A new area's meshes are loaded over the old one's: the same addresses, often the same lengths, so neither the key
   (address, quadwords) nor the 16-quadword sample tells them apart, and the rotating whole-data check (one mesh a call)
   catches each only after it was drawn stale for seconds (device 1023-1717: no room after a zone change). Two signals,
   either one drops everything before the next env draw takes a REF:
   - fn_0026a920 ran (pack_main.c's hook; fn_00266818 calls it once after a map load, G+0x420);
   - the map object's tables changed (the object [G+0x398] itself, its texture table +0x110, item count / records / mesh
     offset table +0x128 / +0x12c / +0x130, instances +0x150): a load the hook would not see. */
static uint32_t m_sig[6];
static int m_load;
void ff12_cenv_mapload(uint32_t obj)
{
    if (!ff12_cenv_mode()) return;
    m_load = 1;
    g_cnt[G_MAPLOAD]++;
    static unsigned n;
    if (n++ < 40) LOG("CENV f%llu: map set-up (fn_0026a920, object %08x)%s\n", (unsigned long long)hle_frame, obj,
                      g_any ? ": the cached meshes are dropped before the next env draw" : "");
}
static void m_check(uint32_t obj)
{
    static int on = -1;                            /* (host FF12_CENV_AREA=0: off, the old behaviour, for A/B) */
    if (on < 0) { const char *e = getenv("FF12_CENV_AREA"); on = e ? atoi(e) : 1; }
    if (!on) return;
    uint32_t sig[6] = {obj, gw(obj + 0x110), gw(obj + 0x128), gw(obj + 0x12c), gw(obj + 0x130), gw(obj + 0x150)};
    int chg = memcmp(sig, m_sig, sizeof sig) != 0;
    if (!m_load && !chg) return;
    if (chg) {
        static unsigned n;
        g_cnt[G_AREA]++;
        if (n++ < 40)
            LOG("CENV f%llu: the map object's tables changed (object %08x, %u items at %08x, meshes at %08x)%s\n",
                (unsigned long long)hle_frame, obj, sig[2], sig[3], sig[4], g_any ? ": the cached meshes are dropped" : "");
    }
    m_load = 0;
    memcpy(m_sig, sig, sizeof sig);
    if (g_any) g_reset();
}

/* --- --cenvn: the env items' textures, from their descriptors ------------------------------------------------------
   The descriptor as fn_002694f8 picks it (0x00269b20-0x00269bc8): index item +0x04 (s16; >= 16384: none); with an
   animation controller (instance +0x50) whose +0x90 float pointer gives frame f, the candidate index + f - 1 (clamped
   to the table) is taken when that descriptor's +0x0c (u16) equals f - 1. fn_0026c7b0's reading of it (work/cenvn):
   +0 PSM, +1 CPSM, +3 / +4 TEX0.TW / TH, +6 / +8 the uploaded width / height (u16), level 0's pixels at
   hdr + h(hdr + 12) when the header +0x1c is set (and hdr[17] levels > 0), else at +0x14; the CLUT at [+0x20 + 4 *
   variant], else [+0x18]: T8 16 x 16 entries, T4 8 x 2, of CPSM CT32 or CT16. */
enum { PSM_CT32 = 0, PSM_CT24 = 1, PSM_CT16 = 2, PSM_T8 = 0x13, PSM_T4 = 0x14 };
typedef struct { uint32_t desc, var, pix, clut, pbytes, cbytes, id, call, hcall; uint16_t psm, cpsm, w, h, tw, th;
                 uint64_t ph, ch, fh; uint8_t st; } TEnt;   /* st: 0 empty, 1 defined, 2 not native */
#define TN 8192
static TEnt tt[TN];
static uint32_t t_next_id, t_rot;
static uint64_t t_cnt[16];
enum { T_DEF, T_CLUT, T_HIT, T_NOTNAT, T_FULLCHG, T_CUT, T_KEPT, T_ITEMS_N, T_ITEMS_K, T_NODESC, T_BIG, T_QMISS,
       T_CUTFULL, T_TAGS, T_QW, T_CUTMISS };
static uint64_t t_why[6];                          /* why a texture is not native */
enum { TW_PSM, TW_SIZE, TW_PTR, TW_CPSM, TW_ROOM };
static uint32_t t_slot(uint32_t d, uint32_t v) { uint32_t k = d * 0x9E3779B1u ^ v * 0x85EBCA77u; return (k ^ (k >> 15)) & (TN - 1); }
static void t_reset(void) { memset(tt, 0, sizeof tt); t_next_id = 0; }
static uint8_t *tdef_buf;
static size_t tdef_cap;
static int ram_ok(uint32_t a, uint32_t n) { return a && (a & (HLE_RAM_SIZE - 1)) + (uint64_t)n <= HLE_RAM_SIZE; }
static void t_emit(const TEnt *e, int clut_only)
{
    uint32_t pb = clut_only ? 0 : e->pbytes, nb = cenv_tex_bytes(pb, e->cbytes);
    if (nb > tdef_cap) { free(tdef_buf); tdef_cap = nb + 65536; tdef_buf = malloc(tdef_cap); if (!tdef_buf) abort(); }
    CenvTexDef *r = (CenvTexDef *)tdef_buf;
    memset(r, 0, sizeof *r);
    r->kind = CR_TEXDEF; r->id = e->id; r->psm = e->psm; r->cpsm = e->cpsm; r->w = e->w; r->h = e->h;
    r->tw = e->tw; r->th = e->th; r->pbytes = pb; r->cbytes = e->cbytes; r->flags = clut_only ? CTF_CLUT : 0;
    uint8_t *o = (uint8_t *)(r + 1);
    if (pb) { memcpy(o, hle_ram + (e->pix & (HLE_RAM_SIZE - 1)), pb); o += pb; }
    if (e->cbytes) { memcpy(o, hle_ram + (e->clut & (HLE_RAM_SIZE - 1)), e->cbytes); o += e->cbytes; }
    memset(o, 0, (size_t)(tdef_buf + nb - o));
    ff12_cenv_emit(r, nb);
}
static void t_emit_p(const TEnt *e, const uint8_t *pix)
{
    uint32_t pb = e->pbytes, nb = cenv_tex_bytes(pb, e->cbytes);
    if (nb > tdef_cap) { free(tdef_buf); tdef_cap = nb + 65536; tdef_buf = malloc(tdef_cap); if (!tdef_buf) abort(); }
    CenvTexDef *r = (CenvTexDef *)tdef_buf;
    memset(r, 0, sizeof *r);
    r->kind = CR_TEXDEF; r->id = e->id; r->psm = e->psm; r->cpsm = e->cpsm; r->w = e->w; r->h = e->h;
    r->tw = e->tw; r->th = e->th; r->pbytes = pb; r->cbytes = e->cbytes; r->flags = 0;
    uint8_t *o = (uint8_t *)(r + 1);
    memcpy(o, pix, pb); o += pb;
    if (e->cbytes) { memcpy(o, hle_ram + (e->clut & (HLE_RAM_SIZE - 1)), e->cbytes); o += e->cbytes; }
    memset(o, 0, (size_t)(tdef_buf + nb - o));
    ff12_cenv_emit(r, nb);
}
/* the item's descriptor (0: none) */
static uint32_t t_desc(uint32_t obj, uint32_t item, uint32_t inst)
{
    int32_t a3 = (int16_t)gh(item + 4);
    if ((uint32_t)a3 >= 16384u) return 0;
    uint32_t tab = gw(obj + 0x110), ctrl = gw(inst + 0x50);
    if (!tab) return 0;
    int32_t cnt = (int32_t)gw(tab);
    uint32_t base = gw(tab + 4);
    if (ctrl) {
        uint32_t fp = gw(ctrl + 0x90);
        int32_t f = 0;
        if (fp) { uint32_t u = gw(fp); float x; memcpy(&x, &u, 4); f = x != x ? 0 : x >= 2147483520.0f ? 0x7FFFFFFF : x <= -2147483648.0f ? (int32_t)0x80000000 : (int32_t)x; }
        int32_t t0 = f - 1, a1 = a3 + t0;
        if (a1 < 0) a1 = 0;
        else if (a1 >= cnt) a1 = cnt - 1;
        if ((uint32_t)gh(base + 96u * (uint32_t)a1 + 0x0c) == (uint32_t)t0) a3 = a1;
    }
    return base + 96u * (uint32_t)a3;
}
/* the texture of (descriptor, variant) as an id, defined (or its CLUT sent again) when new or changed; NULL: not native */
static int t_tall, t_taller = 1;   /* (FF12_NENV_TALL, below) */
static TEnt *t_get(uint32_t desc, uint32_t var)
{
    { static int i; if (!i) { i = 1; const char *e = getenv("FF12_NENV_TALL"); extern int ff12_nenv_mode(void);
      t_tall = e ? atoi(e) : ff12_nenv_mode() == 1; } }
    uint32_t s = t_slot(desc, var);
    TEnt *e = NULL, *fr = NULL;
    for (uint32_t k = 0; k < TN; k++, s = (s + 1) & (TN - 1)) {
        if (!tt[s].st) { fr = &tt[s]; break; }
        if (tt[s].desc == desc && tt[s].var == var) { e = &tt[s]; break; }
    }
    uint32_t call = (uint32_t)g_cnt[G_CALLS];
    if (e && e->call == call) return e->st == 1 ? e : NULL;   /* (checked in this env draw already) */
    TEnt n;
    memset(&n, 0, sizeof n);
    n.desc = desc; n.var = var; n.call = call;
    n.psm = gb(desc); n.cpsm = gb(desc + 1); n.tw = (uint16_t)(1u << (gb(desc + 3) & 15)); n.th = (uint16_t)(1u << (gb(desc + 4) & 15));
    n.w = gh(desc + 6); n.h = gh(desc + 8);
    uint32_t hdr = gw(desc + 0x1c);
    n.pix = hdr ? (gb(hdr + 17) ? hdr + gh(hdr + 12) : 0) : gw(desc + 0x14);
    int clutted = n.psm == PSM_T8 || n.psm == PSM_T4;
    uint32_t why = ~0u;
    int narrow = 0;
    if (n.psm != PSM_CT32 && n.psm != PSM_CT24 && n.psm != PSM_CT16 && !clutted) why = TW_PSM;
    else if (t_tall && clutted && n.w == n.tw && n.h < n.th && n.th <= 1024 && t_taller) n.h = n.th;   /* (--nenv's
        (default under --nenv 1; host FF12_NENV_TALL=0 off): a T4 / T8 declared taller than uploaded - the fight's
        translucent panels, 256 x 257 of 256 x 512, sampled past its rows with REPEAT - takes the rows past the uploaded
        ones from EE memory after them, not GS memory's other data (the PS2 shows whatever the slot allocator put
        there: a pattern; here a plain panel - picture-equivalent, U against the real PS2) */
    { static int nw = -1; if (nw < 0) { extern int ff12_nenv_hybord(void); nw = (ff12_nenv_hybord() & 2) != 0; }
      if (why == ~0u && nw && clutted && n.w < n.tw && n.h == n.th) narrow = 1; }   /* (--hybord 2: narrower than TEX0;
        the GPU side pads the columns past the upload with index 0 - exact where nothing samples them) */
    if (why != ~0u) {}
    else if ((n.w != n.tw && !narrow) || n.h != n.th || n.tw > 1024 || n.th > 1024) why = TW_SIZE;   /* (smaller than TEX0 says:
        the GS samples what lies past it in GS memory - a T4 256 x 257 of 256 x 512 does, with REPEAT - so it stays) */
    else if (clutted && n.cpsm != PSM_CT32 && n.cpsm != PSM_CT16) why = TW_CPSM;
    if (why == ~0u) {
        uint32_t px = (uint32_t)n.w * n.h;
        n.pbytes = n.psm == PSM_CT32 ? 4 * px : n.psm == PSM_CT24 ? 3 * px : n.psm == PSM_CT16 ? 2 * px :
                   n.psm == PSM_T8 ? px : (px + 1) / 2;
        if (clutted) {
            uint32_t c = gw(desc + 0x20 + 4 * var);
            n.clut = c ? c : gw(desc + 0x18);
            n.cbytes = (n.psm == PSM_T8 ? 256u : 16u) * (n.cpsm == PSM_CT32 ? 4u : 2u);
        }
        if (!ram_ok(n.pix, n.pbytes) || (clutted && !ram_ok(n.clut, n.cbytes))) why = TW_PTR;
        else if (n.pbytes > (1u << 20)) why = TW_ROOM;
    }
    if (why != ~0u) {
        t_why[why]++;
        t_cnt[T_NOTNAT]++;
        n.st = 2;
        if (e) *e = n; else if (fr) *fr = n;
        return NULL;
    }
    if (e && e->st == 1 && e->pix == n.pix && call - e->hcall < HASH_EVERY) { n.ph = e->ph; n.hcall = e->hcall; }
    else { n.ph = sample_hash(hle_ram + (n.pix & (HLE_RAM_SIZE - 1)), (n.pbytes + 15) / 16); n.hcall = call; }
    n.ch = n.cbytes ? hash_words(hle_ram + (n.clut & (HLE_RAM_SIZE - 1)), n.cbytes) : 0;
    if (e && e->st == 1 && e->pix == n.pix && e->psm == n.psm && e->cpsm == n.cpsm && e->w == n.w && e->h == n.h &&
        e->tw == n.tw && e->th == n.th && e->ph == n.ph && e->clut == n.clut) {
        e->call = call;
        e->hcall = n.hcall;
        if (e->ch != n.ch) { e->ch = n.ch; t_emit(e, 1); t_cnt[T_CLUT]++; }
        else t_cnt[T_HIT]++;
        return e;
    }
    if (!e && !fr) return NULL;
    if (t_next_id >= CENV_MAX_TEX) { t_cnt[T_BIG]++; return NULL; }   /* (the next env draw's table check / reset) */
    n.id = t_next_id++;
    n.fh = ff12_img_hash(hle_ram + (n.pix & (HLE_RAM_SIZE - 1)), n.pbytes);
    n.st = 1;
    if (!e) e = fr;
    *e = n;
    g_any = 1;
    t_emit(e, 0);
    t_cnt[T_DEF]++;
    return e;
}
/* --nchartex (ff12_nchar.c): a character texture as an id in the same table (id + 1; 0: not native). Key: the pixel
   address (as the descriptor) and the CLUT address | 1 (as the variant: env variants are small indices). The data are
   the builder's IMAGE uploads: pixels linear w x h in psm, the CLUT as uploaded (CT32 16 x 16 for T8, 8 x 2 for T4).
   call: the builder call's serial (checked once a call). */
uint64_t ff12_cenv_tex_char_st[4];                 /* defined, CLUT re-sent, hits, not native */
/* the uploaded rectangle (dpsm, dbw, dw x dh at block 0) read back in the sampling format (psm, tbw, tw x th), as the GS
   memory would hand it out: a T8 / T4 texture uploaded as CT32 */
#include "ff12_gs.h"
static uint8_t *cv_buf, *cv_lin;
static size_t cv_cap, cv_lcap;
static const uint8_t *convert(const uint8_t *src, int dpsm, int dbw, int dw, int dh, int psm, int tbw, int tw, int th,
                              uint32_t *nbytes)
{
    if (dpsm != PSM_CT32 || (psm != PSM_T8 && psm != PSM_T4) || dbw < 1 || tbw < 1) return NULL;
    uint32_t maxw = 0;
    for (int y = 0; y < dh; y += dh - 1 > 0 ? dh - 1 : 1) for (int x = 0; x < dw; x += dw - 1 > 0 ? dw - 1 : 1) {
        uint32_t a = gs_addr32(0, (uint32_t)dbw, x, y); if (a > maxw) maxw = a; if (dw == 1) break; }
    maxw = (maxw | 2047u) + 2049u;                 /* (whole pages, and the far corners' page) */
    if (maxw > (1u << 20)) return NULL;
    if (4ull * maxw > cv_cap) { free(cv_buf); cv_cap = 4ull * maxw + 65536; cv_buf = malloc(cv_cap); if (!cv_buf) abort(); }
    memset(cv_buf, 0, 4ull * maxw);
    uint32_t *wd = (uint32_t *)cv_buf;
    const uint32_t *s32 = (const uint32_t *)src;
    for (int y = 0; y < dh; y++)
        for (int x = 0; x < dw; x++) {
            uint32_t a = gs_addr32(0, (uint32_t)dbw, x, y);
            if (a >= maxw) return NULL;
            wd[a] = s32[y * dw + x];
        }
    uint32_t n = psm == PSM_T8 ? (uint32_t)(tw * th) : (uint32_t)(tw * th + 1) / 2;
    if (n > cv_lcap) { free(cv_lin); cv_lcap = n + 65536; cv_lin = malloc(cv_lcap); if (!cv_lin) abort(); }
    memset(cv_lin, 0, n);
    for (int y = 0; y < th; y++)
        for (int x = 0; x < tw; x++) {
            uint32_t v;
            if (psm == PSM_T8) {
                uint32_t a = gs_addr8(0, (uint32_t)tbw, x, y);
                if (a / 4 >= maxw) return NULL;
                v = cv_buf[a];
                cv_lin[y * tw + x] = (uint8_t)v;
            } else {
                uint32_t a = gs_addr4(0, (uint32_t)tbw, x, y);
                if (a / 8 >= maxw) return NULL;
                v = (cv_buf[a >> 1] >> ((a & 1) * 4)) & 15;
                uint32_t o = (uint32_t)(y * tw + x);
                cv_lin[o >> 1] |= (uint8_t)(v << ((o & 1) * 4));
            }
        }
    *nbytes = n;
    return cv_lin;
}
/* (cbytes: the CLUT bytes the builder uploads: 1024 / 64, or 512 for a T8 whose upload is the CLUT's first 128 entries -
   native only when no texel names an entry past them; its CLUT then goes as 1024 bytes, the last 512 never sampled) */
static int t8_below128(const uint8_t *p, uint32_t n)
{
    for (uint32_t k = 0; k < n; k++) if (p[k] & 0x80) return 0;
    return 1;
}
uint32_t ff12_cenv_tex_char(uint32_t pix, uint32_t clut, int psm, int w, int h, int tw, int th, uint32_t call,
                            int dpsm, int dbw, int tbw, uint32_t cbytes)
{
    int half = psm == PSM_T8 && cbytes == 512u;
    if (!ff12_cenvn_mode()) return 0;
    { static int dbg = -1; if (dbg < 0) { const char *e = getenv("FF12_NCHARTEX_ONLY"); dbg = e ? atoi(e) : 0; }   /* (debug: one PSM only) */
      if (dbg && dbg != psm) return 0; }
    uint32_t desc = pix, var = clut | 1u;
    uint32_t s = t_slot(desc, var);
    TEnt *e = NULL, *fr = NULL;
    for (uint32_t k = 0; k < TN; k++, s = (s + 1) & (TN - 1)) {
        if (!tt[s].st) { fr = &tt[s]; break; }
        if (tt[s].desc == desc && tt[s].var == var) { e = &tt[s]; break; }
    }
    call |= 0x80000000u;
    if (e && e->call == call) return e->st == 1 ? e->id + 1 : 0;
    TEnt n;
    memset(&n, 0, sizeof n);
    n.desc = desc; n.var = var; n.call = call;
    n.psm = (uint16_t)psm; n.cpsm = PSM_CT32; n.tw = (uint16_t)tw; n.th = (uint16_t)th; n.w = (uint16_t)w; n.h = (uint16_t)h;
    n.pix = pix;
    int clutted = psm == PSM_T8 || psm == PSM_T4;
    int conv = dpsm != psm;                        /* (uploaded in another format: converted through GS addressing) */
    int ok = (psm == PSM_CT32 || psm == PSM_CT24 || psm == PSM_CT16 || clutted) && (conv || (w == tw && h == th)) &&
             tw <= 1024 && th <= 1024 && (!conv || (dpsm == PSM_CT32 && clutted));
    if (ok) {
        uint32_t px = (uint32_t)w * (uint32_t)h;
        int sp = conv ? dpsm : psm;
        n.pbytes = sp == PSM_CT32 ? 4 * px : sp == PSM_CT24 ? 3 * px : sp == PSM_CT16 ? 2 * px : sp == PSM_T8 ? px : (px + 1) / 2;
        if (clutted) { n.clut = clut; n.cbytes = psm == PSM_T8 ? 1024u : 64u; }
        ok = ram_ok(n.pix, n.pbytes) && (!clutted || ram_ok(n.clut, n.cbytes)) && n.pbytes <= (1u << 20);
        if (ok && half && !conv) ok = t8_below128(hle_ram + (n.pix & (HLE_RAM_SIZE - 1)), n.pbytes);
    }
    if (!ok) {
        ff12_cenv_tex_char_st[3]++;
        n.st = 2;
        if (e) *e = n; else if (fr) *fr = n;
        return 0;
    }
    n.ph = sample_hash(hle_ram + (n.pix & (HLE_RAM_SIZE - 1)), (n.pbytes + 15) / 16);
    n.ch = n.cbytes ? fnv64(hle_ram + (n.clut & (HLE_RAM_SIZE - 1)), n.cbytes, 0xCBF29CE484222325ull) : 0;
    if (e && e->st == 1 && e->pix == n.pix && e->psm == n.psm && e->w == n.w && e->h == n.h && e->tw == n.tw &&
        e->th == n.th && e->ph == n.ph && e->clut == n.clut) {
        e->call = call;
        if (e->ch != n.ch) { e->ch = n.ch; t_emit(e, 1); ff12_cenv_tex_char_st[1]++; }
        else ff12_cenv_tex_char_st[2]++;
        return e->id + 1;
    }
    if (!e && !fr) return 0;
    if (t_next_id >= CENV_MAX_TEX) { t_cnt[T_BIG]++; return 0; }
    n.id = t_next_id++;
    const uint8_t *cvd = NULL;
    uint32_t cvn = 0;
    { static int dbg = -1; if (dbg < 0) dbg = getenv("FF12_NCHARTEX_LOG") != NULL;
      if (dbg) LOG("NCHARTEX def id %u pix %08x clut %08x psm %x dpsm %x %dx%d dbw %d -> %dx%d tbw %d\n", t_next_id, pix, clut, psm, dpsm, w, h, dbw, tw, th, tbw); }
    if (conv) {
        cvd = convert(hle_ram + (n.pix & (HLE_RAM_SIZE - 1)), dpsm, dbw, w, h, psm, tbw, tw, th, &cvn);
        if (cvd && half && !t8_below128(cvd, cvn)) cvd = NULL;
        if (!cvd) {
            ff12_cenv_tex_char_st[3]++;
            n.st = 2;
            if (e) *e = n; else if (fr) *fr = n;
            return 0;
        }
    }
    n.fh = ff12_img_hash(hle_ram + (n.pix & (HLE_RAM_SIZE - 1)), n.pbytes);
    n.st = 1;
    if (!e) e = fr;
    *e = n;
    g_any = 1;
    if (conv) {                                    /* (the converted pixels: tw x th in psm) */
        TEnt c2 = *e;
        c2.w = (uint16_t)tw; c2.h = (uint16_t)th; c2.pbytes = cvn;
        t_emit_p(&c2, cvd);
    } else t_emit(e, 0);
    ff12_cenv_tex_char_st[0]++;
    return e->id + 1;
}

/* one defined texture's pixels hashed whole per env draw (in turn): a write its sample missed defines it again */
static void t_rotate(void)
{
    for (uint32_t k = 0; k < 64; k++) {
        TEnt *e = &tt[t_rot++ & (TN - 1)];
        if (e->st != 1) continue;
        if (rot_hash(hle_ram + (e->pix & (HLE_RAM_SIZE - 1)), e->pbytes) != e->fh) {
            t_cnt[T_FULLCHG]++;
            e->call = 0;
            e->ph ^= 1;                            /* (the next t_get defines it again under a new id) */
        }
        return;
    }
}
/* the (descriptor, variant) pairs an env draw must keep uploading: some item using it is not native */
#define KN 1024
static uint32_t k_desc[KN], k_var[KN];
static uint8_t k_on[KN];
static void k_add(uint32_t d, uint32_t v)
{
    for (uint32_t k = 0, s = t_slot(d, v) & (KN - 1); k < KN; k++, s = (s + 1) & (KN - 1)) {
        if (k_on[s] && k_desc[s] == d && k_var[s] == v) return;
        if (!k_on[s]) { k_on[s] = 1; k_desc[s] = d; k_var[s] = v; return; }
    }
}
static int k_has(uint32_t d, uint32_t v)
{
    for (uint32_t k = 0, s = t_slot(d, v) & (KN - 1); k < KN; k++, s = (s + 1) & (KN - 1)) {
        if (!k_on[s]) return 0;
        if (k_desc[s] == d && k_var[s] == v) return 1;
    }
    return 1;
}
/* the plain items in the builder's order: their REFs and textures (DRAW records take them in turn) */
#define QN 8192
static uint32_t q_addr[QN], q_qwc[QN], q_tex[QN];
static uint32_t q_n, q_cur;
/* --cenvreuse 1 (batch 3 J7, rebase of branch dmaimg c149e9c): the env draw's own mesh lookup per plain item
   (ff12_cenv_enter, --cenvn) reused by the item's REF in ff12_cenv_gfx instead of a second g_mesh of the same mesh in
   the same env draw call (which is a hit without a hash there: its hcall is this call's); only while no RESET came
   after the set-up's lookups (q_resets, taken before the rotating checks, which may reset). 2: check (the lookup made
   again must give the same entry) */
extern int ff12_cenvreuse;
static void *q_ent[QN];                            /* (GEnt *: the set-up's lookup, NULL: none) */
static uint64_t q_resets = ~0ull;
static int t_open;                                 /* --cenvn: inside an env draw whose items were resolved */

/* --- the env draw's items: the REFs a plain item ends with ------------------------------------------------------- */
#define XN 4096
static uint32_t x_addr[XN], x_qwc[XN];
static uint8_t x_on[XN];
static int g_open;                                 /* inside the env draw */
static uint32_t g_call_plain, g_call_taken, g_call_bad;
static int prev_entry;                             /* the last VIF1 data quadword was the plain entry's */
static uint32_t skip_left;                         /* the taken REF's quadwords still to come */
static const uint8_t *skip_p;
static uint32_t xslot(uint32_t a) { uint32_t k = a * 0x9E3779B1u; return (k ^ (k >> 13)) & (XN - 1); }
static void x_add(uint32_t a, uint32_t q)
{
    for (uint32_t k = 0, s = xslot(a); k < XN; k++, s = (s + 1) & (XN - 1)) {
        if (x_on[s] && x_addr[s] == a && x_qwc[s] == q) return;
        if (!x_on[s]) { x_on[s] = 1; x_addr[s] = a; x_qwc[s] = q; return; }
    }
}
static int x_has(uint32_t a, uint32_t q)
{
    for (uint32_t k = 0, s = xslot(a); k < XN; k++, s = (s + 1) & (XN - 1)) {
        if (!x_on[s]) return 0;
        if (x_addr[s] == a && x_qwc[s] == q) return 1;
    }
    return 0;
}

static void g_log(void)
{
    static uint64_t last;
    if (hle_frame < last + 600) return;
    last = hle_frame;
    LOG("CENV f%llu: game side: env draws %llu, items drawn %llu, plain %llu, taken %llu (cached hits %llu), meshes "
        "defined %llu, not taken %llu (format %llu, tags %llu, data %llu, Q %llu, room %llu, strip %llu; again %llu), "
        "data changed %llu (samples) %llu (whole), resets %llu (map set-ups %llu, table changes %llu), REFs not found "
        "%llu, stale hits caught by FF12_CENV_VERIFY %llu, arena vertices %u of %u (ids %u)\n", (unsigned long long)hle_frame,
        (unsigned long long)g_cnt[G_CALLS], (unsigned long long)g_cnt[G_ITEMS], (unsigned long long)g_cnt[G_PLAIN],
        (unsigned long long)g_cnt[G_DRAW], (unsigned long long)g_cnt[G_HIT], (unsigned long long)g_cnt[G_DEF],
        (unsigned long long)g_cnt[G_BAD], (unsigned long long)g_why[W_FORMAT], (unsigned long long)g_why[W_TAGS],
        (unsigned long long)g_why[W_DATA], (unsigned long long)g_why[W_Q], (unsigned long long)g_why[W_ROOM],
        (unsigned long long)g_why[W_STRIP], (unsigned long long)g_cnt[G_SKIPBAD], (unsigned long long)g_cnt[G_SAMPLE_CHG],
        (unsigned long long)g_cnt[G_FULL_CHG], (unsigned long long)g_cnt[G_RESET], (unsigned long long)g_cnt[G_MAPLOAD],
        (unsigned long long)g_cnt[G_AREA], (unsigned long long)g_cnt[G_LOST], (unsigned long long)g_cnt[G_STALE],
        g_next_v, g_cap_v, g_next_id);
    if (ff12_cenvn_mode())
        LOG("CENVN f%llu: items native %llu, kept on the GS model's texture %llu (no descriptor %llu); textures defined "
            "%llu, CLUTs sent again %llu, hits %llu, changed (whole hash) %llu, not native %llu (PSM %llu, size %llu, "
            "CPSM %llu, pointer %llu, room %llu), ids full %llu; binds cut %llu, kept %llu (cut list full %llu), tags "
            "dropped %llu (%llu quadwords), binds not found in the chain %llu; REFs not matched %llu; ids %u\n",
            (unsigned long long)hle_frame, (unsigned long long)t_cnt[T_ITEMS_N], (unsigned long long)t_cnt[T_ITEMS_K],
            (unsigned long long)t_cnt[T_NODESC], (unsigned long long)t_cnt[T_DEF], (unsigned long long)t_cnt[T_CLUT],
            (unsigned long long)t_cnt[T_HIT], (unsigned long long)t_cnt[T_FULLCHG], (unsigned long long)t_cnt[T_NOTNAT],
            (unsigned long long)t_why[TW_PSM], (unsigned long long)t_why[TW_SIZE], (unsigned long long)t_why[TW_CPSM],
            (unsigned long long)t_why[TW_PTR], (unsigned long long)t_why[TW_ROOM], (unsigned long long)t_cnt[T_BIG],
            (unsigned long long)t_cnt[T_CUT], (unsigned long long)t_cnt[T_KEPT], (unsigned long long)t_cnt[T_CUTFULL],
            (unsigned long long)t_cnt[T_TAGS], (unsigned long long)t_cnt[T_QW], (unsigned long long)t_cnt[T_CUTMISS],
            (unsigned long long)t_cnt[T_QMISS],
            t_next_id);
}

/* fn_002694f8(obj, pass) begins: its pass list's drawn items (visibility code 0 / 1), the plain ones' REFs noted
   (ENGINE_MAP §3.1-3.5: the list obj + 0x160 + 16 pass {items, codes, count}; item 48 bytes at [obj + 0x12c]; the mesh
   record at [obj + 0x130] + 16 (table[mesh + 1] & 0xffffff), its REF mesh + 0x40 for next - this - 4 quadwords) */
void ff12_cenv_enter(uint32_t obj, uint32_t pass)
{
    if (!ff12_cenv_mode() || pass > 1 || !obj) return;
    g_log();
    g_cnt[G_CALLS]++;
    m_check(obj);
    int nat = ff12_cenvn_mode();
    if (nat && t_next_id >= CENV_MAX_TEX) g_reset();
    uint32_t list = obj + 0x160 + 16 * pass, items = gw(list), codes = gw(list + 4), count = gw(list + 8);
    uint32_t itab = gw(obj + 0x12c), mtab = gw(obj + 0x130), inst = gw(obj + 0x150);
    if (count > 8192) count = 0;
    for (int again = 0; again < 2; again++) {      /* (--cenvn: once more when an arena / id reset dropped ids on the way) */
        uint64_t resets = g_cnt[G_RESET];
        memset(x_on, 0, sizeof x_on);
        if (nat) memset(k_on, 0, sizeof k_on);
        q_n = q_cur = 0;
        uint64_t items0 = g_cnt[G_ITEMS], plain0 = g_cnt[G_PLAIN];
        g_call_plain = g_call_taken = g_call_bad = 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t code = (gh(codes + 2 * (i >> 3)) >> (2 * (i & 7))) & 3;
            if (code >= 2) continue;
            uint32_t idx = gh(items + 2 * i), item = itab + 48 * idx, flags = gw(item + 0x0c);
            int32_t mi = (int16_t)gh(item);
            uint32_t t0 = gw(mtab + 4 * (uint32_t)(mi + 1)) & 0xFFFFFF, t1 = gw(mtab + 4 * (uint32_t)(mi + 2)) & 0xFFFFFF;
            uint32_t mesh = mtab + 16 * t0;
            g_cnt[G_ITEMS]++;
            int plain = gw(mesh + 0x30) == 0 && !(flags & ((1u << 7) | (1u << 8) | (1u << 15)));   /* (entry 0xf0 only) */
            uint32_t ntex = 0;
            if (nat) {                             /* the item's texture native when its mesh is drawn from the cache */
                uint32_t desc = t_desc(obj, item, inst + 96 * idx), var = gb(item + 0x1d);
                TEnt *te = desc ? t_get(desc, var) : NULL;
                if (!desc) t_cnt[T_NODESC]++;
                GEnt *ge = plain && te ? g_mesh(mesh + 0x40, t1 - t0 - 4) : NULL;
                if (q_n < QN) q_ent[q_n] = ge;     /* (--cenvreuse; q_n is this item's slot if it is plain) */
                int ok = ge && !ge->nost;
                if (ok) { ntex = te->id + 1; t_cnt[T_ITEMS_N]++; }
                else { t_cnt[T_ITEMS_K]++; if (desc) k_add(desc, var); }
            }
            if (!plain) continue;
            g_cnt[G_PLAIN]++;
            g_call_plain++;
            x_add(mesh + 0x40, t1 - t0 - 4);
            if (q_n < QN) { q_addr[q_n] = mesh + 0x40; q_qwc[q_n] = t1 - t0 - 4; q_tex[q_n] = ntex; q_n++; }
        }
        if (!nat || g_cnt[G_RESET] == resets) break;
        g_cnt[G_ITEMS] = items0; g_cnt[G_PLAIN] = plain0;
    }
    q_resets = nat ? g_cnt[G_RESET] : ~0ull;      /* (--cenvreuse: the entries above stay valid until a RESET) */
    if (nat) t_rotate();
    g_rotate();
    g_open = 1;
    t_open = nat;
}

/* --cenvn: the bind fn_0026c7b0(desc, variant, ctx, out, cache) inside the env draw: 1 = its packets are dropped (*wp:
   ctx's write pointer [ctx + 4] before the original ran; ff12_cenv_bind_end notes what it appended) */
int ff12_cenv_bind_begin(uint32_t desc, uint32_t var, uint32_t ctx, uint32_t *wp)
{
    if (!t_open || ff12_cenvn_mode() != 1 || !ctx) return 0;
    if (k_has(desc, var)) { t_cnt[T_KEPT]++; return 0; }
    uint32_t s = t_slot(desc, var);                /* (resolved in this draw: a pair no item named stays as it was) */
    for (uint32_t k = 0; k < TN; k++, s = (s + 1) & (TN - 1)) {
        if (!tt[s].st) break;
        if (tt[s].desc == desc && tt[s].var == var) {
            if (tt[s].st != 1 || tt[s].call != (uint32_t)g_cnt[G_CALLS]) break;
            *wp = gw(ctx + 4);
            t_cnt[T_CUT]++;
            return 1;
        }
    }
    t_cnt[T_KEPT]++;
    return 0;
}
/* the packets stay in the chain (the EE's packet use, kicks and DMA lengths as before: a replay stays in step) and
   ff12_cenv_gfx drops them on the way to the VIF1 side. The builder writes its chunk in the scratchpad and the kick
   copies it to a RAM packet buffer before the DMA, so the range is known by its content: a copy is kept here, and the
   chain's next tag whose quadwords equal the next range's (in order) starts it */
#define CUTN 512
#define CUT_POOL 65536u
static uint32_t cut_off[CUTN], cut_len[CUTN];
static uint8_t cut_pool[CUT_POOL];
static uint32_t cut_n, cut_i, cut_used, cut_left;
static const uint8_t *cut_p, *cut_beg, *cut_end;   /* the matched range in the chain's memory */
void ff12_cenv_bind_end(uint32_t ctx, uint32_t wp)
{
    uint32_t e = gw(ctx + 4), len = e - wp, a = wp & (HLE_RAM_SIZE - 1);
    if (e <= wp || len > 16384 || (len & 15) || a + len > HLE_RAM_SIZE) return;
    if (cut_n >= CUTN || cut_used + len > CUT_POOL) { t_cnt[T_CUTFULL]++; return; }
    memcpy(cut_pool + cut_used, hle_ram + a, len);
    cut_off[cut_n] = cut_used; cut_len[cut_n] = len; cut_n++;
    cut_used += len;
}

/* --cchar3b: 1 when hle_pack_gfx's --cenv part can take nothing and keeps no state a run of character items would
   change (outside the env draw, no cut or taken REF pending, no check) */
int ff12_cenv_quiet(void)
{
    return !g_open && !cut_left && !cut_end && !skip_left && cut_i >= cut_n && !ff12_cenv_chk_n && ff12_cenv_mode() < 2;
}
void ff12_cenv_leave(void)
{
    if (!g_open) return;
    g_open = 0;
    t_open = 0;
    if (cut_i < cut_n) t_cnt[T_CUTMISS] += cut_n - cut_i;   /* (the draw's last chunk was kicked inside it) */
    cut_n = cut_i = cut_used = 0;
    if (g_call_taken + g_call_bad != g_call_plain) {   /* (L3: every plain item's REF seen inside the call) */
        static unsigned n;
        g_cnt[G_LOST] += g_call_plain - g_call_taken - g_call_bad;
        if (n++ < 20)
            LOG("CENV f%llu: env draw: %u plain items, %u REFs taken, %u not taken\n", (unsigned long long)hle_frame,
                g_call_plain, g_call_taken, g_call_bad);
    }
}

/* hle_pack_gfx (the game's thread, in DMA order): a plain item's mesh REF - the qword before it the plain entry's
   (FLUSH, BASE 0x100, OFFSET 0x180, MSCAL 0x1e), the REF's two VIF codes NOPs - becomes a DRAW record and its data is
   dropped; 1 = this call is taken */
int ff12_cenv_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    if (ch != 1) return 0;
    if (cut_left) {                                /* --cenvn: a cut tag's data */
        if (!tag && data == cut_p && n <= cut_left) {
            cut_left -= n;
            cut_p += 16 * (size_t)n;
            t_cnt[T_QW] += n;
            return 1;
        }
        static unsigned bad;
        if (bad++ < 10) LOG("CENVN: a cut tag's data did not follow it (%u quadwords left)\n", cut_left);
        cut_left = 0;
    }
    if (tag && cut_i < cut_n && tag >= hle_ram && tag < hle_ram + HLE_RAM_SIZE && (!cut_end || tag >= cut_end) &&
        (size_t)(tag - hle_ram) + cut_len[cut_i] <= HLE_RAM_SIZE && !memcmp(tag, cut_pool + cut_off[cut_i], cut_len[cut_i])) {
        cut_beg = tag;                             /* --cenvn: the next bind's packets start here */
        cut_end = tag + cut_len[cut_i];
        cut_i++;
    }
    if (tag && cut_end && tag >= cut_beg && tag < cut_end) {   /* a tag of the bind's: dropped with its data */
        uint64_t t;
        memcpy(&t, tag, 8);
        uint32_t id = (uint32_t)(t >> 28) & 7, qwc = (uint32_t)(t & 0xFFFF);
        if (id == 1 || id == 3 || id == 4) {       /* CNT (data after the tag), REF / REFS (data at ADDR) */
            cut_left = qwc;
            cut_p = id == 1 ? tag + 16 : hle_ram + ((uint32_t)(t >> 32) & (HLE_RAM_SIZE - 1) & ~15u);
            t_cnt[T_TAGS]++;
            prev_entry = 0;
            if (id == 1 && tag + 16 + 16 * (size_t)qwc >= cut_end) cut_beg = cut_end = NULL;
            return 1;
        }
        cut_beg = cut_end = NULL;                  /* (another tag: not the bind's form, left alone) */
    } else if (tag && cut_end && (tag < cut_beg || tag > cut_end)) cut_beg = cut_end = NULL;
    if (skip_left) {
        if (!tag && data == skip_p && n <= skip_left) {
            skip_left -= n;
            skip_p += 16 * (size_t)n;
            return 1;
        }
        static unsigned bad;
        if (bad++ < 10) LOG("CENV: the taken REF's data did not follow it (%u quadwords left)\n", skip_left);
        skip_left = 0;
    }
    if (!tag) {
        if (n) {
            const uint32_t *q = (const uint32_t *)(data + 16 * ((size_t)n - 1));
            prev_entry = q[0] == 0x11000000u && q[1] == 0x03000100u && q[2] == 0x02000180u && q[3] == 0x1400001Eu;
        }
        return 0;
    }
    int pe = prev_entry;
    prev_entry = 0;
    if (!pe || !g_open) return 0;
    uint64_t t;
    uint32_t vc[2];
    memcpy(&t, tag, 8);
    memcpy(vc, tag + 8, 8);
    if (((t >> 28) & 7) != 3 || vc[0] || vc[1]) return 0;
    uint32_t qwc = (uint32_t)(t & 0xFFFF), addr = (uint32_t)(t >> 32) & 0x7FFFFFF0u;
    if (!x_has(addr, qwc)) return 0;
    GEnt *e = NULL;
    if (ff12_cenvreuse && t_open && q_resets == g_cnt[G_RESET]) {   /* the env draw's own lookup of this item's mesh */
        uint32_t j = q_cur;
        while (j < q_n && j < q_cur + 64 && (q_addr[j] != addr || q_qwc[j] != qwc)) j++;
        if (j < q_n && j < q_cur + 64 && q_ent[j]) { e = (GEnt *)q_ent[j]; g_cnt[G_HIT]++; }
        if (e && ff12_cenvreuse == 2) {            /* (check: the lookup made again must give the same entry) */
            static uint64_t nchk, nbad;
            GEnt *e2 = g_mesh(addr, qwc);
            nchk++;
            if (e2 != e && nbad++ < 20) LOG("CENVREUSE f%llu: mesh %08x: reused entry differs from the lookup (%llu checked)\n",
                                          (unsigned long long)hle_frame, addr, (unsigned long long)nchk);
            if (nchk % 200000 == 0) LOG("CENVREUSE: %llu reuses checked, %llu differ\n", (unsigned long long)nchk, (unsigned long long)nbad);
            e = e2;
        }
    }
    if (!e) e = g_mesh(addr, qwc);
    if (e && e->nost) e = NULL;                    /* (--cenv: the item may be textured) */
    if (!e) { g_call_bad++; g_frame_bad++; return 0; }
    CenvRec r;
    memset(&r, 0, sizeof r);
    r.kind = CR_DRAW; r.id = e->id; r.addr = addr; r.qwc = qwc;
    if (t_open) {                                  /* --cenvn: the plain item this REF is (the builder's order) */
        uint32_t j = q_cur;
        while (j < q_n && j < q_cur + 64 && (q_addr[j] != addr || q_qwc[j] != qwc)) j++;
        if (j < q_n && j < q_cur + 64) {
            r.pad = q_tex[j];
            if (r.pad && ff12_cenvn_mode() == 2) r.pad |= CENV_NTEX_CHECK;
            q_cur = j + 1;
        } else t_cnt[T_QMISS]++;
    }
    ff12_cenv_emit(&r, sizeof r);
    g_cnt[G_DRAW]++;
    g_call_taken++;
    if (ff12_cenv_mode() == 2) return 0;           /* (check: the REF goes on) */
    skip_left = qwc;
    skip_p = hle_ram + (addr & 0x1FFFFFF0u);
    return 1;
}

/* ================================================================== the VIF1 side */
uint64_t ff12_cenv_cnt[CC_N];
static CenvMesh vmesh[CENV_MAX_ID];
static void *vmem[CENV_MAX_ID];
static uint64_t cv_novert;                         /* (--loudfb) */
FF12_FB(novert, "cenv: no vertices (mesh not drawn)", cv_novert)
void ff12_cenv_novert(void)
{
    if (cv_novert++ < 10) LOG("CENV f%llu: a mesh drawn strip by strip (B2 refused it) has no vertices on the VIF1 side: not drawn "
                      "(heap: the Vita keeps them on the GS side only)\n", (unsigned long long)hle_frame);
}
const CenvMesh *ff12_cenv_mesh(uint32_t id) { return id < CENV_MAX_ID && vmem[id] ? &vmesh[id] : NULL; }
extern int ff12_gs_fwd, ff12_b2_live;
void ff12_b2_sync(void);
static uint8_t *gs_buf;
static size_t gs_cap;
static void to_gs(const void *rec, uint32_t nb)
{
    { extern int ff12_gfu_held; void ff12_gfu_end(void); if (ff12_gfu_held) ff12_gfu_end(); }   /* (--gfuse: a held kick first) */
    if (ff12_gs_fwd && ff12_gsq_cenv) ff12_gsq_cenv(rec, nb);
    else ff12_gpu_cenv_rec(rec);
}
void ff12_cenv_vif(const CenvRec *r)
{
    if (r->kind == CR_RESET) {
        if (ff12_b2_live) ff12_b2_sync();          /* (a queued kind-3 batch names ids the reset drops) */
        for (uint32_t k = 0; k < CENV_MAX_ID; k++) { free(vmem[k]); vmem[k] = NULL; }
        ff12_cenv_cnt[CC_RESET]++;
        CenvGsDef g;
        memset(&g, 0, sizeof g);
        g.kind = CR_RESET;
        to_gs(&g, sizeof g);
        return;
    }
    if (r->kind == CR_TEXDEF) {                    /* --cenvn: handed on as it is (B2's kind 3 names it) */
        const CenvTexDef *t = (const CenvTexDef *)r;
        ff12_cenv_cnt[CC_TEXDEF]++;
        if (!ff12_b2_live) return;
        if (t->flags & CTF_CLUT) ff12_b2_sync();   /* (a queued batch drew with the CLUT before this one) */
        to_gs(t, cenv_tex_bytes(t->pbytes, t->cbytes));
        return;
    }
    if (r->kind != CR_DEFINE || r->id >= CENV_MAX_ID) return;
    ff12_cenv_cnt[CC_DEFINE]++;
    const uint8_t *p = (const uint8_t *)(r + 1);
    const CenvBatch *b = (const CenvBatch *)p;
    const CenvStrip *s = (const CenvStrip *)(p + r->nb * sizeof *b);
    const VtxN *v = (const VtxN *)((const uint8_t *)s + r->ns * sizeof *s);
    const uint16_t *ix = (const uint16_t *)(v + r->nv);
#ifdef HLE_VITA
    /* heap 2026-11-01: with B2 live the VIF1 side draws from ids (kind 3) and the GS side keeps the vertices (the GPU
       arena), so the VIF1 side keeps only the batches and strips; its strip-by-strip path (B2 refused: 0 on every
       golden, zone 2053, menu, party) then has no vertices and draws nothing ("CENV: ... no vertices" in the log) */
    int keep_v = !ff12_b2_live || ff12_cenv_mode() == 2;
#else
    int keep_v = 1;
#endif
    size_t keep = r->nb * sizeof *b + r->ns * sizeof *s + (keep_v ? r->nv * sizeof *v : 0);   /* (not the indices) */
    free(vmem[r->id]);
    vmem[r->id] = malloc(keep);
    if (!vmem[r->id]) { LOG("CENV: no memory for a mesh (%zu bytes)\n", keep); return; }
    memcpy(vmem[r->id], p, keep);
    CenvMesh *m = &vmesh[r->id];
    m->addr = r->addr; m->qwc = r->qwc; m->nv = r->nv; m->ni = r->ni; m->nb = r->nb; m->ns = r->ns; m->flags = r->flags;
    m->cl = r->cl; m->wl = r->wl;
    m->b = (const CenvBatch *)vmem[r->id];
    m->s = (const CenvStrip *)(m->b + r->nb);
    m->v = keep_v ? (const VtxN *)(m->s + r->ns) : NULL;
    if (!ff12_b2_live) return;                     /* (kind 3 is B2's: without it the GS side never draws from ids) */
    uint32_t nb = (uint32_t)((sizeof(CenvGsDef) + 8u * r->nb + r->nv * sizeof(VtxN) + 2u * r->ni + 15u) & ~15u);
    if (nb > gs_cap) { free(gs_buf); gs_cap = nb + 65536; gs_buf = malloc(gs_cap); if (!gs_buf) abort(); }
    CenvGsDef *g = (CenvGsDef *)gs_buf;
    memset(g, 0, sizeof *g);
    g->kind = CR_DEFINE; g->id = r->id; g->voff = r->voff; g->nv = r->nv; g->ni = r->ni; g->nb = r->nb;
    uint32_t *rg = (uint32_t *)(g + 1);
    for (uint32_t k = 0; k < r->nb; k++) { rg[2 * k] = b[k].i0; rg[2 * k + 1] = b[k].ni; }
    uint8_t *o = (uint8_t *)(rg + 2 * r->nb);
    memcpy(o, v, r->nv * sizeof *v); o += r->nv * sizeof *v;
    memcpy(o, ix, 2u * r->ni); o += 2u * r->ni;
    memset(o, 0, (size_t)(gs_buf + nb - o));
    to_gs(g, nb);
}

/* --cenv 2: the strips predicted for the item (in order), compared with run_vs's calls */
typedef struct { uint64_t prim; BeNative u; const VtxN *v; int nv; } ChkStrip;
#define CHK_N 4096
static ChkStrip *chk_q;                            /* (heap 2026-11-01: allocated by the first check push; was 512 KB static) */
int ff12_cenv_chk_n;
static int chk_i;
int ff12_cenv_chkw;                                /* 1: the REF's tag next, 2: its data (ff12_cenv.h: --vif1cut 32's guard) */
#define chk_wait ff12_cenv_chkw
static uint32_t chk_left;
/* (ff12_vif1.c) a prediction: the strips (the queue filled by ff12_cenv_chk_push), the mesh's quadwords */
void ff12_cenv_chk_begin(uint32_t qwc)
{
    if (ff12_cenv_chk_n && chk_i < ff12_cenv_chk_n) ff12_cenv_cnt[CC_CHK_MISS] += (uint64_t)(ff12_cenv_chk_n - chk_i);
    ff12_cenv_chk_n = chk_i = 0;
    chk_wait = 1;
    chk_left = qwc;
}
void ff12_cenv_chk_push(uint64_t prim, const BeNative *u, const VtxN *v, int nv)
{
    if (!chk_q && !(chk_q = malloc(CHK_N * sizeof *chk_q))) return;
    if (ff12_cenv_chk_n >= CHK_N) return;
    ChkStrip *c = &chk_q[ff12_cenv_chk_n++];
    c->prim = prim; c->u = *u; c->v = v; c->nv = nv;
}
void ff12_cenv_chk_m1(uint64_t prim, const BeNative *u, const VtxN *v, int nv)
{
    if (chk_i >= ff12_cenv_chk_n) return;
    const ChkStrip *c = &chk_q[chk_i++];
    int bad = c->prim != prim ? 1 : c->nv != nv ? 2 : memcmp(&c->u, u, sizeof c->u) ? 3 :
              memcmp(c->v, v, (size_t)nv * sizeof *v) ? 4 : 0;
    if (!bad) ff12_cenv_cnt[CC_CHK_OK]++;
    else {
        static unsigned n;
        ff12_cenv_cnt[CC_CHK_BAD]++;
        if (n++ < 12) {
            static const char *const why[5] = {"", "PRIM", "vertex count", "uniforms", "vertices"};
            LOG("CENV check f%llu: strip %d of the item differs (%s): PRIM %llx / %llx, %d / %d vertices\n",
                (unsigned long long)hle_frame, chk_i - 1, why[bad], (unsigned long long)c->prim, (unsigned long long)prim,
                c->nv, nv);
            if (bad == 3)
                for (int k = 0; k < 28; k++) {
                    const float *a = (const float *)&c->u, *b = (const float *)u;
                    if (memcmp(&a[k], &b[k], 4)) LOG("CENV check   uniform %d: %08x / %08x\n", k, *(const uint32_t *)&a[k], *(const uint32_t *)&b[k]);
                }
        }
    }
    if (chk_i == ff12_cenv_chk_n) ff12_cenv_chk_n = chk_i = 0;
}
/* ff12_gfx_do after a VIF1 tag or data: the end of the checked mesh's REF data (its VIF / VU state then compared) */
FF12_HOT void ff12_cenv_chk_gfx(const uint8_t *tag, uint32_t n)
{
    if (!chk_wait) return;
    if (chk_wait == 1) {
        if (!tag) return;
        chk_wait = 2;
        if (chk_left) return;
    } else if (tag) {
        static unsigned k;
        if (k++ < 10) LOG("CENV check f%llu: a DMA tag before the mesh's data ended\n", (unsigned long long)hle_frame);
        chk_wait = 0;
        return;
    } else chk_left -= n < chk_left ? n : chk_left;
    if (chk_left) return;
    chk_wait = 0;
    ff12_vif1_cenv_chk_end();
}

void ff12_cenv_stats(void)
{
    static uint64_t last;
    if (hle_frame < last + 600) return;
    last = hle_frame;
    const uint64_t *c = ff12_cenv_cnt;
    LOG("CENV f%llu: VIF1 side: DRAW %llu (B2 kind 3 %llu, strip by strip %llu), batches %llu (degenerate %llu), "
        "fallbacks: native path off %llu, VIF MODE %llu, PRMODECONT attributes %llu, B2 refused %llu, no mesh %llu; "
        "defines %llu, resets %llu%s", (unsigned long long)hle_frame, (unsigned long long)c[CC_DRAW],
        (unsigned long long)c[CC_ITEMS_B2], (unsigned long long)c[CC_ITEMS_STRIP], (unsigned long long)c[CC_BATCH],
        (unsigned long long)c[CC_DEGEN], (unsigned long long)c[CC_FB_NATIVE], (unsigned long long)c[CC_FB_MODE],
        (unsigned long long)c[CC_FB_ATTR], (unsigned long long)c[CC_FB_B2], (unsigned long long)c[CC_NOMESH],
        (unsigned long long)c[CC_DEFINE], (unsigned long long)c[CC_RESET], ff12_cenv_mode() == 2 ? "" : "\n");
    if (ff12_cenvn_mode())
        LOG("CENVN f%llu: VIF1 side: items with a native texture batched %llu, lost (drawn strip by strip) %llu, texture "
            "records %llu\n", (unsigned long long)hle_frame, (unsigned long long)c[CC_NTEX_B2],
            (unsigned long long)c[CC_NTEX_LOST], (unsigned long long)c[CC_TEXDEF]);
    if (ff12_cenv_mode() == 2)
        LOG("; check: strips equal %llu, differ %llu, predicted not drawn %llu, VIF / VU state after the mesh differs "
            "%llu\n", (unsigned long long)c[CC_CHK_OK], (unsigned long long)c[CC_CHK_BAD],
            (unsigned long long)c[CC_CHK_MISS], (unsigned long long)c[CC_CHK_STATE_BAD]);
}

/* ================================================================== --nenv (ff12_nenv.c): the env pass drawn natively
   from the map object, the meshes and textures of this file's caches named by id (the game's thread) */
uint64_t ff12_cenv_resets(void) { return g_cnt[G_RESET]; }
void ff12_cenv_nenv_begin(uint32_t obj)            /* a native env pass begins: as ff12_cenv_enter's set-up */
{
    g_log();
    g_cnt[G_CALLS]++;
    m_check(obj);
    if (ff12_cenvn_mode() && t_next_id >= CENV_MAX_TEX) g_reset();
    static uint32_t k;                             /* (--nenv: the whole-data checks at a quarter of the rate: the game
                                                      thread's cost, 1.4 ms/frame on the device in the field) */
    if ((k++ & 3) == 0) { if (ff12_cenvn_mode()) t_rotate(); g_rotate(); }
}
/* the mesh at addr (qwc quadwords) as an id (defined the first time); ~0u: this path cannot draw it */
uint32_t ff12_cenv_mesh_id(uint32_t addr, uint32_t qwc, int textured)
{
    GEnt *e = g_mesh(addr, qwc);
    return e && !(textured && e->nost) ? e->id : ~0u;
}
/* the item's texture: 0 none (untextured), id + 1, ~0u not native (the descriptor in *desc) */
uint32_t ff12_cenv_item_tex(uint32_t obj, uint32_t item, uint32_t inst, uint32_t *desc)
{
    ff12_eep_sub = EEP_S_NE_TDESC;                 /* (lane NENVLOOP: the descriptor apart) */
    uint32_t d = t_desc(obj, item, inst);
    ff12_eep_sub = EEP_S_NE_TEX;
    *desc = d;
    if (!d) return 0;
    TEnt *te = ff12_cenvn_mode() == 1 ? t_get(d, gb(item + 0x1d)) : NULL;
    return te ? te->id + 1 : ~0u;
}
