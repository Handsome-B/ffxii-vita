/* ff12_cenv.c - option C, stage C2-lite (--cenv N): the environment's plain meshes from geometry cached once per
 * area. The design, the records and the fallbacks: ff12_cenv.h. This file: the game's thread (the env draw's pass list,
 * the REF taken in hle_pack_gfx, the mesh decoded once, the ids and the arena room) and the VIF1 side's mesh store and
 * --cenv 2 check (the DRAW record itself is ff12_vif1.c's: it needs the VIF / VU state). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_defaults.h"
#include "ff12_gpu.h"
#include "ff12_cenv.h"
#include "ff12_intake.h"

int ff12_cenv_opt = -1;
int ff12_cenv_mb = 4;
static int c_state = -1;
int ff12_cenv_mode(void)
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
static uint32_t d_nb, d_ns, d_nv, d_ni, d_flags;
static uint16_t d_cl, d_wl;
static uint64_t g_why[8];                          /* why a mesh is not taken (the log) */
enum { W_FORMAT, W_TAGS, W_DATA, W_Q, W_ROOM, W_STRIP };

static uint32_t vm[1024][4];                       /* VU1 data memory relative to TOPS, as the stream writes it */
static uint32_t vw[1024];                          /* the batch that wrote each quadword */

static float f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* the batch the stream has unpacked (serial ser): its strips, vertices, triangles; 0 = not as run_vs takes it */
static int dec_batch(uint32_t ser)
{
    const uint32_t T = 2;
    if (vw[T] != ser) { g_why[W_DATA]++; return 0; }
    uint32_t n = vm[T][3] & 0xFFFF;
    if (!n || d_nb >= CENV_MAX_BATCH) { g_why[W_ROOM]++; return 0; }
    uint32_t jj = 0, kk = 0, s0 = d_ns;
    for (; jj < n; kk++) {                         /* the strip tags (run_vs's test, and they add up to n exactly) */
        if (T + kk >= 1024 || vw[T + kk] != ser) { g_why[W_DATA]++; return 0; }
        const uint32_t *tag = vm[T + kk];
        uint32_t nloop = tag[0] & 0x7FFF;
        if (!nloop || nloop > 1000 || kk > 255 || !((tag[1] >> 14) & 1) || ((tag[1] >> 26) & 3) != 0 ||
            (tag[1] >> 28) != 3 || (tag[2] & 0xFFF) != 0x412) { g_why[W_TAGS]++; return 0; }
        uint32_t prim = (tag[1] >> 15) & 0x7FF, type = prim & 7;
        if (nloop < 3 || type < 3 || type > 5) { g_why[W_STRIP]++; return 0; }
        if (d_ns >= sizeof d_s / sizeof d_s[0]) { g_why[W_ROOM]++; return 0; }
        d_s[d_ns].nloop = (uint16_t)nloop;
        d_s[d_ns].prim = (uint16_t)prim;
        d_ns++;
        jj += nloop;
    }
    if (jj != n) { g_why[W_TAGS]++; return 0; }   /* (run_vs hands on nloop vertices of the last strip as they are) */
    if (d_nv + n > sizeof d_v / sizeof d_v[0] || d_nv + n > MAXV) { g_why[W_ROOM]++; return 0; }
    CenvBatch *b = &d_b[d_nb];
    b->v0 = (uint16_t)d_nv; b->nv = (uint16_t)n; b->s0 = (uint16_t)s0; b->ns = (uint16_t)(d_ns - s0);
    b->ext[0] = b->ext[2] = 1e30f; b->ext[1] = b->ext[3] = -1e30f;
    for (uint32_t j = 0; j < n; j++) {
        uint32_t ac = T + 8 + j, ap = T + 40 + j, as = T + 104 + j;
        if (as >= 1024 || vw[ac] != ser || vw[ap] != ser || vw[as] != ser) { g_why[W_DATA]++; return 0; }
        const uint32_t *pc = vm[ac], *pp = vm[ap], *ps = vm[as];
        if ((int32_t)ps[2] != 4096) { g_why[W_Q]++; return 0; }   /* Q = 1: the S / T extents need no division */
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
    uint32_t pick[3] = {0, n / 2, n - 1};
    for (int k = 0; k < 3; k++) memcpy(b->pick[k], vm[T + 40 + pick[k]], 16);
    b->i0 = d_ni;
    uint32_t base = d_nv;
    for (uint32_t s = s0; s < d_ns; s++) {         /* the triangles as B2 (m1_add) makes them, mesh-local */
        uint32_t nl = d_s[s].nloop, type = d_s[s].prim & 7, ntri = type == 3 ? nl / 3 : nl - 2;
        if (d_ni + 3 * ntri > sizeof d_i / sizeof d_i[0]) { g_why[W_ROOM]++; return 0; }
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
    memset(vw, 0, sizeof vw);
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
            !(imm & 0x8000)) { g_why[W_FORMAT]++; return 0; }
        uint32_t n = num ? num : 256, usn = (imm >> 14) & 1, a = imm & 0x3FF;
        uint32_t vb = f == 0x6C ? 16 : f == 0x6D ? 8 : 4, words = (n * vb + 3) / 4;
        if (i + 1 + words > nw || a + n > 1024) { g_why[W_FORMAT]++; return 0; }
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
    if (!d_nb) { g_why[W_FORMAT]++; return 0; }
    d_cl = (uint16_t)cl; d_wl = (uint16_t)wl;
    d_flags = CF_ATTR_SAME;
    for (uint32_t s = 1; s < d_ns; s++)
        if ((d_s[s].prim ^ d_s[0].prim) & (16 | 64 | 256 | 512)) d_flags &= ~(uint32_t)CF_ATTR_SAME;
    return 1;
}

/* --- the ids, the arena room, the meshes' identity ---------------------------------------------------------------- */
typedef struct { uint32_t addr, qwc, id, nv; uint64_t sh, fh; uint8_t st; } GEnt;   /* st: 0 empty, 1 ok, 2 not taken, 3 gone */
#define GN 16384
static GEnt gt[GN];
static uint32_t g_next_id, g_next_v, g_cap_v, g_rot;
static uint64_t g_cnt[16];
enum { G_DEF, G_RESET, G_HIT, G_SAMPLE_CHG, G_FULL_CHG, G_BAD, G_DRAW, G_ITEMS, G_PLAIN, G_CALLS, G_LOST, G_SKIPBAD,
       G_MAPLOAD, G_AREA, G_STALE };
static int g_verify = -1;                          /* host FF12_CENV_VERIFY=1: every hit hashed whole (debug) */
static int g_any;                                  /* an entry made since the last RESET */
static uint64_t g_frame_items, g_frame_plain, g_frame_taken, g_frame_bad;
static uint32_t gslot(uint32_t addr, uint32_t qwc) { uint32_t k = addr * 0x9E3779B1u ^ qwc * 0x85EBCA77u; return (k ^ (k >> 15)) & (GN - 1); }
static uint64_t sample_hash(const uint8_t *p, uint32_t qwc)
{
    uint64_t h = 0xCBF29CE484222325ull ^ qwc;
    for (uint32_t k = 0; k < 16; k++) {
        uint32_t q = qwc > 1 ? (uint32_t)((uint64_t)k * (qwc - 1) / 15) : 0;
        h = fnv64(p + 16 * (size_t)q, 16, h);
    }
    return h;
}
static void g_reset(void)
{
    memset(gt, 0, sizeof gt);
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
static GEnt *g_mesh(uint32_t addr, uint32_t qwc)
{
    const uint8_t *p = hle_ram + (addr & (HLE_RAM_SIZE - 1));
    if ((addr & (HLE_RAM_SIZE - 1)) + 16ull * qwc > HLE_RAM_SIZE || !qwc) return NULL;
    uint64_t sh = sample_hash(p, qwc);
    GEnt *e = g_find(addr, qwc);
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
        e->st = 3;
    } else if (e) { g_cnt[G_SAMPLE_CHG]++; e->st = 3; }   /* its data changed: defined again */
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
    e->addr = addr; e->qwc = qwc; e->sh = sh; e->fh = ff12_img_hash(p, 16 * (size_t)qwc); e->st = 1;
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
static void g_rotate(void)
{
    uint32_t done = 0;
    for (uint32_t k = 0; k < 2048 && done < ROT_BYTES; k++) {
        GEnt *e = &gt[g_rot++ & (GN - 1)];
        if (e->st != 1) continue;
        const uint8_t *p = hle_ram + (e->addr & (HLE_RAM_SIZE - 1));
        done += 16u * e->qwc;
        if (ff12_img_hash(p, 16 * (size_t)e->qwc) != e->fh) {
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
    memset(x_on, 0, sizeof x_on);
    g_call_plain = g_call_taken = g_call_bad = 0;
    uint32_t list = obj + 0x160 + 16 * pass, items = gw(list), codes = gw(list + 4), count = gw(list + 8);
    uint32_t itab = gw(obj + 0x12c), mtab = gw(obj + 0x130);
    if (count > 8192) count = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t code = (gh(codes + 2 * (i >> 3)) >> (2 * (i & 7))) & 3;
        if (code >= 2) continue;
        uint32_t idx = gh(items + 2 * i), item = itab + 48 * idx, flags = gw(item + 0x0c);
        int32_t mi = (int16_t)gh(item);
        uint32_t t0 = gw(mtab + 4 * (uint32_t)(mi + 1)) & 0xFFFFFF, t1 = gw(mtab + 4 * (uint32_t)(mi + 2)) & 0xFFFFFF;
        uint32_t mesh = mtab + 16 * t0;
        g_cnt[G_ITEMS]++;
        if (gw(mesh + 0x30) != 0 || (flags & ((1u << 7) | (1u << 8) | (1u << 15)))) continue;   /* (entry 0xf0 only) */
        g_cnt[G_PLAIN]++;
        g_call_plain++;
        x_add(mesh + 0x40, t1 - t0 - 4);
    }
    g_rotate();
    g_open = 1;
}
void ff12_cenv_leave(void)
{
    if (!g_open) return;
    g_open = 0;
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
    GEnt *e = g_mesh(addr, qwc);
    if (!e) { g_call_bad++; g_frame_bad++; return 0; }
    CenvRec r;
    memset(&r, 0, sizeof r);
    r.kind = CR_DRAW; r.id = e->id; r.addr = addr; r.qwc = qwc;
    ff12_cenv_emit(&r, sizeof r);
    g_cnt[G_DRAW]++;
    g_call_taken++;
    if (ff12_cenv_mode() == 2) return 0;           /* (check: the REF goes on) */
    skip_left = qwc;
    skip_p = hle_ram + (addr & 0x1FFFFFF0u);
    return 1;
}

/* ================================================================== the VIF1 side */
uint64_t ff12_cenv_cnt[16];
static CenvMesh vmesh[CENV_MAX_ID];
static void *vmem[CENV_MAX_ID];
const CenvMesh *ff12_cenv_mesh(uint32_t id) { return id < CENV_MAX_ID && vmem[id] ? &vmesh[id] : NULL; }
extern int ff12_gs_fwd, ff12_b2_live;
void ff12_b2_sync(void);
static uint8_t *gs_buf;
static size_t gs_cap;
static void to_gs(const void *rec, uint32_t nb)
{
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
    if (r->kind != CR_DEFINE || r->id >= CENV_MAX_ID) return;
    ff12_cenv_cnt[CC_DEFINE]++;
    const uint8_t *p = (const uint8_t *)(r + 1);
    const CenvBatch *b = (const CenvBatch *)p;
    const CenvStrip *s = (const CenvStrip *)(p + r->nb * sizeof *b);
    const VtxN *v = (const VtxN *)((const uint8_t *)s + r->ns * sizeof *s);
    const uint16_t *ix = (const uint16_t *)(v + r->nv);
    size_t keep = r->nb * sizeof *b + r->ns * sizeof *s + r->nv * sizeof *v;   /* (the VIF1 side keeps all but the indices) */
    free(vmem[r->id]);
    vmem[r->id] = malloc(keep);
    if (!vmem[r->id]) { LOG("CENV: no memory for a mesh (%zu bytes)\n", keep); return; }
    memcpy(vmem[r->id], p, keep);
    CenvMesh *m = &vmesh[r->id];
    m->addr = r->addr; m->qwc = r->qwc; m->nv = r->nv; m->ni = r->ni; m->nb = r->nb; m->ns = r->ns; m->flags = r->flags;
    m->cl = r->cl; m->wl = r->wl;
    m->b = (const CenvBatch *)vmem[r->id];
    m->s = (const CenvStrip *)(m->b + r->nb);
    m->v = (const VtxN *)(m->s + r->ns);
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
static ChkStrip chk_q[4096];
int ff12_cenv_chk_n;
static int chk_i;
static int chk_wait;                               /* 1: the REF's tag next, 2: its data */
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
    if (ff12_cenv_chk_n >= (int)(sizeof chk_q / sizeof chk_q[0])) return;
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
void ff12_cenv_chk_gfx(const uint8_t *tag, uint32_t n)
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
    if (ff12_cenv_mode() == 2)
        LOG("; check: strips equal %llu, differ %llu, predicted not drawn %llu, VIF / VU state after the mesh differs "
            "%llu\n", (unsigned long long)c[CC_CHK_OK], (unsigned long long)c[CC_CHK_BAD],
            (unsigned long long)c[CC_CHK_MISS], (unsigned long long)c[CC_CHK_STATE_BAD]);
}
