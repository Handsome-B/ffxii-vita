/* ff12_cchar3.c - option C, stage C4 M3a (--cchar3 N): the character builder's static REF payloads (mesh chunks,
 * texture images) kept by the VIF1 side and named by a record instead of copied every frame. The design, the records,
 * the exactness argument: ff12_cchar3.h; the measurements behind it: work/c_research/C4_M3.md.
 * The same store, a second instance (--uicache N, ff12_cchar3.h): the REF'd DIRECT / DIRECTHL data (GS IMAGE uploads)
 * of the UI stage fn_00325040, the effects' fn_002c9a80 and the env draw, measured with host FF12_TEXSRC
 * (src/host/ff12_texsrc.c). Each instance has its own entries, store, record kinds and counters. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "ff12_cenv.h"
#include "ff12_cchar3.h"
#include "ff12_intake.h"
#include "ff12_v1p.h"
#include "ff12_icount.h"

typedef uint32_t u32;

int ff12_cchar3_opt = -1;
int ff12_cchar3_mb = 2;
int ff12_cchar3_depth;
int ff12_uicache_opt = -1;
int ff12_uicache_mb = 6;
int ff12_uicache_depth;
static int m_state = -1, u_state = -1;
int ff12_cchar3_mode(void)
{
#ifdef FF12_NCREC_ONLY                             /* (the Vita: characters as --nchar 3 records: no store for the builder) */
    return 0;
#endif
    if (m_state >= 0) return m_state;
    const char *e = getenv("FF12_CCHAR3");
    int m = ff12_cchar3_opt >= 0 ? ff12_cchar3_opt : e ? atoi(e) : FF12_DEF_CCHAR3;
    const char *mb = getenv("FF12_CCHAR3MB");
    if (mb) ff12_cchar3_mb = atoi(mb);
    if (ff12_cchar3_mb < 1) ff12_cchar3_mb = 1;
    if (ff12_cchar3_mb > 64) ff12_cchar3_mb = 64;
    m_state = m <= 0 ? 0 : m >= 2 ? 2 : 1;
    if (m_state)
        LOG("CCHAR3: --cchar3 %d: the character builder's static REF data (mesh chunks, texture images) %s (store %d MB)\n",
            m_state, m_state == 2 ? "kept and checked against the guest's bytes at every hit (check, nothing changes)"
                                  : "kept by the VIF1 side and named by a record", ff12_cchar3_mb);
    return m_state;
}
int ff12_uicache_mode(void)
{
    if (u_state >= 0) return u_state;
    const char *e = getenv("FF12_UICACHE");
    int m = ff12_uicache_opt >= 0 ? ff12_uicache_opt : e ? atoi(e) : FF12_DEF_UICACHE;
    const char *mb = getenv("FF12_UICACHEMB");
    if (mb) ff12_uicache_mb = atoi(mb);
    if (ff12_uicache_mb < 1) ff12_uicache_mb = 1;
    if (ff12_uicache_mb > 64) ff12_uicache_mb = 64;
    u_state = m <= 0 ? 0 : m >= 2 ? 2 : 1;
    if (u_state)
        LOG("UICACHE: --uicache %d: the UI stage's, the effects' and the env draw's REF'd IMAGE data %s (store %d MB)\n",
            u_state, u_state == 2 ? "kept and checked against the guest's bytes at every hit (check, nothing changes)"
                                  : "kept by the VIF1 side and named by a record", ff12_uicache_mb);
    return u_state;
}

/* two 32-bit lanes (cheap on the Vita's 32-bit core: a 64-bit multiply is three), 8 bytes a step; each step a bijection
   of a lane's state for the same input, so a single changed word always changes the result */
static uint64_t whash(const uint8_t *p, size_t n, uint64_t h)
{
    uint32_t a = (uint32_t)h, b = (uint32_t)(h >> 32) ^ 0x9E3779B9u;
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        uint32_t x, y;
        memcpy(&x, p + k, 4); memcpy(&y, p + k + 4, 4);
        a = (a ^ x) * 0x9E3779B1u; a ^= a >> 15;
        b = (b ^ y) * 0x85EBCA77u; b ^= b >> 13;
    }
    for (; k < n; k++) a = (a ^ p[k]) * 0x01000193u;
    return (uint64_t)b << 32 | a;
}
static inline uint32_t chash(const uint8_t *p, size_t n) { uint64_t h = whash(p, n, 0x2545F4914F6CDD1Dull); return (uint32_t)(h ^ h >> 32); }

static inline u32 lines(const uint8_t *p, size_t n)   /* the 64-byte cache lines of [p, p + n) */
{
    uintptr_t a = (uintptr_t)p;
    return n ? (u32)(((a + n - 1) >> 6) - (a >> 6) + 1) : 0;
}

/* ------------------------------------------------------------------ the game's thread */
#define C3_MIN 8u                                  /* quadwords: smaller REFs (bone matrices: 4) go as before */
#define C3_MAX 32768u                              /* quadwords: larger REFs (512 KB; a DEF is one ring record) as before */
#define C3_WHOLE 16u                               /* up to this (256 bytes, 4 cache lines) the key hashes every byte */
#define C3_CH 256u                                 /* bytes: the turn check's chunk (4 cache lines) */
#define C3_TN 16384                                /* entries (open addressing) */
enum { G_TAKEN, G_DEF, G_HIT, G_CHK, G_HITBYTES, G_DEFBYTES, G_STALE, G_RESET, G_FULLCHK, G_OUT, G_SMALL, G_SPLIT,
       G_NOTRAM, G_MAPLOAD, G_BIG, G_MPG, G_LINES, G_SAME, G_LAZY, G_LAZYBAD, G_DYN, G_N };   /* G_LINES: the source's cache lines read to decide
                                                      (host: per taken REF, the Vita's cost driver); G_SAME: hits decided
                                                      without reading the source */
typedef struct { u32 addr, n, off, st; uint64_t h; u32 vb, cidx, crot, nch, vchk, cg, dyn; } Ent;   /* (crowd2 --c3lazy: vchk the vblank
                                                      + 1 of its last full check, cg its container's header hash then, dyn
                                                      1 once its content changed) */   /* st: 0 empty, 1 used; vb: the
                                                      vblank + 1 it was last checked in; its chunks' hashes ch[cidx ..
                                                      + nch), the next to check crot */
typedef struct {                                   /* one instance: 0 the characters (--cchar3), 1 the UI (--uicache) */
    Ent *tab;                                      /* (C3_TN entries) */
    u32 t_used, s_next, s_cap, c_next, c_cap, r_addr, r_qwc, kind0;
    uint32_t *ch;                                  /* the entries' chunk hashes (game's thread) */
    int r_pend, r_direct, *mb, *state;
    uint64_t gc[G_N];
    uint64_t ic, icn, ict, ictn, ics, icsn;                   /* (host FF12_ICOUNT: instructions of the calls with data; of take) */
} Cache;
static Ent tab_ui[C3_TN];
#ifndef FF12_NCREC_ONLY
static Ent tab_ch[C3_TN];
#define TAB_CH tab_ch
#else
#define TAB_CH NULL                                /* (the Vita: no builder instance - ff12_cchar3_mode() is 0) */
#endif
static Cache cc[2] = {{.tab = TAB_CH, .kind0 = CR_C3DEF, .mb = &ff12_cchar3_mb, .state = &m_state},
                      {.tab = tab_ui, .kind0 = CR_UCDEF, .mb = &ff12_uicache_mb, .state = &u_state}};
static uint64_t gc_ui_notdirect;                   /* (--uicache: REF data without DIRECT left alone) */
static u32 rng_lo[2], rng_hi[2], rng_cg[2];
static int nrng;
/* --c3lazy N (crowd2, default 0): a character REF whose entry was fully checked within the last N vblanks, whose
   container's header (its first 64 bytes) hashes as it did then, and whose content never changed (not dyn), is taken
   without reading its source; every entry is still read in full at least every N vblanks, and a changed one is read
   every time from then on. Map loads reset the cache as before. FF12_C3LAZY_CHK=1 (host): the lazy hits read anyway,
   counted when the key differs (G_LAZYBAD: a hit that would have been stale). */
int ff12_c3lazy_opt = -1;
static int lz_n = -1, lz_chk;
static int c3lazy(void)
{
    if (lz_n >= 0) return lz_n;
    const char *e = getenv("FF12_C3LAZY");
    lz_n = ff12_c3lazy_opt >= 0 ? ff12_c3lazy_opt : e ? atoi(e) : FF12_DEF_C3LAZY;
    if (lz_n < 0) lz_n = 0;
#ifndef HLE_VITA
    lz_chk = getenv("FF12_C3LAZY_CHK") != NULL;
#endif
    if (lz_n) LOG("CCHAR3: --c3lazy %d: a static REF source fully read at least every %d vblanks (its container header every time)%s\n",
                  lz_n, lz_n, lz_chk ? ", lazy hits checked" : "");
    return lz_n;
}
static u32 cur_cg;                                  /* the container header hash of the REF being taken (0: not known) */

void (*ff12_cchar3_sink)(const void *rec, uint32_t nb);
static void emit(const void *rec, uint32_t nb)
{
    if (ff12_cchar3_sink) ff12_cchar3_sink(rec, nb);   /* (--cchar3b: into its record) */
    else ff12_cenv_emit(rec, nb);
}
static void emit_reset(Cache *K)
{
    if (K->tab) memset(K->tab, 0, sizeof(Ent) * C3_TN);
    K->t_used = 0;
    K->s_next = 0;
    K->c_next = 0;
    C3Rec r = {K->kind0 + 3, 0, 0, 0};
    emit(&r, sizeof r);
    K->gc[G_RESET]++;
}
void ff12_cchar3_mapload(void)
{
    if (ff12_cchar3_mode() > 0) { cc[0].gc[G_MAPLOAD]++; emit_reset(&cc[0]); }
    if (ff12_uicache_mode() > 0) { cc[1].gc[G_MAPLOAD]++; emit_reset(&cc[1]); }
}
#ifndef FF12_NCREC_ONLY
static void add_range(u32 obj)
{
    u32 base = gw(obj + 0x1d0);
    if (!base || (base & 15) || base >= HLE_RAM_SIZE || gw(base) != 0x50524640u) return;   /* "@FRP" */
    u32 size = gw(base + 8);
    if (size < 0x30 || size > HLE_RAM_SIZE - base) return;
    for (int k = 0; k < nrng; k++) if (rng_lo[k] == base) return;
    rng_lo[nrng] = base;
    rng_hi[nrng] = base + size;
    rng_cg[nrng] = c3lazy() ? (u32)(whash(hle_ram + base, 64, 0x9E3779B97F4A7C15ull) ^ size) | 1u : 0;
    nrng++;
}
void ff12_cchar3_enter(uint32_t obj, uint32_t obj2)
{
    if (ff12_cchar3_mode() <= 0) return;
    if (ff12_cchar3_depth++ == 0) {
        nrng = 0;
        cc[0].r_pend = 0;
        add_range(obj & (HLE_RAM_SIZE - 1));
        add_range(obj2 & (HLE_RAM_SIZE - 1));
    }
}
void ff12_cchar3_leave(void)
{
    if (ff12_cchar3_depth > 0 && --ff12_cchar3_depth == 0) { nrng = 0; cc[0].r_pend = 0; }
}
#else
void ff12_cchar3_enter(uint32_t obj, uint32_t obj2) { (void)obj; (void)obj2; }
void ff12_cchar3_leave(void) { }
#endif
void ff12_uicache_enter(void)
{
    if (ff12_uicache_mode() > 0 && ff12_uicache_depth++ == 0) cc[1].r_pend = 0;
}
void ff12_uicache_leave(void)
{
    if (ff12_uicache_depth > 0 && --ff12_uicache_depth == 0) cc[1].r_pend = 0;
}
static Ent *find(Cache *K, u32 addr, u32 n, Ent **fr)
{
    *fr = NULL;
    u32 s = ((addr >> 4) * 0x9E3779B1u ^ n * 0x85EBCA77u) & (C3_TN - 1);
    for (u32 k = 0; k < C3_TN; k++, s = (s + 1) & (C3_TN - 1)) {
        Ent *e = &K->tab[s];
        if (!e->st) { *fr = e; return NULL; }
        if (e->addr == addr && e->n == n) return e;
    }
    return NULL;
}
static void send(u32 kind, u32 addr, u32 n, u32 off, const uint8_t *data)
{
    static uint8_t *buf;
    static size_t cap;
    size_t nb = sizeof(C3Rec) + (data ? 16u * (size_t)n : 0);
    if (nb > cap) { free(buf); cap = nb + 4096; buf = malloc(cap); if (!buf) abort(); }
    C3Rec *r = (C3Rec *)buf;
    r->kind = kind; r->n = n; r->addr = addr; r->off = off;
    if (data) memcpy(r + 1, data, 16u * (size_t)n);
    emit(buf, (uint32_t)nb);
}
/* the key: the whole data up to C3_WHOLE quadwords, else 4 cache lines (64 bytes, line-aligned) spread over it */
static uint64_t key(Cache *K, const uint8_t *data, u32 n)
{
    if (n <= C3_WHOLE) { K->gc[G_LINES] += lines(data, 16u * n); return whash(data, 16u * n, 0xCBF29CE484222325ull ^ n); }
    uint64_t h = 0x84222325CBF29CE4ull ^ n;
    const u32 b = K->r_addr >> 4;                  /* (the guest address's quadword: lines are 4 of them) */
    for (u32 k = 0; k < 4; k++) {
        int32_t q = (int32_t)(k * (n - 4) / 3);
        q -= (int32_t)((b + (u32)q) & 3u);
        if (q < 0) q += 4;
        h = whash(data + 16 * (size_t)q, 64, h);
    }
    K->gc[G_LINES] += 4;
    return h;
}
/* the REF data in hand (its source checked): 1 = taken (a DEF / REF / CHK record sent in its place). A hit costs at
   most 8 source cache lines (the key's 4, one chunk's 4); a source already found unchanged in this vblank is not read
   again; every chunk is checked in turn (a write the key's lines miss is found within the entry's nch hits) */
static int take(Cache *K, const uint8_t *data, uint32_t n)
{
    Ent *fr, *e;
    const u32 bytes = 16u * n, vb = (u32)hle_frame + 1u;
    if (!K->s_cap) {
        K->s_cap = (u32)*K->mb << 20;
        K->c_cap = K->s_cap / C3_CH + C3_TN / 2 + 1;
        K->ch = malloc(4u * (size_t)K->c_cap);
        if (!K->ch) { LOG("%s: no memory for the chunk hashes\n", K == &cc[0] ? "CCHAR3" : "UICACHE"); abort(); }
    }
    e = find(K, K->r_addr, n, &fr);
    K->gc[G_TAKEN]++;
    uint64_t h = 0;
    if (e && e->vb == vb) { K->gc[G_SAME]++; goto hit; }   /* found unchanged in this vblank already */
    if (K == &cc[0] && lz_n > 0 && e && !e->dyn && cur_cg && e->cg == cur_cg && vb - e->vchk < (u32)lz_n) {
        K->gc[G_LAZY]++;                           /* (--c3lazy: fully checked lately, its container unchanged) */
        if (lz_chk) { if (key(K, data, n) != e->h) K->gc[G_LAZYBAD]++; }
        e->vb = vb;
        goto hit;
    }
    h = key(K, data, n);
    if (e && e->h == h) {
        if (e->nch) {                              /* one chunk, in turn */
            u32 k = e->crot, o = k * C3_CH, len = bytes - o < C3_CH ? bytes - o : C3_CH;
            K->gc[G_LINES] += lines(data + o, len);
            K->gc[G_FULLCHK]++;
            if (chash(data + o, len) != K->ch[e->cidx + k]) {
                static unsigned nl;
                K->gc[G_STALE]++;
                if (nl++ < 20) LOG("%s f%llu: REF data %08x (%u quadwords) changed in chunk %u under its key: sent again\n",
                                   K == &cc[0] ? "CCHAR3" : "UICACHE", (unsigned long long)hle_frame, K->r_addr, n, k);
                goto def;
            }
            e->crot = k + 1 < e->nch ? k + 1 : 0;
        }
        e->vb = vb;
        e->vchk = vb;                              /* (--c3lazy: the key and one chunk read now) */
        e->cg = cur_cg;
        goto hit;
    }
def:;                                              /* a new entry, or new content at a known source: stored anew */
    const u32 was_dyn = e ? (e->dyn | 1u) : 0;     /* (--c3lazy: a known source with new content is dynamic from now on) */
    const u32 nch = n > C3_WHOLE ? (bytes + C3_CH - 1) / C3_CH : 0;
    if (K->s_next + bytes > K->s_cap || K->c_next + nch > K->c_cap || (!e && K->t_used >= C3_TN / 2)) {
        emit_reset(K);
        e = NULL;
        find(K, K->r_addr, n, &fr);
    }
    if (bytes > K->s_cap || nch > K->c_cap) return 0;
    if (!e) { e = fr; K->t_used++; }
    e->st = 1; e->addr = K->r_addr; e->n = n; e->h = h; e->off = K->s_next;
    e->vb = vb; e->cidx = K->c_next; e->nch = nch; e->crot = 0;
    e->vchk = vb; e->cg = cur_cg; e->dyn = was_dyn;
    if (was_dyn) K->gc[G_DYN]++;
    for (u32 k = 0; k < nch; k++) {
        u32 o = k * C3_CH;
        K->ch[e->cidx + k] = chash(data + o, bytes - o < C3_CH ? bytes - o : C3_CH);
    }
    K->c_next += nch;
    K->s_next += bytes;
    K->gc[G_DEF]++;
    K->gc[G_DEFBYTES] += bytes;
    ICW(K->ics, K->icsn, send(K->kind0, K->r_addr, n, e->off, data));
    return 1;
hit:
    K->gc[G_HIT]++;
    K->gc[G_HITBYTES] += bytes;
    if (*K->state == 2) { K->gc[G_CHK]++; ICW(K->ics, K->icsn, send(K->kind0 + 2, K->r_addr, n, e->off, data)); }
    else ICW(K->ics, K->icsn, send(K->kind0 + 1, K->r_addr, n, e->off, NULL));
    return 1;
}
/* a tag (it goes on as before): a REF's source noted (0); its data: 1 = a REF's whole data in guest RAM, in size */
static int ref_data(Cache *K, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    if (tag) {
        uint64_t t;
        memcpy(&t, tag, 8);
        K->r_pend = ((t >> 28) & 7) == 3;
        K->r_addr = (u32)(t >> 32);
        K->r_qwc = (u32)(t & 0xFFFF);
        u32 c2 = tag[11] & 0x7Fu, c3 = tag[15] & 0x7Fu;   /* the tag's two VIF codes (TTE) */
        K->r_direct = c2 == 0x50 || c2 == 0x51 || c3 == 0x50 || c3 == 0x51;
        return 0;
    }
    if (!K->r_pend) return 0;
    K->r_pend = 0;
    if (n != K->r_qwc) { K->gc[G_SPLIT]++; return 0; }
    if (n < C3_MIN) { K->gc[G_SMALL]++; return 0; }
    if (n > C3_MAX) { K->gc[G_BIG]++; return 0; }
    if ((K->r_addr & 0xF0000000u) || K->r_addr + 16u * n > HLE_RAM_SIZE || data != hle_ram + K->r_addr) {
        K->gc[G_NOTRAM]++;
        return 0;
    }
    return 1;
}
#ifndef FF12_NCREC_ONLY
static int cchar3_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    Cache *K = &cc[0];
    if (!ref_data(K, tag, data, n)) return 0;
    u32 r_addr = K->r_addr;
    int in = 0;
    cur_cg = 0;
    for (int k = 0; k < nrng && !in; k++) { in = r_addr >= rng_lo[k] && r_addr + 16u * n <= rng_hi[k]; if (in) cur_cg = rng_cg[k]; }
    if (!in) {                                     /* the skin / strip microcode chains (0x475a30 / 0x475a70's REFs:
                                                      NOP, MPG ... in the ELF's data, 0x004f0110-0x004fb6a0 seen) */
        const u32 *w = (const u32 *)data;
        if (w[0] == 0 && (w[1] >> 24) == 0x4Au && r_addr + 16u * n <= (u32)HLE_DATA_END) { in = 1; K->gc[G_MPG]++; }
    }
    if (!in) {
        static u32 seen[32];
        static int nseen;
        int k = 0;
        while (k < nseen && seen[k] != r_addr) k++;
        if (k == nseen && nseen < 32) {            /* (the first sources outside the containers, for the record) */
            seen[nseen++] = r_addr;
            const u32 *w = (const u32 *)data;
            LOG("CCHAR3 f%llu: REF data outside the containers: %08x, %u quadwords, first words %08x %08x %08x %08x\n",
                (unsigned long long)hle_frame, r_addr, n, w[0], w[1], w[2], w[3]);
        }
        K->gc[G_OUT]++;
        return 0;
    }
    int r;
    ICW(K->ict, K->ictn, r = take(K, data, n));
    return r;
}
#else
#endif
/* --uicache: a REF whose tag carries DIRECT / DIRECTHL: the GS IMAGE data of an upload from guest RAM */
static int uicache_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    Cache *K = &cc[1];
    if (!tag && K->r_pend && !K->r_direct) { K->r_pend = 0; gc_ui_notdirect++; return 0; }
    if (!ref_data(K, tag, data, n)) return 0;
    int r;
    ICW(K->ict, K->ictn, r = take(K, data, n));
    return r;
}

#ifndef FF12_NCREC_ONLY
/* --nchar (ff12_cchar3b_emit_chain): a REF whose entry was found unchanged in this vblank already - its REF record
   sent at once, without the tag / range / key steps (the same record take() would send); 0: go the usual way */
int ff12_cchar3_take_quick(uint32_t addr, uint32_t n)
{
    Cache *K = &cc[0];
    if (*K->state != 1 || !K->s_cap) return 0;
    Ent *fr, *e = find(K, addr, n, &fr);
    if (!e || e->vb != (u32)hle_frame + 1u) return 0;
    K->gc[G_TAKEN]++; K->gc[G_SAME]++; K->gc[G_HIT]++; K->gc[G_HITBYTES] += 16u * n;
    K->r_pend = 0;
    send(K->kind0 + 1, addr, n, e->off, NULL);
    return 1;
}
int ff12_cchar3_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    int r;
    if (tag) return cchar3_gfx(tag, data, n);
    ICW(cc[0].ic, cc[0].icn, r = cchar3_gfx(tag, data, n));
    return r;
}
#else
int ff12_cchar3_take_quick(uint32_t addr, uint32_t n) { (void)addr; (void)n; return 0; }
int ff12_cchar3_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n) { (void)tag; (void)data; (void)n; return 0; }
#endif
int ff12_uicache_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    int r;
    if (tag) return uicache_gfx(tag, data, n);
    ICW(cc[1].ic, cc[1].icn, r = uicache_gfx(tag, data, n));
    return r;
}

/* ------------------------------------------------------------------ the VIF1 side */
enum { V_DEF, V_REF, V_CHK_OK, V_CHK_BAD, V_RESET, V_BAD, V_N };
static uint64_t vc[2][V_N];
static uint8_t *store[2];
static size_t store_cap[2];
#ifdef HLE_VITA
#include <psp2/kernel/sysmem.h>
#endif
/* a store: on the Vita a memory block of its own (the physically contiguous pool, else main memory), outside the
   newlib heap the game's RAM image and the renderer share (8 + 8 MB from that heap overflowed it at f4612) */
static uint8_t *store_alloc(size_t sz, const char *name)
{
#ifdef HLE_VITA
    static const unsigned types[2] = {SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW, SCE_KERNEL_MEMBLOCK_TYPE_USER_RW};
    static const size_t gran[2] = {1u << 20, 4096};
    for (int k = 0; k < 2; k++) {
        size_t s = (sz + gran[k] - 1) & ~(gran[k] - 1);
        SceUID id = sceKernelAllocMemBlock(name, types[k], s, NULL);
        void *b = NULL;
        if (id >= 0 && sceKernelGetMemBlockBase(id, &b) >= 0 && b) {
            LOG("%s: store of %u KB in %s memory\n", name, (unsigned)(s >> 10), k ? "main" : "phycont");
            return b;
        }
        if (id >= 0) sceKernelFreeMemBlock(id);
    }
    LOG("%s: no memory block for the store: from the heap\n", name);
#endif
    return malloc(sz);
}
void ff12_gfx_do(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n, uint64_t frame);
extern ptrdiff_t ff12_gfx_src_delta;               /* (pack_main.c: the data's EE address minus the bytes' address) */

/* --vif1cut 1 (ff12_cchar3.h): the stored payloads' content serials, by store offset (per instance; cleared at the
   store's reset: offsets are reused after it) */
int ff12_vif1cut_opt = -1;
int ff12_vc_hooks;
static int vc_state = -1;
uint64_t ff12_vc_st[8];
FF12_HOT int ff12_vif1cut(void)
{
    if (vc_state >= 0) return vc_state;
    const char *e = getenv("FF12_VIF1CUT");
    int m = ff12_vif1cut_opt >= 0 ? ff12_vif1cut_opt : e ? atoi(e) : FF12_DEF_VIF1CUT;
    vc_state = m < 0 ? 0 : m;
    ff12_vc_hooks = (vc_state & VC_HOOKS) != 0;
    if (vc_state)
        LOG("VIF1CUT: --vif1cut %d:%s\n", vc_state, vc_state & VC_C3SER ? " the --cchar3 / --uicache stored payloads "
            "replayed as named chunks (--intake compares and MPG memcmps of unchanged ones skipped)" : "");
    return vc_state;
}
#define VS_N C3_TN                                 /* (an epoch holds fewer entries than the game's table: C3_TN / 2) */
static struct { u32 off1, ser; } vs_tab[2][VS_N];  /* off1: offset + 1 (0 free) */
static u32 vs_next = 0x80000000u;                  /* (the game's thread's serials count up from 1: never this high) */
static u32 vs_slot(u32 off) { u32 h = (off >> 4) * 0x9E3779B1u; return (h >> 16) & (VS_N - 1); }
static u32 vs_def(int i, u32 off)
{
    u32 s = vs_slot(off);
    for (u32 k = 0; k < VS_N; k++, s = (s + 1) & (VS_N - 1))
        if (!vs_tab[i][s].off1 || vs_tab[i][s].off1 == off + 1) {
            if (++vs_next == 0) vs_next = 0x80000000u;
            vs_tab[i][s].off1 = off + 1;
            vs_tab[i][s].ser = vs_next;
            return vs_next;
        }
    return 0;
}
static u32 vs_get(int i, u32 off)
{
    u32 s = vs_slot(off);
    for (u32 k = 0; k < VS_N; k++, s = (s + 1) & (VS_N - 1)) {
        if (!vs_tab[i][s].off1) return 0;
        if (vs_tab[i][s].off1 == off + 1) return vs_tab[i][s].ser;
    }
    return 0;
}
FF12_HOT static void replay_ser(const uint8_t *p, u32 addr, u32 n, uint64_t frame, u32 ser)
{
    ptrdiff_t was = ff12_gfx_src_delta;
    ff12_gfx_src_delta = (ptrdiff_t)((intptr_t)(hle_ram + addr) - (intptr_t)p);
    /* --texgen: the stored bytes are the guest's REF'd bytes at DMA time (this instance's exactness argument,
       ff12_cchar3.h; --cchar3 2 checks it), i.e. as read in the record's vblank */
    extern uint32_t ff12_tg_rseq;
    uint32_t tgr = ff12_tg_rseq;
    ff12_tg_rseq = (uint32_t)frame + 2u;
    { extern int ff12_v1mem; extern uint64_t ff12_v1mem_b[5];
      if (ff12_v1mem) { ff12_v1mem_b[0] += 16u * n; if (ff12_v1mem & 32) { extern void ff12_v1mem_touch(const void *, uint32_t); ff12_v1mem_touch(p, 16u * n); } } }   /* (debug --v1mem) */
    if (ser) {                                     /* (--vif1cut 1: the payload as a named chunk; none is current here:
                                                      every item that names one clears it after itself) */
        ff12_vc_st[0]++;
        ff12_vc_st[1] += 16u * n;
        ff12_chunk_cur(ser, p, 16u * n);
        ff12_gfx_do(1, NULL, p, n, frame);
        ff12_chunk_cur(0, NULL, 0);
    } else ff12_gfx_do(1, NULL, p, n, frame);
    ff12_tg_rseq = tgr;
    ff12_gfx_src_delta = was;
}
static void replay(const uint8_t *p, u32 addr, u32 n, uint64_t frame) { replay_ser(p, addr, n, frame, 0); }
FF12_HOT int ff12_cchar3_rec(const void *rec, uint32_t nb, uint64_t frame)
{
    const C3Rec *r = (const C3Rec *)rec;
    if (r->kind == CR_C3B) return ff12_cchar3b_rec(rec, nb, frame);
    if (r->kind < CR_C3DEF || r->kind > CR_UCRESET) return 0;
    V1P_SCOPE(V1P_C3REP);                          /* (--vif1prof) */
    const int i = r->kind >= CR_UCDEF;             /* the instance */
    const u32 kind = r->kind - (i ? (u32)(CR_UCDEF - CR_C3DEF) : 0u);
    uint64_t *v = vc[i];
    if (!store[i]) {
        int mb = i ? ff12_uicache_mb : ff12_cchar3_mb;
        store_cap[i] = (size_t)mb << 20;
        store[i] = store_alloc(store_cap[i], i ? "UICACHE" : "CCHAR3");
        if (!store[i]) { LOG("%s: no memory for the store (%u MB)\n", i ? "UICACHE" : "CCHAR3", (unsigned)mb); abort(); }
    }
    size_t bytes = 16u * (size_t)r->n;
    const uint8_t *d = (const uint8_t *)(r + 1);
    if (kind == CR_C3RESET) {
        v[V_RESET]++;
        if (!i) { void ff12_cchar_skip_reset(void); ff12_cchar_skip_reset(); }
        if (ff12_vif1cut() & VC_C3SER) memset(vs_tab[i], 0, sizeof vs_tab[i]);   /* (offsets are reused from here) */
        return 1;
    }
    if ((size_t)r->off + bytes > store_cap[i] || (kind != CR_C3REF && nb < sizeof *r + bytes)) {
        v[V_BAD]++;                                /* (never: the game's thread keeps the offsets inside the store) */
        return 1;
    }
    uint8_t *s = store[i] + r->off;
    const int vc = ff12_vif1cut() & VC_C3SER;
    switch (kind) {
    case CR_C3DEF:
        { void ff12_ncut_dbg_tick(uint64_t, int, int); if (!i) ff12_ncut_dbg_tick(frame, 0, 0); }
        memcpy(s, d, bytes);
        v[V_DEF]++;
        replay_ser(s, r->addr, r->n, frame, vc ? vs_def(i, r->off) : 0);
        break;
    case CR_C3REF:
        v[V_REF]++;
        if (!i) {                                  /* (--ncharskip: a decoded chunk the next MSCAL draws natively) */
            int ff12_cchar_skip(const uint8_t *data, uint32_t addr, uint32_t n, uint32_t off);
            { void ff12_ncut_dbg_tick(uint64_t, int, int); int sk_ = ff12_cchar_skip(s, r->addr, r->n, r->off); ff12_ncut_dbg_tick(frame, 1, sk_); if (sk_) break; }
        }
        replay_ser(s, r->addr, r->n, frame, vc ? vs_get(i, r->off) : 0);
        break;
    case CR_C3CHK:
        if (memcmp(s, d, bytes)) {
            static unsigned nl;
            v[V_CHK_BAD]++;
            if (nl++ < 20) {
                size_t k = 0;
                while (k < bytes && s[k] == d[k]) k++;
                LOG("%s check f%llu: REF data %08x (%u quadwords, store %08x): the stored copy differs from the guest's "
                    "bytes at byte %u\n", i ? "UICACHE" : "CCHAR3", (unsigned long long)frame, r->addr, r->n, r->off,
                    (unsigned)k);
            }
        } else v[V_CHK_OK]++;
        replay(d, r->addr, r->n, frame);           /* (the guest's bytes: the check changes nothing) */
        break;
    }
    return 1;
}

void ff12_cchar3_stats(void)
{
    static uint64_t last;
    if ((m_state <= 0 && u_state <= 0) || hle_frame < last + 600) return;
    last = hle_frame;
    ff12_cchar3_report();
}
static void cost_line(int i)                       /* the deciding cost per taken REF (host) */
{
    const Cache *K = &cc[i];
    if (!K->gc[G_TAKEN]) return;
    LOG("%s cost: source cache lines read to decide %.1f per taken REF, hits without reading %llu; host FF12_ICOUNT: "
        "%.0f instructions per data call (%llu calls), %.0f per take (%llu) of which the record %.0f\n", i ? "UICACHE" : "CCHAR3", (double)K->gc[G_LINES] / K->gc[G_TAKEN],
        (unsigned long long)K->gc[G_SAME], K->icn ? (double)K->ic / K->icn : 0.0, (unsigned long long)K->icn,
        K->ictn ? (double)K->ict / K->ictn : 0.0, (unsigned long long)K->ictn,
        K->ictn ? (double)K->ics / K->ictn : 0.0);
}
void ff12_cchar3_report(void)
{
    ff12_cchar3b_report();
    if (ff12_vc_st[0])
        LOG("VIF1CUT f%llu: stored payloads replayed as named chunks %llu (%.1f MB); MPG compares skipped %llu (%.1f MB)%s\n",
            (unsigned long long)hle_frame, (unsigned long long)ff12_vc_st[0], ff12_vc_st[1] / 1048576.0,
            (unsigned long long)ff12_vc_st[2], ff12_vc_st[3] / 1048576.0,
            ff12_vc_st[6] ? " - CHECK: MPG MISMATCHES" : "");
    if (m_state > 0) cost_line(0);
    if (u_state > 0) cost_line(1);
    const uint64_t *gc = cc[0].gc, *v = vc[0];
    if (m_state > 0) {
        LOG("CCHAR3 f%llu: REF data taken %llu (microcode %llu): hits %llu (%.1f MB not copied), defined %llu (%.1f MB), changed under the "
            "key %llu (chunk checks %llu), resets %llu (map loads %llu); left alone: outside the container %llu, "
            "small %llu, large %llu, split %llu, not RAM %llu; VIF1 side: defined %llu, named %llu, bad %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)gc[G_TAKEN], (unsigned long long)gc[G_MPG],
            (unsigned long long)gc[G_HIT],
            gc[G_HITBYTES] / 1048576.0, (unsigned long long)gc[G_DEF], gc[G_DEFBYTES] / 1048576.0,
            (unsigned long long)gc[G_STALE], (unsigned long long)gc[G_FULLCHK], (unsigned long long)gc[G_RESET],
            (unsigned long long)gc[G_MAPLOAD], (unsigned long long)gc[G_OUT], (unsigned long long)gc[G_SMALL], (unsigned long long)gc[G_BIG],
            (unsigned long long)gc[G_SPLIT], (unsigned long long)gc[G_NOTRAM], (unsigned long long)v[V_DEF],
            (unsigned long long)v[V_REF], (unsigned long long)v[V_BAD]);
        if (lz_n > 0)
            LOG("CCHAR3 lazy f%llu: hits without reading the source %llu (of which would-be stale, host check %llu); sources "
                "seen changing %llu\n", (unsigned long long)hle_frame, (unsigned long long)gc[G_LAZY],
                (unsigned long long)gc[G_LAZYBAD], (unsigned long long)gc[G_DYN]);
        if (m_state == 2)
            LOG("CCHAR3 check f%llu: hits compared %llu: equal %llu, MISMATCHES %llu\n", (unsigned long long)hle_frame,
                (unsigned long long)gc[G_CHK], (unsigned long long)v[V_CHK_OK], (unsigned long long)v[V_CHK_BAD]);
    }
    gc = cc[1].gc; v = vc[1];
    if (u_state > 0) {
        LOG("UICACHE f%llu: REF'd IMAGE data taken %llu: hits %llu (%.1f MB not copied), defined %llu (%.1f MB), changed under "
            "the key %llu (chunk checks %llu), resets %llu (map loads %llu); left alone: not DIRECT %llu, small %llu, "
            "large %llu, split %llu, not RAM %llu; VIF1 side: defined %llu, named %llu, bad %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)gc[G_TAKEN], (unsigned long long)gc[G_HIT],
            gc[G_HITBYTES] / 1048576.0, (unsigned long long)gc[G_DEF], gc[G_DEFBYTES] / 1048576.0,
            (unsigned long long)gc[G_STALE], (unsigned long long)gc[G_FULLCHK], (unsigned long long)gc[G_RESET],
            (unsigned long long)gc[G_MAPLOAD], (unsigned long long)gc_ui_notdirect, (unsigned long long)gc[G_SMALL],
            (unsigned long long)gc[G_BIG], (unsigned long long)gc[G_SPLIT], (unsigned long long)gc[G_NOTRAM],
            (unsigned long long)v[V_DEF], (unsigned long long)v[V_REF], (unsigned long long)v[V_BAD]);
        if (u_state == 2)
            LOG("UICACHE check f%llu: hits compared %llu: equal %llu, MISMATCHES %llu\n", (unsigned long long)hle_frame,
                (unsigned long long)gc[G_CHK], (unsigned long long)v[V_CHK_OK], (unsigned long long)v[V_CHK_BAD]);
    }
}
