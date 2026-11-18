/* ff12_intake.c - --intake N (default 0; host FF12_INTAKE=N): the content hash of host -> local transfers made where
 * the GIF stream is produced, not on the GS thread.
 *
 * With --gsthread 2 the VIF1 thread (core 1) copies every DIRECT / PATH3 GIF packet into the ring of the GS thread
 * (core 2), which then captures each upload's IMAGE data linearly and hashes all of it (texpool_image: FNV-64, a
 * 64-bit multiply per 8 bytes, expensive on a 32-bit core). Here the producer walks the same GIF stream (paths 2 and
 * 3: its own tag state per path, the A+D writes of BITBLTBUF / TRXPOS / TRXREG / TRXDIR) and hashes each upload's IMAGE
 * bytes as they pass - exactly the bytes the GS side will capture, since both read the same stream of that path and
 * count its TRXDIR writes the same way. The hash goes into a table (per path, by the transfer's number); the GS side
 * takes it when the transfer it captured has that number, the same destination and length and got all its data from
 * that path, else it hashes as before. The hash function is the same: the names, and so the frames, are identical.
 *
 * --intake 2: also a cache of the last data of each upload (keyed by its EE source, destination and size): a re-sent
 * upload is compared with it (memcmp-like, no multiplies) and its hash reused when every byte is equal; when a byte
 * differs, the equal prefix is hashed from the copy and the rest from the stream (the copy updated). Exact: a reused
 * hash is always the hash of the same bytes.
 * --intake 3: as 2, but an upload that is not a reuse is left to the GS side (no producer hash, no hint); an entry's
 * hash is made from its copy at its first reuse. One-off and changing uploads then cost the producer a copy only.
 *
 * Producer-side cost controls (all exact: they only choose which side hashes):
 *   --intakemin N (host FF12_INTAKE_MIN): uploads shorter than N bytes are left to the GS side (default 0);
 *   --intakepaths M (host FF12_INTAKE_PATHS): bit 2 PATH2, bit 3 PATH3 (default 12, both);
 *   the cache evicts only entries not used for 2 vblanks (else the new upload is not cached), so a working set larger
 *   than the budget keeps a stable part that hits instead of every upload evicting the next one (LRU on a cycle);
 *   budget eviction from an LRU list (no scan of the table); an entry whose data changed is compared / copied again
 *   only after a back-off (1, 3, 7 .. 31 uploads; hashed here or left to the GS side meanwhile);
 *   the compare prefetches both sides and compares 16 bytes at a time (same(); --intakecmp 0: the scalar loop);
 *   GIF loops that cannot write a transfer register (REGLIST, PACKED without A+D) are passed over whole;
 *   the hint table's writer uses store barriers (dmb ishst on ARM) instead of full ones.
 *
 * Threads: the producer writes a slot (seqlock: its number zeroed, the fields, the number) before the ring record
 * that completes the transfer is published (the ring's barrier orders them); the GS side reads it seqlock-wise. A slot
 * overwritten before the GS side read it (the producer >4096 transfers ahead) is a miss: hashed on the GS side. */
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "ff12_intake.h"
#include "ff12_v1f.h"
#include "ff12_texgen.h"

int ff12_intake = -1;
int ff12_intake_mb = -1;
int ff12_intake_min = -1;
int ff12_intake_paths = -1;
static int in_state = -1;
static size_t in_min;
static int in_paths;
static int envi(const char *n, int def) { const char *e = getenv(n); return e ? atoi(e) : def; }
int ff12_texmgr = -1;
static int tm_state = -1;
FF12_HOT int ff12_texmgr_on(void)
{
    if (tm_state >= 0) return tm_state;
    if (ff12_texmgr < 0) ff12_texmgr = envi("FF12_TEXMGR", FF12_DEF_TEXMGR);
    tm_state = ff12_texmgr > 0 ? (ff12_texmgr > 2 ? 2 : ff12_texmgr) : 0;
    if (tm_state) LOG("GS: --texmgr %d (uploads keyed by their EE source%s)\n", tm_state,
                      tm_state >= 2 ? "; unchanged ones read by reference from the --intake 2 cache" : "");
    return tm_state;
}
uint64_t ff12_tm_st[8];
volatile int ff12_tm_live;
static TmBuf *tm_alloc(size_t len)
{
    TmBuf *b = malloc(sizeof(TmBuf) + len);
    if (!b) return NULL;
    b->refs = 1;
    b->len = (uint32_t)len;
    __atomic_add_fetch(&ff12_tm_live, 1, __ATOMIC_RELAXED);
    ff12_tm_st[3]++;
    return b;
}
void ff12_tm_ref(TmBuf *b) { __atomic_add_fetch(&b->refs, 1, __ATOMIC_RELAXED); }
FF12_HOT void ff12_tm_unref(TmBuf *b)
{
    if (!b) return;
    if (__atomic_sub_fetch(&b->refs, 1, __ATOMIC_ACQ_REL) == 0) {   /* (the last reader's reads done before the free) */
        __atomic_sub_fetch(&ff12_tm_live, 1, __ATOMIC_RELAXED);
        free(b);
    }
}
static int tm_shared(TmBuf *b) { return __atomic_load_n(&b->refs, __ATOMIC_ACQUIRE) > 1; }
FF12_HOT int ff12_intake_on(void)
{
    if (in_state >= 0) return in_state;
    if (ff12_intake < 0) ff12_intake = envi("FF12_INTAKE", FF12_DEF_INTAKE);
    if (ff12_intake_min < 0) ff12_intake_min = envi("FF12_INTAKE_MIN", 0);
    if (ff12_intake_paths < 0) ff12_intake_paths = envi("FF12_INTAKE_PATHS", 12);
    in_min = (size_t)ff12_intake_min;
    in_paths = ff12_intake_paths & 12;
    in_state = ff12_intake > 0 ? (ff12_intake > 3 ? 3 : ff12_intake) : 0;
    if (in_state) LOG("GS: --intake %d (upload hashes made on the producer side%s), --intakemin %d, --intakepaths %d\n",
                      in_state, in_state == 2 ? ", reused for unchanged re-sends" :
                      in_state == 3 ? ", reused for unchanged re-sends, others left to the GS side" : "",
                      ff12_intake_min, in_paths);
    return in_state;
}

uint64_t ff12_in_gif[4], ff12_in_img[4], ff12_in_trx[6];
/* producer counters by PATH (2, 3); written by the producer only, read by the stats (a torn read on a 32-bit core is
   possible and harmless: display only) */
enum { C_SEEN, C_SKIP, C_HIT, C_CHG, C_NEW, C_NOCACHE, C_BACKOFF, C_EVB, C_EVP, C_HINT, C_CMP, C_HASH, C_COPY, C_KNOWN, C_N };
static uint64_t pc[4][C_N];
static uint64_t pr_bytes_max, pr_us, pr_calls, pr_malloc;
#define PC(path, c) pc[path][c]

/* ------------------------------------------------------------------ the hint table */
#define HN 4096
typedef struct { volatile uint32_t ord; uint32_t pad; uint64_t bb, pos, rg, len, H; } Hint;
static Hint hints[2][HN];                          /* PATH2, PATH3 */
static inline void mb(void) { __sync_synchronize(); }
/* the writer's barriers only order stores (the seqlock's number, the fields, the number): a store barrier is enough */
static inline void wmb(void)
{
#if defined(__arm__)
    __asm__ volatile("dmb ishst" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("" ::: "memory");             /* (x86 keeps stores in order) */
#else
    __sync_synchronize();
#endif
}

static void hint_put(int path, uint32_t ord, uint64_t bb, uint64_t pos, uint64_t rg, uint64_t len, uint64_t H)
{
    Hint *h = &hints[path - 2][ord % HN];
    h->ord = 0;
    wmb();
    h->bb = bb; h->pos = pos; h->rg = rg; h->len = len; h->H = H;
    wmb();
    h->ord = ord;
    PC(path, C_HINT)++;
}

int ff12_intake_take(int path, uint32_t ord, uint64_t bb, uint64_t pos, uint64_t rg, size_t len, uint64_t *H)
{
    if (path < 2 || path > 3 || !ord) return 0;
    Hint *h = &hints[path - 2][ord % HN];
    uint32_t o1 = h->ord;
    mb();
    uint64_t hb = h->bb, hp = h->pos, hr = h->rg, hl = h->len, hh = h->H;
    mb();
    uint32_t o2 = h->ord;
    if (o1 != ord || o2 != ord || hb != bb || hp != pos || hr != rg || hl != (uint64_t)len) return 0;
    *H = hh;
    return 1;
}

/* ------------------------------------------------------------------ --intake 2/3: the last data of each upload */
typedef struct {
    const uint8_t *src;
    uint64_t bb, pos, rg;
    size_t len;
    TmBuf *buf;                                    /* the copy (reference counted: --texmgr 2 lends it) */
    uint8_t *data;                                 /* buf->data */
    uint64_t H;
    uint32_t lastf;                                /* the vblank of its last use */
    int16_t prev, next;                            /* the LRU list (most recent first) */
    uint8_t valid;                                 /* data is one upload's (0 while being rewritten) */
    uint8_t hok;                                   /* H is data's hash */
    uint8_t fails, skip;                           /* changed uploads in a row; uploads left before the next compare */
    uint32_t cser, coff;                           /* --vif1fast (V1F_CHK): data are bytes [coff, coff + len) of the
                                                      game's chunk content cser (0: not known) */
    uint32_t tg;                                   /* --texgen: data are EE [src, src + len) as read at this stamp (0: no) */
    uint8_t tgvol;                                 /* --texgen: a skip was found wrong once: always compared */
} Ent;
#define EN 4096                                    /* entries (open addressing, 8 probes) */
#define IDLE_F 2u                                  /* an entry used in the last IDLE_F vblanks is not evicted */
static Ent ents[EN];
static int lru_head = -1, lru_tail = -1;
static size_t ent_bytes, ent_budget;
static Ent *pin[4];                                /* the entries an unfinished upload of a path is using */
static int pinned(const Ent *e) { return e == pin[2] || e == pin[3]; }
static inline uint32_t frame_now(void) { return *(volatile const uint32_t *)&hle_frame; }   /* (low word, a heuristic) */

static void lru_unlink(Ent *e)
{
    int i = (int)(e - ents);
    if (e->prev >= 0) ents[e->prev].next = e->next; else if (lru_head == i) lru_head = e->next;
    if (e->next >= 0) ents[e->next].prev = e->prev; else if (lru_tail == i) lru_tail = e->prev;
    e->prev = e->next = -1;
}
static void lru_front(Ent *e)
{
    int i = (int)(e - ents);
    if (lru_head == i) return;
    lru_unlink(e);
    e->next = (int16_t)lru_head;
    if (lru_head >= 0) ents[lru_head].prev = (int16_t)i;
    lru_head = i;
    if (lru_tail < 0) lru_tail = i;
}
static uint32_t ent_slot(const uint8_t *src, uint64_t bb, uint64_t pos, uint64_t rg, size_t len)
{
    uint32_t k = (uint32_t)(uintptr_t)src * 0x9E3779B1u ^ (uint32_t)(bb >> 32) * 0x85EBCA77u ^
                 ((uint32_t)pos ^ (uint32_t)(pos >> 32)) * 0xC2B2AE3Du ^ ((uint32_t)rg ^ (uint32_t)(rg >> 32)) * 0x27D4EB2Fu ^
                 (uint32_t)len * 0x165667B1u;
    k ^= k >> 15;
    k *= 0x2C1B3C6Du;
    return (k >> 12) % EN;
}
static void ent_free(Ent *e)
{
    if (e->data) { ff12_tm_unref(e->buf); ent_bytes -= e->len; lru_unlink(e); }
    memset(e, 0, sizeof *e);
    e->prev = e->next = -1;
}
/* heap 2026-11-01: while the Vita core's low-heap guard says the heap is low (hle_vita_heap.h), the budget is a quarter
   (the LRU evicts down to it as uploads come); weak: the host has no guard */
extern volatile int hle_heap_low __attribute__((weak));
static inline size_t budget_now(void) { return &hle_heap_low && hle_heap_low ? ent_budget >> 2 : ent_budget; }
/* the entry of this upload, or a new one (NULL: not cached); *found: it holds this upload's last data */
FF12_HOT static Ent *ent_get(int path, const uint8_t *src, uint64_t bb, uint64_t pos, uint64_t rg, size_t len, int *found)
{
    *found = 0;
    if (!ent_budget) {                             /* --intakemb N (host FF12_INTAKE_MB=N), default 16 */
        if (ff12_intake_mb <= 0) ff12_intake_mb = envi("FF12_INTAKE_MB", FF12_DEF_INTAKEMB);
        ent_budget = (size_t)(ff12_intake_mb > 0 ? ff12_intake_mb : FF12_DEF_INTAKEMB) << 20;
        for (int i = 0; i < EN; i++) ents[i].prev = ents[i].next = -1;
        LOG("GS: --intake %d cache budget %d MB\n", in_state, (int)(ent_budget >> 20));
    }
    if (len > ent_budget / 8) { PC(path, C_NOCACHE)++; return NULL; }
    uint32_t s = ent_slot(src, bb, pos, rg, len), now = frame_now();
    Ent *victim = NULL, *empty = NULL;
    for (int k = 0; k < 8; k++) {
        Ent *e = &ents[(s + (uint32_t)k) % EN];
        if (!e->data) { if (!empty) empty = e; continue; }
        if (e->src == src && e->bb == bb && e->pos == pos && e->rg == rg && e->len == len) {
            if (pinned(e)) { PC(path, C_NOCACHE)++; return NULL; }   /* (the other path's unfinished upload) */
            e->lastf = now;
            lru_front(e);
            *found = e->valid;
            return e;
        }
        if (pinned(e)) continue;
        if (!victim || (int32_t)(e->lastf - victim->lastf) < 0) victim = e;
    }
    Ent *t = empty;
    if (!t) {                                      /* the probes are full: the least recently used, if idle */
        if (!victim || now - victim->lastf < IDLE_F) { PC(path, C_NOCACHE)++; return NULL; }
        ent_free(victim);
        PC(path, C_EVP)++;
        t = victim;
    }
    size_t bud = budget_now();
    while (ent_bytes + len > bud) {                /* over the budget: the least recently used anywhere, if idle */
        Ent *o = lru_tail >= 0 ? &ents[lru_tail] : NULL;
        while (o && pinned(o)) o = o->prev >= 0 ? &ents[o->prev] : NULL;
        if (!o || now - o->lastf < IDLE_F) { PC(path, C_NOCACHE)++; return NULL; }
        ent_free(o);
        PC(path, C_EVB)++;
    }
    TmBuf *nb = tm_alloc(len);
    pr_malloc++;
    if (!nb) { PC(path, C_NOCACHE)++; return NULL; }
    t->src = src; t->bb = bb; t->pos = pos; t->rg = rg; t->len = len;
    t->buf = nb; t->data = nb->data; t->lastf = now; t->valid = 0; t->hok = 0; t->fails = 0; t->skip = 0;
    t->tg = 0; t->tgvol = 0;
    t->prev = t->next = -1;
    lru_front(t);
    ent_bytes += len;
    PC(path, C_NEW)++;
    if ((uint64_t)ent_bytes > pr_bytes_max) pr_bytes_max = ent_bytes;
    return t;
}
/* e's copy may be written: its own (a shared copy - a reference lent to the GS side - is left to its holders and
   replaced by a new one with the first `keep` bytes); 0: no memory */
static int ent_own(Ent *e, size_t keep)
{
    if (!tm_shared(e->buf)) return 1;
    TmBuf *nb = tm_alloc(e->len);
    if (!nb) return 0;
    if (keep) memcpy(nb->data, e->data, keep);
    ff12_tm_unref(e->buf);
    e->buf = nb;
    e->data = nb->data;
    ff12_tm_st[2]++;
    return 1;
}

/* equal bytes. The cached copy is cold (it was last read a vblank ago) and so, usually, is the stream: a plain
   load loop may wait for each cache line in turn (whether the Vita's L2 prefetches on its own is not known), so the lines 256 bytes
   ahead of both are asked for first (PLD / prefetch: no fault past the end), and the bytes are compared 16 at a time
   (NEON / SSE2 by the vector extension) with one check per 256 bytes (a NEON -> core register move is slow on the A9).
   --intakecmp 0 (host FF12_INTAKE_CMP=0): the scalar loop of before, 8 bytes at a time, a check per 64 bytes. */
typedef uint32_t v4u __attribute__((vector_size(16)));
/* the upload hash (ff12_img_hash_words, the same arithmetic) with the lines 256 bytes ahead asked for first */
static uint64_t hash_pf(uint64_t H, const uint8_t *p, size_t nwords)
{
#if !defined(__arm__)
    return ff12_img_hash_words(H, p, nwords);      /* (x86: hardware prefetch) */
#endif
    size_t i = 0;
    for (; i + 32 <= nwords; i += 32) {
        for (int k = 256; k < 512; k += 32) __builtin_prefetch(p + 8 * i + k);
        H = ff12_img_hash_words(H, p + 8 * i, 32);
    }
    return ff12_img_hash_words(H, p + 8 * i, nwords - i);
}
static int same_old(const uint8_t *a, const uint8_t *b, size_t n);
int ff12_intake_cmp = -1;
FF12_HOT static int same(const uint8_t *a, const uint8_t *b, size_t n)
{
    if (ff12_intake_cmp != 1) {
        if (ff12_intake_cmp < 0) ff12_intake_cmp = envi("FF12_INTAKE_CMP", 1) ? 1 : 0;
        if (!ff12_intake_cmp) return same_old(a, b, n);
    }
    size_t i = 0;
    for (; i + 256 <= n; i += 256) {
        v4u acc = {0, 0, 0, 0};
        for (int k = 0; k < 256; k += 64) {
            __builtin_prefetch(a + i + k + 256);
            __builtin_prefetch(a + i + k + 288);
            __builtin_prefetch(b + i + k + 256);
            __builtin_prefetch(b + i + k + 288);
            v4u x0, x1, x2, x3, y0, y1, y2, y3;
            __builtin_memcpy(&x0, a + i + k, 16); __builtin_memcpy(&y0, b + i + k, 16);
            __builtin_memcpy(&x1, a + i + k + 16, 16); __builtin_memcpy(&y1, b + i + k + 16, 16);
            __builtin_memcpy(&x2, a + i + k + 32, 16); __builtin_memcpy(&y2, b + i + k + 32, 16);
            __builtin_memcpy(&x3, a + i + k + 48, 16); __builtin_memcpy(&y3, b + i + k + 48, 16);
            acc |= (x0 ^ y0) | (x1 ^ y1) | (x2 ^ y2) | (x3 ^ y3);
        }
        uint64_t lo, hi;
        __builtin_memcpy(&lo, &acc, 8);
        __builtin_memcpy(&hi, (const uint8_t *)&acc + 8, 8);
        if (lo | hi) return 0;
    }
    return same_old(a + i, b + i, n - i);
}
static int same_old(const uint8_t *a, const uint8_t *b, size_t n)
{
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        uint64_t x = 0;
        for (int k = 0; k < 64; k += 8) {
            uint64_t u, v;
            memcpy(&u, a + i + k, 8);
            memcpy(&v, b + i + k, 8);
            x |= u ^ v;
        }
        if (x) return 0;
    }
    return memcmp(a + i, b + i, n - i) == 0;
}

/* ------------------------------------------------------------------ --vif1fast (V1F_CHK): the game's chunks
   Where the game's thread hands a DMA transfer's data on (Vita: copied into the VIF1 thread's ring, ff12_gfxq_put;
   host: before ff12_gfx_do), a chunk of CK_MIN bytes or more is compared with the last data sent from the same EE
   address and size, kept here: its content serial stays when every byte is equal, else the copy is rewritten and the
   chunk gets a new serial. The VIF1 side gets the serial with the data (ff12_chunk_cur); an --intake 2/3 entry whose
   data were bytes [off, off + len) of content serial S, re-sent as the same bytes of a chunk with serial S, is equal
   without a compare: the VIF1 thread's two-stream compare of the upload becomes a compare of the ring copy (just
   written, in the cache) with this copy on the game's thread. Exact: a serial names one content, and the compare is
   made on the bytes the VIF1 side reads (the ring copy). Chunks no upload was found in (UNPACK data) are left alone
   after CK_TRY sends, tried again every 256 (the VIF1 side marks the serials it used: ck_used, a hint). */
#define CK_N 4096
#define CK_MIN 1024u
#define CK_TRY 8                                   /* (the VIF1 side may be a few frames behind) */
#define CK_U 16384
typedef struct {
    const uint8_t *key;                            /* EE address (NULL: a free slot) */
    uint32_t n, ser, lastf, sends;
    uint8_t *copy;                                 /* NULL: left alone */
    uint8_t useful;
    int16_t prev, next;
} Chk;
static Chk cks[CK_N];
static int ck_head = -1, ck_tail = -1;
static size_t ck_bytes, ck_budget;
static uint32_t ck_serial;
int ff12_v1f_chunk_mb = -1;                        /* --vif1chunkmb N (host FF12_VIF1CHUNK_MB), default 8 */
static volatile uint32_t ck_used[CK_U];            /* (written by the VIF1 side, read by the game's thread: hints) */
static uint32_t ck_ser;                            /* the VIF1 side's current chunk (ff12_chunk_cur) */
static const uint8_t *ck_base, *ck_end;
static uint64_t ck_st[8];                          /* notes, equal, changed, new, left alone, evicted, bytes compared,
                                                      no room */
static void ck_unlink(Chk *e)
{
    int i = (int)(e - cks);
    if (e->prev >= 0) cks[e->prev].next = e->next; else if (ck_head == i) ck_head = e->next;
    if (e->next >= 0) cks[e->next].prev = e->prev; else if (ck_tail == i) ck_tail = e->prev;
    e->prev = e->next = -1;
}
static void ck_front(Chk *e)
{
    int i = (int)(e - cks);
    if (ck_head == i) return;
    ck_unlink(e);
    e->next = (int16_t)ck_head;
    if (ck_head >= 0) cks[ck_head].prev = (int16_t)i;
    ck_head = i;
    if (ck_tail < 0) ck_tail = i;
}
static void ck_drop(Chk *e)                        /* its copy freed (the slot kept) */
{
    if (!e->copy) return;
    free(e->copy);
    e->copy = NULL;
    ck_bytes -= e->n;
    ck_unlink(e);
}
static uint32_t ck_new_ser(void) { if (++ck_serial == 0) ck_serial = 1; return ck_serial; }
static int same(const uint8_t *a, const uint8_t *b, size_t n);
uint32_t ff12_chunk_note(const uint8_t *key, const uint8_t *bytes, uint32_t n)
{
    if (n < CK_MIN || !ff12_v1f(V1F_CHK) || ff12_intake_on() < 2) return 0;
    if (!ck_budget) {
        if (ff12_v1f_chunk_mb <= 0) ff12_v1f_chunk_mb = envi("FF12_VIF1CHUNK_MB", 8);
        ck_budget = (size_t)(ff12_v1f_chunk_mb > 0 ? ff12_v1f_chunk_mb : 8) << 20;
        for (int i = 0; i < CK_N; i++) cks[i].prev = cks[i].next = -1;
        LOG("VIF1: --vif1fast chunks: %d MB\n", (int)(ck_budget >> 20));
    }
    if (n > ck_budget / 8) return 0;
    ck_st[0]++;
    uint32_t h = (uint32_t)(uintptr_t)key * 0x9E3779B1u ^ n * 0x85EBCA77u, now = frame_now();
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    uint32_t s0 = (h >> 12) % CK_N;
    Chk *e = NULL, *empty = NULL, *victim = NULL;
    for (int k = 0; k < 8; k++) {
        Chk *c = &cks[(s0 + (uint32_t)k) % CK_N];
        if (!c->key) { if (!empty) empty = c; continue; }
        if (c->key == key && c->n == n) { e = c; break; }
        if (!victim || (int32_t)(c->lastf - victim->lastf) < 0) victim = c;
    }
    if (e) {
        e->lastf = now;
        e->sends++;
        if (!e->useful && e->copy && ck_used[e->ser & (CK_U - 1)] == e->ser) e->useful = 1;
        if (!e->useful && e->sends >= CK_TRY) {    /* no upload found in it: left alone (tried again later) */
            if (e->copy) { ck_drop(e); ck_st[4]++; }
            if (e->sends < CK_TRY + 256) return 0;
            e->sends = 1;
        }
        if (e->copy) {
            ck_front(e);
            ck_st[6] += n;
            if (same(e->copy, bytes, n)) { ck_st[1]++; return e->ser; }
            memcpy(e->copy, bytes, n);
            ck_st[2]++;
            return e->ser = ck_new_ser();
        }
    } else {
        e = empty;
        if (!e) {                                  /* the probes are full: the least recently sent, if idle */
            if (!victim || now - victim->lastf < IDLE_F) { ck_st[7]++; return 0; }
            ck_drop(victim);
            ck_st[5]++;
            e = victim;
        }
        memset(e, 0, sizeof *e);
        e->prev = e->next = -1;
        e->key = key;
        e->n = n;
        e->lastf = now;
        e->sends = 1;
    }
    while (ck_bytes + n > ck_budget) {             /* over the budget: the least recently sent anywhere, if idle */
        Chk *o = ck_tail >= 0 ? &cks[ck_tail] : NULL;
        if (!o || o == e || now - o->lastf < IDLE_F) { ck_st[7]++; return 0; }
        ck_drop(o);
        ck_st[5]++;
    }
    e->copy = malloc(n);
    if (!e->copy) { ck_st[7]++; return 0; }
    memcpy(e->copy, bytes, n);
    ck_bytes += n;
    ck_front(e);
    ck_st[3]++;
    return e->ser = ck_new_ser();
}
FF12_HOT uint32_t ff12_chunk_at(const uint8_t *p, uint32_t n, uint32_t *off)
{
    if (!ck_ser || p < ck_base || p > ck_end || n > (size_t)(ck_end - p)) return 0;
    *off = (uint32_t)(p - ck_base);
    return ck_ser;
}
FF12_HOT void ff12_chunk_cur(uint32_t ser, const uint8_t *base, uint32_t n)
{
    ck_ser = ser;
    ck_base = base;
    ck_end = base + n;
}

/* ------------------------------------------------------------------ the producer's walk of the GIF stream */
typedef struct { int active; uint32_t nloop, nreg, flg, regi, skipq, admask, eop; uint64_t regs; } SG;   /* skipq: quadwords that
                                                   cannot write a transfer register; admask: the A+D descriptors */
typedef struct {
    int on, bad;
    uint32_t ord;                                  /* TRXDIR writes on this path */
    uint64_t bb, pos, rg, H;
    size_t len, done;
    Ent *e;
    int cmp;                                       /* still equal to e's data so far */
    int hash;                                      /* this upload's hash made here */
    int found;                                     /* e held an earlier upload's data (a compare was made) */
    uint32_t cser, coff;                           /* this upload's bytes: those of chunk content cser at coff (0: no) */
    int known;                                     /* e's data are that chunk content's: equal, nothing to compare */
    uint32_t tgr, tgpa;                            /* --texgen: all data so far are EE [tgpa, tgpa + done) read at stamps
                                                      >= tgr (0: not so) */
} ST;
static SG sg[4];
static ST st[4];
/* --direct0 (vif1): the path is between packets (the last tag's EOP seen, no data owed): an empty tag there is nothing */
int ff12_intake_idle(int path) { const SG *g = &sg[path & 3]; return !g->active && !g->skipq && (g->eop || !g->nloop); }

/* --texgen: the stats (ff12_tg_st) and a skip found wrong */
enum { TG_HITS, TG_HITB, TG_SMALL, TG_NOSTAMP, TG_BROKEN, TG_WRITTEN, TG_VOL, /* 7-9: ff12_texgen.c */
       TG_VBYTES = 10, TG_MISS, TG_MISSB, TG_SMALLB, TG_NORB, TG_NOSB, TG_P3B, TG_WRITTENB, TG_N };
#define TGS(k) ff12_tg_st[k]
static int tg_on;                                  /* (ff12_texgen_on(), read once per scan) */
static uint32_t tg_vn;
static void tg_miss(ST *t, int path, size_t m)
{
    Ent *e = t->e;
    TGS(TG_MISS)++;
    TGS(TG_MISSB) += m;
    e->tgvol = 1;
    uint32_t b0 = (t->tgpa + (uint32_t)t->done) >> TG_SHIFT, b1 = (t->tgpa + (uint32_t)(t->done + m) - 1) >> TG_SHIFT, mx = 0;
    for (uint32_t b = b0; b <= b1 && b < TG_NBLK; b++) if (ff12_tg_blk[b] > mx) mx = ff12_tg_blk[b];
    if (TGS(TG_MISS) <= 200)
        LOG("TEXGEN MISS f%llu: PATH%d EE %08x+%x (upload %08x len %zu, BITBLTBUF %016llx TRXPOS %016llx TRXREG %016llx): "
            "the copy's stamp %u, this read %u, the blocks' newest write %u, floor %u: CHANGED WITHOUT A STAMPED WRITE "
            "(the key is volatile now)\n", (unsigned long long)hle_frame, path, t->tgpa + (unsigned)t->done, (unsigned)m,
            t->tgpa, t->len, (unsigned long long)t->bb, (unsigned long long)t->pos, (unsigned long long)t->rg, e->tg,
            t->tgr, mx, (unsigned)ff12_tg_floor);
}
static uint64_t vc_chk[2];                         /* (host FF12_VIF1CUT_CHECK: bytes compared, mismatching uploads) */
static uint64_t s_bb, s_pos, s_rg;                 /* BITBLTBUF, TRXPOS, TRXREG as the scanned paths wrote them */

static int bits_of(int psm)
{
    switch (psm) {
    case 0: case 48: return 32;
    case 1: case 49: return 24;
    case 2: case 10: case 50: case 58: return 16;
    case 19: case 27: return 8;
    default: return 4;
    }
}

FF12_HOT static void trx_begin(int path, uint64_t dir)
{
    ST *t = &st[path];
    if (t->on && t->e && !t->cmp) { t->e->valid = 0; t->e->cser = 0; t->e->tg = 0; }   /* (an unfinished rewrite) */
    t->on = 0;
    pin[path] = t->e = NULL;
    t->ord++;
    if ((dir & 3) != 0) return;
    size_t n = ((size_t)(s_rg & 4095) * (size_t)((s_rg >> 32) & 4095) * (size_t)bits_of((int)((s_bb >> 56) & 63)) + 7) / 8;
    if (!n || n > (8u << 20)) return;              /* (as trx_start's capture) */
    PC(path, C_SEEN)++;
    if (n < in_min || !(in_paths >> path & 1)) { PC(path, C_SKIP)++; return; }   /* left to the GS side */
    t->on = 1; t->bad = 0; t->bb = s_bb; t->pos = s_pos; t->rg = s_rg; t->len = n; t->done = 0; t->H = FF12_IMG_H0;
    t->e = NULL; t->cmp = 0; t->hash = 0; t->found = 0;
}

/* IMAGE data of this path: k bytes (a multiple of 16) at p, from EE address src (NULL: unknown); *rb (--texmgr 2):
   the cached copy that holds all k bytes (at *roff), compared equal */
static int tb_why;                                 /* (P4: why trx_bytes gave no reference: B3C_NO_*) */
int ff12_tmpart = -1;                              /* --tmpart (F6b, batch 3 lane F; ff12_gs.c's switches) */
FF12_HOT static void trx_bytes(int path, const uint8_t *p, size_t k, const uint8_t *src, TmBuf **rb, size_t *roff,
                               size_t *rlen)
{
    ST *t = &st[path];
    tb_why = B3C_NO_OFF;
    if (!t->on) return;
    if (t->done == 0) {                            /* the first data: its source is the key */
        t->hash = in_state != 3;
        t->cser = 0;
        t->known = 0;
        if (ck_ser && k >= t->len && p >= ck_base && t->len <= (size_t)(ck_end - p)) {   /* all of it in a known chunk */
            t->cser = ck_ser;
            t->coff = (uint32_t)(p - ck_base);
            ck_used[ck_ser & (CK_U - 1)] = ck_ser; /* (the game's thread's hint: this chunk holds an upload) */
        }
        if (in_state >= 2) {
            int found;
            Ent *e = ent_get(path, src, t->bb, t->pos, t->rg, t->len, &found);
            if (e && e->skip) {                    /* changed lately: not compared / copied this time */
                e->skip--;
                PC(path, C_BACKOFF)++;
                e = NULL;
                tb_why = B3C_NO_BOFF;
            }
            t->e = e;
            pin[path] = e;
            t->cmp = t->found = e && found;
            if (e && !found) { e->valid = 0; e->cser = 0; }
            t->known = t->cmp && t->cser && e->cser == t->cser && e->coff == t->coff;
        }
        if (!t->hash && !t->e) { t->on = 0; return; }   /* (--intake 3: left to the GS side) */
        t->tgr = 0;                                /* --texgen: a PATH2 upload of REF'd data from EE memory, not small */
        if (tg_on) {
            uintptr_t o = (uintptr_t)src - (uintptr_t)hle_ram;
            if (t->len <= (size_t)ff12_texgen_min) { TGS(TG_SMALL)++; TGS(TG_SMALLB) += t->len; }
            else if (path != 2 || !src || o >= hle_ram_end || t->len > hle_ram_end - o || !ff12_tg_rseq) {
                TGS(TG_NOSTAMP)++;
                TGS(path == 3 ? TG_P3B : !ff12_tg_rseq ? TG_NORB : TG_NOSB) += t->len;
            }
            else { t->tgr = ff12_tg_rseq; t->tgpa = (uint32_t)o; }
        }
    } else if (t->tgr) {                           /* --texgen: the next piece goes on from the same EE run */
        if (!src || src != hle_ram + t->tgpa + t->done || !ff12_tg_rseq) { t->tgr = 0; TGS(TG_BROKEN)++; }
        else if (ff12_tg_rseq < t->tgr) t->tgr = ff12_tg_rseq;
    }
    size_t r = t->len - t->done, m = k < r ? k : r;
    if (tb_why == B3C_NO_OFF) tb_why = B3C_NO_NOE;
    if (t->cmp) {
        int tgh = 0;                               /* --texgen: no write into these bytes since the copy's were read */
        if (!t->known && t->tgr && t->e->tg) {
            if (t->e->tgvol) TGS(TG_VOL)++;
            else if (ff12_tg_unwritten(t->tgpa + (uint32_t)t->done, (uint32_t)m, t->e->tg < t->tgr ? t->e->tg : t->tgr)) tgh = 1;
            else { TGS(TG_WRITTEN)++; TGS(TG_WRITTENB) += m; }
        }
        if (tgh && (tg_on == 2 || (ff12_texgen_verify > 0 && ++tg_vn >= (uint32_t)ff12_texgen_verify))) {
            tg_vn = 0;                             /* (checked: compared anyway) */
            TGS(TG_VBYTES) += m;
            if (!same(t->e->data + t->done, p, m)) tg_miss(t, path, m);
            tgh = !t->e->tgvol;
        }
        if (t->known) PC(path, C_KNOWN) += m;     /* (the game's thread compared this chunk with its last content) */
        else if (tgh) { TGS(TG_HITB) += m; if (!t->done) TGS(TG_HITS)++; }
        else PC(path, C_CMP) += m;
#ifndef HLE_VITA
        if (t->known && (t->cser & 0x80000000u)) {   /* host FF12_VIF1CUT_CHECK=1: --vif1cut 1's named uploads compared */
            static int vck = -1;
            if (vck < 0) vck = envi("FF12_VIF1CUT_CHECK", 0);
            if (vck) { vc_chk[0] += m; if (!same(t->e->data + t->done, p, m)) vc_chk[1]++; }
        }
#endif
        if (t->known || tgh || same(t->e->data + t->done, p, m)) {
            if (rb && m == k) { *rb = t->e->buf; *roff = t->done; *rlen = m; }
            else if (rb && ff12_tmpart > 0 && m && !(m & 15)) { *rb = t->e->buf; *roff = t->done; *rlen = m; }   /* (F6b:
                                                      the run goes on past the transfer: its part by reference) */
            else tb_why = B3C_NO_PART;
            goto adv;
        }
        tb_why = B3C_NO_DIFF;
        t->cmp = 0;                                /* differs: the equal prefix from the copy, the rest below */
        t->e->valid = 0;
        t->e->cser = 0;
        t->e->tg = 0;
        if (t->hash) {
            t->H = hash_pf(FF12_IMG_H0, t->e->data, t->done / 8);
            PC(path, C_HASH) += t->done;
        }
    }
    if (t->e && !ent_own(t->e, t->done)) {      /* (no memory for a copy of its own: not cached this time) */
        t->e->valid = 0;
        t->e->cser = 0;
        t->e->tg = 0;
        t->e = NULL;
        pin[path] = NULL;
    }
    if (t->e) { memcpy(t->e->data + t->done, p, m); PC(path, C_COPY) += m; }
    if (t->hash) {
        if (m == r) t->H = ff12_img_hash_tail(hash_pf(t->H, p, m / 8), p + (m & ~(size_t)7), m & 7);
        else t->H = hash_pf(t->H, p, m / 8);
        PC(path, C_HASH) += m;
    }
adv:
    t->done += m;
    if (t->done < t->len) return;
    t->on = 0;
    pin[path] = NULL;
    Ent *e = t->e;
    int give = t->hash;
    if (t->cmp) {                                  /* every byte equal: the stored hash */
        if (!e->hok) { e->H = ff12_img_hash_tail(hash_pf(FF12_IMG_H0, e->data, e->len / 8), e->data + (e->len & ~(size_t)7), e->len & 7); e->hok = 1; PC(path, C_HASH) += e->len; }
        t->H = e->H;
        e->fails = 0;
        give = 1;
        e->cser = t->cser;                         /* (its data are this upload's bytes) */
        e->coff = t->coff;
        if (t->tgr && t->tgr > e->tg) e->tg = t->tgr;   /* (--texgen: equal to EE as read at both stamps) */
        PC(path, C_HIT)++;
    } else if (e) {
        e->valid = 1;
        e->cser = t->cser;
        e->coff = t->coff;
        e->tg = t->tgr;
        e->hok = (uint8_t)t->hash;
        if (t->hash) e->H = t->H;
        if (t->found) {                            /* changed: back off */
            if (e->fails < 5) e->fails++;
            e->skip = (uint8_t)((1u << e->fails) - 1);
            PC(path, C_CHG)++;
        }
    }
    if (give && !t->bad) hint_put(path, t->ord, t->bb, t->pos, t->rg, t->len, t->H);
}

#ifndef HLE_VITA
/* host debug FF12_INTAKE_ICOUNT=1: exact user-mode instructions of the producer (k 0) and of the GS side's upload hash
   (k 1), a perf counter of this thread enabled around them (each pair's own fixed cost measured and taken off) */
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
static int ic_on = -1, ic_fd[2] = {-1, -1};
static uint64_t ic_pairs[2], ic_pair_cost;
static uint64_t ic_read(int k) { uint64_t v = 0; if (read(ic_fd[k], &v, 8) != 8) v = 0; return v; }
int ff12_icount_begin(int k)
{
    if (ic_on < 0) {
        ic_on = getenv("FF12_INTAKE_ICOUNT") != NULL;
        for (int i = 0; ic_on && i < 2; i++) {
            struct perf_event_attr a;
            memset(&a, 0, sizeof a);
            a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = PERF_COUNT_HW_INSTRUCTIONS;
            a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1;
            ic_fd[i] = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
            if (ic_fd[i] < 0) ic_on = 0;
        }
        if (ic_on) {                               /* the cost of an empty pair */
            for (int n = 0; n < 1000; n++) { ioctl(ic_fd[0], PERF_EVENT_IOC_ENABLE, 0); ioctl(ic_fd[0], PERF_EVENT_IOC_DISABLE, 0); }
            ic_pair_cost = ic_read(0) / 1000;
            ioctl(ic_fd[0], PERF_EVENT_IOC_RESET, 0);
            LOG("GS intake: FF12_INTAKE_ICOUNT on (an empty pair counts %llu instructions)\n", (unsigned long long)ic_pair_cost);
        }
    }
    if (!ic_on) return 0;
    ic_pairs[k]++;
    ioctl(ic_fd[k], PERF_EVENT_IOC_ENABLE, 0);
    return 1;
}
void ff12_icount_end(int k) { ioctl(ic_fd[k], PERF_EVENT_IOC_DISABLE, 0); }
static void ic_log(void)
{
    if (ic_on <= 0) return;
    for (int k = 0; k < 2; k++) {
        uint64_t v = ic_read(k), c = ic_pairs[k] * ic_pair_cost;
        LOG("GS intake ICOUNT f%llu: %s %llu instructions in %llu calls\n", (unsigned long long)hle_frame,
            k ? "GS-side upload hash" : "producer (ff12_intake_scan)", (unsigned long long)(v > c ? v - c : 0),
            (unsigned long long)ic_pairs[k]);
    }
}
#else
static void ic_log(void) {}
#endif

static uint64_t now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

#define TM_SEGS 64
#define TM_SEGS_MAX 256                            /* --tmsegs N (F6, batch 3 lane F; ff12_gs.c's switches): N a call */
#define TM_MIN 256                                 /* runs shorter than this are copied on (cheaper than a reference) */
int ff12_tmsegs = -1;
static TmSeg tm_seg[TM_SEGS_MAX];
static int tm_nseg;
int ff12_intake_segs(const TmSeg **s) { *s = tm_seg; int n = tm_nseg; tm_nseg = 0; return n; }

FF12_HOT void ff12_intake_scan(int path, const uint8_t *d, uint32_t nq, const uint8_t *src)
{
    tm_nseg = 0;
    if (path < 2 || path > 3 || !ff12_intake_on()) return;
    tg_on = in_state >= 2 ? ff12_texgen_on() : 0;
    int tm = ff12_texmgr_on() >= 2 && in_state >= 2;
    const int segs = ff12_tmsegs <= 0 ? TM_SEGS : ff12_tmsegs < TM_SEGS_MAX ? ff12_tmsegs : TM_SEGS_MAX;
#ifndef HLE_VITA
    int ic = ff12_icount_begin(0);
#endif
    extern int ff12_gsprof_opt;                    /* --gsprof 1: the producer's time as well (two clock reads a call) */
    uint64_t t0 = ff12_gsprof_opt ? now_us() : 0;
    SG *g = &sg[path];
    for (uint32_t i = 0; i < nq;) {
        if (g->skipq) {                            /* a REGLIST or a PACKED loop without A+D: passed over whole */
            uint32_t m = nq - i < g->skipq ? nq - i : g->skipq;
            g->skipq -= m;
            i += m;
            continue;
        }
        const uint8_t *q = d + 16 * (size_t)i;
        if (g->active && g->flg >= 2) {            /* IMAGE: the whole run */
            uint32_t m = nq - i < g->nloop ? nq - i : g->nloop;
            TmBuf *rb = NULL;
            size_t roff = 0, rlen = 0;
            int ask = tm && 16 * (size_t)m >= TM_MIN && tm_nseg < segs;
            trx_bytes(path, q, 16 * (size_t)m, src ? src + 16 * (size_t)i : NULL, ask ? &rb : NULL, &roff, &rlen);
            if (__builtin_expect(ff12_b3fwin >= 0, 0))   /* (P4: why the run went by reference or not) */
            {
                B3C_PAIR(rb ? B3C_ASK_GOT : ask ? B3C_ASK_NO : !tm ? B3C_ASK_OFF : 16 * (size_t)m < TM_MIN ? B3C_ASK_SMALL :
                         B3C_ASK_FULL, 16 * (size_t)m);
                if (ask && !rb) B3C_PAIR(tb_why, 16 * (size_t)m);
            }
            if (rb) {                              /* (the reference taken now: the copy may change later in this call) */
                ff12_tm_ref(rb);
                tm_seg[tm_nseg].q0 = i; tm_seg[tm_nseg].nq = (uint32_t)(rlen / 16); tm_seg[tm_nseg].off = (uint32_t)roff;
                tm_seg[tm_nseg].buf = rb;
                tm_nseg++;
                ff12_tm_st[0]++;
                ff12_tm_st[1] += (uint64_t)rlen;
            }
            g->nloop -= m;
            if (!g->nloop) g->active = 0;
            i += m;
            continue;
        }
        uint64_t lo, hi;
        memcpy(&lo, q, 8);
        memcpy(&hi, q + 8, 8);
        i++;
        if (!g->active) {                          /* a GIFtag */
            g->nloop = (uint32_t)(lo & 0x7FFF);
            g->eop = (uint32_t)(lo >> 15) & 1;
            g->flg = (uint32_t)(lo >> 58) & 3;
            g->nreg = (uint32_t)(lo >> 60) & 15;
            if (!g->nreg) g->nreg = 16;
            g->regs = hi;
            g->regi = 0;
            g->active = g->nloop != 0;
            if (g->active && g->flg < 2) {
                uint32_t n = g->nloop * g->nreg, m = 0;
                if (g->flg == 0)
                    for (uint32_t k = 0; k < g->nreg; k++) m |= (uint32_t)(((hi >> (4 * k)) & 15) == 0xe) << k;
                g->admask = m;
                if (!m) { g->skipq = g->flg == 1 ? (n + 1) / 2 : n; g->active = 0; }   /* (REGLIST: two a quadword) */
            }
            continue;
        }
        if (g->flg == 0) {                         /* PACKED: only A+D can reach the transfer registers */
            if (g->admask >> g->regi & 1) {
                switch ((int)(hi & 0xFF)) {
                case 0x50: s_bb = lo; break;
                case 0x51: s_pos = lo; break;
                case 0x52: s_rg = lo; break;
                case 0x53: trx_begin(path, lo); break;
                case 0x54: st[path].bad = 1; break;  /* HWREG: not the IMAGE stream (the GS side hashes) */
                default: break;
                }
            }
            if (++g->regi == g->nreg) { g->regi = 0; if (--g->nloop == 0) g->active = 0; }
        }
    }
    pr_calls++;
    if (t0) pr_us += now_us() - t0;
#ifndef HLE_VITA
    if (ic) ff12_icount_end(0);
#endif
}

/* the stats block (ff12_gpu_stats, every 300 vblanks; host and Vita): totals since the start */
void ff12_intake_stats(void)
{
    if (!in_state) return;
    static const char *const cn[C_N] = {"seen", "small/off", "hits", "changed", "new", "not cached", "backed off",
                                        "evicted (budget)", "evicted (probe)", "hints", "cmp KB", "hashed KB", "copied KB",
                                        "known equal KB"};
    for (int p = 2; p <= 3; p++) {
        char l[512];
        int o = snprintf(l, sizeof l, "GS intake PATH%d (producer):", p);
        for (int c = 0; c < C_N && o < (int)sizeof l - 40; c++)
            o += snprintf(l + o, sizeof l - o, " %s %llu%s", cn[c],
                          (unsigned long long)(c >= C_CMP ? pc[p][c] >> 10 : pc[p][c]), c + 1 < C_N ? "," : "");
        LOG("%s\n", l);
    }
    LOG("GS intake: cache %llu KB (peak %llu KB) of %llu KB, mallocs %llu; producer calls %llu, %llu ms (--gsprof 1); "
        "GS side: transfers %llu, %llu KB captured, %llu KB hashed there, hints taken %llu, not %llu\n",
        (unsigned long long)(ent_bytes >> 10), (unsigned long long)(pr_bytes_max >> 10),
        (unsigned long long)(ent_budget >> 10), (unsigned long long)pr_malloc, (unsigned long long)pr_calls,
        (unsigned long long)(pr_us / 1000), (unsigned long long)ff12_in_trx[0], (unsigned long long)(ff12_in_trx[1] >> 10),
        (unsigned long long)(ff12_in_trx[2] >> 10), (unsigned long long)ff12_in_trx[3], (unsigned long long)ff12_in_trx[4]);
    if (vc_chk[0])
        LOG("GS intake: --vif1cut check: %llu KB of named uploads compared, MISMATCHES %llu\n",
            (unsigned long long)(vc_chk[0] >> 10), (unsigned long long)vc_chk[1]);
    if (ck_st[0])
        LOG("GS intake: --vif1fast chunks (the game's thread): notes %llu, equal %llu, changed %llu, new %llu, left alone %llu, "
            "evicted %llu, no room %llu, compared %llu KB, cache %llu KB\n", (unsigned long long)ck_st[0],
            (unsigned long long)ck_st[1], (unsigned long long)ck_st[2], (unsigned long long)ck_st[3],
            (unsigned long long)ck_st[4], (unsigned long long)ck_st[5], (unsigned long long)ck_st[7],
            (unsigned long long)(ck_st[6] >> 10), (unsigned long long)(ck_bytes >> 10));
    {
        extern int ff12_upskip;
        extern uint64_t ff12_usk_st[6], ff12_usk_gst[4];
        if (ff12_upskip > 0)
            LOG("GS upskip (--upskip %d): skipped %llu (%llu KB), taken late %llu (other data at the end) + %llu (incomplete); "
                "checks: no / another record %llu, written since %llu, busy %llu; tried %llu, no hint at TRXDIR %llu\n", ff12_upskip,
                (unsigned long long)ff12_usk_st[0], (unsigned long long)(ff12_usk_st[1] >> 10), (unsigned long long)ff12_usk_st[2],
                (unsigned long long)ff12_usk_st[3], (unsigned long long)ff12_usk_gst[1], (unsigned long long)ff12_usk_gst[2],
                (unsigned long long)ff12_usk_gst[3], (unsigned long long)ff12_usk_st[4], (unsigned long long)ff12_usk_st[5]);
        extern uint64_t ff12_usk_tgt, ff12_usk_cst[4];
        if (ff12_upskip >= 2)
            LOG("GS upskip %d: checks passed on a page a target owns %llu; check (3): compared %llu, MISMATCHES %llu, not "
                "compared %llu (other data at the end) + %llu (incomplete, too large)\n", ff12_upskip,
                (unsigned long long)ff12_usk_tgt, (unsigned long long)ff12_usk_cst[0], (unsigned long long)ff12_usk_cst[1],
                (unsigned long long)ff12_usk_cst[2], (unsigned long long)ff12_usk_cst[3]);
    }
    { extern int ff12_direct0; extern uint64_t ff12_direct0_n; if (ff12_direct0 > 0) LOG("VIF1 --direct0: empty DIRECTs dropped %llu\n", (unsigned long long)ff12_direct0_n); }
    if (tg_on || ff12_texgen > 0) {
        uint64_t *g = ff12_tg_st;
        LOG("GS texgen (--texgen %d): skipped %llu uploads, %llu KB not compared; compared: small %llu, no stamp %llu, "
            "source run broken %llu, written %llu, volatile %llu; verified %llu KB, MISMATCHES %llu (%llu KB); writes "
            "stamped %llu (%llu KB), all-memory %llu\n", ff12_texgen, (unsigned long long)g[TG_HITS],
            (unsigned long long)(g[TG_HITB] >> 10), (unsigned long long)g[TG_SMALL], (unsigned long long)g[TG_NOSTAMP],
            (unsigned long long)g[TG_BROKEN], (unsigned long long)g[TG_WRITTEN], (unsigned long long)g[TG_VOL],
            (unsigned long long)(g[TG_VBYTES] >> 10), (unsigned long long)g[TG_MISS], (unsigned long long)(g[TG_MISSB] >> 10),
            (unsigned long long)g[7], (unsigned long long)(g[8] >> 10), (unsigned long long)g[9]);
        LOG("GS texgen: compared KB by why: small %llu, not REF'd / not a stamped run %llu, not EE %llu, PATH3 %llu, "
            "written %llu\n", (unsigned long long)(g[TG_SMALLB] >> 10), (unsigned long long)(g[TG_NORB] >> 10),
            (unsigned long long)(g[TG_NOSB] >> 10), (unsigned long long)(g[TG_P3B] >> 10),
            (unsigned long long)(g[TG_WRITTENB] >> 10));
    }
    if (tm_state > 0)
        LOG("GS texmgr (--texmgr %d): producer references %llu (%llu KB not copied on), copies on write %llu, copies made "
            "%llu, check mismatches %llu; GS side: captures by reference %llu (%llu KB not copied), copied %llu; copies "
            "alive %d\n", tm_state, (unsigned long long)ff12_tm_st[0], (unsigned long long)(ff12_tm_st[1] >> 10),
            (unsigned long long)ff12_tm_st[2], (unsigned long long)ff12_tm_st[3], (unsigned long long)ff12_tm_st[4],
            (unsigned long long)ff12_tm_st[5], (unsigned long long)(ff12_tm_st[6] >> 10),
            (unsigned long long)ff12_tm_st[7], (int)ff12_tm_live);
}

void ff12_intake_log(void)
{
    static int on = -1;
    if (on < 0) on = getenv("FF12_INTAKE_LOG") != NULL;
    if (!on) return;
    ic_log();
    uint64_t s[C_N] = {0};
    for (int c = 0; c < C_N; c++) s[c] = pc[2][c] + pc[3][c];
    LOG("INTAKE f%llu: gif p1 %llu p2 %llu p3 %llu, image p2 %llu p3 %llu, trx %llu cap %llu gshash %llu hint %llu miss %llu "
        "bad %llu; prod seen %llu small %llu hits %llu chg %llu new %llu nocache %llu backoff %llu evict %llu+%llu, "
        "hashed %llu B, cmp %llu B, copied %llu B, maxbytes %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)ff12_in_gif[1], (unsigned long long)ff12_in_gif[2], (unsigned long long)ff12_in_gif[3],
        (unsigned long long)ff12_in_img[2], (unsigned long long)ff12_in_img[3], (unsigned long long)ff12_in_trx[0],
        (unsigned long long)ff12_in_trx[1], (unsigned long long)ff12_in_trx[2], (unsigned long long)ff12_in_trx[3],
        (unsigned long long)ff12_in_trx[4], (unsigned long long)ff12_in_trx[5], (unsigned long long)s[C_SEEN],
        (unsigned long long)s[C_SKIP], (unsigned long long)s[C_HIT], (unsigned long long)s[C_CHG],
        (unsigned long long)s[C_NEW], (unsigned long long)s[C_NOCACHE], (unsigned long long)s[C_BACKOFF],
        (unsigned long long)s[C_EVB], (unsigned long long)s[C_EVP], (unsigned long long)s[C_HASH],
        (unsigned long long)s[C_CMP], (unsigned long long)s[C_COPY], (unsigned long long)pr_bytes_max);
}
