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
 *
 * Threads: the producer writes a slot (seqlock: its number zeroed, the fields, the number) before the ring record
 * that completes the transfer is published (the ring's barrier orders them); the GS side reads it seqlock-wise. A slot
 * overwritten before the GS side read it (the producer >4096 transfers ahead) is a miss: hashed on the GS side. */
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_intake.h"

int ff12_intake = -1;
int ff12_intake_mb = -1;
static int in_state = -1;
int ff12_intake_on(void)
{
    if (in_state >= 0) return in_state;
    if (ff12_intake < 0) { const char *e = getenv("FF12_INTAKE"); ff12_intake = e ? atoi(e) : 0; }
    in_state = ff12_intake > 0 ? ff12_intake : 0;
    if (in_state) LOG("GS: --intake %d (upload hashes made on the producer side%s)\n", in_state,
                      in_state >= 2 ? ", reused for unchanged re-sends" : "");
    return in_state;
}

uint64_t ff12_in_gif[4], ff12_in_img[4], ff12_in_trx[6];
/* producer: [0] transfers hashed, [1] bytes hashed, [2] transfers reused (cache), [3] bytes compared, [4] bytes copied
   into the cache, [5] cache entries made, [6] evicted, [7] uploads not cached (too big / no memory), [8] cache bytes */
static uint64_t pr[9];

/* ------------------------------------------------------------------ the hint table */
#define HN 4096
typedef struct { volatile uint32_t ord; uint32_t pad; uint64_t bb, pos, rg, len, H; } Hint;
static Hint hints[2][HN];                          /* PATH2, PATH3 */
static inline void mb(void) { __sync_synchronize(); }

static void hint_put(int path, uint32_t ord, uint64_t bb, uint64_t pos, uint64_t rg, uint64_t len, uint64_t H)
{
    Hint *h = &hints[path - 2][ord % HN];
    h->ord = 0;
    mb();
    h->bb = bb; h->pos = pos; h->rg = rg; h->len = len; h->H = H;
    mb();
    h->ord = ord;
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

/* ------------------------------------------------------------------ --intake 2: the last data of each upload */
typedef struct {
    const uint8_t *src;
    uint64_t bb, pos, rg;
    size_t len;
    uint8_t *data;
    uint64_t H, used;
    int valid;                                     /* data and H are one upload's (0 while being rewritten) */
} Ent;
#define EN 4096                                    /* entries (open addressing, 8 probes) */
static Ent ents[EN];
static size_t ent_bytes, ent_budget;
static uint64_t ent_clock;
static Ent *pin[4];                                /* the entries an unfinished upload of a path is using */
static int pinned(const Ent *e) { return e == pin[2] || e == pin[3]; }

static uint32_t ent_slot(const uint8_t *src, uint64_t bb, uint64_t pos, uint64_t rg, size_t len)
{
    uint64_t k = (uint64_t)(uintptr_t)src * 0x9E3779B97F4A7C15ull ^ (bb >> 32) * 0xC2B2AE3D27D4EB4Full ^
                 pos * 0x165667B19E3779F9ull ^ rg * 0x27D4EB2F165667C5ull ^ (uint64_t)len;
    return (uint32_t)(k >> 40) % EN;
}
static void ent_free(Ent *e)
{
    if (e->data) { free(e->data); ent_bytes -= e->len; pr[6]++; }
    memset(e, 0, sizeof *e);
}
/* the entry of this upload, or a new one (NULL: not cached); *found: it holds this upload's last data */
static Ent *ent_get(const uint8_t *src, uint64_t bb, uint64_t pos, uint64_t rg, size_t len, int *found)
{
    *found = 0;
    if (!ent_budget) {                             /* --intakemb N (host FF12_INTAKE_MB=N), default 16 */
        if (ff12_intake_mb <= 0) { const char *e = getenv("FF12_INTAKE_MB"); ff12_intake_mb = e ? atoi(e) : 16; }
        ent_budget = (size_t)(ff12_intake_mb > 0 ? ff12_intake_mb : 16) << 20;
        LOG("GS: --intake 2 cache budget %d MB\n", (int)(ent_budget >> 20));
    }
    if (len > ent_budget / 8) { pr[7]++; return NULL; }
    uint32_t s = ent_slot(src, bb, pos, rg, len);
    Ent *victim = NULL;
    for (int k = 0; k < 8; k++) {
        Ent *e = &ents[(s + (uint32_t)k) % EN];
        if (e->data && e->src == src && e->bb == bb && e->pos == pos && e->rg == rg && e->len == len) {
            if (pinned(e)) { pr[7]++; return NULL; }   /* (the other path's unfinished upload) */
            e->used = ++ent_clock;
            *found = e->valid;
            return e;
        }
        if (pinned(e)) continue;
        if (!victim || !e->data || (victim->data && e->used < victim->used)) victim = e;
    }
    if (!victim) { pr[7]++; return NULL; }
    ent_free(victim);                              /* the least recently used of the probes */
    while (ent_bytes + len > ent_budget) {         /* over the budget: the least recently used anywhere */
        Ent *o = NULL;
        for (int i = 0; i < EN; i++)
            if (ents[i].data && &ents[i] != victim && !pinned(&ents[i]) && (!o || ents[i].used < o->used)) o = &ents[i];
        if (!o) break;
        ent_free(o);
    }
    uint8_t *d = malloc(len);
    if (!d) { pr[7]++; return NULL; }
    victim->src = src; victim->bb = bb; victim->pos = pos; victim->rg = rg; victim->len = len;
    victim->data = d; victim->used = ++ent_clock; victim->valid = 0;
    ent_bytes += len;
    pr[5]++;
    if ((uint64_t)ent_bytes > pr[8]) pr[8] = ent_bytes;
    return victim;
}
/* equal bytes (8 at a time, early out per 64 bytes) */
static int same(const uint8_t *a, const uint8_t *b, size_t n)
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

/* ------------------------------------------------------------------ the producer's walk of the GIF stream */
typedef struct { int active; uint32_t nloop, nreg, flg, regi; uint64_t regs; } SG;
typedef struct {
    int on, bad;
    uint32_t ord;                                  /* TRXDIR writes on this path */
    uint64_t bb, pos, rg, H;
    size_t len, done;
    Ent *e;
    int cmp;                                       /* still equal to e's data so far */
} ST;
static SG sg[4];
static ST st[4];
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

static void trx_begin(int path, uint64_t dir, const uint8_t *src)
{
    ST *t = &st[path];
    if (t->on && t->e && !t->cmp) t->e->valid = 0; /* (an unfinished rewrite) */
    t->on = 0;
    pin[path] = t->e = NULL;
    t->ord++;
    if ((dir & 3) != 0) return;
    size_t n = ((size_t)(s_rg & 4095) * (size_t)((s_rg >> 32) & 4095) * (size_t)bits_of((int)((s_bb >> 56) & 63)) + 7) / 8;
    if (!n || n > (8u << 20)) return;              /* (as trx_start's capture) */
    t->on = 1; t->bad = 0; t->bb = s_bb; t->pos = s_pos; t->rg = s_rg; t->len = n; t->done = 0; t->H = FF12_IMG_H0;
    t->e = NULL; t->cmp = 0;
    (void)src;
}

/* IMAGE data of this path: k bytes (a multiple of 16) at p, from EE address src (NULL: unknown) */
static void trx_bytes(int path, const uint8_t *p, size_t k, const uint8_t *src)
{
    ST *t = &st[path];
    if (!t->on) return;
    if (t->done == 0 && in_state >= 2) {           /* the first data: its source is the key */
        int found;
        t->e = ent_get(src, t->bb, t->pos, t->rg, t->len, &found);
        pin[path] = t->e;
        t->cmp = found;
        if (t->e && !found) t->e->valid = 0;
    }
    size_t r = t->len - t->done, m = k < r ? k : r;
    if (t->cmp) {
        pr[3] += m;
        if (same(t->e->data + t->done, p, m)) goto adv;
        t->cmp = 0;                                /* differs: the equal prefix from the copy, the rest below */
        t->e->valid = 0;
        t->H = ff12_img_hash_words(FF12_IMG_H0, t->e->data, t->done / 8);
        pr[1] += t->done;
    }
    if (t->e) { memcpy(t->e->data + t->done, p, m); pr[4] += m; }
    if (m == r) t->H = ff12_img_hash_tail(ff12_img_hash_words(t->H, p, m / 8), p + (m & ~(size_t)7), m & 7);
    else t->H = ff12_img_hash_words(t->H, p, m / 8);
    pr[1] += m;
adv:
    t->done += m;
    if (t->done < t->len) return;
    t->on = 0;
    pin[path] = NULL;
    if (t->cmp) { t->H = t->e->H; pr[2]++; }
    else {
        if (t->e) { t->e->H = t->H; t->e->valid = 1; }
        pr[0]++;
    }
    if (!t->bad) hint_put(path, t->ord, t->bb, t->pos, t->rg, t->len, t->H);
}

void ff12_intake_scan(int path, const uint8_t *d, uint32_t nq, const uint8_t *src)
{
    if (path < 2 || path > 3 || !ff12_intake_on()) return;
    SG *g = &sg[path];
    for (uint32_t i = 0; i < nq;) {
        const uint8_t *q = d + 16 * (size_t)i;
        if (g->active && g->flg >= 2) {            /* IMAGE: the whole run */
            uint32_t m = nq - i < g->nloop ? nq - i : g->nloop;
            trx_bytes(path, q, 16 * (size_t)m, src ? src + 16 * (size_t)i : NULL);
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
            g->flg = (uint32_t)(lo >> 58) & 3;
            g->nreg = (uint32_t)(lo >> 60) & 15;
            if (!g->nreg) g->nreg = 16;
            g->regs = hi;
            g->regi = 0;
            g->active = g->nloop != 0;
            continue;
        }
        if (g->flg == 0) {                         /* PACKED: only A+D can reach the transfer registers */
            int r = (int)((g->regs >> (4 * g->regi)) & 15);
            if (r == 0xe) {
                switch ((int)(hi & 0xFF)) {
                case 0x50: s_bb = lo; break;
                case 0x51: s_pos = lo; break;
                case 0x52: s_rg = lo; break;
                case 0x53: trx_begin(path, lo, src); break;
                case 0x54: st[path].bad = 1; break;  /* HWREG: not the IMAGE stream (the GS side hashes) */
                default: break;
                }
            }
            if (++g->regi == g->nreg) { g->regi = 0; if (--g->nloop == 0) g->active = 0; }
        } else {                                   /* REGLIST: 4-bit registers only, two per quadword */
            for (int k = 0; k < 2 && g->active; k++)
                if (++g->regi == g->nreg) { g->regi = 0; if (--g->nloop == 0) g->active = 0; }
        }
    }
}

void ff12_intake_log(void)
{
    static int on = -1;
    if (on < 0) on = getenv("FF12_INTAKE_LOG") != NULL;
    if (!on) return;
    LOG("INTAKE f%llu: gif p1 %llu p2 %llu p3 %llu, image p2 %llu p3 %llu, trx %llu cap %llu gshash %llu hint %llu miss %llu "
        "bad %llu; prod hashed %llu/%llu B, reused %llu, cmp %llu B, copied %llu B, ents %llu evict %llu nocache %llu "
        "maxbytes %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)ff12_in_gif[1], (unsigned long long)ff12_in_gif[2], (unsigned long long)ff12_in_gif[3],
        (unsigned long long)ff12_in_img[2], (unsigned long long)ff12_in_img[3], (unsigned long long)ff12_in_trx[0],
        (unsigned long long)ff12_in_trx[1], (unsigned long long)ff12_in_trx[2], (unsigned long long)ff12_in_trx[3],
        (unsigned long long)ff12_in_trx[4], (unsigned long long)ff12_in_trx[5], (unsigned long long)pr[0],
        (unsigned long long)pr[1], (unsigned long long)pr[2], (unsigned long long)pr[3], (unsigned long long)pr[4],
        (unsigned long long)pr[5], (unsigned long long)pr[6], (unsigned long long)pr[7], (unsigned long long)pr[8]);
}
