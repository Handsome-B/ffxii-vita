/* ff12_cchar3b.c - option C, stage C4 M3b (--cchar3b N): kick-time compaction of the character builder's DMA chunks.
 * What and why: ff12_cchar3.h (--cchar3b) and work/c_research/C4_M3.md 5.2 / "M3b built".
 *
 * The game's thread (the kick): fn_00266b78 has written D8_SADR / D8_QWC and fn_00266c98 said there is room in the
 * MFIFO ring; its next guest access is the D8_CHCR store, inside which the core copies the scratchpad chunk into the
 * ring at D8_MADR and the stalled VIF1 drain walks it, handing each tag (TTE) and each data run to hle_pack_gfx. Here:
 * the chunk's tags are walked as the drain will walk them; the run of CNT / REF / REFS tags (no IRQ bit, REF data in
 * RAM) from the chunk's first quadword up to its last tag (excluded: fn_00266b78 read the chunk's last quadword, and the
 * walk's end - D1_TADR, MADR, CHCR's tag bits - comes from it) is saved and its first quadword overwritten by a CNT
 * over the run (QWC = the run's quadwords - 1, ADDR a marker, VIF codes NOPs). Nothing else changes: same QWC, same
 * ring bytes but one quadword, same register accesses, safe points and interrupt.
 * DMA time (hle_pack_gfx, inside the D8_CHCR store): the marker's tag at the expected ring place, then its data (one or
 * two calls: the ring may wrap) are taken; the original quadword goes back into the ring and the scratchpad then, before
 * any guest code runs; the run's items are made as the walk would have made them - per tag the tag, per CNT its data
 * (split where the ring wraps, as the core does), per REF its data read now from RAM - and handed to --cchar3 (its
 * stored payloads) and --vif1fast's chunk note as pack_gfx would, then sent as one record (CR_C3B).
 * The VIF1 side (ff12_cchar3b_rec): the items' VIF words as one stream (ff12_vif1_stream), M1's (--cchar) tag / data
 * hooks per item, a chunk M1 decodes or a --cchar3 replay run on their own at their place. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "ff12_cenv.h"
#include "ff12_cchar.h"
#include "ff12_cchar3.h"
#include "ff12_v1p.h"
#include "ff12_intake.h"
#include "ff12_icount.h"
#include "ff12_eep.h"

typedef uint32_t u32;

#ifdef FF12_NCREC_ONLY                             /* (the Vita: characters as --nchar 3 records only; nothing here) */
int ff12_cchar3b_opt = -1, ff12_cchar3b_depth, ff12_cchar3b_pend;
int ff12_cchar3b_mode(void) { return 0; }
void ff12_cchar3b_kick(void) { }
void ff12_cchar3b_kinds_log(void) { }
int ff12_cchar3b_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n) { (void)ch; (void)tag; (void)data; (void)n; return 0; }
int ff12_cchar3b_rec(const void *rec, uint32_t nb, uint64_t frame) { (void)rec; (void)nb; (void)frame; return 0; }
void ff12_cchar3b_report(void) { }
#else

#ifndef FF12_DEF_CCHAR3B
#define FF12_DEF_CCHAR3B 0
#endif
int ff12_cchar3b_opt = -1;
int ff12_cchar3b_depth;
int ff12_cchar3b_pend;
static int b_state = -1;
int ff12_cchar3b_mode(void)
{
    if (b_state >= 0) return b_state;
    const char *e = getenv("FF12_CCHAR3B");
    int m = ff12_cchar3b_opt >= 0 ? ff12_cchar3b_opt : e ? atoi(e) : FF12_DEF_CCHAR3B;
    b_state = m <= 0 ? 0 : m >= 2 ? 2 : 1;
#ifndef HLE_VITA
    if (b_state && (getenv("FF12_COBS") || getenv("FF12_TEXSRC") || getenv("FF12_GFX_DUMP"))) {
        LOG("CCHAR3B: off (host FF12_COBS / FF12_TEXSRC / FF12_GFX_DUMP want every DMA item)\n");
        b_state = 0;
    }
#endif
    if (b_state)
        LOG("CCHAR3B: --cchar3b %d: the character builder's DMA chunks compacted at the kick, their items sent as one "
            "record%s\n", b_state, b_state == 2 ? " (and the ring's copy checked)" : "");
    return b_state;
}

#define D8_MADR 0x1000d010u
#define D8_QWC 0x1000d020u
#define D8_CHCR 0x1000d000u
#define D8_SADR 0x1000d080u
#define D1_CHCR 0x10009000u
#define D1_TADR 0x10009030u
#define D_CTRL 0x1000e000u
#define D_RBSR 0x1000e040u
#define D_RBOR 0x1000e050u
#define MARK 0xC3B0C3B0u                           /* the marker CNT's ADDR (ignored by the DMAC for CNT) */
static inline u32 reg(u32 a) { return (u32)hle_mem_read(NULL, a, 4); }   /* (no safe point) */

enum { B_KICKS, B_DONE, B_OFF_STATE, B_OFF_REGS, B_OFF_SPR, B_SHORT, B_TAGS, B_RUNQW, B_CHUNKQW, B_ITEMS, B_RECS,
       B_RECBYTES, B_LEFT, B_STOP_ID, B_STOP_IRQ, B_STOP_REF, B_STOP_CNT, B_LOST, B_LATE, B_CHK, B_CHKBAD, B_N };
static uint64_t bc[B_N];
static const char *const off_name[] = {"", "", "state", "registers", "scratchpad"};

static struct {
    const uint8_t *tagp;                           /* the marker's place in the ring (host pointer) */
    uint8_t *sprp;                                 /* and in the scratchpad */
    u32 left, S, madr0, rbsr, rbor, got;           /* marker data still to come; the run's quadwords; the ring */
    uint8_t q0[16], mk[16];                        /* the run's first quadword, the marker */
} K;
static uint8_t *sec;                               /* the run as the scratchpad held it */
static int tag_self = -1;                          /* the tag words' source: their copy (the Vita's threads), else
                                                      the ring */
static size_t sec_cap;

static void restore(void)
{
    if (K.tagp) memcpy((void *)K.tagp, K.q0, 16);
    if (K.sprp) memcpy(K.sprp, K.q0, 16);
    K.tagp = NULL; K.sprp = NULL;
    ff12_cchar3b_pend = 0;
}

/* fn_00266c98's hook, after it returned 0 (room): the chunk [D8_SADR, + D8_QWC) about to be kicked */
void ff12_cchar3b_kick(void)
{
    if (ff12_cchar3b_pend) {                       /* (the last one's walk did not come: never with the checks below) */
        bc[B_LATE]++;
        restore();
    }
    if (ff12_cchar3b_depth <= 0 || ff12_cchar3b_mode() <= 0) return;
    bc[B_KICKS]++;
    if (tag_self < 0) {                            /* the Vita's threads: hle_pack_gfx's tags went as copies */
        extern int ff12_gfxq_on;
        extern int ff12_gfxq_put(int, const uint8_t *, const uint8_t *, uint32_t) __attribute__((weak));
        tag_self = ff12_gfxq_on && ff12_gfxq_put;
    }
    /* (--gamespeed / --catchup: ff12_speedb_update runs at every hle_pack_gfx call; the walk still makes calls - the
       marker's tag is its first - and within one walk no guest code runs, so the later calls see the same RAM inputs,
       find their own write and change nothing: fewer calls, the same RAM) */
    if (ff12_uicache_depth > 0 || !ff12_cenv_quiet()) { bc[B_OFF_STATE]++; return; }
    u32 ctrl = reg(D_CTRL), d8c = reg(D8_CHCR), madr0 = reg(D8_MADR), qwc = reg(D8_QWC) & 0xFFFFu,
        sadr = reg(D8_SADR) & 0x3FF0u, d1c = reg(D1_CHCR), tadr = reg(D1_TADR), rbsr = reg(D_RBSR), rbor = reg(D_RBOR);
    u32 r0 = (madr0 & rbsr) | rbor;
    if (((ctrl >> 2) & 3) != 2 || ((ctrl >> 4) & 3) == 2 || (d8c & 0x10Cu) ||   /* MFIFO -> VIF1, no stall from D8, D8 idle, normal */
        (d1c & 0x140u) != 0x140u || ((d1c >> 2) & 3) == 0 ||                      /* the drain: STR, TTE, a chain (MOD 3 as the game sets it) */
        tadr != madr0 || r0 != madr0 ||                                           /* stalled on the empty ring */
        (rbor | (rbsr + 16u)) >= hle_ram_end || (rbor & 0xF000000Fu) || (rbor & rbsr) || r0 + 16u > hle_ram_end) {
        static unsigned nl;
        if (nl++ < 5) LOG("CCHAR3B f%llu: kick left alone: D_CTRL %08x D8_CHCR %08x D8_MADR %08x D1_CHCR %08x D1_TADR %08x "
                          "RBSR %08x RBOR %08x\n", (unsigned long long)hle_frame, ctrl, d8c, madr0, d1c, tadr, rbsr, rbor);
        bc[B_OFF_REGS]++;
        return;
    }
    if (!qwc || sadr + 16u * qwc > 0x4000u) { bc[B_OFF_SPR]++; return; }
    const uint8_t *ch = hle_spr + sadr;
    u32 p = 0, last = 0, ntag = 0, stop = 0;
    while (p < qwc) {
        uint64_t t;
        memcpy(&t, ch + 16u * p, 8);
        u32 id = (u32)(t >> 28) & 7, n = (u32)(t & 0xFFFF), np;
        if ((t >> 31) & 1) { stop = B_STOP_IRQ; break; }
        if (id == 1) {
            np = p + 1 + n;
            if (np > qwc) { stop = B_STOP_CNT; break; }
        } else if (id == 3 || id == 4) {
            u32 a = (u32)(t >> 32);
            if ((a & 0x80000000u) || (a & 0x70000000u) == 0x70000000u) { stop = B_STOP_REF; break; }
            a &= 0x1FFFFFF0u;
            if (a >= hle_ram_end || 16u * n > hle_ram_end - a) { stop = B_STOP_REF; break; }
            np = p + 1;
        } else { stop = B_STOP_ID; break; }
        last = p;
        ntag++;
        p = np;
    }
    if (stop) bc[stop]++;
    u32 S = stop ? p : last;                      /* the run: up to the stopping tag, else the last one */
    u32 rtag = stop ? ntag : ntag - 1;             /* its tags */
    if (S < 2 || rtag < 2) { bc[B_SHORT]++; return; }
    if (sec_cap < 16u * (size_t)S) { free(sec); sec_cap = 16u * (size_t)S + 4096; sec = malloc(sec_cap); if (!sec) abort(); }
    memcpy(sec, ch, 16u * (size_t)S);
    memcpy(K.q0, ch, 16);
    uint64_t lo = (uint64_t)(S - 1) | 0x10000000ull | (uint64_t)MARK << 32, hi = 0;
    memcpy(K.mk, &lo, 8); memcpy(K.mk + 8, &hi, 8);
    K.sprp = (uint8_t *)ch;
    memcpy(K.sprp, K.mk, 16);
    K.tagp = hle_ram + r0;
    K.left = S - 1; K.S = S; K.got = 0; K.madr0 = madr0; K.rbsr = rbsr; K.rbor = rbor;
    ff12_cchar3b_pend = 1;
    bc[B_DONE]++;
    bc[B_TAGS] += rtag;
    bc[B_RUNQW] += S;
    bc[B_CHUNKQW] += qwc;
    bc[B_LEFT] += qwc - S;
}

/* ------------------------------------------------------------------ the record */
static uint8_t *rb;                                /* the CR_C3B record being built */
static size_t rb_n, rb_cap;
static void rb_need(size_t k)
{
    if (rb_n + k <= rb_cap) return;
    rb_cap = (rb_n + k) * 2 + 65536;
    uint8_t *q = realloc(rb, rb_cap);
    if (!q) { LOG("CCHAR3B: no memory for a record of %u bytes\n", (unsigned)rb_cap); abort(); }
    rb = q;
}
static uint64_t rb_kb[96], rb_kn[96];             /* (debug: record bytes / items by sub-record kind) */
void ff12_cchar3b_kinds_log(void)
{
    char l[1024]; int o = snprintf(l, sizeof l, "CCHAR3B record bytes by kind:");
    for (int k = 0; k < 96; k++) if (rb_kn[k]) o += snprintf(l + o, sizeof l - o, " %d:%llu/%llu", k, (unsigned long long)rb_kn[k], (unsigned long long)rb_kb[k]);
    LOG("%s\n", l);
}
static void rb_add(const void *h, const void *d, size_t nd)
{
    { u32 k = ((const C3Rec *)h)->kind; if (k < 96) { rb_kn[k]++; rb_kb[k] += 16 + nd; } }
    rb_need(sizeof(C3Rec) + nd);
    memcpy(rb + rb_n, h, sizeof(C3Rec));
    if (nd) memcpy(rb + rb_n + sizeof(C3Rec), d, nd);
    rb_n += sizeof(C3Rec) + nd;
}
static void sink(const void *rec, uint32_t nb)     /* --cchar3's records (DEF / REF / CHK / RESET) */
{
    { u32 k = ((const C3Rec *)rec)->kind; if (k < 96) { rb_kn[k]++; rb_kb[k] += nb; } }
    rb_need(nb);
    memcpy(rb + rb_n, rec, nb);
    rb_n += (nb + 15u) & ~15u;                     /* (whole quadwords: nb is 16 + 16 n) */
}

/* one data run as pack_gfx would take it: --cchar3, else the bytes (and --vif1fast's note of them) */
static void item_data(const uint8_t *orig, const uint8_t *bytes, u32 n, u32 ea)
{
    if (!n) return;
    bc[B_ITEMS]++;
#ifndef HLE_VITA
    struct timespec ta_; clock_gettime(CLOCK_MONOTONIC, &ta_);
#endif
    if (ff12_cchar3_depth > 0) {
        int took;
        EEP_SUB(EEP_S_CACHE);
        took = ff12_cchar3_gfx(NULL, orig, n);
        EEP_SUB_END();
#ifndef HLE_VITA
        { extern uint64_t ff12_nchar_ttake; struct timespec tb_; clock_gettime(CLOCK_MONOTONIC, &tb_);
          ff12_nchar_ttake += (uint64_t)(tb_.tv_sec - ta_.tv_sec) * 1000000000ull + (uint64_t)(tb_.tv_nsec - ta_.tv_nsec); }
#endif
        if (took) return;
    }
    u32 ser = ff12_chunk_note(orig, bytes, 16u * n);
    C3Rec h = {CR_C3BDATA, n, ea, ser};
    rb_add(&h, bytes, 16u * (size_t)n);
}
static inline u32 ring(u32 a) { return (a & K.rbsr) | K.rbor; }
static void expand(void)
{
    rb_n = 0;
    C3Rec h0 = {CR_C3B, 0, 0, 0};
    rb_add(&h0, NULL, 0);
    ff12_cchar3_sink = sink;
    const u32 end = K.rbor + K.rbsr + 16u;
    for (u32 p = 0; p < K.S;) {
        const uint8_t *tq = sec + 16u * p;
        uint64_t t;
        memcpy(&t, tq, 8);
        u32 id = (u32)(t >> 28) & 7, n = (u32)(t & 0xFFFF), ta = ring(K.madr0 + 16u * p);
        C3Rec h = {CR_C3BTAG, 0, ta, (u32)tag_self};
        rb_add(&h, tq, 16);
        bc[B_ITEMS]++;
        if (ff12_cchar3_depth > 0) ff12_cchar3_gfx(tq, NULL, 0);
        if (id == 1) {                             /* CNT: its data in the ring, split where the ring wraps */
            u32 q = p + 1, left = n;
            while (left) {
                u32 a = ring(K.madr0 + 16u * q), k = left;
                if (a + 16u * k > end) k = (end - a) / 16u;
                if (!k) k = 1;
                item_data(hle_ram + a, sec + 16u * q, k, a);
                q += k; left -= k;
            }
            p += 1 + n;
        } else {                                   /* REF / REFS: its data in RAM, read now (the walk's moment) */
            u32 a = (u32)(t >> 32) & 0x1FFFFFF0u;
            item_data(hle_ram + a, hle_ram + a, n, a);
            p += 1;
        }
    }
    ff12_cchar3_sink = NULL;
    bc[B_RECS]++;
    bc[B_RECBYTES] += rb_n;
    ff12_cenv_emit(rb, (uint32_t)rb_n);
}

/* --nchar 1 (ff12_nchar.c): a chain made natively (tags + inline data, REF data in RAM), as one CR_C3B record built as
   expand() builds one: the chain is first placed in the MFIFO ring at D8_MADR (where a kick would have copied it; the
   drain has walked everything before it), so its data's EE addresses are real */
void ff12_cchar3b_emit_chain(const uint8_t *q, uint32_t nq, uint32_t ea)
{
#ifndef HLE_VITA
    struct timespec ts0; clock_gettime(CLOCK_MONOTONIC, &ts0);
    uint64_t t_in = (uint64_t)ts0.tv_sec * 1000000000ull + (uint64_t)ts0.tv_nsec;
#endif
    (void)ea;
    u32 rbsr = reg(D_RBSR), rbor = reg(D_RBOR), madr = reg(D8_MADR);
    u32 lo = rbor, hi = rbor + rbsr + 16u, at = (madr & rbsr) | rbor;
    if (rbsr < 0x1000u || hi > hle_ram_end || (rbor & 15u)) { lo = 0; hi = 0; }
    if (hi && at + 16u * nq > hi) at = lo;
    static int noring = -1;                        /* (--nchar: FF12_NCHARRING=0 / --ncharring 0: the chain not copied into the ring) */
    if (noring < 0) { extern int ff12_ncharring_opt; const char *e = getenv("FF12_NCHARRING"); noring = !(ff12_ncharring_opt >= 0 ? ff12_ncharring_opt : e ? atoi(e) : FF12_DEF_NCHARRING); }
    if (!noring && hi && at + 16u * nq <= hi) memcpy(hle_ram + at, q, 16u * (size_t)nq);
    else at = 0;
    const uint8_t *base = at ? hle_ram + at : q;
    rb_n = 0;
    C3Rec h0 = {CR_C3B, 0, 0, 0};
    rb_add(&h0, NULL, 0);
    {   /* (--nchartex: the TEX0 -> native texture pairs first) */
        extern const void *ff12_nchar_emit_nt; extern uint32_t ff12_nchar_emit_ntn;
        if (ff12_nchar_emit_ntn) { C3Rec hn = {CR_C3BNTEX, ff12_nchar_emit_ntn, 0, 0}; rb_add(&hn, ff12_nchar_emit_nt, 16u * ff12_nchar_emit_ntn); }
    }
    ff12_cchar3_sink = sink;
    static int words = -1;                         /* (--ncharwords N, default 1: CNTs and small REFs as one VIF word run) */
    if (words < 0) { extern int ff12_ncharwords_opt; const char *e = getenv("FF12_NCHARWORDS"); words = ff12_ncharwords_opt >= 0 ? ff12_ncharwords_opt : e ? atoi(e) : 1; }
    static uint32_t *wb;
    static size_t wb_n, wb_cap;
    wb_n = 0;
#define WB_NEED(k) do { if (wb_n + (k) > wb_cap) { wb_cap = (wb_n + (k)) * 2 + 4096; wb = realloc(wb, 4 * wb_cap); if (!wb) abort(); } } while (0)
#define WB_FLUSH() do { if (wb_n) { size_t pad = (wb_n + 3) & ~(size_t)3; WB_NEED(pad - wb_n); while (wb_n < pad) wb[wb_n++] = 0; \
        C3Rec hw = {CR_C3BWORDS, (u32)wb_words, 0, 0}; rb_add(&hw, wb, 4 * wb_n); bc[B_ITEMS]++; wb_n = 0; wb_words = 0; } } while (0)
    size_t wb_words = 0;
    static int pal = -1;                           /* (--ncharpal N, default 1) */
    if (pal < 0) { extern int ff12_ncharpal_opt; const char *e = getenv("FF12_NCHARPAL"); pal = ff12_ncharpal_opt >= 0 ? ff12_ncharpal_opt : e ? atoi(e) : 1; }
    static u32 pal_a[256], pal_n, mats[130], pal_gen, ph_gen[512];
    static uint16_t ph_ix[512];
    pal_gen++;
    static uint8_t newm[64 * 64];
    pal_n = 0;
    for (u32 p = 0; p < nq;) {
        const uint8_t *tq = base + 16u * p;
        uint64_t t;
        memcpy(&t, tq, 8);
        u32 id = (u32)(t >> 28) & 7, n = (u32)(t & 0xFFFF);
        ff12_eep_sub = EEP_S_NCH_REC;
        if (pal && id == 3 && n == 4 && ((const u32 *)tq)[2] == 0x01000404u && (((const u32 *)tq)[3] & 0xFFFFFC00u) == 0x6c040000u) {
            ff12_eep_sub = EEP_S_NCH_PAL;                 /* (crowd2) */
            /* (--ncharpal: a bone matrix REF: the record's palette holds each matrix once, the VIF1 side makes the words) */
            WB_FLUSH();
            u32 nm = 0, nn = 0, p2 = p;
            while (p2 < nq) {
                const uint8_t *t2 = base + 16u * p2;
                uint64_t tt; memcpy(&tt, t2, 8);
                if (((tt >> 28) & 7) != 3 || (tt & 0xFFFF) != 4 || ((const u32 *)t2)[2] != 0x01000404u ||
                    (((const u32 *)t2)[3] & 0xFFFFFC00u) != 0x6c040000u || nm >= 64) break;
                u32 a = (u32)(tt >> 32) & 0x1FFFFFF0u, ix = ~0u, hs = ((a >> 4) * 0x9E3779B1u) >> 23;
                for (u32 k = 0; k < 512; k++, hs = (hs + 1) & 511) {
                    if (ph_gen[hs] != pal_gen) break;
                    if (pal_a[ph_ix[hs]] == a) { ix = ph_ix[hs]; break; }
                }
                if (ix == ~0u && pal_n < 256) {
                    ix = pal_n; pal_a[pal_n++] = a;
                    ph_gen[hs] = pal_gen; ph_ix[hs] = (uint16_t)ix;
                    memcpy(newm + 64u * nn, hle_ram + a, 64); nn++;
                }
                if (ix == ~0u) break;
                mats[2 * nm] = ((const u32 *)t2)[3] & 0x3FFu; mats[2 * nm + 1] = ix; nm++;
                p2++;
            }
            if (nm) {
                if (nn) { C3Rec hp = {CR_NCPAL, nn, 0, 0}; rb_add(&hp, newm, 64u * nn); }
                C3Rec hm = {CR_NCMATS, nm, 0, 0};
                rb_add(&hm, mats, 8u * nm + ((nm & 1) ? 8u : 0u));
                bc[B_ITEMS] += 2;
                p = p2;
                continue;
            }
        }
        if (words && (id == 1 || (id == 3 && n < 8))) {   /* (the tag's VIF words and its data, as the stream has them) */
            ff12_eep_sub = EEP_S_NCH_WORDS;               /* (crowd2) */
            u32 nd = id == 1 ? (p + 1 + n > nq ? nq - p - 1 : n) : n;
            const uint8_t *dp = id == 1 ? base + 16u * (p + 1) : hle_ram + ((u32)(t >> 32) & 0x1FFFFFF0u);
            WB_NEED(2 + 4 * (size_t)nd + 4);
            memcpy(wb + wb_n, tq + 8, 8); wb_n += 2;
            memcpy(wb + wb_n, dp, 16u * nd); wb_n += 4 * (size_t)nd;
            wb_words = wb_n;
            p += id == 1 ? 1 + nd : 1;
            continue;
        }
        WB_FLUSH();
        C3Rec h = {CR_C3BTAG, 0, at ? at + 16u * p : 0, 1};
        if (id == 3 && n >= 8 && ff12_cchar3_depth > 0) {   /* (a REF taken unchanged in this vblank already: quick) */
            int ff12_cchar3_take_quick(uint32_t addr, uint32_t n);
            u32 a = (u32)(t >> 32) & 0x1FFFFFF0u;
            rb_add(&h, tq, 16);
            bc[B_ITEMS]++;
            if (ff12_cchar3_take_quick(a, n)) { bc[B_ITEMS]++; p += 1; continue; }
            ff12_cchar3_gfx(tq, NULL, 0);
            item_data(hle_ram + a, hle_ram + a, n, a);
            p += 1;
            continue;
        }
        rb_add(&h, tq, 16);
        bc[B_ITEMS]++;
        if (ff12_cchar3_depth > 0) ff12_cchar3_gfx(tq, NULL, 0);
        if (id == 1) {
            if (p + 1 + n > nq) n = nq - p - 1;
            if (at) item_data(base + 16u * (p + 1), base + 16u * (p + 1), n, at + 16u * (p + 1));
            else {                                 /* (no ring: the data's EE address the scratchpad's, as a kick's) */
                bc[B_ITEMS]++;
                C3Rec hd = {CR_C3BDATA, n, 0x00000010u, 0};
                if (n) rb_add(&hd, base + 16u * (p + 1), 16u * (size_t)n);
            }
            p += 1 + n;
        } else {
            u32 a = (u32)(t >> 32) & 0x1FFFFFF0u;
            if (id == 3 || id == 4) item_data(hle_ram + a, hle_ram + a, n, a);
            p += 1;
        }
    }
    WB_FLUSH();
#undef WB_FLUSH
#undef WB_NEED
    ff12_cchar3_sink = NULL;
    bc[B_RECS]++;
    bc[B_RECBYTES] += rb_n;
#ifndef HLE_VITA
    { extern uint64_t ff12_nchar_tbuild; struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
      ff12_nchar_tbuild += (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec - t_in; }
#endif
    { EEP_SUB(EEP_S_NCH_PUT); ff12_cenv_emit(rb, (uint32_t)rb_n); EEP_SUB_END(); }
}

/* hle_pack_gfx while a compacted chunk is in the kick: the marker's tag and data; 1 = taken */
int ff12_cchar3b_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    if (ff12_cchar3b_pend == 1) {
        if (ch == 1 && tag == K.tagp && !memcmp(tag, K.mk, 16)) { ff12_cchar3b_pend = 2; return 1; }
    } else if (ch == 1 && !tag && n <= K.left) {
        if (b_state == 2) {                        /* (check: the ring's copy of the run as the scratchpad held it) */
            bc[B_CHK]++;
            if (memcmp(data, sec + 16u * (1 + K.got), 16u * (size_t)n)) {
                static unsigned nl;
                bc[B_CHKBAD]++;
                if (nl++ < 20) LOG("CCHAR3B check f%llu: the ring's copy of the run differs at quadword %u\n",
                                   (unsigned long long)hle_frame, 1 + K.got);
            }
        }
        K.left -= n;
        K.got += n;
        if (!K.left) {
            restore();                             /* (before anything else: the guest's bytes as they were) */
            expand();
        }
        return 1;
    }
    static unsigned nl;                            /* (never: the drain walks the chunk inside the D8 kick) */
    bc[B_LOST]++;
    if (nl++ < 20) LOG("CCHAR3B f%llu: the compacted chunk's marker did not come as expected (state %d, ch %d, %s, %u qw)\n",
                       (unsigned long long)hle_frame, ff12_cchar3b_pend, ch, tag ? "tag" : "data", n);
    restore();
    return 0;
}

/* ------------------------------------------------------------------ the VIF1 side */
FF12_HOT void ff12_gfx_vblank(uint64_t frame);              /* pack_main.c: gs_init and the vblank block, as ff12_gfx_do */
void ff12_vif1_data(const uint8_t *p, uint32_t nwords);
void ff12_chunk_cur(uint32_t ser, const uint8_t *base, uint32_t n);
extern ptrdiff_t ff12_gfx_src_delta;
static uint32_t *sw;                               /* the stream's words and items */
static size_t sw_n, sw_cap;
static Ff12VSeg *sg;
static int sg_n, sg_cap;
static uint64_t v_recs, v_items, v_flush, v_alone;
static int cross = -1;
FF12_HOT static void sw_add(const uint8_t *w, u32 nw, const uint8_t *src)
{
    if (sw_n + nw > sw_cap) {
        sw_cap = (sw_n + nw) * 2 + 4096;
        sw = realloc(sw, 4 * sw_cap);
        if (!sw) abort();
    }
    if (sg_n == sg_cap) {
        sg_cap = sg_cap * 2 + 256;
        sg = realloc(sg, sizeof *sg * (size_t)sg_cap);
        if (!sg) abort();
    }
    sg[sg_n].at = (uint32_t)sw_n;
    sg[sg_n].src = src;
    sg_n++;
    memcpy(sw + sw_n, w, 4u * nw);
    sw_n += nw;
}
FF12_HOT static void sw_flush(void)
{
    if (!sw_n) return;
    if (cross < 0) {                               /* (ff12_vif1_data's FIFO path: p + delta with --texmgr; host: p is
                                                      the source anyway) */
        extern int ff12_gfxq_on;
        extern int ff12_gfxq_put(int, const uint8_t *, const uint8_t *, uint32_t) __attribute__((weak));
        cross = ff12_texmgr_on() || !(ff12_gfxq_on && ff12_gfxq_put);
    }
    v_flush++;
    ff12_vif1_stream(sw, (uint32_t)sw_n, sg, sg_n, cross);
    sw_n = 0;
    sg_n = 0;
}
static uint32_t rpal[16 * 256], rp_n;              /* --ncharpal: the record's palette (VIF1 side) */
FF12_HOT int ff12_cchar3b_rec(const void *rec, uint32_t nb, uint64_t frame)
{
    rp_n = 0;
    const uint8_t *p = (const uint8_t *)rec + sizeof(C3Rec), *e = (const uint8_t *)rec + nb;
    V1P_SCOPE(V1P_C3B);                            /* (--vif1prof) */
    v_recs++;
    ff12_gfx_vblank(frame);
    sw_n = 0; sg_n = 0;
    while (p + sizeof(C3Rec) <= e) {
        const C3Rec *h = (const C3Rec *)p;
        const uint8_t *d = p + sizeof(C3Rec);
        v_items++;
        if (h->kind == CR_C3BTAG) {
            sw_add(d + 8, 2, h->off ? NULL : hle_ram + h->addr + 8);   /* (the words: the tag's upper half) */
            ff12_cchar_tag(d);
            p = d + 16;
        } else if (h->kind == CR_NCPAL) {           /* (--ncharpal: matrices into the record's palette) */
            u32 k = h->n;
            if (rp_n + k > 256) k = rp_n < 256 ? 256 - rp_n : 0;
            memcpy(rpal + 16u * rp_n, d, 64u * k);
            rp_n += k;
            p = d + 64u * (size_t)h->n;
            continue;
        } else if (h->kind == CR_NCMATS) {          /* (the words the matrix REFs carried, made here) */
            const u32 *m = (const u32 *)d;
            for (u32 k = 0; k < h->n; k++) {
                u32 wv[18];
                wv[0] = 0x01000404u; wv[1] = 0x6c040000u | (m[2 * k] & 0x3FFu);
                u32 ix = m[2 * k + 1] < rp_n ? m[2 * k + 1] : 0;
                memcpy(wv + 2, rpal + 16u * ix, 64);
                sw_add((const uint8_t *)wv, 18, NULL);
            }
            p = d + 8u * (size_t)h->n + ((h->n & 1) ? 8u : 0u);
            continue;
        } else if (h->kind == CR_C3BWORDS) {        /* (--nchar: CNTs and small REFs as one VIF word run) */
            static const uint8_t cnt0[16] = {0, 0, 0, 0x10};
            ff12_cchar_tag(cnt0);                  /* (M1: no REF pending, as after a CNT tag) */
            sw_add(d, h->n, NULL);
            p = d + 16u * (((size_t)h->n + 3) / 4);
            continue;
        } else if (h->kind == CR_C3BNTEX) {         /* (--nchartex: the object's TEX0 -> native texture table) */
            void ff12_nchar_ntab(const void *pairs, uint32_t n);
            ff12_nchar_ntab(d, h->n);
            p = d + 16u * (size_t)h->n;
            continue;
        } else if (h->kind == CR_C3BDATA) {
            const uint8_t *src = hle_ram + h->addr;
            if (h->off || ff12_cchar_data_wants_g(ff12_vc_hooks, d, h->n)) {   /* on its own: a chunk M1 reads, --vif1fast content */
                sw_flush();
                v_alone++;
                ptrdiff_t was = ff12_gfx_src_delta;
                ff12_gfx_src_delta = src - d;
                extern uint32_t ff12_tg_rseq;      /* (--texgen: the compacted copy: no read stamp) */
                uint32_t tgr = ff12_tg_rseq;
                ff12_tg_rseq = 0;
                if (h->off) ff12_chunk_cur(h->off, d, 16u * h->n);
                ff12_cchar_data_pre_g(ff12_vc_hooks, d, h->n);
                ff12_vif1_data(d, 4u * h->n);
                ff12_cchar_data_post_g(ff12_vc_hooks);
                if (h->off) ff12_chunk_cur(0, NULL, 0);
                ff12_tg_rseq = tgr;
                ff12_gfx_src_delta = was;
            } else {
                ff12_cchar_data_pre_g(ff12_vc_hooks, d, h->n);   /* (no VIF state read: only the pending REF dropped) */
                sw_add(d, 4u * h->n, src);
                ff12_cchar_data_post_g(ff12_vc_hooks);
            }
            p = d + 16u * (size_t)h->n;
        } else {                                   /* --cchar3's records: a stored payload replayed at its place */
            sw_flush();
            v_alone++;
            u32 len = (u32)sizeof(C3Rec) + (h->kind == CR_C3DEF || h->kind == CR_C3CHK ? 16u * h->n : 0u);
            ff12_cchar3_rec(h, len, frame);
            p += len;
        }
    }
    sw_flush();
    { void ff12_nchar_ntab(const void *pairs, uint32_t n); ff12_nchar_ntab(NULL, 0); }
    return 1;
}

void ff12_cchar3b_report(void)
{
    if (b_state <= 0) return;
    double k = bc[B_DONE] ? (double)bc[B_DONE] : 1.0;
    char off[160] = "";
    for (int i = B_OFF_STATE; i <= B_OFF_SPR; i++)
        if (bc[i]) snprintf(off + strlen(off), sizeof off - strlen(off), " %s %llu", off_name[i], (unsigned long long)bc[i]);
    LOG("CCHAR3B f%llu: kicks seen %llu, compacted %llu (left alone:%s%s short %llu); per compacted kick: %.1f tags, "
        "%.1f of %.1f quadwords in the run, %.1f items -> 1 record of %.0f bytes; walks stopped by id %llu, IRQ %llu, "
        "REF source %llu, CNT %llu; LOST %llu, late %llu; VIF1 side: records %llu, items %llu, streams %llu, alone %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)bc[B_KICKS], (unsigned long long)bc[B_DONE], off,
        off[0] ? "," : " none,", (unsigned long long)bc[B_SHORT], bc[B_TAGS] / k, bc[B_RUNQW] / k, bc[B_CHUNKQW] / k,
        bc[B_ITEMS] / k, bc[B_RECBYTES] / k, (unsigned long long)bc[B_STOP_ID], (unsigned long long)bc[B_STOP_IRQ],
        (unsigned long long)bc[B_STOP_REF], (unsigned long long)bc[B_STOP_CNT], (unsigned long long)bc[B_LOST],
        (unsigned long long)bc[B_LATE], (unsigned long long)v_recs, (unsigned long long)v_items,
        (unsigned long long)v_flush, (unsigned long long)v_alone);
    if (b_state == 2)
        LOG("CCHAR3B check f%llu: data runs compared %llu, MISMATCHES %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)bc[B_CHK], (unsigned long long)bc[B_CHKBAD]);
}
#endif
