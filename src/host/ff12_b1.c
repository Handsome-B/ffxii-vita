/* ff12_b1.c - path B, step B1 (host only, debug): draw records of the native 3D render modes, made on the VIF1 side of
 * the GS intake, and a checker that compares each record with what the GS model draws for it. Nothing here changes
 * what is drawn: it only watches the stream that pack_main.c's ff12_to_* functions pass to the GS model.
 *
 * The B side (what path B would know on the VIF1 thread, built from the GIF stream alone, never from the GS model):
 *   - a register shadow: every A+D / PACKED / REGLIST write of PATH1 (XGKICK and the native heads), PATH2 (DIRECT)
 *     and PATH3, with the GS model's GIF semantics (per-path tag state, PRE, TEX2 into TEX0, the CLUT load rule);
 *   - its own 4 MB of GS memory written only by host -> local transfers (uploads, with their EE source address,
 *     length and content hash = the texture pool's upload name) and local -> local copies, plus a status per 32-bit
 *     word: written by an upload (EE), by a copy, by a draw (the frame pages under each drawing primitive's box within
 *     its scissor, as ff12_gpu_flush marks them: render-target content the GS model keeps on the GPU), mixed (an
 *     upload's part-word write over other content), or never written;
 *   - its own CLUT buffer, loaded from that memory by the GS model's CLD rule.
 * A record is made per native draw call (render mode 1 at f66ab@0x118, render mode 2's vertex shader forms, the
 * native shadow projection): the call's state, uniforms, vertices and indices as the VIF1 side made them, the
 * texture's sampled rectangle and the uploads that wrote its blocks, the CLUT's uploads.
 *
 * The checker (host, inline: the GS model takes the same call right after) compares per record:
 *   - state: the batch key the GS model builds (ff12_gpu.c key_of, raw and as --keynorm normalises it) and the
 *     XYOFFSET / ZBUF the native uniforms take, against the same key from the B-side shadow;
 *   - texture: the B side's blocks against GS memory's (gs_mem_need first) over the rectangle the record samples;
 *   - CLUT: the B side's CLUT buffer against the GS model's (gs_clut) over the entries the format uses, and whether
 *     --gpureint holds them on the GPU;
 *   - how the GS model drew the batch holding the record (ff12_b1_flush): a render target sampled, the palette.
 * Each record is "exact" (B can draw it from the records and EE sources alone), "GS-dependent" (state right, but
 * its texture or CLUT is GS-made content: render targets, copies, CLUTs on the GPU - B must ask the GS model) or a
 * "mismatch" (the B side is wrong: state, EE texture or CLUT content, or a target the B side did not foresee).
 * Weights: records, triangles, and fragments = pixel centres covered within the scissor (the triangles transformed
 * on the CPU as the native vertex shaders do; overdraw counted; triangles with a vertex at w <= 0 counted apart).
 *
 * Switches (all off by default; the hooks cost one test of ff12_b1_on when off):
 *   FF12_B1CHECK=<first frame>:<frames>[:<report file>]  the checker over that window (report: b1check.txt)
 *   FF12_B1REC=<file>[:<first>:<frames>[:v]]             the record stream (tools/b1rec.py reads it); v: with the
 *                                                         uniforms, vertices and indices (else their hashes only)
 *   FF12_B1EX=<n>                                         examples kept per mismatch reason (default 12)
 *   FF12_B1FAULT=<tex0|up|clut>:<n>                       the checker's self-test: every n-th TEXn write gets TBP + 1,
 *                                                         every n-th upload has its first pixel changed, every n-th
 *                                                         CLUT load is skipped - on the B side only (the GS model is
 *                                                         untouched) */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_gs.h"
#include "ff12_gpu_be.h"
#include "ff12_intake.h"
#include "ff12_b1.h"
#include "ff12_cobs.h"

uint32_t gs_addr16s(uint32_t bp, uint32_t bw, int x, int y);
extern uint64_t ff12_cur_prog;
extern uint32_t ff12_cur_entry;
int ff12_gpu_clut_gpu(int e);

int ff12_b1_on = -1;

enum { CT32 = 0, CT24 = 1, CT16 = 2, CT16S = 10, T8 = 19, T4 = 20, T8H = 27, T4HL = 36, T4HH = 44,
       Z32 = 48, Z24 = 49, Z16 = 50, Z16S = 58 };
enum { S_NONE, S_EE, S_COPY, S_DRAWN, S_MIX };    /* block status */
static const char *const st_name[5] = {"never written", "upload", "copy", "drawn", "mixed"};
enum { K_M1 = 1, K_M2, K_SH, K_M2V1, K_N };        /* record kinds */
static const char *const kind_name[K_N] = {"?", "mode1 (f66ab@118)", "mode2 (vs2)", "shadow proj (6e8)", "mode2 (vs1)"};

/* ------------------------------------------------------------------ options */
static long long ck_first = -1, ck_n;
static FILE *ck_out;
static long long rc_first = -1, rc_n;
static FILE *rc_f;
static int rc_vtx, ex_max = 12;
static int flt_kind, flt_n;                        /* FF12_B1FAULT: 1 tex0, 2 up, 3 clut; every flt_n-th */
static uint64_t flt_ctr[4];
static int fault(int k) { return flt_kind == k && ++flt_ctr[k] % (uint64_t)flt_n == 0; }
static int ck_win(void) { return ck_first >= 0 && (long long)hle_frame >= ck_first && (long long)hle_frame < ck_first + ck_n; }
static int rc_win(void) { return rc_f && (long long)hle_frame >= rc_first && (long long)hle_frame < rc_first + rc_n; }
static uint64_t ns_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static uint64_t ns_side, ns_check;                 /* host time in the B side (record building) and in the checker */
static long long frames_seen;                      /* vblanks of the check window (for the per-frame cost) */
static void b1_report(void);

static uint32_t *bm;                               /* the B side's GS memory */
static uint8_t *bst;                               /* its status per 32-bit word (S_*): a CLUT of 16 entries is a
                                                      quarter of a block */
static uint32_t *bwr;                              /* per word: the event (upload / copy number) that last wrote it */
static uint8_t *tcnt;                              /* the transfer in progress: pixels written per word */
static uint32_t *tlist;                            /* ... the words it wrote */

static int b1_init(void)
{
    ff12_b1_on = 0;
    const char *c = getenv("FF12_B1CHECK"), *r = getenv("FF12_B1REC"), *x = getenv("FF12_B1EX");
    if (x) ex_max = atoi(x);
    const char *fe = getenv("FF12_B1FAULT");
    if (fe) {
        flt_kind = !strncmp(fe, "tex0", 4) ? 1 : !strncmp(fe, "up", 2) ? 2 : !strncmp(fe, "clut", 4) ? 3 : 0;
        const char *cc = strchr(fe, ':');
        flt_n = cc ? atoi(cc + 1) : 100;
        if (flt_n < 1) flt_n = 1;
        LOG("B1: fault injection %s every %d (self-test of the checker)\n", fe, flt_n);
    }
    if (c) {
        char path[512] = "b1check.txt";
        long long a = 0, b = 0;
        if (sscanf(c, "%lld:%lld:%511s", &a, &b, path) >= 2) {
            ck_first = a; ck_n = b;
            ck_out = fopen(path, "w");
            if (!ck_out) LOG("B1: cannot write %s\n", path);
            ff12_b1_on = 1;
        }
    }
    if (r) {
        char buf[600];
        snprintf(buf, sizeof buf, "%s", r);
        char *f = strtok(buf, ":"), *a = strtok(NULL, ":"), *b = strtok(NULL, ":"), *v = strtok(NULL, ":");
        rc_first = a ? atoll(a) : 0;
        rc_n = b ? atoll(b) : (1ll << 40);
        rc_vtx = v && *v == 'v';
        rc_f = f ? fopen(f, "wb") : NULL;
        if (rc_f) {
            /* version 2: a D record's two spare words are the FF12_COBS builder serials (0 without it) */
            static const char hdr[16] = {'F', 'F', '1', '2', 'B', '1', 0, 0, 2, 0, 0, 0, 0, 0, 0, 0};
            fwrite(hdr, 1, 16, rc_f);
            ff12_b1_on = 1;
        } else LOG("B1: cannot write %s\n", f ? f : "?");
    }
    if (ff12_b1_on) {
        bm = calloc(GS_MEM_WORDS, 4);
        bst = calloc(GS_MEM_WORDS, 1);
        bwr = calloc(GS_MEM_WORDS, 4);
        tcnt = calloc(GS_MEM_WORDS, 1);
        tlist = calloc(GS_MEM_WORDS, 4);
        if (!bm || !bst || !bwr || !tcnt || !tlist) { ff12_b1_on = 0; return 0; }
        atexit(b1_report);
        LOG("B1: records and checker on (check %lld+%lld%s, records %s%s)\n", ck_first, ck_n, ck_out ? "" : " [no report file]",
            rc_f ? "on" : "off", rc_vtx ? " with vertices" : "");
    }
    return ff12_b1_on;
}

/* ------------------------------------------------------------------ the B side's GS memory */
static int psm_bits(int psm)
{
    switch (psm) {
    case CT32: case Z32: return 32;
    case CT24: case Z24: return 24;
    case CT16: case CT16S: case Z16: case Z16S: return 16;
    case T8: case T8H: return 8;
    default: return 4;
    }
}
static int psm_known(int psm)
{
    return psm == CT32 || psm == Z32 || psm == CT24 || psm == Z24 || psm == CT16 || psm == Z16 || psm == CT16S ||
           psm == Z16S || psm == T8 || psm == T4 || psm == T8H || psm == T4HL || psm == T4HH;
}
/* pixels a 32-bit word holds; 0: a format that writes part of each word (never a whole word) */
static int word_pixels(int psm)
{
    switch (psm) {
    case CT32: case Z32: return 1;
    case CT16: case CT16S: case Z16: case Z16S: return 2;
    case T8: return 4;
    case T4: return 8;
    default: return 0;
    }
}
/* write a pixel (as ff12_gs.c's wr_pix, into bm); returns its 32-bit word */
static uint32_t bput(int psm, uint32_t bp, uint32_t bw, int x, int y, uint32_t v)
{
    uint16_t *h = (uint16_t *)bm;
    uint8_t *b = (uint8_t *)bm;
    uint32_t a;
    switch (psm) {
    case CT32: case Z32: a = gs_addr32(bp, bw, x, y); bm[a] = v; return a & 0xFFFFF;
    case CT24: case Z24: a = gs_addr32(bp, bw, x, y); bm[a] = (bm[a] & 0xFF000000u) | (v & 0xFFFFFFu); return a & 0xFFFFF;
    case CT16: case Z16: a = gs_addr16(bp, bw, x, y); h[a] = (uint16_t)v; return (a >> 1) & 0xFFFFF;
    case CT16S: case Z16S: a = gs_addr16s(bp, bw, x, y); h[a] = (uint16_t)v; return (a >> 1) & 0xFFFFF;
    case T8: a = gs_addr8(bp, bw, x, y); b[a] = (uint8_t)v; return (a >> 2) & 0xFFFFF;
    case T4: a = gs_addr4(bp, bw, x, y);
        b[a >> 1] = (uint8_t)((b[a >> 1] & (0xF0 >> ((a & 1) * 4))) | ((v & 15) << ((a & 1) * 4)));
        return (a >> 3) & 0xFFFFF;
    case T8H: a = gs_addr32(bp, bw, x, y); bm[a] = (bm[a] & 0x00FFFFFFu) | (v << 24); return a & 0xFFFFF;
    case T4HL: a = gs_addr32(bp, bw, x, y); bm[a] = (bm[a] & 0xF0FFFFFFu) | ((v & 15) << 24); return a & 0xFFFFF;
    case T4HH: a = gs_addr32(bp, bw, x, y); bm[a] = (bm[a] & 0x0FFFFFFFu) | ((v & 15) << 28); return a & 0xFFFFF;
    default: return ~0u;
    }
}
static uint32_t bget(int psm, uint32_t bp, uint32_t bw, int x, int y)
{
    const uint16_t *h = (const uint16_t *)bm;
    const uint8_t *b = (const uint8_t *)bm;
    switch (psm) {
    case CT32: case Z32: return bm[gs_addr32(bp, bw, x, y)];
    case CT24: case Z24: return bm[gs_addr32(bp, bw, x, y)] & 0xFFFFFFu;
    case CT16: case Z16: return h[gs_addr16(bp, bw, x, y)];
    case CT16S: case Z16S: return h[gs_addr16s(bp, bw, x, y)];
    case T8: return b[gs_addr8(bp, bw, x, y)];
    case T4: { uint32_t a = gs_addr4(bp, bw, x, y); return (b[a >> 1] >> ((a & 1) * 4)) & 15; }
    case T8H: return bm[gs_addr32(bp, bw, x, y)] >> 24;
    case T4HL: return (bm[gs_addr32(bp, bw, x, y)] >> 24) & 15;
    case T4HH: return bm[gs_addr32(bp, bw, x, y)] >> 28;
    default: return 0;
    }
}
/* the block of a texel (the same as bput's) */
static uint32_t blk_of(int psm, uint32_t bp, uint32_t bw, int x, int y)
{
    switch (psm) {
    case CT32: case Z32: case CT24: case Z24: case T8H: case T4HL: case T4HH: return (gs_addr32(bp, bw, x, y) >> 6) & 16383;
    case CT16: case Z16: return (gs_addr16(bp, bw, x, y) >> 7) & 16383;
    case CT16S: case Z16S: return (gs_addr16s(bp, bw, x, y) >> 7) & 16383;
    case T8: return (gs_addr8(bp, bw, x, y) >> 8) & 16383;
    case T4: return (gs_addr4(bp, bw, x, y) >> 9) & 16383;
    default: return ~0u;
    }
}
static void blk_dims(int psm, int *w, int *h)
{
    switch (psm) {
    case CT16: case CT16S: case Z16: case Z16S: *w = 16; *h = 8; break;
    case T8: *w = 16; *h = 16; break;
    case T4: *w = 32; *h = 16; break;
    default: *w = 8; *h = 8; break;
    }
}
static uint32_t ee_of(const uint8_t *p)
{
    if (!p || p < hle_ram || p >= hle_ram + HLE_RAM_SIZE) return 0xFFFFFFFFu;
    return (uint32_t)(p - hle_ram);
}

/* ------------------------------------------------------------------ the record stream (FF12_B1REC) */
static void rc_put(char type, const void *a, size_t na, const void *b, size_t nb, const void *c, size_t nc,
                   const void *d, size_t nd)
{
    uint8_t h[8] = {(uint8_t)type, 0, 0, 0};
    uint32_t sz = (uint32_t)(8 + na + nb + nc + nd);
    memcpy(h + 4, &sz, 4);
    fwrite(h, 1, 8, rc_f);
    if (na) fwrite(a, 1, na, rc_f);
    if (nb) fwrite(b, 1, nb, rc_f);
    if (nc) fwrite(c, 1, nc, rc_f);
    if (nd) fwrite(d, 1, nd, rc_f);
}
/* an upload / copy: kept here until a record names it ('U' / 'K' written then, once) */
#define UPN 65536
typedef struct {                                   /* the 'U' / 'K' event as written */
    uint32_t seq, ee, len, path;                   /* path 0: a local -> local copy */
    uint64_t bitbltbuf, trxpos, trxreg, hash;
} RcUp;
static RcUp upt[UPN];
static uint8_t up_written[UPN];
static void rc_up(uint32_t seq)
{
    if (!seq) return;
    uint32_t k = seq & (UPN - 1);
    if (upt[k].seq != seq || up_written[k]) return;
    up_written[k] = 1;
    rc_put(upt[k].path ? 'U' : 'K', &upt[k], sizeof upt[k], NULL, 0, NULL, 0, NULL, 0);
}
static uint64_t rc_last_frame = ~0ull;
static void rc_frame(void)
{
    if (hle_frame == rc_last_frame) return;
    rc_last_frame = hle_frame;
    uint64_t f = hle_frame;
    rc_put('F', &f, 8, NULL, 0, NULL, 0, NULL, 0);
}

/* ------------------------------------------------------------------ the register shadow and the GIF stream */
typedef struct {
    uint64_t prim, prmodecont, prmode, tex0[2], clamp[2], xyoffset[2], texclut, texa, scissor[2], alpha[2], colclamp,
             test[2], pabe, fba[2], frame[2], zbuf[2], bitbltbuf, trxpos, trxreg, trxdir;
} BRegs;
static BRegs br;
typedef struct { int active; uint32_t nloop, nreg, flg, regi, eop; uint64_t regs; } BGif;
static BGif bg[4];
static const uint8_t *b_src;                       /* the EE source of the IMAGE data being taken (NULL unknown) */
static uint32_t b_seq;                             /* uploads and copies, numbered */
static uint32_t b_gen;                             /* bumped when a block becomes something other than "drawn" */
static uint64_t cnt_up, cnt_up_bytes, cnt_copy, cnt_marks, cnt_clut;

/* the transfer in progress */
static struct {
    int on, psm, bits, x0, y0, w, h, x, y, nacc, path;
    uint32_t bp, bw, seq, ee;
    uint64_t acc, H, bb, pos, rg;
    size_t len, got;
} bt;
static int ntl;
static void trx_touch(uint32_t w)
{
    if (w >= GS_MEM_WORDS) return;
    if (!tcnt[w]) tlist[ntl++] = w;
    if (tcnt[w] < 255) tcnt[w]++;
}
static void trx_end(void)
{
    if (!bt.on) return;
    int full = word_pixels(bt.psm);
    for (int i = 0; i < ntl; i++) {
        uint32_t b = tlist[i];
        int whole = full && tcnt[b] >= full;
        bst[b] = (uint8_t)((whole || bst[b] == S_EE) ? S_EE : S_MIX);
        bwr[b] = bt.seq;
        tcnt[b] = 0;
    }
    ntl = 0;
    b_gen++;
    RcUp *u = &upt[bt.seq & (UPN - 1)];
    u->seq = bt.seq; u->ee = bt.ee; u->len = (uint32_t)bt.len; u->path = (uint32_t)bt.path;
    u->bitbltbuf = bt.bb; u->trxpos = bt.pos; u->trxreg = bt.rg; u->hash = bt.H;
    up_written[bt.seq & (UPN - 1)] = 0;
    cnt_up++;
    cnt_up_bytes += bt.len;
    bt.on = 0;
}
static void trx_data(const uint8_t *p, uint32_t n)
{
    if (!bt.on) return;
    int flip = 0;
    if (!bt.got) { bt.ee = ee_of(b_src); flip = fault(2); }
    for (uint32_t o = 0; o + 8 <= n; o += 8) {     /* the upload name: the texture pool's hash of its len bytes */
        size_t at = bt.got + o;
        if (at + 8 <= bt.len) bt.H = ff12_img_hash_words(bt.H, p + o, 1);
        else if (at < bt.len) bt.H = ff12_img_hash_tail(bt.H, p + o, bt.len - at);
    }
    bt.got += n;
    for (uint32_t i = 0; i < n && bt.y < bt.y0 + bt.h; i++) {
        bt.acc |= (uint64_t)p[i] << bt.nacc;
        bt.nacc += 8;
        while (bt.nacc >= bt.bits && bt.y < bt.y0 + bt.h) {
            uint32_t v = (uint32_t)(bt.acc & (bt.bits == 32 ? 0xFFFFFFFFull : ((1ull << bt.bits) - 1)));
            bt.acc >>= bt.bits;
            bt.nacc -= bt.bits;
            trx_touch(bput(bt.psm, bt.bp, bt.bw, bt.x, bt.y, v));
            if (++bt.x >= bt.x0 + bt.w) { bt.x = bt.x0; bt.y++; }
        }
    }
    if (flip) bput(bt.psm, bt.bp, bt.bw, bt.x0, bt.y0, bget(bt.psm, bt.bp, bt.bw, bt.x0, bt.y0) ^ 1u);   /* (self-test) */
    if (bt.y >= bt.y0 + bt.h) trx_end();
}
static void trx_start(int path)
{
    trx_end();                                     /* (one left unfinished: what it wrote counts) */
    uint32_t dir = (uint32_t)br.trxdir & 3;
    uint64_t bb = br.bitbltbuf, pos = br.trxpos, rg = br.trxreg;
    if (dir == 0) {
        bt.psm = (int)((bb >> 56) & 63);
        if (!psm_known(bt.psm)) return;
        bt.on = 1;
        bt.bits = psm_bits(bt.psm);
        bt.bp = (uint32_t)((bb >> 32) & 0x3FFF); bt.bw = (uint32_t)((bb >> 48) & 63);
        bt.x0 = bt.x = (int)((pos >> 32) & 2047); bt.y0 = bt.y = (int)((pos >> 48) & 2047);
        bt.w = (int)(rg & 4095); bt.h = (int)((rg >> 32) & 4095);
        bt.acc = 0; bt.nacc = 0;
        bt.seq = ++b_seq;
        bt.H = FF12_IMG_H0;
        bt.len = ((size_t)bt.w * (size_t)bt.h * (size_t)bt.bits + 7) / 8;
        bt.got = 0;
        bt.ee = 0xFFFFFFFFu;
        bt.path = path;
        bt.bb = bb; bt.pos = pos; bt.rg = rg;
        if (!bt.w || !bt.h) trx_end();
    } else if (dir == 2) {                         /* local -> local, at once (as the GS model does it) */
        int spsm = (int)((bb >> 24) & 63), dpsm = (int)((bb >> 56) & 63);
        if (!psm_known(spsm) || !psm_known(dpsm)) return;
        uint32_t sbp = (uint32_t)(bb & 0x3FFF), sbw = (uint32_t)((bb >> 16) & 63);
        uint32_t dbp = (uint32_t)((bb >> 32) & 0x3FFF), dbw = (uint32_t)((bb >> 48) & 63);
        int sx = (int)(pos & 2047), sy = (int)((pos >> 16) & 2047), dx = (int)((pos >> 32) & 2047), dy = (int)((pos >> 48) & 2047);
        int w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
        uint32_t seq = ++b_seq;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) trx_touch(bput(dpsm, dbp, dbw, dx + x, dy + y, bget(spsm, sbp, sbw, sx + x, sy + y)));
        for (int i = 0; i < ntl; i++) { bst[tlist[i]] = S_COPY; bwr[tlist[i]] = seq; tcnt[tlist[i]] = 0; }
        ntl = 0;
        b_gen++;
        RcUp *u = &upt[seq & (UPN - 1)];
        memset(u, 0, sizeof *u);
        u->seq = seq; u->ee = 0xFFFFFFFFu; u->bitbltbuf = bb; u->trxpos = pos; u->trxreg = rg;
        up_written[seq & (UPN - 1)] = 0;
        cnt_copy++;
    }
}

/* the CLUT buffer (as ff12_gs.c's clut_load: its CLD rule and layout) */
static uint32_t bcl[256], bcl_wr[256];
static uint8_t bcl16[256], bcl_st[256];
static uint32_t b_cbp = ~0u;
static void clut_load(uint64_t tex0)
{
    uint32_t cld = (uint32_t)(tex0 >> 61) & 7, cbp = (uint32_t)(tex0 >> 37) & 0x3FFF;
    int psm = (int)((tex0 >> 20) & 63), cpsm = (int)((tex0 >> 51) & 15), csm = (int)((tex0 >> 55) & 1);
    int csa = (int)((tex0 >> 56) & 31);
    if (cld == 0) return;
    if ((cld == 4 || cld == 5) && b_cbp == cbp) return;
    b_cbp = cbp;
    if (fault(3)) return;
    int n = (psm == T8 || psm == T8H) ? 256 : 16, base = n == 16 ? csa * 16 : 0;
    const uint16_t *h16 = (const uint16_t *)bm;
    for (int i = 0; i < n; i++) {
        int x, y;
        if (!csm) {
            if (n == 256) { int p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1); x = p & 15; y = p >> 4; }
            else { x = i & 7; y = i >> 3; }
        } else { x = (int)(br.texclut & 63) * 16 + i; y = (int)((br.texclut >> 12) & 1023); }
        uint32_t v, a, blk;
        if (cpsm == CT32 || cpsm == CT24) { a = gs_addr32(cbp, 1, x, y); v = bm[a]; blk = a & 0xFFFFF; }
        else {
            uint32_t cbw = csm ? (uint32_t)(br.texclut & 63) : 1;
            a = cpsm == CT16S ? gs_addr16s(cbp, cbw, x, y) : gs_addr16(cbp, cbw, x, y);
            v = 0x80000000u | (cpsm == CT16 || cpsm == CT16S ? h16[a] : 0u);
            blk = (a >> 1) & 0xFFFFF;
        }
        int e = (base + i) & 255;
        bcl[e] = v;
        bcl16[e] = !(cpsm == CT32 || cpsm == CT24);
        bcl_st[e] = bst[blk];
        bcl_wr[e] = bwr[blk];
    }
    cnt_clut++;
}

/* a drawing primitive: the pages of its target and depth buffer under its box (pixels, within the scissor) become
   "drawn", as ff12_gpu_flush marks the pages under a batch's box (the same box again with no status change since:
   nothing to do) */
static void mark_pages(uint32_t pbase, uint32_t fbw, int psm, int x0, int y0, int x1, int y1)
{
    int pw = 64, ph = (psm == CT16 || psm == CT16S || psm == Z16 || psm == Z16S) ? 64 : 32;
    if (!fbw) return;
    if (x1 > (int)fbw * 64 - 1) x1 = (int)fbw * 64 - 1;
    for (int py = y0 / ph; py <= y1 / ph; py++)
        for (int px = x0 / pw; px <= x1 / pw; px++) {
            uint32_t p = (pbase + (uint32_t)py * fbw + (uint32_t)px) & 511;
            memset(bst + p * 2048, S_DRAWN, 2048);
            memset(bwr + p * 2048, 0, 2048 * sizeof bwr[0]);
        }
    cnt_marks++;
}
static int cur_ctxt(void) { return (br.prmodecont & 1) ? (int)((br.prim >> 9) & 1) : (int)((br.prmode >> 9) & 1); }
static void drawn_box(int ctxt, int x0, int y0, int x1, int y1)
{
    uint64_t fr = br.frame[ctxt], zb = br.zbuf[ctxt], te = br.test[ctxt], sc = br.scissor[ctxt];
    int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
    if (x0 < sx0) x0 = sx0;
    if (y0 < sy0) y0 = sy0;
    if (x1 > sx1) x1 = sx1;
    if (y1 > sy1) y1 = sy1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 < x0 || y1 < y0) return;
    int pw = 64, fph = ((fr >> 24) & 63) == CT16 || ((fr >> 24) & 63) == CT16S ? 64 : 32;
    static uint64_t m_fr, m_zb, m_te;
    static int m_b[4] = {-1, -1, -1, -1};
    static uint32_t m_gen = ~0u;
    int b[4] = {x0 / pw, y0 / fph, x1 / pw, y1 / fph};
    if (m_gen == b_gen && fr == m_fr && zb == m_zb && te == m_te && !memcmp(b, m_b, sizeof b)) return;
    m_gen = b_gen; m_fr = fr; m_zb = zb; m_te = te; memcpy(m_b, b, sizeof b);
    /* the frame's pages only, whatever FBMSK says: what ff12_gpu_flush marks as the GPU's (depth stays on the GPU and
       GS memory never gets it) */
    mark_pages((uint32_t)(fr & 511), (uint32_t)((fr >> 16) & 63), (int)((fr >> 24) & 63), x0, y0, x1, y1);
}
/* the vertex queue of GIF primitives (window coordinates, 12.4, XYOFFSET not yet taken off) */
static int32_t vqx[3], vqy[3], vfx, vfy;
static int nvq;
static void vertex(uint64_t v, int draw)
{
    int32_t x = (int32_t)(v & 0xFFFF), y = (int32_t)((v >> 16) & 0xFFFF);
    int type = (int)(br.prim & 7), need = type == 0 ? 1 : type <= 2 || type == 6 ? 2 : type <= 5 ? 3 : 0;
    if (!nvq) { vfx = x; vfy = y; }
    vqx[0] = vqx[1]; vqy[0] = vqy[1]; vqx[1] = vqx[2]; vqy[1] = vqy[2]; vqx[2] = x; vqy[2] = y;
    if (nvq < 3) nvq++;
    if (!need || nvq < need) return;
    if (draw) {
        int32_t a = vqx[2], c = vqx[2], bb = vqy[2], d = vqy[2];
        for (int k = 3 - need; k < 3; k++) {
            if (vqx[k] < a) a = vqx[k];
            if (vqx[k] > c) c = vqx[k];
            if (vqy[k] < bb) bb = vqy[k];
            if (vqy[k] > d) d = vqy[k];
        }
        if (type == 5) {                           /* a fan: its centre too */
            if (vfx < a) a = vfx;
            if (vfx > c) c = vfx;
            if (vfy < bb) bb = vfy;
            if (vfy > d) d = vfy;
        }
        int ctxt = cur_ctxt();
        int32_t ox = (int32_t)(br.xyoffset[ctxt] & 0xFFFF), oy = (int32_t)((br.xyoffset[ctxt] >> 32) & 0xFFFF);
        drawn_box(ctxt, (a - ox) >> 4, (bb - oy) >> 4, (c - ox + 15) >> 4, (d - oy + 15) >> 4);
    }
    if (type == 0 || type == 1 || type == 3 || type == 6) nvq = 0;   /* a list: the next primitive starts afresh */
}

static void reg(int path, int r, uint64_t v)
{
    switch (r) {
    case 0x00: br.prim = v; nvq = 0; break;
    case 0x04: case 0x05: vertex(v, 1); break;     /* XYZF2 / XYZ2: a kick that draws */
    case 0x0c: case 0x0d: vertex(v, 0); break;     /* XYZF3 / XYZ3: a kick that does not */
    case 0x06: case 0x07: br.tex0[r - 6] = v + (fault(1) ? 1 : 0); clut_load(v); break;
    case 0x08: case 0x09: br.clamp[r - 8] = v; break;
    case 0x16: case 0x17: {
        uint64_t m = (63ull << 20) | (0x3FFFull << 37) | (15ull << 51) | (1ull << 55) | (31ull << 56) | (7ull << 61);
        br.tex0[r - 0x16] = (br.tex0[r - 0x16] & ~m) | (v & m);
        clut_load(br.tex0[r - 0x16]);
        break;
    }
    case 0x18: case 0x19: br.xyoffset[r - 0x18] = v; break;
    case 0x1a: br.prmodecont = v; break;
    case 0x1b: br.prmode = v; break;
    case 0x1c: br.texclut = v; break;
    case 0x3b: br.texa = v; break;
    case 0x40: case 0x41: br.scissor[r - 0x40] = v; break;
    case 0x42: case 0x43: br.alpha[r - 0x42] = v; break;
    case 0x46: br.colclamp = v; break;
    case 0x47: case 0x48: br.test[r - 0x47] = v; break;
    case 0x49: br.pabe = v; break;
    case 0x4a: case 0x4b: br.fba[r - 0x4a] = v; break;
    case 0x4c: case 0x4d: br.frame[r - 0x4c] = v; break;
    case 0x4e: case 0x4f: br.zbuf[r - 0x4e] = v; break;
    case 0x50: br.bitbltbuf = v; break;
    case 0x51: br.trxpos = v; break;
    case 0x52: br.trxreg = v; break;
    case 0x53: br.trxdir = v; trx_start(path); break;
    case 0x54: trx_data((const uint8_t *)&v, 8); break;   /* HWREG */
    default: break;
    }
}

static void qword(int path, const uint8_t *q)
{
    BGif *g = &bg[path];
    uint64_t lo, hi;
    memcpy(&lo, q, 8);
    memcpy(&hi, q + 8, 8);
    if (!g->active) {                              /* a GIFtag */
        g->nloop = (uint32_t)(lo & 0x7FFF);
        g->eop = (uint32_t)(lo >> 15) & 1;
        g->flg = (uint32_t)(lo >> 58) & 3;
        g->nreg = (uint32_t)(lo >> 60) & 15;
        if (!g->nreg) g->nreg = 16;
        g->regs = hi;
        g->regi = 0;
        if ((lo >> 46) & 1) reg(path, 0x00, (lo >> 47) & 0x7FF);
        g->active = g->nloop != 0;
        return;
    }
    if (g->flg == 0) {                             /* PACKED */
        int r = (int)((g->regs >> (4 * g->regi)) & 15);
        switch (r) {
        case 0x0: reg(path, 0x00, lo & 0x7FF); break;
        case 0x1: case 0x2: case 0x3: case 0xa: case 0xf: break;
        case 0x4: reg(path, (hi >> 47) & 1 ? 0x0c : 0x04, (lo & 0xFFFF) | ((lo >> 32) & 0xFFFF) << 16); break;
        case 0x5: reg(path, (hi >> 47) & 1 ? 0x0d : 0x05, (lo & 0xFFFF) | ((lo >> 32) & 0xFFFF) << 16); break;
        case 0xe: reg(path, (int)(hi & 0xFF), lo); break;
        default: reg(path, r, lo); break;
        }
        if (++g->regi == g->nreg) { g->regi = 0; if (--g->nloop == 0) g->active = 0; }
    } else if (g->flg == 1) {                      /* REGLIST */
        for (int k = 0; k < 2 && g->active; k++) {
            int r = (int)((g->regs >> (4 * g->regi)) & 15);
            if (r != 0xe && r != 0xf) reg(path, r, k ? hi : lo);
            if (++g->regi == g->nreg) { g->regi = 0; if (--g->nloop == 0) g->active = 0; }
        }
    } else {                                       /* IMAGE */
        trx_data(q, 16);
        if (--g->nloop == 0) g->active = 0;
    }
}

/* once per vblank (the first hook of a new frame): the window's vblanks, its end (the report) */
static void b1_frame(void)
{
    static uint64_t last = ~0ull;
    if (hle_frame == last) return;
    last = hle_frame;
    if (ck_win()) frames_seen++;
    if (ck_first >= 0 && (long long)hle_frame >= ck_first + ck_n) b1_report();
}

void ff12_b1_gif(int path, const uint8_t *d, uint32_t nq, const uint8_t *src)
{
    if (ff12_b1_on < 0 && !b1_init()) return;
    b1_frame();
    uint64_t t0 = ns_now();
    if (rc_win()) rc_frame();
    path &= 3;
    BGif *g = &bg[path];
    for (uint32_t i = 0; i < nq;) {
        if (g->active && g->flg >= 2) {
            uint32_t m = nq - i < g->nloop ? nq - i : g->nloop;
            b_src = src ? src + 16 * i : NULL;
            trx_data(d + 16 * i, 16 * m);
            g->nloop -= m;
            if (!g->nloop) g->active = 0;
            i += m;
            continue;
        }
        b_src = src ? src + 16 * i : NULL;
        qword(path, d + 16 * i);
        i++;
    }
    b_src = NULL;
    ns_side += ns_now() - t0;
}

/* PATH1 kicks that are not native records, by the program (image, entry) that kicked them */
typedef struct { uint64_t img; uint32_t entry; int kind; uint64_t kicks, loops; } P1;
static P1 p1t[64];
static int np1;
static P1 *p1_of(uint64_t img, uint32_t entry, int make)
{
    for (int i = 0; i < np1; i++) if (p1t[i].img == img && p1t[i].entry == entry) return &p1t[i];
    if (!make || np1 == 64) return NULL;
    memset(&p1t[np1], 0, sizeof p1t[np1]);
    p1t[np1].img = img; p1t[np1].entry = entry;
    return &p1t[np1++];
}
void ff12_b1_path1(const uint8_t *vu1mem, uint32_t qw)
{
    if (ff12_b1_on < 0 && !b1_init()) return;
    b1_frame();
    uint64_t t0 = ns_now();
    BGif *g = &bg[1];
    g->active = 0;
    uint64_t loops = 0;
    for (int guard = 0; guard < 1024; guard++) {
        const uint8_t *q = vu1mem + 16 * (qw & 0x3FF);
        int was_tag = !g->active;
        if (was_tag) {
            uint64_t lo;
            memcpy(&lo, q, 8);
            if (((lo >> 58) & 3) == 0 && ((lo >> 46) & 1)) loops += lo & 0x7FFF;
        }
        qword(1, q);
        qw++;
        if (was_tag && !g->active && g->eop) break;
        if (!was_tag && !g->active && g->eop) break;
    }
    if (ck_win()) {
        P1 *p = p1_of(ff12_cur_prog, ff12_cur_entry, 1);
        if (p) { p->kicks++; p->loops += loops; }
    }
    ns_side += ns_now() - t0;
}

/* ------------------------------------------------------------------ the batch key (as ff12_gpu.c's key_of / key_norm) */
enum { F_FRAME, F_ZBUF, F_TEST, F_ALPHA, F_SCISSOR, F_FBA, F_PABE, F_COLCLAMP, F_TEX0, F_CLAMP, F_TEXA, F_PRIM, F_XYOFS,
       F_CTXT, F_N };
static const char *const f_name[F_N] = {"FRAME", "ZBUF", "TEST", "ALPHA", "SCISSOR", "FBA", "PABE", "COLCLAMP", "TEX0",
                                        "CLAMP", "TEXA", "PRIM bits", "XYOFFSET", "context"};
#define KEYOF(K, R, PRIM) do {                                                                                       \
        uint64_t p_ = (PRIM);                                                                                        \
        int c_ = ((R).prmodecont & 1) ? (int)((p_ >> 9) & 1) : (int)(((R).prmode >> 9) & 1);                         \
        uint32_t a_ = ((R).prmodecont & 1) ? (uint32_t)p_ : (((uint32_t)(R).prmode & ~7u) | ((uint32_t)p_ & 7));     \
        memset((K), 0, sizeof(uint64_t) * F_N);                                                                     \
        (K)[F_FRAME] = (R).frame[c_]; (K)[F_ZBUF] = (R).zbuf[c_]; (K)[F_TEST] = (R).test[c_];                       \
        (K)[F_ALPHA] = (R).alpha[c_]; (K)[F_SCISSOR] = (R).scissor[c_]; (K)[F_FBA] = (R).fba[c_];                   \
        (K)[F_PABE] = (R).pabe; (K)[F_COLCLAMP] = (R).colclamp; (K)[F_PRIM] = a_ & (16 | 64 | 256);                 \
        if (a_ & 16) { (K)[F_TEX0] = (R).tex0[c_]; (K)[F_CLAMP] = (R).clamp[c_]; (K)[F_TEXA] = (R).texa; }         \
        (K)[F_XYOFS] = (R).xyoffset[c_] & 0x0000FFFF0000FFFFull; (K)[F_CTXT] = (uint64_t)c_;                        \
    } while (0)
static void key_norm(uint64_t *k)
{
    k[F_FBA] &= 1;
    k[F_PABE] = k[F_COLCLAMP] = 0;
    if (!(k[F_TEST] & (1ull << 14))) k[F_TEST] &= ~(1ull << 15);
    if (!(k[F_TEST] & 1)) k[F_TEST] &= ~0x3FFEull;
    if (!(k[F_PRIM] & 64)) k[F_ALPHA] = 0;
    else if (((k[F_ALPHA] >> 4) & 3) != 2) k[F_ALPHA] &= 0xFFull;
    if (!(k[F_PRIM] & 16)) { k[F_PRIM] &= ~256ull; return; }
    int psm = (int)((k[F_TEX0] >> 20) & 63);
    int pal = psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH, p4 = pal && psm != T8 && psm != T8H;
    k[F_TEX0] &= 0x1FFFFFFFFFull | (p4 ? 31ull << 56 : 0);
    if (psm == CT32) k[F_TEXA] = 0;
    if ((k[F_CLAMP] & 3) < 2) k[F_CLAMP] &= ~(0xFFFFFull << 4);
    if (((k[F_CLAMP] >> 2) & 3) < 2) k[F_CLAMP] &= ~(0xFFFFFull << 24);
}

/* ------------------------------------------------------------------ the checker's accounting */
enum {                                             /* reasons (a record may have several) */
    R_STATE,                                       /* mismatch: a key field differs (as normalised) */
    R_TEX_EE,                                      /* mismatch: texture blocks the B side has from uploads differ */
    R_TEX_RTGS,                                    /* mismatch: the GS model sampled a render target, B side: uploads */
    R_CLUT_EE,                                     /* mismatch: CLUT entries from uploads differ */
    R_PAL2,                                        /* mismatch: the GS model took CLUT entries from a target, B: uploads */
    R_TEX_DRAWN,                                   /* GS-dependent: texture blocks drawn (render-target content) */
    R_TEX_COPY,                                    /* GS-dependent: texture blocks written by local copies (equal) */
    R_TEX_COPYD,                                   /* GS-dependent: ... copies, and their content differs */
    R_TEX_MIX,                                     /* GS-dependent: blocks an upload wrote in part over other content */
    R_TEX_NONE,                                    /* GS-dependent: blocks no transfer wrote (B side) */
    R_CLUT_DEP,                                    /* GS-dependent: CLUT entries from drawn / copied / unwritten blocks */
    R_CLUT_GPU,                                    /* GS-dependent: --gpureint holds the entries on the GPU */
    R_NOFLUSH,                                     /* info: no batch of the GS model took the record */
    R_RUNS,                                        /* info: drawn in a two-pass batch with runs */
    R_RAWONLY,                                     /* info: the raw key differs, the normalised one does not */
    R_TEXBIG,                                      /* info: the texture rectangle was not checked whole (> 4096 blocks) */
    R_CLUT_DEPEQ,                                  /* info: CLUT from GS-made blocks, yet its entries equal the GS model's */
    R_N
};
static const char *const r_name[R_N] = {
    "state differs", "EE texture content differs", "GS sampled a target, B: uploads", "EE CLUT content differs",
    "GS CLUT from a target, B: uploads", "texture: drawn blocks (render target)", "texture: copied blocks (equal)",
    "texture: copied blocks (differ)", "texture: blocks mixed (upload over other content)", "texture: blocks never written",
    "CLUT from GS-made blocks", "CLUT entries on the GPU (--gpureint)", "no flush of the GS model took it",
    "two-pass batch with runs", "raw key differs only", "texture rectangle too large to check whole",
    "(CLUT from GS-made blocks: entries equal)"};
#define MISMATCH ((1u << R_STATE) | (1u << R_TEX_EE) | (1u << R_TEX_RTGS) | (1u << R_CLUT_EE) | (1u << R_PAL2))
#define GSDEP ((1u << R_TEX_DRAWN) | (1u << R_TEX_COPY) | (1u << R_TEX_COPYD) | (1u << R_TEX_MIX) | (1u << R_TEX_NONE) | \
               (1u << R_CLUT_DEP) | (1u << R_CLUT_GPU))
enum { C_EXACT, C_DEP, C_MISS, C_N };
static const char *const c_name[C_N] = {"exact (records + EE sources)", "GS-dependent texture / CLUT", "mismatch"};
typedef struct { uint64_t n, tris, frags; } Acc;
static Acc a_all, a_class[C_N], a_kind[K_N][C_N], a_reason[R_N], a_field[F_N], a_rawf[F_N], a_untex, a_behind;
typedef struct { uint32_t fbp; Acc c[C_N]; } TgAcc;
static TgAcc a_tgt[16];
static int ntgt;
static void acc_add(Acc *a, uint64_t tris, uint64_t frags) { a->n++; a->tris += tris; a->frags += frags; }

/* a record waiting for the flush of the batch that holds it */
typedef struct {
    uint64_t seq, frame, img, prim, frags, tris, behind;
    uint32_t entry, reasons, fields, rawf, fbp;
    int kind;
    uint64_t kb[F_N], kg[F_N];                     /* the keys (normalised) */
    int tx0, ty0, tx1, ty1, nblk, nbad, st[5];     /* texture rectangle, blocks, EE blocks that differ, by status */
    uint32_t bad_blk, bad_wr;
    int clut_n, clut_bad, clut_first, clst[5];
    uint64_t tex0raw;
    uint32_t clut_bv, clut_gv;
    int gs_rt, gs_pal, gs_pass2, gs_nrun;
} Chk;
#define PEND 16384
static Chk pend[PEND], cur;
static int npend, cur_on;
static uint64_t rec_seq;

typedef struct { Chk c[64]; int n; } Ex;
static Ex ex[R_N];

static void finish(Chk *c)
{
    uint32_t r = c->reasons;
    if (c->gs_rt && !(r & ((1u << R_TEX_DRAWN) | (1u << R_TEX_COPY) | (1u << R_TEX_COPYD) | (1u << R_TEX_MIX) |
                           (1u << R_TEX_NONE))) && (c->kb[F_PRIM] & 16))
        r |= 1u << R_TEX_RTGS;
    if (c->gs_pal == 2 && !(r & ((1u << R_CLUT_DEP) | (1u << R_CLUT_GPU)))) r |= 1u << R_PAL2;
    if (c->gs_nrun) r |= 1u << R_RUNS;
    c->reasons = r;
    int cl = (r & MISMATCH) ? C_MISS : (r & GSDEP) ? C_DEP : C_EXACT;
    acc_add(&a_all, c->tris, c->frags);
    acc_add(&a_class[cl], c->tris, c->frags);
    acc_add(&a_kind[c->kind][cl], c->tris, c->frags);
    if (!(c->kb[F_PRIM] & 16)) acc_add(&a_untex, c->tris, c->frags);
    if (c->behind) { a_behind.n++; a_behind.tris += c->behind; }
    int t = 0;
    while (t < ntgt && a_tgt[t].fbp != c->fbp) t++;
    if (t == ntgt && ntgt < 16) { a_tgt[ntgt].fbp = c->fbp; memset(a_tgt[ntgt].c, 0, sizeof a_tgt[ntgt].c); ntgt++; }
    if (t < ntgt) acc_add(&a_tgt[t].c[cl], c->tris, c->frags);
    for (int k = 0; k < R_N; k++)
        if (r & (1u << k)) {
            acc_add(&a_reason[k], c->tris, c->frags);
            if (ex[k].n < ex_max && ex[k].n < 64) ex[k].c[ex[k].n++] = *c;
        }
    for (int f = 0; f < F_N; f++) {
        if (c->fields & (1u << f)) acc_add(&a_field[f], c->tris, c->frags);
        if (c->rawf & (1u << f)) acc_add(&a_rawf[f], c->tris, c->frags);
    }
}
void ff12_b1_flush(int native, int tex_rt, int palon, int pass2, int nrun, int onepass)
{
    (void)native; (void)onepass;
    if (ff12_b1_on <= 0 || !npend) return;
    uint64_t t0 = ns_now();
    for (int i = 0; i < npend; i++) {
        pend[i].gs_rt = tex_rt; pend[i].gs_pal = palon; pend[i].gs_pass2 = pass2; pend[i].gs_nrun = nrun;
        finish(&pend[i]);
    }
    npend = 0;
    ns_check += ns_now() - t0;
}

/* fragments: pixel centres the record's triangles cover within the scissor (overdraw counted), as the native vertex
   shaders place them; triangles with a vertex at w <= 0 (the GPU clips them) are counted in *behind */
static uint64_t tri_frags(const float p[3][4], int sx0, int sy0, int sx1, int sy1, float ox, float oy)
{
    float X[3], Y[3];
    for (int i = 0; i < 3; i++) {
        X[i] = p[i][0] / p[i][3] + (0.5f - 1.0f / 64.0f) - ox;
        Y[i] = p[i][1] / p[i][3] + (0.5f - 1.0f / 64.0f) - oy;
    }
    float area = (X[1] - X[0]) * (Y[2] - Y[0]) - (Y[1] - Y[0]) * (X[2] - X[0]);
    if (area == 0.0f || !isfinite(area)) return 0;
    float s = area > 0 ? 1.0f : -1.0f;
    float fx0 = fminf(X[0], fminf(X[1], X[2])), fx1 = fmaxf(X[0], fmaxf(X[1], X[2]));
    float fy0 = fminf(Y[0], fminf(Y[1], Y[2])), fy1 = fmaxf(Y[0], fmaxf(Y[1], Y[2]));
    if (!(fx1 >= (float)sx0 && fx0 <= (float)sx1 + 1.0f && fy1 >= (float)sy0 && fy0 <= (float)sy1 + 1.0f)) return 0;
    int x0 = (int)floorf(fx0 - 0.5f), x1 = (int)ceilf(fx1 - 0.5f), y0 = (int)floorf(fy0 - 0.5f), y1 = (int)ceilf(fy1 - 0.5f);
    if (x0 < sx0) x0 = sx0;
    if (y0 < sy0) y0 = sy0;
    if (x1 > sx1) x1 = sx1;
    if (y1 > sy1) y1 = sy1;
    uint64_t n = 0;
    for (int y = y0; y <= y1; y++) {
        float py = (float)y + 0.5f;
        for (int x = x0; x <= x1; x++) {
            float px = (float)x + 0.5f;
            float e0 = ((X[1] - X[0]) * (py - Y[0]) - (Y[1] - Y[0]) * (px - X[0])) * s;
            float e1 = ((X[2] - X[1]) * (py - Y[1]) - (Y[2] - Y[1]) * (px - X[1])) * s;
            float e2 = ((X[0] - X[2]) * (py - Y[2]) - (Y[0] - Y[2]) * (px - X[2])) * s;
            n += e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f;
        }
    }
    return n;
}
static void xf4(const float *m, float x, float y, float z, float w, float o[4])
{
    for (int q = 0; q < 4; q++) o[q] = m[q] * x + m[4 + q] * y + m[8 + q] * z + m[12 + q] * w;
}

/* the texels a record samples (as ff12_gpu_flush's tfr_* for a native batch): [x0, x1) x [y0, y1) */
static void tex_rect(int vs2, const void *u, const void *v, int nv, uint64_t tex0, uint64_t clamp, int *rx0, int *ry0,
                     int *rx1, int *ry1)
{
    int tw = 1 << ((tex0 >> 26) & 15), th = 1 << ((tex0 >> 30) & 15);
    float ftw = (float)tw, fth = (float)th, es0 = 1e30f, es1 = -1e30f, et0 = 1e30f, et1 = -1e30f;
    for (int i = 0; i < nv; i++) {
        float s, t;
        if (vs2) { const VtxN2 *w = (const VtxN2 *)v + i; s = w->s; t = w->t; }
        else {
            const VtxN *w = (const VtxN *)v + i;
            const BeNative *un = (const BeNative *)u;
            float q = w->q != 0.0f ? w->q : 1.0f;
            s = (w->s + un->par[1]) / q; t = (w->t + un->par[2]) / q;
        }
        if (s < es0) es0 = s;
        if (s > es1) es1 = s;
        if (t < et0) et0 = t;
        if (t > et1) et1 = t;
    }
    int wms = (int)(clamp & 3), wmt = (int)((clamp >> 2) & 3);
    float smin = 0, smax = 0, tmin = 0, tmax = 0;
    if (es1 >= es0) {
        smin = es0 * ftw < 0.0f ? es0 * ftw : 0.0f; smax = es1 * ftw;
        tmin = et0 * fth < 0.0f ? et0 * fth : 0.0f; tmax = et1 * fth;
    }
    int cols = (wms == 1 || (wms == 0 && smin >= 0.0f && smax <= ftw)) ? (int)ceilf(smax) : 0;
    int rows = (wmt == 1 || (wmt == 0 && tmin >= 0.0f && tmax <= fth)) ? (int)ceilf(tmax) : 0;
    if (wms == 2) cols = (int)((clamp >> 14) & 1023) + 1;
    if (wmt == 2) rows = (int)((clamp >> 34) & 1023) + 1;
    int c0 = wms == 2 ? (int)((clamp >> 4) & 1023) : smin > 0.0f ? (int)floorf(smin) : 0;
    int r0 = wmt == 2 ? (int)((clamp >> 24) & 1023) : tmin > 0.0f ? (int)floorf(tmin) : 0;
    if (cols <= 0 || c0 >= cols) c0 = 0;
    if (rows <= 0 || r0 >= rows) r0 = 0;
    if (tw > 1024) tw = 1024;
    if (th > 1024) th = 1024;
    *rx0 = c0; *ry0 = r0;
    *rx1 = cols > 0 && cols < tw ? cols : tw;
    *ry1 = rows > 0 && rows < th ? rows : th;
    if (*rx0 >= *rx1) *rx0 = 0;
    if (*ry0 >= *ry1) *ry0 = 0;
}

/* the texture: the blocks of the rectangle by status; those from uploads / copies compared with GS memory's; the
   distinct uploads (up to 8) that wrote them into *ups */
static void tex_check(Chk *c, uint64_t tex0, uint32_t *ups, int *nups)
{
    uint32_t tbp = (uint32_t)(tex0 & 0x3FFF), tbw = (uint32_t)((tex0 >> 14) & 63);
    int psm = (int)((tex0 >> 20) & 63), bw, bh;
    *nups = 0;
    if (!psm_known(psm)) return;
    blk_dims(psm, &bw, &bh);
    uint32_t mask = psm == CT24 ? 0x00FFFFFFu : psm == T8H ? 0xFF000000u : psm == T4HL ? 0x0F000000u
                  : psm == T4HH ? 0xF0000000u : 0xFFFFFFFFu;
    int x0 = c->tx0 & ~(bw - 1), y0 = c->ty0 & ~(bh - 1);
    int nb = ((c->tx1 - x0 + bw - 1) / bw) * ((c->ty1 - y0 + bh - 1) / bh);
    if (nb > 4096) { c->reasons |= 1u << R_TEXBIG; return; }
    gs_mem_need(tbp, tbw, psm, c->tx0, c->ty0, c->tx1 - c->tx0, c->ty1 - c->ty0);
    static uint32_t seen[16384], seen_gen;
    if (++seen_gen == 0) { memset(seen, 0, sizeof seen); seen_gen = 1; }
    for (int y = y0; y < c->ty1; y += bh)
        for (int x = x0; x < c->tx1; x += bw) {
            uint32_t b = blk_of(psm, tbp, tbw, x, y);
            if (b > 16383 || seen[b] == seen_gen) continue;
            seen[b] = seen_gen;
            c->nblk++;
            int cnt[5] = {0, 0, 0, 0, 0};
            const uint8_t *ws = bst + 64 * b;
            for (int k = 0; k < 64; k++) cnt[ws[k] < 5 ? ws[k] : 0]++;
            int s = cnt[S_EE] == 64 ? S_EE : cnt[S_DRAWN] ? S_DRAWN : cnt[S_COPY] ? S_COPY : cnt[S_MIX] ? S_MIX
                  : cnt[S_EE] ? S_EE : S_NONE;  /* (upload words beside never-written ones: the upload's) */
            if (s == S_EE && cnt[S_EE] < 64 && cnt[S_NONE] + cnt[S_EE] < 64) s = S_MIX;
            c->st[s]++;
            if (s == S_EE || s == S_COPY) {
                const uint32_t *pb = bm + 64 * b, *pg = gs_mem + 64 * b;
                int bad = 0;
                if (mask == 0xFFFFFFFFu) bad = memcmp(pb, pg, 256) != 0;
                else for (int k = 0; k < 64 && !bad; k++) bad = ((pb[k] ^ pg[k]) & mask) != 0;
                if (bad && s == S_EE) { if (!c->nbad++) { c->bad_blk = b; c->bad_wr = bwr[64 * b]; } }
                if (bad && s == S_COPY) c->reasons |= 1u << R_TEX_COPYD;
            }
            for (int k = 0; s == S_EE && k < 64 && *nups < 8; k++) {
                uint32_t w = bwr[64 * b + k];
                if (!w || (k && w == bwr[64 * b + k - 1])) continue;
                int j = 0;
                while (j < *nups && ups[j] != w) j++;
                if (j == *nups) ups[(*nups)++] = w;
            }
        }
    if (c->nbad) c->reasons |= 1u << R_TEX_EE;
    if (c->st[S_DRAWN]) c->reasons |= 1u << R_TEX_DRAWN;
    if (c->st[S_COPY] && !(c->reasons & (1u << R_TEX_COPYD))) c->reasons |= 1u << R_TEX_COPY;
    if (c->st[S_MIX]) c->reasons |= 1u << R_TEX_MIX;
    if (c->st[S_NONE]) c->reasons |= 1u << R_TEX_NONE;
}

static void clut_check(Chk *c, uint64_t tex0)
{
    int psm = (int)((tex0 >> 20) & 63);
    if (!(psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH)) return;
    int n = (psm == T8 || psm == T8H) ? 256 : 16, base = n == 16 ? (int)((tex0 >> 56) & 31) * 16 : 0;
    int dep = 0, gpu = 0;
    c->clut_n = n;
    for (int i = 0; i < n; i++) {
        int e = (base + i) & 255;
        if (bcl_st[e] != S_EE) dep = 1;
        c->clst[bcl_st[e] < 5 ? bcl_st[e] : 0]++;
        if (ff12_gpu_clut_gpu(e)) gpu = 1;
        if (bcl[e] != gs_clut[e] || bcl16[e] != gs_clut16[e]) {
            if (!c->clut_bad++) { c->clut_first = e; c->clut_bv = bcl[e]; c->clut_gv = gs_clut[e]; }
        }
    }
    if (gpu) c->reasons |= 1u << R_CLUT_GPU;
    else if (dep) c->reasons |= (1u << R_CLUT_DEP) | (c->clut_bad ? 0u : 1u << R_CLUT_DEPEQ);
    else if (c->clut_bad) c->reasons |= 1u << R_CLUT_EE;
}

/* ------------------------------------------------------------------ a native draw call */
static int kind_now(int vs2)
{
    if (vs2) return K_M2;
    if (ff12_cur_entry == 0x118) return K_M1;
    if (ff12_cur_entry == 0x6e8 || ff12_cur_entry == 0x6c0) return K_SH;
    return K_M2V1;
}
void ff12_b1_native(int vs2, uint64_t prim, const void *u, const void *v, int nv, const uint16_t *idx, int ni)
{
    if (ff12_b1_on < 0 && !b1_init()) return;
    b1_frame();
    uint64_t t0 = ns_now();
    br.prim = prim;                                /* (gs_native_vs* write PRIM first) */
    int kind = kind_now(vs2), type = (int)(prim & 7);
    int ntri = vs2 ? ni / 3 : type == 3 ? nv / 3 : nv - 2;
    if (ntri < 0) ntri = 0;
    int ctxt = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1);
    uint32_t attr = (br.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)br.prmode & ~7u) | (uint32_t)type);
    rec_seq++;
    int chk = ck_win(), rec = rc_win();
    Chk c;
    uint32_t ups[8];
    int nups = 0;
    memset(&c, 0, sizeof c);
    c.seq = rec_seq; c.frame = hle_frame; c.img = ff12_cur_prog; c.entry = ff12_cur_entry; c.prim = prim; c.kind = kind;
    c.tris = (uint64_t)ntri;
    c.fbp = (uint32_t)(br.frame[ctxt] & 511);
    c.tex0raw = br.tex0[ctxt];
    uint64_t kb[F_N];
    KEYOF(kb, br, prim);
    if (chk || rec) {
        uint64_t t1 = ns_now();
        ns_side += t1 - t0;
        t0 = t1;
        uint64_t kg[F_N], kbr[F_N];
        memcpy(kbr, kb, sizeof kb);
        KEYOF(kg, gs_regs, prim);
        for (int f = 0; f < F_N; f++) if (kbr[f] != kg[f]) c.rawf |= 1u << f;
        key_norm(kb); key_norm(kg);
        for (int f = 0; f < F_N; f++) if (kb[f] != kg[f]) c.fields |= 1u << f;
        memcpy(c.kb, kb, sizeof kb); memcpy(c.kg, kg, sizeof kg);
        if (c.fields) c.reasons |= 1u << R_STATE;
        else if (c.rawf) c.reasons |= 1u << R_RAWONLY;
        if (attr & 16) {
            tex_rect(vs2, u, v, nv, br.tex0[ctxt], br.clamp[ctxt], &c.tx0, &c.ty0, &c.tx1, &c.ty1);
            tex_check(&c, br.tex0[ctxt], ups, &nups);
            clut_check(&c, br.tex0[ctxt]);
        }
        /* fragments */
        uint64_t sc = br.scissor[ctxt];
        int sx0 = (int)(sc & 2047), sx1 = (int)((sc >> 16) & 2047), sy0 = (int)((sc >> 32) & 2047), sy1 = (int)((sc >> 48) & 2047);
        float ox = (float)(br.xyoffset[ctxt] & 0xFFFF) / 16.0f, oy = (float)((br.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
        for (int t = 0; t < ntri; t++) {
            int i0, i1, i2;
            if (vs2) { i0 = idx[3 * t]; i1 = idx[3 * t + 1]; i2 = idx[3 * t + 2]; }
            else if (type == 3) { i0 = 3 * t; i1 = 3 * t + 1; i2 = 3 * t + 2; }
            else if (type == 5) { i0 = 0; i1 = t + 1; i2 = t + 2; }
            else { i0 = t; i1 = t + 1; i2 = t + 2; }
            float p[3][4];
            const int ii[3] = {i0, i1, i2};
            int beh = 0;
            for (int k = 0; k < 3; k++) {
                if (vs2) {
                    const VtxN2 *w = (const VtxN2 *)v + ii[k];
                    xf4(((const BeNative2 *)u)->m, w->x, w->y, w->z, 1.0f, p[k]);
                } else {
                    const VtxN *w = (const VtxN *)v + ii[k];
                    xf4(((const BeNative *)u)->m, w->x, w->y, w->z, w->w, p[k]);
                }
                if (!(p[k][3] > 0.0f)) beh = 1;
            }
            if (beh) { c.behind++; continue; }
            c.frags += tri_frags(p, sx0, sy0, sx1, sy1, ox, oy);
        }
        ns_check += ns_now() - t0;
        t0 = ns_now();
    }
    if (rec) {                                     /* the 'D' record */
        rc_frame();
        for (int k = 0; k < nups; k++) rc_up(ups[k]);
        int pal = 0;
        if (attr & 16) {
            int psm = (int)((br.tex0[ctxt] >> 20) & 63);
            pal = psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH;
        }
        uint32_t cups[2] = {0, 0};
        int ncu = 0;
        if (pal) {
            int n = ((br.tex0[ctxt] >> 20) & 63) == T8 || ((br.tex0[ctxt] >> 20) & 63) == T8H ? 256 : 16;
            int base = n == 16 ? (int)((br.tex0[ctxt] >> 56) & 31) * 16 : 0;
            for (int i = 0; i < n && ncu < 2; i++) {
                uint32_t w = bcl_wr[(base + i) & 255];
                if (w && (!ncu || cups[0] != w)) { cups[ncu++] = w; rc_up(w); }
            }
        }
        struct {
            uint64_t seq, frame, img, prim;
            uint32_t entry, kind, ctxt, nv, ni, tris;
            uint32_t tex_rect[4], nblk, st[5], ntex, tex_up[8], nclut, clut_up[2], bser, oser;   /* (152 bytes to regs: no implicit padding) */
            uint64_t regs[16];                     /* FRAME ZBUF TEST ALPHA SCISSOR FBA PABE COLCLAMP TEX0 CLAMP TEXA TEXCLUT
                                                      XYOFFSET PRMODECONT PRMODE (the call's context) */
            uint64_t h_u, h_v, h_i;
            uint32_t chk_reasons, chk_fields;
            uint64_t frags;
        } d;
        memset(&d, 0, sizeof d);
        d.seq = rec_seq; d.frame = hle_frame; d.img = ff12_cur_prog; d.prim = prim;
        d.entry = ff12_cur_entry; d.kind = (uint32_t)kind; d.ctxt = (uint32_t)ctxt; d.nv = (uint32_t)nv;
        d.ni = (uint32_t)(vs2 ? ni : 0); d.tris = (uint32_t)ntri;
        d.tex_rect[0] = (uint32_t)c.tx0; d.tex_rect[1] = (uint32_t)c.ty0; d.tex_rect[2] = (uint32_t)c.tx1; d.tex_rect[3] = (uint32_t)c.ty1;
        d.nblk = (uint32_t)c.nblk;
        for (int k = 0; k < 5; k++) d.st[k] = (uint32_t)c.st[k];
        d.ntex = (uint32_t)nups;
        memcpy(d.tex_up, ups, sizeof(uint32_t) * (size_t)nups);
        d.nclut = (uint32_t)ncu; d.clut_up[0] = cups[0]; d.clut_up[1] = cups[1];
        d.bser = ff12_cobs_bser(); d.oser = ff12_cobs_oser();   /* (FF12_COBS: the builders open now, else 0) */
        const uint64_t rg[16] = {br.frame[ctxt], br.zbuf[ctxt], br.test[ctxt], br.alpha[ctxt], br.scissor[ctxt], br.fba[ctxt],
                                 br.pabe, br.colclamp, br.tex0[ctxt], br.clamp[ctxt], br.texa, br.texclut,
                                 br.xyoffset[ctxt], br.prmodecont, br.prmode, 0};
        memcpy(d.regs, rg, sizeof rg);
        size_t us = vs2 ? sizeof(BeNative2) : sizeof(BeNative), vsz = (size_t)nv * (vs2 ? sizeof(VtxN2) : sizeof(VtxN));
        size_t isz = vs2 ? (size_t)ni * 2 : 0;
        d.h_u = ff12_img_hash(u, us); d.h_v = ff12_img_hash(v, vsz); d.h_i = isz ? ff12_img_hash((const uint8_t *)idx, isz) : 0;
        d.chk_reasons = chk ? c.reasons : 0; d.chk_fields = c.fields; d.frags = c.frags;
        if (rc_vtx) rc_put('D', &d, sizeof d, u, us, v, vsz, idx, isz);
        else rc_put('D', &d, sizeof d, NULL, 0, NULL, 0, NULL, 0);
    }
    if (chk) {
        cur = c;
        cur_on = ntri > 0;
        if (!cur_on) finish(&c);
    }
    {   /* its pages drawn: the box of its vertices as the vertex shader places them (a vertex at w <= 0: the scissor) */
        float bx0 = 1e30f, by0 = 1e30f, bx1 = -1e30f, by1 = -1e30f;
        int all = 0;
        for (int i = 0; i < nv && !all; i++) {
            float p[4];
            if (vs2) { const VtxN2 *w = (const VtxN2 *)v + i; xf4(((const BeNative2 *)u)->m, w->x, w->y, w->z, 1.0f, p); }
            else { const VtxN *w = (const VtxN *)v + i; xf4(((const BeNative *)u)->m, w->x, w->y, w->z, w->w, p); }
            if (!(p[3] > 0.0f)) { all = 1; break; }
            float x = p[0] / p[3], y = p[1] / p[3];
            if (x < bx0) bx0 = x;
            if (x > bx1) bx1 = x;
            if (y < by0) by0 = y;
            if (y > by1) by1 = y;
        }
        float ox = (float)(br.xyoffset[ctxt] & 0xFFFF) / 16.0f, oy = (float)((br.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
        if (all || !(bx1 >= bx0)) drawn_box(ctxt, 0, 0, 4095, 4095);
        else if (bx0 - ox < 4096.0f && by0 - oy < 4096.0f && bx1 - ox > -1.0f && by1 - oy > -1.0f)
            drawn_box(ctxt, (int)floorf(fmaxf(bx0 - ox, 0.0f)), (int)floorf(fmaxf(by0 - oy, 0.0f)),
                      (int)ceilf(fminf(bx1 - ox, 4095.0f)), (int)ceilf(fminf(by1 - oy, 4095.0f)));
    }
    ns_side += ns_now() - t0;
}
void ff12_b1_native_done(void)
{
    if (ff12_b1_on <= 0 || !cur_on) return;
    cur_on = 0;
    if (npend == PEND) { cur.reasons |= 1u << R_NOFLUSH; finish(&cur); return; }
    pend[npend++] = cur;
}

/* ------------------------------------------------------------------ the report */
static void outf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void outf(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    LOG("B1CHECK %s", buf);
    if (ck_out) fputs(buf, ck_out);
}
static double pc(uint64_t a, uint64_t b) { return b ? 100.0 * (double)a / (double)b : 0.0; }
static void acc_line(const char *name, const Acc *a, const Acc *all)
{
    outf("  %-46s %8llu %6.2f%% %9llu %6.2f%% %11llu %6.2f%%\n", name, (unsigned long long)a->n, pc(a->n, all->n),
         (unsigned long long)a->tris, pc(a->tris, all->tris), (unsigned long long)a->frags, pc(a->frags, all->frags));
}
static void b1_report(void)
{
    static int done;
    if (done || ck_first < 0) { if (rc_f) fflush(rc_f); return; }
    done = 1;
    for (int i = 0; i < npend; i++) { pend[i].reasons |= 1u << R_NOFLUSH; finish(&pend[i]); }
    npend = 0;
    outf("window: frames %lld..%lld (%lld vblanks seen); records of native draw calls: %llu\n", ck_first,
         ck_first + ck_n - 1, frames_seen, (unsigned long long)a_all.n);
    outf("  %-46s %8s %7s %9s %7s %11s %7s\n", "class", "records", "%", "tris", "%", "fragments", "%");
    for (int k = 0; k < C_N; k++) acc_line(c_name[k], &a_class[k], &a_all);
    acc_line("(untextured)", &a_untex, &a_all);
    outf("  triangles with a vertex at w <= 0 (GPU-clipped, no fragments counted): %llu in %llu records\n",
         (unsigned long long)a_behind.tris, (unsigned long long)a_behind.n);
    outf("by kind (records / tris / fragments exact, of the kind's):\n");
    for (int k = 1; k < K_N; k++) {
        Acc t = {0, 0, 0};
        for (int c = 0; c < C_N; c++) { t.n += a_kind[k][c].n; t.tris += a_kind[k][c].tris; t.frags += a_kind[k][c].frags; }
        if (!t.n) continue;
        outf("  %-20s %8llu records: exact %6.2f%% / %6.2f%% / %6.2f%%; GS-dep %6.2f%% / %6.2f%% / %6.2f%%; mismatch %6.2f%% / %6.2f%% / %6.2f%%\n",
             kind_name[k], (unsigned long long)t.n, pc(a_kind[k][C_EXACT].n, t.n), pc(a_kind[k][C_EXACT].tris, t.tris),
             pc(a_kind[k][C_EXACT].frags, t.frags), pc(a_kind[k][C_DEP].n, t.n), pc(a_kind[k][C_DEP].tris, t.tris),
             pc(a_kind[k][C_DEP].frags, t.frags), pc(a_kind[k][C_MISS].n, t.n), pc(a_kind[k][C_MISS].tris, t.tris),
             pc(a_kind[k][C_MISS].frags, t.frags));
    }
    outf("by target FBP (records exact / GS-dep / mismatch; fragments):\n");
    for (int t = 0; t < ntgt; t++) {
        const Acc *c = a_tgt[t].c;
        outf("  FBP %03x: %llu / %llu / %llu records; %llu / %llu / %llu fragments\n", a_tgt[t].fbp,
             (unsigned long long)c[0].n, (unsigned long long)c[1].n, (unsigned long long)c[2].n,
             (unsigned long long)c[0].frags, (unsigned long long)c[1].frags, (unsigned long long)c[2].frags);
    }
    outf("reasons (a record can have several):\n");
    outf("  %-46s %8s %7s %9s %7s %11s %7s\n", "reason", "records", "%", "tris", "%", "fragments", "%");
    for (int k = 0; k < R_N; k++) if (a_reason[k].n) acc_line(r_name[k], &a_reason[k], &a_all);
    outf("state fields that differ (normalised key):\n");
    for (int f = 0; f < F_N; f++) if (a_field[f].n) acc_line(f_name[f], &a_field[f], &a_all);
    outf("state fields that differ (raw key):\n");
    for (int f = 0; f < F_N; f++) if (a_rawf[f].n) acc_line(f_name[f], &a_rawf[f], &a_all);
    outf("PATH1 kicks in the window by program (not records: GS-model draws; loops = NLOOP of PRE packed tags):\n");
    for (int i = 0; i < np1; i++)
        outf("  %016llx@%x: %llu kicks, %llu loops\n", (unsigned long long)p1t[i].img, p1t[i].entry,
             (unsigned long long)p1t[i].kicks, (unsigned long long)p1t[i].loops);
    outf("B side: %llu uploads (%llu bytes), %llu copies, %llu CLUT loads, %llu page marks since boot\n",
         (unsigned long long)cnt_up, (unsigned long long)cnt_up_bytes, (unsigned long long)cnt_copy,
         (unsigned long long)cnt_clut, (unsigned long long)cnt_marks);
    outf("host cost since boot: B side %.3f s, checker %.3f s; window %.2f ms per vblank (check on)\n", ns_side / 1e9,
         ns_check / 1e9, frames_seen ? (double)ns_check / 1e6 / (double)frames_seen : 0.0);
    outf("examples (first %d per reason):\n", ex_max);
    for (int k = 0; k < R_N; k++) {
        if (k == R_RUNS || k == R_RAWONLY || !ex[k].n) continue;
        outf(" [%s]\n", r_name[k]);
        for (int i = 0; i < ex[k].n; i++) {
            const Chk *c = &ex[k].c[i];
            outf("  f%llu #%llu %s %016llx@%x prim %llx: %llu tris %llu frags; TEX0 B %llx GS %llx; tex rect %d,%d-%d,%d "
                 "blocks %d (upload %d copy %d drawn %d mixed %d none %d)",
                 (unsigned long long)c->frame, (unsigned long long)c->seq, kind_name[c->kind], (unsigned long long)c->img,
                 c->entry, (unsigned long long)c->prim, (unsigned long long)c->tris, (unsigned long long)c->frags,
                 (unsigned long long)c->kb[F_TEX0], (unsigned long long)c->kg[F_TEX0], c->tx0, c->ty0, c->tx1, c->ty1,
                 c->nblk, c->st[S_EE], c->st[S_COPY], c->st[S_DRAWN], c->st[S_MIX], c->st[S_NONE]);
            if (c->nbad) outf("; %d upload blocks differ, first %04x (upload #%u)", c->nbad, c->bad_blk, c->bad_wr);
            if (c->clut_n) outf("; CLUT CBP %04x CPSM %d CSA %d, entries by status: upload %d copy %d drawn %d mixed %d none %d",
                                (unsigned)((c->tex0raw >> 37) & 0x3FFF), (int)((c->tex0raw >> 51) & 15), (int)((c->tex0raw >> 56) & 31),
                                c->clst[S_EE], c->clst[S_COPY], c->clst[S_DRAWN], c->clst[S_MIX], c->clst[S_NONE]);
            if (c->clut_bad) outf("; CLUT %d of %d entries differ, first [%d] B %08x GS %08x", c->clut_bad, c->clut_n,
                                  c->clut_first, c->clut_bv, c->clut_gv);
            if (c->fields)
                for (int f = 0; f < F_N; f++)
                    if (c->fields & (1u << f))
                        outf("; %s B %llx GS %llx", f_name[f], (unsigned long long)c->kb[f], (unsigned long long)c->kg[f]);
            outf("; GS drew: target sampled %d palon %d pass2 %d runs %d\n", c->gs_rt, c->gs_pal, c->gs_pass2, c->gs_nrun);
        }
    }
    if (ck_out) fflush(ck_out);
    if (rc_f) fflush(rc_f);
}

