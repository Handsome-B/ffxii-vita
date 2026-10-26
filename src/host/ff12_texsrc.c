/* ff12_texsrc.c - host debug FF12_TEXSRC=<first>:<frames>[,<first>:<frames>...] (up to 8 windows of vblanks): where
 * the VIF1 chain's REF'd DIRECT / DIRECTHL data (GS IMAGE uploads from guest RAM: the bulk of what the Vita's game
 * thread copies into the VIF1 ring) comes from, and how much of it is the same data sent again.
 *
 * Called from pack_gfx for channel 1 (after --cenv / --cenvn took theirs: what is left goes to the VIF1 side). A REF
 * whose tag carries DIRECT (0x50) / DIRECTHL (0x51) is one upload: its guest address and length, an FNV-1a hash of its
 * data, the GIF IMAGE transfer it belongs to (BITBLTBUF / TRXREG from the A+D quadwords of the chunk before it: DBP,
 * DBW, DPSM, width, height) and the builder that sent it: the guest stack of the running thread scanned for return
 * addresses (as the Vita's --eeprof: the word before a jal / jalr, or any word in the code region the host does not
 * load), each resolved to its function's start; the chain is the first functions above the kick helpers. Per window,
 * by chain: bytes, uploads, and of the bytes: the same (address, length, hash) as an earlier upload in the window
 * (static data sent again), the same address and length with other data (changed), first seen. Then the top
 * textures (address, length, format, the chain's first function, times sent, changes). Logged as TEXSRC at each
 * window's end. Reads guest RAM only (no side effect). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"

static long long w_first[8], w_n;
static int w_nwin = -1, w_open;
static uint64_t w_f0;

static int texsrc_win(void)
{
    if (w_nwin < 0) {
        w_nwin = 0;
        const char *e = getenv("FF12_TEXSRC");
        if (!e) return 0;
        while (*e && w_nwin < 8) {
            long long a, b;
            int used;
            if (sscanf(e, "%lld:%lld%n", &a, &b, &used) != 2) break;
            w_first[w_nwin++] = a, w_n = b;
            e += used;
            if (*e == ',') e++;
        }
        /* (every window the length of the last one given) */
    }
    for (int k = 0; k < w_nwin; k++)
        if ((long long)hle_frame >= w_first[k] && (long long)hle_frame < w_first[k] + w_n) return 1;
    return 0;
}

/* ------------------------------------------------------------------ the caller chain */
static int is_ra(uint32_t v)
{
    if ((v & 3u) || v < 0x00100008u || v >= hle_ram_end) return 0;
    uint32_t w = gw(v - 8);
    if (w == 0xA5A5A5A5u || w == 0) return v - 8u >= 0x00180000u && v - 8u < 0x00474a30u;
    return (w >> 26) == 3u || ((w >> 26) == 0u && (w & 0x3Fu) == 9u);
}
static uint32_t fn_of(uint32_t a)
{
    for (uint32_t b = a & ~3u, n = 0; n < 0x4000u && b >= 0x00100000u; b -= 4, n++)
        if (rc_main_lookup(b)) return b == a ? 0 : b;      /* (a function's start is not a return address) */
    return 0;
}
#define CH 4
static int helper(uint32_t f)                      /* the kick and its helpers: not the builder */
{
    return f == 0x0025d518u || f == 0x00266b78u || f == 0x0025f458u || f == 0x0025f490u;
}
static void chain(uint32_t out[CH])
{
    memset(out, 0, 4 * CH);
    HleThread *t = hle_cur;
    if (!t) return;
    R5900Ctx *c = &t->c;
    uint32_t sp = (uint32_t)c->r[29].d[0], last = 0;
    int n = 0;
    uint32_t cand[24];
    int nc = 0;
    uint32_t ra = (uint32_t)c->r[31].d[0];
    if (is_ra(ra)) cand[nc++] = ra;
    for (uint32_t k = 0; k < 2048 && nc < 24; k++) {
        uint32_t a = sp + 4u * k;
        if (a + 4u > hle_ram_end) break;
        uint32_t v = gw(a);
        if (is_ra(v)) cand[nc++] = v;
    }
    for (int i = 0; i < nc && n < CH; i++) {
        uint32_t f = fn_of(cand[i]);
        if (!f || f == last || helper(f)) continue;
        out[n++] = f;
        last = f;
    }
}

/* ------------------------------------------------------------------ per window */
typedef struct { uint32_t ch[CH]; uint64_t bytes, n, same, changed, first; } Src;
#define NSRC 256
static Src src[NSRC];
static int nsrc;
typedef struct { uint32_t addr, len, used; uint64_t hash; uint32_t sends, changes, psm, w, h, fn0, fn1, frames, bfn, desc; uint64_t lastf; } Tex;
#define NTEX 16384
static Tex tex[NTEX];
static int ntex;
static uint64_t w_bytes, w_ups, w_nonram;

static uint64_t fnv(const uint8_t *p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ull;
    const uint64_t *q = (const uint64_t *)p;
    for (size_t i = 0; i < n / 8; i++) h = (h ^ q[i]) * 0x100000001B3ull;
    return h;
}

static void bind_reset(void);
typedef struct { uint32_t fn; uint64_t bytes, n; } Bsrc;
static Bsrc bsrc[64];
static int nbsrc;
static void report(void)
{
    double nf = (double)(hle_frame - w_f0);
    if (nf < 1) nf = 1;
    LOG("TEXSRC f%llu-%llu: REF'd DIRECT data %.0f KB per vblank in %.1f uploads (not guest RAM: %llu)\n",
        (unsigned long long)w_f0, (unsigned long long)hle_frame, w_bytes / 1024.0 / nf, w_ups / nf,
        (unsigned long long)w_nonram);
    for (int pass = 0; pass < nsrc; pass++) {      /* by bytes, largest first */
        int b = -1;
        for (int k = 0; k < nsrc; k++)
            if (src[k].n && (b < 0 || src[k].bytes > src[b].bytes)) b = k;
        if (b < 0) break;
        Src *s = &src[b];
        LOG("TEXSRC   %08x < %08x < %08x < %08x: %.1f KB per vblank, %.1f uploads; sent again unchanged %.1f%%, "
            "changed %.1f%%, first %.1f%%\n", s->ch[0], s->ch[1], s->ch[2], s->ch[3], s->bytes / 1024.0 / nf,
            s->n / nf, 100.0 * s->same / s->bytes, 100.0 * s->changed / s->bytes, 100.0 * s->first / s->bytes);
        s->n = 0;
    }
    int shown = 0;
    for (; shown < 60; shown++) {                  /* the textures sending the most bytes */
        int b = -1;
        for (int k = 0; k < NTEX; k++)
            if (tex[k].used && (b < 0 || (uint64_t)tex[k].len * tex[k].sends > (uint64_t)tex[b].len * tex[b].sends)) b = k;
        if (b < 0) break;
        Tex *t = &tex[b];
        LOG("TEXSRC   tex %08x %6u B psm %02x %4ux%-4u by %08x < %08x, bind from %08x (desc %08x): sent %u times in %u vblanks, data changed %u times "
            "(%.1f KB per vblank)\n", t->addr, t->len, t->psm, t->w, t->h, t->fn0, t->fn1, t->bfn, t->desc, t->sends, t->frames, t->changes,
            (double)t->len * t->sends / 1024.0 / nf);
        t->used = 0;
    }
    for (int k = 0; k < nbsrc; k++)
        LOG("TEXSRC   by the bind fn_0026c7b0 called from %08x (0: not written by it): %.1f KB per vblank, %.1f uploads\n",
            bsrc[k].fn, bsrc[k].bytes / 1024.0 / nf, bsrc[k].n / nf);
    memset(bsrc, 0, sizeof bsrc); nbsrc = 0;
    bind_reset();
    memset(src, 0, sizeof src); nsrc = 0;
    memset(tex, 0, sizeof tex); ntex = 0;
    w_bytes = w_ups = w_nonram = 0;
}

/* the REFs with DIRECT / DIRECTHL the texture bind fn_0026c7b0 wrote into its chunk (pack_main.c ff12_c_texbind:
   the put pointer before and after the call, the caller's return address): address -> the bind's caller, descriptor */
#define NB 16384
static struct { uint32_t addr, fn, desc; } bnd[NB];
static void bind_reset(void) { memset(bnd, 0, sizeof bnd); }
void ff12_texsrc_bind(uint32_t w0, uint32_t w1, uint32_t ra, uint32_t desc)
{
    if (!w_open || w1 <= w0 || w1 - w0 > 0x10000u) return;
    uint32_t f = fn_of(ra);
    for (uint32_t a = w0; a < w1; a += 16) {
        uint32_t t[4];
        memcpy(t, hle_ram + (a & (HLE_RAM_SIZE - 1) & ~15u), 16);
        uint32_t id = (t[0] >> 28) & 7, c2 = (t[2] >> 24) & 0x7F, c3 = (t[3] >> 24) & 0x7F;
        if (id != 3 || !(c3 == 0x50 || c3 == 0x51 || c2 == 0x50 || c2 == 0x51)) continue;
        uint32_t i = (t[1] * 2654435761u) % NB;
        for (uint32_t g = 0; g < NB && bnd[i].addr && bnd[i].addr != t[1]; g++) i = (i + 1) % NB;
        bnd[i].addr = t[1]; bnd[i].fn = f ? f : ra; bnd[i].desc = desc;
    }
}
static uint32_t bound(uint32_t addr, uint32_t *desc)
{
    uint32_t i = (addr * 2654435761u) % NB;
    for (uint32_t g = 0; g < NB && bnd[i].addr; g++, i = (i + 1) % NB)
        if (bnd[i].addr == addr) { *desc = bnd[i].desc; return bnd[i].fn; }
    return 0;
}

/* the chain's data in order: (tag, NULL, 0) then its data (NULL, data, n) */
static int pend;                                   /* the tag before was a REF with DIRECT / DIRECTHL */
static uint8_t prev[512];                          /* the last other chunk's tail (the IMAGE's A+D set-up) */
static uint32_t nprev;
void ff12_texsrc_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    int in = texsrc_win();
    if (in && !w_open) { w_open = 1; w_f0 = hle_frame; }
    if (!in && w_open) { w_open = 0; report(); }
    if (!in) return;
    if (tag) {
        uint32_t t[4];
        memcpy(t, tag, 16);
        uint32_t id = (t[0] >> 28) & 7, c2 = (t[2] >> 24) & 0x7F, c3 = (t[3] >> 24) & 0x7F;
        pend = id == 3 && (c3 == 0x50 || c3 == 0x51 || c2 == 0x50 || c2 == 0x51);
        return;
    }
    if (!pend) {                                   /* keep the tail */
        uint32_t nb = 16 * n;
        if (nb >= sizeof prev) { memcpy(prev, data + nb - sizeof prev, sizeof prev); nprev = sizeof prev; }
        else {
            if (nprev + nb > sizeof prev) { memmove(prev, prev + nprev + nb - sizeof prev, sizeof prev - nb); nprev = sizeof prev - nb; }
            memcpy(prev + nprev, data, nb); nprev += nb;
        }
        return;
    }
    pend = 0;
    uint32_t len = 16 * n, ga = 0;
    if (data >= hle_ram && data + len <= hle_ram + hle_ram_end) ga = (uint32_t)(data - hle_ram);
    else w_nonram++;
    uint64_t h = fnv(data, len);
    uint32_t psm = 0xFF, w = 0, hh = 0;
    for (int k = (int)nprev - 16; k >= 0; k -= 16) {   /* the latest BITBLTBUF / TRXREG before it */
        uint64_t lo, hi;
        memcpy(&lo, prev + k, 8); memcpy(&hi, prev + k + 8, 8);
        if (hi == 0x52 && !w) { w = (uint32_t)lo & 0xFFF; hh = (uint32_t)(lo >> 32) & 0xFFF; }
        if (hi == 0x50 && psm == 0xFF) psm = (uint32_t)(lo >> 56) & 0x3F;
        if (w && psm != 0xFF) break;
    }
    nprev = 0;
    uint32_t ch[CH];
    chain(ch);
    int s = 0;
    while (s < nsrc && memcmp(src[s].ch, ch, sizeof ch)) s++;
    if (s == nsrc) { if (nsrc == NSRC) s = NSRC - 1; else { memcpy(src[nsrc].ch, ch, sizeof ch); nsrc++; } }
    Src *S = &src[s];
    S->bytes += len; S->n++;
    {
        uint32_t dd, bf = bound(ga, &dd);
        int b = 0;
        while (b < nbsrc && bsrc[b].fn != bf) b++;
        if (b == nbsrc && nbsrc < 64) { bsrc[nbsrc].fn = bf; nbsrc++; }
        if (b < 64) { bsrc[b].bytes += len; bsrc[b].n++; }
    }
    w_bytes += len; w_ups++;
    uint32_t key = (ga * 2654435761u) ^ len, i = key % NTEX, guard = 0;
    while (tex[i].used && !(tex[i].addr == ga && tex[i].len == len) && guard++ < NTEX) i = (i + 1) % NTEX;
    Tex *T = &tex[i];
    if (!T->used) {
        if (ntex >= NTEX * 3 / 4) { S->first += len; return; }
        memset(T, 0, sizeof *T);
        T->used = 1; T->addr = ga; T->len = len; T->hash = h; T->psm = psm; T->w = w; T->h = hh; T->fn0 = ch[0]; T->fn1 = ch[1]; T->bfn = bound(ga, &T->desc);
        T->sends = 1; T->frames = 1; T->lastf = hle_frame;
        ntex++;
        S->first += len;
        return;
    }
    T->sends++;
    if (T->lastf != hle_frame) { T->frames++; T->lastf = hle_frame; }
    if (T->hash == h) S->same += len;
    else { S->changed += len; T->changes++; T->hash = h; }
}
