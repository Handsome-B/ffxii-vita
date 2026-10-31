/* ff12_buddy.h - the sceGxm back-end's buddy heap (vita/ff12_gpu_gxm.c: textures, render targets, texture copies),
 * here so the host can run the same allocator on the same calls (ff12_gpu_gl.c FF12_HEAPSIM: its fragmentation).
 *
 * Blocks of 2^c bytes (c >= 8) at offsets (from base) that are multiples of their size; a freed block joins its free
 * buddy (offset ^ size) into the block of the next size, so freed memory does not stay in pieces too small for a large
 * texture (FF12's 1024 x 1024 atlases: 1 MB).
 *
 * twoend (flick, 2026-10-30; --texheap2): small blocks (c < BUDDY_BIG, under 256 KB) and large ones are kept apart -
 * small ones from the bottom (new memory at top, growing up; free blocks lowest address first, a larger block split
 * from the lowest), large ones from the end (new memory at hi, growing down; free blocks highest address first). With
 * the free lists taken last-in first-out and both kinds from one frontier, the small churny blocks (palettes, small UI
 * and env textures, ~1-64 KB) ended up in every 1 MB region: device golden 2 f6792 "the textures heap is full (17695
 * KB used of 40960 KB), 1048576 bytes asked" - and a texture without memory draws as nothing (the dialogue flicker,
 * work/flick/FLICK.md). twoend 0: exactly the allocator of before. */
#ifndef FF12_BUDDY_H
#define FF12_BUDDY_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef BUDDY_ALIGN
#define BUDDY_ALIGN(x, a) (((x) + ((a) - 1)) & ~((size_t)(a) - 1))
#endif
#define BUDDY_BIG 18                               /* 256 KB and up: "large" (--texheap2) */

typedef struct {
    const char *name;
    uint8_t *base;
    size_t size, top, used;
    uint32_t *fl[32];                              /* the free blocks of each size (offsets) */
    int nf[32], cf[32];
    int32_t *fpos;                                 /* per 256 bytes: a free block starting there, its place in fl */
    uint8_t *fcls;                                 /* per 256 bytes: that block's size class + 1 (0: none) */
    int twoend;                                    /* (above) */
    size_t hi;                                     /* twoend: large blocks' new memory comes from below hi (0: not yet
                                                      set: the size, rounded down to 256 KB) */
} Heap;

static inline int cls_of(size_t n)
{
    int c = 8;
    while (((size_t)1 << c) < n) c++;
    return c;
}
static inline size_t heap_hi(Heap *h)
{
    if (!h->twoend) return h->size;
    if (!h->hi) h->hi = h->size & ~(((size_t)1 << BUDDY_BIG) - 1);
    return h->hi;
}
static int heap_tables(Heap *h)
{
    if (h->fcls) return 1;
    size_t u = h->size >> 8;
    h->fpos = malloc(u * sizeof *h->fpos);
    h->fcls = calloc(u, 1);
    return h->fpos && h->fcls;
}
static void fl_push(Heap *h, size_t off, int c)
{
    if (h->nf[c] == h->cf[c]) {
        h->cf[c] = h->cf[c] ? h->cf[c] * 2 : 16;
        h->fl[c] = realloc(h->fl[c], (size_t)h->cf[c] * sizeof *h->fl[c]);
    }
    h->fpos[off >> 8] = h->nf[c];
    h->fcls[off >> 8] = (uint8_t)(c + 1);
    h->fl[c][h->nf[c]++] = (uint32_t)off;
}
static void fl_remove(Heap *h, size_t off, int c)
{
    int i = h->fpos[off >> 8];
    uint32_t last = h->fl[c][--h->nf[c]];
    h->fl[c][i] = last;
    h->fpos[last >> 8] = i;
    h->fcls[off >> 8] = 0;
}
static size_t fl_pop(Heap *h, int c)
{
    size_t off = h->fl[c][h->nf[c] - 1];
    fl_remove(h, off, c);
    return off;
}
static size_t fl_pop_end(Heap *h, int c, int highest)   /* (twoend) the lowest / highest free block of class c */
{
    int b = 0;
    for (int i = 1; i < h->nf[c]; i++)
        if (highest ? h->fl[c][i] > h->fl[c][b] : h->fl[c][i] < h->fl[c][b]) b = i;
    size_t off = h->fl[c][b];
    fl_remove(h, off, c);
    return off;
}
static void heap_put(Heap *h, void *p, int c)
{
    size_t off = (size_t)((uint8_t *)p - h->base), hi = heap_hi(h);
    h->used -= (size_t)1 << c;
    for (; c < 31; c++) {                          /* joined with its free buddy while there is one */
        size_t sz = (size_t)1 << c, b = off ^ sz;
        if ((b + sz > h->top && b < hi) || b + sz > h->size || h->fcls[b >> 8] != c + 1) break;
        fl_remove(h, b, c);
        off &= ~sz;
    }
    fl_push(h, off, c);
}
/* [a, b) into the free lists as the largest aligned blocks */
static void heap_gap(Heap *h, size_t a, size_t b)
{
    for (size_t t = a; t < b;) {
        int g = 8;
        while (!(t & ((size_t)1 << g)) && t + ((size_t)2 << g) <= b) g++;
        fl_push(h, t, g);
        t += (size_t)1 << g;
    }
}
static void *heap_take(Heap *h, size_t n, int *cls)
{
    int c = cls_of(n);
    *cls = c;
    if (!heap_tables(h)) return NULL;
    size_t sz = (size_t)1 << c, off;
    if (!h->twoend) {
        if (h->nf[c]) off = fl_pop(h, c);
        else if (BUDDY_ALIGN(h->top, sz) + sz <= h->size) {   /* new memory; the gap below it to the free lists */
            off = BUDDY_ALIGN(h->top, sz);
            for (size_t t = h->top; t < off;) {
                int g = 8;
                while (g < c && !(t & ((size_t)1 << g)) && t + ((size_t)2 << g) <= off) g++;
                fl_push(h, t, g);
                t += (size_t)1 << g;
            }
            h->top = off + sz;
        } else {                                   /* a larger free block: the low part, its upper halves to the lists */
            int k = c + 1;
            while (k < 32 && !h->nf[k]) k++;
            if (k == 32) return NULL;
            off = fl_pop(h, k);
            for (int j = k - 1; j >= c; j--) fl_push(h, off + ((size_t)1 << j), j);
        }
        h->used += sz;
        return h->base + off;
    }
    int big = c >= BUDDY_BIG;
    size_t hi = heap_hi(h);
    size_t nlo = BUDDY_ALIGN(h->top, sz), nhi = (hi >= sz ? hi - sz : 0) & ~(sz - 1);
    int k;
    if (h->nf[c]) off = fl_pop_end(h, c, big);
    else if (!big) {                               /* small: a small free block split, new memory, a large one split */
        for (k = c + 1; k < BUDDY_BIG && !h->nf[k]; k++) {}
        if (k < BUDDY_BIG) {
            off = fl_pop_end(h, k, 0);
            for (int j = k - 1; j >= c; j--) fl_push(h, off + ((size_t)1 << j), j);
        } else if (nlo + sz <= hi) {
            off = nlo;
            heap_gap(h, h->top, off);
            h->top = off + sz;
        } else {
            for (k = BUDDY_BIG; k < 32 && !h->nf[k]; k++) {}
            if (k == 32) return NULL;
            off = fl_pop_end(h, k, 0);
            for (int j = k - 1; j >= c; j--) fl_push(h, off + ((size_t)1 << j), j);
        }
    } else {                                       /* large: a larger free block split (its high part), new memory */
        for (k = c + 1; k < 32 && !h->nf[k]; k++) {}
        if (k < 32) {
            off = fl_pop_end(h, k, 1);
            for (int j = k - 1; j >= c; j--) { fl_push(h, off, j); off += (size_t)1 << j; }
        } else if (hi >= sz && nhi >= h->top) {
            off = nhi;
            heap_gap(h, off + sz, hi);
            h->hi = off;
        } else return NULL;
    }
    h->used += sz;
    return h->base + off;
}
/* the largest free block (bytes), the never-used middle included (a diagnostic: fragmentation) */
static size_t heap_largest(Heap *h)
{
    size_t best = 0;
    for (int c = 31; c >= 8 && !best; c--) if (h->nf[c]) best = (size_t)1 << c;
    uint64_t lo = h->top, hi = heap_hi(h);        /* (64-bit: the Vita's size_t would wrap at 2^31) */
    for (int c = 30; c >= 8; c--) {
        uint64_t sz = (uint64_t)1 << c, a = (lo + sz - 1) & ~(sz - 1);
        if (a + sz <= hi) { if (sz > best) best = (size_t)sz; break; }
    }
    return best;
}
#endif
