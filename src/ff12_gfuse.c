/* ff12_gfuse.c - --gfuse 1 (lane GFUSE 2026-12-06; effects rule): generic two-pass fusion of translated VU1 units'
 * kicks on the VIF1 side. Many particle / glow units draw each strip twice in a row: pass 1 ALPHA 0x44 ((Cs - Cd) As + Cd)
 * then pass 2 ALPHA 0x48 (Cs As + Cd) with the same XYZ / ADC / Q, often with pass 2's own CLUT texture (the shape lane
 * MFUSE2 fused natively for unit b78e). Here the shape is found in the GIF packets of ANY translated unit:
 *   kick A = [A+D tag: n register writes incl. ALPHA 0x44][PACKED strip tag, PRE, ST RGBAQ XYZF2 / XYZ2, EOP]
 *   kick B = the same register writes but ALPHA 0x48 and TEX0 (equal, or a CLUT texture as mfu_tex2 takes), the same
 *            strip PRIM and vertex count, every vertex's XYZ word (with ADC / fog) and Q equal.
 * Kick A is held (copied: the program may overwrite it) until the next kick of the same call: when that is its twin,
 * the GS side gets A's A+D packet alone, ONE E4R_STRIPF2 (pass 2 with its own texture) or E4R_STRIPF (the same
 * texture) record - the fused draw of ff12_gpu_fuse2 / ff12_gpu_fuse, both passes' colours and S T a vertex - then B's
 * A+D packet alone (the registers as B leaves them; the GS side does B's CLUT load before the fused draw, as for b78e).
 * Anything else: A is sent as it was, then the kick as it is. The call's end sends a held A. So the GS work is in the
 * same order; what differs is MFUSE's: pass 1 not rounded to 8 bits before pass 2, the frame alpha As1, and strips whose
 * own triangles overlap (the earlier triangle's pass-2 term dimmed by a later pass 1: --mflush 256's rule, counted
 * here; --gfuse 2 keeps those as two passes).
 * Conditions (as mfu_hdr): a strip, ABE, TME, no fog; both headers write the same registers in the same order, equal but
 * ALPHA (0x44 / 0x48, FIX equal) and TEX0; TEST written, no DATE, and either the alpha test NEVER + FB_ONLY (no depth
 * write) or no alpha test with the depth test off / ALWAYS / GEQUAL (a pixel takes both passes or neither). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_gs.h"
#include "ff12_gsp.h"
#include "ff12_b2.h"
#include "ff12_e4rec.h"

extern int ff12_gfuse;                             /* ff12_gpu.c (bits: 1 fuse, 2 not self-overlapping strips, 16 GS census, 32 bound) */
void *ff12_to_e4_begin(uint32_t nb);
void ff12_to_e4_end(void);

#define GFU_MAXV 300
#define GFU_MAXAD 8
typedef struct {
    uint32_t q;                                    /* the A+D tag's quadword (the packet's start) */
    uint32_t nad, n, prim, xyzr;                   /* register writes, vertices, the strip's PRIM, 4 XYZF2 / 5 XYZ2 */
    uint32_t vq;                                   /* the first vertex quadword */
    uint64_t ar[GFU_MAXAD], av[GFU_MAXAD];         /* the writes (register, value) */
    int ialpha, itex0, itest;
} GfuPk;
static uint8_t gfu_hold[16384] __attribute__((aligned(16)));   /* kick A, at quadword 0 (VU memory's shape) */
static GfuPk gfu_a;
int ff12_gfu_held;                                 /* (pack_main.c: any other hand-off sends it first) */
static uint64_t gfu_st[16];                        /* held, fused two textures, fused one texture, sent as they were: no twin
                                                      shape, header differs, count, XYZ, Q, texture pair; self-overlapping
                                                      (fused / kept), vertices fused */
static E4RVtxF gfu_v[GFU_MAXV];

static inline const uint32_t *gq(const uint8_t *d, uint32_t q) { return (const uint32_t *)(d + 16 * (q & 0x3FF)); }

/* the packet at qw: 1 = [A+D][strip, EOP] with the shape above (pass-independent checks) */
static int gfu_shape(const uint8_t *d, uint32_t qw, GfuPk *p)
{
    const uint32_t *t = gq(d, qw);
    const uint32_t nl = t[0] & 0x7FFF;
    if (((t[0] >> 15) & 1) || ((t[1] >> 26) & 3) || ((t[1] >> 28) & 15) != 1 || (t[2] & 15) != 0xE || !nl || nl > GFU_MAXAD)
        return 0;
    p->q = qw; p->nad = nl; p->ialpha = p->itex0 = p->itest = -1;
    for (uint32_t i = 0; i < nl; i++) {
        const uint32_t *w = gq(d, qw + 1 + i);
        p->ar[i] = w[2] & 0xFF; p->av[i] = (uint64_t)w[0] | (uint64_t)w[1] << 32;
    }
    const uint32_t *s = gq(d, qw + 1 + nl);
    const uint32_t n = s[0] & 0x7FFF, rg = s[2] & 0xFFF;
    if (!((s[0] >> 15) & 1) || !((s[1] >> 14) & 1) || ((s[1] >> 26) & 3) || ((s[1] >> 28) & 15) != 3 || s[3] != 0 ||
        (s[2] >> 12) != 0 || (rg != 0x412 && rg != 0x512) || n < 3 || n > GFU_MAXV)
        return 0;
    const uint32_t prim = (s[1] >> 15) & 0x7FF;
    if ((prim & 7) != 4 || !(prim & 0x40) || !(prim & 0x10) || (prim & 0x20)) return 0;   /* (strip, ABE, TME, no fog) */
    const uint32_t ctxt = (prim >> 9) & 1;
    for (uint32_t i = 0; i < nl; i++) {
        if (p->ar[i] == 0x42u + ctxt) p->ialpha = (int)i;
        else if (p->ar[i] == 0x06u + ctxt) p->itex0 = (int)i;
        else if (p->ar[i] == 0x47u + ctxt) p->itest = (int)i;
    }
    if (p->ialpha < 0 || p->itest < 0) return 0;
    const uint64_t te = p->av[p->itest];
    if (te & 0xC000u) return 0;                    /* (DATE) */
    const int ate = (int)(te & 1), zte = (int)((te >> 16) & 1), ztst = (int)((te >> 17) & 3);
    if (ate) { if ((te & 0x300Eu) != 0x1000u) return 0; }   /* (NEVER + FB_ONLY) */
    else if (zte && ztst == 3) return 0;           /* (GREATER: pass 1's depth write would fail pass 2) */
    p->n = n; p->prim = prim; p->xyzr = (rg >> 8) & 15; p->vq = qw + 2 + nl;
    return 1;
}
static int gfu_tex2(uint64_t a, uint64_t b)        /* (ff12_nfx.c mfu_tex2) */
{
    const uint32_t psm = (uint32_t)(a >> 20) & 63u;
    if (psm != 0x13u && psm != 0x14u) return 0;
    const uint64_t same = 63ull << 20 | 1ull << 34 | 3ull << 35 | 15ull << 51 | 1ull << 55;
    return !((a ^ b) & same) && !((a >> 55) & 1);
}
static int gfu_sep(const int64_t *ax, const int64_t *ay, const int64_t *bx, const int64_t *by)   /* (mfu_sep) */
{
    for (int e = 0; e < 3; e++) {
        const int64_t nx = -(ay[(e + 1) % 3] - ay[e]), ny = ax[(e + 1) % 3] - ax[e];
        int64_t amin = INT64_MAX, amax = INT64_MIN, bmin = INT64_MAX, bmax = INT64_MIN;
        for (int k = 0; k < 3; k++) {
            const int64_t pa = nx * ax[k] + ny * ay[k], pb = nx * bx[k] + ny * by[k];
            if (pa < amin) amin = pa;
            if (pa > amax) amax = pa;
            if (pb < bmin) bmin = pb;
            if (pb > bmax) bmax = pb;
        }
        if (amax <= bmin || bmax <= amin) return 1;
    }
    return 0;
}
static int gfu_overlap(int n)                      /* 1: two drawn triangles of the strip overlap (12.4 positions) */
{
    if (n > 98) return 1;
    int tri[96], nt = 0;
    int32_t bb[96][4];
    for (int i = 2; i < n; i++) {
        if (gfu_v[i].fl & 1) continue;
        int32_t x0 = INT32_MAX, y0 = INT32_MAX, x1 = INT32_MIN, y1 = INT32_MIN;
        for (int k = i - 2; k <= i; k++) {
            const int32_t x = (int32_t)(gfu_v[k].xy & 0xFFFF), y = (int32_t)(gfu_v[k].xy >> 16);
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
        }
        bb[nt][0] = x0; bb[nt][1] = y0; bb[nt][2] = x1; bb[nt][3] = y1; tri[nt++] = i;
    }
    for (int p = 0; p < nt; p++)
        for (int q = p + 1; q < nt; q++) {
            if (bb[p][2] <= bb[q][0] || bb[q][2] <= bb[p][0] || bb[p][3] <= bb[q][1] || bb[q][3] <= bb[p][1]) continue;
            int64_t ax[3], ay[3], bx[3], by[3];
            for (int k = 0; k < 3; k++) {
                const uint32_t a = gfu_v[tri[p] - 2 + k].xy, b = gfu_v[tri[q] - 2 + k].xy;
                ax[k] = a & 0xFFFF; ay[k] = a >> 16; bx[k] = b & 0xFFFF; by[k] = b >> 16;
            }
            if (!gfu_sep(ax, ay, bx, by) && !gfu_sep(bx, by, ax, ay)) return 1;
        }
    return 0;
}
static void gfu_report(void)
{
    static uint64_t lf;
    if (hle_frame < lf + 600) return;
    lf = hle_frame;
    LOG("GFUSE f%llu: pass-1 kicks held %llu; fused %llu two-texture + %llu one-texture (vertices %llu; self-overlapping fused "
        "%llu, kept %llu); sent as they were: next kick not the shape %llu, header %llu, count %llu, XYZ %llu, Q %llu, texture "
        "pair %llu, fused draw not possible %llu; loop form: packets %llu, pairs %llu\n", (unsigned long long)hle_frame, (unsigned long long)gfu_st[0], (unsigned long long)gfu_st[1],
        (unsigned long long)gfu_st[2], (unsigned long long)gfu_st[11], (unsigned long long)gfu_st[9],
        (unsigned long long)gfu_st[10], (unsigned long long)gfu_st[3], (unsigned long long)gfu_st[4],
        (unsigned long long)gfu_st[5], (unsigned long long)gfu_st[6], (unsigned long long)gfu_st[7],
        (unsigned long long)gfu_st[8], (unsigned long long)gfu_st[12], (unsigned long long)gfu_st[13], (unsigned long long)gfu_st[14]);
}
/* the held kick A sent as it was */
void ff12_gfu_end(void)
{
    if (!ff12_gfu_held) return;
    ff12_gfu_held = 0;
    ff12_to_path1(gfu_hold, 0);
}
/* B (the kick at qw) against the held A: 0 = not its twin (why: gfu_st index), else 1 (STRIPF2) / 2 (STRIPF) */
static int gfu_twin(const uint8_t *d, const GfuPk *a, const GfuPk *b, uint64_t *tb)
{
    if (b->nad != a->nad || b->prim != a->prim || b->xyzr != a->xyzr) return 4;
    if (b->n != a->n) return 5;
    int two = 0;
    for (uint32_t i = 0; i < a->nad; i++) {
        if (a->ar[i] != b->ar[i]) return 4;
        if ((int)i == a->ialpha) {
            const uint64_t x = a->av[i], y = b->av[i];
            if ((x & 0xFF) != 0x44 || (y & 0xFF) != 0x48 || (x >> 8) != (y >> 8)) return 4;
            continue;
        }
        if ((int)i == a->itex0 && a->av[i] != b->av[i]) {
            if (!gfu_tex2(a->av[i], b->av[i])) {
                static int nl;                     /* (the first refused pairs) */
                if (nl < 6) { nl++; LOG("GFUSE f%llu refused texture pair %016llx / %016llx (prim %03x n %u)\n", (unsigned long long)hle_frame,
                                        (unsigned long long)a->av[i], (unsigned long long)b->av[i], a->prim, a->n); }
                return 8;
            }
            *tb = b->av[i]; two = 1;
            continue;
        }
        if (a->av[i] != b->av[i]) return 4;
    }
    /* the vertices: XYZ words (ADC, fog) and Q equal */
    const uint8_t *h = gfu_hold;
    const int xz = a->xyzr == 4;
    int any = 0;
    for (uint32_t i = 0; i < a->n; i++) {
        const uint32_t *s1 = gq(h, a->vq + 3 * i), *c1 = gq(h, a->vq + 3 * i + 1), *x1 = gq(h, a->vq + 3 * i + 2);
        const uint32_t *s2 = gq(d, b->vq + 3 * i), *c2 = gq(d, b->vq + 3 * i + 1), *x2 = gq(d, b->vq + 3 * i + 2);
        if (memcmp(x1, x2, 16)) return 6;
        if (s1[2] != s2[2]) return 7;
        E4RVtxF *o = &gfu_v[i];
        const uint32_t adc = (x1[3] >> 15) & 1;
        any |= (int)adc;
        o->xy = (x1[0] & 0xFFFFu) | (x1[1] & 0xFFFFu) << 16;
        o->z = xz ? (x1[2] >> 4) & 0xFFFFFFu : x1[2];
        o->fl = adc | (xz ? 2u | ((x1[3] >> 4) & 0xFFu) << 8 : 0u);
        o->rgba1 = (c1[0] & 255) | (c1[1] & 255) << 8 | (c1[2] & 255) << 16 | (c1[3] & 255) << 24;
        o->rgba2 = (c2[0] & 255) | (c2[1] & 255) << 8 | (c2[2] & 255) << 16 | (c2[3] & 255) << 24;
        memcpy(&o->s1, &s1[0], 4); memcpy(&o->t1, &s1[1], 4); memcpy(&o->q, &s1[2], 4);
        memcpy(&o->s2, &s2[0], 4); memcpy(&o->t2, &s2[1], 4);
        o->pad[0] = o->pad[1] = 0;
    }
    if (two ? !ff12_gpu_fuse2_ok() : !ff12_gpu_fuse_ok()) return 12;
    (void)any;
    return two ? 1 : 2;
}
/* --gfuse 128 (census): kicks that write ALPHA 0x44 / 0x48 but are not taken - their GIF tags, once per program (40 at most) */
static void gfu_diag(const uint8_t *d, uint32_t qw, int sh)
{
    extern uint64_t ff12_cur_prog;
    static uint64_t seen[80]; static int ns;
    uint32_t q = qw & 0x3FF;
    int has = 0;
    for (int g = 0, n = 0; g < 8 && n < 1024; g++) {
        const uint32_t *t = gq(d, q + (uint32_t)n);
        const uint32_t nl = t[0] & 0x7FFF, flg = (t[1] >> 26) & 3, nr0 = (t[1] >> 28) & 15, nr = nr0 ? nr0 : 16;
        if (flg == 0 && nr == 1 && (t[2] & 15) == 0xE)
            for (uint32_t i = 0; i < nl && i < 16; i++) {
                const uint32_t *w = gq(d, q + (uint32_t)n + 1 + i);
                if ((w[2] & 0xFE) == 0x42 && ((w[0] & 0xFF) == 0x44 || (w[0] & 0xFF) == 0x48)) has = 1;
            }
        if (flg != 2 && ((t[1] >> 14) & 1) && (((t[1] >> 15) & 0x50) == 0x50)) has = 1;   /* (any textured blended PRE tag too) */
        n += 1 + (int)(flg == 0 ? nl * nr : flg == 1 ? (nl * nr + 1) / 2 : nl);
        if ((t[0] >> 15) & 1) break;
    }
    if (!has) return;
    for (int i = 0; i < ns; i++) if (seen[i] == ff12_cur_prog) return;
    if (ns >= 80) return;
    seen[ns++] = ff12_cur_prog;
    char b[900]; int o = 0;
    for (int g = 0, n = 0; g < 8 && n < 1024 && o < 800; g++) {
        const uint32_t *t = gq(d, q + (uint32_t)n);
        const uint32_t nl = t[0] & 0x7FFF, flg = (t[1] >> 26) & 3, nr0 = (t[1] >> 28) & 15, nr = nr0 ? nr0 : 16;
        o += snprintf(b + o, sizeof b - (size_t)o, " [nl %u eop %u pre %u prim %03x flg %u nr %u regs %08x%08x]", nl, (t[0] >> 15) & 1,
                      (t[1] >> 14) & 1, (t[1] >> 15) & 0x7FF, flg, nr, t[3], t[2]);
        if (flg == 0 && nr == 1 && (t[2] & 15) == 0xE)
            for (uint32_t i = 0; i < nl && i < 10 && o < 800; i++) {
                const uint32_t *w = gq(d, q + (uint32_t)n + 1 + i);
                o += snprintf(b + o, sizeof b - (size_t)o, " r%02x=%08x%08x", w[2] & 0xFF, w[1], w[0]);
            }
        n += 1 + (int)(flg == 0 ? nl * nr : flg == 1 ? (nl * nr + 1) / 2 : nl);
        if ((t[0] >> 15) & 1) break;
    }
    LOG("GFUSE f%llu shape prog %016llx held %d shape %d:%s\n", (unsigned long long)hle_frame, (unsigned long long)ff12_cur_prog,
        ff12_gfu_held, sh, b);
}
/* the loop form (Mateus' e8bc6bfe / d2296a16 class): [A+D tag (optional, no EOP)][PACKED strip tag, PRE, EOP, NLOOP even,
   REGS = A+D first then ST / RGBAQ / XYZF2 / XYZ2] whose loops come in pairs: loop 2k's A+D writes ALPHA 0x44, loop 2k+1's
   ALPHA 0x48 (FIX equal, the same values in every pair), and loop 2k+1 repeats loop 2k's vertices (XYZ words, Q). Each loop
   sets its own ST and RGBAQ before its first vertex, and every loop's first two vertices but the very first loop's carry
   ADC (the strip is cut between loops). Sent as: the A+D tag alone (if any), one record [AD ALPHA a1][STRIPF: all pairs'
   vertices][AD ALPHA as the last loop leaves it] with E4RHdr.pad 2 (the GS side checks TEST: an unsafe test draws the two
   passes as two strips, exact). Pairs are drawn in order, a pixel takes pair k's two passes before pair k+1's: exact but
   MFUSE's rounding. 1 = taken */
extern uint64_t ff12_cur_prog;
static int gfu_loops(const uint8_t *d, uint32_t qw)
{
    const uint32_t q = qw & 0x3FF;
    const uint32_t *t0 = gq(d, q);
    uint32_t tq = q, nad = 0;
    if (!((t0[0] >> 15) & 1) && ((t0[1] >> 26) & 3) == 0 && ((t0[1] >> 28) & 15) == 1 && (t0[2] & 15) == 0xE &&
        (t0[0] & 0x7FFF) && (t0[0] & 0x7FFF) <= GFU_MAXAD) { nad = t0[0] & 0x7FFF; tq = q + 1 + nad; }
    const uint32_t *s = gq(d, tq);
    const uint32_t nl = s[0] & 0x7FFF, nr0 = (s[1] >> 28) & 15, nr = nr0 ? nr0 : 16;
    if (!((s[0] >> 15) & 1) || !((s[1] >> 14) & 1) || ((s[1] >> 26) & 3) || nl < 2 || nr < 3) return 0;
    const uint64_t regs = (uint64_t)s[2] | (uint64_t)s[3] << 32;
    if ((regs & 15) != 0xE) return 0;
    uint32_t vl = 0, xr = 0;
    int stb = 0, cb = 0;                           /* (ST / RGBAQ written before the loop's first vertex) */
    for (uint32_t j = 1; j < nr; j++) {
        const uint32_t r = (uint32_t)(regs >> (4 * j)) & 15;
        if (r == 2) { if (!vl) stb = 1; }
        else if (r == 1) { if (!vl) cb = 1; }
        else if (r == 4 || r == 5) { if (xr && xr != r) return 0; xr = r; vl++; }
        else return 0;
    }
    if (!vl || !stb || !cb) return 0;
    const uint32_t prim = (s[1] >> 15) & 0x7FF, ctxt = (prim >> 9) & 1;
#ifndef HLE_VITA
    {   /* host debug FF12_GFLOOPDUMP=1: the first loop-form packets, loop by loop (A+D, RGBA, XYZ words) */
        static int on = -1, nd; if (on < 0) on = getenv("FF12_GFLOOPDUMP") != NULL;
        if (on && nd < 4) {
            nd++;
            extern char gfu_prevk[1200];
            LOG("GFLOOP previous kick: %s\n", gfu_prevk);
            LOG("GFLOOP f%llu prog %016llx nl %u nr %u prim %03x\n", (unsigned long long)hle_frame, (unsigned long long)ff12_cur_prog, nl, nr, prim);
            for (uint32_t k = 0; k < nl; k++) {
                char b[600]; int o = 0;
                for (uint32_t j = 0; j < nr && o < 560; j++) {
                    const uint32_t r = (uint32_t)(regs >> (4 * j)) & 15, *w = gq(d, tq + 1 + k * nr + j);
                    if (r == 0xE) o += snprintf(b + o, sizeof b - (size_t)o, " AD r%02x=%08x%08x", w[2] & 0xFF, w[1], w[0]);
                    else if (r == 1) o += snprintf(b + o, sizeof b - (size_t)o, " C%02x%02x%02x%02x", w[0] & 255, w[1] & 255, w[2] & 255, w[3] & 255);
                    else if (r == 2) o += snprintf(b + o, sizeof b - (size_t)o, " Q%08x", w[2]);
                    else o += snprintf(b + o, sizeof b - (size_t)o, " X%04x,%04x,%x,%x", w[0] & 0xFFFF, w[1] & 0xFFFF, w[2], (w[3] >> 15) & 1);
                }
                LOG("GFLOOP   %u:%s\n", k, b);
            }
        }
    }
#endif
    if ((prim & 7) != 4 || !(prim & 0x40) || !(prim & 0x10) || (prim & 0x20)) return 0;
    if (nl & 1) return 0;
    const uint32_t npair = nl / 2, n = npair * vl;
    if (n < 3 || n > GFU_MAXV) return 0;
    uint64_t a1 = 0, a2 = 0, alast = 0;
    uint32_t nv = 0;
    for (uint32_t k = 0; k < npair; k++) {
        const uint32_t qa = tq + 1 + 2 * k * nr, qb = qa + nr;
        const uint32_t *wa = gq(d, qa), *wb = gq(d, qb);
        if ((wa[2] & 0xFF) != 0x42u + ctxt || (wb[2] & 0xFF) != 0x42u + ctxt) { gfu_st[4]++; return 0; }
        const uint64_t va = (uint64_t)wa[0] | (uint64_t)wa[1] << 32, vb = (uint64_t)wb[0] | (uint64_t)wb[1] << 32;
        if ((va & 0xFF) != 0x44 || (vb & 0xFF) != 0x48 || (va >> 8) != (vb >> 8)) { gfu_st[4]++; return 0; }
        if (!k) { a1 = va; a2 = vb; } else if (va != a1 || vb != a2) { gfu_st[4]++; return 0; }
        alast = vb;
        const uint32_t *sa = NULL, *sb = NULL, *ca = NULL, *cb2 = NULL;
        uint32_t iv = 0;
        for (uint32_t j = 1; j < nr; j++) {
            const uint32_t r = (uint32_t)(regs >> (4 * j)) & 15;
            const uint32_t *xa = gq(d, qa + j), *xb = gq(d, qb + j);
            if (r == 2) { sa = xa; sb = xb; continue; }
            if (r == 1) { ca = xa; cb2 = xb; continue; }
            if (memcmp(xa, xb, 16)) { gfu_st[6]++; return 0; }
            if (sa[2] != sb[2]) { gfu_st[7]++; return 0; }
            const uint32_t adc = (xa[3] >> 15) & 1;
            if (iv < 2 && k && !adc) { gfu_st[4]++; return 0; }   /* (the strip cut between pairs) */
            if (iv < 2 && !((xb[3] >> 15) & 1)) { gfu_st[4]++; return 0; }   /* (and between a pair's two loops) */
            E4RVtxF *o = &gfu_v[nv++];
            o->xy = (xa[0] & 0xFFFFu) | (xa[1] & 0xFFFFu) << 16;
            o->z = r == 4 ? (xa[2] >> 4) & 0xFFFFFFu : xa[2];
            o->fl = adc | (r == 4 ? 2u | ((xa[3] >> 4) & 0xFFu) << 8 : 0u);
            o->rgba1 = (ca[0] & 255) | (ca[1] & 255) << 8 | (ca[2] & 255) << 16 | (ca[3] & 255) << 24;
            o->rgba2 = (cb2[0] & 255) | (cb2[1] & 255) << 8 | (cb2[2] & 255) << 16 | (cb2[3] & 255) << 24;
            memcpy(&o->s1, &sa[0], 4); memcpy(&o->t1, &sa[1], 4); memcpy(&o->q, &sa[2], 4);
            memcpy(&o->s2, &sb[0], 4); memcpy(&o->t2, &sb[1], 4);
            o->pad[0] = o->pad[1] = 0;
            iv++;
        }
    }
    if (nv != n || !ff12_gpu_fuse_ok()) return 0;
    gfu_v[0].pad[0] = (uint32_t)a2; gfu_v[0].pad[1] = (uint32_t)(a2 >> 32);   /* (pass 2's ALPHA, for the GS side's fallback) */
    if (nad) {                                     /* the A+D tag alone */
        uint32_t *tk = (uint32_t *)(void *)(d + 16 * q);
        const uint32_t k0 = tk[0];
        tk[0] |= 0x8000u;
        ff12_to_path1(d, q);
        tk[0] = k0;
    }
    if (ff12_b2_live) ff12_b2_native_other(prim);
    const uint32_t nb = (uint32_t)sizeof(E4RHdr) + 2u * (uint32_t)(sizeof(E4RItem) + 16) + (uint32_t)sizeof(E4RItem) +
                        (uint32_t)sizeof(E4RVtxF) * n;
    uint8_t *b = ff12_to_e4_begin(nb);
    E4RHdr *hd = (E4RHdr *)(void *)b;
    hd->nb = nb; hd->nitem = 3; hd->gsp = ff12_gsp_src; hd->pad = 2;
    E4RItem *it = (E4RItem *)(hd + 1);
    it->type = E4R_AD; it->n = 1; it->prim = 0; it->adc = 0; it->pad = 0;
    uint64_t *ad = (uint64_t *)(it + 1); ad[0] = 0x42u + ctxt; ad[1] = a1;
    it = (E4RItem *)(ad + 2);
    uint32_t any = 0;
    for (uint32_t i = 0; i < n; i++) any |= gfu_v[i].fl & 1;
    it->type = E4R_STRIPF; it->n = (uint16_t)n; it->prim = prim; it->adc = any; it->pad = gfu_v[n - 1].rgba2;
    memcpy(it + 1, gfu_v, sizeof(E4RVtxF) * n);
    it = (E4RItem *)(void *)((uint8_t *)(it + 1) + sizeof(E4RVtxF) * n);
    it->type = E4R_AD; it->n = 1; it->prim = 0; it->adc = 0; it->pad = 0;
    ad = (uint64_t *)(it + 1); ad[0] = 0x42u + ctxt; ad[1] = alast;
    ff12_to_e4_end();
    gfu_st[13]++; gfu_st[14] += npair; gfu_st[11] += n;
    gfu_report();
    return 1;
}
/* a translated call's kick (ff12_vif1.c rt_vu1_xgkick, before ff12_to_path1): 1 = taken */
#ifndef HLE_VITA
char gfu_prevk[1200];
static void gfu_note_prev(const uint8_t *d, uint32_t qw)   /* (host FF12_GFLOOPDUMP: this kick summarised for the next) */
{
    static int on = -1; if (on < 0) on = getenv("FF12_GFLOOPDUMP") != NULL;
    if (!on) return;
    char b[1200]; int o = snprintf(b, sizeof b, "prog %016llx", (unsigned long long)ff12_cur_prog);
    uint32_t q = qw & 0x3FF;
    for (int g = 0, n = 0; g < 6 && n < 1024 && o < 1000; g++) {
        const uint32_t *t = gq(d, q + (uint32_t)n);
        const uint32_t nl = t[0] & 0x7FFF, flg = (t[1] >> 26) & 3, nr0 = (t[1] >> 28) & 15, nr = nr0 ? nr0 : 16;
        o += snprintf(b + o, sizeof b - (size_t)o, " [nl %u eop %u pre %u prim %03x nr %u regs %08x%08x]", nl, (t[0] >> 15) & 1, (t[1] >> 14) & 1, (t[1] >> 15) & 0x7FF, nr, t[3], t[2]);
        if (flg == 0)
            for (uint32_t i = 0; i < nl && i < 3 && o < 1000; i++)
                for (uint32_t j = 0; j < nr && o < 1000; j++) {
                    const uint32_t r = (t[2 + (j >= 8)] >> (4 * (j & 7))) & 15, *w = gq(d, q + (uint32_t)n + 1 + i * nr + j);
                    if (r == 0xE) o += snprintf(b + o, sizeof b - (size_t)o, " AD r%02x=%x%08x", w[2] & 0xFF, w[1], w[0]);
                    else if (r == 4 || r == 5) o += snprintf(b + o, sizeof b - (size_t)o, " X%04x,%04x,%x", w[0] & 0xFFFF, w[1] & 0xFFFF, w[2]);
                }
        n += 1 + (int)(flg == 0 ? nl * nr : flg == 1 ? (nl * nr + 1) / 2 : nl);
        if ((t[0] >> 15) & 1) break;
    }
    memcpy(gfu_prevk, b, sizeof b);
}
#endif
static int gfu_kick_(const uint8_t *d, uint32_t qw);
int ff12_gfu_kick(const uint8_t *d, uint32_t qw)
{
    const int r = gfu_kick_(d, qw);
#ifndef HLE_VITA
    gfu_note_prev(d, qw);
#endif
    return r;
}
static int gfu_kick_(const uint8_t *d, uint32_t qw)
{
    GfuPk p;
    const int sh = gfu_shape(d, qw & 0x3FF, &p);
    if (__builtin_expect(ff12_gfuse & 128, 0)) gfu_diag(d, qw, sh);
    if (ff12_gfu_held) {
        int r = 3;
        uint64_t tb = 0;
        if (sh) {
            r = gfu_twin(d, &gfu_a, &p, &tb);
            if (r <= 2) {
                const int ov = gfu_overlap((int)p.n);
                if (ov && (ff12_gfuse & 2)) { gfu_st[10]++; r = 3 + 100; }
                else gfu_st[9] += (uint64_t)ov;
            }
        }
        if (r > 2) {                               /* (not the twin: A as it was; then B as any kick, below) */
            if (r < 100) gfu_st[r]++;
            ff12_gfu_end();
        } else {
            ff12_gfu_held = 0;
            /* A's A+D packet alone (EOP on its tag), the fused record, B's A+D packet alone */
            uint32_t *ta = (uint32_t *)(void *)gfu_hold;
            ta[0] |= 0x8000u;
            ff12_to_path1(gfu_hold, 0);
            if (ff12_b2_live) ff12_b2_native_other(p.prim);
            const int two = r == 1;
            const uint32_t xb = two ? (uint32_t)sizeof(E4RFu2) : 0u, n = p.n;
            const uint32_t nb = (uint32_t)(sizeof(E4RHdr) + sizeof(E4RItem)) + xb + (uint32_t)sizeof(E4RVtxF) * n;
            uint8_t *b = ff12_to_e4_begin(nb);
            E4RHdr *hd = (E4RHdr *)(void *)b;
            hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
            E4RItem *it = (E4RItem *)(hd + 1);
            uint32_t any = 0;
            for (uint32_t i = 0; i < n; i++) any |= gfu_v[i].fl & 1;
            it->type = two ? E4R_STRIPF2 : E4R_STRIPF; it->n = (uint16_t)n; it->prim = p.prim; it->adc = any;
            it->pad = gfu_v[n - 1].rgba2;
            uint8_t *vp = (uint8_t *)(it + 1);
            if (two) { E4RFu2 *f2 = (E4RFu2 *)(void *)vp; f2->tex0b = tb; f2->pad[0] = f2->pad[1] = 0; vp += sizeof *f2; }
            memcpy(vp, gfu_v, sizeof(E4RVtxF) * n);
            ff12_to_e4_end();
            uint32_t *tbk = (uint32_t *)(void *)(d + 16 * (qw & 0x3FF));
            const uint32_t k0 = tbk[0];
            tbk[0] |= 0x8000u;
            ff12_to_path1(d, qw);
            tbk[0] = k0;
            if (ff12_b2_live) ff12_b2_native_other(p.prim);
            gfu_st[two ? 1 : 2]++; gfu_st[11] += n;
            gfu_report();
            return 1;
        }
    }
    if (!sh && !(ff12_gfuse & 256) && gfu_loops(d, qw)) return 1;   /* (the loop form; --gfuse 256: off) */
    if (sh && (p.av[p.ialpha] & 0xFF) == 0x44) {  /* (a pass-1 candidate: held, at quadword 0 of the copy) */
        const uint32_t nq = 2 + p.nad + 3 * p.n;
        for (uint32_t i = 0; i < nq; i++) memcpy(gfu_hold + 16 * i, d + 16 * ((qw + i) & 0x3FF), 16);
        gfu_a = p;
        gfu_a.q = 0; gfu_a.vq = 2 + p.nad;
        ff12_gfu_held = 1;
        gfu_st[0]++;
        gfu_report();
        return 1;
    }
    return 0;
}
