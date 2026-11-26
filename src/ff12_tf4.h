/* ff12_tf4.h - --tf4 N (tf4tap, 2026-11-02): filtered draws (--texfilt) with a REPEAT or REGION_REPEAT axis the GPU's
 * sampler cannot wrap as the GS does (a render target, a texture not sampled at its own power-of-two size, a repeated
 * sub-rectangle) turned into a draw the sampler can do, instead of the shader's 4 taps (~3.5x the sampler's cost).
 *
 * Bit 1, the period proof: the texel coordinates every pixel the draw can cover samples (the pixel centres inside the
 * scissor and the target, inside each triangle: the triangle clipped to that rectangle, its corners' coordinates - S / Q
 * and the perspective-correct interpolation are linear-fractional on the screen, so their extremes over a convex
 * polygon are at its corners) are computed from the vertices. When on a wrapping axis both of the bilinear taps of
 * every one of those positions fall in ONE period of the wrap (k P <= u - 0.5 and u + 0.5 <= (k + 1) P, P the period:
 * TEX0's size for REPEAT, MSK + 1 for REGION_REPEAT), the wrap never happens and the axis is the same as a region clamp
 * to that period's texels, shifted: REPEAT -> CLAMP (k = 0) or REGION_CLAMP [k P, k P + P - 1]; REGION_REPEAT (the
 * shader's wrap(u, MSK + 1) + FIX) -> REGION_CLAMP [k P, k P + P - 1] with FIX - k P added to the texel offset. The
 * clamp is then a no-op at every sample (the positions are inside it), so the result is the 4 taps' texel for texel;
 * the sampler's bilinear does it (V_FLH). Plain GS vertices only (Vtx, not the native programs' / glyph batches').
 * Exact by construction: the GL back-end applies the same rewrite to its 4 taps (host --tf4 1 vs 0: identical frames).
 * Included by the back-ends (one copy each). */
#ifndef FF12_TF4_H
#define FF12_TF4_H

#include <math.h>
#include <string.h>
#include "ff12_gpu_be.h"

extern int ff12_tf4;
int ff12_tf4_on(void);                              /* (ff12_gpu.c) */
int ff12_ui6_on(void);                              /* (ff12_gpu.c: --ui6 N, lane UI6's bits) */
static uint64_t tf4_ee[4];                          /* (--ui6 bit 0: ranges walked, cut early, triangles not walked, triangles of the ranges) */

#define TF4_EPS_ (1.0f / 64.0f)                     /* (= TF4_EPS, below) */
typedef struct { float x, y, b[3]; } Tf4P;          /* a polygon corner: window position, barycentrics of the triangle */

/* clip a convex polygon (n corners) to the half-plane sgn * (coord - c) >= 0 (coord: x when ax 0, y when 1) */
static int tf4_clip(Tf4P *o, const Tf4P *p, int n, int ax, float c, float sgn)
{
    int m = 0;
    for (int i = 0; i < n; i++) {
        const Tf4P *a = &p[i], *b = &p[(i + 1) % n];
        float da = sgn * ((ax ? a->y : a->x) - c), db = sgn * ((ax ? b->y : b->x) - c);
        if (da >= 0.0f) o[m++] = *a;
        if ((da >= 0.0f) != (db >= 0.0f)) {
            float t = da / (da - db);
            Tf4P q;
            q.x = a->x + t * (b->x - a->x); q.y = a->y + t * (b->y - a->y);
            for (int k = 0; k < 3; k++) q.b[k] = a->b[k] + t * (b->b[k] - a->b[k]);
            o[m++] = q;
        }
    }
    return m;
}

/* the texel coordinates the draw's pixels sample (before the wrap): r = u0 u1 v0 v1. 0: not known (a vertex at w <= 0
   or q <= 0, nothing inside, too many triangles) */
/* --ui6 bit 0 (ui6 U1): the walk stops as soon as the range so far spans more than a period plus a texel on a wrapping
   axis (ee: bit 0 s, bit 1 t; P0 / P1 their periods): the whole range contains it, so tf4_axis says two periods for the
   whole as well - returned as 2 (the caller's answer is the same: d unchanged). The margin (one texel and a relative
   1e-6) is far beyond the float rounding of tf4_axis's bounds */
static int tf4_range_(const BeDraw *d, int rw, int rh, const Vtx *v, const uint16_t *idx, int n, float r[4], int ee, float P0, float P1);
static int tf4_range(const BeDraw *d, int rw, int rh, const Vtx *v, const uint16_t *idx, int n, float r[4])
{
    return tf4_range_(d, rw, rh, v, idx, n, r, 0, 0.0f, 0.0f);
}
static int tf4_span_out(float a, float b, float P)  /* 1: [a - 0.5 + EPS, b + 0.5 - EPS] holds a period boundary m P well inside */
{
    const double lo = (double)a - 0.5 + (double)TF4_EPS_, hi = (double)b + 0.5 - (double)TF4_EPS_;
    const double dl = 1e-3 * (1.0 + fabs(lo) + fabs(hi));   /* (far beyond tf4_axis's float rounding) */
    const double m = ceil((lo + dl) / (double)P);
    return m * (double)P < hi - dl;
}
static int tf4_range_(const BeDraw *d, int rw, int rh, const Vtx *v, const uint16_t *idx, int n, float r[4], int ee, float P0, float P1)
{
    if (rw <= 0 || n < 3 || n > 3 * 512) return 0;
    float x0 = (float)(d->sx > 0 ? d->sx : 0) + 0.5f, y0 = (float)(d->sy > 0 ? d->sy : 0) + 0.5f;
    float x1 = (float)(d->sx + d->sw < rw ? d->sx + d->sw : rw) - 0.5f;
    float y1 = (float)(d->sy + d->sh < rh ? d->sy + d->sh : rh) - 0.5f;
    if (x1 < x0 || y1 < y0) return 0;
    int fst = d->mode[2] > 0.5f, any = 0;
    r[0] = r[2] = 1e30f; r[1] = r[3] = -1e30f;
    for (int i = 0; i + 2 < n; i += 3) {
        const Vtx *t[3];
        Tf4P p[16], q[16];
        float w[3];
        for (int k = 0; k < 3; k++) {
            t[k] = &v[idx ? idx[i + k] : i + k];
            w[k] = d->atl ? 1.0f : t[k]->w;           /* (--clutatlas: Vtx.w holds the palette row; W = 1) */
            if (!(w[k] > 0.0f) || (!fst && !(t[k]->q > 0.0f))) return 0;
            p[k].x = t[k]->x / w[k]; p[k].y = t[k]->y / w[k];
            p[k].b[0] = k == 0; p[k].b[1] = k == 1; p[k].b[2] = k == 2;
        }
        int m = tf4_clip(q, p, 3, 0, x0, 1.0f);
        m = tf4_clip(p, q, m, 0, x1, -1.0f);
        m = tf4_clip(q, p, m, 1, y0, 1.0f);
        m = tf4_clip(p, q, m, 1, y1, -1.0f);
        if (m < 3) continue;
        {   /* (the samples are pixel centres, i + 0.5: the polygon's box snapped onto them, the polygon clipped to it) */
            float bx0 = 1e30f, bx1 = -1e30f, by0 = 1e30f, by1 = -1e30f;
            for (int j = 0; j < m; j++) {
                if (p[j].x < bx0) bx0 = p[j].x;
                if (p[j].x > bx1) bx1 = p[j].x;
                if (p[j].y < by0) by0 = p[j].y;
                if (p[j].y > by1) by1 = p[j].y;
            }
            bx0 = ceilf(bx0 - 0.5f) + 0.5f; bx1 = floorf(bx1 - 0.5f) + 0.5f;
            by0 = ceilf(by0 - 0.5f) + 0.5f; by1 = floorf(by1 - 0.5f) + 0.5f;
            if (bx1 < bx0 || by1 < by0) continue;  /* (no pixel centre inside) */
            m = tf4_clip(q, p, m, 0, bx0, 1.0f);
            m = tf4_clip(p, q, m, 0, bx1, -1.0f);
            m = tf4_clip(q, p, m, 1, by0, 1.0f);
            m = tf4_clip(p, q, m, 1, by1, -1.0f);
        }
        for (int j = 0; j < m; j++) {              /* (perspective-correct: each attribute / w linear on the screen) */
            float iw = 0.0f, s = 0.0f, tt = 0.0f, qq = 0.0f;
            for (int k = 0; k < 3; k++) {
                float l = p[j].b[k] / w[k];
                iw += l; s += l * t[k]->s; tt += l * t[k]->t; qq += l * t[k]->q;
            }
            float u, vv;
            if (fst) { if (!(iw > 0.0f)) return 0; u = s / iw; vv = tt / iw; }
            else { if (!(qq > 0.0f)) return 0; u = s / qq * d->tsize[0]; vv = tt / qq * d->tsize[1]; }
            if (u < r[0]) r[0] = u;
            if (u > r[1]) r[1] = u;
            if (vv < r[2]) r[2] = vv;
            if (vv > r[3]) r[3] = vv;
            any = 1;
        }
        if (ee && any && (((ee & 1) && tf4_span_out(r[0], r[1], P0)) || ((ee & 2) && tf4_span_out(r[2], r[3], P1)))) {
            tf4_ee[1]++; tf4_ee[2] += (uint64_t)((n - i - 3) / 3);
            return 2;
        }
    }
    return any;
}

/* one axis: wrap (0 REPEAT, 3 REGION_REPEAT), the texel range [a, b], TEX0's size, MSK / FIX (clampr) -> the new wrap
   (1 CLAMP, 2 REGION_CLAMP), its clamp pair, the offset to add. 0: the taps would wrap (two periods) */
#define TF4_EPS (1.0f / 64.0f)                      /* (a wrapped tap's weight this small at the extreme pixel: ignored) */
static int tf4_axis(int wrap, float a, float b, float size, float msk, float fix, int *nw, float *c0, float *c1,
                    float *off)
{
    float P = wrap == 0 ? size : msk + 1.0f;
    if (!(P >= 1.0f)) return 0;
    float k = floorf((a - 0.5f + TF4_EPS) / P);
    if (a - 0.5f + TF4_EPS < k * P || b + 0.5f - TF4_EPS > (k + 1.0f) * P) return 0;
    if (wrap == 0 && k == 0.0f) { *nw = 1; *c0 = 0.0f; *c1 = 0.0f; *off = 0.0f; return 1; }
    *nw = 2; *c0 = k * P; *c1 = k * P + P - 1.0f;
    *off = (wrap == 3 ? fix : 0.0f) - k * P;
    return 1;
}

/* d's REPEAT / REGION_REPEAT axes proven not to wrap -> *o (d with those axes clamped), returned; else d */
static uint64_t tf4_n[4];                           /* stats: draws asked, rewritten, range unknown, two periods */
static const BeDraw *tf4_fold(const BeDraw *d, int rw, int rh, const Vtx *v, const uint16_t *idx, int n, BeDraw *o)
{
    if (!(ff12_tf4_on() & 1) || !d->filt || d->rv || d->toff[3] < 0.5f || d->dof || d->shuf || !v) return d;
    int m = (int)d->mode[3], ws = m & 3, wt = (m >> 2) & 3;
    if (ws != 0 && ws != 3 && wt != 0 && wt != 3) return d;
    tf4_n[0]++;
    float r[4];
    int ee = 0;
    float P0 = 0.0f, P1 = 0.0f;
    if (ff12_ui6_on() & 1) {                       /* (--ui6 bit 0: the periods tf4_axis will use) */
        if (ws == 0 || ws == 3) { P0 = ws == 0 ? d->tsize[0] : d->clampr[0] + 1.0f; if (P0 >= 1.0f) ee |= 1; }
        if (wt == 0 || wt == 3) { P1 = wt == 0 ? d->tsize[1] : d->clampr[2] + 1.0f; if (P1 >= 1.0f) ee |= 2; }
        tf4_ee[0]++;
    }
    const int rk = tf4_range_(d, rw, rh, v, idx, n, r, ee, P0, P1);
    if (ee) tf4_ee[3] += (uint64_t)(n / 3);
    if (rk == 2) { tf4_n[3]++; return d; }         /* (--ui6 bit 0: two periods already) */
    if (!rk) { tf4_n[2]++; return d; }
    int nws = ws, nwt = wt;
    float cl[4] = {d->clampr[0], d->clampr[1], d->clampr[2], d->clampr[3]}, ox = 0.0f, oy = 0.0f;
    if ((ws == 0 || ws == 3) &&
        !tf4_axis(ws, r[0], r[1], d->tsize[0], d->clampr[0], d->clampr[1], &nws, &cl[0], &cl[1], &ox)) { tf4_n[3]++; return d; }
    if ((wt == 0 || wt == 3) &&
        !tf4_axis(wt, r[2], r[3], d->tsize[1], d->clampr[2], d->clampr[3], &nwt, &cl[2], &cl[3], &oy)) { tf4_n[3]++; return d; }
    *o = *d;
    o->mode[3] = (float)(nws + 4 * nwt);
    memcpy(o->clampr, cl, sizeof cl);
    o->toff[0] += ox; o->toff[1] += oy;
    o->hrep = 0;
    tf4_n[1]++;
    return o;
}

/* bit 4: a bilinear CLUT-atlas batch of several palette rows that the front end did not give views (more rows than
   --tfrows N, which only limits how batches are cut): its rows counted from its vertices (glyph batches: MINU / MAXU
   bits 10..15, else Vtx.w), and with 2..4 rows the back-end's P8 view per row (BeDraw.nprow / prows; the sceGxm
   back-end has up to 4) instead of the 4 taps. The GL back-end ignores nprow (its taps: the same pixels) */
static uint64_t tf4_gpt;
static const BeDraw *tf4_glyph(const BeDraw *d, const Vtx *v, const uint16_t *idx, int n, BeDraw *o)
{
    if (!(ff12_tf4_on() & 4) || !d->filt || !d->atl || d->prow || (d->nprow >= 2 && d->nprow <= 4) || !v || d == o) return d;
    int rows[4], nr = 0;
    for (int i = 0; i < n; i++) {
        const Vtx *x = &v[idx ? idx[i] : i];
        int row;
        if (d->rv) { uint16_t q[2]; memcpy(q, &x->q, 4); row = (q[0] >> 10) | (q[1] >> 10) << 6; }
        else row = (int)(x->w + 0.5f);
        int k = 0;
        while (k < nr && rows[k] != row) k++;
        if (k == nr) { if (nr == 4) return d; rows[nr++] = row; }
    }
    if (nr < 2) return d;
    *o = *d;
    o->nprow = nr;
    memcpy(o->prows, rows, sizeof rows);
    tf4_gpt++;
    return o;
}

#endif
