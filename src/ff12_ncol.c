/* ff12_ncol.c - batch 5 lane J: the collision family's hand natives, --colfast N (default 0, read at start):
 *   bit 0 (1) J2: fn_002605d0 (the triangle walk that finds the triangle under a point: per listed triangle the guest
 *     filter fn_00263258, then fn_00260a70's three edges) as one native with fn_00260a70 inlined. The edge loop keeps the
 *     r6 scratch (fn_002605d0's frame: sp+8 / +12 the edge's vertex pointers, +16 the point minus the first vertex, +32
 *     the edge direction normalised with its length in w, +64 their cross product) in locals: no store / reload round
 *     trips per edge; the frame gets the last edge's values once at the end of each triangle (what the original leaves
 *     there - nothing reads them in between: fn_00263258 and its callee keep below sp).
 *   bit 1 (2) J3: fn_00260f48 (fn_00262808's leaf: the point against a triangle's three edge planes) the same way (its
 *     frame sp-48 .. sp-1 written once at the end).
 *   bit 2 (4, host): the check mode of the bits set (COLFAST2605 / COLFAST0f48 lines, ff12_ngrid.c ff12_b5j_check).
 * Both: the same ng_fmac1 / vu0_sqrt / vu0_div / FPU operations in the same order with the same clamp bits as the
 * generated bodies (y_ngb_00260a70 / y_ngb_00260f48: tools/ff12_ngen.py) - VFP scalar, no contraction - the back-edges
 * at the original's places (RC_BACKEDGE_AT), the context the original leaves (registers it writes, the calls' argument
 * registers as it sets them). */
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_ngrid.h"

extern int ff12_colfast;                           /* --colfast N (parsed in ff12_ngrid.c) */
#ifndef HLE_VITA
int ff12_b5j_check(R5900Ctx *c, int (*fast)(R5900Ctx *), void (*orig)(R5900Ctx *), const char *tag, uint64_t *st);
#endif

#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#define GF(op, a, s, t, cl, f) ng_fmac1(VU0_##op, (a), (s), (t), (cl), (f))
typedef struct { uint32_t w[4]; } Q4;
static inline Q4 lq4(R5900Mem m_, uint32_t a) { R5900Reg128 q; rmb_lq(m_, a, 0, &q); Q4 r; memcpy(r.w, q.w, 16); return r; }
static inline void sq4(R5900Mem m_, uint32_t a, const Q4 *v) { R5900Reg128 q; memcpy(q.w, v->w, 16); rmb_sq(m_, a, 0, &q); }

/* ---- J3: fn_00260f48 -------------------------------------------------------------------------------------------- */
void fn_00260f48__ynguest(R5900Ctx *c);
void y_ngb_00260f48(R5900Ctx *c);
static uint64_t cf_st[4];                          /* calls, fast, edges, fallbacks */
static int cf_body(R5900Ctx *c)
{
    const R5900Mem m_ = {c->ram, c->ram_mask};
    const uint32_t r14 = (uint32_t)c->r[4].d[0], r6 = (uint32_t)c->r[6].d[0];
    const int32_t r5i = (int32_t)((uint32_t)c->r[5].d[0] << 16) >> 11;
    const uint32_t sp = (uint32_t)c->r[29].w[0] - 48u;
    const uint32_t r11 = rmb_lw(m_, r14, 8) + (uint32_t)r5i;
    uint32_t f0 = c->fpr[0].u;
    const uint32_t f1 = 0u;
    uint32_t r13 = 0x4d0000u + 1104u, r7 = r11 + 16u, r4 = rmb_lw(m_, r13, 0);
    int32_t r12 = 0, r24 = 1, r3 = 0;
    uint64_t r2 = 0, h2 = 0;
    Q4 e, p, x, v2, va;
    uint64_t edges = 0;
    for (;;) {
        const int32_t i3 = (int16_t)rmb_lh(m_, r7, 0);
        const uint32_t r5 = rmb_lw(m_, r14, 4);
        const uint32_t a4 = (r4 << 1) + r11;
        const int32_t i2 = (int16_t)rmb_lh(m_, a4, 16);
        r3 = (int32_t)(r5 + ((uint32_t)i3 << 4));
        const uint32_t vb = r5 + ((uint32_t)i2 << 4);
        Q4 b = lq4(m_, vb), a = lq4(m_, (uint32_t)r3);
        e = b;
        e.w[0] = GF(SUB, 0u, b.w[0], a.w[0], 0, 1); e.w[1] = GF(SUB, 0u, b.w[1], a.w[1], 0, 1); e.w[2] = GF(SUB, 0u, b.w[2], a.w[2], 0, 1);
        Q4 pp = lq4(m_, r6);
        a = lq4(m_, (uint32_t)r3);
        p = pp;
        p.w[0] = GF(SUB, 0u, pp.w[0], a.w[0], 0, 1); p.w[1] = GF(SUB, 0u, pp.w[1], a.w[1], 0, 1); p.w[2] = GF(SUB, 0u, pp.w[2], a.w[2], 0, 1);
        va.w[0] = GF(MUL, 0u, e.w[1], p.w[2], 0, 0); va.w[1] = GF(MUL, 0u, e.w[2], p.w[0], 0, 0); va.w[2] = GF(MUL, 0u, e.w[0], p.w[1], 0, 0);
        x = e;
        x.w[0] = GF(MSUB, va.w[0], p.w[1], e.w[2], 0, 0); x.w[1] = GF(MSUB, va.w[1], p.w[2], e.w[0], 0, 0); x.w[2] = GF(MSUB, va.w[2], p.w[0], e.w[1], 0, 0);
        v2 = lq4(m_, r11);
        v2.w[0] = GF(MUL, 0u, v2.w[0], x.w[0], 0, 1); v2.w[1] = GF(MUL, 0u, v2.w[1], x.w[1], 0, 1); v2.w[2] = GF(MUL, 0u, v2.w[2], x.w[2], 0, 1);
        v2.w[0] = GF(ADD, 0u, v2.w[0], v2.w[1], 3, 1);
        v2.w[0] = GF(ADD, 0u, v2.w[0], v2.w[2], 3, 1);
        r2 = (uint64_t)v2.w[0] | (uint64_t)v2.w[1] << 32; h2 = (uint64_t)v2.w[2] | (uint64_t)v2.w[3] << 32;
        f0 = (uint32_t)r2;
        const int fcc = F5(f0) < F5(f1);
        r12++; edges++;
        const int more = r12 < 3;
        r13 += 4; r7 += 2;
        if (fcc) { r24 = 0; break; }
        if (more) { r4 = rmb_lw(m_, r13, 0); RC_BACKEDGE_AT(c, 0x00260f90u); continue; }
        break;
    }
    sq4(m_, sp, &e); sq4(m_, sp + 16u, &p); sq4(m_, sp + 32u, &x);
    c->r[2].d[0] = (uint64_t)(int64_t)r24; c->r[3].d[0] = (uint64_t)(int64_t)r3;
    c->fpr[0].u = f0; c->fpr[1].u = f1; c->r[2].d[1] = h2;
    memcpy(c->vu0.vf[1].w, x.w, 16); memcpy(c->vu0.vf[2].w, v2.w, 16);
    c->vu0.acc.w[0] = va.w[0]; c->vu0.acc.w[1] = va.w[1]; c->vu0.acc.w[2] = va.w[2];
    cf_st[2] += edges;
    return 1;
}
void ff12_colfast_0f48(R5900Ctx *c)                /* (ff12_ngrid.c: fn_00260f48's native entry with --colfast bit 1) */
{
    cf_st[0]++;
#ifndef HLE_VITA
    if (ff12_colfast & 4) { ff12_b5j_check(c, cf_body, y_ngb_00260f48, "COLFAST0f48", cf_st); return; }
#endif
    if (cf_body(c)) cf_st[1]++;
    else { cf_st[3]++; y_ngb_00260f48(c); }
}

/* ---- J2: fn_002605d0 with fn_00260a70 inlined ------------------------------------------------------------------- */
void fn_002605d0__ynguest(R5900Ctx *c);
void fn_00263258(R5900Ctx *c);
static uint64_t cw_st[4];                          /* calls, fast, triangles tested (edges inlined), fallbacks */

/* fn_00260a70 (as y_ngb_00260a70) for triangle r16 of mesh r17, point at P (= the word at sp+4), scratch at sp */
static inline int32_t cw_tri(R5900Ctx *c, R5900Mem m_, uint32_t r14, int32_t r16, uint32_t sp, uint32_t pa)
{
    const int32_t r5s = (int32_t)((uint32_t)r16 << 16) >> 11;
    const uint32_t r12 = rmb_lw(m_, r14, 8) + (uint32_t)r5s;
    uint32_t f2 = f_in5(0xbf800000u);
    const uint32_t f6 = f_in5(0xb8d1b717u), f5 = f_in5(0x38d1b717u), f4 = f_in5(0x3f000000u), f3 = f_in5(0u);
    uint32_t f0 = c->fpr[0].u, f1 = c->fpr[1].u;
    uint64_t h2 = c->r[2].d[1];
    int32_t r15 = -1, r10 = 0, r3 = 0;
    uint32_t r13 = 0x4d0000u + 1104u, r9 = r12 + 16u, va_ = 0, vb_ = 0;
    Q4 e, d, x, v1, v2, acc;
    for (;;) {
        const uint32_t k = rmb_lw(m_, r13, 0);
        const int32_t i4 = (int16_t)rmb_lh(m_, r9, 0);
        const uint32_t r5 = rmb_lw(m_, r14, 4);
        const uint32_t a2 = (k << 1) + r12;
        va_ = r5 + ((uint32_t)i4 << 4);
        vb_ = r5 + ((uint32_t)(int16_t)rmb_lh(m_, a2, 16) << 4);
        r3 = (int32_t)vb_;                         /* (the original reloads it from sp+12) */
        Q4 pp = lq4(m_, pa), a = lq4(m_, va_);
        e = pp;
        e.w[0] = GF(SUB, 0u, pp.w[0], a.w[0], 0, 1); e.w[2] = GF(SUB, 0u, pp.w[2], a.w[2], 0, 1);
        e.w[1] = GF(MUL, 0u, 0u, 0u, 3, 1);
        Q4 b = lq4(m_, vb_);
        a = lq4(m_, va_);
        d = b;
        d.w[0] = GF(SUB, 0u, b.w[0], a.w[0], 0, 1); d.w[2] = GF(SUB, 0u, b.w[2], a.w[2], 0, 1);
        d.w[1] = GF(MUL, 0u, 0u, 0u, 3, 1);
        uint32_t s0 = GF(MUL, 0u, d.w[0], d.w[0], 0, 1), s1 = GF(MUL, 0u, d.w[1], d.w[1], 0, 1), s2 = GF(MUL, 0u, d.w[2], d.w[2], 0, 1);
        s0 = GF(ADD, 0u, s0, s1, 3, 1);
        s0 = GF(ADD, 0u, s0, s2, 3, 1);
        uint32_t q = vu0_sqrt(s0);
        d.w[3] = GF(MUL, 0u, 0x3F800000u, q, 1, 1);
        q = vu0_div(0x3F800000u, d.w[3]);
        c->vu0.vi[22] = q;
        d.w[0] = GF(MUL, 0u, d.w[0], q, 0, 1); d.w[1] = GF(MUL, 0u, d.w[1], q, 0, 1); d.w[2] = GF(MUL, 0u, d.w[2], q, 0, 1);
        acc.w[0] = GF(MUL, 0u, d.w[1], e.w[2], 0, 0); acc.w[1] = GF(MUL, 0u, d.w[2], e.w[0], 0, 0); acc.w[2] = GF(MUL, 0u, d.w[0], e.w[1], 0, 0);
        x = d;
        x.w[0] = GF(MSUB, acc.w[0], e.w[1], d.w[2], 0, 0); x.w[1] = GF(MSUB, acc.w[1], e.w[2], d.w[0], 0, 0); x.w[2] = GF(MSUB, acc.w[2], e.w[0], d.w[1], 0, 0);
        v1 = x; v2 = e;
        f0 = x.w[1];
        if (!(F5(f0) < u2f(f6))) { r10++; goto next; }
        f0 = d.w[3];
        if (!(u2f(f5) < F5(f0))) { r10++; goto next; }
        v1 = e; v2 = d;
        v2.w[0] = GF(MUL, 0u, d.w[0], e.w[0], 0, 1); v2.w[1] = GF(MUL, 0u, d.w[1], e.w[1], 0, 1); v2.w[2] = GF(MUL, 0u, d.w[2], e.w[2], 0, 1);
        v2.w[0] = GF(ADD, 0u, v2.w[0], v2.w[1], 3, 1);
        v2.w[0] = GF(ADD, 0u, v2.w[0], v2.w[2], 3, 1);
        {
            const uint64_t r2 = (uint64_t)v2.w[0] | (uint64_t)v2.w[1] << 32;
            h2 = (uint64_t)v2.w[2] | (uint64_t)v2.w[3] << 32;
            f0 = f_in5((uint32_t)r2);
            f1 = d.w[3];
            const int fcc = u2f(f2) < u2f(f3);
            f0 = ((f1 & 0x7F800000u) == 0) ? (((f0 ^ f1) & 0x80000000u) | F_FMAX) : f2u(u2f(f0) / F5(f1));
            f0 = f2u(u2f(f0) - u2f(f4));
            f0 = f0 & 0x7FFFFFFFu;
            if (!fcc && !(u2f(f0) < u2f(f2))) { r10++; goto next; }
        }
        f2 = f0; r15 = r10; r10++;
    next:
        r13 += 4; r9 += 2;
        if (r10 < 3) { RC_BACKEDGE_AT(c, 0x00260ad0u); continue; }
        break;
    }
    rmb_sw(m_, sp, 8, va_); rmb_sw(m_, sp, 12, vb_);
    sq4(m_, sp + 16u, &e); sq4(m_, sp + 32u, &d); sq4(m_, sp + 64u, &x);
    c->r[2].d[0] = (uint64_t)(int64_t)r15; c->r[3].d[0] = (uint64_t)(int64_t)r3;
    c->fpr[0].u = f0; c->fpr[1].u = f1; c->r[2].d[1] = h2;
    memcpy(c->vu0.vf[1].w, v1.w, 16); memcpy(c->vu0.vf[2].w, v2.w, 16);
    c->vu0.acc.w[0] = acc.w[0]; c->vu0.acc.w[1] = acc.w[1]; c->vu0.acc.w[2] = acc.w[2];
    return r15;
}

static int cw_body(R5900Ctx *c)
{
    const R5900Mem m_ = {c->ram, c->ram_mask};
    const uint64_t r17 = c->r[4].d[0], r19 = c->r[5].d[0];
    const int32_t r6a = (int16_t)(uint16_t)c->r[6].d[0];
    const uint32_t r7 = (uint32_t)c->r[7].d[0];
    int32_t r3 = (int32_t)c->r[3].d[0];
    const uint32_t sp = (uint32_t)c->r[29].w[0] - 192u;
    rmb_sd(m_, sp, 136, c->r[17].d[0]);
    rmb_sd(m_, sp, 152, c->r[19].d[0]);
    rmb_sd(m_, sp, 128, (uint64_t)(int64_t)(int32_t)c->r[16].d[0]);
    rmb_sd(m_, sp, 144, (uint64_t)(int64_t)(int32_t)c->r[18].d[0]);
    rmb_sd(m_, sp, 160, (uint64_t)(int64_t)(int32_t)c->r[20].d[0]);
    rmb_sd(m_, sp, 168, (uint64_t)(int64_t)(int32_t)c->r[21].d[0]);
    rmb_sd(m_, sp, 176, (uint64_t)(int64_t)(int32_t)c->r[31].d[0]);
    int32_t r2 = -1;
    rmb_sh(m_, (uint32_t)r19, 82, (uint16_t)r2);
    uint64_t tris = 0;
    if (r17 == 0) goto out;
    r2 = (int32_t)rmb_lw(m_, (uint32_t)r17, 0);
    {
        const int z = r2 == 0;
        r2 = (int32_t)((uint32_t)r6a << 1);
        if (z) goto out;
    }
    {
        const uint32_t r4 = rmb_lw(m_, (uint32_t)r17, 16);
        rmb_sw(m_, sp, 4, r7);
        int32_t r20 = 0;
        const uint32_t a = (uint32_t)r2 + r4;
        const uint32_t i0 = rmb_lh(m_, a, 0);
        int32_t r18 = (int32_t)(i0 << 1);
        const int32_t r21 = (int32_t)(((uint32_t)rmb_lh(m_, a, 2) - i0) & 0xffffu);
        r3 = (int32_t)((uint32_t)rmb_lh(m_, a, 2) - i0);
        r2 = r20 < r21;
        for (;;) {                                 /* L_00260644 */
            const int z = r2 == 0;
            r20++;
            if (z) goto out;
            const uint32_t t = rmb_lw(m_, (uint32_t)r17, 20) + (uint32_t)r18;
            r18 += 2;
            const int32_t r16 = (int16_t)rmb_lh(m_, t, 0);
            r2 = ((uint32_t)r16 & 0xffffu) < 16384u;
            if (!r2) { r2 = r20 < r21; RC_BACKEDGE_AT(c, 0x00260640u); continue; }
            const int32_t r6 = (int16_t)rmb_lh(m_, (uint32_t)r19, 80);
            c->r[4].d[0] = r17; c->r[5].d[0] = (uint64_t)(int64_t)r16; c->r[6].w[0] = (uint32_t)r6; c->r[29].w[0] = sp;
            fn_00263258(c);
            r2 = (int32_t)c->r[2].d[0]; r3 = (int32_t)c->r[3].d[0];
            if (r2 == 0) { r2 = r20 < r21; RC_BACKEDGE_AT(c, 0x00260640u); continue; }
            c->r[4].d[0] = r17; c->r[5].d[0] = (uint64_t)(int64_t)r16; c->r[6].w[0] = sp;
            tris++;
            r2 = cw_tri(c, m_, (uint32_t)r17, r16, sp, r7);
            r3 = (int32_t)c->r[3].d[0];
            const int ge = r2 >= 0;
            r2 = r20 < r21;
            if (ge) { RC_BACKEDGE_AT(c, 0x00260644u); continue; }
            rmb_sh(m_, (uint32_t)r19, 82, (uint16_t)r16);
            break;
        }
    }
out:
    c->r[2].d[0] = (uint64_t)(int64_t)r2; c->r[3].d[0] = (uint64_t)(int64_t)r3; c->r[29].w[0] = sp + 192u;
    cw_st[2] += tris;
    return 1;
}
#pragma GCC pop_options

void y_nat_002605d0(R5900Ctx *c)                   /* (lists/natives.txt: --colfast bit 0, else the translated body) */
{
    if (!(ff12_colfast & 1)) { fn_002605d0__ynguest(c); return; }
    static int once_;
    if (!once_) { once_ = 1; LOG("COLFAST: fn_002605d0 native from frame %llu (colfast %d)\n", (unsigned long long)hle_frame, ff12_colfast); }
    cw_st[0]++;
#ifndef HLE_VITA
    if (ff12_colfast & 4) { ff12_b5j_check(c, cw_body, fn_002605d0__ynguest, "COLFAST2605", cw_st); return; }
#endif
    if (cw_body(c)) cw_st[1]++;
    else { cw_st[3]++; fn_002605d0__ynguest(c); }
}
