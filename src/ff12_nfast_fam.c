/* ff12_nfast_fam.c - agent nfast (2026-10-30): the per-character family's leaves fast (--nfast bit 3, 8; with --nfam).
 * work/nfast/NFAST.md.
 *
 * The leaves of the secondary-motion family (work/nfam/NFAM.md section 1) as plain float C: the RAM they write is the
 * original's (the same float operations in the same order, under the game thread's round toward zero + flush to zero;
 * host: set around the call), but nothing else - no guest registers, no stack frame, no operand clamps (the family's
 * values are finite). Each is called by ff12_nfam.c's native chain in place of its exact port; their callers read no
 * register a leaf leaves (MIPS ABI: the leaves are void and their callers keep their own state in saved registers).
 * Loop back-edges are counted at the original's loop heads (virtual time). */
#include "ff12_defaults.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"

typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#define FM_ON() unsigned fm_csr_ = _mm_getcsr(); _mm_setcsr((fm_csr_ & ~0x6000u) | 0x6000u | 0x8040u)
#define FM_OFF() _mm_setcsr(fm_csr_)
#else
#define FM_ON() do { } while (0)
#define FM_OFF() do { } while (0)
#endif

#define AM (HLE_RAM_SIZE - 1u)
static inline u32 LW(u32 a) { u32 v; memcpy(&v, hle_ram + (a & AM), 4); return v; }
static inline u32 LH(u32 a) { uint16_t v; memcpy(&v, hle_ram + (a & AM), 2); return v; }
static inline u32 LB(u32 a) { return hle_ram[a & AM]; }
#ifndef NF_G9
static inline float LF(u32 a) { float v; memcpy(&v, hle_ram + (a & AM), 4); return v; }
#else                                              /* (lane G9c, ff12_nfast_fam_g9.c: the floats loaded / stored straight from / to
                                                      VFP registers - guest float words are 4-aligned, quadwords 16-aligned;
                                                      the same bytes, no integer round trip through the stack) */
static inline float LF(u32 a) { return *(const float *)(const void *)(hle_ram + (a & AM)); }
#endif
static inline float U_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 B_(float f) { u32 u; memcpy(&u, &f, 4); return u; }

typedef struct { float x, y, z, w; } V;
#ifndef NF_G9
static inline V LQ(u32 a) { V v; memcpy(&v, hle_ram + (a & AM & ~15u), 16); return v; }
static inline void SQ(u32 a, V v) { memcpy(hle_ram + (a & AM & ~15u), &v, 16); }
#else
static inline V LQ(u32 a) { const float *p = (const float *)(const void *)(hle_ram + (a & AM & ~15u)); V v = { p[0], p[1], p[2], p[3] }; return v; }
static inline void SQ(u32 a, V v) { float *p = (float *)(void *)(hle_ram + (a & AM & ~15u)); p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w; }
#endif
/* acc = a x; acc += b y; acc += c z; r = acc + d (d times VF00.w) */
static inline V xf4(V a, V b, V c, V d, V v)
{
    V r;
    r.x = ((a.x * v.x + b.x * v.y) + c.x * v.z) + d.x;
    r.y = ((a.y * v.x + b.y * v.y) + c.y * v.z) + d.y;
    r.z = ((a.z * v.x + b.z * v.y) + c.z * v.z) + d.z;
    r.w = ((a.w * v.x + b.w * v.y) + c.w * v.z) + d.w;
    return r;
}
/* acc = a x; r = acc + b y + c z (no translation) */
static inline V xf3(V a, V b, V c, V v)
{
    V r;
    r.x = (a.x * v.x + b.x * v.y) + c.x * v.z;
    r.y = (a.y * v.x + b.y * v.y) + c.y * v.z;
    r.z = (a.z * v.x + b.z * v.y) + c.z * v.z;
    r.w = (a.w * v.x + b.w * v.y) + c.w * v.z;
    return r;
}
/* the products' xyz summed as the VU0 macro sequence does (ACC.w = 1 x, += 1 y, w = acc + 1 z) */
static inline float dot3(V a, V b) { return (a.x * b.x + a.y * b.y) + a.z * b.z; }
static inline float vmax0(float x) { return U_(vu0_max(0u, B_(x))); }   /* MAX.x with VF00.x (raw-bit rules) */
static inline void be_at(R5900Ctx *c, u32 a) { hle_where = a; if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(c); }

u64 ff12_nfast_fam_cnt[8];

/* the response of one chain point (entry q: [q] = point record: +16 position, +32 velocity; q's own +4 / +8 the
   friction / bounce) to a contact with normal n (xyz) at depth vf11.y, the velocity-change dv (vf2) of the collider */
static inline V respond(u32 e, V q7, V n, float push, V dv, V p8, V v10)
{
    const V v10in = v10;
    const float d0 = vmax0(dot3(n, dv));
    const float f13 = d0 * q7.z;
    V v4 = { n.x * f13, n.y * f13, n.z * f13, 0 };
    float d1 = dot3(v10, n);
    V v5 = { n.x * d1, n.y * d1, n.z * d1, 0 };
    v10.x = (v10.x - v5.x) * q7.y; v10.y = (v10.y - v5.y) * q7.y; v10.z = (v10.z - v5.z) * q7.y;
    if (d1 < 0.0f) {
        const float a = U_(B_(d1) & 0x7FFFFFFFu), f = a * q7.z;
        v5.x = n.x * f; v5.y = n.y * f; v5.z = n.z * f;
    }
    v10.x = (v10.x + v5.x) + v4.x; v10.y = (v10.y + v5.y) + v4.y; v10.z = (v10.z + v5.z) + v4.z;
    p8.x = p8.x + n.x * push; p8.y = p8.y + n.y * push; p8.z = p8.z + n.z * push;
    SQ(e + 16, p8);
    SQ(e + 32, v10);
    const float x12 = 0.0f + d1;                   /* VF12 as the contact leaves it (read by the next leaf: .w) */
    V r12 = { d1 < 0.0f ? U_(B_(x12) & 0x7FFFFFFFu) : x12, v10in.y * n.y, v10in.z * n.z, d1 };
    return r12;
}

/* fn_00370670(a0 = obj, a1 = item): the item's chain points pushed out of its spheres (+16), capsules (+20) and
   planes (+24), each collider moved by its bone's skinning matrix first */
void ff12_nfast_00370670(R5900Ctx *c)
{
    const u32 o = (u32)c->r[4].d[0], it = (u32)c->r[5].d[0];
    ff12_nfast_fam_cnt[0]++;
    V v12; memcpy(&v12, c->vu0.vf[12].w, 16);
    float qq = U_(c->vu0.vi[22]);
    FM_ON();
    for (int kind = 0; kind < 3; kind++) {
        const u32 n = LB(it + 4 + (u32)kind), stride = kind ? 80u : 64u;
        static const u32 head_o[3] = {0x00370688u, 0x00370838u, 0x00370a10u};
        static const u32 head_i[3] = {0x00370728u, 0x003708e8u, 0x00370ad8u};
        u32 p = LW(it + 16 + 4u * (u32)kind);
        for (u32 i = 0; i < n; i++, p += stride) {
            if (i) be_at(c, head_o[kind]);
            const u32 base = LW(o + (LB(p + 2) ? 12u : 8u));
            const u32 sk = LW(LW(base) + LH(p) * 656u + 644u);
            const V m5 = LQ(sk), m6 = LQ(sk + 16), m7 = LQ(sk + 32), m8 = LQ(sk + 48);
            const V p9 = LQ(p);
            const u32 oc = kind ? 48u : 32u, ov = kind ? 64u : 48u;
            const V c3 = xf4(m5, m6, m7, m8, LQ(p + oc));      /* the collider's new centre */
            const V c1 = xf4(m5, m6, m7, m8, LQ(p + 16));
            V v2 = LQ(p + ov);
            v2.x = c3.x - v2.x; v2.y = c3.y - v2.y; v2.z = c3.z - v2.z;
            SQ(p + ov, c3);
            V ax = {0, 0, 0, 0};
            if (kind) {
                ax = xf3(m5, m6, m7, LQ(p + 32));
                if (kind == 2) {
                    const float l2 = dot3(ax, ax);
                    const float q = U_(vu0_rsqrt(0x3F800000u, B_(l2)));
                    qq = q;
                    ax.x *= q; ax.y *= q; ax.z *= q;
                }
            }
            const u32 m = LB(p + 3);
            u32 q = LW(p + 8);
            const float r = LF(p + 4), r2 = r * r;
            for (u32 k = 0; k < m; k++, q += 16) {
                if (k) be_at(c, head_i[kind]);
                const u32 e = LW(q);
                const V p8 = LQ(e + 16);
                if (kind == 0) {                   /* sphere */
                    V d = { p8.x - c1.x, p8.y - c1.y, p8.z - c1.z, 0 };
                    const float d2 = 0.0f + dot3(d, d);
                    if (!(d2 < r2)) continue;
                    const V q7 = LQ(q);
                    const float len = 0.0f + U_(vu0_sqrt(B_(d2)));
                    const float push = p9.y - len;
                    const float inv = U_(vu0_div(0x3F800000u, B_(len)));
                    qq = inv;
                    d.x *= inv; d.y *= inv; d.z *= inv;
                    v12 = respond(e, q7, d, push, v2, p8, LQ(e + 32));
                } else if (kind == 1) {            /* capsule: the distance to the axis */
                    V d = { p8.x - c1.x, p8.y - c1.y, p8.z - c1.z, 0 };
                    const float t = dot3(ax, d);
                    d.x = d.x - ax.x * t; d.y = d.y - ax.y * t; d.z = d.z - ax.z * t;
                    const float d2 = 0.0f + dot3(d, d);
                    if (!(d2 < r2)) continue;
                    const V q7 = LQ(q);
                    const float len = 0.0f + U_(vu0_sqrt(B_(d2)));
                    const float push = p9.y - len;
                    const float inv = U_(vu0_div(0x3F800000u, B_(len)));
                    qq = inv;
                    d.x *= inv; d.y *= inv; d.z *= inv;
                    v12 = respond(e, q7, d, push, v2, p8, LQ(e + 32));
                } else {                           /* plane: the points behind it */
                    const V d = { c1.x - p8.x, c1.y - p8.y, c1.z - p8.z, 0 };
                    const float s = 0.0f + dot3(ax, d);
                    if (!(0.0f < s)) continue;
                    const V q7 = LQ(q);
                    const float push = 0.0f + s;
                    v12 = respond(e, q7, ax, push, v2, p8, LQ(e + 32));
                }
            }
        }
    }
    FM_OFF();
    memcpy(c->vu0.vf[12].w, &v12, 16);
    c->vu0.vi[22] = B_(qq);
}

/* acc = a s.x; acc += b s.y; acc += c s.z; r = acc + d s.w (all four lanes) */
static inline V mm(V a, V b, V c, V d, V s)
{
    V r;
    r.x = ((a.x * s.x + b.x * s.y) + c.x * s.z) + d.x * s.w;
    r.y = ((a.y * s.x + b.y * s.y) + c.y * s.z) + d.y * s.w;
    r.z = ((a.z * s.x + b.z * s.y) + c.z * s.z) + d.z * s.w;
    r.w = ((a.w * s.x + b.w * s.y) + c.w * s.z) + d.w * s.w;
    return r;
}
static inline float qdiv(float s, float t) { return U_(vu0_div(B_(s), B_(t))); }
static inline float qsqrt(float t) { return U_(vu0_sqrt(B_(t))); }
static inline float qrsqrt1(float t) { return U_(vu0_rsqrt(0x3F800000u, B_(t))); }

/* fn_00370fd8(a0 = obj, a1 = item): per group the chain's bones re-aimed along the simulated segments: the rotation
   from the previous direction to the new one (axis-angle), the world matrix W (+128) and the skinning matrix at
   [+644] = W x the bone's +336 matrix. Returns 0 (not done: the caller runs the exact port) when the debug overlay is
   on (0x004bc4d0). VF31 (x: length scale, y: offset scale) is the caller's. */
int ff12_nfast_00370fd8(R5900Ctx *c)
{
    if (LW(0x004bc4d0u) != 0) return 0;
    const u32 o = (u32)c->r[4].d[0], it = (u32)c->r[5].d[0];
    V f31;
    memcpy(&f31, c->vu0.vf[31].w, 16);
    ff12_nfast_fam_cnt[3]++;
    FM_ON();
    const u32 ng = LB(it + 0);
    u32 g = LW(it + 8);
    V v24 = {0, 0, 0, 0};                          /* (its w lane: never read) */
    V v12; memcpy(&v12, c->vu0.vf[12].w, 16);
    float qq = U_(c->vu0.vi[22]);
    for (u32 gi = 0; gi < ng; gi++, g += 64) {
        if (gi) be_at(c, 0x00371028u);
        u32 s = LW(g + 4);
        const u32 b0 = LW(LW(o + 8)) + LH(s) * 656u;
        V v1 = LQ(b0 + 128), v2 = LQ(b0 + 144), v3 = LQ(b0 + 160), v4 = LQ(b0 + 176);
        const V sq1 = { v1.x * v1.x, v1.y * v1.y, v1.z * v1.z, 0 };
        const float q0 = qrsqrt1((sq1.x + sq1.y) + sq1.z);
        qq = q0;
        V v22 = { v1.x * q0, v1.y * q0, v1.z * q0, v1.w * q0 };
        const u32 ns = LB(g + 3);
        for (u32 j = 1; j < ns; j++) {
            if (j > 1) be_at(c, 0x003710c0u);
            const u32 s17 = s + 80;
            const u32 h = LH(s);
            if (h != 0xffffu) {
                const u32 bn = LW(LW(o + 8)) + h * 656u, sk = LW(bn + 644), r6 = LW(s + 8);
                const V a25 = LQ(s + 16), a26 = LQ(r6 + 16);
                V v28 = LQ(r6 + 48);
                V v23 = { a26.x - a25.x, a26.y - a25.y, a26.z - a25.z, a26.w - a25.w };
                const float l2 = (v23.x * v23.x + v23.y * v23.y) + v23.z * v23.z;
                const V t5 = LQ(bn + 336), t6 = LQ(bn + 352), t7 = LQ(bn + 368), t8 = LQ(bn + 384);
                const float len = 0.0f + qsqrt(l2);
                v28.x *= f31.x; v28.y *= f31.x; v28.z *= f31.x;
                const float inv = qdiv(1.0f, len);
                v23.x *= inv; v23.y *= inv; v23.z *= inv; v23.w *= inv;
                float cl = U_(vu0_mini(B_(len), B_(v28.y)));
                cl = U_(vu0_max(B_(cl), B_(v28.x)));
                /* OPMULA / OPMSUB: the axis */
                const float ax = v23.y * v22.z, ay = v23.z * v22.x, az = v23.x * v22.y;
                v24.x = ax - v22.y * v23.z; v24.y = ay - v22.z * v23.x; v24.z = az - v22.x * v23.y;
                const float cs = (v22.x * v23.x + v22.y * v23.y) + v22.z * v23.z;
                const float ratio = 0.0f + qdiv(cl, v28.z);
                const float a2 = (v24.x * v24.x + v24.y * v24.y) + v24.z * v24.z;
                const float c2 = cs * cs;
                const float qa = qrsqrt1(a2);
                const float s2 = 1.0f - c2;
                v24.x *= qa; v24.y *= qa; v24.z *= qa; v24.w *= qa;
                qq = qsqrt(s2);
                const float sn = 0.0f + qq;
                const float omc = 1.0f - cs;
                V r9 = { v24.x * v24.x, v24.y * v24.x, v24.z * v24.x, 0 };
                V r10 = { v24.x * v24.y, v24.y * v24.y, v24.z * v24.y, 0 };
                V r11 = { v24.x * v24.z, v24.y * v24.z, v24.z * v24.z, 0 };
                r9.x *= omc; r9.y *= omc; r9.z *= omc;
                r10.x *= omc; r10.y *= omc; r10.z *= omc;
                r11.x *= omc; r11.y *= omc; r11.z *= omc;
                const float sx = v24.x * sn, sy = v24.y * sn, sz = v24.z * sn;
                r9.x += cs; r10.y += cs; r11.z += cs;
                r9.y -= sz; r9.z += sy;
                r10.z -= sx; r10.x += sz;
                r11.x -= sy; r11.y += sx;
                const V r12 = { 0, 0, 0, 1 };
                v1 = mm(r9, r10, r11, r12, v1);
                v2 = mm(r9, r10, r11, r12, v2);
                const V v29 = { v1.x * ratio, v1.y * ratio, v1.z * ratio, 0 };
                v3 = mm(r9, r10, r11, r12, v3);
                V v17 = { v1.x * cl, v1.y * cl, v1.z * cl, 0 };
                SQ(bn + 128, v29); SQ(bn + 144, v2); SQ(bn + 160, v3); SQ(bn + 176, v4);
                const V k9 = mm(v29, v2, v3, v4, t5);
                v17.x *= f31.y; v17.y *= f31.y; v17.z *= f31.y;
                const V k10 = mm(v29, v2, v3, v4, t6), k11 = mm(v29, v2, v3, v4, t7), k12 = mm(v29, v2, v3, v4, t8);
                v4.x = v4.x + v17.x; v4.y = v4.y + v17.y; v4.z = v4.z + v17.z;
                SQ(sk, k9); SQ(sk + 16, k10); SQ(sk + 32, k11); SQ(sk + 48, k12);
                v12 = k12;
                v22 = v23;
            }
            s = s17;
        }
    }
    FM_OFF();
    memcpy(c->vu0.vf[12].w, &v12, 16);
    c->vu0.vi[22] = B_(qq);
    return 1;
}

/* the sine table (0x00478920, 32768 entries): table[(int)(x * 32768 / 2pi) + off & 0x7fff] */
static inline float sin_t(float x, u32 off)
{
    const u32 i = (fpu_cvt_w(B_(x * U_(0x45a2f83du))) + off) & 0x7fffu;
    return LF(0x00478920u + (i << 2));
}
/* f * R - f with R the VU0 R register's 5th next value (then 2 more steps), as fn_0036f440's noise */
static inline float rnd(R5900Ctx *c, float f)
{
    u32 r = 0;
    for (int k = 0; k < 5; k++) r = vu0_rnext(c);
    const float a = f * U_(r);
    const float x = a - f * 1.0f;
    vu0_rnext(c); r = vu0_rnext(c);
    c->vu0.vf[21].w[0] = r;
    return x;
}
static inline u32 bone_sk(u32 o, u32 sel, u32 h) { return LW(LW(LW(o + (sel ? 12u : 8u))) + h * 656u + 644u); }

/* fn_0036f440(a0 = obj, a1 = item): per chain group the wind / swing vector (sine table), the root segment's position
   histories shifted, its springs (phase, noise from the R register), the other segments moved by wind and spring */
void ff12_nfast_0036f440(R5900Ctx *c)
{
    const u32 o = (u32)c->r[4].d[0], it = (u32)c->r[5].d[0];
    const u32 G = 0x0057d5f0u;
    const float f7 = U_(0x3e4ccccc), K2PI = U_(0x40c90fdau);
    V f31;
    memcpy(&f31, c->vu0.vf[31].w, 16);
    V v12r; memcpy(&v12r, c->vu0.vf[12].w, 16);
    float v12w = v12r.w;                           /* (VF12.w reaches RAM through a partial write) */
    float qq = U_(c->vu0.vi[22]);
    ff12_nfast_fam_cnt[1]++;
    FM_ON();
    const u32 ng = LB(it + 0);
    u32 g = LW(it + 8);
    for (u32 gi = 0; gi < ng; gi++, g += 64) {
        if (gi) be_at(c, 0x0036f4a8u);
        V wind = {0, 0, 0, 0};
        if (LB(G + 16) && !(((u64)LW(o + 56) | ((u64)LW(o + 60) << 32)) & (1ull << 59))) {
            const float f1 = LF(g + 60) * LF(G + 12);
            float f4 = sin_t(LF(o + 32) + f1, 0);
            if (LW(G + 20) == 2) f4 = 0.0f <= f4 ? 1.0f : -1.0f;
            float f0 = LF(o + 32) + f1;
            f0 = sin_t(f0 + f0, 0);
            const float f3 = LF(G + 8);
            const float f2 = f3 * f7, a1 = LF(o + 40) * f4;
            f0 = f0 * f2;
            f4 = f3 + a1;
            const V v3 = LQ(G + 32), v4 = LQ(G + 48);
            wind.x = v3.x * f4 + v4.x * f0; wind.y = v3.y * f4 + v4.y * f0; wind.z = v3.z * f4 + v4.z * f0;
        }
        if (LB(o + 62)) {
            const u32 p = LW(o + 44);
            const u64 fl = (u64)LW(o + 56) | ((u64)LW(o + 60) << 32);
            const float f1 = LF(g + 60) * LF(p + 20);
            int skip = 0;
            if ((fl & (1ull << 58)) && LW(LW(o + 12)) == 0) {
                hle_ram[(o + 62) & AM] = 0;
                const u64 nfl = ((u64)LW(o + 56) | ((u64)LW(o + 60) << 32)) & ~(1ull << 58);
                memcpy(hle_ram + ((o + 56) & AM), &nfl, 8);
                skip = 1;
            }
            if (!skip) {
                float f3 = sin_t(LF(o + 48) + f1, 0);
                if (LW(LW(o + 44) + 24) == 2) f3 = 0.0f <= f3 ? 1.0f : -1.0f;
                float f0 = LF(o + 48) + f1;
                float f4 = sin_t(f0 + f0, 0);
                const float f2 = LF(LW(o + 44));
                f0 = LF(o + 56) * f3;
                const float g1 = f2 * f7;
                f3 = f2 + f0;
                f4 = f4 * g1;
                const u64 fl2 = (u64)LW(o + 56) | ((u64)LW(o + 60) << 32);
                const u32 sk = bone_sk(o, (fl2 & (1ull << 58)) != 0, LH(o + 60));
                const V m5 = LQ(sk), m6 = LQ(sk + 16), m7 = LQ(sk + 32);
                V a = LQ(o + 64), b = LQ(o + 80);
                a = xf3(m5, m6, m7, a);
                b = xf3(m5, m6, m7, b);
                const float qa = qrsqrt1(dot3(a, a)), qb = qrsqrt1(dot3(b, b));
                qq = qb;
                a.x *= qa; a.y *= qa; a.z *= qa;
                b.x *= qb; b.y *= qb; b.z *= qb;
                wind.x = (wind.x * 1.0f + a.x * f3) + b.x * f4;
                wind.y = (wind.y * 1.0f + a.y * f3) + b.y * f4;
                wind.z = (wind.z * 1.0f + a.z * f3) + b.z * f4;
            }
        }
        const u32 nseg = LB(g + 3);
        u32 seg = LW(g + 4);
        for (u32 si = 0; si < nseg; si++, seg += 80) {
            if (si) be_at(c, 0x0036f7d0u);
            if (LW(seg + 4) != 0) {                /* a moving segment: spring phase, wind and spring */
                const float f0 = LF(seg + 36) - LF(seg + 60) * LF(o + 16);
                memcpy(hle_ram + ((seg + 36) & AM), &f0, 4);
                V v5 = LQ(seg + 64), v2 = LQ(seg + 32), v1 = LQ(seg + 16);
                const V v12 = LQ(LW(g + 40) + LH(seg + 2));
                v12w = v12.w; v12r = v12;
                v5.x = wind.x * v5.z; v5.y = wind.y * v5.z; v5.z = wind.z * v5.z;
                v1.x = v1.x + v12.x * v2.w; v1.y = v1.y + v12.y * v2.w; v1.z = v1.z + v12.z * v2.w;
                v2.x = v2.x + v5.x; v2.y = v2.y + v5.y; v2.z = v2.z + v5.z;
                SQ(seg + 16, v1); SQ(seg + 32, v2);
                if (LH(g + 0) != 0xffffu) {
                    V s2 = LQ(LW(g + 32) + LH(seg + 2));
                    const V s3 = LQ(seg + 0);
                    s2.x = s2.x * s2.w; s2.z = s2.z * s2.w;
                    s2.y = 0.0f * 0.0f;
                    s2.x = s2.x * s3.w; s2.z = s2.z * s3.w;
                    V w1 = LQ(seg + 32);
                    w1.x = w1.x + s2.x; w1.y = w1.y + s2.y; w1.z = w1.z + s2.z;
                    SQ(seg + 32, w1);
                }
                continue;
            }
            /* the root segment: its two position histories shifted up by one */
            {
                const u32 off = LH(g + 38);
                u32 r5 = LW(g + 40) + off - 32, r4 = LW(g + 32) + off - 32;
                for (u32 r3 = LB(g + 36) - 1; r3 != 0; r3--) {
                    SQ(r5 + 16, LQ(r5)); SQ(r4 + 16, LQ(r4));
                    r5 -= 16; r4 -= 16;
                    be_at(c, 0x0036f800u);
                }
            }
            const u32 r7 = LW(o + 8);
            const u64 g32 = (u64)LW(g + 32) | ((u64)LW(g + 36) << 32);
            if (r7 == 0) {
                const V v1 = LQ(LW(g + 4) + 32), v2 = LQ(seg + 16);
                const V d = { v1.x - v2.x, v1.y - v2.y, v1.z - v2.z, v12w };
                SQ(seg + 16, v1); SQ(LW(g + 40), d);
            } else if (g32 & (1ull << 47)) {
                const u32 sk = LW(LW(r7) + LH(seg) * 656u + 644u);
                const V m1 = LQ(sk), m2 = LQ(sk + 16), m3 = LQ(sk + 32), m4 = LQ(sk + 48);
                const V v5 = LQ(seg + 16), v7 = mm(m1, m2, m3, m4, LQ(seg + 48));
                const V d = { v7.x - v5.x, v7.y - v5.y, v7.z - v5.z, v12w };
                SQ(seg + 16, v7); SQ(LW(g + 40), d);
            } else {
                const V v1 = LQ(LW(r7) + LH(seg) * 656u + 128u + 48u), v2 = LQ(seg + 16);
                const V d = { v1.x - v2.x, v1.y - v2.y, v1.z - v2.z, v12w };
                SQ(seg + 16, v1); SQ(LW(g + 40), d);
            }
            /* the springs */
            const u32 nj = (u32)(g32 >> 40) & 0x7fu;
            u32 j6 = LW(g + 44);
            for (u32 jj = 0; jj < nj; jj++, j6 += 80) {
                if (jj) be_at(c, 0x0036f960u);
                float ph = LF(j6 + 4) + LF(j6 + 12);
                memcpy(hle_ram + ((j6 + 4) & AM), &ph, 4);
                if (K2PI <= ph) {
                    const float f2 = LF(j6 + 20);
                    ph = ph - K2PI;
                    memcpy(hle_ram + ((j6 + 4) & AM), &ph, 4);
                    const float f3 = f2 == 0.0f ? 0.0f : rnd(c, f2);
                    const float a8 = LF(j6 + 16) + f3;
                    memcpy(hle_ram + ((j6 + 8) & AM), &a8, 4);
                    const float f1 = LF(j6 + 28);
                    const float f2b = f1 == 0.0f ? 0.0f : rnd(c, f1);
                    const float a12 = LF(j6 + 24) + f2b;
                    memcpy(hle_ram + ((j6 + 12) & AM), &a12, 4);
                    if (a12 < 0.0f) { const u32 z = 0; memcpy(hle_ram + ((j6 + 12) & AM), &z, 4); }
                }
                const float cv = sin_t(LF(j6 + 4), 8191) * LF(j6 + 8);
                memcpy(hle_ram + ((j6 + 44) & AM), &cv, 4);
                if (LW(j6 + 48) != 0) {
                    const u32 sk = bone_sk(o, LB(j6 + 2), LH(j6));
                    V v1 = LQ(j6 + 48), v4 = LQ(j6 + 32);
                    const V v2 = LQ(j6 + 64), v3 = LQ(sk + 48);
                    const V d = { v2.x - v3.x, v2.y - v3.y, v2.z - v3.z, 0 };
                    const float q = qsqrt((d.x * d.x + d.y * d.y) + d.z * d.z);
                    qq = q;
                    v1.w = v1.w * q;
                    v1.w = v1.w + v1.z;
                    v4.w = v4.w * v1.w;
                    SQ(j6 + 64, v3); SQ(j6 + 32, v4);
                }
                const u32 sk = bone_sk(o, LB(j6 + 2), LH(j6)), r7b = LW(g + 40);
                const V v1 = LQ(j6 + 32);
                V v7 = xf3(LQ(sk), LQ(sk + 16), LQ(sk + 32), v1);
                v7.x *= v1.w; v7.y *= v1.w; v7.z *= v1.w;
                V v5 = LQ(r7b);
                v5.x = v5.x + v7.x; v5.y = v5.y + v7.y; v5.z = v5.z + v7.z;
                SQ(r7b, v5);
            }
            if (LH(g + 0) != 0xffffu) {            /* the group's aim weight */
                const u32 sk = bone_sk(o, LB(g + 2), LH(g)), r6 = LW(g + 32);
                const V v1 = LQ(g + 16);
                V v7 = xf3(LQ(sk), LQ(sk + 16), LQ(sk + 32), v1);
                const V v6 = LQ(r6);
                v7.w = U_(c->vu0.vf[7].w[3]);      /* (MUL 0xe left VF7.w; scaled below, then overwritten) */
                const float q = qrsqrt1(dot3(v7, v7));
                qq = q;
                v7.x *= q; v7.y *= q; v7.z *= q;
                float w = dot3(v7, v6);
                w = U_(B_(w) & 0x7FFFFFFFu);
                w = 1.0f - w;
                w = w * f31.x;
                v7.w = U_(vu0_mini(B_(w), B_(v1.w)));
                SQ(r6, v7);
            }
        }
    }
    FM_OFF();
    memcpy(c->vu0.vf[12].w, &v12r, 16);
    c->vu0.vi[22] = B_(qq);
}

/* fn_0036fd38(a0 = obj, a1 = item): the look-at targets (alignment weights through the bone's inverse), the
   pendulums (phase, noise, the bones' offsets), the links between two points (stretch limits), the segments' velocity
   damping. The Q register is carried as the original leaves and reads it (a pendulum may read the previous one's). */
void ff12_nfast_0036fd38(R5900Ctx *c)
{
    const u32 o = (u32)c->r[4].d[0], it = (u32)c->r[5].d[0];
    V f31;
    memcpy(&f31, c->vu0.vf[31].w, 16);
    float q = U_(c->vu0.vi[22]);
    ff12_nfast_fam_cnt[2]++;
    FM_ON();
    /* look-ats (64 bytes) */
    {
        const u32 n = LB(it + 40);
        u32 r12 = LW(it + 36);
        for (u32 i = 0; i < n; i++, r12 += 64) {
            if (i) be_at(c, 0x0036fd60u);
            const u32 r11 = r12 + 16;
            if (LB(r12 + 12)) {
                const u32 wb = LW(LW(o + (LB(r12 + 2) ? 12u : 8u))) + LH(r12 + 14) * 656u + 128u;
                const V w0 = LQ(wb), w1 = LQ(wb + 16), w2 = LQ(wb + 32), w3 = LQ(wb + 48);
                /* the inverse: the 3x3 transposed (MMI), the translation -R^T t, w = W's */
                const V i0 = { w0.x, w1.x, w2.x, 0.0f }, i1 = { w0.y, w1.y, w2.y, 0.0f }, i2 = { w0.z, w1.z, w2.z, 0.0f };
                const float tx = (i0.x * w3.x + i1.x * w3.y) + i2.x * w3.z;
                const float ty = (i0.y * w3.x + i1.y * w3.y) + i2.y * w3.z;
                const float tz = (i0.z * w3.x + i1.z * w3.y) + i2.z * w3.z;
                const float z0 = w3.x - w3.x, z1 = w3.y - w3.y, z2 = w3.z - w3.z;
                const V i3 = { z0 - tx, z1 - ty, z2 - tz, w3.w };
                const u32 tb = LW(LW(o + (LB(r12 + 2) ? 12u : 8u))) + LH(r12 + 0) * 656u + 128u;
                V v1 = LQ(r12 + 48), v7 = LQ(tb);
                const V v8 = LQ(r12 + 0);
                const float qa = qrsqrt1((v7.x * v7.x + v7.y * v7.y) + v7.z * v7.z);
                V v6 = mm(i0, i1, i2, i3, v7);
                v7.x *= qa; v7.y *= qa; v7.z *= qa; v7.w *= qa;
                const float qb = qrsqrt1((v6.x * v6.x + v6.y * v6.y) + v6.z * v6.z);
                q = qb;
                v6.x *= qb; v6.y *= qb; v6.z *= qb; v6.w *= qb;
                float w = dot3(v1, v6);
                w = U_(B_(w) & 0x7FFFFFFFu);
                v1.x = v6.x * 1.0f; v1.y = v6.y * 1.0f; v1.z = v6.z * 1.0f;
                w = 1.0f - w;
                w = w * f31.x;
                w = U_(vu0_mini(B_(w), B_(v1.w)));
                v7.w = w * v8.y;
                SQ(r11, v7); SQ(r12 + 48, v1);
            } else {
                const u32 tb = LW(LW(o + (LB(r12 + 2) ? 12u : 8u))) + LH(r12 + 0) * 656u + 128u;
                const V v1 = LQ(r12), v8 = LQ(r12 + 48), v6 = LQ(r11);
                V v7 = LQ(tb);
                const float qa = qrsqrt1((v7.x * v7.x + v7.y * v7.y) + v7.z * v7.z);
                q = qa;
                v7.x *= qa; v7.y *= qa; v7.z *= qa; v7.w *= qa;
                float w = dot3(v7, v6);
                w = U_(B_(w) & 0x7FFFFFFFu);
                w = 1.0f - w;
                w = w * f31.x;
                w = U_(vu0_mini(B_(w), B_(v8.w)));
                v7.w = w * v1.y;
                SQ(r11, v7);
            }
            const u32 m = LB(r12 + 3);
            u32 r4 = LW(r12 + 8);
            for (u32 k = 0; k < m; k++, r4 += 16) {
                if (k) be_at(c, 0x0036ffa8u);
                const u32 e = LW(r4) + 32;
                V v2 = LQ(r11);
                const V v3 = LQ(r4);
                V v1 = LQ(e);
                v2.x = v2.x * v2.w; v2.y = v2.y * v2.w; v2.z = v2.z * v2.w;
                v2.x = v2.x * v3.y; v2.y = v2.y * v3.y; v2.z = v2.z * v3.y;
                v1.x = v1.x + v2.x; v1.y = v1.y + v2.y; v1.z = v1.z + v2.z;
                SQ(e, v1);
            }
        }
    }
    /* pendulums (96 bytes) */
    {
        const u32 n = LB(it + 7);
        u32 r6 = LW(it + 28);
        const float K2PI = U_(0x40c90fdau);
        for (u32 i = 0; i < n; i++, r6 += 96) {
            if (i) be_at(c, 0x00370018u);
            if (LH(r6 + 32) == 0) {
                const u32 w4 = LW(r6 + 4);
                memcpy(hle_ram + ((r6 + 28) & AM), &w4, 4);
            } else {
                if (LB(r6 + 35)) {
                    const u32 sk = bone_sk(o, LB(r6 + 2), LH(r6));
                    V v1 = LQ(r6 + 64), v3 = LQ(sk + 48);
                    const V v2 = LQ(r6 + 80);
                    const V d = { v2.x - v3.x, v2.y - v3.y, v2.z - v3.z, 0 };
                    q = qsqrt((d.x * d.x + d.y * d.y) + d.z * d.z);
                    v1.y = v1.y * q;
                    v1.y = v1.y + v1.x;
                    v3.w = 1.0f * v1.y;
                    SQ(r6 + 80, v3);
                } else {
                    const float one = 1.0f;
                    memcpy(hle_ram + ((r6 + 92) & AM), &one, 4);
                }
                float f0 = LF(r6 + 40) + LF(r6 + 44) * LF(r6 + 92);
                memcpy(hle_ram + ((r6 + 40) & AM), &f0, 4);
                if (K2PI <= f0) {
                    f0 = f0 - K2PI;
                    memcpy(hle_ram + ((r6 + 40) & AM), &f0, 4);
                    const float f1 = LF(r6 + 52);
                    const float a = f1 == 0.0f ? 0.0f : rnd(c, f1);
                    const float a36 = LF(r6 + 48) + a;
                    memcpy(hle_ram + ((r6 + 36) & AM), &a36, 4);
                    const float f1b = LF(r6 + 60);
                    const float b = f1b == 0.0f ? 0.0f : rnd(c, f1b);
                    const float a44 = LF(r6 + 56) + b;
                    memcpy(hle_ram + ((r6 + 44) & AM), &a44, 4);
                    if (a44 < 0.0f) { const u32 z = 0; memcpy(hle_ram + ((r6 + 44) & AM), &z, 4); }
                }
                const float s = sin_t(LF(r6 + 40), 0) * LF(r6 + 36);
                const float a28 = LF(r6 + 4) + s;
                memcpy(hle_ram + ((r6 + 28) & AM), &a28, 4);
            }
            if (LB(r6 + 34)) {
                if (LB(r6 + 35)) {
                    V v1 = LQ(r6 + 64), v4 = LQ(r6 + 16);
                    v1.w = v1.w * q;
                    v1.w = v1.w + v1.z;
                    v4.w = v4.w * v1.w;
                    SQ(r6 + 16, v4);
                } else {
                    const u32 sk = bone_sk(o, LB(r6 + 2), LH(r6));
                    V v1 = LQ(r6 + 64), v4 = LQ(r6 + 16);
                    const V v2 = LQ(r6 + 80), v3 = LQ(sk + 48);
                    const V d = { v2.x - v3.x, v2.y - v3.y, v2.z - v3.z, 0 };
                    q = qsqrt((d.x * d.x + d.y * d.y) + d.z * d.z);
                    v1.w = v1.w * q;
                    v1.w = v1.w + v1.z;
                    v4.w = v4.w * v1.w;
                    SQ(r6 + 80, v3); SQ(r6 + 16, v4);
                }
            }
            const u32 sk = bone_sk(o, LB(r6 + 2), LH(r6));
            V v1 = LQ(r6 + 16);
            const V m = xf3(LQ(sk), LQ(sk + 16), LQ(sk + 32), v1);
            v1.x = m.x * v1.w; v1.y = m.y * v1.w; v1.z = m.z * v1.w;
            u32 r8 = LW(r6 + 8), r9 = LW(r6 + 12);
            for (;;) {
                r9--;
                const u32 r10 = LW(r8);
                const float wgt = LF(r8 + 4);
                V v2 = LQ(r10 + 32);
                v2.x = v2.x + v1.x * wgt; v2.y = v2.y + v1.y * wgt; v2.z = v2.z + v1.z * wgt;
                r8 += 16;
                SQ(r10 + 32, v2);
                if (r9 == 0) break;
                be_at(c, 0x00370318u);
            }
        }
    }
    /* links (32 bytes) */
    {
        const u32 n = LB(it + 3);
        u32 r4 = LW(it + 12);
        const float F4 = U_(0x3f4ccccc), F3 = U_(0xbf4ccccc);
        for (u32 i = 0; i < n; i++, r4 += 32) {
            if (i) be_at(c, 0x00370390u);
            const u32 pa = LW(r4), pb = LW(r4 + 4);
            V v1 = LQ(pa + 16);
            const V v2b = LQ(pb + 16);
            v1.x = v1.x - v2b.x; v1.y = v1.y - v2b.y; v1.z = v1.z - v2b.z;
            float x3 = LF(r4 + 12) * LF(o + 16);
            const float l2 = (v1.x * v1.x + v1.y * v1.y) + v1.z * v1.z;
            q = qsqrt(l2);
            const float len = 0.0f + q;
            q = qdiv(1.0f, len);
            const V v2 = { v1.x * q, v1.y * q, v1.z * q, v1.w * q };
            x3 = x3 - len;
            const float ex = x3;
            float lim;
            if (0.0f < ex) {
                if (!(LH(r4 + 8) & 1)) continue;
                lim = U_(vu0_mini(B_(ex), B_(F4)));
            } else if (ex < 0.0f) {
                if (!(LH(r4 + 8) & 2)) continue;
                lim = U_(vu0_max(B_(ex), B_(F3)));
            } else continue;
            const float f0 = LF(r4 + 16);
            const float f2 = LF(r4 + 20) * (1.0f - f0);
            const float k7 = f0 * ex, k6 = f2 * lim;
            const V v7 = { v2.x * k7, v2.y * k7, v2.z * k7, 0 };
            const V v5 = { v2.x * k6, v2.y * k6, v2.z * k6, 0 };
            V v8 = LQ(pb + 16);
            v8.x = v8.x - v7.x; v8.y = v8.y - v7.y; v8.z = v8.z - v7.z;
            SQ(pb + 16, v8);
            for (int side = 0; side < 2; side++) {
                const u32 r3 = LW(r4 + (side ? 0u : 4u));
                if (LW(r3 + 76) == 0) continue;
                const float f8 = LF(r3 + 64);
                V u7 = LQ(r3 + 32);
                const float d = (u7.x * v2.x + u7.y * v2.y) + u7.z * v2.z;
                V u6 = { v2.x * d, v2.y * d, v2.z * d, 0 };
                u6.x = u7.x - u6.x; u6.y = u7.y - u6.y; u6.z = u7.z - u6.z;
                u6.x *= f8; u6.y *= f8; u6.z *= f8;
                u7.x = u7.x + u6.x; u7.y = u7.y + u6.y; u7.z = u7.z + u6.z;
                SQ(r3 + 32, u7);
            }
            const float f1 = LF(r4 + 24), f0b = LF(r4 + 28);
            V v3 = LQ(LW(r4) + 32), v4 = LQ(LW(r4 + 4) + 32);
            v3.x = v3.x + v5.x * f1; v3.y = v3.y + v5.y * f1; v3.z = v3.z + v5.z * f1;
            v4.x = v4.x - v5.x * f0b; v4.y = v4.y - v5.y * f0b; v4.z = v4.z - v5.z * f0b;
            SQ(LW(r4) + 32, v3); SQ(LW(r4 + 4) + 32, v4);
        }
    }
    /* the segments' velocity damping */
    {
        const u32 n = LB(it + 0);
        u32 r6 = LW(it + 8);
        for (u32 i = 0; i < n; i++, r6 += 64) {
            if (i) be_at(c, 0x003705a0u);
            const u32 ns = LB(r6 + 3);
            u32 r4 = LW(r6 + 4) + 80;
            for (u32 j = 1; j < ns; j++, r4 += 80) {
                if (j > 1) be_at(c, 0x003705c0u);
                const float f1 = LF(r4 + 68);
                V v2 = LQ(r4 + 32);
                v2.x *= f1; v2.y *= f1; v2.z *= f1;
                const float l2 = 0.0f + ((v2.x * v2.x + v2.y * v2.y) + v2.z * v2.z);
                SQ(r4 + 32, v2);
                const float f2 = LF(it + 44);
                if (f2 * f2 < l2) {
                    q = qrsqrt1(l2);
                    v2.x *= q; v2.y *= q; v2.z *= q;
                    v2.x *= f2; v2.y *= f2; v2.z *= f2;
                    SQ(r4 + 32, v2);
                }
                const V v3 = LQ(r6 + 48);
                V v4 = LQ(r4 + 16);
                v2.x = v2.x * v3.x; v2.y = v2.y * v3.y; v2.z = v2.z * v3.z;
                v4.x = v4.x + v2.x; v4.y = v4.y + v2.y; v4.z = v4.z + v2.z;
                SQ(r4 + 16, v4);
            }
        }
    }
    c->vu0.vi[22] = B_(q);
    FM_OFF();
}
