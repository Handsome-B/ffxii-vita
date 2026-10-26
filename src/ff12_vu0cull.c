/* ff12_vu0cull.c - --vu0cull: the environment cull's VU0 micro program (image b, entry 0; work/vu0/ff12_vu0b.lst
   0x000-0x090, ENGINE_MAP 3.4) in plain C for all but the last box of a call.

   The program: XITOP boxes of 10 qw from VU address 8 (material matrix vf28-31, world matrix vf20-23, box min vf17,
   max vf18); 8 corner selectors at VU 0-7. Per box: vf24-27 = material x world; per corner vf04 = sel·min + (1-sel)·max,
   vf05 = vf27 + vf26·z + vf25·y + vf24·x, clipped against w (judgment A) and with z, w scaled by 8 (B). Its code: bit 0
   = some corner's B flags set (outside the 8x guard band), bit 1 = all corners' A flags share a plane (outside). VI01 =
   the codes, 2 bits per box, the unused slots 3.
   Here: the boxes but the last in C with the translated program's operations in its order and operand clamps (the
   game thread's FPU mode and the same compiler flags: the same floats); then the translated program runs on the last
   box alone (copied to VU 8, the data put back), which leaves the registers, flags and ACC as the full run would; the
   counters that depend on the box count (VI01, VI05, VI06, VI08) are set as the full run leaves them.
   --vu0cull 2 (check): the C codes of every box against the full translated run, mismatches logged. */
#include <stdio.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"

int ff12_vu0cull_on;                               /* --vu0cull: 0 off, 1 on, 2 check */
int ff12_vu0b(R5900Ctx *c, uint32_t addr) __attribute__((weak));
static uint64_t st_calls, st_boxes, st_check, st_bad, st_c_us, st_vu_us;
uint64_t hle_plat_pace_now_us(void);

static inline float CL(uint32_t x) { uint32_t v = vu0_clamp(x); float f; memcpy(&f, &v, 4); return f; }
static inline uint32_t BI(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline uint32_t clipj(uint32_t x, uint32_t y, uint32_t z, uint32_t w)
{
    uint32_t a = (w & 0x7F800000u) ? (w & 0x7FFFFFFFu) : 0x007FFFFFu, r = 0;
    if ((x & 0x7FFFFFFFu) > a) r |= (x >> 31) ? 2u : 1u;
    if ((y & 0x7FFFFFFFu) > a) r |= (y >> 31) ? 8u : 4u;
    if ((z & 0x7FFFFFFFu) > a) r |= (z >> 31) ? 32u : 16u;
    return r;
}

/* one box's 2-bit code; q: its 10 qw, s: the corner selectors (clamped) */
static uint32_t box_code(const uint8_t *q, const float s[8][3])
{
    uint32_t w[10][4];
    memcpy(w, q, sizeof w);
    float a[4][4], m[4][4], mn[3], mx[3];
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) a[r][k] = CL(w[r][k]);
    for (int j = 0; j < 4; j++) {                  /* vf24+j = vf28·W.x + vf29·W.y + vf30·W.z + vf31·W.w, W = vf20+j */
        float wx = CL(w[4 + j][0]), wy = CL(w[4 + j][1]), wz = CL(w[4 + j][2]), ww = CL(w[4 + j][3]);
        for (int k = 0; k < 4; k++) {
            float t = a[0][k] * wx;
            t = t + a[1][k] * wy;
            t = t + a[2][k] * wz;
            m[j][k] = t + a[3][k] * ww;
        }
    }
    for (int k = 0; k < 3; k++) { mn[k] = CL(w[8][k]); mx[k] = CL(w[9][k]); }
    uint32_t and_a = 0x3F, or_b = 0;
    for (int c = 0; c < 8; c++) {
        float v4[3], v5[4];
        for (int k = 0; k < 3; k++) {
            float s3 = 1.0f - s[c][k];
            float t = s[c][k] * mn[k];
            v4[k] = t + s3 * mx[k];
        }
        for (int k = 0; k < 4; k++) {
            float t = m[3][k] * 1.0f;
            t = t + m[2][k] * v4[2];
            t = t + m[1][k] * v4[1];
            v5[k] = t + m[0][k] * v4[0];
        }
        and_a &= clipj(BI(v5[0]), BI(v5[1]), BI(v5[2]), BI(v5[3]));
        or_b |= clipj(BI(v5[0]), BI(v5[1]), BI(v5[2] * 8.0f), BI(v5[3] * 8.0f));
    }
    return (or_b ? 1u : 0u) | (and_a ? 2u : 0u);
}

#if defined(__ARM_NEON)
#include <arm_neon.h>
/* NEON (round to nearest, flush to zero: not the FPU mode) with an error bound per value: the same operations on the
   operands' magnitudes give each sum's magnitude bound S; a compare whose two sides lie within 2^-17 (S1 + S2) (far
   above the few-ulp difference of the two rounding modes over these 4-8 operations, the matrix product included)
   is not decided here, nor any operand or result near the float range's ends: 0 = the scalar path decides the box */
/* (A9: every NEON / VFP -> ARM register move stalls the pipeline: the box stays in NEON registers, one move at the
   end) */
static inline uint32x2_t or2(uint32x4_t m) { uint32x2_t v = vorr_u32(vget_low_u32(m), vget_high_u32(m)); return vorr_u32(v, vrev64_u32(v)); }
static inline uint32x2_t and2(uint32x4_t m) { uint32x2_t v = vand_u32(vget_low_u32(m), vget_high_u32(m)); return vand_u32(v, vrev64_u32(v)); }
static inline void bc4(float32x4_t v, float32x4_t o[4])
{
    o[0] = vdupq_lane_f32(vget_low_f32(v), 0); o[1] = vdupq_lane_f32(vget_low_f32(v), 1);
    o[2] = vdupq_lane_f32(vget_high_f32(v), 0); o[3] = vdupq_lane_f32(vget_high_f32(v), 1);
}
/* (float compares are lowered to VFP compares + VMRS under -fno-fast-math: compares here are on the bits of
   non-negative floats, the sign by VTST) */
#define U4(x) vreinterpretq_u32_f32(x)
static uint64_t st_neon, st_scalar, st_fast, st_mat;   /* (st_mat: matrix parts made for --ncull 5's boxes) */
/* the box's matrix part - material x world (m), its magnitudes' product (ma), the 8 rows' exponent-255 flags: the
   same for consecutive boxes with the same 8 quadwords (31 % of the env's boxes), made once for them */
typedef struct { float32x4_t m[4], ma[4]; uint32x4_t bad; } NMat;
static void neon_mat(const uint8_t *q, NMat *M)
{
    uint32x4_t w[8];
    for (int r = 0; r < 8; r++) w[r] = vld1q_u32((const uint32_t *)(const void *)(q + 16 * r));
    uint32x4_t bad = vdupq_n_u32(0), e255 = vdupq_n_u32(0x7F800000u);
    for (int r = 0; r < 8; r++)                    /* exponent 255 (clamped to +-max on the VU): not here */
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(w[r], e255), e255));
    float32x4_t a[4], aa[4];
    for (int r = 0; r < 4; r++) { a[r] = vreinterpretq_f32_u32(w[r]); aa[r] = vabsq_f32(a[r]); }
    for (int j = 0; j < 4; j++) {
        float32x4_t W[4], Wa[4];
        bc4(vreinterpretq_f32_u32(w[4 + j]), W);
        bc4(vabsq_f32(vreinterpretq_f32_u32(w[4 + j])), Wa);
        float32x4_t t = vmulq_f32(a[0], W[0]), ta = vmulq_f32(aa[0], Wa[0]);
        t = vmlaq_f32(t, a[1], W[1]); ta = vmlaq_f32(ta, aa[1], Wa[1]);
        t = vmlaq_f32(t, a[2], W[2]); ta = vmlaq_f32(ta, aa[2], Wa[2]);
        M->m[j] = vmlaq_f32(t, a[3], W[3]); M->ma[j] = vmlaq_f32(ta, aa[3], Wa[3]);
    }
    M->bad = bad;
}
/* the box with its matrix part made: 1 = decided (*code), 0 = the scalar path decides */
static int box_code_neon2(const uint8_t *q, const NMat *M, const uint32_t sm[3][8], uint32_t *code)
{
    uint32x4_t w[10];
    w[8] = vld1q_u32((const uint32_t *)(const void *)(q + 128));
    w[9] = vld1q_u32((const uint32_t *)(const void *)(q + 144));
    uint32x4_t bad = M->bad, e255 = vdupq_n_u32(0x7F800000u);
    for (int r = 8; r < 10; r++) {
        uint32x4_t v = vsetq_lane_u32(0, w[r], 3);
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(v, e255), e255));
    }
    float32x4_t m[4], ma[4];
    for (int j = 0; j < 4; j++) { m[j] = M->m[j]; ma[j] = M->ma[j]; }
    /* the corners as the max corner's image plus the edges' images (P(mx) + sel·m_l (mn_l - mx_l)): fewer dependent
       products than the program's order; the bound covers either order (Bv: |m3| + |m2||mx.z| + |m1||mx.y| +
       |m0||mx.x| + the edges' |m_l| (|mn_l| + |mx_l|), per lane) */
    static const uint32_t XYZ[4] = {~0u, ~0u, ~0u, 0u}, XY[4] = {~0u, ~0u, 0u, 0u};
    float32x4_t mnv = vreinterpretq_f32_u32(w[8]), mxv = vreinterpretq_f32_u32(w[9]);
    float32x4_t mxb[4], dfb[4], sab[4], amx[4], bw[4];
    bc4(mxv, mxb);
    bc4(vsubq_f32(mnv, mxv), dfb);
    bc4(vaddq_f32(vabsq_f32(mnv), vabsq_f32(mxv)), sab);
    bc4(vabsq_f32(mxv), amx);
    float32x4_t P = vmlaq_f32(vmlaq_f32(vmlaq_f32(m[3], m[2], mxb[2]), m[1], mxb[1]), m[0], mxb[0]);
    float32x4_t E0 = vmulq_f32(m[0], dfb[0]), E1 = vmulq_f32(m[1], dfb[1]), E2 = vmulq_f32(m[2], dfb[2]);
    float32x4_t Bv = vmlaq_f32(vmlaq_f32(vmlaq_f32(ma[3], ma[2], amx[2]), ma[1], amx[1]), ma[0], amx[0]);
    Bv = vmlaq_f32(vmlaq_f32(vmlaq_f32(Bv, ma[0], sab[0]), ma[1], sab[1]), ma[2], sab[2]);
    bc4(Bv, bw);
    const float32x4_t tol = vdupq_n_f32(1.0f / 65536.0f);
    const uint32x4_t lo = vdupq_n_u32(0x0DA24260u) /* 1e-30f */, hi = vdupq_n_u32(0x7B967699u) /* 1e36f */;
    const uint32x4_t xyz = vld1q_u32(XYZ), xy = vld1q_u32(XY), sgn = vdupq_n_u32(0x80000000u);
    float32x4_t tB = vmulq_f32(tol, vaddq_f32(Bv, bw[3])), tB8 = vmulq_f32(tol, vaddq_f32(Bv, vmulq_n_f32(bw[3], 8.0f)));
    uint32x4_t and_p = vdupq_n_u32(~0u), and_n = vdupq_n_u32(~0u), or_b = vdupq_n_u32(0);
    uint32x4_t near = vorrq_u32(bad, vcgtq_u32(U4(Bv), hi));
    {   /* boxes decided from the corners' extents (the per-lane min / max over the 8 corners), with a margin 4x the
           corners' own: inside everything (code 0), or past one plane's guard band (code 3); else the corners */
        const uint32x4_t sg = vdupq_n_u32(0x80000000u);
        uint32x4_t n0 = vtstq_u32(U4(E0), sg), n1 = vtstq_u32(U4(E1), sg), n2 = vtstq_u32(U4(E2), sg);
        float32x4_t vmx = vaddq_f32(vaddq_f32(vaddq_f32(P, vreinterpretq_f32_u32(vbicq_u32(U4(E0), n0))),
                                              vreinterpretq_f32_u32(vbicq_u32(U4(E1), n1))),
                                    vreinterpretq_f32_u32(vbicq_u32(U4(E2), n2)));
        float32x4_t vmn = vaddq_f32(vaddq_f32(vaddq_f32(P, vreinterpretq_f32_u32(vandq_u32(U4(E0), n0))),
                                              vreinterpretq_f32_u32(vandq_u32(U4(E1), n1))),
                                    vreinterpretq_f32_u32(vandq_u32(U4(E2), n2)));
        float32x4_t amx_ = vabsq_f32(vmx), amn_ = vabsq_f32(vmn);
        uint32x4_t bigger = vcgtq_u32(U4(amx_), U4(amn_));
        float32x4_t amax = vbslq_f32(bigger, amx_, amn_);                   /* max |v| per lane */
        float32x4_t wlo = vdupq_lane_f32(vget_high_f32(vmn), 1), whi = vdupq_lane_f32(vget_high_f32(vmx), 1);
        uint32x4_t wpos = vcgtq_u32(U4(wlo), vdupq_n_u32(0)) /* wlo > +0: bits, sign clear */, wneg = vtstq_u32(U4(whi), sg);
        wpos = vbicq_u32(wpos, vtstq_u32(U4(wlo), sg));
        float32x4_t awmin = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(wpos, U4(wlo)), vandq_u32(vbicq_u32(wneg, wpos),
                                                  U4(vabsq_f32(whi)))));      /* min |w| (0 when w changes sign) */
        float32x4_t awmax = vdupq_lane_f32(vget_high_f32(amax), 1);         /* max |w| */
        float32x4_t mg = vmulq_n_f32(vaddq_f32(Bv, bw[3]), 1.0f / 16384.0f);
        uint32x4_t in = vcltq_u32(U4(vaddq_f32(amax, mg)), U4(awmin));      /* |x| |y| |z| < |w| at every corner */
        float32x4_t g8 = vaddq_f32(vmulq_n_f32(awmax, 8.0f), mg);
        uint32x4_t outp = vandq_u32(vbicq_u32(vcgtq_u32(U4(vmn), U4(g8)), vtstq_u32(U4(vmn), sg)), xyz);   /* min > 8|w| */
        uint32x4_t outn = vandq_u32(vandq_u32(vcgtq_u32(U4(vabsq_f32(vmx)), U4(g8)), vtstq_u32(U4(vmx), sg)), xyz);   /* max < -8|w| */
        uint32x4_t inx = vorrq_u32(in, vmvnq_u32(xyz));                     /* (lane w: no test) */
        uint32x2_t d = vorr_u32(vand_u32(and2(inx), vdup_n_u32(8)), vand_u32(or2(vorrq_u32(outp, outn)), vdup_n_u32(16)));
        d = vorr_u32(d, vand_u32(or2(near), vdup_n_u32(4)));
        d = vorr_u32(d, vand_u32(or2(vcltq_u32(U4(awmax), lo)), vdup_n_u32(4)));
        uint32_t dv = vget_lane_u32(d, 0);
        if (dv & 4) return 0;
        if (dv & 16) { *code = 3; st_fast++; return 1; }
        if (dv & 8) { *code = 0; st_fast++; return 1; }
    }
    for (int c = 0; c < 8; c++) {
        float32x4_t v = vaddq_f32(P, vreinterpretq_f32_u32(vandq_u32(vld1q_dup_u32(&sm[0][c]), U4(E0))));
        v = vaddq_f32(v, vreinterpretq_f32_u32(vandq_u32(vld1q_dup_u32(&sm[1][c]), U4(E1))));
        v = vaddq_f32(v, vreinterpretq_f32_u32(vandq_u32(vld1q_dup_u32(&sm[2][c]), U4(E2))));
        float32x4_t av = vabsq_f32(v), aw = vdupq_lane_f32(vget_high_f32(av), 1), aw8 = vmulq_n_f32(aw, 8.0f);
        near = vorrq_u32(near, vcltq_u32(U4(aw), lo));
        uint32x4_t gt = vandq_u32(vcgtq_u32(U4(av), U4(aw)), xyz), neg = vtstq_u32(U4(v), sgn);
        and_p = vandq_u32(and_p, vbicq_u32(gt, neg));                       /* A: +x +y +z */
        and_n = vandq_u32(and_n, vandq_u32(gt, neg));                       /* A: -x -y -z */
        or_b = vorrq_u32(or_b, vbslq_u32(xy, vcgtq_u32(U4(av), U4(aw8)), gt));   /* B: x, y against 8w; z as A */
        near = vorrq_u32(near, vandq_u32(xyz, vcleq_u32(U4(vabsq_f32(vsubq_f32(av, aw))), U4(tB))));
        near = vorrq_u32(near, vandq_u32(xy, vcleq_u32(U4(vabsq_f32(vsubq_f32(av, aw8))), U4(tB8))));
    }
    uint32x2_t out = or2(vorrq_u32(and_p, and_n));  /* any plane all out */
    uint32x2_t r = vorr_u32(vand_u32(or2(or_b), vdup_n_u32(1)), vand_u32(out, vdup_n_u32(2)));
    r = vorr_u32(r, vand_u32(or2(near), vdup_n_u32(4)));
    uint32_t v = vget_lane_u32(r, 0);              /* the one move */
    if (v & 4) return 0;
    *code = v;
    return 1;
}
static int box_code_neon(const uint8_t *q, const uint32_t sm[3][8], uint32_t *code)
{
    NMat M;
    neon_mat(q, &M);
    return box_code_neon2(q, &M, sm, code);
}
#endif

/* the call (image b entry 0 loaded): 1 = done here (r: the translated run's result), 0 = not taken */
int ff12_vu0cull(R5900Ctx *c, int *r)
{
    uint32_t n = rt_vu0_itop & 0x3FFu;
    if (!ff12_vu0b || n < 2 || n > 8) return 0;
    uint8_t *vm = rt_vu0_mem;
    float s[8][3];
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) { uint32_t v; memcpy(&v, vm + 16 * k + 4 * l, 4); s[k][l] = CL(v); }
    uint32_t codes = 0, nn = ff12_vu0cull_on == 2 ? n : n - 1;
    uint64_t t0 = hle_plat_pace_now_us();
#if defined(__ARM_NEON)
    int sel01 = 1;                                 /* the selectors 0 / 1: a corner is min or max exactly */
    uint32_t sm[3][8];
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) {
            uint32_t b = BI(s[k][l]);
            sel01 &= b == 0 || b == 0x80000000u || b == 0x3F800000u;
            sm[l][k] = b == 0x3F800000u ? ~0u : 0u;
        }
    {   /* (debug) once, at the 1000th call: 1000 runs of each path on this call's first box, and of its 160-byte copy */
        static int nb;
        if (++nb == 1000 && sel01) {
            uint8_t box[160];
            uint32_t cd = 0, acc = 0;
            uint64_t a0 = hle_plat_pace_now_us();
            for (int k = 0; k < 1000; k++) { box_code_neon(vm + 128, sm, &cd); acc += cd; }
            uint64_t a1 = hle_plat_pace_now_us();
            for (int k = 0; k < 1000; k++) acc += box_code(vm + 128, s);
            uint64_t a2 = hle_plat_pace_now_us();
            for (int k = 0; k < 1000; k++) { memcpy(box, vm + 128, 160); acc += box[k & 127]; }
            uint64_t a3 = hle_plat_pace_now_us();
            for (int k = 0; k < 1000; k++) { box_code_neon(box, sm, &cd); acc += cd; }
            uint64_t a4 = hle_plat_pace_now_us();
            uint32_t x = 0;                        /* calibration: 1M dependent adds (~1 cycle each: 2.3 ms at 444 MHz) */
            for (int k = 0; k < 1000000; k++) __asm__ volatile("add %0, %0, #1" : "+r"(x));
            uint64_t a5 = hle_plat_pace_now_us();
            LOG("VU0CULL bench: 1M dependent adds %llu us (%u)\n", (unsigned long long)(a5 - a4), (unsigned)x);
            LOG("VU0CULL bench (1000 each): NEON %llu us, scalar %llu us, copy from VU memory %llu us, NEON from a stack copy %llu us (%u; VU memory at %p)\n",
                (unsigned long long)(a1 - a0), (unsigned long long)(a2 - a1), (unsigned long long)(a3 - a2),
                (unsigned long long)(a4 - a3), (unsigned)acc, (void *)vm);
        }
    }
    NMat M;
    const uint8_t *mq = NULL;                      /* the box M was made from */
    for (uint32_t i = 0; i < nn; i++) {
        const uint8_t *q = vm + 16 * (8 + 10 * i);
        uint32_t cd;
        if (sel01 && (!mq || memcmp(q, mq, 128)) ) { neon_mat(q, &M); mq = q; }
        if (sel01 && box_code_neon2(q, &M, sm, &cd)) st_neon++;
        else { cd = box_code(q, s); st_scalar++; }
        codes |= cd << (2 * i);
    }
#else
    for (uint32_t i = 0; i < nn; i++) codes |= box_code(vm + 16 * (8 + 10 * i), s) << (2 * i);
#endif
    uint64_t t1 = hle_plat_pace_now_us();
    st_c_us += t1 - t0;
    st_calls++;
    st_boxes += n;
    if (ff12_vu0cull_on == 2) {                    /* check: the full translated run */
        *r = ff12_vu0b(c, 0);
        uint32_t mask = (1u << (2 * n)) - 1u, got = c->vu0.vi[1] & mask;
        st_check++;
        if (got != (codes & mask) && st_bad++ < 20)
            LOG("VU0CULL check: %u boxes, C %04x, VU0 %04x\n", (unsigned)n, (unsigned)(codes & mask), (unsigned)got);
        return 1;
    }
    uint8_t keep[160];
    uint32_t last = 8 + 10 * (n - 1);
    memcpy(keep, vm + 16 * 8, 160);
    memmove(vm + 16 * 8, vm + 16 * last, 160);
    rt_vu0_itop = 1;
    *r = ff12_vu0b(c, 0);
    rt_vu0_itop = n;
    st_vu_us += hle_plat_pace_now_us() - t1;
    memcpy(vm + 16 * 8, keep, 160);
    uint32_t one = c->vu0.vi[1] & 3u;
    c->vu0.vi[1] = (codes | one << (2 * (n - 1)) | 0xFFFFu << (2 * n)) & 0xFFFFu;
    c->vu0.vi[5] = (8u + 10u * n) & 0xFFFFu;
    c->vu0.vi[6] = (1u << (2 * n)) & 0xFFFFu;
    c->vu0.vi[8] = (0xFFFFu << (2 * n)) & 0xFFFFu;
    return 1;
}

/* --ncull 5 (ff12_ncull.c): the VI01 a call on n boxes would leave (the boxes as they would be UNPACKed to VU 8,
   10 qw each; the corner selectors from VU 0-7), without running anything: the codes as above, the unused slots 3.
   known: the boxes (bit i) whose code the caller has (2 bits each at 2 i of kcodes): not computed again */
uint32_t ff12_vu0cull_vi01(const uint8_t *boxes, uint32_t n, uint32_t known, uint32_t kcodes)
{
    const uint8_t *vm = rt_vu0_mem;
    float s[8][3];
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) { uint32_t v; memcpy(&v, vm + 16 * k + 4 * l, 4); s[k][l] = CL(v); }
    uint32_t codes = 0;
    for (uint32_t i = 0; i < n; i++) if (known >> i & 1) codes |= (kcodes >> (2 * i) & 3u) << (2 * i);
#if defined(__ARM_NEON)
    int sel01 = 1;
    uint32_t sm[3][8];
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) {
            uint32_t b = BI(s[k][l]);
            sel01 &= b == 0 || b == 0x80000000u || b == 0x3F800000u;
            sm[l][k] = b == 0x3F800000u ? ~0u : 0u;
        }
    NMat M;
    const uint8_t *mq = NULL;                      /* the box M was made from */
    for (uint32_t i = 0; i < n; i++) {
        if (known >> i & 1) continue;
        const uint8_t *q = boxes + 160 * i;
        uint32_t cd;
        if (sel01 && (!mq || memcmp(q, mq, 128))) { neon_mat(q, &M); mq = q; st_mat++; }
        if (sel01 && box_code_neon2(q, &M, sm, &cd)) st_neon++;
        else { cd = box_code(q, s); st_scalar++; }
        codes |= cd << (2 * i);
    }
#else
    for (uint32_t i = 0; i < n; i++) if (!(known >> i & 1)) codes |= box_code(boxes + 160 * i, s) << (2 * i);
#endif
    return (codes | 0xFFFFu << (2 * n)) & 0xFFFFu;
}

/* every VCALLMS by (image, entry, from VIF0 MSCAL or EE code): calls and XITOP range, logged with the report */
static struct { uint8_t img, vif; uint16_t ent; uint16_t lo, hi; uint64_t n; } vn[32];
static int nvn;
void ff12_vu0_note(int img, uint32_t addr, int vif)
{
    uint32_t it = rt_vu0_itop & 0x3FFu;
    for (int k = 0; k < nvn; k++)
        if (vn[k].img == img && vn[k].ent == addr && vn[k].vif == vif) {
            vn[k].n++;
            if (it < vn[k].lo) vn[k].lo = (uint16_t)it;
            if (it > vn[k].hi) vn[k].hi = (uint16_t)it;
            return;
        }
    if (nvn < 32) { vn[nvn].img = (uint8_t)img; vn[nvn].ent = (uint16_t)addr; vn[nvn].vif = (uint8_t)vif;
                    vn[nvn].lo = vn[nvn].hi = (uint16_t)it; vn[nvn].n = 1; nvn++; }
}

void ff12_vu0cull_report(void)
{
    for (int k = 0; k < nvn; k++)
        LOG("VU0 calls: image %c entry 0x%03x from %s: %llu (XITOP %u-%u)\n", "0bcd?"[vn[k].img < 4 ? vn[k].img : 4],
            vn[k].ent, vn[k].vif ? "VIF0 MSCAL" : "EE VCALLMS", (unsigned long long)vn[k].n, vn[k].lo, vn[k].hi);
    extern uint64_t ff12_vif0_mscal_us, ff12_vif0_data_us;
    LOG("VU0 time: VIF0 data %.1f ms, its MSCALs %.1f ms; --vu0cull C boxes %.1f ms, last box translated %.1f ms\n",
        ff12_vif0_data_us / 1000.0, ff12_vif0_mscal_us / 1000.0, st_c_us / 1000.0, st_vu_us / 1000.0);
#if defined(__ARM_NEON)
    if (st_neon + st_scalar)                       /* (--vu0cull's, and --ncull 5's through ff12_vu0cull_vi01) */
    LOG("VU0CULL boxes: NEON %llu (by the extents %llu), scalar (near a plane / out of range / selectors) %llu; matrix "
        "parts made %llu (--ncull 5)\n", (unsigned long long)st_neon, (unsigned long long)st_fast,
        (unsigned long long)st_scalar, (unsigned long long)st_mat);
#endif
    if (!st_calls) return;
    LOG("VU0CULL (--vu0cull %d): %llu calls, %llu boxes; checked %llu, mismatches %llu\n", ff12_vu0cull_on,
        (unsigned long long)st_calls, (unsigned long long)st_boxes, (unsigned long long)st_check,
        (unsigned long long)st_bad);
}
