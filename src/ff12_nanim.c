/* ff12_nanim.c - agent nanim (2026-10-30): the characters' animation and bone hierarchy as native C.
 * work/nanim/NANIM.md.
 *
 * --nanim N (default 0; host FF12_NANIM):
 *   bit 0 (1): fn_001ae768 (the bone loop of one character: per bone of its order list the parent's world matrix times
 *     the local one - from the quaternion at +416 through fn_001b3438's maths when the bone's flag 0x10 says so - then
 *     the VU0 micro program (image c, entry 0: world = parent x local x bone+560, skinning matrix = world x scale x
 *     bone+336) as native C with the same float operations in the same order (the EE FPU / VU0 model: operands clamped
 *     where the translation clamps them, the FPU mode's round toward zero and flush to zero), the same RAM writes, the
 *     VU0 / FPU / GPR state the original leaves, and its loop back-edges.
 *   2: check (host): every call is run natively on the side, then the original; the bone array, rec+160, the VU0
 *     registers, the FPRs and GPRs compared (counted, the first differences logged).
 *   32: prefetch the bone --nanimpf N (default 2) ahead in the order list: its whole record; 64: the 16 lines the loop
 *     touches (exact: changes nothing but cache state).
 *   4096: the animation sampling fn_001a4be8 native (path B; the rest runs the original): exact; 8192 (host) its
 *     check against the original on a whole-RAM copy; 16384 its VU0 micro call (image c entry 0x50) native, 32768
 *     that compared with the translated program; 65536 prefetch of the channel record 3 ahead and the bone 2 ahead;
 *     131072 the bone products' outputs interleaved (a timing variant; exact either way).
 *   (fast exact loop: the products with trivial operands left out - affine matrices, the identity, scale 1 - bit
 *   1024 turns that off, 2048 compares it with the full products for 200000 bones, any platform.)
 *   8: relaxed (not exact): the micro program's matrix products with NEON's arithmetic (micro_neon; host: micro_rn,
 *     its C model). With 2: the bone array's words that differ from the original's, by ulps (the run continues on
 *     the relaxed results). 16 (Vita): the NEON code compared with the C model under RN + FZ (the first 20000 bones). */
#include "ff12_defaults.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"
#include <math.h>
#include "ff12_eep.h"

typedef uint32_t u32;
typedef uint64_t u64;

int ff12_nanim_opt = -1;
unsigned long long ff12_nanim_lbl[2048];          /* (host debug: FF12_NANIM_LBL) */
static int a_state = -1;
int ff12_nanim_mode(void)
{
    if (a_state >= 0) return a_state;
    const char *e = getenv("FF12_NANIM");
    int m = ff12_nanim_opt >= 0 ? ff12_nanim_opt : e ? atoi(e) : FF12_DEF_NANIM;
    a_state = m < 0 ? 0 : m;
#ifdef HLE_VITA
    if (a_state & 2) a_state &= ~2;
#endif
    if (a_state) LOG("NANIM: --nanim %d: the bone loop fn_001ae768 %s%s\n", a_state,
                     (a_state & 2) ? "native and checked against the original" : "native",
                     (a_state & 8) ? ", its matrix products with NEON arithmetic (round to nearest, not exact)" : " (exact)");
    return a_state;
}

static inline u32 cl_(u32 x) { return vu0_clamp(x); }
static inline float U_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 B_(float f) { u32 u; memcpy(&u, &f, 4); return u; }
#define CLF(x) U_(cl_(x))
static inline void lq_(u32 a, u32 w[4]) { memcpy(w, hle_ram + (a & (HLE_RAM_SIZE - 1) & ~15u), 16); }
static inline void sq_(u32 a, const u32 w[4]) { memcpy(hle_ram + (a & (HLE_RAM_SIZE - 1) & ~15u), w, 16); }
static inline int32_t lh_(u32 a) { return (int16_t)gh(a); }
static inline u64 gd_(u32 a) { u64 v; memcpy(&v, hle_ram + (a & (HLE_RAM_SIZE - 1)), 8); return v; }
static inline void sd__(u32 a, u64 v) { memcpy(hle_ram + (a & (HLE_RAM_SIZE - 1)), &v, 8); }

/* the VU0 micro program (image c, entry 0) on a register file (ff12_vu0c_e000, op for op): the clamped operands
   read once into locals, the products unrolled (the same operations in the same order: acc = a0 b0; acc += a1 b1;
   acc += a2 b2; r = acc + a3 b3, each rounded) */
#define UNR _Pragma("GCC unroll 16")
static inline __attribute__((always_inline)) void micro_e000(R5900VU0 *v)
{
    u32 (*vf)[4] = (u32 (*)[4])v->vf;
    float a[4][4], b[4][4], m[4][4], t[4][4], sc[4];
    UNR for (int k = 0; k < 16; k++) {
        a[k >> 2][k & 3] = CLF(vf[4 + (k >> 2)][k & 3]);
        b[k >> 2][k & 3] = CLF(vf[8 + (k >> 2)][k & 3]);
        m[k >> 2][k & 3] = CLF(vf[12 + (k >> 2)][k & 3]);
        t[k >> 2][k & 3] = CLF(vf[20 + (k >> 2)][k & 3]);
    }
    UNR for (int l = 0; l < 4; l++) sc[l] = CLF(vf[16][l]);
    float p[4][4], w[4][4], q[4][4], o[4][4], acc[4];
    UNR for (int k = 0; k < 16; k++) {             /* 001-010: vf24+j = vf4..7 x vf(8+j) */
        const int j = k >> 2, l = k & 3;
        float x = a[0][l] * b[j][0];
        x = x + a[1][l] * b[j][1];
        x = x + a[2][l] * b[j][2];
        p[j][l] = x + a[3][l] * b[j][3];
    }
    UNR for (int k = 0; k < 16; k++) {             /* 011-020: vf4..7 = vf24..27 x vf12..15 */
        const int j = k >> 2, l = k & 3;
        float x = p[0][l] * m[j][0];
        x = x + p[1][l] * m[j][1];
        x = x + p[2][l] * m[j][2];
        w[j][l] = x + p[3][l] * m[j][3];
    }
    UNR for (int k = 0; k < 16; k++) q[k >> 2][k & 3] = w[k >> 2][k & 3] * sc[k >> 2];   /* 021-024 */
    UNR for (int k = 0; k < 16; k++) {             /* 025-034: vf28+j = vf24..27 x vf(20+j) */
        const int j = k >> 2, l = k & 3;
        float x = q[0][l] * t[j][0];
        x = x + q[1][l] * t[j][1];
        x = x + q[2][l] * t[j][2];
        if (j == 3) acc[l] = x;
        o[j][l] = x + q[3][l] * t[j][3];
    }
    memcpy(vf[4], w, 64);
    memcpy(vf[24], q, 64);
    memcpy(vf[28], o, 64);
    memcpy(v->acc.w, acc, 16);
    u32 mac = 0;
    UNR for (int l = 0; l < 4; l++) {
        u32 r = B_(o[3][l]), sh = 3u - (u32)l;
        mac |= (((r & 0x7FFFFFFFu) == 0) << sh) | ((r >> 31) << (4 + sh));
    }
    v->vi[17] = mac;
    v->vi[26] = 0x39u;
}

/* --nanim bit 3 (8): the same products with NEON's arithmetic (round to nearest, flush to zero, no clamps; VMLA is not
   fused: product rounded, then the sum) - not exact: check mode counts the outputs' differences in ulps.
   micro_rn: plain C under round-to-nearest + FTZ/DAZ (the host's model of the NEON code, and its reference on the
   Vita self-test); micro_neon: the Vita's. Same operation order as micro_e000. */
#if defined(__arm__)
static unsigned rn_on(void)
{
    unsigned c, n;
    __asm__ volatile("vmrs %0, fpscr" : "=r"(c));
    n = (c & ~(3u << 22)) | (1u << 24);
    __asm__ volatile("vmsr fpscr, %0" : : "r"(n) : "memory");
    return c;
}
static void rn_off(unsigned c) { __asm__ volatile("vmsr fpscr, %0" : : "r"(c) : "memory"); }
#elif defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
static unsigned rn_on(void) { unsigned c = _mm_getcsr(); _mm_setcsr((c & ~0x6000u) | 0x8040u); return c; }
static void rn_off(unsigned c) { _mm_setcsr(c); }
#else
static unsigned rn_on(void) { return 0; }
static void rn_off(unsigned c) { (void)c; }
#endif
static void __attribute__((noinline)) micro_rn_body(R5900VU0 *v)
{
    float (*vf)[4] = (float (*)[4])v->vf;
    float acc[4], r24[4][4], w4[4][4], r28[4];
    for (int j = 0; j < 4; j++) {
        const float *t = vf[8 + j];
        for (int l = 0; l < 4; l++) acc[l] = vf[4][l] * t[0];
        for (int l = 0; l < 4; l++) acc[l] = acc[l] + vf[5][l] * t[1];
        for (int l = 0; l < 4; l++) acc[l] = acc[l] + vf[6][l] * t[2];
        for (int l = 0; l < 4; l++) r24[j][l] = acc[l] + vf[7][l] * t[3];
    }
    for (int j = 0; j < 4; j++) {
        const float *t = vf[12 + j];
        for (int l = 0; l < 4; l++) acc[l] = r24[0][l] * t[0];
        for (int l = 0; l < 4; l++) acc[l] = acc[l] + r24[1][l] * t[1];
        for (int l = 0; l < 4; l++) acc[l] = acc[l] + r24[2][l] * t[2];
        for (int l = 0; l < 4; l++) w4[j][l] = acc[l] + r24[3][l] * t[3];
    }
    for (int j = 0; j < 4; j++) for (int l = 0; l < 4; l++) r24[j][l] = w4[j][l] * vf[16][j];
    memcpy(vf[4], w4, 64);
    memcpy(vf[24], r24, 64);
    u32 mac = 0;
    for (int j = 0; j < 4; j++) {
        const float *t = vf[20 + j];
        for (int l = 0; l < 4; l++) acc[l] = r24[0][l] * t[0];
        for (int l = 0; l < 4; l++) acc[l] = acc[l] + r24[1][l] * t[1];
        for (int l = 0; l < 4; l++) acc[l] = acc[l] + r24[2][l] * t[2];
        for (int l = 0; l < 4; l++) r28[l] = acc[l] + r24[3][l] * t[3];
        memcpy(vf[28 + j], r28, 16);
    }
    for (int l = 0; l < 4; l++) {
        u32 r = B_(r28[l]), sh = 3u - (u32)l;
        mac |= (((r & 0x7FFFFFFFu) == 0) << sh) | ((r >> 31) << (4 + sh));
    }
    memcpy(v->acc.w, acc, 16);
    v->vi[17] = mac;
    v->vi[26] = 0x39u;
}
static void micro_rn(R5900VU0 *v) { unsigned m = rn_on(); micro_rn_body(v); rn_off(m); }
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define NA_NEON 1
static inline float32x4_t mm4(float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3, float32x4_t t,
                              float32x4_t *acc)
{
    float32x2_t lo = vget_low_f32(t), hi = vget_high_f32(t);
    float32x4_t x = vmulq_lane_f32(a0, lo, 0);
    x = vmlaq_lane_f32(x, a1, lo, 1);
    x = vmlaq_lane_f32(x, a2, hi, 0);
    *acc = x;
    return vmlaq_lane_f32(x, a3, hi, 1);
}
static void micro_neon(R5900VU0 *v)
{
    float *vf = (float *)v->vf;
#define VQ(i) vld1q_f32(vf + 4 * (i))
    float32x4_t a0 = VQ(4), a1 = VQ(5), a2 = VQ(6), a3 = VQ(7), acc;
    float32x4_t p0 = mm4(a0, a1, a2, a3, VQ(8), &acc), p1 = mm4(a0, a1, a2, a3, VQ(9), &acc);
    float32x4_t p2 = mm4(a0, a1, a2, a3, VQ(10), &acc), p3 = mm4(a0, a1, a2, a3, VQ(11), &acc);
    float32x4_t w0 = mm4(p0, p1, p2, p3, VQ(12), &acc), w1 = mm4(p0, p1, p2, p3, VQ(13), &acc);
    float32x4_t w2 = mm4(p0, p1, p2, p3, VQ(14), &acc), w3 = mm4(p0, p1, p2, p3, VQ(15), &acc);
    float32x4_t s = VQ(16);
    float32x2_t slo = vget_low_f32(s), shi = vget_high_f32(s);
    float32x4_t q0 = vmulq_lane_f32(w0, slo, 0), q1 = vmulq_lane_f32(w1, slo, 1);
    float32x4_t q2 = vmulq_lane_f32(w2, shi, 0), q3 = vmulq_lane_f32(w3, shi, 1);
    vst1q_f32(vf + 16, w0); vst1q_f32(vf + 20, w1); vst1q_f32(vf + 24, w2); vst1q_f32(vf + 28, w3);
    vst1q_f32(vf + 96, q0); vst1q_f32(vf + 100, q1); vst1q_f32(vf + 104, q2); vst1q_f32(vf + 108, q3);
    float32x4_t o0 = mm4(q0, q1, q2, q3, VQ(20), &acc), o1 = mm4(q0, q1, q2, q3, VQ(21), &acc);
    float32x4_t o2 = mm4(q0, q1, q2, q3, VQ(22), &acc), o3 = mm4(q0, q1, q2, q3, VQ(23), &acc);
    vst1q_f32(vf + 112, o0); vst1q_f32(vf + 116, o1); vst1q_f32(vf + 120, o2); vst1q_f32(vf + 124, o3);
    vst1q_f32((float *)v->acc.w, acc);
#undef VQ
    u32 mac = 0;
    for (int l = 0; l < 4; l++) {
        u32 r = v->vf[31].w[l], sh = 3u - (u32)l;
        mac |= (((r & 0x7FFFFFFFu) == 0) << sh) | ((r >> 31) << (4 + sh));
    }
    v->vi[17] = mac;
    v->vi[26] = 0x39u;
}
#else
#define NA_NEON 0
#endif
static u64 n_test[2];                              /* Vita self-test (--nanim 24): bones compared, NEON != C model */
static void micro_relaxed(R5900VU0 *v, int m)
{
#if NA_NEON
    if ((m & 16) && n_test[0] < 20000) {           /* the NEON code against the C model under RN + FZ */
        R5900VU0 w = *v;
        micro_rn(&w);
        micro_neon(v);
        n_test[0]++;
        if (memcmp(&w, v, sizeof w)) {
            if (n_test[1]++ < 8) {
                const u32 *a = (const u32 *)v, *b = (const u32 *)&w;
                size_t i = 0;
                while (a[i] == b[i]) i++;
                LOG("NANIM neon test: word %u: NEON %08x model %08x\n", (unsigned)i, a[i], b[i]);
            }
        }
        return;
    }
    (void)m;
    micro_neon(v);
#else
    (void)m;
    micro_rn(v);
#endif
}

/* VU0 macro FMAC (the runtime's vu0_fmac: clamped operands and result) on a register file */
enum { M_ADD, M_MUL, M_MADD };
static void fm(R5900VU0 *v, int op, int d, unsigned dest, int s, int t, int bc)
{
    u32 r[4] = {0, 0, 0, 0};
    for (int l = 0; l < 4; l++) {
        if (!(dest & (8u >> l))) continue;
        u32 sv = s ? v->vf[s].w[l] : (l == 3 ? 0x3F800000u : 0u);
        int tl = bc < 0 ? l : bc;
        u32 tv = t ? v->vf[t].w[tl] : (tl == 3 ? 0x3F800000u : 0u);
        float x = U_(cl_(sv)), y = U_(cl_(tv)), z;
        if (op == M_ADD) z = x + y;
        else if (op == M_MUL) z = x * y;
        else { float p = x * y; z = U_(cl_(v->acc.w[l])) + p; }
        r[l] = cl_(B_(z));
    }
    u32 *w = d < 0 ? v->acc.w : v->vf[d].w;
    for (int l = 0; l < 4; l++) if (dest & (8u >> l)) w[l] = r[l];
}

/* fn_001b3438 (quaternion at q -> 4x4 matrix at m), its FPU registers as it leaves them */
static void quat_mat(u32 *fpr, u32 *fcr31, u32 m, u32 q)
{
    u32 f11 = gw(q), f5 = gw(q + 4), f0 = fpu_mul(f11, f11), f9 = gw(q + 8), f3 = fpu_mul(f5, f5), f8 = gw(q + 12);
    u32 f1 = fpu_mul(f9, f9), f2 = fpu_mul(f8, f8), f4 = 0;
    f0 = fpu_add(f0, f3);
    f0 = fpu_add(f0, f1);
    f1 = fpu_add(f0, f2);
    int cnd = U_(f4) < U_(f1);
    if (cnd) *fcr31 |= FCR31_C; else *fcr31 &= ~FCR31_C;
    u32 f6 = f4;
    if (cnd) { f0 = 0x40000000u; f6 = fpu_div(f0, f1); }
    f0 = fpu_mul(f5, f6);
    u32 f7 = 0x3f800000u;
    f1 = fpu_mul(f9, f6);
    sw_(m + 12, 0);
    f4 = fpu_mul(f11, f6);
    sw_(m + 28, 0); sw_(m + 44, 0);
    f2 = fpu_mul(f5, f0);
    sw_(m + 48, 0);
    f9 = fpu_mul(f9, f1);
    sw_(m + 52, 0);
    f3 = fpu_mul(f11, f4);
    sw_(m + 56, 0);
    u32 f10 = fpu_mul(f8, f1);
    sw_(m + 60, f7);
    f6 = fpu_mul(f11, f1);
    f4 = fpu_mul(f8, f4);
    f1 = fpu_mul(f5, f1);
    f8 = fpu_mul(f8, f0);
    f5 = fpu_add(f3, f9);
    f0 = fpu_mul(f11, f0);
    f3 = fpu_add(f3, f2);
    f2 = fpu_add(f2, f9);
    u32 f12 = fpu_add(f1, f4);
    f11 = fpu_sub(f6, f8);
    f9 = fpu_add(f0, f10);
    f2 = fpu_sub(f7, f2);
    f5 = fpu_sub(f7, f5);
    sw_(m + 36, f12);
    f3 = fpu_sub(f7, f3);
    sw_(m + 32, f11);
    f0 = fpu_sub(f0, f10);
    sw_(m + 16, f9);
    f6 = fpu_add(f6, f8);
    sw_(m + 0, f2);
    f1 = fpu_sub(f1, f4);
    sw_(m + 20, f5);
    sw_(m + 40, f3);
    sw_(m + 4, f0);
    sw_(m + 8, f6);
    sw_(m + 24, f1);
    fpr[0] = f0; fpr[1] = f1; fpr[2] = f2; fpr[3] = f3; fpr[4] = f4; fpr[5] = f5; fpr[6] = f6; fpr[7] = f7;
    fpr[8] = f8; fpr[9] = f9; fpr[10] = f10; fpr[11] = f11; fpr[12] = f12;
}

int ff12_nanim_pf = 2;                              /* --nanimpf N: bones ahead (bits 32 / 64) */
static int img_c(void);
static u64 a_cnt[8];                               /* calls, bones, quaternion bones */

/* ---- the fast exact loop (--nanim bit 0 when no bone of the list takes the quaternion path): the micro program's
   inputs read straight from RAM; the VU0 operand clamp skipped when none of the 68 input words needs it (exponent 255,
   or exponent 0 with a mantissa: the clamp is the identity on every other word); the VU0 registers written once, for
   the last bone (each bone's micro call overwrites them). The same float operations in the same order as
   micro_e000. */
static inline int words_clean(const uint8_t *p)    /* 4 words at p (16-byte aligned): no clamp needed */
{
#if NA_NEON
    uint32x4_t v = vld1q_u32((const uint32_t *)p), e = vandq_u32(v, vdupq_n_u32(0x7F800000u));
    uint32x4_t bad = vorrq_u32(vceqq_u32(e, vdupq_n_u32(0x7F800000u)),
                               vandq_u32(vceqq_u32(e, vdupq_n_u32(0)), vtstq_u32(v, vdupq_n_u32(0x007FFFFFu))));
    uint32x2_t r = vorr_u32(vget_low_u32(bad), vget_high_u32(bad));
    return (vget_lane_u32(r, 0) | vget_lane_u32(r, 1)) == 0;
#else
    u32 bad = 0;
    for (int k = 0; k < 4; k++) {
        u32 x; memcpy(&x, p + 4 * k, 4);
        u32 e = x & 0x7F800000u;
        bad |= (e == 0x7F800000u) | ((e == 0) & ((x << 1) != 0));
    }
    return !bad;
#endif
}
/* the products on input words (a: parent VF4-7, b: local VF8-11, m: VF12-15, s: VF16, t: VF20-23), cl: clamp them */
static inline __attribute__((always_inline)) void prod3(const float *A, const float *B, const float *M, const float *S,
                                                        const float *T, float W[4][4], float Q[4][4], float O[4][4],
                                                        float acc[4])
{
    float P[4][4];
    UNR for (int k = 0; k < 16; k++) {
        const int j = k >> 2, l = k & 3;
        float x = A[l] * B[4 * j];
        x = x + A[4 + l] * B[4 * j + 1];
        x = x + A[8 + l] * B[4 * j + 2];
        P[j][l] = x + A[12 + l] * B[4 * j + 3];
    }
    UNR for (int k = 0; k < 16; k++) {
        const int j = k >> 2, l = k & 3;
        float x = P[0][l] * M[4 * j];
        x = x + P[1][l] * M[4 * j + 1];
        x = x + P[2][l] * M[4 * j + 2];
        W[j][l] = x + P[3][l] * M[4 * j + 3];
    }
    UNR for (int k = 0; k < 16; k++) Q[k >> 2][k & 3] = W[k >> 2][k & 3] * S[k >> 2];
    UNR for (int k = 0; k < 16; k++) {
        const int j = k >> 2, l = k & 3;
        float x = Q[0][l] * T[4 * j];
        x = x + Q[1][l] * T[4 * j + 1];
        x = x + Q[2][l] * T[4 * j + 2];
        if (j == 3) acc[l] = x;
        O[j][l] = x + Q[3][l] * T[4 * j + 3];
    }
}
/* the same products, exact, with the work the operands make trivial left out (K, host golden 4: the local matrix
   and +336 are affine - their w column 0 0 0 1 - in every bone, +560 is the identity in 94 %, the scale 1 1 1 1 in
   93 %). Under round toward zero + flush to zero: a * 1 = a, a * 0 = a zero with a's sign, x + (+-0) = x for x != 0,
   and a sum of zeros is -0 only when all are -0 (IEEE: +0 for opposite signs in every mode but toward -inf). So
   x + a * 0 -> x, or the zero by the signs when x is a zero; the identity product -> P, or the zero by the four
   signs when P is a zero. Bit-exact with prod3 (checked with --nanim 3). */
static inline float zs2(float x, float a)          /* x + a * 0 */
{
    u32 bx = B_(x);
    return (bx << 1) ? x : U_((bx & B_(a)) & 0x80000000u);
}
static inline int no_zero(const float *p, int n)   /* none of the n (4k) values is +-0 */
{
#if NA_NEON
    uint32x4_t m = vdupq_n_u32(~0u);
    for (int k = 0; k < n; k += 4) m = vandq_u32(m, vtstq_u32(vld1q_u32((const uint32_t *)(p + k)), vdupq_n_u32(0x7FFFFFFFu)));
    uint32x2_t r = vand_u32(vget_low_u32(m), vget_high_u32(m));
    return (vget_lane_u32(r, 0) & vget_lane_u32(r, 1)) != 0;
#else
    for (int k = 0; k < n; k++) if (!(B_(p[k]) << 1)) return 0;
    return 1;
#endif
}
/* the products in step order across the 16 (12) outputs - each output's own operations and their order unchanged
   (acc = a0 b0; acc + a1 b1; ...): independent chains back to back, so the in-order VFP pipelines them instead of
   waiting on each multiply-accumulate's latency */
static inline __attribute__((always_inline)) void mul_aff_il(const float *A, const float *B, float P[4][4], float *acc)
{
    float x[16] __attribute__((aligned(16)));
    UNR for (int k = 0; k < 16; k++) x[k] = A[k & 3] * B[4 * (k >> 2)];
    UNR for (int k = 0; k < 16; k++) x[k] = x[k] + A[4 + (k & 3)] * B[4 * (k >> 2) + 1];
    UNR for (int k = 0; k < 16; k++) x[k] = x[k] + A[8 + (k & 3)] * B[4 * (k >> 2) + 2];
    if (acc) memcpy(acc, x + 12, 16);
    UNR for (int l = 0; l < 4; l++) P[3][l] = x[12 + l] + A[12 + l];   /* column 3: its w term is a * 1 */
    if (no_zero(x, 12)) memcpy(P, x, 48);         /* columns 0-2: the w term a * 0 leaves a non-zero x */
    else UNR for (int k = 0; k < 12; k++) P[k >> 2][k & 3] = zs2(x[k], A[12 + (k & 3)]);
}
/* (the default: each output's chain in turn, the zero test per output - measured fastest on the device: build 0632
   math part 2.16 ms vs 3.0-3.2 with the interleaved order or a NEON zero test over stored outputs) */
static inline __attribute__((always_inline)) void mul_aff_seq(const float *A, const float *B, float P[4][4], float *acc)
{
    UNR for (int k = 0; k < 12; k++) {             /* columns 0-2: the w term is a * 0 */
        const int j = k >> 2, l = k & 3;
        float x = A[l] * B[4 * j];
        x = x + A[4 + l] * B[4 * j + 1];
        x = x + A[8 + l] * B[4 * j + 2];
        P[j][l] = zs2(x, A[12 + l]);
    }
    UNR for (int l = 0; l < 4; l++) {              /* column 3: its w term is a * 1 */
        float x = A[l] * B[12];
        x = x + A[4 + l] * B[13];
        x = x + A[8 + l] * B[14];
        if (acc) acc[l] = x;
        P[3][l] = x + A[12 + l];
    }
}
#define mul_aff(A, B, P, acc) do { if (a_state & 131072) mul_aff_il(A, B, P, acc); else mul_aff_seq(A, B, P, acc); } while (0)
static inline __attribute__((always_inline)) int is_aff(const uint8_t *m)   /* w column 0 0 0 1 */
{
    u32 w0, w1, w2, w3;
    memcpy(&w0, m + 12, 4); memcpy(&w1, m + 28, 4); memcpy(&w2, m + 44, 4); memcpy(&w3, m + 60, 4);
    return (w0 | w1 | w2) == 0 && w3 == 0x3F800000u;
}
static inline __attribute__((always_inline)) int is_ident(const uint8_t *m)   /* (no library memcmp: inline words) */
{
    u32 w[16];
    memcpy(w, m, 64);
    u32 d = (w[0] ^ 0x3F800000u) | w[1] | w[2] | w[3] | w[4] | (w[5] ^ 0x3F800000u) | w[6] | w[7] | w[8] | w[9] |
            (w[10] ^ 0x3F800000u) | w[11] | w[12] | w[13] | w[14] | (w[15] ^ 0x3F800000u);
    return d == 0;
}
static inline __attribute__((always_inline)) int is_one4(const uint8_t *m)
{
    u32 w[4];
    memcpy(w, m, 16);
    return ((w[0] ^ 0x3F800000u) | (w[1] ^ 0x3F800000u) | (w[2] ^ 0x3F800000u) | (w[3] ^ 0x3F800000u)) == 0;
}
static u64 s_cnt[4], t_cnt[2];                     /* t_cnt: --nanim bit 11 self-test: bones, differing */                               /* the sparse path: bones, +560 identity, scale 1 */
static inline __attribute__((always_inline)) int prod3_sparse(const uint8_t *pa, const uint8_t *pb, const uint8_t *pm,
                                                              const uint8_t *ps, const uint8_t *pt, float W[4][4],
                                                              float Q[4][4], float O[4][4], float acc[4])
{
    if (!is_aff(pb) || !is_aff(pt)) return 0;
    float A[16], B[16], P[4][4], T[16];
    memcpy(A, pa, 64); memcpy(B, pb, 64); memcpy(T, pt, 64);
    mul_aff(A, B, P, NULL);
    s_cnt[0]++;
    if (is_ident(pm)) {                            /* W = P x I */
        s_cnt[1]++;
        UNR for (int l = 0; l < 4; l++) {
            u32 sg = B_(P[0][l]) & B_(P[1][l]) & B_(P[2][l]) & B_(P[3][l]) & 0x80000000u;
            UNR for (int j = 0; j < 4; j++) W[j][l] = (B_(P[j][l]) << 1) ? P[j][l] : U_(sg);
        }
    } else {
        float M[16];
        memcpy(M, pm, 64);
        UNR for (int k = 0; k < 16; k++) {
            const int j = k >> 2, l = k & 3;
            float x = P[0][l] * M[4 * j];
            x = x + P[1][l] * M[4 * j + 1];
            x = x + P[2][l] * M[4 * j + 2];
            W[j][l] = x + P[3][l] * M[4 * j + 3];
        }
    }
    if (is_one4(ps)) { s_cnt[2]++; memcpy(Q, W, 64); }
    else {
        float S[4];
        memcpy(S, ps, 16);
        UNR for (int k = 0; k < 16; k++) Q[k >> 2][k & 3] = W[k >> 2][k & 3] * S[k >> 2];
    }
    mul_aff((const float *)Q, T, O, acc);
    return 1;
}

static u64 f_cnt[2];                               /* bones by the fast loop, of them with clamped inputs */
static void bones_fast(R5900Ctx *c, int mode)
{
    R5900VU0 *v = &c->vu0;
    const u32 rec = (u32)c->r[4].d[0];
    const int32_t i0 = lh_(rec + 136), n = lh_(rec + 138);
    const u32 bones = gw(rec + 132), oth = gw(rec + 12);
    const u32 r30 = oth ? gw(oth + 132) : 0, r22 = bones + 496;
    u32 r20 = bones + 656u * (u32)i0, r7 = 0, r8 = 0, r16 = 0;
    float W[4][4], Q[4][4], O[4][4], acc[4];
    u32 last[17][4];                               /* the last bone's input words (the VU0 registers it leaves) */
    a_cnt[0]++;
    EEP_SUB(EEP_S_NA_HEAD);
    for (int32_t j = 0; j < n; j++) {
        ff12_eep_sub = EEP_S_NA_HEAD;
        int32_t bi = lh_(r20);
        if ((mode & 96) && j + ff12_nanim_pf < n) {
            const uint8_t *nb = hle_ram + ((bones + 656u * (u32)lh_(r20 + 2u * (u32)ff12_nanim_pf)) & (HLE_RAM_SIZE - 1));
            if (mode & 64) {
                static const uint16_t L[] = {0, 32, 64, 96, 128, 160, 192, 224, 256, 320, 352, 384, 544, 576, 608, 640};
                for (unsigned k = 0; k < sizeof L / sizeof L[0]; k++) __builtin_prefetch(nb + L[k], 1, 0);
            } else
                for (int o = 0; o < 656; o += 32) __builtin_prefetch(nb + o, 1, 0);
        }
        r16 = bones + 656u * (u32)bi;
        u64 fl = gd_(rec + 160);
        sw_(r16 + 644, ((fl & (0xF000ull << 44)) != (0x8000ull << 41)) ? r16 + 64 : r16);
        int32_t p = lh_(r16 + 624);
        u32 r17 = bones + 656u * (u32)p + 128;
        if (p == -1) {
            int32_t p2 = lh_(r16 + 630);
            r17 = r22;
            if (p2 != -1 && r30) r17 = r30 + 656u * (u32)p2 + 128;
        }
        if (r7) {                                  /* the previous bone's results (the original's order) */
            sq_(r7 + 16, (const u32 *)W[1]); sq_(r7 + 32, (const u32 *)W[2]); sq_(r7 + 48, (const u32 *)W[3]);
            sq_(r8, (const u32 *)O[0]); sq_(r8 + 16, (const u32 *)O[1]); sq_(r8 + 32, (const u32 *)O[2]);
            sq_(r8 + 48, (const u32 *)O[3]);
            sq_(r7, (const u32 *)W[0]);
        }
#define QP(a) (hle_ram + ((a) & (HLE_RAM_SIZE - 1) & ~15u))
        const uint8_t *pa = QP(r17), *pb = QP(r16 + 192), *pm = QP(r16 + 560), *ps = QP(r16 + 256), *pt = QP(r16 + 336);
        const uint8_t *src[17] = {pa, pa + 16, pa + 32, pa + 48, pb, pb + 16, pb + 32, pb + 48,
                                  pm, pm + 16, pm + 32, pm + 48, ps, pt, pt + 16, pt + 32, pt + 48};
        ff12_eep_sub = EEP_S_NA_LOAD;
        int clean = 1;
        for (int k = 0; k < 17; k++) clean &= words_clean(src[k]);
        ff12_eep_sub = EEP_S_NA_MATH;
        if (mode & 512) clean = 0;                 /* (test: the clamped path always) */
        if (j + 1 == n || !clean) for (int k = 0; k < 17; k++) memcpy(last[k], src[k], 16);
#ifndef HLE_VITA
        {   /* (debug FF12_NANIM_DIAG) how often the matrices are the identity / the scale is 1 */
            static int dg = -1;
            static u64 dc[8];
            if (dg < 0) dg = getenv("FF12_NANIM_DIAG") != NULL;
            if (dg) {
                static const float I[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}, one[4] = {1,1,1,1};
                dc[0]++;
                dc[1] += !memcmp(pm, I, 64); dc[2] += !memcmp(pt, I, 64); dc[3] += !memcmp(ps, one, 16);
                dc[4] += !memcmp(pb, I, 64);
                {   /* affine: the columns' w = 0, 0, 0, 1 */
                    u32 w[4], z[4];
                    for (int k = 0; k < 4; k++) { memcpy(&w[k], pb + 16 * k + 12, 4); memcpy(&z[k], pt + 16 * k + 12, 4); }
                    dc[5] += (w[0] | w[1] | w[2]) == 0 && w[3] == 0x3F800000u;
                    dc[6] += (z[0] | z[1] | z[2]) == 0 && z[3] == 0x3F800000u;
                    u32 aw[4]; for (int k = 0; k < 4; k++) memcpy(&aw[k], pa + 16 * k + 12, 4);
                    dc[7] += (aw[0] | aw[1] | aw[2]) == 0 && aw[3] == 0x3F800000u;
                }
                if (dc[0] % 200000 == 0)
                    LOG("NANIM diag: bones %llu: VF12-15 (+560) identity %llu VF20-23 (+336) identity %llu, "
                        "VF16 (+256) = 1 %llu, local identity %llu; affine (w column 0 0 0 1): local %llu, +336 %llu, parent %llu\n",
                        (unsigned long long)dc[0], (unsigned long long)dc[1],
                        (unsigned long long)dc[2], (unsigned long long)dc[3], (unsigned long long)dc[4],
                        (unsigned long long)dc[5], (unsigned long long)dc[6], (unsigned long long)dc[7]);
            }
        }
#endif
        if (clean && !(mode & 1024) && prod3_sparse(pa, pb, pm, ps, pt, W, Q, O, acc)) {
            if ((mode & 2048) && t_cnt[0] < 200000) {   /* (self-test, any platform: the full products agree) */
                float A[16], B[16], M[16], S[4], T[16], W2[4][4], Q2[4][4], O2[4][4], a2[4];
                memcpy(A, pa, 64); memcpy(B, pb, 64); memcpy(M, pm, 64); memcpy(S, ps, 16); memcpy(T, pt, 64);
                prod3(A, B, M, S, T, W2, Q2, O2, a2);
                t_cnt[0]++;
                t_cnt[1] += memcmp(W, W2, 64) || memcmp(Q, Q2, 64) || memcmp(O, O2, 64) || memcmp(acc, a2, 16);
            }
        } else if (clean) {
            float A[16], B[16], M[16], S[4], T[16];
            memcpy(A, pa, 64); memcpy(B, pb, 64); memcpy(M, pm, 64); memcpy(S, ps, 16); memcpy(T, pt, 64);
            prod3(A, B, M, S, T, W, Q, O, acc);
        } else {
            float A[16], B[16], M[16], S[4], T[16];
            f_cnt[1]++;
            for (int k = 0; k < 16; k++) {
                A[k] = CLF(last[k >> 2][k & 3]); B[k] = CLF(last[4 + (k >> 2)][k & 3]);
                M[k] = CLF(last[8 + (k >> 2)][k & 3]); T[k] = CLF(last[13 + (k >> 2)][k & 3]);
            }
            for (int k = 0; k < 4; k++) S[k] = CLF(last[12][k]);
            prod3(A, B, M, S, T, W, Q, O, acc);
        }
#undef QP
        f_cnt[0]++;
        a_cnt[1]++;
        r8 = gw(r16 + 644);
        r7 = r16 + 128;
        r20 += 2;
        if (j + 1 < n) {
            hle_where = 0x001ae7e8u;
            if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(c);
        }
    }
    EEP_SUB_END();
    u64 fl = gd_(rec + 160);
    u64 nf = (fl & (~0ull >> 4)) | (0x8000ull << 45);
    sd__(rec + 160, nf);
    sq_(r7 + 16, (const u32 *)W[1]); sq_(r7 + 32, (const u32 *)W[2]); sq_(r7 + 48, (const u32 *)W[3]);
    sq_(r8, (const u32 *)O[0]); sq_(r8 + 16, (const u32 *)O[1]); sq_(r8 + 32, (const u32 *)O[2]); sq_(r8 + 48, (const u32 *)O[3]);
    sq_(r7, (const u32 *)W[0]);
    /* the VU0 registers as the last micro call leaves them */
    for (int k = 0; k < 4; k++) {
        memcpy(v->vf[4 + k].w, W[k], 16);
        memcpy(v->vf[8 + k].w, last[4 + k], 16);
        memcpy(v->vf[12 + k].w, last[8 + k], 16);
        memcpy(v->vf[20 + k].w, last[13 + k], 16);
        memcpy(v->vf[24 + k].w, Q[k], 16);
        memcpy(v->vf[28 + k].w, O[k], 16);
    }
    memcpy(v->vf[16].w, last[12], 16);
    memcpy(v->acc.w, acc, 16);
    u32 mac = 0;
    for (int l = 0; l < 4; l++) {
        u32 r = B_(O[3][l]), sh = 3u - (u32)l;
        mac |= (((r & 0x7FFFFFFFu) == 0) << sh) | ((r >> 31) << (4 + sh));
    }
    v->vi[17] = mac;
    v->vi[26] = 0x39u;
    memcpy(&c->r[2], &v->vf[4], 16);
    c->r[3].d[0] = nf;
    c->r[4].d[0] = 0x8000ull << 45;
    c->r[7].d[0] = (u64)(int64_t)(int32_t)r7;
    c->r[8].d[0] = (u64)(int64_t)(int32_t)r8;
    c->r[5].d[0] = (u64)(int64_t)(int32_t)(r16 + 560);
    c->r[6].d[0] = (u64)(int64_t)(int32_t)(r16 + 192);
}

/* ---- --nfast bit 0 (agent nfast): the bone loop fast, not exact. The outputs the game reads (NSKEL: [bone+644], the
   world matrix +128, the skinning matrix at [bone+644], rec+160) and the VU0 / GPR state the original leaves (cheap: once
   per call); the products with NEON (round to nearest, flush to zero, no operand clamps, no trivial-operand tests);
   each bone's results stored at once (its children are later in the order list and read them from RAM). */
int ff12_nfast_mode(void);
static u64 nf_cnt[2];                              /* calls, bones */
#if NA_NEON
typedef float32x4_t v4f;
#define V4LD(p) vld1q_f32((const float *)(p))
#define V4ST(p, x) vst1q_f32((float *)(p), x)
static inline __attribute__((always_inline)) v4f mm4n(v4f a0, v4f a1, v4f a2, v4f a3, v4f t)
{
    float32x2_t lo = vget_low_f32(t), hi = vget_high_f32(t);
    v4f x = vmulq_lane_f32(a0, lo, 0);
    x = vmlaq_lane_f32(x, a1, lo, 1);
    x = vmlaq_lane_f32(x, a2, hi, 0);
    return vmlaq_lane_f32(x, a3, hi, 1);
}
static inline __attribute__((always_inline)) v4f mul4s(v4f a, v4f s, int l)
{
    return l == 0 ? vmulq_lane_f32(a, vget_low_f32(s), 0) : l == 1 ? vmulq_lane_f32(a, vget_low_f32(s), 1)
         : l == 2 ? vmulq_lane_f32(a, vget_high_f32(s), 0) : vmulq_lane_f32(a, vget_high_f32(s), 1);
}
#else
typedef struct { float v[4]; } v4f;
static inline v4f V4LD(const void *p) { v4f r; memcpy(r.v, p, 16); return r; }
#define V4ST(p, x) do { v4f x_ = (x); memcpy((p), x_.v, 16); } while (0)
static inline v4f mm4n(v4f a0, v4f a1, v4f a2, v4f a3, v4f t)
{
    v4f r;
    for (int l = 0; l < 4; l++) {
        float x = a0.v[l] * t.v[0];
        x = x + a1.v[l] * t.v[1];
        x = x + a2.v[l] * t.v[2];
        r.v[l] = x + a3.v[l] * t.v[3];
    }
    return r;
}
static inline v4f mul4s(v4f a, v4f s, int l) { v4f r; for (int k = 0; k < 4; k++) r.v[k] = a.v[k] * s.v[l]; return r; }
#endif
static void bones_nfast(R5900Ctx *c)
{
    R5900VU0 *v = &c->vu0;
    const u32 rec = (u32)c->r[4].d[0];
    const int32_t i0 = lh_(rec + 136), n = lh_(rec + 138);
    const u32 bones = gw(rec + 132), oth = gw(rec + 12);
    const u32 r30 = oth ? gw(oth + 132) : 0, r22 = bones + 496;
    const u64 fl = gd_(rec + 160);
    const int bank = (fl & (0xF000ull << 44)) != (0x8000ull << 41);
    uint8_t *const R = hle_ram;
    const u32 AMK = HLE_RAM_SIZE - 1;
    u32 ord = bones + 656u * (u32)i0, r16 = 0, r7 = 0, r8 = 0;
    v4f w0, w1, w2, w3, q0, q1, q2, q3, o0, o1, o2, o3;
    nf_cnt[0]++;
    EEP_SUB(EEP_S_NA_MATH);
    for (int32_t j = 0; j < n; j++) {
        const int32_t bi = lh_(ord + 2u * (u32)j);
        if (j + 2 < n) {                           /* the bone two ahead: the lines the loop reads and writes */
            const uint8_t *nb = R + ((bones + 656u * (u32)lh_(ord + 2u * (u32)(j + 2))) & AMK);
            static const uint16_t L[] = {0, 32, 64, 96, 128, 160, 192, 224, 256, 320, 352, 384, 544, 576, 608, 640};
            for (unsigned k = 0; k < sizeof L / sizeof L[0]; k++) __builtin_prefetch(nb + L[k], 1, 0);
        }
        r16 = bones + 656u * (u32)bi;
        const u32 sk = bank ? r16 + 64 : r16;
        sw_(r16 + 644, sk);
        const int32_t p = lh_(r16 + 624);
        u32 r17 = bones + 656u * (u32)p + 128;
        if (p == -1) {
            const int32_t p2 = lh_(r16 + 630);
            r17 = r22;
            if (p2 != -1 && r30) r17 = r30 + 656u * (u32)p2 + 128;
        }
        const uint8_t *pa = R + (r17 & AMK & ~15u), *pb = R + ((r16 + 192) & AMK), *pm = R + ((r16 + 560) & AMK);
        const uint8_t *pt = R + ((r16 + 336) & AMK);
#if !NA_NEON
        const unsigned rn_ = rn_on();              /* (host: NEON's round to nearest, the model of the Vita's results) */
#endif
        const v4f a0 = V4LD(pa), a1 = V4LD(pa + 16), a2 = V4LD(pa + 32), a3 = V4LD(pa + 48);
        const v4f p0 = mm4n(a0, a1, a2, a3, V4LD(pb)), p1 = mm4n(a0, a1, a2, a3, V4LD(pb + 16));
        const v4f p2 = mm4n(a0, a1, a2, a3, V4LD(pb + 32)), p3 = mm4n(a0, a1, a2, a3, V4LD(pb + 48));
        w0 = mm4n(p0, p1, p2, p3, V4LD(pm)); w1 = mm4n(p0, p1, p2, p3, V4LD(pm + 16));
        w2 = mm4n(p0, p1, p2, p3, V4LD(pm + 32)); w3 = mm4n(p0, p1, p2, p3, V4LD(pm + 48));
        const v4f s = V4LD(R + ((r16 + 256) & AMK));
        q0 = mul4s(w0, s, 0); q1 = mul4s(w1, s, 1); q2 = mul4s(w2, s, 2); q3 = mul4s(w3, s, 3);
        o0 = mm4n(q0, q1, q2, q3, V4LD(pt)); o1 = mm4n(q0, q1, q2, q3, V4LD(pt + 16));
        o2 = mm4n(q0, q1, q2, q3, V4LD(pt + 32)); o3 = mm4n(q0, q1, q2, q3, V4LD(pt + 48));
        uint8_t *pw = R + ((r16 + 128) & AMK), *po = R + (sk & AMK & ~15u);
        V4ST(pw, w0); V4ST(pw + 16, w1); V4ST(pw + 32, w2); V4ST(pw + 48, w3);
        V4ST(po, o0); V4ST(po + 16, o1); V4ST(po + 32, o2); V4ST(po + 48, o3);
        r7 = r16 + 128; r8 = sk;
#if !NA_NEON
        rn_off(rn_);
#endif
        if (j + 1 < n) {                           /* (the loop's back-edge: virtual time as the original) */
            hle_where = 0x001ae7e8u;
            if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(c);
        }
    }
    EEP_SUB_END();
    nf_cnt[1] += n > 0 ? (u64)n : 0;
    const u64 nf = (fl & (~0ull >> 4)) | (0x8000ull << 45);
    sd__(rec + 160, nf);
    if (n > 0) {                                   /* the VU0 registers the last micro call leaves (cheap: once) */
        const uint8_t *pb = R + ((r16 + 192) & AMK), *pm = R + ((r16 + 560) & AMK), *pt = R + ((r16 + 336) & AMK);
        V4ST(v->vf[4].w, w0); V4ST(v->vf[5].w, w1); V4ST(v->vf[6].w, w2); V4ST(v->vf[7].w, w3);
        memcpy(v->vf[8].w, pb, 64);
        memcpy(v->vf[12].w, pm, 64);
        memcpy(v->vf[16].w, R + ((r16 + 256) & AMK), 16);
        memcpy(v->vf[20].w, pt, 64);
        V4ST(v->vf[24].w, q0); V4ST(v->vf[25].w, q1); V4ST(v->vf[26].w, q2); V4ST(v->vf[27].w, q3);
        V4ST(v->vf[28].w, o0); V4ST(v->vf[29].w, o1); V4ST(v->vf[30].w, o2); V4ST(v->vf[31].w, o3);
        u32 mac = 0;
        for (int l = 0; l < 4; l++) {
            u32 r = v->vf[31].w[l], sh = 3u - (u32)l;
            mac |= (((r & 0x7FFFFFFFu) == 0) << sh) | ((r >> 31) << (4 + sh));
        }
        v->vi[17] = mac;
        v->vi[26] = 0x39u;
        c->r[5].d[0] = (u64)(int64_t)(int32_t)(r16 + 560);
        c->r[6].d[0] = (u64)(int64_t)(int32_t)(r16 + 192);
    }
    memcpy(&c->r[2], &v->vf[4], 16);
    c->r[3].d[0] = nf;
    c->r[4].d[0] = 0x8000ull << 45;
    c->r[7].d[0] = (u64)(int64_t)(int32_t)r7;
    c->r[8].d[0] = (u64)(int64_t)(int32_t)r8;
}

/* fn_001ae768(rec), in the translation's order; c's registers as the original leaves them */
static void bones_fast(R5900Ctx *c, int mode);
static void bones_native(R5900Ctx *c, int mode)
{
    if (!(mode & 8) && !(mode & 256)) {            /* (256: the plain loop, for comparison) */
        const u32 rec0 = (u32)c->r[4].d[0], b0 = gw(rec0 + 132);
        const int32_t n0 = lh_(rec0 + 138), j0 = lh_(rec0 + 136);
        int q = n0 <= 0;
        for (int32_t j = 0; j < n0 && !q; j++) q = (gh(b0 + 656u * (u32)lh_(b0 + 656u * (u32)j0 + 2u * (u32)j) + 640) & 0x10) != 0;
        if (!q) { if (ff12_nfast_mode() & 1) bones_nfast(c); else bones_fast(c, mode); return; }
    }
    R5900VU0 *v = &c->vu0;
    u32 fpr[13], fcr = c->fcr31;
    for (int i = 0; i < 13; i++) fpr[i] = c->fpr[i].u;
    int quat_any = 0;
    const u32 sp0 = (u32)c->r[29].d[0], sp = sp0 - 160;
    const u32 rec = (u32)c->r[4].d[0];
    const int32_t i0 = lh_(rec + 136);
    const u32 bones = gw(rec + 132), oth = gw(rec + 12);
    u32 r20 = bones + 656u * (u32)i0;
    const u32 r30 = oth ? gw(oth + 132) : 0;
    const int32_t n = lh_(rec + 138);
    const u32 r22 = bones + 496;
    u32 r7 = 0, r8 = 0, r16 = 0, r17 = 0, r2lo = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r9 = 0, r10 = 0;
    int qlast = 0;
    a_cnt[0]++;
    for (int32_t j = 0; j < n; j++) {
        int32_t bi = lh_(r20);
        if ((mode & 96) && j + ff12_nanim_pf < n) {   /* (exact: prefetch only) the bone --nanimpf ahead */
            const uint8_t *nb = hle_ram + ((bones + 656u * (u32)lh_(r20 + 2u * (u32)ff12_nanim_pf)) & (HLE_RAM_SIZE - 1));
            if (mode & 64) {                       /* the lines the loop reads / writes: +0..255, +256, +320..415, +544..671 */
                static const uint16_t L[] = {0, 32, 64, 96, 128, 160, 192, 224, 256, 320, 352, 384, 544, 576, 608, 640};
                for (unsigned k = 0; k < sizeof L / sizeof L[0]; k++) __builtin_prefetch(nb + L[k], 1, 0);
            } else
                for (int o = 0; o < 656; o += 32) __builtin_prefetch(nb + o, 1, 0);
        }
        r16 = bones + 656u * (u32)bi;
        u64 fl = gd_(rec + 160);
        sw_(r16 + 644, ((fl & (0xF000ull << 44)) != (0x8000ull << 41)) ? r16 + 64 : r16);
        int32_t p = lh_(r16 + 624);
        r17 = bones + 656u * (u32)p + 128;
        if (p == -1) {
            int32_t p2 = lh_(r16 + 630);
            r17 = r22;
            if (p2 != -1 && r30) r17 = r30 + 656u * (u32)p2 + 128;
        }
        if (r7) {                                  /* the previous bone's results */
            sq_(r7 + 16, v->vf[5].w); sq_(r7 + 32, v->vf[6].w); sq_(r7 + 48, v->vf[7].w);
            sq_(r8, v->vf[28].w); sq_(r8 + 16, v->vf[29].w); sq_(r8 + 32, v->vf[30].w); sq_(r8 + 48, v->vf[31].w);
            sq_(r7, v->vf[4].w);
        }
        if (gh(r16 + 640) & 0x10) {
            quat_any = 1; qlast = 1;
            a_cnt[2]++;
            quat_mat(fpr, &fcr, sp, r16 + 416);
            lq_(sp, v->vf[10].w); lq_(sp + 16, v->vf[11].w); lq_(sp + 32, v->vf[12].w);
            lq_(r16 + 192, v->vf[14].w); lq_(r16 + 208, v->vf[15].w); lq_(r16 + 224, v->vf[16].w); lq_(r16 + 240, v->vf[17].w);
            lq_(r16 + 448, v->vf[18].w);
            v->vf[23].w[3] = 0x3F800000u;
            fm(v, M_MUL, -1, 0xf, 10, 14, 0); fm(v, M_MADD, -1, 0xf, 11, 14, 1); fm(v, M_MADD, 20, 0xf, 12, 14, 2);
            fm(v, M_MUL, -1, 0xf, 10, 15, 0); fm(v, M_MADD, -1, 0xf, 11, 15, 1); fm(v, M_MADD, 21, 0xf, 12, 15, 2);
            fm(v, M_MUL, -1, 0xf, 10, 16, 0); fm(v, M_MADD, -1, 0xf, 11, 16, 1); fm(v, M_MADD, 22, 0xf, 12, 16, 2);
            fm(v, M_ADD, 23, 0xe, 17, 18, -1);
            sq_(sp, v->vf[20].w); sq_(sp + 16, v->vf[21].w); sq_(sp + 32, v->vf[22].w); sq_(sp + 48, v->vf[23].w);
            lq_(r16 + 256, v->vf[10].w); lq_(r16 + 480, v->vf[11].w);
            fm(v, M_MUL, 10, 0xe, 10, 11, -1);
            sq_(sp + 64, v->vf[10].w);
            r8 = r16 + 560; r3 = r16 + 336;
            r10 = r16 + 192; r9 = r16 + 448; r7 = r16 + 256; r6 = r16 + 480; r4 = sp; r5 = r16 + 416;
            for (int k = 0; k < 4; k++) lq_(r17 + 16 * k, v->vf[4 + k].w);
            for (int k = 0; k < 4; k++) lq_(sp + 16 * k, v->vf[8 + k].w);
            for (int k = 0; k < 4; k++) lq_(r8 + 16 * k, v->vf[12 + k].w);
            lq_(sp + 64, v->vf[16].w);
            for (int k = 0; k < 4; k++) lq_(r3 + 16 * k, v->vf[20 + k].w);
        } else {
            qlast = 0;
            r6 = r16 + 192; r5 = r16 + 560; r4 = r16 + 256; r3 = r16 + 336;
            for (int k = 0; k < 4; k++) lq_(r17 + 16 * k, v->vf[4 + k].w);
            for (int k = 0; k < 4; k++) lq_(r6 + 16 * k, v->vf[8 + k].w);
            for (int k = 0; k < 4; k++) lq_(r5 + 16 * k, v->vf[12 + k].w);
            lq_(r4, v->vf[16].w);
            for (int k = 0; k < 4; k++) lq_(r3 + 16 * k, v->vf[20 + k].w);
        }
        if (mode & 8) micro_relaxed(v, mode); else micro_e000(v);
        a_cnt[1]++;
        r8 = gw(r16 + 644);
        r7 = r16 + 128;
        r20 += 2;
        if (j + 1 < n) {                           /* (the loop's back-edge) */
            hle_where = 0x001ae7e8u;
            if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(c);
        }
    }
    u64 fl = gd_(rec + 160);
    u64 nf = (fl & (~0ull >> 4)) | (0x8000ull << 45);
    sd__(rec + 160, nf);
    sq_(r7 + 16, v->vf[5].w); sq_(r7 + 32, v->vf[6].w); sq_(r7 + 48, v->vf[7].w);
    sq_(r8, v->vf[28].w); sq_(r8 + 16, v->vf[29].w); sq_(r8 + 32, v->vf[30].w); sq_(r8 + 48, v->vf[31].w);
    sq_(r7, v->vf[4].w);
    /* the registers as the original leaves them */
    memcpy(&c->r[2], &v->vf[4], 16);
    c->r[3].d[0] = nf;
    c->r[4].d[0] = 0x8000ull << 45;
    c->r[7].d[0] = (u64)(int64_t)(int32_t)r7;
    c->r[8].d[0] = (u64)(int64_t)(int32_t)r8;
    if (n > 0) {
        if (qlast) {
            c->r[5].d[0] = (u64)(int64_t)(int32_t)r5; c->r[6].d[0] = (u64)(int64_t)(int32_t)r6;
            c->r[9].d[0] = (u64)(int64_t)(int32_t)r9; c->r[10].d[0] = (u64)(int64_t)(int32_t)r10;
        } else {
            c->r[5].d[0] = (u64)(int64_t)(int32_t)r5; c->r[6].d[0] = (u64)(int64_t)(int32_t)r6;
        }
    }
    (void)r4;
    if (quat_any) {
        for (int i = 0; i < 13; i++) c->fpr[i].u = fpr[i];
        c->fcr31 = fcr;
        c->r[1].d[0] = 0x3f800000ull;
    }
}

/* ------------------------------------------------------------------ the hook and the check */
void GUEST_FN(ff12_nanim_bones)(R5900Ctx *c);
void fn_001ae768__ynguest(R5900Ctx *c) { GUEST_FN(ff12_nanim_bones)(c); }   /* (--natx's y_nat_001ae768 names it; unused) */
static u64 k_cnt[8];                               /* checked, equal, RAM differs, VU0 differs, FPR / GPR differs */
static uint8_t *k_ram, *k_save;
static u64 u_hist[7], u_max, u_words, u_part[4], r_hist[7];
static double r_max;   /* relaxed: ulps 1, 2, 3-4, 5-16, 17-256, 257-65536, more; by bone part */
static size_t k_cap;
int ff12_nhalf_bones(R5900Ctx *c);                 /* ff12_nhalf.c: 1 = a distant NPC's loop skipped this frame */
void ff12_nhalf_bones_done(R5900Ctx *c, u32 rec);
int ff12_nhalf_anim(u32 ob);
void ff12_nhalf_anim_seen(void);
static void nanim_bones_body(R5900Ctx *c);
HLE_FN(ff12_nanim_bones)
{
    if (ff12_nhalf_bones(c)) return;
    const u32 rec_ = (u32)c->r[4].d[0];
    nanim_bones_body(c);
    ff12_nhalf_bones_done(c, rec_);
}
static void nanim_bones_body(R5900Ctx *c)
{
    int m = a_state >= 0 ? a_state : ff12_nanim_mode();
#ifndef HLE_VITA
    { void ff12_hprof_start(void); ff12_hprof_start(); }
    static int diag = -1;
    if (diag < 0) diag = getenv("FF12_NANIM_DIAG") != NULL;
    if (diag) {                                    /* (debug) the bones' +632 chains: lengths */
        static u64 dh[8], dn;
        const u32 rec = (u32)c->r[4].d[0], bones = gw(rec + 132);
        int32_t n = lh_(rec + 138), i0 = lh_(rec + 136);
        for (int32_t j = 0; j < n; j++) {
            u32 b = bones + 656u * (u32)lh_(bones + 656u * (u32)i0 + 2u * (u32)j);
            int k = 0;
            for (u32 x = b; x && k < 1000; x = gw(x + 632)) k++;
            dh[k <= 1 ? 0 : k <= 2 ? 1 : k <= 4 ? 2 : k <= 8 ? 3 : k <= 16 ? 4 : k <= 64 ? 5 : 6]++;
        }
        if (++dn % 20000 == 0)
            LOG("NANIM diag: bones by +632 chain length: 1 %llu, 2 %llu, 3-4 %llu, 5-8 %llu, 9-16 %llu, 17-64 %llu, more %llu\n",
                (unsigned long long)dh[0], (unsigned long long)dh[1], (unsigned long long)dh[2], (unsigned long long)dh[3],
                (unsigned long long)dh[4], (unsigned long long)dh[5], (unsigned long long)dh[6]);
    }
#endif
    if (!(m & 1) || !img_c()) { GUEST_FN(ff12_nanim_bones)(c); return; }
    if (!(m & 2)) { bones_native(c, m); return; }
#ifndef HLE_VITA
    /* check: the bone array (every index the order list names, + 0x290) and rec, the address-0 block, the registers */
    const u32 rec = (u32)c->r[4].d[0], bones = gw(rec + 132);
    int32_t n = lh_(rec + 138), i0 = lh_(rec + 136), maxi = i0 + 1;
    for (int32_t j = 0; j < n; j++) { int32_t bi = lh_(bones + 656u * (u32)i0 + 2u * (u32)j); if (bi + 1 > maxi) maxi = bi + 1; }
    u32 lo = bones, hi = bones + 656u * (u32)maxi + 64;
    size_t len = hi - lo;
    if (len > (1u << 20)) { GUEST_FN(ff12_nanim_bones)(c); return; }
    if (len + 256 > k_cap) { k_cap = len + 4096; k_ram = realloc(k_ram, k_cap); k_save = realloc(k_save, k_cap); }
    uint8_t z0[64], z1[64], r0[176], r1[176];
    memcpy(k_save, hle_ram + lo, len); memcpy(z0, hle_ram, 64); memcpy(r0, hle_ram + (rec & ~15u), 176);
    R5900Ctx save = *c;
    u32 bec = hle_backedge_count, wh = hle_where;
    bones_native(c, m);
    R5900Ctx nat = *c;
    memcpy(k_ram, hle_ram + lo, len); memcpy(z1, hle_ram, 64); memcpy(r1, hle_ram + (rec & ~15u), 176);
    memcpy(hle_ram + lo, k_save, len); memcpy(hle_ram, z0, 64); memcpy(hle_ram + (rec & ~15u), r0, 176);
    *c = save;
    hle_backedge_count = bec; hle_where = wh;
    GUEST_FN(ff12_nanim_bones)(c);
    k_cnt[0]++;
    int bad = 0;
    if (m & 8) {                                   /* relaxed: the RAM words' differences in ulps */
        for (size_t i = 0; i + 4 <= len; i += 4) {
            int32_t a, b;
            memcpy(&a, k_ram + i, 4); memcpy(&b, hle_ram + lo + i, 4);
            if (a == b) continue;
            if (a < 0) a = (int32_t)(0x80000000u - (u32)a);   /* (ordered: sign-magnitude -> two's complement) */
            if (b < 0) b = (int32_t)(0x80000000u - (u32)b);
            int64_t d = (int64_t)a - b;
            u64 ad = (u64)(d < 0 ? -d : d);
            int k = ad <= 1 ? 0 : ad <= 2 ? 1 : ad <= 4 ? 2 : ad <= 16 ? 3 : ad <= 256 ? 4 : ad <= 65536 ? 5 : 6;
            u_hist[k]++;
            if (ad > u_max) u_max = ad;
            {   /* the same difference in ulps of the row's largest magnitude (the quadword's, the original's) */
                const uint8_t *g = hle_ram + ((lo + i) & ~15u);
                float mx = 0.0f, fa, fb;
                for (int q = 0; q < 4; q++) { float f; memcpy(&f, g + 4 * q, 4); f = f < 0 ? -f : f; if (f > mx && f < 3e38f) mx = f; }
                memcpy(&fa, k_ram + i, 4); memcpy(&fb, hle_ram + lo + i, 4);
                int ex; (void)frexpf(mx, &ex);
                double ulp = ldexp(1.0, ex - 24), e = fabs((double)fa - (double)fb) / ulp;
                int kr = e <= 1 ? 0 : e <= 2 ? 1 : e <= 4 ? 2 : e <= 16 ? 3 : e <= 256 ? 4 : e <= 65536 ? 5 : 6;
                r_hist[kr]++;
                if (e > r_max) r_max = e;
            }
            u32 off = (u32)((lo + i - bones) % 656u);
            u_part[off < 128 ? 0 : off < 192 ? 1 : off >= 560 ? 3 : 2]++;
        }
        u_words += len / 4;
        memcpy(hle_ram + lo, k_ram, len);          /* (the run continues on the relaxed results: errors as the game sees them) */
        memcpy(&c->vu0, &nat.vu0, sizeof c->vu0);
        return;
    }
    if (memcmp(k_ram, hle_ram + lo, len) || memcmp(z1, hle_ram, 64) || memcmp(r1, hle_ram + (rec & ~15u), 176)) {
        bad |= 1; k_cnt[2]++;
        static unsigned nl;
        if (nl++ < 12) {
            size_t i = 0;
            while (i < len && k_ram[i] == hle_ram[lo + i]) i++;
            u32 a = lo + (u32)i;
            LOG("NANIM check f%llu: rec %08x: RAM differs at %08x (bone %u +%u): native %08x guest %08x\n",
                (unsigned long long)hle_frame, rec, a, (a - bones) / 656u, (a - bones) % 656u,
                i < len ? *(u32 *)(k_ram + (i & ~3u)) : 0, i < len ? gw(lo + (u32)(i & ~3u)) : 0);
        }
    }
    if (memcmp(&nat.vu0, &c->vu0, sizeof c->vu0)) {
        bad |= 2; k_cnt[3]++;
        static unsigned nl;
        if (nl++ < 12) {
            const u32 *a = (const u32 *)&nat.vu0, *b = (const u32 *)&c->vu0;
            size_t i = 0;
            while (a[i] == b[i]) i++;
            LOG("NANIM check f%llu: rec %08x: VU0 word %u differs: native %08x guest %08x\n", (unsigned long long)hle_frame,
                rec, (unsigned)i, a[i], b[i]);
        }
    }
    int gr = 0;
    for (int i = 1; i < 32; i++) if (memcmp(&nat.r[i], &c->r[i], i == 2 ? 16 : 8)) { gr = i; break; }
    int fr = memcmp(nat.fpr, c->fpr, sizeof c->fpr) || nat.fcr31 != c->fcr31;
    if (gr || fr) {
        bad |= 4; k_cnt[4]++;
        static unsigned nl;
        if (nl++ < 12) LOG("NANIM check f%llu: rec %08x: %s differs (GPR %d: native %016llx guest %016llx)\n",
                           (unsigned long long)hle_frame, rec, gr ? "a GPR" : "the FPU state", gr,
                           gr ? (unsigned long long)nat.r[gr].d[0] : 0ull, gr ? (unsigned long long)c->r[gr].d[0] : 0ull);
    }
    if (!bad) k_cnt[1]++;
#else
    bones_native(c, m);
#endif
}

/* ------------------------------------------------------------------ the animation sampling fn_001a4be8 (--nanim bit 12) */
/* fn_001a4be8(obj a0, a1, anim state a2): per bone of the object's channel list (264-byte records) the channels its mask
   names sampled (fn_001a6c30: the cached key pair, linear interpolation; the key-stream decoders when the time passes
   the next key), written to the bone (+400.. Euler angles, +432.. rotation?, +464.. scale), then the Euler angles'
   sin / cos table lookups and the VU0 micro program (image c entry 0x50) whose matrix the next bone stores
   (fn_001aa330); the tail advances the time and handles the animation's end. Native here: path B (time != 0) with no
   blend (+32 rate 0 or 30), object flags 0x10 / 0x20 clear; everything else runs the original (natx). Same RAM writes
   (the frame's saved registers and locals included, so the stack holds what the original leaves), the same guest
   calls (fn_001b0e80, fn_001a39c0, fn_001a4098, the decoders, fn_001a4b18 / fn_001a48a0) with the registers the
   original passes and keeps in its callee-saved set, the VU0 micro call through the runtime, the FPU operations with
   the EE model (fpu_*), the loop back-edges. */
void y_nat_001a4be8(R5900Ctx *c) __attribute__((weak));
void GUEST_FN(ff12_nanim_anim)(R5900Ctx *c);
void fn_001a4be8__ynguest(R5900Ctx *c) { GUEST_FN(ff12_nanim_anim)(c); }
static u64 n_cnt[6];                               /* calls, native, bones, channels sampled, key steps, Euler bones */
typedef struct { u64 s[9]; u64 ra; u32 sp; } GRegs; /* s0-s8 (r16-r23, r30), ra: the original's at a call */
static inline void sd_(u32 a, u64 v) { sd__(a, v); }
static inline void be_at(R5900Ctx *c, u32 a) { hle_where = a; if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(c); }
static inline u64 sx(u32 v) { return (u64)(int64_t)(int32_t)v; }
/* a guest call with the original's callee-saved registers, sp and return address */
static u32 an_calls[256], an_ncalls;                 /* (debug: the guest calls of the last native run) */
static void gcall(R5900Ctx *c, const GRegs *g, u32 addr, u32 ra)
{
    if (an_ncalls < 256 && addr != 0x001b0e80u && (addr < 0x001a7c00u || addr > 0x001a8300u) && addr != 0x001a39c0u) an_calls[an_ncalls++] = addr;
    for (int i = 0; i < 8; i++) c->r[16 + i].d[0] = g->s[i];
    c->r[30].d[0] = g->s[8];
    c->r[29].d[0] = sx(g->sp);
    c->r[31].d[0] = sx(ra);
    uint8_t z = ff12_eep_sub;
    ff12_eep_sub = EEP_S_NA_GUEST;
    rc_dispatch(c, addr);
    ff12_eep_sub = z;
}
static inline u32 fcmp_le(u32 a, u32 b) { return F(a) <= F(b); }
/* fn_001a6c30(chan, anim, t): one channel's value (f0) */
static u32 samp(R5900Ctx *c, const GRegs *g4, u32 ra4, u32 ch, u32 anim, u32 t, u32 f20_in)
{
    GRegs g = *g4;                                 /* its own registers for its callees */
    const u32 sp = g4->sp - 80;
    sd_(sp + 0, g4->s[0]); sd_(sp + 8, g4->s[1]); sw_(sp + 64, f20_in); sd_(sp + 16, g4->s[2]); sd_(sp + 24, g4->s[3]);
    sd_(sp + 32, g4->s[4]); sd_(sp + 40, g4->s[5]); sd_(sp + 48, g4->s[6]); sd_(sp + 56, sx(ra4));
    const int vb = gw(anim + 52) == 1;
    const u32 f20 = t;
    u32 key = gh(ch);
    u32 s2 = 0;                                    /* fn_001a27a8 / fn_001a27d8 (leaves): the key stream */
    if ((u64)key < (u64)sx(gw(anim + 12))) s2 = vb ? anim + gh(anim + 64 + 2 * key) : anim + gw(anim + 64 + 4 * key);
    g.sp = sp; g.s[0] = sx(ch); g.s[1] = sx(anim); g.s[2] = sx(s2);
    c->fpr[20].u = f20;                            /* (its f20 while its callees run; the caller's back after) */
    if (fcmp_le(fpu_cvt_s((u32)lh_(ch + 6)), f20)) {
        g.s[6] = ~0ull; g.s[5] = sx(ch + 16); g.s[4] = sx(ch + 22); g.s[3] = sx(ch + 12);
        for (;;) {
            if (lh_(ch + 4) == lh_(ch + 6)) { sh_(ch + 4, 0xFFFFu); c->fpr[20].u = f20_in; return gw(ch + 8); }
            n_cnt[4]++;
            c->r[4].d[0] = sx(anim); c->r[5].d[0] = sx(s2); c->r[6].d[0] = sx(ch + 16);
            gcall(c, &g, vb ? 0x001a7fa8u : 0x001a7c58u, vb ? 0x001a6dbcu : 0x001a6cccu);
            sw_(ch + 8, gw(ch + 12));
            c->r[4].d[0] = sx(anim); c->r[5].d[0] = sx(s2); c->r[6].d[0] = sx(ch + 22); c->r[7].d[0] = sx(ch + 12);
            gcall(c, &g, vb ? 0x001a8068u : 0x001a7d18u, vb ? 0x001a6dd8u : 0x001a6ce8u);
            u32 v1 = gh(ch + 6);
            sh_(ch + 4, (uint16_t)v1);
            c->r[4].d[0] = sx(anim); c->r[5].d[0] = sx(s2); c->r[6].d[0] = sx(ch + 16); c->r[7].d[0] = (u64)(int64_t)(int16_t)v1;
            gcall(c, &g, vb ? 0x001a8240u : 0x001a7f18u, vb ? 0x001a6df8u : 0x001a6d08u);
            sh_(ch + 6, (uint16_t)c->r[2].d[0]);
            c->r[4].d[0] = sx(anim); c->r[5].d[0] = sx(s2); c->r[6].d[0] = sx(ch + 22); c->fpr[12].u = gw(ch + 8);
            gcall(c, &g, vb ? 0x001a81b8u : 0x001a7e98u, vb ? 0x001a6e10u : 0x001a6d20u);
            u32 f0 = c->fpr[0].u;
            v1 = gh(ch + 6);
            sw_(ch + 12, f0);
            if (!fcmp_le(fpu_cvt_s((u32)(int32_t)(int16_t)v1), f20)) break;
            be_at(c, vb ? 0x001a6d90u : 0x001a6cb0u);
        }
    }
    int32_t k0 = lh_(ch + 4), k1 = lh_(ch + 6);
    u32 f2 = gw(ch + 8), f3 = gw(ch + 12);
    int32_t d = (int32_t)((u32)k1 - (u32)k0);
    f3 = fpu_sub(f3, f2);
    u32 f4 = fpu_cvt_s((u32)d);
    if (d != 0) {
        u32 f5 = fpu_sub(f20, fpu_cvt_s((u32)k0));
        f4 = fpu_mul(f3, fpu_div(f5, f4));
    }
    c->fpr[20].u = f20_in;
    return fpu_add(f4, f2);
}
/* ---- --nfast bit 2 (4): the key-stream decoders as native C (integer code and the same FPU operations: the values are
   the original's), the sampler without the guest-call bookkeeping (its stack frame, the callee-saved registers). The
   decoders: a channel's two cursors (+16: the key index stream, +22: the value stream; h[+0] run offset, b[+2] count in
   the run, b[+3] segment, h[+4] key in the segment) over the animation's key data at anim + [anim+48]. */
static inline u32 kd_e08(u32 s, u32 cur)           /* fn_001a7e08: the index stream's segment record */
{
    u32 r3 = s + 12;
    if ((int32_t)gw(s) < 0) r3 = s + 28u * gw(s + 12) + 16;
    return r3 + 8u * gb(cur + 3);
}
static inline u32 kd_e40(u32 s, u32 cur)           /* fn_001a7e40: the value stream's segment record */
{
    u32 r3;
    if ((int32_t)gw(s) >= 0) r3 = s + 12 + 8u * gw(s + 4);
    else r3 = s + 8u * gw(s + 4) + 28u * gw(s + 12) + 16;
    return r3 + 16u * gb(cur + 3);
}
static inline u32 kd_178(u32 s, u32 cur) { return s + 4 + 4u * gb(cur + 3); }                       /* fn_001a8178 */
static inline u32 kd_190(u32 s, u32 cur) { return s + 4 + 4u * gb(s + 1) + 12u * gb(cur + 3); }      /* fn_001a8190 */
static inline void kd_b50(u32 base, u32 cur)       /* fn_001a7b50: the run-length cursor one element on */
{
    int32_t h0 = (int16_t)gh(cur);
    u32 cnt = (u32)gb(cur + 2) + 1;
    const u32 b = gb(base + (u32)h0);
    if ((int32_t)((b & 0x3f) - cnt) <= 0) {
        u32 st = (b & 0x40) ? 1u : cnt;
        h0 += 1 + (int32_t)(st << (b >> 7));
        sh_(cur, (uint16_t)h0);
        cnt = 0;
    }
    sb_(cur + 2, (uint8_t)cnt);
}
static inline int32_t kd_bd0(u32 base, u32 cur)    /* fn_001a7bd0: the element (8 / 16 bits, signed) at the cursor */
{
    const u32 p = base + (u32)(int32_t)(int16_t)gh(cur);
    const u32 b = gb(p);
    u32 idx = (b & 0x40) ? 0u : gb(cur + 2);
    const u32 a = p + (idx << ((b & 0x80) >> 7)) + 1;
    const u32 w = gw(a);                           /* (lwr / lwl: the unaligned word) */
    const u32 sh = 24u - ((b & 0x80) >> 4);
    return (int32_t)(w << sh) >> sh;
}
static inline void kd_reset(u32 cur)
{
    const u32 b3 = gb(cur + 3);
    sb_(cur + 2, 0); sh_(cur + 4, 0); sh_(cur + 0, 0); sb_(cur + 3, (uint8_t)(b3 + 1));
}
static inline u32 kd_data(u32 anim) { return anim + gw(anim + 48); }
static void kd_step_i(u32 anim, u32 s, u32 cur, int vb)   /* fn_001a7c58 / fn_001a7fa8: the index stream's next key */
{
    if (!vb) {
        const u32 seg = kd_e08(s, cur), r7 = (u32)gh(cur + 4) + 1;
        if ((int32_t)r7 < (int32_t)(u32)gh(seg + 6)) { sh_(cur + 4, (uint16_t)r7); kd_b50(kd_data(anim) + gw(seg), cur); return; }
        if (!(((seg - s) - 4) >> 3 < gw(s + 4))) return;
        kd_reset(cur);
    } else {
        const u32 seg = kd_178(s, cur), r7 = (u32)gh(cur + 4) + 1;
        if ((int32_t)r7 < (int32_t)(u32)gb(seg + 3)) {
            sh_(cur + 4, (uint16_t)r7); kd_b50(kd_data(anim) + (gw(seg) & 0x1ffffu), cur); return;
        }
        if (!(((seg - s) >> 2) < (u32)gb(s + 1))) return;
        kd_reset(cur);
    }
}
static u32 kd_lerp(u32 anim, u32 s, u32 cur, u32 f12, int vb)   /* fn_001a7e98 / fn_001a81b8: the value at the cursor */
{
    if (!vb) {
        const u32 seg = kd_e40(s, cur);
        const int32_t v = kd_bd0(kd_data(anim) + gw(seg), cur);
        return fpu_add(f12, fpu_mul(fpu_cvt_s((u32)v), gw(seg + 12)));
    }
    const u32 seg = kd_190(s, cur);
    const int32_t v = kd_bd0(kd_data(anim) + (gw(seg) & 0x1ffffu), cur);
    return fpu_add(f12, fpu_mul(fpu_cvt_s((u32)v), gw(seg + 8)));
}
static void kd_step_v(u32 anim, u32 s, u32 cur, u32 outp, int vb)   /* fn_001a7d18 / fn_001a8068: the value stream's next key */
{
    if (!vb) {
        const u32 seg = kd_e40(s, cur), r6 = (u32)gh(cur + 4) + 1;
        if ((int32_t)r6 < (int32_t)(u32)gh(seg + 6)) { sh_(cur + 4, (uint16_t)r6); kd_b50(kd_data(anim) + gw(seg), cur); return; }
        const u32 r7 = seg + 16;
        if (!((((r7 - s) - (gw(s + 4) << 3) - 12) >> 4) < gw(s + 8))) return;
        kd_reset(cur);
        sw_(outp, kd_lerp(anim, s, cur, gw(r7 + 8), 0));
    } else {
        const u32 seg = kd_190(s, cur), r6 = (u32)gh(cur + 4) + 1;
        if ((int32_t)r6 < (int32_t)(u32)gb(seg + 3)) {
            sh_(cur + 4, (uint16_t)r6); kd_b50(kd_data(anim) + (gw(seg) & 0x1ffffu), cur); return;
        }
        const u32 r7 = seg + 12;
        if (!((((r7 - s) - ((u32)gb(s + 1) << 2) - 4) / 12u) < (u32)gb(s + 2))) return;
        kd_reset(cur);
        sw_(outp, kd_lerp(anim, s, cur, gw(r7 + 4), 1));
    }
}
static u32 kd_idx(u32 anim, u32 s, u32 cur, u32 r7, int vb)   /* fn_001a7f18 / fn_001a8240: the key frame */
{
    if (!vb) {
        const u32 seg = kd_e08(s, cur);
        return r7 + (u32)kd_bd0(kd_data(anim) + gw(seg), cur);
    }
    const u32 seg = kd_178(s, cur);
    return r7 + (u32)kd_bd0(kd_data(anim) + (gw(seg) & 0x1ffffu), cur);
}
static u64 kd_cnt[2];                              /* native key steps, checked (host FF12_NFAST_KCHK) differing */
/* fn_001a6c30 fast: one channel's value at time t (no guest calls, no frame) */
static u32 samp_fast(R5900Ctx *c, u32 ch, u32 anim, u32 t)
{
    const int vb = gw(anim + 52) == 1;
    const u32 key = gh(ch);
    u32 s2 = 0;
    if ((u64)key < (u64)(int64_t)(int32_t)gw(anim + 12)) s2 = vb ? anim + gh(anim + 64 + 2 * key) : anim + gw(anim + 64 + 4 * key);
    if (fcmp_le(fpu_cvt_s((u32)lh_(ch + 6)), t)) {
        for (;;) {
            if (lh_(ch + 4) == lh_(ch + 6)) { sh_(ch + 4, 0xFFFFu); return gw(ch + 8); }
            n_cnt[4]++; kd_cnt[0]++;
            kd_step_i(anim, s2, ch + 16, vb);
            sw_(ch + 8, gw(ch + 12));
            kd_step_v(anim, s2, ch + 22, ch + 12, vb);
            u32 v1 = gh(ch + 6);
            sh_(ch + 4, (uint16_t)v1);
            sh_(ch + 6, (uint16_t)kd_idx(anim, s2, ch + 16, (u32)(int32_t)(int16_t)v1, vb));
            sw_(ch + 12, kd_lerp(anim, s2, ch + 22, gw(ch + 8), vb));
            if (!fcmp_le(fpu_cvt_s((u32)(int32_t)(int16_t)gh(ch + 6)), t)) break;
            be_at(c, vb ? 0x001a6d90u : 0x001a6cb0u);
        }
    }
    const int32_t k0 = lh_(ch + 4), k1 = lh_(ch + 6);
    const u32 f2 = gw(ch + 8);
    const u32 f3 = fpu_sub(gw(ch + 12), f2);
    const int32_t d = (int32_t)((u32)k1 - (u32)k0);
    u32 f4 = fpu_cvt_s((u32)d);
    if (d != 0) f4 = fpu_mul(f3, fpu_div(fpu_sub(t, fpu_cvt_s((u32)k0)), f4));
    return fpu_add(f4, f2);
}
/* the bone's value into its +632 instance chain at +off (the chain loop's head: its back-edge) */
static inline void chain_store(R5900Ctx *c, u32 s2, u32 off, u32 v, u32 head)
{
    if (!s2) return;
    u32 b = s2;
    for (;;) {
        u32 nx = gw(b + 632);
        sw_(b + off, v);
        if (!nx) break;
        b = nx;
        be_at(c, head);
    }
}
static inline void st_vf(u32 a, const R5900Reg128 *r) { memcpy(hle_ram + (a & (HLE_RAM_SIZE - 1) & ~15u), r, 16); }
/* the VU0 micro program image c entry 0x50 (Euler sin / cos -> rotation rows VF28-30, VF31 = 0 0 0 1), op for op as
   the translation runs it (operand clamps on the values it did not compute, RTZ + FTZ) */
static void micro_e050(R5900VU0 *v)
{
    u32 (*vf)[4] = (u32 (*)[4])v->vf;
    const float x10 = CLF(vf[10][0]), y10 = CLF(vf[10][1]), z10 = CLF(vf[10][2]), w10 = CLF(vf[10][3]);
    const float x13 = CLF(vf[13][0]), y13 = CLF(vf[13][1]), z13 = CLF(vf[13][2]);
    const float I = U_(cl_(0xbf800000u));
    float y20 = y10 * z13;                         /* 050 */
    float y21 = y10 * z10;                         /* 051 */
    float x28 = U_(vf[13][1]), y28 = U_(vf[13][1]);   /* 054, 055 (moves: raw) */
    float x22 = x10 * I, y22 = y10 * I, z22 = z10 * I, w22 = w10 * I;   /* 056 */
    float z28 = 0.0f;
    x28 = CLF(B_(x28)) * z13;                      /* 058 */
    y28 = CLF(B_(y28)) * z10;                      /* 059 */
    z28 = z28 + y22;                               /* 05a */
    float z29 = 0.0f + 0.0f;                       /* 05b */
    float x23 = 0.0f + x13, y23 = 0.0f + x13;      /* 05c */
    float x29 = y20, y29 = y21;                    /* 05c, 05d */
    z29 = z29 + y13;                               /* 05f */
    x23 = x23 * z22;                               /* 060 */
    y23 = y23 * z13;                               /* 061 */
    x29 = x29 * x10; y29 = y29 * x10; z29 = z29 * x10;   /* 063 */
    x29 = x29 + x23; y29 = y29 + y23;              /* 067 */
    float z30 = 0.0f + 0.0f;                       /* 068 */
    float x24 = 0.0f + x22, y24 = 0.0f + x22;      /* 069 */
    float x30 = y20, y30 = y21;                    /* 069, 06a */
    z30 = z30 + y13;                               /* 06c */
    x24 = x24 * z22;                               /* 06d */
    y24 = y24 * z13;                               /* 06e */
    x30 = x30 * x13; y30 = y30 * x13; z30 = z30 * x13;   /* 070 */
    x30 = x30 + x24; y30 = y30 + y24;              /* 074 */
    vf[20][1] = B_(y20); vf[21][1] = B_(y21);
    vf[22][0] = B_(x22); vf[22][1] = B_(y22); vf[22][2] = B_(z22); vf[22][3] = B_(w22);
    vf[23][0] = B_(x23); vf[23][1] = B_(y23);
    vf[24][0] = B_(x24); vf[24][1] = B_(y24);
    vf[28][0] = B_(x28); vf[28][1] = B_(y28); vf[28][2] = B_(z28); vf[28][3] = 0;
    vf[29][0] = B_(x29); vf[29][1] = B_(y29); vf[29][2] = B_(z29); vf[29][3] = 0;
    vf[30][0] = B_(x30); vf[30][1] = B_(y30); vf[30][2] = B_(z30); vf[30][3] = 0;
    vf[31][0] = 0; vf[31][1] = 0; vf[31][2] = 0; vf[31][3] = 0x3F800000u;
    u32 r0 = B_(x30), r1 = B_(y30);
    v->vi[17] = (((r0 & 0x7FFFFFFFu) == 0) << 3) | ((r0 >> 31) << 7) | (((r1 & 0x7FFFFFFFu) == 0) << 2) | ((r1 >> 31) << 6);
    v->vi[21] = 0xbf800000u;
    v->vi[26] = 0x79u;
}
/* the loaded VU0 micro image is image c (the translated one these native programs copy): checked again when the
   micro memory may have changed (an MPG, an EE / DMA access) */
extern uint32_t ff12_vu0_mpg_gen;
int ff12_vu0c_is_code(const void *code, uint32_t nbytes) __attribute__((weak));
static int img_c(void)
{
    static uint32_t gen = ~0u;
    static int ok;
    uint32_t g = ff12_vu0_mpg_gen + hle_vu0_micro_touch;
    if (g != gen) { gen = g; ok = ff12_vu0c_is_code && ff12_vu0c_is_code(rt_vu0_mem - 0x4000, 4096); }
    return ok;
}
static u64 e_cnt[2];                               /* --nanim bit 14 (16384): the native e050 (bones), its self-test differs */
static void anim_native(R5900Ctx *c)
{
    const u32 sp0 = (u32)c->r[29].d[0], sp = sp0 - 1056;
    const u32 a0 = (u32)c->r[4].d[0], a1 = (u32)c->r[5].d[0], s7 = (u32)c->r[6].d[0];
    GRegs e;                                       /* the entry's callee-saved registers */
    for (int i = 0; i < 8; i++) e.s[i] = c->r[16 + i].d[0];
    e.s[8] = c->r[30].d[0]; e.ra = c->r[31].d[0]; e.sp = sp0;
    u32 ef[12];
    for (int i = 0; i < 12; i++) ef[i] = c->fpr[20 + i].u;
    n_cnt[1]++;
    const int nf_kd = (ff12_nfast_mode() & 4) != 0;
    EEP_SUB(EEP_S_NA_ANIM);
    /* prologue: the saved registers, a0 / a1, the unit matrix at sp+96 (fn_001b2848 -> 0045cbf0), sp+0..15 */
    sd_(sp + 936, e.s[7]); sw_(sp + 816, a0); sd_(sp + 928, e.s[6]); sw_(sp + 1048, ef[11]);
    sd_(sp + 880, e.s[0]); sd_(sp + 888, e.s[1]); sd_(sp + 896, e.s[2]); sd_(sp + 904, e.s[3]); sd_(sp + 912, e.s[4]);
    sd_(sp + 920, e.s[5]); sd_(sp + 944, e.s[8]); sd_(sp + 952, e.ra);
    for (int i = 10; i >= 0; i--) sw_(sp + 960 + 8 * (u32)i, ef[i]);   /* f30 @1040 .. f20 @960 */
    sd_(sp - 16, sx(0x001a4c5cu));                 /* fn_001b2848's ra */
    memcpy(hle_ram + ((sp + 96) & (HLE_RAM_SIZE - 1)), hle_ram + 0x004788d0u, 64);
    sw_(sp + 820, a1);
    sw_(sp + 832, 0); sw_(sp + 12, 0x3F800000u); sw_(sp + 0, 0); sw_(sp + 844, 0); sw_(sp + 4, 0); sw_(sp + 848, 0);
    sw_(sp + 8, 0);
    GRegs g = e;                                   /* the original's registers as it goes */
    g.sp = sp; g.s[7] = sx(s7); g.s[6] = 0;
    c->fpr[31].u = 0;                              /* (its f31: 0 without object flag 0x10) */
    c->r[4].d[0] = sx(gw(s7 + 88)); c->r[5].d[0] = sx(gw(s7 + 92));
    gcall(c, &g, 0x001b0e80u, 0x001a4c9cu);
    const u32 ob = (u32)c->r[2].d[0];
    const int nh_skip = ff12_nhalf_anim(ob);        /* --nhalf: a distant NPC's sampling skipped this frame */
    sw_(sp + 856, ob);
    const u32 bones = gw(ob + 132);
    sw_(sp + 852, bones);
    const u32 fl = gh(a1 + 126);
    const u32 sel = (fl >> 5) & 1;
    sw_(sp + 868, sel);
    sw_(sp + 864, 0);
    const u32 aset = gw(s7 + 96), adata = gw(s7 + 100);
    sw_(sp + 824, aset);
    sh_(s7 + 8, (uint16_t)(gh(s7 + 8) & 0xfbffu));
    g.s[3] = sx(aset + gw(aset + 84));
    sw_(sp + 828, adata);
    sw_(sp + 836, 0);
    sw_(sp + 860, 0);
    c->r[4].d[0] = sx(gw(a0 + 624));
    gcall(c, &g, 0x001a39c0u, 0x001a586cu);
    u32 list = (u32)c->r[2].d[0] + gw(a0 + 628);
    sw_(sp + 848, list);
    g.s[8] = sx(list);
    u32 mask = 0, prev = 0, pfl = 0;
    if (lh_(a0 + 632) > 0 && !nh_skip) {
        for (int32_t j = 0;;) {
            const u32 s8 = list + 264u * (u32)j;
            g.s[8] = sx(s8);
            if (a_state & 65536) {                 /* (exact: prefetch only) record j + 3, the bone of record j + 2 */
                if (j + 3 < lh_(a0 + 632)) {
                    const uint8_t *r3 = hle_ram + ((s8 + 3u * 264u) & (HLE_RAM_SIZE - 1));
                    for (int o = 0; o < 264; o += 32) __builtin_prefetch(r3 + o, 0, 0);
                }
                if (j + 2 < lh_(a0 + 632)) {
                    const uint8_t *nb = hle_ram + ((bones + 656u * (u32)lh_(s8 + 2u * 264u + 256u)) & (HLE_RAM_SIZE - 1));
                    static const uint16_t L[] = {192, 224, 256, 384, 416, 448, 640};
                    for (unsigned q = 0; q < sizeof L / sizeof L[0]; q++) __builtin_prefetch(nb + L[q], 1, 0);
                }
            }
            u32 m4 = (gw(aset + 4) >> 4) & 3;
            if (m4 == 1) { mask = gh(aset + gw(s8 + 252) + 2) & 0x1ffu; sw_(sp + 864, mask); }
            const u32 s2 = bones + 656u * (u32)lh_(s8 + 256);
            g.s[2] = sx(s2);
            n_cnt[2]++;
#ifndef HLE_VITA
            { static long dbo = -2; if (dbo == -2) { const char *e = getenv("FF12_NANIM_DBGOBJ"); dbo = e ? strtol(e, 0, 16) : -1; }
              if ((long)a0 == dbo) LOG("NANIM dbg f%llu: j %d s8 %08x bone %08x init %d mask %03x prev %08x pfl %u g.s0 %08x\n",
                  (unsigned long long)hle_frame, j, s8, s2, (int8_t)gb(s2 + 650), mask, prev, pfl, (u32)g.s[0]); }
#endif
            if ((int8_t)gb(s2 + 650) == 0) {
                c->r[4].d[0] = sx(gw(sp + 856)); c->r[5].d[0] = sx(s2);
                gcall(c, &g, 0x001a4098u, 0x001a58f4u);
            } else {
                u64 d648 = gd_(s2 + 648) & ~(1ull << 16);
                sd_(s2 + 648, d648);
                u32 f840 = 0;
                sw_(sp + 840, 0);
                static const uint16_t base[9] = {400, 404, 408, 432, 436, 440, 464, 468, 472};
                static const u32 head[9] = {0x001a5968u, 0x001a59e0u, 0x001a5a58u, 0x001a5f30u, 0x001a5fa8u, 0x001a6020u,
                                            0x001a6098u, 0x001a6120u, 0x001a61a8u};
                static const u32 ras[9] = {0x001a5954u, 0x001a59c4u, 0x001a5a40u, 0x001a5f20u, 0x001a5f90u, 0x001a6008u,
                                           0x001a607cu, 0x001a60f8u, 0x001a6180u};
                static const uint8_t s1v[9] = {2, 2, 4, 4, 16, 32, 32, 128, 0};   /* s1 at each call (k 8: 256) */
                for (int k = 0; k < 9; k++) {
                    g.s[0] = sx(s8 + 28u * (u32)k);
                    g.s[1] = k == 8 ? 256 : s1v[k];
                    if (!(mask & (1u << k)) || lh_(s8 + 28u * (u32)k + 4) == -1) continue;
                    n_cnt[3]++;
                    u32 v = nf_kd ? samp_fast(c, s8 + 28u * (u32)k, gw(sp + 828), gw(s7 + 12))
                                  : samp(c, &g, ras[k], s8 + 28u * (u32)k, gw(sp + 828), gw(s7 + 12), ef[0]);
                    if (k < 6 || !(gh(s2 + 640) & 2)) chain_store(c, s2, base[k] + 16u * sel, v, head[k]);
                    f840 |= k < 3 ? 1u : k < 6 ? 2u : 4u;
                    sw_(sp + 840, f840);
                }
                g.s[0] = sx(s8 + 224); g.s[1] = 256;
                /* the previous bone's deferred work (its Euler matrix from the micro call) */
                ff12_eep_sub = EEP_S_NA_EUL;
                if (prev) {
                    g.s[0] = sx(prev + 192);
                    if (pfl & 1) {
                        R5900Ctx *v = c;
                        c->r[2] = v->vu0.vf[28];   /* (aa330: qmfc2 v0, vf28) */
                        st_vf(prev + 192 + 16, &c->vu0.vf[29]); st_vf(prev + 192 + 32, &c->vu0.vf[30]);
                        st_vf(prev + 192, &c->vu0.vf[28]);
                        if (pfl & 2) { memcpy(c->vu0.vf[10].w, hle_ram + ((prev + 432) & (HLE_RAM_SIZE - 1) & ~15u), 16); st_vf(prev + 240, &c->vu0.vf[10]); }
                        if (pfl & 4) memcpy(hle_ram + ((prev + 256) & (HLE_RAM_SIZE - 1)), hle_ram + ((prev + 464) & (HLE_RAM_SIZE - 1)), 16);
                    }
                }
                sw_(sp + 844, s2);
                sw_(sp + 832, f840);
                prev = s2; pfl = f840;
                if (f840 & 1) {                    /* Euler angles -> sin / cos (the table at 0x478920) -> the micro call */
                    n_cnt[5]++;
                    u32 w[3];
                    for (int q = 0; q < 3; q++) w[q] = fpu_cvt_w(fpu_mul(gw(s2 + 400 + 4u * (u32)q), 0x45a2f83du));
                    for (int q = 0; q < 3; q++) sw_(sp + 784 + 4u * (u32)q, gw(0x00478920u + ((w[q] & 0x7fffu) << 2)));
                    for (int q = 0; q < 3; q++) sw_(sp + 800 + 4u * (u32)q, gw(0x00478920u + (((w[q] + 8191u) & 0x7fffu) << 2)));
                    memcpy(c->vu0.vf[10].w, hle_ram + ((sp + 784) & (HLE_RAM_SIZE - 1)), 16);
                    memcpy(c->vu0.vf[13].w, hle_ram + ((sp + 800) & (HLE_RAM_SIZE - 1)), 16);
                    if (a_state & 16384) {
                        e_cnt[0]++;
                        if (a_state & 32768) {     /* (self-test: the runtime's translated program on a copy) */
                            R5900Ctx *t = malloc(sizeof *t);
                            *t = *c;
                            rt_vu0_callms(t, 0x001a6580u, 0x280u);
                            micro_e050(&c->vu0);
                            if (memcmp(&t->vu0, &c->vu0, sizeof c->vu0)) {
                                if (e_cnt[1]++ < 8) {
                                    const u32 *x = (const u32 *)&t->vu0, *y = (const u32 *)&c->vu0;
                                    size_t q = 0;
                                    while (x[q] == y[q]) q++;
                                    LOG("NANIM e050 test: VU0 word %u: native %08x translated %08x\n", (unsigned)q, y[q], x[q]);
                                }
                            }
                            free(t);
                        } else micro_e050(&c->vu0);
                    } else rt_vu0_callms(c, 0x001a6580u, 0x280u);
                } else {
                    if (f840 & 2) { memcpy(c->vu0.vf[10].w, hle_ram + ((s2 + 432) & (HLE_RAM_SIZE - 1) & ~15u), 16); st_vf(s2 + 240, &c->vu0.vf[10]); }
                    if (f840 & 4) memcpy(hle_ram + ((s2 + 256) & (HLE_RAM_SIZE - 1)), hle_ram + ((s2 + 464) & (HLE_RAM_SIZE - 1)), 16);
                }
            }
            ff12_eep_sub = EEP_S_NA_ANIM;
            j++;
            sw_(sp + 860, (u32)j);
            if (j >= lh_(a0 + 632)) break;
            be_at(c, 0x001a5888u);
        }
        if (prev && (pfl & 1)) {                   /* the last bone's deferred work */
            g.s[0] = sx(prev + 192);
            c->r[2] = c->vu0.vf[28];
            st_vf(prev + 192 + 16, &c->vu0.vf[29]); st_vf(prev + 192 + 32, &c->vu0.vf[30]); st_vf(prev + 192, &c->vu0.vf[28]);
            if (pfl & 2) { memcpy(c->vu0.vf[10].w, hle_ram + ((prev + 432) & (HLE_RAM_SIZE - 1) & ~15u), 16); st_vf(prev + 240, &c->vu0.vf[10]); }
            if (pfl & 4) memcpy(hle_ram + ((prev + 256) & (HLE_RAM_SIZE - 1)), hle_ram + ((prev + 464) & (HLE_RAM_SIZE - 1)), 16);
        }
    }
    /* the tail (1a6820): the time, the animation's end */
    {
        u32 o12 = gw(a0 + 12);
        g.s[0] = e.s[0];                           /* (1a6894: "ld s0,880(sp)" in a delay slot) */
        if (!(o12 & 0x40000u)) {
            u32 f3 = fpu_cvt_s(gh(s7 + 26)), f0 = fpu_div(gw(s7 + 32), f3);
            u32 f1 = fpu_add(gw(s7 + 16), f0), f2 = fpu_add(gw(s7 + 12), f0);
            sw_(s7 + 16, f1);
            sw_(s7 + 12, f2);
            if (F(0x4a1e3400u) < F(f1)) sw_(s7 + 16, 0x4a1e3400u);
            u32 n22 = gh(s7 + 22);
            if (!(F(gw(s7 + 12)) <= F(fpu_cvt_s(n22 - 1u)))) {
                sw_(a0 + 12, gw(a0 + 12) | 0x08000000u);
                u32 f0b = fpu_cvt_s(gh(s7 + 24)), f1b = fpu_cvt_s(n22);
                sw_(s7 + 12, f0b);
                int go4b18 = F(f0b) < F(f1b) || (gh(a1 + 126) & 0x40);
                if (go4b18) {
                    int32_t h86 = lh_(s7 + 86);
                    if (h86 != -1) { h86 = (int16_t)(h86 - 1); sh_(s7 + 86, (uint16_t)h86); }
                    if ((h86 & 0xffff) == 0) { sh_(s7 + 86, 0xFFFFu); sh_(s7 + 4, 2); }
                    else {
                        c->r[4].d[0] = sx(a0); c->r[5].d[0] = sx(a1); c->r[6].d[0] = sx(s7);
                        gcall(c, &g, 0x001a4b18u, 0x001a699cu);
                        sh_(a1 + 126, (uint16_t)(gh(a1 + 126) & 0xffbfu));
                        sw_(a0 + 12, gw(a0 + 12) & 0xf7ffffffu);
                    }
                } else {
                    int rel = (int32_t)gw(a0 + 668) & 1;   /* (object flag 0x10's part of this tail: not native) */
                    sh_(s7 + 4, 2);
                    sw_(s7 + 12, fpu_cvt_s(gh(s7 + 22) - 1u));
                    c->r[4].d[0] = sx(a0); c->r[5].d[0] = sx(a1); c->r[6].d[0] = sx(gw(sp + 856));
                    c->r[7].d[0] = sx(gw(sp + 852)); c->r[8].d[0] = sx(gw(sp + 848));
                    gcall(c, &g, 0x001a48a0u, rel ? 0x001a6a18u : 0x001a6adcu);
                }
            }
        }
    }
    EEP_SUB_END();
    /* the epilogue: the callee-saved registers as on entry */
    for (int i = 0; i < 8; i++) c->r[16 + i].d[0] = e.s[i];
    c->r[30].d[0] = e.s[8]; c->r[29].d[0] = sx(sp0); c->r[31].d[0] = e.ra;
    for (int i = 0; i < 12; i++) c->fpr[20 + i].u = ef[i];
}
/* ---- --nfast bit 5 (32, agent crowd2, work/crowd2/CROWD2.md): the animation's pose sampling without the exact
   bookkeeping. The same cases as anim_native (anim_native_why), the same decisions, the same guest calls (instance
   lookup, channel list, bone set-up, the animation's end) and the same back-edges (virtual time), but: no copy of the
   original's stack frame (its locals and saved registers), the channels' interpolation and the Euler rows in plain
   float (the game thread's FPU mode: on the Vita round toward zero + flush to zero, as the EE; no operand clamps: the
   inputs are finite), each bone's Euler rows and deferred copies stored at once (the original stores them while the
   next bone runs), and the VU0 registers the micro program leaves not written (nothing reads them before setting
   them). NOT exact (the stack below sp, the VU0 registers; the rows within an ulp or so). */
static u64 fs_cnt[4];                              /* fast calls, bones, channels, Euler bones */
u64 ff12_nanim_o30[4];                             /* (crowd2) of the a1 0x30 ones: 0x10 only, 0x20 only, both (index 1, 2, 3) */
u64 ff12_nanim_orig[6];                            /* (crowd2) original runs: off, flags / no anim, a1 0x30, time 0, rate, VU0 image */
u64 ff12_nanim_o10[6];                             /* (nanim2) of the original runs, those with object flag 0x10, by the same reason */
static inline u32 samp_fast2(R5900Ctx *c, u32 ch, u32 anim, u32 t)
{
    if (fcmp_le(fpu_cvt_s((u32)lh_(ch + 6)), t)) {
        const int vb = gw(anim + 52) == 1;
        const u32 key = gh(ch);
        u32 s2 = 0;
        if ((u64)key < (u64)(int64_t)(int32_t)gw(anim + 12)) s2 = vb ? anim + gh(anim + 64 + 2 * key) : anim + gw(anim + 64 + 4 * key);
        for (;;) {
            if (lh_(ch + 4) == lh_(ch + 6)) { sh_(ch + 4, 0xFFFFu); return gw(ch + 8); }
            n_cnt[4]++; kd_cnt[0]++;
            kd_step_i(anim, s2, ch + 16, vb);
            sw_(ch + 8, gw(ch + 12));
            kd_step_v(anim, s2, ch + 22, ch + 12, vb);
            u32 v1 = gh(ch + 6);
            sh_(ch + 4, (uint16_t)v1);
            sh_(ch + 6, (uint16_t)kd_idx(anim, s2, ch + 16, (u32)(int32_t)(int16_t)v1, vb));
            sw_(ch + 12, kd_lerp(anim, s2, ch + 22, gw(ch + 8), vb));
            if (!fcmp_le(fpu_cvt_s((u32)(int32_t)(int16_t)gh(ch + 6)), t)) break;
            be_at(c, vb ? 0x001a6d90u : 0x001a6cb0u);
        }
    }
    const int32_t k0 = lh_(ch + 4), d = (int32_t)((u32)lh_(ch + 6) - (u32)k0);
    const u32 f2 = gw(ch + 8);
    if (d == 0) return f2;
    const float v2 = U_(f2);
    return B_((U_(gw(ch + 12)) - v2) * ((U_(t) - (float)k0) / (float)d) + v2);
}
/* a bone's Euler angles (+400..+408) -> the sin / cos table (0x478920, 32768 entries) -> its rotation rows at +192,
   +208, +224 (image c entry 0x50's products in its grouping) */
static inline void euler_rows_to(float r[12], u32 s2)
{
    float sn[3], cs[3];
    for (int q = 0; q < 3; q++) {
        const u32 w = fpu_cvt_w(fpu_mul(gw(s2 + 400 + 4u * (u32)q), 0x45a2f83du));
        sn[q] = U_(gw(0x00478920u + ((w & 0x7fffu) << 2)));
        cs[q] = U_(gw(0x00478920u + (((w + 8191u) & 0x7fffu) << 2)));
    }
    const float sx = sn[0], sy = sn[1], sz = sn[2], cx = cs[0], cy = cs[1], cz = cs[2];
    const float y20 = sy * cz, y21 = sy * sz;
    r[0] = cy * cz; r[1] = cy * sz; r[2] = 0.0f + -sy; r[3] = 0.0f;
    r[4] = y20 * sx + cx * -sz; r[5] = y21 * sx + cx * cz; r[6] = cy * sx; r[7] = 0.0f;
    r[8] = y20 * cx + -sx * -sz; r[9] = y21 * cx + -sx * cz; r[10] = cy * cx; r[11] = 0.0f;
}
static inline void euler_rows(u32 s2)
{
    float r[12];
    euler_rows_to(r, s2);
    memcpy(hle_ram + ((s2 + 192) & (HLE_RAM_SIZE - 1) & ~15u), r, 48);
}
static inline void cp16(u32 d, u32 s) { memcpy(hle_ram + (d & (HLE_RAM_SIZE - 1) & ~15u), hle_ram + (s & (HLE_RAM_SIZE - 1) & ~15u), 16); }
/* fn_001a39c0 (a resource handle -> its data, through fn_001a3ac8 / fn_0020fdd0) and fn_001b0e80 (table, index -> the
   instance; it caches two resolved handles at tab+36 / tab+8) as native C: the same loads, stores and results */
static u32 n_39c0(u32 x)
{
    if (!x) return 0;
    if (!(x & 3)) return x;
    if ((x & 0xf0000000u) || x <= 0x000fffffu) return 0;
    const u32 v = gw((x & ~3u) + 8) + 64u;
    return v < 65u ? 0 : v;
}
static u32 n_0e80(u32 tab, u32 idx)
{
    if (idx == 0xffffffffu) return 0;
    if (gw(tab + 32)) sw_(tab + 36, n_39c0(gw(tab + 32)));
    const u32 sh = gw(tab + 52) & 31, r19 = gw(tab + 36) + (idx << 4);
    const int32_t r18 = (int32_t)idx >> sh;
    if (gw(tab + 4)) sw_(tab + 8, n_39c0(gw(tab + 4)));
    const u32 r6 = gw(gw(tab + 8) + ((u32)r18 << 5) + 16);
    if (gw(r19) == 0xffffffffu) return 0;
    return gw(tab + 48) * (gw(tab + 56) & idx) + r6;
}
/* ---- --nfast bit 6 (64, crowd2): the pose blend of object flag 0x10 (a1 +126; a cross-fade from the previous pose
   with weight f31 = a1 +128, which the tail raises by +132 until it passes 1) natively, for the bones whose +648 bit 25
   is set: their Euler matrix (fn_001b2b00) -> a quaternion (fn_001b3118 + fn_001b3538) at +272, the slerp from +288
   (fn_001b35c0: its arctangent series and the sin table), the lerps of the translation +304 -> +432 and the scale
   +320 -> +464 (fn_001aa2d8), the matrix at +192 (fn_001b3438, the translation row by fn_001aa318) - the same
   operations in the same order in plain float */
static inline float sintab(float a) { return U_(gw(0x00478920u + ((fpu_cvt_w(fpu_mul(B_(a), 0x45a2f83du)) & 0x7fffu) << 2))); }
static inline float costab(float a) { return U_(gw(0x00478920u + (((fpu_cvt_w(fpu_mul(B_(a), 0x45a2f83du)) + 8191u) & 0x7fffu) << 2))); }
static void euler_mat(float M[16], float ax, float ay, float az)   /* fn_001b2b00 */
{
    const float sx = sintab(ax), sy = sintab(ay), sz = sintab(az), cx = costab(ax), cy = costab(ay), cz = costab(az);
    const float f1 = cz * sy, f4 = sz * sy;
    M[0] = cz * cy; M[1] = sz * cy; M[2] = -sy; M[3] = 0.0f;
    M[4] = f1 * sx + cx * -sz; M[5] = f4 * sx + cz * cx; M[6] = cy * sx; M[7] = 0.0f;
    M[8] = f1 * cx + sz * sx; M[9] = f4 * cx + cz * -sx; M[10] = cy * cx; M[11] = 0.0f;
    M[12] = 0.0f; M[13] = 0.0f; M[14] = 0.0f; M[15] = 1.0f;
}
static void mat_quat(float q[4], const float M[16])   /* fn_001b3118, then fn_001b3538 (normalise) */
{
    const float tr = (M[0] + M[5]) + M[10];
    if (0.0f <= tr) {
        float r = __builtin_sqrtf(tr + 1.0f);
        q[3] = r * 0.5f;
        r = r == 0.0f ? U_(F_FMAX) : 0.5f / r;
        q[0] = (M[9] - M[6]) * r; q[1] = (M[2] - M[8]) * r; q[2] = (M[4] - M[1]) * r;
    } else {
        u32 i = M[0] < M[5] ? 1 : 0;
        if (M[5 * i] < M[10]) i = 2;
        const u32 j = gw(0x00478910u + 4 * i), k = gw(0x00478910u + 4 * j);
        if (i > 2 || j > 2 || k > 2) { q[0] = q[1] = q[2] = 0.0f; q[3] = 1.0f; return; }
        float r = __builtin_sqrtf((M[5 * i] - (M[5 * j] + M[5 * k])) + 1.0f);
        q[i] = r * 0.5f;
        if (r != 0.0f) r = 0.5f / r;
        q[3] = (M[4 * k + j] - M[4 * j + k]) * r;
        q[j] = (M[4 * j + i] + M[4 * i + j]) * r;
        q[k] = (M[4 * k + i] + M[4 * i + k]) * r;
    }
    const float n = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]) + q[3] * q[3];
    if (0.0f < n) { const float r = 1.0f / __builtin_sqrtf(n); for (int l = 0; l < 4; l++) q[l] *= r; }
    else { const float r = 1.0f / __builtin_sqrtf(3.0f); q[0] = q[1] = q[2] = r; q[3] = 1.0f; }
}
static void slerp_q(float o[4], const float a[4], const float b[4], float t)   /* fn_001b35c0 */
{
    float d = ((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]) + a[3] * b[3];
    int neg = 0;
    if (d < 0.0f) { neg = 1; d = -d; }
    if (1.0f < d) { memcpy(o, a, 16); return; }
    const float u = 1.0f - t;
    float th;
    if (d <= 0.0f) th = U_(0x3fc90fdbu);
    else {
        const float sn = __builtin_sqrtf(1.0f - d * d);
        const float sq = sn + d;
        const float Q = sq == 0.0f ? U_(F_FMAX) : (sn - d) / sq;
        const float x1 = 0.0f + Q, x2 = x1 * x1;
        float acc = U_(0x3f7ffff5u) * x1, p = x2 * x1;
        static const u32 cf[7] = {0xbeaaa61cu, 0x3e4c40a6u, 0xbe0e6c63u, 0x3dc577dfu, 0xbd6501c4u, 0x3cb31652u, 0xbb84d737u};
        for (int k = 0; k < 7; k++) { acc = acc + p * U_(cf[k]); p = p * x2; }
        th = acc + U_(0x3f490fdbu) * 1.0f;
    }
    const float st = sintab(th);
    if (st == 0.0f) { memcpy(o, a, 16); return; }
    const float iv = 1.0f / st;
    const float wa = sintab(u * th) * iv;
    float wb = sintab(t * th) * iv;
    if (neg) wb = -wb;
    for (int l = 0; l < 4; l++) o[l] = a[l] * wa + b[l] * wb;
}
static inline void lerp3w(float o[4], const float a[4], const float b[4], float t)   /* fn_001aa2d8 */
{
    const float u = 1.0f - t;
    for (int l = 0; l < 3; l++) o[l] = a[l] * u + b[l] * t;
    o[3] = 1.0f;
}
static inline void ld4(float v[4], u32 a) { memcpy(v, hle_ram + (a & (HLE_RAM_SIZE - 1) & ~15u), 16); }
static inline void st4(u32 a, const float v[4]) { memcpy(hle_ram + (a & (HLE_RAM_SIZE - 1) & ~15u), v, 16); }
static u64 bl_cnt[2];                              /* blend calls, blended bones */
static void quat_mat_f(float m[16], const float q[4])   /* fn_001b3438 in plain float (quat_mat's operations) */
{
    const float f11 = q[0], f5 = q[1], f9i = q[2], f8i = q[3];
    const float n = ((f11 * f11 + f5 * f5) + f9i * f9i) + f8i * f8i;
    const float f6i = 0.0f < n ? 2.0f / n : 0.0f;
    const float f0 = f5 * f6i, f1 = f9i * f6i, f4 = f11 * f6i;
    const float f2 = f5 * f0, f9 = f9i * f1, f3 = f11 * f4, f10 = f8i * f1, f6 = f11 * f1, f4b = f8i * f4, f1b = f5 * f1,
                f8 = f8i * f0, f0b = f11 * f0;
    m[0] = 1.0f - (f2 + f9); m[1] = f0b - f10; m[2] = f6 + f8; m[3] = 0.0f;
    m[4] = f0b + f10; m[5] = 1.0f - (f3 + f9); m[6] = f1b - f4b; m[7] = 0.0f;
    m[8] = f6 - f8; m[9] = f1b + f4b; m[10] = 1.0f - (f3 + f2); m[11] = 0.0f;
    m[12] = 0.0f; m[13] = 0.0f; m[14] = 0.0f; m[15] = 1.0f;
}
static void blend_bone(u32 s2, float w)
{
    float M[16], q[4], qa[4], o[4], ta[4], tb[4], tr[4];
    euler_mat(M, U_(gw(s2 + 400)), U_(gw(s2 + 404)), U_(gw(s2 + 408)));
    mat_quat(q, M);
    st4(s2 + 272, q);
    ld4(qa, s2 + 288);
    slerp_q(o, qa, q, w);
    ld4(ta, s2 + 304); ld4(tb, s2 + 432);
    lerp3w(tr, ta, tb, w);
    quat_mat_f(M, o);
    memcpy(M + 12, tr, 16);                        /* (fn_001aa318: the translation row) */
    memcpy(hle_ram + ((s2 + 192) & (HLE_RAM_SIZE - 1) & ~15u), M, 64);
    ld4(ta, s2 + 320); ld4(tb, s2 + 464);
    lerp3w(tr, ta, tb, w);
    st4(s2 + 256, tr);
    bl_cnt[1]++;
}
/* ---- --nfast bit 256 (with 32; agent nanim2, work/nanim2): path A, the animation's first sample (time
   [s7+12] == 0; 1a4d48..1a582c), with and without object flag 0x10's blend (with 64). Per channel record (the bone
   index -1: skipped) the channels its mask names and whose key [ch+4] is not -1 take their first key (fn_001a7208:
   the key cursor's index read, [ch+4] = -1 when the key is the last, the value [ch+8]); the others (when [aset+84])
   the animation set's rest value (s6 = aset + [s8+252] + 4: 16-bit indices into aset + [aset+84]; the first three also
   into [ch+12]); each into the bone's +632 instance chain. Then flag 0x20: the bone's Euler matrix as a quaternion at
   +416 and +640 |= 0x10; flag 0x10 with +648 bit 25: the blend (blend_bone); else the bone's Euler rows (image c entry
   0x50) and the previous such bone's deferred stores (fn_001aa330 rows, fn_001aa318 +432 -> +240, +464 -> +256),
   kept deferred as the original keeps them. The same back-edges (the loop head 1a4d88, each chain loop's head). */
static u64 fa_cnt[5];                              /* path A calls, bones, first keys, rest values, Euler bones */
static inline void pa_flush(u32 p, const float r[12])   /* the previous Euler bone's stores (1a5634 / 1a5810) */
{
    memcpy(hle_ram + ((p + 192) & (HLE_RAM_SIZE - 1) & ~15u), r, 48);
    cp16(p + 240, p + 432);
    cp16(p + 256, p + 464);
}
static inline u32 samp0(u32 ch, u32 anim)          /* fn_001a7208(ch, anim): the channel's first key */
{
    const int vb = gw(anim + 52) == 1;
    const u32 key = gh(ch);
    u32 s = 0;
    if ((u64)key < (u64)(int64_t)(int32_t)gw(anim + 12)) s = vb ? anim + gh(anim + 64 + 2 * key) : anim + gw(anim + 64 + 4 * key);
    const u32 h4 = gh(ch + 4), f20 = fpu_cvt_s(h4);
    const u32 k = kd_idx(anim, s, ch + 16, h4, vb);
    if (F(f20) == F(fpu_cvt_s(k))) sh_(ch + 4, 0xFFFFu);
    return gw(ch + 8);
}
/* --animpf 1 (batch 3 J6): anim_fast's loops get the exact path's prefetch (--nanim 65536; cache hints only, exact):
   the channel record j + 3 and the bone of record j + 2 (its lines the chains / rows / flags touch) */
extern int ff12_animpf;
static inline void anim_pf(u32 s8, int32_t j, int32_t n, u32 bones)
{
    if (j + 3 < n) {
        const uint8_t *r3 = hle_ram + ((s8 + 3u * 264u) & (HLE_RAM_SIZE - 1));
        for (int o = 0; o < 264; o += 32) __builtin_prefetch(r3 + o, 0, 0);
    }
    if (j + 2 < n) {
        const int32_t bi = lh_(s8 + 2u * 264u + 256u);
        if (bi == -1) return;
        const uint8_t *nb = hle_ram + ((bones + 656u * (u32)bi) & (HLE_RAM_SIZE - 1));
        static const uint16_t L[] = {192, 224, 256, 384, 416, 448, 640};
        for (unsigned q = 0; q < sizeof L / sizeof L[0]; q++) __builtin_prefetch(nb + L[q], 1, 0);
    }
}
static void anim_fast_a(R5900Ctx *c, const GRegs *g, u32 a0, u32 a1, u32 ob, u32 bones, u32 sel, u32 aset, u32 adata,
                        u32 list, float w31)
{
    static const uint16_t base[9] = {400, 404, 408, 432, 436, 440, 464, 468, 472};
    static const u32 headk[9] = {0x001a4e58u, 0x001a4f20u, 0x001a4fe8u, 0x001a50a8u, 0x001a5160u, 0x001a5220u,
                                 0x001a52e0u, 0x001a53b8u, 0x001a5498u};   /* (the chain loops after fn_001a7208) */
    static const u32 headr[9] = {0x001a4ec0u, 0x001a4f88u, 0x001a5050u, 0x001a5100u, 0x001a51c0u, 0x001a5280u,
                                 0x001a5348u, 0x001a5428u, 0x001a5508u};   /* (after a rest value) */
    fa_cnt[0]++;
    const u32 s3 = aset + gw(aset + 84);           /* (1a4d38: read once) */
    u32 mask = 0, s6 = 0, prev = 0;
    float prow[12];
    if (lh_(a0 + 632) > 0) {
        for (int32_t j = 0;;) {
            const u32 s8 = list + 264u * (u32)j;
            if (ff12_animpf) anim_pf(s8, j, lh_(a0 + 632), bones);   /* (--animpf, batch 3 J6) */
            if (lh_(s8 + 256) != -1) {
                if (((gw(aset + 4) >> 4) & 3) == 1) {
                    const u32 p = aset + gw(s8 + 252);
                    mask = gh(p + 2) & 0x1ffu;
                    s6 = p + 4;
                }
                const u32 s2 = bones + 656u * (u32)lh_(s8 + 256);
                n_cnt[2]++; fa_cnt[1]++;
                if ((int8_t)gb(s2 + 650) == 0) {
                    c->r[4].d[0] = sx(ob); c->r[5].d[0] = sx(s2);
                    gcall(c, g, 0x001a4098u, 0x001a4e08u);
                } else {
                    sb_(s2 + 650, (uint8_t)(gb(s2 + 650) & 0xfeu));   /* (bit 16 of the doubleword at +648) */
                    for (int k = 0; k < 9; k++) {
                        const u32 ch = s8 + 28u * (u32)k, off = base[k] + 16u * sel;
                        if ((mask & (1u << k)) && lh_(ch + 4) != -1) {
                            n_cnt[3]++; fa_cnt[2]++;
                            const u32 v = samp0(ch, adata);
                            if (k < 6 || !(gh(s2 + 640) & 2)) chain_store(c, s2, off, v, headk[k]);
                        } else if (gw(aset + 84)) {
                            fa_cnt[3]++;
                            const u32 v = gw(s3 + 4u * (gh(s6 + 2u * (u32)k) & 0x7fffu));
                            if (k < 3) sw_(ch + 12, v);
                            if (k < 6 || !(gh(s2 + 640) & 2)) chain_store(c, s2, off, v, headr[k]);
                        }
                    }
                    const u32 f126 = gh(a1 + 126);
                    if (f126 & 0x20) {             /* (1a5538; anim_native_why refuses 0x20 at entry: for a flag set meanwhile) */
                        float M[16], q[4];
                        euler_mat(M, U_(gw(s2 + 416)), U_(gw(s2 + 420)), U_(gw(s2 + 424)));
                        mat_quat(q, M);
                        st4(s2 + 416, q);
                        sh_(s2 + 640, (uint16_t)(gh(s2 + 640) | 0x10u));
                    } else if ((f126 & 0x10) && (gw(s2 + 648) & 0x02000000u)) {
                        ff12_eep_sub = EEP_S_NA_EUL; blend_bone(s2, w31); ff12_eep_sub = EEP_S_NA_ANIM;
                    } else {
                        ff12_eep_sub = EEP_S_NA_EUL;
                        if (prev) pa_flush(prev, prow);
                        euler_rows_to(prow, s2);
                        ff12_eep_sub = EEP_S_NA_ANIM;
                        n_cnt[5]++; fa_cnt[4]++;
                        prev = s2;
                    }
                }
            }
            j++;
            if (j >= lh_(a0 + 632)) break;
            be_at(c, 0x001a4d88u);
        }
    }
    if (prev) pa_flush(prev, prow);
}
static void anim_fast(R5900Ctx *c)
{
    const u32 sp0 = (u32)c->r[29].d[0], sp = sp0 - 1056;
    const u32 a0 = (u32)c->r[4].d[0], a1 = (u32)c->r[5].d[0], s7 = (u32)c->r[6].d[0];
    GRegs e;                                       /* the entry's callee-saved registers (the guest calls get them) */
    for (int i = 0; i < 8; i++) e.s[i] = c->r[16 + i].d[0];
    e.s[8] = c->r[30].d[0]; e.ra = c->r[31].d[0]; e.sp = sp0;
    n_cnt[1]++; fs_cnt[0]++;
    EEP_SUB(EEP_S_NA_ANIM);
    GRegs g = e;
    g.sp = sp;
    const u32 ob = n_0e80(gw(s7 + 88), gw(s7 + 92));
    const int pa = F(gw(s7 + 12)) == 0.0f;         /* path A (time 0: anim_native_why let it through with --nfast 256) */
    int nh_skip = 0;
    if (pa) ff12_nhalf_anim_seen();
    else nh_skip = ff12_nhalf_anim(ob);             /* --nhalf: a distant NPC's sampling skipped this frame */
    const u32 bones = gw(ob + 132);
    const u32 sel = (gh(a1 + 126) >> 5) & 1;
    const u32 aset = gw(s7 + 96), adata = gw(s7 + 100);
    sh_(s7 + 8, (uint16_t)(gh(s7 + 8) & 0xfbffu));
    const u32 list = n_39c0(gw(a0 + 624)) + gw(a0 + 628);
    const int fl10 = (gh(a1 + 126) & 0x10) != 0;   /* (--nfast 64: the pose blend; anim_native_why let it through) */
    float w31 = 0.0f;
    if (fl10) {
        bl_cnt[0]++;
        if (lh_(a0 + 764) == 16) w31 = U_(gw(a1 + 128));
        else {
            c->r[4].d[0] = sx((u32)lh_(a0 + 764)); c->r[5].d[0] = sx((u32)lh_(a0 + 766)); c->fpr[12].u = gw(a1 + 128);
            gcall(c, &g, 0x00376fa8u, 0x001a4cf8u);
            w31 = U_(c->fpr[0].u);
        }
    }
    static const uint16_t base[9] = {400, 404, 408, 432, 436, 440, 464, 468, 472};
    static const u32 head[9] = {0x001a5968u, 0x001a59e0u, 0x001a5a58u, 0x001a5f30u, 0x001a5fa8u, 0x001a6020u,
                                0x001a6098u, 0x001a6120u, 0x001a61a8u};
    if (pa) anim_fast_a(c, &g, a0, a1, ob, bones, sel, aset, adata, list, w31);
    else if (lh_(a0 + 632) > 0 && !nh_skip) {
        const u32 m4 = (gw(aset + 4) >> 4) & 3, t = gw(s7 + 12);
        u32 mask = 0;
        for (int32_t j = 0;;) {
            const u32 s8 = list + 264u * (u32)j;
            if (ff12_animpf) anim_pf(s8, j, lh_(a0 + 632), bones);   /* (--animpf, batch 3 J6) */
            if (m4 == 1) mask = gh(aset + gw(s8 + 252) + 2) & 0x1ffu;
            const u32 s2 = bones + 656u * (u32)lh_(s8 + 256);
            n_cnt[2]++; fs_cnt[1]++;
            if ((int8_t)gb(s2 + 650) == 0) {
                c->r[4].d[0] = sx(ob); c->r[5].d[0] = sx(s2);
                gcall(c, &g, 0x001a4098u, 0x001a58f4u);
            } else {
                sb_(s2 + 650, (uint8_t)(gb(s2 + 650) & 0xfeu));   /* (bit 16 of the doubleword at +648) */
                u32 f840 = 0;
                const u32 nochain = gh(s2 + 640) & 2;
                for (int k = 0; k < 9; k++) {
                    if (!(mask & (1u << k))) continue;
                    const u32 ch = s8 + 28u * (u32)k;
                    if (lh_(ch + 4) == -1) continue;
                    n_cnt[3]++; fs_cnt[2]++;
                    const u32 v = samp_fast2(c, ch, adata, t);
                    if (k < 6 || !nochain) chain_store(c, s2, base[k] + 16u * sel, v, head[k]);
                    f840 |= k < 3 ? 1u : k < 6 ? 2u : 4u;
                }
                if (fl10 && (gw(s2 + 648) & 0x02000000u)) {
                    ff12_eep_sub = EEP_S_NA_EUL; blend_bone(s2, w31); ff12_eep_sub = EEP_S_NA_ANIM;
                } else {
                    if (f840 & 1) { n_cnt[5]++; fs_cnt[3]++; ff12_eep_sub = EEP_S_NA_EUL; euler_rows(s2); ff12_eep_sub = EEP_S_NA_ANIM; }
                    if (f840 & 2) cp16(s2 + 240, s2 + 432);
                    if (f840 & 4) cp16(s2 + 256, s2 + 464);
                }
            }
            j++;
            if (j >= lh_(a0 + 632)) break;
            be_at(c, 0x001a5888u);
        }
    }
    /* the tail (1a6820): the blend's weight, the time, the animation's end (as anim_native, with flag 0x10's parts) */
    {
        if (!(gw(a0 + 12) & 0x10000000u) && (gh(a1 + 126) & 0x10)) {
            const u32 wv = fpu_add(gw(a1 + 128), gw(a1 + 132));
            sw_(a1 + 128, wv);
            if (1.0f < F(wv)) sh_(a1 + 126, (uint16_t)(gh(a1 + 126) & 0xffefu));
        }
        u32 o12 = gw(a0 + 12);
        g.s[0] = e.s[0];
        if (!(o12 & 0x40000u)) {
            u32 f3 = fpu_cvt_s(gh(s7 + 26)), f0 = fpu_div(gw(s7 + 32), f3);
            u32 f1 = fpu_add(gw(s7 + 16), f0), f2 = fpu_add(gw(s7 + 12), f0);
            sw_(s7 + 16, f1);
            sw_(s7 + 12, f2);
            if (F(0x4a1e3400u) < F(f1)) sw_(s7 + 16, 0x4a1e3400u);
            u32 n22 = gh(s7 + 22);
            if (!(F(gw(s7 + 12)) <= F(fpu_cvt_s(n22 - 1u)))) {
                sw_(a0 + 12, gw(a0 + 12) | 0x08000000u);
                u32 f0b = fpu_cvt_s(gh(s7 + 24)), f1b = fpu_cvt_s(n22);
                sw_(s7 + 12, f0b);
                int go4b18 = F(f0b) < F(f1b) || (gh(a1 + 126) & 0x40);
                if (go4b18) {
                    int32_t h86 = lh_(s7 + 86);
                    if (h86 != -1) { h86 = (int16_t)(h86 - 1); sh_(s7 + 86, (uint16_t)h86); }
                    if ((h86 & 0xffff) == 0) { sh_(s7 + 86, 0xFFFFu); sh_(s7 + 4, 2); }
                    else {
                        c->r[4].d[0] = sx(a0); c->r[5].d[0] = sx(a1); c->r[6].d[0] = sx(s7);
                        gcall(c, &g, 0x001a4b18u, 0x001a699cu);
                        sh_(a1 + 126, (uint16_t)(gh(a1 + 126) & 0xffbfu));
                        sw_(a0 + 12, gw(a0 + 12) & 0xf7ffffffu);
                    }
                } else {
                    int rel = (int32_t)gw(a0 + 668) & 1;
                    const u32 f126 = gh(a1 + 126);
                    if (rel && (f126 & 0x10)) goto tail_end;   /* (1a69d8: a blending object at its end, flag 0x668: nothing) */
                    if (!rel && (f126 & 0x10)) {          /* (1a6a20: the blend ends with the animation) */
                        sh_(a1 + 126, (uint16_t)(f126 & 0xffefu));
                        const u32 r5 = gw(a0 + 804);
                        if (!(gw(a0 + 12) & 0x1000u) && r5) {
                            const u32 f1 = gw(r5 + 128);
                            if (F(f1) < F(0x3f7d70a3u) && 0.0f <= F(f1)) {
                                sd_(a0 + 664, gd_(a0 + 664) | (1ull << 34));
                                sw_(a0 + 796, gw(r5 + 128));
                                sw_(a0 + 800, gw(r5 + 132));
                            }
                        }
                    }
                    sh_(s7 + 4, 2);
                    sw_(s7 + 12, fpu_cvt_s(gh(s7 + 22) - 1u));
                    c->r[4].d[0] = sx(a0); c->r[5].d[0] = sx(a1); c->r[6].d[0] = sx(ob);
                    c->r[7].d[0] = sx(bones); c->r[8].d[0] = sx(list);
                    gcall(c, &g, 0x001a48a0u, rel ? 0x001a6a18u : 0x001a6adcu);
                }
            }
        }
    }
tail_end:
    EEP_SUB_END();
    for (int i = 0; i < 8; i++) c->r[16 + i].d[0] = e.s[i];
    c->r[30].d[0] = e.s[8]; c->r[29].d[0] = sx(sp0); c->r[31].d[0] = e.ra;
}
/* the cases the native path takes (read only, before any write): 0 = native, else why the original runs (the first
   failing test): 1 flags / no animation, 2 object flags 0x30, 3 time 0 (path A), 4 the rate (path B's blend path) */
static int anim_native_why(R5900Ctx *c)
{
    const u32 a1 = (u32)c->r[5].d[0], s7 = (u32)c->r[6].d[0];
    if (!(gh(s7 + 8) & 2) || lh_(s7 + 72) == -1) return 1;
    const int nf = ff12_nfast_mode();
    if (gh(a1 + 126) & 0x30) {
        if ((gh(a1 + 126) & 0x30) != 0x10 || (nf & 96) != 96) return 2;   /* (--nfast 64: anim_fast blends) */
    }
    if (F(gw(s7 + 12)) == 0.0f) return (nf & 288) == 288 ? 0 : 3;   /* path A (time 0): anim_fast with --nfast 256 */
    u32 r = gw(s7 + 32);
    if (!(F(r) == 0.0f || F(r) == 30.0f)) return 4;   /* the blend path */
    return 0;
}
/* the hook: --nanim bit 12 (4096) native where anim_native_why says so, else the original (natx); bit 13 (8192, host): check -
   every FF12_NANIM_CHKN-th (default 8) native-able call run natively first on a copy of the whole RAM (interrupts held:
   the back-edges' slow path only charges time, undone), then the original; RAM (outside the 4 KB below the caller's
   sp: counted apart), VU0 registers, callee-saved registers, back-edges compared */
static u64 an_k[8];                                /* checked, equal, RAM differs, stack-only differs, VU0, regs, back-edges */
static u64 an_f[3], an_a[5];                       /* (fast) stack frame / VU0 not written (by design), the original's dead restores; path A: checked, equal, RAM, regs, back-edges */
static uint8_t *an_snap, *an_nat;
HLE_FN(ff12_nanim_anim)
{
    int m = a_state >= 0 ? a_state : ff12_nanim_mode();
    n_cnt[0]++;
    int why = !(m & 4096) ? 0 : anim_native_why(c);
    if (!why && (m & 4096) && !img_c()) why = 5;
    if (why || !(m & 4096)) {
        {   /* (crowd2: why the original runs - by the first failing test; nanim2: the test anim_native_why fails, so
               a flag-0x10 call that passes the flag test counts under the later test that refuses it) */
            const u32 f126 = gh((u32)c->r[5].d[0] + 126);
            ff12_nanim_orig[why]++;
            if (why == 2) ff12_nanim_o30[(f126 >> 4) & 3]++;
            if (f126 & 0x10) ff12_nanim_o10[why]++;
        }
        uint8_t z = ff12_eep_sub;
        ff12_eep_sub = EEP_S_NA_ORIG;
        ff12_nhalf_anim_seen();
        if (y_nat_001a4be8) y_nat_001a4be8(c); else GUEST_FN(ff12_nanim_anim)(c);
        ff12_eep_sub = z;
        return;
    }
    if (ff12_nfast_mode() & 32) {
#ifndef HLE_VITA
        /* (crowd2, host) FF12_NSAMP_CHK=N: every N-th fast call run first on the side, then anim_native (exact) from the
           same state; RAM compared outside the 4 KB below sp: words equal / within 8 ulps (floats) / other; back-edges */
        static int fchk = -1;
        if (fchk < 0) { const char *e = getenv("FF12_NSAMP_CHK"); fchk = e ? atoi(e) : 0; }
        static u64 fk[6];                          /* checked, words differing: close, far; calls with far words; back-edges differ */
        if (fchk > 0 && fs_cnt[0] % (u64)fchk == 0) {
            if (!an_snap) { an_snap = malloc(HLE_RAM_SIZE); an_nat = malloc(HLE_RAM_SIZE); }
            memcpy(an_snap, hle_ram, HLE_RAM_SIZE);
            R5900Ctx save = *c;
            u32 bec = hle_backedge_count, wh = hle_where;
            u64 vt = hle_vtime, sb = hle_stat_backedges;
            int ii = hle_in_intr;
            hle_in_intr = 1;
            anim_fast(c);
            u64 be_f = (hle_stat_backedges - sb) + hle_backedge_count - bec;
            memcpy(an_nat, hle_ram, HLE_RAM_SIZE);
            memcpy(hle_ram, an_snap, HLE_RAM_SIZE);
            *c = save;
            hle_backedge_count = bec; hle_where = wh; hle_vtime = vt; hle_stat_backedges = sb;
            if (y_nat_001a4be8) y_nat_001a4be8(c); else GUEST_FN(ff12_nanim_anim)(c);   /* (the original) */
            hle_in_intr = ii;
            u64 be_n = (hle_stat_backedges - sb) + hle_backedge_count - bec;
            fk[0]++;
            const u32 sp0 = (u32)save.r[29].d[0], slo = sp0 - 4096;
            u64 close = 0, far = 0;
            u32 farat = 0, fa = 0, fb = 0;
            for (size_t i = 0; i < HLE_RAM_SIZE; i += 65536) {
                if (!memcmp(an_nat + i, hle_ram + i, 65536)) continue;
                for (size_t k = i; k < i + 65536; k += 4) {
                    u32 x, y;
                    memcpy(&x, an_nat + k, 4); memcpy(&y, hle_ram + k, 4);
                    if (x == y || (k >= slo && k < sp0)) continue;
                    int64_t ux = (int32_t)x < 0 ? -(int64_t)(x & 0x7fffffffu) : (int64_t)x;
                    int64_t uy = (int32_t)y < 0 ? -(int64_t)(y & 0x7fffffffu) : (int64_t)y;
                    int64_t du = ux - uy;
                    if (du < 0) du = -du;
                    if (du <= 8 && ((x >> 23) & 0xff) != 0 && ((x >> 23) & 0xff) != 0xff) close++;
                    else { if (!far) { farat = (u32)k; fa = x; fb = y; } far++; }
                }
            }
            fk[1] += close; fk[2] += far;
            if (far) {
                fk[3]++;
                static unsigned nl;
                if (nl++ < 24) LOG("NSAMP check f%llu: obj %08x: %llu words differ beyond 8 ulps, first at %08x: fast %08x exact %08x (close words %llu)\n",
                                   (unsigned long long)hle_frame, (u32)save.r[4].d[0], (unsigned long long)far, farat, fa, fb,
                                   (unsigned long long)close);
            }
            if (be_f != be_n) fk[4]++;
            if (fk[0] % 2000 == 0)
                LOG("NSAMP check f%llu: calls checked %llu; words within 8 ulps %llu, beyond %llu (in %llu calls); back-edges differ %llu\n",
                    (unsigned long long)hle_frame, (unsigned long long)fk[0], (unsigned long long)fk[1],
                    (unsigned long long)fk[2], (unsigned long long)fk[3], (unsigned long long)fk[4]);
            return;
        }
#endif
    }
    const int fast = (ff12_nfast_mode() & 32) != 0;
#ifndef HLE_VITA
    /* (nanim2) with --nfast 32 the check runs anim_fast (paths A and B): it is exact in what the game reads - RAM
       outside the 4 KB below sp, the callee-saved registers, the back-edges -; its stack frame and the VU0 registers
       the micro program would leave are not written (counted apart, an_f). FF12_NANIM_CHKA=1: every path A call too. */
    static int chkn = -1, chka = -1;
    if (chkn < 0) { const char *e = getenv("FF12_NANIM_CHKN"); chkn = e ? atoi(e) : 8; if (chkn < 1) chkn = 1; }
    if (chka < 0) { const char *e = getenv("FF12_NANIM_CHKA"); chka = e ? atoi(e) : 0; }
    const int is_a = F(gw((u32)c->r[6].d[0] + 12)) == 0.0f;
    if ((m & 8192) && (n_cnt[1] % (u64)chkn == 0 || (chka && is_a))) {
        if (!an_snap) { an_snap = malloc(HLE_RAM_SIZE); an_nat = malloc(HLE_RAM_SIZE); }
        memcpy(an_snap, hle_ram, HLE_RAM_SIZE);
        R5900Ctx save = *c;
        u32 bec = hle_backedge_count, wh = hle_where;
        u64 vt = hle_vtime, sb = hle_stat_backedges;
        int ii = hle_in_intr;
        hle_in_intr = 1;
        an_ncalls = 0;
        if (fast) anim_fast(c); else anim_native(c);
        hle_in_intr = ii;
        u64 be_n = (hle_stat_backedges - sb) + hle_backedge_count - bec;
        R5900Ctx nat = *c;
        memcpy(an_nat, hle_ram, HLE_RAM_SIZE);
        memcpy(hle_ram, an_snap, HLE_RAM_SIZE);
        *c = save;
        hle_backedge_count = bec; hle_where = wh; hle_vtime = vt; hle_stat_backedges = sb;
        if (y_nat_001a4be8) y_nat_001a4be8(c); else GUEST_FN(ff12_nanim_anim)(c);
        u64 be_o = (hle_stat_backedges - sb) + hle_backedge_count - bec;
        an_k[0]++;
        int bad = 0;
        const u32 sp0 = (u32)save.r[29].d[0], slo = sp0 - 4096;
        size_t i = 0, first = (size_t)-1, firsts = (size_t)-1;
        while (i < HLE_RAM_SIZE) {                 /* (word compares; the stack window apart) */
            size_t n = HLE_RAM_SIZE - i < 65536 ? HLE_RAM_SIZE - i : 65536;
            if (memcmp(an_nat + i, hle_ram + i, n)) {
                for (size_t k = i; k < i + n; k += 4)
                    if (memcmp(an_nat + k, hle_ram + k, 4)) {
                        if (k >= slo && k < sp0) { if (firsts == (size_t)-1) firsts = k; }
                        else if (first == (size_t)-1) first = k;
                    }
            }
            i += n;
        }
        static unsigned nl;
        if (first != (size_t)-1) {
            bad |= 1; an_k[2]++;
            if (nl++ < 16) LOG("NANIM anim check f%llu: obj %08x: RAM differs at %08x: native %08x original %08x\n",
                               (unsigned long long)hle_frame, (u32)save.r[4].d[0], (u32)first, *(u32 *)(an_nat + first),
                               *(u32 *)(hle_ram + first));
        }
        if (firsts != (size_t)-1 && fast) an_f[0]++;      /* (anim_fast writes no stack frame) */
        else if (firsts != (size_t)-1) {
            bad |= 2; an_k[3]++;
            if (nl++ < 16) LOG("NANIM anim check f%llu: obj %08x: stack differs at sp-%u: native %08x original %08x "
                               "(guest calls %u: %08x %08x %08x %08x; a1 %08x a2 %08x entry s0 %08x)\n",
                               (unsigned long long)hle_frame, (u32)save.r[4].d[0], (unsigned)(sp0 - firsts),
                               *(u32 *)(an_nat + firsts), *(u32 *)(hle_ram + firsts), an_ncalls, an_calls[0], an_calls[1],
                               an_calls[2], an_ncalls ? an_calls[an_ncalls - 1] : 0, (u32)save.r[5].d[0], (u32)save.r[6].d[0],
                               (u32)save.r[16].d[0]);
        }
        if (memcmp(&nat.vu0, &c->vu0, sizeof c->vu0) && fast) an_f[1]++;   /* (nor the micro program's VU0 registers) */
        else if (memcmp(&nat.vu0, &c->vu0, sizeof c->vu0)) {
            bad |= 4; an_k[4]++;
            const u32 *a = (const u32 *)&nat.vu0, *b = (const u32 *)&c->vu0;
            size_t w = 0;
            while (a[w] == b[w]) w++;
            if (nl++ < 16) LOG("NANIM anim check f%llu: VU0 word %u differs: native %08x original %08x\n",
                               (unsigned long long)hle_frame, (unsigned)w, a[w], b[w]);
        }
        int gr = 0;
        static const int cs[] = {16, 17, 18, 19, 20, 21, 22, 23, 28, 29, 30, 31};
        if (fast) {
            /* (nanim2) the v5s4ks translation drops the callee-saved restores its callers never read (XLAT5.md nocsr):
               the original leaves s0-s8 / ra / f20-f31 as it used them. So: sp / gp equal to the original's, the
               callee-saved set equal to the ENTRY's (what a caller may rely on); the original's dead values counted apart */
            if (nat.r[28].d[0] != c->r[28].d[0]) gr = 28;
            else if (nat.r[29].d[0] != c->r[29].d[0]) gr = 29;
            for (unsigned q = 0; !gr && q < sizeof cs / sizeof cs[0]; q++) if (nat.r[cs[q]].d[0] != save.r[cs[q]].d[0]) gr = cs[q];
            for (int q = 20; !gr && q < 32; q++) if (nat.fpr[q].u != save.fpr[q].u) gr = 100 + q;
            int dead = 0;
            for (unsigned q = 0; q < sizeof cs / sizeof cs[0]; q++) if (nat.r[cs[q]].d[0] != c->r[cs[q]].d[0]) dead = 1;
            for (int q = 20; q < 32; q++) if (nat.fpr[q].u != c->fpr[q].u) dead = 1;
            an_f[2] += dead;
        } else {
            for (unsigned q = 0; q < sizeof cs / sizeof cs[0]; q++) if (nat.r[cs[q]].d[0] != c->r[cs[q]].d[0]) { gr = cs[q]; break; }
            if (!gr) for (int q = 20; q < 32; q++) if (nat.fpr[q].u != c->fpr[q].u) { gr = 100 + q; break; }
        }
        if (gr) {
            bad |= 8; an_k[5]++;
            if (nl++ < 16) LOG("NANIM anim check f%llu: register %d differs\n", (unsigned long long)hle_frame, gr);
        }
        if (be_n != be_o) {
            bad |= 16; an_k[6]++;
            if (nl++ < 16) LOG("NANIM anim check f%llu: back-edges native %llu original %llu\n", (unsigned long long)hle_frame,
                               (unsigned long long)be_n, (unsigned long long)be_o);
        }
        if (!bad) an_k[1]++;
        if (fast && is_a) { an_a[0]++; if (!bad) an_a[1]++; if (bad & 1) an_a[2]++; if (bad & 8) an_a[3]++; if (bad & 16) an_a[4]++; }
        if ((bad & 1) && nl < 16) LOG("NANIM anim check f%llu: (the differing call: %s, time %08x, a1 flags %04x)\n",
                                      (unsigned long long)hle_frame, fast ? is_a ? "fast path A" : "fast path B" : "exact",
                                      gw((u32)save.r[6].d[0] + 12), gh((u32)save.r[5].d[0] + 126));
        return;
    }
#endif
#ifndef HLE_VITA
    {   /* (nanim2, host debug) FF12_N2_EXP=N on fast path A calls: the original run first on a copy, then anim_fast, then
           1: the original's 4 KB below sp, 2: its VU0 registers copied over anim_fast's (which leftover matters) */
        static int ex = -1;
        if (ex < 0) { const char *e = getenv("FF12_N2_EXP"); ex = e ? atoi(e) : 0; }
        if (ex && fast && is_a) {
            if (!an_snap) { an_snap = malloc(HLE_RAM_SIZE); an_nat = malloc(HLE_RAM_SIZE); }
            memcpy(an_snap, hle_ram, HLE_RAM_SIZE);
            R5900Ctx save = *c;
            u32 bec = hle_backedge_count, wh = hle_where;
            u64 vt = hle_vtime, sb = hle_stat_backedges;
            int ii = hle_in_intr;
            hle_in_intr = 1;
            if (y_nat_001a4be8) y_nat_001a4be8(c); else GUEST_FN(ff12_nanim_anim)(c);
            hle_in_intr = ii;
            R5900VU0 ov = c->vu0;
            const u32 sp0 = (u32)save.r[29].d[0];
            memcpy(an_nat, hle_ram + ((sp0 - 4096) & (HLE_RAM_SIZE - 1)), 4096);
            memcpy(hle_ram, an_snap, HLE_RAM_SIZE);
            *c = save;
            hle_backedge_count = bec; hle_where = wh; hle_vtime = vt; hle_stat_backedges = sb;
            anim_fast(c);
            static int lo = -1, hi = -1;           /* FF12_N2_LO / _HI: only [sp - HI, sp - LO) */
            if (lo < 0) { const char *e = getenv("FF12_N2_LO"); lo = e ? atoi(e) : 0; e = getenv("FF12_N2_HI"); hi = e ? atoi(e) : 4096; }
            if (ex & 1) memcpy(hle_ram + ((sp0 - (u32)hi) & (HLE_RAM_SIZE - 1)), an_nat + 4096 - hi, (size_t)(hi - lo));
            if (ex & 2) c->vu0 = ov;
            return;
        }
    }
#endif
    if (fast) anim_fast(c); else anim_native(c);
}

void ff12_nanim_stats(void)
{
    static u64 last;
#ifndef HLE_VITA
    if (hle_frame % 100 == 99) {
        if (hle_frame % 1000 == 999) { void ff12_hprof_dump(void); ff12_hprof_dump(); }
        const char *e = getenv("FF12_NANIM_LBL");     /* (debug: a patched natx file counts fn_001a4be8's labels) */
        char fn[600];
        if (e) snprintf(fn, sizeof fn, "%s.%llu", e, (unsigned long long)hle_frame);
        FILE *f = e ? fopen(fn, "w") : NULL;
        if (f) {
            for (int i = 0; i < 2048; i++) if (ff12_nanim_lbl[i]) fprintf(f, "%08x %llu\n", 0x1a4be8u + 4u * i, ff12_nanim_lbl[i]);
            fclose(f);
        }
    }
#endif
    if (a_state <= 0 || hle_frame < last + 600) return;
    last = hle_frame;
    LOG("NANIM f%llu: bone loops %llu, bones %llu (from a quaternion %llu; by the fast loop %llu, with clamped inputs %llu)\n",
        (unsigned long long)hle_frame, (unsigned long long)a_cnt[0], (unsigned long long)a_cnt[1],
        (unsigned long long)a_cnt[2], (unsigned long long)f_cnt[0], (unsigned long long)f_cnt[1]);
    if (nf_cnt[0])
        LOG("NANIM nfast f%llu: bone loops %llu, bones %llu (NEON, not exact)\n", (unsigned long long)hle_frame,
            (unsigned long long)nf_cnt[0], (unsigned long long)nf_cnt[1]);
    if (t_cnt[0])
        LOG("NANIM sparse test f%llu: bones %llu, sparse differs from the full products %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)t_cnt[0], (unsigned long long)t_cnt[1]);
    if (s_cnt[0])
        LOG("NANIM f%llu: sparse products (affine local and +336) %llu bones; +560 the identity %llu, scale 1 %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)s_cnt[0], (unsigned long long)s_cnt[1],
            (unsigned long long)s_cnt[2]);
    if (e_cnt[0])
        LOG("NANIM e050 f%llu: native micro calls %llu, differing from the translated program %llu (self-test)\n",
            (unsigned long long)hle_frame, (unsigned long long)e_cnt[0], (unsigned long long)e_cnt[1]);
    if (n_cnt[0])
        LOG("NANIM anim f%llu: calls %llu, native %llu: bones %llu, channels sampled %llu, key steps %llu, Euler bones %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)n_cnt[0], (unsigned long long)n_cnt[1],
            (unsigned long long)n_cnt[2], (unsigned long long)n_cnt[3], (unsigned long long)n_cnt[4],
            (unsigned long long)n_cnt[5]);
    if (fs_cnt[0] || ff12_nanim_orig[1] + ff12_nanim_orig[2] + ff12_nanim_orig[3] + ff12_nanim_orig[4] + ff12_nanim_orig[5])
        LOG("NANIM fast f%llu: calls %llu (blending %llu, bones blended %llu), bones %llu, channels %llu, Euler bones %llu; the original ran: flags %llu, "
            "a1 0x30 %llu (0x10 %llu, 0x20 %llu, both %llu), time 0 %llu, rate %llu, VU0 image %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)fs_cnt[0], (unsigned long long)bl_cnt[0], (unsigned long long)bl_cnt[1],
            (unsigned long long)fs_cnt[1], (unsigned long long)fs_cnt[2],
            (unsigned long long)fs_cnt[3], (unsigned long long)ff12_nanim_orig[1], (unsigned long long)ff12_nanim_orig[2],
            (unsigned long long)ff12_nanim_o30[1], (unsigned long long)ff12_nanim_o30[2], (unsigned long long)ff12_nanim_o30[3],
            (unsigned long long)ff12_nanim_orig[3], (unsigned long long)ff12_nanim_orig[4],
            (unsigned long long)ff12_nanim_orig[5]);
    if (fa_cnt[0] || ff12_nanim_o10[1] + ff12_nanim_o10[2] + ff12_nanim_o10[3] + ff12_nanim_o10[4] + ff12_nanim_o10[5])
        LOG("NANIM fastA f%llu: path A (time 0) calls %llu, bones %llu, first keys %llu, rest values %llu, Euler bones %llu; "
            "the original ran with flag 0x10: flags %llu, a1 0x30 %llu, time 0 %llu, rate %llu, VU0 image %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)fa_cnt[0], (unsigned long long)fa_cnt[1],
            (unsigned long long)fa_cnt[2], (unsigned long long)fa_cnt[3], (unsigned long long)fa_cnt[4],
            (unsigned long long)ff12_nanim_o10[1], (unsigned long long)ff12_nanim_o10[2], (unsigned long long)ff12_nanim_o10[3],
            (unsigned long long)ff12_nanim_o10[4], (unsigned long long)ff12_nanim_o10[5]);
    if (an_k[0])
        LOG("NANIM anim check f%llu: checked %llu, equal %llu; RAM differs %llu, stack only %llu, VU0 %llu, registers %llu, "
            "back-edges %llu\n", (unsigned long long)hle_frame, (unsigned long long)an_k[0], (unsigned long long)an_k[1],
            (unsigned long long)an_k[2], (unsigned long long)an_k[3], (unsigned long long)an_k[4],
            (unsigned long long)an_k[5], (unsigned long long)an_k[6]);
    if (an_f[0] + an_f[1] + an_f[2] + an_a[0])
        LOG("NANIM anim check f%llu: (fast) stack frame not written %llu, VU0 registers not written %llu, the original's dead "
            "callee-saved values %llu; path A checked %llu, equal %llu; RAM differs %llu, registers %llu, back-edges %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)an_f[0], (unsigned long long)an_f[1], (unsigned long long)an_f[2],
            (unsigned long long)an_a[0], (unsigned long long)an_a[1],
            (unsigned long long)an_a[2], (unsigned long long)an_a[3], (unsigned long long)an_a[4]);
    if (n_test[0])
        LOG("NANIM neon test f%llu: bones %llu, NEON differs from the C model (RN, FZ) %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)n_test[0], (unsigned long long)n_test[1]);
    if ((a_state & 10) == 10)
        LOG("NANIM relaxed f%llu: calls %llu, words %llu, differ: 1 ulp %llu, 2 %llu, 3-4 %llu, 5-16 %llu, 17-256 %llu, "
            "257-65536 %llu, more %llu; max %llu ulps; by part: +0..127 %llu, +128..191 (world) %llu, +192..559 %llu, "
            "+560.. %llu\n", (unsigned long long)hle_frame, (unsigned long long)k_cnt[0], (unsigned long long)u_words,
            (unsigned long long)u_hist[0], (unsigned long long)u_hist[1], (unsigned long long)u_hist[2],
            (unsigned long long)u_hist[3], (unsigned long long)u_hist[4], (unsigned long long)u_hist[5],
            (unsigned long long)u_hist[6], (unsigned long long)u_max, (unsigned long long)u_part[0],
            (unsigned long long)u_part[1], (unsigned long long)u_part[2], (unsigned long long)u_part[3]);
    if ((a_state & 10) == 10)
        LOG("NANIM relaxed f%llu: in ulps of the row's largest: <=1 %llu, 2 %llu, 3-4 %llu, 5-16 %llu, 17-256 %llu, "
            "257-65536 %llu, more %llu; max %.1f\n", (unsigned long long)hle_frame, (unsigned long long)r_hist[0],
            (unsigned long long)r_hist[1], (unsigned long long)r_hist[2], (unsigned long long)r_hist[3],
            (unsigned long long)r_hist[4], (unsigned long long)r_hist[5], (unsigned long long)r_hist[6], r_max);
    else if (a_state & 2)
        LOG("NANIM check f%llu: calls %llu, equal %llu; RAM differs %llu, VU0 differs %llu, registers differ %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)k_cnt[0], (unsigned long long)k_cnt[1],
            (unsigned long long)k_cnt[2], (unsigned long long)k_cnt[3], (unsigned long long)k_cnt[4]);
}
