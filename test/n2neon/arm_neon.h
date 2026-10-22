/* arm_neon.h - a host stand-in for the NEON intrinsics src/ff12_native2.c uses (test/n2neon only): GCC vectors, each
 * lane an IEEE single operation (the test runs the NEON parts with the host in round to nearest + flush-to-zero, as
 * NEON); VRECPE from the ARMv7 pseudocode (FPRecipEstimate, recip_estimate in double), VRECPS as 2 - a*b (not fused).
 * Shuffles, transposes and lane forms as the ARM documentation defines them. */
#ifndef N2NEON_TEST_ARM_NEON_H
#define N2NEON_TEST_ARM_NEON_H
#include <stdint.h>
#include <string.h>

typedef float float32x4_t __attribute__((vector_size(16)));
typedef float float32x2_t __attribute__((vector_size(8)));
typedef uint32_t uint32x4_t __attribute__((vector_size(16)));
typedef uint32_t uint32x2_t __attribute__((vector_size(8)));
typedef int32_t int32x4_t __attribute__((vector_size(16)));
typedef struct { float32x4_t val[2]; } float32x4x2_t;
typedef struct { float32x4_t val[4]; } float32x4x4_t;
typedef struct { float32x2_t val[2]; } float32x2x2_t;

#define NE static inline
NE uint32x4_t vld1q_u32(const uint32_t *p) { uint32x4_t r; memcpy(&r, p, 16); return r; }
NE int32x4_t vld1q_s32(const int32_t *p) { int32x4_t r; memcpy(&r, p, 16); return r; }
NE float32x4_t vld1q_f32(const float *p) { float32x4_t r; memcpy(&r, p, 16); return r; }
NE void vst1q_f32(float *p, float32x4_t a) { memcpy(p, &a, 16); }
NE void vst1q_u32(uint32_t *p, uint32x4_t a) { memcpy(p, &a, 16); }
NE void vst1_f32(float *p, float32x2_t a) { memcpy(p, &a, 8); }
#define vst1q_lane_f32(p, a, l) (*(p) = (a)[l])
NE uint32x4_t vdupq_n_u32(uint32_t x) { uint32x4_t r = {x, x, x, x}; return r; }
NE int32x4_t vdupq_n_s32(int32_t x) { int32x4_t r = {x, x, x, x}; return r; }
NE float32x4_t vdupq_n_f32(float x) { float32x4_t r = {x, x, x, x}; return r; }
NE int32x4_t vreinterpretq_s32_u32(uint32x4_t a) { return (int32x4_t)a; }
NE uint32x4_t vreinterpretq_u32_s32(int32x4_t a) { return (uint32x4_t)a; }
NE float32x4_t vreinterpretq_f32_u32(uint32x4_t a) { return (float32x4_t)a; }
NE uint32x4_t vreinterpretq_u32_f32(float32x4_t a) { return (uint32x4_t)a; }
NE uint32x4_t vandq_u32(uint32x4_t a, uint32x4_t b) { return a & b; }
NE uint32x4_t vorrq_u32(uint32x4_t a, uint32x4_t b) { return a | b; }
NE uint32x4_t vsubq_u32(uint32x4_t a, uint32x4_t b) { return a - b; }
NE int32x4_t vminq_s32(int32x4_t a, int32x4_t b) { int32x4_t r; for (int i = 0; i < 4; i++) r[i] = a[i] < b[i] ? a[i] : b[i]; return r; }
NE uint32x4_t vcgtq_s32(int32x4_t a, int32x4_t b) { uint32x4_t r; for (int i = 0; i < 4; i++) r[i] = a[i] > b[i] ? ~0u : 0; return r; }
NE uint32x4_t vcgeq_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r; for (int i = 0; i < 4; i++) r[i] = a[i] >= b[i] ? ~0u : 0; return r; }
NE float32x2_t vget_low_f32(float32x4_t a) { float32x2_t r = {a[0], a[1]}; return r; }
NE float32x2_t vget_high_f32(float32x4_t a) { float32x2_t r = {a[2], a[3]}; return r; }
NE float32x4_t vcombine_f32(float32x2_t l, float32x2_t h) { float32x4_t r = {l[0], l[1], h[0], h[1]}; return r; }
NE float32x2x2_t vzip_f32(float32x2_t a, float32x2_t b)
{
    float32x2x2_t r;
    r.val[0][0] = a[0]; r.val[0][1] = b[0]; r.val[1][0] = a[1]; r.val[1][1] = b[1];
    return r;
}
NE float32x2_t vext_f32_(float32x2_t a, float32x2_t b, int n) { float32x2_t r; for (int i = 0; i < 2; i++) r[i] = i + n < 2 ? a[i + n] : b[i + n - 2]; return r; }
#define vext_f32(a, b, n) vext_f32_((a), (b), (n))
NE float32x4x2_t vtrnq_f32(float32x4_t a, float32x4_t b)
{
    float32x4x2_t r;
    for (int i = 0; i < 4; i += 2) {
        r.val[0][i] = a[i]; r.val[0][i + 1] = b[i];
        r.val[1][i] = a[i + 1]; r.val[1][i + 1] = b[i + 1];
    }
    return r;
}
NE float32x4x4_t vld4q_f32(const float *p)
{
    float32x4x4_t r;
    for (int i = 0; i < 4; i++) for (int k = 0; k < 4; k++) r.val[k][i] = p[4 * i + k];
    return r;
}
NE void vst2q_f32(float *p, float32x4x2_t a) { for (int i = 0; i < 4; i++) { p[2 * i] = a.val[0][i]; p[2 * i + 1] = a.val[1][i]; } }
/* arithmetic: lane by lane, one rounding each (the test sets round to nearest + flush-to-zero around the NEON parts) */
NE float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { float32x4_t r; for (int i = 0; i < 4; i++) r[i] = a[i] + b[i]; return r; }
NE float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { float32x4_t r; for (int i = 0; i < 4; i++) r[i] = a[i] - b[i]; return r; }
NE float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { float32x4_t r; for (int i = 0; i < 4; i++) r[i] = a[i] * b[i]; return r; }
#define vmulq_lane_f32(a, d, l) vmulq_f32((a), vdupq_n_f32((d)[l]))
NE float32x4_t vmla_(float32x4_t c, float32x4_t a, float s)
{
    float32x4_t r;
    for (int i = 0; i < 4; i++) { volatile float p = a[i] * s; r[i] = c[i] + p; }
    return r;
}
#define vmlaq_lane_f32(c, a, d, l) vmla_((c), (a), (d)[l])
NE float32x4_t vcvtq_n_f32_s32_(int32x4_t a, int n)
{
    float32x4_t r;
    for (int i = 0; i < 4; i++) r[i] = (float)a[i] * (1.0f / (float)(1 << n));
    return r;
}
#define vcvtq_n_f32_s32(a, n) vcvtq_n_f32_s32_((a), (n))
NE float neon_recpe1(float x)                       /* ARMv7 FPRecipEstimate (single, flush-to-zero) */
{
    uint32_t b;
    memcpy(&b, &x, 4);
    uint32_t e = (b >> 23) & 0xFF, s = b & 0x80000000u, o;
    if (e == 255 && (b & 0x7FFFFF)) o = 0x7FC00000u;
    else if (e == 255) o = s;
    else if (e == 0) o = s | 0x7F800000u;
    else if (e >= 253) o = s;
    else {
        double scaled = 0.5 + (double)((b >> 15) & 0xFF) / 512.0;   /* 0 01111111110 : fraction<22:15> : zeros */
        int q = (int)(scaled * 512.0);
        double rr = 1.0 / (((double)q + 0.5) / 512.0);
        int si = (int)(256.0 * rr + 0.5);
        double est = (double)si / 256.0;                 /* 1 .. 511/256 */
        uint64_t eb;
        memcpy(&eb, &est, 8);
        o = s | ((253 - e) << 23) | (uint32_t)((eb >> 29) & 0x7FFFFF);
    }
    float f;
    memcpy(&f, &o, 4);
    return f;
}
NE float32x4_t vrecpeq_f32(float32x4_t a) { float32x4_t r; for (int i = 0; i < 4; i++) r[i] = neon_recpe1(a[i]); return r; }
NE float32x4_t vrecpsq_f32(float32x4_t a, float32x4_t b)
{
    float32x4_t r;
    for (int i = 0; i < 4; i++) { volatile float p = a[i] * b[i]; r[i] = 2.0f - p; }
    return r;
}
#endif
