/* ff12_neonshim.h - (host only) the few NEON intrinsics --bcext's 4-box kernel uses (ff12_vu0cull.c bx4), in plain C,
   lane by lane, so the host runs the same kernel as the Vita: its checks (FF12_BCSTAT, --bcext 2, the RAM hashes) cover
   the device code's logic. The arithmetic is IEEE single (round as the thread's FPU mode, no flush to zero; NEON: round
   to nearest, flush to zero): the kernel's decisions carry a 2^-14 margin, far above either. */
#ifndef FF12_NEONSHIM_H
#define FF12_NEONSHIM_H
#include <stdint.h>
#include <string.h>

typedef struct { float v[4]; } float32x4_t;
typedef struct { float v[2]; } float32x2_t;
typedef struct { uint32_t v[4]; } uint32x4_t;
typedef struct { uint32_t v[2]; } uint32x2_t;
typedef struct { int32_t v[4]; } int32x4_t;
typedef struct { uint16_t v[4]; } uint16x4_t;
typedef struct { uint64_t v[1]; } uint64x1_t;
typedef struct { float32x4_t val[2]; } float32x4x2_t;
typedef struct { float32x4_t val[4]; } float32x4x4_t;

#define SH static inline
#define L4(e) for (int i_ = 0; i_ < 4; i_++) { e; }
SH float32x4_t vld1q_f32(const float *p) { float32x4_t r; memcpy(r.v, p, 16); return r; }
SH float32x4x4_t vld4q_lane_f32(const float *p, float32x4x4_t a, int lane)   /* p[0..3] into lane of val[0..3] */
{
    for (int k = 0; k < 4; k++) a.val[k].v[lane] = p[k];
    return a;
}
SH void vst1q_f32(float *p, float32x4_t a) { memcpy(p, a.v, 16); }
SH float32x4x2_t vtrnq_f32(float32x4_t a, float32x4_t b)
{
    float32x4x2_t r;
    r.val[0].v[0] = a.v[0]; r.val[0].v[1] = b.v[0]; r.val[0].v[2] = a.v[2]; r.val[0].v[3] = b.v[2];
    r.val[1].v[0] = a.v[1]; r.val[1].v[1] = b.v[1]; r.val[1].v[2] = a.v[3]; r.val[1].v[3] = b.v[3];
    return r;
}
SH float32x2_t vget_low_f32(float32x4_t a) { float32x2_t r = {{a.v[0], a.v[1]}}; return r; }
SH float32x2_t vget_high_f32(float32x4_t a) { float32x2_t r = {{a.v[2], a.v[3]}}; return r; }
SH float32x4_t vcombine_f32(float32x2_t a, float32x2_t b) { float32x4_t r = {{a.v[0], a.v[1], b.v[0], b.v[1]}}; return r; }
SH float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { float32x4_t r; L4(r.v[i_] = a.v[i_] + b.v[i_]); return r; }
SH float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { float32x4_t r; L4(r.v[i_] = a.v[i_] - b.v[i_]); return r; }
SH float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { float32x4_t r; L4(r.v[i_] = a.v[i_] * b.v[i_]); return r; }
SH float32x4_t vmulq_n_f32(float32x4_t a, float b) { float32x4_t r; L4(r.v[i_] = a.v[i_] * b); return r; }
SH float32x4_t vmlaq_f32(float32x4_t a, float32x4_t b, float32x4_t c)   /* a + b c, the product rounded first */
{
    float32x4_t r;
    L4(float p_ = b.v[i_] * c.v[i_]; r.v[i_] = a.v[i_] + p_);
    return r;
}
SH float32x4_t vabsq_f32(float32x4_t a)
{
    float32x4_t r;
    L4(uint32_t u_; memcpy(&u_, &a.v[i_], 4); u_ &= 0x7FFFFFFFu; memcpy(&r.v[i_], &u_, 4));
    return r;
}
SH float32x4_t vdupq_n_f32(float a) { float32x4_t r; L4(r.v[i_] = a); return r; }
SH uint32x4_t vdupq_n_u32(uint32_t a) { uint32x4_t r; L4(r.v[i_] = a); return r; }
SH uint32x4_t vreinterpretq_u32_f32(float32x4_t a) { uint32x4_t r; memcpy(r.v, a.v, 16); return r; }
SH int32x4_t vreinterpretq_s32_f32(float32x4_t a) { int32x4_t r; memcpy(r.v, a.v, 16); return r; }
SH int32x4_t vreinterpretq_s32_u32(uint32x4_t a) { int32x4_t r; memcpy(r.v, a.v, 16); return r; }
SH uint32x4_t vcgtq_s32(int32x4_t a, int32x4_t b) { uint32x4_t r; L4(r.v[i_] = a.v[i_] > b.v[i_] ? ~0u : 0u); return r; }
SH uint32x4_t vcgtq_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r; L4(r.v[i_] = a.v[i_] > b.v[i_] ? ~0u : 0u); return r; }
SH uint32x4_t vcltq_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r; L4(r.v[i_] = a.v[i_] < b.v[i_] ? ~0u : 0u); return r; }
SH uint32x4_t vandq_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r; L4(r.v[i_] = a.v[i_] & b.v[i_]); return r; }
SH uint32x4_t vorrq_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r; L4(r.v[i_] = a.v[i_] | b.v[i_]); return r; }
SH uint32x4_t veorq_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r; L4(r.v[i_] = a.v[i_] ^ b.v[i_]); return r; }
SH uint32x4_t vmvnq_u32(uint32x4_t a) { uint32x4_t r; L4(r.v[i_] = ~a.v[i_]); return r; }
SH uint32x4_t vbslq_u32(uint32x4_t m, uint32x4_t a, uint32x4_t b)
{
    uint32x4_t r;
    L4(r.v[i_] = (m.v[i_] & a.v[i_]) | (~m.v[i_] & b.v[i_]));
    return r;
}
SH uint16x4_t vmovn_u32(uint32x4_t a) { uint16x4_t r; L4(r.v[i_] = (uint16_t)a.v[i_]); return r; }
SH uint64x1_t vreinterpret_u64_u16(uint16x4_t a) { uint64x1_t r; memcpy(r.v, a.v, 8); return r; }
#define vget_lane_u64(a_, n_) ((a_).v[n_])
SH uint32x4_t vld1q_u32(const uint32_t *p) { uint32x4_t r; memcpy(r.v, p, 16); return r; }
SH float32x4_t vmlsq_f32(float32x4_t a, float32x4_t b, float32x4_t c)   /* a - b c, the product rounded first */
{
    float32x4_t r;
    for (int i = 0; i < 4; i++) { float p_ = b.v[i] * c.v[i]; r.v[i] = a.v[i] - p_; }
    return r;
}
SH float32x4_t vmlaq_n_f32(float32x4_t a, float32x4_t b, float c)
{
    float32x4_t r;
    for (int i = 0; i < 4; i++) { float p_ = b.v[i] * c; r.v[i] = a.v[i] + p_; }
    return r;
}
#define vmulq_lane_f32(a_, d_, l_) vmulq_n_f32((a_), (d_).v[l_])
#define vmlaq_lane_f32(a_, b_, d_, l_) vmlaq_n_f32((a_), (b_), (d_).v[l_])
#define vdupq_lane_f32(d_, l_) vdupq_n_f32((d_).v[l_])
SH uint32x2_t vget_low_u32(uint32x4_t a) { uint32x2_t r = {{a.v[0], a.v[1]}}; return r; }
SH uint32x2_t vget_high_u32(uint32x4_t a) { uint32x2_t r = {{a.v[2], a.v[3]}}; return r; }
SH uint32x2_t vorr_u32(uint32x2_t a, uint32x2_t b) { uint32x2_t r = {{a.v[0] | b.v[0], a.v[1] | b.v[1]}}; return r; }
SH uint32x2_t vand_u32(uint32x2_t a, uint32x2_t b) { uint32x2_t r = {{a.v[0] & b.v[0], a.v[1] & b.v[1]}}; return r; }
SH uint32x2_t vrev64_u32(uint32x2_t a) { uint32x2_t r = {{a.v[1], a.v[0]}}; return r; }
SH uint32x2_t vdup_n_u32(uint32_t a) { uint32x2_t r = {{a, a}}; return r; }
#define vget_lane_u32(a_, n_) ((a_).v[n_])
SH uint32x4_t vextq_u32(uint32x4_t a, uint32x4_t b, int n) { uint32x4_t r; L4(r.v[i_] = i_ + n < 4 ? a.v[i_ + n] : b.v[i_ + n - 4]); return r; }
SH uint32x2_t vext_u32(uint32x2_t a, uint32x2_t b, int n) { uint32x2_t r = {{n ? a.v[1] : a.v[0], n ? b.v[0] : a.v[1]}}; return r; }
SH uint32x2_t vpmax_u32(uint32x2_t a, uint32x2_t b) { uint32x2_t r = {{a.v[0] > a.v[1] ? a.v[0] : a.v[1], b.v[0] > b.v[1] ? b.v[0] : b.v[1]}}; return r; }
SH uint32x2_t vpmin_u32(uint32x2_t a, uint32x2_t b) { uint32x2_t r = {{a.v[0] < a.v[1] ? a.v[0] : a.v[1], b.v[0] < b.v[1] ? b.v[0] : b.v[1]}}; return r; }
SH uint64x1_t vreinterpret_u64_u32(uint32x2_t a) { uint64x1_t r; memcpy(r.v, a.v, 8); return r; }

#undef L4
#undef SH
#endif
