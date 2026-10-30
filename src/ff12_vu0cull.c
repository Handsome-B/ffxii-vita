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
#include <stdlib.h>
#include <math.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_defaults.h"

int ff12_vu0cull_on;                               /* --vu0cull: 0 off, 1 on, 2 check */
int ff12_bcext = FF12_DEF_BCEXT;                   /* --bcext: 0 off, 1 the clip forms' extents (rule 2), 2 + check */
static uint64_t st_bx_dec, st_bx_rest, st_bx_chk, st_bx_bad, st_bx_noallc;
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

/* --- the extents rule, scalar (field, 2026-10-29): the box's code from its corners' per-lane extents (min / max over
   the 8 corners: P(max corner) + the edges' negative / positive images), -1 = the corners decide. The NEON path's
   rule in portable C, for the host's statistics and check (FF12_BCSTAT=first:last frames: every box of
   ff12_vu0cull_vi01 classified by both rules and compared with box_code).
   rule 0 (the NEON path before field): every corner inside (code 0), or all corners past one plane's x8 band (3).
   rule 1 (--bcext 1): each bit on its own. bit 1 (all corners outside one plane, A): 1 when one plane's bound is past
   max |w|; 0 when every plane has a corner inside (the lane's min < min |w|, max > -min |w|). bit 0 (some corner
   outside B: x, y past 8 |w|, z past |w|): 0 when every corner is inside B (max |x|, |y| < 8 min |w|, |z| < min |w|);
   1 when the max (or min) corner is past B against max |w|. The "some corner" deductions (bit 1 = 0, bit 0 = 1 by
   the lane's extreme corner) need the extreme to be a corner, so the selectors must be the 8 corners (allc). Margins:
   2^-14 of the magnitude bound (Bv), far above the rounding differences (2^-17 used by the corner loop). */
/* rule 2: the planes by the extents of the linear forms l - s w, l + s w (l = x, y, z): a corner has l > |w| iff
   l - w > 0 and l + w > 0, so "all corners outside +l" is min(l - w) > 0 and min(l + w) > 0, exactly (bit 1); bit 0
   (some corner |l| > s |w|, s = 8 for x, y and 1 for z) is exact when w keeps its sign over the box (then |w| = +-w:
   one form each side), else only its bound-only cases. P, E: the max corner's image and the 3 edges' images. */
static int ext_rule2(const float P[4], const float E[3][4], const float Bv[4], int allc)
{
    float mgw = Bv[3] * (1.0f / 16384.0f);
    float wlo = P[3], whi = P[3];
    for (int l = 0; l < 3; l++) { if (E[l][3] > 0) whi += E[l][3]; else wlo += E[l][3]; }
    int wsg = wlo > mgw ? 1 : whi < -mgw ? -1 : 0;   /* w's sign over the box (0: changes or near 0) */
    int b1 = 0, b1q = 0, b0 = 0, b0q = 0;
    for (int k = 0; k < 3; k++) {
        float sv[2] = {1.0f, 8.0f};
        for (int si = 0; si < (k < 2 ? 2 : 1); si++) {
            float sc = sv[si], hi[2], lo[2];          /* [0]: l - s w, [1]: l + s w */
            for (int g = 0; g < 2; g++) {
                float sg = g ? sc : -sc;
                float pf = P[k] + sg * P[3];
                hi[g] = lo[g] = pf;
                for (int l = 0; l < 3; l++) { float e = E[l][k] + sg * E[l][3]; if (e > 0) hi[g] += e; else lo[g] += e; }
            }
            float mg = (Bv[k] + sc * Bv[3]) * (1.0f / 16384.0f);
            if (si == 0) {                         /* A: planes +l, -l */
                if (lo[0] > mg && lo[1] > mg) b1 = 1;                       /* all l > |w| */
                else if (!(allc && (lo[0] < -mg || lo[1] < -mg))) b1q = 1;
                if (hi[0] < -mg && hi[1] < -mg) b1 = 1;                     /* all l < -|w| */
                else if (!(allc && (hi[0] > mg || hi[1] > mg))) b1q = 1;
            }
            if (si == 1 || k == 2) {               /* B: |l| > s |w| at some corner */
                if ((lo[0] > mg && lo[1] > mg) || (hi[0] < -mg && hi[1] < -mg)) b0 = 1;   /* every corner */
                else if (wsg > 0) {                /* l > s w (form 0 > 0) or l < -s w (form 1 < 0) */
                    if (allc && (hi[0] > mg || lo[1] < -mg)) b0 = 1;
                    else if (!(hi[0] < -mg && lo[1] > mg)) b0q = 1;
                } else if (wsg < 0) {              /* |w| = -w: l > -s w (form 1 > 0) or l < s w (form 0 < 0) */
                    if (allc && (hi[1] > mg || lo[0] < -mg)) b0 = 1;
                    else if (!(hi[1] < -mg && lo[0] > mg)) b0q = 1;
                } else b0q = 1;
            }
        }
    }
    if (!b1 && b1q) return -1;
    if (!b0 && b0q) return -1;
    return b0 | b1 << 1;
}
__attribute__((unused)) static int ext_rule(const uint8_t *q, int allc, int rule)
{
    uint32_t u[10][4];
    float w[10][4];
    memcpy(u, q, sizeof u);
    memcpy(w, q, sizeof w);
    for (int r = 0; r < 10; r++)
        for (int k = 0; k < (r < 8 ? 4 : 3); k++)
            if ((u[r][k] & 0x7F800000u) == 0x7F800000u) return -1;
    float m[4][4], ma[4][4];
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++) {
            float t = w[0][k] * w[4 + j][0], ta = fabsf(w[0][k]) * fabsf(w[4 + j][0]);
            t = t + w[1][k] * w[4 + j][1]; ta = ta + fabsf(w[1][k]) * fabsf(w[4 + j][1]);
            t = t + w[2][k] * w[4 + j][2]; ta = ta + fabsf(w[2][k]) * fabsf(w[4 + j][2]);
            m[j][k] = t + w[3][k] * w[4 + j][3]; ma[j][k] = ta + fabsf(w[3][k]) * fabsf(w[4 + j][3]);
        }
    const float *mn = w[8], *mx = w[9];
    float vmx[4], vmn[4], Bv[4], amax[4], P4[4], E4[3][4];
    for (int k = 0; k < 4; k++) {
        float P = ((m[3][k] + m[2][k] * mx[2]) + m[1][k] * mx[1]) + m[0][k] * mx[0];
        P4[k] = P;
        float B = ((ma[3][k] + ma[2][k] * fabsf(mx[2])) + ma[1][k] * fabsf(mx[1])) + ma[0][k] * fabsf(mx[0]);
        float hi = P, lo = P;
        for (int l = 0; l < 3; l++) {
            float e = m[l][k] * (mn[l] - mx[l]);
            E4[l][k] = e;
            if (e > 0) hi += e; else lo += e;
            B += ma[l][k] * (fabsf(mn[l]) + fabsf(mx[l]));
        }
        vmx[k] = hi; vmn[k] = lo; Bv[k] = B;
        amax[k] = fabsf(hi) > fabsf(lo) ? fabsf(hi) : fabsf(lo);
        if (!(B <= 1e36f)) return -1;
    }
    float awmax = amax[3], awmin = vmn[3] > 0 ? vmn[3] : vmx[3] < 0 ? -vmx[3] : 0.0f;
    if (!(awmax >= 1e-30f)) return -1;
    float mg[3], mg8[3];
    for (int k = 0; k < 3; k++) { mg[k] = (Bv[k] + Bv[3]) * (1.0f / 16384.0f); mg8[k] = (Bv[k] + 8.0f * Bv[3]) * (1.0f / 16384.0f); }
    if (rule == 0) {
        for (int k = 0; k < 3; k++) {
            float g8 = 8.0f * awmax + mg[k];
            if (vmn[k] > g8 || vmx[k] < -g8) return 3;
        }
        for (int k = 0; k < 3; k++) if (!(amax[k] + mg[k] < awmin)) return -1;
        return 0;
    }
    if (rule == 2) return ext_rule2(P4, E4, Bv, allc);
    int b1 = -1, b0 = -1;
    for (int k = 0; k < 3; k++) if (vmn[k] > awmax + mg[k] || vmx[k] < -(awmax + mg[k])) b1 = 1;
    if (b1 < 0 && allc) {
        b1 = 0;
        for (int k = 0; k < 3; k++) if (!(vmn[k] < awmin - mg[k] && vmx[k] > -(awmin - mg[k]))) b1 = -1;
    }
    for (int k = 0; k < 3; k++) {                  /* bit 0 = 1: every corner past (bounds), or the extreme corner (allc) */
        float g = k < 2 ? 8.0f * awmax + mg8[k] : awmax + mg[k];
        if (vmn[k] > g || vmx[k] < -g) b0 = 1;
        if (allc && (vmx[k] > g || vmn[k] < -g)) b0 = 1;
    }
    if (b0 < 0) {
        b0 = 0;
        for (int k = 0; k < 3; k++)
            if (!(k < 2 ? amax[k] + mg8[k] < 8.0f * awmin : amax[k] + mg[k] < awmin)) b0 = -1;
    }
    return b0 < 0 || b1 < 0 ? -1 : b0 | b1 << 1;
}
/* the selectors are the 8 corners (each a 0 / 1 per lane, the 8 combinations all present) */
__attribute__((unused)) static int sel_allc(const uint32_t sm[3][8])
{
    uint32_t seen = 0;
    for (int c = 0; c < 8; c++) seen |= 1u << ((sm[0][c] & 1u) | (sm[1][c] & 2u) | (sm[2][c] & 4u));
    return seen == 0xFFu;
}
static uint64_t bs_n, bs_r0, bs_r1, bs_bad0, bs_bad1, bs_code[4], bs_r1code[4], bs_r2, bs_bad2, bs_r2code[4];
static int bs_lo = -1, bs_hi;
__attribute__((unused)) static void bc_stat(const uint8_t *q, const float s[8][3])
{
    if (bs_lo < 0) {
        const char *e = getenv("FF12_BCSTAT");
        bs_lo = 0; bs_hi = 0;
        if (e) sscanf(e, "%d:%d", &bs_lo, &bs_hi);
    }
    if (!bs_hi || hle_frame < (uint64_t)bs_lo || hle_frame >= (uint64_t)bs_hi) return;
    uint32_t sm[3][8];
    int sel01 = 1;
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) {
            uint32_t b; float f = s[k][l]; memcpy(&b, &f, 4);
            sel01 &= b == 0 || b == 0x80000000u || b == 0x3F800000u;
            sm[l][k] = b == 0x3F800000u ? ~0u : 0u;
        }
    if (!sel01) return;
    int allc = sel_allc(sm);
    uint32_t cd = box_code(q, s);
    int r0 = ext_rule(q, allc, 0), r1 = ext_rule(q, allc, 1);
    bs_n++; bs_code[cd]++;
    if (r0 >= 0) { bs_r0++; if ((uint32_t)r0 != cd) bs_bad0++; }
    int r2 = ext_rule(q, allc, 2);
    if (r2 >= 0) { bs_r2++; bs_r2code[r2]++; if ((uint32_t)r2 != cd && bs_bad2++ < 20) LOG("BCSTAT mismatch f%llu: rule 2 %d, box_code %u\n", (unsigned long long)hle_frame, r2, (unsigned)cd); }
    if (r1 >= 0) { bs_r1++; bs_r1code[r1]++; if ((uint32_t)r1 != cd && bs_bad1++ < 20) LOG("BCSTAT mismatch f%llu: rule 1 %d, box_code %u\n", (unsigned long long)hle_frame, r1, (unsigned)cd); }
}

#if defined(__ARM_NEON)
#include <arm_neon.h>
#else
#include "ff12_neonshim.h"         /* (the host: the same NEON kernels, lane by lane) */
#endif
static inline uint32x2_t or2(uint32x4_t m) { uint32x2_t v = vorr_u32(vget_low_u32(m), vget_high_u32(m)); return vorr_u32(v, vrev64_u32(v)); }
static inline uint32x2_t and2(uint32x4_t m) { uint32x2_t v = vand_u32(vget_low_u32(m), vget_high_u32(m)); return vand_u32(v, vrev64_u32(v)); }
#define U4(x) vreinterpretq_u32_f32(x)
/* --bcext (field, 2026-10-29): rule 2 of ext_rule in NEON on the box with its matrix part made: 1 = decided (*code),
   0 = the corners decide. Each clip form's extents as centre +- radius (C = P + (E0 + E1 + E2) / 2, R = (|E0| + |E1| +
   |E2|) / 2): another rounding than the scalar rule's, far inside the same 2^-14 margin. Forms per lane x, y, z:
   A- = l - w, A+ = l + w (bit 1), B- = l - S w, B+ = l + S w with S = 8, 8, 1 (bit 0). Compares on the floats' bits
   as signed integers against a non-negative margin (x > mg, -x > mg): no VFP compare, one move at the end. The
   selectors must be the 8 corners (the caller checks: sel_allc). */
#define S4(x) vreinterpretq_s32_f32(x)
static inline uint32x4_t gtm(float32x4_t x, float32x4_t mg) { return vcgtq_s32(S4(x), S4(mg)); }
static inline uint32x4_t ltn(float32x4_t x, float32x4_t mg)
{
    return vcgtq_s32(vreinterpretq_s32_u32(veorq_u32(U4(x), vdupq_n_u32(0x80000000u))), S4(mg));
}
static inline __attribute__((always_inline)) int ext_forms(float32x4_t P, float32x4_t E0, float32x4_t E1,
                                                          float32x4_t E2, float32x4_t Bv, uint32x4_t near, uint32_t *code)
{
    static const float SAf[4] = {1.0f, 1.0f, 1.0f, 0.0f}, SBf[4] = {8.0f, 8.0f, 1.0f, 0.0f};
    static const uint32_t XYZ[4] = {~0u, ~0u, ~0u, 0u};
    near = vorrq_u32(near, vcgtq_u32(U4(Bv), vdupq_n_u32(0x7B967699u)));          /* > 1e36 (Bv >= 0) */
    float32x4_t C = vmlaq_n_f32(P, vaddq_f32(vaddq_f32(E0, E1), E2), 0.5f);
    float32x4_t R = vmulq_n_f32(vaddq_f32(vaddq_f32(vabsq_f32(E0), vabsq_f32(E1)), vabsq_f32(E2)), 0.5f);
    float32x4_t Cw = vdupq_lane_f32(vget_high_f32(C), 1), Rw = vdupq_lane_f32(vget_high_f32(R), 1);
    float32x4_t Bw = vdupq_lane_f32(vget_high_f32(Bv), 1);
    float32x4_t hiw = vaddq_f32(Cw, Rw), low = vsubq_f32(Cw, Rw);
    float32x4_t ahw = vabsq_f32(hiw), alw = vabsq_f32(low);
    uint32x4_t awmax = vbslq_u32(vcgtq_u32(U4(ahw), U4(alw)), U4(ahw), U4(alw));
    near = vorrq_u32(near, vcltq_u32(awmax, vdupq_n_u32(0x0DA24260u)));            /* max |w| < 1e-30 */
    const float32x4_t SA = vld1q_f32(SAf), SB = vld1q_f32(SBf);
    float32x4_t e0w = vdupq_lane_f32(vget_high_f32(E0), 1), e1w = vdupq_lane_f32(vget_high_f32(E1), 1);
    float32x4_t e2w = vdupq_lane_f32(vget_high_f32(E2), 1);
    const float32x4_t k14 = vdupq_n_f32(1.0f / 16384.0f);
    float32x4_t mgA = vmulq_f32(vmlaq_f32(Bv, SA, Bw), k14), mgB = vmulq_f32(vmlaq_f32(Bv, SB, Bw), k14);
    float32x4_t mgw = vmulq_f32(Bw, k14);
#define FORM(S, OP, hi, lo) do { \
        float32x4_t cf = OP(C, S, Cw); \
        float32x4_t rf = vaddq_f32(vaddq_f32(vabsq_f32(OP(E0, S, e0w)), vabsq_f32(OP(E1, S, e1w))), vabsq_f32(OP(E2, S, e2w))); \
        rf = vmulq_n_f32(rf, 0.5f); hi = vaddq_f32(cf, rf); lo = vsubq_f32(cf, rf); } while (0)
    float32x4_t hAm, lAm, hAp, lAp, hBm, lBm, hBp, lBp;
    FORM(SA, vmlsq_f32, hAm, lAm);
    FORM(SA, vmlaq_f32, hAp, lAp);
    FORM(SB, vmlsq_f32, hBm, lBm);
    FORM(SB, vmlaq_f32, hBp, lBp);
#undef FORM
    const uint32x4_t xyz = vld1q_u32(XYZ), nxyz = vmvnq_u32(xyz);
    /* bit 1: a plane with every corner outside; or every plane with a corner inside */
    uint32x4_t b1o = vorrq_u32(vandq_u32(gtm(lAm, mgA), gtm(lAp, mgA)), vandq_u32(ltn(hAp, mgA), ltn(hAm, mgA)));
    uint32x4_t b1z = vandq_u32(vorrq_u32(ltn(lAm, mgA), ltn(lAp, mgA)), vorrq_u32(gtm(hAp, mgA), gtm(hAm, mgA)));
    /* bit 0: every corner past B; or (w's sign fixed over the box) some corner past / none */
    uint32x4_t ball = vorrq_u32(vandq_u32(gtm(lBm, mgB), gtm(lBp, mgB)), vandq_u32(ltn(hBm, mgB), ltn(hBp, mgB)));
    uint32x4_t wpos = gtm(low, mgw), wneg = ltn(hiw, mgw);
    uint32x4_t some = vorrq_u32(vandq_u32(wpos, vorrq_u32(gtm(hBm, mgB), ltn(lBp, mgB))),
                                vandq_u32(wneg, vorrq_u32(gtm(hBp, mgB), ltn(lBm, mgB))));
    uint32x4_t none = vorrq_u32(vandq_u32(wpos, vandq_u32(ltn(hBm, mgB), gtm(lBp, mgB))),
                                vandq_u32(wneg, vandq_u32(ltn(hBp, mgB), gtm(lBm, mgB))));
    uint32x2_t r = vand_u32(or2(vandq_u32(b1o, xyz)), vdup_n_u32(1));
    r = vorr_u32(r, vand_u32(and2(vorrq_u32(b1z, nxyz)), vdup_n_u32(2)));
    r = vorr_u32(r, vand_u32(or2(vandq_u32(vorrq_u32(ball, some), xyz)), vdup_n_u32(4)));
    r = vorr_u32(r, vand_u32(and2(vorrq_u32(none, nxyz)), vdup_n_u32(8)));
    r = vorr_u32(r, vand_u32(or2(near), vdup_n_u32(16)));
    uint32_t v = vget_lane_u32(r, 0);              /* the one move */
    if ((v & 16) || !(v & 3) || !(v & 12)) return 0;
    *code = (v & 4 ? 1u : 0u) | (v & 1 ? 2u : 0u);
    return 1;
}

static int box_code_neon4(const uint8_t *q, uint32_t *code)
{
    /* (each row loaded at its use, no array: the working set stays in the 16 q registers) */
    const float *f = (const float *)(const void *)q;
    float32x4_t mnv = vld1q_f32(f + 32), mxv = vld1q_f32(f + 36), d = vsubq_f32(mnv, mxv), amx = vabsq_f32(mxv);
    float32x4_t cv = vaddq_f32(vaddq_f32(amx, amx), vabsq_f32(mnv));
    float32x2_t xl = vget_low_f32(mxv), xh = vget_high_f32(mxv), dl = vget_low_f32(d), dh = vget_high_f32(d);
    float32x2_t cl = vget_low_f32(cv), ch = vget_high_f32(cv);
    float32x4_t w = vld1q_f32(f + 28);                                  /* W3 */
    float32x4_t pv = w, uv = vabsq_f32(w);
    w = vld1q_f32(f + 16);                                              /* W0 */
    pv = vmlaq_lane_f32(pv, w, xl, 0); uv = vmlaq_lane_f32(uv, vabsq_f32(w), cl, 0);
    float32x4_t e0 = vmulq_lane_f32(w, dl, 0);
    w = vld1q_f32(f + 20);                                              /* W1 */
    pv = vmlaq_lane_f32(pv, w, xl, 1); uv = vmlaq_lane_f32(uv, vabsq_f32(w), cl, 1);
    float32x4_t e1 = vmulq_lane_f32(w, dl, 1);
    w = vld1q_f32(f + 24);                                              /* W2 */
    pv = vmlaq_lane_f32(pv, w, xh, 0); uv = vmlaq_lane_f32(uv, vabsq_f32(w), ch, 0);
    float32x4_t e2 = vmulq_lane_f32(w, dh, 0);
    float32x4_t a = vld1q_f32(f);                                       /* A0 */
    float32x4_t P = vmulq_lane_f32(a, vget_low_f32(pv), 0), E0 = vmulq_lane_f32(a, vget_low_f32(e0), 0);
    float32x4_t E1 = vmulq_lane_f32(a, vget_low_f32(e1), 0), E2 = vmulq_lane_f32(a, vget_low_f32(e2), 0);
    float32x4_t Bv = vmulq_lane_f32(vabsq_f32(a), vget_low_f32(uv), 0);
#define ROW(i, half, ln) a = vld1q_f32(f + 4 * (i)); \
    P = vmlaq_lane_f32(P, a, half(pv), ln); E0 = vmlaq_lane_f32(E0, a, half(e0), ln); \
    E1 = vmlaq_lane_f32(E1, a, half(e1), ln); E2 = vmlaq_lane_f32(E2, a, half(e2), ln); \
    Bv = vmlaq_lane_f32(Bv, vabsq_f32(a), half(uv), ln)
    ROW(1, vget_low_f32, 1);
    ROW(2, vget_high_f32, 0);
    ROW(3, vget_high_f32, 1);
#undef ROW
    /* an input of exponent 255 (the VU clamps it; not here) makes Bv not finite: inf, or NaN by inf x 0 - every input
       reaches every lane of Bv through |A| (|W| c) with c's lanes x, y, z (|mn|, |mx|), or Bv's own lane (A) - and
       ext_forms sends Bv > 1e36 (on the bits: NaN, inf too) to the corners */
    return ext_forms(P, E0, E1, E2, Bv, vdupq_n_u32(0), code);
}

#if defined(__ARM_NEON)
/* NEON (round to nearest, flush to zero: not the FPU mode) with an error bound per value: the same operations on the
   operands' magnitudes give each sum's magnitude bound S; a compare whose two sides lie within 2^-17 (S1 + S2) (far
   above the few-ulp difference of the two rounding modes over these 4-8 operations, the matrix product included)
   is not decided here, nor any operand or result near the float range's ends: 0 = the scalar path decides the box */
/* (A9: every NEON / VFP -> ARM register move stalls the pipeline: the box stays in NEON registers, one move at the
   end) */
static inline void bc4(float32x4_t v, float32x4_t o[4])
{
    o[0] = vdupq_lane_f32(vget_low_f32(v), 0); o[1] = vdupq_lane_f32(vget_low_f32(v), 1);
    o[2] = vdupq_lane_f32(vget_high_f32(v), 0); o[3] = vdupq_lane_f32(vget_high_f32(v), 1);
}
/* (float compares are lowered to VFP compares + VMRS under -fno-fast-math: compares here are on the bits of
   non-negative floats, the sign by VTST) */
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

__attribute__((unused)) static int box_code_neon3(const uint8_t *q, const NMat *M, uint32_t *code)
{
    uint32x4_t w8 = vld1q_u32((const uint32_t *)(const void *)(q + 128));
    uint32x4_t w9 = vld1q_u32((const uint32_t *)(const void *)(q + 144));
    const uint32x4_t e255 = vdupq_n_u32(0x7F800000u);
    uint32x4_t near = vorrq_u32(M->bad, vceqq_u32(vandq_u32(vsetq_lane_u32(0, w8, 3), e255), e255));
    near = vorrq_u32(near, vceqq_u32(vandq_u32(vsetq_lane_u32(0, w9, 3), e255), e255));
    float32x4_t mnv = vreinterpretq_f32_u32(w8), mxv = vreinterpretq_f32_u32(w9);
    float32x4_t d = vsubq_f32(mnv, mxv), ax = vabsq_f32(mxv), sab = vaddq_f32(vabsq_f32(mnv), ax);
    float32x2_t xl = vget_low_f32(mxv), xh = vget_high_f32(mxv), dl = vget_low_f32(d), dh = vget_high_f32(d);
    float32x2_t al = vget_low_f32(ax), ah = vget_high_f32(ax), sl = vget_low_f32(sab), sh = vget_high_f32(sab);
    float32x4_t P = vmlaq_lane_f32(vmlaq_lane_f32(vmlaq_lane_f32(M->m[3], M->m[2], xh, 0), M->m[1], xl, 1), M->m[0], xl, 0);
    float32x4_t E0 = vmulq_lane_f32(M->m[0], dl, 0), E1 = vmulq_lane_f32(M->m[1], dl, 1), E2 = vmulq_lane_f32(M->m[2], dh, 0);
    float32x4_t Bv = vmlaq_lane_f32(vmlaq_lane_f32(vmlaq_lane_f32(M->ma[3], M->ma[2], ah, 0), M->ma[1], al, 1), M->ma[0], al, 0);
    Bv = vmlaq_lane_f32(vmlaq_lane_f32(vmlaq_lane_f32(Bv, M->ma[0], sl, 0), M->ma[1], sl, 1), M->ma[2], sh, 0);
    return ext_forms(P, E0, E1, E2, Bv, near, code);
}
/* the box's P, E0-E2 and bound Bv straight from its quadwords, without the material x world product (m = A W): by
   associativity P = A (W3 + mx.x W0 + mx.y W1 + mx.z W2), E_l = A (d_l W_l), Bv = |A| (|W3| + sum c_l |W_l|) with
   c_l = 2 |mx_l| + |mn_l| (A v = sum_r A_r v_r: the material's rows by the vector's lanes). Another rounding order than
   the VU's, bounded by Bv like the corner path's (every partial product's magnitude is under |A| |W| (|mx| + |mn|)). */
static int box_code_neon(const uint8_t *q, const uint32_t sm[3][8], uint32_t *code)
{
    NMat M;
    neon_mat(q, &M);
    return box_code_neon2(q, &M, sm, code);
}
#endif

/* --bcext 1 (field): rule 2 on four boxes at once, one per lane (structure of arrays: no lane duplicates, no unused w
   lane, four independent chains for the in-order A9). Per box as box_code_neon4: P = A p, E_l = A e_l, Bv = |A| u with
   p = W3 + sum mx_l W_l, e_l = d_l W_l, u = |W3| + sum c_l |W_l| (c_l = 2 |mx_l| + |mn_l|), then the forms l -+ S w by
   centre +- radius (half E: Eh). The host runs this same code through ff12_neonshim.h. Returns 4 bits per box (box b
   at bits 16 b): bit 3 decided, bits 0-1 the code. */
#if !defined(__ARM_NEON)
#include "ff12_neonshim.h"
#endif
static inline __attribute__((always_inline)) void tr4(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d,
                                                      float32x4_t o[4])
{
    float32x4x2_t t0 = vtrnq_f32(a, b), t1 = vtrnq_f32(c, d);
    o[0] = vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0]));
    o[1] = vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1]));
    o[2] = vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0]));
    o[3] = vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1]));
}
#define XU(x) vreinterpretq_u32_f32(x)
/* x > mg, -x > mg (mg >= 0): on the bits as signed integers */
static inline __attribute__((always_inline)) uint32x4_t xgt(float32x4_t x, float32x4_t mg)
{
    return vcgtq_s32(vreinterpretq_s32_f32(x), vreinterpretq_s32_f32(mg));
}
static inline __attribute__((always_inline)) uint32x4_t xlt(float32x4_t x, float32x4_t mg)
{
    return vcgtq_s32(vreinterpretq_s32_u32(veorq_u32(XU(x), vdupq_n_u32(0x80000000u))), vreinterpretq_s32_f32(mg));
}
__attribute__((unused)) static uint64_t bx4a(const uint8_t *q0, const uint8_t *q1, const uint8_t *q2, const uint8_t *q3)
{
#define LD(q, i) vld1q_f32((const float *)(const void *)((q) + 16 * (i)))
#define ROWT(i) tr4(LD(q0, i), LD(q1, i), LD(q2, i), LD(q3, i), t)
    float32x4_t t[4];
    ROWT(8);
    const float32x4_t mn0 = t[0], mn1 = t[1], mn2 = t[2];
    ROWT(9);
    const float32x4_t mx0 = t[0], mx1 = t[1], mx2 = t[2];
    const float32x4_t d0 = vsubq_f32(mn0, mx0), d1 = vsubq_f32(mn1, mx1), d2 = vsubq_f32(mn2, mx2);
    const float32x4_t c0 = vaddq_f32(vaddq_f32(vabsq_f32(mx0), vabsq_f32(mx0)), vabsq_f32(mn0));
    const float32x4_t c1 = vaddq_f32(vaddq_f32(vabsq_f32(mx1), vabsq_f32(mx1)), vabsq_f32(mn1));
    const float32x4_t c2 = vaddq_f32(vaddq_f32(vabsq_f32(mx2), vabsq_f32(mx2)), vabsq_f32(mn2));
    float32x4_t p[4], u[4], e0[4], e1[4], e2[4];
    ROWT(7);                                       /* W3 */
    for (int r = 0; r < 4; r++) { p[r] = t[r]; u[r] = vabsq_f32(t[r]); }
    ROWT(4);                                       /* W0 */
    for (int r = 0; r < 4; r++) { p[r] = vmlaq_f32(p[r], t[r], mx0); u[r] = vmlaq_f32(u[r], vabsq_f32(t[r]), c0); e0[r] = vmulq_f32(t[r], d0); }
    ROWT(5);                                       /* W1 */
    for (int r = 0; r < 4; r++) { p[r] = vmlaq_f32(p[r], t[r], mx1); u[r] = vmlaq_f32(u[r], vabsq_f32(t[r]), c1); e1[r] = vmulq_f32(t[r], d1); }
    ROWT(6);                                       /* W2 */
    for (int r = 0; r < 4; r++) { p[r] = vmlaq_f32(p[r], t[r], mx2); u[r] = vmlaq_f32(u[r], vabsq_f32(t[r]), c2); e2[r] = vmulq_f32(t[r], d2); }
    float32x4_t P[4], E0[4], E1[4], E2[4], B[4];
    ROWT(0);                                       /* A0 (lanes: k) */
    for (int k = 0; k < 4; k++) {
        P[k] = vmulq_f32(t[k], p[0]); E0[k] = vmulq_f32(t[k], e0[0]); E1[k] = vmulq_f32(t[k], e1[0]);
        E2[k] = vmulq_f32(t[k], e2[0]); B[k] = vmulq_f32(vabsq_f32(t[k]), u[0]);
    }
    for (int r = 1; r < 4; r++) {
        ROWT(r);
        for (int k = 0; k < 4; k++) {
            P[k] = vmlaq_f32(P[k], t[k], p[r]); E0[k] = vmlaq_f32(E0[k], t[k], e0[r]); E1[k] = vmlaq_f32(E1[k], t[k], e1[r]);
            E2[k] = vmlaq_f32(E2[k], t[k], e2[r]); B[k] = vmlaq_f32(B[k], vabsq_f32(t[k]), u[r]);
        }
    }
#undef ROWT
#undef LD
    /* centre C = P + (E0 + E1 + E2) / 2; half edges Eh */
    float32x4_t C[4];
    for (int k = 0; k < 4; k++) {
        E0[k] = vmulq_n_f32(E0[k], 0.5f); E1[k] = vmulq_n_f32(E1[k], 0.5f); E2[k] = vmulq_n_f32(E2[k], 0.5f);
        C[k] = vaddq_f32(vaddq_f32(vaddq_f32(P[k], E0[k]), E1[k]), E2[k]);
    }
    const float32x4_t Rw = vaddq_f32(vaddq_f32(vabsq_f32(E0[3]), vabsq_f32(E1[3])), vabsq_f32(E2[3]));
    const float32x4_t hiw = vaddq_f32(C[3], Rw), low = vsubq_f32(C[3], Rw);
    const uint32x4_t ahw = XU(vabsq_f32(hiw)), alw = XU(vabsq_f32(low));
    const uint32x4_t awmax = vbslq_u32(vcgtq_u32(ahw, alw), ahw, alw);
    const uint32x4_t big = vdupq_n_u32(0x7B967699u);                    /* 1e36 */
    uint32x4_t near = vcltq_u32(awmax, vdupq_n_u32(0x0DA24260u));        /* max |w| < 1e-30 */
    for (int k = 0; k < 4; k++) near = vorrq_u32(near, vcgtq_u32(XU(B[k]), big));   /* (inf, NaN: the inputs' exponent 255) */
    const float32x4_t k14 = vdupq_n_f32(1.0f / 16384.0f);
    const float32x4_t mgw = vmulq_f32(B[3], k14);
    const uint32x4_t wpos = xgt(low, mgw), wneg = xlt(hiw, mgw);
    uint32x4_t b1o = vdupq_n_u32(0), b1z = vdupq_n_u32(~0u), b0o = vdupq_n_u32(0), b0z = vdupq_n_u32(~0u);
    for (int k = 0; k < 3; k++) {
        float32x4_t hi[4], lo[4];                  /* forms: 0 l - w, 1 l + w, 2 l - 8 w, 3 l + 8 w */
        const float sv[4] = {-1.0f, 1.0f, -8.0f, 8.0f};
        const int nf = k < 2 ? 4 : 2;
        for (int g = 0; g < nf; g++) {
            const float32x4_t S = vdupq_n_f32(sv[g]);
            float32x4_t cf = vmlaq_f32(C[k], S, C[3]);
            float32x4_t rf = vaddq_f32(vaddq_f32(vabsq_f32(vmlaq_f32(E0[k], S, E0[3])), vabsq_f32(vmlaq_f32(E1[k], S, E1[3]))),
                                       vabsq_f32(vmlaq_f32(E2[k], S, E2[3])));
            hi[g] = vaddq_f32(cf, rf); lo[g] = vsubq_f32(cf, rf);
        }
        const float32x4_t mgA = vmulq_f32(vaddq_f32(B[k], B[3]), k14);
        b1o = vorrq_u32(b1o, vorrq_u32(vandq_u32(xgt(lo[0], mgA), xgt(lo[1], mgA)), vandq_u32(xlt(hi[1], mgA), xlt(hi[0], mgA))));
        b1z = vandq_u32(b1z, vandq_u32(vorrq_u32(xlt(lo[0], mgA), xlt(lo[1], mgA)), vorrq_u32(xgt(hi[1], mgA), xgt(hi[0], mgA))));
        const int m = k < 2 ? 2 : 0;               /* B: x, y against 8 w; z against w (as A) */
        const float32x4_t mgB = k < 2 ? vmulq_f32(vmlaq_f32(B[k], vdupq_n_f32(8.0f), B[3]), k14) : mgA;
        const float32x4_t hBm = hi[m], lBm = lo[m], hBp = hi[m + 1], lBp = lo[m + 1];
        uint32x4_t ball = vorrq_u32(vandq_u32(xgt(lBm, mgB), xgt(lBp, mgB)), vandq_u32(xlt(hBm, mgB), xlt(hBp, mgB)));
        uint32x4_t some = vorrq_u32(vandq_u32(wpos, vorrq_u32(xgt(hBm, mgB), xlt(lBp, mgB))),
                                    vandq_u32(wneg, vorrq_u32(xgt(hBp, mgB), xlt(lBm, mgB))));
        uint32x4_t none = vorrq_u32(vandq_u32(wpos, vandq_u32(xlt(hBm, mgB), xgt(lBp, mgB))),
                                    vandq_u32(wneg, vandq_u32(xlt(hBp, mgB), xgt(lBm, mgB))));
        b0o = vorrq_u32(b0o, vorrq_u32(ball, some));
        b0z = vandq_u32(b0z, none);
    }
    uint32x4_t dec = vandq_u32(vmvnq_u32(near), vandq_u32(vorrq_u32(b1o, b1z), vorrq_u32(b0o, b0z)));
    uint32x4_t v = vorrq_u32(vorrq_u32(vandq_u32(dec, vdupq_n_u32(8)), vandq_u32(b1o, vdupq_n_u32(2))), vandq_u32(b0o, vdupq_n_u32(1)));
    return vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(v)), 0);   /* (the one move) */
}
/* the same, in phases with few live values (the A9's 16 q registers: the one-piece form above spilled ~45 % of its
   instructions as d-register pairs): transposed rows and per-row partial results through an aligned scratch buffer
   with one 128-bit store / load each, the A product in two halves of k, the masks folded form by form */
#define BLD(i) vld1q_f32(bf + 4 * (i))
#define BST(i, v) vst1q_f32(bf + 4 * (i), (v))
static uint64_t bx4p(const uint8_t *q0, const uint8_t *q1, const uint8_t *q2, const uint8_t *q3)
{
    float bf[4 * 56] __attribute__((aligned(16)));  /* 0-15 rows' transposes, 16-35 p u e0 e1 e2 per r, 36-55 per k */
#define LP(q, i) ((const float *)(const void *)((q) + 16 * (i)))
#define ROWT(i) do { float32x4x4_t x_; x_.val[0] = x_.val[1] = x_.val[2] = x_.val[3] = vdupq_n_f32(0.0f); \
        x_ = vld4q_lane_f32(LP(q0, i), x_, 0); x_ = vld4q_lane_f32(LP(q1, i), x_, 1); \
        x_ = vld4q_lane_f32(LP(q2, i), x_, 2); x_ = vld4q_lane_f32(LP(q3, i), x_, 3); \
        t[0] = x_.val[0]; t[1] = x_.val[1]; t[2] = x_.val[2]; t[3] = x_.val[3]; } while (0)
    float32x4_t t[4];
    ROWT(8);
    const float32x4_t mn0 = t[0], mn1 = t[1], mn2 = t[2];
    ROWT(9);
    const float32x4_t mx0 = t[0], mx1 = t[1], mx2 = t[2];
    const float32x4_t d0 = vsubq_f32(mn0, mx0), d1 = vsubq_f32(mn1, mx1), d2 = vsubq_f32(mn2, mx2);
    const float32x4_t c0 = vaddq_f32(vaddq_f32(vabsq_f32(mx0), vabsq_f32(mx0)), vabsq_f32(mn0));
    const float32x4_t c1 = vaddq_f32(vaddq_f32(vabsq_f32(mx1), vabsq_f32(mx1)), vabsq_f32(mn1));
    const float32x4_t c2 = vaddq_f32(vaddq_f32(vabsq_f32(mx2), vabsq_f32(mx2)), vabsq_f32(mn2));
    ROWT(4); BST(0, t[0]); BST(1, t[1]); BST(2, t[2]); BST(3, t[3]);          /* W0 (lanes: r) */
    ROWT(5); BST(4, t[0]); BST(5, t[1]); BST(6, t[2]); BST(7, t[3]);          /* W1 */
    ROWT(6); BST(8, t[0]); BST(9, t[1]); BST(10, t[2]); BST(11, t[3]);        /* W2 */
    ROWT(7); BST(12, t[0]); BST(13, t[1]); BST(14, t[2]); BST(15, t[3]);      /* W3 */
#define PUE(r) do { \
        float32x4_t w0 = BLD(r), w1 = BLD(4 + (r)), w2 = BLD(8 + (r)), w3 = BLD(12 + (r)); \
        BST(16 + 5 * (r), vmlaq_f32(vmlaq_f32(vmlaq_f32(w3, w0, mx0), w1, mx1), w2, mx2)); \
        BST(17 + 5 * (r), vmlaq_f32(vmlaq_f32(vmlaq_f32(vabsq_f32(w3), vabsq_f32(w0), c0), vabsq_f32(w1), c1), vabsq_f32(w2), c2)); \
        BST(18 + 5 * (r), vmulq_f32(w0, d0)); BST(19 + 5 * (r), vmulq_f32(w1, d1)); BST(20 + 5 * (r), vmulq_f32(w2, d2)); \
    } while (0)
    PUE(0); PUE(1); PUE(2); PUE(3);
#undef PUE
    ROWT(0); BST(0, t[0]); BST(1, t[1]); BST(2, t[2]); BST(3, t[3]);          /* A0 (lanes: k) */
    ROWT(1); BST(4, t[0]); BST(5, t[1]); BST(6, t[2]); BST(7, t[3]);
    ROWT(2); BST(8, t[0]); BST(9, t[1]); BST(10, t[2]); BST(11, t[3]);
    ROWT(3); BST(12, t[0]); BST(13, t[1]); BST(14, t[2]); BST(15, t[3]);
#undef ROWT
#undef LP
    /* per k: P, E0-E2 halved, B at 36 + 5 k; two k at a time, r outermost (p u e loaded once per r for both) */
#define KR(r, k, P, E0, E1, E2, B, first) do { \
        float32x4_t a_ = BLD(4 * (r) + (k)); \
        if (first) { P = vmulq_f32(a_, p_); E0 = vmulq_f32(a_, e0_); E1 = vmulq_f32(a_, e1_); E2 = vmulq_f32(a_, e2_); \
                     B = vmulq_f32(vabsq_f32(a_), u_); } \
        else { P = vmlaq_f32(P, a_, p_); E0 = vmlaq_f32(E0, a_, e0_); E1 = vmlaq_f32(E1, a_, e1_); \
               E2 = vmlaq_f32(E2, a_, e2_); B = vmlaq_f32(B, vabsq_f32(a_), u_); } } while (0)
#define KOUT(k, P, E0, E1, E2, B) do { \
        E0 = vmulq_n_f32(E0, 0.5f); E1 = vmulq_n_f32(E1, 0.5f); E2 = vmulq_n_f32(E2, 0.5f); \
        BST(36 + 5 * (k), vaddq_f32(vaddq_f32(vaddq_f32(P, E0), E1), E2)); \
        BST(37 + 5 * (k), E0); BST(38 + 5 * (k), E1); BST(39 + 5 * (k), E2); BST(40 + 5 * (k), B); } while (0)
#define KPAIR(ka, kb) do { \
        float32x4_t Pa, E0a, E1a, E2a, Ba, Pb, E0b, E1b, E2b, Bb, p_, u_, e0_, e1_, e2_; \
        p_ = BLD(16); u_ = BLD(17); e0_ = BLD(18); e1_ = BLD(19); e2_ = BLD(20); \
        KR(0, ka, Pa, E0a, E1a, E2a, Ba, 1); KR(0, kb, Pb, E0b, E1b, E2b, Bb, 1); \
        p_ = BLD(21); u_ = BLD(22); e0_ = BLD(23); e1_ = BLD(24); e2_ = BLD(25); \
        KR(1, ka, Pa, E0a, E1a, E2a, Ba, 0); KR(1, kb, Pb, E0b, E1b, E2b, Bb, 0); \
        p_ = BLD(26); u_ = BLD(27); e0_ = BLD(28); e1_ = BLD(29); e2_ = BLD(30); \
        KR(2, ka, Pa, E0a, E1a, E2a, Ba, 0); KR(2, kb, Pb, E0b, E1b, E2b, Bb, 0); \
        p_ = BLD(31); u_ = BLD(32); e0_ = BLD(33); e1_ = BLD(34); e2_ = BLD(35); \
        KR(3, ka, Pa, E0a, E1a, E2a, Ba, 0); KR(3, kb, Pb, E0b, E1b, E2b, Bb, 0); \
        KOUT(ka, Pa, E0a, E1a, E2a, Ba); KOUT(kb, Pb, E0b, E1b, E2b, Bb); } while (0)
    KPAIR(0, 1); KPAIR(2, 3);
#undef KPAIR
#undef KOUT
#undef KR
    /* w: C3 +- R3 */
    const float32x4_t Cw = BLD(51), e0w = BLD(52), e1w = BLD(53), e2w = BLD(54), Bw = BLD(55);
    const float32x4_t Rw = vaddq_f32(vaddq_f32(vabsq_f32(e0w), vabsq_f32(e1w)), vabsq_f32(e2w));
    const float32x4_t hiw = vaddq_f32(Cw, Rw), low = vsubq_f32(Cw, Rw);
    const uint32x4_t ahw = vreinterpretq_u32_f32(vabsq_f32(hiw)), alw = vreinterpretq_u32_f32(vabsq_f32(low));
    const uint32x4_t awmax = vbslq_u32(vcgtq_u32(ahw, alw), ahw, alw);
    const uint32x4_t big = vdupq_n_u32(0x7B967699u);                    /* 1e36 */
    uint32x4_t near = vorrq_u32(vcltq_u32(awmax, vdupq_n_u32(0x0DA24260u)), vcgtq_u32(vreinterpretq_u32_f32(Bw), big));
    const float32x4_t k14 = vdupq_n_f32(1.0f / 16384.0f), mgw = vmulq_f32(Bw, k14);
    const uint32x4_t wpos = xgt(low, mgw), wneg = xlt(hiw, mgw);
    uint32x4_t b1o = vdupq_n_u32(0), b1z = vdupq_n_u32(~0u), b0o = vdupq_n_u32(0), b0z = vdupq_n_u32(~0u);
    /* one form's extents: hi, lo of l + s w (s: a scalar) */
#define FORM(k, sv, hi, lo) do { \
        const float32x4_t S_ = vdupq_n_f32(sv); \
        float32x4_t cf_ = vmlaq_f32(BLD(36 + 5 * (k)), S_, Cw); \
        float32x4_t rf_ = vaddq_f32(vaddq_f32(vabsq_f32(vmlaq_f32(BLD(37 + 5 * (k)), S_, e0w)), \
                                              vabsq_f32(vmlaq_f32(BLD(38 + 5 * (k)), S_, e1w))), \
                                    vabsq_f32(vmlaq_f32(BLD(39 + 5 * (k)), S_, e2w))); \
        hi = vaddq_f32(cf_, rf_); lo = vsubq_f32(cf_, rf_); } while (0)
    #define KFORMS(k) do {\
        const float32x4_t Bk = BLD(40 + 5 * k); \
        near = vorrq_u32(near, vcgtq_u32(vreinterpretq_u32_f32(Bk), big)); \
        float32x4_t h0, l0, h1, l1; \
        FORM(k, -1.0f, h0, l0);                    /* l - w */ \
        FORM(k, 1.0f, h1, l1);                     /* l + w */ \
        const float32x4_t mgA = vmulq_f32(vaddq_f32(Bk, Bw), k14); \
        const uint32x4_t gl0 = xgt(l0, mgA), gl1 = xgt(l1, mgA), lh0 = xlt(h0, mgA), lh1 = xlt(h1, mgA); \
        const uint32x4_t ll0 = xlt(l0, mgA), ll1 = xlt(l1, mgA), gh0 = xgt(h0, mgA), gh1 = xgt(h1, mgA); \
        b1o = vorrq_u32(b1o, vorrq_u32(vandq_u32(gl0, gl1), vandq_u32(lh0, lh1))); \
        b1z = vandq_u32(b1z, vandq_u32(vorrq_u32(ll0, ll1), vorrq_u32(gh0, gh1))); \
        uint32x4_t gm, gp, lm, lp, hm, hp, km, kp;   /* B's forms (m: l - S w, p: l + S w): lo > mg, lo < -mg, hi < -mg, hi > mg */ \
        if (k < 2) { \
            float32x4_t h2, l2, h3, l3; \
            FORM(k, -8.0f, h2, l2); \
            FORM(k, 8.0f, h3, l3); \
            const float32x4_t mgB = vmulq_f32(vmlaq_f32(Bk, vdupq_n_f32(8.0f), Bw), k14); \
            gm = xgt(l2, mgB); gp = xgt(l3, mgB); lm = xlt(l2, mgB); lp = xlt(l3, mgB); \
            hm = xlt(h2, mgB); hp = xlt(h3, mgB); km = xgt(h2, mgB); kp = xgt(h3, mgB); \
        } else { gm = gl0; gp = gl1; lm = ll0; lp = ll1; hm = lh0; hp = lh1; km = gh0; kp = gh1; } \
        const uint32x4_t ball = vorrq_u32(vandq_u32(gm, gp), vandq_u32(hm, hp)); \
        const uint32x4_t some = vorrq_u32(vandq_u32(wpos, vorrq_u32(km, lp)), vandq_u32(wneg, vorrq_u32(kp, lm))); \
        const uint32x4_t none = vorrq_u32(vandq_u32(wpos, vandq_u32(hm, gp)), vandq_u32(wneg, vandq_u32(hp, gm))); \
        b0o = vorrq_u32(b0o, vorrq_u32(ball, some)); \
        b0z = vandq_u32(b0z, none); \
    } while (0)
    KFORMS(0); KFORMS(1); KFORMS(2);
    #undef KFORMS
#undef FORM
    uint32x4_t dec = vandq_u32(vmvnq_u32(near), vandq_u32(vorrq_u32(b1o, b1z), vorrq_u32(b0o, b0z)));
    uint32x4_t v = vorrq_u32(vorrq_u32(vandq_u32(dec, vdupq_n_u32(8)), vandq_u32(b1o, vdupq_n_u32(2))), vandq_u32(b0o, vdupq_n_u32(1)));
    return vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(v)), 0);
}
#undef BLD
#undef BST
#undef XU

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
/* --bcbench F (debug, field): once, at the first group at or after frame F with 4+ boxes: 1000 runs each of the parts
   of a group's box codes on that group (the 4-box kernel, the one-box kernels, the corner path, vi01 whole), logged as
   BCBENCH; device timings without the sampler */
int ff12_bcbench;
uint32_t ff12_vu0cull_vi01(const uint8_t *boxes, uint32_t n, uint32_t known, uint32_t kcodes);
void ff12_bcbench_run(const uint8_t *boxes, uint32_t n)
{
    static int done;
    if (done || !ff12_bcbench || hle_frame < (uint64_t)ff12_bcbench || n < 4) return;
    done = 1;
    volatile uint64_t acc = 0;
    uint64_t t0 = hle_plat_pace_now_us();
    for (int k = 0; k < 1000; k++) acc += bx4p(boxes, boxes + 160, boxes + 320, boxes + 480);
    uint64_t t1 = hle_plat_pace_now_us();
    for (int k = 0; k < 1000; k++) acc += bx4a(boxes, boxes + 160, boxes + 320, boxes + 480);
    uint64_t t1a = hle_plat_pace_now_us(), us_b = t1 - t0, us_a = t1a - t1;
    t1 = t1a;
    float s[8][3];
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) { uint32_t v; memcpy(&v, rt_vu0_mem + 16 * k + 4 * l, 4); s[k][l] = CL(v); }
    for (int k = 0; k < 1000; k++) acc += box_code(boxes, s);
    uint64_t t2 = hle_plat_pace_now_us();
    for (int k = 0; k < 1000; k++) acc += ff12_vu0cull_vi01(boxes, n, 0, 0);
    uint64_t t3 = hle_plat_pace_now_us();
    uint64_t t4 = t3, t5 = t3;
#if defined(__ARM_NEON)
    {
        uint32_t cd = 0, sm[3][8];
        for (int k = 0; k < 8; k++) for (int l = 0; l < 3; l++) sm[l][k] = BI(s[k][l]) == 0x3F800000u ? ~0u : 0u;
        for (int k = 0; k < 1000; k++) { box_code_neon4(boxes, &cd); acc += cd; }
        t4 = hle_plat_pace_now_us();
        NMat M;
        for (int k = 0; k < 1000; k++) { neon_mat(boxes, &M); box_code_neon2(boxes, &M, sm, &cd); acc += cd; }
        t5 = hle_plat_pace_now_us();
    }
#endif
    uint32_t x = 0;
    for (int k = 0; k < 1000000; k++) { __asm__ volatile("" : "+r"(x) : : "memory"); x++; }
    uint64_t t6 = hle_plat_pace_now_us();
    LOG("BCBENCH f%llu (%u boxes in the group; 1000 runs each, us): bx4p (4 boxes, --bcext 4) %llu, bx4a (4 boxes, --bcext 1) %llu, scalar box_code (1 box) %llu, vi01 "
        "(the group, --bcext %d) %llu, neon4 (1 box) %llu, neon_mat + corners (1 box) %llu; 1M loop %llu (%llu)\n",
        (unsigned long long)hle_frame, (unsigned)n, (unsigned long long)us_b, (unsigned long long)us_a, (unsigned long long)(t2 - t1), ff12_bcext,
        (unsigned long long)(t3 - t2), (unsigned long long)(t4 - t3), (unsigned long long)(t5 - t4),
        (unsigned long long)(t6 - t5), (unsigned long long)acc);
}
/* --nvis 16 (ff12_ncull.c): one box's code (as vi01's) with the corner selectors given (VU 0-7 as the cull saw them) */
uint32_t ff12_vu0cull_code1(const uint8_t *box, const uint8_t *sel)
{
    float s[8][3];
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) { uint32_t v; memcpy(&v, sel + 16 * k + 4 * l, 4); s[k][l] = CL(v); }
    return box_code(box, s);
}
uint32_t ff12_vu0cull_vi01(const uint8_t *boxes, uint32_t n, uint32_t known, uint32_t kcodes)
{
    const uint8_t *vm = rt_vu0_mem;
    float s[8][3];
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) { uint32_t v; memcpy(&v, vm + 16 * k + 4 * l, 4); s[k][l] = CL(v); }
    uint32_t codes = 0;
    for (uint32_t i = 0; i < n; i++) if (known >> i & 1) codes |= (kcodes >> (2 * i) & 3u) << (2 * i);
    int sel01 = 1;
    uint32_t sm[3][8];
    for (int k = 0; k < 8; k++)
        for (int l = 0; l < 3; l++) {
            uint32_t b = BI(s[k][l]);
            sel01 &= b == 0 || b == 0x80000000u || b == 0x3F800000u;
            sm[l][k] = b == 0x3F800000u ? ~0u : 0u;
        }
    const int ext = ff12_bcext && sel01 && sel_allc(sm);
    if (ff12_bcext && !ext) st_bx_noallc++;
    uint32_t pend = ~known & ((1u << n) - 1u);     /* the boxes whose code is still to find */
    const int chk = ff12_bcext == 2 || ff12_bcext == 5 || ff12_bcext == 7;   /* (check modes) */
    if (ext && ff12_bcext >= 4) {                  /* --bcext 4 / 5: four at a time by bx4p, 6 / 7 by bx4a; the rest below */
        uint32_t idx[8], m = 0;
        for (uint32_t i = 0; i < n; i++) if (pend >> i & 1) idx[m++] = i;
        for (uint32_t b = 0; b < m; b += 4) {
            const uint8_t *qq[4];
            for (uint32_t l = 0; l < 4; l++) qq[l] = boxes + 160 * idx[b + l < m ? b + l : m - 1];
            uint64_t r = ff12_bcext <= 5 ? bx4p(qq[0], qq[1], qq[2], qq[3]) : bx4a(qq[0], qq[1], qq[2], qq[3]);
            for (uint32_t l = 0; l < 4 && b + l < m; l++) {
                uint32_t x = (uint32_t)(r >> (16 * l)) & 15u, i = idx[b + l];
                if (!(x & 8)) continue;
                uint32_t cd = x & 3u;
                st_bx_dec++;
                if (chk) {
                    uint32_t ck = box_code(qq[l], s);
                    st_bx_chk++;
                    if (ck != cd && st_bx_bad++ < 20)
                        LOG("BCEXT check f%llu: rule 2 %u, box_code %u\n", (unsigned long long)hle_frame, (unsigned)cd, (unsigned)ck);
                }
                codes |= cd << (2 * i);
                pend &= ~(1u << i);
            }
        }
    }
    for (uint32_t i = 0; i < n; i++) {             /* --bcext 1 / 2 / 3: one box at a time (box_code_neon4) */
        if (!(pend >> i & 1) || !ext || ff12_bcext >= 4) continue;
        const uint8_t *q = boxes + 160 * i;
        uint32_t cd;
        if (!box_code_neon4(q, &cd)) continue;
        st_bx_dec++;
        if (chk) {
            uint32_t ck = box_code(q, s);
            st_bx_chk++;
            if (ck != cd && st_bx_bad++ < 20)
                LOG("BCEXT check f%llu: rule 2 %u, box_code %u\n", (unsigned long long)hle_frame, (unsigned)cd, (unsigned)ck);
        }
        codes |= cd << (2 * i);
        pend &= ~(1u << i);
    }
#if defined(__ARM_NEON)
    NMat M;
    const uint8_t *mq = NULL;                      /* the box M was made from */
    for (uint32_t i = 0; i < n; i++) {
        if (!(pend >> i & 1)) continue;
        const uint8_t *q = boxes + 160 * i;
        uint32_t cd;
        if (sel01 && (!mq || memcmp(q, mq, 128))) { neon_mat(q, &M); mq = q; st_mat++; }
        if (sel01 && box_code_neon2(q, &M, sm, &cd)) st_neon++;
        else { cd = box_code(q, s); st_scalar++; }
        st_bx_rest += ext;
        codes |= cd << (2 * i);
    }
#else
    for (uint32_t i = 0; i < n; i++) {
        if (!(pend >> i & 1)) continue;
        bc_stat(boxes + 160 * i, s);
        codes |= box_code(boxes + 160 * i, s) << (2 * i);
        st_bx_rest += ext;
    }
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
    if (bs_n)
        LOG("BCSTAT (frames %d-%d): %llu boxes (codes 0/1/2/3: %llu %llu %llu %llu); rule 0 decides %llu (%.1f %%, wrong %llu), "
            "rule 1 %llu (%.1f %%, wrong %llu; its codes %llu %llu %llu %llu)\n", bs_lo, bs_hi, (unsigned long long)bs_n,
            (unsigned long long)bs_code[0], (unsigned long long)bs_code[1], (unsigned long long)bs_code[2],
            (unsigned long long)bs_code[3], (unsigned long long)bs_r0, 100.0 * bs_r0 / bs_n, (unsigned long long)bs_bad0,
            (unsigned long long)bs_r1, 100.0 * bs_r1 / bs_n, (unsigned long long)bs_bad1, (unsigned long long)bs_r1code[0],
            (unsigned long long)bs_r1code[1], (unsigned long long)bs_r1code[2], (unsigned long long)bs_r1code[3]);
    if (bs_n)
        LOG("BCSTAT rule 2: decides %llu (%.1f %%, wrong %llu; its codes %llu %llu %llu %llu)\n", (unsigned long long)bs_r2,
            100.0 * bs_r2 / bs_n, (unsigned long long)bs_bad2, (unsigned long long)bs_r2code[0], (unsigned long long)bs_r2code[1],
            (unsigned long long)bs_r2code[2], (unsigned long long)bs_r2code[3]);
    if (ff12_bcext)
        LOG("BCEXT (--bcext %d): boxes decided by the clip forms' extents %llu, by the corners %llu (%.1f %% decided); "
            "calls whose selectors are not the 8 corners %llu; checked %llu, mismatches %llu\n", ff12_bcext,
            (unsigned long long)st_bx_dec, (unsigned long long)st_bx_rest,
            st_bx_dec + st_bx_rest ? 100.0 * st_bx_dec / (st_bx_dec + st_bx_rest) : 0.0, (unsigned long long)st_bx_noallc,
            (unsigned long long)st_bx_chk, (unsigned long long)st_bx_bad);
    if (!st_calls) return;
    LOG("VU0CULL (--vu0cull %d): %llu calls, %llu boxes; checked %llu, mismatches %llu\n", ff12_vu0cull_on,
        (unsigned long long)st_calls, (unsigned long long)st_boxes, (unsigned long long)st_check,
        (unsigned long long)st_bad);
}
