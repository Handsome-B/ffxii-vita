/* ff12_ncull_vu.c - batch 3 lane J (game-thread natives): the lane's switches, and J1's native VU0 micro call.
 *
 * Switches (default 0 on the host; the Vita's batch 3 defaults in ff12_defaults.h; set once from the arguments before the game starts; pack_main.c's argument chain calls
 * ff12_b3j_arg):
 *   --nfcatch N  (J0, ff12_nfam.c)   fn_00372388 (the post-bone family's catch-up steps) native
 *   --animvu N   (J1, here)          ncull "animated": VCALLMS 0x117 (node matrix x local matrix) native; 2 (host):
 *                                    check - the native on the side, then the micro program, compared
 *   --morphpf N  (J2, ff12_nenv.c)   morph_dyn's sample hash: prefetch
 *   --objpf N    (J3, ff12_c2.c)     objupd_native: prefetch
 *   --c2natx N   (J4, ff12_c2.c)     the c2 wrappers of fn_001af1a8 / fn_001b0f48 call the natx natives
 *   --rotpf N    (J5, ff12_cenv.c)   the rotating safety hash: prefetch
 *   --animpf N   (J6, ff12_nanim.c)  anim_fast: the exact path's prefetch
 *   --cenvreuse N (J7, ff12_cenv.c)  ff12_cenv_gfx reuses ff12_cenv_enter's lookup
 *   --b3j8 N     (J8)                small exact ones (bits)
 *
 * J1 (--animvu 1). ff12_ncull.c's item loop makes one VCALLMS per animated item: VI27 = 0x8b8 / 8 = entry 0x117 of the
 * VU0 image ff12_vu0b (work/patch/ff12_vu0b.c, the microcode translation). That entry is a 4x4 product: VF20-VF23 =
 * [VF16-VF19] x VF20-VF23 column by column (MULA / MADDA / MADDA / MADD per column), ACC = the last column's third
 * partial sum, VI17 = the MAC flags of the last MADD, VI26 = 0x129 (the end). The translation re-clamps every operand
 * where it is read (~80 clamps); here each of the 32 inputs is clamped once, and the same products and sums are made
 * in the same order (exact: the same IEEE operations on the same values; ACC is read unclamped by the translation
 * too). Used only while the loaded micro image is ff12_vu0b's (checked when the VU0 micro memory may have changed,
 * by the same generation counter hle_pack_vcallms keeps) and VCALLMS goes to the pack's HLE; else the micro call.
 * The game's microcode is not here: only the operation list of that entry. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_defaults.h"

typedef uint32_t u32;

int ff12_nfcatch = FF12_DEF_NFCATCH, ff12_animvu = FF12_DEF_ANIMVU, ff12_morphpf = FF12_DEF_MORPHPF, ff12_objpf = FF12_DEF_OBJPF,
    ff12_c2natx, ff12_anlean = FF12_DEF_ANLEAN, ff12_rotpf = FF12_DEF_ROTPF, ff12_animpf, ff12_cenvreuse, ff12_b3j8 = FF12_DEF_B3J8;   /* (Vita defaults since batch 3) */
int ff12_nenvloop = FF12_DEF_NENVLOOP;               /* --nenvloop N (lane NENVLOOP, ff12_cenv.c / ff12_nenv.c; exact) */

int ff12_b3j_arg(const char *a, const char *v)
{
    int *p;
    if (!strcmp(a, "--nfcatch")) p = &ff12_nfcatch;
    else if (!strcmp(a, "--animvu")) p = &ff12_animvu;
    else if (!strcmp(a, "--morphpf")) p = &ff12_morphpf;
    else if (!strcmp(a, "--objpf")) p = &ff12_objpf;
    else if (!strcmp(a, "--c2natx")) p = &ff12_c2natx;
    else if (!strcmp(a, "--rotpf")) p = &ff12_rotpf;
    else if (!strcmp(a, "--animpf")) p = &ff12_animpf;
    else if (!strcmp(a, "--cenvreuse")) p = &ff12_cenvreuse;
    else if (!strcmp(a, "--b3j8")) p = &ff12_b3j8;
    else if (!strcmp(a, "--anlean")) p = &ff12_anlean;
    else if (!strcmp(a, "--nenvloop")) p = &ff12_nenvloop;
    else return 0;
    *p = atoi(v);
#ifdef HLE_VITA
    if (p == &ff12_animvu && *p > 1) *p = 1;         /* (the check is host-only) */
    if (p == &ff12_anlean && *p > 1) *p = 1;
#endif
    LOG("B3J: %s %d\n", a, *p);
    return 1;
}

/* ------------------------------------------------------------------ J1: VCALLMS 0x117 */
extern uint32_t ff12_vu0_mpg_gen;
int ff12_vu0b_is_code(const void *code, uint32_t nbytes) __attribute__((weak));
int ff12_vu0b(R5900Ctx *c, uint32_t addr) __attribute__((weak));

static uint64_t vu_n[4];                             /* native calls, -, refused, (check mode) differences */
int (*ff12_vu0_image(void))(R5900Ctx *, uint32_t);   /* (pack_main.c: hle_pack_vcallms's image check, shared) */

static int vu_image_ok(void)
{
    if (!ff12_vu0b || rt_vu0_callms_hook != hle_pack_vcallms) return 0;
    return ff12_vu0_image() == ff12_vu0b;
}

static inline float U_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 B_(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static inline float CL(u32 x) { return U_(vu0_clamp(x)); }
static inline u32 macl(u32 r, int lane)
{
    u32 sh = 3u - (u32)lane;
    return (((r & 0x7FFFFFFFu) == 0) << sh) | ((r >> 31) << (4 + sh));
}

/* entry 0x117 on c's VU0 registers (VF16-VF23 loaded); straight-line (the loop form kept the 32 inputs on the stack:
   slower than the translation on the Vita, device g9 eeprof) */
typedef float f32a __attribute__((may_alias));
#define VFF(n, l) (*(f32a *)(void *)&c->vu0.vf[n].w[l])
static void vu117(R5900Ctx *c)
{
    const float m00 = CL(c->vu0.vf[16].w[0]), m01 = CL(c->vu0.vf[16].w[1]), m02 = CL(c->vu0.vf[16].w[2]), m03 = CL(c->vu0.vf[16].w[3]);
    const float m10 = CL(c->vu0.vf[17].w[0]), m11 = CL(c->vu0.vf[17].w[1]), m12 = CL(c->vu0.vf[17].w[2]), m13 = CL(c->vu0.vf[17].w[3]);
    const float m20 = CL(c->vu0.vf[18].w[0]), m21 = CL(c->vu0.vf[18].w[1]), m22 = CL(c->vu0.vf[18].w[2]), m23 = CL(c->vu0.vf[18].w[3]);
    const float m30 = CL(c->vu0.vf[19].w[0]), m31 = CL(c->vu0.vf[19].w[1]), m32 = CL(c->vu0.vf[19].w[2]), m33 = CL(c->vu0.vf[19].w[3]);
    float a0, a1, a2, a3;
#define COL(n) do { \
        const float t0 = CL(c->vu0.vf[n].w[0]), t1 = CL(c->vu0.vf[n].w[1]), t2 = CL(c->vu0.vf[n].w[2]), t3 = CL(c->vu0.vf[n].w[3]); \
        a0 = m00 * t0; a1 = m01 * t0; a2 = m02 * t0; a3 = m03 * t0; \
        a0 = a0 + m10 * t1; a1 = a1 + m11 * t1; a2 = a2 + m12 * t1; a3 = a3 + m13 * t1; \
        a0 = a0 + m20 * t2; a1 = a1 + m21 * t2; a2 = a2 + m22 * t2; a3 = a3 + m23 * t2; \
        VFF(n, 0) = a0 + m30 * t3; VFF(n, 1) = a1 + m31 * t3; VFF(n, 2) = a2 + m32 * t3; VFF(n, 3) = a3 + m33 * t3; \
    } while (0)
    COL(20); COL(21); COL(22); COL(23);
#undef COL
    c->vu0.vi[17] = macl(c->vu0.vf[23].w[0], 0) | macl(c->vu0.vf[23].w[1], 1) | macl(c->vu0.vf[23].w[2], 2) | macl(c->vu0.vf[23].w[3], 3);
    *(f32a *)(void *)&c->vu0.acc.w[0] = a0; *(f32a *)(void *)&c->vu0.acc.w[1] = a1;
    *(f32a *)(void *)&c->vu0.acc.w[2] = a2; *(f32a *)(void *)&c->vu0.acc.w[3] = a3;
    c->vu0.vi[26] = 0x129u;
}

/* ff12_ncull.c: the animated item's micro call (VCALLMSR, VI27 = 0x117); 1 when done here */
int ff12_ncull_vu117(R5900Ctx *c, u32 pc)
{
    if (!vu_image_ok()) { vu_n[2]++; return 0; }
    vu_n[0]++;
#ifndef HLE_VITA
    if (ff12_animvu > 1) {                           /* check: the native on a copy, then the micro program */
        R5900Ctx s = *c;
        vu117(&s);
        rt_vu0_callms(c, pc, 0x117u * 8u);
        if (memcmp(&s.vu0.vf[16], &c->vu0.vf[16], 8 * 16) || memcmp(&s.vu0.acc, &c->vu0.acc, 16) ||
            s.vu0.vi[17] != c->vu0.vi[17] || s.vu0.vi[26] != c->vu0.vi[26]) {
            if (++vu_n[3] <= 10) LOG("ANIMVU check f%llu: native and micro program differ\n", (unsigned long long)hle_frame);
        }
        static uint64_t lf;
        if (hle_frame >= lf + 1000) { lf = hle_frame; LOG("ANIMVU f%llu: calls %llu, image checks %llu, refused %llu, check DIFFERENT %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)vu_n[0], (unsigned long long)vu_n[1], (unsigned long long)vu_n[2], (unsigned long long)vu_n[3]); }
        return 1;
    }
#endif
    (void)pc;
    vu117(c);
    return 1;
}

/* ------------------------------------------------------------------ ECULL (batch 27): --anlean, the lean 0x117
 * The animated item's micro call made from guest RAM in one step: called by ff12_ncull.c (callms / callms_def) after
 * VI27 is set and BEFORE VF16-VF23 are loaded. Same result as lq4(16, m) + lq4(20, x) + vu117: VF16-VF19 = m's 64
 * bytes, VF20-VF23 / ACC / VI17 / VI26 as vu117 leaves them. Differences in how, not what:
 *   - the 32 input words are tested once (NEON integer compares) for an exponent of 255 or a denormal (exponent 0,
 *     mantissa not 0): with none, vu0_clamp is the identity on every input (exponent 0 with mantissa 0 is +-0 already),
 *     so the products run on the raw floats (no 32 integer clamps + core-to-VFP moves); with any, 0 is returned and the
 *     caller makes the call as before;
 *   - the 16 lanes are 16 independent chains, interleaved (vu117's column stores, through may_alias pointers into the
 *     context, order its columns one after another); each lane is the same operations in the same order (MUL, then
 *     three rounded products added in turn: -ffp-contract=off, VFP vmla is not fused), so every bit is equal;
 *   - the VU0 image check reuses its verdict while the micro memory's generation (MPG uploads + EE / DMA touches,
 *     the counters ff12_vu0_image itself trusts) is unchanged.
 * 2 (host): the lean product on a copy, then the call as before on c, compared (VF16-VF23, ACC, VI17, VI26). */
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
static uint64_t al_n[4];                             /* lean calls, refused (exponent 255 / denormal), not RAM, check differences */
static uint32_t al_gen = ~0u;
static int al_ok;
static inline int al_image(void)
{
    const uint32_t g = ff12_vu0_mpg_gen + hle_vu0_micro_touch;
    if (g != al_gen) { al_ok = vu_image_ok(); al_gen = g; }
    return al_ok;
}
static int al_calc(R5900Ctx *c, const uint8_t *pm, const uint8_t *px)
{
#if defined(__ARM_NEON)
    const uint32x4_t em = vdupq_n_u32(0x7F800000u), mm = vdupq_n_u32(0x007FFFFFu), z = vdupq_n_u32(0);
    uint32x4_t bad = z;
    uint32x4_t q[8];
_Pragma("GCC unroll 16")
    for (int k = 0; k < 4; k++) { q[k] = vld1q_u32((const uint32_t *)(const void *)(pm + 16 * k)); q[4 + k] = vld1q_u32((const uint32_t *)(const void *)(px + 16 * k)); }
_Pragma("GCC unroll 16")
    for (int k = 0; k < 8; k++) {
        const uint32x4_t e = vandq_u32(q[k], em);
        bad = vorrq_u32(bad, vceqq_u32(e, em));                                       /* exponent 255 */
        bad = vorrq_u32(bad, vandq_u32(vceqq_u32(e, z), vtstq_u32(q[k], mm)));        /* denormal */
    }
    const uint32x2_t b2 = vorr_u32(vget_low_u32(bad), vget_high_u32(bad));
    if (vget_lane_u32(vpmax_u32(b2, b2), 0)) { al_n[1]++; return 0; }
#else   /* (host: the same test word by word) */
    for (int k = 0; k < 32; k++) {
        uint32_t w; memcpy(&w, (k < 16 ? pm : px) + 4 * (k & 15), 4);
        const uint32_t e = w & 0x7F800000u;
        if (e == 0x7F800000u || (e == 0 && (w & 0x007FFFFFu))) { al_n[1]++; return 0; }
    }
#endif
    const f32a *m = (const f32a *)(const void *)pm, *t = (const f32a *)(const void *)px;   /* (read in place: VFP loads) */
    /* column n (VF20+n) lane l: m[l]*t[4n] + m[4+l]*t[4n+1] + m[8+l]*t[4n+2] + m[12+l]*t[4n+3], left to right (as vu117) */
    const float m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3], m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
    const float m8 = m[8], m9 = m[9], m10 = m[10], m11 = m[11], m12 = m[12], m13 = m[13], m14 = m[14], m15 = m[15];
    float r[16], a0 = 0, a1 = 0, a2 = 0, a3 = 0;
_Pragma("GCC unroll 4")
    for (int n = 0; n < 4; n++) {
        const float t0 = t[4 * n], t1 = t[4 * n + 1], t2 = t[4 * n + 2], t3 = t[4 * n + 3];
        a0 = m0 * t0; a1 = m1 * t0; a2 = m2 * t0; a3 = m3 * t0;
        a0 = a0 + m4 * t1; a1 = a1 + m5 * t1; a2 = a2 + m6 * t1; a3 = a3 + m7 * t1;
        a0 = a0 + m8 * t2; a1 = a1 + m9 * t2; a2 = a2 + m10 * t2; a3 = a3 + m11 * t2;
        r[4 * n] = a0 + m12 * t3; r[4 * n + 1] = a1 + m13 * t3; r[4 * n + 2] = a2 + m14 * t3; r[4 * n + 3] = a3 + m15 * t3;
    }
    const float a[4] = {a0, a1, a2, a3};                                          /* ACC: column 3's third partial sum */
    memcpy(c->vu0.vf[16].w, pm, 64);
    memcpy(c->vu0.vf[20].w, r, 64);
    memcpy(c->vu0.acc.w, a, 16);
    c->vu0.vi[17] = macl(c->vu0.vf[23].w[0], 0) | macl(c->vu0.vf[23].w[1], 1) | macl(c->vu0.vf[23].w[2], 2) | macl(c->vu0.vf[23].w[3], 3);
    c->vu0.vi[26] = 0x129u;
    return 1;
}
/* 1 when done here (the registers as the call leaves them); 0: the caller loads and calls as before */
int ff12_ncull_anlean(R5900Ctx *c, u32 pc, u32 m, u32 x)
{
    if (((m | x) & 15u) || m + 64u > hle_ram_end || x + 64u > hle_ram_end) { al_n[2]++; return 0; }
    if (!al_image()) return 0;
#ifndef HLE_VITA
    if (ff12_anlean > 1) {
        R5900Ctx *s = malloc(sizeof *s);
        if (!s) abort();
        *s = *c;
        const int ok = al_calc(s, c->ram + m, c->ram + x);
        for (int k = 0; k < 4; k++) { rtx_lq(c, m + 16u * k, &c->vu0.vf[16 + k]); rtx_lq(c, x + 16u * k, &c->vu0.vf[20 + k]); }
        vu_n[0]++;
        vu117(c);
        if (ok && (memcmp(&s->vu0.vf[16], &c->vu0.vf[16], 8 * 16) || memcmp(&s->vu0.acc, &c->vu0.acc, 16) ||
                   s->vu0.vi[17] != c->vu0.vi[17] || s->vu0.vi[26] != c->vu0.vi[26]) && al_n[3]++ < 10)
            LOG("ANLEAN check f%llu: lean and vu117 differ\n", (unsigned long long)hle_frame);
        if (ok) al_n[0]++;
        free(s);
        (void)pc;
        return 1;
    }
#endif
    (void)pc;
    if (!al_calc(c, c->ram + m, c->ram + x)) return 0;
    al_n[0]++;
    return 1;
}
void ff12_ncull_anlean_report(void)
{
    if (ff12_anlean)
        LOG("ANLEAN (--anlean %d): lean calls %llu, refused (exponent 255 / denormal) %llu, outside RAM %llu, check differences %llu (must be 0)\n",
            ff12_anlean, (unsigned long long)al_n[0], (unsigned long long)al_n[1], (unsigned long long)al_n[2], (unsigned long long)al_n[3]);
}
