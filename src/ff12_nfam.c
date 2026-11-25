/* ff12_nfam.c - agent nfam (2026-10-30): the per-character update family under fn_001af1a8 as exact native C.
 * work/nfam/NFAM.md.
 *
 * fn_001af1a8(rec) runs, per character instance, the pre-bone family fn_00373dc8, the bone loop fn_001ae768 (--nanim)
 * and the post-bone family fn_00374310 -> fn_00371c50: per item of the character's list (48 bytes) fn_00370bc8
 * (fn_0036f440, fn_0036fd38, fn_00370670: chains of bones driven by springs / gravity / noise from the VU0 R register)
 * and the bone write-back fn_00370fd8 / fn_00371488 (the chain's bones' world and skinning matrices).
 *
 * --nfam N (default 0; host FF12_NFAM):
 *   bit 0 (1): fn_00374310 / fn_00371c50 / fn_00370bc8 native (hook at fn_00374310; the leaves below native when their
 *     bit is set, else the original through the natx / translated function).
 *   bit 1 (2): fn_0036f440 native.   bit 2 (4): fn_0036fd38 native.   bit 3 (8): fn_00370670 native.
 *   bit 4 (16): fn_00370fd8 native.
 *   bit 5 (32): fn_00373dc8 (the pre-bone components; hook at fn_00373dc8) native, its callees the original except:
 *   bit 6 (64): fn_00371a90 native.   bit 7 (128): the small M writers fn_00372ca8, fn_003789e0, fn_0037a550,
 *     fn_0037bfc0, fn_00379e70 native.
 *   bit 9 (512): prefetch (cache hints only): the pre-bone dispatcher prefetches its components' first lines and the
 *     post family's items; the post family the items' arrays at its start and the groups' segments / springs /
 *     histories for the current and the next item. bit 10 (1024): probe: the same item lines read instead (the
 *     stalls in fn_00371c50's item loop instead of the leaves; exact: reads only).
 *   bit 8 (256): check (host): every FF12_NFAM_CHKN-th (default 1) hooked call (in frames FF12_NFAM_CHKF=f0-f1) runs
 *     natively on the side (whole RAM, the context and the back-edge / time counters saved), then the original from
 *     the same state; RAM, the register context (GPR incl. upper halves, HI / LO, FPR, FCR31, VU0 VF / ACC / VI),
 *     back-edges compared. FF12_NFAM_TRACE=1: on a RAM difference the native stores' source lines. Host studies:
 *     FF12_NFAM_LINES=1 (distinct 32-byte lines per leaf call, loop iterations).
 * Exactness: the same float operations in the same order with the EE / VU0 model of the translated code: operands
 * clamped (exponent 255 -> +-FLT_MAX; exponent 0 -> +-0 by the FPU mode's flush-to-zero: Vita FPSCR FZ, host MXCSR
 * DAZ + FTZ set around the native code), round toward zero, results unclamped where round toward zero + flush to zero
 * cannot make an infinity / NaN / denormal (as --natx). Every guest register the original writes is written (in
 * place, so the guest calls and the end see the original's state), the stack frames get the same words, the loop
 * back-edges are counted at the same places. */
#include "ff12_defaults.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_eep.h"
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;

int ff12_nfam_opt = -1;
static int f_state = -1;
int ff12_nfam_mode(void)
{
    if (f_state >= 0) return f_state;
    const char *e = getenv("FF12_NFAM");
    int m = ff12_nfam_opt >= 0 ? ff12_nfam_opt : e ? atoi(e) : FF12_DEF_NFAM;
    f_state = m < 0 ? 0 : m;
#ifdef HLE_VITA
    f_state &= ~256;
#endif
    if (f_state) LOG("NFAM: --nfam %d: the per-character family (fn_00374310 chain%s%s%s%s%s%s) native%s\n", f_state,
                     (f_state & 2) ? ", fn_0036f440" : "", (f_state & 4) ? ", fn_0036fd38" : "",
                     (f_state & 8) ? ", fn_00370670" : "", (f_state & 16) ? ", fn_00370fd8" : "",
                     (f_state & 32) ? ", fn_00373dc8" : "", (f_state & 64) ? ", fn_00371a90" : "",
                     (f_state & 256) ? ", checked against the original" : " (exact)");
    return f_state;
}

/* ------------------------------------------------------------------ guest state access */
#define AM (HLE_RAM_SIZE - 1u)
#define MP(a) (M + ((u32)(a) & AM))
#ifndef HLE_VITA                                     /* (host study: FF12_NFAM_LINES - distinct 32-byte lines per call) */
static int ln_on;
static u32 ln_set[4096], ln_n, ln_gen = 1, ln_tag[4096];
static void ln_add(u32 a)
{
    const u32 l = (a & AM) >> 5;
    u32 h = (l * 2654435761u) >> 20;
    for (;;) {
        if (ln_tag[h] != ln_gen) { ln_tag[h] = ln_gen; ln_set[h] = l; ln_n++; return; }
        if (ln_set[h] == l) return;
        h = (h + 1) & 4095;
    }
}
#define LN(a) do { if (__builtin_expect(ln_on, 0)) ln_add((u32)(a)); } while (0)
#else
#define LN(a) do { } while (0)
#endif
#ifndef HLE_VITA
static u64 it_cnt[16];                              /* (host study: loop iterations by label) */
#define ITC(k) (it_cnt[k]++)
#else
#define ITC(k) ((void)0)
#endif
#define LB(a) ({ LN(a); (u32)*MP(a); })
#define LH(a) ({ LN(a); uint16_t v_; memcpy(&v_, MP(a), 2); (u32)v_; })
#define LW(a) ({ LN(a); u32 v_; memcpy(&v_, MP(a), 4); v_; })
#define LD(a) ({ LN(a); u64 v_; memcpy(&v_, MP(a), 8); v_; })
#ifndef HLE_VITA                                     /* (host debug: the native stores' source lines, check mode) */
static int tr_on, tr_n;
static struct { u32 a, line; } tr_buf[65536];
static void tr_log(u32 a, int line) { if (tr_n < 65536) { tr_buf[tr_n].a = a; tr_buf[tr_n].line = (u32)line; tr_n++; } }
#define TR(a) do { LN(a); if (__builtin_expect(tr_on, 0)) tr_log((u32)(a), __LINE__); } while (0)
#else
#define TR(a) do { } while (0)
#endif
#define SB(a, v) do { TR(a); *MP(a) = (uint8_t)(v); } while (0)
#define SH(a, v) do { TR(a); uint16_t v_ = (uint16_t)(v); memcpy(MP(a), &v_, 2); } while (0)
#define SW(a, v) do { TR(a); u32 v_ = (u32)(v); memcpy(MP(a), &v_, 4); } while (0)
#define SD(a, v) do { TR(a); u64 v_ = (u64)(v); memcpy(MP(a), &v_, 8); } while (0)
#define SQW(a, w) do { TR((u32)(a) & ~15u); memcpy(M + ((u32)(a) & AM & ~15u), (w), 16); } while (0)       /* 16 bytes from a u32[4] / R5900Reg128 */
#define LQW(a, w) do { LN(a); memcpy((w), M + ((u32)(a) & AM & ~15u), 16); } while (0)
static inline u64 sx(u32 v) { return (u64)(int64_t)(s32)v; }
#define GR(n) (c->r[n].d[0])
#define SR(n, v) (c->r[n].d[0] = sx((u32)(v)))           /* a 32-bit result, sign-extended */
#define SR64(n, v) (c->r[n].d[0] = (u64)(v))
#define VFW(n) (c->vu0.vf[n].w)                           /* the register's raw words (the truth) */
#define ACW (c->vu0.acc.w)
#define Q (c->vu0.vi[22])

static inline float U_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 B_(float f) { u32 u; memcpy(&u, &f, 4); return u; }
/* an operand's clamp: exponent 255 -> +-FLT_MAX (exponent 0 reads as +-0 under the FPU mode) */
static inline int e255(u32 x) { return (x << 1) >= 0xFF000000u; }
static inline float CF(u32 x) { return __builtin_expect(e255(x), 0) ? U_((x & 0x80000000u) | F_FMAX) : U_(x); }
#define FMAXF U_(F_FMAX)

/* the FPU mode around native code: the Vita's game thread runs RZ + FZ already; the host's needs DAZ + FTZ (+ RZ) */
#if defined(__x86_64__) || defined(__i386__)
static unsigned fm_csr;
#define FMODE_ON() do { fm_csr = _mm_getcsr(); _mm_setcsr((fm_csr & ~0x6000u) | 0x6000u | 0x8040u); } while (0)
#define FMODE_OFF() _mm_setcsr(fm_csr)
#define FMODE_GUEST(x) do { unsigned m_ = _mm_getcsr(); _mm_setcsr(fm_csr); x; _mm_setcsr(m_); } while (0)
#else
#define FMODE_ON() do { } while (0)
#define FMODE_OFF() do { } while (0)
#define FMODE_GUEST(x) do { x; } while (0)
#endif

static inline void be_at(R5900Ctx *c, u32 a) { hle_where = a; if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(c); }

/* VU0 Q-register operations (vu0_div / vu0_sqrt / vu0_rsqrt on clean operands) */
static inline u32 q_div(float s, float t)
{
    if ((B_(t) & 0x7FFFFFFFu) == 0 || (B_(t) & 0x7F800000u) == 0) return ((B_(s) ^ B_(t)) & 0x80000000u) | F_FMAX;
    return B_(s / t);
}
static inline u32 q_sqrt(float t)
{
    u32 a = B_(t) & 0x7FFFFFFFu;
    if ((a & 0x7F800000u) == 0) a = 0;
    return B_(__builtin_sqrtf(U_(a)));
}
static inline u32 q_rsqrt1(float t)                  /* 1.0 / sqrt(|t|) (two roundings) */
{
    u32 a = B_(t) & 0x7FFFFFFFu;
    if ((a & 0x7F800000u) == 0) return F_FMAX;
    return B_(1.0f / __builtin_sqrtf(U_(a)));
}
static inline u32 cvt_w(u32 a)
{
    if ((a & 0x7F800000u) <= 0x4E800000u) return (u32)(s32)U_(a);
    return (a & 0x80000000u) ? 0x80000000u : 0x7FFFFFFFu;
}
static inline u32 v_max(u32 a, u32 b) { return vu0_max(a, b); }
static inline u32 v_mini(u32 a, u32 b) { return vu0_mini(a, b); }
/* the R register's next value into VF21.x */
static inline u32 rnext(R5900Ctx *c) { u32 r = vu0_rnext(c); VFW(21)[0] = r; return r; }
static inline u32 fpu_le(float a, float b) { return a <= b; }

/* a guest call (the registers are kept in c by the native code) */
static inline void gcall(R5900Ctx *c, void (*fn)(R5900Ctx *), u32 ra)
{
    c->r[31].d[0] = sx(ra);
    FMODE_GUEST(fn(c));
}

/* ------------------------------------------------------------------ the natives */
void fn_0036f440(R5900Ctx *c);
void fn_0036fd38(R5900Ctx *c);
void fn_00370670(R5900Ctx *c);
void fn_00370fd8(R5900Ctx *c);
void fn_00371488(R5900Ctx *c);
void fn_00370c10(R5900Ctx *c);
void fn_00376fa8(R5900Ctx *c);
void fn_0036ecb0(R5900Ctx *c);
void fn_00372388(R5900Ctx *c);
void fn_00397268(R5900Ctx *c);

static int fm;                                       /* the mode in force for this call */
static int nf_fam;                                   /* --nfast bit 3 (8): the leaves fast (ff12_nfast_fam.c) */
int ff12_nfast_mode(void);
void ff12_nfast_00370670(R5900Ctx *c);
int ff12_nfast_00370fd8(R5900Ctx *c);
void ff12_nfast_0036f440(R5900Ctx *c);
void ff12_nfast_0036fd38(R5900Ctx *c);
void ff12_nfast_00370670_g9(R5900Ctx *c);           /* (lane G9c: the same leaves with direct VFP loads / stores, ff12_nfast_fam_g9.c) */
int ff12_nfast_00370fd8_g9(R5900Ctx *c);
void ff12_nfast_0036f440_g9(R5900Ctx *c);
void ff12_nfast_0036fd38_g9(R5900Ctx *c);
extern int ff12_g9;
#define NFL(fn, g) ((g) ? fn##_g9 : fn)                  /* (--g9 bit 2: the routed calls' leaves, bit 3: the nfam route's) */
static u64 st_calls[8];                              /* chain calls, items, 0036f440, 0036fd38, 00370670, 00370fd8, pre calls */


/* ---- VF registers: the raw words live in c (written at once, as the original leaves them); arithmetic on clamped
   floats (V4 locals) */
typedef struct { float x, y, z, w; } V4;
static inline V4 vraw(const u32 *w) { V4 v = { CF(w[0]), CF(w[1]), CF(w[2]), CF(w[3]) }; return v; }
/* LQC2 into VF n: the words to the register, the clamped floats back */
#define LQV(n, a) ({ u32 *w_ = VFW(n); LQW(a, w_); vraw(w_); })
/* SQC2 VF n: its raw words */
#define SQV(a, n) SQW(a, VFW(n))
static inline void vput(R5900Ctx *c, int n, unsigned dest, V4 v)
{
    u32 *w = n < 0 ? ACW : VFW(n);
    if (dest & 8) w[0] = B_(v.x);
    if (dest & 4) w[1] = B_(v.y);
    if (dest & 2) w[2] = B_(v.z);
    if (dest & 1) w[3] = B_(v.w);
}
#define VPUT(n, d, v) vput(c, n, d, v)
#define APUT(d, v) vput(c, -1, d, v)
static inline V4 vmulb(V4 s, float t) { V4 r = { s.x * t, s.y * t, s.z * t, s.w * t }; return r; }
static inline V4 vmaddb(V4 a, V4 s, float t) { V4 r = { a.x + s.x * t, a.y + s.y * t, a.z + s.z * t, a.w + s.w * t }; return r; }
static inline V4 vmul(V4 s, V4 t) { V4 r = { s.x * t.x, s.y * t.y, s.z * t.z, s.w * t.w }; return r; }
static inline V4 vadd(V4 s, V4 t) { V4 r = { s.x + t.x, s.y + t.y, s.z + t.z, s.w + t.w }; return r; }
static inline V4 vsub(V4 s, V4 t) { V4 r = { s.x - t.x, s.y - t.y, s.z - t.z, s.w - t.w }; return r; }
/* a bone's +644 matrix bank: bones of (a0 + 8 or + 12) by the index */
static inline u32 bone_at(uint8_t *restrict M, u32 o, u32 sel, u32 idx, u32 *r4, u32 *r5)
{
    const u32 base = LW(o + (sel ? 12 : 8));
    const u32 b0 = LW(base + 0);
    *r4 = base; *r5 = b0;
    return b0 + idx * 656u;
}
/* the sine table lookup of fn_0036f440 / fn_0036fd38: table[(int)(x * 32768 / 2pi) + off & 0x7fff] */
static inline u32 sin_ix(u32 f2int, u32 off) { return (((u32)((s32)f2int + (s32)off)) & 0x7fffu) << 2; }
#define KSIN U_(0x45a2f83du)
/* FPRs: raw words in c, clamped floats returned */
#define FL(n, a) ({ const u32 w_ = LW(a); c->fpr[n].u = w_; CF(w_); })
#define FS(n, f) ({ const float f_ = (f); c->fpr[n].u = B_(f_); f_; })
#define FCMP(cond) ({ const int c_ = (cond); if (c_) c->fcr31 |= FCR31_C; else c->fcr31 &= ~FCR31_C; c_; })
/* MTC1-free constants: r1 = k, fN = k */
#define FK(n, k) (GR(1) = sx(k), c->fpr[n].u = (k), U_(k))
/* one random term: f * R - f (R the VU0 R register's 5th next value, then 2 more steps), through VF20 / VF21 / ACC */
static inline float rnd_term(R5900Ctx *c, float f, u32 fbits)
{
    rnext(c); rnext(c); rnext(c); rnext(c);
    const u32 r = rnext(c);
    /* VF20 = r2 (128: the f word, its sign extension, r2's upper half) */
    VFW(20)[0] = fbits; VFW(20)[1] = (u32)((s32)fbits >> 31);
    VFW(20)[2] = (u32)c->r[2].d[1]; VFW(20)[3] = (u32)(c->r[2].d[1] >> 32);
    const float a = f * U_(r);                       /* ACC.x = VF20.x * VF21.x */
    ACW[0] = B_(a);
    const float x = a - f * 1.0f;                    /* VF20.x = ACC.x - VF20.x * VF00.w */
    VFW(20)[0] = B_(x);
    rnext(c); rnext(c);
    c->r[2].d[0] = (u64)B_(x) | ((u64)VFW(20)[1] << 32);   /* QMFC2 r2 = VF20 (its upper half unchanged) */
    return x;
}


/* fn_00371a90(a0 = obj, f12 = step): per item the blend timer (+32, flags +40 0xf00: 0x100 fading out, else in) and,
   for items with 0x10000 or a finished fade, the chains' bones marked (+648 bit 26) after their first */
static void n_00371a90(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 sp = (u32)GR(29) - 32;
    SR(29, sp);
    const u32 o = (u32)GR(4);
    GR(10) = GR(4);
    SD(sp + 0, GR(16));
    SD(sp + 8, GR(17));
    SD(sp + 16, GR(18));
    u32 n;
    const u32 b5 = LB(o + 5);
    SR64(2, b5);
    if (b5) {
        const u32 p = LW(o + 12);
        SR(2, p);
        const u32 q = LW(p);
        SR(3, q);
        GR(16) = LD(sp + 0);
        if (q == 0) goto L3c;
    }
    n = LB(o + 4);
    SR64(4, n);
    GR(25) = 0;
    u32 r6 = LW(o + 0);
    SR(6, r6);
    if (n) {
        c->fpr[2].u = 0;
        GR(18) = 256;
        GR(16) = sx(0xfffff0ffu);
        GR(17) = 0x10000;
        const float f12 = CF(c->fpr[12].u);
        u32 k = 0;
        for (;;) {
            /* L_00371ae0 */
            const u32 b2 = LB(r6 + 2);
            SR64(2, b2);
            int marks = 0;
            if (b2) {
                u32 fl = LW(r6 + 40);
                SR(2, fl);
                const u32 r3 = fl & 0xf00u;
                SR64(3, r3);
                if (r3 == 0) {
                    SR64(2, fl & 0x10000u);
                    marks = (fl & 0x10000u) != 0;
                } else {
                    float f0 = FL(0, r6 + 32);
                    if (r3 == 256) {
                        f0 = FS(0, f0 - f12);
                        const int C = FCMP(f0 <= 0.0f);
                        SW(r6 + 32, B_(f0));
                        if (C) { fl &= 0xfffff0ffu; SR(2, fl); SW(r6 + 32, 0); SW(r6 + 40, fl); }
                    } else {
                        GR(1) = 0x3f800000ull;
                        c->fpr[1].u = 0x3f800000u;
                        f0 = FS(0, f0 + f12);
                        const int C = FCMP(1.0f <= f0);
                        SW(r6 + 32, B_(f0));
                        if (C) { fl &= 0xfffff0ffu; SR(2, fl); SW(r6 + 32, 0x3f800000u); SW(r6 + 40, fl); marks = 1; }
                    }
                    if (!marks) goto Lc24;
                }
            }
            if (!marks) { k++; SR(25, k); goto Lc2c; }
            {
                /* L_00371b58 */
                u32 r9 = LB(r6 + 0);
                SR64(9, r9);
                GR(12) = 0;
                u32 r7 = LW(r6 + 8);
                SR(7, r7);
                if (r9 == 0) goto Lc24;
                const u32 r14 = LW(o + 8);
                SR(14, r14);
                GR(24) = 0x4000000;
                const u32 r15 = LW(r14);
                SR(15, r15);
                u32 g = 0;
                for (;;) {
                    /* L_00371b78 */
                    u32 r5 = LW(r7 + 4);
                    SR(5, r5);
                    u32 h = LH(r5);
                    SR64(3, h * 656u);
                    const u32 r4 = r15 + h * 656u;
                    SR(4, r4);
                    const u64 d = LD(r4 + 648) & 0x4000000ull;
                    SR64(2, d);
                    if (d == 0) {
                        u32 r3 = LB(r7 + 3);
                        SR64(3, r3);
                        GR(8) = 1;
                        SR64(2, 1u < r3);
                        if (1u < r3) {
                            GR(13) = 0xffff;
                            GR(9) = GR(14);
                            GR(11) = 0x4000000;
                            u32 r8 = 1;
                            for (;;) {
                                /* L_00371bc8 */
                                h = LH(r5);
                                SR64(2, h);
                                r8++;
                                SR(8, r8);
                                if (h != 0xffff) {
                                    SR64(3, h);
                                    const u32 b = LW(r14) + h * 656u;
                                    SR(4, b);
                                    SR(2, h * 656u);
                                    const u64 v = LD(b + 648) | 0x4000000ull;
                                    SR64(3, v);
                                    SD(b + 648, v);
                                    r3 = LB(r7 + 3);
                                    SR64(3, r3);
                                }
                                const int more = r8 < r3;
                                SR64(2, more);
                                r5 += 80;
                                SR(5, r5);
                                if (!more) break;
                                be_at(c, 0x00371bc8u);
                            }
                            r9 = LB(r6 + 0);
                            SR64(9, r9);
                        }
                    }
                    g++;
                    SR(12, g);
                    const int more = g < r9;
                    SR64(2, more);
                    r7 += 64;
                    SR(7, r7);
                    if (!more) break;
                    be_at(c, 0x00371b78u);
                }
            }
Lc24:;
            n = LB(o + 4);
            SR64(4, n);
            k++;
            SR(25, k);
Lc2c:;
            {
                const int more = k < n;
                SR64(2, more);
                r6 += 48;
                SR(6, r6);
                if (!more) break;
                be_at(c, 0x00371ae0u);
            }
        }
    }
    GR(16) = LD(sp + 0);
L3c:
    GR(17) = LD(sp + 8);
    GR(18) = LD(sp + 16);
    SR(29, sp + 32);
}

/* NFAM_LEAVES */

/* f2 = x * 32768/2pi -> CVT.W -> the table index (r2 = its address); returns the table word's float (fN raw) */
static inline float sin_lut(R5900Ctx *c, uint8_t *restrict M, float x, u32 off, int fn)
{
    GR(2) = 0x45a2f83dull;
    const u32 i = cvt_w(B_(x * KSIN));
    c->fpr[2].u = i;
    const u32 a = 0x00478920u + sin_ix(i, off);
    SR(2, a);
    const u32 w = LW(a);
    c->fpr[fn].u = w;
    return CF(w);
}

/* fn_0036f440(a0 = obj, a1 = item): per chain group of the item (64 bytes): the swing angles and the target vector,
   the chain's history shift, the segments' spring / noise state and their bone positions */
static void n_0036f440(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 sp = (u32)GR(29) - 64;
    SR(29, sp);
    const u32 o = (u32)GR(4), it = (u32)GR(5);
    GR(11) = GR(4);
    SD(sp + 24, GR(17));
    GR(17) = GR(5);
    SD(sp + 32, GR(18));
    GR(18) = 0;
    SD(sp + 16, GR(16));
    SD(sp + 40, GR(19));
    SD(sp + 48, GR(20));
    SD(sp + 56, GR(21));
    u32 n = LB(it + 0);
    SR64(2, n);
    u32 g = LW(it + 8);                              /* r8: the group (64 bytes) */
    SR(8, g);
    if (n == 0) goto out;
    {
    const u32 G = 0x0057d5f0u;
    SR64(3, 0x480000u);
    SR(16, G);
    c->fpr[6].u = 0;
    const float f7 = FK(7, 0x3e4cccccu);
    SR(15, 0x00478920u);
    GR(21) = 2;
    SR(19, G + 48);
    GR(20) = 1ull << 58;
    const u64 r10hi = c->r[10].d[1];
    u32 k = 0;
    for (;;) {
        /* L_0036f4a8 */ ITC(0);
        const u32 b16 = LB(G + 16);
        SR64(2, b16);
        int a_on = 0;
        if (b16) {
            const u64 fl = LD(o + 56);
            SR64(3, 1ull << 59);
            SR64(2, fl & (1ull << 59));
            a_on = !(fl & (1ull << 59));
        }
        if (!a_on) {
            SW(sp + 12, 0); SW(sp + 8, 0); SW(sp + 4, 0); SW(sp + 0, 0);
        } else {
            /* L_0036f4e0 */
            const float f2 = FL(2, g + 60);
            float f1 = FL(1, G + 12);
            float f0 = FL(0, o + 32);
            f1 = FS(1, f2 * f1);
            f0 = FS(0, f0 + f1);
            float f4 = sin_lut(c, M, f0, 0, 4);
            const u32 r3 = LW(G + 20);
            SR(3, r3);
            f0 = FL(0, o + 32);
            if (r3 == 2) {
                if (FCMP(0.0f <= f4)) f4 = FK(4, 0x3f800000u); else f4 = FK(4, 0xbf800000u);
            }
            f0 = FS(0, f0 + f1);
            f0 = FS(0, f0 + f0);
            f0 = sin_lut(c, M, f0, 0, 0);
            const float f3 = FL(3, G + 8);
            SR(2, G + 32);
            f1 = FL(1, o + 40);
            const float f2b = FS(2, f3 * f7);
            f1 = FS(1, f1 * f4);
            f0 = FS(0, f0 * f2b);
            f4 = FS(4, f3 + f1);
            c->r[10].d[0] = sx(B_(f0));
            VFW(1)[0] = B_(f4); VFW(1)[1] = (u32)((s32)B_(f4) >> 31); VFW(1)[2] = (u32)r10hi; VFW(1)[3] = (u32)(r10hi >> 32);
            const V4 v3 = LQV(3, G + 32), v4 = LQV(4, G + 48);
            VFW(2)[0] = B_(f0); VFW(2)[1] = (u32)((s32)B_(f0) >> 31); VFW(2)[2] = (u32)r10hi; VFW(2)[3] = (u32)(r10hi >> 32);
            const V4 a = vmulb(v3, f4);
            APUT(0xe, a);
            VPUT(2, 0xe, vmaddb(a, v4, f0));
            SQV(sp + 0, 2);
        }
        /* L_0036f5c4 */
        u32 cnt;
        {
            const u32 b62 = LB(o + 62);
            SR64(2, b62);
            if (!b62) { cnt = LB(g + 3); goto L7bc; }
            u32 p = LW(o + 44);
            SR(3, p);
            u64 fl = LD(o + 56);
            float f1 = FL(1, p + 20);
            float f0 = FL(0, g + 60);
            SR64(2, fl & (1ull << 58));
            f1 = FS(1, f0 * f1);
            if (fl & (1ull << 58)) {
                const u32 q = LW(o + 12);
                SR(2, q);
                const u32 q0 = LW(q + 0);
                SR(3, q0);
                if (q0 == 0) {
                    SB(o + 62, 0);
                    GR(3) = 0xfbffffffffffffffull;
                    const u64 d = LD(o + 56) & 0xfbffffffffffffffull;
                    SR64(2, d);
                    SD(o + 56, d);
                    cnt = LB(g + 3);
                    goto L7bc;
                }
            }
            f0 = FL(0, o + 48);
            f0 = FS(0, f0 + f1);
            float f3 = sin_lut(c, M, f0, 0, 3);
            p = LW(o + 44);
            SR(3, p);
            const u32 r2 = LW(p + 24);
            SR(2, r2);
            f0 = FL(0, o + 48);
            if (r2 == 2) {
                if (FCMP(0.0f <= f3)) f3 = FK(3, 0x3f800000u); else f3 = FK(3, 0xbf800000u);
            }
            f0 = FS(0, f0 + f1);
            f0 = FS(0, f0 + f0);
            float f4 = sin_lut(c, M, f0, 0, 4);
            p = LW(o + 44);
            SR(3, p);
            f0 = FL(0, o + 56);
            const float f2 = FL(2, p + 0);
            f0 = FS(0, f0 * f3);
            fl = LD(o + 56);
            f1 = FS(1, f2 * f7);
            SR64(2, fl & (1ull << 58));
            f3 = FS(3, f2 + f0);
            f4 = FS(4, f4 * f1);
            const u32 idx = LH(o + 60);
            SR64(3, idx);
            u32 r4, r5;
            const u32 bone = bone_at(M, o, (fl & (1ull << 58)) != 0, idx, &r4, &r5);
            SR(5, r5);
            SR(2, bone);
            const u32 mb = LW(bone + 644);
            SR(4, mb);
            SR(3, o + 64);
            SR(2, o + 80);
            c->r[10].d[0] = sx(B_(f3));
            VFW(1)[0] = B_(f3); VFW(1)[1] = (u32)((s32)B_(f3) >> 31); VFW(1)[2] = (u32)r10hi; VFW(1)[3] = (u32)(r10hi >> 32);
            V4 v3 = LQV(3, o + 64), v4 = LQV(4, o + 80);
            V4 v5 = LQV(5, mb + 0), v6 = LQV(6, mb + 16), v7 = LQV(7, mb + 32);
            c->r[10].d[0] = sx(B_(f4));
            VFW(2)[0] = B_(f4); VFW(2)[1] = (u32)((s32)B_(f4) >> 31); VFW(2)[2] = (u32)r10hi; VFW(2)[3] = (u32)(r10hi >> 32);
            V4 a = vmaddb(vmaddb(vmulb(v5, v3.x), v6, v3.y), v7, v3.z);
            v3.x = a.x; v3.y = a.y; v3.z = a.z;
            VPUT(3, 0xe, v3);
            a = vmulb(v5, v4.x);
            a = vmaddb(a, v6, v4.y);
            APUT(0xe, a);
            a = vmaddb(a, v7, v4.z);
            v4.x = a.x; v4.y = a.y; v4.z = a.z;
            VPUT(4, 0xe, v4);
            v5 = vmul(v3, v3);
            VPUT(5, 0xe, v5);
            v6 = vmul(v4, v4);
            VPUT(6, 0xe, v6);
            float aw = 1.0f * v5.x; aw = aw + 1.0f * v5.y; v5.w = aw + 1.0f * v5.z;
            VFW(5)[3] = B_(v5.w);
            aw = 1.0f * v6.x; aw = aw + 1.0f * v6.y;
            ACW[3] = B_(aw);
            v6.w = aw + 1.0f * v6.z;
            VFW(6)[3] = B_(v6.w);
            Q = q_rsqrt1(v5.w);
            v3 = vmulb(v3, U_(Q));
            VPUT(3, 0xe, v3);
            Q = q_rsqrt1(v6.w);
            v7 = LQV(7, sp + 0);
            a = vmulb(v7, 1.0f);
            v4 = vmulb(v4, U_(Q));
            VPUT(4, 0xe, v4);
            a = vmaddb(a, v3, f3);
            APUT(0xe, a);
            VPUT(2, 0xe, vmaddb(a, v4, f4));
            SQV(sp + 0, 2);
            cnt = LB(g + 3);
        }
L7bc:;
        SR64(2, cnt);
        GR(24) = 0;
        u32 sg = LW(g + 4);                          /* r12: the segment (80 bytes) */
        SR(12, sg);
        if (cnt) {
            GR(25) = 0xffff;
            u32 j = 0;
            for (;;) {
                /* L_0036f7d0 */ ITC(1);
                const u32 w4 = LW(sg + 4);
                SR(2, w4);
                if (w4 != 0) {
                    /* L_0036fc58 */
                    const float f2 = FL(2, o + 16);
                    SR(6, sg + 32);
                    float f1 = FL(1, sg + 60);
                    SR(5, sg + 16);
                    float f0 = FL(0, sg + 36);
                    f1 = FS(1, f1 * f2);
                    const u32 h2 = LH(sg + 2);
                    SR64(4, h2);
                    f0 = FS(0, f0 - f1);
                    SW(sg + 36, B_(f0));
                    u32 r2 = LW(g + 40);
                    V4 v5 = LQV(5, sg + 64), v30 = LQV(30, sp + 0), v2 = LQV(2, sg + 32), v1 = LQV(1, sg + 16);
                    r2 = r2 + h2;
                    SR(2, r2);
                    const V4 v12 = LQV(12, r2);
                    v5 = vmulb(v30, v5.z); VPUT(5, 0xe, v5);
                    const V4 v3 = vmulb(v12, v2.w); VPUT(3, 0xe, v3);
                    v1 = vadd(v1, v3); VPUT(1, 0xe, v1);
                    v2 = vadd(v2, v5); VPUT(2, 0xe, v2);
                    SQV(sg + 16, 1);
                    SQV(sg + 32, 2);
                    const u32 h0 = LH(g + 0);
                    SR64(3, h0);
                    if (h0 != 0xffff) {
                        u32 r3 = LW(g + 32);
                        const u32 h2b = LH(sg + 2);
                        SR64(2, h2b);
                        r3 += h2b;
                        SR(3, r3);
                        V4 w2 = LQV(2, r3);
                        w2.x = w2.x * w2.w; w2.z = w2.z * w2.w;
                        VFW(2)[0] = B_(w2.x); VFW(2)[2] = B_(w2.z);
                        VFW(2)[1] = B_(0.0f * 0.0f);
                        w2.y = 0.0f;
                        V4 u1 = LQV(1, sg + 32);
                        const V4 u3 = LQV(3, sg + 0);
                        w2.x = w2.x * u3.w; w2.z = w2.z * u3.w;
                        VFW(2)[0] = B_(w2.x); VFW(2)[2] = B_(w2.z);
                        u1 = vadd(u1, w2); VPUT(1, 0xe, u1);
                        SQV(sg + 32, 1);
                    }
                    goto Lcec;
                }
                {
                    u32 r5 = LW(g + 40), r4 = LW(g + 32), r3 = LB(g + 36);
                    const u32 h38 = LH(g + 38);
                    r3 = r3 - 1;
                    r5 = r5 + h38 - 32;
                    r4 = r4 + h38 - 32;
                    SR64(2, h38);
                    for (;;) {                       /* L_0036f800: the two histories moved up by one */
                        ITC(2);
                        LQV(4, r5);
                        if (r3 == 0) break;
                        r3--;
                        LQV(5, r4);
                        SQV(r5 + 16, 4);
                        SQV(r4 + 16, 5);
                        r5 -= 16; r4 -= 16;
                        SR(3, r3); SR(5, r5); SR(4, r4);
                        be_at(c, 0x0036f800u);
                    }
                    SR(3, r3); SR(5, r5); SR(4, r4);
                }
                {
                    u64 r2;
                    const u32 r7 = LW(o + 8);
                    SR(7, r7);
                    if (r7 == 0) {
                        /* L_0036f908 */
                        const u32 p = LW(g + 4) + 32;
                        SR(4, sg + 16);
                        const u32 r3 = LW(g + 40);
                        SR(3, r3);
                        SR(2, p);
                        const V4 v1 = LQV(1, p), v2 = LQV(2, sg + 16);
                        VPUT(12, 0xe, vsub(v1, v2));
                        SQV(sg + 16, 1);
                        SQV(r3, 12);
                    } else {
                        const u64 d = LD(g + 32);
                        SR64(3, 1ull << 47);
                        SR(5, sg + 48);
                        SR64(2, d & (1ull << 47));
                        if (d & (1ull << 47)) {
                            const u32 h = LH(sg + 0);
                            SR(6, sg + 16);
                            const u32 b0 = LW(r7 + 0);
                            SR(7, b0);
                            const u32 r4 = LW(g + 40);
                            SR(4, r4);
                            const u32 bn = b0 + h * 656u;
                            SR(3, bn);
                            const u32 mb = LW(bn + 644);
                            SR(2, mb);
                            const V4 v1 = LQV(1, mb), v2 = LQV(2, mb + 16), v3 = LQV(3, mb + 32), v4 = LQV(4, mb + 48);
                            const V4 v5 = LQV(5, sg + 16);
                            V4 v7 = LQV(7, sg + 48);
                            V4 a = vmulb(v1, v7.x);
                            a = vmaddb(a, v2, v7.y);
                            a = vmaddb(a, v3, v7.z);
                            APUT(0xf, a);
                            v7 = vmaddb(a, v4, v7.w);
                            VPUT(7, 0xf, v7);
                            VPUT(12, 0xe, vsub(v7, v5));
                            SQV(sg + 16, 7);
                            SQV(r4, 12);
                        } else {
                            /* L_0036f8b8 */
                            const u32 h = LH(sg + 0);
                            SR64(4, h);
                            SR(6, sg + 16);
                            const u32 b0 = LW(r7 + 0);
                            const u32 r5 = LW(g + 40);
                            SR(5, r5);
                            SR(2, h * 656u);
                            const u32 bw = b0 + h * 656u + 128;
                            SR(3, bw);
                            const V4 v1 = LQV(1, bw + 48), v2 = LQV(2, sg + 16);
                            VPUT(12, 0xe, vsub(v1, v2));
                            SQV(sg + 16, 1);
                            SQV(r5, 12);
                        }
                    }
                    r2 = LD(g + 32);
                    /* L_0036f930 */
                    GR(13) = 0;
                    u32 ns = (u32)(r2 >> 40) & 0x7fu;
                    SR64(2, ns);
                    u32 s6 = LW(g + 44);              /* r6: the spring (80 bytes) */
                    SR(6, s6);
                    if (ns) {
                        SR64(2, 0x480000u);
                        const float f5 = FK(5, 0x40c90fdau);
                        c->fpr[4].u = 0;
                        SR(14, 0x00478920u);
                        u32 m = 0;
                        for (;;) {
                            /* L_0036f960 */ ITC(3);
                            float f1 = FL(1, s6 + 4);
                            float f0 = FL(0, s6 + 12);
                            f0 = FS(0, f1 + f0);
                            const int C = FCMP(f5 <= f0);
                            SW(s6 + 4, B_(f0));
                            if (C) {
                                float f2 = FL(2, s6 + 20);
                                f0 = FS(0, f0 - f5);
                                c->fpr[3].u = 0;
                                float f3 = 0.0f;
                                const int z1 = FCMP(f2 == 0.0f);
                                SW(s6 + 4, B_(f0));
                                if (!z1) {
                                    SR(2, c->fpr[2].u);
                                    f3 = FS(3, rnd_term(c, f2, c->fpr[2].u));
                                }
                                f0 = FL(0, s6 + 16);
                                f1 = FL(1, s6 + 28);
                                f0 = FS(0, f0 + f3);
                                const int z2 = FCMP(f1 == 0.0f);
                                c->fpr[2].u = 0;
                                float f2b = 0.0f;
                                SW(s6 + 8, B_(f0));
                                if (!z2) {
                                    SR(2, c->fpr[1].u);
                                    f2b = FS(2, rnd_term(c, f1, c->fpr[1].u));
                                }
                                f0 = FL(0, s6 + 24);
                                f0 = FS(0, f0 + f2b);
                                const int neg = FCMP(f0 < 0.0f);
                                SW(s6 + 12, B_(f0));
                                if (neg) SW(s6 + 12, 0);
                            }
                            /* L_0036fa2c */
                            f0 = FL(0, s6 + 4);
                            f0 = sin_lut(c, M, f0, 8191, 0);
                            f1 = FL(1, s6 + 8);
                            const u32 w48 = LW(s6 + 48);
                            SR(2, w48);
                            f0 = FS(0, f0 * f1);
                            SW(s6 + 44, B_(f0));
                            u32 r7;
                            if (w48 != 0) {
                                const u32 b2 = LB(s6 + 2);
                                SR(7, s6 + 32);
                                SR(10, s6 + 48);
                                SR(9, s6 + 32);
                                const u32 h = LH(s6 + 0);
                                SR64(3, h);
                                u32 r4, r5;
                                const u32 bn = bone_at(M, o, b2 != 0, h, &r4, &r5);
                                SR(4, r4); SR(5, r5);
                                const u32 mb = LW(bn + 644);
                                SR(2, mb);
                                V4 v1 = LQV(1, s6 + 48);
                                const V4 v2 = LQV(2, s6 + 64), v3 = LQV(3, mb + 48);
                                V4 v4 = LQV(4, s6 + 32);
                                const V4 v7 = vsub(v2, v3);
                                VPUT(7, 0xf, v7);
                                const V4 v25 = vmul(v7, v7);
                                VPUT(25, 0xf, v25);
                                float aw = 1.0f * v25.x; aw = aw + 1.0f * v25.y;
                                ACW[3] = B_(aw);
                                const float w26 = aw + 1.0f * v25.z;
                                VFW(26)[3] = B_(w26);
                                Q = q_sqrt(w26);
                                v1.w = v1.w * U_(Q);
                                v1.w = v1.w + v1.z;
                                VFW(1)[3] = B_(v1.w);
                                v4.w = v4.w * v1.w;
                                VFW(4)[3] = B_(v4.w);
                                SQV(s6 + 64, 3);
                                SQV(s6 + 32, 4);
                                r7 = s6 + 32;
                            } else r7 = s6 + 32;
                            /* L_0036fb10 */
                            const u32 b2 = LB(s6 + 2);
                            SR64(2, b2);
                            SR(9, r7);
                            const u32 r7b = LW(g + 40);
                            SR(7, r7b);
                            const u32 h = LH(s6 + 0);
                            SR64(3, h);
                            u32 r4, r5;
                            const u32 bn = bone_at(M, o, b2 != 0, h, &r4, &r5);
                            SR(4, r4); SR(5, r5);
                            const u32 mb = LW(bn + 644);
                            SR(2, mb);
                            const V4 v1 = LQV(1, r7), v2 = LQV(2, mb), v3 = LQV(3, mb + 16), v4 = LQV(4, mb + 32);
                            V4 v5 = LQV(5, r7b);
                            V4 a = vmulb(v2, v1.x);
                            a = vmaddb(a, v3, v1.y);
                            APUT(0xe, a);
                            V4 v7 = vmaddb(a, v4, v1.z);
                            v7 = vmulb(v7, v1.w);
                            VPUT(7, 0xe, v7);
                            v5 = vadd(v5, v7);
                            VPUT(5, 0xe, v5);
                            SQV(r7b, 5);
                            r2 = LD(g + 32);
                            m++;
                            SR(13, m);
                            const int more = m < ((u32)(r2 >> 40) & 0x7fu);
                            SR64(2, more);
                            s6 += 80;
                            SR(6, s6);
                            if (!more) break;
                            be_at(c, 0x0036f960u);
                        }
                    }
                }
                {
                    /* L_0036fb9c */
                    const u32 h0 = LH(g + 0);
                    SR64(2, h0);
                    SR(7, g + 16);
                    if (h0 == 0xffff) goto Lcec;
                    const u32 b2 = LB(g + 2);
                    SR64(2, b2);
                    const u32 r6 = LW(g + 32);
                    SR(6, r6);
                    const u32 h = LH(g + 0);
                    SR64(3, h);
                    u32 r4, r5;
                    const u32 bn = bone_at(M, o, b2 != 0, h, &r4, &r5);
                    SR(4, r4); SR(5, r5);
                    const u32 mb = LW(bn + 644);
                    SR(2, mb);
                    const V4 v1 = LQV(1, g + 16), v2 = LQV(2, mb), v3 = LQV(3, mb + 16), v4 = LQV(4, mb + 32);
                    V4 a = vmulb(v2, v1.x);
                    a = vmaddb(a, v3, v1.y);
                    V4 v7 = vmaddb(a, v4, v1.z);
                    VPUT(7, 0xe, v7);
                    const V4 v6 = LQV(6, r6);
                    v7.w = CF(VFW(7)[3]);
                    V4 v25 = vmul(v7, v7);
                    VPUT(25, 0xf, v25);
                    float aw = 1.0f * v25.x; aw = aw + 1.0f * v25.y;
                    float w26 = aw + 1.0f * v25.z;
                    VFW(26)[3] = B_(w26);
                    Q = q_rsqrt1(w26);
                    v7 = vmulb(v7, U_(Q));
                    VPUT(7, 0xf, v7);
                    v25 = vmul(v7, v6);
                    VPUT(25, 0xf, v25);
                    aw = 1.0f * v25.x; aw = aw + 1.0f * v25.y;
                    a.w = aw;
                    APUT(0xf & 0xe, a);
                    ACW[3] = B_(aw);
                    float w7 = aw + 1.0f * v25.z;
                    w7 = U_(B_(w7) & 0x7FFFFFFFu);
                    w7 = 1.0f - w7;
                    w7 = w7 * CF(VFW(31)[0]);
                    VFW(7)[3] = v_mini(B_(w7), VFW(1)[3]);
                    SQV(r6, 7);
                }
Lcec:;
                cnt = LB(g + 3);
                j++;
                SR(24, j);
                const int more = j < cnt;
                SR64(2, more);
                sg += 80;
                SR(12, sg);
                if (!more) break;
                be_at(c, 0x0036f7d0u);
            }
        }
        /* L_0036fd00 */
        n = LB(it + 0);
        k++;
        SR(18, k);
        const int more = k < n;
        SR64(2, more);
        g += 64;
        SR(8, g);
        if (!more) break;
        be_at(c, 0x0036f4a8u);
    }
    }
out:
    GR(16) = LD(sp + 16);
    GR(17) = LD(sp + 24);
    GR(18) = LD(sp + 32);
    GR(19) = LD(sp + 40);
    GR(20) = LD(sp + 48);
    GR(21) = LD(sp + 56);
    SR(29, sp + 64);
}

#define QMTC2(n, k) memcpy(VFW(n), &c->r[k], 16)
#define QMFC2(k, n) memcpy(&c->r[k], VFW(n), 16)
/* the dot-product tail of the chain code: ACC.w = 1 x, += 1 y, d.w = ACC.w + 1 z (VF00.w operands) */
static inline float dot3w(R5900Ctx *c, V4 v)
{
    float a = 1.0f * v.x;
    a = a + 1.0f * v.y;
    ACW[3] = B_(a);
    return a + 1.0f * v.z;
}
/* the alignment weight of fn_0036f440 / fn_0036fd38: w = mini((1 - |d|) * VF31.x, lim) (VF07.w) */
static inline u32 align_w(R5900Ctx *c, float d, u32 lim)
{
    float w = U_(B_(d) & 0x7FFFFFFFu);
    VFW(7)[3] = B_(w);
    w = 1.0f - w;
    w = w * CF(VFW(31)[0]);
    return v_mini(B_(w), lim);
}

/* fn_0036fd38(a0 = obj, a1 = item): the chain's look-at targets, its pendulums (spring + noise, the bone offsets),
   the links between two bones' positions (stretch limits), the segments' velocity damping */
static void n_0036fd38(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 o = (u32)GR(4), it = (u32)GR(5);
    GR(14) = GR(5);
    const u32 sp = (u32)GR(29) - 64;
    SR(29, sp);
    u32 n = LB(it + 40);
    SR64(2, n);
    GR(13) = GR(4);
    GR(15) = 0;
    u32 r12 = LW(it + 36);
    SR(12, r12);
    if (n) {
        SR(24, sp);
        u32 r11 = r12 + 16;
        SR(11, r11);
        u32 k = 0;
        for (;;) {
            /* L_0036fd60 */ ITC(4);
            const u32 b4 = LB(r11 - 4);
            u32 b14 = LB(r11 - 14);
            SR64(2, b14);
            u32 r8;
            if (b4 != 0) {
                u32 h = LH(r11 - 2);
                SR64(4, h);
                u32 r4, r5;
                u32 bn = bone_at(M, o, b14 != 0, h, &r4, &r5);
                SR(5, r4);
                SR(3, bn);
                SR(2, h * 656u);
                const u32 w = bn + 128;
                SR(10, w);
                LQV(2, w + 48);
                LQW(w + 32, &c->r[4]);
                LQW(w + 16, &c->r[3]);
                LQW(w + 0, &c->r[2]);
                memcpy(VFW(3), VFW(2), 16);           /* VMOVE vf3 = vf2 */
                V4 v3 = vraw(VFW(3));
                {
                    V4 v2 = vraw(VFW(2));
                    v2 = vsub(v2, v2);
                    VPUT(2, 0xe, v2);
                }
                memcpy(VFW(4), VFW(2), 16);           /* VMOVE vf4 = vf2 */
                QMFC2(5, 2);
                c->r[6] = mmi_pextlw(c->r[3], c->r[2]);
                c->r[7] = mmi_pextuw(c->r[3], c->r[2]);
                c->r[8] = mmi_pextlw(c->r[5], c->r[4]);
                c->r[9] = mmi_pextuw(c->r[5], c->r[4]);
                c->r[2] = mmi_pcpyld(c->r[8], c->r[6]);
                c->r[3] = mmi_pcpyud(c->r[6], c->r[8]);
                c->r[4] = mmi_pcpyld(c->r[9], c->r[7]);
                QMTC2(5, 2); QMTC2(6, 3); QMTC2(7, 4);
                const V4 v5 = vraw(VFW(5)), v6 = vraw(VFW(6)), v7 = vraw(VFW(7)), v4 = vraw(VFW(4));
                V4 a = vmulb(v5, v3.x);
                a = vmaddb(a, v6, v3.y);
                APUT(0xe, a);
                V4 v2 = vmaddb(a, v7, v3.z);
                v2 = vsub(v4, v2);
                VPUT(2, 0xe, v2);
                SQW(sp + 0, &c->r[2]);
                SQW(sp + 16, &c->r[3]);
                SQW(sp + 32, &c->r[4]);
                SQV(sp + 48, 2);
                b14 = LB(r11 - 14);
                SR64(10, b14);
                SR(7, r11);
                r8 = r11;
                SR(8, r8);
                SR(6, r12 + 48);
                h = LH(r11 - 16);
                SR64(4, h);
                bn = bone_at(M, o, b14 != 0, h, &r4, &r5);
                SR(5, r4);
                SR(2, h * 656u);
                SR(3, bn + 128);
                V4 v1 = LQV(1, r12 + 48);
                V4 u7 = LQV(7, bn + 128);
                V4 v25 = vmul(u7, u7);
                VPUT(25, 0xf, v25);
                const V4 m2 = LQV(2, sp + 0), m3 = LQV(3, sp + 16), m4 = LQV(4, sp + 32), m5 = LQV(5, sp + 48);
                const V4 v8 = LQV(8, r12 + 0);
                float d = dot3w(c, v25);
                VFW(26)[3] = B_(d);
                Q = q_rsqrt1(d);
                a = vmulb(m2, u7.x);
                a = vmaddb(a, m3, u7.y);
                a = vmaddb(a, m4, u7.z);
                APUT(0xf, a);
                V4 u6 = vmaddb(a, m5, u7.w);
                VPUT(6, 0xf, u6);
                u7 = vmulb(u7, U_(Q));
                VPUT(7, 0xf, u7);
                v25 = vmul(u6, u6);
                VPUT(25, 0xf, v25);
                d = dot3w(c, v25);
                VFW(26)[3] = B_(d);
                Q = q_rsqrt1(d);
                u6 = vmulb(u6, U_(Q));
                VPUT(6, 0xf, u6);
                v25 = vmul(v1, u6);
                VPUT(25, 0xf, v25);
                d = dot3w(c, v25);
                v1 = vmulb(u6, 1.0f);
                const u32 lim = VFW(1)[3];
                VPUT(1, 0xe, v1);
                u32 w7 = align_w(c, d, lim);
                VFW(7)[3] = w7;
                VFW(7)[3] = B_(CF(w7) * v8.y);
                SQV(r11, 7);
                SQV(r12 + 48, 1);
            } else {
                /* L_0036fef8 */
                SR(6, r11);
                r8 = r11;
                SR(8, r8);
                const u32 h = LH(r11 - 16);
                SR64(4, h);
                u32 r4, r5;
                const u32 bn = bone_at(M, o, b14 != 0, h, &r4, &r5);
                SR(5, r4);
                SR(3, bn + 128);
                SR(2, r12 + 48);
                const V4 v1 = LQV(1, r12);
                V4 u7 = LQV(7, bn + 128);
                LQV(8, r12 + 48);
                const V4 v6 = LQV(6, r11);
                V4 v25 = vmul(u7, u7);
                VPUT(25, 0xf, v25);
                float d = dot3w(c, v25);
                VFW(26)[3] = B_(d);
                Q = q_rsqrt1(d);
                u7 = vmulb(u7, U_(Q));
                VPUT(7, 0xf, u7);
                v25 = vmul(u7, v6);
                VPUT(25, 0xf, v25);
                d = dot3w(c, v25);
                u32 w7 = align_w(c, d, VFW(8)[3]);
                VFW(7)[3] = w7;
                VFW(7)[3] = B_(CF(w7) * v1.y);
                SQV(r11, 7);
            }
            /* L_0036ff98 */
            u32 nb = LB(r11 - 13);
            SR64(2, nb);
            GR(7) = 0;
            u32 r4 = LW(r11 - 8);
            SR(4, r4);
            if (nb) {
                SR(5, r8);
                u32 i = 0;
                for (;;) {
                    const u32 t = LW(r4 + 0) + 32;
                    SR(2, t);
                    V4 v2 = LQV(2, r8);
                    v2 = vmulb(v2, v2.w);
                    VPUT(2, 0xe, v2);
                    V4 v1 = LQV(1, t);
                    const V4 v3 = LQV(3, r4);
                    v2 = vmulb(v2, v3.y);
                    VPUT(2, 0xe, v2);
                    v1 = vadd(v1, v2);
                    VPUT(1, 0xe, v1);
                    SQV(t, 1);
                    nb = LB(r11 - 13);
                    i++;
                    SR(7, i);
                    const int more = i < nb;
                    SR64(3, more);
                    r4 += 16;
                    SR(4, r4);
                    if (!more) break;
                    be_at(c, 0x0036ffa8u);
                }
            }
            /* L_0036ffe4 */
            n = LB(it + 40);
            k++;
            SR(15, k);
            r11 += 64;
            SR(11, r11);
            const int more = k < n;
            SR64(2, more);
            r12 += 64;
            SR(12, r12);
            if (!more) break;
            be_at(c, 0x0036fd60u);
        }
    }
    /* L_0036fffc: the pendulums (96 bytes) */
    n = LB(it + 7);
    SR64(2, n);
    GR(15) = 0;
    u32 r6 = LW(it + 28);
    SR(6, r6);
    if (n) {
        SR64(2, 0x480000u);
        c->fpr[4].u = 0;
        SR(12, 0x00478920u);
        u32 k = 0;
        for (;;) {
            /* L_00370018 */ ITC(5);
            const u32 h32 = LH(r6 + 32);
            SR64(2, h32);
            if (h32 == 0) {
                const u32 w = LW(r6 + 4);
                c->fpr[0].u = w;
                SW(r6 + 28, w);
            } else {
                const u32 b35 = LB(r6 + 35);
                SR64(2, b35);
                float f0;
                if (b35) {
                    const u32 b2 = LB(r6 + 2);
                    SR64(2, b2);
                    SR(7, r6 + 64);
                    const u32 h = LH(r6 + 0);
                    SR64(3, h);
                    u32 r4, r5;
                    const u32 bn = bone_at(M, o, b2 != 0, h, &r4, &r5);
                    SR(4, r4); SR(5, r5);
                    const u32 mb = LW(bn + 644);
                    SR(2, mb);
                    V4 v1 = LQV(1, r6 + 64);
                    const V4 v2 = LQV(2, r6 + 80), v3 = LQV(3, mb + 48);
                    const V4 v7 = vsub(v2, v3);
                    VPUT(7, 0xf, v7);
                    const V4 v25 = vmul(v7, v7);
                    VPUT(25, 0xf, v25);
                    const float d = dot3w(c, v25);
                    VFW(26)[3] = B_(d);
                    Q = q_sqrt(d);
                    v1.y = v1.y * U_(Q);
                    v1.y = v1.y + v1.x;
                    VFW(1)[1] = B_(v1.y);
                    VFW(3)[3] = B_(1.0f * v1.y);
                    SQV(r6 + 80, 3);
                    f0 = FL(0, r6 + 44);
                } else {
                    GR(1) = 0x3f800000ull;
                    c->fpr[0].u = 0x3f800000u;
                    SW(r6 + 92, 0x3f800000u);
                    f0 = FL(0, r6 + 44);
                }
                /* L_003700c0 */
                float f1 = FL(1, r6 + 92);
                float f2 = FL(2, r6 + 40);
                f0 = FS(0, f0 * f1);
                const float f3 = FK(3, 0x40c90fdau);
                f0 = FS(0, f2 + f0);
                const int C = FCMP(f3 <= f0);
                SW(r6 + 40, B_(f0));
                if (C) {
                    f1 = FL(1, r6 + 52);
                    f0 = FS(0, f0 - f3);
                    c->fpr[2].u = 0;
                    f2 = 0.0f;
                    const int z1 = FCMP(f1 == 0.0f);
                    SW(r6 + 40, B_(f0));
                    if (!z1) { SR(2, c->fpr[1].u); f2 = FS(2, rnd_term(c, f1, c->fpr[1].u)); }
                    f0 = FL(0, r6 + 48);
                    f1 = FL(1, r6 + 60);
                    f0 = FS(0, f0 + f2);
                    const int z2 = FCMP(f1 == 0.0f);
                    c->fpr[2].u = 0;
                    f2 = 0.0f;
                    SW(r6 + 36, B_(f0));
                    if (!z2) { SR(2, c->fpr[1].u); f2 = FS(2, rnd_term(c, f1, c->fpr[1].u)); }
                    f0 = FL(0, r6 + 56);
                    f0 = FS(0, f0 + f2);
                    const int neg = FCMP(f0 < 0.0f);
                    SW(r6 + 44, B_(f0));
                    if (neg) SW(r6 + 44, 0);
                }
                /* L_0037019c */
                f0 = FL(0, r6 + 40);
                f0 = sin_lut(c, M, f0, 0, 0);
                const float f3b = FL(3, r6 + 36);
                f1 = FL(1, r6 + 4);
                f0 = FS(0, f0 * f3b);
                f1 = FS(1, f1 + f0);
                SW(r6 + 28, B_(f1));
            }
            /* L_003701ec */
            const u32 b34 = LB(r6 + 34);
            SR64(2, b34);
            if (b34) {
                const u32 b35 = LB(r6 + 35);
                SR64(2, b35);
                SR(3, r6 + 64);
                if (b35) {
                    SR(2, r6 + 16);
                    V4 v1 = LQV(1, r6 + 64);
                    V4 v4 = LQV(4, r6 + 16);
                    v1.w = v1.w * CF(Q);
                    v1.w = v1.w + v1.z;
                    VFW(1)[3] = B_(v1.w);
                    v4.w = v4.w * v1.w;
                    VFW(4)[3] = B_(v4.w);
                    SQV(r6 + 16, 4);
                } else {
                    const u32 b2 = LB(r6 + 2);
                    SR64(2, b2);
                    SR(8, r6 + 64);
                    SR(7, r6 + 16);
                    const u32 h = LH(r6 + 0);
                    SR64(3, h);
                    u32 r4, r5;
                    const u32 bn = bone_at(M, o, b2 != 0, h, &r4, &r5);
                    SR(4, r4); SR(5, r5);
                    const u32 mb = LW(bn + 644);
                    SR(2, mb);
                    V4 v1 = LQV(1, r6 + 64);
                    const V4 v2 = LQV(2, r6 + 80), v3 = LQV(3, mb + 48);
                    V4 v4 = LQV(4, r6 + 16);
                    const V4 v7 = vsub(v2, v3);
                    VPUT(7, 0xf, v7);
                    const V4 v25 = vmul(v7, v7);
                    VPUT(25, 0xf, v25);
                    const float d = dot3w(c, v25);
                    VFW(26)[3] = B_(d);
                    Q = q_sqrt(d);
                    v1.w = v1.w * U_(Q);
                    v1.w = v1.w + v1.z;
                    VFW(1)[3] = B_(v1.w);
                    v4.w = v4.w * v1.w;
                    VFW(4)[3] = B_(v4.w);
                    SQV(r6 + 80, 3);
                    SQV(r6 + 16, 4);
                }
            }
            /* L_003702b4 */
            {
                const u32 b2 = LB(r6 + 2);
                SR64(2, b2);
                const u32 h = LH(r6 + 0);
                SR64(3, h);
                u32 r4, r5;
                const u32 bn = bone_at(M, o, b2 != 0, h, &r4, &r5);
                SR(4, r4); SR(5, r5);
                const u32 mb = LW(bn + 644);
                SR(2, mb);
                V4 v1 = LQV(1, r6 + 16);
                const V4 v2 = LQV(2, mb), v3 = LQV(3, mb + 16), v4 = LQV(4, mb + 32);
                V4 a = vmulb(v2, v1.x);
                a = vmaddb(a, v3, v1.y);
                APUT(0xe, a);
                const float w1 = v1.w;
                v1 = vmaddb(a, v4, v1.z);
                v1.w = w1;
                VPUT(1, 0xe, v1);
                VPUT(25, 0xf, vmul(v1, v1));
                u32 r8 = LW(r6 + 8);
                u32 r9 = LW(r6 + 12);
                SR(8, r8);
                v1 = vmulb(v1, v1.w);
                VPUT(1, 0xe, v1);
                for (;;) {                           /* L_00370318: the bone offsets */
                    ITC(6);
                    r9--;
                    SR(9, r9);
                    const u32 r10 = LW(r8 + 0);
                    const u32 r11 = LW(r8 + 4);
                    SR(10, r10);
                    SR(11, r11);
                    QMTC2(3, 11);
                    const V4 v3b = vmulb(v1, CF(r11));
                    VPUT(3, 0xe, v3b);
                    V4 v2 = LQV(2, r10 + 32);
                    v2 = vadd(v2, v3b);
                    VPUT(2, 0xe, v2);
                    r8 += 16;
                    SR(8, r8);
                    SQV(r10 + 32, 2);
                    if (r9 == 0) break;
                    be_at(c, 0x00370318u);
                }
            }
            n = LB(it + 7);
            k++;
            SR(15, k);
            const int more = k < n;
            SR64(2, more);
            r6 += 96;
            SR(6, r6);
            if (!more) break;
            be_at(c, 0x00370018u);
        }
    }
    /* L_00370358: the links (32 bytes) */
    n = LB(it + 3);
    SR64(2, n);
    GR(15) = 0;
    u32 r4 = LW(it + 12);
    SR(4, r4);
    if (n) {
        c->fpr[5].u = 0;
        const float f4 = FK(4, 0x3f4ccccc);
        const float f3 = FK(3, 0xbf4ccccc);
        const float f6 = FK(6, 0x3f800000u);
        u32 k = 0;
        for (;;) {
            /* L_00370390 */ ITC(7);
            u32 r3 = LW(r4 + 0) + 16;
            u32 r2 = LW(r4 + 4) + 16;
            SR(3, r3);
            const float f1 = FL(1, r4 + 12);
            SR(2, r2);
            const float f0 = FL(0, o + 16);
            V4 v1 = LQV(1, r3);
            V4 v2 = LQV(2, r2);
            SR(10, c->fpr[1].u);
            QMTC2(3, 10);
            SR(10, c->fpr[0].u);
            QMTC2(4, 10);
            v1 = vsub(v1, v2);
            VPUT(1, 0xe, v1);
            float x3 = f1 * f0;
            VFW(3)[0] = B_(x3);
            V4 v5 = vmul(v1, v1);
            VPUT(5, 0xe, v5);
            v5.w = dot3w(c, v5);
            VFW(5)[3] = B_(v5.w);
            Q = q_sqrt(v5.w);
            v5.x = 0.0f + U_(Q);
            VFW(5)[0] = B_(v5.x);
            Q = q_div(1.0f, v5.x);
            v2 = vmulb(v1, U_(Q));
            VPUT(2, 0xf, v2);
            x3 = x3 - v5.x;
            VFW(3)[0] = B_(x3);
            QMFC2(10, 3);
            c->fpr[2].u = B_(x3);
            const float f2 = x3;
            float v4x;
            int go = 0;
            if (FCMP(0.0f < f2)) {
                const u32 h = LH(r4 + 8) & 1u;
                SR64(2, h);
                if (h) {
                    SR(10, B_(f2)); QMTC2(3, 10);
                    SR(10, B_(f4)); QMTC2(4, 10);
                    VFW(4)[0] = v_mini(VFW(3)[0], VFW(4)[0]);
                    go = 1;
                }
            } else if (FCMP(f2 < 0.0f)) {
                const u32 h = LH(r4 + 8) & 2u;
                SR64(2, h);
                if (h) {
                    SR(10, B_(f2)); QMTC2(3, 10);
                    SR(10, B_(f3)); QMTC2(4, 10);
                    VFW(4)[0] = v_max(VFW(3)[0], VFW(4)[0]);
                    go = 1;
                }
            }
            if (go) {
                /* L_0037046c */
                v4x = CF(VFW(4)[0]);
                const float g0 = FL(0, r4 + 16);
                float g2 = FL(2, r4 + 20);
                const float g1 = FS(1, f6 - g0);
                r2 = LW(r4 + 4) + 16;
                SR(2, r2);
                g2 = FS(2, g2 * g1);
                SR(10, c->fpr[0].u); QMTC2(7, 10);
                SR(10, c->fpr[2].u); QMTC2(6, 10);
                V4 v8 = LQV(8, r2);
                const float x7 = g0 * CF(VFW(3)[0]), x6 = g2 * v4x;   /* vf7.x *= vf3.x (the excess), vf6.x *= vf4.x (its clamp) */
                VFW(7)[0] = B_(x7);
                VFW(6)[0] = B_(x6);
                V4 v7 = vmulb(v2, x7);
                VPUT(7, 0xe, v7);
                v5 = vmulb(v2, x6);
                VPUT(5, 0xe, v5);
                v8 = vsub(v8, v7);
                VPUT(8, 0xe, v8);
                SQV(r2, 8);
                for (int e = 0; e < 2; e++) {        /* the two ends: +4, then +0 */
                    r3 = LW(r4 + (e ? 0 : 4));
                    SR(3, r3);
                    const u32 w76 = LW(r3 + 76);
                    SR(2, r3 + 32);
                    if (w76 != 0) {
                        const float h0 = FL(0, r3 + 64);
                        V4 u7 = LQV(7, r3 + 32);
                        SR(10, c->fpr[0].u); QMTC2(8, 10);
                        V4 u6 = vmul(u7, v2);
                        VPUT(6, 0xe, u6);
                        u6.w = dot3w(c, u6);
                        VFW(6)[3] = B_(u6.w);
                        u6 = vmulb(v2, u6.w);
                        VPUT(6, 0xe, u6);
                        u6 = vsub(u7, u6);
                        VPUT(6, 0xe, u6);
                        u6 = vmulb(u6, h0);
                        VPUT(6, 0xe, u6);
                        u7 = vadd(u7, u6);
                        VPUT(7, 0xe, u7);
                        SQV(r3 + 32, 7);
                        if (e) { r3 = LW(r4 + 0); SR(3, r3); }
                    }
                }
                /* L_00370538 */
                r2 = LW(r4 + 4);
                r3 = r3 + 32;
                SR(3, r3);
                const float h1 = FL(1, r4 + 24);
                r2 = r2 + 32;
                SR(2, r2);
                const float h0 = FL(0, r4 + 28);
                SR(10, c->fpr[1].u); QMTC2(6, 10);
                SR(10, c->fpr[0].u); QMTC2(7, 10);
                V4 u3 = LQV(3, r3), u4 = LQV(4, r2);
                const V4 u6 = vmulb(v5, h1), u7 = vmulb(v5, h0);
                VPUT(6, 0xe, u6);
                VPUT(7, 0xe, u7);
                u3 = vadd(u3, u6);
                VPUT(3, 0xe, u3);
                u4 = vsub(u4, u7);
                VPUT(4, 0xe, u4);
                SQV(r3, 3);
                SQV(r2, 4);
            }
            n = LB(it + 3);
            k++;
            SR(15, k);
            const int more = k < n;
            SR64(2, more);
            r4 += 32;
            SR(4, r4);
            if (!more) break;
            be_at(c, 0x00370390u);
        }
    }
    /* L_00370590: the segments' damping */
    n = LB(it + 0);
    SR64(3, n);
    GR(15) = 0;
    r6 = LW(it + 8);
    SR(6, r6);
    if (n) {
        u32 k = 0;
        for (;;) {
            /* L_003705a0 */
            const u32 ns = LB(r6 + 3);
            GR(7) = 1;
            u32 r4b = LW(r6 + 4) + 80;
            SR64(2, 1u < ns);
            SR(4, r4b);
            if (1u < ns) {
                SR(5, r6 + 48);
                u32 j = 1;
                for (;;) {
                    /* L_003705c0 */ ITC(8);
                    const u32 r2 = r4b + 32;
                    SR(2, r2);
                    const float f1 = FL(1, r4b + 68);
                    SR(10, c->fpr[1].u); QMTC2(1, 10);
                    V4 v2 = LQV(2, r2);
                    v2 = vmulb(v2, f1);
                    VPUT(2, 0xe, v2);
                    V4 v3 = vmul(v2, v2);
                    VPUT(3, 0xe, v3);
                    v3.w = dot3w(c, v3);
                    VFW(3)[3] = B_(v3.w);
                    v3.x = 0.0f + v3.w;
                    VFW(3)[0] = B_(v3.x);
                    SQV(r2, 2);
                    QMFC2(10, 3);
                    c->fpr[1].u = B_(v3.x);
                    const float f2 = FL(2, it + 44);
                    const float f0 = FS(0, f2 * f2);
                    if (FCMP(f0 < v3.x)) {
                        Q = q_rsqrt1(v3.x);
                        v2 = vmulb(v2, U_(Q));
                        VPUT(2, 0xe, v2);
                        SR(10, c->fpr[2].u); QMTC2(3, 10);
                        v2 = vmulb(v2, f2);
                        VPUT(2, 0xe, v2);
                        SQV(r2, 2);
                    }
                    SR(2, r4b + 16);
                    /* L_0037062c */
                    const V4 u3 = LQV(3, r6 + 48);
                    V4 u4 = LQV(4, r4b + 16);
                    v2 = vmul(v2, u3);
                    VPUT(2, 0xe, v2);
                    u4 = vadd(u4, v2);
                    VPUT(4, 0xe, u4);
                    SQV(r4b + 16, 4);
                    const u32 nsb = LB(r6 + 3);
                    j++;
                    SR(7, j);
                    const int more = j < nsb;
                    SR64(3, more);
                    r4b += 80;
                    SR(4, r4b);
                    if (!more) break;
                    be_at(c, 0x003705c0u);
                }
                n = LB(it + 0);
                SR64(3, n);
            }
            /* L_00370658 */
            k++;
            SR(15, k);
            const int more = k < n;
            SR64(2, more);
            r6 += 64;
            SR(6, r6);
            if (!more) break;
            be_at(c, 0x003705a0u);
        }
    }
    SR(29, sp + 64);
}

/* fn_00370670's response tail (one target point of a chain segment): v3 the unit direction, v2 the segment's offset,
   v7 the target's parameters (y damping, z the push), the point at a2 (+16 position, +32 velocity); tmp = VF13 / VF15,
   fn = the FPR that receives VF12.x */
static inline void resp_tail(R5900Ctx *c, uint8_t *restrict M, V4 v3, V4 v2, V4 v7, V4 v8, u32 a2, int tmp, int fn)
{
    V4 v12 = vmul(v3, v2);
    VPUT(12, 0xe, v12);
    float w = dot3w(c, v12);
    VFW(12)[3] = B_(w);
    VFW(12)[0] = v_max(0u, B_(w));
    float t = CF(VFW(12)[0]) * v7.z;
    VFW(tmp)[0] = B_(t);
    const V4 v4 = vmulb(v3, t);
    VPUT(4, 0xe, v4);
    V4 v10 = LQV(10, a2 + 32);
    v12 = vmul(v10, v3);
    VPUT(12, 0xe, v12);
    w = dot3w(c, v12);
    VFW(12)[3] = B_(w);
    const float x12 = 0.0f + w;
    VFW(12)[0] = B_(x12);
    V4 v5 = vmulb(v3, w);
    VPUT(5, 0xe, v5);
    v10 = vsub(v10, v5);
    VPUT(10, 0xe, v10);
    v10 = vmulb(v10, v7.y);
    VPUT(10, 0xe, v10);
    QMFC2(10, 12);
    c->fpr[fn].u = B_(x12);
    if (FCMP(x12 < 0.0f)) {
        const float a = U_(B_(x12) & 0x7FFFFFFFu);
        VFW(12)[0] = B_(a);
        t = a * v7.z;
        VFW(tmp)[0] = B_(t);
        v5 = vmulb(v3, t);
        VPUT(5, 0xe, v5);
    }
    v10 = vadd(v10, v5);
    v10 = vadd(v10, v4);
    VPUT(10, 0xe, v10);
    v3 = vmulb(v3, CF(VFW(11)[1]));
    VPUT(3, 0xe, v3);
    v8 = vadd(v8, v3);
    VPUT(8, 0xe, v8);
    SQV(a2 + 16, 8);
    SQV(a2 + 32, 10);
}
/* the item's frame: M (the bone's +644 matrix) x the item's points (w = 1 terms through VF08 x VF00.w) */
static inline V4 m_pt(V4 v5, V4 v6, V4 v7, V4 v8, V4 p, R5900Ctx *c)
{
    V4 a = vmulb(v5, p.x);
    a = vmaddb(a, v6, p.y);
    a = vmaddb(a, v7, p.z);
    APUT(0xf, a);
    return vmaddb(a, v8, 1.0f);
}

/* fn_00370670(a0 = obj, a1 = item): the chain points pushed out of the item's spheres (+16 list, 64 bytes), capsules
   (+20, 80 bytes) and planes (+24, 80 bytes) */
static void n_00370670(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 o = (u32)GR(4), it = (u32)GR(5);
    GR(9) = GR(5);
    GR(8) = GR(4);
    for (int sec = 0; sec < 3; sec++) {
        const u32 n = LB(it + 4 + sec);
        SR64(2, n);
        GR(7) = 0;
        u32 r6 = LW(it + 16 + 4 * sec);
        SR(6, r6);
        if (!n) continue;
        static const u32 loop_a[3] = { 0x00370688u, 0x00370838u, 0x00370a10u };
        static const u32 inner_a[3] = { 0x00370728u, 0x003708e8u, 0x00370ad8u };
        u32 k = 0;
        for (;;) {
            const u32 b2 = LB(r6 + 2);
            const u32 h = LH(r6 + 0);
            SR64(3, h);
            u32 r4, r5;
            const u32 bn = bone_at(M, o, b2 != 0, h, &r4, &r5);
            SR(4, r4); SR(5, r5);
            const u32 mb = LW(bn + 644);
            SR(2, mb);
            const u32 o3 = sec ? 48 : 32, o2 = sec ? 64 : 48;
            V4 v3 = LQV(3, r6 + o3), v1 = LQV(1, r6 + 16);
            V4 v2 = LQV(2, r6 + o2);
            LQV(9, r6 + 0);
            V4 v13;
            if (sec) v13 = LQV(13, r6 + 32);
            const V4 v5 = LQV(5, mb), v6 = LQV(6, mb + 16), v7 = LQV(7, mb + 32), v8 = LQV(8, mb + 48);
            v3 = m_pt(v5, v6, v7, v8, v3, c);
            VPUT(3, 0xf, v3);
            v1 = m_pt(v5, v6, v7, v8, v1, c);
            VPUT(1, 0xf, v1);
            if (sec) {
                V4 a = vmulb(v5, v13.x);
                a = vmaddb(a, v6, v13.y);
                APUT(0xf, a);
                v13 = vmaddb(a, v7, v13.z);
                VPUT(13, 0xf, v13);
            }
            if (sec == 2) {
                const V4 v15 = vmul(v13, v13);
                VPUT(15, 0xe, v15);
                const float d = dot3w(c, v15);
                VFW(15)[3] = B_(d);
                Q = q_rsqrt1(d);
                const V4 t = vmulb(v13, U_(Q));
                v13.x = t.x; v13.y = t.y; v13.z = t.z;
                VPUT(13, 0xe, v13);
            }
            v2 = vsub(v3, v2);
            VPUT(2, 0xe, v2);
            v2.w = CF(VFW(2)[3]);
            SQV(r6 + o2, 3);
            GR(4) = 0;
            float f0 = 0.0f;
            if (sec < 2) {
                f0 = FL(0, r6 + 4);
                f0 = FS(0, f0 * f0);
            }
            const u32 np = LB(r6 + 3);
            SR64(2, np);
            u32 r3 = LW(r6 + 8);
            SR(3, r3);
            if (np) {
                c->fpr[sec < 2 ? 2 : 1].u = 0;
                u32 j = 0;
                for (;;) {
                    u32 a2 = LW(r3 + 0);
                    SR(2, a2);
                    const V4 v8p = LQV(8, a2 + 16);
                    int hit;
                    V4 d3;
                    if (sec < 2) {
                        d3 = vsub(v8p, v1);
                        VPUT(3, 0xe, d3);
                        if (sec == 1) {
                            V4 v11 = vmul(v13, d3);
                            VPUT(11, 0xe, v11);
                            const float w = dot3w(c, v11);
                            VFW(11)[3] = B_(w);
                            const V4 v4 = vmulb(v13, w);
                            VPUT(4, 0xe, v4);
                            d3 = vsub(d3, v4);
                            VPUT(3, 0xe, d3);
                        }
                        const int vr = sec ? 14 : 10;
                        const V4 sq = vmul(d3, d3);
                        VPUT(vr, 0xe, sq);
                        const float w = dot3w(c, sq);
                        VFW(vr)[3] = B_(w);
                        const float x = 0.0f + w;
                        VFW(vr)[0] = B_(x);
                        LQV(7, r3);
                        QMFC2(10, vr);
                        c->fpr[1].u = B_(x);
                        hit = FCMP(x < f0);
                        if (hit) {
                            a2 = LW(r3 + 0);
                            SR(2, a2);
                            Q = q_sqrt(x);
                            const float y11 = 0.0f + U_(Q);
                            VFW(11)[0] = B_(y11);
                            VFW(11)[1] = B_(CF(VFW(9)[1]) - y11);
                            Q = q_div(1.0f, y11);
                            const V4 t = vmulb(d3, U_(Q));
                            d3.x = t.x; d3.y = t.y; d3.z = t.z;
                            VPUT(3, 0xe, d3);
                        }
                    } else {
                        d3 = vsub(v1, v8p);
                        VPUT(3, 0xe, d3);
                        const V4 v10 = vmul(v13, d3);
                        VPUT(10, 0xe, v10);
                        const float w = dot3w(c, v10);
                        VFW(10)[3] = B_(w);
                        const float x = 0.0f + w;
                        VFW(10)[0] = B_(x);
                        LQV(7, r3);
                        QMFC2(10, 10);
                        c->fpr[0].u = B_(x);
                        hit = FCMP(0.0f < x);
                        if (hit) {
                            a2 = LW(r3 + 0);
                            SR(2, a2);
                            VFW(11)[1] = B_(0.0f + x);
                            d3 = vmulb(v13, 1.0f);
                            d3.w = v13.w * 1.0f;
                            VPUT(3, 0xf, d3);
                        }
                    }
                    if (hit) resp_tail(c, M, d3, v2, vraw(VFW(7)), v8p, a2, sec ? 15 : 13, sec < 2 ? 1 : 0);
                    const u32 npb = LB(r6 + 3);
                    j++;
                    SR(4, j);
                    const int more = j < npb;
                    SR64(2, more);
                    r3 += 16;
                    SR(3, r3);
                    if (!more) break;
                    be_at(c, inner_a[sec]);
                }
            }
            const u32 nb = LB(it + 4 + sec);
            k++;
            SR(7, k);
            const int more = k < nb;
            SR64(2, more);
            r6 += sec ? 80 : 64;
            SR(6, r6);
            if (!more) break;
            be_at(c, loop_a[sec]);
        }
    }
}

/* fn_00370fd8(a0 = obj, a1 = item): per chain group the segments' bones re-aimed at the simulated points: the
   rotation taking the previous direction to the new one (axis-angle), the world matrix W (+128) and the skinning
   matrix (the bone's +644 bank = W x the bone's +336 matrix); a debug overlay (fn_00397268) when 0x004bc4d0 is set
   (then the original runs) */
static void n_00370fd8(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    if (LW(0x004bc4d0u) != 0) { FMODE_GUEST(fn_00370fd8(c)); return; }
    const u32 sp = (u32)GR(29) - 320;
    SR(29, sp);
    const u32 o = (u32)GR(4), it = (u32)GR(5);
    SD(sp + 288, GR(30));
    GR(30) = GR(4);
    for (int i = 0; i < 8; i++) SD(sp + 224 + 8 * i, GR(16 + i));
    SD(sp + 296, GR(31));
    SW(sp + 312, c->fpr[21].u);
    SW(sp + 304, c->fpr[20].u);
    SW(sp + 208, it);
    u32 n = LB(it + 0);
    SR64(2, n);
    SW(sp + 212, 0);
    u32 r19 = LW(it + 8);
    SR(19, r19);
    if (n) {
        for (;;) {
            /* L_00371028 */
            u32 r16 = LW(r19 + 4);
            SR(16, r16);
            const u32 base = LW(o + 8);
            SR(4, base);
            u32 h = LH(r16 + 0);
            u32 bn = LW(base) + h * 656u;
            SR(5, bn);
            SR(2, h * 656u);
            SR(3, bn + 128);
            V4 v1 = LQV(1, bn + 128);
            V4 v25 = vmul(v1, v1);
            VPUT(25, 0xe, v25);
            V4 v2 = LQV(2, bn + 144), v3 = LQV(3, bn + 160), v4 = LQV(4, bn + 176);
            float d = dot3w(c, v25);
            VFW(6)[3] = B_(d);
            Q = q_rsqrt1(d);
            V4 v22 = vmulb(v1, U_(Q));
            VPUT(22, 0xf, v22);
            u32 ns = LB(r19 + 3);
            GR(20) = 1;
            SR64(2, 1u < ns);
            u32 r3 = LW(sp + 208);
            SR(3, r3);
            if (1u < ns) {
                c->fpr[20].u = 0x3f800000u;
                GR(23) = 1;
                GR(1) = 0x3cf5c28full;
                c->fpr[21].u = 0x3cf5c28fu;
                GR(18) = 255;
                SR(22, sp + 144);
                GR(21) = 200;
                u32 j = 1;
                for (;;) {
                    /* L_003710c0 */ ITC(9);
                    SR64(3, 0x4c0000u);
                    SR(2, LW(0x004bc4d0u));
                    const u32 r17 = r16 + 80;
                    SR(17, r17);
                    h = LH(r16 + 0);
                    SR64(3, h);
                    SR(2, h << 2);
                    if (h != 0xffff) {
                        const u32 b4 = LW(o + 8);
                        SR(4, b4);
                        const u32 r6 = LW(r16 + 8);
                        SR(6, r6);
                        const u32 r5 = LW(b4) + h * 656u;
                        SR(5, r5);
                        SR(2, h * 656u);
                        const u32 w = r5 + 128;
                        SR(4, w);
                        SR(3, r5 + 336);
                        const u32 sk = LW(r5 + 644);
                        SR(2, sk);
                        v25 = LQV(25, r16 + 16);
                        const V4 v26 = LQV(26, r6 + 16);
                        V4 v28 = LQV(28, r6 + 48);
                        V4 v23 = vsub(v26, v25);
                        VPUT(23, 0xf, v23);
                        v25 = vmul(v23, v23);
                        VPUT(25, 0xe, v25);
                        const V4 b5 = LQV(5, r5 + 336);
                        float w17 = dot3w(c, v25);
                        VFW(17)[3] = B_(w17);
                        const V4 b6 = LQV(6, r5 + 352), b7 = LQV(7, r5 + 368), b8 = LQV(8, r5 + 384);
                        Q = q_sqrt(w17);
                        {
                            const V4 t = vmulb(v28, CF(VFW(31)[0]));
                            v28.x = t.x; v28.y = t.y; v28.z = t.z;
                            VPUT(28, 0xe, v28);
                        }
                        float x17 = 0.0f + U_(Q);
                        VFW(17)[0] = B_(x17);
                        V4 v12 = { 0.0f * 1.0f, 0.0f * 1.0f, 0.0f * 1.0f, 1.0f * 1.0f };
                        VPUT(12, 0xf, v12);
                        VFW(11)[3] = B_(1.0f * 0.0f);
                        VFW(10)[3] = B_(1.0f * 0.0f);
                        Q = q_div(1.0f, x17);
                        v23 = vmulb(v23, U_(Q));
                        VPUT(23, 0xf, v23);
                        VFW(9)[3] = B_(1.0f * 0.0f);
                        VFW(17)[0] = v_mini(VFW(17)[0], VFW(28)[1]);
                        VFW(17)[0] = v_max(VFW(17)[0], VFW(28)[0]);
                        x17 = CF(VFW(17)[0]);
                        V4 a;
                        a.x = v23.y * v22.z; a.y = v23.z * v22.x; a.z = v23.x * v22.y;
                        APUT(0xe, a);
                        V4 v24;
                        v24.x = a.x - v22.y * v23.z; v24.y = a.y - v22.z * v23.x; v24.z = a.z - v22.x * v23.y;
                        VPUT(24, 0xe, v24);
                        v24.w = CF(VFW(24)[3]);
                        const V4 u26 = vmul(v22, v23);
                        VPUT(26, 0xe, u26);
                        Q = q_div(x17, v28.z);
                        v25 = vmul(v24, v24);
                        VPUT(25, 0xe, v25);
                        const float w18 = dot3w(c, u26);
                        VFW(18)[3] = B_(w18);
                        const float w25 = dot3w(c, v25);
                        VFW(25)[3] = B_(w25);
                        const float w19 = w18 * w18;
                        VFW(19)[3] = B_(w19);
                        V4 v29;
                        v29.x = 0.0f + U_(Q);
                        VFW(29)[0] = B_(v29.x);
                        Q = q_rsqrt1(w25);
                        VFW(29)[3] = B_(1.0f * 1.0f);
                        VFW(29)[1] = B_(0.0f + 1.0f);
                        VFW(29)[2] = B_(0.0f + 1.0f);
                        const float w19b = 1.0f - w19;
                        VFW(19)[3] = B_(w19b);
                        v24 = vmulb(v24, U_(Q));
                        VPUT(24, 0xf, v24);
                        Q = q_sqrt(w19b);
                        V4 v9 = vmulb(v24, v24.x), v10 = vmulb(v24, v24.y), v11 = vmulb(v24, v24.z);
                        const float w20 = 1.0f - w18;
                        VFW(20)[3] = B_(w20);
                        const float x19 = 0.0f + U_(Q);
                        VFW(19)[0] = B_(x19);
                        v9 = vmulb(v9, w20); v10 = vmulb(v10, w20); v11 = vmulb(v11, w20);
                        const V4 u25 = vmulb(v24, x19);
                        VPUT(25, 0xe, u25);
                        v9.x = v9.x + w18; v10.y = v10.y + w18; v11.z = v11.z + w18;
                        v9.y = v9.y - u25.z; v9.z = v9.z + u25.y;
                        v10.z = v10.z - u25.x; v10.x = v10.x + u25.z;
                        v11.x = v11.x - u25.y; v11.y = v11.y + u25.x;
                        v9.w = 0.0f; v10.w = 0.0f; v11.w = 0.0f;
                        v9.w = CF(VFW(9)[3]); v10.w = CF(VFW(10)[3]); v11.w = CF(VFW(11)[3]);
                        /* rows of W rotated: vfN = R x vfN (+ (0,0,0,1) x w) */
                        a = vmaddb(vmaddb(vmulb(v9, v1.x), v10, v1.y), v11, v1.z);
                        v1 = vmaddb(a, v12, v1.w);
                        VPUT(1, 0xf, v1);
                        a = vmaddb(vmaddb(vmulb(v9, v2.x), v10, v2.y), v11, v2.z);
                        v2 = vmaddb(a, v12, v2.w);
                        VPUT(2, 0xf, v2);
                        v29.x = CF(VFW(29)[0]);
                        {
                            const V4 t = vmulb(v1, v29.x);
                            v29.x = t.x; v29.y = t.y; v29.z = t.z;
                        }
                        v29.w = 1.0f * 0.0f;
                        VPUT(29, 0xf, v29);
                        a = vmaddb(vmaddb(vmulb(v9, v3.x), v10, v3.y), v11, v3.z);
                        v3 = vmaddb(a, v12, v3.w);
                        VPUT(3, 0xf, v3);
                        V4 v17 = vmulb(v1, x17);
                        VPUT(17, 0xe, v17);
                        VPUT(9, 0xf, v9); VPUT(10, 0xf, v10); VPUT(11, 0xf, v11);
                        SQV(w + 0, 29);
                        SQV(w + 16, 2);
                        SQV(w + 32, 3);
                        SQV(w + 48, 4);
                        /* the skinning matrix: (vf29, vf2, vf3, vf4) x the bone's +336 rows */
                        a = vmaddb(vmaddb(vmulb(v29, b5.x), v2, b5.y), v3, b5.z);
                        v9 = vmaddb(a, v4, b5.w);
                        v17 = vmulb(v17, CF(VFW(31)[1]));
                        VPUT(17, 0xe, v17);
                        a = vmaddb(vmaddb(vmulb(v29, b6.x), v2, b6.y), v3, b6.z);
                        v10 = vmaddb(a, v4, b6.w);
                        a = vmaddb(vmaddb(vmulb(v29, b7.x), v2, b7.y), v3, b7.z);
                        v11 = vmaddb(a, v4, b7.w);
                        a = vmaddb(vmaddb(vmulb(v29, b8.x), v2, b8.y), v3, b8.z);
                        APUT(0xf, a);
                        v12 = vmaddb(a, v4, b8.w);
                        VPUT(9, 0xf, v9); VPUT(10, 0xf, v10); VPUT(11, 0xf, v11); VPUT(12, 0xf, v12);
                        {
                            const V4 t = vadd(v4, v17);
                            v4.x = t.x; v4.y = t.y; v4.z = t.z;
                            VPUT(4, 0xe, v4);
                        }
                        SQV(sk + 0, 9);
                        SQV(sk + 16, 10);
                        SQV(sk + 32, 11);
                        SQV(sk + 48, 12);
                        v22 = vmulb(v23, 1.0f);
                        VPUT(22, 0xf, v22);
                    }
                    /* L_0037141c */
                    ns = LB(r19 + 3);
                    j++;
                    SR(20, j);
                    const int more = j < ns;
                    SR64(2, more);
                    r16 = r17;
                    SR(16, r16);
                    if (!more) break;
                    be_at(c, 0x003710c0u);
                }
                r3 = LW(sp + 208);
                SR(3, r3);
            }
            /* L_00371434 */
            r19 += 64;
            SR(19, r19);
            n = LB(r3 + 0);
            u32 cnt = LW(sp + 212) + 1;
            SR(3, cnt);
            const int more = cnt < n;
            SR64(2, more);
            SW(sp + 212, cnt);
            if (!more) break;
            be_at(c, 0x00371028u);
        }
    }
    for (int i = 0; i < 8; i++) GR(16 + i) = LD(sp + 224 + 8 * i);
    GR(30) = LD(sp + 288);
    GR(31) = LD(sp + 296);
    c->fpr[21].u = LW(sp + 312);
    c->fpr[20].u = LW(sp + 304);
    SR(29, sp + 320);
}

#ifndef HLE_VITA
static u64 ln_sum[8], ln_calls[8];
static void ln_begin(void) { if (ln_on < 0) return; ln_gen++; ln_n = 0; }
static void ln_end(int k) { ln_sum[k] += ln_n; ln_calls[k]++; }
#define LNB() do { if (ln_on) ln_begin(); } while (0)
#define LNE(k) do { if (ln_on) ln_end(k); } while (0)
#else
#define LNB() do { } while (0)
#define LNE(k) do { } while (0)
#endif
/* fn_00370bc8(a0, item): fn_0036f440, fn_0036fd38, then (tail call) fn_00370670 */
static void n_00370bc8(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 sp = (u32)GR(29) - 32;
    SR(29, sp);
    SD(sp + 0, GR(16));
    GR(16) = GR(4);
    SD(sp + 8, GR(17));
    SD(sp + 16, GR(31));
    GR(17) = GR(5);
    c->r[31].d[0] = 0x00370be4ull;
    if (nf_fam) NFL(ff12_nfast_0036f440, ff12_g9 & 8)(c);
    else if (fm & 2) { st_calls[2]++; LNB(); n_0036f440(c); LNE(0); } else FMODE_GUEST(fn_0036f440(c));
    GR(4) = GR(16);
    GR(5) = GR(17);
    c->r[31].d[0] = 0x00370bf0ull;
    if (nf_fam) NFL(ff12_nfast_0036fd38, ff12_g9 & 8)(c);
    else if (fm & 4) { st_calls[3]++; LNB(); n_0036fd38(c); LNE(1); } else FMODE_GUEST(fn_0036fd38(c));
    GR(4) = GR(16);
    GR(5) = GR(17);
    GR(17) = LD(sp + 8);
    GR(16) = LD(sp + 0);
    GR(31) = LD(sp + 16);
    SR(29, sp + 32);
    if (nf_fam & 1) NFL(ff12_nfast_00370670, ff12_g9 & 8)(c);
    else if (fm & 8) { st_calls[4]++; LNB(); n_00370670(c); LNE(2); } else FMODE_GUEST(fn_00370670(c));
}

static inline void w_00370fd8(R5900Ctx *c, u32 ra)
{
    c->r[31].d[0] = sx(ra);
    if (nf_fam && NFL(ff12_nfast_00370fd8, ff12_g9 & 8)(c)) return;
    if (fm & 16) { st_calls[5]++; LNB(); n_00370fd8(c); LNE(3); } else FMODE_GUEST(fn_00370fd8(c));
}


/* --nfam bit 9 (512): prefetch (cache hints only: exact). The family's data of an object was last touched a frame
   ago (cold); the bones were just written by the bone loop (hot). Per item: its arrays (groups, look-ats, pendulums,
   links, colliders) one item ahead, the groups' segments / springs / histories at the item's start. */
#define PF(a) __builtin_prefetch(M + ((u32)(a) & AM))
static volatile u32 pf_sink;
static int pf_touch;                                 /* --nfam bit 10 (1024): probe - the lines read (stalls here), not prefetched */
static inline void pf_range(uint8_t *restrict M, u32 a, u32 n)
{
    if (!a || n > 4096) return;
    if (pf_touch) { u32 t = 0; for (u32 x = a & ~31u; x < a + n; x += 32) t += LW(x); pf_sink += t; return; }
    for (u32 x = a & ~31u; x < a + n; x += 32) PF(x);
}
static void pf_item1(uint8_t *restrict M, u32 it)
{
    if (!LB(it + 2)) return;
    pf_range(M, LW(it + 8), LB(it + 0) * 64u);
    pf_range(M, LW(it + 36), LB(it + 40) * 64u);
    pf_range(M, LW(it + 28), LB(it + 7) * 96u);
    pf_range(M, LW(it + 12), LB(it + 3) * 32u);
    pf_range(M, LW(it + 16), LB(it + 4) * 64u);
    pf_range(M, LW(it + 20), LB(it + 5) * 80u);
    pf_range(M, LW(it + 24), LB(it + 6) * 80u);
}
static void pf_item2(uint8_t *restrict M, u32 it)
{
    if (!LB(it + 2)) return;
    const u32 n = LB(it + 0);
    u32 g = LW(it + 8);
    for (u32 k = 0; k < n && k < 16; k++, g += 64) {
        pf_range(M, LW(g + 4), LB(g + 3) * 80u);
        pf_range(M, LW(g + 44), ((u32)(LD(g + 32) >> 40) & 0x7fu) * 80u);
        const u32 nh = LB(g + 36) * 16u + 32u;
        pf_range(M, LW(g + 32), nh);
        pf_range(M, LW(g + 40), nh);
    }
}
/* fn_00371c50(a0 = obj, a1 = flags, a2, a3): the object's timers, then per item (48 bytes) the chain functions */
static void n_00371c50(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 sp = (u32)GR(29) - 64;
    SR(29, sp);
    SD(sp + 8, GR(17));
    const u32 o = (u32)GR(4);
    GR(17) = GR(4);
    SD(sp + 24, GR(19));
    GR(19) = GR(7);
    SD(sp + 32, GR(20));
    GR(20) = GR(6);
    SD(sp + 48, GR(22));
    SD(sp + 0, GR(16));
    SD(sp + 16, GR(18));
    SD(sp + 40, GR(21));
    SD(sp + 56, GR(31));
    const u32 b5 = LB(o + 5);
    SR64(2, b5);
    GR(22) = GR(5) & 0xffffull;
    if (b5) {
        const u32 p = LW(o + 12);
        SR(2, p);
        const u32 q = LW(p + 0);
        SR(3, q);
        GR(16) = LD(sp + 0);
        if (q == 0) goto out2;
    }
    {
        SR(2, o + 16);
        const u32 f0w = LW(o + 28);
        c->fpr[0].u = f0w;
        LQW(o + 16, VFW(31));
        Q = vu0_div(0x3F800000u, VFW(31)[0]);
        SR(10, f0w);
        VFW(27)[0] = f0w; VFW(27)[1] = (u32)((s32)f0w >> 31);
        VFW(27)[2] = (u32)c->r[10].d[1]; VFW(27)[3] = (u32)(c->r[10].d[1] >> 32);
        VFW(31)[1] = B_(0.0f + CF(Q));               /* VF31.y = VF00.y + Q */
    }
    {
        const u32 b62 = LB(o + 62);
        SR64(3, b62);
        GR(4) = 0x580000ull;
        if (!b62) goto L_00371df4;
    }
    {
        const float K = U_(0x40c90fcfu);
        float f1 = CF(LW(o + 48)), f0 = CF(LW(o + 52));
        c->fpr[1].u = LW(o + 48);
        GR(1) = 0x40c90fcfull;
        c->fpr[2].u = 0x40c90fcfu;
        f0 = f1 + f0;
        c->fpr[0].u = B_(f0);
        int C = K <= f0;
        SW(o + 48, B_(f0));
        if (C) {
            f0 = f0 - K;
            c->fpr[0].u = B_(f0);
            u64 d = LD(o + 56) | (1ull << 57);
            SR64(2, d);
            SR64(3, 1ull << 57);
            SD(o + 56, d);
            SW(o + 48, B_(f0));
        }
        if (C) c->fcr31 |= FCR31_C; else c->fcr31 &= ~FCR31_C;
        const u64 r4 = LD(o + 56);
        SR64(4, r4);
        SR64(2, r4 & (1ull << 57));
        if (!(r4 & (1ull << 57))) { GR(4) = 0x580000ull; goto L_00371df4; }
        SR64(2, r4 & ~(1ull << 57));
        c->fpr[0].u = 0;
        const u32 p = LW(o + 44);
        SR(3, p);
        SD(o + 56, r4 & ~(1ull << 57));
        c->fpr[2].u = 0;
        float f2 = 0.0f;
        u32 w = LW(p + 16);
        c->fpr[0].u = w;
        C = CF(w) == 0.0f;
        if (!C) {
            SR(2, w);
            f2 = rnd_term(c, CF(w), w);
            c->fpr[2].u = B_(f2);
        }
        w = LW(p + 12);
        f0 = CF(w) + f2;
        c->fpr[1].u = 0;
        c->fpr[0].u = B_(f0);
        SW(o + 52, B_(f0));
        w = LW(p + 8);
        c->fpr[0].u = w;
        C = CF(w) == 0.0f;
        float f1b = 0.0f;
        if (!C) {
            SR(2, w);
            f1b = rnd_term(c, CF(w), w);
            c->fpr[1].u = B_(f1b);
        }
        w = LW(p + 4);
        f0 = CF(w) + f1b;
        c->fpr[0].u = B_(f0);
        SW(o + 56, B_(f0));
        GR(4) = 0x580000ull;
        if (C) c->fcr31 |= FCR31_C; else c->fcr31 &= ~FCR31_C;
    }
L_00371df4:;
    {
        const u32 G = 0x0057d5f0u;
        SR(5, G);
        const u32 g16 = LB(G + 16);
        SR64(2, g16);
        if (!g16) { SR64(2, LB(o + 4)); goto L_00371f30; }
        const float K = U_(0x40c90fcfu);
        c->fpr[1].u = LW(o + 32);
        float f0 = CF(LW(o + 32)) + CF(LW(o + 36));
        GR(1) = 0x40c90fcfull;
        c->fpr[2].u = 0x40c90fcfu;
        c->fpr[0].u = B_(f0);
        int C = K <= f0;
        SW(o + 32, B_(f0));
        if (C) {
            f0 = f0 - K;
            c->fpr[0].u = B_(f0);
            u64 d = LD(o + 56) | (1ull << 56);
            SR64(2, d);
            SR64(3, 1ull << 56);
            SD(o + 56, d);
            SW(o + 32, B_(f0));
        }
        if (C) c->fcr31 |= FCR31_C; else c->fcr31 &= ~FCR31_C;
        const u64 r3 = LD(o + 56);
        SR64(3, r3);
        SR64(2, r3 & (1ull << 56));
        if (!(r3 & (1ull << 56))) { SR64(2, LB(o + 4)); goto L_00371f30; }
        SR64(2, r3 & ~(1ull << 56));
        c->fpr[0].u = 0;
        SD(o + 56, r3 & ~(1ull << 56));
        c->fpr[2].u = 0;
        float f2 = 0.0f;
        u32 w = LW(G + 28);
        c->fpr[0].u = w;
        C = CF(w) == 0.0f;
        SR(2, G);
        if (!C) {
            SR(2, w);
            f2 = rnd_term(c, CF(w), w);
            c->fpr[2].u = B_(f2);
            SR(2, G);                                /* (the low half; its upper half is VF20's) */
        }
        c->fpr[1].u = 0;
        w = LW(G + 24);
        f0 = CF(w) + f2;
        c->fpr[0].u = B_(f0);
        SW(o + 36, B_(f0));
        w = LW(G + 4);
        c->fpr[0].u = w;
        C = CF(w) == 0.0f;
        float f1 = 0.0f;
        if (!C) {
            SR(2, w);
            f1 = rnd_term(c, CF(w), w);
            c->fpr[1].u = B_(f1);
        }
        w = LW(G + 0);
        f0 = CF(w) + f1;
        c->fpr[0].u = B_(f0);
        SW(o + 40, B_(f0));
        SR64(2, LB(o + 4));
        if (C) c->fcr31 |= FCR31_C; else c->fcr31 &= ~FCR31_C;
    }
L_00371f30:;
    GR(18) = 0;
    {
        u32 it = LW(o + 0);
        SR(16, it);
        if (GR(2) == 0) goto out1;
        GR(21) = 0x4c0000ull;
        u32 r4 = LW(it + 40);
        u32 n = 0;
        const int pf = fm & (512 | 1024);
        pf_touch = (fm & 1024) != 0;
        if (pf) {                                    /* (the items array was prefetched by the pre-bone dispatcher) */
            const u32 ni = LB(o + 4);
            for (u32 i = 0; i < ni && i < 32; i++) pf_item1(M, it + 48 * i);
        }
        for (;;) {
            st_calls[1]++;
            if (pf) { pf_item2(M, it); if (n + 1 < LB(o + 4)) pf_item2(M, it + 48); }
            GR(3) = 0xffffffffffff0fffull;
            const u32 b2 = LB(it + 2);
            SR64(5, b2);
            const u32 r2 = (r4 >> 4) & 0x1000u;
            r4 = (r4 & 0xffff0fffu) | r2;
            SR(4, r4);
            SR64(2, (u64)r2);
            SW(it + 40, r4);
            u32 r3;
            if (b2 == 0) goto L_00372058;
            {
                const u32 b7 = LB(o + 7);
                const u32 gw = LW(0x4c0000u - 15140u);
                SR(2, gw);
                if (b7 != 0 && gw == 0) {
                    GR(4) = GR(17);
                    GR(5) = GR(16);
                    gcall(c, fn_00370c10, 0x00371f88u);
                    r3 = LW(it + 40);
                    SR(3, r3);
                } else {
                    if (b7 != 0) GR(4) = GR(17);
                    if (GR(22) == 0) {
                        GR(4) = GR(17);
                        GR(5) = GR(16);
                        c->r[31].d[0] = 0x00371fa4ull;
                        n_00370bc8(c);
                    }
                    r3 = LW(it + 40);
                    SR(3, r3);
                }
            }
            SR64(2, 1);
            if ((r3 & 0xf00u) == 0) {
                const u32 r2b = r3 & 0x10000u;
                SR64(2, r2b);
                GR(4) = GR(17);
                if (r2b) { GR(5) = GR(16); w_00370fd8(c, 0x00372058u); }
                goto L_00372058;
            }
            {
                const u64 a2 = GR(20);
                u32 f12w = LW(it + 32);
                c->fpr[12].u = f12w;
                int call = 1; u64 r4v = 0;
                if (a2 == 1) r4v = 2;
                else if (a2 == 0) r4v = 0;
                else { SR64(2, 2); if (a2 == 2) r4v = 1; else call = 0; }
                if (call) {
                    GR(4) = r4v;
                    GR(5) = GR(19);
                    gcall(c, fn_00376fa8, 0x00371ff4u);
                    c->fpr[12].u = c->fpr[0].u;
                }
                const float f12 = CF(c->fpr[12].u);
                c->fpr[0].u = 0;
                if (f12 <= 0.0f) { c->fcr31 |= FCR31_C; it += 48; SR(16, it); goto L_0037205c; }
                GR(1) = 0x3f800000ull;
                c->fpr[0].u = 0x3f800000u;
                GR(4) = GR(17);
                GR(5) = GR(16);
                if (1.0f <= f12) {
                    c->fcr31 |= FCR31_C;
                    w_00370fd8(c, 0x00372038u);
                } else {
                    c->fcr31 &= ~FCR31_C;
                    gcall(c, fn_00371488, 0x00372024u);
                }
                it = (u32)GR(16) + 48;
                SR(16, it);
                goto L_0037205c;
            }
L_00372058:;
            it = (u32)GR(16) + 48;
            SR(16, it);
L_0037205c:;
            {
                const u32 cnt = LB(o + 4);
                n++;
                SR(18, n);
                const int more = n < cnt;
                SR64(2, (u64)more);
                if (!more) break;
                r4 = LW(it + 40);
                SR(4, r4);
                be_at(c, 0x00371f48u);
            }
        }
    }
out1:
    GR(16) = LD(sp + 0);
out2:
    GR(17) = LD(sp + 8);
    GR(18) = LD(sp + 16);
    GR(19) = LD(sp + 24);
    GR(20) = LD(sp + 32);
    GR(21) = LD(sp + 40);
    GR(22) = LD(sp + 48);
    GR(31) = LD(sp + 56);
    SR(29, sp + 64);
}



/* ---- small pre-bone components: the bones' constraint matrices M (+560) */
/* vf6..8 = (vf2, vf3, vf4, w) x the three rows at src (the w term: VF00 (wrow 0) or VF05 (wrow 1)), stored to M rows
   0..2; ACC from the last product */
static inline void m3_rows(R5900Ctx *c, uint8_t *restrict M, u32 m, u32 src, int wrow)
{
    const V4 v2 = LQV(2, m), v3 = LQV(3, m + 16), v4 = LQV(4, m + 32);
    V4 v5 = { 0.0f, 0.0f, 0.0f, 1.0f };
    if (wrow) v5 = LQV(5, m + 48);
    V4 r[3];
    for (int k = 0; k < 3; k++) r[k] = LQV(6 + k, src + 16 * k);
    for (int k = 0; k < 3; k++) {
        V4 a = vmaddb(vmaddb(vmulb(v2, r[k].x), v3, r[k].y), v4, r[k].z);
        if (k == 2) APUT(0xf, a);
        r[k] = vmaddb(a, v5, r[k].w);
        VPUT(6 + k, 0xf, r[k]);
    }
    SQV(m, 6); SQV(m + 16, 7); SQV(m + 32, 8);
}
static const u32 v0_w[4] = { 0, 0, 0, 0x3f800000u };
/* fn_003789e0(a0): per entry (96 bytes, count [a0+4] byte) M = M x the entry's rows (+32); M row 3 = (0,0,0,1) */
static void n_003789e0(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 o = (u32)GR(4);
    GR(8) = GR(4);
    GR(9) = 0;
    u32 n = LB(o + 4);
    SR64(2, n);
    u32 r7 = LW(o + 0);
    SR(7, r7);
    if (!n) return;
    for (u32 k = 0;;) {
        const u32 idx = LW(r7);
        SR(4, idx);
        SR(6, r7 + 32);
        const u32 b5 = LW(o + 12);
        SR(5, b5);
        SR(2, idx * 656u);
        const u32 m = LW(b5) + idx * 656u + 560u;
        SR(3, m);
        m3_rows(c, M, m, r7 + 32, 0);
        SQW(m + 48, v0_w);
        n = LB(o + 4);
        k++;
        SR(9, k);
        const int more = k < n;
        SR64(2, more);
        r7 += 96;
        SR(7, r7);
        if (!more) break;
        be_at(c, 0x003789f8u);
    }
}
/* fn_0037a550(a0): the same with 80-byte entries (+16), the count a word at [a0+4] */
static void n_0037a550(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 o = (u32)GR(4);
    GR(8) = GR(4);
    GR(9) = 0;
    u32 n = LW(o + 4);
    SR(2, n);
    u32 r7 = LW(o + 0);
    SR(7, r7);
    if (!n) return;
    for (u32 k = 0;;) {
        const u32 idx = LW(r7);
        SR(4, idx);
        SR(6, r7 + 16);
        const u32 b5 = LW(o + 12);
        SR(5, b5);
        SR(2, idx * 656u);
        const u32 m = LW(b5) + idx * 656u + 560u;
        SR(3, m);
        m3_rows(c, M, m, r7 + 16, 0);
        SQW(m + 48, v0_w);
        n = LW(o + 4);
        k++;
        SR(9, k);
        const int more = (u64)sx(k) < (u64)sx(n);
        SR64(2, more);
        r7 += 80;
        SR(7, r7);
        if (!more) break;
        be_at(c, 0x0037a568u);
    }
}
/* fn_0037bfc0(a0): three entries (64 bytes from +32; bone index at +60): M rows 0..2 = M (4 rows) x the entry's rows */
static void n_0037bfc0(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 o = (u32)GR(4);
    GR(7) = GR(4);
    u32 r6 = o + 32;
    SR(6, r6);
    for (u32 k = 0;;) {
        const u32 idx = LW(r6 + 60);
        SR(4, idx);
        const u32 b5 = LW(o + 4);
        SR(5, b5);
        SR(2, idx * 656u);
        const u32 m = LW(b5) + idx * 656u + 560u;
        SR(3, m);
        m3_rows(c, M, m, r6, 1);
        k++;
        SR(8, k);
        const int more = k < 3u;
        SR64(2, more);
        r6 += 64;
        SR(6, r6);
        if (!more) break;
        be_at(c, 0x0037bfd0u);
    }
}
/* fn_00379e70(a0): two bones' M rows 0..2 copied from a0+80 (indices [a0+128], [a0+132]; 0xffff: none) */
static void n_00379e70(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 o = (u32)GR(4);
    GR(5) = GR(4);
    GR(7) = 0xffff;
    const u32 i0 = LW(o + 128);
    SR(3, i0);
    SR(6, o + 80);
    SR(2, i0 << 2);
    if (i0 != 0xffff) {
        const u32 b4 = LW(o + 8);
        SR(4, b4);
        SR(2, i0 * 656u);
        const u32 m = LW(b4) + i0 * 656u + 560u;
        SR(3, m);
        LQV(6, o + 80); LQV(7, o + 96); LQV(8, o + 112);
        SQV(m, 6); SQV(m + 16, 7); SQV(m + 32, 8);
    }
    const u32 i1 = LW(o + 132);
    SR(6, i1);
    SR(2, (i1 << 2) + i1);
    if (i1 != 0xffff) {
        const u32 b4 = LW(o + 8);
        SR(4, b4);
        SR(5, o + 80);
        SR(3, i1 * 656u);
        const u32 m = LW(b4) + i1 * 656u + 560u;
        SR(2, m);
        LQV(6, o + 80); LQV(7, o + 96); LQV(8, o + 112);
        SQV(m, 6); SQV(m + 16, 7); SQV(m + 32, 8);
    }
}
/* fn_00372ca8(a0): the identity into M of the bones listed at [a0+136] (count [a0+140]) */
static void n_00372ca8(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 o = (u32)GR(4);
    GR(6) = GR(4);
    static const u32 e1[4] = { 0, 0, 0x3f800000u, 0 }, e2[4] = { 0, 0x3f800000u, 0, 0 }, e3[4] = { 0x3f800000u, 0, 0, 0 };
    memcpy(VFW(1), e1, 16); memcpy(VFW(2), e2, 16); memcpy(VFW(3), e3, 16);
    u32 n = LW(o + 140);
    SR(2, n);
    GR(7) = 0;
    u32 r5 = LW(o + 136);
    SR(5, r5);
    if (!n) return;
    for (u32 k = 0;;) {
        const u32 idx = LW(r5);
        SR(4, idx);
        const u32 b = LW(o + 120);
        SR(2, idx * 656u);
        const u32 m = b + idx * 656u + 560u;
        SR(3, m);
        SQW(m, e3); SQW(m + 16, e2); SQW(m + 32, e1); SQW(m + 48, v0_w);
        n = LW(o + 140);
        k++;
        SR(7, k);
        const int more = (u64)sx(k) < (u64)sx(n);
        SR64(2, more);
        r5 += 4;
        SR(5, r5);
        if (!more) break;
        be_at(c, 0x00372cc8u);
    }
}
/* ------------------------------------------------------------------ the pre-bone family fn_00373dc8 (--nfam bit 5) */
void fn_00374770(R5900Ctx *c); void fn_00372ca8(R5900Ctx *c); void fn_00384c80(R5900Ctx *c); void fn_003775e8(R5900Ctx *c);
void fn_00378b58(R5900Ctx *c); void fn_0036e1b8(R5900Ctx *c); void fn_00377ba8(R5900Ctx *c); void fn_003795f0(R5900Ctx *c);
void fn_0036d9f8(R5900Ctx *c); void fn_0037a1a0(R5900Ctx *c); void fn_0037bab0(R5900Ctx *c); void fn_0037a6c0(R5900Ctx *c);
void fn_0037b1b0(R5900Ctx *c); void fn_0037b780(R5900Ctx *c); void fn_0037b8b8(R5900Ctx *c); void fn_00379110(R5900Ctx *c);
void fn_00377280(R5900Ctx *c); void fn_00377060(R5900Ctx *c); void fn_00376960(R5900Ctx *c); void fn_0037b968(R5900Ctx *c);
void fn_0036db20(R5900Ctx *c); void fn_00377808(R5900Ctx *c); void fn_003789e0(R5900Ctx *c); void fn_00379e70(R5900Ctx *c);
void fn_0037a550(R5900Ctx *c); void fn_0037bfc0(R5900Ctx *c); void fn_00378f50(R5900Ctx *c); void fn_0036e3f0(R5900Ctx *c);
void fn_0037af70(R5900Ctx *c); void fn_0037b390(R5900Ctx *c); void fn_00377178(R5900Ctx *c); void fn_00377490(R5900Ctx *c);
void fn_00376dd8(R5900Ctx *c); void fn_00379288(R5900Ctx *c); void fn_00371a90(R5900Ctx *c);
enum { KW8, KH, KB, KDM, KD4, KW20 };              /* the component tests */
typedef struct { uint8_t off, kind, toff, next; u64 mask; void (*fn)(R5900Ctx *); u32 ra; void (*nat)(R5900Ctx *); } PreEnt;
/* one "if (component && test) call" step; returns the next component (r4) */
static u32 pre_step(R5900Ctx *c, uint8_t *restrict M, u32 o, u32 r4, const PreEnt *e)
{
    int go = 0;
    if (r4) {
        switch (e->kind) {
        case KW8: { const u32 v = LW(r4 + e->toff); SR(2, v); go = v != 0; break; }
        case KH: { const u32 v = LH(r4 + e->toff); SR64(2, v); go = v != 0; break; }
        case KB: { const u32 v = LB(r4 + e->toff); SR64(2, v); go = v != 0; break; }
        case KDM: { const u64 v = LD(r4 + e->toff) & e->mask; SR64(3, e->mask); SR64(2, v); go = v != 0; break; }
        case KD4: { const u64 v = LD(r4 + e->toff) & 4u; SR64(2, v); go = v != 0; break; }
        case KW20: { const u64 v = sx(LW(r4 + e->toff)) & 0x100u; SR64(2, v); go = v != 0; break; }
        }
    }
    if (go) {
        if (e->fn == fn_00377ba8) GR(5) = 0;
        if (e->nat && (fm & 128)) { c->r[31].d[0] = e->ra; e->nat(c); }
        else gcall(c, e->fn, e->ra);
    }
    r4 = LW(o + e->next);
    SR(4, r4);
    return r4;
}
static const PreEnt pre_a[] = {
    { 40, KW8, 8, 32, 0, fn_003775e8, 0x00373e88u }, { 32, KH, 166, 4, 0, fn_00378b58, 0x00373ea8u },
    { 4, KDM, 48, 8, 1ull << 42, fn_0036e1b8, 0x00373ed4u }, { 8, KDM, 0, 36, 0xf000ull << 32, fn_00377ba8, 0x00373f00u },
    { 36, KB, 2, 44, 0, fn_003795f0, 0x00373f20u }, { 44, KB, 6, 52, 0, fn_0036d9f8, 0x00373f40u },
    { 52, KH, 10, 60, 0, fn_0037a1a0, 0x00373f60u }, { 60, KD4, 0, 56, 0, fn_0037bab0, 0x00373f84u },
    { 56, KB, 48, 20, 0, fn_0037a6c0, 0x00373fa4u },
};
static const PreEnt pre_b[] = {                     /* after the fn_0037b1b0 step */
    { 64, KDM, 48, 24, 1ull << 32, fn_0037b8b8, 0x0037401cu }, { 24, KB, 3, 28, 0, fn_00379110, 0x0037403cu },
    { 28, KB, 1, 48, 0, fn_00377280, 0x0037405cu }, { 48, KH, 2, 12, 0, fn_00377060, 0x0037407cu },
    { 12, KH, 10, 64, 0, fn_00376960, 0x0037409cu }, { 64, KDM, 48, 44, 1ull << 32, fn_0037b968, 0x003740c8u },
    { 44, KB, 6, 40, 0, fn_0036db20, 0x003740e8u },
};
static const PreEnt pre_c[] = {
    { 8, KDM, 0, 36, 0xf000ull << 32, fn_003789e0, 0x00374148u, n_003789e0 }, { 36, KB, 2, 52, 0, fn_00379e70, 0x00374168u, n_00379e70 },
    { 52, KH, 10, 60, 0, fn_0037a550, 0x00374188u, n_0037a550 },
};
static const PreEnt pre_d[] = {
    { 32, KH, 166, 4, 0, fn_00378f50, 0x003741f4u }, { 4, KDM, 48, 56, 1ull << 42, fn_0036e3f0, 0x00374220u },
    { 56, KB, 48, 20, 0, fn_0037af70, 0x00374240u }, { 20, KW20, 20, 48, 0, fn_0037b390, 0x00374264u },
};
static const PreEnt pre_e[] = {
    { 28, KB, 1, 12, 0, fn_00377490, 0x003742b4u }, { 12, KH, 10, 24, 0, fn_00376dd8, 0x003742d4u },
};
static void n_00371a90(R5900Ctx *c);
/* fn_00373dc8(a0 = obj): the per-character pre-bone components, each run when present and its flag says so */
static void n_00373dc8(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 sp = (u32)GR(29) - 32;
    SR(29, sp);
    const u32 o = (u32)GR(4);
    SD(sp + 0, GR(16));
    GR(16) = GR(4);
    SD(sp + 8, GR(17));
    SD(sp + 16, GR(18));
    SD(sp + 24, GR(31));
    const u32 r18 = LW(o + 112);
    SR(18, r18);
    if (o == 0) goto L2f4;
    if (fm & 512) {                                  /* prefetch: the components (their first lines) and the post family's items */
        static const uint8_t offs[] = { 4, 8, 12, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64 };
        for (unsigned i = 0; i < sizeof offs; i++) { const u32 p = LW(o + offs[i]); if (p) { PF(p); PF(p + 32); } }
        const u32 items = LW(o + 0);
        if (items) pf_range(M, LW(items), LB(items + 4) * 48u);
    }
    {
        u32 r4 = LW(o + 0);
        SR(4, r4);
        GR(17) = 0x4c0000ull;
        u32 r3;
        if (r4 == 0) r3 = LW(0x004bc4d4u);
        else {
            const u32 b6 = LB(r4 + 6);
            SR64(2, b6);
            r3 = LW(0x004bc4d4u);
            if (b6) {
                const u32 b7 = LB(r4 + 7);
                SR64(2, b7);
                c->fpr[12].u = 0;
                if (b7 == 0) c->fpr[12].u = LW(o + 88);
                const u32 b99 = LB(o + 99);
                SR64(2, b99);
                SR64(5, LH(0x004bc4d4u) | b99);
                c->r[31].d[0] = 0x00373e24ull;
                if (fm & 64) n_00371a90(c); else FMODE_GUEST(fn_00371a90(c));
                r3 = LW(0x004bc4d4u);
            }
        }
        SR(3, r3);
        const u64 v = (u64)LB(o + 99) | sx(r3);
        SR64(2, v);
        if (v != 0) { GR(16) = LD(sp + 0); goto L2f8; }
        GR(5) = 2;
        GR(6) = 1;
        GR(4) = GR(16);
        gcall(c, fn_00374770, 0x00373e48u);
        GR(4) = GR(16);
        if (fm & 128) { c->r[31].d[0] = 0x00373e50ull; n_00372ca8(c); } else gcall(c, fn_00372ca8, 0x00373e50u);
        r4 = LW(r18 + 236);
        SR(4, r4);
        if (r4) {
            c->fpr[12].u = 0;
            gcall(c, fn_00384c80, 0x00373e68u);
        }
        r4 = LW(o + 40);
        SR(4, r4);
        for (unsigned i = 0; i < sizeof pre_a / sizeof pre_a[0]; i++) r4 = pre_step(c, M, o, r4, &pre_a[i]);
        /* [20]: fn_0037b1b0, then fn_0037b780(a0, [o+8] ? [o+8] + 7 : 0) */
        {
            int go = 0;
            if (r4) { const u64 t = sx(LW(r4 + 20)) & 0x100u; SR64(2, t); go = t != 0; }
            if (go) {
                gcall(c, fn_0037b1b0, 0x00373fc8u);
                const u32 r5 = LW(o + 8);
                SR(5, r5);
                SR(4, LW(o + 20));
                if (r5 == 0) { GR(5) = 0; gcall(c, fn_0037b780, 0x00373ff0u); }
                else { SR(5, r5 + 7); gcall(c, fn_0037b780, 0x00373fdcu); }
            }
            r4 = LW(o + 64);
            SR(4, r4);
        }
        for (unsigned i = 0; i < sizeof pre_b / sizeof pre_b[0]; i++) r4 = pre_step(c, M, o, r4, &pre_b[i]);
        /* [40]: fn_00377808; then r6 = [o+92] */
        {
            int go = 0;
            if (r4) { const u32 t = LW(r4 + 8); SR(2, t); go = t != 0; }
            if (go) gcall(c, fn_00377808, 0x00374108u);
        }
        u32 r6 = LW(o + 92);
        SR(6, r6);
        SR64(2, r6 & 0x2000000u);
        GR(4) = 0x4c0000ull;
        if (!(r6 & 0x2000000u)) {
            r4 = LW(o + 8);
            SR(4, r4);
            for (unsigned i = 0; i < sizeof pre_c / sizeof pre_c[0]; i++) r4 = pre_step(c, M, o, r4, &pre_c[i]);
            {
                int go = 0;
                if (r4) { const u64 t = LD(r4 + 0) & 4u; SR64(2, t); go = t != 0; }
                if (go) { if (fm & 128) { c->r[31].d[0] = 0x003741acull; n_0037bfc0(c); } else gcall(c, fn_0037bfc0, 0x003741acu); }
            }
            r6 = LW(o + 92);
            SR(6, r6);
            GR(4) = 0x4c0000ull;
        }
        /* L_003741b4 */
        {
            const u32 r5 = LW(0x004bc4d8u);
            SR(5, r5);
            const u64 r3b = ((u64)LB(o + 98) | sx(r5)) | ((r6 >> 25) & 1u);
            SR64(3, r3b);
            GR(2) = 0x4c0000ull;
            if (r3b == 0) {
                r4 = LW(o + 32);
                SR(4, r4);
                for (unsigned i = 0; i < sizeof pre_d / sizeof pre_d[0]; i++) r4 = pre_step(c, M, o, r4, &pre_d[i]);
                GR(2) = 0x4c0000ull;
                if (r4) {
                    const u32 h = LH(r4 + 2);
                    SR64(2, h);
                    if (h) gcall(c, fn_00377178, 0x00374284u);
                    GR(2) = 0x4c0000ull;
                }
            }
        }
        /* L_00374288 */
        {
            const u32 r3c = LW(0x004bc4dcu);
            SR(3, r3c);
            if (r3c != 0) { GR(16) = LD(sp + 0); goto L2f8; }
            r4 = LW(o + 28);
            SR(4, r4);
            for (unsigned i = 0; i < sizeof pre_e / sizeof pre_e[0]; i++) r4 = pre_step(c, M, o, r4, &pre_e[i]);
            GR(16) = LD(sp + 0);
            if (r4 == 0) goto L2f8;
            const u32 b3 = LB(r4 + 3);
            SR64(2, b3);
            GR(17) = LD(sp + 8);
            if (b3 == 0) goto L2fc;
            gcall(c, fn_00379288, 0x003742f4u);
        }
    }
L2f4:
    GR(16) = LD(sp + 0);
L2f8:
    GR(17) = LD(sp + 8);
L2fc:
    GR(18) = LD(sp + 16);
    GR(31) = LD(sp + 24);
    SR(29, sp + 32);
}
/* ---- --nfcatch N (batch 3 J0; the switch is read in ff12_ncull_vu.c): fn_00370bc8's translated callers to the exact
   leaf natives. The nfam hook (fn_00374310) calls n_00370bc8 directly; two translated functions call fn_00370bc8 too:
   fn_003a6340 (a tail call; host census g9 f9000-13000: ~11.5 calls a vblank - a chain object at actor +328, its first
   item) and fn_00372388 (the post family's catch-up steps when a character fell behind: ~40 calls a run, 30 steps
   each). Their leaves ran translated (fntag g9: fn_00370bc8 1.75-2.5 ms/frame inclusive). The link wraps
   y_nat_00370bc8 (pack.toml ldflags --wrap; the fn_00370bc8 stub of the translation calls it): with --nfcatch 1 its
   body runs here as the v5 translation runs it - its frame from c's registers (c's callee-saved copies and ra
   untouched, so every callee frame gets the words the translation's would), a0 / a1 / sp written to c as the
   translation writes them - and the leaves are nfam's exact natives n_0036f440 / n_0036fd38 / n_00370670 (whatever
   --nfam is; FPU mode as the nfam hook). 2: the fast leaves instead (ff12_nfast_fam.c, as the nfam route runs them with
   --nfast bit 3: the same RAM writes, no stack frames / registers / clamps; not exact by construction). 3 (host check): every 16th call that on the side, then the translated body from the
   same state; RAM, VU0 registers, v0 / v1 / f0 / f1 and the back-edges compared. */
extern int ff12_nfcatch;
static u64 j0_n[2];                                  /* routed calls, (check) */
/* (lane G9, --g9dbg bit 0 / host FF12_G9CEN=f0:f1) the routed calls' sizes and (--g9dbg 1) their leaves' times */
extern int ff12_g9dbg;
#ifdef HLE_VITA
#include <psp2/kernel/processmgr.h>
static inline u32 g9_us(void) { return sceKernelGetProcessTimeLow(); }
#else
#include <time.h>
static inline u32 g9_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (u32)(t.tv_sec * 1000000ull + t.tv_nsec / 1000); }
#endif
static u64 g9_t[4], g9_k[16], g9_calls, g9_t2;
static void g9_census(uint8_t *restrict M, u32 o, u32 it)
{
    (void)o;
    const u32 ng = LB(it + 0);
    g9_k[0] += ng;
    for (u32 gi = 0, g = LW(it + 8); gi < ng; gi++, g += 64) {
        g9_k[1] += LB(g + 3);
        g9_k[2] += LB(g + 37) & 0x7fu;
        g9_k[3] += LB(g + 36);
    }
    g9_k[4] += LB(it + 40);
    g9_k[5] += LB(it + 7);
    g9_k[6] += LB(it + 3);
    for (u32 kind = 0; kind < 3; kind++) {
        const u32 n = LB(it + 4 + kind), stride = kind ? 80u : 64u;
        g9_k[7 + kind] += n;
        for (u32 i = 0, p = LW(it + 16 + 4 * kind); i < n; i++, p += stride) g9_k[10 + kind] += LB(p + 3);
    }
}
static void g9_report(void)
{
    static u64 last;
    if (hle_frame < last + 600) return;
    const double n = g9_calls ? (double)g9_calls : 1.0, vb = (double)(hle_frame - last);
    if (last && g9_calls)
        LOG("G9T f%llu: %llu calls (%.1f a vb); us a call: f440 %.1f fd38 %.1f 0670 %.1f all %.1f; a call: groups %.1f segs %.1f springs %.1f "
            "hist %.1f lookats %.1f pend %.1f links %.1f colliders %.1f/%.1f/%.1f points %.1f/%.1f/%.1f; second (warm) run %.1f\n",
            (unsigned long long)hle_frame, (unsigned long long)g9_calls, g9_calls / vb, g9_t[0] / n, g9_t[1] / n, g9_t[2] / n,
            g9_t[3] / n, g9_k[0] / n, g9_k[1] / n, g9_k[2] / n, g9_k[3] / n, g9_k[4] / n, g9_k[5] / n, g9_k[6] / n, g9_k[7] / n,
            g9_k[8] / n, g9_k[9] / n, g9_k[10] / n, g9_k[11] / n, g9_k[12] / n, g9_t2 / n);
    last = hle_frame;
    g9_calls = 0; g9_t2 = 0; memset(g9_t, 0, sizeof g9_t); memset(g9_k, 0, sizeof g9_k);
}
static void j0_00370bc8(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 a0 = (u32)GR(4), a1 = (u32)GR(5);
    const u32 sp = (u32)c->r[29].w[0] - 32u;
    SD(sp + 0, (u64)(int64_t)(int32_t)(u32)GR(16));
    SD(sp + 8, (u64)(int64_t)(int32_t)(u32)GR(17));
    SD(sp + 16, (u64)(int64_t)(int32_t)(u32)GR(31));
    c->r[29].w[0] = sp;
    j0_n[0]++;
    if (ff12_g9dbg & 4) { c->r[29].w[0] = sp + 32u; return; }   /* (lane G9 --g9dbg bit 2: bound, NOT exact - the call's work skipped) */
    if (ff12_g9 & 2) { pf_item1(M, a1); pf_item2(M, a1); }   /* (lane G9 --g9 bit 1, G9b: the item's arrays and its groups'
                                                      segments / springs / histories prefetched, as the nfam route's --nfam bit 9
                                                      does - cache hints only: exact) */
    FMODE_ON();
    if (ff12_nfcatch == 2 && ff12_g9dbg & 1) {      /* (lane G9 --g9dbg bit 0: the same calls, timed and counted) */
        g9_census(M, a0, a1);
        const u32 t0 = g9_us();
        NFL(ff12_nfast_0036f440, ff12_g9 & 4)(c);
        const u32 t1 = g9_us();
        c->r[4].d[0] = sx(a0); c->r[5].w[0] = a1;
        NFL(ff12_nfast_0036fd38, ff12_g9 & 4)(c);
        const u32 t2 = g9_us();
        c->r[4].w[0] = a0; c->r[5].w[0] = a1; c->r[29].w[0] = sp + 32u;
        NFL(ff12_nfast_00370670, ff12_g9 & 4)(c);
        const u32 t3 = g9_us();
        g9_t[0] += t1 - t0; g9_t[1] += t2 - t1; g9_t[2] += t3 - t2; g9_t[3] += t3 - t0; g9_calls++;
        if (ff12_g9dbg & 2) {                        /* (bit 1, measurement only, NOT exact: the leaves again on the state they
                                                        left - warm caches; the chain moves twice a frame) */
            c->r[4].d[0] = sx(a0); c->r[5].w[0] = a1; c->r[29].w[0] = sp;
            const u32 u0 = g9_us();
            NFL(ff12_nfast_0036f440, ff12_g9 & 4)(c);
            c->r[4].d[0] = sx(a0); c->r[5].w[0] = a1;
            NFL(ff12_nfast_0036fd38, ff12_g9 & 4)(c);
            c->r[4].w[0] = a0; c->r[5].w[0] = a1; c->r[29].w[0] = sp + 32u;
            NFL(ff12_nfast_00370670, ff12_g9 & 4)(c);
            g9_t2 += g9_us() - u0;
        }
        g9_report();
    } else if (ff12_nfcatch == 2) {                  /* (2: nfam's fast leaves, ff12_nfast_fam.c - the nfam route's on the Vita) */
        NFL(ff12_nfast_0036f440, ff12_g9 & 4)(c);
        c->r[4].d[0] = sx(a0); c->r[5].w[0] = a1;
        NFL(ff12_nfast_0036fd38, ff12_g9 & 4)(c);
        c->r[4].w[0] = a0; c->r[5].w[0] = a1; c->r[29].w[0] = sp + 32u;
        NFL(ff12_nfast_00370670, ff12_g9 & 4)(c);
    } else {
        n_0036f440(c);
        c->r[4].d[0] = sx(a0); c->r[5].w[0] = a1;
        n_0036fd38(c);
        c->r[4].w[0] = a0; c->r[5].w[0] = a1; c->r[29].w[0] = sp + 32u;
        n_00370670(c);
    }
    FMODE_OFF();
}
void __real_y_nat_00370bc8(R5900Ctx *c);
void __wrap_y_nat_00370bc8(R5900Ctx *c)
{
    if (!ff12_nfcatch) { __real_y_nat_00370bc8(c); return; }
#ifndef HLE_VITA
    static u64 nk;
    if (ff12_nfcatch == 3 && ++nk % 16 == 1) {      /* (every 16th call checked: a whole-RAM copy each) */
        static uint8_t *snap, *nat;
        static u64 k_[4];                            /* checked, RAM differs, registers differ, back-edges differ */
        if (!snap) { snap = malloc(HLE_RAM_SIZE); nat = malloc(HLE_RAM_SIZE); if (!snap || !nat) abort(); }
        memcpy(snap, hle_ram, HLE_RAM_SIZE);
        R5900Ctx save = *c;
        u32 bec = hle_backedge_count, wh = hle_where;
        u64 vt = hle_vtime, sb = hle_stat_backedges;
        int ii = hle_in_intr;
        hle_in_intr = 1;                             /* (no interrupt work inside the side run) */
        j0_00370bc8(c);
        const u64 be_n = (hle_stat_backedges - sb) + hle_backedge_count - bec;
        R5900Ctx cn = *c;
        memcpy(nat, hle_ram, HLE_RAM_SIZE);
        memcpy(hle_ram, snap, HLE_RAM_SIZE);
        *c = save;
        hle_backedge_count = bec; hle_where = wh; hle_vtime = vt; hle_stat_backedges = sb;
        hle_in_intr = ii;
        __real_y_nat_00370bc8(c);
        const u64 be_o = (hle_stat_backedges - sb) + hle_backedge_count - bec;
        k_[0]++;
        u64 nd = 0; u32 first = 0, fa = 0, fb = 0;
        for (size_t i = 0; i < HLE_RAM_SIZE; i += 65536) {
            if (!memcmp(nat + i, hle_ram + i, 65536)) continue;
            for (size_t k = i; k < i + 65536; k += 4) {
                u32 x, y; memcpy(&x, nat + k, 4); memcpy(&y, hle_ram + k, 4);
                if (x != y) { if (!nd) { first = (u32)k; fa = x; fb = y; } nd++; }
            }
        }
        const int dv = memcmp(&cn.vu0, &c->vu0, sizeof c->vu0) != 0;
        const int rd = dv || cn.r[2].d[0] != c->r[2].d[0] || cn.r[3].d[0] != c->r[3].d[0] || cn.fpr[0].u != c->fpr[0].u ||
                       cn.fpr[1].u != c->fpr[1].u || cn.r[29].d[0] != c->r[29].d[0];
        static unsigned nl;
        if (nd) { k_[1]++; if (nl++ < 20) LOG("NFCATCH check f%llu: %llu words differ, first %08x: native %08x original %08x (sp %08x)\n", (unsigned long long)hle_frame, (unsigned long long)nd, first, fa, fb, (u32)save.r[29].d[0]); }
        if (rd) { k_[2]++; if (nl++ < 20) LOG("NFCATCH check f%llu: registers differ (vu0 %d, v0 %d, v1 %d, f0 %d, f1 %d)\n", (unsigned long long)hle_frame,
                                             dv, cn.r[2].d[0] != c->r[2].d[0], cn.r[3].d[0] != c->r[3].d[0], cn.fpr[0].u != c->fpr[0].u, cn.fpr[1].u != c->fpr[1].u); }
        if (be_n != be_o) { k_[3]++; if (nl++ < 20) LOG("NFCATCH check f%llu: back-edges native %llu original %llu\n", (unsigned long long)hle_frame, (unsigned long long)be_n, (unsigned long long)be_o); }
        if (k_[0] % 2000 == 0) LOG("NFCATCH check f%llu: calls checked %llu, RAM differs %llu, registers differ %llu, back-edges differ %llu\n",
                                   (unsigned long long)hle_frame, (unsigned long long)k_[0], (unsigned long long)k_[1], (unsigned long long)k_[2], (unsigned long long)k_[3]);
        return;
    }
#endif
    j0_00370bc8(c);
}

/* fn_00374310(a0): the post-bone family of one character */
static void n_00374310(R5900Ctx *c)
{
    uint8_t *const restrict M = hle_ram;
    const u32 sp = (u32)GR(29) - 16;
    SR(29, sp);
    SD(sp + 0, GR(16));
    const u32 a = (u32)GR(4);
    GR(16) = GR(4);
    SD(sp + 8, GR(31));
    if (GR(16) == 0) goto L_0037438c;
    {
        const u32 r4 = LW(a + 0);
        SR(4, r4);
        if (r4 == 0) { GR(16) = LD(sp + 0); goto L_00374390; }
        const u32 b6 = LB(r4 + 6);
        SR64(2, b6);
        if (b6 == 0) { GR(16) = LD(sp + 0); goto L_00374390; }
        const u32 h96 = LH(a + 96);
        SR64(2, h96);
        u32 r6;
        if (h96 == 0) r6 = LW(a + 92);
        else {
            gcall(c, fn_0036ecb0, 0x00374350u);
            SR(4, LW(a + 0));
            SR64(5, LH(a + 96));
            gcall(c, fn_00372388, 0x0037435cu);
            SH(a + 96, 0);
            SR(4, LW(a + 0));
            r6 = LW(a + 92);
        }
        SR64(2, 0x4c0000ull);
        const u32 b99 = LB(a + 99);
        SR64(3, b99);
        const u32 h = LH(0x4c0000u - 15148u);
        SR64(7, (r6 >> 20) & 0xfu);
        SR64(6, (r6 >> 16) & 0xfu);
        SR64(5, (u64)(h | b99));
        c->r[31].d[0] = 0x0037438cull;
        n_00371c50(c);
    }
L_0037438c:;
    GR(16) = LD(sp + 0);
L_00374390:;
    GR(31) = LD(sp + 8);
    SR(29, sp + 16);
}

/* ------------------------------------------------------------------ the hook, the check */
static u64 k_n[8];                                   /* checked, equal, RAM differs, regs differ, back-edges differ, back-edges not comparable */
static uint8_t *k_snap, *k_nat;
static void ctx_note(const R5900Ctx *a, const R5900Ctx *b, char *why, size_t wn)
{
    why[0] = 0;
    for (int i = 0; i < 32; i++)
        if (memcmp(&a->r[i], &b->r[i], 16)) { snprintf(why, wn, "r%d %016llx:%016llx vs %016llx:%016llx", i,
                                                (unsigned long long)a->r[i].d[1], (unsigned long long)a->r[i].d[0],
                                                (unsigned long long)b->r[i].d[1], (unsigned long long)b->r[i].d[0]); return; }
    if (memcmp(&a->hi, &b->hi, 16) || memcmp(&a->lo, &b->lo, 16) || a->sa != b->sa) { snprintf(why, wn, "hi/lo/sa"); return; }
    for (int i = 0; i < 32; i++)
        if (a->fpr[i].u != b->fpr[i].u) { snprintf(why, wn, "f%d %08x vs %08x", i, a->fpr[i].u, b->fpr[i].u); return; }
    if (a->acc.u != b->acc.u || a->fcr31 != b->fcr31) { snprintf(why, wn, "fpu acc / fcr31 %08x vs %08x", a->fcr31, b->fcr31); return; }
    for (int i = 0; i < 32; i++)
        if (memcmp(&a->vu0.vf[i], &b->vu0.vf[i], 16)) { snprintf(why, wn, "vf%d %08x %08x %08x %08x vs %08x %08x %08x %08x", i,
                                                         a->vu0.vf[i].w[0], a->vu0.vf[i].w[1], a->vu0.vf[i].w[2], a->vu0.vf[i].w[3],
                                                         b->vu0.vf[i].w[0], b->vu0.vf[i].w[1], b->vu0.vf[i].w[2], b->vu0.vf[i].w[3]); return; }
    if (memcmp(&a->vu0.acc, &b->vu0.acc, 16)) { snprintf(why, wn, "vu0 acc %08x %08x %08x %08x vs %08x %08x %08x %08x",
                                                     a->vu0.acc.w[0], a->vu0.acc.w[1], a->vu0.acc.w[2], a->vu0.acc.w[3],
                                                     b->vu0.acc.w[0], b->vu0.acc.w[1], b->vu0.acc.w[2], b->vu0.acc.w[3]); return; }
    for (int i = 0; i < 32; i++)
        if (a->vu0.vi[i] != b->vu0.vi[i]) { snprintf(why, wn, "vi%d %08x vs %08x", i, a->vu0.vi[i], b->vu0.vi[i]); return; }
}

static void native_post(R5900Ctx *c) { FMODE_ON(); n_00374310(c); FMODE_OFF(); }
static void native_pre(R5900Ctx *c) { FMODE_ON(); n_00373dc8(c); FMODE_OFF(); }

/* a hooked call, natively or (check mode, host) natively on the side and then the original from the same state */
static void run_call(R5900Ctx *c, int m, int which, void (*nat)(R5900Ctx *), void (*guest)(R5900Ctx *))
{
    fm = m;
    nf_fam = (ff12_nfast_mode() & 8) ? 1 : 0;
    st_calls[which ? 6 : 0]++;
#ifndef HLE_VITA
    static int chkn = -1;
    static u64 chkf0, chkf1, nk;
    if (chkn < 0) {
        const char *e = getenv("FF12_NFAM_CHKN"); chkn = e ? atoi(e) : 1; if (chkn < 1) chkn = 1;
        e = getenv("FF12_NFAM_CHKF");             /* f0[-f1]: the check only in those frames */
        chkf1 = ~0ull;
        if (e) { chkf0 = strtoull(e, NULL, 10); const char *d = strchr(e, '-'); if (d) chkf1 = strtoull(d + 1, NULL, 10); }
    }
    if ((m & 256) && ++nk % (u64)chkn == 0 && hle_frame >= chkf0 && hle_frame <= chkf1) {
        if (!k_snap) { k_snap = malloc(HLE_RAM_SIZE); k_nat = malloc(HLE_RAM_SIZE); }
        memcpy(k_snap, hle_ram, HLE_RAM_SIZE);
        R5900Ctx save = *c;
        u32 bec = hle_backedge_count, wh = hle_where;
        u64 vt = hle_vtime, sb = hle_stat_backedges;
        int ii = hle_in_intr;
        hle_in_intr = 1;
        hle_backedge_count = 0;                      /* (counted from 0: no slow path inside one call) */
        nat(c);
        hle_in_intr = ii;
        u64 be_n = (hle_stat_backedges - sb) + hle_backedge_count;
        u32 wh_n = hle_where;
        R5900Ctx natc = *c;
        memcpy(k_nat, hle_ram, HLE_RAM_SIZE);
        memcpy(hle_ram, k_snap, HLE_RAM_SIZE);
        *c = save;
        hle_backedge_count = bec; hle_where = wh; hle_vtime = vt; hle_stat_backedges = sb;
        guest(c);
        u64 be_o = (hle_stat_backedges - sb) + hle_backedge_count - bec;
        k_n[0]++;
        int bad = 0;
        size_t first = (size_t)-1; u64 ndiff = 0;
        for (size_t i = 0; i < HLE_RAM_SIZE; i += 65536)
            if (memcmp(k_nat + i, hle_ram + i, 65536))
                for (size_t k = i; k < i + 65536; k += 4)
                    if (memcmp(k_nat + k, hle_ram + k, 4)) {
                        const u32 sp0 = (u32)save.r[29].d[0] & AM;   /* (--nfast leaves: their frames are not kept) */
                        if (nf_fam && k < sp0 && k + 16384 >= sp0) continue;
                        if (first == (size_t)-1) first = k;
                        ndiff++;
                    }
        char why[256];
        const char *nm = which ? "pre fn_00373dc8" : "post fn_00374310";
        if (first != (size_t)-1 && k_n[2] < 5 && getenv("FF12_NFAM_TRACE")) {   /* (the native again, its stores' lines) */
            uint8_t *g = malloc(HLE_RAM_SIZE);
            memcpy(g, hle_ram, HLE_RAM_SIZE);
            R5900Ctx gc = *c;
            memcpy(hle_ram, k_snap, HLE_RAM_SIZE);
            *c = save;
            u32 bec2 = hle_backedge_count; int ii2 = hle_in_intr; hle_in_intr = 1;
            tr_n = 0; tr_on = 1;
            nat(c);
            tr_on = 0; hle_in_intr = ii2; hle_backedge_count = bec2;
            int shown = 0;
            for (int t = 0; t < tr_n && shown < 12; t++) {
                const u32 a = tr_buf[t].a & (HLE_RAM_SIZE - 1);
                if (memcmp(hle_ram + a, g + a, 16)) {   /* (this store's quadword differs from the original's end state) */
                    u32 x[4], y[4]; memcpy(x, hle_ram + (a & ~15u), 16); memcpy(y, g + (a & ~15u), 16);
                    LOG("NFAM trace: store #%d line %u at %08x: native %08x %08x %08x %08x original %08x %08x %08x %08x\n", t,
                        tr_buf[t].line, a, x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]);
                    shown++;
                }
            }
            memcpy(hle_ram, g, HLE_RAM_SIZE);
            *c = gc;
            free(g);
        }
        if (first != (size_t)-1) {
            k_n[2]++; bad = 1;
            if (k_n[2] <= 20) {
                u32 a, b; memcpy(&a, k_nat + first, 4); memcpy(&b, hle_ram + first, 4);
                LOG("NFAM check %s (f%llu, a0 %08x): RAM differs at %08zx (%llu words): native %08x original %08x\n", nm,
                    (unsigned long long)hle_frame, (u32)save.r[4].d[0], first, (unsigned long long)ndiff, a, b);
            }
        }
        ctx_note(&natc, c, why, sizeof why);
        if (why[0]) {
            k_n[3]++; bad = 1;
            if (k_n[3] <= 20) LOG("NFAM check %s (f%llu, a0 %08x): %s (native vs original)\n", nm,
                                  (unsigned long long)hle_frame, (u32)save.r[4].d[0], why);
        }
        if (be_o >> 40) k_n[5]++;                  /* (the original's count spans a slow path with skipped back-edges: not comparable) */
        else if (be_n != be_o || wh_n != hle_where) {
            k_n[4]++; bad = 1;
            if (k_n[4] <= 20) LOG("NFAM check %s (f%llu): back-edges %llu (last %08x) vs %llu (%08x)\n", nm, (unsigned long long)hle_frame,
                                  (unsigned long long)be_n, wh_n, (unsigned long long)be_o, hle_where);
        }
        if (!bad) k_n[1]++;
        return;
    }
#endif
    nat(c);
}

void GUEST_FN(ff12_nfam_post)(R5900Ctx *c);
HLE_FN(ff12_nfam_post)
{
    const int m = f_state >= 0 ? f_state : ff12_nfam_mode();
    if (!(m & 1)) { GUEST_FN(ff12_nfam_post)(c); return; }
    run_call(c, m, 0, native_post, GUEST_FN(ff12_nfam_post));
}
void GUEST_FN(ff12_nfam_pre)(R5900Ctx *c);
HLE_FN(ff12_nfam_pre)
{
    const int m = f_state >= 0 ? f_state : ff12_nfam_mode();
    if (!(m & 32)) { GUEST_FN(ff12_nfam_pre)(c); return; }
    run_call(c, m, 1, native_pre, GUEST_FN(ff12_nfam_pre));
}

void ff12_nfam_stats(void)
{
#ifndef HLE_VITA
    { static int i_; if (!i_) { i_ = 1; ln_on = getenv("FF12_NFAM_LINES") != NULL; } }
    static u64 lf;
    if (ln_on && hle_frame >= lf && ln_calls[0]) {
        { lf = hle_frame + 500;
        LOG("NFAM iterations: 0036f440 groups %llu segments %llu history %llu springs %llu; 0036fd38 look-ats %llu pendulums %llu offsets %llu links %llu damping %llu; 00370fd8 segments %llu\n",
            (unsigned long long)it_cnt[0], (unsigned long long)it_cnt[1], (unsigned long long)it_cnt[2], (unsigned long long)it_cnt[3],
            (unsigned long long)it_cnt[4], (unsigned long long)it_cnt[5], (unsigned long long)it_cnt[6], (unsigned long long)it_cnt[7],
            (unsigned long long)it_cnt[8], (unsigned long long)it_cnt[9]);
        LOG("NFAM lines (f%llu): per call 0036f440 %.1f (%llu), 0036fd38 %.1f, 00370670 %.1f, 00370fd8 %.1f (%llu)\n",
            (unsigned long long)hle_frame, (double)ln_sum[0] / ln_calls[0], (unsigned long long)ln_calls[0],
            (double)ln_sum[1] / (ln_calls[1] ? ln_calls[1] : 1), (double)ln_sum[2] / (ln_calls[2] ? ln_calls[2] : 1),
            (double)ln_sum[3] / (ln_calls[3] ? ln_calls[3] : 1), (unsigned long long)ln_calls[3]); }
    }
#endif
#ifndef HLE_VITA
    static u64 last, next;
    if (k_n[0] && k_n[0] != last && hle_frame >= next) {
        last = k_n[0];
        next = hle_frame + 500;
        LOG("NFAM check (f%llu): %llu checked, %llu equal, RAM differs %llu, registers differ %llu, back-edges differ %llu (not comparable %llu)\n",
            (unsigned long long)hle_frame, (unsigned long long)k_n[0], (unsigned long long)k_n[1],
            (unsigned long long)k_n[2], (unsigned long long)k_n[3], (unsigned long long)k_n[4], (unsigned long long)k_n[5]);
    }
#endif
    if (st_calls[0]) {
        static u64 nextf;
        if (hle_frame >= nextf) {
            nextf = hle_frame + 1000;
            LOG("NFAM (f%llu): chain calls %llu, items %llu, native 0036f440 %llu, 0036fd38 %llu, 00370670 %llu, 00370fd8 %llu; pre calls %llu\n",
                (unsigned long long)hle_frame, (unsigned long long)st_calls[0], (unsigned long long)st_calls[1],
                (unsigned long long)st_calls[2], (unsigned long long)st_calls[3], (unsigned long long)st_calls[4],
                (unsigned long long)st_calls[5], (unsigned long long)st_calls[6]);
        }
    }
}
