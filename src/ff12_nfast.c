/* ff12_nfast.c - agent nfast (2026-10-30): the crowd's character logic fast instead of exact.
 * work/nfast/NFAST.md.
 *
 * The accuracy bar (the user, 2026-10-30): gameplay and graphics accurate within reason, playable, stable; guest
 * registers, the stack and scratch memory need not match the original. So the --nfast parts keep only what the rest of
 * the game reads (the bone records' fields of work/nskel/NSKEL.md, return values, callee-saved registers, sp) and use
 * NEON (round to nearest) where it helps.
 *
 * --nfast N (default 0 everywhere; host FF12_NFAST), bits per part:
 *   1: the bone loop fn_001ae768 with NEON products (ff12_nanim.c; with --nanim bit 0): NOT exact (round to nearest)
 *   2: (reserved)
 *   4: the animation sampler's key steps: the key-stream decoders as native C, the sampler without its guest-call
 *      bookkeeping (ff12_nanim.c; with --nanim 4096): the values exact (host check: RAM equal outside the stack)
 *   8: the family's leaves fn_0036f440 / fn_0036fd38 / fn_00370670 / fn_00370fd8 as plain float C without the
 *      register bookkeeping (ff12_nfast_fam.c; with --nfam bit 0): RAM exact (host check: --nfam 256)
 *   16: the libvu0 matrix helpers sceVu0MulMatrix and sceVu0RotMatrixX / Y / Z as native C hooks (exact operations)
 *   32: (agent crowd2) the animation's pose sampling fn_001a4be8 without the exact bookkeeping (ff12_nanim.c anim_fast;
 *      with --nanim 4096): no copy of the original's stack frame, plain float interpolation and Euler rows, the rows
 *      stored at once, the micro program's leftover VU0 registers not written. NOT exact (work/crowd2/CROWD2.md)
 *   64: (crowd2, with 32) object flag 0x10's pose blend (cross-fade) in anim_fast natively instead of the original
 *   128: (crowd2) the object update fn_00259998 natively (ff12_c2.c)
 *   256: (nanim2, with 32) fn_001a4be8's path A (the animation's first sample, time 0; with 64 also flag 0x10's blends)
 *      in anim_fast instead of the original: RAM exact (host check --nanim 8192 with FF12_NANIM_CHKA=1)
 *
 * Host check: FF12_NFAST_POS=N logs every N vblanks the camera and the party's instance positions (records 0xa54d80,
 * tag 'c'); work/nfast/poscmp.py compares two runs. */
#include "ff12_defaults.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_u5t.h"
#include "r5900_rt.h"

typedef uint32_t u32;
typedef uint64_t u64;

int ff12_nfast_opt = -1;
static int n_state = -1;
int ff12_nfast_mode(void)
{
    if (n_state >= 0) return n_state;
    const char *e = getenv("FF12_NFAST");
    int m = ff12_nfast_opt >= 0 ? ff12_nfast_opt : e ? atoi(e) : FF12_DEF_NFAST;
    n_state = m < 0 ? 0 : m;
    if (n_state) LOG("NFAST: --nfast %d:%s%s%s%s%s%s%s (fast, not exact)\n", n_state, (n_state & 1) ? " NEON bone loop" : "",
                     (n_state & 2) ? "" : "", (n_state & 4) ? ", native key decoders" : "",
                     (n_state & 8) ? ", family without register bookkeeping" : "",
                     (n_state & 16) ? ", libvu0 helpers native" : "", (n_state & 32) ? (n_state & 64) ? ", fast pose sampling and blends" : ", fast pose sampling" : "",
                     (n_state & 288) == 288 ? ", time 0 too" : "");
    return n_state;
}

#ifndef HLE_VITA
static float F_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static u32 pool_elem(u32 hdr, u32 i)
{
    u32 blk = gw(hdr + 8), sz = gw(hdr + 0x30), sh = gw(hdr + 0x34), mk = gw(hdr + 0x38);
    if (!blk || sh > 31) return 0;
    u32 base = gw(blk + 32u * (i >> sh) + 0x10);
    return base ? base + sz * (i & mk) : 0;
}
static u32 rec_tag(u32 rec)
{
    u32 acts = gw(0x00475b84u);
    int ai = (int16_t)gh(rec + 0xa8);
    if (!acts || ai < 0 || ai > 255) return 0;
    u32 act = acts + 0x680u * (u32)ai;
    int ri = (int16_t)gh(act + 0x5c);
    if (ri < 0) return 0;
    u32 ro = pool_elem(0x00475c50u, (u32)ri);
    return ro ? gw(ro + 0xc) : 0;
}
static void pos_log(void)
{
    static int every = -1;
    if (every < 0) { const char *e = getenv("FF12_NFAST_POS"); every = e ? atoi(e) : 0; }
    if (every <= 0 || hle_frame % (u64)every) return;
    char buf[1024];
    int n = snprintf(buf, sizeof buf, "NFPOS f%llu cam %.3f %.3f %.3f", (unsigned long long)hle_frame,
                     (double)F_(gw(0x004a7a80u)), (double)F_(gw(0x004a7a84u)), (double)F_(gw(0x004a7a88u)));
    for (int i = 0; i < 64 && n < (int)sizeof buf - 64; i++) {
        const u32 rec = 0x00a54d80u + 0xb0u * (u32)i, t = rec_tag(rec);
        if ((t & 0xff) != 'c') continue;
        n += snprintf(buf + n, sizeof buf - n, " | c%d %.3f %.3f %.3f", i, (double)F_(gw(rec + 0x70)),
                      (double)F_(gw(rec + 0x74)), (double)F_(gw(rec + 0x78)));
    }
    LOG("%s\n", buf);
}
#endif

/* ---- --nfast bit 4 (16): the libvu0 matrix helpers as native C hooks: sceVu0MulMatrix (0045c960) and the three
   rotations (entries 0045ccf8 / 0045cda0 / 0045ce48 falling into 0045cd28 / 0045cdd0 / 0045ce78: the sin / cos of fn_0045cc80, then the rotation times m1). The float
   operations of the VU0 code in the same order as scalar C (the game thread's FPU mode, round toward zero + flush to
   zero; host: set around the call), so the matrices are the original's (no operand clamps: the inputs are finite).
   The registers they leave (r4-r8, VF4-9, ACC, Q) as the original, the loops' back-edges counted (virtual time). */
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#define FM_ON() unsigned fm_csr_ = _mm_getcsr(); _mm_setcsr((fm_csr_ & ~0x6000u) | 0x6000u | 0x8040u)
#define FM_OFF() _mm_setcsr(fm_csr_)
#else
#define FM_ON() do { } while (0)
#define FM_OFF() do { } while (0)
#endif
static inline float UF(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 FU(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static u64 v_cnt[4];                               /* MulMatrix, RotZ, RotX, RotY calls */
static inline void be3(R5900Ctx *c, u32 head)
{
    for (int k = 0; k < 3; k++) { hle_where = head; if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(c); }
}
/* out[j] = c0 * m[j].x + c1 * m[j].y + c2 * m[j].z + c3 * m[j].w (acc = a b; acc = acc + a b; ... as the FMACs) */
static void mat4(R5900Ctx *c, const float C[4][4], u32 out, u32 m, u32 head)
{
    float M[4][4], O[4][4], acc[4];
    memcpy(M, hle_ram + (m & (HLE_RAM_SIZE - 1) & ~15u), 64);
    for (int j = 0; j < 4; j++)
        for (int l = 0; l < 4; l++) {
            float x = C[0][l] * M[j][0];
            x = x + C[1][l] * M[j][1];
            x = x + C[2][l] * M[j][2];
            if (j == 3) acc[l] = x;
            O[j][l] = x + C[3][l] * M[j][3];
        }
    memcpy(hle_ram + (out & (HLE_RAM_SIZE - 1) & ~15u), O, 64);
    memcpy(c->vu0.vf[4 + (head == 0x0045c974u ? 4 : 0)].w, M[3], 16);   /* (MulMatrix: VF8 = m2's last row; Rot: VF4 = m1's) */
    memcpy(c->vu0.vf[head == 0x0045c974u ? 9 : 5].w, O[3], 16);
    memcpy(c->vu0.acc.w, acc, 16);
    c->r[4].d[0] = (u64)(int64_t)(int32_t)(out + 64);
    c->r[7].d[0] = 0;
    be3(c, head);
}
void y_nat_0045c960(R5900Ctx *c) __attribute__((weak));
void GUEST_FN(ff12_nfast_mulmat)(R5900Ctx *c);
void GUEST_FN(ff12_nfast_rotz)(R5900Ctx *c);
void GUEST_FN(ff12_nfast_rotx)(R5900Ctx *c);
void GUEST_FN(ff12_nfast_roty)(R5900Ctx *c);
/* (--natx's y_nat_ functions call these for the original) */
void fn_0045c960__ynguest(R5900Ctx *c) { GUEST_FN(ff12_nfast_mulmat)(c); }
static void mulmat_body(R5900Ctx *c);
int ff12_uix2_on(int bit);                         /* (uinat5 --uix2 bit 1: run twice while the UI stage runs, ff12_uin5.c) */
void ff12_uix2_begin(void *s);
void ff12_uix2_end(const void *s);
HLE_FN(ff12_nfast_mulmat)                           /* sceVu0MulMatrix(m0, m1, m2): m0[j] = m1 x m2[j] */
{
    U5T(U5T_MULMAT);
    const u64 a0 = c->r[4].d[0], a1 = c->r[5].d[0], a2 = c->r[6].d[0];
    mulmat_body(c);
    const u32 o = (u32)a0, i1 = (u32)a1, i2 = (u32)a2;
    if (ff12_uix2_on(2) && (o + 64 <= i1 || i1 + 64 <= o) && (o + 64 <= i2 || i2 + 64 <= o)) {
        u64 s[8]; ff12_uix2_begin(s);
        const u64 r4 = c->r[4].d[0], r5 = c->r[5].d[0], r6 = c->r[6].d[0], r7 = c->r[7].d[0];
        c->r[4].d[0] = a0; c->r[5].d[0] = a1; c->r[6].d[0] = a2;
        mulmat_body(c);
        c->r[4].d[0] = r4; c->r[5].d[0] = r5; c->r[6].d[0] = r6; c->r[7].d[0] = r7;
        ff12_uix2_end(s);
    }
}
static void mulmat_body(R5900Ctx *c)
{
    if (!((n_state >= 0 ? n_state : ff12_nfast_mode()) & 16)) {
        if (y_nat_0045c960) y_nat_0045c960(c); else GUEST_FN(ff12_nfast_mulmat)(c);
        return;
    }
    v_cnt[0]++;
    const u32 out = (u32)c->r[4].d[0], m1 = (u32)c->r[5].d[0], m2 = (u32)c->r[6].d[0];
    float C[4][4];
    memcpy(C, hle_ram + (m1 & (HLE_RAM_SIZE - 1) & ~15u), 64);
    FM_ON();
    mat4(c, C, out, m2, 0x0045c974u);
    FM_OFF();
    memcpy(c->vu0.vf[4].w, C, 64);                 /* VF4-7 = m1 */
    c->r[6].d[0] = (u64)(int64_t)(int32_t)(m2 + 64);
}
/* fn_0045cc80: vf4 = (+-sqrt(1 - s^2), s, 0, 0) with s the odd polynomial of the angle (constants at 0x004cba90), the
   sign by r7; Q = the root */
static void ecossin(R5900Ctx *c, float a, float *cs, float *sn)
{
    float k[4];
    memcpy(k, hle_ram + 0x004cba90u, 16);
    const float a2 = a * a;
    float x = 0.0f + a;
    float v8[4];
    for (int l = 0; l < 4; l++) v8[l] = k[l] * a;
    for (int l = 0; l < 4; l++) v8[l] = v8[l] * a2;
    for (int l = 0; l < 3; l++) v8[l] = v8[l] * a2;
    x = x + v8[3];
    for (int l = 0; l < 2; l++) v8[l] = v8[l] * a2;
    x = x + v8[2];
    v8[0] = v8[0] * a2;
    x = x + v8[1];
    x = x + v8[0];
    const float s = 0.0f + x, s2 = s * s, w = 1.0f - s2;
    const float q = __builtin_sqrtf(UF(FU(w) & 0x7FFFFFFFu));
    const float r = 0.0f + q;
    *cs = c->r[7].d[0] != 0 ? 0.0f - r : 0.0f + r;
    *sn = 0.0f + s;
    c->vu0.vi[22] = FU(q);
    memcpy(c->vu0.vf[8].w, v8, 16);
    const float v7[4] = {r, 0, 0, w};
    memcpy(c->vu0.vf[7].w, v7, 16);
}
static void rot(R5900Ctx *c, int axis)              /* 0 Z, 1 X, 2 Y: m0 = R x m1 */
{
    const u32 out = (u32)c->r[4].d[0], m1 = (u32)c->r[5].d[0], ra = (u32)c->r[31].d[0];
    v_cnt[1 + axis]++;
    FM_ON();
    /* the entry (0045ccf8 / 0045cda0 / 0045ce48): the angle as pi/2 -+ it, r7 = 1 for a negative one */
    const float pi2 = UF(0x3fc90fdbu);
    float a0 = UF(c->fpr[12].u);
    if (a0 < 0.0f) { a0 = pi2 + a0; c->r[7].d[0] = 1; } else { a0 = pi2 - a0; c->r[7].d[0] = 0; }
    const u32 f12 = FU(a0);
    c->fpr[0].u = 0x3fc90fdbu; c->fcr31 = UF(c->fpr[12].u) < 0.0f ? (c->fcr31 | FCR31_C) : (c->fcr31 & ~FCR31_C);
    c->fpr[12].u = f12;
    c->r[1].d[0] = 0x3fc90fdbull;
    float cs, sn;
    ecossin(c, UF(f12), &cs, &sn);
    float C[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 1}};
    if (axis == 0) {                               /* v6 = (s, cs), v7 = (-cs, s), v8 = z, v9 = w */
        C[0][0] = 0.0f + sn; C[0][1] = 0.0f + cs; C[1][0] = 0.0f - cs; C[1][1] = 0.0f + sn; C[2][2] = 1.0f;
    } else if (axis == 1) {                        /* v6 = x, v7 = (0, s, cs), v8 = (0, -cs, s) */
        C[0][0] = 1.0f; C[1][1] = 0.0f + sn; C[1][2] = 0.0f + cs; C[2][1] = 0.0f - cs; C[2][2] = 0.0f + sn;
    } else {                                       /* v6 = (s, 0, -cs), v7 = y, v8 = (cs, 0, s) */
        C[0][0] = 0.0f + sn; C[0][2] = 0.0f - cs; C[1][1] = 1.0f; C[2][0] = 0.0f + cs; C[2][2] = 0.0f + sn;
    }
    static const u32 head[3] = {0x0045cd6cu, 0x0045ce18u, 0x0045cec0u};
    mat4(c, C, out, m1, head[axis]);
    FM_OFF();
    memcpy(c->vu0.vf[6].w, C[0], 16); memcpy(c->vu0.vf[7].w, C[1], 16);
    memcpy(c->vu0.vf[8].w, C[2], 16); memcpy(c->vu0.vf[9].w, C[3], 16);
    c->r[5].d[0] = (u64)(int64_t)(int32_t)(m1 + 64);
    c->r[6].d[0] = (u64)(int64_t)(int32_t)ra;
    c->r[8].d[0] = (u64)(int64_t)(int32_t)f12;
    c->r[8].d[1] = 0;
}
HLE_FN(ff12_nfast_rotz)
{
    if (!((n_state >= 0 ? n_state : ff12_nfast_mode()) & 16)) {
        GUEST_FN(ff12_nfast_rotz)(c);
        return;
    }
    rot(c, 0);
}
HLE_FN(ff12_nfast_rotx)
{
    if (!((n_state >= 0 ? n_state : ff12_nfast_mode()) & 16)) {
        GUEST_FN(ff12_nfast_rotx)(c);
        return;
    }
    rot(c, 1);
}
HLE_FN(ff12_nfast_roty)
{
    if (!((n_state >= 0 ? n_state : ff12_nfast_mode()) & 16)) {
        GUEST_FN(ff12_nfast_roty)(c);
        return;
    }
    rot(c, 2);
}

void ff12_nfast_stats(void)
{
    static u64 last;
    if (n_state > 0 && hle_frame >= last + 600 && (v_cnt[0] | v_cnt[1] | v_cnt[2] | v_cnt[3])) {
        last = hle_frame;
        LOG("NFAST f%llu: libvu0 native: MulMatrix %llu, RotZ %llu, RotX %llu, RotY %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)v_cnt[0], (unsigned long long)v_cnt[1], (unsigned long long)v_cnt[2], (unsigned long long)v_cnt[3]);
    }
#ifndef HLE_VITA
    pos_log();
#endif
}
