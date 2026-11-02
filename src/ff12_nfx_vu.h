/* ff12_nfx_vu.h - the VU arithmetic of --nfx's native programs (ff12_nfx.c): the same results, bit for bit, as the
 * microcode translator's model (ps2rc.vu.micro_gen: operands clamped, IEEE single in the FPU's round-toward-zero +
 * flush-to-zero mode, products rounded before they are added; MAX / MINI / FTOI / ITOF / ABS / MOVE on the raw bits).
 * No timing: the native programs are written for code whose flag and Q reads are settled (each read comes four or more
 * cycles after its producer, every DIV is followed by WAITQ before Q is used) - the check mode compares every call.
 *
 * The register file: raw lanes (u32), VF00 = (0, 0, 0, 1.0). An arithmetic operand is clamped when read (a computed
 * value is never inf / NaN / denormal under round-toward-zero + flush-to-zero, so the clamp changes only values that
 * came from memory - as the translator clamps exactly those). The MAC flag register keeps the last FMAC result's
 * lanes (computed when the program ends: only that value is left in the register file). */
#ifndef FF12_NFX_VU_H
#define FF12_NFX_VU_H
#include <stdint.h>
#include <string.h>
#include "r5900_rt.h"

typedef uint32_t u32;
typedef struct {
    u32 vf[32][4];
    u32 acc[4];
    u32 vi[16];
    u32 clip, ireg, q, mlast[4], mmask, r, p;
    int qset, mset, pset;
} NfxVu;

static inline float nv_uf(u32 u) { float f; memcpy(&f, &u, 4); return f; }
static inline u32 nv_fb(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static inline float nv_c(u32 x) { return nv_uf(vu0_clamp(x)); }           /* an arithmetic operand */
static inline u32 *nv_m(uint8_t *d, u32 qw) { return (u32 *)(d + 16 * (qw & 0x3FF)); }

static inline void nv_load(NfxVu *v, const R5900VU0 *r)
{
    for (int i = 1; i < 32; i++) memcpy(v->vf[i], r->vf[i].w, 16);
    v->vf[0][0] = v->vf[0][1] = v->vf[0][2] = 0; v->vf[0][3] = 0x3F800000u;
    memcpy(v->acc, r->acc.w, 16);
    v->vi[0] = 0;
    for (int i = 1; i < 16; i++) v->vi[i] = r->vi[i] & 0xFFFFu;
    v->clip = r->vi[18] & 0xFFFFFFu;
    v->ireg = r->vi[21];
    v->q = r->vi[22];
    v->r = r->vi[20];
    v->p = r->vi[23];
    v->pset = 0;
    v->qset = 0;
    v->mset = 0;
}
static inline u32 nv_mac(const NfxVu *v);
/* the registers as the translated program leaves them (MAC: the newest FMAC result's flags; status not modelled -
   the translator does not write it either) */
static inline void nv_store(const NfxVu *v, R5900VU0 *r, u32 tpc)
{
    for (int i = 1; i < 32; i++) memcpy(r->vf[i].w, v->vf[i], 16);
    memcpy(r->acc.w, v->acc, 16);
    for (int i = 1; i < 16; i++) r->vi[i] = v->vi[i];
    if (v->qset) r->vi[22] = v->q;
    if (v->pset) r->vi[23] = v->p;
    if (v->mset) r->vi[17] = nv_mac(v);
    r->vi[18] = v->clip;
    r->vi[20] = v->r;
    r->vi[21] = v->ireg;
    r->vi[26] = tpc;
}

/* ---- lower: loads / stores (raw), integer ops */
#define NX 8
#define NY 4
#define NZ 2
#define NW 1
#define NXYZW 15
#define NXYZ 14
#define NXY 12
static inline void nv_lq(NfxVu *v, int ft, int mask, uint8_t *d, u32 qw)
{
    if (!ft) return;
    const u32 *s = nv_m(d, qw);
    for (int l = 0; l < 4; l++) if (mask & (8 >> l)) v->vf[ft][l] = s[l];
}
static inline void nv_sq(const NfxVu *v, int fs, int mask, uint8_t *d, u32 qw)
{
    u32 *o = nv_m(d, qw);
    for (int l = 0; l < 4; l++) if (mask & (8 >> l)) o[l] = v->vf[fs][l];
}
static inline u32 nv_ilw(uint8_t *d, u32 qw, int lane) { return nv_m(d, qw)[lane] & 0xFFFFu; }
static inline void nv_isw(uint8_t *d, u32 qw, int lane, u32 vi) { nv_m(d, qw)[lane] = vi & 0xFFFFu; }
static inline void nv_move(NfxVu *v, int ft, int fs, int mask)
{
    if (!ft) return;
    u32 t[4];
    memcpy(t, v->vf[fs], 16);
    for (int l = 0; l < 4; l++) if (mask & (8 >> l)) v->vf[ft][l] = t[l];
}

/* ---- upper: FMAC. op: 0 add, 1 sub, 2 mul, 3 madd, 4 msub. t: a VF index, or NV_I / NV_Q; bc: a lane or -1.
   d: a VF index or NV_ACC */
#define NV_ACC 32
#define NV_I 33
#define NV_Q 34
enum { NV_ADD, NV_SUB, NV_MUL, NV_MADD, NV_MSUB };
static inline __attribute__((always_inline)) void nv_fmac(NfxVu *v, int op, int dreg, int s, int t, int bc, int mask)
{
    u32 r[4] = {0, 0, 0, 0};
    for (int l = 0; l < 4; l++) {
        if (!(mask & (8 >> l))) continue;
        float x = nv_c(v->vf[s][l]);
        u32 tb = t == NV_I ? v->ireg : t == NV_Q ? v->q : v->vf[t][bc < 0 ? l : bc];
        float y = nv_c(tb), z;
        if (op == NV_ADD) z = x + y;
        else if (op == NV_SUB) z = x - y;
        else if (op == NV_MUL) z = x * y;
        else {
            float p = x * y, a = nv_c(v->acc[l]);
            z = op == NV_MADD ? a + p : a - p;
        }
        r[l] = nv_fb(z);
    }
    u32 *o = dreg == NV_ACC ? v->acc : dreg ? v->vf[dreg] : NULL;
    for (int l = 0; l < 4; l++)
        if (mask & (8 >> l)) {
            if (o) o[l] = r[l];
            v->mlast[l] = r[l];
        }
    v->mmask = (u32)mask;
    v->mset = 1;
}
/* OPMULA.xyz ACC = fs x ft (ACC.x = fs.y ft.z, .y = fs.z ft.x, .z = fs.x ft.y); OPMSUB.xyz fd = ACC - fs x ft */
static inline void nv_opm(NfxVu *v, int sub, int fd, int fs, int ft)
{
    static const int a[3] = {1, 2, 0}, b[3] = {2, 0, 1};
    u32 r[3];
    for (int l = 0; l < 3; l++) {
        float p = nv_c(v->vf[fs][a[l]]) * nv_c(v->vf[ft][b[l]]);
        r[l] = nv_fb(sub ? nv_c(v->acc[l]) - p : p);
    }
    u32 *o = sub ? (fd ? v->vf[fd] : NULL) : v->acc;
    for (int l = 0; l < 3; l++) { if (o) o[l] = r[l]; v->mlast[l] = r[l]; }
    v->mmask = NXYZ;
    v->mset = 1;
}
/* the MAC flags of the newest FMAC (its dest lanes: zero bits 3..0 = x..w, sign bits 7..4) */
static inline u32 nv_mac(const NfxVu *v)
{
    u32 m = 0;
    for (int l = 0; l < 4; l++)
        if (v->mmask & (8 >> l)) {
            u32 x = v->mlast[l], sh = 3u - (u32)l;
            m |= (((x & 0x7FFFFFFFu) == 0) << sh) | ((x >> 31) << (4 + sh));
        }
    return m;
}
/* MAX / MINI on the raw bits (vu0_max / vu0_mini), t a VF (bc) or the I register */
static inline void nv_minmax(NfxVu *v, int mx, int fd, int fs, int t, int bc, int mask)
{
    u32 r[4];
    for (int l = 0; l < 4; l++) {
        u32 tb = t == NV_I ? v->ireg : v->vf[t][bc < 0 ? l : bc];
        r[l] = mx ? vu0_max(v->vf[fs][l], tb) : vu0_mini(v->vf[fs][l], tb);
    }
    if (fd) for (int l = 0; l < 4; l++) if (mask & (8 >> l)) v->vf[fd][l] = r[l];
}
static inline u32 nv_ftoi1(u32 x, int shift)       /* the translator's FTOI: toward zero, saturating */
{
    if ((x & 0x7F800000u) == 0x7F800000u) x = (x & 0x80000000u) | 0x7F7FFFFFu;
    float f = nv_uf(x) * (shift == 0 ? 1.0f : shift == 4 ? 16.0f : shift == 12 ? 4096.0f : 32768.0f);
    const u32 b = nv_fb(f);
    if ((b & 0x7FFFFFFFu) >= 0x4F000000u) return (b >> 31) ? 0x80000000u : 0x7FFFFFFFu;
    return (u32)(int32_t)f;
}
static inline void nv_ftoi(NfxVu *v, int ft, int fs, int shift, int mask)
{
    for (int l = 0; l < 4; l++) if (mask & (8 >> l)) v->vf[ft][l] = nv_ftoi1(v->vf[fs][l], shift);
}
static inline void nv_itof(NfxVu *v, int ft, int fs, int shift, int mask)
{
    for (int l = 0; l < 4; l++)
        if (mask & (8 >> l)) {
            float f = (float)(int32_t)v->vf[fs][l];
            v->vf[ft][l] = nv_fb(shift ? f * (1.0f / (float)(1 << shift)) : f);
        }
}
static inline void nv_abs(NfxVu *v, int ft, int fs, int mask)
{
    for (int l = 0; l < 4; l++) if (mask & (8 >> l)) v->vf[ft][l] = v->vf[fs][l] & 0x7FFFFFFFu;
}
/* CLIPw.xyz fs, ft.w: the judgement shifted into the clip flag register */
static inline void nv_clip(NfxVu *v, int fs, int ft)
{
    u32 x = v->vf[fs][0], y = v->vf[fs][1], z = v->vf[fs][2], w = v->vf[ft][3];
    u32 a = (w & 0x7F800000u) ? (w & 0x7FFFFFFFu) : 0x007FFFFFu, r = 0;
    if ((x & 0x7FFFFFFFu) > a) r |= (x >> 31) ? 2u : 1u;
    if ((y & 0x7FFFFFFFu) > a) r |= (y >> 31) ? 8u : 4u;
    if ((z & 0x7FFFFFFFu) > a) r |= (z >> 31) ? 32u : 16u;
    v->clip = ((v->clip << 6) | r) & 0xFFFFFFu;
}
/* RINIT R, fs.fsf / RNEXT.dest ft, R (the VU's 23-bit LFSR, vu0_rnext) */
static inline void nv_rinit(NfxVu *v, u32 x) { v->r = 0x3F800000u | (x & 0x7FFFFFu); }
static inline void nv_rnext(NfxVu *v, int ft, int mask)
{
    u32 r = v->r;
    r = (((r << 1) ^ ((r >> 4) & 1) ^ ((r >> 22) & 1)) & 0x7FFFFFu) | 0x3F800000u;
    v->r = r;
    if (ft) for (int l = 0; l < 4; l++) if (mask & (8 >> l)) v->vf[ft][l] = r;
}
/* SQRT Q, ft.ftf (sqrt of |t|) / RSQRT Q, fs.fsf, ft.ftf (the translator's frsqrt) */
static inline void nv_sqrt(NfxVu *v, u32 tb)
{
    float t = nv_c(tb);
    v->q = nv_fb(__builtin_sqrtf(nv_uf(nv_fb(t) & 0x7FFFFFFFu)));
    v->qset = 1;
}
static inline void nv_rsqrt(NfxVu *v, u32 sb, u32 tb)
{
    float s = nv_c(sb), t = nv_c(tb);
    u32 r;
    if ((nv_fb(t) & 0x7FFFFFFFu) == 0)
        r = (nv_fb(s) & 0x7FFFFFFFu) ? (((nv_fb(s) ^ nv_fb(t)) & 0x80000000u) | 0x7F7FFFFFu) : ((nv_fb(s) ^ nv_fb(t)) & 0x80000000u);
    else r = nv_fb(s / __builtin_sqrtf(nv_uf(nv_fb(t) & 0x7FFFFFFFu)));
    v->q = r;
    v->qset = 1;
}
/* DIV Q, fs.fsf, ft.ftf (the translator's fdivq on clamped operands) */
static inline void nv_div(NfxVu *v, u32 sb, u32 tb)
{
    float s = nv_c(sb), t = nv_c(tb);
    u32 r;
    if ((nv_fb(t) & 0x7FFFFFFFu) == 0) r = ((nv_fb(s) ^ nv_fb(t)) & 0x80000000u) | 0x7F7FFFFFu;
    else r = nv_fb(s / t);
    v->q = r;
    v->qset = 1;
}
#endif
