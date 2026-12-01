/* ff12_nrib.c - --nfx 1024 (water 2026-11-05): the fire ribbon effect's VU1 set-up program (translated unit
 * 50d371ec11eb1310, images 44041f49, 87d36fad, f02bd08b ...; Firemane's whip-like fire trails) done natively: the same
 * VU1 data memory writes and registers, bit for bit, as the translation (FF12_NFX=check compares every call). It kicks
 * nothing; the drawing entry 0x628 is another unit (73325132).
 *   entry 0x000: VU 3..11 (the colours, integers) to floats in place (VF10..18).
 *   entry 0x0a0: the ribbon's points (VU 30 x of them from VU 34) pulled to a fixed length each (VU 30 w) from the
 *     first; the visible part (VU 31 x, clamped to 0..1, x 0.99) walked along their lengths (VU 30 y a point), the
 *     last one cut where it ends; each point through matrix VU 12..15 (VU 700 +), then VU 16..19 to the screen (VU 100 +);
 *     the screen-space normals (VU 850 +: each the mean of its two edges', normalised); the two edges of the ribbon at
 *     +- normal x width (VU 31 z, + VU 31 w - z over the points x the point's VU 651 x) to the screen (VU 100 +,
 *     VU 400 +), the centre's xyz at VU 250 + with ADC (VU 0 x) when an edge is outside 0 .. VU 1 xyz. */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "hle.h"
#include "ff12_nfx_vu.h"
#include "ff12_defaults.h"

static inline u32 *M(uint8_t *d, u32 q) { return nv_m(d, q); }
static inline float C(u32 x) { return nv_c(x); }
static inline u32 B(float f) { return nv_fb(f); }
static inline u32 qinv(u32 t)                      /* DIV Q, vf00w, t */
{
    float y = C(t);
    if ((B(y) & 0x7FFFFFFFu) == 0) return (B(y) & 0x80000000u) | 0x7F7FFFFFu;
    return B(1.0f / y);
}
static inline u32 qrsq(u32 t)                      /* RSQRT Q, vf00w, t */
{
    float y = C(t);
    if ((B(y) & 0x7FFFFFFFu) == 0) return 0x7F7FFFFFu;
    return B(1.0f / __builtin_sqrtf(nv_uf(B(y) & 0x7FFFFFFFu)));
}
/* MULAx / MADDAy / MADDAz / MADDw of four rows (lanes masked: lm) by p; acc out */
static inline void mx4(const u32 m[4][4], const u32 p[4], u32 o[4], u32 acc[4], int lm)
{
    float x = C(p[0]), y = C(p[1]), z = C(p[2]), w = C(p[3]);
    for (int l = 0; l < 4; l++) {
        if (!(lm & (8 >> l))) continue;
        float a = C(m[0][l]) * x;
        a = a + C(m[1][l]) * y;
        a = a + C(m[2][l]) * z;
        acc[l] = B(a);
        o[l] = B(a + C(m[3][l]) * w);
    }
}
static inline u32 flags3(const u32 b[4], const u32 v[4])   /* sub.xyz vf00, b, v / v - 0: sign flags (x 0x80 y 0x40 z 0x20) */
{
    u32 f = 0;
    for (int l = 0; l < 3; l++) f |= (B(C(b[l]) - C(v[l])) >> 31) << (7 - l);
    return f;
}
static inline u32 flags0(const u32 v[4])
{
    u32 f = 0;
    for (int l = 0; l < 3; l++) f |= (B(C(v[l]) - 0.0f) >> 31) << (7 - l);
    return f;
}

int ff12_nrib_run(NfxVu *v, uint8_t *d, u32 pc, void (*kick)(u32))
{
    (void)kick;
    u32 (*vf)[4] = v->vf;
    if (pc == 0) {
        for (int k = 0; k < 9; k++) {
            u32 *q = M(d, 3 + (u32)k);
            for (int l = 0; l < 4; l++) vf[10 + k][l] = B((float)(int32_t)q[l]);
            memcpy(q, vf[10 + k], 16);
        }
        return 0x14;
    }
    if (pc != 0x14) return -1;
    const u32 n = M(d, 30)[0] & 0xFFFF;
    if (n < 2 || n > 64) return -2;                /* (not modelled: the translation runs) */
    u32 vi4 = M(d, 0)[0] & 0xFFFF;
    memcpy(vf[1], M(d, 1), 16);
    /* part 1: the rope */
    memcpy(vf[11], M(d, 30), 16);
    for (u32 i = 0; i + 1 < n; i++) {
        memcpy(vf[17], M(d, 34 + i), 16);
        memcpy(vf[18], M(d, 35 + i), 16);
        for (int l = 0; l < 4; l++) vf[18][l] = B(C(vf[18][l]) - C(vf[17][l]));
        for (int l = 0; l < 3; l++) vf[16][l] = B(C(vf[18][l]) * C(vf[18][l]));
        float a = C(vf[16][0]);                    /* ACC.w = 1 x, + 1 y, + 1 z */
        a = a + C(vf[16][1]);
        v->acc[3] = B(a);
        vf[16][3] = B(a + C(vf[16][2]));
        v->q = qrsq(vf[16][3]);
        for (int l = 0; l < 3; l++) vf[18][l] = B(C(vf[18][l]) * C(v->q));
        for (int l = 0; l < 3; l++) vf[18][l] = B(C(vf[18][l]) * C(vf[11][3]));
        for (int l = 0; l < 3; l++) vf[17][l] = B(C(vf[17][l]) + C(vf[18][l]));
        memcpy(M(d, 35 + i), vf[17], 16);
    }
    /* part 2: the visible length, the points to the world and the screen */
    memcpy(vf[20], M(d, 31), 16);
    v->ireg = 0x3F800000u;
    vf[20][0] = vu0_mini(vf[20][0], v->ireg);
    vf[20][0] = vu0_max(vf[20][0], 0);
    v->ireg = 0x3F7D70A4u;
    vf[20][0] = B(C(vf[20][0]) * C(v->ireg));
    v->q = qinv(vf[20][0]);
    for (int k = 0; k < 8; k++) memcpy(vf[11 + k], M(d, 12 + (u32)k), 16);
    const u32 (*m1)[4] = (const u32 (*)[4])vf[11], (*m2)[4] = (const u32 (*)[4])vf[15];
    vf[20][1] = B(0.0f + C(v->q));
    memcpy(M(d, 31), vf[20], 16);
    memcpy(vf[21], M(d, 30), 16);
    vf[20][2] = B(0.0f + 0.0f);
    u32 i = 0, vi5 = 0, vi9 = n, lastflag = 0;
    do {
        vf[22][1] = B(C(vf[21][1]) * C(vf[20][1]));
        vf[22][0] = B(0.0f + 1.0f);
        memcpy(M(d, 550 + i), vf[21], 16);
        memcpy(vf[25], M(d, 34 + i), 16);
        vi9 = (vi9 - 1) & 0xFFFF;
        vi5++;
        memcpy(M(d, 650 + i), vf[22], 16);
        u32 t = B(C(vf[20][0]) - C(vf[20][2]));
        lastflag = t;
        if (t >> 31) {
            vf[26][2] = B(C(vf[20][2]) - C(vf[20][0]));
            vf[26][1] = B(C(vf[21][1]) - C(vf[26][2]));
            vf[22][1] = B(C(vf[26][1]) * C(vf[20][1]));
            vf[20][1] = B(C(vf[26][1]) * C(vf[21][2]));
            vf[22][0] = B(0.0f + C(vf[20][1]));
            memcpy(M(d, 550 + i), vf[26], 16);
            memcpy(M(d, 650 + i), vf[22], 16);
            memcpy(vf[24], M(d, 33 + i), 16);
            vf[21][3] = B(1.0f - C(vf[20][1]));
            for (int l = 0; l < 3; l++) vf[24][l] = B(C(vf[24][l]) * C(vf[21][3]));
            for (int l = 0; l < 3; l++) vf[25][l] = B(C(vf[25][l]) * C(vf[20][1]));
            for (int l = 0; l < 3; l++) vf[25][l] = B(C(vf[25][l]) + C(vf[24][l]));
            vi9 = 0;
        }
        u32 o[4], acc[4];
        memcpy(o, vf[25], 16);
        mx4(m1, vf[25], o, acc, NXYZ);
        memcpy(vf[25], o, 16);
        mx4(m2, vf[25], vf[26], v->acc, NXYZW);
        v->q = qinv(vf[26][3]);
        for (int l = 0; l < 4; l++) vf[26][l] = B(C(vf[26][l]) * C(v->q));
        vf[20][2] = B(C(vf[20][2]) + C(vf[21][1]));
        memcpy(M(d, 700 + i), vf[25], 16);
        memcpy(M(d, 100 + i), vf[26], 16);
        i++;
    } while (vi9 != 0);
    (void)lastflag;
    /* part 3: the screen normals */
    {
        u32 vi10 = (vi5 - 2) & 0xFFFF, k = 0;
        memcpy(vf[20], M(d, 100), 16);
        memcpy(vf[21], M(d, 101), 16);
        for (int l = 0; l < 2; l++) vf[20][l] = B(C(vf[21][l]) - C(vf[20][l]));
        vf[24][0] = B(0.0f - C(vf[20][1]));
        vf[24][1] = B(0.0f - C(vf[20][0]));
        for (int l = 0; l < 2; l++) vf[22][l] = B(C(vf[24][l]) * C(vf[24][l]));
        v->acc[3] = vf[22][0];                     /* (MULAx.w ACC, vf00, x: 1 x) */
        v->acc[3] = B(1.0f * C(vf[22][0]));
        vf[22][3] = B(C(v->acc[3]) + 1.0f * C(vf[22][1]));
        v->q = qrsq(vf[22][3]);
        for (int l = 0; l < 2; l++) vf[24][l] = B(C(vf[24][l]) * C(v->q));
        memcpy(M(d, 850), vf[24], 16);
        k = 1;
        while (vi10 != 0) {
            memcpy(vf[20], M(d, 100 + k), 16);
            memcpy(vf[21], M(d, 101 + k), 16);
            for (int l = 0; l < 2; l++) vf[20][l] = B(C(vf[21][l]) - C(vf[20][l]));
            vi10 = (vi10 - 1) & 0xFFFF;
            vf[23][0] = B(0.0f - C(vf[20][1]));
            vf[23][1] = B(0.0f - C(vf[20][0]));
            for (int l = 0; l < 2; l++) vf[22][l] = B(C(vf[23][l]) * C(vf[23][l]));
            v->acc[3] = B(1.0f * C(vf[22][0]));
            vf[22][3] = B(C(v->acc[3]) + 1.0f * C(vf[22][1]));
            v->q = qrsq(vf[22][3]);
            for (int l = 0; l < 2; l++) vf[23][l] = B(C(vf[23][l]) * C(v->q));
            for (int l = 0; l < 2; l++) vf[21][l] = B(C(vf[23][l]) + C(vf[24][l]));
            for (int l = 0; l < 2; l++) vf[22][l] = B(C(vf[21][l]) * C(vf[21][l]));
            v->acc[3] = B(1.0f * C(vf[22][0]));
            vf[22][3] = B(C(v->acc[3]) + 1.0f * C(vf[22][1]));
            v->q = qrsq(vf[22][3]);
            for (int l = 0; l < 2; l++) vf[21][l] = B(C(vf[21][l]) * C(v->q));
            memcpy(M(d, 850 + k), vf[21], 16);
            memcpy(vf[24], vf[23], 16);
            k++;
        }
        memcpy(M(d, 850 + k), vf[24], 16);
        v->vi[11] = k;                             /* (part 4 resets it) */
    }
    /* part 4: the edges */
    memcpy(vf[14], M(d, 31), 16);
    memcpy(vf[10], M(d, 30), 16);
    vf[14][3] = B(C(vf[14][3]) - C(vf[14][2]));
    vf[14][3] = B(C(vf[14][3]) * C(vf[10][1]));
    u32 vi12 = 0, vi13 = 0, vi14 = 0, vi15 = 0;
    for (u32 k = 0; k < vi5; k++) {
        memcpy(vf[21], M(d, 850 + k), 16);
        memcpy(vf[20], M(d, 700 + k), 16);
        for (int l = 0; l < 2; l++) vf[21][l] = B(C(vf[21][l]) * C(vf[14][2]));
        for (int l = 0; l < 2; l++) vf[22][l] = B(C(vf[20][l]) + C(vf[21][l]));
        vf[23][2] = vf[20][2]; vf[23][3] = vf[20][3];
        for (int l = 0; l < 2; l++) vf[23][l] = B(C(vf[20][l]) - C(vf[21][l]));
        vf[22][2] = vf[20][2]; vf[22][3] = vf[20][3];
        u32 o[4];
        mx4(m2, vf[20], o, v->acc, NXYZW); memcpy(vf[20], o, 16);
        u32 q20 = qinv(vf[20][3]);
        mx4(m2, vf[22], o, v->acc, NXYZW); memcpy(vf[22], o, 16);
        for (int l = 0; l < 3; l++) vf[20][l] = B(C(vf[20][l]) * C(q20));
        vf[20][3] = B(1.0f * C(q20));
        mx4(m2, vf[23], o, v->acc, NXYZW); memcpy(vf[23], o, 16);
        u32 q22 = qinv(vf[22][3]);
        for (int l = 0; l < 4; l++) vf[22][l] = B(C(vf[22][l]) * C(q22));
        vf[22][3] = B(1.0f * C(q22));
        u32 q23 = qinv(vf[23][3]);
        for (int l = 0; l < 4; l++) vf[23][l] = B(C(vf[23][l]) * C(q23));
        vf[23][3] = B(1.0f * C(q23));
        v->q = q23;
        memcpy(vf[26], M(d, 651 + k), 16);
        vi12 = flags3(vf[1], vf[22]); vi13 = flags0(vf[22]); vi14 = flags3(vf[1], vf[23]); vi15 = flags0(vf[23]);
        vf[26][3] = B(C(vf[14][3]) * C(vf[26][0]));
        u32 sum = (vi12 + vi13 + vi14 + vi15) & 0xFFFF;
        vf[14][2] = B(C(vf[14][2]) + C(vf[26][3]));
        u32 *q = M(d, 250 + k);
        q[0] = vf[20][0]; q[1] = vf[20][1]; q[2] = vf[20][2];
        memcpy(M(d, 100 + k), vf[22], 16);
        memcpy(M(d, 400 + k), vf[23], 16);
        q[3] = 0;
        if (sum) q[3] = vi4;
        vi12 = sum;
    }
    /* the registers left */
    v->vi[4] = vi4; v->vi[5] = vi5; v->vi[8] = 0; v->vi[9] = 0; v->vi[10] = 0; v->vi[11] = vi5;
    v->vi[12] = vi12; v->vi[13] = vi13; v->vi[14] = vi14; v->vi[15] = vi15;
    v->qset = 1;
    v->mlast[2] = vf[14][2]; v->mmask = NZ; v->mset = 1;
    return 0xc5;
}

/* --nfx 2048: the fire ribbon's drawing entry 0x628 (translated unit 73325132, the same images): per segment of the
 * ribbon (VI05 points, from the set-up) a 2 x 4 vertex strip (edge, centre, edge, centre: PACKED ST RGBAQ XYZ2 twice a
 * loop, the tag of VU 0) of the segment's two cross-sections, colours blended along the length from VU 3..11 (x the
 * colour scale VU 73 / 128), ST either the screen position (VU 70 x: the frame copy, as the water) or along the length;
 * a segment with an ADC'd centre is not drawn. The same packets, memory and registers as the translation. */
static int ff12_nribd_exact(NfxVu *v, uint8_t *d, u32 pc, void (*kick)(u32))
{
    if (pc != 0xc5) return -1;
    u32 (*vf)[4] = v->vf;
    u32 *vi = v->vi;
    vi[15] = 0x4a;
    kick(0x4a);
    memcpy(vf[20], M(d, 73), 16);
    memcpy(vf[11], M(d, 70), 16);
    vi[13] = M(d, 72)[0] & 0xFFFF;
    vi[6] = M(d, 32)[0] & 0xFFFF;
    for (int l = 0; l < 4; l++) vf[20][l] = B((float)(int32_t)vf[20][l]);
    v->ireg = 0x3C000000u;
    vf[12][0] = B(0.0f + C(vf[11][2]));
    vf[12][2] = B(0.0f + 1.0f);
    vi[1] = 0x2bc; vi[2] = 0x2bd; vi[3] = 0; vi[9] = 0;
    vf[19][1] = B(0.0f + 0.0f);
    for (int l = 0; l < 4; l++) vf[20][l] = B(C(vf[20][l]) * C(v->ireg));
    vf[12][2] = B(C(vf[12][2]) - C(vf[11][2]));
    v->q = qinv(vf[12][0]);
    vf[24][1] = B(0.0f + 0.0f);
    vf[24][0] = B(0.0f + 1.0f);
    for (int k = 0; k < 9; k++) {
        memcpy(vf[1 + k], M(d, 3 + (u32)k), 16);
        for (int l = 0; l < 4; l++) vf[1 + k][l] = B(C(vf[1 + k][l]) * C(vf[20][l]));
    }
    vf[12][1] = B(0.0f + C(v->q));
    v->q = qinv(vf[12][2]);
    for (int k = 0; k < 9; k++) vf[1 + k][3] = B(C(vf[1 + k][3]) * C(vf[11][3]));
    u32 vi10 = vi[5], vi11 = 0, vi8 = 0, vi7 = vi[7], vi14 = vi[14];
    vf[12][3] = B(1.0f * C(v->q));
    u32 vi12 = M(d, 70)[1] & 0xFFFF;
    memcpy(vf[31], M(d, 71), 16);
    if (!vi12) {
        memcpy(vf[26], M(d, 31), 16);
        vf[24][0] = B(0.0f + C(vf[26][1]));
    }
    vi12 = M(d, 70)[0] & 0xFFFF;
    u32 last_mac_y = 0;
    do {
        const u32 sgn = B(C(vf[11][2]) - C(vf[19][1])) >> 31;
        u32 v2 = vi[2];
        memcpy(M(d, v2 + 1), vf[21], 16); memcpy(M(d, v2 + 7), vf[22], 16); memcpy(M(d, v2 + 13), vf[23], 16); memcpy(M(d, v2 + 19), vf[22], 16);
        vi14 = sgn ? 0x20 : 0;
        vi10 = (vi10 - 1) & 0xFFFF;
        int a0, a1, b0;                            /* (the colours blended: vf21..23 = A + (B - A) x t) */
        if (sgn) {
            vf[18][1] = B(C(vf[19][1]) - C(vf[12][0]));
            vf[18][1] = B(C(vf[18][1]) * C(vf[12][3]));
            a0 = 7; a1 = 8; b0 = 4;                /* vf21 = vf07 - vf04 ... + vf04 */
        } else {
            vf[18][1] = B(C(vf[19][1]) * C(vf[12][1]));
            a0 = 4; a1 = 5; b0 = 1;                /* vf21 = vf04 - vf01 ... + vf01 */
        }
        (void)a1;
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 4; l++) vf[21 + k][l] = B(C(vf[a0 + k][l]) - C(vf[b0 + k][l]));
        memcpy(M(d, v2 + 2), vf[25], 16); memcpy(M(d, v2 + 8), vf[26], 16); memcpy(M(d, v2 + 14), vf[27], 16); memcpy(M(d, v2 + 20), vf[26], 16);
        memcpy(M(d, v2 + 0), vf[15], 16); memcpy(M(d, v2 + 6), vf[16], 16); memcpy(M(d, v2 + 12), vf[17], 16); memcpy(M(d, v2 + 18), vf[16], 16);
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 4; l++) vf[21 + k][l] = B(C(vf[21 + k][l]) * C(vf[18][1]));
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 4; l++) vf[21 + k][l] = B(C(vf[b0 + k][l]) + C(vf[21 + k][l]));
        v->ireg = 0x437F0000u;
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 4; l++) vf[21 + k][l] = vu0_mini(vf[21 + k][l], v->ireg);
        for (int k = 0; k < 3; k++) nv_ftoi(v, 21 + k, 21 + k, 0, NXYZW);
        memcpy(vf[25], M(d, 100 + vi11), 16);
        memcpy(vf[26], M(d, 250 + vi11), 16);
        memcpy(vf[27], M(d, 400 + vi11), 16);
        vi7 = M(d, 250 + vi11)[3] & 0xFFFF;
        vf[26][3] = B(C(vf[25][3]) + C(vf[27][3]));
        v->ireg = 0x3F000000u;
        vi8 = vi7 | vi8;
        vf[26][3] = B(C(vf[26][3]) * C(v->ireg));
        if (vi12) {
            vf[15][2] = B(0.0f + 1.0f);
            v->ireg = 0x44E00000u;
            vf[15][0] = B(C(vf[25][0]) - C(v->ireg)); vf[16][0] = B(C(vf[26][0]) - C(v->ireg)); vf[17][0] = B(C(vf[27][0]) - C(v->ireg));
            vf[16][2] = B(0.0f + 1.0f);
            v->ireg = 0x44E40000u;
            vf[15][1] = B(C(vf[25][1]) - C(v->ireg)); vf[16][1] = B(C(vf[26][1]) - C(v->ireg)); vf[17][1] = B(C(vf[27][1]) - C(v->ireg));
            vf[17][2] = B(0.0f + 1.0f);
            v->ireg = 0x3B000000u;
            for (int k = 0; k < 3; k++) vf[15 + k][0] = B(C(vf[15 + k][0]) * C(v->ireg));
            for (int k = 0; k < 3; k++) vf[15 + k][1] = B(C(vf[15 + k][1]) * C(v->ireg));
            for (int k = 0; k < 3; k++) for (int l = 0; l < 2; l++) vf[15 + k][l] = B(C(vf[15 + k][l]) + C(vf[31][l]));
            for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) vf[15 + k][l] = B(C(vf[15 + k][l]) * C(vf[15 + k][2]));
        } else {
            vf[17][1] = B(0.0f + C(vf[31][1]));
            v->ireg = 0x3F000000u;
            vf[18][3] = B(C(vf[31][3]) * C(v->ireg));
            vf[16][1] = B(0.0f + C(vf[31][1]));
            vf[15][1] = B(0.0f + C(vf[31][1]));
            vf[17][1] = B(C(vf[17][1]) + C(vf[31][3]));
            vf[16][1] = B(C(vf[16][1]) + C(vf[18][3]));
            for (int k = 0; k < 3; k++) vf[15 + k][0] = B(0.0f + C(vf[31][0]));
            vf[18][1] = B(C(vf[24][1]) * C(vf[31][2]));
            vf[15][2] = B(0.0f + C(vf[25][3])); vf[16][2] = B(0.0f + C(vf[26][3])); vf[17][2] = B(0.0f + C(vf[27][3]));
            for (int k = 0; k < 3; k++) vf[15 + k][0] = B(C(vf[15 + k][0]) + C(vf[18][1]));
            for (int k = 0; k < 3; k++) for (int l = 0; l < 2; l++) vf[15 + k][l] = B(C(vf[15 + k][l]) * C(vf[15 + k][2]));
            if (vi[6]) { memcpy(vf[28], vf[15], 16); memcpy(vf[15], vf[17], 16); memcpy(vf[17], vf[28], 16); }
        }
        nv_ftoi(v, 25, 25, 4, NXYZ); nv_ftoi(v, 26, 26, 4, NXYZ); nv_ftoi(v, 27, 27, 4, NXYZ);
        if (!vi8 && vi11) {
            memcpy(M(d, v2 + 4), vf[21], 16); memcpy(M(d, v2 + 10), vf[22], 16); memcpy(M(d, v2 + 16), vf[23], 16); memcpy(M(d, v2 + 22), vf[22], 16);
            memcpy(M(d, v2 + 5), vf[25], 16); memcpy(M(d, v2 + 11), vf[26], 16); memcpy(M(d, v2 + 17), vf[27], 16);
            memcpy(M(d, v2 + 23), vf[26], 16);
            if (vi[13]) {
                memcpy(vf[28], vf[15], 16); memcpy(vf[29], vf[16], 16); memcpy(vf[30], vf[17], 16);
                for (int k = 0; k < 3; k++) vf[15 + k][1] = B(0.0f + C(vf[15 + k][0]));
                vf[15][0] = B(0.0f + C(vf[28][1])); vf[16][0] = B(0.0f + C(vf[29][1])); vf[17][0] = B(0.0f + C(vf[30][1]));
            }
            memcpy(M(d, v2 + 3), vf[15], 16); memcpy(M(d, v2 + 9), vf[16], 16); memcpy(M(d, v2 + 15), vf[17], 16); memcpy(M(d, v2 + 21), vf[16], 16);
            static const u32 w4[8] = {2, 8, 14, 20, 5, 11, 17, 23};
            for (int k = 0; k < 8; k++) M(d, v2 + w4[k])[3] = (k & 1) ? 0 : (vi[4] & 0xFFFF);
            vi[3] = (vi[3] + 4) & 0xFFFF;
            /* the kick subroutine (0x17f) */
            memcpy(vf[20], M(d, 0), 16);
            u32 *t = M(d, vi[1]);
            t[0] = (vi[3] + 0x8000u) & 0xFFFF; t[1] = vf[20][1]; t[2] = vf[20][2]; t[3] = vf[20][3];
            vi[3] = 0;
            u32 nb = vi[1] == 0x2bc ? 0x352 : 0x2bc;
            vi[15] = 0x175;
            kick(vi[1]);
            vi[1] = nb; vi[2] = nb + 1;
        }
        memcpy(vf[28], M(d, 651 + vi11), 16);
        memcpy(vf[29], M(d, 551 + vi11), 16);
        vi11++;
        vi8 = vi7;
        vf[19][1] = B(C(vf[19][1]) + C(vf[28][1]));
        vf[29][1] = B(C(vf[29][1]) * C(vf[24][0]));
        vf[24][1] = B(C(vf[24][1]) + C(vf[29][1]));
        last_mac_y = vf[24][1];
    } while (vi10 != 0);
    vi[7] = vi7; vi[8] = vi8; vi[10] = 0; vi[11] = vi11; vi[12] = vi12; vi[14] = vi14;
    v->qset = 1;
    v->mlast[1] = last_mac_y; v->mmask = NY; v->mset = 1;
    return 0x17f;
}

/* --rib 1 (lane RIBE4, 2026-12-01; the effects rule, in practice exact: the program's own arithmetic): the fire ribbon's
 * drawing entry 0x628 (--nfx 2048's maths) with no VU memory or register write-back and no GIF packets. Each segment's two
 * cross-sections would be a 24-quadword packet (PACKED ST RGBAQ XYZ2, 8 vertices, ADC on the first two of each half);
 * here its vertices are made straight into E4R_STRIPT items - the whole ribbon one strip when the kicks carry ADC on
 * their first two vertices (they do), at most RB_MAXV vertices an item - and handed to the GS side as a record in place of
 * the packets (the header's A+D packet 0x4a is still kicked as before). The set-up (entries 0 and 0xa0) is the
 * translation's (or --nfx 1024's) and leaves the data in VU memory as before. Calls of another shape: the translation. */
#include "ff12_e4rec.h"
#include "ff12_b2.h"
int ff12_rib = -1;
int ff12_rib_own;                                  /* (nfx_init: --nfx 2048 is on for --rib only: other calls are the translation's) */
int ff12_rib_on(void)
{
    if (ff12_rib < 0) { const char *e = getenv("FF12_RIB"); ff12_rib = e ? atoi(e) : FF12_DEF_RIB; }
    return ff12_rib;
}
#define RB_MAXV 336
static E4RVtxT rb_v[RB_MAXV + 8];
static u32 rb_n, rb_any;
static uint64_t rb_st[6];                          /* calls, refused, vertices, records, bytes, segments */
extern uint16_t ff12_gsp_src;
void *ff12_to_e4_begin(uint32_t nb);
void ff12_to_e4_end(void);
static void rb_flush(u32 prim)
{
    if (!rb_n) return;
    const u32 nb = (u32)(sizeof(E4RHdr) + sizeof(E4RItem)) + (u32)sizeof(E4RVtxT) * rb_n;
    uint8_t *b = ff12_to_e4_begin(nb);
    E4RHdr *hd = (E4RHdr *)(void *)b;
    hd->nb = nb; hd->nitem = 1; hd->gsp = ff12_gsp_src; hd->pad = 0;
    E4RItem *it = (E4RItem *)(hd + 1);
    it->type = E4R_STRIPT; it->n = (uint16_t)rb_n; it->prim = prim; it->adc = rb_any; it->pad = rb_v[rb_n - 1].rgba;
    memcpy(it + 1, rb_v, sizeof(E4RVtxT) * rb_n);
    ff12_to_e4_end();
    rb_st[2] += rb_n; rb_st[3]++; rb_st[4] += nb;
    rb_n = 0; rb_any = 0;
}
static void rb_seg(const u32 sg[24][4], u32 r4, u32 prim, int merge)
{
    if (rb_n + 8 > RB_MAXV) rb_flush(prim);
    for (int j = 0; j < 8; j++) {
        const u32 *st = sg[3 * j], *c = sg[3 * j + 1], *p = sg[3 * j + 2];
        E4RVtxT *o = &rb_v[rb_n++];
        const u32 adc = (p[3] >> 15) & 1;
        rb_any |= adc;
        o->xy = (p[0] & 0xFFFF) | (p[1] & 0xFFFF) << 16;
        o->rgba = (c[0] & 255) | (c[1] & 255) << 8 | (c[2] & 255) << 16 | (c[3] & 255) << 24;
        memcpy(&o->s, &st[0], 4); memcpy(&o->t, &st[1], 4); memcpy(&o->q, &st[2], 4);
        o->pad = 0;
        if (r4 == 4) { o->z = (p[2] >> 4) & 0xFFFFFF; o->fl = adc | 2 | ((p[3] >> 4) & 0xFF) << 8; }
        else { o->z = p[2]; o->fl = adc; }
    }
    rb_st[5]++;
    if (!merge) rb_flush(prim);
}
int ff12_nribr_run(NfxVu *v, uint8_t *d, u32 pc, void (*kick)(u32))
{
    if (pc != 0xc5) return -1;
    u32 (*vf)[4] = v->vf;
    u32 *vi = v->vi;
    u32 prim, r4;                                  /* the tag of VU 0: PRE, PACKED, 6 registers (ST RGBAQ XYZ(F)2 twice), a strip */
    {
        const u32 *t = M(d, 0);
        const uint64_t regs = (uint64_t)t[2] | ((uint64_t)t[3] << 32);
        prim = (t[1] >> 15) & 0x7FFu;
        r4 = (u32)(regs >> 8) & 15;
        if (!((t[1] >> 14) & 1) || ((t[1] >> 26) & 3) != 0 || ((t[1] >> 28) & 15) != 6 || (prim & 7) != 4 ||
            (r4 != 4 && r4 != 5) || (regs & 0xFFFFFFu) != (0x12012ull | (uint64_t)r4 << 8 | (uint64_t)r4 << 20)) { rb_st[1]++; return -1; }
    }
    vi[15] = 0x4a;
    kick(0x4a);
    if (ff12_b2_live) ff12_b2_native_other(prim);
    u32 sg[24][4];
    memset(sg, 0, sizeof sg);
    const int merge = (vi[4] & 0x8000u) != 0;      /* (the first two vertices of a kick carry ADC: segments join into one strip item) */
    rb_n = 0; rb_any = 0;
    memcpy(vf[20], M(d, 73), 16);
    memcpy(vf[11], M(d, 70), 16);
    vi[13] = M(d, 72)[0] & 0xFFFF;
    vi[6] = M(d, 32)[0] & 0xFFFF;
    for (int l = 0; l < 4; l++) vf[20][l] = B((float)(int32_t)vf[20][l]);
    v->ireg = 0x3C000000u;
    vf[12][0] = B(0.0f + C(vf[11][2]));
    vf[12][2] = B(0.0f + 1.0f);
    vi[1] = 0x2bc; vi[2] = 0x2bd; vi[3] = 0; vi[9] = 0;
    vf[19][1] = B(0.0f + 0.0f);
    for (int l = 0; l < 4; l++) vf[20][l] = B(C(vf[20][l]) * C(v->ireg));
    vf[12][2] = B(C(vf[12][2]) - C(vf[11][2]));
    v->q = qinv(vf[12][0]);
    vf[24][1] = B(0.0f + 0.0f);
    vf[24][0] = B(0.0f + 1.0f);
    for (int k = 0; k < 9; k++) {
        memcpy(vf[1 + k], M(d, 3 + (u32)k), 16);
        for (int l = 0; l < 4; l++) vf[1 + k][l] = B(C(vf[1 + k][l]) * C(vf[20][l]));
    }
    vf[12][1] = B(0.0f + C(v->q));
    v->q = qinv(vf[12][2]);
    for (int k = 0; k < 9; k++) vf[1 + k][3] = B(C(vf[1 + k][3]) * C(vf[11][3]));
    u32 vi10 = vi[5], vi11 = 0, vi8 = 0, vi7 = vi[7], vi14 = vi[14];
    vf[12][3] = B(1.0f * C(v->q));
    u32 vi12 = M(d, 70)[1] & 0xFFFF;
    memcpy(vf[31], M(d, 71), 16);
    if (!vi12) {
        memcpy(vf[26], M(d, 31), 16);
        vf[24][0] = B(0.0f + C(vf[26][1]));
    }
    vi12 = M(d, 70)[0] & 0xFFFF;
    u32 last_mac_y = 0;
    do {
        const u32 sgn = B(C(vf[11][2]) - C(vf[19][1])) >> 31;
        memcpy(sg[1], vf[21], 16); memcpy(sg[7], vf[22], 16); memcpy(sg[13], vf[23], 16); memcpy(sg[19], vf[22], 16);
        vi14 = sgn ? 0x20 : 0;
        vi10 = (vi10 - 1) & 0xFFFF;
        int a0, a1, b0;                            /* (the colours blended: vf21..23 = A + (B - A) x t) */
        if (sgn) {
            vf[18][1] = B(C(vf[19][1]) - C(vf[12][0]));
            vf[18][1] = B(C(vf[18][1]) * C(vf[12][3]));
            a0 = 7; a1 = 8; b0 = 4;                /* vf21 = vf07 - vf04 ... + vf04 */
        } else {
            vf[18][1] = B(C(vf[19][1]) * C(vf[12][1]));
            a0 = 4; a1 = 5; b0 = 1;                /* vf21 = vf04 - vf01 ... + vf01 */
        }
        (void)a1;
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 4; l++) vf[21 + k][l] = B(C(vf[a0 + k][l]) - C(vf[b0 + k][l]));
        memcpy(sg[2], vf[25], 16); memcpy(sg[8], vf[26], 16); memcpy(sg[14], vf[27], 16); memcpy(sg[20], vf[26], 16);
        memcpy(sg[0], vf[15], 16); memcpy(sg[6], vf[16], 16); memcpy(sg[12], vf[17], 16); memcpy(sg[18], vf[16], 16);
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 4; l++) vf[21 + k][l] = B(C(vf[21 + k][l]) * C(vf[18][1]));
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 4; l++) vf[21 + k][l] = B(C(vf[b0 + k][l]) + C(vf[21 + k][l]));
        v->ireg = 0x437F0000u;
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 4; l++) vf[21 + k][l] = vu0_mini(vf[21 + k][l], v->ireg);
        for (int k = 0; k < 3; k++) nv_ftoi(v, 21 + k, 21 + k, 0, NXYZW);
        memcpy(vf[25], M(d, 100 + vi11), 16);
        memcpy(vf[26], M(d, 250 + vi11), 16);
        memcpy(vf[27], M(d, 400 + vi11), 16);
        vi7 = M(d, 250 + vi11)[3] & 0xFFFF;
        vf[26][3] = B(C(vf[25][3]) + C(vf[27][3]));
        v->ireg = 0x3F000000u;
        vi8 = vi7 | vi8;
        vf[26][3] = B(C(vf[26][3]) * C(v->ireg));
        if (vi12) {
            vf[15][2] = B(0.0f + 1.0f);
            v->ireg = 0x44E00000u;
            vf[15][0] = B(C(vf[25][0]) - C(v->ireg)); vf[16][0] = B(C(vf[26][0]) - C(v->ireg)); vf[17][0] = B(C(vf[27][0]) - C(v->ireg));
            vf[16][2] = B(0.0f + 1.0f);
            v->ireg = 0x44E40000u;
            vf[15][1] = B(C(vf[25][1]) - C(v->ireg)); vf[16][1] = B(C(vf[26][1]) - C(v->ireg)); vf[17][1] = B(C(vf[27][1]) - C(v->ireg));
            vf[17][2] = B(0.0f + 1.0f);
            v->ireg = 0x3B000000u;
            for (int k = 0; k < 3; k++) vf[15 + k][0] = B(C(vf[15 + k][0]) * C(v->ireg));
            for (int k = 0; k < 3; k++) vf[15 + k][1] = B(C(vf[15 + k][1]) * C(v->ireg));
            for (int k = 0; k < 3; k++) for (int l = 0; l < 2; l++) vf[15 + k][l] = B(C(vf[15 + k][l]) + C(vf[31][l]));
            for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) vf[15 + k][l] = B(C(vf[15 + k][l]) * C(vf[15 + k][2]));
        } else {
            vf[17][1] = B(0.0f + C(vf[31][1]));
            v->ireg = 0x3F000000u;
            vf[18][3] = B(C(vf[31][3]) * C(v->ireg));
            vf[16][1] = B(0.0f + C(vf[31][1]));
            vf[15][1] = B(0.0f + C(vf[31][1]));
            vf[17][1] = B(C(vf[17][1]) + C(vf[31][3]));
            vf[16][1] = B(C(vf[16][1]) + C(vf[18][3]));
            for (int k = 0; k < 3; k++) vf[15 + k][0] = B(0.0f + C(vf[31][0]));
            vf[18][1] = B(C(vf[24][1]) * C(vf[31][2]));
            vf[15][2] = B(0.0f + C(vf[25][3])); vf[16][2] = B(0.0f + C(vf[26][3])); vf[17][2] = B(0.0f + C(vf[27][3]));
            for (int k = 0; k < 3; k++) vf[15 + k][0] = B(C(vf[15 + k][0]) + C(vf[18][1]));
            for (int k = 0; k < 3; k++) for (int l = 0; l < 2; l++) vf[15 + k][l] = B(C(vf[15 + k][l]) * C(vf[15 + k][2]));
            if (vi[6]) { memcpy(vf[28], vf[15], 16); memcpy(vf[15], vf[17], 16); memcpy(vf[17], vf[28], 16); }
        }
        nv_ftoi(v, 25, 25, 4, NXYZ); nv_ftoi(v, 26, 26, 4, NXYZ); nv_ftoi(v, 27, 27, 4, NXYZ);
        if (!vi8 && vi11) {
            memcpy(sg[4], vf[21], 16); memcpy(sg[10], vf[22], 16); memcpy(sg[16], vf[23], 16); memcpy(sg[22], vf[22], 16);
            memcpy(sg[5], vf[25], 16); memcpy(sg[11], vf[26], 16); memcpy(sg[17], vf[27], 16);
            memcpy(sg[23], vf[26], 16);
            if (vi[13]) {
                memcpy(vf[28], vf[15], 16); memcpy(vf[29], vf[16], 16); memcpy(vf[30], vf[17], 16);
                for (int k = 0; k < 3; k++) vf[15 + k][1] = B(0.0f + C(vf[15 + k][0]));
                vf[15][0] = B(0.0f + C(vf[28][1])); vf[16][0] = B(0.0f + C(vf[29][1])); vf[17][0] = B(0.0f + C(vf[30][1]));
            }
            memcpy(sg[3], vf[15], 16); memcpy(sg[9], vf[16], 16); memcpy(sg[15], vf[17], 16); memcpy(sg[21], vf[16], 16);
            static const u32 w4[8] = {2, 8, 14, 20, 5, 11, 17, 23};
            for (int k = 0; k < 8; k++) sg[w4[k]][3] = (k & 1) ? 0 : (vi[4] & 0xFFFF);
            vi[3] = (vi[3] + 4) & 0xFFFF;
            /* the kick subroutine (0x17f): the packet's 8 vertices as STRIPT vertices */
            vi[3] = 0;
            u32 nb = vi[1] == 0x2bc ? 0x352 : 0x2bc;
            vi[15] = 0x175;
            rb_seg(sg, r4, prim, merge);
            vi[1] = nb; vi[2] = nb + 1;
        }
        memcpy(vf[28], M(d, 651 + vi11), 16);
        memcpy(vf[29], M(d, 551 + vi11), 16);
        vi11++;
        vi8 = vi7;
        vf[19][1] = B(C(vf[19][1]) + C(vf[28][1]));
        vf[29][1] = B(C(vf[29][1]) * C(vf[24][0]));
        vf[24][1] = B(C(vf[24][1]) + C(vf[29][1]));
        last_mac_y = vf[24][1];
    } while (vi10 != 0);
    rb_flush(prim);
    vi[7] = vi7; vi[8] = vi8; vi[10] = 0; vi[11] = vi11; vi[12] = vi12; vi[14] = vi14;
    v->qset = 1;
    v->mlast[1] = last_mac_y; v->mmask = NY; v->mset = 1;
    return 0x17f;
}

int ff12_nribd_run(NfxVu *v, uint8_t *d, u32 pc, void (*kick)(u32))
{
    if (ff12_rib_on() & 1) {
        int r = ff12_nribr_run(v, d, pc, kick);
        if (r >= 0 || ff12_rib_own) {
            if (r >= 0) {
                rb_st[0]++;
                static uint64_t lf;
                if (hle_frame >= lf + 600) {
                    lf = hle_frame;
                    LOG("RIB f%llu: --rib %d fire ribbon strips as STRIPT records: calls %llu, segments %llu, vertices %llu, records %llu, bytes %llu; refused %llu\n",
                        (unsigned long long)hle_frame, ff12_rib, (unsigned long long)rb_st[0], (unsigned long long)rb_st[5],
                        (unsigned long long)rb_st[2], (unsigned long long)rb_st[3], (unsigned long long)rb_st[4], (unsigned long long)rb_st[1]);
                }
            }
            return r;
        }
    }
    return ff12_nribd_exact(v, d, pc, kick);
}
