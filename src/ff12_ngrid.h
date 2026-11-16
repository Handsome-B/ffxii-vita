/* ff12_ngrid.h - --ngrid N (ff12_ngrid.c): the FMAC lane of the --ngrid natives (tools/ff12_ngen.py output includes it
 * after main.h and maps vu0_fmac1 to ng_fmac1). Same operations, same order as the runtime's vu0_fmac1 (r5900_rt.h).
 * Vita: the operand clamp is the exponent-255 test only and the result clamp is dropped - the game thread runs the VFP
 * with flush-to-zero and round toward zero (core hle_vita.c), so a denormal operand already reads as the zero of its
 * sign, and from clamped operands no result can be an infinity, a NaN or a denormal (crowdee's device check of the same
 * shortcut, 2026-10-29: 1.38 M calls, 0 different). Host: exactly vu0_fmac1 (no flush-to-zero there). */
#ifndef FF12_NGRID_H
#define FF12_NGRID_H
#ifdef HLE_VITA
static inline __attribute__((always_inline)) uint32_t ng_cl(uint32_t x)
{
    return __builtin_expect((x & 0x7F800000u) == 0x7F800000u, 0) ? (x & 0x80000000u) | F_FMAX : x;
}
static inline __attribute__((always_inline)) uint32_t ng_fmac1(int op, uint32_t a, uint32_t s, uint32_t t, unsigned cl, int fast)
{
    (void)fast;
    float x = u2f((cl & 1) ? s : ng_cl(s)), y = u2f((cl & 2) ? t : ng_cl(t)), r;
    if (op == VU0_ADD) r = x + y;
    else if (op == VU0_SUB) r = x - y;
    else if (op == VU0_MUL) r = x * y;
    else {
        float p = x * y, z = u2f((cl & 4) ? a : ng_cl(a));
        r = op == VU0_MADD ? z + p : z - p;
    }
    return f2u(r);
}
#else
#define ng_fmac1 vu0_fmac1
#endif
#endif
