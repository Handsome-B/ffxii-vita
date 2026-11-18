/* ff12_c2.c - agent crowd2 (2026-10-31): measurement wrappers around guest functions of the crowd's game thread.
 * work/crowd2/CROWD2.md.
 *
 * Under the v4 translation the eeprof sampler cannot name a guest function without a loop running (r31 is a C local
 * in v4 code, so its "by r31" samples go to whatever last wrote c->r[31]; callers / inclusive numbers are not usable).
 * These hooks run the original (GUEST_FN) inside an eeprof zone (ff12_eep_sub, reported in the "EEPROF nenv" line as
 * "c2 <name>"), so a window's samples inside the call - minus the pack's own zones nested in it (nanim, nchar, ...),
 * which replace the zone while they run - are the function's inclusive guest time. Nothing else changes: same calls,
 * same registers, same memory, no back-edges added. */
#include "ff12_defaults.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_eep.h"

typedef uint32_t u32;
typedef uint64_t u64;
int ff12_nfast_mode(void);
void GUEST_FN(ff12_c2_objupd)(R5900Ctx *c);
static inline float U_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 B_(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static inline float gf(u32 a) { return U_(gw(a)); }
static inline void sf(u32 a, float v) { sw_(a, B_(v)); }
static inline void be_at(R5900Ctx *c, u32 a) { hle_where = a; if (++hle_backedge_count >= RC_BACKEDGE_PERIOD) hle_backedge_slow(c); }
static inline u64 sx(u32 v) { return (u64)(int64_t)(int32_t)v; }

static u64 w_cnt[8];                               /* calls per wrapper (host stats) */
#define C2_WRAP(name, zone) \
    void GUEST_FN(name)(R5900Ctx *c); \
    HLE_FN(name) { w_cnt[(zone) - EEP_S_C2_OBJ]++; uint8_t z_ = ff12_eep_sub; ff12_eep_sub = (zone); GUEST_FN(name)(c); ff12_eep_sub = z_; }

/* (crowd3: --nhalf asks whether a bone loop is the bone pass's - fn_001b0f48 -> fn_001af1a8 -> fn_001ae768 - or an
   on-demand update from game logic; under v4 / v5 c->r[31] cannot tell, these two wrappers do) */
int ff12_c2_recpass;                               /* 1: inside fn_001af1a8 called by the bone pass itself */
static int c2_bpass, c2_recdepth;
void GUEST_FN(ff12_c2_bonepass)(R5900Ctx *c);
HLE_FN(ff12_c2_bonepass)                            /* fn_001b0f48: the bone pass over the instance records */
{
    w_cnt[EEP_S_C2_BPASS - EEP_S_C2_OBJ]++; uint8_t z_ = ff12_eep_sub; ff12_eep_sub = EEP_S_C2_BPASS;
    c2_bpass++;
    GUEST_FN(ff12_c2_bonepass)(c);
    c2_bpass--;
    ff12_eep_sub = z_;
}
void GUEST_FN(ff12_c2_bonerec)(R5900Ctx *c);
HLE_FN(ff12_c2_bonerec)                             /* fn_001af1a8: one record's pre family, bone loop, post family */
{
    w_cnt[EEP_S_C2_REC - EEP_S_C2_OBJ]++; uint8_t z_ = ff12_eep_sub; ff12_eep_sub = EEP_S_C2_REC;
    int was = ff12_c2_recpass;
    ff12_c2_recpass = c2_bpass > 0 && c2_recdepth == 0;
    c2_recdepth++;
    GUEST_FN(ff12_c2_bonerec)(c);
    c2_recdepth--;
    ff12_c2_recpass = was;
    ff12_eep_sub = z_;
}
C2_WRAP(ff12_c2_npcai, EEP_S_C2_AI)                 /* fn_001f9ff0: an NPC's behaviour step (script VM fn_001f8258, ...) */
C2_WRAP(ff12_c2_3da670, EEP_S_C2_3DA)               /* fn_003da670: (calls fn_003da340 / fn_003daa08) */
C2_WRAP(ff12_c2_animpass, EEP_S_C2_APASS)           /* fn_002633d0: the animation pass (fn_001a4be8 per object) */
/* (--natx's generated unit names the translated bodies of these three as fn_<addr>__ynguest: now the hooks' originals;
   hooked functions are not natx natives - lists/natives.txt drops them, ff12_natx_list.h keeps them) */
void fn_00259998__ynguest(R5900Ctx *c) { GUEST_FN(ff12_c2_objupd)(c); }
void fn_001b0f48__ynguest(R5900Ctx *c) { GUEST_FN(ff12_c2_bonepass)(c); }
void fn_001af1a8__ynguest(R5900Ctx *c) { GUEST_FN(ff12_c2_bonerec)(c); }

/* ---- --nfast bit 7 (128): fn_00259998 (the object update: per animated element of the list at 0x4a70b0, its time
   (+44, step +48, range +36..+40, flags +52: 1 on, 2 loop, 4 clamped, 8 ...), its channels (+16, 16 bytes: curve,
   time, value, key) by their Hermite keys, then its objects (+20, 224 bytes): the channel values into the translation
   +112, the rotations +96..+104 (degrees -> radians, or radians; wrapped to [-pi, pi]) and the scale +128, the
   object's matrix +0..+63 = scale x (rotations X, Y, Z of the identity) with the translation) as native C: the same
   float operations in the same order, the same stores, the same back-edges; the rotations through the libvu0 hooks
   (--nfast 16) on the original's stack frame as the original calls them. */
void hle_fn_ff12_nfast_rotx(R5900Ctx *c);
void hle_fn_ff12_nfast_roty(R5900Ctx *c);
void hle_fn_ff12_nfast_rotz(R5900Ctx *c);
static u64 ou_cnt[3];                              /* native calls, elements, objects */
static inline float wrap_pi(R5900Ctx *c, float f0, u32 be1, u32 be2)
{
    const float pi = U_(0x40490fdau), mpi = U_(0xc0490fdau), tpi = U_(0x40c90fdau);
    if (f0 < mpi) { f0 = f0 + tpi; while (f0 < mpi) { f0 = f0 + tpi; be_at(c, be1); } }
    if (pi < f0) { f0 = f0 - tpi; while (pi < f0) { f0 = f0 - tpi; be_at(c, be2); } }
    return f0;
}
/* --objpf 1 (batch 3 J3): cache hints for objupd_native (reads only: exact). The ~290 objects (224 bytes) and their
   elements' records were last touched a frame ago. Per element i: element i + 2's record; element i + 1's record
   (prefetched one element ago) gives its channel records and its first two objects. Per object o: object o + 2. */
extern int ff12_objpf;
static inline void pf_lines(u32 a, u32 n)
{
    for (u32 x = a & ~31u; x < a + n; x += 32) __builtin_prefetch(hle_ram + (x & (HLE_RAM_SIZE - 1)));
}
static void objupd_pf(u32 el, int32_t i, int32_t n)
{
    if (i + 2 < n) pf_lines(el + 112u, 56u);
    if (i + 1 >= n) return;
    const u32 e1 = el + 56u;
    const int32_t nch = (int16_t)gh(e1 + 24), nob = (int16_t)gh(e1 + 26);
    if (nch > 0 && nch <= 64) pf_lines(gw(e1 + 16), 16u * (u32)nch);
    if (nob > 0) pf_lines(gw(e1 + 20), nob > 1 ? 448u : 224u);
}
static void objupd_native(R5900Ctx *c)
{
    const u32 sp0 = (u32)c->r[29].d[0], sp = sp0 - 208, L = 0x004a70b0u;
    const u64 s16 = c->r[16].d[0], s17 = c->r[17].d[0], s18 = c->r[18].d[0], s19 = c->r[19].d[0], s20 = c->r[20].d[0],
              s21 = c->r[21].d[0], s22 = c->r[22].d[0], s23 = c->r[23].d[0], s30 = c->r[30].d[0], ra = c->r[31].d[0];
    u32 fs[5];
    for (int i = 0; i < 5; i++) fs[i] = c->fpr[20 + i].u;
    ou_cnt[0]++;
    if (!gw(L + 16)) goto out;
    c->r[29].d[0] = sx(sp); c->r[31].d[0] = sx(0x002599f0u); c->r[30].d[0] = 0;
    rc_dispatch(c, 0x00266730u);
    const u64 mask = c->r[2].d[0];
    int32_t n = (int32_t)gw(L);
    if (n <= 0) goto out;
    for (int32_t i = 0; i < n;) {
        const u32 el = gw(L + 12) + 56u * (u32)i;
        if (ff12_objpf) objupd_pf(el, i, n);       /* (--objpf, batch 3 J3) */
        u32 fl = gw(el + 52);
        if (fl & 1) {
            const float dt = gf(el + 48);
            int skip = 0;
            if (!(fl & 8) && !(U_(0x3a83126eu) < U_(B_(dt) & 0x7fffffffu))) skip = 1;
            if (!skip) {
                const u32 f2r = gw(el + 40), f3r = gw(el + 36);
                const float tnew = gf(el + 44) + dt, f2 = U_(f2r), f3 = U_(f3r);
                fl &= ~0xcu;
                sw_(el + 52, fl);
                sf(el + 44, tnew);
                const float len = f2 - f3;
                int clampchk = 1;
                if (((fl >> 1) & 1) == 1 && 1.0f <= len) {
                    if (f2 <= tnew) { sf(el + 44, tnew - len); clampchk = 0; }
                    else if (tnew < f3) { sf(el + 44, tnew + len); clampchk = 0; }
                    else clampchk = 0;     /* (in range: no clamp) */
                }
                if (clampchk) {
                    const float t = gf(el + 44);
                    if (f2 <= t) { sf(el + 44, f2); sw_(el + 52, gw(el + 52) | 4); }
                    else if (t < f3) { sf(el + 44, f3); sw_(el + 52, gw(el + 52) | 4); }
                }
                int32_t id = (int16_t)gh(gw(el + 4) + 42);
                if (id >= 257 && (mask & (1ull << ((u32)(id - 256) & 63)))) skip = 1;
            }
            if (!skip) {
                ou_cnt[1]++;
                const int32_t nch = (int16_t)gh(el + 24);
                const u32 chs = gw(el + 16);
                for (int32_t k = 0; k < nch; k++) {
                    const u32 ch = chs + 16u * (u32)k, cv = gw(ch);
                    const float dtk = gf(el + 48);
                    const int32_t nk = (int32_t)gw(cv);
                    const u32 keys = cv + 16;
                    const int32_t r8 = nk - 1;
                    const float f5 = gf(ch + 4) + dtk;
                    float a = gf(keys), b = gf(keys + 16u * (u32)r8);
                    sf(ch + 4, f5);
                    if (a < gf(el + 36)) a = gf(el + 36);
                    if (gf(el + 40) < b) b = gf(el + 40);
                    const float len = b - a;
                    const int loop = ((gw(el + 52) >> 1) & 1) == 1;
                    if (0.0f < dtk) {
                        if (loop && 1.0f <= len) {
                            if (b <= f5) { sw_(ch + 12, 0); sf(ch + 4, f5 - len); }
                        } else if (b <= gf(ch + 4)) sf(ch + 4, b);
                    } else {
                        if (loop && 1.0f <= len) {
                            if (f5 < a) { sw_(ch + 12, (u32)r8); sf(ch + 4, f5 + len); }
                        } else if (gf(ch + 4) < a) sf(ch + 4, a);
                    }
                    int32_t r5 = (int32_t)gw(ch + 12);
                    if (r5 < r8) {
                        const float t = gf(ch + 4);
                        if (!(t <= gf(keys + 16u * (u32)r5 + 16))) {
                            for (int32_t r4 = r5 + 1;; ) {
                                r5 = r4; sw_(ch + 12, (u32)r4);
                                if (!(r4 < r8)) break;
                                if (t <= gf(keys + 16u * (u32)r4 + 16)) break;
                                r4 = r5 + 1;
                                be_at(c, 0x00259c90u);
                            }
                        }
                    }
                    if (r5 > 0) {
                        const float t = gf(ch + 4);
                        if (!(gf(keys + 16u * (u32)r5) <= t)) {
                            for (int32_t r3 = r5 - 1;; ) {
                                r5 = r3; sw_(ch + 12, (u32)r3);
                                if (r3 <= 0) break;
                                if (gf(keys + 16u * (u32)r3) <= t) break;
                                r3 = r5 - 1;
                                be_at(c, 0x00259ce0u);
                            }
                        }
                    }
                    const u32 k0 = keys + 16u * (u32)r5;
                    sw_(ch + 8, gw(k0 + 4));
                    u32 k1 = 0;
                    if (nk >= 2) {
                        if (r5 == 0) { if (gf(k0) < gf(ch + 4)) k1 = k0 + 16; }
                        else if (r5 < r8) k1 = k0 + 16;
                    }
                    if (k1) {                              /* (the Hermite segment) */
                        const float t0 = gf(k0), d = gf(k1) - t0, tt = gf(ch + 4) - t0;
                        const float v0 = gf(k0 + 4), o5 = gf(k0 + 12), i2 = gf(k1 + 8), v1 = gf(k1 + 4);
                        const float s = (B_(d) & 0x7f800000u) == 0 ? U_(((B_(tt) ^ B_(d)) & 0x80000000u) | 0x7f7fffffu) : tt / d;
                        const float dv = v0 - v1, sm1 = s - 1.0f;
                        float f2 = s * i2, f0 = s * s;
                        const float f5b = sm1 * o5;
                        float f1 = sm1 + sm1;
                        f2 = f2 + f5b;
                        f1 = f1 - 1.0f;
                        f2 = f2 * sm1;
                        f0 = f0 * f1;
                        f2 = f2 * tt;
                        f0 = f0 * dv;
                        sf(ch + 8, (v0 + f2) + f0);
                    }
                    if (k + 1 < nch) be_at(c, 0x00259b54u);
                }
                const int32_t nob = (int16_t)gh(el + 26);
                const float pi = U_(0x40490fdau), d180 = U_(0x43340000u);
                for (int32_t o = 0; o < nob; o++) {
                    const u32 ob = gw(el + 20) + 224u * (u32)o;
                    if (ff12_objpf && o + 2 < nob) pf_lines(ob + 448u, 224u);   /* (--objpf: object o + 2) */
                    ou_cnt[2]++;
                    u32 p;
                    if ((p = gw(ob + 188))) sw_(ob + 112, gw(p));
                    if ((p = gw(ob + 192))) sw_(ob + 116, gw(p));
                    if ((p = gw(ob + 196))) sw_(ob + 120, gw(p));
                    if ((p = gw(ob + 176))) sf(ob + 96, wrap_pi(c, (gf(p) * pi) / d180, 0x00259ea0u, 0x00259ed8u));
                    if ((p = gw(ob + 180))) sf(ob + 100, wrap_pi(c, (gf(p) * pi) / d180, 0x00259f38u, 0x00259f70u));
                    if ((p = gw(ob + 184))) sf(ob + 104, wrap_pi(c, (gf(p) * pi) / d180, 0x00259fd0u, 0x0025a008u));
                    if ((p = gw(ob + 200))) sw_(ob + 128, gw(p));
                    if ((p = gw(ob + 204))) sw_(ob + 132, gw(p));
                    if ((p = gw(ob + 208))) sw_(ob + 136, gw(p));
                    if ((p = gw(ob + 212))) sf(ob + 96, wrap_pi(c, gf(p), 0x0025a090u, 0x0025a0c8u));
                    if ((p = gw(ob + 216))) sf(ob + 100, wrap_pi(c, gf(p), 0x0025a118u, 0x0025a150u));
                    if ((p = gw(ob + 220))) sf(ob + 104, wrap_pi(c, gf(p), 0x0025a1a0u, 0x0025a1e0u));
                    /* the identity on the stack, rotated X, Y, Z by the libvu0 calls (as the original makes them) */
                    static const float I4[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
                    memcpy(hle_ram + (sp & (HLE_RAM_SIZE - 1)), I4, 64);
                    static const u32 rra[3] = {0x0025a240u, 0x0025a258u, 0x0025a270u};
                    void (*const rf[3])(R5900Ctx *) = {hle_fn_ff12_nfast_rotx, hle_fn_ff12_nfast_roty, hle_fn_ff12_nfast_rotz};
                    for (int q = 0; q < 3; q++) {
                        const u32 ang = gw(ob + 96 + 4u * (u32)q);
                        if (!(ang & 0x7f800000u)) continue;   /* (F(angle) == 0: zero or denormal) */
                        c->r[4].d[0] = sx(sp); c->r[5].d[0] = sx(sp); c->fpr[12].u = ang; c->r[31].d[0] = sx(rra[q]);
                        c->r[29].d[0] = sx(sp);
                        rf[q](c);
                    }
                    float R[4][4], T[4], S[4], M[4][4];
                    memcpy(R, hle_ram + (sp & (HLE_RAM_SIZE - 1)), 64);
                    memcpy(T, hle_ram + ((ob + 112) & (HLE_RAM_SIZE - 1)), 16);
                    memcpy(S, hle_ram + ((ob + 128) & (HLE_RAM_SIZE - 1)), 16);
                    for (int j = 0; j < 4; j++)
                        for (int l = 0; l < 4; l++) {
                            float v = (l == 0 ? 1.0f : 0.0f) * R[j][0];
                            v = v + (l == 1 ? 1.0f : 0.0f) * R[j][1];
                            v = v + (l == 2 ? 1.0f : 0.0f) * R[j][2];
                            v = v + T[l] * R[j][3];
                            M[j][l] = v * S[j];
                        }
                    memcpy(hle_ram + (ob & (HLE_RAM_SIZE - 1)), M, 64);
                    if ((int16_t)gh(el + 28) == 0) memcpy(hle_ram + 0x004a7ea0u, hle_ram + ((ob + 80) & (HLE_RAM_SIZE - 1)), 16);
                    if (o + 1 < (int32_t)(int16_t)gh(el + 26)) be_at(c, 0x00259e20u);
                }
            }
        }
        sw_(el + 48, 0);
        i++;
        if (!(i < (int32_t)gw(L))) break;
        be_at(c, 0x00259a10u);
    }
out:
    c->r[16].d[0] = s16; c->r[17].d[0] = s17; c->r[18].d[0] = s18; c->r[19].d[0] = s19; c->r[20].d[0] = s20;
    c->r[21].d[0] = s21; c->r[22].d[0] = s22; c->r[23].d[0] = s23; c->r[30].d[0] = s30; c->r[31].d[0] = ra;
    c->r[29].d[0] = sx(sp0);
    for (int i = 0; i < 5; i++) c->fpr[20 + i].u = fs[i];
}
void GUEST_FN(ff12_c2_objupd)(R5900Ctx *c);
HLE_FN(ff12_c2_objupd)                              /* fn_00259998 */
{
    uint8_t z_ = ff12_eep_sub;
    ff12_eep_sub = EEP_S_C2_OBJ;
    if (!(ff12_nfast_mode() & 128)) { w_cnt[0]++; GUEST_FN(ff12_c2_objupd)(c); ff12_eep_sub = z_; return; }
#ifndef HLE_VITA
    /* (host) FF12_OBJUPD_CHK=N: every N-th call native on the side, then the original from the same state; RAM outside
       the 4 KB below sp and the back-edges compared */
    static int chk = -1;
    if (chk < 0) { const char *e = getenv("FF12_OBJUPD_CHK"); chk = e ? atoi(e) : 0; }
    static u64 k_[4];                              /* checked, RAM differs, back-edges differ, words differing */
    static uint8_t *snap, *nat;
    if (chk > 0 && ou_cnt[0] % (u64)chk == 0) {
        if (!snap) { snap = malloc(HLE_RAM_SIZE); nat = malloc(HLE_RAM_SIZE); }
        memcpy(snap, hle_ram, HLE_RAM_SIZE);
        R5900Ctx save = *c;
        u32 bec = hle_backedge_count, wh = hle_where;
        u64 vt = hle_vtime, sb = hle_stat_backedges;
        int ii = hle_in_intr;
        hle_in_intr = 1;
        objupd_native(c);
        u64 be_n = (hle_stat_backedges - sb) + hle_backedge_count - bec;
        memcpy(nat, hle_ram, HLE_RAM_SIZE);
        memcpy(hle_ram, snap, HLE_RAM_SIZE);
        *c = save;
        hle_backedge_count = bec; hle_where = wh; hle_vtime = vt; hle_stat_backedges = sb;
        GUEST_FN(ff12_c2_objupd)(c);
        hle_in_intr = ii;
        u64 be_o = (hle_stat_backedges - sb) + hle_backedge_count - bec;
        k_[0]++;
        const u32 sp0 = (u32)save.r[29].d[0], slo = sp0 - 4096;
        u64 nd = 0; u32 first = 0, fa = 0, fb = 0;
        for (size_t i = 0; i < HLE_RAM_SIZE; i += 65536) {
            if (!memcmp(nat + i, hle_ram + i, 65536)) continue;
            for (size_t k = i; k < i + 65536; k += 4) {
                if (k >= slo && k < sp0) continue;
                u32 x, y; memcpy(&x, nat + k, 4); memcpy(&y, hle_ram + k, 4);
                if (x != y) { if (!nd) { first = (u32)k; fa = x; fb = y; } nd++; }
            }
        }
        static unsigned nl;
        if (nd) { k_[1]++; k_[3] += nd; if (nl++ < 20) LOG("OBJUPD check f%llu: %llu words differ, first %08x: native %08x original %08x\n", (unsigned long long)hle_frame, (unsigned long long)nd, first, fa, fb); }
        if (be_n != be_o) { k_[2]++; if (nl++ < 20) LOG("OBJUPD check f%llu: back-edges native %llu original %llu\n", (unsigned long long)hle_frame, (unsigned long long)be_n, (unsigned long long)be_o); }
        if (k_[0] % 500 == 0) LOG("OBJUPD check f%llu: calls checked %llu, RAM differs %llu (%llu words), back-edges differ %llu; elements %llu, objects %llu\n",
                                  (unsigned long long)hle_frame, (unsigned long long)k_[0], (unsigned long long)k_[1], (unsigned long long)k_[3],
                                  (unsigned long long)k_[2], (unsigned long long)ou_cnt[1], (unsigned long long)ou_cnt[2]);
        ff12_eep_sub = z_;
        return;
    }
#endif
    objupd_native(c);
    ff12_eep_sub = z_;
}

void ff12_c2_stats(void)
{
    static u64 last;
    if (hle_frame < last + 600) return;
    last = hle_frame;
    if (ou_cnt[0] || w_cnt[1])
        LOG("C2 f%llu: calls: object update %llu (native %llu: elements %llu, objects %llu), bone pass %llu, bone records %llu, "
            "NPC steps %llu, 3da670 %llu, animation passes %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)(w_cnt[0] + ou_cnt[0]), (unsigned long long)ou_cnt[0], (unsigned long long)ou_cnt[1],
            (unsigned long long)ou_cnt[2], (unsigned long long)w_cnt[1], (unsigned long long)w_cnt[2],
            (unsigned long long)w_cnt[3], (unsigned long long)w_cnt[4], (unsigned long long)w_cnt[5]);
}
