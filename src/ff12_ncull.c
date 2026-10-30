/* ff12_ncull.c - --ncull N: the environment cull fn_00267ad8 (the map object's method +0xfc, run from the game
   update; ENGINE_MAP 3.4, saved disassembly work/c_research/d_267ad8.txt) in native C.

   What it does (K, the disassembly; the C below keeps its order, its guest calls and its back-edges):
   1. obj+0x114 = 0: only obj+0x19c = 1. Else the camera blocks 0x004a7170 (0x60 bytes) / 0x004a71d0 (0xc0) and the
      view -> world matrix 0x004a7a50 are copied to its stack frame (the callees read them there); it waits for D8 idle
      (0x1000d000), sends one VIF0 packet (the qw at 0x005273d0) through the P2 context 0x004a7bc8 (fn_0025d610 /
      fn_0025d6a0 / fn_0025d6d0); views flagged dirty (0x004a70bc + 56 n, +52 bit 4, cleared) get every item's per-view
      test fn_0025a6d8 into instance +0x50; obj+0x154's LOD cache is reset to -1; the fade groups (fn_0025fc50 on
      obj+0x40) step their alphas; per material (obj+0x188 of them, 208 bytes): range, fn_0026e6d0, fn_0026dda8, the
      three VU0 micro calls (VCALLMSR 0x8b8: a matrix product, its result stored at the next call's set-up),
      fn_0026c6c8, fn_0045ea54 (clears the material's per-node byte array); two frustum vectors, fn_0026e548 (the view
      matrix into VF24-VF27).
   2. Per item (obj+0x128 of them; records 48 bytes at obj+0x12c, instances 96 bytes at obj+0x150): group mask
      (fn_00266730), flag bits, material fade (+188 < 0.1), the per-node depth test for flag bit 30 (VU0 macro
      transform, the result cached per node in the material's byte array), instance +0x58 = its matrix (an animated
      instance: a VU0 micro call node x local, stored into the instance), the LOD choice (obj+0x154 cache, thresholds
      at obj+0x138 + 48 g + 32), the depth test, the item index appended to pass list (flag bit 14), the billboard
      kinds 1-4 (instance matrix = matrix x a camera-facing basis) and the "last seen" item per node group
      (0x004a8234 + 2 g, g < 32).
   3. Per pass list, groups of 8: the VIF0 packet (material matrix when the slot's material changed, world matrix,
      mesh box), UNPACK + ITOP + MSCAL 0; VI01 after sceDmaSync = the group's 2-bit box codes into the pass's
      visibility halfwords (fn_0025d6a0 swap, fn_0025d7d0 sync, fn_0025d6d0 send: the same calls as the original, so
      DMA, VIF0, VU0 and virtual time see exactly what they saw; the box tests run where they ran - --vu0cull does them
      in C). Then obj+0x19c = 1, v0 = 1.

   Exactness: the same guest memory writes in the same order (pass lists and counts, visibility halfwords, instance
   matrices and +0x58, per-node bytes, LOD cache, last-seen serials, fade values, material blocks, view flags, the
   P2 packets), the same guest calls with the same arguments, the VU0 macro operations through the runtime's own
   helpers (r5900_rt.h: the same float operations in the same order under the game thread's FPU mode), the same
   back-edges at the same points (RC_BACKEDGE_AT: virtual time and interrupt delivery as the original). Not kept:
   the frame's scratch slots below the caller's sp the original only writes and reads back at once (its register
   spills, the transforms' stores at sp+912 / 928 / 944) - dead stack. The item loop's depth transforms compute only
   the lane they compare (w) and leave the full transform pending until something else touches the VU0 registers
   (a micro call, a billboard product, the loop's end), so VF01, VF04-VF11 and ACC end as the original leaves them.

   --ncull 5: as 1, and the box tests are not run on VU0 for every group but the call's last: VI01 is computed here
   from the packet (ff12_vu0cull_vi01: the exact box_code / box_code_neon of --vu0cull), and the group's kick still
   goes through the guest's fn_0025d6a0 / fn_0025d7d0 / fn_0025d6d0 - their MMIO accesses (safe points, charges),
   FlushCache syscall, DMA registers, the channel 0 completion (hle_dmac_raise and its back-edge effect) - with only
   its VIF0 data not parsed: ff12_vif0.c applies the packet's effect (CL / WL, the UNPACK into VU0 data memory, ITOP,
   the MSCAL's counts) without running the micro program. The last group runs as before, so the VU0 registers, VI01 and
   the VIF0 / DMA state end as the original leaves them. Modes 6 / 7 are 2 / 4 for it.

   --ncull 2 (check, host): every call runs twice from one state - native, then the original - with guest RAM, the
   context (registers, VU0) and VU0 memory restored in between and interrupts held during both (hle_in_intr); guest
   RAM outside the cull's stack, v0, the callee-saved registers, VU0 registers and VU0 memory are compared and the
   original's result is kept. Mismatches: the first 20 logged, totals in the report, with the paths taken (what the
   check covered). --ncull 4 (host): as 2, and every 4th call also on perturbed inputs (ck_fuzz: the paths the
   replays do not reach), the game going on from the real state. --ncull 3 (host debug): the original, its host
   instructions counted like 1's (FF12_ICOUNT). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ff12_defaults.h"
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_icount.h"
#include "ff12_eep.h"

int ff12_ncull_on = FF12_DEF_NCULL;                                 /* --ncull: 0 off, 1 native, 5 + box tests not on VU0; host: 2 / 6 check
                                                      1 / 5, 4 / 7 check + perturbed, 3 original counted */
int ff12_ncsp = FF12_DEF_NCSP;                                     /* --ncsp N (field), bits: 1 --ncull 5's group send makes its 10 MMIO safe points
                                                      as one exact span (hle_safe_points: at once when no event is due);
                                                      2 the box packets' world matrix / box prefetched an item ahead */
static uint64_t ic_sum, ic_n;                      /* host FF12_ICOUNT window: instructions of the calls (1, 3) */
static uint64_t ic_dma, ic_dman;                   /* ... of which the box tests' send / sync calls (1) */
static uint64_t ic_box, ic_boxn;                   /* ... of which the box codes computed in C (5) */
static uint64_t st_calls, st_items, st_listed, st_groups, st_check, st_bad, st_badcalls, st_lazy, st_lazy_full;
static uint64_t st_fuzz;                            /* --ncull 4: calls checked on perturbed inputs */
static uint64_t cv_dirty, cv_fade, cv_ty3, cv_anim, cv_lod, cv_kind[5];   /* paths taken (coverage of the check) */

/* the guest functions it calls (the generated code's symbols: a hooked one is its hook, as for the original) */
void fn_00266730(R5900Ctx *c); void fn_0025d610(R5900Ctx *c); void fn_0025d6a0(R5900Ctx *c);
void fn_0025d6d0(R5900Ctx *c); void fn_0025d7d0(R5900Ctx *c); void fn_0025a998(R5900Ctx *c);
void fn_0025a6d8(R5900Ctx *c); void fn_0025fc50(R5900Ctx *c); void fn_0026dda8(R5900Ctx *c);
void fn_0026e560(R5900Ctx *c); void fn_0026e6d0(R5900Ctx *c); void fn_0026c6c8(R5900Ctx *c);
void fn_0045ea54(R5900Ctx *c); void fn_0026e548(R5900Ctx *c); void fn_00446760(R5900Ctx *c);

#define G 0x004a7e00u                              /* the engine globals block (lui 0x4a + 0x7e00) */
#define CAM 0x004a7170u                            /* camera block (screen) */
#define P2 0x004a7bc8u                             /* the VIF0 packet context: halves {base, put, ?, flag}, +32 half */
#define BE(a) RC_BACKEDGE_AT(c, a)
#define LW(a) rtx_lw(c, (uint32_t)(a))
#define LH(a) ((int32_t)(int16_t)rtx_lh(c, (uint32_t)(a)))
#define LHU(a) ((uint32_t)rtx_lh(c, (uint32_t)(a)))
#define SW(a, v) rtx_sw(c, (uint32_t)(a), (uint32_t)(v))
#define SH(a, v) rtx_sh(c, (uint32_t)(a), (uint16_t)(v))
#define LQ(a, p) rtx_lq(c, (uint32_t)(a), (p))
#define SQ(a, p) rtx_sq(c, (uint32_t)(a), (p))
#define VF(n) (&c->vu0.vf[n])
#define FLT(x, y) (F(x) < F(y))                    /* c.lt.s on the FPU model */
static inline void setr(R5900Ctx *c, int n, uint32_t v) { c->r[n].d[0] = (uint64_t)(int64_t)(int32_t)v; }
static inline void call(R5900Ctx *c, uint32_t ra, void (*fn)(R5900Ctx *)) { c->r[31].d[0] = ra; fn(c); }
static inline void qcopy(R5900Ctx *c, uint32_t d, uint32_t s) { R5900Reg128 t; LQ(s, &t); SQ(d, &t); }

/* VU0 macro sequences as the original issues them (always_inline: constant registers fold) */
#define VI __attribute__((always_inline)) static inline
VI void lq4(R5900Ctx *c, int r, uint32_t a) { for (int k = 0; k < 4; k++) LQ(a + 16 * k, VF(r + k)); }
VI void sq4(R5900Ctx *c, int r, uint32_t a) { for (int k = 0; k < 4; k++) SQ(a + 16 * k, VF(r + k)); }
/* VF[b+j] = VF[a]·VF[b+j].x + VF[a+1]·.y + VF[a+2]·.z + VF[a+3]·.w (vmulax / vmadday / vmaddaz / vmaddw), j = 0..3 */
VI void mmul(R5900Ctx *c, int a, int b)
{
    for (int j = 0; j < 4; j++) {
        vu0_fmac(c, VU0_MUL, VU0_ACC, 0xf, a, b + j, 0, 0, 0);
        vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, a + 1, b + j, 1, 0, 0);
        vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, a + 2, b + j, 2, 0, 0);
        vu0_fmac(c, VU0_MADD, b + j, 0xf, a + 3, b + j, 3, 0, 0);
    }
}
/* vopmula / vopmsub: VF01.xyz = VF[s] x VF[t] (ACC.xyz = the products) */
VI void opcross(R5900Ctx *c, int s, int t)
{
    uint32_t x0 = vu0_fmac1(VU0_MUL, 0u, vu0_lane(c, s, 1), vu0_lane(c, t, 2), 0, 0);
    uint32_t x1 = vu0_fmac1(VU0_MUL, 0u, vu0_lane(c, s, 2), vu0_lane(c, t, 0), 0, 0);
    uint32_t x2 = vu0_fmac1(VU0_MUL, 0u, vu0_lane(c, s, 0), vu0_lane(c, t, 1), 0, 0);
    c->vu0.acc.w[0] = x0; c->vu0.acc.w[1] = x1; c->vu0.acc.w[2] = x2;
    x0 = vu0_fmac1(VU0_MSUB, c->vu0.acc.w[0], vu0_lane(c, t, 1), vu0_lane(c, s, 2), 0, 0);
    x1 = vu0_fmac1(VU0_MSUB, c->vu0.acc.w[1], vu0_lane(c, t, 2), vu0_lane(c, s, 0), 0, 0);
    x2 = vu0_fmac1(VU0_MSUB, c->vu0.acc.w[2], vu0_lane(c, t, 0), vu0_lane(c, s, 1), 0, 0);
    c->vu0.vf[1].w[0] = x0; c->vu0.vf[1].w[1] = x1; c->vu0.vf[1].w[2] = x2;
}
/* VF01.xyz normalised (VF02 scratch, Q): vmul / vaddy / vaddz / vsqrt / vmulq.w / vdiv / vmulq.xyz */
VI void vnorm(R5900Ctx *c)
{
    vu0_fmac(c, VU0_MUL, 2, 0xe, 1, 1, -1, 0, 0);
    vu0_fmac(c, VU0_ADD, 2, 0x8, 2, 2, 1, 0, 0);
    vu0_fmac(c, VU0_ADD, 2, 0x8, 2, 2, 2, 0, 0);
    c->vu0.vi[22] = vu0_sqrt(vu0_lane(c, 2, 0));
    vu0_fmac(c, VU0_MUL, 2, 0x1, 0, VU0_QREG, 0, 0, 0);
    c->vu0.vi[22] = vu0_div(vu0_lane(c, 0, 3), vu0_lane(c, 2, 3));
    vu0_fmac(c, VU0_MUL, 1, 0xe, 1, VU0_QREG, 0, 0, 0);
}
/* the micro call (VCALLMSR VI27 = 0x8b8 / 8) on VF16-VF19 = [m], VF20-VF23 = [x] */
static void callms(R5900Ctx *c, uint32_t pc, uint32_t m, uint32_t x)
{
    vu0_ctc2(c, 27, 2232u >> 3);
    lq4(c, 16, m);
    lq4(c, 20, x);
    rt_vu0_callms(c, pc, (c->vu0.vi[27] & 0xFFFFu) * 8u);
}

/* --eeprof's sub-zones (ff12_eep.h); on the host with FF12_ICOUNT also the instructions of each part */
#ifndef HLE_VITA
static uint64_t ic_part[EEP_NSUB], ic_last;
static uint8_t ic_cur;
static inline void nsub(uint8_t x)
{
    if (ff12_ic_on > 0 && ff12_ic_state()) {
        uint64_t t = ff12_ic_read();
        if (ic_cur < EEP_NSUB && ic_last) ic_part[ic_cur] += t - ic_last - ff12_ic_pair;
        ic_last = ff12_ic_read();
    } else ic_last = 0;
    ic_cur = x;
    ff12_eep_sub = x;
}
#define NSUB(x) nsub(x)
#else
#define NSUB(x) (ff12_eep_sub = (x))
#endif

/* the item loop's depth transform: VF08-VF11 = matrix m, VF04-VF07 = VF24-VF27 x it, VF01 = VF04·0 + VF05·0 + VF06·0
   + VF07·1 (vf0 broadcasts), of which the caller compares VF01.w. Pending (lz) until something else touches the
   registers: then the full sequence runs on the saved matrix. */
static struct { int on; R5900Reg128 m[4]; } lz;
static void xf_full(R5900Ctx *c, const R5900Reg128 *m)
{
    for (int k = 0; k < 4; k++) c->vu0.vf[8 + k] = m[k];
    for (int j = 0; j < 4; j++) {
        vu0_fmac(c, VU0_MUL, VU0_ACC, 0xf, 24, 8 + j, 0, 0, 0);
        vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, 25, 8 + j, 1, 0, 0);
        vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, 26, 8 + j, 2, 0, 0);
        vu0_fmac(c, VU0_MADD, 4 + j, 0xf, 27, 8 + j, 3, 0, 0);
    }
    vu0_fmac(c, VU0_MUL, VU0_ACC, 0xf, 4, 0, 0, 0, 0);
    vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, 5, 0, 1, 0, 0);
    vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, 6, 0, 2, 0, 0);
    vu0_fmac(c, VU0_MADD, 1, 0xf, 7, 0, 3, 0, 0);
}
static inline void lz_flush(R5900Ctx *c)
{
    if (lz.on) {
        const uint8_t sub = ff12_eep_sub;
        NSUB(EEP_S_NC_XF);
        lz.on = 0; st_lazy_full++; xf_full(c, lz.m);
        NSUB(sub);
    }
}
static uint32_t xf_w(R5900Ctx *c, uint32_t ma)
{
    const uint8_t sub = ff12_eep_sub;
    NSUB(EEP_S_NC_XF);
    R5900Reg128 *m = lz.m;
    for (int k = 0; k < 4; k++) LQ(ma + 16 * k, &m[k]);
    lz.on = 1;
    st_lazy++;
    const uint32_t w24 = c->vu0.vf[24].w[3], w25 = c->vu0.vf[25].w[3], w26 = c->vu0.vf[26].w[3], w27 = c->vu0.vf[27].w[3];
    uint32_t r[4];
    for (int j = 0; j < 4; j++) {                  /* lane w of VF04+j: the same MUL / MADD chain as vu0_fmac's */
        uint32_t a = vu0_fmac1(VU0_MUL, 0u, w24, m[j].w[0], 0, 0);
        a = vu0_fmac1(VU0_MADD, a, w25, m[j].w[1], 0, 0);
        a = vu0_fmac1(VU0_MADD, a, w26, m[j].w[2], 0, 0);
        r[j] = vu0_fmac1(VU0_MADD, a, w27, m[j].w[3], 0, 0);
    }
    uint32_t a = vu0_fmac1(VU0_MUL, 0u, r[0], 0u, 0, 0);
    a = vu0_fmac1(VU0_MADD, a, r[1], 0u, 0, 0);
    a = vu0_fmac1(VU0_MADD, a, r[2], 0u, 0, 0);
    const uint32_t w = vu0_fmac1(VU0_MADD, a, r[3], 0x3F800000u, 0, 0);
    NSUB(sub);
    return w;
}

/* --ncull 5: the box tests' VIF0 / VU0 work skipped for all but the call's last group (ff12_vif0.c, ff12_vu0cull.c) */
static int ncull_skip;
/* --nvis N (with --ncull 5; nenv's option C), the box tests' groups but the call's last:
   2: the P2 packet built in the scratchpad as before (host copies, not quadword accessors) and nothing sent - no
      FlushCache, DMA, VIF0 / VU0 effect, channel 0 completion; the codes computed here (box_codes) from the packet;
      its 11 MMIO accesses charged as a span. Guest RAM and the scratchpad stay the original's (host dump f4790 equal):
      the light manager reads the packets' leftovers in the scratchpad (nvis 1 changes character lighting).
   1 (experiment, not exact): no packet at all - the codes from the records in place; the scratchpad then differs.
   The VU0 data memory / registers, D0 / VIF0 state are not the original's (the call's last group, run on VU0 as
   before, leaves what later code reads). */
static uint64_t st_nvis_groups, st_nvis_chk, st_nvis_bad;
static uint8_t nv_buf[160 * 8];
static int nv_vu0 = -1;
static uint64_t nv_charged;
static const uint8_t nv_zero[64];
static const uint8_t *hptr(uint32_t a, uint32_t n);
static const uint8_t *nv_ptr(uint32_t a, uint32_t n) { const uint8_t *p = hptr(a, n); return p ? p : nv_zero; }
static uint64_t st_skipped;
extern const uint8_t *ff12_vif0_skip_boxes;
extern uint32_t ff12_vif0_skip_n;
extern int ff12_vif0_skip_done;
int ff12_vif0_idle(void);
uint32_t ff12_vu0cull_vi01(const uint8_t *boxes, uint32_t n, uint32_t known, uint32_t kcodes);
int ff12_vu0b_is_code(const void *code, uint32_t nbytes) __attribute__((weak));
/* the box test's micro image (b) is the one loaded: checked again only after an MPG or an access to the micro memory */
static int image_b(void)
{
    extern uint32_t ff12_vu0_mpg_gen;
    static uint32_t gen0 = ~0u;
    static int is;
    uint32_t gen = ff12_vu0_mpg_gen + hle_vu0_micro_touch;
    if (gen != gen0) { gen0 = gen; is = ff12_vu0b_is_code && ff12_vu0b_is_code(rt_vu0_mem - 0x4000, 4096); }
    return is;
}
/* a guest packet address as a host pointer (RAM, its uncached mirrors, the scratchpad), NULL otherwise */
static const uint8_t *hptr(uint32_t a, uint32_t n)
{
    if (a < hle_ram_end && n <= hle_ram_end - a) return hle_ram + a;
    if ((a >> 29) == 1u && (a & 0x0FFFFFFFu) < hle_ram_end && n <= hle_ram_end - (a & 0x0FFFFFFFu))
        return hle_ram + (a & 0x0FFFFFFFu);
    if (a - 0x70000000u < HLE_SPR_SIZE && n <= HLE_SPR_SIZE - (a - 0x70000000u)) return hle_spr + (a - 0x70000000u);
    return NULL;
}

/* n quadwords from guest s to guest d as LQ / SQ move them (each address's quadword): one host copy when both lie in
   guest RAM (what rtx_lq / rtx_sq read and write there), else quadword by quadword through them */
int ff12_nvis = FF12_DEF_NVIS;                                  /* --nvis (below) */
static inline void qcopyn(R5900Ctx *c, uint32_t d, uint32_t s, uint32_t n)
{
    d &= ~15u; s &= ~15u;
    if (d < hle_ram_end && 16u * n <= hle_ram_end - d && s < hle_ram_end && 16u * n <= hle_ram_end - s) {
        memmove(c->ram + d, c->ram + s, 16u * n);
        return;
    }
    if (ff12_nvis) {                               /* --nvis: the scratchpad (the P2 packets) by one host copy too */
        uint8_t *hd = (uint8_t *)hptr(d, 16u * n);
        const uint8_t *hs = hptr(s, 16u * n);
        if (hd && hs) { memmove(hd, hs, 16u * n); return; }
    }
    for (uint32_t r = 0; r < n; r++) qcopy(c, d + 16 * r, s + 16 * r);
}
static inline void pf(R5900Ctx *c, uint32_t a) { if (a < hle_ram_end) __builtin_prefetch(c->ram + a); }
/* (--ncsp 2: guest RAM read ahead for prefetching only: plain RAM or 0, no accessor, no side effect) */
static inline uint32_t peek32(R5900Ctx *c, uint32_t a)
{
    uint32_t v = 0;
    if (a < hle_ram_end && 4u <= hle_ram_end - a && !(a & 3)) memcpy(&v, c->ram + a, 4);
    return v;
}
static inline uint32_t peek16(R5900Ctx *c, uint32_t a)
{
    uint16_t v = 0;
    if (a < hle_ram_end && 2u <= hle_ram_end - a && !(a & 1)) memcpy(&v, c->ram + a, 2);
    return v;
}

/* the pending store of a micro call's result (the original's s5: VF20-VF23 to it at the next call's set-up) */
static inline void s5flush(R5900Ctx *c, uint32_t s5) { if (s5) sq4(c, 20, s5); }

/* --ncull 5: a group not run on VU0 does not call the guest's fn_0025d6a0 / fn_0025d7d0 / fn_0025d6d0; their effects
   are made here in their order (disassembly: fn_0025d6d0, sceDmaSend 0x444090, sceDmaSync 0x444330 / 0x443c08,
   sceDmaGetChan 0x443d60 = 0x10008000, 0x443d00):
   - guest RAM: the P2 half swap, the two closing quadwords (CNT with FLUSHE, END) and the put pointer;
   - FlushCache(0) (the guest's 0x446760: the syscall, its charge and safe point) when the buffer is not the scratchpad;
   - the 12 hardware register accesses (sceDmaSync's D0_CHCR read; VIF0_ERR read and |= 2; D0_CHCR read and the TTE
     write; sceDmaSync's read; sceDmaSend's D0_CHCR read, D0_TADR read and write, D0_CHCR read, D0_QWC write, D0_CHCR
     write that starts the DMA): each counted and charged as the core's MMIO path does (hle_stat_mmio, a safe point of
     50 cycles: before a read, after a write); their register values not written: every one of them is what the
     registers hold already (the TTE bits and VIF0_ERR's are set, QWC is 0, CHCR's STR is clear after the last DMA)
     except D0_TADR / D0_MADR, which the call's last group (run as before) writes as the original's last group does;
   - the DMA itself: its VIF0 data's effect (ff12_vif0.c: CL / WL, the UNPACK into VU0 data memory, ITOP, the MSCAL's
     counts) and channel 0's completion (hle_dmac_raise: D_STAT, the next back-edge's safe point).
   The guest code itself has no loop here (D0 is never busy: every DMA ends inside its kick), no back-edge, and leaves
   nothing a caller reads. Not the same: the core's profiling counts of those accesses (memtrap classes, DMA kicks /
   quadwords). The end-to-end comparison (golden 2, replay 2053) holds frame for frame. */
void ff12_vif0_skip_now(const uint8_t *boxes, uint32_t n);
static inline void v_mmio(R5900Ctx *c) { hle_stat_mmio++; if (!hle_in_intr) hle_safe_point(c, 50); }
static void v_swap(R5900Ctx *c)                    /* fn_0025d6a0 */
{
    uint32_t h = 1u - LW(P2 + 32);
    SW(P2 + 32, h);
    SW(P2 + 16 * h + 4, LW(P2 + 16 * h));
}
static void v_send(R5900Ctx *c, const uint8_t *bx, uint32_t n)   /* fn_0025d6d0 */
{
    uint32_t a0 = P2 + 16u * (1u - LW(P2 + 32)), p = LW(a0 + 4);
    SW(a0 + 4, p + 16);
    rtx_sd(c, p, 0x10000000ull);
    rtx_sd(c, p + 8, 0);
    SW(p + 12, 0x10000000u);
    SW(p + 8, 0);
    p = LW(a0 + 4);
    SW(a0 + 4, p + 16);
    rtx_sd(c, p, 0x70000000ull);
    rtx_sd(c, p + 8, 0);
    if (ff12_nvis & 2) {                          /* --nvis 2: the packet in guest RAM as before, nothing sent (no
                                                      FlushCache, DMA, VIF0 or VU0 effect); its MMIO charged */
        hle_stat_mmio += 11;
        if (!hle_in_intr) hle_safe_points(c, 50, 11);
        return;
    }
    uint32_t s1 = LW(a0) & 0x0FFFFFFFu;
    if (LW(a0 + 12)) s1 |= 0x80000000u;
    if ((int32_t)s1 >= 0) { setr(c, 4, 0); call(c, 0x0025d768u, fn_00446760); }   /* FlushCache(0) */
    if (ff12_ncsp & 1) {                           /* --ncsp 1: the 10 in a row as one exact span (core hle_safe_points) */
        hle_stat_mmio += 10;
        if (!hle_in_intr) hle_safe_points(c, 50, 10);
    } else {
    v_mmio(c); v_mmio(c);                          /* VIF0_ERR read, |= 2 */
    v_mmio(c); v_mmio(c);                          /* D0_CHCR read, write (TTE on, TIE off) */
    v_mmio(c);                                     /* sceDmaSync: D0_CHCR read */
    v_mmio(c); v_mmio(c); v_mmio(c);               /* sceDmaSend: D0_CHCR read, D0_TADR read, write */
    v_mmio(c); v_mmio(c);                          /* D0_CHCR read, D0_QWC write */
    }
    hle_stat_mmio++;                               /* D0_CHCR write: the DMA */
    ff12_vif0_skip_now(bx, n);
    hle_dmac_raise(0);
    if (!hle_in_intr) hle_safe_point(c, 50);
}

/* --ncull 5: the box codes of a group with a per-item cache across frames. A box's code is a function of its 10
   input quadwords (material matrix, world matrix, mesh box: the packet's bytes, as UNPACKed) and the corner selectors
   (VU 0-7). The material matrices (a camera's view in them) are compared once a call with the last call's (bc_mats):
   an item whose material's matrix changed since the last call is neither looked up nor kept (the camera moving: no
   table access at all); else its entry (the material's version when kept, the world matrix and box bytes) equal to
   the packet's gives its last code; else it is computed (ff12_vu0cull_vi01) and kept. Exact by construction: equal
   material version (no change of its 64 bytes since), equal 96 bytes and selectors: equal inputs, equal code. */
#define BC_N 4096                                  /* items (an item index above: not cached) */
#define BC_M 1024                                  /* materials (one above: never cached) */
typedef struct { uint32_t ver; uint16_t mat; uint8_t code, valid; uint8_t in[96]; } BoxMemo;
static BoxMemo *bc_tab;
static uint8_t bc_sel[128], bc_mcopy[BC_M][64], bc_mchg[BC_M];
static uint32_t bc_mver[BC_M], bc_vgen, bc_nm;
static uint64_t st_bc_hit, st_bc_miss, st_bc_skip;
static void bc_mats(R5900Ctx *c, uint32_t obj)     /* the box phase's start: which materials' matrices changed */
{
    uint32_t mats = LW(obj + 344), nm = LW(obj + 392);
    if (nm > BC_M) nm = BC_M;
    for (uint32_t m = 0; m < nm; m++) {
        uint32_t a = (mats + 208u * m) & ~15u;     /* (as the packet's copy reads it) */
        if (a < hle_ram_end && 64u <= hle_ram_end - a && !memcmp(c->ram + a, bc_mcopy[m], 64)) { bc_mchg[m] = 0; continue; }
        if (a < hle_ram_end && 64u <= hle_ram_end - a) memcpy(bc_mcopy[m], c->ram + a, 64);
        else memset(bc_mcopy[m], 0xA5, 64);
        bc_mver[m] = ++bc_vgen;
        bc_mchg[m] = 1;
    }
    bc_nm = nm;
}
void ff12_bcbench_run(const uint8_t *boxes, uint32_t n);
extern int ff12_bcbench;
uint64_t hle_plat_pace_now_us(void);
static uint64_t bb_inv, bb_all_us, bb_groups;
static uint32_t box_codes2(const uint8_t *bx, uint32_t n, const uint32_t *ix, const uint32_t *mt);
static uint32_t box_codes(const uint8_t *bx, uint32_t n, const uint32_t *ix, const uint32_t *mt)
{
    if (!ff12_bcbench) return box_codes2(bx, n, ix, mt);
    ff12_bcbench_run(bx, n);
    uint64_t t0 = hle_plat_pace_now_us();
    uint32_t v = box_codes2(bx, n, ix, mt);
    bb_all_us += hle_plat_pace_now_us() - t0;
    bb_groups++;
    if ((bb_groups & 0xFFFFu) == 0)
        LOG("BCBENCH f%llu: %llu groups, box codes %.1f us per group (timer included), table invalidations %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)bb_groups, (double)bb_all_us / bb_groups,
            (unsigned long long)bb_inv);
    return v;
}
/* --nvis 4 (with --nenv 1: the codes are read by the env pass alone - host FF12_NENV_SCRAMBLE): a box whose bounding
   sphere lies wholly on one side of w = 0 and wholly outside one clip plane (l against |w|) gets code 3, wholly
   inside all six code 0, by a margin of 2^-10 of the terms' size; the rest goes to the exact test. Exact for what the
   env pass draws (code < 2); codes 0 / 1 and 2 / 3 are not told apart. */
static uint64_t st_sph[3], st_sph_chk, st_sph_bad, st_sph_why[8];
/* the box's bounding sphere in world space (P, r2s = radius squared); 0: not affine / not finite */
static int sph_world(const uint8_t *wq, const uint8_t *bq, float P[3], float *r2s_)
{
    float w[4][4], mn[3], mx[3];
    memcpy(w, wq, 64); memcpy(mn, bq, 12); memcpy(mx, bq + 16, 12);
    if (w[0][3] != 0.0f || w[1][3] != 0.0f || w[2][3] != 0.0f || w[3][3] != 1.0f) return 0;   /* (affine only) */
    float c[3], e[3];
    for (int k = 0; k < 3; k++) { c[k] = 0.5f * (mn[k] + mx[k]); e[k] = 0.5f * (mx[k] - mn[k]); }
    float r2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2], s2 = 0.0f;
    for (int j = 0; j < 3; j++) {                  /* the world matrix's largest column: a bound on its scale */
        float n2 = w[j][0] * w[j][0] + w[j][1] * w[j][1] + w[j][2] * w[j][2];
        if (n2 > s2) s2 = n2;
    }
    float r2s = r2 * s2;
    for (int k = 0; k < 3; k++) P[k] = w[0][k] * c[0] + w[1][k] * c[1] + w[2][k] * c[2] + w[3][k];
    if (!(r2s < 1e30f) || !(fabsf(P[0]) + fabsf(P[1]) + fabsf(P[2]) < 1e30f)) return 0;
    *r2s_ = r2s;
    return 1;
}
/* the code from the sphere and the material matrix (its 4 columns at aq); -1: the exact test decides */
static int sph_test(const uint8_t *aq, const float P[3], float r2s)
{
    float a[4][4];
    memcpy(a, aq, 64);
    const float rad = sqrtf(r2s);
    float rw[4] = {a[0][3], a[1][3], a[2][3], a[3][3]};   /* clip w = rw . (P, 1) */
    float dw = rw[0] * P[0] + rw[1] * P[1] + rw[2] * P[2] + rw[3];
    float nw = sqrtf(rw[0] * rw[0] + rw[1] * rw[1] + rw[2] * rw[2]) * rad;
    float mag = fabsf(rw[0] * P[0]) + fabsf(rw[1] * P[1]) + fabsf(rw[2] * P[2]) + fabsf(rw[3]) + nw;
    float ws;                                       /* w's sign over the whole sphere: |w| = ws * w (the CLIP's |w|) */
    if (dw - nw > mag * (1.0f / 1024.0f)) ws = 1.0f;
    else if (dw + nw < -mag * (1.0f / 1024.0f)) ws = -1.0f;   /* (wholly behind the camera) */
    else { st_sph[2]++; st_sph_why[6]++; return -1; }   /* (w may reach 0 or less: the exact test) */
    int inside = 1;
    for (int l = 0; l < 3; l++) {
        float rl[4] = {a[0][l], a[1][l], a[2][l], a[3][l]};
        for (int sg = -1; sg <= 1; sg += 2) {      /* outside when sg * l - |w| > 0 */
            float n0 = sg * rl[0] - ws * rw[0], n1 = sg * rl[1] - ws * rw[1], n2 = sg * rl[2] - ws * rw[2], n3 = sg * rl[3] - ws * rw[3];
            /* outside: d - m0 > ex (1 + 2^-10), inside: -d - m0 > the same; ex = |n| rad compared squared (no root) */
            float d = n0 * P[0] + n1 * P[1] + n2 * P[2] + n3, ex2 = (n0 * n0 + n1 * n1 + n2 * n2) * r2s * 1.0020f;
            float m0 = (fabsf(rl[0] * P[0]) + fabsf(rl[1] * P[1]) + fabsf(rl[2] * P[2]) + fabsf(rl[3]) + mag) * (1.0f / 1024.0f);
            float dm = d - m0, dp = -d - m0;
            if (dm > 0.0f && dm * dm > ex2) return 3;
            if (!(dp > 0.0f && dp * dp > ex2)) { if (inside) st_sph_why[2 * l + (sg > 0)]++; inside = 0; }
        }
    }
    if (inside) return 0;
    st_sph[2]++;
    return -1;
}
static int sph_code(const uint8_t *q)
{
    float P[3], r2s;
    if (!sph_world(q + 64, q + 128, P, &r2s)) { st_sph[2]++; return -1; }
    return sph_test(q, P, r2s);
}
static uint32_t box_codes2(const uint8_t *bx, uint32_t n, const uint32_t *ix, const uint32_t *mt)
{
    if (!bc_tab) {
        bc_tab = calloc(BC_N, sizeof *bc_tab);
        if (!bc_tab) return ff12_vu0cull_vi01(bx, n, 0, 0);
    }
    if (memcmp(bc_sel, rt_vu0_mem, 128)) {        /* the selectors changed (or the first call): all again */
        bb_inv++;
        memcpy(bc_sel, rt_vu0_mem, 128);
        for (uint32_t k = 0; k < BC_N; k++) bc_tab[k].valid = 0;
    }
    uint32_t known = 0, kc = 0, elig = 0;
    if (ff12_nvis & 4)                             /* --nvis 4: the boxes a bounding sphere settles (sph_codes) */
        for (uint32_t i = 0; i < n; i++) {
            int s = sph_code(bx + 160 * i);
            if (s < 0) continue;
            known |= 1u << i;
            kc |= (uint32_t)s << (2 * i);
            st_sph[s ? 1 : 0]++;
        }
    for (uint32_t i = 0; i < n; i++) {
        if (known >> i & 1) continue;
        if (ix[i] >= BC_N || mt[i] >= bc_nm || bc_mchg[mt[i]]) continue;
        elig |= 1u << i;
        const BoxMemo *m = &bc_tab[ix[i]];
        if (m->valid && m->mat == mt[i] && m->ver == bc_mver[mt[i]] && !memcmp(m->in, bx + 160 * i + 64, 96)) {
            known |= 1u << i;
            kc |= (uint32_t)m->code << (2 * i);
        }
    }
    uint32_t v = ff12_vu0cull_vi01(bx, n, known, kc);
#ifndef HLE_VITA
    static int sck = -1;                           /* host FF12_SPH_CHECK=1: the sphere's codes against the exact ones */
    if (sck < 0) { const char *e = getenv("FF12_SPH_CHECK"); sck = e && atoi(e); }
    if (sck && (ff12_nvis & 4)) {
        uint32_t x = ff12_vu0cull_vi01(bx, n, 0, 0);
        for (uint32_t i = 0; i < n; i++)
            if (known >> i & 1) {
                st_sph_chk++;
                if (((v >> (2 * i)) & 2) != ((x >> (2 * i)) & 2) && st_sph_bad++ < 20)
                    LOG("NVIS sphere check f%llu: box %u: sphere code %u, exact %u\n", (unsigned long long)hle_frame, i,
                        (v >> (2 * i)) & 3, (x >> (2 * i)) & 3);
            }
    }
#endif
    for (uint32_t i = 0; i < n; i++) {
        if (known >> i & 1) { st_bc_hit++; continue; }   /* (--nvis 4: the sphere's too) */
        st_bc_miss++;
        if (!(elig >> i & 1)) { st_bc_skip++; continue; }
        BoxMemo *m = &bc_tab[ix[i]];
        m->ver = bc_mver[mt[i]];
        m->mat = (uint16_t)mt[i];
        memcpy(m->in, bx + 160 * i + 64, 96);
        m->code = (uint8_t)(v >> (2 * i) & 3u);
        m->valid = 1;
    }
    return v;
}


/* --nvis 8 (with 2; nenv): the box-test groups but the call's last made with no packet copies and, where a cached world
   sphere settles the box, no read of its world matrix or box:
   - the scratchpad writes the original makes (header, the material / world matrix / box quadwords, tail, the two closing
     quadwords) are logged (destination, source address or value) and replayed before the next real group: in reverse,
     each scratchpad quadword once (the last writer's) - the scratchpad ends as the original leaves it (the light
     manager reads its leftovers: NENV.md 2.3);
   - the codes: per item a world sphere (sph_world) cached by item, keyed by its world matrix pointer and box address,
     valid while its node matrix (the node table obj+0x134, 64 bytes a node: compared at each call) is unchanged and the
     map object's tables are the same; animated / billboard instances (their own matrices) are not cached. Boxes the
     sphere does not settle go to the exact test (ff12_vu0cull_vi01). The codes differ from the original's only in 0 / 1
     and 2 / 3 (and use each item's own material: the env pass alone reads them). */
typedef struct { uint32_t dst, src, nq, val; uint32_t v[4]; } DLog;   /* val 1: v; else nq quadwords from src */
static DLog *dl;
static uint32_t dl_n, dl_cap;
static uint8_t dl_seen[HLE_SPR_SIZE / 16];
static uint64_t st_dl_w, st_dl_q;
static int spr_addr(uint32_t a) { return a - 0x70000000u < HLE_SPR_SIZE; }
static DLog *dl_new(void)
{
    if (dl_n == dl_cap) { dl_cap = dl_cap ? 2 * dl_cap : 4096; dl = realloc(dl, dl_cap * sizeof *dl); if (!dl) abort(); }
    return &dl[dl_n++];
}
static void dl_val(R5900Ctx *c, uint32_t a, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
{
    if (!spr_addr(a)) { SW(a, w0); SW(a + 4, w1); SW(a + 8, w2); SW(a + 12, w3); return; }   /* (not the scratchpad: now) */
    DLog *e = dl_new();
    e->dst = a & ~15u; e->val = 1; e->nq = 1; e->v[0] = w0; e->v[1] = w1; e->v[2] = w2; e->v[3] = w3;
}
static void dl_copy(R5900Ctx *c, uint32_t d, uint32_t s, uint32_t n)
{
    if (!spr_addr(d)) { qcopyn(c, d, s, n); return; }
    DLog *e = dl_new();
    e->dst = d & ~15u; e->src = s & ~15u; e->nq = n; e->val = 0;
}
static void dl_flush(R5900Ctx *c)
{
    if (!dl_n) return;
    memset(dl_seen, 0, sizeof dl_seen);
    for (uint32_t k = dl_n; k-- > 0;) {
        const DLog *e = &dl[k];
        for (uint32_t q = 0; q < e->nq; q++) {
            uint32_t a = e->dst + 16 * q, i = ((a - 0x70000000u) & (HLE_SPR_SIZE - 1)) >> 4;
            if (dl_seen[i]) continue;
            dl_seen[i] = 1;
            uint8_t *d = (uint8_t *)hptr(a, 16);
            if (!d) continue;
            if (e->val) memcpy(d, e->v, 16);
            else { const uint8_t *s = hptr(e->src + 16 * q, 16); if (s) memcpy(d, s, 16); else qcopy(c, a, e->src + 16 * q); }
            st_dl_q++;
        }
    }
    st_dl_w += dl_n;
    dl_n = 0;
}
#define SC_N 4096
#define SC_NODES 8192
typedef struct { uint32_t wm, box, ngen; float P[3], r2s; uint16_t node; uint8_t ok; } SphC;
static SphC *sc;
static uint8_t (*sc_ncopy)[64];
static uint32_t *sc_ngen, sc_sig[6];
static uint16_t *sc_nused;
static uint8_t *sc_nmark;
static uint32_t sc_nu;
static uint64_t st_sc_hit, st_sc_miss, st_sc_node;
static int nv_chk = -1;
static void sc_begin(R5900Ctx *c, uint32_t obj)   /* a call's start: the map's tables, the used nodes compared */
{
    if (!sc) {
        sc = calloc(SC_N, sizeof *sc); sc_ncopy = calloc(SC_NODES, 64); sc_ngen = calloc(SC_NODES, 4);
        sc_nused = calloc(SC_NODES, 2); sc_nmark = calloc(SC_NODES, 1);
        if (!sc || !sc_ncopy || !sc_ngen || !sc_nused || !sc_nmark) abort();
    }
    uint32_t sig[6] = {obj, LW(obj + 300), LW(obj + 304), LW(obj + 308), LW(obj + 344), LW(obj + 296)};
    if (memcmp(sig, sc_sig, sizeof sig)) {         /* another map (or tables): everything again */
        memcpy(sc_sig, sig, sizeof sig);
        memset(sc, 0, SC_N * sizeof *sc);
        memset(sc_nmark, 0, SC_NODES);
        sc_nu = 0;
        return;
    }
    const uint32_t nodes = sig[3];
    for (uint32_t k = 0; k < sc_nu; k++) {
        uint32_t nd = sc_nused[k];
        const uint8_t *p = hptr(nodes + 64u * nd, 64);
        if (p && memcmp(p, sc_ncopy[nd], 64)) { memcpy(sc_ncopy[nd], p, 64); sc_ngen[nd]++; st_sc_node++; }
    }
}
/* the item's world sphere (cached when its matrix is a node's); 0: none (the exact test) */
static int sc_get(uint32_t ix, uint32_t wm, uint32_t box, float P[3], float *r2s)
{
    const uint32_t nodes = sc_sig[3];
    const uint32_t nd = (wm - nodes) >> 6;
    const int cacheable = ix < SC_N && wm >= nodes && !((wm - nodes) & 63) && nd < SC_NODES;
    if (cacheable) {
        SphC *e = &sc[ix];
        if (e->ok && e->wm == wm && e->box == box && e->node == nd && e->ngen == sc_ngen[nd]) {
            memcpy(P, e->P, 12); *r2s = e->r2s; st_sc_hit++; return 1;
        }
    }
    st_sc_miss++;
    const uint8_t *wq = hptr(wm & ~15u, 64), *bq = hptr(box & ~15u, 32);
    if (!wq || !bq || !sph_world(wq, bq, P, r2s)) return 0;
    if (cacheable) {
        if (!sc_nmark[nd]) { sc_nmark[nd] = 1; sc_nused[sc_nu++] = (uint16_t)nd; memcpy(sc_ncopy[nd], wq, 64); }
        else if (memcmp(sc_ncopy[nd], wq, 64)) { memcpy(sc_ncopy[nd], wq, 64); sc_ngen[nd]++; }
        SphC *e = &sc[ix];
        e->wm = wm; e->box = box; e->node = (uint16_t)nd; e->ngen = sc_ngen[nd]; memcpy(e->P, P, 12); e->r2s = *r2s; e->ok = 1;
    }
    return 1;
}

/* the whole method on c (a0 = the map object), as fn_00267ad8; returns with v0 = 1 */
static void ncull_run(R5900Ctx *c)
{
    const uint32_t obj = ARG(0), sp0 = (uint32_t)c->r[29].d[0], sp = sp0 - 1184u;
    const uint64_t ra = c->r[31].d[0];
    const uint8_t eep_prev = ff12_eep_sub;         /* (--eeprof: the parts below as sub-zones of the game thread) */
    NSUB(EEP_S_NC_SETUP);
    setr(c, 29, sp);
    lz.on = 0;
    if (LW(obj + 276) == 0) goto done;
    const int32_t n = (int32_t)LW(obj + 296);
    const int32_t nviews = (int32_t)LW(0x004a70b0u);
    const uint32_t f27 = LW(G + 1028), f25 = LW(G + 1032), req = LW(G + 1052);
    SW(sp + 996, n); SW(sp + 992, obj + 64); SW(sp + 1000, req);
    call(c, 0x00267b64u, fn_00266730);
    const uint64_t gmask = c->r[2].d[0];
    rtx_sd(c, sp + 1008, gmask);
    const uint32_t bitsel = 1u << ((LW(G + 1024) + 23u) & 31u);
    SW(sp + 1016, bitsel);
    for (uint32_t k = 0; k < 0x60; k += 32) {      /* camera blocks into the frame (ld / sd x4 per pass) */
        for (uint32_t q = 0; q < 32; q += 8) rtx_sd(c, sp + k + q, rtx_ld(c, CAM + k + q));
        if (k + 32 < 0x60) BE(0x00267b90u);
    }
    for (uint32_t k = 0; k < 0xc0; k += 32) {
        for (uint32_t q = 0; q < 32; q += 8) rtx_sd(c, sp + 96 + k + q, rtx_ld(c, 0x004a71d0u + k + q));
        if (k + 32 < 0xc0) BE(0x00267bd4u);
    }
    const uint32_t otab = LW(obj + 304);           /* the mesh offset table */
    uint32_t f24 = LW(G + 1036);
    SW(sp + 1020, otab);
    while (LW(0x1000d000u) & 0x100u) BE(0x00267c28u);   /* D8 (fromSPR) idle */
    setr(c, 4, 256); setr(c, 5, 0);
    call(c, 0x00267c4cu, fn_0025d610);
    {
        uint32_t h = P2 + 16 * LW(P2 + 32), put = LW(h + 4);
        qcopy(c, put, 0x005273d0u);
        SW(h + 4, LW(h + 4) + 16);
        call(c, 0x00267c88u, fn_0025d6a0);
        call(c, 0x00267c90u, fn_0025d6d0);
    }
    if (FLT(f25, f24)) f24 = f25;
    /* views flagged dirty: the per-view test of every item */
    if (nviews > 0) {
        for (int32_t v = 0; v < nviews; v++) {
            uint32_t va = LW(0x004a70bcu), dirty = 0;
            if (va) {
                uint32_t p = va + 56u * (uint32_t)v, f = LW(p + 52);
                SW(p + 52, f & ~16u);
                dirty = (f >> 4) & 1u;
            }
            if (dirty) {
                cv_dirty++;
                setr(c, 4, (uint32_t)v);
                call(c, 0x00267ce8u, fn_0025a998);
                const uint64_t s3 = c->r[2].d[0];
                uint32_t it = LW(obj + 300), in = LW(obj + 336);
                if (n > 0) {
                    for (int32_t k = n; k != 0; k--, it += 48, in += 96) {
                        uint32_t r = LW(in + 84);
                        if (r) { if (!s3) r = 0; SW(in + 80, r); }
                        else {
                            c->r[5].d[0] = (uint64_t)(int64_t)LH(it + 2);
                            c->r[4].d[0] = (uint64_t)(int64_t)v;
                            c->r[6].d[0] = (uint64_t)(int64_t)LH(it + 8);
                            c->r[7].d[0] = rtx_ld(c, it + 32);
                            call(c, 0x00267d20u, fn_0025a6d8);
                            uint64_t r2 = c->r[2].d[0];
                            if (r2) SW(in + 80, s3 ? (uint32_t)r2 : 0u);
                        }
                        if (k != 1) BE(0x00267d00u);
                    }
                }
            }
            if (v + 1 < nviews) BE(0x00267ca8u);
        }
    }
    /* the LOD cache */
    if (LW(obj + 228) != 1 && (int32_t)LW(obj + 292) > 0) {
        uint32_t p = LW(obj + 340);
        for (int32_t k = 0;;) {
            SW(p, 0xFFFFFFFFu);
            k++; p += 4;
            if (!(k < (int32_t)LW(obj + 292))) break;
            BE(0x00267d70u);
        }
    }
    for (int k = 0; k < 4; k++) qcopy(c, sp + 288 + 16 * k, 0x004a7a50u + 16 * k);
    vu0_move(c, 0xf, 1, 0, 1, 0);
    vu0_move(c, 0xf, 2, 1, 1, 0);
    vu0_move(c, 0xf, 3, 2, 1, 0);
    { const R5900Reg128 t = vu0_vf(c, 0); SQ(sp + 656, &t); }
    SQ(sp + 640, VF(1)); SQ(sp + 624, VF(2)); SQ(sp + 608, VF(3));
    qcopy(c, sp + 656, sp + 336);
    /* the fade groups */
    if (LW(obj + 64) != 0) {
        setr(c, 4, obj + 64); setr(c, 5, sp + 336); setr(c, 6, 1);
        call(c, 0x00267e10u, fn_0025fc50);
        int64_t g = (int64_t)c->r[2].d[0];
        if (g >= 0) {
            uint32_t e = (uint32_t)g * 2u + LW(obj + 64 + 16);
            uint32_t lo = LHU(e), cnt = (LHU(e + 2) - lo) & 0xffffu;
            uint32_t t1 = lo << 1;
            const uint32_t f7 = 0x3e199999u, f3 = 0x3eaaaaaau, f6 = 0x3f7d70a3u, f5 = 0x3c23d70au, one = 0x3F800000u;
            for (uint32_t t0 = cnt; t0 != 0; t1 += 2) {
                int32_t id = LH(LW(obj + 64 + 20) + t1);
                if (id < 20480) { t0--; goto fnext; }
                {
                    uint32_t a1 = (uint32_t)id & 0xfffu, a2 = LW(obj + 348) + a1 * 12u;
                    cv_fade++;
                    if (LW(a2) == 0) goto fdec;
                    uint32_t a0 = LW(obj + 320) + (a1 << 4), a3 = 0, s;
                    SW(sp + 896, LH(a0 + 10));
                    uint32_t m = LW(obj + 308) + ((uint32_t)LH(a0 + 2) << 6);
                    SW(sp + 900, LH(a0 + 12));
                    SW(sp + 904, LH(a0 + 8));
                    LQ(sp + 896, VF(1));
                    {
                        uint32_t x0 = vu0_itof(vu0_lane(c, 1, 0), 12), x1 = vu0_itof(vu0_lane(c, 1, 1), 12);
                        uint32_t x2 = vu0_itof(vu0_lane(c, 1, 2), 12), x3 = vu0_itof(vu0_lane(c, 1, 3), 12);
                        c->vu0.vf[1].w[0] = x0; c->vu0.vf[1].w[1] = x1; c->vu0.vf[1].w[2] = x2; c->vu0.vf[1].w[3] = x3;
                    }
                    SQ(sp + 880, VF(1));
                    if (LW(a2 + 4) == 1) SW(sp + 884, fpu_add(rt_lw(c, sp + 884), f7));
                    LQ(sp + 336, VF(1));
                    LQ(m + 48, VF(2));
                    vu0_fmac(c, VU0_SUB, 1, 0xe, 1, 2, -1, 0, 0);
                    SQ(sp + 864, VF(1));
                    uint32_t f2 = rt_lw(c, sp + 868);
                    if (FLT(0u, f2) && FLT(f2, fpu_mul(rt_lw(c, sp + 880), rt_lw(c, sp + 888)))) {
                        SW(sp + 868, 0);
                        LQ(sp + 864, VF(1));
                        vu0_fmac(c, VU0_MUL, 1, 0xe, 1, 1, -1, 0, 0);
                        vu0_fmac(c, VU0_ADD, 1, 0x8, 1, 1, 1, 0, 0);
                        vu0_fmac(c, VU0_ADD, 1, 0x8, 1, 1, 2, 0, 0);
                        c->vu0.vi[22] = vu0_sqrt(vu0_lane(c, 1, 0));
                        vu0_fmac(c, VU0_ADD, 1, 0x8, 0, VU0_QREG, 0, 0, 0);
                        c->r[2] = vu0_vf(c, 1);
                        if (FLT(c->vu0.vf[1].w[0], rt_lw(c, sp + 884))) a3 = 1;
                    }
                    s = LW(a2 + 4);
                    if (s != a3) { SW(a2 + 4, a3); s = a3; }
                    if (s == 0) {
                        uint32_t f0 = LW(a2 + 8);
                        if (!FLT(f0, one)) { t0--; goto fnext; }
                        f0 = fpu_add(f0, f3);
                        SW(a2 + 8, f0);
                        if (FLT(f6, f0)) SW(a2 + 8, one);
                    } else if (s == 1) {
                        uint32_t f0 = LW(a2 + 8);
                        if (!FLT(0u, f0)) { t0--; goto fnext; }
                        f0 = fpu_sub(f0, f3);
                        SW(a2 + 8, f0);
                        if (FLT(f0, f5)) SW(a2 + 8, 0);
                    } else { t0--; goto fnext; }
                }
            fdec:
                t0--;
            fnext:
                if (t0 != 0) BE(0x00267e88u);
            }
        }
    }
    setr(c, 4, 0x004a71d0u); setr(c, 5, sp + 736); c->fpr[12].u = LW(CAM + 64);
    call(c, 0x00268038u, fn_0026dda8);
    lq4(c, 2, CAM);
    lq4(c, 6, sp + 736);
    mmul(c, 2, 6);
    sq4(c, 6, sp + 672);
    setr(c, 4, sp + 672);                          /* (a0 left by the store: the matrix into VF28-VF31) */
    call(c, 0x002680c0u, fn_0026e560);
    call(c, 0x002680c8u, fn_0025d7d0);
    /* the materials */
    uint32_t s5 = 0;
    {
        const uint32_t f26 = 0;
        for (int32_t m = 0; m < (int32_t)LW(obj + 392);) {
            uint32_t v1 = LW(obj + 316) + 16u * (uint32_t)m, s0 = LW(obj + 344) + 208u * (uint32_t)m;
            uint32_t ty = LW(v1);
            uint32_t f23 = LW(CAM + 76), f22 = LW(CAM + 80), f20 = f27, f21 = f25, s1 = 0;
            SW(s0 + 188, 0);
            if (ty == 1) { f20 = 0x3F800000u; f21 = 0x447a0000u; s1 = 1; }
            else if (ty == 3) {
                cv_ty3++;
                uint32_t f1 = LW(s0 + 188);
                f21 = LW(v1 + 8);
                int le = F(f1) <= F(f24);                       /* (c.le.s) */
                f20 = LW(v1 + 4);
                if (le) {
                    if (FLT(f20, 0x3F800000u)) { if (FLT(f1, f21)) f21 = f24; }
                    else if (FLT(f1, f20)) f20 = f24;
                }
                if (FLT(f20, f26)) f20 = f27;
                else if (FLT(f20, f27)) f20 = f27;
                else { c->fpr[12].u = f20; call(c, 0x002681d8u, fn_0026e6d0); f22 = c->fpr[0].u; }
                if (FLT(f21, f26)) f21 = f25;
                else if (FLT(f25, f21)) f21 = f25;
                else { c->fpr[12].u = f21; call(c, 0x00268208u, fn_0026e6d0); f23 = c->fpr[0].u; }
            }
            SW(s0 + 196, f20);
            uint32_t f0 = fpu_add(f20, 0x3dccccccu);
            SW(s0 + 200, f21);
            if (FLT(f0, f21)) {
                rt_sw(c, sp + 96, f20); rt_sw(c, sp + 100, f21); rt_sw(c, sp + 76, f23); rt_sw(c, sp + 80, f22);
                setr(c, 4, sp + 96); setr(c, 5, s0); c->fpr[12].u = LW(CAM + 64);
                call(c, 0x00268254u, fn_0026dda8);
                LQ(0x004a7b90u, VF(1));
                lq4(c, 2, s0);
                for (int k = 0; k < 4; k++) vu0_fmac(c, VU0_MUL, 2 + k, 0xf, 2 + k, 1, -1, 0, 0);
                sq4(c, 2, s0 + 64);
                uint32_t src = 0x004a7a10u;        /* world -> view */
                if (s1) {
                    s5flush(c, s5);
                    s5 = sp + 800;
                    callms(c, 0x002682f4u, 0x004a7a10u, sp + 608);
                    src = s5;
                }
                s5flush(c, s5);
                s5 = s0;
                callms(c, 0x00268344u, s0, src);
                s5flush(c, s5);
                s5 = s0 + 64;
                callms(c, 0x0026838cu, s0 + 64, src);
                setr(c, 4, sp);
                call(c, 0x00268398u, fn_0026c6c8);
                for (int k = 0; k < 4; k++) qcopy(c, s0 + 128 + 16 * k, sp + 16 * k);
            }
            {
                uint32_t a = LW(s0 + 192);
                if (a) { setr(c, 4, a); setr(c, 5, 0); setr(c, 6, LW(obj + 404)); call(c, 0x002683d4u, fn_0045ea54); }
            }
            m++;
            if (!(m < (int32_t)LW(obj + 392))) break;
            BE(0x002680f8u);
        }
    }
    s5flush(c, s5);
    s5 = 0;
    /* two frustum vectors (sp+416, sp+448) and the frame's constant matrices */
    rt_sw(c, sp + 432, 0); rt_sw(c, sp + 436, 0x3F800000u); rt_sw(c, sp + 440, 0); rt_sw(c, sp + 444, 0);
    qcopy(c, sp + 448, sp + 320);
    LQ(sp + 432, VF(1)); LQ(sp + 448, VF(2));
    opcross(c, 1, 2);
    SQ(sp + 416, VF(1));
    LQ(sp + 416, VF(1));
    vnorm(c);
    SQ(sp + 416, VF(1));
    LQ(sp + 416, VF(1)); LQ(sp + 432, VF(2));
    opcross(c, 1, 2);
    SQ(sp + 448, VF(1));
    LQ(sp + 448, VF(1));
    vnorm(c);
    SQ(sp + 448, VF(1));
    rt_sw(c, sp + 428, 0); rt_sw(c, sp + 444, 0); rt_sw(c, sp + 460, 0);
    { const R5900Reg128 t = vu0_vf(c, 0); SQ(sp + 464, &t); }
    qcopy(c, sp + 480, sp + 288);
    qcopy(c, sp + 496, sp + 304);
    qcopy(c, sp + 512, sp + 320);
    { const R5900Reg128 t = vu0_vf(c, 0); SQ(sp + 528, &t); SQ(sp + 592, &t); }
    lq4(c, 2, sp + 736);
    lq4(c, 6, 0x004a7a10u);
    mmul(c, 2, 6);
    sq4(c, 6, sp + 736);
    setr(c, 4, sp + 736);
    call(c, 0x002685a0u, fn_0026e548);               /* (the original spills t9 to sp+1024 around it: dead) */
    SW(obj + 376, 0);
    BE(0x002685b8u);
    SW(obj + 360, 0);

    /* the items */
    NSUB(EEP_S_NC_ITEM);
    if (n > 0) {
        const uint32_t mats = LW(obj + 344), nodes308 = LW(obj + 308);
        const uint32_t t3 = 0x3dccccccu;           /* 0.1 */
        R5900Reg128 bb1[4], bb2[4];                /* the kind 1 / 2 bases (sp+416, sp+480) */
        for (int k = 0; k < 4; k++) { LQ(sp + 416 + 16 * k, &bb1[k]); LQ(sp + 480 + 16 * k, &bb2[k]); }
        uint32_t it = LW(obj + 300), in = LW(obj + 336);
        for (int32_t i = 0; i < n; i++, it += 48, in += 96) {
            if (i) BE(0x00268610u);
            NSUB(EEP_S_NC_ITEM);
            st_items++;
            if (i + 2 < n) { pf(c, it + 96); pf(c, in + 192); pf(c, in + 192 + 64); }   /* (two items ahead) */
            if (i + 1 < n && it + 70 <= hle_ram_end) {      /* (the next item's material; a plain read, no MMIO) */
                uint16_t nm; memcpy(&nm, c->ram + it + 68, 2);
                pf(c, mats + 208u * nm + 188);
            }
            if (gmask & rtx_ld(c, it + 32)) continue;
            const uint32_t fl = LW(it + 12);
            if (!(fl & bitsel)) continue;
            if (req && (~fl & 0x10000000u)) continue;
            const uint32_t t0 = mats + 208u * LHU(it + 20);
            if (FLT(LW(t0 + 188), t3)) continue;
            uint32_t v2;
            if (fl & 0x40000000u) {                /* per node: depth test once a frame, cached in the material's bytes */
                int32_t a3 = LH(LW(obj + 328) + ((uint32_t)LH(it + 2) << 4) + 2);
                if (a3 < 0) { v2 = LHU(it + 2) << 16; goto mat; }
                uint32_t a1 = LW(t0 + 192), a2 = rtx_lb(c, a1 + (uint32_t)a3);
                if (a2 == 0) {
                    uint32_t a0 = LW(obj + 348) + 12u * (uint32_t)a3;
                    a2 = 2;
                    if (LW(a0) == 1 && FLT(0x3c23d70au, LW(a0 + 8))) {
                        a2 = 1;
                        if (FLT(0u, LW(t0 + 204))) {
                            uint32_t m = nodes308 + ((uint32_t)LH(LW(obj + 320) + ((uint32_t)a3 << 4) + 2) << 6);
                            uint32_t w = xf_w(c, m), f1 = LW(t0 + 204), t1 = 0;
                            if (FLT(fpu_add(LW(t0 + 200), f1), w)) t1 = 1;
                            if (FLT(w, fpu_sub(LW(t0 + 196), f1))) t1 = 1;
                            a1 = LW(t0 + 192);
                            if (t1) a2 = 2;
                        }
                    }
                    rtx_sb(c, a1 + (uint32_t)a3, (uint8_t)a2);
                }
                if (a2 == 2) continue;
            }
            v2 = LHU(it + 2) << 16;
        mat:;
            {                                      /* the instance's matrix (+0x58); animated: node x local */
                uint32_t loc = LW(in + 80), nm = nodes308 + (uint32_t)((int32_t)v2 >> 10);
                SW(in + 88, nm);
                if (loc) {
                    lz_flush(c);
                    s5flush(c, s5);
                    s5 = in;
                    NSUB(EEP_S_NC_ANIM);
                    callms(c, 0x00268864u, nm, loc);
                    NSUB(EEP_S_NC_ITEM);
                    cv_anim++;
                    SW(s5 + 88, s5);
                }
            }
            {                                      /* LOD: the level chosen once a frame per LOD group */
                int32_t g = LH(it + 6);
                if (g >= 0) {
                    uint32_t a2p = LW(obj + 340) + 4u * (uint32_t)g;
                    int32_t lv = (int32_t)LW(a2p);
                    if (lv < 0) {
                        NSUB(EEP_S_NC_LOD);
                        cv_lod++;
                        uint32_t rec = LW(obj + 312) + 48u * (uint32_t)g, f1 = 0;
                        if (LW(obj + 228) == 0) {
                            if (s5) { s5flush(c, s5); s5 = 0; }
                            f1 = xf_w(c, LW(in + 88));
                        }
                        uint32_t p = rec + 32;
                        int32_t k = 0, idx = -1;
                        for (;;) {
                            if (!(k < 4)) break;
                            uint32_t f0 = LW(p);
                            p += 4;
                            int32_t at = k * 4;
                            k++;
                            if (FLT(f0, 0u) || FLT(f1, f0)) { idx = at; break; }   /* below 0, or beyond the depth */
                            BE(0x00268950u);
                        }
                        if (idx >= 0) { lv = (int32_t)LW(rec + (uint32_t)idx + 16); SW(a2p, lv); }
                        else lv = (int32_t)LW(a2p);
                        NSUB(EEP_S_NC_ITEM);
                    }
                    if (LH(it + 8) != lv) continue;
                }
            }
            if (!(fl & 0x40000000u) && FLT(0u, LW(t0 + 204))) {   /* the depth test */
                if (s5) { s5flush(c, s5); s5 = 0; }
                uint32_t w = xf_w(c, LW(in + 88)), f1 = LW(t0 + 204), out = 0;
                if (FLT(fpu_add(LW(t0 + 200), f1), w)) out = 1;
                if (FLT(w, fpu_sub(LW(t0 + 196), f1))) out = 1;
                if (out) continue;
            }
            {                                      /* into pass list (flag bit 14) */
                uint32_t b = obj + (((uint32_t)((int32_t)fl >> 10)) & 0x10u), cnt = LW(b + 360);
                SW(b + 360, cnt + 1);
                SH(LW(b + 352) + 2 * cnt, (uint32_t)i);
                st_listed++;
            }
            uint32_t kind = LHU(it + 10);
            if (kind >= 1 && kind <= 4) {
                NSUB(EEP_S_NC_BB);
                cv_kind[kind]++;
                lz_flush(c);
                if (s5) { s5flush(c, s5); s5 = 0; }
                uint32_t wm = LW(in + 88);
                if (kind == 1 || kind == 2) {      /* instance = matrix x the camera basis */
                    lq4(c, 2, wm);
                    for (int k = 0; k < 4; k++) c->vu0.vf[6 + k] = kind == 1 ? bb1[k] : bb2[k];
                    mmul(c, 2, 6);
                } else {
                    const uint32_t s3 = sp + 352, t4 = sp + 576, t5 = sp + 544, t6 = sp + 560;
                    if (kind == 3) {               /* about the matrix's own axis: inverse rotation, then cross products */
                        R5900Reg128 r2, r3, r4, r5, r6, r7, r8, r9;
                        LQ(wm + 48, VF(2)); LQ(wm + 32, &r4); LQ(wm + 16, &r3); LQ(wm + 0, &r2);
                        vu0_move(c, 0xf, 3, 2, 0, 0);
                        vu0_fmac(c, VU0_SUB, 2, 0xe, 2, 2, -1, 0, 0);
                        vu0_move(c, 0xf, 4, 2, 0, 0);
                        r5 = vu0_vf(c, 2);
                        r6 = mmi_pextlw(r3, r2); r7 = mmi_pextuw(r3, r2);
                        r8 = mmi_pextlw(r5, r4); r9 = mmi_pextuw(r5, r4);
                        r2 = mmi_pcpyld(r8, r6); r3 = mmi_pcpyud(r6, r8); r4 = mmi_pcpyld(r9, r7);
                        c->vu0.vf[5] = r2; c->vu0.vf[6] = r3; c->vu0.vf[7] = r4;
                        vu0_fmac(c, VU0_MUL, VU0_ACC, 0xe, 5, 3, 0, 0, 0);
                        vu0_fmac(c, VU0_MADD, VU0_ACC, 0xe, 6, 3, 1, 0, 0);
                        vu0_fmac(c, VU0_MADD, 2, 0xe, 7, 3, 2, 0, 0);
                        vu0_fmac(c, VU0_SUB, 2, 0xe, 4, 2, -1, 0, 0);
                        SQ(s3, &r2); SQ(s3 + 16, &r3); SQ(s3 + 32, &r4); SQ(s3 + 48, VF(2));
                        { const R5900Reg128 t = vu0_vf(c, 0); SQ(sp + 400, &t); }
                        rt_sw(c, sp + 560, 0); rt_sw(c, sp + 564, 0x3F800000u); rt_sw(c, sp + 568, 0); rt_sw(c, sp + 572, 0);
                        LQ(sp + 336, VF(1)); LQ(LW(in + 88) + 48, VF(2));
                        vu0_fmac(c, VU0_SUB, 1, 0xe, 1, 2, -1, 0, 0);
                        SQ(t4, VF(1));
                        LQ(t4, VF(1));
                        lq4(c, 2, s3);
                        vu0_fmac(c, VU0_MUL, VU0_ACC, 0xf, 2, 1, 0, 0, 0);
                        vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, 3, 1, 1, 0, 0);
                        vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, 4, 1, 2, 0, 0);
                        vu0_fmac(c, VU0_MADD, 1, 0xf, 5, 1, 3, 0, 0);
                        SQ(t4, VF(1));
                        LQ(t6, VF(1)); LQ(t4, VF(2));
                        opcross(c, 1, 2);
                        SQ(t5, VF(1)); LQ(t5, VF(1));
                        vnorm(c);
                        SQ(t5, VF(1));
                        LQ(t5, VF(1)); LQ(t6, VF(2));
                        opcross(c, 1, 2);
                        SQ(t4, VF(1)); LQ(t4, VF(1));
                        vnorm(c);
                        SQ(t4, VF(1));
                        rt_sw(c, sp + 556, 0);
                    } else {                       /* kind 4: facing the camera */
                        LQ(sp + 336, VF(1)); LQ(wm + 48, VF(2));
                        vu0_fmac(c, VU0_SUB, 1, 0xe, 1, 2, -1, 0, 0);
                        SQ(t4, VF(1)); LQ(t4, VF(1));
                        vnorm(c);
                        SQ(t4, VF(1));
                        LQ(sp + 304, VF(1)); LQ(t4, VF(2));
                        opcross(c, 1, 2);
                        SQ(t5, VF(1)); LQ(t5, VF(1));
                        vnorm(c);
                        SQ(t5, VF(1));
                        LQ(t4, VF(1)); LQ(t5, VF(2));
                        opcross(c, 1, 2);
                        SQ(t6, VF(1)); LQ(t6, VF(1));
                        vnorm(c);
                        SQ(t6, VF(1));
                        rt_sw(c, sp + 556, 0);
                    }
                    rt_sw(c, sp + 572, 0); rt_sw(c, sp + 588, 0);
                    lq4(c, 2, LW(in + 88));
                    lq4(c, 6, t5);
                    mmul(c, 2, 6);
                }
                sq4(c, 6, in);
                SW(in + 88, in);
                NSUB(EEP_S_NC_ITEM);
            }
            {                                      /* the last item seen per node group */
                uint32_t gt = LW(obj + 328);
                if (gt == 0) continue;
                int32_t g = LH(gt + ((uint32_t)LH(it + 2) << 4));
                if (g < 0 || g >= 32) continue;
                SH(G + 1076 + 2 * (uint32_t)g, (uint32_t)i & 0xffffu);
            }
        }
    }
    lz_flush(c);
    s5flush(c, s5);

    NSUB(EEP_S_NC_PACK);
    /* the box tests: per pass list, groups of 8 through VIF0 / VU0 (skip mode: all but the call's last group with
       VI01 computed here, their VIF0 data not parsed - ff12_vif0.c ff12_vif0_skip_boxes) */
    {
        uint32_t s3 = obj + 352;
        const int skip = ncull_skip && image_b();
        if (skip) bc_mats(c, obj);
        if (skip && (ff12_nvis & 8)) sc_begin(c, obj);
#ifndef HLE_VITA
        if (nv_chk < 0) { const char *e = getenv("FF12_SPH_CHECK"); nv_chk = e && atoi(e); }
#else
        nv_chk = 0;
#endif
        const uint32_t lastl = (int32_t)LW(obj + 376) > 0 ? obj + 368 : obj + 352;   /* the list of the last group */
        uint32_t pvi = 0;                          /* the previous group's VI01 when computed here */
        int pnv = 0;                               /* (--nvis: the previous group's halfword written already) */
        int pnat = 0;
        for (int32_t pass = 1; pass >= 0; pass--, s3 += 16) {
            if (pass == 0) BE(0x00268fb8u);
            int32_t cnt = (int32_t)LW(s3 + 8);
            uint32_t list = LW(s3), vis = LW(s3 + 4);
            int32_t done = 0, s1 = 0;
            if (cnt == 0) continue;
            int16_t slot[24];                      /* the material in each packet slot (sp+960, 16 + the words after) */
            for (int k = 15; k >= 0; k--) { slot[k] = -1; if (k) BE(0x00268fe0u); }
            for (int k = 16; k < 24; k++) slot[k] = (int16_t)rt_lh(c, sp + 960 + 2 * k);
            if (cnt > 0) {
                const uint32_t items = LW(obj + 300), insts = LW(obj + 336);
                for (;;) {
                    int32_t s0 = cnt - done;
                    if (!(s0 < 9)) s0 = 8;
                    if (skip && (ff12_nvis & 8) && !(s3 == lastl && done + s0 >= cnt)) {   /* --nvis 8 (above) */
                        pnv = 1;
                        st_groups++;
                        st_nvis_groups++;
                        uint32_t h = P2 + 16 * LW(P2 + 32), t1 = LW(h + 4), q = 10u * (uint32_t)s0 + 2u;
                        SW(h + 4, t1 + 16 * q);
                        dl_val(c, t1, q | 0x10000000u, 0, 0x01000404u, ((5u * (uint32_t)s0) << 17) | 0x6c000008u);
                        uint32_t a3 = t1 + 16, known = 0, kc = 0;
                        const uint32_t mats = LW(obj + 344);
                        for (int32_t k = 0; k < s0; k++) {
                            uint32_t ix = LHU(list);
                            list += 2;
                            uint32_t item = items + 48u * ix, inst = insts + 96u * ix;
                            uint32_t mat = LHU(item + 20), wm = LW(inst + 88);
                            uint32_t box = otab + ((LW(otab + ((uint32_t)LH(item) << 2) + 4) & 0xffffffu) << 4);
                            int si = s1 < 24 ? s1 : 23;
                            if ((int32_t)slot[si] != (int32_t)mat) {   /* lh against lhu, as the original */
                                slot[si] = (int16_t)mat;
                                dl_copy(c, a3, mats + 208u * mat, 4);
                            }
                            a3 += 64;
                            dl_copy(c, a3, wm, 4);
                            a3 += 64;
                            dl_copy(c, a3, box, 2);
                            a3 += 32;
                            const uint8_t *aq = nv_ptr((mats + 208u * mat) & ~15u, 64);
                            float P[3], r2s;
                            NSUB(EEP_S_NC_BOX);
                            int sc_ok = LHU(item + 10) == 0 && sc_get(ix, wm, box, P, &r2s);   /* (kinds 1-4: billboards) */
                            int s = sc_ok ? sph_test(aq, P, r2s) : -1;
                            if (s >= 0) { known |= 1u << k; kc |= (uint32_t)s << (2 * k); st_sph[s ? 1 : 0]++; }
                            if (s < 0 || nv_chk) {
                                memcpy(nv_buf + 160 * k, aq, 64);
                                memcpy(nv_buf + 160 * k + 64, nv_ptr(wm & ~15u, 64), 64);
                                memcpy(nv_buf + 160 * k + 128, nv_ptr(box & ~15u, 32), 32);
                            }
                            NSUB(EEP_S_NC_PACK);
                            s1++;
                            if (k + 1 < s0) BE(0x002690a8u);
                        }
                        dl_val(c, a3, 0, (uint32_t)s0 | 0x04000000u, 0x14000000u, 0x10000000u);
                        { uint32_t hh = 1u - LW(P2 + 32); SW(P2 + 32, hh); SW(P2 + 16 * hh + 4, LW(P2 + 16 * hh)); }   /* fn_0025d6a0 */
                        NSUB(EEP_S_NC_BOX);
                        uint32_t v = ff12_vu0cull_vi01(nv_buf, (uint32_t)s0, known, kc);
                        if (nv_chk) {                      /* (host FF12_SPH_CHECK: the settled boxes against the exact test) */
                            uint32_t x = ff12_vu0cull_vi01(nv_buf, (uint32_t)s0, 0, 0);
                            for (int32_t k = 0; k < s0; k++)
                                if (known >> k & 1) {
                                    st_sph_chk++;
                                    if (((v >> (2 * k)) & 2) != ((x >> (2 * k)) & 2) && st_sph_bad++ < 20)
                                        LOG("NVIS 8 sphere check f%llu: box %d: sphere %u, exact %u\n", (unsigned long long)hle_frame, k,
                                            (v >> (2 * k)) & 3, (x >> (2 * k)) & 3);
                                }
                        }
                        NSUB(EEP_S_NC_PACK);
                        SH(vis, v);
                        vis += 2;
                        {                                  /* fn_0025d6d0's closing quadwords (the send itself: none) */
                            uint32_t a0 = P2 + 16u * (1u - LW(P2 + 32)), p = LW(a0 + 4);
                            SW(a0 + 4, p + 16);
                            dl_val(c, p, 0x10000000u, 0, 0, 0x10000000u);
                            p = LW(a0 + 4);
                            SW(a0 + 4, p + 16);
                            dl_val(c, p, 0x70000000u, 0, 0, 0);
                        }
                        if (!hle_in_intr) { uint32_t nm = done ? 12u : 11u; hle_stat_mmio += nm; hle_safe_points(c, 50, nm); }
                        done += s0;
                        s1 -= ((s1 < 0 ? s1 + 15 : s1) >> 4) << 4;
                        cnt = (int32_t)LW(s3 + 8);
                        if (!(done < cnt)) break;
                        BE(0x00269010u);
                        continue;
                    }
                    if (skip && ff12_nvis == 1 && !(s3 == lastl && done + s0 >= cnt)) {   /* --nvis: the group's codes from the
                                                      records in place (the call's last group runs on VU0 as before:
                                                      the VU0 state it leaves is read later - character lighting) */
                        pnv = 1;
                        uint32_t gix[8], gmt[8];
                        const uint32_t mats = LW(obj + 344);
                        st_groups++;
                        st_nvis_groups++;
                        for (int32_t k = 0; k < s0; k++) {
                            uint32_t ix = LHU(list);
                            list += 2;
                            uint32_t item = items + 48u * ix, inst = insts + 96u * ix;
                            uint32_t mat = LHU(item + 20), wm = LW(inst + 88);
                            uint32_t box = otab + ((LW(otab + ((uint32_t)LH(item) << 2) + 4) & 0xffffffu) << 4);
                            gix[k] = ix; gmt[k] = mat;
                            if (k + 1 < s0) { uint32_t nx = peek16(c, list); pf(c, items + 48u * nx); pf(c, insts + 96u * nx + 88); }
                            memcpy(nv_buf + 160 * k, nv_ptr((mats + 208u * mat) & ~15u, 64), 64);
                            memcpy(nv_buf + 160 * k + 64, nv_ptr(wm & ~15u, 64), 64);
                            memcpy(nv_buf + 160 * k + 128, nv_ptr(box & ~15u, 32), 32);
                            s1++;
                            if (k + 1 < s0) BE(0x002690a8u);
                        }
                        NSUB(EEP_S_NC_BOX);
                        uint32_t v = box_codes(nv_buf, (uint32_t)s0, gix, gmt);
                        NSUB(EEP_S_NC_PACK);
                        SH(vis, v);
                        vis += 2;
                        if (nv_vu0 < 0) { const char *e = getenv("FF12_NVIS_VU0"); nv_vu0 = e ? atoi(e) : 1; }
                        if (nv_vu0 & 1) ff12_vif0_skip_now(nv_buf, (uint32_t)s0);   /* (VU0 data memory as the UNPACK leaves it) */
                        if (nv_vu0 & 2) hle_dmac_raise(0);
                        if ((nv_vu0 & 4) && !hle_in_intr) { hle_stat_mmio += 12; hle_safe_points(c, 50, 12); nv_charged++; }
                        done += s0;
                        s1 -= ((s1 < 0 ? s1 + 15 : s1) >> 4) << 4;
                        cnt = (int32_t)LW(s3 + 8);
                        if (!(done < cnt)) break;
                        BE(0x00269010u);
                        continue;
                    }
                    dl_flush(c);                           /* (--nvis 8: the logged groups' scratchpad first) */
                    uint32_t h = P2 + 16 * LW(P2 + 32), t1 = LW(h + 4);
                    uint32_t q = 10u * (uint32_t)s0 + 2u;
                    SW(h + 4, t1 + 16 * q);
                    rtx_sd(c, t1, (uint64_t)(q | 0x10000000u));
                    SW(t1 + 8, 0x01000404u);           /* STCYCL 4, 4 */
                    SW(t1 + 12, ((5u * (uint32_t)s0) << 17) | 0x6c000008u);   /* UNPACK V4-32 10 n qw to VU 8 */
                    uint32_t a3 = t1 + 16;
                    uint32_t gix[8], gmt[8];               /* (the group's items and materials: the box code cache) */
                    st_groups++;
                    for (int32_t k = 0; k < s0; k++) {
                        uint32_t ix = LHU(list);
                        list += 2;
                        uint32_t item = items + 48u * ix, inst = insts + 96u * ix;
                        gix[k] = ix;
                        gmt[k] = LHU(item + 20);
                        if (ff12_ncsp & 2) {               /* --ncsp 2: the next item's world matrix and box (its records
                                                              were fetched one item ago), the records two ahead; across
                                                              groups (the list runs on) */
                            if (done + k + 1 < (int32_t)peek32(c, s3 + 8)) {
                                uint32_t nx = peek16(c, list), ni = items + 48u * nx, nw = peek32(c, insts + 96u * nx + 88);
                                pf(c, nw); pf(c, nw + 32);
                                uint32_t ob = peek32(c, otab + ((uint32_t)(int32_t)(int16_t)peek16(c, ni) << 2) + 4);
                                pf(c, otab + ((ob & 0xffffffu) << 4));
                                if (done + k + 2 < (int32_t)peek32(c, s3 + 8)) {
                                    uint32_t n2 = peek16(c, list + 2);
                                    pf(c, items + 48u * n2); pf(c, insts + 96u * n2 + 88);
                                }
                            }
                        } else if (k + 1 < s0) {           /* (the next item's records, ahead of their use) */
                            uint32_t nx = LHU(list);
                            pf(c, items + 48u * nx); pf(c, insts + 96u * nx + 88);
                        }
                        uint32_t mat = LHU(item + 20), wm = LW(inst + 88);
                        uint32_t box = otab + ((LW(otab + ((uint32_t)LH(item) << 2) + 4) & 0xffffffu) << 4);
                        int si = s1 < 24 ? s1 : 23;
                        if ((int32_t)slot[si] != (int32_t)mat) {    /* lh against lhu, as the original */
                            slot[si] = (int16_t)mat;
                            qcopyn(c, a3, LW(obj + 344) + 208u * mat, 4);
                        }
                        a3 += 64;
                        qcopyn(c, a3, wm, 4);
                        a3 += 64;
                        qcopyn(c, a3, box, 2);
                        a3 += 32;
                        s1++;
                        if (k + 1 < s0) BE(0x002690a8u);
                    }
                    SW(a3 + 4, (uint32_t)s0 | 0x04000000u);   /* ITOP n */
                    SW(a3 + 8, 0x14000000u);                  /* MSCAL 0 */
                    SW(a3 + 12, 0x10000000u);                 /* FLUSHE */
                    SW(a3, 0);
                    const uint8_t *bx = NULL;
                    if (skip && !(s3 == lastl && done + s0 >= cnt) && ff12_vif0_idle())
                        bx = hptr(t1 + 16, 160u * (uint32_t)s0);
                    NSUB(bx ? EEP_S_NC_SEND : EEP_S_NC_LAST);
                    ICW(ic_dma, ic_dman, {
                        if (bx) v_swap(c);                 /* (5: the guest's calls reproduced, vsend below) */
                        else call(c, 0x002691ccu, fn_0025d6a0);
                        if (done != 0 && !pnv) {
                            if (bx) v_mmio(c);             /* fn_0025d7d0: sceDmaSync's read of D0_CHCR */
                            else call(c, 0x002691dcu, fn_0025d7d0);
                            SH(vis, pnat ? pvi : (uint32_t)vu0_cfc2(c, 1));
                            vis += 2;
                        }
                        pnv = 0;
                        done += s0;
                        if (bx) {
                            NSUB(EEP_S_NC_BOX);
                            ICW(ic_box, ic_boxn, pvi = box_codes(bx, (uint32_t)s0, gix, gmt));
                            NSUB(EEP_S_NC_SEND);
                            st_skipped++;
                            v_send(c, bx, (uint32_t)s0);
                        } else call(c, 0x00269200u, fn_0025d6d0);
                        pnat = bx != NULL;
                    });
                    NSUB(EEP_S_NC_PACK);
                    s1 -= ((s1 < 0 ? s1 + 15 : s1) >> 4) << 4;
                    cnt = (int32_t)LW(s3 + 8);
                    if (!(done < cnt)) break;
                    BE(0x00269010u);
                }
            }
            if (done != 0 && pnv) { pnv = 0; continue; }   /* (--nvis: each group's halfword written already) */
            if (done != 0) {
                NSUB(EEP_S_NC_LAST);
                call(c, 0x00269238u, fn_0025d7d0);
                SH(vis, pnat ? pvi : (uint32_t)vu0_cfc2(c, 1));
                pnat = 0;
            }
        }
    }
    dl_flush(c);
    if (ncull_skip && (ff12_nvis & 1) && st_nvis_groups) {   /* --nvis: the sends' MMIO safe points, as one charge */
        static uint64_t charged;
        uint64_t n = st_nvis_groups - nv_charged - charged;
        charged = st_nvis_groups - nv_charged;
        if (n && !hle_in_intr) hle_safe_points(c, 50, (uint32_t)(12 * n));
    }
done:
    SW(obj + 412, 1);
    setr(c, 2, 1);
    setr(c, 29, sp0);
    c->r[31].d[0] = ra;
    st_calls++;
    NSUB(eep_prev);
}

/* ---- --ncull 2: the check (host) */
#ifndef HLE_VITA
static uint8_t *ck_ram0, *ck_ramn;
static uint8_t ck_vu0[2][8192];
static R5900Ctx ck_c0, ck_cn;
static void ck_mismatch(const char *what, uint32_t a, const void *nat, const void *org, int n)
{
    st_bad++;
    if (st_bad > 20) return;
    char hn[3 * 16 + 1] = "", ho[3 * 16 + 1] = "";
    for (int k = 0; k < n && k < 16; k++) {
        snprintf(hn + 3 * k, 4, " %02x", ((const uint8_t *)nat)[k]);
        snprintf(ho + 3 * k, 4, " %02x", ((const uint8_t *)org)[k]);
    }
    LOG("NCULL check f%llu call %llu: %s %08x: native%s / original%s\n", (unsigned long long)hle_frame,
        (unsigned long long)st_check, what, (unsigned)a, hn, ho);
}
#endif

#ifndef HLE_VITA
/* the state a run starts from: guest RAM (the scratchpad included), the context, VU0 memory, the VIF0 ITOP */
static uint32_t ck_itop0;
static void ck_save(R5900Ctx *c)
{
    memcpy(ck_ram0, hle_ram, hle_ram_end);
    ck_c0 = *c;
    memcpy(ck_vu0[0], rt_vu0_mem - 0x4000, 4096); memcpy(ck_vu0[0] + 4096, rt_vu0_mem, 4096);
    ck_itop0 = rt_vu0_itop;
}
static void ck_restore(R5900Ctx *c)
{
    memcpy(hle_ram, ck_ram0, hle_ram_end);
    *c = ck_c0;
    memcpy(rt_vu0_mem - 0x4000, ck_vu0[0], 4096); memcpy(rt_vu0_mem, ck_vu0[0] + 4096, 4096);
    rt_vu0_itop = ck_itop0;
}
/* the native run's end state (saved) against the original's (live) */
static void ck_compare(R5900Ctx *c, uint32_t sp0)
{
    const uint32_t ram = hle_ram_end;
    uint8_t *vu0m = rt_vu0_mem - 0x4000;
    uint64_t bad0 = st_bad;
    st_check++;
    /* guest RAM but the stack below the caller's sp (the frame, the callees' frames: dead) */
    const uint32_t slo = sp0 > 0x10000u ? sp0 - 0x10000u : 0;
    for (uint32_t a = 0; a < ram; a += 4096) {
        if (a + 4096 > slo && a < sp0) {
            for (uint32_t b = a; b < a + 4096; b += 16)
                if ((b + 16 <= slo || b >= sp0) && memcmp(hle_ram + b, ck_ramn + b, 16))
                    ck_mismatch("RAM", b, ck_ramn + b, hle_ram + b, 16);
            continue;
        }
        if (!memcmp(hle_ram + a, ck_ramn + a, 4096)) continue;
        for (uint32_t b = a; b < a + 4096; b += 16)
            if (memcmp(hle_ram + b, ck_ramn + b, 16)) ck_mismatch("RAM", b, ck_ramn + b, hle_ram + b, 16);
    }
    static const int keep[] = {2, 16, 17, 18, 19, 20, 21, 22, 23, 28, 29, 30, 31};
    for (unsigned k = 0; k < sizeof keep / sizeof keep[0]; k++)
        if (c->r[keep[k]].d[0] != ck_cn.r[keep[k]].d[0])
            ck_mismatch("GPR", (uint32_t)keep[k], &ck_cn.r[keep[k]], &c->r[keep[k]], 8);
    for (int k = 20; k < 28; k++)
        if (c->fpr[k].u != ck_cn.fpr[k].u) ck_mismatch("FPR", (uint32_t)k, &ck_cn.fpr[k], &c->fpr[k], 4);
    for (int k = 1; k < 32; k++)
        if (memcmp(&c->vu0.vf[k], &ck_cn.vu0.vf[k], 16)) ck_mismatch("VF", (uint32_t)k, &ck_cn.vu0.vf[k], &c->vu0.vf[k], 16);
    if (memcmp(&c->vu0.acc, &ck_cn.vu0.acc, 16)) ck_mismatch("ACC", 0, &ck_cn.vu0.acc, &c->vu0.acc, 16);
    for (int k = 0; k < 32; k++)
        if (c->vu0.vi[k] != ck_cn.vu0.vi[k]) ck_mismatch("VI", (uint32_t)k, &ck_cn.vu0.vi[k], &c->vu0.vi[k], 4);
    if (memcmp(vu0m, ck_vu0[1], 4096)) ck_mismatch("VU0 micro memory", 0, ck_vu0[1], vu0m, 16);
    for (uint32_t b = 0; b < 4096; b += 16)
        if (memcmp(rt_vu0_mem + b, ck_vu0[1] + 4096 + b, 16))
            ck_mismatch("VU0 data", b, ck_vu0[1] + 4096 + b, rt_vu0_mem + b, 16);
    if (st_bad != bad0 && st_badcalls++ < 3) {
        uint32_t obj = (uint32_t)ck_c0.r[4].d[0];
        LOG("NCULL check call %llu: object %08x, materials %08x x %u, LOD types %08x, items %u\n",
            (unsigned long long)st_check, (unsigned)obj, (unsigned)gw(obj + 344), (unsigned)gw(obj + 392),
            (unsigned)gw(obj + 316), (unsigned)gw(obj + 296));
    }
}
/* --ncull 4: the same inputs perturbed so the paths the replays do not reach run (both runs get the same
   perturbation, and the game then goes on from the real state): a depth range on every material (+204), flag bit 30
   with live per-node states, the billboard kinds, LOD groups with obj+0xe4 = 0 (LOD by depth), animated instances,
   a dirty view. Only pointers inside guest RAM are followed. */
static int inram(uint32_t a, uint32_t n) { return a >= 0x4000u && a < hle_ram_end && n <= hle_ram_end - a; }
static void ck_fuzz(uint32_t obj, uint32_t seed)
{
    uint32_t n = gw(obj + 296), items = gw(obj + 300), insts = gw(obj + 336), mats = gw(obj + 344), nm = gw(obj + 392);
    uint32_t nodes = gw(obj + 328), states = gw(obj + 348), lods = gw(obj + 312), nl = gw(obj + 292);
    if (n > 8192 || nm > 1024 || !inram(items, 48 * n) || !inram(insts, 96 * n) || !inram(mats, 208 * nm)) return;
    for (uint32_t k = 0; k < nm; k++) {
        float r = 2.0f + (float)((seed + k) % 5);
        uint32_t u; memcpy(&u, &r, 4);
        sw_(mats + 208 * k + 204, u);
    }
    sw_(obj + 228, 0);
    if (!(nl > 0 && nl < 4096 && inram(lods, 48 * nl) && inram(gw(obj + 340), 4 * nl))) {
        /* no LOD groups here: 4 made up at the top of RAM (thresholds 40 / 120 / 400 / -1, levels 0-3) */
        const uint32_t tab = hle_ram_end - 0x400u, cache = tab + 0x300u;
        static const float th[4] = {40.0f, 120.0f, 400.0f, -1.0f};
        for (uint32_t g = 0; g < 4; g++)
            for (uint32_t k = 0; k < 4; k++) {
                uint32_t u; memcpy(&u, &th[(k + g) & 3], 4);
                sw_(tab + 48 * g + 16 + 4 * k, k);
                sw_(tab + 48 * g + 32 + 4 * k, u);
            }
        sw_(obj + 292, 4); sw_(obj + 312, tab); sw_(obj + 340, cache);
        nl = 4; lods = tab;
    }
    uint32_t va = gw(0x004a70bcu);
    if (seed % 3 == 0 && inram(va, 56)) sw_(va + 52, gw(va + 52) | 16u);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t h = (i * 2654435761u) ^ (seed * 40503u), it = items + 48 * i, in = insts + 96 * i;
        if (h % 4 == 0 && nodes && states && inram(nodes, 16)) {
            sw_(it + 12, gw(it + 12) | 0x40000000u);
            int32_t a3 = (int16_t)gh(nodes + ((uint32_t)(int16_t)gh(it + 2) << 4) + 2);
            if (a3 >= 0 && inram(states + 12u * (uint32_t)a3, 12)) {
                float f = 0.5f; uint32_t u; memcpy(&u, &f, 4);
                sw_(states + 12u * (uint32_t)a3, 1);
                sw_(states + 12u * (uint32_t)a3 + 8, u);
            }
        }
        if (h % 5 == 1) sh_(it + 10, (uint16_t)(1 + (h >> 8) % 4));
        if (h % 6 == 2) { sh_(it + 6, (uint16_t)((h >> 4) % nl)); sh_(it + 8, (uint16_t)((h >> 9) & 3)); }
        if (h % 7 == 3 && !gw(in + 80) && inram(gw(in + 88), 64)) sw_(in + 80, gw(in + 88));
    }
}
#endif

/* the hook's side (pack_main.c ff12_c_envcull): 1 = done here, 0 = run the original */
int ff12_ncull(R5900Ctx *c, void (*guest)(R5900Ctx *))
{
    const int m = ff12_ncull_on;
    ncull_skip = m >= 5;                           /* 5, 6, 7: 1, 2, 4 with the box tests' VIF0 / VU0 work skipped */
    if (m == 1 || m == 5) { ICW(ic_sum, ic_n, ncull_run(c)); return 1; }
    if (ff12_ncull_on == 3) { ICW(ic_sum, ic_n, guest(c)); return 1; }   /* (host debug: the original, counted) */
#ifndef HLE_VITA
    if (m != 2 && m != 4 && m != 6 && m != 7) return 0;
    const uint32_t sp0 = (uint32_t)c->r[29].d[0], obj = (uint32_t)c->r[4].d[0];
    if (!ck_ram0) {
        ck_ram0 = malloc(hle_ram_end); ck_ramn = malloc(hle_ram_end);
        if (!ck_ram0 || !ck_ramn) { LOG("NCULL check: no memory for the snapshots: off\n"); ff12_ncull_on = 0; return 0; }
    }
    static uint32_t ncall;
    const int fz = (m == 4 || m == 7) && ncall++ % 4 == 0;
    extern int hle_in_intr;
    int was = hle_in_intr;
    hle_in_intr = 1;                               /* no interrupt / thread switch inside the runs */
    ck_save(c);
    if (fz) { ck_fuzz(obj, ncall); st_fuzz++; }
    ncull_run(c);
    memcpy(ck_ramn, hle_ram, hle_ram_end);
    ck_cn = *c;
    memcpy(ck_vu0[1], rt_vu0_mem - 0x4000, 4096); memcpy(ck_vu0[1] + 4096, rt_vu0_mem, 4096);
    ck_restore(c);                                 /* the original from the same state */
    if (fz) ck_fuzz(obj, ncall);
    guest(c);
    ck_compare(c, sp0);
    if (fz) { ck_restore(c); guest(c); }           /* the game goes on from the real state */
    hle_in_intr = was;
    return 1;
#else
    (void)guest;
    return 0;
#endif
}

void ff12_ncull_report(void)
{
    if (!ff12_ncull_on && !st_calls) return;
    LOG("NCULL (--ncull %d): %llu native calls, %llu items, %llu listed, %llu VIF0 groups; depth transforms %llu "
        "(full %llu); checked %llu (perturbed %llu), mismatches %llu in %llu calls\n", ff12_ncull_on,
        (unsigned long long)st_calls, (unsigned long long)st_items, (unsigned long long)st_listed,
        (unsigned long long)st_groups, (unsigned long long)st_lazy, (unsigned long long)st_lazy_full,
        (unsigned long long)st_check, (unsigned long long)st_fuzz,
        (unsigned long long)st_bad, (unsigned long long)st_badcalls);
    LOG("NCULL paths: dirty views %llu, fade steps %llu, range materials (type 3) %llu, animated instances %llu, "
        "LOD picks %llu, kinds 1-4 %llu %llu %llu %llu; box-test groups with VI01 computed here (not run on VU0) %llu (box codes from the cache %llu, computed %llu, of which not looked up: material changed %llu)\n",
        (unsigned long long)cv_dirty, (unsigned long long)cv_fade,
        (unsigned long long)cv_ty3, (unsigned long long)cv_anim, (unsigned long long)cv_lod,
        (unsigned long long)cv_kind[1], (unsigned long long)cv_kind[2], (unsigned long long)cv_kind[3],
        (unsigned long long)cv_kind[4], (unsigned long long)st_skipped,
        (unsigned long long)st_bc_hit, (unsigned long long)st_bc_miss, (unsigned long long)st_bc_skip);
    if (ff12_nvis)
        LOG("NVIS (--nvis %d): native groups %llu; sphere codes: outside %llu, inside %llu, left to the box test %llu; "
            "world spheres cached %llu, made %llu, node changes %llu; scratchpad log %llu writes, %llu quadwords kept; "
            "checked %llu, wrong %llu; undecided by: w %llu, first plane straddled x- %llu x+ %llu y- %llu y+ %llu z- %llu z+ %llu\n", ff12_nvis, (unsigned long long)st_nvis_groups, (unsigned long long)st_sph[1],
            (unsigned long long)st_sph[0], (unsigned long long)st_sph[2], (unsigned long long)st_sc_hit,
            (unsigned long long)st_sc_miss, (unsigned long long)st_sc_node, (unsigned long long)st_dl_w, (unsigned long long)st_dl_q,
            (unsigned long long)st_sph_chk,
            (unsigned long long)st_sph_bad, (unsigned long long)st_sph_why[6], (unsigned long long)st_sph_why[0],
            (unsigned long long)st_sph_why[1], (unsigned long long)st_sph_why[2], (unsigned long long)st_sph_why[3],
            (unsigned long long)st_sph_why[4], (unsigned long long)st_sph_why[5]);
#ifndef HLE_VITA
    if (ic_n) {
        static const char *nm[] = {"set-up", "items", "transforms", "LOD", "billboards", "animated", "packets",
                                   "box codes", "sends", "last group"};
        char b[600];
        int m = 0;
        for (int k = EEP_S_NC_SETUP; k < EEP_NSUB; k++)
            m += snprintf(b + m, sizeof b - m, "%s%s %.0f", k > EEP_S_NC_SETUP ? ", " : "", nm[k - EEP_S_NC_SETUP],
                          (double)ic_part[k] / (double)ic_n);
        LOG("NCULL icount by part (host instructions per call): %s\n", b);
    }
#endif
    if (ic_n)
        LOG("NCULL icount (FF12_ICOUNT window, --ncull %d): %llu calls, %.0f host instructions per call (the box "
            "tests' VIF0 send / sync calls: %.0f in %.1f groups)\n", ff12_ncull_on, (unsigned long long)ic_n,
            (double)ic_sum / (double)ic_n, (double)ic_dma / (double)ic_n, (double)ic_dman / (double)ic_n);
    if (ic_boxn)
        LOG("NCULL icount: of which the box codes computed in C %.0f per call (%.1f groups)\n", (double)ic_box / (double)ic_n,
            (double)ic_boxn / (double)ic_n);
}
