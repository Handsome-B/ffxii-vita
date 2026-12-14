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
#include "ff12_helper.h"

int ff12_ncull_on = FF12_DEF_NCULL;                                 /* --ncull: 0 off, 1 native, 5 + box tests not on VU0; host: 2 / 6 check
                                                      1 / 5, 4 / 7 check + perturbed, 3 original counted */
int ff12_ncsp = FF12_DEF_NCSP;                                     /* --ncsp N (field), bits: 1 --ncull 5's group send makes its 10 MMIO safe points
                                                      as one exact span (hle_safe_points: at once when no event is due);
                                                      2 the box packets' world matrix / box prefetched an item ahead */
/* batch 3 lane K (all default 0, read at start; pack_main.c's argument chain: ff12_ncull_b3k_arg):
   --bbfast N (K1): 1 the billboard kinds 1-4's products without the dead result clamps (bb_mat); 2 (host) both ways, compared
   --itemsel N (K2): 1 the item loop visits only the items that pass the call's group-mask and selection-bit tests (index
                     lists per (bitsel, group mask), made from the item snapshots); the skipped items' back-edges are taken
                     in bulk (be_bulk: the slow path at the same back-edge count). 2 (host) the skipped items checked
   --itempf 1 (K3): prefetches in the item loop (the node entry and LOD word of the item 8 ahead) and in the rotating
                     snapshot / instance checks (8 records ahead) - the same reads and values
   --ncsz 1 (P4, debug): the item loop's parts as --eeprof sub-zones (head / node / instance / depth / list / back-edge /
                     last seen / the two rotating checks) and the exits counted (NCSTAT lines every 300 calls)
   batch 5 lane N (default off):
   --ngrp N (N1): 1 the item's node group and depth slot (node table obj+0x148 +0 / +2) kept in the item snapshot (NI), made
                     with it, the table's address in its signature, the same rotating slice compare as the records; the
                     last-seen store reads them (no node table read). 2 (check) every listed item's kept value compared
                     with the guest's, counted (NCULL2 ngrp line); the guest's value is used
   --nislice N (N2): the rotating item snapshot check compares N records a call (default 256) */
int b3k_bbfast = FF12_DEF_BBFAST, b3k_itemsel, b3k_sz, b3k_itempf, b5_ngrp = FF12_DEF_NGRP, b5_nislice = FF12_DEF_NISLICE;   /* (--ngrp / --nislice: Vita defaults since batch 6) */   /* (--bbfast: a Vita default since batch 3) */
/* lane NC (2026-11-24, branch nc; default 0, read at start):
   --ncdbg N (debug, measurement only: the device's run-twice bounds; the picture stays, the time doubles): 1 the box codes'
                     fv_vis twice per listed item; 2 the animated items' micro call twice; 4 (ff12_nenv.c) the env pass's item
                     loop twice (its own retry path); 8 (ff12_nchar.c) the builder's record made twice (the second not sent)
   --nc N (the lane's items, bits: see each) */
int ff12_ncdbg, ff12_nc = FF12_DEF_NC;   /* --nc: Vita default 7 (ff12_defaults.h) */
uint64_t ff12_nc_unc[6];
static volatile uint32_t nc_sink;
int ff12_ncull_b3k_arg(const char *a, const char *v)
{
    if (!strcmp(a, "--bbfast")) b3k_bbfast = atoi(v);
    else if (!strcmp(a, "--itemsel")) b3k_itemsel = atoi(v);
    else if (!strcmp(a, "--ncsz")) b3k_sz = atoi(v);
    else if (!strcmp(a, "--itempf")) b3k_itempf = atoi(v);
    else if (!strcmp(a, "--ngrp")) b5_ngrp = atoi(v);
    else if (!strcmp(a, "--ncdbg")) ff12_ncdbg = atoi(v);
    else if (!strcmp(a, "--nc")) ff12_nc = atoi(v);
    else if (!strcmp(a, "--fvpar")) { extern int ff12_fvpar; ff12_fvpar = atoi(v); }
    else if (!strcmp(a, "--hp")) ff12_hp_on = atoi(v);
    else if (!strcmp(a, "--nrec")) { extern int ff12_nrec_opt; ff12_nrec_opt = atoi(v); }   /* (lane NREC, ff12_nchar.c) */
    else if (!strcmp(a, "--nreckb")) { extern int ff12_nreckb; ff12_nreckb = atoi(v); }
    else if (!strcmp(a, "--hpspin")) ff12_hp_spin = atoi(v);
    else if (!strcmp(a, "--nrecjoin")) { extern int ff12_nrecjoin; ff12_nrecjoin = atoi(v); }
    else if (!strcmp(a, "--nrecvb")) { extern int ff12_nrecvb; ff12_nrecvb = atoi(v); }
    else if (!strcmp(a, "--nrecauto")) { extern int ff12_nrecauto; ff12_nrecauto = atoi(v); }
    else if (!strcmp(a, "--nrechi")) { extern int ff12_nrechi; ff12_nrechi = atoi(v); }
    else if (!strcmp(a, "--nreclo")) { extern int ff12_nreclo; ff12_nreclo = atoi(v); }
    else if (!strcmp(a, "--hpprio")) { extern int ff12_hp_prio; ff12_hp_prio = (int)strtol(v, NULL, 0); }
    else if (!strcmp(a, "--hpmask")) { extern int ff12_hp_mask; ff12_hp_mask = (int)strtol(v, NULL, 0); }
    else if (!strcmp(a, "--nislice")) { b5_nislice = atoi(v); if (b5_nislice < 1) b5_nislice = 1; if (b5_nislice > 65535) b5_nislice = 65535; }
    else return 0;
    return 1;
}
static uint64_t ic_sum, ic_n;                      /* host FF12_ICOUNT window: instructions of the calls (1, 3) */
static uint64_t ic_dma, ic_dman;                   /* ... of which the box tests' send / sync calls (1) */
static uint64_t ic_box, ic_boxn;                   /* ... of which the box codes computed in C (5) */
static uint64_t st_items, st_listed, st_groups, st_check, st_bad, st_badcalls, st_lazy, st_lazy_full;
static uint64_t st_fuzz;
static int ncp_on;                                 /* (--ncprof: this call timed) */
static uint64_t ncp_walk;
uint64_t ff12_mono_us(void);   /* (pack_main.c; was the pacing clock) */                            /* --ncull 4: calls checked on perturbed inputs */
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
/* (--bbfast, K1) the three above with each operand lane clamped once and no result clamp (results are clean under
   round-toward-zero + flush-to-zero: finite, never denormal) - the same operations in the same order, the same
   registers written (VF[b..b+3] and ACC; VF01.xyz and ACC.xyz; VF01.xyz, VF02 and Q) */
VI void mmul_f(R5900Ctx *c, int a, int b)
{
    uint32_t A[4][4], B[4][4];
    for (int k = 0; k < 4; k++)
        for (int l = 0; l < 4; l++) { A[k][l] = vu0_clamp(vu0_lane(c, a + k, l)); B[k][l] = vu0_clamp(vu0_lane(c, b + k, l)); }
    uint32_t acc[4] = {0, 0, 0, 0};
    for (int j = 0; j < 4; j++) {
        uint32_t r[4];
        for (int l = 0; l < 4; l++) {
            uint32_t x = vu0_fmac1(VU0_MUL, 0u, A[0][l], B[j][0], 3, 1);
            x = vu0_fmac1(VU0_MADD, x, A[1][l], B[j][1], 7, 1);
            x = vu0_fmac1(VU0_MADD, x, A[2][l], B[j][2], 7, 1);
            acc[l] = x;
            r[l] = vu0_fmac1(VU0_MADD, x, A[3][l], B[j][3], 7, 1);
        }
        for (int l = 0; l < 4; l++) c->vu0.vf[b + j].w[l] = r[l];
    }
    for (int l = 0; l < 4; l++) c->vu0.acc.w[l] = acc[l];
}
VI void opcross_f(R5900Ctx *c, int s, int t)
{
    const uint32_t s0 = vu0_clamp(vu0_lane(c, s, 0)), s1 = vu0_clamp(vu0_lane(c, s, 1)), s2 = vu0_clamp(vu0_lane(c, s, 2));
    const uint32_t t0 = vu0_clamp(vu0_lane(c, t, 0)), t1 = vu0_clamp(vu0_lane(c, t, 1)), t2 = vu0_clamp(vu0_lane(c, t, 2));
    const uint32_t x0 = vu0_fmac1(VU0_MUL, 0u, s1, t2, 3, 1), x1 = vu0_fmac1(VU0_MUL, 0u, s2, t0, 3, 1);
    const uint32_t x2 = vu0_fmac1(VU0_MUL, 0u, s0, t1, 3, 1);
    c->vu0.acc.w[0] = x0; c->vu0.acc.w[1] = x1; c->vu0.acc.w[2] = x2;
    const uint32_t y0 = vu0_fmac1(VU0_MSUB, x0, t1, s2, 7, 1), y1 = vu0_fmac1(VU0_MSUB, x1, t2, s0, 7, 1);
    const uint32_t y2 = vu0_fmac1(VU0_MSUB, x2, t0, s1, 7, 1);
    c->vu0.vf[1].w[0] = y0; c->vu0.vf[1].w[1] = y1; c->vu0.vf[1].w[2] = y2;
}
VI void vnorm_f(R5900Ctx *c)
{
    const uint32_t v0 = vu0_clamp(c->vu0.vf[1].w[0]), v1 = vu0_clamp(c->vu0.vf[1].w[1]), v2 = vu0_clamp(c->vu0.vf[1].w[2]);
    const uint32_t q0 = vu0_fmac1(VU0_MUL, 0u, v0, v0, 3, 1), q1 = vu0_fmac1(VU0_MUL, 0u, v1, v1, 3, 1);
    const uint32_t q2 = vu0_fmac1(VU0_MUL, 0u, v2, v2, 3, 1);
    const uint32_t sx = vu0_fmac1(VU0_ADD, 0u, vu0_fmac1(VU0_ADD, 0u, q0, q1, 3, 1), q2, 3, 1);
    const uint32_t q = vu0_sqrt(sx);
    const uint32_t w = vu0_fmac1(VU0_MUL, 0u, 0x3F800000u, q, 1, 1);
    const uint32_t r = vu0_div(0x3F800000u, w), rq = vu0_clamp(r);
    c->vu0.vf[2].w[0] = sx; c->vu0.vf[2].w[1] = q1; c->vu0.vf[2].w[2] = q2; c->vu0.vf[2].w[3] = w;
    c->vu0.vi[22] = r;
    c->vu0.vf[1].w[0] = vu0_fmac1(VU0_MUL, 0u, v0, rq, 3, 1);
    c->vu0.vf[1].w[1] = vu0_fmac1(VU0_MUL, 0u, v1, rq, 3, 1);
    c->vu0.vf[1].w[2] = vu0_fmac1(VU0_MUL, 0u, v2, rq, 3, 1);
}
#define MMUL(c, a, b) do { if (F) mmul_f(c, a, b); else mmul(c, a, b); } while (0)
#define OPCROSS(c, s, t) do { if (F) opcross_f(c, s, t); else opcross(c, s, t); } while (0)
#define VNORM(c) do { if (F) vnorm_f(c); else vnorm(c); } while (0)
/* the micro call (VCALLMSR VI27 = 0x8b8 / 8) on VF16-VF19 = [m], VF20-VF23 = [x] */
static void callms(R5900Ctx *c, uint32_t pc, uint32_t m, uint32_t x)
{
    vu0_ctc2(c, 27, 2232u >> 3);
    { extern int ff12_animvu, ff12_anlean, ff12_ncull_anlean(R5900Ctx *, uint32_t, uint32_t, uint32_t);   /* (--anlean, ECULL) */
      if (ff12_anlean && ff12_animvu && ff12_ncull_anlean(c, pc, m, x)) return; }
    lq4(c, 16, m);
    lq4(c, 20, x);
    { extern int ff12_animvu, ff12_ncull_vu117(R5900Ctx *, uint32_t); if (ff12_animvu && ff12_ncull_vu117(c, pc)) return; }   /* (--animvu, batch 3 J1: ff12_ncull_vu.c) */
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
/* --xfdefer 1 (lane FGAME): an animated item's micro call (VCALLMSR 0x117, done natively by --animvu: reads VF16-VF23,
   writes VF20-VF23, ACC, VI17, VI26; VI27 set before it) no longer forces the pending transform out first: the
   transform writes only VF01, VF04-VF11 and ACC, which entry 0x117 neither reads nor (but ACC) writes. The pending
   transform stays pending (the next item's xf_w replaces it, as it replaces any pending one); lz_acc notes that ACC
   now holds the micro call's result, so a later flush keeps that ACC. Same final VU0 state (no flags are modelled).
   When the micro call is not done natively (another image), the flush happens before it as before. */
#ifdef HLE_VITA
int ff12_xfdefer = 1;   /* 2026-12-06 Vita default (lane FGAME: Bellwyverns +4.2, Cerobi field +3.9/+7.8; exact: RAMHASH, qc 26/26, shots identical) */
#else
int ff12_xfdefer;
#endif
// 
static int lz_acc;
static uint64_t st_xfdef;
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
        lz.on = 0; st_lazy_full++;
        if (lz_acc) { const R5900Reg128 a = c->vu0.acc; xf_full(c, lz.m); c->vu0.acc = a; lz_acc = 0; }
        else xf_full(c, lz.m);
        NSUB(sub);
    }
}
/* --xfdefer 1: the animated item's micro call (callms) with the pending transform kept across a native 0x117 */
static void callms_def(R5900Ctx *c, uint32_t pc, uint32_t m, uint32_t x)
{
    vu0_ctc2(c, 27, 2232u >> 3);
    extern int ff12_animvu, ff12_ncull_vu117(R5900Ctx *, uint32_t);
    { extern int ff12_anlean, ff12_ncull_anlean(R5900Ctx *, uint32_t, uint32_t, uint32_t);   /* (--anlean, ECULL) */
      if (ff12_anlean && ff12_animvu && ff12_ncull_anlean(c, pc, m, x)) { if (lz.on) { lz_acc = 1; st_xfdef++; } return; } }
    lq4(c, 16, m);
    lq4(c, 20, x);
    if (ff12_animvu && ff12_ncull_vu117(c, pc)) { if (lz.on) { lz_acc = 1; st_xfdef++; } return; }
    const uint8_t sub = ff12_eep_sub;
    lz_flush(c);                                   /* (not native: the micro program may read anything) */
    ff12_eep_sub = sub;
    rt_vu0_callms(c, pc, (c->vu0.vi[27] & 0xFFFFu) * 8u);
}
static uint32_t xf_w(R5900Ctx *c, uint32_t ma)
{
    const uint8_t sub = ff12_eep_sub;
    NSUB(EEP_S_NC_XF);
    R5900Reg128 *m = lz.m;
    for (int k = 0; k < 4; k++) LQ(ma + 16 * k, &m[k]);
    lz.on = 1; lz_acc = 0;
    st_lazy++;
    const uint32_t w24 = c->vu0.vf[24].w[3], w25 = c->vu0.vf[25].w[3], w26 = c->vu0.vf[26].w[3], w27 = c->vu0.vf[27].w[3];
    uint32_t r[4];
    extern int ff12_nvis;
    if (ff12_nvis & 64) {                          /* --nvis 64: w = 0 r0 + 0 r1 + 0 r2 + 1 r3 is r3 but for the sign of
                                                      a zero (the VU adds no rounding to a zero; no overflow): the
                                                      callers only compare it (FLT), which sees no zero's sign */
        uint32_t a = vu0_fmac1(VU0_MUL, 0u, w24, m[3].w[0], 0, 0);
        a = vu0_fmac1(VU0_MADD, a, w25, m[3].w[1], 0, 0);
        a = vu0_fmac1(VU0_MADD, a, w26, m[3].w[2], 0, 0);
        a = vu0_fmac1(VU0_MADD, a, w27, m[3].w[3], 0, 0);
#ifndef HLE_VITA
        {   /* (host: the full chain's w against it, every transform) */
            static uint64_t nchk, nbad;
            uint32_t q[4];
            for (int j = 0; j < 4; j++) {
                uint32_t b = vu0_fmac1(VU0_MUL, 0u, w24, m[j].w[0], 0, 0);
                b = vu0_fmac1(VU0_MADD, b, w25, m[j].w[1], 0, 0);
                b = vu0_fmac1(VU0_MADD, b, w26, m[j].w[2], 0, 0);
                q[j] = vu0_fmac1(VU0_MADD, b, w27, m[j].w[3], 0, 0);
            }
            uint32_t b = vu0_fmac1(VU0_MUL, 0u, q[0], 0u, 0, 0);
            b = vu0_fmac1(VU0_MADD, b, q[1], 0u, 0, 0);
            b = vu0_fmac1(VU0_MADD, b, q[2], 0u, 0, 0);
            b = vu0_fmac1(VU0_MADD, b, q[3], 0x3F800000u, 0, 0);
            nchk++;
            if ((b & 0x7FFFFFFFu) != (a & 0x7FFFFFFFu) || ((b & 0x7FFFFFFFu) && b != a)) { if (nbad++ < 10) LOG("XFW check: %08x full, %08x short\n", b, a); }
            if ((nchk & 0x3FFFF) == 0) LOG("XFW check: %llu transforms, %llu differ\n", (unsigned long long)nchk, (unsigned long long)nbad);
        }
#endif
        NSUB(sub);
        return a;
    }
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
uint64_t ff12_mono_us(void);   /* (pack_main.c; was the pacing clock) */
static uint64_t bb_inv, bb_all_us, bb_groups;
static uint32_t box_codes2(const uint8_t *bx, uint32_t n, const uint32_t *ix, const uint32_t *mt);
static uint32_t box_codes(const uint8_t *bx, uint32_t n, const uint32_t *ix, const uint32_t *mt)
{
    if (!ff12_bcbench) return box_codes2(bx, n, ix, mt);
    ff12_bcbench_run(bx, n);
    uint64_t t0 = ff12_mono_us();
    uint32_t v = box_codes2(bx, n, ix, mt);
    bb_all_us += ff12_mono_us() - t0;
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
#ifndef HLE_VITA
            {   /* host debug FF12_NVIS_REPLAY=<lo>:<hi> (hex scratchpad offsets): only those quadwords replayed */
                static int rl = -1; static unsigned rlo, rhi;
                if (rl < 0) { const char *e = getenv("FF12_NVIS_REPLAY"); rl = e && sscanf(e, "%x:%x", &rlo, &rhi) == 2; }
                if (rl && !(16 * i >= rlo && 16 * i < rhi)) continue;
                static int sk = -1; static unsigned slo, shi;   /* FF12_NVIS_SKIP=<lo>:<hi>: those not replayed */
                if (sk < 0) { const char *e = getenv("FF12_NVIS_SKIP"); sk = e && sscanf(e, "%x:%x", &slo, &shi) == 2; }
                if (sk && 16 * i >= slo && 16 * i < shi) continue;
                static unsigned mn = ~0u, mx;
                if (16 * i < mn) mn = 16 * i;
                if (16 * i > mx) { mx = 16 * i; if ((mx & 0xFF) == 0) LOG("NVIS replay range %x..%x\n", mn, mx); }
            }
#endif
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

/* --nvis 8: the box as a world-space oriented box (centre P, half axes H[k] = W column k x half extent k): each clip
   plane's exact separation test (an OBB against a plane is exact up to rounding), so only boxes that truly cross a
   plane (or w = 0) go to the exact test. 1: made */
static int obb_world(const uint8_t *wq, const uint8_t *bq, float P[3], float H[9])
{
    float w[4][4], mn[3], mx[3];
    memcpy(w, wq, 64); memcpy(mn, bq, 12); memcpy(mx, bq + 16, 12);
    if (w[0][3] != 0.0f || w[1][3] != 0.0f || w[2][3] != 0.0f || w[3][3] != 1.0f) return 0;
    float c[3], e[3];
    for (int k = 0; k < 3; k++) { c[k] = 0.5f * (mn[k] + mx[k]); e[k] = 0.5f * (mx[k] - mn[k]); }
    float s = 0.0f;
    for (int k = 0; k < 3; k++) {
        P[k] = w[0][k] * c[0] + w[1][k] * c[1] + w[2][k] * c[2] + w[3][k];
        for (int j = 0; j < 3; j++) { H[3 * j + k] = w[j][k] * e[j]; s += fabsf(H[3 * j + k]); }
        s += fabsf(P[k]);
    }
    return s < 1e30f;
}
/* the code from the oriented box and the material matrix; -1: the exact test decides */
static int obb_test(const uint8_t *aq, const float P[3], const float H[9])
{
    float a[4][4];
    memcpy(a, aq, 64);
    const float rw[4] = {a[0][3], a[1][3], a[2][3], a[3][3]};
#define OB_R(n0, n1, n2) (fabsf((n0) * H[0] + (n1) * H[1] + (n2) * H[2]) + fabsf((n0) * H[3] + (n1) * H[4] + (n2) * H[5]) + \
                          fabsf((n0) * H[6] + (n1) * H[7] + (n2) * H[8]))
    float dw = rw[0] * P[0] + rw[1] * P[1] + rw[2] * P[2] + rw[3], rr = OB_R(rw[0], rw[1], rw[2]);
    float mag = fabsf(rw[0] * P[0]) + fabsf(rw[1] * P[1]) + fabsf(rw[2] * P[2]) + fabsf(rw[3]) + rr;
    float ws;
    if (dw - rr > mag * (1.0f / 65536.0f)) ws = 1.0f;
    else if (dw + rr < -mag * (1.0f / 65536.0f)) ws = -1.0f;
    else { st_sph[2]++; st_sph_why[6]++; return -1; }
    int inside = 1;
    for (int l = 0; l < 3; l++) {
        const float rl[4] = {a[0][l], a[1][l], a[2][l], a[3][l]};
        for (int sg = -1; sg <= 1; sg += 2) {
            float n0 = sg * rl[0] - ws * rw[0], n1 = sg * rl[1] - ws * rw[1], n2 = sg * rl[2] - ws * rw[2], n3 = sg * rl[3] - ws * rw[3];
            float d = n0 * P[0] + n1 * P[1] + n2 * P[2] + n3, r = OB_R(n0, n1, n2);
            float m = (fabsf(rl[0] * P[0]) + fabsf(rl[1] * P[1]) + fabsf(rl[2] * P[2]) + fabsf(rl[3]) + mag + r) * (1.0f / 65536.0f);
            if (d - r > m) return 3;
            if (!(-d - r > m)) { if (inside) st_sph_why[2 * l + (sg > 0)]++; inside = 0; }
        }
    }
#undef OB_R
    if (inside) return 0;
    st_sph[2]++;
    return -1;
}

/* the same test four planes at a time (NEON intrinsics; the host: ff12_neonshim.h lane by lane), the planes made once
   a call per material, the decisions by integer compares of the float bits (no VCMP + VMRS on the A9) */
#if defined(__ARM_NEON)
#include <arm_neon.h>
#else
#include "ff12_neonshim.h"
#endif
#undef SH                                   /* (the shim's helper macro; ncull's store again) */
#define SH(a, v) rtx_sh(c, (uint32_t)(a), (uint16_t)(v))
typedef struct { float px[2][8], py[2][8], pz[2][8], pw[2][8]; float rw[4]; uint32_t call, sk; float zs, zt, ze; } ObbMat;   /* [ws][plane]; sk: x / y / w columns' hash; z column = zs w + zt + e (|e|_1 = ze) */
#define OM_N 1024
static ObbMat *om;
static uint32_t om_call;
static const ObbMat *om_get(uint32_t matidx, const uint8_t *aq)
{
    if (!om) { om = calloc(OM_N, sizeof *om); if (!om) abort(); }
    if (matidx >= OM_N) return NULL;
    ObbMat *m = &om[matidx];
    if (m->call == om_call) return m;
    float a[4][4];
    memcpy(a, aq, 64);
    for (int q = 0; q < 4; q++) m->rw[q] = a[q][3];
    for (int w = 0; w < 2; w++) {
        const float ws = w ? -1.0f : 1.0f;
        for (int k = 0; k < 8; k++) {
            int pl = k < 6 ? k : k - 6, l = pl >> 1;   /* (planes 6, 7: repeats of 0, 1) */
            float sg = (pl & 1) ? 1.0f : -1.0f;
            m->px[w][k] = sg * a[0][l] - ws * a[0][3]; m->py[w][k] = sg * a[1][l] - ws * a[1][3];
            m->pz[w][k] = sg * a[2][l] - ws * a[2][3]; m->pw[w][k] = sg * a[3][l] - ws * a[3][3];
        }
    }
    {   /* (materials differ in the z column only, mostly: the side planes' key) */
        uint32_t h = 2166136261u, v;
        for (int q = 0; q < 4; q++) for (int l = 0; l < 4; l++) if (l != 2) { memcpy(&v, &a[q][l], 4); h = (h ^ v) * 16777619u; }
        m->sk = h | 1u;
        float ww = a[0][3] * a[0][3] + a[1][3] * a[1][3] + a[2][3] * a[2][3], zw = a[0][2] * a[0][3] + a[1][2] * a[1][3] + a[2][2] * a[2][3];
        m->zs = ww > 0.0f ? zw / ww : 0.0f;
        m->zt = a[3][2] - m->zs * a[3][3];
        m->ze = fabsf(a[0][2] - m->zs * a[0][3]) + fabsf(a[1][2] - m->zs * a[1][3]) + fabsf(a[2][2] - m->zs * a[2][3]) +
                fabsf(a[3][2] - m->zs * a[3][3] - m->zt);
    }
    m->call = om_call;
    return m;
}
static inline int32_t fsign_pos(float x) { int32_t i; memcpy(&i, &x, 4); return i > 0; }   /* x > 0 (finite) */
/* --nvis 16: the box's "outside" bit (code bit 1: all corners past one plane, |w| as VU CLIP) without w's sign: a
   corner has l > |w| iff l - w > 0 and l + w > 0, so the box is outside +l iff min(l - w) > 0 and min(l + w) > 0
   over its corners (= over the box: linear forms), both forms are planes of the ObbMat ([0]: l - w, [1]: l + w; the
   same for -l). 3: outside (by a margin of 2^-16 of the magnitudes), 0: not outside (every plane has a form whose
   min is below 0; cl: the cluster rule, whose max is: then every box inside the cluster is not outside), -1: the
   margin decides (the exact code). h: 0 the side planes (x-, x+, y-, y+), 1 the z planes (and x again), 2 both */
static int obb_c(const ObbMat *m, const float P[3], const float H[9], int h, int cl)
{
    const float *rw = m->rw;
    float rr = fabsf(rw[0] * H[0] + rw[1] * H[1] + rw[2] * H[2]) + fabsf(rw[0] * H[3] + rw[1] * H[4] + rw[2] * H[5]) +
               fabsf(rw[0] * H[6] + rw[1] * H[7] + rw[2] * H[8]);
    float mag = fabsf(rw[0] * P[0]) + fabsf(rw[1] * P[1]) + fabsf(rw[2] * P[2]) + fabsf(rw[3]) + rr;
    const int32x4_t z = vreinterpretq_s32_u32(vdupq_n_u32(0));
    uint32x4_t out = vdupq_n_u32(0), in = vdupq_n_u32(~0u);
    for (int hh = h == 1 ? 1 : 0; hh <= (h == 0 ? 0 : 1); hh++) {
        uint32x4_t o = vdupq_n_u32(~0u), n = vdupq_n_u32(0);
        for (int w = 0; w < 2; w++) {
            const float32x4_t px = vld1q_f32(&m->px[w][4 * hh]), py = vld1q_f32(&m->py[w][4 * hh]);
            const float32x4_t pz = vld1q_f32(&m->pz[w][4 * hh]), pw = vld1q_f32(&m->pw[w][4 * hh]);
            float32x4_t d = vmlaq_n_f32(vmlaq_n_f32(vmlaq_n_f32(pw, px, P[0]), py, P[1]), pz, P[2]);
            float32x4_t r = vabsq_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(px, H[0]), py, H[1]), pz, H[2]));
            r = vaddq_f32(r, vabsq_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(px, H[3]), py, H[4]), pz, H[5])));
            r = vaddq_f32(r, vabsq_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(px, H[6]), py, H[7]), pz, H[8])));
            float32x4_t mm = vaddq_f32(vaddq_f32(vabsq_f32(vmulq_n_f32(px, P[0])), vabsq_f32(vmulq_n_f32(py, P[1]))),
                                       vaddq_f32(vabsq_f32(vmulq_n_f32(pz, P[2])), vabsq_f32(pw)));
            mm = vmulq_n_f32(vaddq_f32(vaddq_f32(mm, r), vdupq_n_f32(mag)), 1.0f / 65536.0f);
            float32x4_t lo = vsubq_f32(d, r), hi = vaddq_f32(d, r);   /* the form's min / max over the box */
            o = vandq_u32(o, vcgtq_s32(vreinterpretq_s32_f32(vsubq_f32(lo, mm)), z));            /* min > m */
            float32x4_t neg = vsubq_f32(vsubq_f32(vdupq_n_f32(0.0f), cl ? hi : lo), mm);                            /* -(min or max) > m */
            n = vorrq_u32(n, vcgtq_s32(vreinterpretq_s32_f32(neg), z));
        }
        out = vorrq_u32(out, o);
        in = vandq_u32(in, n);
    }
    uint32x2_t o2 = vorr_u32(vget_low_u32(out), vget_high_u32(out)), i2 = vand_u32(vget_low_u32(in), vget_high_u32(in));
    if (vget_lane_u32(o2, 0) | vget_lane_u32(o2, 1)) return 3;
    if (vget_lane_u32(i2, 0) & vget_lane_u32(i2, 1)) return 0;
    return -1;
}
static int obb_test4(const ObbMat *m, const float P[3], const float H[9])
{
    const float *rw = m->rw;
    float dw = rw[0] * P[0] + rw[1] * P[1] + rw[2] * P[2] + rw[3];
    float rr = fabsf(rw[0] * H[0] + rw[1] * H[1] + rw[2] * H[2]) + fabsf(rw[0] * H[3] + rw[1] * H[4] + rw[2] * H[5]) +
               fabsf(rw[0] * H[6] + rw[1] * H[7] + rw[2] * H[8]);
    float mag = fabsf(rw[0] * P[0]) + fabsf(rw[1] * P[1]) + fabsf(rw[2] * P[2]) + fabsf(rw[3]) + rr;
    float e = mag * (1.0f / 65536.0f);
    int w;
    if (fsign_pos(dw - rr - e)) w = 0;
    else if (fsign_pos(-dw - rr - e)) w = 1;
    else { st_sph[2]++; st_sph_why[6]++; return -1; }
    const int32x4_t z = vreinterpretq_s32_u32(vdupq_n_u32(0));
    uint32x4_t out = vdupq_n_u32(0), in = vdupq_n_u32(~0u);
    for (int h = 0; h < 2; h++) {
        const float32x4_t px = vld1q_f32(&m->px[w][4 * h]), py = vld1q_f32(&m->py[w][4 * h]);
        const float32x4_t pz = vld1q_f32(&m->pz[w][4 * h]), pw = vld1q_f32(&m->pw[w][4 * h]);
        float32x4_t d = vmlaq_n_f32(vmlaq_n_f32(vmlaq_n_f32(pw, px, P[0]), py, P[1]), pz, P[2]);
        float32x4_t r = vabsq_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(px, H[0]), py, H[1]), pz, H[2]));
        r = vaddq_f32(r, vabsq_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(px, H[3]), py, H[4]), pz, H[5])));
        r = vaddq_f32(r, vabsq_f32(vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(px, H[6]), py, H[7]), pz, H[8])));
        float32x4_t mm = vaddq_f32(vaddq_f32(vabsq_f32(vmulq_n_f32(px, P[0])), vabsq_f32(vmulq_n_f32(py, P[1]))),
                                   vaddq_f32(vabsq_f32(vmulq_n_f32(pz, P[2])), vabsq_f32(pw)));
        mm = vmulq_n_f32(vaddq_f32(vaddq_f32(mm, r), vdupq_n_f32(mag)), 1.0f / 65536.0f);
        float32x4_t o = vsubq_f32(vsubq_f32(d, r), mm);
        float32x4_t ni = vsubq_f32(vsubq_f32(vsubq_f32(vdupq_n_f32(0.0f), d), r), mm);
        out = vorrq_u32(out, vcgtq_s32(vreinterpretq_s32_f32(o), z));
        in = vandq_u32(in, vcgtq_s32(vreinterpretq_s32_f32(ni), z));
    }
    uint32x2_t o2 = vorr_u32(vget_low_u32(out), vget_high_u32(out)), i2 = vand_u32(vget_low_u32(in), vget_high_u32(in));
    if (vget_lane_u32(o2, 0) | vget_lane_u32(o2, 1)) return 3;
    if (vget_lane_u32(i2, 0) & vget_lane_u32(i2, 1)) return 0;
    st_sph[2]++;
    return -1;
}

/* the compact form: one record a group (its writes are known from it: header, per item material (when its slot
   changed) / world matrix / box, tail, the two closing quadwords), replayed the same way (in reverse, each quadword once) */
typedef struct { uint32_t t1, p1, p2, s0, mat[8], wm[8], box[8]; uint16_t ix[8]; } GLog;   /* (wm 0: from ix at the flush) */
static uint32_t gl_items, gl_insts, gl_otab;   /* (--nvis 16: the call's tables for those) */
static GLog *gl;
static uint64_t st_gl_lazy, st_gl_early;
static uint32_t gl_seen_n;
static uint32_t gl_n, gl_cap;
static GLog *gl_new(void)
{
    if (gl_n == gl_cap) { gl_cap = gl_cap ? 2 * gl_cap : 1024; gl = realloc(gl, gl_cap * sizeof *gl); if (!gl) abort(); }
    return &gl[gl_n++];
}
static inline void gl_put(R5900Ctx *c, uint32_t a, const uint32_t *v, uint32_t src)   /* one quadword: value or copy */
{
    uint32_t i = ((a - 0x70000000u) & (HLE_SPR_SIZE - 1)) >> 4;
    if (dl_seen[i]) return;
    dl_seen[i] = 1;
    gl_seen_n++;
    uint8_t *d = (uint8_t *)hptr(a, 16);
    if (!d) return;
    if (v) memcpy(d, v, 16);
    else { const uint8_t *s = hptr(src, 16); if (s) memcpy(d, s, 16); else qcopy(c, a, src); }
    st_dl_q++;
}
static void gl_flush(R5900Ctx *c)
{
    if (!gl_n) return;
    memset(dl_seen, 0, sizeof dl_seen);
    /* (every write lies in [t1, t1 + its length + the closing pair) of a group: with the groups' starts few, the
       union is those ranges; once all of it is written, the older groups change nothing) */
    uint32_t bs[4], bl[4], nb = 0, want = ~0u;
    for (uint32_t g = 0; g < gl_n && nb <= 4; g++) {
        uint32_t t1 = gl[g].t1, len = 10u * gl[g].s0 + 4u, k;   /* (the closing pair right after the group) */
        for (k = 0; k < nb && bs[k] != t1; k++) {}
        if (k == nb) { if (nb == 4) { nb = 5; break; } bs[nb] = t1; bl[nb++] = len; }
        else if (len > bl[k]) bl[k] = len;
    }
    if (nb <= 4) {
        want = 0;
        for (uint32_t k = 0; k < nb; k++) want += bl[k];
        for (uint32_t g = 0; g < gl_n && want != ~0u; g++) {   /* (the closing pair: inside a range, else no early end) */
            for (int pp = 0; pp < 2; pp++) {
                uint32_t a = pp ? gl[g].p2 : gl[g].p1, k;
                for (k = 0; k < nb && !(a >= bs[k] && a < bs[k] + 16u * bl[k]); k++) {}
                if (k == nb) { want = ~0u; break; }
            }
        }
        for (uint32_t k = 0; k < nb && want != ~0u; k++)   /* (ranges must not overlap) */
            for (uint32_t j = k + 1; j < nb; j++)
                if (bs[k] < bs[j] + 16u * bl[j] && bs[j] < bs[k] + 16u * bl[k]) { want = ~0u; break; }
    }
    gl_seen_n = 0;
    for (uint32_t g = gl_n; g-- > 0;) {
        if (gl_seen_n == want) { st_gl_early++; break; }
        const GLog *e = &gl[g];
        const uint32_t s0 = e->s0, c2[4] = {0x70000000u, 0, 0, 0}, c1[4] = {0x10000000u, 0, 0, 0x10000000u};
        const uint32_t tl[4] = {0, s0 | 0x04000000u, 0x14000000u, 0x10000000u};
        const uint32_t hd[4] = {(10u * s0 + 2u) | 0x10000000u, 0, 0x01000404u, ((5u * s0) << 17) | 0x6c000008u};
        gl_put(c, e->p2, c2, 0);
        gl_put(c, e->p1, c1, 0);
        gl_put(c, e->t1 + 16 + 160 * s0, tl, 0);
        for (uint32_t k = s0; k-- > 0;) {
            uint32_t a = e->t1 + 16 + 160 * k;
            if (!e->wm[k]) {                       /* (--nvis 16: the item's matrix and box read now, when still needed) */
                uint32_t i0 = (a - 0x70000000u) & (HLE_SPR_SIZE - 1);
                int need = 0;
                for (uint32_t q = 4; q < 10; q++) need |= !dl_seen[((i0 >> 4) + q) & (HLE_SPR_SIZE / 16 - 1)];
                if (need) {
                    uint32_t ix = e->ix[k], item = gl_items + 48u * ix;
                    GLog *w = (GLog *)e;
                    w->wm[k] = LW(gl_insts + 96u * ix + 88);
                    w->box[k] = gl_otab + ((LW(gl_otab + ((uint32_t)LH(item) << 2) + 4) & 0xffffffu) << 4);
                    st_gl_lazy++;
                } else { if (e->mat[k]) for (uint32_t q = 4; q-- > 0;) gl_put(c, a + 16 * q, NULL, (e->mat[k] & ~15u) + 16 * q); continue; }
            }
            gl_put(c, a + 144, NULL, (e->box[k] & ~15u) + 16); gl_put(c, a + 128, NULL, e->box[k] & ~15u);
            for (uint32_t q = 4; q-- > 0;) gl_put(c, a + 64 + 16 * q, NULL, (e->wm[k] & ~15u) + 16 * q);
            if (e->mat[k]) for (uint32_t q = 4; q-- > 0;) gl_put(c, a + 16 * q, NULL, (e->mat[k] & ~15u) + 16 * q);
        }
        gl_put(c, e->t1, hd, 0);
    }
    st_dl_w += gl_n;
    gl_n = 0;
}
#define SC_N 4096
#define SC_NODES 8192
typedef struct { uint32_t wm, box, ngen; float P[3], H[9]; uint16_t node; uint8_t ok; } SphC;
static SphC *sc;
static uint8_t (*sc_ncopy)[64];
static uint32_t *sc_ngen, sc_sig[6];
static uint16_t *sc_nused;
static uint8_t *sc_nmark;
static uint32_t sc_nu;
static uint64_t st_sc_hit, st_sc_miss, st_sc_node;
/* --nvis 1024 (crowd4; with 256): the used nodes compared when first touched in a call (sc_node_chk) instead of all at
   the call's start (sc_begin): the nodes of the listed items only */
static uint32_t sc_call;
static uint64_t st_sc_lazy;
/* (--nvis 256: one 8-byte record a node for the flat path's hit test: the call it was last compared in, its
   generation then - one line touched a listed item instead of three arrays) */
typedef struct { uint32_t call, gen; } NodeSt;
static NodeSt *sc_ns;
static inline int ne64(const void *a, const void *b)   /* (64 bytes differ: word compares, no libc call) */
{
    uint64_t x = 0;
    for (int k = 0; k < 8; k++) { uint64_t u, v; memcpy(&u, (const uint8_t *)a + 8 * k, 8); memcpy(&v, (const uint8_t *)b + 8 * k, 8); x |= u ^ v; }
    return x != 0;
}
static inline void sc_node_chk(uint32_t nd)
{
    if (!(ff12_nvis & 1024) || !sc_ns || !sc_nmark[nd] || sc_ns[nd].call == sc_call) return;
    st_sc_lazy++;
    const uint8_t *p = hptr(sc_sig[3] + 64u * nd, 64);
    if (p && ne64(p, sc_ncopy[nd])) { memcpy(sc_ncopy[nd], p, 64); sc_ngen[nd]++; st_sc_node++; }
    sc_ns[nd].call = sc_call; sc_ns[nd].gen = sc_ngen[nd];
}
static uint32_t sc_made;                           /* (entries made: the clusters' rebuild trigger) */
static int nv_chk = -1;
static int nv_cover = -1;
static uint64_t st_cov[2][2], st_cov_bad, st_vis[2];   /* [exact culled][native kept]; native visibility verdicts */
long long ff12_nvisbench;                          /* --nvisbench F (debug): device timings of the --nvis 8 parts once */
#ifndef HLE_VITA                                   /* host: the --nvis 8 parts' time (the NVIS line) */
#include <time.h>
static uint64_t nt_ns[3], nt_t;
static uint64_t nt_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
#define NT0() (nt_t = nt_now())
#define NT(k) (nt_ns[k] += nt_now() - nt_t, nt_t = nt_now())
#else
#define NT0() ((void)0)
#define NT(k) ((void)0)
#endif
static uint64_t st_unset[2];   /* --nvis 8: unsettled boxes the exact test drew (0) / culled (1) */
/* --nvis 32: the map's static items in a 4-level hierarchy of clusters (Morton order of the cached world boxes'
   centres; level l: 4^(l+1) consecutive items), each cluster's world box holding its items' boxes. An item is judged
   by its clusters when its matrix, box and node generation are those they were built with, top level down: a cluster
   outside a plane -> the item too; inside every plane -> the item too; else the level below, then the item's own
   test. A cluster's verdict is kept for the pass (4 materials). Built again when 64+ new boxes were cached (or 1+ and
   240 passes later) */
#define CL_LV 4
#define CL_NONE 0xFFFFu
/* one record an item, what the env pass asks per item in one place (one cache line for two items: the A9's misses
   are the cost): as the cull listed it (h*), as the clusters were built with it (c*) */
typedef struct { uint32_t hst, hwm, cwm, cbox, cngen; uint16_t hmat, cpos, cnode; uint8_t hkind, pad[5]; } NvRec;
typedef struct { float P[3], H[9]; uint32_t stamp[4], sst[2], ssk[2]; uint16_t mat[4]; int8_t res[4], sres[2]; uint8_t rr, sr; } Clu;   /* (verdicts of the pass: z planes by material (4), side planes by key (2)) */
static NvRec *nr;
static void nr_alloc(void) { if (!nr) { nr = calloc(SC_N, sizeof *nr); if (!nr) abort(); for (uint32_t k = 0; k < SC_N; k++) nr[k].cpos = 0xFFFFu; } }
static Clu *clu[CL_LV];
typedef struct { float wlo, whi, wmag, reach; uint8_t sv; } Leaf;   /* a pass's leaf: side verdict, w over it */
static Leaf *leafv;
#define CL_K 4                                     /* (walks a call: one per side key - the sky's materials differ) */
static Leaf *leafk[CL_K];
static uint32_t lk_call[CL_K] = {~0u, ~0u, ~0u, ~0u}, lk_sk[CL_K], lk_rr;
static uint64_t st_cl_walks;
static uint32_t cl_cnt[CL_LV], lv_call = ~0u, lv_sk;
static uint32_t clu_n, cl_made, cl_age;
static uint64_t st_cl_none, st_cl_stale, st_cl_build, st_cl_test, st_cl_item[3];   /* items judged: out / in / own test */
static void cl_drop(void) { if (nr) for (uint32_t k = 0; k < SC_N; k++) nr[k].cpos = CL_NONE; clu_n = 0; cl_made = 0; for (int l = 0; l < CL_LV; l++) cl_cnt[l] = 0; }
static uint32_t cl_spread(uint32_t v) { v &= 1023u; v = (v | v << 16) & 0x030000FFu; v = (v | v << 8) & 0x0300F00Fu; v = (v | v << 4) & 0x030C30C3u; v = (v | v << 2) & 0x09249249u; return v; }
static uint64_t *cl_key;
static int cl_cmp(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
static void cl_build(void)
{
    nr_alloc();
    if (!cl_key) {
        cl_key = malloc(SC_N * 8);
        for (int l = 0; l < CL_LV; l++) clu[l] = malloc((SC_N / 4 + 1) * sizeof(Clu));
        for (int k = 0; k < CL_K; k++) { leafk[k] = malloc((SC_N / 4 + 1) * sizeof(Leaf)); if (!leafk[k]) abort(); }
        leafv = leafk[0];
        if (!cl_key || !clu[CL_LV - 1] || !leafv) abort();
    }
    cl_drop();
    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
    uint32_t n = 0;
    for (uint32_t k = 0; k < SC_N; k++) {
        const SphC *e = &sc[k];
        if (!e->ok || e->ngen != sc_ngen[e->node]) continue;
        for (int a = 0; a < 3; a++) { if (e->P[a] < mn[a]) mn[a] = e->P[a]; if (e->P[a] > mx[a]) mx[a] = e->P[a]; }
        n++;
    }
    if (!n) return;
    float sc3[3];
    for (int a = 0; a < 3; a++) sc3[a] = mx[a] > mn[a] ? 1023.0f / (mx[a] - mn[a]) : 0.0f;
    n = 0;
    for (uint32_t k = 0; k < SC_N; k++) {
        const SphC *e = &sc[k];
        if (!e->ok || e->ngen != sc_ngen[e->node]) continue;
        uint32_t q[3];
        for (int a = 0; a < 3; a++) q[a] = (uint32_t)((e->P[a] - mn[a]) * sc3[a]);
        cl_key[n++] = (uint64_t)(cl_spread(q[0]) | cl_spread(q[1]) << 1 | cl_spread(q[2]) << 2) << 32 | k;
    }
    qsort(cl_key, n, 8, cl_cmp);
    for (int l = 0; l < CL_LV; l++) {
        const uint32_t sz = 4u << (2 * l);
        uint32_t m = 0;
        for (uint32_t b = 0; b < n; b += sz) {
            float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
            for (uint32_t j = b; j < n && j < b + sz; j++) {
                uint32_t k = (uint32_t)cl_key[j];
                const SphC *e = &sc[k];
                for (int a = 0; a < 3; a++) {
                    float r = fabsf(e->H[a]) + fabsf(e->H[3 + a]) + fabsf(e->H[6 + a]);
                    if (e->P[a] - r < lo[a]) lo[a] = e->P[a] - r;
                    if (e->P[a] + r > hi[a]) hi[a] = e->P[a] + r;
                }
                if (!l) { nr[k].cwm = e->wm; nr[k].cbox = e->box; nr[k].cngen = e->ngen; nr[k].cnode = e->node; nr[k].cpos = (uint16_t)j; }
            }
            Clu *u = &clu[l][m++];
            memset(u, 0, sizeof *u);
            for (int a = 0; a < 3; a++) { u->P[a] = 0.5f * (lo[a] + hi[a]); u->H[4 * a] = 0.5f * (hi[a] - lo[a]) * (1.0f + 1.0f / 4096.0f); }
            for (int k = 0; k < 4; k++) u->stamp[k] = ~0u;
            u->sst[0] = u->sst[1] = ~0u;
        }
        if (!l) clu_n = m;
        cl_cnt[l] = m;
    }
    lv_call = ~0u;
    for (int k = 0; k < CL_K; k++) lk_call[k] = ~0u;
    cl_made = sc_made;
    cl_age = 0;
    st_cl_build++;
}
/* a pass's walk (once, with the side planes, which all materials of the pass share but the sky's): the hierarchy top
   down; each leaf's side verdict (1 outside: its 4 items too, 2 inside, 0 straddles) and its w range. The z planes
   per material: the z column is zs w + zt (+ a rounding rest e), so "outside +z" (z > |w|: z - w > 0 and z + w > 0)
   and "outside -z" are conditions on w alone, decided on the leaf's w range (linear in w: its ends), the rest e
   bounded by |e|_1 x the leaf's reach in the margin */
static void cl_leafw(const ObbMat *m, const Clu *u, Leaf *L)
{
    const float *rw = m->rw, *P = u->P, *H = u->H;
    float d = rw[0] * P[0] + rw[1] * P[1] + rw[2] * P[2] + rw[3];
    float r = fabsf(rw[0] * H[0] + rw[1] * H[1] + rw[2] * H[2]) + fabsf(rw[0] * H[3] + rw[1] * H[4] + rw[2] * H[5]) +
              fabsf(rw[0] * H[6] + rw[1] * H[7] + rw[2] * H[8]);
    L->wlo = d - r; L->whi = d + r;
    L->wmag = fabsf(rw[0] * P[0]) + fabsf(rw[1] * P[1]) + fabsf(rw[2] * P[2]) + fabsf(rw[3]) + r;
    float re = 1.0f;
    for (int k = 0; k < 3; k++) re += fabsf(P[k]) + fabsf(H[3 * k]) + fabsf(H[3 * k + 1]) + fabsf(H[3 * k + 2]);
    L->reach = re;
}
static void cl_mark(const ObbMat *m, int l, uint32_t idx, uint8_t v)
{
    uint32_t a = idx << (2 * l), b = (idx + 1) << (2 * l);
    if (b > cl_cnt[0]) b = cl_cnt[0];
    for (uint32_t k = a; k < b; k++) { leafv[k].sv = v; if (v != 1) cl_leafw(m, &clu[0][k], &leafv[k]); }
}
static void cl_walk1(const ObbMat *m, int l, uint32_t idx)
{
    const Clu *u = &clu[l][idx];
    int r = obb_c(m, u->P, u->H, 0, 1);
    st_cl_test++;
    if (r == 3) { cl_mark(m, l, idx, 1); return; }
    if (r == 0) { cl_mark(m, l, idx, 2); return; }
    if (!l) { leafv[idx].sv = 0; cl_leafw(m, u, &leafv[idx]); return; }
    for (uint32_t k = 4 * idx; k < 4 * idx + 4 && k < cl_cnt[l - 1]; k++) cl_walk1(m, l - 1, k);
}
/* z by the w range: 3 outside, 0 inside (max rule), -1 else */
static inline int posbits(float x) { int32_t i; memcpy(&i, &x, 4); return i > 0; }   /* x > 0 (finite), no VMRS */
static int cl_z(const ObbMat *m, const Leaf *L)
{
    const float s = m->zs, t = m->zt;
    const float mg = (fabsf(s) + 1.0f) * L->wmag * (1.0f / 16384.0f) + fabsf(t) * (1.0f / 16384.0f) + 2.0f * m->ze * L->reach;
    /* the forms f0(w) = (s-1) w + t, f1(w) = (s+1) w + t and their negations (-z): at the leaf's w ends. P_k: f_k > mg
       at both ends, N_k: f_k < -mg at both ends (as sign tests of the differences: a difference too small for a normal
       float reads "not decided" - the own test). Outside: P0 and P1 (+z), or N0 and N1 (-z); inside: (N0 or N1) and
       (P0 or P1) - the rules of the four forms (s-1, s+1, -(s+1), -(s-1)) as before */
    const float A0 = s - 1.0f, A1 = s + 1.0f;
    const float a0 = A0 * L->wlo + t, b0 = A0 * L->whi + t, a1 = A1 * L->wlo + t, b1 = A1 * L->whi + t;
    const int P0 = posbits(a0 - mg) & posbits(b0 - mg), P1 = posbits(a1 - mg) & posbits(b1 - mg);
    const int N0 = posbits(-mg - a0) & posbits(-mg - b0), N1 = posbits(-mg - a1) & posbits(-mg - b1);
    if ((P0 & P1) | (N0 & N1)) return 3;
    if ((N0 | N1) & (P0 | P1)) return 0;
    return -1;
}
/* the item's verdict by its leaf: 3 out, 0 in, -1 its own test */
static int cl_judge(uint32_t ix, uint32_t wm, uint32_t box, uint32_t mat, const ObbMat *m)
{
    if (ix >= SC_N || !nr || !clu_n) return -1;
    const NvRec *c = &nr[ix];
    if (c->cpos == CL_NONE) { st_cl_none++; return -1; }
    if (c->cwm != wm || (box && c->cbox != box) || c->cngen != sc_ngen[c->cnode]) { st_cl_stale++; return -1; }   /* (box 0: not read; an item's box is its mesh's: fixed for the map) */
    (void)mat;
    int s = 0;
    if (ff12_nvis & 64) {                          /* --nvis 64: a walk per side key (up to CL_K a call) */
        while (s < CL_K && !(lk_call[s] == om_call && lk_sk[s] == m->sk)) s++;
        if (s == CL_K) {
            for (s = 0; s < CL_K && lk_call[s] == om_call; s++) {}
            if (s == CL_K) s = (int)(lk_rr++ % CL_K);
            leafv = leafk[s];
            const uint64_t tw = ncp_on ? ff12_mono_us() : 0;
            for (uint32_t q = 0; q < cl_cnt[CL_LV - 1]; q++) cl_walk1(m, CL_LV - 1, q);
            if (ncp_on) ncp_walk += ff12_mono_us() - tw;
            lk_call[s] = om_call; lk_sk[s] = m->sk;
            st_cl_walks++;
        }
    } else {
        if (lv_call != om_call) {
            leafv = leafk[0];
            for (uint32_t q = 0; q < cl_cnt[CL_LV - 1]; q++) cl_walk1(m, CL_LV - 1, q);
            lv_call = om_call; lv_sk = m->sk;
        }
        if (m->sk != lv_sk) return -1;
    }
    const Leaf *L = &leafk[s][c->cpos >> 2];
    if (L->sv == 1) return 3;
    int z = cl_z(m, L);
    if (z == 3) return 3;
    return L->sv == 2 && z == 0 ? 0 : -1;
}
static void sc_begin(R5900Ctx *c, uint32_t obj)   /* a call's start: the map's tables, the used nodes compared */
{
    if (!sc) {
        sc = calloc(SC_N, sizeof *sc); sc_ncopy = calloc(SC_NODES, 64); sc_ngen = calloc(SC_NODES, 4);
        sc_nused = calloc(SC_NODES, 2); sc_nmark = calloc(SC_NODES, 1);
        sc_ns = calloc(SC_NODES, sizeof *sc_ns);
        if (!sc || !sc_ncopy || !sc_ngen || !sc_nused || !sc_nmark || !sc_ns) abort();
    }
    if (!++sc_call) { for (uint32_t k = 0; k < SC_NODES; k++) sc_ns[k].call = 0; sc_call = 1; }
    uint32_t sig[6] = {obj, LW(obj + 300), LW(obj + 304), LW(obj + 308), LW(obj + 344), LW(obj + 296)};
    if (memcmp(sig, sc_sig, sizeof sig)) {         /* another map (or tables): everything again */
        memcpy(sc_sig, sig, sizeof sig);
        memset(sc, 0, SC_N * sizeof *sc);
        memset(sc_nmark, 0, SC_NODES);
        sc_nu = 0;
        cl_drop();
        return;
    }
    const uint32_t nodes = sig[3];
    if (ff12_nvis & 1024) return;                 /* (crowd4: compared when touched) */
    for (uint32_t k = 0; k < sc_nu; k++) {
        uint32_t nd = sc_nused[k];
        const uint8_t *p = hptr(nodes + 64u * nd, 64);
        if (p && ne64(p, sc_ncopy[nd])) { memcpy(sc_ncopy[nd], p, 64); sc_ngen[nd]++; st_sc_node++; }
    }
}
/* the item's world sphere (cached when its matrix is a node's); 0: none (the exact test) */
static int sc_get(uint32_t ix, uint32_t wm, uint32_t box, float P[3], float H[9])
{
    const uint32_t nodes = sc_sig[3];
    const uint32_t nd = (wm - nodes) >> 6;
    const int cacheable = ix < SC_N && wm >= nodes && !((wm - nodes) & 63) && nd < SC_NODES;
    if (cacheable) {
        sc_node_chk(nd);
        SphC *e = &sc[ix];
        if (e->ok && e->wm == wm && e->box == box && e->node == nd && e->ngen == sc_ngen[nd]) {
            memcpy(P, e->P, 12); memcpy(H, e->H, 36); st_sc_hit++; return 1;
        }
    }
    st_sc_miss++;
    const uint8_t *wq = hptr(wm & ~15u, 64), *bq = hptr(box & ~15u, 32);
    if (!wq || !bq || !obb_world(wq, bq, P, H)) return 0;
    if (cacheable) {
        if (!sc_nmark[nd]) { sc_nmark[nd] = 1; sc_nused[sc_nu++] = (uint16_t)nd; memcpy(sc_ncopy[nd], wq, 64); }
        else if (ne64(sc_ncopy[nd], wq)) { memcpy(sc_ncopy[nd], wq, 64); sc_ngen[nd]++; }
        if (sc_ns) sc_ns[nd].gen = sc_ngen[nd];
        SphC *e = &sc[ix];
        e->wm = wm; e->box = box; e->node = (uint16_t)nd; e->ngen = sc_ngen[nd]; memcpy(e->P, P, 12); memcpy(e->H, H, 36); e->ok = 1;
        sc_made++;
    }
    return 1;
}

/* --nvis 16 (nenv): the env pass's own visibility. A pass's start: the map's cached world boxes checked against their
   nodes (sc_begin), the material planes made again from memory as it is now */
static uint32_t nv_obj;
/* --nvis 16: what the cull's item loop knew of each listed item (its matrix, material, kind), for this call
   (nv_cs): the env pass and the box tests' packets use these instead of reading the item and instance again */
static uint32_t nv_cs;
uint32_t ff12_nvis_cs(void) { return nv_cs; }
static uint64_t st_h_use, st_h_bad;
static uint8_t nv_sel[128];                        /* (VU 0-7, the corner selectors, at the call) */
static uint64_t st_vis_ex[2];                      /* undecided boxes: the exact code kept / culled */
uint32_t ff12_vu0cull_code1(const uint8_t *box, const uint8_t *sel);
void ff12_nvis_begin(R5900Ctx *c, uint32_t obj)
{
    if (sc && sc_sig[0] == obj) {
        sc_begin(c, obj); om_call++; nv_obj = obj;
        if (ff12_nvis & 32) {                      /* --nvis 32: the clusters */
            cl_age++;
            if (sc_made - cl_made >= 64 || (sc_made != cl_made && cl_age >= 240)) cl_build();
        }
    }
    else nv_obj = 0;
}
static uint32_t h32(uint32_t a) { const uint8_t *p = hptr(a, 4); uint32_t v = 0; if (p) memcpy(&v, p, 4); return v; }
static uint32_t h16(uint32_t a) { const uint8_t *p = hptr(a, 2); uint16_t v = 0; if (p) memcpy(&v, p, 2); return v; }
/* may the item be on screen? Its cached world box against its material's clip planes (exact per plane up to 2^-16:
   an item the exact box test draws is always kept); billboards, uncached and undecided items: yes */
static uint32_t nv_csobj;                          /* (the map object of the call nv_cs) */
int ff12_nvis_vis(uint32_t ix, uint32_t kind, uint32_t mat, uint32_t wm, uint32_t mats, uint32_t box);
static int vis_core(uint32_t ix, uint32_t kind, uint32_t mat, uint32_t wm, uint32_t mats, uint32_t box, uint32_t item, uint32_t mtab)
{
    if (!nv_obj || kind) return 1;
    const ObbMat *m = mat < OM_N && om && om[mat].call == om_call ? &om[mat] : NULL;   /* (made this pass: no reads) */
    const uint8_t *aq = NULL;
    if (!m) {
        aq = hptr((mats + 208u * mat) & ~15u, 64);
        if (!aq) return 1;
        m = om_get(mat, aq);
    }
    if ((ff12_nvis & 32) && m) {
        int r = cl_judge(ix, wm, box, mat, m);
        if (r == 3) { st_cl_item[0]++; st_vis[1]++; return 0; }
        if (r == 0) { st_cl_item[1]++; st_vis[0]++; return 1; }
        st_cl_item[2]++;
    }
    if (!box) box = mtab + 16u * (h32(mtab + 4u * (uint32_t)((int32_t)(int16_t)h16(item) + 1)) & 0xFFFFFFu);
    float P[3], H[9];
    if (!sc_get(ix, wm, box, P, H)) return 1;
    if (!aq) aq = hptr((mats + 208u * mat) & ~15u, 64);
    if (!aq) return 1;
    int s = m ? obb_c(m, P, H, 2, 0) : obb_test(aq, P, H);
    if (s < 0) {                                   /* undecided (crosses a plane, or w = 0): the exact code */
        uint8_t b[160];
        const uint8_t *wq = hptr(wm & ~15u, 64), *bq = hptr(box & ~15u, 32);
        if (!wq || !bq) return 1;
        memcpy(b, aq, 64); memcpy(b + 64, wq, 64); memcpy(b + 128, bq, 32);
        s = (int)(ff12_vu0cull_code1(b, nv_sel) & 2u) ? 3 : 0;
        st_vis_ex[s == 3]++;
        if (ff12_nvisbench && (long long)hle_frame >= ff12_nvisbench) {   /* --nvisbench F with --nvis 16 (debug) */
            ff12_nvisbench = 0;
            volatile int sink = 0;
            uint64_t t0 = ff12_mono_us();
            for (int r = 0; r < 2000; r++) sink += (int)ff12_vu0cull_code1(b, nv_sel);
            uint64_t t1 = ff12_mono_us();
            for (int r = 0; r < 20000; r++) { float P2_[3], H2_[9]; sink += sc_get(ix, wm, box, P2_, H2_); }
            uint64_t t2 = ff12_mono_us();
            for (int r = 0; r < 20000; r++) sink += m ? obb_test4(m, P, H) : 0;
            uint64_t t3 = ff12_mono_us();
            for (int r = 0; r < 20000; r++) sink += ff12_nvis_vis(ix, 0, mat, wm, mats, box);
            uint64_t t4 = ff12_mono_us();
            LOG("NVISBENCH16 f%llu: exact code (1 box) %.3f us, sc_get %.3f us, obb_test4 %.3f us, visible (undecided item, whole) %.3f us (%d)\n",
                (unsigned long long)hle_frame, (t1 - t0) / 2000.0, (t2 - t1) / 20000.0, (t3 - t2) / 20000.0, (t4 - t3) / 20000.0, sink);
        }
    }
    st_vis[s == 3]++;
    return s != 3;
}
int ff12_nvis_vis(uint32_t ix, uint32_t kind, uint32_t mat, uint32_t wm, uint32_t mats, uint32_t box)
{
    return vis_core(ix, kind, mat, wm, mats, box, 0, 0);
}

/* --nvis 256 (crowd4; with 64 | 8 | 2, without 32): the listed items' visibility at the cull from a flat table of
   their world boxes (FvBox: centre P and the world-axis half extents E of the oriented box, one 40-byte record an
   item, valid while its node matrix is unchanged: sc_begin's node generations), tested against the item's material
   planes four at a time (FvMat: the ObbMat forms with their absolute values, made once a call per material).
   Decisions (each implied by obb_c's on the same box, so never against the exact test: the margins only grow):
   - outside: some plane with both forms' minimum over the AABB (P, E) above the margin (min_AABB <= min_OBB);
   - not outside: every plane with a form below minus the margin at the centre (min_OBB <= the value at P);
   - else the precise path as before (obb_c on the oriented box, then the exact VU code in the margin).
   No clusters, no walks, no per-item records but this one. */
typedef struct { float p[3], e[3]; uint32_t wm, gen; } FvBox;   /* 32 bytes: one A9 line (the box: the item's, fixed
                                                      while the item snapshot and the map's tables are: fv_begin) */
/* the 12 forms in three vectors: [0] x-, x+, y-, y+ of l - w, [1] the same of l + w, [2] z-, z+ of l - w, z-, z+ of
   l + w (the ObbMat's planes 6, 7 repeat 0, 1: left out) */
typedef struct { float32x4_t px[3], py[3], pz[3], pw[3], ax[3], ay[3], az[3], aw[3]; float arw[4]; uint32_t call;
                 float sx[12], sy[12], sz[12], sw[12], tx[12], ty[12], tz[12], tw[12]; } FvMat;   /* (s*: the forms as scalars, t*: |s*|) */
static FvBox *fvb;
static FvMat *fvm;
static uint32_t fvm_cap;
static uint32_t fvb_cap, fv_sig[6];
static uint64_t st_fv[5], st_fv_bad;                          /* out, in, undecided (precise path), made, not cacheable */
static const FvMat *fv_mat(uint32_t mat, uint32_t mats)
{
    if (mat >= OM_N) return NULL;
    if (mat >= fvm_cap) {                          /* (as many as the maps use: ~20, not OM_N - 800 bytes each) */
        const uint32_t nc = mat + 16 < OM_N ? mat + 16 : OM_N;
        FvMat *q = realloc(fvm, nc * sizeof *fvm);
        if (!q) abort();
        memset(q + fvm_cap, 0, (nc - fvm_cap) * sizeof *q);
        fvm = q; fvm_cap = nc;
    }
    FvMat *f = &fvm[mat];
    if (f->call == om_call) return f;
    const ObbMat *m = om && om[mat].call == om_call ? &om[mat] : NULL;
    if (!m) {
        const uint8_t *aq = hptr((mats + 208u * mat) & ~15u, 64);
        if (!aq) return NULL;
        m = om_get(mat, aq);
        if (!m) return NULL;
    }
    for (int v = 0; v < 2; v++) {
        f->px[v] = vld1q_f32(&m->px[v][0]); f->py[v] = vld1q_f32(&m->py[v][0]);
        f->pz[v] = vld1q_f32(&m->pz[v][0]); f->pw[v] = vld1q_f32(&m->pw[v][0]);
    }
    {
        const float x[4] = {m->px[0][4], m->px[0][5], m->px[1][4], m->px[1][5]}, y[4] = {m->py[0][4], m->py[0][5], m->py[1][4], m->py[1][5]};
        const float z[4] = {m->pz[0][4], m->pz[0][5], m->pz[1][4], m->pz[1][5]}, w[4] = {m->pw[0][4], m->pw[0][5], m->pw[1][4], m->pw[1][5]};
        f->px[2] = vld1q_f32(x); f->py[2] = vld1q_f32(y); f->pz[2] = vld1q_f32(z); f->pw[2] = vld1q_f32(w);
    }
    for (int v = 0; v < 3; v++) {
        f->ax[v] = vabsq_f32(f->px[v]); f->ay[v] = vabsq_f32(f->py[v]); f->az[v] = vabsq_f32(f->pz[v]); f->aw[v] = vabsq_f32(f->pw[v]);
    }
    for (int q = 0; q < 4; q++) f->arw[q] = fabsf(m->rw[q]);
    for (int v = 0; v < 3; v++) {
        float t[4];
        vst1q_f32(t, f->px[v]); memcpy(f->sx + 4 * v, t, 16); vst1q_f32(t, f->py[v]); memcpy(f->sy + 4 * v, t, 16);
        vst1q_f32(t, f->pz[v]); memcpy(f->sz + 4 * v, t, 16); vst1q_f32(t, f->pw[v]); memcpy(f->sw + 4 * v, t, 16);
    }
    for (int k = 0; k < 12; k++) { f->tx[k] = fabsf(f->sx[k]); f->ty[k] = fabsf(f->sy[k]); f->tz[k] = fabsf(f->sz[k]); f->tw[k] = fabsf(f->sw[k]); }
    f->call = om_call;
    return f;
}
/* 3 outside, 0 not outside, -1 the precise path */
static int fv_test(const FvMat *m, const float P[3], const float E[3])
{
    const float a0 = fabsf(P[0]), a1 = fabsf(P[1]), a2 = fabsf(P[2]);
    const float rr = m->arw[0] * E[0] + m->arw[1] * E[1] + m->arw[2] * E[2];
    const float mag = m->arw[0] * a0 + m->arw[1] * a1 + m->arw[2] * a2 + m->arw[3] + rr;
    const int32x4_t z = vreinterpretq_s32_u32(vdupq_n_u32(0));
    const float32x4_t vmag = vdupq_n_f32(mag), sc = vdupq_n_f32(1.0f / 65536.0f), zero = vdupq_n_f32(0.0f);
    uint32x4_t o[3], n[3];
    for (int v = 0; v < 3; v++) {
        const float32x4_t d = vmlaq_n_f32(vmlaq_n_f32(vmlaq_n_f32(m->pw[v], m->px[v], P[0]), m->py[v], P[1]), m->pz[v], P[2]);
        const float32x4_t r = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(m->ax[v], E[0]), m->ay[v], E[1]), m->az[v], E[2]);
        const float32x4_t s = vmlaq_n_f32(vmlaq_n_f32(vmlaq_n_f32(m->aw[v], m->ax[v], a0), m->ay[v], a1), m->az[v], a2);
        const float32x4_t mm = vmulq_f32(vaddq_f32(vaddq_f32(s, r), vmag), sc);
        o[v] = vcgtq_s32(vreinterpretq_s32_f32(vsubq_f32(vsubq_f32(d, r), mm)), z);                      /* min > m */
        n[v] = vcgtq_s32(vreinterpretq_s32_f32(vsubq_f32(vsubq_f32(zero, d), mm)), z);                   /* -centre > m */
    }
    /* a plane is out when both its forms are (x, y: [0] & [1]; z: lanes 0 & 2, 1 & 3 of [2]); not out when either
       form is in; the box is out when any plane is, not out when every plane is */
    const uint32x4_t out = vorrq_u32(vandq_u32(o[0], o[1]), vandq_u32(o[2], vextq_u32(o[2], o[2], 2)));
    const uint32x4_t in = vandq_u32(vorrq_u32(n[0], n[1]), vorrq_u32(n[2], vextq_u32(n[2], n[2], 2)));
    const uint32x2_t o2 = vorr_u32(vget_low_u32(out), vget_high_u32(out)), i2 = vand_u32(vget_low_u32(in), vget_high_u32(in));
    const uint32x2_t oi = vext_u32(vpmax_u32(o2, o2), vpmin_u32(i2, i2), 1);   /* [any out, all in] */
    const uint64_t b = vget_lane_u64(vreinterpret_u64_u32(oi), 0);
    if ((uint32_t)b) return 3;
    if ((uint32_t)(b >> 32)) return 0;
    return -1;
}
/* the same decisions with scalar VFP arithmetic and integer sign tests (no NEON, no VMRS): bit k of o / n per form
   (forms 0-3 x, y of l - w, 4-7 of l + w, 8-11 z-, z+ of l - w, z-, z+ of l + w) */
static inline uint32_t fpos(float x) { int32_t i; memcpy(&i, &x, 4); return (uint32_t)(i > 0); }
static int fv_test_s(const FvMat *m, const float P[3], const float E[3])
{
    const float a0 = fabsf(P[0]), a1 = fabsf(P[1]), a2 = fabsf(P[2]);
    const float rr = m->arw[0] * E[0] + m->arw[1] * E[1] + m->arw[2] * E[2];
    const float mag = m->arw[0] * a0 + m->arw[1] * a1 + m->arw[2] * a2 + m->arw[3] + rr;
    uint32_t o = 0, n = 0;
    for (int k = 0; k < 12; k++) {
        const float d = m->sw[k] + m->sx[k] * P[0] + m->sy[k] * P[1] + m->sz[k] * P[2];
        const float r = m->tx[k] * E[0] + m->ty[k] * E[1] + m->tz[k] * E[2];
        const float sm = m->tw[k] + m->tx[k] * a0 + m->ty[k] * a1 + m->tz[k] * a2;
        const float mm = (sm + r + mag) * (1.0f / 65536.0f);
        o |= fpos(d - r - mm) << k;
        n |= fpos(-d - mm) << k;
    }
    const uint32_t po = (o & (o >> 4) & 0xFu) | ((o >> 8) & (o >> 10) & 0x3u);
    const uint32_t pn = ((n | (n >> 4)) & 0xFu) | ((((n >> 8) | (n >> 10)) & 0x3u) << 4);
    if (po) return 3;
    if (pn == 0x3Fu) return 0;
    return -1;
}
/* the same, plane by plane with an early "outside": the item's plane that put it outside last time first (hint) */
static const uint8_t fv_pk[6][2] = {{0, 4}, {1, 5}, {2, 6}, {3, 7}, {8, 10}, {9, 11}};
static inline void fv_form(const FvMat *m, int k, const float P[3], const float A[3], const float E[3], float mag, uint32_t *o, uint32_t *n)
{
    const float d = m->sw[k] + m->sx[k] * P[0] + m->sy[k] * P[1] + m->sz[k] * P[2];
    const float r = m->tx[k] * E[0] + m->ty[k] * E[1] + m->tz[k] * E[2];
    const float sm = m->tw[k] + m->tx[k] * A[0] + m->ty[k] * A[1] + m->tz[k] * A[2];
    const float mm = (sm + r + mag) * (1.0f / 65536.0f);
    *o = fpos(d - r - mm);
    *n = fpos(-d - mm);
}
static int fv_test_e(const FvMat *m, const float P[3], const float E[3], uint8_t *hint)
{
    const float A[3] = {fabsf(P[0]), fabsf(P[1]), fabsf(P[2])};
    const float rr = m->arw[0] * E[0] + m->arw[1] * E[1] + m->arw[2] * E[2];
    const float mag = m->arw[0] * A[0] + m->arw[1] * A[1] + m->arw[2] * A[2] + m->arw[3] + rr;
    const int h = *hint < 6 ? *hint : 0;
    uint32_t in = 1;
    for (int q = 0; q < 6; q++) {
        const int pl = q == 0 ? h : (q <= h ? q - 1 : q);
        uint32_t o0, n0, o1, n1;
        fv_form(m, fv_pk[pl][0], P, A, E, mag, &o0, &n0);
        fv_form(m, fv_pk[pl][1], P, A, E, mag, &o1, &n1);
        if (o0 & o1) { *hint = (uint8_t)pl; return 3; }
        in &= n0 | n1;
    }
    return in ? 0 : -1;
}
static uint8_t *fvh;                               /* (the hints, an item each) */
int ff12_fvs = -1;                                 /* (--ncprof bench / host: which form fv_vis uses: 0 NEON, 1 scalar) */
/* the listed item's visibility (1 keep); kind: 0 or a billboard (its own matrix, made at the cull) */
static int fv_vis(uint32_t ix, uint32_t mat, uint32_t wm, uint32_t box, uint32_t mats)
{
    if (!nv_obj) return 1;
    const FvMat *m = fv_mat(mat, mats);
    if (!m) return vis_core(ix, 0, mat, wm, mats, box, 0, 0);
    const uint32_t nodes = sc_sig[3], nd = (wm - nodes) >> 6;
    const int cacheable = ix < SC_N && ix < fvb_cap && wm >= nodes && !((wm - nodes) & 63) && nd < SC_NODES && box;
    float P[3], E[3];
    FvBox *f = cacheable ? &fvb[ix] : NULL;
    int hit = 0;
    if (f) {
        if (ff12_nvis & 1024) {                    /* (the node's record: compared this call, its generation) */
            if (sc_ns[nd].call != sc_call) sc_node_chk(nd);
            hit = sc_ns[nd].call == sc_call && f->gen == sc_ns[nd].gen;
        } else hit = sc_nmark[nd] && f->gen == sc_ngen[nd];
        hit = hit && f->wm == wm;
    }
    if (hit) {
        P[0] = f->p[0]; P[1] = f->p[1]; P[2] = f->p[2]; E[0] = f->e[0]; E[1] = f->e[1]; E[2] = f->e[2];
    } else {
        float H[9];
        if (!box || !sc_get(ix, wm, box, P, H)) return 1;
        for (int k = 0; k < 3; k++) E[k] = fabsf(H[k]) + fabsf(H[3 + k]) + fabsf(H[6 + k]);
        if (f) { memcpy(f->p, P, 12); memcpy(f->e, E, 12); f->wm = wm; f->gen = sc_ngen[nd]; sc_ns[nd].gen = sc_ngen[nd]; st_fv[3]++; }
        else {
            st_fv[4]++;
#ifndef HLE_VITA
            {   /* (lane NC, host: why not cacheable - item index, not a node's matrix (its own: animated / billboard), node
                   index, no box, the table) */
                extern uint64_t ff12_nc_unc[6];
                ff12_nc_unc[ix >= SC_N ? 0 : ix >= fvb_cap ? 5 : (wm < nodes || ((wm - nodes) & 63)) ? 1 : nd >= SC_NODES ? 2 : !box ? 3 : 4]++;
            }
#endif
        }
    }
    uint8_t hd = 0, *hp = fvh && ix < fvb_cap ? &fvh[ix] : &hd;
    const int s = ff12_fvs == 1 ? fv_test_s(m, P, E) : ff12_fvs == 0 ? fv_test(m, P, E) : fv_test_e(m, P, E, hp);
#ifndef HLE_VITA
    { uint8_t h2 = 0; const int a = fv_test_s(m, P, E), b = fv_test(m, P, E), e = fv_test_e(m, P, E, &h2);
      if ((a != b || a != e) && st_fv_bad++ < 10) LOG("NVIS 256: scalar / NEON / early forms differ (%d %d %d)\n", a, b, e); }
#endif
    if (s == 3) { st_fv[0]++; st_vis[1]++; return 0; }
    if (s == 0) { st_fv[1]++; st_vis[0]++; return 1; }
    st_fv[2]++;
    return vis_core(ix, 0, mat, wm, mats, box, 0, 0);
}
/* a call's start (after sc_begin): the table for this map */
static uint64_t fv_nib, st_ni_build, st_ni_chg, st_ni_calls;
static void fv_begin(uint32_t n)
{
    if (memcmp(fv_sig, sc_sig, sizeof fv_sig) || n > fvb_cap || fv_nib != st_ni_build + st_ni_chg) {
        if (n > fvb_cap) { free(fvb); free(fvh); fvb_cap = n + 256; fvb = aligned_alloc(32, ((fvb_cap * sizeof *fvb) + 31) & ~(size_t)31); fvh = calloc(fvb_cap, 1); if (!fvb || !fvh) abort(); }
        memset(fvb, 0, fvb_cap * sizeof *fvb);
        memcpy(fv_sig, sc_sig, sizeof fv_sig);
        fv_nib = st_ni_build + st_ni_chg;
    }
}
/* the env pass's question: the item as the cull listed it (no reads of the item or instance) when it did */
static int nvis_fast_(uint32_t ix, uint32_t item, uint32_t inst, uint32_t mtab, uint32_t mats);
#ifndef HLE_VITA
static uint64_t nf_ns, nf_n;
#endif
int ff12_nvis_fast(uint32_t ix, uint32_t item, uint32_t inst, uint32_t mtab, uint32_t mats)
{
#ifndef HLE_VITA
    uint64_t t0 = nt_now();
    int r = nvis_fast_(ix, item, inst, mtab, mats);
    nf_ns += nt_now() - t0;
    if ((++nf_n & 0xFFFFF) == 0) LOG("NVIS fast: %llu calls, %.3f us each\n", (unsigned long long)nf_n, nf_ns / 1e3 / nf_n);
    return r;
#else
    return nvis_fast_(ix, item, inst, mtab, mats);
#endif
}
static int nvis_fast_(uint32_t ix, uint32_t item, uint32_t inst, uint32_t mtab, uint32_t mats)
{
    if (!nv_obj) return 1;
    if (ix < SC_N && nr && nr[ix].hst == nv_cs && nv_csobj == nv_obj) {
        st_h_use++;
#ifndef HLE_VITA
        {
            uint32_t k = h16(item + 10);
            if ((nr[ix].hkind != (k > 255 ? 255 : k) || (!k && (nr[ix].hwm != h32(inst + 88) || nr[ix].hmat != h16(item + 20)))) && st_h_bad++ < 10)   /* (kinds 1-4: their matrix made after; not used) */
                LOG("NVIS 16 f%llu: item %u changed since the cull (matrix %08x / %08x)\n", (unsigned long long)hle_frame, ix,
                    nr[ix].hwm, h32(inst + 88));
        }
#endif
        return vis_core(ix, nr[ix].hkind, nr[ix].hmat, nr[ix].hwm, mats, 0, item, mtab);
    }
    return vis_core(ix, h16(item + 10), h16(item + 20), h32(inst + 88), mats, 0, item, mtab);
}

int ff12_nvis_visible(uint32_t ix, uint32_t item, uint32_t inst, uint32_t mats, uint32_t box)
{
    return ff12_nvis_vis(ix, h16(item + 10), h16(item + 20), h32(inst + 88), mats, box);
}

/* the whole method on c (a0 = the map object), as fn_00267ad8; returns with v0 = 1 */
#ifndef HLE_VITA
/* host debug FF12_NCULL_STATIC=1: do the items' fields (48 B) and the instances' +0x50 change after a map's first cull? */
static void static_check(R5900Ctx *c, uint32_t obj)
{
    static int on = -1; static uint32_t sobj, sn, ssig; static uint8_t *snap; static uint64_t calls, chg_it[48], chg_in, items_chg;
    if (on < 0) { const char *e = getenv("FF12_NCULL_STATIC"); on = e && atoi(e); }
    if (!on) return;
    uint32_t n = LW(obj + 296), it = LW(obj + 300), in = LW(obj + 336);
    if (n > 8192) return;
    const uint8_t *pi = hptr(it, 48 * n), *pn = hptr(in, 96 * n);
    if (!pi || !pn) return;
    uint32_t sig = obj ^ it ^ in ^ n;
    if (!snap || sig != ssig) {
        free(snap); snap = malloc(52u * n); ssig = sig; sobj = obj; sn = n;
        for (uint32_t k = 0; k < n; k++) { memcpy(snap + 52 * k, pi + 48 * k, 48); memcpy(snap + 52 * k + 48, pn + 96 * k + 80, 4); }
        return;
    }
    calls++;
    for (uint32_t k = 0; k < n; k++) {
        int any = 0;
        for (int b = 0; b < 48; b++) if (snap[52 * k + b] != pi[48 * k + b]) { chg_it[b]++; any = 1; }
        if (memcmp(snap + 52 * k + 48, pn + 96 * k + 80, 4)) { chg_in++; any = 1; }
        if (any) { items_chg++; memcpy(snap + 52 * k, pi + 48 * k, 48); memcpy(snap + 52 * k + 48, pn + 96 * k + 80, 4); }
    }
    if ((calls & 1023) == 0) {
        char s[600]; int m = 0;
        for (int b = 0; b < 48; b++) if (chg_it[b]) m += snprintf(s + m, sizeof s - m, " +%d:%llu", b, (unsigned long long)chg_it[b]);
        LOG("NCULL static f%llu: %llu calls, item changes %llu (bytes%s), instance +0x50 changes %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)calls, (unsigned long long)items_chg, m ? s : " none", (unsigned long long)chg_in);
    }
    (void)sobj; (void)sn;
}
#endif
/* --nvis 64 (with 8 | 2; nenv, "ncull2"): the cull's item loop and box-test groups over host data.
   - The items' fields (48-byte records: never written after a map's first cull, FF12_NCULL_STATIC, NENV.md 2.12.1) as
     32-byte host records made at the map's first cull (NI), a slice of 256 items checked against guest memory each
     call (any change: all made again). The instances (+0x50 changes) and every other table are read as before.
   - The materials' fields the loop tests (+188 fade, +196 / +200 / +204 depth range, +192 node bytes) once a call (the
     loop writes none of them); the depth test's range ends made once (the same FPU operations).
   - The depth transform's w memoised per node matrix for the call (the node matrices and VF24-VF27 do not change in
     the loop; a VU0 micro call or a billboard product starts a new memo generation); the transform left pending (lz)
     is the original's last, as before.
   - Pass lists, counts, the last item per node group written by host stores (counts and last items at the loop's end:
     the same final values); instance +0x58 stored only when it changes (the same memory).
   - The box-test groups but the call's last: no packet, no log record per item - each group's geometry (start, size,
     closing pair, its list position) only. Its visibility code per item from the native test at the cull (clusters,
     own box test, exact VU code in the margin: never culls a box the exact test draws, FF12_NVIS_COVER), code 1 for
     visible (the clipping path, should the original draw it) and 3 for culled: the env pass and a fallback original read
     them as before. The P2 context's halves and put pointers kept in host variables, stored before the last group.
   - The scratchpad's final state (the light loop reads leftovers: 2.10): the groups replayed newest first from their
     geometry, each quadword once (material quadwords where the slot's material changed against the item 16 before in
     the same list), ending once every quadword of the groups' ranges is written.
   Virtual time: the same back-edges and safe points as --nvis 8 (per item, per group). */
typedef struct { uint64_t gm; uint32_t fl, box; uint16_t mat, kind; int16_t node, lodg, lodl, mesh; int16_t ng, na3; } NI;   /* 32 B */
static NI *ni;
static uint8_t *ni_raw;                            /* (the 48-byte records as snapshotted, + the mesh offset word) */
static uint32_t *ni_ow;
static uint32_t ni_n, ni_cap, ni_sig[4], ni_rot, ni_gen, ni_gt0;
#define NG_NONE 0x7fff                             /* (--ngrp: the node entry is not in plain RAM: read it as before) */
static uint64_t st_ng_chg, st_ng_chk, st_ng_bad;
static void ni_make(uint32_t k, const uint8_t *p, uint32_t otab, uint32_t gt0)
{
    NI *e = &ni[k];
    memcpy(ni_raw + 48u * k, p, 48);
    int16_t s; uint16_t u;
    memcpy(&s, p + 0, 2); e->mesh = s;
    memcpy(&s, p + 2, 2); e->node = s;
    memcpy(&s, p + 6, 2); e->lodg = s;
    memcpy(&s, p + 8, 2); e->lodl = s;
    memcpy(&u, p + 10, 2); e->kind = u;
    memcpy(&e->fl, p + 12, 4);
    memcpy(&u, p + 20, 2); e->mat = u;
    memcpy(&e->gm, p + 32, 8);
    const uint8_t *o = hptr(otab + ((uint32_t)(int32_t)e->mesh << 2) + 4, 4);
    uint32_t w = 0;
    if (o) memcpy(&w, o, 4);
    ni_ow[k] = w;
    e->box = otab + ((w & 0xffffffu) << 4);
    e->ng = e->na3 = NG_NONE;
    if (b5_ngrp && gt0) {
        const uint8_t *g = hptr(gt0 + ((uint32_t)(int32_t)e->node << 4), 4);
        if (g) { memcpy(&s, g, 2); e->ng = s; memcpy(&s, g + 2, 2); e->na3 = s; }
    }
}
/* 1: ni[] holds the call's items */
static int ni_ok(uint32_t obj, uint32_t items, uint32_t otab, uint32_t n, uint32_t gt0)
{
    const uint8_t *p = hptr(items, 48u * n);
    if (!p || n > 65535u) return 0;
    st_ni_calls++;
    const uint32_t sig[4] = {obj, items, otab, n};
    const uint32_t gsig = b5_ngrp ? gt0 : 0;
    if (!ni || memcmp(sig, ni_sig, sizeof sig) || gsig != ni_gt0) {
        if (n > ni_cap) {
            free(ni); free(ni_raw); free(ni_ow);
            ni_cap = n + 256;
            ni = malloc(ni_cap * sizeof *ni); ni_raw = malloc(48u * ni_cap); ni_ow = malloc(4u * ni_cap);
            if (!ni || !ni_raw || !ni_ow) abort();
        }
        for (uint32_t k = 0; k < n; k++) ni_make(k, p + 48u * k, otab, gt0);
        memcpy(ni_sig, sig, sizeof sig); ni_gt0 = gsig;
        ni_n = n; ni_rot = 0;
        st_ni_build++; ni_gen++;
        return 1;
    }
    /* a slice a call against guest memory: the records and their mesh offset words */
    uint32_t a = ni_rot, b = a + (uint32_t)b5_nislice < n ? a + (uint32_t)b5_nislice : n, bad = 0;
    const int ipf = b3k_itempf > 0;
    for (uint32_t k = a; k < b && !bad; k++) {
        if (ipf && k + 8 < b) {                    /* (--itempf: record and mesh word 8 ahead) */
            __builtin_prefetch(p + 48u * (k + 8)); __builtin_prefetch(p + 48u * (k + 8) + 32);
            const uint32_t oa = otab + ((uint32_t)(int32_t)ni[k + 8].mesh << 2) + 4;
            if (oa < hle_ram_end) __builtin_prefetch(hle_ram + oa);
        }
        if (memcmp(ni_raw + 48u * k, p + 48u * k, 48)) bad = 1;
        else {
            const uint8_t *o = hptr(otab + ((uint32_t)(int32_t)ni[k].mesh << 2) + 4, 4);
            uint32_t w = 0;
            if (o) memcpy(&w, o, 4);
            if (w != ni_ow[k]) bad = 1;
            else if (gsig) {                       /* (--ngrp: the node entry as kept) */
                const uint8_t *g = hptr(gt0 + ((uint32_t)(int32_t)ni[k].node << 4), 4);
                int16_t v0 = NG_NONE, v1 = NG_NONE;
                if (g) { memcpy(&v0, g, 2); memcpy(&v1, g + 2, 2); }
                st_ng_chk++;
                if (v0 != ni[k].ng || v1 != ni[k].na3) { bad = 1; st_ng_chg++; }
            }
        }
    }
    ni_rot = b >= n ? 0 : b;
    if (bad) {
        st_ni_chg++;
        static int lg;
        if (lg++ < 10) LOG("NCULL2 f%llu: an item record changed since the snapshot (items %u-%u): made again\n",
                           (unsigned long long)hle_frame, a, b);
        for (uint32_t k = 0; k < n; k++) ni_make(k, p + 48u * k, otab, gt0);
        ni_gen++;
    }
    return 1;
}
/* --itemsel (K2): per (selection bit, group mask) of a call, the items that pass both tests (flags hold the bit, the
   record's groups not masked), in order - made from ni[] when first asked after ni[] was made (ni_gen), 4 kept (bound:
   4 x 2 x 65536 bytes at most), the least recently used made again */
#define IS_N 4
static struct { uint64_t gm; uint32_t bit, gen, use, n, cap; uint16_t *ix; } isl[IS_N];
static uint32_t is_use;
static uint64_t st_is_made, st_is_skip, st_is_calls, st_is_bad;
static const uint16_t *is_list(uint32_t bit, uint64_t gm, uint32_t n, uint32_t *cnt)
{
    int k = -1, old = 0;
    for (int q = 0; q < IS_N; q++) {
        if (isl[q].ix && isl[q].bit == bit && isl[q].gm == gm && isl[q].gen == ni_gen && isl[q].n <= n) { k = q; break; }
        if (isl[q].use < isl[old].use) old = q;
    }
    if (k < 0) {
        k = old;
        if (isl[k].cap < n) {
            free(isl[k].ix); isl[k].cap = n + 256; isl[k].ix = malloc(2u * isl[k].cap);
            if (!isl[k].ix) abort();
        }
        uint32_t m = 0;
        for (uint32_t i = 0; i < n; i++) if ((ni[i].fl & bit) && !(ni[i].gm & gm)) isl[k].ix[m++] = (uint16_t)i;
        isl[k].bit = bit; isl[k].gm = gm; isl[k].gen = ni_gen; isl[k].n = m;
        st_is_made++;
    }
    isl[k].use = ++is_use;
    *cnt = isl[k].n;
    return isl[k].ix;
}
/* the materials' fields the item loop reads, once a call */
typedef struct { uint32_t far, nearv, tab; uint8_t ok, on; } NMat;
static NMat *nmt;
static uint32_t nmt_cap;
/* the depth transform's w per node matrix (memo generation nw_g; a VU0 micro call / billboard: a new one) */
#define NW_N 8192
static uint32_t *nw_w, *nw_gen, nw_g;
static uint64_t st_nw_hit, st_nw_miss;
static uint32_t xf_w_memo(R5900Ctx *c, uint32_t ma, uint32_t nodes)
{
    const uint32_t d = ma - nodes, k = d >> 6;
    if ((d & 63) || k >= NW_N || !nw_w) return xf_w(c, ma);
    if (nw_gen[k] == nw_g) {
        const uint8_t *p = hptr(ma & ~15u, 64);   /* (the pending transform: this matrix, as xf_w leaves it) */
        if (p) {
            memcpy(lz.m, p, 64);
            lz.on = 1; lz_acc = 0;
            st_lazy++; st_nw_hit++;
            return nw_w[k];
        }
    }
    st_nw_miss++;
    uint32_t w = xf_w(c, ma);
    nw_w[k] = w; nw_gen[k] = nw_g;
    return w;
}
/* the groups' geometry (the scratchpad replay) */
typedef struct { uint32_t t1, p1, p2, lpos, lbase, s0; } GGeo;
static GGeo *gg;
static uint32_t gg_n, gg_cap;
static uint64_t st_gg_groups, st_gg_early, st_gg_visited;
static void gg_flush(R5900Ctx *c, uint32_t items, uint32_t insts, uint32_t otab, uint32_t mats)
{
    if (!gg_n) return;
    memset(dl_seen, 0, sizeof dl_seen);
    uint32_t bs[4], bl[4], nb = 0, want = ~0u;
    for (uint32_t g = 0; g < gg_n && nb <= 4; g++) {
        uint32_t t1 = gg[g].t1, len = 10u * gg[g].s0 + 4u, k;
        for (k = 0; k < nb && bs[k] != t1; k++) {}
        if (k == nb) { if (nb == 4) { nb = 5; break; } bs[nb] = t1; bl[nb++] = len; }
        else if (len > bl[k]) bl[k] = len;
    }
    if (nb <= 4) {
        want = 0;
        for (uint32_t k = 0; k < nb; k++) want += bl[k];
        for (uint32_t g = 0; g < gg_n && want != ~0u; g++)
            for (int pp = 0; pp < 2; pp++) {
                uint32_t a = pp ? gg[g].p2 : gg[g].p1, k;
                for (k = 0; k < nb && !(a >= bs[k] && a < bs[k] + 16u * bl[k]); k++) {}
                if (k == nb) { want = ~0u; break; }
            }
        for (uint32_t k = 0; k < nb && want != ~0u; k++)
            for (uint32_t j = k + 1; j < nb; j++)
                if (bs[k] < bs[j] + 16u * bl[j] && bs[j] < bs[k] + 16u * bl[k]) { want = ~0u; break; }
    }
    gl_seen_n = 0;
    for (uint32_t g = gg_n; g-- > 0;) {
        if (gl_seen_n == want) { st_gg_early++; break; }
        st_gg_visited++;
        const GGeo *e = &gg[g];
        const uint32_t s0 = e->s0, c2[4] = {0x70000000u, 0, 0, 0}, c1[4] = {0x10000000u, 0, 0, 0x10000000u};
        const uint32_t tl[4] = {0, s0 | 0x04000000u, 0x14000000u, 0x10000000u};
        const uint32_t hd[4] = {(10u * s0 + 2u) | 0x10000000u, 0, 0x01000404u, ((5u * s0) << 17) | 0x6c000008u};
        gl_put(c, e->p2, c2, 0);
        gl_put(c, e->p1, c1, 0);
        gl_put(c, e->t1 + 16 + 160 * s0, tl, 0);
        const uint32_t p0 = (e->lpos - e->lbase) >> 1;
        for (uint32_t k = s0; k-- > 0;) {
            const uint32_t a = e->t1 + 16 + 160 * k, p = p0 + k;
            const uint32_t ix = LHU(e->lpos + 2 * k), item = items + 48u * ix;
            const uint32_t mat = LHU(item + 20);
            int chg = 1;                           /* (the slot's material: the item 16 before in this list) */
            if (p >= 16) { uint32_t pm = LHU(items + 48u * LHU(e->lbase + 2 * (p - 16)) + 20); chg = (int32_t)(int16_t)pm != (int32_t)mat; }
            const uint32_t i0 = (a - 0x70000000u) & (HLE_SPR_SIZE - 1);
            int need = 0;
            for (uint32_t q = chg ? 0 : 4; q < 10; q++) need |= !dl_seen[((i0 >> 4) + q) & (HLE_SPR_SIZE / 16 - 1)];
            if (!need) continue;
            const uint32_t wm = LW(insts + 96u * ix + 88);
            const uint32_t box = otab + ((LW(otab + ((uint32_t)LH(item) << 2) + 4) & 0xffffffu) << 4);
            gl_put(c, a + 144, NULL, (box & ~15u) + 16); gl_put(c, a + 128, NULL, box & ~15u);
            for (uint32_t q = 4; q-- > 0;) gl_put(c, a + 64 + 16 * q, NULL, (wm & ~15u) + 16 * q);
            if (chg) for (uint32_t q = 4; q-- > 0;) gl_put(c, a + 16 * q, NULL, ((mats + 208u * mat) & ~15u) + 16 * q);
        }
        gl_put(c, e->t1, hd, 0);
    }
    st_gg_groups += gg_n;
    gg_n = 0;
}

/* --nvis 128 (with 64): --nvis 6's exact box-code memo first (bc_tab: per item, its material's matrix version - the
   materials compared each call, bc_mats - and the 96 bytes of world matrix and box the packet would carry, equal to
   the entry's), the native test on a miss, its verdict kept (code 0 drawn / 2 culled: the exact test's, coverage) */
static uint64_t st_bm_hit, st_bm_miss;
static void nc2_memo_begin(void)
{
    if (!bc_tab) { bc_tab = calloc(BC_N, sizeof *bc_tab); if (!bc_tab) abort(); }
    if (memcmp(bc_sel, rt_vu0_mem, 128)) { memcpy(bc_sel, rt_vu0_mem, 128); for (uint32_t k = 0; k < BC_N; k++) bc_tab[k].valid = 0; }
}
static int nc2_memo(uint32_t ix, uint32_t mat, uint32_t wm, uint32_t box, int put)   /* get: code or -1; put: code */
{
    if (ix >= BC_N || mat >= bc_nm || bc_mchg[mat]) return -1;
    const uint8_t *wq = hptr(wm & ~15u, 64), *bq = hptr(box & ~15u, 32);
    if (!wq || !bq) return -1;
    BoxMemo *m = &bc_tab[ix];
    if (put >= 0) {
        m->ver = bc_mver[mat]; m->mat = (uint16_t)mat; memcpy(m->in, wq, 64); memcpy(m->in + 64, bq, 32);
        m->code = (uint8_t)put; m->valid = 1;
        return put;
    }
    if (m->valid && m->mat == mat && m->ver == bc_mver[mat] && !memcmp(m->in, wq, 64) && !memcmp(m->in + 64, bq, 32)) {
        st_bm_hit++;
        return m->code;
    }
    st_bm_miss++;
    return -1;
}
static uint32_t nc2ni_box(uint32_t ix, uint32_t obj) { return ni && ni_sig[0] == obj && ix < ni_n ? ni[ix].box : 0; }
static uint64_t st_calls;
/* --nvis 512 (crowd4; with 64): the item loop without per-item guest reads but its own stores.
   - Instance +0x50 (the local matrix of an animated instance) and +0x58 (the matrix pointer the env pass reads) as
     host shadows (ish_loc / ish_58), the whole table read again when made (another map, tables), after the dirty-view
     loop (the only writer of +0x50: NENV.md 2.12.1), and on any difference in a slice of 256 items compared each call
     (host FF12_C4_SHCHK=1: every item compared every call). +0x58 is stored when the shadow differs (the same memory:
     the cull is its writer; animated / billboard instances update the shadow).
   - The node table obj+0x148 (16 bytes a node: +0 the node group, +2 the per-node depth slot) read once a call per node
     (memo by call), the per-node bytes and the material's byte table without accessors. */
static uint32_t *ish_loc, *ish_58, ish_cap, ish_n, ish_in, ish_obj, ish_rot, ish_ok;
static uint64_t st_ish_sync, st_ish_bad;
typedef struct { uint32_t call; int16_t g, a3; } NtM;   /* (a node's entry for this call: one 8-byte record) */
static NtM *ntm;
static uint32_t ntm_gen;
#define NTM_N 8192
static void ish_sync(R5900Ctx *c, uint32_t obj, uint32_t in0, uint32_t n)
{
    if (n > ish_cap) {
        free(ish_loc); free(ish_58);
        ish_cap = n + 256;
        ish_loc = malloc(4u * ish_cap); ish_58 = malloc(4u * ish_cap);
        if (!ish_loc || !ish_58) abort();
    }
    for (uint32_t k = 0; k < n; k++) { ish_loc[k] = LW(in0 + 96u * k + 80); ish_58[k] = LW(in0 + 96u * k + 88); }
    ish_n = n; ish_in = in0; ish_obj = obj; ish_rot = 0; ish_ok = 1;
    st_ish_sync++;
}
static void ish_begin(R5900Ctx *c, uint32_t obj, uint32_t in0, uint32_t n, int dirty)
{
    if (!ish_ok || dirty || ish_obj != obj || ish_in != in0 || ish_n != n) { ish_sync(c, obj, in0, n); return; }
    int all = 0;
#ifndef HLE_VITA
    static int chk = -1;
    if (chk < 0) { const char *e = getenv("FF12_C4_SHCHK"); chk = e && atoi(e); }
    all = chk;
#endif
    uint32_t a = all ? 0 : ish_rot, b = all ? n : (a + 256u < n ? a + 256u : n);
    const int ipf = b3k_itempf > 0;
    for (uint32_t k = a; k < b; k++) {
        if (ipf && k + 8 < b) pf(c, in0 + 96u * (k + 8) + 80);   /* (--itempf: 8 instances ahead) */
        if (ish_loc[k] != LW(in0 + 96u * k + 80) || ish_58[k] != LW(in0 + 96u * k + 88)) {
            if (st_ish_bad++ < 10)
                LOG("NCULL 512 f%llu: instance %u changed outside the cull (+0x50 %08x / %08x, +0x58 %08x / %08x): read again\n",
                    (unsigned long long)hle_frame, k, ish_loc[k], LW(in0 + 96u * k + 80), ish_58[k], LW(in0 + 96u * k + 88));
            ish_sync(c, obj, in0, n);
            return;
        }
    }
    ish_rot = b >= n ? 0 : b;
}
static uint64_t st_stg[12];                        /* (host: the item loop's exits, crowd4; 10 listed, 11 billboards) */
static uint64_t st_szcalls;                        /* (--ncsz 1: calls counted) */
/* --nvis 256: the listed items as the item loop listed them, per pass list in list order (the groups read these
   instead of the per-item records: sequential) */
typedef struct { uint32_t wm, box; uint16_t ix, mat; uint8_t kind, pad[3]; } LRec;
static LRec *lr[2];
static uint64_t st_lr_bad;
static uint32_t lr_cap[2], lr_n[2];
/* --fvpar N (lane GTHREAD 2026-12-11; default 0): the listed records' fv_vis verdicts computed before the group loop by
   the game thread and the helper thread on an idle core (ff12_helper.h), 64 records a chunk. Serial first: the
   materials' forms (fv_mat) and every listed node's once-a-call compare (sc_node_chk) - the only shared state fv_vis
   writes. A chunk then writes only its own items' caches (fvb, fvh, sc entries: a function of the item's inputs) and
   its verdict bytes; whatever needs shared state (an uncached material or node, a node first marked, the precise path,
   a non-cacheable miss) is left (verdict 2) to fv_vis in the group loop, in order. 1: on. 2 (host check): the group
   loop also runs fv_vis and counts differing verdicts (the serial verdict is used). */
int ff12_fvpar;
static uint8_t *fvp_v[2];
static uint32_t fvp_cap[2], fvp_ok[2];
static uint64_t st_fvp_par, st_fvp_def, st_fvp_bad, st_fvp_jobs, st_fvp_help;
typedef struct { uint32_t mats; } FvpCtx;
/* fv_vis without shared writes: 0 / 1 the verdict, 2 left to fv_vis */
static int fv_vis_p(uint32_t ix, uint32_t mat, uint32_t wm, uint32_t box)
{
    if (mat >= fvm_cap || fvm[mat].call != om_call) return 2;
    const FvMat *m = &fvm[mat];
    const uint32_t nodes = sc_sig[3], nd = (wm - nodes) >> 6;
    const int cacheable = ix < SC_N && ix < fvb_cap && wm >= nodes && !((wm - nodes) & 63) && nd < SC_NODES && box;
    if (!cacheable || !(ff12_nvis & 1024) || !sc_ns || !sc_nmark[nd] || sc_ns[nd].call != sc_call) return 2;
    FvBox *f = &fvb[ix];
    float P[3], E[3];
    if (f->gen == sc_ns[nd].gen && f->wm == wm) {
        P[0] = f->p[0]; P[1] = f->p[1]; P[2] = f->p[2]; E[0] = f->e[0]; E[1] = f->e[1]; E[2] = f->e[2];
    } else {
        float H[9];                                /* (sc_get's work for a marked, compared node: no node writes) */
        SphC *e = &sc[ix];
        if (e->ok && e->wm == wm && e->box == box && e->node == nd && e->ngen == sc_ngen[nd]) {
            memcpy(P, e->P, 12); memcpy(H, e->H, 36);
        } else {
            const uint8_t *wq = hptr(wm & ~15u, 64), *bq = hptr(box & ~15u, 32);
            if (!wq || !bq || ne64(sc_ncopy[nd], wq)) return 2;
            if (!obb_world(wq, bq, P, H)) return 2;
            e->wm = wm; e->box = box; e->node = (uint16_t)nd; e->ngen = sc_ngen[nd]; memcpy(e->P, P, 12); memcpy(e->H, H, 36); e->ok = 1;
            __atomic_add_fetch(&sc_made, 1, __ATOMIC_RELAXED);
        }
        for (int k = 0; k < 3; k++) E[k] = fabsf(H[k]) + fabsf(H[3 + k]) + fabsf(H[6 + k]);
        memcpy(f->p, P, 12); memcpy(f->e, E, 12); f->wm = wm; f->gen = sc_ngen[nd];
    }
    uint8_t hd = 0, *hp = fvh && ix < fvb_cap ? &fvh[ix] : &hd;
    const int t = ff12_fvs == 1 ? fv_test_s(m, P, E) : ff12_fvs == 0 ? fv_test(m, P, E) : fv_test_e(m, P, E, hp);
    return t == 3 ? 0 : t == 0 ? 1 : 2;
}
static void fvp_chunk(void *ctx, uint32_t ch, int helper)
{
    (void)ctx; (void)helper;
    for (int sl = 0; sl < 2; sl++) {               /* (chunk numbers run over list 0, then list 1) */
        const uint32_t nc = fvp_ok[sl] ? (lr_n[sl] + 63u) >> 6 : 0;
        if (ch >= nc) { ch -= nc; continue; }
        const uint32_t k0 = ch << 6, k1 = k0 + 64u < lr_n[sl] ? k0 + 64u : lr_n[sl];
        for (uint32_t k = k0; k < k1; k++) {
            const LRec *q = &lr[sl][k];
            if (k + 4u < k1) { const LRec *a = &lr[sl][k + 4]; if (a->ix < fvb_cap) __builtin_prefetch(&fvb[a->ix]); }
            fvp_v[sl][k] = q->kind <= 4 ? (uint8_t)fv_vis_p(q->ix, q->mat, q->wm, q->box) : 1;
        }
        return;
    }
}
/* before the group loop (nvis 256 flat path, nv_obj set, fv_begin done) */
static void fvp_run(uint32_t mats)
{
    uint32_t nch = 0;
    for (int sl = 0; sl < 2; sl++) {
        fvp_ok[sl] = 0;
        if (lr_n[sl] == ~0u || !lr[sl]) continue;
        if (lr_n[sl] > fvp_cap[sl]) { free(fvp_v[sl]); fvp_cap[sl] = lr_n[sl] + 256; fvp_v[sl] = malloc(fvp_cap[sl]); if (!fvp_v[sl]) abort(); }
        const uint32_t nodes = sc_sig[3];
        for (uint32_t k = 0; k < lr_n[sl]; k++) {   /* (the shared state, in order: the forms, the nodes' compares) */
            const LRec *q = &lr[sl][k];
            if (q->kind > 4) continue;
            if (q->mat < OM_N && (q->mat >= fvm_cap || fvm[q->mat].call != om_call)) (void)fv_mat(q->mat, mats);
            const uint32_t nd = (q->wm - nodes) >> 6;
            if (q->wm >= nodes && !((q->wm - nodes) & 63) && nd < SC_NODES) sc_node_chk(nd);
        }
        fvp_ok[sl] = 1;
        nch += (lr_n[sl] + 63u) >> 6;
    }
    if (!nch) return;
    st_fvp_jobs++;
    st_fvp_help += ff12_hp_par(fvp_chunk, NULL, nch);
}
static LRec *lr_put(int sel, uint32_t pos)
{
    if (pos >= lr_cap[sel]) {
        lr_cap[sel] = pos + 1024;
        lr[sel] = realloc(lr[sel], lr_cap[sel] * sizeof(LRec));
        if (!lr[sel]) abort();
    }
    return &lr[sel][pos];
}
#ifndef HLE_VITA
#define STG(k) (st_stg[k]++)
#else
#define STG(k) ((void)(szon && st_stg[k]++))   /* (--ncsz 1: counted on the Vita too) */
#endif
#ifndef HLE_VITA
/* host FF12_NCULL_WIN=<frames>: the cull's counters per call, every <frames> frames (crowd4: where the time goes) */
static void ncull_win(R5900Ctx *c)
{
    static int every = -1;
    static uint64_t f0, s[16];
    if (every < 0) { const char *e = getenv("FF12_NCULL_WIN"); every = e ? atoi(e) : 0; f0 = hle_frame; }
    if (!every || hle_frame - f0 < (uint64_t)every) return;
    const uint64_t v[16] = {st_calls, st_items, st_listed, st_groups, st_cl_item[0], st_cl_item[1], st_cl_item[2],
                            st_cl_none, st_cl_stale, st_sc_hit, st_sc_miss, st_bm_hit, st_bm_miss, cv_anim, st_nw_miss, st_cl_walks};
    uint64_t d[16];
    for (int k = 0; k < 16; k++) { d[k] = v[k] - s[k]; s[k] = v[k]; }
    {
        static uint64_t sg[12];
        double g[12];
        for (int k = 0; k < 12; k++) { g[k] = (double)(st_stg[k] - sg[k]) / (d[0] ? (double)d[0] : 1.0); sg[k] = st_stg[k]; }
        LOG("NCULLWIN f%llu exits per call: gmask %.0f, flags %.0f, req %.0f, fade %.0f, node bit30 %.0f (rejected %.0f), "
            "instance reached %.0f, LOD out %.0f, depth tested %.0f (out %.0f); materials %u, nodes compared %u\n", (unsigned long long)hle_frame, g[0], g[1], g[2],
            g[3], g[7], g[4], g[8], g[5], g[9], g[6], (unsigned)LW(ARG(0) + 392), sc_nu);
    }
    const double n = d[0] ? (double)d[0] : 1.0;
    LOG("NCULLWIN f%llu: %llu calls; per call: items %.0f (n %u), listed %.0f, groups %.1f; leaf out %.0f in %.0f own %.0f "
        "(no leaf %.0f, stale %.0f); boxes cached %.0f made %.0f; memo hit %.0f miss %.0f; animated %.1f, w made %.1f, walks %.2f\n",
        (unsigned long long)hle_frame, (unsigned long long)d[0], d[1] / n, (unsigned)LW(ARG(0) + 296), d[2] / n, d[3] / n,
        d[4] / n, d[5] / n, d[6] / n, d[7] / n, d[8] / n, d[9] / n, d[10] / n, d[11] / n, d[12] / n, d[13] / n, d[14] / n, d[15] / n);
    f0 = hle_frame;
}
#endif
/* --ncprof F0,F1,.. (crowd4, debug, both platforms): the cull's parts timed (us clock) over 150 calls from each frame.
   --nvisalt B (debug): every second call runs with --nvis B (both exact: the same guest state), timed apart (an A/B on
   the same frames) */
#define NCP_K 10
static long long ncp_at[8];
static int ncp_nat, ncp_m, ncp_base;
int ff12_nvisalt[3], ff12_nvisalt_n;               /* (--nvisalt B1[,B2[,B3]]: calls cycle base, B1, B2, ..) */
static uint64_t ncp_t[4][NCP_K], ncp_last, ncp_calls[4], ncp_items[4], ncp_listed[4], ncp_groups[4], ncp_w[4];
void ff12_nvisalt_set(const char *s)
{
    ff12_nvisalt_n = 0;
    while (*s && ff12_nvisalt_n < 3) { ff12_nvisalt[ff12_nvisalt_n++] = atoi(s); while (*s && *s != ',') s++; if (*s == ',') s++; }
}
void ff12_ncprof_set(const char *s)
{
    ncp_nat = 0;
    while (*s && ncp_nat < 8) { ncp_at[ncp_nat++] = atoll(s); while (*s && *s != ',') s++; if (*s == ',') s++; }
}
static inline void ncp_mark(int k) { if (ncp_on) { uint64_t t = ff12_mono_us(); ncp_t[ncp_m][k] += t - ncp_last; ncp_last = t; } }
static void ncp_begin(int m)
{
    ncp_on = 0;
    ncp_m = m;
    for (int k = 0; k < ncp_nat; k++)
        if (ncp_at[k] >= 0 && (long long)hle_frame >= ncp_at[k]) { ncp_on = 1; break; }
    ncp_walk = 0;
    if (ncp_on) ncp_last = ff12_mono_us();
}
static void ncp_end(uint32_t n, uint32_t listed, uint32_t groups)
{
    if (!ncp_on) return;
    ncp_mark(NCP_K - 1);
    const int m = ncp_m;
    ncp_calls[m]++; ncp_items[m] += n; ncp_listed[m] += listed; ncp_groups[m] += groups; ncp_w[m] += ncp_walk;
    if (ncp_calls[0] + ncp_calls[1] + ncp_calls[2] + ncp_calls[3] < 150u * (1u + (unsigned)ff12_nvisalt_n)) return;
    static const char *nm[NCP_K] = {"set-up", "item loop", "box set-up", "groups", "-", "flush", "-", "-", "-", "end"};
    for (int q = 0; q < 4; q++) {
        if (!ncp_calls[q]) continue;
        char b[700];
        int k0 = 0;
        uint64_t tot = 0;
        for (int k = 0; k < NCP_K; k++) tot += ncp_t[q][k];
        for (int k = 0; k < NCP_K; k++)
            if (ncp_t[q][k]) k0 += snprintf(b + k0, sizeof b - k0, "%s %.3f, ", nm[k], (double)ncp_t[q][k] / 1000.0 / ncp_calls[q]);
        LOG("NCPROF f%llu --nvis %d: %llu calls, per call %.0f items, %.0f listed, %.1f groups; ms a call: total %.3f = %s(of groups: walks / visibility %.3f)\n",
            (unsigned long long)hle_frame, q ? ff12_nvisalt[q - 1] : ncp_base, (unsigned long long)ncp_calls[q], (double)ncp_items[q] / ncp_calls[q],
            (double)ncp_listed[q] / ncp_calls[q], (double)ncp_groups[q] / ncp_calls[q], (double)tot / 1000.0 / ncp_calls[q], b,
            (double)ncp_w[q] / 1000.0 / ncp_calls[q]);
    }
    for (int k = 0; k < ncp_nat; k++) if (ncp_at[k] >= 0 && (long long)hle_frame >= ncp_at[k]) { ncp_at[k] = -1; break; }
    memset(ncp_t, 0, sizeof ncp_t);
    memset(ncp_calls, 0, sizeof ncp_calls); memset(ncp_items, 0, sizeof ncp_items); memset(ncp_listed, 0, sizeof ncp_listed);
    memset(ncp_groups, 0, sizeof ncp_groups); memset(ncp_w, 0, sizeof ncp_w);
    ncp_on = 0;
}
/* --bbfast (K1, batch 3): the billboard kinds 1-4's instance matrix; F = 1: the VU0 macro sequences with no result
   clamp (dead under round-toward-zero + flush-to-zero: r5900_rt.h, as the v3+ back-ends assume), an ACC chain's
   accumulator not clamped again (it is a result), the 4x4 products / cross products / normalisations with each operand
   lane clamped once (mmul_f, opcross_f, vnorm_f): the same operations in the same order, the same registers and
   memory left. F = 0: the original sequence. */
VI void bb_mat(R5900Ctx *c, uint32_t kind, uint32_t in, uint32_t sp, const R5900Reg128 *bb1, const R5900Reg128 *bb2, const int F)
{
    uint32_t wm = LW(in + 88);
    if (kind == 1 || kind == 2) {      /* instance = matrix x the camera basis */
        lq4(c, 2, wm);
        for (int k = 0; k < 4; k++) c->vu0.vf[6 + k] = kind == 1 ? bb1[k] : bb2[k];
        MMUL(c, 2, 6);
    } else {
        const uint32_t s3 = sp + 352, t4 = sp + 576, t5 = sp + 544, t6 = sp + 560;
        if (kind == 3) {               /* about the matrix's own axis: inverse rotation, then cross products */
            R5900Reg128 r2, r3, r4, r5, r6, r7, r8, r9;
            LQ(wm + 48, VF(2)); LQ(wm + 32, &r4); LQ(wm + 16, &r3); LQ(wm + 0, &r2);
            vu0_move(c, 0xf, 3, 2, 0, 0);
            vu0_fmac(c, VU0_SUB, 2, 0xe, 2, 2, -1, 0, F);
            vu0_move(c, 0xf, 4, 2, 0, 0);
            r5 = vu0_vf(c, 2);
            r6 = mmi_pextlw(r3, r2); r7 = mmi_pextuw(r3, r2);
            r8 = mmi_pextlw(r5, r4); r9 = mmi_pextuw(r5, r4);
            r2 = mmi_pcpyld(r8, r6); r3 = mmi_pcpyud(r6, r8); r4 = mmi_pcpyld(r9, r7);
            c->vu0.vf[5] = r2; c->vu0.vf[6] = r3; c->vu0.vf[7] = r4;
            vu0_fmac(c, VU0_MUL, VU0_ACC, 0xe, 5, 3, 0, 0, F);
            vu0_fmac(c, VU0_MADD, VU0_ACC, 0xe, 6, 3, 1, 4 * F, F);
            vu0_fmac(c, VU0_MADD, 2, 0xe, 7, 3, 2, 4 * F, F);
            vu0_fmac(c, VU0_SUB, 2, 0xe, 4, 2, -1, 0, F);
            SQ(s3, &r2); SQ(s3 + 16, &r3); SQ(s3 + 32, &r4); SQ(s3 + 48, VF(2));
            { const R5900Reg128 t = vu0_vf(c, 0); SQ(sp + 400, &t); }
            rt_sw(c, sp + 560, 0); rt_sw(c, sp + 564, 0x3F800000u); rt_sw(c, sp + 568, 0); rt_sw(c, sp + 572, 0);
            LQ(sp + 336, VF(1)); LQ(LW(in + 88) + 48, VF(2));
            vu0_fmac(c, VU0_SUB, 1, 0xe, 1, 2, -1, 0, F);
            SQ(t4, VF(1));
            LQ(t4, VF(1));
            lq4(c, 2, s3);
            vu0_fmac(c, VU0_MUL, VU0_ACC, 0xf, 2, 1, 0, 0, F);
            vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, 3, 1, 1, 4 * F, F);
            vu0_fmac(c, VU0_MADD, VU0_ACC, 0xf, 4, 1, 2, 4 * F, F);
            vu0_fmac(c, VU0_MADD, 1, 0xf, 5, 1, 3, 4 * F, F);
            SQ(t4, VF(1));
            LQ(t6, VF(1)); LQ(t4, VF(2));
            OPCROSS(c, 1, 2);
            SQ(t5, VF(1)); LQ(t5, VF(1));
            VNORM(c);
            SQ(t5, VF(1));
            LQ(t5, VF(1)); LQ(t6, VF(2));
            OPCROSS(c, 1, 2);
            SQ(t4, VF(1)); LQ(t4, VF(1));
            VNORM(c);
            SQ(t4, VF(1));
            rt_sw(c, sp + 556, 0);
        } else {                       /* kind 4: facing the camera */
            LQ(sp + 336, VF(1)); LQ(wm + 48, VF(2));
            vu0_fmac(c, VU0_SUB, 1, 0xe, 1, 2, -1, 0, F);
            SQ(t4, VF(1)); LQ(t4, VF(1));
            VNORM(c);
            SQ(t4, VF(1));
            LQ(sp + 304, VF(1)); LQ(t4, VF(2));
            OPCROSS(c, 1, 2);
            SQ(t5, VF(1)); LQ(t5, VF(1));
            VNORM(c);
            SQ(t5, VF(1));
            LQ(t4, VF(1)); LQ(t5, VF(2));
            OPCROSS(c, 1, 2);
            SQ(t6, VF(1)); LQ(t6, VF(1));
            VNORM(c);
            SQ(t6, VF(1));
            rt_sw(c, sp + 556, 0);
        }
        rt_sw(c, sp + 572, 0); rt_sw(c, sp + 588, 0);
        lq4(c, 2, LW(in + 88));
        lq4(c, 6, t5);
        MMUL(c, 2, 6);
    }
}
#ifndef HLE_VITA
/* --bbfast 2 (host check): every billboard product both ways from one state (VU0 registers, the stack frame's
   scratch sp+336..sp+600, the instance's 64 bytes): the original's result kept, mismatches counted (report) */
static uint64_t st_bb_chk, st_bb_bad;
static void bb_check(R5900Ctx *c, uint32_t kind, uint32_t in, uint32_t sp, const R5900Reg128 *bb1, const R5900Reg128 *bb2)
{
    static uint8_t m0[264], m1[264];
    const uint32_t lo = sp + 336, nb = 264;
    if (lo + nb > hle_ram_end || in + 64 > hle_ram_end) { bb_mat(c, kind, in, sp, bb1, bb2, 0); return; }
    const R5900VU0 v0 = c->vu0;
    memcpy(m0, c->ram + lo, nb);
    bb_mat(c, kind, in, sp, bb1, bb2, 1);
    const R5900VU0 v1 = c->vu0;
    R5900Reg128 o1[4];
    for (int k = 0; k < 4; k++) o1[k] = c->vu0.vf[6 + k];
    memcpy(m1, c->ram + lo, nb);
    c->vu0 = v0; memcpy(c->ram + lo, m0, nb);
    bb_mat(c, kind, in, sp, bb1, bb2, 0);
    st_bb_chk++;
    if (memcmp(&v1, &c->vu0, sizeof v1) || memcmp(m1, c->ram + lo, nb)) {
        if (st_bb_bad++ < 10) {
            LOG("BBFAST check MISMATCH f%llu kind %u: VF06 %08x %08x %08x %08x / %08x %08x %08x %08x\n", (unsigned long long)hle_frame, kind,
                o1[0].w[0], o1[0].w[1], o1[0].w[2], o1[0].w[3], c->vu0.vf[6].w[0], c->vu0.vf[6].w[1], c->vu0.vf[6].w[2], c->vu0.vf[6].w[3]);
        }
    }
}
#endif
/* (--itemsel) k loop back-edges at one guest address as k RC_BACKEDGE_AT in a row: the counter advanced, the slow path
   (safe point, virtual time) taken at the same back-edge as one by one */
static inline void be_bulk(R5900Ctx *c, uint32_t k, uint32_t a)
{
    while (k) {
        const uint32_t room = hle_backedge_count + 1u < RC_BACKEDGE_PERIOD ? RC_BACKEDGE_PERIOD - 1u - hle_backedge_count : 0u;
        if (k <= room) {
            hle_backedge_count += k;
#ifndef RC_Y_BE
            hle_where = a;
#endif
            return;
        }
        hle_backedge_count += room; k -= room;
        RC_BACKEDGE_AT(c, a); k--;
    }
}
static void ncull_run_(R5900Ctx *c);
static void ncull_run(R5900Ctx *c)
{
    ncp_base = ff12_nvis;
    if (!ff12_nvisalt_n) { ncp_begin(0); ncull_run_(c); return; }
    const int m = (int)(st_calls % (uint64_t)(1 + ff12_nvisalt_n)), keep = ff12_nvis;
    if (m) ff12_nvis = ff12_nvisalt[m - 1];
    ncp_begin(m);
    ncull_run_(c);
    ff12_nvis = keep;
}
static void ncull_run_(R5900Ctx *c)
{
#ifndef HLE_VITA
    static_check(c, ARG(0));
    ncull_win(c);
#endif
    const uint64_t ncp_l0 = st_listed, ncp_g0 = st_groups, ncp_i0 = st_items;
    if (ff12_nvis & 80) {                         /* (--nvis 16 / 64: the items as listed, this call) */
        nr_alloc();
        if (!++nv_cs) { for (uint32_t k = 0; k < SC_N; k++) nr[k].hst = 0; nv_cs = 1; }
        nv_csobj = ARG(0);
    }
    const uint32_t obj = ARG(0), sp0 = (uint32_t)c->r[29].d[0], sp = sp0 - 1184u;
    int ncull_dirty = 0;                           /* (--nvis 512: the dirty-view loop wrote instance +0x50) */
    const uint64_t ra = c->r[31].d[0];
    const uint8_t eep_prev = ff12_eep_sub;         /* (--eeprof: the parts below as sub-zones of the game thread) */
    NSUB(EEP_S_NC_SETUP);
    setr(c, 29, sp);
    lz.on = 0; lz_acc = 0;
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
                ncull_dirty = 1;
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
    ncp_mark(0);
    NSUB(EEP_S_NC_ITEM);
    extern long long ff12_nvisprof;
    const int prof = (ff12_nvis & 64) && ff12_nvisprof > 0 && (long long)hle_frame >= ff12_nvisprof;
    uint64_t tp0 = prof ? ff12_mono_us() : 0, tp1 = 0;
    if (n > 0) {
        const uint32_t mats = LW(obj + 344), nodes308 = LW(obj + 308);
        const uint32_t t3 = 0x3dccccccu;           /* 0.1 */
        R5900Reg128 bb1[4], bb2[4];                /* the kind 1 / 2 bases (sp+416, sp+480) */
        for (int k = 0; k < 4; k++) { LQ(sp + 416 + 16 * k, &bb1[k]); LQ(sp + 480 + 16 * k, &bb2[k]); }
        uint32_t it = LW(obj + 300), in = LW(obj + 336);
        /* --nvis 64: the items from host records, the materials' fields once (ncull2 above) */
        if (b3k_sz) NSUB(EEP_S_NC_INI);
        const int nc2 = (ff12_nvis & 64) && ni_ok(obj, it, otab, (uint32_t)n, LW(obj + 328));
        if (b3k_sz) NSUB(EEP_S_NC_ITEM);
        const uint32_t nm_n = LW(obj + 392), gt0 = LW(obj + 328);
        uint32_t lb[2] = {0, 0}, lc[2] = {0, 0};
        int32_t lastg[32];
        if (nc2) {
            if (nm_n > nmt_cap) { free(nmt); nmt_cap = nm_n + 64; nmt = malloc(nmt_cap * sizeof *nmt); if (!nmt) abort(); }
            for (uint32_t m = 0; m < nm_n; m++) {
                const uint32_t t0 = mats + 208u * m;
                NMat *e = &nmt[m];
                const uint32_t f204 = LW(t0 + 204);
                e->ok = !FLT(LW(t0 + 188), t3);
                e->on = FLT(0u, f204);
                e->far = fpu_add(LW(t0 + 200), f204);
                e->nearv = fpu_sub(LW(t0 + 196), f204);
                e->tab = LW(t0 + 192);
            }
            if (!nw_w) { nw_w = calloc(NW_N, 4); nw_gen = calloc(NW_N, 4); if (!nw_w || !nw_gen) abort(); }
            if (!++nw_g) { memset(nw_gen, 0, NW_N * 4); nw_g = 1; }
            lb[0] = LW(obj + 352); lb[1] = LW(obj + 368);
            lc[0] = LW(obj + 360); lc[1] = LW(obj + 376);
            for (int k = 0; k < 32; k++) lastg[k] = -1;
            if (ff12_nvis & 512) {
                if (b3k_sz) NSUB(EEP_S_NC_IISH);
                ish_begin(c, obj, in, (uint32_t)n, ncull_dirty);
                if (b3k_sz) NSUB(EEP_S_NC_ITEM);
                if (!ntm) { ntm = calloc(NTM_N, sizeof *ntm); if (!ntm) abort(); }
                if (!++ntm_gen) { memset(ntm, 0, NTM_N * sizeof *ntm); ntm_gen = 1; }
            }
        }
        const int fast = nc2 && (ff12_nvis & 512);
        const int szon = b3k_sz > 0;               /* (--ncsz 1: sub-zones, exits counted) */
        const int ipf = b3k_itempf > 0 && fast && ntm;
        const uint32_t lodt = ipf ? LW(obj + 340) : 0;
        const uint8_t z_head = szon ? EEP_S_NC_IHEAD : EEP_S_NC_ITEM;
#define SZ(x) do { if (__builtin_expect(szon, 0)) NSUB(x); } while (0)
        if (szon) st_szcalls++;
        uint32_t isn = 0, isp = 0;                 /* (--itemsel: the call's candidates) */
        const uint16_t *isx = NULL;
        const int isel = b3k_itemsel > 0 && nc2;
        if (isel) { isx = is_list(bitsel, gmask, (uint32_t)n, &isn); st_is_calls++; }
        for (int32_t i = 0; i < n; i++, it += 48, in += 96) {
            if (isel) {                            /* --itemsel: the items up to the next candidate exit at the group mask
                                                      or bitsel test (no side effect but the back-edge) */
                const int32_t nx = isp < isn ? (int32_t)isx[isp] : n;
                isp++;
                if (nx > i) {
                    const uint32_t k = (uint32_t)(nx - i);
#ifndef HLE_VITA
                    if (b3k_itemsel == 2)
                        for (int32_t j = i; j < nx; j++) if ((ni[j].fl & bitsel) && !(ni[j].gm & gmask)) st_is_bad++;
                    for (int32_t j = i; j < nx; j++) st_stg[(gmask & ni[j].gm) ? 0 : 1]++;
#else
                    if (szon) st_stg[0] += k;          /* (all as group-mask exits: the skipped records are not read) */
#endif
                    be_bulk(c, k - (i == 0), 0x00268610u);
                    st_items += k; st_is_skip += k;
                    it += 48u * k; in += 96u * k; i = nx;
                    if (i >= n) break;
                }
            }
            if (i) { SZ(EEP_S_NC_IBE); BE(0x00268610u); }
            NSUB(z_head);
            st_items++;
            const NI *e = nc2 ? &ni[i] : NULL;
            uint32_t fl, matix;
            if (nc2) {
                if (!fast && i + 6 < n) __builtin_prefetch(c->ram + ((in + 6 * 96 + 80) & (HLE_RAM_SIZE - 1)));
                if (fast && i + 16 < n) { __builtin_prefetch(&ni[i + 16]); if (!(i & 7)) { __builtin_prefetch(&ish_loc[i + 16]); __builtin_prefetch(&ish_58[i + 16]); } }
                if ((ff12_nc & 1) && fast && i + 8 < n) {   /* (--nc 1, NC1: an animated item's micro call inputs 8 items
                                                      ahead - its local matrix, its node matrix - and its instance's
                                                      matrix words the result is stored into; prefetch only) */
                    const uint32_t l8 = ish_loc[i + 8];
                    if (l8) {
                        pf(c, l8); pf(c, l8 + 32);
                        const uint32_t n8 = nodes308 + ((uint32_t)(uint16_t)ni[i + 8].node << 6);
                        pf(c, n8); pf(c, n8 + 32);
                        pf(c, in + 8u * 96u); pf(c, in + 8u * 96u + 32u); pf(c, in + 8u * 96u + 64u);
                    }
                }
                if (ipf && i + 8 < n) {            /* (--itempf: the node entry and the LOD word 8 items ahead) */
                    const NI *f = &ni[i + 8];
                    if ((uint32_t)(uint16_t)f->node < NTM_N) __builtin_prefetch(&ntm[(uint16_t)f->node]);
                    if (f->lodg >= 0) pf(c, lodt + 4u * (uint32_t)f->lodg);
                }
                if (gmask & e->gm) { STG(0); continue; }
                fl = e->fl;
                if (!(fl & bitsel)) { STG(1); continue; }
                if (req && (~fl & 0x10000000u)) { STG(2); continue; }
                matix = e->mat;
                if (matix < nm_n && !nmt[matix].ok) { STG(3); continue; }
                if (matix >= nm_n && FLT(LW(mats + 208u * matix + 188), t3)) continue;
            } else {
            if (i + 2 < n) { pf(c, it + 96); pf(c, in + 192); pf(c, in + 192 + 64); }   /* (two items ahead) */
            if (i + 1 < n && it + 70 <= hle_ram_end) {      /* (the next item's material; a plain read, no MMIO) */
                uint16_t nm; memcpy(&nm, c->ram + it + 68, 2);
                pf(c, mats + 208u * nm + 188);
            }
            if (gmask & rtx_ld(c, it + 32)) continue;
            fl = LW(it + 12);
            if (!(fl & bitsel)) continue;
            if (req && (~fl & 0x10000000u)) continue;
            matix = LHU(it + 20);
            if (FLT(LW(mats + 208u * matix + 188), t3)) continue;
            }
            const uint32_t t0 = mats + 208u * matix;
            const NMat *mt = nc2 && matix < nm_n ? &nmt[matix] : NULL;
            uint32_t v2;
            if (fl & 0x40000000u) {                /* per node: depth test once a frame, cached in the material's bytes */
                SZ(EEP_S_NC_INODE);
                int32_t a3;
                uint32_t a1, a2;
                if (fast && (uint32_t)(uint16_t)e->node < NTM_N && mt) {   /* (--nvis 512: the node's entry once a call) */
                    const uint32_t nd = (uint16_t)e->node;
                    if (ntm[nd].call != ntm_gen) {
                        const uint32_t ea = gt0 + (nd << 4);
                        ntm[nd].g = (int16_t)LH(ea); ntm[nd].a3 = (int16_t)LH(ea + 2); ntm[nd].call = ntm_gen;
                    }
                    a3 = ntm[nd].a3;
                    if (a3 < 0) { v2 = nd << 16; goto mat; }
                    a1 = mt->tab;
                    const uint32_t ba = a1 + (uint32_t)a3;
                    a2 = ba < hle_ram_end ? c->ram[ba] : rtx_lb(c, ba);
                } else {
                a3 = LH(LW(obj + 328) + ((uint32_t)LH(it + 2) << 4) + 2);
                if (a3 < 0) { v2 = LHU(it + 2) << 16; goto mat; }
                a1 = LW(t0 + 192); a2 = rtx_lb(c, a1 + (uint32_t)a3);
                }
                if (a2 == 0) {
                    uint32_t a0 = LW(obj + 348) + 12u * (uint32_t)a3;
                    a2 = 2;
                    if (LW(a0) == 1 && FLT(0x3c23d70au, LW(a0 + 8))) {
                        a2 = 1;
                        if (FLT(0u, LW(t0 + 204))) {
                            uint32_t m = nodes308 + ((uint32_t)LH(LW(obj + 320) + ((uint32_t)a3 << 4) + 2) << 6);
                            uint32_t w = nc2 ? xf_w_memo(c, m, nodes308) : xf_w(c, m), f1 = LW(t0 + 204), t1 = 0;
                            if (FLT(fpu_add(LW(t0 + 200), f1), w)) t1 = 1;
                            if (FLT(w, fpu_sub(LW(t0 + 196), f1))) t1 = 1;
                            a1 = LW(t0 + 192);
                            if (t1) a2 = 2;
                        }
                    }
                    rtx_sb(c, a1 + (uint32_t)a3, (uint8_t)a2);
                }
                STG(7);
                if (a2 == 2) { STG(4); continue; }
            }
            v2 = (nc2 ? (uint32_t)(uint16_t)e->node : LHU(it + 2)) << 16;
        mat:;
            SZ(EEP_S_NC_IINST);
            uint32_t wcur, isnode;                 /* (the matrix +0x58 now holds; a node's) */
            {                                      /* the instance's matrix (+0x58); animated: node x local */
                uint32_t loc = fast ? ish_loc[i] : LW(in + 80), nm = nodes308 + (uint32_t)((int32_t)v2 >> 10);
                if (!nc2) SW(in + 88, nm);
                else if (fast) { if (ish_58[i] != nm) { SW(in + 88, nm); ish_58[i] = nm; } }
                else {                             /* (stored only when it changes: the same memory) */
                    uint32_t *hp = in + 92 <= hle_ram_end ? (uint32_t *)(c->ram + in + 88) : NULL;
                    if (!hp) SW(in + 88, nm);
                    else if (*hp != nm) *hp = nm;
                }
                wcur = nm; isnode = 1;
                STG(8);
                if (loc) {
                    if (!ff12_xfdefer) lz_flush(c);
                    s5flush(c, s5);
                    s5 = in;
                    NSUB(EEP_S_NC_ANIM);
                    if (ff12_xfdefer) callms_def(c, 0x00268864u, nm, loc); else
                    callms(c, 0x00268864u, nm, loc);
                    if (ff12_ncdbg & 2) callms(c, 0x00268864u, nm, loc);   /* (--ncdbg 2: the same inputs again) */
                    NSUB(szon ? EEP_S_NC_IINST : EEP_S_NC_ITEM);
                    cv_anim++;
                    SW(s5 + 88, s5);
                    if (fast) ish_58[i] = s5;
                    wcur = in; isnode = 0;
                    nw_g++;                        /* (a micro call: VU0 registers) */
                }
            }
            {                                      /* LOD: the level chosen once a frame per LOD group */
                int32_t g = nc2 ? e->lodg : LH(it + 6);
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
                    if ((nc2 ? e->lodl : LH(it + 8)) != lv) { STG(5); continue; }
                }
            }
            SZ(EEP_S_NC_IDEPTH);
            if (mt) {                              /* the depth test (--nvis 64: the material's range ends made once) */
                if (!(fl & 0x40000000u) && mt->on) {
                    if (s5) { s5flush(c, s5); s5 = 0; }
                    uint32_t w = isnode ? xf_w_memo(c, wcur, nodes308) : xf_w(c, wcur);
                    STG(9);
                    if (FLT(mt->far, w) || FLT(w, mt->nearv)) { STG(6); continue; }
                }
            } else
            if (!(fl & 0x40000000u) && FLT(0u, LW(t0 + 204))) {   /* the depth test */
                if (s5) { s5flush(c, s5); s5 = 0; }
                uint32_t w = xf_w(c, LW(in + 88)), f1 = LW(t0 + 204), out = 0;
                if (FLT(fpu_add(LW(t0 + 200), f1), w)) out = 1;
                if (FLT(w, fpu_sub(LW(t0 + 196), f1))) out = 1;
                if (out) continue;
            }
            SZ(EEP_S_NC_ILIST);
            STG(10);
            LRec *lre = NULL;
            if (nc2) {                             /* into pass list (flag bit 14): host stores, counts at the end */
                const uint32_t sel = ((uint32_t)((int32_t)fl >> 10) & 0x10u) >> 4, a = lb[sel] + 2 * lc[sel];
                uint8_t *hp = a + 2 <= hle_ram_end ? c->ram + a : NULL;
                if (hp) { uint16_t v = (uint16_t)i; memcpy(hp, &v, 2); } else SH(a, (uint32_t)i);
                if (ff12_nvis & 256) {             /* (the listed record) */
                    lre = lr_put((int)sel, lc[sel]);
                    lre->wm = wcur; lre->box = e->box; lre->ix = (uint16_t)i; lre->mat = (uint16_t)matix;
                    lre->kind = (uint8_t)(e->kind > 255 ? 255 : e->kind);
                }
                lc[sel]++;
                st_listed++;
            } else {                               /* into pass list (flag bit 14) */
                uint32_t b = obj + (((uint32_t)((int32_t)fl >> 10)) & 0x10u), cnt = LW(b + 360);
                SW(b + 360, cnt + 1);
                SH(LW(b + 352) + 2 * cnt, (uint32_t)i);
                st_listed++;
            }
            uint32_t kind = nc2 ? e->kind : LHU(it + 10);
            if (nr && (uint32_t)i < SC_N && !lre) {   /* (--nvis 16 / 64: the item as listed; 256: the listed record) */
                nr[i].hwm = nc2 ? wcur : LW(in + 88); nr[i].hmat = (uint16_t)matix; nr[i].hkind = (uint8_t)(kind > 255 ? 255 : kind); nr[i].hst = nv_cs;
            }
            if (kind >= 1 && kind <= 4) {
                NSUB(EEP_S_NC_BB);
                cv_kind[kind]++;
                STG(11);
                lz_flush(c);
                if (s5) { s5flush(c, s5); s5 = 0; }
                if (b3k_bbfast > 0) {
#ifndef HLE_VITA
                    if (b3k_bbfast == 2) bb_check(c, kind, in, sp, bb1, bb2); else
#endif
                    bb_mat(c, kind, in, sp, bb1, bb2, 1);
                } else bb_mat(c, kind, in, sp, bb1, bb2, 0);
                sq4(c, 6, in);
                SW(in + 88, in);
                if (fast) ish_58[i] = in;
                if (lre) lre->wm = in;
                if (nr && (uint32_t)i < SC_N && !lre) nr[i].hwm = in;
                nw_g++;
                NSUB(EEP_S_NC_ITEM);
            }
            SZ(EEP_S_NC_ILAST);
            if (nc2) {                             /* the last item seen per node group (stored at the end) */
                if (gt0 == 0) continue;
                const uint32_t ga = gt0 + ((uint32_t)(int32_t)e->node << 4);
                int32_t g;
                if (b5_ngrp && e->ng != NG_NONE) {
                    g = e->ng;
                    if (b5_ngrp == 2) {            /* (check: the guest's value is used) */
                        const int32_t gg = LH(ga);
                        if (gg != g) { st_ng_bad++; g = gg; }
                    }
                } else
                if (fast && (uint32_t)(uint16_t)e->node < NTM_N) {
                    const uint32_t nd = (uint16_t)e->node;
                    if (ntm[nd].call != ntm_gen) { ntm[nd].g = (int16_t)LH(ga); ntm[nd].a3 = (int16_t)LH(ga + 2); ntm[nd].call = ntm_gen; }
                    g = ntm[nd].g;
                } else
                if (ga + 2 <= hle_ram_end) { int16_t v; memcpy(&v, c->ram + ga, 2); g = v; } else g = LH(ga);
                if (g < 0 || g >= 32) continue;
                lastg[g] = i;
                continue;
            }
            {                                      /* the last item seen per node group */
                uint32_t gt = LW(obj + 328);
                if (gt == 0) continue;
                int32_t g = LH(gt + ((uint32_t)LH(it + 2) << 4));
                if (g < 0 || g >= 32) continue;
                SH(G + 1076 + 2 * (uint32_t)g, (uint32_t)i & 0xffffu);
            }
        }
#undef SZ
        if (szon && st_szcalls % 300 == 0) {       /* (--ncsz 1, P4: the exits per call over the last 300 calls) */
            static uint64_t s0[12], i0, w0[2];
            double d[12], k = 300.0;
            for (int q = 0; q < 12; q++) { d[q] = (double)(st_stg[q] - s0[q]) / k; s0[q] = st_stg[q]; }
            const double di = (double)(st_items - i0) / k, dh = (double)(st_nw_hit - w0[0]) / k, dm = (double)(st_nw_miss - w0[1]) / k;
            i0 = st_items; w0[0] = st_nw_hit; w0[1] = st_nw_miss;
            LOG("NCSTAT f%llu (--ncsz, per call, 300 calls): items %.0f; exits gmask %.0f, flags (bitsel) %.0f, req %.0f, fade %.0f, "
                "node bit30 %.0f (of %.0f tested), LOD %.0f, depth %.0f (of %.0f tested); instance reached %.0f, listed %.0f, "
                "billboards %.1f; depth w memo hit %.0f made %.0f; --itemsel %d\n", (unsigned long long)hle_frame, di, d[0], d[1], d[2],
                d[3], d[4], d[7], d[5], d[6], d[9], d[8], d[10], d[11], dh, dm, b3k_itemsel);
        }
        lr_n[0] = lr_n[1] = ~0u;
        if (nc2) {
            if (ff12_nvis & 256) { lr_n[0] = lc[0]; lr_n[1] = lc[1]; }
            SW(obj + 360, lc[0]); SW(obj + 376, lc[1]);
            for (int k = 0; k < 32; k++) if (lastg[k] >= 0) SH(G + 1076 + 2 * (uint32_t)k, (uint32_t)lastg[k] & 0xffffu);
        }
    }
    lz_flush(c);
    s5flush(c, s5);

    if (prof) tp1 = ff12_mono_us();
    ncp_mark(1);
    NSUB(EEP_S_NC_PACK);
    /* the box tests: per pass list, groups of 8 through VIF0 / VU0 (skip mode: all but the call's last group with
       VI01 computed here, their VIF0 data not parsed - ff12_vif0.c ff12_vif0_skip_boxes) */
    {
        uint32_t s3 = obj + 352;
        const int skip = ncull_skip && image_b();
        if (skip && !(ff12_nvis & 256)) bc_mats(c, obj);   /* (--nvis 256: only for a call without the geometry path) */
        if (skip && (ff12_nvis & 8)) { sc_begin(c, obj); om_call++; }
#ifndef HLE_VITA
        if (nv_chk < 0) { const char *e = getenv("FF12_SPH_CHECK"); nv_chk = e && atoi(e); }
#else
        nv_chk = 0;
#endif
#ifndef HLE_VITA
        if (nv_cover < 0) { const char *e = getenv("FF12_NVIS_COVER"); nv_cover = e && atoi(e); }
#else
        nv_cover = 0;
#endif
        if (ff12_nvis & 16) { nv_obj = obj; memcpy(nv_sel, rt_vu0_mem, 128); gl_items = LW(obj + 300); gl_insts = LW(obj + 336); gl_otab = otab; }
        /* --nvis 64: the groups by their geometry, the P2 context in host variables (ncull2 above) */
        int nc2g = 0;
        uint32_t p2cur = 0, p2put[2] = {0, 0}, p2base[2] = {0, 0};
        const int nc2ni = (ff12_nvis & 64) && ni && ni_sig[0] == obj && ni_n == LW(obj + 296);
        if (skip && (ff12_nvis & 72) == 72 && nr) {
            const uint32_t mx = 16u * (10u * 8u + 4u);
            p2cur = LW(P2 + 32);
            p2base[0] = LW(P2); p2put[0] = LW(P2 + 4); p2base[1] = LW(P2 + 16); p2put[1] = LW(P2 + 20);
            nc2g = p2cur <= 1u && spr_addr(p2base[0]) && spr_addr(p2base[0] + mx - 16) && spr_addr(p2base[1]) &&
                   spr_addr(p2base[1] + mx - 16) && spr_addr(p2put[p2cur & 1]) && spr_addr(p2put[p2cur & 1] + mx - 16);
            if (nc2g) {
                gg_n = 0;
                nv_obj = obj; memcpy(nv_sel, rt_vu0_mem, 128);
                if (ff12_nvis & 128) nc2_memo_begin();
                if (ff12_nvis & 256) fv_begin((uint32_t)LW(obj + 296));
                if ((ff12_nvis & 256) && ff12_fvpar) fvp_run(LW(obj + 344));   /* (--fvpar: the verdicts first) */
                else fvp_ok[0] = fvp_ok[1] = 0;
                if (ff12_nvis & 32) {              /* (the clusters: made again when 64+ new boxes were cached) */
                    cl_age++;
                    if (sc_made - cl_made >= 64 || (sc_made != cl_made && cl_age >= 240)) cl_build();
                }
            }
        }
        if (skip && (ff12_nvis & 256) && !nc2g) bc_mats(c, obj);
        ncp_mark(2);
        const uint32_t lastl = (int32_t)LW(obj + 376) > 0 ? obj + 368 : obj + 352;   /* the list of the last group */
        uint32_t pvi = 0;                          /* the previous group's VI01 when computed here */
        int pnv = 0;                               /* (--nvis: the previous group's halfword written already) */
        int pnat = 0;
        for (int32_t pass = 1; pass >= 0; pass--, s3 += 16) {
            if (pass == 0) BE(0x00268fb8u);
            int32_t cnt = (int32_t)LW(s3 + 8);
            uint32_t list = LW(s3), vis = LW(s3 + 4);
            const uint32_t lbase = list;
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
                    if (nc2g && !(s3 == lastl && done + s0 >= cnt)) {   /* --nvis 64 (ncull2 above) */
                        pnv = 1;
                        st_groups++;
                        st_nvis_groups++;
                        const uint32_t h = p2cur, t1 = p2put[h], q = 10u * (uint32_t)s0 + 2u;
                        p2put[h] = t1 + 16u * q;
                        if (gg_n == gg_cap) { gg_cap = gg_cap ? 2 * gg_cap : 1024; gg = realloc(gg, gg_cap * sizeof *gg); if (!gg) abort(); }
                        GGeo *ge = &gg[gg_n++];
                        ge->t1 = t1; ge->s0 = (uint32_t)s0; ge->lpos = list; ge->lbase = lbase;
                        const uint8_t *lp = hptr(list, 2u * (uint32_t)s0);
                        const uint32_t mats = LW(obj + 344);
                        uint32_t v = 0;
                        NSUB(EEP_S_NC_BOX);
                        const int lsel = s3 == obj + 352 ? 0 : 1;
                        const LRec *lrp = (ff12_nvis & 256) && lr_n[lsel] == (uint32_t)cnt && lbase == LW(obj + 352 + 16 * lsel) ?
                                          &lr[lsel][(list - lbase) >> 1] : NULL;
                        const uint64_t tv0 = ncp_on ? ff12_mono_us() : 0;
                        for (int32_t k = 0; k < s0; k++) {
                            uint32_t ix, kind, mat, wm, box;
                            if (lrp) {
                                if ((uint32_t)((list - lbase) >> 1) + (uint32_t)k + 8u < lr_n[lsel]) {   /* (8 listed items ahead) */
                                    const LRec *pa = &lrp[k + 8];
                                    if (pa->ix < fvb_cap) __builtin_prefetch(&fvb[pa->ix]);
                                    const uint32_t pn = (pa->wm - sc_sig[3]) >> 6;
                                    if ((ff12_nc & 2) && (pa->wm < sc_sig[3] || ((pa->wm - sc_sig[3]) & 63) || pn >= SC_NODES)) {
                                        pf(c, pa->wm & ~15u); pf(c, (pa->wm & ~15u) + 32u); pf(c, pa->box & ~15u);   /* (--nc 2, NC2: a
                                                      matrix that is not a node's - animated, billboards: fv_vis reads it
                                                      and the box whole; prefetch only) */
                                    }
                                    if (sc_ns && pn < SC_NODES) {
                                        __builtin_prefetch(&sc_ns[pn]);
                                        const uint32_t na = sc_sig[3] + 64u * pn;   /* (the node matrix, compared once a call) */
                                        if (na + 64 <= hle_ram_end) { __builtin_prefetch(c->ram + na); __builtin_prefetch(c->ram + na + 32); }
                                        if ((ff12_nc & 4) && sc_ncopy) {   /* (--nc 4, NC3: the node's copy the once-a-call compare reads, its
                                                      mark and the item's hint; prefetch only) */
                                            __builtin_prefetch(sc_ncopy[pn]); __builtin_prefetch(sc_ncopy[pn] + 32);
                                            __builtin_prefetch(&sc_nmark[pn]);
                                            if (fvh && pa->ix < fvb_cap) __builtin_prefetch(&fvh[pa->ix]);
                                        }
                                    }
                                }
                                ix = lrp[k].ix; kind = lrp[k].kind; mat = lrp[k].mat; wm = lrp[k].wm; box = lrp[k].box;
#ifndef HLE_VITA
                                { uint32_t x = LHU(list + 2u * (uint32_t)k); if (x != ix && st_lr_bad++ < 10) LOG("NVIS 256 f%llu: listed record %u is item %u, the list says %u\n", (unsigned long long)hle_frame, k, ix, x); }
#endif
                            } else {
                            if (lp) { uint16_t x; memcpy(&x, lp + 2 * k, 2); ix = x; } else ix = LHU(list + 2u * (uint32_t)k);
                            if (ix < SC_N && nr[ix].hst == nv_cs) { kind = nr[ix].hkind; mat = nr[ix].hmat; wm = nr[ix].hwm; }
                            else { kind = LHU(items + 48u * ix + 10); mat = LHU(items + 48u * ix + 20); wm = LW(insts + 96u * ix + 88); }
                            box = nc2ni && ix < ni_n ? ni[ix].box :
                                otab + ((LW(otab + ((uint32_t)LH(items + 48u * ix) << 2) + 4) & 0xffffffu) << 4);
                            }
                            int si = s1 < 24 ? s1 : 23;
                            if ((int32_t)slot[si] != (int32_t)mat) slot[si] = (int16_t)mat;   /* lh against lhu, as the original */
                            int vk;
                            const int mc = (ff12_nvis & 128) ? nc2_memo(ix, mat, wm, box, -1) : -1;
                            if (ff12_nvis & 256) {
                                const uint32_t pk = lrp && fvp_ok[lsel] ? (uint32_t)((list - lbase) >> 1) + (uint32_t)k : ~0u;
                                const int pv = pk < lr_n[lsel] ? fvp_v[lsel][pk] : 2;
                                if (pv != 2) {
                                    vk = pv; st_fvp_par++;
                                    if (ff12_fvpar == 2 && kind <= 4 && fv_vis(ix, mat, wm, box, mats) != vk && st_fvp_bad++ < 20)
                                        LOG("FVPAR f%llu: item %u parallel verdict %d differs\n", (unsigned long long)hle_frame, ix, vk);
                                } else { vk = kind <= 4 ? fv_vis(ix, mat, wm, box, mats) : 1; st_fvp_def++; }   /* (crowd4 above) */
                                if ((ff12_ncdbg & 1) && kind <= 4) nc_sink += (uint32_t)fv_vis(ix, mat, wm, box, mats); }   /* (--ncdbg 1) */
                            else if (mc >= 0) vk = !(mc & 2);
                            else {
                                vk = vis_core(ix, kind >= 1 && kind <= 4 ? 0 : kind, mat, wm, mats, box, 0, 0);   /* (billboards: their own matrix, made above) */
                                if (ff12_nvis & 128) nc2_memo(ix, mat, wm, box, vk ? 0 : 2);
                            }
                            v |= (vk ? 1u : 3u) << (2 * k);
                            if (nv_cover) {                /* (host FF12_NVIS_COVER: the exact codes below) */
                                memcpy(nv_buf + 160 * k, nv_ptr((mats + 208u * mat) & ~15u, 64), 64);
                                memcpy(nv_buf + 160 * k + 64, nv_ptr(wm & ~15u, 64), 64);
                                memcpy(nv_buf + 160 * k + 128, nv_ptr(box & ~15u, 32), 32);
                            }
                            s1++;
                            if (k + 1 < s0) BE(0x002690a8u);
                        }
                        if (nv_cover) {
                            uint32_t x = ff12_vu0cull_vi01(nv_buf, (uint32_t)s0, 0, 0);
                            for (int32_t k = 0; k < s0; k++) {
                                const int ex = ((x >> (2 * k)) & 2) != 0, nk = ((v >> (2 * k)) & 2) == 0;
                                st_cov[ex ? 0 : 1][nk]++;
                                if (!ex && !nk && st_cov_bad++ < 20)
                                    LOG("NVIS cover f%llu: item %u drawn by the exact test, culled by the native visibility\n",
                                        (unsigned long long)hle_frame, (unsigned)(lp ? ((const uint16_t *)lp)[k] : 0));
                            }
                        }
                        NSUB(EEP_S_NC_PACK);
                        if (ncp_on) ncp_walk += ff12_mono_us() - tv0;   /* (--ncprof: the visibility part, "vis") */
                        list += 2u * (uint32_t)s0;
                        for (int32_t k = s0; k < 8; k++) v |= 3u << (2 * k);
                        p2cur ^= 1u; p2put[p2cur] = p2base[p2cur];    /* fn_0025d6a0 */
                        if (vis + 2 <= hle_ram_end && !(vis & 1)) { uint16_t v16 = (uint16_t)v; memcpy(c->ram + vis, &v16, 2); }
                        else SH(vis, v);
                        vis += 2;
                        ge->p1 = p2put[h]; ge->p2 = p2put[h] + 16u; p2put[h] += 32u;   /* fn_0025d6d0's closing pair */
                        if (!hle_in_intr) { uint32_t nm = done ? 12u : 11u; hle_stat_mmio += nm; hle_safe_points(c, 50, nm); }
                        done += s0;
                        s1 -= ((s1 < 0 ? s1 + 15 : s1) >> 4) << 4;
                        cnt = (int32_t)LW(s3 + 8);
                        if (!(done < cnt)) break;
                        BE(0x00269010u);
                        continue;
                    }
                    if (skip && (ff12_nvis & 8) && !(s3 == lastl && done + s0 >= cnt)) {   /* --nvis 8 (above) */
                        pnv = 1;
                        st_groups++;
                        st_nvis_groups++;
                        uint32_t h = P2 + 16 * LW(P2 + 32), t1 = LW(h + 4), q = 10u * (uint32_t)s0 + 2u;
                        SW(h + 4, t1 + 16 * q);
                        const int gx = spr_addr(t1) && spr_addr(t1 + 16 * q + 16);   /* (the compact log: the scratchpad) */
                        GLog *ge = gx ? gl_new() : NULL;
                        if (ge) { ge->t1 = t1; ge->s0 = (uint32_t)s0; }
                        else dl_val(c, t1, q | 0x10000000u, 0, 0x01000404u, ((5u * (uint32_t)s0) << 17) | 0x6c000008u);
                        uint32_t a3 = t1 + 16, known = 0, kc = 0;
                        const uint32_t mats = LW(obj + 344);
                        for (int32_t k = 0; k < s0; k++) {
                            uint32_t ix = LHU(list);
                            list += 2;
                            uint32_t item = items + 48u * ix, inst = insts + 96u * ix;
                            uint32_t mat = ix < SC_N && nr && nr[ix].hst == nv_cs ? nr[ix].hmat : LHU(item + 20), wm = 0, box = 0;
                            const int lazy = ge && (ff12_nvis & 16) && !nv_cover;   /* (--nvis 16: read at the flush) */
                            if (!lazy) { wm = LW(inst + 88); box = otab + ((LW(otab + ((uint32_t)LH(item) << 2) + 4) & 0xffffffu) << 4); }
                            int si = s1 < 24 ? s1 : 23;
                            uint32_t mw = 0;
                            if ((int32_t)slot[si] != (int32_t)mat) {   /* lh against lhu, as the original */
                                slot[si] = (int16_t)mat;
                                mw = mats + 208u * mat;
                                if (!ge) dl_copy(c, a3, mw, 4);
                            }
                            if (ge) { ge->mat[k] = mw; ge->wm[k] = wm; ge->box[k] = box; ge->ix[k] = (uint16_t)ix; }
                            else { dl_copy(c, a3 + 64, wm, 4); dl_copy(c, a3 + 128, box, 2); }
                            a3 += 160;
                            if ((ff12_nvis & 16) && !nv_cover) {   /* --nvis 16: no codes here (the env pass decides) */
                                s1++;
                                if (k + 1 < s0) BE(0x002690a8u);
                                continue;
                            }
                            const uint8_t *aq = nv_ptr((mats + 208u * mat) & ~15u, 64);
                            float P[3], H[9];
                            NSUB(EEP_S_NC_BOX);
                            NT0();
                            int sc_ok = LHU(item + 10) == 0 && sc_get(ix, wm, box, P, H);   /* (kinds 1-4: billboards) */
                            NT(0);
                            const ObbMat *om_m = sc_ok ? om_get(mat, aq) : NULL;
                            int s = om_m ? obb_test4(om_m, P, H) : sc_ok ? obb_test(aq, P, H) : -1;
                            NT(1);
                            if (ff12_nvisbench && om_m && (long long)hle_frame >= ff12_nvisbench) {   /* --nvisbench F (debug) */
                                ff12_nvisbench = 0;
                                volatile int sink = 0;
                                uint64_t t0 = ff12_mono_us();
                                for (int r = 0; r < 20000; r++) sink += obb_test4(om_m, P, H);
                                uint64_t t1 = ff12_mono_us();
                                for (int r = 0; r < 20000; r++) { float P2_[3], H2_[9]; sink += sc_get(ix, wm, box, P2_, H2_); }
                                uint64_t t2 = ff12_mono_us();
                                for (int r = 0; r < 20000; r++) sink += om_get(mat, aq) != NULL;
                                uint64_t t3 = ff12_mono_us();
                                for (int r = 0; r < 2000; r++) sink += (int)ff12_vu0cull_vi01(nv_buf, 1, 0, 0);
                                uint64_t t4 = ff12_mono_us();
                                LOG("NVISBENCH f%llu: obb_test4 %.3f us, sc_get %.3f us, om_get %.3f us, exact test (1 box) %.3f us (%d)\n",
                                    (unsigned long long)hle_frame, (t1 - t0) / 20000.0, (t2 - t1) / 20000.0, (t3 - t2) / 20000.0,
                                    (t4 - t3) / 2000.0, sink);
                            }
                            if (s >= 0) { known |= 1u << k; kc |= (uint32_t)s << (2 * k); st_sph[s ? 1 : 0]++; }
                            if (s < 0 || nv_chk || nv_cover) {
                                memcpy(nv_buf + 160 * k, aq, 64);
                                memcpy(nv_buf + 160 * k + 64, nv_ptr(wm & ~15u, 64), 64);
                                memcpy(nv_buf + 160 * k + 128, nv_ptr(box & ~15u, 32), 32);
                            }
                            NSUB(EEP_S_NC_PACK);
                            s1++;
                            if (k + 1 < s0) BE(0x002690a8u);
                        }
                        if (!ge) dl_val(c, a3, 0, (uint32_t)s0 | 0x04000000u, 0x14000000u, 0x10000000u);
                        { uint32_t hh = 1u - LW(P2 + 32); SW(P2 + 32, hh); SW(P2 + 16 * hh + 4, LW(P2 + 16 * hh)); }   /* fn_0025d6a0 */
                        NSUB(EEP_S_NC_BOX);
                        uint32_t full = (s0 >= 8 ? 0xFFu : (1u << s0) - 1u), v;
                        if (ff12_nvis & 16) {              /* --nvis 16: every listed item code 0 (the env pass's own
                                                              visibility: ff12_nvis_visible); unused slots 3 */
                            if (nv_cover) {                /* (host FF12_NVIS_COVER: every box the exact test draws is
                                                              one ff12_nvis_visible keeps) */
                                uint32_t x = ff12_vu0cull_vi01(nv_buf, (uint32_t)s0, 0, 0);
                                for (int32_t k = 0; k < s0; k++) {
                                    uint32_t ix = LHU(list - 2u * (uint32_t)(s0 - k)), item = items + 48u * ix, inst = insts + 96u * ix;
                                    uint32_t box = otab + ((LW(otab + ((uint32_t)LH(item) << 2) + 4) & 0xffffffu) << 4);
                                    int vk = ff12_nvis_visible(ix, item, inst, mats, box);
                                    st_cov[((x >> (2 * k)) & 2) ? 0 : 1][vk]++;
                                    if (!((x >> (2 * k)) & 2) && !vk && st_cov_bad++ < 20)
                                        LOG("NVIS cover f%llu: item %u drawn by the exact test, culled by the native visibility\n",
                                            (unsigned long long)hle_frame, ix);
                                }
                            }
                            v = 0;
                            for (int32_t k = s0; k < 8; k++) v |= 3u << (2 * k);
                            known = full;
                        } else if ((known & full) == full && !nv_chk) {   /* (all settled: no exact test call; unused slots 3) */
                            v = kc;
                            for (int32_t k = s0; k < 8; k++) v |= 3u << (2 * k);
                        } else { NT0(); v = ff12_vu0cull_vi01(nv_buf, (uint32_t)s0, known, kc); NT(2); }
                        for (int32_t k = 0; k < s0; k++)   /* (the exact test's verdicts on the unsettled boxes) */
                            if (!(known >> k & 1)) st_unset[(v >> (2 * k)) & 2 ? 1 : 0]++;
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
                            if (ge) ge->p1 = p; else dl_val(c, p, 0x10000000u, 0, 0, 0x10000000u);
                            p = LW(a0 + 4);
                            SW(a0 + 4, p + 16);
                            if (ge) ge->p2 = p; else dl_val(c, p, 0x70000000u, 0, 0, 0);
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
                    dl_flush(c); gl_flush(c);              /* (--nvis 8: the logged groups' scratchpad first) */
                    if (nc2g) {                            /* (--nvis 64: the groups' scratchpad, the P2 context) */
                        NSUB(EEP_S_NC_SEND);
                        gg_flush(c, items, insts, otab, LW(obj + 344));
                        SW(P2 + 32, p2cur); SW(P2 + 4, p2put[0]); SW(P2 + 20, p2put[1]);
                        nc2g = 0;
                        NSUB(EEP_S_NC_PACK);
                    }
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
        ncp_mark(3);
        if (nc2g) {                                /* (--nvis 64: no group on VU0 this call) */
            gg_flush(c, LW(obj + 300), LW(obj + 336), otab, LW(obj + 344));
            SW(P2 + 32, p2cur); SW(P2 + 4, p2put[0]); SW(P2 + 20, p2put[1]);
        }
    }
    ncp_mark(5);
    if (ncp_on && (ff12_nvis & 256) && ncp_calls[ncp_m] == 100) {   /* (--ncprof: the visibility benched warm, once a window) */
        const uint32_t mats = LW(obj + 344);
        uint64_t tb[6], tbs = 0, tvs = 0, tbe = 0;
        volatile uint32_t sink = 0;
        uint32_t nl = 0;
        tb[0] = ff12_mono_us();
        for (int r = 0; r < 1000; r++) sink += (uint32_t)ff12_mono_us();
        tb[1] = ff12_mono_us();
        for (int r = 0; r < 3; r++)
            for (int sl = 0; sl < 2; sl++)
                for (uint32_t k = 0; k < lr_n[sl] && lr_n[sl] != ~0u; k++) {
                    const LRec *q = &lr[sl][k];
                    if (q->kind <= 4) { sink += (uint32_t)fv_vis(q->ix, q->mat, q->wm, q->box, mats); if (!r) nl++; }
                }
        tb[2] = ff12_mono_us();
        for (int r = 0; r < 3; r++)                /* (the records alone: the lines touched, no test) */
            for (int sl = 0; sl < 2; sl++)
                for (uint32_t k = 0; k < lr_n[sl] && lr_n[sl] != ~0u; k++) {
                    const LRec *q = &lr[sl][k];
                    const uint32_t nd = (q->wm - sc_sig[3]) >> 6;
                    if (q->ix < fvb_cap && nd < SC_NODES) sink += fvb[q->ix].gen + sc_ns[nd].gen;
                }
        tb[3] = ff12_mono_us();
        {
            float P[3] = {1, 2, 3}, E[3] = {1, 1, 1};
            const FvMat *m = fv_mat(lr_n[0] && lr_n[0] != ~0u ? lr[0][0].mat : 0, mats);
            tb[4] = ff12_mono_us();
            if (m) for (int r = 0; r < 10000; r++) { P[0] += 0.001f; sink += (uint32_t)fv_test(m, P, E); }
            tb[5] = ff12_mono_us();
            if (m) for (int r = 0; r < 10000; r++) { P[0] += 0.001f; sink += (uint32_t)fv_test_s(m, P, E); }
            tbs = ff12_mono_us() - tb[5];
            { uint8_t hh = 0; const uint64_t t0 = ff12_mono_us(); for (int r = 0; r < 10000; r++) { P[0] += 0.001f; sink += (uint32_t)fv_test_e(m, P, E, &hh); } tbe = ff12_mono_us() - t0; }
            const int keep = ff12_fvs;
            ff12_fvs = 1;
            const uint64_t t0 = ff12_mono_us();
            for (int sl = 0; sl < 2; sl++)
                for (uint32_t k = 0; k < lr_n[sl] && lr_n[sl] != ~0u; k++) {
                    const LRec *q = &lr[sl][k];
                    if (q->kind <= 4) sink += (uint32_t)fv_vis(q->ix, q->mat, q->wm, q->box, mats);
                }
            tvs = ff12_mono_us() - t0;
            ff12_fvs = keep;
        }
        LOG("NCPROF bench f%llu: timer %.3f us a call; fv_vis warm %.3f us an item (%u items, 3 runs); the records alone %.3f us; fv_test alone %.3f us, scalar %.3f us, early %.3f us; fv_vis with the scalar form %.3f us (%u)\n",
            (unsigned long long)hle_frame, (tb[1] - tb[0]) / 1000.0, nl ? (tb[2] - tb[1]) / 3.0 / nl : 0.0, nl, nl ? (tb[3] - tb[2]) / 3.0 / nl : 0.0,
            (tb[5] - tb[4]) / 10000.0, tbs / 10000.0, tbe / 10000.0, nl ? (double)tvs / nl : 0.0, (unsigned)sink);
        ncp_last = ff12_mono_us();
    }
    if (prof) {                                    /* --nvisprof F with --nvis 64 (debug): device times of the parts */
        static uint64_t a_it, a_pk, a_b0, a_b1[3], a_b2, a_n, a_l, a_calls;
        uint64_t tp2 = ff12_mono_us();
        a_it += tp1 - tp0; a_pk += tp2 - tp1; a_n += (uint64_t)n; a_calls++;
        const uint32_t mats = LW(obj + 344);
        volatile uint32_t sink = 0;
        for (int b = 0; b < 5; b++) {
            uint64_t t0 = ff12_mono_us();
            uint32_t nl = 0;
            for (int ps = 0; ps < 2; ps++) {
                const uint32_t cnt = LW(obj + 360 + 16 * ps), la = LW(obj + 352 + 16 * ps);
                const uint8_t *lp = hptr(la, 2 * cnt);
                if (!lp) continue;
                for (uint32_t k = 0; k < cnt; k++) {
                    uint16_t ix; memcpy(&ix, lp + 2 * k, 2);
                    if (ix >= SC_N || nr[ix].hst != nv_cs) continue;
                    nl++;
                    const NvRec *r = &nr[ix];
                    if (b == 0) sink += r->hmat + r->hwm;
                    else if (b <= 3) sink += vis_core(ix, r->hkind >= 1 && r->hkind <= 4 ? 0 : r->hkind, r->hmat, r->hwm, mats, nc2ni_box(ix, obj), 0, 0);
                    else if (r->hmat < OM_N && om && om[r->hmat].call == om_call) sink += cl_judge(ix, r->hwm, 0, r->hmat, &om[r->hmat]);
                }
            }
            uint64_t dt = ff12_mono_us() - t0;
            if (b == 0) { a_b0 += dt; a_l += nl; } else if (b <= 3) a_b1[b - 1] += dt; else a_b2 += dt;
        }
        if (a_calls >= 60) {
            LOG("NCULL2PROF f%llu: %llu calls, %.0f items / %.0f listed a call; item loop %.3f us an item, groups %.3f us a listed item; "
                "bench a listed item: records %.3f us, visibility %.3f / %.3f / %.3f us (3 runs), cluster verdict only %.3f us (%u)\n",
                (unsigned long long)hle_frame, (unsigned long long)a_calls, (double)a_n / a_calls, (double)a_l / a_calls,
                (double)a_it / a_n, (double)a_pk / a_l, (double)a_b0 / a_l, (double)a_b1[0] / a_l, (double)a_b1[1] / a_l,
                (double)a_b1[2] / a_l, (double)a_b2 / a_l, (unsigned)sink);
            ff12_nvisprof = 0;
        }
    }
    dl_flush(c);
    gl_flush(c);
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
    ncp_end((uint32_t)(st_items - ncp_i0), (uint32_t)(st_listed - ncp_l0), (uint32_t)(st_groups - ncp_g0));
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
    if (b3k_bbfast > 0 || b3k_itemsel > 0 || b3k_sz > 0) {
#ifndef HLE_VITA
        const unsigned long long bbc = st_bb_chk, bbb = st_bb_bad;
#else
        const unsigned long long bbc = 0, bbb = 0;
#endif
        LOG("NCULL batch3-K: --bbfast %d (check: %llu compared, %llu MISMATCHES), --itemsel %d (lists made %llu, calls %llu, "
            "items skipped %llu, check: %llu MISMATCHES), --ncsz %d\n", b3k_bbfast, bbc, bbb, b3k_itemsel,
            (unsigned long long)st_is_made, (unsigned long long)st_is_calls, (unsigned long long)st_is_skip,
            (unsigned long long)st_is_bad, b3k_sz);
    }
    LOG("NCULL (--ncull %d): %llu native calls, %llu items, %llu listed, %llu VIF0 groups; depth transforms %llu "
        "(full %llu); checked %llu (perturbed %llu), mismatches %llu in %llu calls\n", ff12_ncull_on,
        (unsigned long long)st_calls, (unsigned long long)st_items, (unsigned long long)st_listed,
        (unsigned long long)st_groups, (unsigned long long)st_lazy, (unsigned long long)st_lazy_full,
        (unsigned long long)st_check, (unsigned long long)st_fuzz,
        (unsigned long long)st_bad, (unsigned long long)st_badcalls);
    { void ff12_ncull_anlean_report(void); ff12_ncull_anlean_report(); }
    if (ff12_xfdefer) LOG("NCULL --xfdefer %d: pending depth transforms kept across a native animated micro call %llu\n", ff12_xfdefer, (unsigned long long)st_xfdef);
    LOG("NCULL paths: dirty views %llu, fade steps %llu, range materials (type 3) %llu, animated instances %llu, "
        "LOD picks %llu, kinds 1-4 %llu %llu %llu %llu; box-test groups with VI01 computed here (not run on VU0) %llu (box codes from the cache %llu, computed %llu, of which not looked up: material changed %llu)\n",
        (unsigned long long)cv_dirty, (unsigned long long)cv_fade,
        (unsigned long long)cv_ty3, (unsigned long long)cv_anim, (unsigned long long)cv_lod,
        (unsigned long long)cv_kind[1], (unsigned long long)cv_kind[2], (unsigned long long)cv_kind[3],
        (unsigned long long)cv_kind[4], (unsigned long long)st_skipped,
        (unsigned long long)st_bc_hit, (unsigned long long)st_bc_miss, (unsigned long long)st_bc_skip);
    if (ff12_nvis)
        LOG("NVIS (--nvis %d): native groups %llu; sphere codes: outside %llu, inside %llu, left to the box test %llu; "
            "unsettled boxes drawn %llu, culled %llu; host ms: cache %.1f, box test %.1f, exact %.1f; world spheres cached %llu, made %llu, node changes %llu; scratchpad log %llu writes, %llu quadwords kept; "
            "checked %llu, wrong %llu; undecided by: w %llu, first plane straddled x- %llu x+ %llu y- %llu y+ %llu z- %llu z+ %llu\n", ff12_nvis, (unsigned long long)st_nvis_groups, (unsigned long long)st_sph[1],
            (unsigned long long)st_sph[0], (unsigned long long)st_sph[2], (unsigned long long)st_unset[0], (unsigned long long)st_unset[1],
#ifndef HLE_VITA
            nt_ns[0] / 1e6, nt_ns[1] / 1e6, nt_ns[2] / 1e6,
#else
            0.0, 0.0, 0.0,
#endif
            (unsigned long long)st_sc_hit,
            (unsigned long long)st_sc_miss, (unsigned long long)st_sc_node, (unsigned long long)st_dl_w, (unsigned long long)st_dl_q,
            (unsigned long long)st_sph_chk,
            (unsigned long long)st_sph_bad, (unsigned long long)st_sph_why[6], (unsigned long long)st_sph_why[0],
            (unsigned long long)st_sph_why[1], (unsigned long long)st_sph_why[2], (unsigned long long)st_sph_why[3],
            (unsigned long long)st_sph_why[4], (unsigned long long)st_sph_why[5]);
    if (ff12_nvis & 80)
        LOG("NVIS 16: native visibility kept %llu, culled %llu; cover: exact drawn & kept %llu, exact drawn & culled %llu "
            "(must be 0), exact culled & kept %llu, both culled %llu; lazy matrix reads %llu; items as listed %llu (changed since: %llu, must be 0); scratchpad log flushes ended early %llu; undecided by the exact code: kept %llu, culled %llu; clusters (32): %u, builds %llu, tests %llu, items out %llu, in %llu, own test %llu (not in one %llu, changed %llu)\n", (unsigned long long)st_vis[0], (unsigned long long)st_vis[1],
            (unsigned long long)st_cov[1][1], (unsigned long long)st_cov[1][0], (unsigned long long)st_cov[0][1],
            (unsigned long long)st_cov[0][0], (unsigned long long)st_gl_lazy, (unsigned long long)st_h_use, (unsigned long long)st_h_bad, (unsigned long long)st_gl_early, (unsigned long long)st_vis_ex[0], (unsigned long long)st_vis_ex[1], clu_n, (unsigned long long)st_cl_build,
            (unsigned long long)st_cl_test, (unsigned long long)st_cl_item[0], (unsigned long long)st_cl_item[1], (unsigned long long)st_cl_item[2], (unsigned long long)st_cl_none, (unsigned long long)st_cl_stale);
    if (ff12_fvpar) {
        LOG("FVPAR (--fvpar %d): jobs %llu, verdicts from the parallel pass %llu, left to fv_vis %llu, differing (check) %llu "
            "(must be 0); chunks on the helper %llu\n", ff12_fvpar, (unsigned long long)st_fvp_jobs, (unsigned long long)st_fvp_par,
            (unsigned long long)st_fvp_def, (unsigned long long)st_fvp_bad, (unsigned long long)st_fvp_help);
        ff12_hp_report();
    }
    if (ff12_nvis & 64)
        LOG("NCULL2 (--nvis 64): item snapshots made %llu (records changed %llu, calls %llu); depth w memo hits %llu, made %llu; "
            "groups by geometry %llu, replayed %llu (ended early %llu)\n", (unsigned long long)st_ni_build,
            (unsigned long long)st_ni_chg, (unsigned long long)st_ni_calls, (unsigned long long)st_nw_hit,
            (unsigned long long)st_nw_miss, (unsigned long long)st_gg_groups, (unsigned long long)st_gg_visited,
            (unsigned long long)st_gg_early);
    if (b5_ngrp)
        LOG("NCULL2 --ngrp %d: node entries compared in the rotating slice %llu (changed %llu); listed items whose kept group differed from the guest's %llu (must be 0)\n",
            b5_ngrp, (unsigned long long)st_ng_chk, (unsigned long long)st_ng_chg, (unsigned long long)st_ng_bad);
    if (ff12_nvis & 512)
        LOG("NCULL 512 (crowd4 shadows): instance tables read %llu, changed outside the cull %llu\n",
            (unsigned long long)st_ish_sync, (unsigned long long)st_ish_bad);
    if (ff12_nvis & 256)
#ifndef HLE_VITA
        { extern uint64_t ff12_nc_unc[6]; LOG("NC NVIS 256 not cacheable by reason: item index %llu, own matrix %llu, node index %llu, no box %llu, other %llu, table %llu\n",
            (unsigned long long)ff12_nc_unc[0], (unsigned long long)ff12_nc_unc[1], (unsigned long long)ff12_nc_unc[2], (unsigned long long)ff12_nc_unc[3], (unsigned long long)ff12_nc_unc[4], (unsigned long long)ff12_nc_unc[5]); }
#endif
        LOG("NVIS 256 (crowd4 flat): out %llu, in %llu, precise path %llu; boxes made %llu, not cacheable %llu\n",
            (unsigned long long)st_fv[0], (unsigned long long)st_fv[1], (unsigned long long)st_fv[2],
            (unsigned long long)st_fv[3], (unsigned long long)st_fv[4]);
    if (ff12_nvis & 64)
        LOG("NCULL2 clusters: walks %llu (one per side key a call); box-code memo (128) hits %llu, misses %llu\n",
            (unsigned long long)st_cl_walks, (unsigned long long)st_bm_hit, (unsigned long long)st_bm_miss);
#ifndef HLE_VITA
    if (ic_n) {
        static const char *nm[] = {"set-up", "items", "transforms", "LOD", "billboards", "animated", "packets",
                                   "box codes", "sends", "last group"};
        char b[600];
        int m = 0;
        for (int k = EEP_S_NC_SETUP; k < EEP_S_NE_BEGIN; k++)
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
