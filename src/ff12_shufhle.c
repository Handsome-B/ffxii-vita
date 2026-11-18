/* ff12_shufhle.c - --shufhle N: the light masks' channel-shuffle sweep kicked natively.

   What the game does (K, disassembly of fn_0037fa98 <- fn_00380710, EFFECTS_CENSUS E1b, SHADOWS.md section 3): per
   light mask, after its blur, fn_0037fa98 sweeps the mask with CT16 8 x 8 self-copies, one per block ((size / 8)^2: 64
   for the 64 x 64 mask, 1024 for the bridge's 256 x 256 one). Per copy it waits for D8 idle, builds the 128-byte chunk
   with fn_0036cad8 into the packet context 0x004a7ba0's current scratchpad buffer (a CNT tag, QWC 7, with FLUSH +
   DIRECT 7 as its VIF codes, then the GIF tag and the six A+D quadwords of BITBLTBUF / TRXPOS / TRXREG / TRXDIR 2) and
   kicks it with fn_0025d518 (hooked: ff12_c_kick): the buffer swap, then fn_00266b78 - D8_CHCR polled, D8_SADR /
   D8_QWC written, fn_00266c98's MFIFO room check (D8_QWC, D8_MADR, D1_TADR read), D8_CHCR = STR. The core's DMA model
   then copies the chunk from the scratchpad into the VIF1 MFIFO ring at D8_MADR and lets the stalled VIF1 drain walk
   it: the CNT tag (its VIF codes, TTE) and the 7 DIRECT quadwords go to hle_pack_gfx. On the game thread every copy
   costs the translated kick functions, eight MMIO slow paths and the DMA model (device eeprof, golden 2 bridge:
   fn_00266b78 17.7 ms and fn_0037fa98 15.0 ms a frame).

   --shufhle 1 (host FF12_SHUFHLE=1; default 0): ff12_c_kick takes such a kick itself (the chunk is 8 quadwords, its
   first a CNT tag of QWC 7 without IRQ and with FLUSH + DIRECT 7, its last none of the REF ids fn_00266b78 closes; D8
   idle in normal mode, D_CTRL MFIFO into VIF1 with no stall control from D8, the ring in RAM, the VIF1 drain stalled on
   an empty MFIFO - D1_CHCR STR and TTE set, D1_TADR = D8_MADR, its tag bits CNT's) and makes the same effects in the
   same order without the translated code or the DMA model:
   - fn_0025d518: the context's buffer index swapped, the stack words fn_0025d518 / fn_00266b78 store (dead stack, kept
     anyway), the new buffer's put pointer reset; v0 / v1 / a0-a3 / t0 as the original leaves them;
   - the eight register accesses: counted and charged as the core's MMIO path does (hle_stat_mmio, a safe point of 50
     cycles - before a read, after a write: the same virtual time and interrupt delivery points), the written values
     in the register file (D8_SADR, D8_QWC, D8_CHCR) as the writes and the model leave them;
   - the DMA: the 8 quadwords from the scratchpad into the ring at D8_MADR (wrapping as the ring does), D8_MADR /
     D8_SADR / D8_QWC / D8_CHCR as the model leaves them, D8's completion (hle_dmac_raise: D_STAT, the next back-edge's
     safe point), the drain's walk of the one CNT tag: hle_pack_gfx(1, the tag quadword) and (1, its 7 quadwords - two
     calls where they wrap the ring), D1_TADR / D1_MADR / D1_CHCR as the stalled walk leaves them.
   No back-edge in these functions (their polls exit at once: every DMA ends inside its kick). Anything else - another
   chunk, an unexpected register state - goes to the original. Not the same: the core's profiling counts (memtrap
   classes, DMA kicks / quadwords, its zones). The renderer boundary sees the same calls in the same order.
   Host checks: FF12_SHUFHLE_RAMHASH=<frame>,... logs a hash of guest RAM, the scratchpad, D8 / D1 / D_STAT and the
   virtual time at those vblanks (compare --shufhle 0 and 1: equal but for the RTC words sceCdReadClock leaves in RAM;
   FF12_SHUFHLE_RAMDUMP=<dir> writes the RAM there to find a difference); FF12_ICOUNT windows count the sweep kicks'
   game-thread instructions both ways, and the native kick's parts.
   What it saves is small (host, golden 3 f2700: 8497 -> 8082 instructions a sweep kick): the kick's cost is the core's
   safe points (7 a kick, ~500 host instructions each - pending_work's 64-entry alarm-table consistency loop runs on
   every one, the Vita too) and the MMIO slow path of its register accesses, which an exact replacement must keep: a
   safe point may deliver an interrupt, and the pack cannot know whether one is due (the core's next_due and pending
   alarm count are static). The translated kick functions and the DMA model's generic path were the smaller part.
   --shufhle 2 (needs the core's hle_safe_points, PS2RC-vita branch safept): after a kick fn_0037fa98's loop made
   (ra 0x0037ffd0), the rest of its sweep is made here (sweep_rest): per copy the loop's branches and back-edges
   (RC_BACKEDGE_AT, as the translated code), the D8 poll, the argument words, fn_0036cad8's chunk and registers (checked
   against the real one on the first sweeps), the put pointer and the kick. While the copy's safe points are quiet
   (hle_safe_points_quiet: no event due, nothing deliverable, no limit acting) they go at once and the DMA registers are
   kept here, written back before any safe point that may act, before a kick left to the original and at the loop's
   end (nothing else reads them: no guest code runs at a quiet safe point). The loop's last test, its store and the
   epilogue stay the translated code's. Host (golden 2 f12000): fn_00380710 12.8 -> 7.9 M instructions a call, the game
   thread 15.97 -> 13.57 M a vblank (with the core change; 19.17 before it). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ff12_defaults.h"
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_icount.h"
#include "ff12_loudfb.h"

int ff12_shufhle = -1;
int ff12_shufhle_on(void)
{
    if (ff12_shufhle < 0) { const char *e = getenv("FF12_SHUFHLE"); ff12_shufhle = e ? atoi(e) : FF12_DEF_SHUFHLE; }
    return ff12_shufhle > 0;
}
static uint64_t st_kick, st_nat, st_ref[8], st_dev, st_batch, st_m2[4];   /* kicks seen, taken; refused by reason; deviations after the fact */
FF12_FB(r1, "shufhle: refused (not MFIFO)", st_ref[1])
FF12_FB(r2, "shufhle: refused (stall control)", st_ref[2])
FF12_FB(r3, "shufhle: refused (D8 busy)", st_ref[3])
FF12_FB(r4, "shufhle: refused (drain)", st_ref[4])
FF12_FB(r5, "shufhle: refused (ring not empty)", st_ref[5])
FF12_FB(r6, "shufhle: refused (ring)", st_ref[6])
FF12_FB(m2, "shufhle 2: sweep refused", st_m2[0])
#ifndef HLE_VITA
static uint64_t ic_nat, n_nat, ic_orig, n_orig;   /* FF12_ICOUNT: instructions of the taken kicks / of sweep kicks left
                                                      to the original (--shufhle 0) */
/* (the VIF1 / GS work counted inside - the Vita's other threads - and the counter reads around it, taken out) */
static inline uint64_t ic_in(void) { return ff12_ic_all + (ff12_ic_n_all + ff12_ic_n_pg) * ff12_ic_pair; }
#endif

#define CTX 0x004a7ba0u                            /* the packet context: {start, put, -, -} x 2, +32 the index */
#define D8_CHCR 0x1000d000u
#define D8_MADR 0x1000d010u
#define D8_QWC 0x1000d020u
#define D8_SADR 0x1000d080u
#define D1_CHCR 0x10009000u
#define D1_MADR 0x10009010u
#define D1_TADR 0x10009030u
#define D_CTRL 0x1000e000u
#define D_RBSR 0x1000e040u
#define D_RBOR 0x1000e050u

static inline uint32_t reg(uint32_t a) { return (uint32_t)hle_mem_read(NULL, a, 4); }        /* (no safe point) */
static inline void reg_set_(uint32_t a, uint32_t v) { hle_mem_write(NULL, a, 4, v); }           /* (no STR here) */
#define reg_set(a, v) PT(pt_reg, reg_set_(a, v))
#ifndef HLE_VITA
static uint64_t pt_sp, pt_gfx, pt_reg, pt_on;      /* (FF12_ICOUNT: the native kick's parts) */
#define PT(acc, x) do { if (pt_on) { uint64_t t_ = ff12_ic_read(), g_ = ic_in(); x; acc += ff12_ic_read() - t_ - ff12_ic_pair - (ic_in() - g_); } else { x; } } while (0)
#else
#define PT(acc, x) do { x; } while (0)
#endif
static inline void mmio_(R5900Ctx *c) { hle_stat_mmio++; if (!hle_in_intr) hle_safe_point(c, 50); }
#define mmio(c) PT(pt_sp, mmio_(c))
static inline void setr(R5900Ctx *c, int n, uint64_t v) { c->r[n].d[0] = v; }
static inline uint64_t sx(uint32_t v) { return (uint64_t)(int64_t)(int32_t)v; }
static inline uint8_t *spr_q(uint32_t a) { return hle_spr + (a & 0x3FF0u); }
static inline uint32_t ring(uint32_t a, uint32_t rbsr, uint32_t rbor) { return (a & rbsr) | rbor; }

/* a sweep kick's chunk: 1 if the kick at the context's current buffer is one (no state changed) */
static int sweep_chunk(uint32_t *start_out)
{
    uint32_t idx = gw(CTX + 32), e = CTX + 16u * (idx & 1u);
    if (idx > 1) return 0;
    uint32_t start = gw(e), put = gw(e + 4);
    if (put - start != 128u) return 0;
    uint64_t lo, hi, last;
    memcpy(&lo, spr_q(start), 8); memcpy(&hi, spr_q(start) + 8, 8);
    if (lo != 0x10000007ull || hi != 0x5000000711000000ull) return 0;   /* CNT QWC 7 (no IRQ, no address); FLUSH, DIRECT 7 */
    memcpy(&last, spr_q(start + 112), 8);
    if (((uint32_t)last & 0x70000000u) == 0x30000000u) return 0;          /* (fn_00266b78 would close it) */
    *start_out = start;
    return 1;
}

/* the registers a native kick needs, read without safe points; 0 (counted by reason) if it cannot be made here */
static int kick_regs(uint32_t *madr0, uint32_t *d1c, uint32_t *tadr0, uint32_t *rbsr, uint32_t *rbor)
{
    uint32_t ctrl = reg(D_CTRL), d8c = reg(D8_CHCR);
    *madr0 = reg(D8_MADR); *d1c = reg(D1_CHCR); *tadr0 = reg(D1_TADR); *rbsr = reg(D_RBSR); *rbor = reg(D_RBOR);
    int why = 0;
    if (((ctrl >> 2) & 3) != 2) why = 1;                           /* MFIFO into VIF1 */
    else if (((ctrl >> 4) & 3) == 2) why = 2;                      /* stall control from fromSPR */
    else if (d8c & 0x100) why = 3;                                 /* D8 busy */
    else if ((*d1c & 0x140) != 0x140 || (*d1c & 0xFFFF0000u) != 0x10000000u || ((*d1c >> 2) & 3) == 0) why = 4;   /* drain */
    else if (*tadr0 != *madr0 || ring(*madr0, *rbsr, *rbor) != *madr0) why = 5;   /* the ring empty, MADR inside it */
    else if ((*rbor | (*rbsr + 16u)) >= hle_ram_end || (*rbor & 0xF000000Fu) || (*rbor & *rbsr)) why = 6;   /* a RAM ring */
    if (why) { st_ref[why]++; return 0; }
    { static int once; if (!once++) LOG("SHUFHLE: MFIFO ring RBOR %08x RBSR %08x (%u bytes), MADR %08x\n", *rbor, *rbsr, *rbsr + 16u, *madr0); }
    return 1;
}

/* the kick of the sweep chunk at start (fn_0025d518 at its entry); 1 made. pre: safe points owed before it (the sweep
   loop's D8 poll, --shufhle 2's native loop) that may go with its first six; batch (--shufhle 2): those six (and pre)
   at once when nothing can act at any of them (hle_safe_points_quiet: then the order of the register writes between
   them is unobservable), else one by one as before */
static int kick_native(R5900Ctx *c, uint32_t start, int pre, int batch)
{
    uint32_t madr0, d1c, rbsr, rbor, tadr0;
    if (!kick_regs(&madr0, &d1c, &tadr0, &rbsr, &rbor)) return 0;
#ifndef HLE_VITA
    uint64_t i0 = (ff12_ic_on && ff12_ic_state()) ? ff12_ic_read() : 0, g0 = ic_in();
    static int parts = -1;                         /* (FF12_SHUFHLE_PARTS=1: the parts counted too - their reads cost) */
    if (parts < 0) parts = getenv("FF12_SHUFHLE_PARTS") != NULL;
    pt_on = i0 != 0 && parts;
#endif
    st_nat++;
    const uint32_t sp = (uint32_t)c->r[29].d[0], ctx_idx = gw(CTX + 32), ni = 1u - ctx_idx;
    const uint32_t enew = CTX + 16u * ni, sadr0 = start & 0x3FF0u;
    /* fn_0025d518: its frame (s0, ra), the index swapped */
    rtx_sd(c, sp - 16, c->r[16].d[0]);
    rtx_sd(c, sp - 8, c->r[31].d[0]);
    sw_(CTX + 32, ni);
    /* fn_00266b78: its frame (ra), the poll, SADR, QWC; fn_00266c98: D8_QWC, D8_MADR, D1_TADR read */
    rtx_sd(c, sp - 32, 0x0025d560ull);
    if (batch && !hle_in_intr && hle_safe_points_quiet(50, (uint32_t)(6 + pre))) {
        reg_set(D8_SADR, sadr0);
        reg_set(D8_QWC, 8);
        hle_stat_mmio += 6;
        PT(pt_sp, hle_safe_points(c, 50, (uint32_t)(6 + pre)));
        st_batch++;
    } else {
        for (int k = 0; k < pre; k++) if (!hle_in_intr) hle_safe_point(c, 50);
        mmio(c);                                                   /* D8_CHCR read (STR clear) */
        reg_set(D8_SADR, sadr0); mmio(c);
        reg_set(D8_QWC, 8); mmio(c);
        uint64_t mm0 = hle_stat_mmio;
        mmio(c); mmio(c); mmio(c);
        if (hle_stat_mmio != mm0 + 3) {   /* (a handler at those safe points touched the registers: what the check reads?) */
            uint32_t m = reg(D8_MADR), t = reg(D1_TADR), q = reg(D8_QWC);
            if (m != madr0 || t != tadr0 || q != 8u || (reg(D8_CHCR) & 0x100) || reg(D1_CHCR) != d1c) st_dev++;
        }
    }
    /* D8_CHCR = STR: the model's normal-mode fromSPR into the MFIFO ring, D8's completion, the drain's walk */
    hle_stat_mmio++;
    for (uint32_t i = 0; i < 8; i++) {             /* (hle_ram_wrote: a pack's write watch, --texgen; hle_ram_writing: --dmaimg waits) */
        uint8_t *q_ = hle_ram + (ring(madr0 + 16 * i, rbsr, rbor) & 0x1FFFFFF0u);
        hle_ram_writing(q_, 16);
        memcpy(q_, spr_q(sadr0 + 16 * i), 16);
        hle_ram_wrote(q_, 16);
    }
    uint32_t madr1 = madr0 + 128u;
    reg_set(D8_CHCR, 0);
    reg_set(D8_QWC, 0);
    reg_set(D8_SADR, sadr0 + 128u);
    reg_set(D8_MADR, ring(madr1, rbsr, rbor));
    hle_dmac_raise(8);
    uint32_t tag_at = ring(tadr0, rbsr, rbor), dmadr = tag_at + 128u;
    if (hle_pack_gfx) {
        PT(pt_gfx, hle_pack_gfx(1, hle_ram + tag_at, NULL, 0));   /* (TTE: the tag quadword) */
        uint32_t a = tag_at + 16u, n = 7, end = rbor + rbsr + 16u;
        while (n) {
            a = ring(a, rbsr, rbor);
            uint32_t k = n;
            if (a + 16u * k > end) k = (end - a) / 16u;
            if (!k) k = 1;
            PT(pt_gfx, hle_pack_gfx(1, NULL, hle_ram + a, k));
            a += 16u * k;
            n -= k;
        }
    }
    reg_set(D1_TADR, ring(dmadr, rbsr, rbor));
    reg_set(D1_MADR, dmadr);
    PT(pt_sp, if (!hle_in_intr) hle_safe_point(c, 50));          /* (after the write) */
    /* fn_0025d518's end: the new buffer's put pointer = its start; v0 = the new buffer */
    uint32_t snew = gw(enew);
    sw_(enew + 4, snew);
    setr(c, 2, sx(enew));
    setr(c, 3, sx(snew));
    setr(c, 4, sx(tadr0));                                         /* (fn_00266c98's reads and result) */
    setr(c, 5, 128);
    setr(c, 6, sx(madr0));
    setr(c, 7, 1);
    setr(c, 8, 0);
#ifndef HLE_VITA
    if (i0) { ic_nat += ff12_ic_read() - i0 - ff12_ic_pair - (ic_in() - g0); n_nat++; }
#endif
    return 1;
}

/* fn_0036cad8 (the sweep chunk's builder: a0 the buffer, a1 the 12 argument words): its 8 quadwords (q[2k], q[2k+1] =
   low, high) from the words, and the registers it leaves that the kick does not set again (t1-t8) */
static void chunk_of(const uint32_t *w, uint64_t *q)
{
    q[0] = 0x10000007ull; q[1] = 0x5000000711000000ull;            /* CNT QWC 7; FLUSH, DIRECT 7 */
    q[2] = 0x1000000000008006ull; q[3] = 0xE;                       /* GIF tag: NLOOP 6, EOP, A+D */
    q[4] = 0; q[5] = 0x3F;                                          /* TEXFLUSH */
    q[6] = (uint64_t)w[0] | (uint64_t)w[1] << 16 | (uint64_t)w[2] << 24 | (uint64_t)w[5] << 32 | (uint64_t)w[6] << 48 |
           (uint64_t)w[7] << 56;
    q[7] = 0x50;                                                    /* BITBLTBUF */
    q[8] = (uint64_t)w[3] | (uint64_t)w[4] << 16 | (uint64_t)w[8] << 32 | (uint64_t)w[9] << 48;
    q[9] = 0x51;                                                    /* TRXPOS */
    q[10] = (uint64_t)w[10] | (uint64_t)w[11] << 32; q[11] = 0x52;  /* TRXREG */
    q[12] = 2; q[13] = 0x53;                                        /* TRXDIR 2 */
    q[14] = 0; q[15] = 0x3F;                                        /* TEXFLUSH */
}
static void chunk_regs(R5900Ctx *c, const uint32_t *w, uint32_t a0)
{
    setr(c, 9, (uint64_t)w[5] << 32 | (uint64_t)w[2] << 24);
    setr(c, 10, (uint64_t)w[7] << 56);
    setr(c, 11, 81); setr(c, 12, 82); setr(c, 13, 63); setr(c, 14, 2); setr(c, 15, 83);
    setr(c, 24, sx(a0 + 112u));
}
static int m2_bad;                                 /* --shufhle 2 refused for good: its chunk check failed */

/* --shufhle 2: the rest of fn_0037fa98's sweep loop (after a kick it called, ra 0x0037ffd0) made here: per copy the
   loop's branches and back-edges (RC_BACKEDGE_AT as the translated code: virtual time and the safe points the D8
   completion's back-edge brings), the D8 poll's safe point, the 12 argument words on its stack, fn_0036cad8's chunk
   and registers, the put pointer, the native kick. It stops before the loop's last test, so the translated code
   makes that test, its store and the epilogue as before; and it stops early (the translated loop goes on) on
   anything unexpected. The first call checks fn_0036cad8's real chunk against chunk_of (a mismatch turns mode 2 off) */
/* --shufrec 1 (vu1fx 2026-10-31; host FF12_SHUFREC; default 0; with --shufhle 2): the copies of the native loop's quiet
   kicks (their registers kept here) are handed to the VIF1 side as ONE data call a run - a quadword of VIF codes (the
   chunk's FLUSH, then DIRECT 7 x n) and the n copy packets (7 quadwords each, as the ring holds them) - instead of two
   hle_pack_gfx calls a copy (the CNT tag, then its 7 quadwords). Guest state is made as before (the ring's words, the DMA
   registers, the safe points); only the VIF1 side's items change: one record, one VIF parse, one intake walk and one
   GS-side record for up to SR_MAX copies (the GS side takes each 7-quadword copy packet of a DIRECT by its --shufsweep
   fast path, ff12_gs.c shs_packet). Golden 5 f15600: ~1340 copies a vblank (the ground shadow's 1024 + ~5 light
   masks' 64), each ~2 items, 2 VIF codes, an intake scan and a DIRECT hand-off on the device's VIF1 thread. The run is
   handed on before anything else could reach the VIF1 side: a safe point that may act, a kick left to the slow path or
   the original, the sweep's end. */
int ff12_shufrec = -1;
static int sr_on(void)
{
    if (ff12_shufrec < 0) {
        const char *e = getenv("FF12_SHUFREC");
        ff12_shufrec = e ? atoi(e) : FF12_DEF_SHUFREC;
        if (ff12_shufrec > 0) LOG("SHUFREC: --shufrec %d: the light-mask sweeps' copies to the VIF1 side as one DIRECT a run\n", ff12_shufrec);
    }
    return ff12_shufrec > 0;
}
/* --sweepfast N (shadow2; default 4, exact; 0 as before). The native sweep loop
   was the game thread's biggest function in golden 5's fights (6.6 ms a presented frame, ~4.5 us a copy on the device:
   memory reads more than work). 1: its quiet kicks write the ring's 8 quadwords from the chunk it just made (the
   scratchpad's copy, the same bytes) in one piece where they do not wrap, and --shufrec's copy packet from it too (not
   read back from the ring): 3.2-3.5 us a copy. 3: and up to 64 quiet copies in a batch (below, sweep_rest): 1.74 us.
   4: and the run to the VIF1 side compact (R_SWEEP1): 1.33 us. (2, a PLDW prefetch of the next ring slot, was slower:
   3.82 us; gone.) Host: guest RAM, scratchpad, vtime, DMA registers hashed equal at 6 vblanks of golden 5, frames and
   GS memory identical, HLE_SAFEPTS_CHECK clean. --sweepdbg 1 (debug): the loop's time a copy (SHUFHLE lines; 2: by part,
   1 copy in 8 - the clock reads dominate on the Vita) */
int ff12_sweepfast = FF12_DEF_SWEEPFAST, ff12_sweepdbg;
static uint64_t sd_us, sd_copies, sd_calls, sd_part[6], sd_pn, sb_st[3];   /* (sb_st: --sweepfast 3's batches, copies) */
#define SR_MAX 256
static uint32_t sr_buf[4 + 28 * SR_MAX] __attribute__((aligned(16)));
static uint32_t sr_n, sr_flush_w2;
/* --sweepfast 4: the run kept compact - its first packet and each copy's BITBLTBUF and TRXPOS words (the copies differ in
   nothing else: every chunk is chunk_of of the same words but SBP = DBP) - and handed to the VIF1 side as one
   R_SWEEP1 record (vita/ff12_gfxq.c ff12_gfxq_sweep1, which makes the same data there); elsewhere (no graphics
   thread) the packets are made again here, the same bytes hle_pack_gfx got before */
static void sr_flush(void);
static int sr_cm;                                  /* the run is compact */
static uint8_t sr_tm[112] __attribute__((aligned(16)));
static uint64_t sr_pr[2 * SR_MAX];
int ff12_gfxq_sweep1(const uint8_t *codes, const uint8_t *tmpl, const uint64_t *pr, uint32_t n) __attribute__((weak));
static inline void sr_add(const uint64_t *pk)      /* a copy packet (7 quadwords) to the run */
{
    if (sr_cm) {
        if (!sr_n) memcpy(sr_tm, pk, 112);
        sr_pr[2 * sr_n] = pk[4]; sr_pr[2 * sr_n + 1] = pk[6];
    } else memcpy(sr_buf + 4 + 28 * sr_n, pk, 112);
    if (++sr_n == SR_MAX) sr_flush();
}
static uint64_t sr_st[2];                          /* runs handed on, copies in them */
static void sr_flush(void)
{
    if (!sr_n) return;
    sr_buf[0] = 0; sr_buf[1] = 0;                  /* (NOP NOP, the chunk's flush code, DIRECT 7 n) */
    sr_buf[2] = sr_flush_w2;
    sr_buf[3] = 0x50000000u | (7u * sr_n);
    if (sr_cm) {
        if (ff12_gfxq_sweep1 && ff12_gfxq_sweep1((const uint8_t *)sr_buf, sr_tm, sr_pr, sr_n)) {
            sr_st[0]++; sr_st[1] += sr_n; sb_st[2]++;
            sr_n = 0;
            return;
        }
        for (uint32_t i = 0; i < sr_n; i++) {      /* (the packets made here: the same bytes) */
            uint32_t *o = sr_buf + 4 + 28 * i;
            memcpy(o, sr_tm, 112);
            memcpy(o + 8, &sr_pr[2 * i], 8); memcpy(o + 12, &sr_pr[2 * i + 1], 8);
        }
    }
    if (hle_pack_gfx) hle_pack_gfx(1, NULL, (const uint8_t *)sr_buf, 1 + 7 * sr_n);
    sr_st[0]++;
    sr_st[1] += sr_n;
    sr_n = 0;
}
static void sweep_rest(R5900Ctx *c, void (*guest)(R5900Ctx *))
{
    const uint32_t sp = (uint32_t)c->r[29].d[0], s8 = (uint32_t)c->r[30].d[0];
    if (m2_bad || (uint32_t)c->r[23].d[0] != CTX || (uint32_t)c->r[20].d[0] != D8_CHCR || c->r[18].d[0] != 8 ||
        c->r[21].d[0] != 2 || c->r[22].d[0] != 1 || !s8 || (s8 & 7) || s8 > 4096 || (uint32_t)c->r[19].d[0] > s8) {
        static int lim = 4;
        if (lim > 0 && !m2_bad) {
            lim--;
            LOG("SHUFHLE --shufhle 2: loop state not as expected: s2 %llx s3 %llx s4 %llx s5 %llx s6 %llx s7 %llx s8 %llx\n",
                (unsigned long long)c->r[18].d[0], (unsigned long long)c->r[19].d[0], (unsigned long long)c->r[20].d[0],
                (unsigned long long)c->r[21].d[0], (unsigned long long)c->r[22].d[0], (unsigned long long)c->r[23].d[0],
                (unsigned long long)c->r[30].d[0]);
        }
        st_m2[0]++;
        return;
    }
    {   /* (the chunk just kicked, still in its buffer, against chunk_of of the words on the stack) */
        static int checked;
        if (checked < 64) {
            uint32_t w[12], idx = 1u - gw(CTX + 32), start = gw(CTX + 16u * idx);
            uint64_t q[16];
            for (int i = 0; i < 12; i++) w[i] = gw(sp + 4u * (uint32_t)i);
            chunk_of(w, q);
            if (memcmp(q, spr_q(start), 128)) {
                m2_bad = 1;
                LOG("SHUFHLE --shufhle 2: fn_0036cad8's chunk differs from its model: mode 2 off\n");
                return;
            }
            checked++;
        }
    }
    st_m2[1]++;
    /* the DMA registers while the loop's safe points are quiet: kept here, written when anything could read them (a
       safe point that may act, the loop's end, a kick left to the original) - nothing reads them in between: no
       guest code runs at a quiet safe point, and only kicks touch them */
    struct { int on; uint32_t madr, sadr, d1madr, rbsr, rbor; } dr = {0, 0, 0, 0, 0, 0};
#define DR_FLUSH() do { if (dr.on) { reg_set_(D8_SADR, dr.sadr); reg_set_(D8_MADR, dr.madr); reg_set_(D1_TADR, dr.madr); \
                                    reg_set_(D1_MADR, dr.d1madr); dr.on = 0; } } while (0)
    const int sp_ram = sp >= 64u && sp + 128u < hle_ram_end;
    int sr = sr_on() && hle_pack_gfx;              /* --shufrec */
    const int sfast = ff12_sweepfast;              /* --sweepfast */
    sr_flush();                                    /* (an earlier sweep's run: none is left over) */
    sr_cm = sfast >= 4;
    extern uint64_t ff12_mono_us(void);   /* (pack_main.c; was the pacing clock) */
    uint64_t T_[8];
    int tk = 0;                                    /* (--sweepdbg 2: this copy's parts timed; 1 copy in 8) */
#define TS(i) do { if (tk) T_[i] = ff12_mono_us(); } while (0)
    for (;;) {
        if (tk) { for (int i_ = 0; i_ < 6; i_++) sd_part[i_] += T_[i_ + 1] - T_[i_]; sd_pn++; }
        tk = (ff12_sweepdbg & 2) && !(st_m2[2] & 7);
        /* --sweepfast 3: up to 64 quiet copies in one go. Every copy's guest effects as the per-copy path below makes
           them where they last (the ring's 8 quadwords, the put pointers and the buffer index, the outer counter, the
           copy packet for the run); what the next copy overwrites only once, for the last copy (the stack's words and
           frame, the scratchpad chunks, the registers); the DMA registers kept as before. Time and safe points as the
           per-copy path's: its first back-edge for real (the slow path the last D8 completion asked for), the others'
           slow paths (one 8-cycle safe point each: the completion before each made it one), the poll's and the kick's
           eight 50-cycle ones, all quiet over the batch (hle_safe_points_quiet), then the last completion (D_STAT, the
           next back-edge slow) - the same virtual time, interrupt state and limit counts at the batch's end */
        if (sfast >= 3 && dr.on && sr && sp_ram && !hle_in_intr && !(hle_dmac_stat & (1u << 24)) &&
            hle_backedge_count == RC_BACKEDGE_PERIOD - 1 && hle_safe_points_quiet(8u * 1024u + 50u * 8u, 1)) {
            const uint32_t st0 = gw(CTX), st1 = gw(CTX + 16u);
            const int spr2 = (st0 & 0xF0000000u) == 0x70000000u && ((st0 & 0x3FF0u) + 128u) <= 0x4000u &&
                             (st1 & 0xF0000000u) == 0x70000000u && ((st1 & 0x3FF0u) + 128u) <= 0x4000u && gw(CTX + 32) <= 1u;
            uint32_t K = 64;
            while (K >= 2 && !hle_safe_points_quiet(46u + (9200u + 9u * K - 1u) / (9u * K), 9u * K)) K >>= 1;   /* (9 safe
                                                      points a copy, 408 cycles; the first back-edge's up to 8 x 1024
                                                      cycles inside the same span) */
            if (spr2 && K >= 2) {
                static uint64_t tq[16];            /* (the chunk with SBP = DBP = 0: only BITBLTBUF's word changes) */
                if (!tq[0]) { uint32_t w0[12] = {0, 1, 2, 0, 0, 0, 1, 2, 8, 0, 8, 8}; chunk_of(w0, tq); }
                const uint32_t rbsr = dr.rbsr, rbor = dr.rbor;
                uint32_t s3b = (uint32_t)c->r[19].d[0], s1b = (uint32_t)c->r[17].d[0], sp68 = gw(sp + 68), madr = dr.madr;
                uint32_t k = 0, outer = 0, L_s0 = 0, L_start = 0, L_s1 = 0, L_madr0 = 0, P_start = 0, P_s1 = 0, L_put = 0,
                         L_enew = 0, L_snew = 0;
                if (sr_n && sr_flush_w2 != 0x11000000u) sr_flush();
                for (; k < K; k++) {
                    const uint32_t s3 = s3b;
                    uint32_t where = 0x0037ff58u;
                    if (s3 >= s8) {
                        const uint32_t v1 = sp68 + 8u;
                        if (v1 >= s8) break;       /* (the sweep's end: the per-copy path ends it) */
                        sp68 = v1; outer = 1; where = 0x0037ff30u;
                    }
                    if (k == 0) RC_BACKEDGE_AT(c, where);
                    else hle_where = where;
                    const uint32_t idx = gw(CTX + 32), s0 = CTX + 16u * idx, start = gw(s0), ni = 1u - idx;
                    const uint32_t put = gw(s0 + 4) + 128u;
                    sw_(s0 + 4, put);
                    sw_(CTX + 32, ni);
                    const uint64_t q6 = (uint64_t)s1b | 1ull << 16 | 2ull << 24 | (uint64_t)s1b << 32 | 1ull << 48 | 2ull << 56;
                    const uint32_t r0 = ring(madr, rbsr, rbor) & 0x1FFFFFF0u;
                    if ((ring(madr + 112u, rbsr, rbor) & 0x1FFFFFF0u) == r0 + 112u) {
                        uint8_t *o = hle_ram + r0;
                        hle_ram_writing(o, 128);
                        memcpy(o, tq, 48); memcpy(o + 48, &q6, 8); memcpy(o + 56, tq + 7, 72);
                        hle_ram_wrote(o, 128);
                    } else {
                        uint64_t qq[16];
                        memcpy(qq, tq, 128); qq[6] = q6;
                        for (uint32_t i = 0; i < 8; i++) {
                            uint8_t *q_ = hle_ram + (ring(madr + 16 * i, rbsr, rbor) & 0x1FFFFFF0u);
                            hle_ram_writing(q_, 16);
                            memcpy(q_, qq + 2 * i, 16);
                            hle_ram_wrote(q_, 16);
                        }
                    }
                    if (!sr_n) sr_flush_w2 = 0x11000000u;
                    if (sr_cm) {
                        if (!sr_n) { memcpy(sr_tm, tq + 2, 112); memcpy(sr_tm + 32, &q6, 8); }
                        sr_pr[2 * sr_n] = q6; sr_pr[2 * sr_n + 1] = tq[8];
                        if (++sr_n == SR_MAX) sr_flush();
                    } else {
                        uint32_t *o = sr_buf + 4 + 28 * sr_n;
                        memcpy(o, tq + 2, 32); memcpy(o + 8, &q6, 8); memcpy(o + 10, tq + 7, 72);
                        if (++sr_n == SR_MAX) sr_flush();
                    }
                    const uint32_t enew = CTX + 16u * ni, snew = gw(enew);
                    sw_(enew + 4, snew);
                    P_start = L_start; P_s1 = L_s1;
                    L_s0 = s0; L_start = start; L_s1 = s1b; L_madr0 = madr; L_put = put; L_enew = enew; L_snew = snew;
                    madr = ring(madr + 128u, rbsr, rbor);
                    s3b = s3 < s8 ? s3 + 8u : 8u;
                    s1b++;
                }
                if (k) {                           /* the last copy's (and the one before's chunk) state */
                    if (outer) sw_(sp + 68, sp68);
                    const uint32_t w[12] = {L_s1, 1, 2, 0, 0, L_s1, 1, 2, 8, 0, 8, 8};
                    memcpy(hle_ram + sp, w, sizeof w);
                    uint64_t q[16];
                    if (k >= 2) {
                        const uint32_t wp[12] = {P_s1, 1, 2, 0, 0, P_s1, 1, 2, 8, 0, 8, 8};
                        chunk_of(wp, q);
                        memcpy(spr_q(P_start), q, 128);
                    }
                    chunk_of(w, q);
                    memcpy(spr_q(L_start), q, 128);
                    setr(c, 19, sx(s3b)); setr(c, 16, sx(L_s0)); setr(c, 17, sx(L_s1 + 1u));
                    chunk_regs(c, w, L_start);
                    {
                        uint64_t f[3] = {0x0025d560ull, c->r[16].d[0], c->r[31].d[0]};
                        memcpy(hle_ram + sp - 32, &f[0], 8);
                        memcpy(hle_ram + sp - 16, &f[1], 16);
                    }
                    (void)L_put;
                    setr(c, 2, sx(L_enew)); setr(c, 3, sx(L_snew)); setr(c, 4, sx(L_madr0)); setr(c, 5, 128);
                    setr(c, 6, sx(L_madr0)); setr(c, 7, 1); setr(c, 8, 0);
                    dr.madr = madr; dr.sadr = (L_start & 0x3FF0u) + 128u; dr.d1madr = L_madr0 + 128u;
                    hle_stat_mmio += 8ull * k;
                    st_nat += k; st_m2[2] += k; st_m2[3] += k; sb_st[0]++; sb_st[1] += k;
                    {
                        extern uint64_t hle_stat_backedges;
                        hle_stat_backedges += k - 1u;
                    }
                    hle_safe_points(c, 50, 8u * k);
                    if (k > 1) hle_safe_points(c, 8, k - 1u);
                    hle_dmac_raise(8);
                    tk = 0;
                    continue;
                }
            }
        }
        TS(0);
        uint32_t s3 = (uint32_t)c->r[19].d[0];
        /* quiet for the whole copy: the back-edge's safe point (8 cycles a back-edge, 1024 at most), the poll's and the
           kick's eight */
        const int quiet = sp_ram && !hle_in_intr && !(hle_dmac_stat & (1u << 24)) &&   /* (D8's interrupt masked) */
                          hle_safe_points_quiet(8u * 1024u + 50u * 8u, 1) && hle_safe_points_quiet(50, 10);
        if (!quiet) { sr_flush(); DR_FLUSH(); }
        if (s3 < s8) RC_BACKEDGE_AT(c, 0x0037ff58u);               /* 0x37ffd4: the inner loop goes on */
        else {
            uint32_t v1 = gw(sp + 68) + 8u;
            if (v1 >= s8) { sr_flush(); DR_FLUSH(); return; }      /* (the last copy done: the translated code ends it) */
            sw_(sp + 68, v1);                                      /* 0x37ffdc: the outer loop's counter */
            setr(c, 3, sx(v1)); setr(c, 2, 1);
            RC_BACKEDGE_AT(c, 0x0037ff30u);
            setr(c, 19, 0); setr(c, 20, sx(D8_CHCR)); setr(c, 2, 0x004a0000ull); setr(c, 23, CTX);
            setr(c, 22, 1); setr(c, 21, 2); setr(c, 18, 8);
        }
        /* 0x37ff58: the D8 poll (its safe point goes with the kick's when quiet), the chunk, the kick */
        hle_stat_mmio++;
        if (!quiet && !hle_in_intr) hle_safe_point(c, 50);
        if (!quiet && (reg(D8_CHCR) & 0x100)) st_dev++;            /* (never: every DMA ends in its kick) */
        TS(1);
        uint32_t idx = gw(CTX + 32), s0 = CTX + 16u * idx, start = gw(s0), s1 = (uint32_t)c->r[17].d[0];
        uint32_t w[12] = {s1, 1, 2, 0, 0, s1, 1, 2, 8, 0, 8, 8};
        if (sp_ram) memcpy(hle_ram + sp, w, sizeof w);
        else for (int i = 0; i < 12; i++) rtx_sw(c, sp + 4u * (uint32_t)i, w[i]);
        setr(c, 19, sx(s3 < s8 ? s3 + 8u : 8u));
        setr(c, 16, sx(s0));
        setr(c, 17, sx(s1 + 1u));
        setr(c, 4, sx(start));
        setr(c, 5, sx(sp));
        uint64_t q[16];
        chunk_of(w, q);
        const int spr = (start & 0xF0000000u) == 0x70000000u && ((start & 0x3FF0u) + 128u) <= 0x4000u;
        if (spr) memcpy(spr_q(start), q, 128);
        else for (int i = 0; i < 16; i++) rtx_sd(c, start + 8u * (uint32_t)i, q[i]);
        chunk_regs(c, w, start);
        uint32_t put = gw(s0 + 4) + 128u;
        sw_(s0 + 4, put);
        setr(c, 3, sx(put));
        st_m2[2]++;
        TS(2);
        if (quiet && spr) {   /* the kick, its registers kept here (kick_native's effects, its safe points at once) */
            if (!dr.on) {
                uint32_t madr0, d1c, tadr0, rbsr, rbor;
                if (!kick_regs(&madr0, &d1c, &tadr0, &rbsr, &rbor)) goto slow;
                dr.on = 1; dr.madr = madr0; dr.rbsr = rbsr; dr.rbor = rbor;
            }
            const uint32_t madr0 = dr.madr, rbsr = dr.rbsr, rbor = dr.rbor, ni = 1u - idx, enew = CTX + 16u * ni;
            const uint32_t sadr0 = start & 0x3FF0u;
            st_nat++; st_m2[3]++;
            uint64_t f[3] = {0x0025d560ull, c->r[16].d[0], c->r[31].d[0]};   /* (fn_00266b78's ra; fn_0025d518's s0, ra) */
            memcpy(hle_ram + sp - 32, &f[0], 8);
            memcpy(hle_ram + sp - 16, &f[1], 16);
            sw_(CTX + 32, ni);
            hle_stat_mmio += 6;
            hle_safe_points(c, 50, 7);                             /* (the poll's and the kick's first six: quiet) */
            hle_stat_mmio++;
            TS(3);
            const uint32_t r0 = ring(madr0, rbsr, rbor) & 0x1FFFFFF0u;
            if (sfast && (ring(madr0 + 112u, rbsr, rbor) & 0x1FFFFFF0u) == r0 + 112u) {   /* (--sweepfast: q is the chunk
                                                      the scratchpad holds; the ring's 8 quadwords in one piece) */
                hle_ram_writing(hle_ram + r0, 128);
                memcpy(hle_ram + r0, q, 128);
                hle_ram_wrote(hle_ram + r0, 128);
            } else
                for (uint32_t i = 0; i < 8; i++) {
                    uint8_t *q_ = hle_ram + (ring(madr0 + 16 * i, rbsr, rbor) & 0x1FFFFFF0u);
                    hle_ram_writing(q_, 16);
                    memcpy(q_, spr_q(sadr0 + 16 * i), 16);
                    hle_ram_wrote(q_, 16);
                }
            const uint32_t tag_at = madr0, dmadr = tag_at + 128u;   /* (the ring empty: D1_TADR = D8_MADR) */
            dr.madr = ring(madr0 + 128u, rbsr, rbor); dr.sadr = sadr0 + 128u; dr.d1madr = dmadr;
            hle_dmac_raise(8);
            TS(4);
            if (hle_pack_gfx && sr) {                              /* --shufrec: the copy packet to the run */
                const uint32_t *tw = sfast ? (const uint32_t *)(const void *)q : (const uint32_t *)(hle_ram + tag_at);   /* (--sweepfast: the same words) */
                const uint32_t fc = tw[2] >> 24;          /* (the first code: NOP or a FLUSH, no IRQ bit) */
                if (sr_n && tw[2] != sr_flush_w2) sr_flush();
                if (!sr_n) sr_flush_w2 = tw[2];
                if (tw[3] == 0x50000007u && (fc == 0 || fc == 0x10 || fc == 0x11 || fc == 0x13)) {
                    if (sfast) sr_add(q + 2);
                    else {
                        uint32_t *o = sr_buf + 4 + 28 * sr_n;
                        for (uint32_t i = 1; i <= 7; i++) memcpy(o + 4 * (i - 1), hle_ram + (ring(tag_at + 16 * i, rbsr, rbor) & 0x1FFFFFF0u), 16);
                        if (++sr_n == SR_MAX) sr_flush();
                    }
                } else {                                           /* (not the chunk's codes: as before, in order) */
                    sr_flush();
                    sr = 0;
                }
            }
            if (hle_pack_gfx && !sr) {
                hle_pack_gfx(1, hle_ram + tag_at, NULL, 0);
                uint32_t a = tag_at + 16u, n = 7, end = rbor + rbsr + 16u;
                while (n) {
                    a = ring(a, rbsr, rbor);
                    uint32_t k = n;
                    if (a + 16u * k > end) k = (end - a) / 16u;
                    if (!k) k = 1;
                    hle_pack_gfx(1, NULL, hle_ram + a, k);
                    a += 16u * k;
                    n -= k;
                }
            }
            TS(5);
            hle_safe_points(c, 50, 1);                             /* (after the CHCR write: quiet) */
            uint32_t snew = gw(enew);
            sw_(enew + 4, snew);
            setr(c, 2, sx(enew)); setr(c, 3, sx(snew)); setr(c, 4, sx(madr0)); setr(c, 5, 128);
            setr(c, 6, sx(madr0)); setr(c, 7, 1); setr(c, 8, 0);
            TS(6);
            continue;
        }
        tk = 0;
    slow:
        sr_flush();
        DR_FLUSH();
        {
            uint32_t st;
            if (!sweep_chunk(&st) || st != start || !kick_native(c, start, quiet, 1)) {
                if (quiet && !hle_in_intr) hle_safe_point(c, 50);  /* (the poll's, owed) */
                st_ref[7]++;
                guest(c);                                          /* (the original kick) */
            }
        }
    }
#undef DR_FLUSH
}

/* --uikick N (hudc 2026-11-14; host FF12_UIKICK=N; default 0): the UI stage's kicks (ff12_c_kick while the UI producer
   runs) made as kick_native makes a sweep kick, for any chunk of CNT / REF / REFS tags (no IRQ bit) that ends on a tag
   boundary: fn_0025d518's swap and frame words, fn_00266b78's close (the last quadword's word a REF id: a CNT 0 tag put
   after it, as the game does), its poll / SADR / QWC / room check / STR register accesses with their safe points (at
   once when quiet), the chunk copied from the scratchpad into the MFIFO ring, D8's completion, and the drain's walk as
   the core's chain_walk makes it (hle_pack_gfx per tag with TTE and per data run - CNT data from the ring, split where
   it wraps; REF data from RAM with hle_pack_gfx_ref set - D1 TADR / MADR / CHCR's tag bits as it leaves them).
   Refused (the original runs): anything kick_regs refuses, other tag ids, an IRQ bit, data outside RAM, a chunk over
   the ring, the room check's pack hook live (--cchar3b / --nchar capture). Not the same: the core's DMA counters. */
int ff12_uikick = -1;
static uint64_t uk_st[8];                          /* taken, refused: chunk, regs, hooks; qw */
int ff12_uikick_on(void)
{
    if (ff12_uikick < 0) { const char *e = getenv("FF12_UIKICK"); ff12_uikick = e ? atoi(e) : 0; }
    return ff12_uikick > 0;
}
/* --kickrec 1 (batch 3 H3, default 0; pack_main.c ff12_c_kick): the chunks --uinat bit 6 / --uiup bit 0 / --upall take
   as records get this kick made natively first - every guest-visible effect of fn_0025d518 / fn_00266b78 as above
   (frames, the safe points, the DMA registers, the scratchpad-to-MFIFO copy, D8's completion, D1's registers as the
   drain leaves them) - and only the drain's per-tag hle_pack_gfx calls replaced by the record (rec: the record maker;
   it may refuse, then the drain goes per tag as --uikick's). So those paths keep the original's virtual time and RAM */
int ff12_kickrec;
static uint64_t kr_st[4];                          /* kicks made, of them as records, refused (the original runs) */
static int uikick_core(R5900Ctx *c, int (*rec)(uint32_t, uint32_t));
int ff12_uikick_do(R5900Ctx *c) { return uikick_core(c, NULL); }
int ff12_kickrec_do(R5900Ctx *c, int (*rec)(uint32_t, uint32_t))
{
    int r = uikick_core(c, rec);
    kr_st[r ? 0 : 2]++;
    return r;
}
void ff12_kickrec_stats(void)
{
    if (!kr_st[0] && !kr_st[2]) return;
    LOG("KICKREC f%llu: kicks made %llu (as records %llu, per tag %llu), refused %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)kr_st[0], (unsigned long long)kr_st[1], (unsigned long long)(kr_st[0] - kr_st[1]), (unsigned long long)kr_st[2]);
}
static int uikick_core(R5900Ctx *c, int (*rec)(uint32_t, uint32_t))
{
    extern int ff12_cchar3b_depth, ff12_cchar3b_pend, ff12_nchar_capture, hle_pack_gfx_ref;
    if (ff12_cchar3b_depth > 0 || ff12_cchar3b_pend || ff12_nchar_capture) { uk_st[3]++; return 0; }
    uint32_t idx = gw(CTX + 32);
    if (idx > 1) { uk_st[1]++; return 0; }
    uint32_t e = CTX + 16u * idx, start = gw(e), put = gw(e + 4);
    if (put <= start || ((put - start) & 15u) || put - start > 0x2000u) { uk_st[1]++; return 0; }
    uint32_t qwc = (put - start) >> 4;
    /* the chunk's tags (in the scratchpad: spr_q masks to its 16 KB as the DMA does) */
    for (uint32_t q = 0; q < qwc;) {
        uint64_t t; memcpy(&t, spr_q(start + 16u * q), 8);
        uint32_t n = (uint32_t)t & 0xFFFFu, id = (uint32_t)(t >> 28) & 7u, a = (uint32_t)(t >> 32);
        if ((t >> 31) & 1) { uk_st[1]++; return 0; }
        if (id == 1) q += 1u + n;
        else if (id == 3 || id == 4) {
            if ((a & 0x80000000u) || (a & 0x70000000u) == 0x70000000u || (a & 15u) || a + 16u * n > hle_ram_end) { uk_st[1]++; return 0; }
            q += 1u;
        } else { uk_st[1]++; return 0; }
        if (q > qwc) { uk_st[1]++; return 0; }
    }
    uint32_t lastw, qfin = qwc;
    { uint32_t w; memcpy(&w, spr_q(start + 16u * (qwc - 1u)), 4); lastw = w; }
    int close = (lastw & 0x70000000u) == 0x30000000u;
    if (close && qwc >= 512u) { uk_st[1]++; return 0; }   /* (the game's close would overwrite the last quadword) */
    if (close) qfin = qwc + 1u;
    uint32_t madr0, d1c, rbsr, rbor, tadr0;
    if (!kick_regs(&madr0, &d1c, &tadr0, &rbsr, &rbor)) { uk_st[2]++; return 0; }
    if (16u * qfin > rbsr + 16u) { uk_st[1]++; return 0; }
    uk_st[0]++; uk_st[4] += qfin;
    const uint32_t sp = (uint32_t)c->r[29].d[0], ni = 1u - idx, enew = CTX + 16u * ni, sadr0 = start & 0x3FF0u;
    rtx_sd(c, sp - 16, c->r[16].d[0]);             /* fn_0025d518's frame (s0, ra), the index swapped */
    rtx_sd(c, sp - 8, c->r[31].d[0]);
    sw_(CTX + 32, ni);
    rtx_sd(c, sp - 32, 0x0025d560ull);             /* fn_00266b78's frame (ra) */
    if (close) {                                   /* fn_00266b78: a CNT 0 tag after (or over, at 512) the last quadword */
        uint32_t at = start + 16u * qwc;
        uint32_t w[4] = {0x10000000u, 0, 0, 0};
        memcpy(spr_q(at), w, 16);
    }
    if (!hle_in_intr && hle_safe_points_quiet(50, 6)) {
        reg_set(D8_SADR, sadr0);
        reg_set(D8_QWC, qfin);
        hle_stat_mmio += 6;
        hle_safe_points(c, 50, 6);
    } else {
        mmio(c);                                   /* D8_CHCR read */
        reg_set(D8_SADR, sadr0); mmio(c);
        reg_set(D8_QWC, qfin); mmio(c);
        mmio(c); mmio(c); mmio(c);                 /* the room check's reads */
        if (reg(D8_MADR) != madr0 || reg(D1_TADR) != tadr0 || (reg(D8_CHCR) & 0x100) || reg(D1_CHCR) != d1c) st_dev++;
    }
    hle_stat_mmio++;                               /* D8_CHCR = STR */
    {   /* the model's copy (x_spr_copy in ring runs): the write hooks around each run (--dmaimg waits in the first) */
        uint32_t rend = rbor + rbsr + 16u;
        for (uint32_t i = 0; i < qfin;) {
            uint32_t a = ring(madr0 + 16u * i, rbsr, rbor), s = (sadr0 + 16u * i) & 0x3FF0u, k = qfin - i;
            if ((rend - a) / 16u < k) k = (rend - a) / 16u;
            if ((0x4000u - s) / 16u < k) k = (0x4000u - s) / 16u;
            if (!k) k = 1;
            uint8_t *q_ = hle_ram + (a & 0x1FFFFFF0u);
            hle_ram_writing(q_, 16u * k);
            memcpy(q_, hle_spr + s, 16u * k);
            hle_ram_wrote(q_, 16u * k);
            i += k;
        }
    }
    uint32_t madr1 = ring(madr0 + 16u * qfin, rbsr, rbor);
    reg_set(D8_CHCR, 0);
    reg_set(D8_QWC, 0);
    reg_set(D8_SADR, (sadr0 + 16u * qfin));
    reg_set(D8_MADR, madr1);
    hle_dmac_raise(8);
    /* the drain: chain_walk over [tadr0, madr1) */
    int recd = rec && rec(start, qwc);             /* (--kickrec: the record in place of the per-tag calls) */
    if (recd) kr_st[1]++;
    uint32_t tadr = tadr0, madr = reg(D1_MADR), lasttag = d1c & 0xFFFF0000u, end = rbor + rbsr + 16u;
    int guard = 0;
    while (guard++ < 4096) {
        tadr = ring(tadr, rbsr, rbor);
        if (tadr == madr1) break;
        uint64_t t; memcpy(&t, hle_ram + tadr, 8);
        uint32_t n = (uint32_t)t & 0xFFFFu, id = (uint32_t)(t >> 28) & 7u, a = (uint32_t)(t >> 32), tag_at = tadr;
        lasttag = (uint32_t)t & 0xFFFF0000u;
        int ref = id == 3 || id == 4;
        if (ref) { madr = a + 16u * n; tadr += 16u; } else { madr = tadr + 16u + 16u * n; tadr = madr; }
        if (hle_pack_gfx && !recd) {
            hle_pack_gfx_ref = ref;
            hle_pack_gfx(1, hle_ram + tag_at, NULL, 0);
            if (ref) {
                if (n) hle_pack_gfx(1, NULL, hle_ram + a, n);
            } else {
                uint32_t da = tag_at + 16u, k0 = n;
                while (k0) {
                    da = ring(da, rbsr, rbor);
                    uint32_t k = k0;
                    if (da + 16u * k > end) k = (end - da) / 16u;
                    if (!k) k = 1;
                    hle_pack_gfx(1, NULL, hle_ram + da, k);
                    da += 16u * k; k0 -= k;
                }
            }
            hle_pack_gfx_ref = 0;
        }
    }
    reg_set(D1_TADR, tadr);
    reg_set(D1_MADR, madr);
    reg_set(D1_CHCR, (d1c & 0xFFFFu) | lasttag);
    if (!hle_in_intr) hle_safe_point(c, 50);       /* (after the write) */
    uint32_t snew = gw(enew);                      /* fn_0025d518's end */
    sw_(enew + 4, snew);
    setr(c, 2, sx(enew));
    setr(c, 3, sx(snew));
    setr(c, 4, sx(tadr0));
    setr(c, 5, 16u * qfin);
    setr(c, 6, sx(madr0));
    setr(c, 7, 1);
    setr(c, 8, 0);
    return 1;
}
void ff12_uikick_stats(void)
{
    if (ff12_uikick <= 0) return;
    LOG("UIKICK f%llu: kicks made %llu (%llu qw); refused: chunk %llu, registers %llu, hooks %llu; deviations %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)uk_st[0], (unsigned long long)uk_st[4], (unsigned long long)uk_st[1],
        (unsigned long long)uk_st[2], (unsigned long long)uk_st[3], (unsigned long long)st_dev);
}

/* 1: the kick (fn_0025d518, context c at its entry) made here (guest: the original, for --shufhle 2's loop) */
int ff12_shufhle_kick(R5900Ctx *c, void (*guest)(R5900Ctx *))
{
    uint32_t start;
    if (!sweep_chunk(&start)) return 0;
    st_kick++;
    const int m2 = ff12_shufhle >= 2;
    if (!kick_native(c, start, 0, m2)) return 0;
    {   /* debug (FF12_SHUFHLE_DBG=n): the first n kicks' return address */
        static int dbg = -1;
        if (dbg < 0) { const char *e = getenv("FF12_SHUFHLE_DBG"); dbg = e ? atoi(e) : 0; }
        if (dbg > 0) { dbg--; LOG("SHUFHLE dbg: kick ra %llx sp %llx\n", (unsigned long long)c->r[31].d[0], (unsigned long long)c->r[29].d[0]); }
    }
    if (m2 && (uint32_t)c->r[31].d[0] == 0x0037ffd0u) {
        if (ff12_sweepdbg & 1) {                   /* (--sweepdbg: the loop's time a copy) */
            extern uint64_t ff12_mono_us(void);   /* (pack_main.c; was the pacing clock) */
            uint64_t n0 = st_m2[2], t0 = ff12_mono_us();
            sweep_rest(c, guest);
            sd_us += ff12_mono_us() - t0; sd_copies += st_m2[2] - n0; sd_calls++;
        } else sweep_rest(c, guest);
    }
    return 1;
}

/* the hook's original path for a sweep kick (--shufhle 0, host FF12_ICOUNT): its instructions counted */
void ff12_shufhle_orig(R5900Ctx *c, void (*guest)(R5900Ctx *))
{
#ifndef HLE_VITA
    uint32_t start;
    if (ff12_ic_on && ff12_ic_state() && sweep_chunk(&start)) {
        uint64_t i0 = ff12_ic_read(), g0 = ic_in();
        guest(c);
        ic_orig += ff12_ic_read() - i0 - ff12_ic_pair - (ic_in() - g0);
        n_orig++;
        return;
    }
#endif
    guest(c);
}

/* once a vblank (pack_main.c ff12_frame_block's caller side): the counters, and the host's RAM-hash check */
void ff12_shufhle_tick(void)
{
    static uint64_t last;
    { static uint64_t ul; if (hle_frame >= ul + 600) { ul = hle_frame; ff12_uikick_stats(); ff12_kickrec_stats(); } }   /* (--uikick, --kickrec) */
    if (hle_frame >= last + 200 && (st_kick || st_ref[0])) {
        last = hle_frame;
        LOG("SHUFHLE f%llu: sweep kicks %llu, taken %llu; refused: not MFIFO %llu, stall control %llu, D8 busy %llu, "
            "drain %llu, ring not empty %llu, ring %llu; deviations %llu (must stay 0)\n", (unsigned long long)hle_frame,
            (unsigned long long)st_kick, (unsigned long long)st_nat, (unsigned long long)st_ref[1],
            (unsigned long long)st_ref[2], (unsigned long long)st_ref[3], (unsigned long long)st_ref[4],
            (unsigned long long)st_ref[5], (unsigned long long)st_ref[6], (unsigned long long)st_dev);
        if (ff12_shufhle >= 2)
            LOG("SHUFHLE f%llu: --shufhle 2: sweeps taken on %llu (refused %llu), copies made in the native loop %llu (their "
                "kicks with the registers kept %llu), kicks whose safe points went at once %llu\n", (unsigned long long)hle_frame,
                (unsigned long long)st_m2[1], (unsigned long long)st_m2[0], (unsigned long long)st_m2[2],
                (unsigned long long)st_m2[3], (unsigned long long)st_batch);
        if (ff12_shufrec > 0)
            LOG("SHUFHLE f%llu: --shufrec: runs handed to the VIF1 side %llu, copies in them %llu\n", (unsigned long long)hle_frame,
                (unsigned long long)sr_st[0], (unsigned long long)sr_st[1]);
        if (ff12_sweepfast >= 3)
            LOG("SHUFHLE f%llu: --sweepfast %d: batches %llu, copies in them %llu; compact runs to the VIF1 side %llu\n",
                (unsigned long long)hle_frame, ff12_sweepfast, (unsigned long long)sb_st[0], (unsigned long long)sb_st[1],
                (unsigned long long)sb_st[2]);
        if ((ff12_sweepdbg & 2) && sd_pn)
            LOG("SHUFHLE f%llu: --sweepdbg 2: %llu copies timed, us each: loop / regs %.2f, chunk %.2f, kick head + safe points %.2f, "
                "ring + raise %.2f, run %.2f, tail %.2f\n", (unsigned long long)hle_frame, (unsigned long long)sd_pn,
                (double)sd_part[0] / sd_pn, (double)sd_part[1] / sd_pn, (double)sd_part[2] / sd_pn, (double)sd_part[3] / sd_pn,
                (double)sd_part[4] / sd_pn, (double)sd_part[5] / sd_pn);
        if (ff12_sweepdbg & 1)
            LOG("SHUFHLE f%llu: --sweepdbg: native loops %llu, copies %llu, %llu us (%.2f us a copy; --sweepfast %d)\n",
                (unsigned long long)hle_frame, (unsigned long long)sd_calls, (unsigned long long)sd_copies,
                (unsigned long long)sd_us, sd_copies ? (double)sd_us / (double)sd_copies : 0.0, ff12_sweepfast);
#ifndef HLE_VITA
        if (n_nat || n_orig)
            LOG("SHUFHLE f%llu: FF12_ICOUNT instructions per sweep kick: native %.0f (%llu), original %.0f (%llu)\n",
                (unsigned long long)hle_frame, n_nat ? (double)ic_nat / n_nat : 0.0, (unsigned long long)n_nat, n_orig ? (double)ic_orig / n_orig : 0.0,
                (unsigned long long)n_orig);
#endif
    }
#ifndef HLE_VITA
    static int ic_logged;
    if (!ic_logged && ff12_ic_on == 0 && (n_nat || n_orig)) {   /* (the FF12_ICOUNT window over) */
        ic_logged = 1;
        LOG("SHUFHLE FF12_ICOUNT window: sweep kicks native %llu, %.0f instructions each (game thread: the VIF1 / GS work inside left out); "
            "original %llu, %.0f each (fn_0025d518 and the DMA model, the same left out)\n",
            (unsigned long long)n_nat, n_nat ? (double)ic_nat / n_nat : 0.0, (unsigned long long)n_orig,
            n_orig ? (double)ic_orig / n_orig : 0.0);
        if (n_nat)
            LOG("SHUFHLE FF12_ICOUNT window: native kick parts each: safe points %.0f, register writes %.0f, hle_pack_gfx "
                "(less its VIF1 / GS work) %.0f\n", (double)pt_sp / n_nat, (double)pt_reg / n_nat, (double)pt_gfx / n_nat);
    }
    static int n = -1, k;
    static long long at[32];
    if (n < 0) {
        n = 0;
        const char *e = getenv("FF12_SHUFHLE_RAMHASH");
        while (e && *e && n < 32) { at[n++] = atoll(e); e = strchr(e, ','); if (e) e++; }
    }
    while (k < n && (long long)hle_frame >= at[k]) {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < hle_ram_end; i += 8) { uint64_t w; memcpy(&w, hle_ram + i, 8); h = (h ^ w) * 1099511628211ull; }
        uint64_t hs = 1469598103934665603ull;
        for (uint32_t i = 0; i < 0x4000u; i += 8) { uint64_t w; memcpy(&w, hle_spr + i, 8); hs = (hs ^ w) * 1099511628211ull; }
        LOG("SHUFHLE RAMHASH f%llu: ram %016llx spr %016llx vtime %llu D8 %08x %08x %08x %08x D1 %08x %08x %08x D_STAT %08x\n",
            (unsigned long long)hle_frame, (unsigned long long)h, (unsigned long long)hs, (unsigned long long)hle_vtime,
            reg(D8_CHCR), reg(D8_MADR), reg(D8_QWC), reg(D8_SADR), reg(D1_CHCR), reg(D1_MADR), reg(D1_TADR),
            hle_dmac_stat);
        {   /* FF12_SHUFHLE_RAMDUMP=<dir>: the RAM at those vblanks to <dir>/ram_<frame>.bin (to find a difference) */
            const char *d = getenv("FF12_SHUFHLE_RAMDUMP");
            if (d) {
                char fn[512];
                snprintf(fn, sizeof fn, "%s/ram_%llu.bin", d, (unsigned long long)hle_frame);
                FILE *f = fopen(fn, "wb");
                if (f) { fwrite(hle_ram, 1, hle_ram_end, f); fclose(f); }
            }
        }
        k++;
    }
#endif
}

#ifndef HLE_VITA
/* host FF12_ICOUNT: fn_00380710's calls (the frame's light masks: casters, blur, the sweep), their instructions */
static uint64_t ic_m, n_m;
void ff12_shufhle_masks(R5900Ctx *c, void (*guest)(R5900Ctx *))
{
    if (ff12_ic_on && ff12_ic_state()) {
        uint64_t i0 = ff12_ic_read(), g0 = ic_in();
        guest(c);
        ic_m += ff12_ic_read() - i0 - ff12_ic_pair - (ic_in() - g0);
        n_m++;
        return;
    }
    if (n_m && ff12_ic_on == 0) {
        LOG("SHUFHLE FF12_ICOUNT window: fn_00380710 (the light masks) %llu calls, %.0f instructions each\n",
            (unsigned long long)n_m, (double)ic_m / n_m);
        n_m = 0;
    }
    guest(c);
}
#endif
