/* ff12_v1p.h - debug: --vif1prof <from>:<frames>[,<from>:<frames>...] - the VIF1 thread's wall time over frame windows,
 * split by zone (self time: a zone's time minus the zones opened inside it) and by VU1 program (image hash @ MSCAL
 * address: calls, native calls, time with and without what it calls), logged at each window's end (ff12_v1p.c).
 * The zones are a stack on the VIF1 thread alone (Vita: vita/ff12_gfxq.c vif_main; host: the game's thread, in
 * ff12_gfx_do): every clock read closes one interval and opens the next, so the parts add up to the window's wall time.
 * Off (no window open): each zone costs one load and a branch. */
#ifndef FF12_V1P_H
#define FF12_V1P_H

#include <stdint.h>

enum {
    V1P_OUT,        /* outside the VIF1 work: Vita idle (waiting for the game's records); host the game's own work */
    V1P_REC,        /* Vita: the VIF1 thread's record loop (dispatch, the GS ring's batch flush when out of work);
                       host: ff12_gfx_do's own part */
    V1P_VIF,        /* VIF code parsing (ff12_vif1_data / vif1_exec / the FIFO) */
    V1P_UNPACK,     /* UNPACK into VU1 memory */
    V1P_MPG,        /* MPG uploads (micro memory) */
    V1P_MSCAL,      /* an MSCAL's own part: image hash, translation lookup, native pre-checks */
    V1P_DIRECT,     /* DIRECT (PATH2) to the GS side: B2 shadow, --intake scan excluded, ring copy (host: GS work) */
    V1P_GIF3,       /* GIF channel (PATH3) data to the GS side (ditto) */
    V1P_INTAKE,     /* --intake: the uploads' hashes / cache on this side */
    V1P_PATH1,      /* XGKICK: PATH1 packet to the GS side (B2 shadow, walk + ring copy; host: GS work) */
    V1P_NATSUB,     /* native batches to the GS side (render modes 1 / 2 / 6e8 strips: ring copy; host: GS work) */
    V1P_B2,         /* --b2: B2 record building (render mode 1 calls, mode 2 passes) and sends */
    V1P_RINGWAIT,   /* Vita: waiting for room in the VIF1 -> GS ring (the GS thread is behind) */
    V1P_FRAME,      /* the vblank block / its record, B2 sync at vblanks, presents and stores */
    V1P_N2SETUP,    /* render mode 2 (ff12_native2.c m2_exec): setup */
    V1P_N2SKIN,     /*   skinning */
    V1P_N2STRIP,    /*   the strip loop / lighting (its submits and kicks are NATSUB / PATH1 / DIRECT) */
    V1P_GFXDO,      /* ff12_gfx_do's own part (an item's entry: the vblank check, hooks, debug checks) */
    V1P_C3B,        /* --cchar3b: a compacted chunk's record, its own part (sub-items, the stream's words gathered) */
    V1P_C3REP,      /* --cchar3: a stored payload's record, its own part (the store copy at a DEF) */
    V1P_CCHAR,      /* --cchar (M1): the chunk hooks (unused: a zone per hook call cost more than the hooks) */
    V1P_CENV,       /* --cenv: an env mesh's record (draw: batches tested, B2 / strips handed on) */
    V1P_NE_LIGHT,   /* --nenv (envrec): a lit item's per-vertex lighting (draw_lit) */
    V1P_NE_DEGEN,   /*   the batches' degenerate tests (and draw_item's ref building) */
    V1P_NE_EMIT,    /*   the strips / refs handed on (to_native_m1, m1list, B2 kind 3; its B2 / NATSUB nested) */
    V1P_NE_DEF,     /*   kept-mesh defines (lit / morph copies), the morph sweep */
    V1P_B2REC,      /* --b2: a record written (ff12_b2.c send: header, payload copy; batch 4 lane B) */
    V1P_NFIXED      /* then the programs' slots */
};

extern int ff12_v1p_act;                           /* a window is open (only then do zones read the clock) */
extern int ff12_v1p_nwin;                          /* windows given (--vif1prof) */
extern uint64_t ff12_v1p_frame;                    /* the last vblank the VIF1 side saw (ff12_gfx_do) */
int ff12_v1p_enter(int zone);                      /* the zone open before (for ff12_v1p_leave) */
void ff12_v1p_leave(int prev);
static inline void ff12_v1p_end(const int *prev) { if (*prev >= 0) ff12_v1p_leave(*prev); }
#define V1P_SCOPE_N(name, z) int v1p_prev_##name __attribute__((cleanup(ff12_v1p_end))) = ff12_v1p_act ? ff12_v1p_enter(z) : -1
#define V1P_SCOPE(z) V1P_SCOPE_N(z, z)
void ff12_v1p_switch(int zone);                    /* the zone open now replaced by `zone` (phases: one clock read) */
/* the frame boundary: a window opens / closes (call at the bottom of the stack: outside every zone) */
void ff12_v1p_tick(uint64_t frame);
int ff12_v1p_where(int *idx, long long *from, long long *n);   /* the window now / next (the status line) */
int ff12_v1p_depth(void);                          /* zones open (0: at the bottom) */
/* a VU1 program's call: open its slot (native: set before the leave when the call ran natively) */
int ff12_v1p_prog_enter(uint64_t img, uint32_t addr);
void ff12_v1p_prog_native(void);
void ff12_v1p_prog_leave(int prev);
static inline void ff12_v1p_prog_end(const int *prev) { if (*prev >= 0) ff12_v1p_prog_leave(*prev); }
#define V1P_PROG(img, addr) \
    int v1p_prog __attribute__((cleanup(ff12_v1p_prog_end))) = ff12_v1p_act ? ff12_v1p_prog_enter(img, addr) : -1
int ff12_v1p_parse(const char *s);                 /* --vif1prof's value; 0: not understood */

/* debug --v1mem N (Vita; ff12_v1p.c, vita/ff12_gfxq.c): 1 ring stats per 100 vblanks (V1MEM lines), 2 each ring-1
   record read once before its work (timed: its bytes' memory cost), 4 --vif1prof on the PMU (cycles + events per zone),
   8 the touch with PLD ahead. The PMU: usable when the kernel lets user mode (PMUSERENR.EN) - probed, logged. */
extern int ff12_v1mem, ff12_pmu_ok;
/* bytes the VIF1 side read by kind (always counted): 0 --cchar3 store replays, 1 --cenv replays from EE RAM, 2 DIRECT
   data, 3 UNPACK source data, 4 MPG data */
extern uint64_t ff12_v1mem_b[5];
#define FF12_PMU_NEV 6
uint32_t ff12_pmu_init(void);                      /* on the core to count (the VIF1 thread); returns PMUSERENR */
const char *ff12_pmu_name(int k);
#ifdef HLE_VITA
static inline uint32_t ff12_pmu_cc(void) { uint32_t c; __asm__ volatile("mrc p15, 0, %0, c9, c13, 0" : "=r"(c)); return c; }
static inline void ff12_pmu_read(uint32_t e[FF12_PMU_NEV])
{
    for (uint32_t k = 0; k < FF12_PMU_NEV; k++) {
        __asm__ volatile("mcr p15, 0, %0, c9, c12, 5" :: "r"(k));
        __asm__ volatile("isb");
        __asm__ volatile("mrc p15, 0, %0, c9, c13, 2" : "=r"(e[k]));
    }
}
#endif

#endif
