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

#endif
