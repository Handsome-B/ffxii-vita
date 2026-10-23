/* ff12_cobs.h - option C, stage C0 (host only, debug; src/host/ff12_cobs.c): observe mode of FF12's render builders.
 *
 * The builders the engine-level renderer (option C) will take over are hooked (hooks.def, "C0"): the map object's draw
 * and cull methods, the character pass / object / builder, the texture bind, the packet kick that every builder
 * submits through, the shadow system with its casters and projection. Each hook is a pure pass-through
 * (HLE_FN -> GUEST_FN): on the Vita always, on the host unless FF12_COBS is set. With it set, each call pushes a
 * builder frame (builder id, serial) and the stream records what the call reads and what it sends:
 *   O / X   a builder's entry (arguments, input blobs: EE address, length, hash of the data ENGINE_MAP §3-7 names) and
 *           exit (v0, back-edges, virtual time, events attributed, output blobs);
 *   K       a packet kick (fn_0025d518): the chunk (scratchpad address, quadwords, hash) and the builder it closes;
 *   V M P D the VIF1 side's UNPACKs (VU address, format, EE source, hash), MSCALs (program, entry), PATH1 kicks (GIF
 *           packet hash, primitives) and native draws, each with the serial of the builder open when it happened -
 *           exact on the host, where the kick's DMA (and so VIF1 / VU1 / the GS model) runs inside the kick;
 *   L       the game's own per-frame lists (env pass lists, render pool, caster table): ENGINE_MAP §9.3's L3 counts;
 *   W       (flag w) the write set of each outermost builder call: guest RAM it changed outside the packet ring, the
 *           scratchpad and the thread's stack (what a replacement must keep doing).
 * B1 D records (FF12_B1REC) carry the serials in their two spare words (b1rec.py, stream version 2).
 * Nothing here writes guest memory or registers, or charges virtual time: hooks on / off and observe on / off must
 * give byte-identical runs (the L0 gate, work/cobs/l0.sh).
 *
 * Switch (host only, off by default; the hooks cost one load and a branch when it is off):
 *   FF12_COBS=<file>:<first>[,<first>...]:<frames>[:<flags>]   the stream (tools/cobs.py reads it) for <frames> vblanks
 *                                                               from each <first> (up to 8 windows); flags: w = write
 *                                                               sets, b = input blobs' bytes too (<= 4 KB each) */
#ifndef FF12_COBS_H
#define FF12_COBS_H

#include <stdint.h>
#include "hle.h"

/* builder ids (the O / X events' bid; tools/cobs.py BID) */
enum {
    COBS_ENVDRAW = 1,                              /* 002694f8 map object +0xf8: env draw (obj, pass) */
    COBS_ENVCULL,                                  /* 00267ad8 map object +0xfc: env cull (obj), in the game update */
    COBS_CHARPASS,                                 /* 001a3d50 character pass (ctx 0x475b90): GS context, render pool */
    COBS_CHAROBJ,                                  /* 001a01d0 one render object (obj, a1, pass): constants, lights, build, kick */
    COBS_CHARBUILD,                                /* 0019e198 the character builder (obj, obj, root, rec, bones, t1, pass) */
    COBS_TEXBIND,                                  /* 0026c7b0 env texture bind (desc, variant, ctx, out, cache) */
    COBS_KICK,                                     /* 0025d518 the packet kick (no arguments: context 0x004a7ba0) */
    COBS_SHADOW,                                   /* 00380710 shadow casters' light masks (ff12_shadow_masks) */
    COBS_CASTER,                                   /* 0037f5f8 one caster's silhouette */
    COBS_PROJ,                                     /* 0026c510 the shadow projection onto the static receivers */
    COBS_NBID
};

#ifndef HLE_VITA
extern int ff12_cobs_on;                           /* -1 not decided yet (the first hook reads FF12_COBS), 0 off, 1 on */
extern int ff12_cobs_natk;                         /* ff12_vif1.c: the PATH1 kick in progress comes from a native mode */
/* a hooked builder's call: its frame pushed, the original run, its frame popped (and the events written when the
   vblank is in a window) */
void ff12_cobs_call(R5900Ctx *c, int bid, void (*guest)(R5900Ctx *));
/* the VIF1 side (ff12_vif1.c, pack_main.c); call only when ff12_cobs_on > 0 */
void ff12_cobs_unpack(uint32_t cmd, uint32_t num, uint32_t vuaddr, const uint32_t *d, uint32_t nbytes,
                      const uint8_t *src);
void ff12_cobs_mscal(uint64_t img, uint32_t entry);
void ff12_cobs_xgkick(const uint8_t *vu1mem, uint32_t qw);
void ff12_cobs_draw(int kind, uint64_t prim, int nv, int ni);   /* kind 1 vs1, 2 vs2, 3 mode 1 batched by B2 */
/* the serials of the innermost builder (not the kick) and of the outermost one open now; 0: none / observe off */
uint32_t ff12_cobs_bser(void);
uint32_t ff12_cobs_oser(void);
#define FF12_COBS_GUEST(name, bid) do { if (ff12_cobs_on) ff12_cobs_call(c, bid, GUEST_FN(name)); else GUEST_FN(name)(c); } \
                                   while (0)
#define COBS(x) do { if (ff12_cobs_on > 0) x; } while (0)
#else
#define FF12_COBS_GUEST(name, bid) GUEST_FN(name)(c)
#define COBS(x) do { } while (0)
#endif
/* a pass-through hook of a builder (the guest original declared here: hle_bind.h only names it) */
#define FF12_COBS_HOOK(name, bid) \
    void GUEST_FN(name)(R5900Ctx *c); \
    HLE_FN(name) { FF12_COBS_GUEST(name, bid); }

#endif
