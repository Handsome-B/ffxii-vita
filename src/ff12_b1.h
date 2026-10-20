/* ff12_b1.h - path B, step B1 (host only, debug; src/host/ff12_b1.c): draw records of the native 3D render modes
 * made on the VIF1 side of the GS intake, and a checker that compares each record with what the GS model draws.
 *
 * Off unless FF12_B1CHECK or FF12_B1REC is set; the hooks below are compiled on the host only (#ifndef HLE_VITA) and
 * cost one test of ff12_b1_on when off. Nothing here changes what is drawn. */
#ifndef FF12_B1_H
#define FF12_B1_H

#include <stdint.h>

extern int ff12_b1_on;                             /* -1 not decided yet (the first hook reads the environment), 0 off */

/* the VIF1 side's GS traffic, before the GS model takes it (pack_main.c's ff12_to_*); src: the data's EE source */
void ff12_b1_gif(int path, const uint8_t *d, uint32_t nq, const uint8_t *src);
void ff12_b1_path1(const uint8_t *vu1mem, uint32_t qw);
/* a native render mode's triangles (vs2: render mode 2's vertex shader; else BeNative / VtxN), before and after the GS
   model takes them */
void ff12_b1_native(int vs2, uint64_t prim, const void *u, const void *v, int nv, const uint16_t *idx, int ni);
void ff12_b1_native_done(void);
/* ff12_gpu_flush: how the GS model drew the batch now ending (native: a native vertex shader batch; tex_rt: it
   sampled a render target; palon: 0 no palette, 1 palette from the CLUT buffer, 2 entries from a target) */
void ff12_b1_flush(int native, int tex_rt, int palon, int pass2, int nrun, int onepass);

#endif
