/* ff12_fxp.h - lane FXP (batch 19): the VU1 particle systems' draws as a class of their own (--fxp).
 * The VIF1 thread names the class of the translated VU1 unit it runs (ff12_fxp_v: 1..5, 0 none) and ring 2's PATH1
 * items carry it (GSRC bits 23..26); the GS thread's ff12_fxp_cur is the item's, the GS model ends a batch where it
 * changes (as --pinkfb's mark), and the flush gives the BeDraw its fxp. Off (--fxp 0): nothing set, nothing read. */
#ifndef FF12_FXP_H
#define FF12_FXP_H
#include <stdint.h>
extern int ff12_fxp;                               /* --fxp N: bits 0..4 the classes tagged (units below), 0 off; bit 8 (256):
                                                      class 2 (the fans: depth-less blended palette-atlas layers) drawn with
                                                      --ptlayer's lean shaders (effects rule: not exact) - the lever is --fxp 258;
                                                      bit 9 (512, lane FXP2): class 2's NATIVE render mode 1 draws (STQ, alpha test
                                                      GEQUAL, depth-tested) on the lean native shaders, the test a discard; bit 10
                                                      (1024) the same with the test dropped where the draw writes no depth */
extern int ff12_fxpdbg;                            /* --fxpdbg N (DEBUG, wrong picture for 1/2/4): what the back-end does
                                                      with a tagged draw - 1 the vertex colour only (no texture: pixels kept,
                                                      shading gone), 2 a 1x1 viewport (pixels gone, draws kept), 4 not drawn,
                                                      8 census (log), 16 no MSAA-depth reopen census */
extern volatile uint8_t ff12_fxp_v, ff12_fxp_cur;
extern uint64_t ff12_fxp_kicks[8];                /* (ff12_vif1.c: VU1 kicks by class, census) */
extern int ff12_gs_fwd;
static inline void ff12_fxp_set_v(int x) { ff12_fxp_v = (uint8_t)x; if (!ff12_gs_fwd) ff12_fxp_cur = (uint8_t)x; }
/* the class of a translated VU1 unit (1..5 for the FXP units whose bit is on in ff12_fxp, else 0) */
static inline int ff12_fxp_class(uint64_t unit)
{
    static const uint64_t u[5] = {0x7429be93ae017716ull,   /* 1 strip vertices */
                                  0x06426683d73ce055ull,   /* 2 2D-vertex fans */
                                  0x5f299747317033e3ull,   /* 3 line sparks */
                                  0xe1149e2d206fe36full,   /* 4 rotated sprites */
                                  0xa8a7a071ef72f583ull};  /* 5 framed sprites */
    for (int k = 0; k < 5; k++) if (unit == u[k]) return (ff12_fxp >> k) & 1 ? k + 1 : 0;
    return 0;
}
#endif
