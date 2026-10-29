/* ff12_hot.h - FF12_HOT: the VIF1 thread's per-item / per-command functions placed together in one .text.hot.*
 * section (the linker keeps .text.hot.* contiguous, ahead of .text): ~64 KB instead of spread over ~1 MB of a 50 MB
 * program, meant for the I-cache (32 KB, 4-way) and the TLBs. Placement only, opt-in: build with -DFF12_HOTSEC (Vita).
 * Device A/B 2026-10-29 (golden 2, 3 rounds, --vif1cut 15): opening 45.5 -> 44.8 %, f8600 58.9 -> 57.3 % - SLOWER
 * (work/vif1cut/VIF1CUT.md); kept off. */
#ifndef FF12_HOT_H
#define FF12_HOT_H
#if defined(HLE_VITA) && defined(FF12_HOTSEC)
#define FF12_HOT __attribute__((section(".text.hot.ff12v1")))
#else
#define FF12_HOT
#endif
#endif
