/* ff12_nfast_fam_g9.c - lane G9c (2026-11-24): ff12_nfast_fam.c compiled a second time with NF_G9 - its float loads and
 * stores straight to VFP registers (device: the memcpy form went ldr x4 -> stack -> vldr, ~60 us a routed fn_00370bc8 call
 * in g9, 54 us warm). Same float operations in the same order: the RAM written is the same. Used by --g9 bit 2 (ff12_nfam.c). */
#define NF_G9 1
#define ff12_nfast_00370670 ff12_nfast_00370670_g9
#define ff12_nfast_00370fd8 ff12_nfast_00370fd8_g9
#define ff12_nfast_0036f440 ff12_nfast_0036f440_g9
#define ff12_nfast_0036fd38 ff12_nfast_0036fd38_g9
#define ff12_nfast_fam_cnt ff12_nfast_fam_cnt_g9
#include "ff12_nfast_fam.c"
