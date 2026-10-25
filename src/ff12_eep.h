/* ff12_eep.h - debug (Vita): --eeprof N, where the game thread (the translated EE code) spends its time, by guest
 * function, inside the --gsprog windows (reported per window like GSPROG, as GSPROG ... EEPROF lines).
 * A sampler thread (vita/ff12_eep.c; CPU 1, high priority) wakes N times a second while a window is open and reads, with
 * no work on the game thread:
 *   - the loop now: hle_where (the guest address of the last loop back-edge; the back-end writes it at every back-edge -
 *     no "be" lever) if a back-edge happens within 10 us of the tick (the back-edge counter is polled) - else none;
 *   - the running guest thread's r31 when it is a return address (the word 8 before it a jal / jalr; in the main
 *     program's code region, which the Vita does not load, any word inside a function but not at its start) and the
 *     return addresses on its guest stack (from r29 up, 4 KB, checked the same way: the callers, approximate);
 *   - the innermost HLE zone the game thread is in (core hle_pz_game: syscall, interrupt handlers, idle pace, SIF RPC,
 *     disc, DMA model) and the pack's own waits (ff12_eep_wait: a present slot, ring 1 room, a store).
 * A sample's function: its guest position first - the function holding the loop now, else the function holding r31's
 * call (a function with no loop running now, or a leaf: its caller); a wait / HLE zone by its name only when there is no
 * guest position at all. The wait / zone is reported apart, as "inside" (per window and per function): a guest thread
 * switch inside a syscall runs the other thread's game code inside that zone (core hle_pz_game is kept per guest
 * thread since core dmaoff, so a zone now means that thread's own HLE call - but the guest position stays first). Its chain: that
 * function and the functions of r31 and the stack's return addresses (innermost first, distinct). At the window's end
 * the sampler thread maps the addresses to function starts (the dispatch tables, walking back) and logs: the totals and
 * its own cost, the top 40 functions by own samples (with their top callers), the top 40 by inclusive samples (in the
 * chain), the engine roots (vita/ff12_eep.c ROOTS: the innermost root in each chain) and the guest threads.
 * Off (no --eeprof): no thread; the waits' flag is a store on the slow paths only. */
#ifndef FF12_EEP_H
#define FF12_EEP_H

#include <stdint.h>

extern int ff12_eep_hz;                            /* --eeprof N (0: off) */
extern volatile uint8_t ff12_eep_wait;             /* the game thread waits: 1 a present slot, 2 ring 1 room, 3 a store */
#define EEP_W_PRESENT 1
#define EEP_W_RING1 2
#define EEP_W_STORE 3
void ff12_eep_open(long long from);                /* (Vita) a --gsprog window opens / closes (ff12_gsp_tick) */
void ff12_eep_close(uint64_t presents);

#endif
