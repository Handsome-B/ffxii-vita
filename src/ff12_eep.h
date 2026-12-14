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

extern int ff12_eep_loops;                         /* --eeprofloops N: the top N loop addresses (the back-edge position now) */
extern int ff12_eep_guest;                       /* (bazaar) --eeprofguest N: plain guest code's top N functions by stage */
extern int ff12_eep_guest_loops;                 /* (bazaar) --eeprofguestloops 1: that table by loop address */
extern int ff12_eep_top;                           /* --eeproftop N: own-time functions listed (default 40) */
extern int ff12_eep_lite;                          /* --eeproflite 1: windows without the GS side's --gsprog stats (ff12_gsp.c) */
extern int ff12_eep_hz;                            /* --eeprof N (0: off) */
extern volatile uint8_t ff12_eep_wait;             /* the game thread waits: 1 a present slot, 2 ring 1 room, 3 a store */
#define EEP_W_PRESENT 1
#define EEP_W_RING1 2
#define EEP_W_STORE 3
/* the pack's stage inside the DMA model (reported per window as "EEPROF dma"): one store at each door, kept with or
   without --eeprof */
extern volatile uint8_t ff12_eep_sub;
#define EEP_S_VIF0 1                               /* VIF0 commands (unpack, MPG) */
#define EEP_S_VU0 2                                /* a VU0 micro program (MSCAL) */
#define EEP_S_VU0ID 3                              /* VCALLMS: which image is loaded (memcmp) */
#define EEP_S_GFXQ 4                               /* VIF1 / GIF transfer to the graphics thread's ring */
#define EEP_S_CENV 5                               /* --cenv: a plain env mesh's REF */
#define EEP_S_NOTE 6                               /* --vif1fast: the chunk's content */
#define EEP_S_GFXDO 7                              /* a transfer done on this thread */
#define EEP_S_CACHE 8                              /* --cchar3 / --uicache: the REF data cache's lookup */
#define EEP_S_COPY 9                               /* the ring put's copy of the data */
#define EEP_S_QWAIT 10                             /* the ring put's waits for room and wake-ups (semaphores) */
/* --ncull (ff12_ncull.c): the native environment cull's parts (in any HLE zone: reported as "EEPROF ncull") */
#define EEP_S_NC_SETUP 11                          /* set-up: camera copies, views, fade groups, materials, matrices */
#define EEP_S_NC_ITEM 12                           /* the item loop: tests, pass lists, last seen */
#define EEP_S_NC_XF 13                             /* its depth / node transforms (w lane; the full one when needed) */
#define EEP_S_NC_LOD 14                            /* its LOD picks */
#define EEP_S_NC_BB 15                             /* its billboard kinds 1-4 (matrix products) */
#define EEP_S_NC_ANIM 16                           /* its animated instances (VU0 micro call) */
#define EEP_S_NC_PACK 17                           /* the box tests' packets */
#define EEP_S_NC_BOX 18                            /* --ncull 5: the box codes in C */
#define EEP_S_NC_SEND 19                           /* the guest's swap / sync / send calls of a group not run on VU0 */
#define EEP_S_NC_LAST 20                           /* the same for a group run on VU0 (the last; all with --ncull 1) */
/* --nenv (ff12_nenv.c): the native env pass's parts on the game thread (reported as "EEPROF nenv") */
#define EEP_S_NE_BEGIN 21                          /* the caches' set-up: map check, rotating whole-data checks */
#define EEP_S_NE_TEX 22                            /* the items' textures (descriptor, --cenvn's cache) */
#define EEP_S_NE_MESH 23                           /* the items' meshes (--cenv's cache) */
#define EEP_S_NE_ITEM 24                           /* the item loop's state, colours, GS registers, matrices */
#define EEP_S_NE_EMIT 25                           /* the record (copies, ring put) */
#define EEP_S_NE_SIDE 26                           /* what the original leaves; the charge */
#define EEP_S_NCH_BUILD 27                         /* --nchar: the native builder (its own code) */
#define EEP_S_NCH_HELP 28                          /* its guest helper calls */
#define EEP_S_NCH_REC 29                           /* the record's build */
#define EEP_S_NCH_PUT 30                           /* the record's hand-on (ring 1 put) */
#define EEP_S_NA_HEAD 31                           /* --nanim: the bone loop: order list, parent, the previous bone's stores */
#define EEP_S_NA_LOAD 32                           /* its inputs (and their clamp test) */
#define EEP_S_NA_MATH 33                           /* its products */
#define EEP_S_NA_ANIM 34                           /* --nanim: the animation sampling (native, own code) */
#define EEP_S_NA_GUEST 35                          /* --nanim: the animation's guest calls (key decoders, bone set-up) */
#define EEP_S_NA_EUL 36                            /* --nanim: the animation's Euler sin / cos, micro call, deferred stores */
#define EEP_S_NE_VIS 37                            /* --nvis 16: the env pass's own visibility */
#define EEP_S_NA_ORIG 38                           /* (crowd2) --nanim: fn_001a4be8's calls the native path does not take (the original) */
#define EEP_S_C2_OBJ 39                            /* (crowd2) ff12_c2.c's wrappers: fn_00259998 */
#define EEP_S_C2_BPASS 40                          /* fn_001b0f48 */
#define EEP_S_C2_REC 41                            /* fn_001af1a8 */
#define EEP_S_C2_AI 42                             /* fn_001f9ff0 */
#define EEP_S_C2_3DA 43                            /* fn_003da670 */
#define EEP_S_C2_APASS 44                          /* fn_002633d0 */
#define EEP_S_NCH_TEX 45                           /* (crowd2) --nchar's builder: its textures / CLUTs part */
#define EEP_S_NCH_BAT 46                           /* its batches */
#define EEP_S_NCH_PAL 47                           /* the record: the bone matrix palette */
#define EEP_S_NCH_WORDS 48                         /* the record: CNTs and small REFs as VIF words */
#define EEP_S_NCH_GT 49                            /* (raba) --nchar 3 record: the chunk checks (gt_get) */
#define EEP_S_NCH_SEND 50                          /* (raba) --nchar 3 record: its send (ob_send) */
#define EEP_S_NC_IHEAD 51                          /* (b3k --ncsz 1) the ncull item loop's parts: head (back-edge, record, early exits) */
#define EEP_S_NC_INODE 52                          /* (--ncsz 1) the per-node depth byte (flag bit 30) */
#define EEP_S_NC_IINST 53                          /* (--ncsz 1) instance +0x58, the LOD level's look-up */
#define EEP_S_NC_IDEPTH 54                         /* (--ncsz 1) the depth test (its transforms: "transforms") */
#define EEP_S_NC_ILIST 55                          /* (--ncsz 1) pass list, listed record, last seen */
#define EEP_S_NC_IBE 56                            /* (--ncsz 1) the item's loop back-edge (its slow path: safe point, interrupts) */
#define EEP_S_NC_ILAST 57                          /* (--ncsz 1) the last item seen per node group */
#define EEP_S_NC_INI 58                            /* (--ncsz 1) the item snapshots' check (ni_ok: a 256-item slice a call) */
#define EEP_S_NC_IISH 59                           /* (--ncsz 1) the instance words' check (ish_begin: a 256-item slice a call) */
#define EEP_S_KICK 60                              /* (lane NC) the packet kick hook fn_0025d518 (ff12_c_kick): its own checks */
#define EEP_S_KICK_UI 61                           /* (lane NC) its UI stage paths (records, --uiskip, --uikick) */
#define EEP_S_KICK_DEFER 62                        /* (lane NC) --nchar's deferred kick */
#define EEP_S_KICK_SHUF 63                         /* (lane NC) --shufhle's native sweep kick */
#define EEP_S_KICK_UPALL 64                        /* (lane NC) --upall's chunk as records */
#define EEP_S_KICK_ORIG 65                         /* (lane NC) the original kick (fn_00266b78, the DMA model: its own stages) */
#define EEP_S_NCH_D868 66                          /* (lane NREC) --nchar: nb_d868 (the skin group's packets) inside the batches */
#define EEP_S_NCH_DC40 67                          /* (lane NREC) --nchar: nb_dc40 (the material's packets) inside the batches */
#define EEP_S_NCH_MTAG 68                          /* (lane NREC) --nchar: the batch's matrix tags (the q4 per bone matrix) */
#define EEP_S_NE_HEAD 69                           /* (lane NENVLOOP) --nenv item loop: the item's head (records, mesh table, prefetch) */
#define EEP_S_NE_TDESC 70                          /* (NENVLOOP) its texture descriptor (t_desc: animation frame) */
#define EEP_S_NE_MORPH 71                          /* (NENVLOOP) morph meshes: the vertices made (morph_dyn past the key) */
#define EEP_S_NE_MHASH 72                          /* (NENVLOOP) morph meshes: the sample hash + kept lookup */
#define EEP_S_NE_LIT 73                            /* (NENVLOOP) lit / gloss meshes: lt_get */
#define EEP_S_NE_MAT 74                            /* (NENVLOOP) the matrix set / material (header inputs) */
#define EEP_S_NE_COL 75                            /* (NENVLOOP) VU 3: the item colour */
#define EEP_S_NE_LEMIT 76                          /* (NENVLOOP) lit items' l_emit */
#define EEP_NSUB 77
#define EEP_SUBC(x) __attribute__((cleanup(ff12_eep_sub_restore))) uint8_t eep_subc_prev_ = ff12_eep_sub; ff12_eep_sub = (x)
static inline void ff12_eep_sub_restore(uint8_t *p) { ff12_eep_sub = *p; }
#define EEP_SUB(x) uint8_t eep_sub_prev_ = ff12_eep_sub; ff12_eep_sub = (x)
#define EEP_SUB_END() (ff12_eep_sub = eep_sub_prev_)
void ff12_eep_open(long long from);                /* (Vita) a --gsprog window opens / closes (ff12_gsp_tick) */
void ff12_eep_close(uint64_t presents);

#endif
