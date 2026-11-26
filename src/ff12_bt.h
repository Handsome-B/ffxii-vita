/* ff12_bt.h - --bt 1 (hudnat 2026-11-12; Vita debug, default 0): the per-batch cost by stage, by plain timers (not
 * --gsprof zones): each mark adds the time since the last mark to its stage, for the batch class of the flush in
 * progress (0 other GS-model batches, 1 the battle HUD's sheets (--hudcut's H), 2 character batches (native kind 4),
 * 3 other native batches; +4: the same through B2's fast flush). Stages: ff12_gpu_flush's parts (F_*), draw_any_'s
 * (D_*, nested in F_BE), B2's fast flush (F_B2). BT lines every 600 frames (ff12_bt_report). Clock: the process
 * time (us; each read's own cost lands in the stage after it - the CAL stage measures one read). */
#ifndef FF12_BT_H
#define FF12_BT_H
#include <stdint.h>
enum { BT_F_HEAD, BT_F_RT, BT_F_ZB, BT_F_TEX, BT_F_STATE, BT_F_BE, BT_F_MARK, BT_F_B2,
       BT_D_ENTRY, BT_D_SCENE, BT_D_PROG, BT_D_TEXF, BT_D_SETUP, BT_D_UNI, BT_D_DRAW, BT_D_P2, BT_D_TAIL, BT_CAL,
       BT_F_TEXA, BT_F_TEXRT, BT_F_TEXGET, BT_F_TEXP, BT_D_SC1, BT_D_SC2, BT_D_ARENA,
       BT_D_CB, BT_D_CCH, BT_D_EB, BT_D_END, BT_D_RET, BT_D_OUT, BT_D_MSC, BT_D_MSW,
       BT_D_TF4, BT_D_TVM, BT_D_TXS, BT_N };   /* (ui6 S0: d_sc1's --tf4 part, d_texf's tvmemo lookup / view set-up) */   /* (batch 6 G0: draw_any_'s tail split) */
#define BT_NCLS 8
extern int ff12_bt, ff12_bt_in, ff12_bt_cls;
extern uint64_t ff12_bt_t, ff12_bt_acc[BT_NCLS][BT_N], ff12_bt_nb[BT_NCLS];
uint64_t ff12_bt_now(void);
void ff12_bt_report(void);
/* --rtprof 1 (rthreads, Vita debug): the stages SAMPLED instead (no clock): each mark stores the stage just ended and a
   flush's begin its class; the --vif1prof sampler (ff12_v1p.c) counts them. BT_N: a flush's head (no mark yet),
   BT_N + 1: outside the flushes */
extern int ff12_bt_samp;
extern volatile uint8_t ff12_bt_sl, ff12_bt_scls;
static inline void ff12_bt_mark(int st)
{
    if (!ff12_bt_in) { if (ff12_bt_samp) ff12_bt_sl = (uint8_t)st; return; }
    uint64_t t = ff12_bt_now();
    ff12_bt_acc[ff12_bt_cls][st] += t - ff12_bt_t;
    ff12_bt_t = t;
}
static inline void ff12_bt_begin(int cls)          /* a flush begins (cls: its class) */
{
    if (ff12_bt <= 0) { if (ff12_bt_samp) { ff12_bt_scls = (uint8_t)cls; ff12_bt_sl = BT_N; } return; }
    ff12_bt_in = 1; ff12_bt_cls = cls; ff12_bt_nb[cls]++;
    uint64_t t0 = ff12_bt_now();
    ff12_bt_t = ff12_bt_now();                     /* (calibration: one read) */
    ff12_bt_acc[cls][BT_CAL] += ff12_bt_t - t0;
}
static inline void ff12_bt_tail(int *st) { ff12_bt_mark(*st); }   /* (draw_any_'s return) */
static inline void ff12_bt_end(int *st) { if (ff12_bt_in) { ff12_bt_mark(*st); ff12_bt_in = 0; } else if (ff12_bt_samp) ff12_bt_sl = BT_N + 1; }
#endif
