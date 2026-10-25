/* ff12_icount.h - host debug FF12_ICOUNT (src/host/ff12_icount.c): instructions of the GS-thread and VIF1-thread work,
   counted around each piece (ICW: acc += the piece's instructions, cnt += 1). Nothing on the Vita. */
#ifndef FF12_ICOUNT_H
#define FF12_ICOUNT_H
#include <stdint.h>
#ifndef HLE_VITA
extern int ff12_ic_on;
int ff12_ic_state(void);
uint64_t ff12_ic_read(void);
extern uint64_t ff12_ic_gs, ff12_ic_all, ff12_ic_disp, ff12_ic_pair, ff12_ic_n_gs, ff12_ic_n_all, ff12_ic_n_disp, ff12_ic_be,
                ff12_ic_n_be;
extern uint64_t ff12_ic_cenv, ff12_ic_n_cenv, ff12_ic_note, ff12_ic_n_note, ff12_ic_pg, ff12_ic_n_pg, ff12_ic_vif0, ff12_ic_n_vif0, ff12_ic_cenvdo,
                ff12_ic_n_cenvdo;   /* (DMA model parts) */
#define ICW(acc, cnt, x) do { if (ff12_ic_on && ff12_ic_state()) { uint64_t i_ = ff12_ic_read(); x; \
                                  acc += ff12_ic_read() - i_ - ff12_ic_pair; cnt++; } else { x; } } while (0)
#else
#define ICW(acc, cnt, x) do { x; } while (0)
#endif
#endif
