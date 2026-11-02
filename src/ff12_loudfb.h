/* ff12_loudfb.h - --loudfb N: loud fallbacks. A registry of named counters, one per fallback event ("a native path did
 * not take this, so it went somewhere slower or different"); the counters are the ones the stats lines already keep,
 * registered by address (no second count, nothing on the hot paths). Once a second (the Vita's status block; the host
 * every 60 vblanks) ff12_loudfb.c compares them with the last look:
 *   --loudfb 0 (host default): nothing.
 *   --loudfb 1 (Vita default): a counter that moved shows on the Vita's screen in magenta for ~5 s ("FALLBACK <name>
 *              +<count in this sighting>"), the most recent first, at most 3 lines; each sighting's first move is
 *              logged with its frames ("LOUDFB f<frame> (moved after f<frame>): <name> +n, total t"), so it can be
 *              found in the log and replayed from the input recording; LOUDFB summary lines at the end.
 *   --loudfb 2: as 1, and the screen lists every counter that is not 0 (total, + this sighting).
 * Display only: no guest state, no virtual time; the scan reads integers once a second.
 *
 * Registering a counter (any integer of 1, 2, 4 or 8 bytes with a fixed address):
 *   FF12_FB(id, "nchar: left to original (extra chain)", nc[N_FB_C8])   at file scope, after the counter;
 * for a function-local counter, move it to file scope first. Names: the Vita's 3x5 font has 0-9 A-Z . % : / - ( ) + = ,
 * _ and the blank (lower case is shown as upper case); keep them under ~45 characters.
 * Level 2 (later: pink-tinted draws): ff12_fb_hot(id) says whether a counter moved in the current sighting window. */
#ifndef FF12_LOUDFB_H
#define FF12_LOUDFB_H
#include <stdint.h>

extern int ff12_loudfb;                            /* --loudfb N (FF12_DEF_LOUDFB) */
int ff12_fb_add(const char *name, const volatile void *ctr, int bytes);   /* the counter's id, -1 if the table is full */
int ff12_fb_hot(int id);                           /* 1: it moved within the last ~5 s */
void ff12_fb_tick(void);                           /* (the host: from the VIF1 side's vblank; the Vita: the status block) */
void ff12_fb_report(void);                         /* (end of run: LOUDFB summary) */

#define FF12_FB(id, name, ctr) \
    static void __attribute__((constructor)) ff12_fb_reg_##id(void) { ff12_fb_add(name, &(ctr), (int)sizeof(ctr)); }

#endif
