/* ff12_prod.h - debug (agent census2, 2026-11-01): the PRODUCER of the graphics work - the game renderer (a hooked
 * builder) whose DMA chains / records the VIF1 and GS threads are working on, for the profilers.
 *
 * The game's thread keeps ff12_prod_g: the innermost hooked builder running now (pack_main.c's builder hooks open a
 * scope: env draw by pass, character object / builder, shadow light masks, casters, projection, UI stage, effect
 * draw, env cull). Its ring-1 records carry it (Vita, vita/ff12_gfxq.c: bits 16-23 of an R_DATA / R_CENV record's
 * `a`), and the VIF1 thread keeps the producer of the record it works on in ff12_prod_v (sticky over DMA tags).
 * On the host the VIF1 work runs inside the game's kick: FF12_PROD_V is ff12_prod_g.
 * Users:
 *   --vif1prof with --v1mem 16 (sampled): each sample counted by (producer, zone): VIF1PROF ... PRODUCER lines;
 *     the program list's slots are keyed by (image, entry, producer);
 *   --gsprog: the GS-side sources (program slots) keyed by (image, entry, producer) as well, a DIRECT / PATH3
 *     transfer named after the last program run for ITS producer: the rows read "... [env0]";
 *   --eeprof: each game-thread sample's producer: GSPROG ... EEPROF producers line (inclusive guest time of the
 *     hooked builders).
 * Nothing here changes guest state: a byte store at each hook's entry and exit. */
#ifndef FF12_PROD_H
#define FF12_PROD_H
#include <stdint.h>

enum {
    PR_NONE,        /* no hooked builder: object system (E4 68da417e ...), post copies, DOF, layers, stage hooks, 2D
                       module outside the UI stage, frame setup (named by program / source in the profiles) */
    PR_ENV0,        /* fn_002694f8 env draw, pass 0 */
    PR_ENV1,        /* fn_002694f8 env draw, pass 1 and later (late / translucent, fn_0025f300) */
    PR_CHAR,        /* fn_001a01d0 / fn_0019e198 character object / builder (outside the shadow system) */
    PR_LMASK,       /* fn_00380710 the shadow system: light-mask clears, blur, channel shuffle (outside casters / proj) */
    PR_CASTER,      /* fn_0037f5f8 a shadow caster's silhouette (its builder calls) */
    PR_PROJ,        /* fn_0026c510 the shadow projection onto the static receivers (f66ab@6e8) */
    PR_UI,          /* fn_00325040 the UI stage (UI root: textures, font atlas, HUD, text, minimap, menus) */
    PR_FX,          /* fn_002c9a80 an effect's draw (particles / sprites, their texture uploads) */
    PR_CPASS,       /* fn_001a3d50 the character pass outside its objects (GS context, pool walk) */
    PR_ENVCULL,     /* fn_00267ad8 env cull (game update; VU0, no kicks expected) */
    PR_PFLUSH,      /* fn_0028a7c8 the effects' particle packet flush (lane PREC census only: FF12_PRECCEN, ff12_prec.c) */
    PR_N
};
#define FF12_PROD_NAMES { "other", "env0", "env1", "char", "lmask", "caster", "proj", "ui", "fx", "cpass", "envcull", "pflush" }

extern volatile uint8_t ff12_prod_g;               /* the game's thread: the innermost hooked builder now */
extern volatile uint8_t ff12_prod_v;               /* Vita: the VIF1 thread's record's producer */
#ifdef HLE_VITA
#define FF12_PROD_V ((unsigned)ff12_prod_v)
#else
#define FF12_PROD_V ((unsigned)ff12_prod_g)
#endif
static inline void ff12_prod_end(const uint8_t *p) { ff12_prod_g = *p; }
/* a builder hook's scope: the producer `p` while the hook runs, the one before restored at its exit */
#define PROD_SCOPE(p) uint8_t prod_prev_ __attribute__((cleanup(ff12_prod_end))) = ff12_prod_g; ff12_prod_g = (uint8_t)(p)
const char *ff12_prod_name(unsigned p);

#endif
