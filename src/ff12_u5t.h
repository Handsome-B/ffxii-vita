/* ff12_u5t.h - uinat5 (S4) debug --u5t 1 (default 0; with --uiskipm 64): the UI stage's game-thread time split by its
 * parts and the hooked functions inside them, each charged its own time (nested hooks charged to themselves), as ms
 * a vblank every 600 vblanks ("U5T" line; ff12_uin5.c). Off: one load and branch per hook. */
#ifndef FF12_U5T_H
#define FF12_U5T_H
extern int ff12_u5t;
int ff12_u5t_push(int id);                         /* id 0..6 open a split (the stage, its parts); others only inside one */
void ff12_u5t_pop(int *tok);
#define U5T(id) int u5t_tok_ __attribute__((cleanup(ff12_u5t_pop))) = ff12_u5t ? ff12_u5t_push(id) : 0
enum { U5T_STAGE, U5T_FONT, U5T_ICONS, U5T_TEX, U5T_HUD, U5T_2D, U5T_TEXT, U5T_NODE, U5T_SLIST, U5T_SEND, U5T_DIRECT,
       U5T_KIND, U5T_KICK, U5T_CHCLS, U5T_QCPY, U5T_MULMAT, U5T_UIUP, U5T_KVIF, U5T_KREF, U5T_SL2, U5T_SL7, U5T_SL4,
       U5T_SL5, U5T_SL9, U5T_N };
#endif
