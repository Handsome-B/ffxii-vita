/* ff12_uin5.c - uinat5 (S4, 2026-11-23; work/uinat2/PLAN.md "S4"): the UI's game-thread side.
 *
 * Hooks (hooks.def, uinat5): fn_002415b0 (a character's class: the strings of group a0 in the table [0x00574494] or,
 * with a2 != 0, [0x00574498] scanned for byte a1; returns the group string's first byte, or 0) and fn_003e3e00 (a
 * quadword copy loop: a2 quadwords from a1 to a0). Pass-throughs unless a switch below is on.
 *
 * --uix2 M (DEBUG cost bound, default 0; same picture, extra work): while the UI stage runs (producer ui), the function
 *   is run a second time after the first (its inputs untouched by the first; back-edge count, place and virtual time
 *   put back, no interrupt taken inside): bit 0 fn_002415b0, bit 1 sceVu0MulMatrix fn_0045c960 (ff12_nfast.c), bit 2
 *   fn_003e3e00 (only when its ranges do not overlap). The speed lost is that function's cost on the device.
 * Host census FF12_U5CEN=1: fn_002415b0's calls, bytes scanned and table words checked against their first-seen
 *   values (is the table static?), logged every 600 vblanks. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_prod.h"
#include "ff12_u5t.h"
#include <time.h>
#ifdef HLE_VITA
#include <psp2/kernel/processmgr.h>
#endif

typedef uint32_t u32;
typedef uint64_t u64;

int ff12_uix2;                                     /* --uix2 M (pack_main.c) */
extern uint32_t hle_backedge_count;
extern int hle_in_intr;

/* the second run of a function: counters, place and virtual time as after the first */
typedef struct { u32 bec, wh; u64 vt, sb; int ii; } X2;
static inline void x2_begin(X2 *s) { s->bec = hle_backedge_count; s->wh = hle_where; s->vt = hle_vtime; s->sb = hle_stat_backedges; s->ii = hle_in_intr; hle_in_intr = 1; }
static inline void x2_end(const X2 *s) { hle_backedge_count = s->bec; hle_where = s->wh; hle_vtime = s->vt; hle_stat_backedges = s->sb; hle_in_intr = s->ii; }
int ff12_uix2_on(int bit) { return (ff12_uix2 & bit) && ff12_prod_g == PR_UI; }
void ff12_uix2_begin(void *s) { x2_begin((X2 *)s); }
void ff12_uix2_end(const void *s) { x2_end((const X2 *)s); }

#ifndef HLE_VITA
static int cen = -1;
static u64 c_calls, c_bytes, c_chk, c_diff, c_tab[2];
static u64 c_last;
#define CW (1u << 16)                              /* table bytes watched from each base */
static uint8_t *c_snap[2];
static u32 c_base[2];
static void cen_call(R5900Ctx *c, u32 grp, u32 alt)
{
    const u32 tb = (u32)hle_mem_read(c, alt ? 0x00574498u : 0x00574494u, 4);
    const int k = alt ? 1 : 0;
    c_calls++;
    if (c_base[k] != tb) { c_tab[k]++; c_base[k] = tb; if (!c_snap[k]) c_snap[k] = malloc(CW); for (u32 i = 0; i < CW; i++) c_snap[k][i] = (uint8_t)hle_mem_read(c, tb + i, 1); }
    /* the scanned extent: the offset word, the group's strings */
    const u32 off = (u32)hle_mem_read(c, tb + grp * 2, 2), g = tb + off;
    u32 n = (u32)hle_mem_read(c, g, 1), p = g + 1, end = g + 1;
    for (u32 s = 0; s < n && end - tb < CW; s++) { while (hle_mem_read(c, end, 1)) end++; end++; }
    (void)p;
    c_bytes += end - g;
    if (end - tb <= CW && grp * 2 + 2 <= CW) {
        c_chk++;
        int d = 0;
        for (u32 a = g; a < end; a++) if ((uint8_t)hle_mem_read(c, a, 1) != c_snap[k][a - tb]) d = 1;
        if ((uint8_t)hle_mem_read(c, tb + grp * 2, 1) != c_snap[k][grp * 2] || (uint8_t)hle_mem_read(c, tb + grp * 2 + 1, 1) != c_snap[k][grp * 2 + 1]) d = 1;
        if (d) { c_diff++; if (c_diff < 20) LOG("U5CEN f%llu: fn_002415b0 table %08x group %u: bytes differ from the first seen\n", (unsigned long long)hle_frame, tb, grp); }
    }
    if (hle_frame >= c_last + 600) {
        c_last = hle_frame;
        LOG("U5CEN f%llu: fn_002415b0 calls %llu, bytes scanned %llu (%.1f a call), checked %llu, differing %llu; table bases seen %llu / %llu (now %08x / %08x)\n",
            (unsigned long long)hle_frame, (unsigned long long)c_calls, (unsigned long long)c_bytes, c_calls ? (double)c_bytes / c_calls : 0.0,
            (unsigned long long)c_chk, (unsigned long long)c_diff, (unsigned long long)c_tab[0], (unsigned long long)c_tab[1], c_base[0], c_base[1]);
    }
}
#endif

void GUEST_FN(ff12_u5_chcls)(R5900Ctx *c);
HLE_FN(ff12_u5_chcls)
{
    U5T(U5T_CHCLS);
#ifndef HLE_VITA
    if (cen < 0) { const char *e = getenv("FF12_U5CEN"); cen = e ? atoi(e) : 0; }
    if (cen) cen_call(c, (u32)c->r[4].d[0] & 0xffffu, (u32)c->r[6].d[0] != 0);
#endif
    GUEST_FN(ff12_u5_chcls)(c);
    if (ff12_uix2_on(1)) { X2 s; x2_begin(&s); u64 r2 = c->r[2].d[0], r3 = c->r[3].d[0]; GUEST_FN(ff12_u5_chcls)(c); c->r[2].d[0] = r2; c->r[3].d[0] = r3; x2_end(&s); }
}
void GUEST_FN(ff12_u5_qcpy)(R5900Ctx *c);
HLE_FN(ff12_u5_qcpy)
{
    U5T(U5T_QCPY);
    const u32 d = (u32)c->r[4].d[0], s = (u32)c->r[5].d[0], n = (u32)c->r[6].d[0];
    GUEST_FN(ff12_u5_qcpy)(c);
    if (ff12_uix2_on(4) && n && n < 0x10000u && (d + n * 16 <= s || s + n * 16 <= d)) { X2 x; x2_begin(&x); GUEST_FN(ff12_u5_qcpy)(c); x2_end(&x); }
}

/* --u5t (ff12_u5t.h) */
int ff12_u5t;
static u64 t_acc[U5T_N], t_cnt[U5T_N], t_last, t_f0;
static uint8_t t_stk[64];
static int t_sp;
static inline u64 t_now(void)
{
#ifdef HLE_VITA
    return (u64)sceKernelGetProcessTimeWide() * 1000u;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (u64)t.tv_sec * 1000000000ull + (u64)t.tv_nsec;
#endif
}
static void t_report(void)
{
    static const char *nm[U5T_N] = {"stage", "font", "icons", "textures", "hud", "2d", "text", "node walker", "sprite list",
                                    "batch end", "direct", "other kinds", "kick", "chcls", "qcopy", "mulmatrix", "uiup", "kick: vif chunk",
                                    "kick: ref chunk", "list: sprites", "list: gauges", "list: cb4", "list: cb5", "list: cb9"};
    const double vb = (double)(hle_frame - t_f0);
    char l[2000]; int o = 0; double tot = 0;
    for (int k = 0; k < U5T_N; k++) tot += (double)t_acc[k];
    o += snprintf(l + o, sizeof l - o, "U5T f%llu (ms a vblank, own time): all %.3f;", (unsigned long long)hle_frame, tot / 1e6 / vb);
    for (int k = 0; k < U5T_N; k++)
        o += snprintf(l + o, sizeof l - o, " %s %.3f (%.1f)", nm[k], (double)t_acc[k] / 1e6 / vb, (double)t_cnt[k] / vb);
    LOG("%s\n", l);
    memset(t_acc, 0, sizeof t_acc); memset(t_cnt, 0, sizeof t_cnt);
    t_f0 = hle_frame;
}
int ff12_u5t_push(int id)
{
    if (id > U5T_TEXT && !t_sp) return 0;
    if (t_sp >= 64) return 0;
    const u64 n = t_now();
    if (t_sp) t_acc[t_stk[t_sp - 1]] += n - t_last;
    else if (id == U5T_STAGE && hle_frame >= t_f0 + 600) { if (t_f0) t_report(); else t_f0 = hle_frame; }
    t_last = n;
    t_stk[t_sp++] = (uint8_t)id;
    t_cnt[id]++;
    return 1;
}
void ff12_u5t_pop(int *tok)
{
    if (!*tok || !t_sp) return;
    const u64 n = t_now();
    t_acc[t_stk[t_sp - 1]] += n - t_last;
    t_last = n;
    t_sp--;
}
