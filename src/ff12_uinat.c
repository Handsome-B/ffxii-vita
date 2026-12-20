/* ff12_uinat.c - the native UI renderer, stage 1 (agent uinat, 2026-11-15; work/uinat/UINAT.md): the 2D module's draw
 * leaves off the game thread's packet path.
 *
 * The 2D module (fn_00333310 <- the UI stage fn_00325040: the battle HUD, party panel, combat log, charge bar, menus)
 * walks its node tree (fn_003335e0) and draws each node's sprite list (fn_00330f48). A run of plain sprites is one
 * "sprite batch": fn_0032cd68 opens it in the scratchpad packet (a header for VU1: the node's matrix, its TEX1, a colour
 * scale, a GIF tag pair), fn_0032d430 appends each sprite (TEX0, TEX2 or NOP, TEX1, CLAMP, 4 vertices as integers),
 * fn_0032cea8 closes it (the last sprite marked, TEST / ALPHA, MSCAL 0xa10) and kicks it (fn_0032b308 -> fn_0025d518:
 * the DMA model, the MFIFO ring, the VIF1 side's UNPACKs and the VU1 expander at a10, its XGKICK into the GS). Between
 * nodes the module sets the GS scissor through a 2-quadword DIRECT chunk of its own kick (fn_00328b10).
 *
 * --uinat N (default 0; host FF12_UINAT):
 *   bit 0 (1): the sprite batches made here: the three leaves run as C, reading what the originals read when they read
 *     it, and the batch goes to the VIF1 side as one record (in DMA order, ring 1 on the Vita) - no packet writes, no
 *     kick, no DMA walk or ring copy, no UNPACK. Nothing in the scratchpad or the packet halves is written.
 *   bit 1 (2): the 2D DIRECT chunks (fn_00328b10: scissors) taken the same way: their quadwords to the VIF1 side as
 *     a record item, the chunk not kicked.
 *   bit 2 (4): the VIF1 side expands a sprite batch itself (the VU1 program at a10 as C: the same float operations in
 *     the same order as its translation, ff12_vu1_*.c; the GIF packet into the GS path as the XGKICK would hand it on).
 *     Without it the batch runs as the VIF codes the original chunk holds (NOP NOP FLUSH UNPACK header+sprites, FLUSHE
 *     UNPACK 3 @0xf0, FLUSHE MSCAL 0x142) through the VIF1 interpreter: the translated VU1 program draws it.
 *     The expander is used only while micro memory holds that program (its words at 0xa10..0x1028 checked by hash
 *     after each change of micro memory); else the VIF codes (counted, loud).
 *   Left to the original (counted, loud): a batch opened while the 2D module is not active ([0x004b72c4] = 0), a
 *     sprite or close for another packet context than the open batch, more than UB_MAX sprites.
 *   bit 6 (64): every other UI stage chunk made of CNT tags (VIF codes and inline data: the other batch kinds, text,
 *     gradients, the minimap ...) goes to the VIF1 side as a record of its VIF words, not kicked (fn_0025d518's half
 *     swap done here): no DMA model, MFIFO ring or MMIO; the VIF1 interpreter runs the same words. Chunks with REF tags
 *     (IMAGE data by reference) are kicked as before (counted).
 *   bit 5 (32): the expanded batches go to the GS as UI-family kicks (--uinative's packet path, CLUT loads owed by
 *     name; with --hudrv 1 their CLAMP / CLAMP draws open per-vertex rectangle batches) whatever micro memory's image.
 *   bit 7 (128): GPU layer - a native sprite's CLAMP / CLAMP draw sampled point takes the per-vertex rectangle key
 *     (0 .. size - 1: the same clamp) and may begin such a batch, so the REGION_CLAMP sprites around it join it.
 *   bit 3 (8): MEASUREMENT ONLY - the expanded batches are not handed to the GS (the sprites missing).
 *   bit 8 (256): the three leaves called straight from guest code (not from a sprite list made here: the license
 *     board's grid in menu overlay 1, the sprite lists' guest item callbacks) made native the same way (see
 *     ff12_uin_sbeg below).
 * Host check FF12_UINAT_CHECK=1 (with --uinat 1 or 5): the originals run (packets, kicks); the batch is captured here
 *   beside them and expanded as bit 2 would, and each XGKICK of the a10 program is compared with that expansion (the
 *   GS-visible bits: A+D data and register, tags, RGBA bytes, UV 14 bits, XYZ / Z / F / ADC); mismatches logged.
 *
 * Exactness: the record holds every input the VU1 program reads (bar the never-written words of the packet, which
 * only reach bits the GS does not read). The VIF1 side applies the chunk's VIF state effects (MSCAL: TOP / ITOP /
 * double buffer) as the interpreter would. Not applied: VU1 data memory (the UNPACKs and the program's output area) and
 * the program's VU registers - nothing that runs after the UI reads them before writing them (checked by frames). */
#include "ff12_defaults.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_loudfb.h"
#include "ff12_prod.h"
#include "ff12_eep.h"
#include "ff12_u5t.h"

typedef uint32_t u32;
typedef uint64_t u64;

#ifndef FF12_DEF_UINAT
#define FF12_DEF_UINAT 0
#endif
int ff12_uinat_opt = -1;                           /* --uinat N (pack_main.c); -1: host FF12_UINAT */
static int un_mode = -1, un_check;
int ff12_uinrv;                                    /* (--uinat bit 7: the GPU layer's per-vertex rectangle rule) */
int ff12_uinat(void)
{
    if (un_mode >= 0) return un_mode;
    const char *e = getenv("FF12_UINAT");
    un_mode = ff12_uinat_opt >= 0 ? ff12_uinat_opt : e ? atoi(e) : FF12_DEF_UINAT;
    ff12_uinrv = (un_mode & 128) != 0;
#ifndef HLE_VITA
    { const char *c = getenv("FF12_UINAT_CHECK"); un_check = c && atoi(c); }
#endif
    if (un_mode) LOG("UINAT: --uinat %d: the 2D module's%s%s made natively%s%s\n", un_mode, (un_mode & 1) ? " sprite batches" : "",
                     (un_mode & 2) ? " and DIRECT chunks" : "", (un_mode & 4) ? ", the VIF1 side expands them" : "",
                     un_check ? " (CHECK: the originals run, each XGKICK compared)" : "");
    return un_mode;
}

static inline u64 gd(u32 a) { u64 v; memcpy(&v, hle_ram + (a & (HLE_RAM_SIZE - 1)), 8); return v; }
#ifndef HLE_VITA
#include <time.h>
static uint64_t un_tns(void) { struct timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
static uint64_t un_t[4];                           /* (host) ns: node walk (top-level, inclusive), sprite lists (inclusive), type 4/5/9 guest calls */
static int un_depth, un_sl;
#endif
static inline void sd_(u32 a, u64 v) { memcpy(hle_ram + (a & (HLE_RAM_SIZE - 1)), &v, 8); }
static inline int32_t shv(u32 a) { return (int16_t)gh(a); }

/* ------------------------------------------------------------------ the record (game thread -> VIF1 side) */
/* items, each 16-byte aligned: a 16-byte head {kind, nb (bytes after the head), 0, 0} then its bytes */
enum { UI_SPR = 1, UI_DIRECT = 2, UI_VIF = 3, UI_REF = 4 };
#define UB_MAX 64                                  /* sprites in one batch (the module closes at 12) */
typedef struct {                                   /* one sprite as fn_0032d430 writes it, the VU1 program's inputs */
    u64 tex0;                                      /* qw0: data, reg 6; flags (word 3: bit 0 last, bit 1 scaled) */
    u32 flags, q1r;                                /* qw1: data q1d, register q1r (0x16 TEX2_1 or 0x7f) */
    u64 q1d;
    u64 clamp;                                     /* qw3: CLAMP_1 */
    u32 z;                                         /* the XYZ quadwords' word 2 (state + 0x70 at the call) */
    u32 uvf;                                       /* the first UV quadword's word 2 (flags before the close's mark) */
    int32_t u0, u1, v0, v1, x0, x1, y0, y1;
    uint8_t rgba[16];                              /* the 4 vertices' colours (bytes) */
} USpr;
typedef struct {
    u32 prim, n;                                   /* PRIM (0x154 / 0x15c), sprites */
    u32 mat[16];                                   /* header qw0-3: the matrix (state + 0x00 .. 0x3f), raw words */
    u64 tex1;                                      /* header qw4: TEX1_1 (state + 0x88) */
    int32_t csc[4];                                /* header qw5: the colour scale (lh state+0x5a x3, lh state+0x58) */
    u64 test, alpha;                               /* at the close: state + 0x80, + 0x78 */
} UHead;

#define REC_CAP 65536
static uint8_t rec_buf[REC_CAP] __attribute__((aligned(16)));
static u32 rec_n;                                  /* bytes queued (game thread) */
static uint64_t un_st[16];                         /* 0 batches native, 1 sprites, 2 DIRECT chunks native, 3 records,
                                                      4 fallback: module inactive, 5 fallback: other context, 6 fallback:
                                                      too many sprites, 7 empty batches, 8 VIF1: expanded, 9 VIF1: VIF
                                                      codes, 10 VIF1: program not at a10 (VIF codes), 11 check: kicks
                                                      compared, 12 check: bad, 13 check: expected but no kick */
FF12_FB(uin_inact, "uinat: 2d batch while module inactive", un_st[4])
FF12_FB(uin_ctx, "uinat: sprite for another context", un_st[5])
FF12_FB(uin_many, "uinat: sprite batch too long", un_st[6])
FF12_FB(uin_prog, "uinat: a10 program not loaded (vif codes)", un_st[10])
FF12_FB(uin_bad, "uinat: check mismatch", un_st[12])

void ff12_uin_do(const void *rec, uint32_t nb, uint64_t frame);
int ff12_gfxq_uin(const void *rec, uint32_t nb) __attribute__((weak));   /* vita/ff12_gfxq.c: ring 1 */
extern int ff12_gfxq_on;
/* the queued items to the VIF1 side (before any other transfer, at the UI stage's end) */
/* --uinring 1 (batch 3 H4, default 0; the Vita's threads only): the items written straight into ring 1's open R_UIN
   item (vita/ff12_gfxq.c ff12_gfxq_uin_alloc), not into rec_buf and copied at the flush: the same bytes in the same
   order. An item too large for a ring item (> ~16 KB) goes through rec_buf as before; the older kind is flushed first */
int ff12_uinring = FF12_DEF_UINRING;
uint8_t *ff12_gfxq_uin_alloc(uint32_t need) __attribute__((weak));
void ff12_gfxq_uin_end(void) __attribute__((weak));
extern int ff12_gfxq_uin_live __attribute__((weak));
static void buf_flush(void)
{
    if (!rec_n) return;
    un_st[3]++;
    if (!(ff12_gfxq_on && ff12_gfxq_uin && ff12_gfxq_uin(rec_buf, rec_n))) ff12_uin_do(rec_buf, rec_n, hle_frame);
    rec_n = 0;
}
void ff12_uin_flush(void)
{
    if (ff12_uinring > 0 && ff12_gfxq_uin_end) ff12_gfxq_uin_end();   /* (H4: at most one of the two holds items) */
    buf_flush();
}
int ff12_uin_pending(void) { return rec_n != 0 || (ff12_uinring > 0 && &ff12_gfxq_uin_live && ff12_gfxq_uin_live); }
static int rec_ring;                               /* (uinat5) the last rec_item is in ring 1 (stays put until run) */
static uint8_t *rec_item(u32 kind, u32 nb)
{
    u32 need = 16 + ((nb + 15) & ~15u);
    if (ff12_uinring > 0 && ff12_gfxq_on && ff12_gfxq_uin_alloc) {   /* (H4) */
        if (rec_n) buf_flush();
        uint8_t *h = ff12_gfxq_uin_alloc(need);
        if (h) { u32 hd[4] = {kind, nb, 0, 0}; memcpy(h, hd, 16); rec_ring = 1; return h + 16; }
        ff12_gfxq_uin_end();
    }
    rec_ring = 0;
    if (rec_n + need > REC_CAP) ff12_uin_flush();
    uint8_t *h = rec_buf + rec_n;
    u32 hd[4] = {kind, nb, 0, 0};
    memcpy(h, hd, 16);
    rec_n += need;
    return h + 16;
}

/* ------------------------------------------------------------------ game thread: the sprite batch */
static struct {
    int open;                                      /* a batch is open (native, or captured beside the original) */
    u32 ctx, state;
    UHead h;
    USpr s[UB_MAX];
} B;
/* host checks: 1 the leaves captured beside the originals, each a10 XGKICK compared with the expansion; 2 the native
   sprite list predicted first (no record), then the original's leaves captured and the batches compared */
static int chk_lv;                                 /* (check) inside a guest fn_00330f48 */
static int chk_pred;                               /* (check 2) the prediction running */
#define CHK_NB 128
static UHead chk_ph[CHK_NB]; static USpr chk_ps[CHK_NB][UB_MAX]; static u32 chk_pn, chk_cn;   /* (check 2) predicted batches */

static void beg_native(u32 st, u32 strip)          /* fn_0032cd68's reads */
{
    B.open = 1; B.state = st;
    UHead *h = &B.h;
    h->prim = strip ? 0x15cu : 0x154u;
    h->n = 0;
    for (int k = 0; k < 16; k++) h->mat[k] = gw(st + 4u * (u32)k);
    h->tex1 = gd(st + 0x88);
    int32_t a = shv(st + 0x5a);
    h->csc[0] = h->csc[1] = h->csc[2] = a;
    h->csc[3] = shv(st + 0x58);
}
/* fn_0032d430's reads: rect = the sprite's texel rectangle (as 16-bit fields), x y w h the screen one */
static void spr_native(u32 st, u32 tex, u32 col, u32 cstep, int32_t ru, int32_t rv, int32_t rw, int32_t rh, int32_t x,
                       int32_t y, int32_t w, int32_t h, u32 flags)   /* cstep: 4 (a colour per vertex) or 0 (fn_0032cfc0: one) */
{
    USpr *s = &B.s[B.h.n++];
    s->u0 = ru; s->v0 = rv; s->u1 = ru + rw; s->v1 = rv + rh;
    s->x0 = x; s->y0 = y; s->x1 = x + w; s->y1 = y + h;
    if (rw != w || rh != h) flags |= 2u;
    const u64 sf = gd(st + 0x58);
    if (sf & (1ull << 48)) {                       /* (a fixed CLUT base 0x343c, NOP) */
        s->tex0 = (gd(tex + 32) & 0xFFF8001FFFFFFFFFull) | (0xD0F0ull << 35);
        s->q1d = 0; s->q1r = 0x7f;
    } else {
        const u64 t40 = gd(tex + 40);
        const u32 psm = (u32)((int64_t)(t40 << 24) >> 32) & 0x3fu;
        const u32 pal = gb(st + 92);
        if (psm == 0x14) {                         /* T4 sheet read as T8, the palette's 16-entry slice as CSA */
            u64 t = (gd(tex + 32) & 0xFFFFFFFFFC0FFFFFull) | 0x01300000ull;
            s->tex0 = t + ((u64)(pal >> 4) << 39);
            s->q1d = (gd(tex + 32) & 0x1FFFFFFFFFFFFFFFull) | ((u64)(pal & 15u) << 56);
            s->q1r = 0x16;
        } else if (psm == 0x13) {
            if (sf & (1ull << 51)) {
                u64 v = ((u64)pal << 2) + (((sf >> 52) & 1u) << 1);
                s->tex0 = gd(tex + 32) + (v << 37);
            } else s->tex0 = gd(tex + 32) + ((u64)pal << 39);
            s->q1d = 0; s->q1r = 0x7f;
        } else { s->tex0 = gd(tex + 32); s->q1d = 0; s->q1r = 0x7f; }
    }
    s->flags = flags;
    s->clamp = ((u64)(int64_t)s->u0 << 4) | ((u64)(int64_t)(s->v1 - 1) << 34) | ((u64)(int64_t)(s->u1 - 1) << 14) | 10u |
               ((u64)(int64_t)s->v0 << 24);   /* (64-bit shifts of the sign-extended words, as dsll / dsll32) */
    s->uvf = flags;
    s->z = gw(st + 0x70);
    for (int k = 0; k < 16; k++) s->rgba[k] = gb(col + (u32)(k & 3) + cstep * (u32)(k >> 2));
}
#ifndef HLE_VITA
static uint8_t chk_pk[16384] __attribute__((aligned(16)));
static u32 chk_qw;
static int chk_armed;
#endif
static u32 expand(const UHead *h, const USpr *s, uint8_t *out);
static void end_native(u32 st)                     /* fn_0032cea8's reads; the batch queued for the VIF1 side */
{
    B.open = 0;
    UHead *h = &B.h;
    if (!h->n) { un_st[7]++; return; }             /* (the original kicks the header alone: no MSCAL, nothing drawn) */
    B.s[h->n - 1].flags |= 1u;                     /* (the last sprite) */
    h->test = gd(st + 0x80);
    h->alpha = gd(st + 0x78);
    if (chk_pred) {
        if (chk_pn < CHK_NB) { chk_ph[chk_pn] = *h; memcpy(chk_ps[chk_pn], B.s, h->n * sizeof(USpr)); }
        chk_pn++;
        return;
    }
    un_st[0]++; un_st[1] += h->n;
    const u32 nb = (u32)sizeof(UHead) + h->n * (u32)sizeof(USpr);
    uint8_t *d = rec_item(UI_SPR, nb);
    memcpy(d, h, sizeof(UHead));
    memcpy(d + sizeof(UHead), B.s, h->n * sizeof(USpr));
}

/* fn_00330f48(list, state): a node's sprite list, as C. Runs of plain sprites (item type 2) are batches of at most 12
   made here; the other item types call their guest functions (4 fn_0033b3d0, 5 fn_0033b240, 7 fn_0033c648, 9
   fn_0033ab10 with state+0x5a = 128 around it), whose own leaves and kicks are the originals' */
void GUEST_FN(ff12_uin_slist)(R5900Ctx *c);
static uint64_t un_ty[16];                         /* (stats) items by type */
static uint64_t un_nodes;                          /* (stats) fn_003335e0 calls */
static void gauge_native(R5900Ctx *c, u32 it, u32 st);
static void gauge_pred(R5900Ctx *c, u32 it, u32 st);
static void slist_native(R5900Ctx *c, u32 list, u32 st)
{
    if (!gh(st + 88)) return;
    u32 items = gw(list + 8);
    const u32 n = (gw(list) >> 2) & 0xFFFFu;
    for (u32 i = 0; i < n; i++, items += 4) {
        u32 it = gw(items);
        u32 w4 = gw(it + 4);
        if (!(w4 & 1u)) continue;
        const u32 ty = (w4 >> 2) & 15u;
        if (!chk_pred) un_ty[ty]++;
        switch (ty) {
        case 2: {
            U5T(U5T_SL2);
            beg_native(st, 1);
            int left = 12;
            for (;;) {
                w4 = gw(it + 4);
                if (w4 & 1u) {
                    const int32_t adj = (int32_t)(w4 << 16) >> 22;
                    const u32 fr = gw(it + 20) + (u32)(shv(it + 6) * 8);
                    const u32 f4 = gw(fr + 4);
                    const int32_t ru = (int16_t)gh(fr), rv = (int16_t)(uint16_t)(gh(fr + 2) + (u32)adj);
                    const int32_t rw = (int16_t)(f4 & 0xFFFu), rh = (int16_t)(uint16_t)(((f4 >> 12) & 0xFFFu) - gb(it + 40));
                    if (!left) { end_native(st); beg_native(st, 1); left = 12; }
                    const u32 tex = gw(it + 16);
                    const u32 b41 = gb(it + 41);
                    const u32 t24 = gw(tex + 24) + 48u;
                    const uint8_t pal = (uint8_t)(gb(t24 + gh(t24 + 18) + (b41 >> 4)) + (b41 & 15u));
                    sb_(st + 92, pal);             /* (the original's write: later items read it) */
                    spr_native(st, tex, it + 24, 4, ru, rv, rw, rh, shv(it + 8), shv(it + 10), gh(it + 12), gh(it + 14), 0);
                    left--;
                }
                if (i == n - 1) { end_native(st); break; }
                const u32 nx = gw(items + 4);
                if (((gw(nx + 4) >> 2) & 15u) != 2) { end_native(st); break; }
                items += 4; i++; it = nx;
            }
            break;
        }
        case 7:
            if (un_mode & 16) {                    /* (bit 4: the gauges native) */
                U5T(U5T_SL7);
                if (chk_pred) { gauge_pred(c, it, st); break; }
                gauge_native(c, it, st);
                break;
            }
            /* fall through */
        case 4: case 5: case 9:
            if (chk_pred) break;
#ifndef HLE_VITA
            if (ty == 4) {                         /* (host census: the callbacks) */
                static u32 cb[32]; static uint64_t cbn[32], cbsaid;
                const u32 f = gw(it + 16);
                int k = 0; while (k < 32 && cbn[k] && cb[k] != f) k++;
                if (k < 32) { cb[k] = f; cbn[k]++; }
                if (hle_frame / 3000 != cbsaid) { cbsaid = hle_frame / 3000; char l[800]; int o = 0;
                    for (int j = 0; j < 32 && cbn[j] && o < 760; j++) o += snprintf(l + o, sizeof l - o, " %08x:%llu", cb[j], (unsigned long long)cbn[j]);
                    LOG("UINAT f%llu type-4 callbacks:%s\n", (unsigned long long)hle_frame, l); }
            }
#endif
            { U5T(ty == 9 ? U5T_SL9 : ty == 4 ? U5T_SL4 : U5T_SL5);
            if (ty == 9) {
                const uint16_t sv = gh(st + 90);
                sh_(st + 90, 128);
                c->fpr[12].u = 0;
                hle_call(c, 0x0033ab10u, 4, it, st, 0u, 0u);
                sh_(st + 90, sv);
            } else hle_call(c, ty == 4 ? 0x0033b3d0u : ty == 5 ? 0x0033b240u : 0x0033c648u, 2, it, st); }
            break;
        default: break;
        }
    }
}
/* fn_0032cfc0 (one colour, state + 0x90) through a rectangle at host-side values (u v w h as 16-bit fields) */
static void emit2(u32 st, u32 tex, const int32_t r[4], int32_t x, int32_t y, int32_t w, int32_t h)
{
    if (B.h.n >= UB_MAX) { un_st[6]++; return; }   /* (not expected: a gauge is at most 6 sprites) */
    spr_native(st, tex, st + 144, 0, (int16_t)r[0], (int16_t)r[1], (int16_t)r[2], (int16_t)r[3], x, y, w, h, 0);
}
static void rect_at(u32 a, int32_t r[4]) { r[0] = shv(a); r[1] = shv(a + 2); r[2] = shv(a + 4); r[3] = shv(a + 6); }
/* fn_0033b760(ctx, item, state, x, y, rects, len, height; mode): a gauge's three slices (cap, middle, cap) */
static void gauge3(u32 it, u32 st, int32_t x, int32_t y, u32 rects, int32_t len, int32_t ht, u32 mode)
{
    if (len <= 0) return;
    int32_t r[4];
    const u32 tex = gw(it + 28);
    const int32_t w0 = shv(rects + 4);
    if (mode) {
        rect_at(rects, r); emit2(st, tex, r, x, y, w0, ht);
        if (w0 < len) { rect_at(rects + 8, r); emit2(st, gw(it + 28), r, x + w0, y, len - w0, ht); }
        rect_at(rects + 16, r); emit2(st, gw(it + 28), r, x + len, y, shv(rects + 20), ht);
        return;
    }
    const int32_t w2 = shv(rects + 20), mid = len - w0 - w2;
    if (mid >= 0) {
        rect_at(rects, r); emit2(st, tex, r, x, y, w0, ht);
        x += shv(rects + 4);
        if (mid > 0) { rect_at(rects + 8, r); emit2(st, gw(it + 28), r, x, y, mid, ht); x += mid; }
        rect_at(rects + 16, r); emit2(st, gw(it + 28), r, x, y, shv(rects + 20), ht);
        return;
    }
    const int32_t sum = w0 + w2;                   /* (sum 0: the original traps) */
    const int32_t a = sum ? (int32_t)((int32_t)((uint32_t)w0 * (uint32_t)len) / sum) : 0;
    const int32_t b = sum ? (int32_t)((int32_t)((uint32_t)w2 * (uint32_t)len) / sum) : 0;
    rect_at(rects, r); r[2] = (int16_t)a; emit2(st, tex, r, x, y, a, ht);
    rect_at(rects + 16, r);
    r[0] = (int16_t)(uint16_t)((uint16_t)r[0] + (uint16_t)(gh(rects + 20) - (u32)b));
    r[2] = (int16_t)b;
    emit2(st, gw(it + 28), r, x + a, y, b, ht);
}
static inline uint8_t pal_of(u32 tex, u32 b)       /* the palette byte: tex's table at +24 (+48, + its +18) by b's nibbles */
{
    const u32 t = gw(tex + 24) + 48u;
    return (uint8_t)(gb(t + gh(t + 18) + (b >> 4)) + (b & 15u));
}
/* fn_0033c648(item, state): a gauge (type 7) - its back and its fill as one batch of plain sprites (VU1 a10, PRIM
   0x154), then the optional gradient part fn_0033b9b0 (VU1 d50) as guest code on a guest frame like the original's */
static void gauge_native(R5900Ctx *c, u32 it, u32 st)
{
    int32_t val = (int32_t)gw(it + 16);
    const u32 tpl = gw(it + 0);
    int32_t x = shv(it + 8), y = shv(it + 10);
    int32_t max = (int32_t)gw(it + 20);
    const u32 s144 = gw(st + 144);
    const uint16_t s90 = gh(st + 90);
    if (val >= 0) { if (max < val) val = max; } else val = 0;
    if ((gw(it + 4) >> 1) & 1u) sh_(st + 90, 128);
    if (!gw(0x004b72c4u)) return;                  /* (as the original: no restore) */
    beg_native(st, 0);
    sb_(st + 92, pal_of(gw(it + 28), gb(it + 48)));
    sb_(st + 144, (uint8_t)((int32_t)(gb(it + 80) * gb(it + 25)) >> 7));
    sb_(st + 145, (uint8_t)((int32_t)(gb(it + 81) * gb(it + 25)) >> 7));
    sb_(st + 146, (uint8_t)((int32_t)(gb(it + 82) * gb(it + 25)) >> 7));
    sb_(st + 147, (uint8_t)((int32_t)(gb(it + 83) * gb(it + 24)) >> 7));
    gauge3(it, st, x + shv(tpl + 20), y + shv(tpl + 22), it + 56, gh(it + 52), (int32_t)((gw(tpl + 32) >> 9) & 0x7f), 0);
    const u32 fr = it + 84;
    if ((gb(it + 27) & 1u) != 1u) {
        sb_(st + 92, pal_of(gw(it + 28), gb(it + 49)));
        sb_(st + 144, (uint8_t)((int32_t)(gb(it + 112) * gb(it + 25)) >> 7));
        sb_(st + 145, (uint8_t)((int32_t)(gb(it + 113) * gb(it + 25)) >> 7));
        sb_(st + 146, (uint8_t)((int32_t)(gb(it + 114) * gb(it + 25)) >> 7));
        sb_(st + 147, (uint8_t)((int32_t)(gb(it + 115) * gb(it + 24)) >> 7));
    }
    int32_t len;
    if (max == 0) len = 0;
    else {
        int32_t full = (gw(it + 24) >> 27) & 1u ? (int32_t)gh(it + 54) - shv(fr + 20) : (int32_t)gh(it + 54);
        len = (int32_t)((uint32_t)full * (uint32_t)val) / max;
    }
    const u32 ht = (gw(tpl + 52) >> 9) & 0x7fu;
    x += shv(tpl + 40); y += shv(tpl + 42);
    if (len > 0) gauge3(it, st, x, y, fr, len, (int32_t)ht, (gw(it + 24) >> 27) & 1u);
    end_native(st);
    if (((gw(it + 24) >> 26) & 1u) && gw(it + 116) && len > 0 && !chk_pred) {
        /* the gradient part: the original's frame (144 bytes) with its rectangle copy at +32 */
        const u32 sp0 = (u32)c->r[29].d[0], sp = sp0 - 144u;
        const uint16_t a66 = gh(tpl + 66);
        const u32 t3 = gw(gw(it + 116) + 24), t0 = t3 + 52, t3b = t3 + 48;
        const u32 idx = gh(((u32)(a66 >> 8) << 1) + t0 + 16) + (a66 & 0xffu);
        const u32 fe = t3b + gh(t3b + 16) + 8u * gh((idx << 1) + t0 + 16);
        const uint8_t t5 = gb(it + 25);
        const u32 f4 = gw(fe + 4);
        sh_(sp + 32 + 0, gh(fe)); sh_(sp + 32 + 2, gh(fe + 2)); sh_(sp + 32 + 4, (uint16_t)(f4 & 0xfffu)); sh_(sp + 32 + 6, (uint16_t)((f4 >> 12) & 0xfffu));
        sb_(st + 148, t5); sb_(st + 150, t5); sb_(st + 149, t5);
        sb_(st + 151, (uint8_t)((int32_t)(shv(st + 88) * (int32_t)gb(it + 26)) >> 7));
        sb_(st + 92, pal_of(gw(it + 116), gb(it + 50)));
        c->r[29].d[0] = (uint64_t)(int64_t)(int32_t)sp;
        hle_call(c, 0x0033b9b0u, 7, it, st, (u32)x, (u32)y, sp + 32, (u32)len, ht);
        c->r[29].d[0] = (uint64_t)(int64_t)(int32_t)sp0;
    }
    if (!chk_pred) {
        sw_(st + 144, s144);
        sd_(st + 88, gd(st + 88) & ~(1ull << 48));
        sh_(st + 90, s90);
    }
}
static void gauge_pred(R5900Ctx *c, u32 it, u32 st)   /* (check: the prediction leaves the state as it found it) */
{
    uint8_t sv[64];
    for (int k = 0; k < 64; k++) sv[k] = gb(st + 88 + (u32)k);
    gauge_native(c, it, st);
    for (int k = 0; k < 64; k++) sb_(st + 88 + (u32)k, sv[k]);
}
static void slist_hook(R5900Ctx *c);
HLE_FN(ff12_uin_slist)
{
    U5T(U5T_SLIST);
#ifndef HLE_VITA
    uint64_t t0 = un_sl++ ? 0 : un_tns();
    slist_hook(c);
    if (!--un_sl) un_t[1] += un_tns() - t0;
#else
    slist_hook(c);
#endif
}
static void slist_hook(R5900Ctx *c)
{
    const int m = ff12_uinat();
    if (!(m & 1)) { GUEST_FN(ff12_uin_slist)(c); return; }
    const u32 list = (u32)c->r[4].d[0], st = (u32)c->r[5].d[0];
    if (!gw(0x004b72c4u)) {                        /* (the module not active: fn_0032cd68 would not open a batch) */
        un_st[4]++;
        GUEST_FN(ff12_uin_slist)(c);
        return;
    }
    if (un_check) {
#ifndef HLE_VITA
        {                                          /* the prediction (state+92 as it was), then the original */
            const uint8_t s92 = gb(st + 92);
            chk_pred = 1; chk_pn = 0; chk_cn = 0;
            slist_native(c, list, st);
            chk_pred = 0;
            sb_(st + 92, s92);
        }
        chk_lv = 1;
        GUEST_FN(ff12_uin_slist)(c);
        chk_lv = 0;
        if (chk_cn != chk_pn) {
            un_st[12]++;
            static int said;
            if (said++ < 12) LOG("UINAT CHECK2 f%llu: list %08x: %u batches predicted, %u made\n", (unsigned long long)hle_frame, list, chk_pn, chk_cn);
        }
#endif
        return;
    }
    slist_native(c, list, st);
}

/* the leaves: the originals. Host check: each non-empty close inside a guest sprite list takes the next predicted
   batch, its expansion armed for the a10 XGKICK the close makes (ff12_uin_check_kick compares) */
void GUEST_FN(ff12_uin_sbeg)(R5900Ctx *c);
void GUEST_FN(ff12_uin_spr)(R5900Ctx *c);
void GUEST_FN(ff12_uin_send)(R5900Ctx *c);
void GUEST_FN(ff12_uin_spr1)(R5900Ctx *c);
void GUEST_FN(ff12_uin_direct)(R5900Ctx *c);
/* --uinat bit 8 (256, lane BOARD 2026-12-10): the leaves called straight from guest code - not from a sprite list made
   here - made native too: fn_0032cd68 / fn_0032d430 / fn_0032cea8 as beg_native / spr_native / end_native, the batch
   queued as the sprite lists' are (one UI_SPR record, the VIF1 side's a10 expansion). The license board's grid (menu
   overlay 1, its own loop of 12-sprite batches on a stack context, ~900 sprites a vblank in g14's board burst) and the
   sprite lists' guest item callbacks (types 4 / 5 / 9) take this path. The originals' other effects are those
   slist_native already leaves out: the packet ring's cursor (fn_0032b2b0 opens the context from the ring at
   0x004a7ba0, fn_0032cea8 / fn_0032b308 advance it) and the D_STAT wait. Left to the originals (counted): the module not
   active ([0x004b72c4] = 0: fn_0032cd68 opens nothing), a batch already open, a sprite or close for another context.
   Host check FF12_UINAT_CHECK=1: the originals run, each such batch is captured beside them and its expansion compared
   with the a10 XGKICK (as the sprite lists' check).
   FIX1211 (2026-12-11): fn_0032cfc0 (one sprite, one colour at state + 0x90; fn_0033b760's gauge slices, called from
   the gauges fn_0033c648 / fn_0033ca68 between their own fn_0032cd68 / fn_0032cea8 - the boss / target HP bars) is the
   batch's fourth leaf: native here too (spr_native with the colour at state + 144, cstep 0, as gauge_native's emit2).
   Without it the original wrote its sprite through the context's cursor, which a native open never sets (a stack
   context's stale word): the gauge's fill lost (white back, no red) and a write to wherever the stale word pointed
   (an unaligned one: the Vita's data abort in play 2026-12-11). Guard: the cursor word (ctx + 8) is read at the
   native open and compared at the close; a change means some other guest code wrote into the unopened packet
   (counted, loud, logged with the frame). */
static struct { int open; u32 ctx, cur; } DL;      /* (bit 8) a directly called batch is open (native, or captured); cur: [ctx + 8] at the open */
static uint64_t dl_st[9];                          /* (bit 8) batches, sprites, left: module inactive, left: nested / other context; check: kicks, bad, missing; 7 one-colour sprites, 8 cursor written behind a native batch */
FF12_FB(uin_dlleft, "uinat: direct leaf left to the original", dl_st[3])
FF12_FB(uin_dlcur, "uinat: guest wrote into a native direct batch's packet", dl_st[8])
HLE_FN(ff12_uin_sbeg)
{
    if ((ff12_uinat() & 256) && !B.open && !DL.open && !chk_lv && !chk_pred) {
        if (!gw(0x004b72c4u)) { dl_st[2]++; GUEST_FN(ff12_uin_sbeg)(c); return; }
        DL.open = 1; DL.ctx = (u32)c->r[4].d[0]; DL.cur = gw(DL.ctx + 8);
        beg_native((u32)c->r[5].d[0], (u32)c->r[6].d[0]);
        if (!un_check) return;
    } else if ((ff12_uinat() & 256) && !chk_lv && !chk_pred) dl_st[3]++;
    GUEST_FN(ff12_uin_sbeg)(c);
}
HLE_FN(ff12_uin_spr)
{
    if (DL.open) {
        if ((u32)c->r[4].d[0] != DL.ctx || B.h.n >= UB_MAX) {
            dl_st[3]++;                            /* (not expected: the batch is already native - closed here, reopened) */
            if (un_check) DL.open = 0;
            else { const u32 st = B.state; end_native(st); beg_native(st, B.h.prim == 0x15cu); }
        }
        if (DL.open) {
            const u32 sp = (u32)c->r[29].d[0], rect = (u32)c->r[8].d[0];
            spr_native((u32)c->r[5].d[0], (u32)c->r[6].d[0], (u32)c->r[7].d[0], 4, shv(rect), shv(rect + 2), shv(rect + 4),
                       shv(rect + 6), (int32_t)c->r[9].d[0], (int32_t)c->r[10].d[0], (int32_t)c->r[11].d[0],
                       (int32_t)gw(sp), gw(sp + 8));
            if (!un_check) return;
        }
    }
    GUEST_FN(ff12_uin_spr)(c);
}
/* fn_0032cfc0(ctx, state, tex, rect, x, y, w, h; flags at sp + 0): as fn_0032d430 with one colour (state + 0x90) */
HLE_FN(ff12_uin_spr1)
{
    if (DL.open) {
        if ((u32)c->r[4].d[0] != DL.ctx || B.h.n >= UB_MAX) {
            dl_st[3]++;
            if (un_check) DL.open = 0;
            else { const u32 st = B.state; end_native(st); beg_native(st, B.h.prim == 0x15cu); }
        }
        if (DL.open) {
            const u32 st = (u32)c->r[5].d[0], rect = (u32)c->r[7].d[0];
            spr_native(st, (u32)c->r[6].d[0], st + 144u, 0, shv(rect), shv(rect + 2), shv(rect + 4), shv(rect + 6),
                       (int32_t)c->r[8].d[0], (int32_t)c->r[9].d[0], (int32_t)c->r[10].d[0], (int32_t)c->r[11].d[0],
                       gw((u32)c->r[29].d[0]));
            dl_st[7]++;
            if (!un_check) return;
        }
    }
    GUEST_FN(ff12_uin_spr1)(c);
}
HLE_FN(ff12_uin_send)
{
    U5T(U5T_SEND);
    if (DL.open) {
        DL.open = 0;
        if ((u32)c->r[4].d[0] != DL.ctx) dl_st[3]++;
        if (!un_check && gw(DL.ctx + 8) != DL.cur) {
            dl_st[8]++;
            static int said;
            if (said++ < 8) LOG("UINAT f%llu: guest code wrote into native direct batch ctx %08x (cursor %08x -> %08x)\n",
                                (unsigned long long)hle_frame, DL.ctx, DL.cur, gw(DL.ctx + 8));
        }
        dl_st[0]++; dl_st[1] += B.h.n;
        if (!un_check) { end_native((u32)c->r[5].d[0]); return; }
#ifndef HLE_VITA
        B.open = 0;
        if (B.h.n) {                               /* (check: the expansion armed for the original's a10 XGKICK) */
            B.s[B.h.n - 1].flags |= 1u;
            B.h.test = gd((u32)c->r[5].d[0] + 0x80); B.h.alpha = gd((u32)c->r[5].d[0] + 0x78);
            chk_qw = expand(&B.h, B.s, chk_pk);
            chk_armed = 1;
            const uint64_t k0 = un_st[11], b0 = un_st[12];
            GUEST_FN(ff12_uin_send)(c);
            dl_st[4] += un_st[11] - k0; dl_st[5] += un_st[12] - b0;
            if (chk_armed) { un_st[13]++; dl_st[6]++; chk_armed = 0; }
            return;
        }
#endif
    }
#ifndef HLE_VITA
    if (chk_lv) {
        const u32 ctx = (u32)c->r[4].d[0];
        const u32 nq = (gw(ctx + 8) - gw(ctx + 4) - 32u) >> 4;
        if (nq != 8) {
            const u32 k = chk_cn++;
            if (k >= chk_pn || k >= CHK_NB || nq != 8 + 16 * chk_ph[k].n) {
                un_st[12]++;
                static int said;
                if (said++ < 12) LOG("UINAT CHECK f%llu: batch %u of the list: %u quadwords, predicted %d batches / %u sprites\n",
                                     (unsigned long long)hle_frame, k, nq, (int)chk_pn, k < chk_pn && k < CHK_NB ? chk_ph[k].n : 0);
            } else {
                un_st[0]++; un_st[1] += chk_ph[k].n;
                chk_qw = expand(&chk_ph[k], chk_ps[k], chk_pk);
                chk_armed = 1;
                GUEST_FN(ff12_uin_send)(c);
                if (chk_armed) { un_st[13]++; chk_armed = 0; }
                return;
            }
        } else un_st[7]++;
    }
#endif
    GUEST_FN(ff12_uin_send)(c);
}

/* --uinat bit 9 (512, lane BOARD800 2026-12-12; work/batch27/BOARD800.md): fn_0032b7d0 - ONE sprite through the shared
   expander's single-sprite entry @800 (the board's cursor / highlight / icons ~115 a vblank, field and battle HUD
   icons) - as C. The original: fn_0032b598 (module active, else return 0), its own packet context on its own frame
   (fn_0032b2b0: D_STAT wait, the ring's current half), FLUSH UNPACK 18 @0 (header: the matrix, then 4 vertices as
   RGBA / UV / XYZ integers, TEX1, the colour scale), FLUSH UNPACK 8 @0x100 (an A+D tag of 6: TEX0, TEX2 or NOP, TEX1 0,
   CLAMP, TEST, ALPHA; the PRIM tag of 4 vertices), FLUSH MSCAL 0x100 (fn_0032b308 -> fn_0025d518: the kick, the halves
   swapped). Here: the same reads, one UI_S800 record (UHead + USpr, n = 1) to the VIF1 side, which applies the MSCAL's
   effects and hands on the @800 program's packet / its GS record (expand800 / uis_build800 below). Effects left out
   are those every --uinat path leaves out (the packet ring halves and cursor, D_STAT wait, VU1 data and registers).
   Arguments: a0 state, a1 texture, a2 texel rectangle (u v w h, s16: u / v clamped at 0, u + w / v + h not), a3 screen
   rectangle (x y w h), t0 params ([0] flags: bit 0 / 1 flip U / V, 4 = pivot at [12] / [14]; [4] angle (float, 0 =
   none); [8] four colours or 0 = one at state + 0x90), t1 the UV word 2 (2 when the rectangles' sizes differ or it
   rotates: the VU program then uses TEX1). Rotation: the original's guest helpers fn_00286608 / fn_00289070 run here
   on the original's frame (the matrix bit-for-bit, VU0 / FPU state as they leave it). No guest code runs between an
   open and a close of a packet here: there is no packet. Host check FF12_UINAT_CHECK=1: the original runs; the
   record goes ahead of its chunk (UI_S800C) and its expansion is compared with the @800 XGKICK. */
enum { UI_S800 = 7, UI_S800C = 8 };
static uint64_t u8_st[12];                         /* 0 calls native, 1 module inactive, 2 rotated, 3 pivot (flags 4), 4 flip U,
                                                      5 flip V, 6 four colours, 7 scaled (TEX1), 8 inside an open native batch,
                                                      9 VIF1: expanded, 10 VIF1: VIF codes (program not @800), 11 check: missing */
static uint64_t u8_ck[2];                          /* check: kicks compared, BAD */
FF12_FB(uin_800prog, "uinat: @800 program not loaded (vif codes)", u8_st[10])
FF12_FB(uin_800bad, "uinat: @800 check mismatch", u8_ck[1])
static void tex_regs(u32 st, u32 tex, u64 *tex0, u64 *q1d, u32 *q1r)   /* (fn_0032b7d0's TEX0 / TEX2 rule = fn_0032d430's) */
{
    const u64 sf = gd(st + 0x58);
    if (sf & (1ull << 48)) { *tex0 = (gd(tex + 32) & 0xFFF8001FFFFFFFFFull) | (0xD0F0ull << 35); *q1d = 0; *q1r = 0x7f; return; }
    const u64 t40 = gd(tex + 40);
    const u32 psm = (u32)((int64_t)(t40 << 24) >> 32) & 0x3fu;
    const u32 pal = gb(st + 92);
    if (psm == 0x14) {
        const u64 t = (gd(tex + 32) & 0xFFFFFFFFFC0FFFFFull) | 0x01300000ull;
        *tex0 = t + ((u64)(pal >> 4) << 39);
        *q1d = (gd(tex + 32) & 0x1FFFFFFFFFFFFFFFull) | ((u64)(pal & 15u) << 56);
        *q1r = 0x16;
        return;
    }
    if (psm == 0x13) {
        if (sf & (1ull << 51)) { u64 v = ((u64)pal << 2) + (((sf >> 52) & 1u) << 1); *tex0 = gd(tex + 32) + (v << 37); }
        else *tex0 = gd(tex + 32) + ((u64)pal << 39);
    } else *tex0 = gd(tex + 32);
    *q1d = 0; *q1r = 0x7f;
}
static inline uint32_t f5(uint32_t x) { return f_in5(x); }
static inline float g8f(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 g8b(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static int u800_build(R5900Ctx *c, UHead *h, USpr *s)   /* 0: module inactive (nothing drawn) */
{
    const u32 st = (u32)c->r[4].d[0], tex = (u32)c->r[5].d[0], tr = (u32)c->r[6].d[0], sr = (u32)c->r[7].d[0];
    const u32 pr = (u32)c->r[8].d[0];
    u32 uvw = (u32)c->r[9].d[0];
    if (!gw(0x004b72c4u)) return 0;
    const int32_t tu = shv(tr), tv = shv(tr + 2), tw = shv(tr + 4), th = shv(tr + 6);
    const u32 fl = gw(pr);
    const int32_t u1 = (int32_t)((u32)tu + (u32)tw), v1 = (int32_t)((u32)tv + (u32)th);
    const int32_t u0 = tu < 0 ? 0 : tu, v0 = tv < 0 ? 0 : tv;
    s->u0 = (fl & 1u) ? u1 : u0; s->u1 = (fl & 1u) ? u0 : u1;
    s->v0 = (fl & 2u) ? v1 : v0; s->v1 = (fl & 2u) ? v0 : v1;
    if (fl & 1u) u8_st[4]++;
    if (fl & 2u) u8_st[5]++;
    /* c.eq.s [t0 + 4], 0.0 (the translation's compare: lwc1 / mtc1 values through f_in5) */
    const u32 ang = f5(gw(pr + 4)), zero = f5(0);
    const int fcc = g8f(ang) == g8f(zero);
    c->fpr[1].u = zero; c->fpr[0].u = ang;
    if (fcc) c->fcr31 |= FCR31_C; else c->fcr31 &= ~FCR31_C;
    const int32_t x = shv(sr), y = shv(sr + 2), w = shv(sr + 4), hh = shv(sr + 6);
    if (fcc) {
        s->x0 = x; s->x1 = (int32_t)((u32)x + (u32)w); s->y0 = y; s->y1 = (int32_t)((u32)y + (u32)hh);
        for (int k = 0; k < 16; k++) h->mat[k] = gw(st + 4u * (u32)k);
        if (tw != w || th != hh) uvw = 2;
    } else {
        u8_st[2]++;
        int32_t px, py, x1, y1;
        if (fl == 4) { u8_st[3]++; px = shv(pr + 12); py = shv(pr + 14); x1 = (int32_t)((u32)w - (u32)px); y1 = (int32_t)((u32)hh - (u32)py); }
        else { px = (int32_t)(gh(sr + 4) << 16) >> 17; py = (int32_t)(gh(sr + 6) << 16) >> 17; x1 = px; y1 = py; }
        s->x0 = -px; s->x1 = x1; s->y0 = -py; s->y1 = y1;
        /* the original's frame: the matrix at sp + 80 (identity from VF00 through VMR32 into vf1..vf3) */
        const u32 sp0 = (u32)c->r[29].d[0], sp = sp0 - 256u, m = sp + 80u;
        static const u32 one = 0x3f800000u;
        const u32 v3[4] = {one, 0, 0, 0}, v2[4] = {0, one, 0, 0}, v1_[4] = {0, 0, one, 0}, v0_[4] = {0, 0, 0, one};
        memcpy(c->vu0.vf[1].w, v1_, 16); memcpy(c->vu0.vf[2].w, v2, 16); memcpy(c->vu0.vf[3].w, v3, 16);
        for (int k = 0; k < 4; k++) { sw_(m + 48 + 4u * (u32)k, v0_[k]); sw_(m + 32 + 4u * (u32)k, v1_[k]); sw_(m + 16 + 4u * (u32)k, v2[k]); sw_(m + 4u * (u32)k, v3[k]); }
        const u32 f12 = gw(pr + 4);                /* (lwc1 f12: the raw word, as the translation) */
        c->fpr[12].u = f12;
        c->r[29].d[0] = (uint64_t)(int64_t)(int32_t)sp;
        hle_call(c, 0x00286608u, 1, m);
        /* f3 = cvt(px), f2 = cvt(py), f0 = cvt(y) + f2, f1 = cvt(x) + f3 (cvt.s.w, add.s as translated) */
        const u32 f3 = fpu_cvt_s((u32)px), f2 = fpu_cvt_s((u32)py);
        const u32 f0 = g8b(g8f(fpu_cvt_s((u32)y)) + g8f(f2)), f1 = g8b(g8f(fpu_cvt_s((u32)x)) + g8f(f3));
        c->fpr[3].u = f3; c->fpr[2].u = f2; c->fpr[0].u = f0; c->fpr[1].u = f1;
        sw_(m + 52, f0); sw_(m + 48, f1);
        hle_call(c, 0x00289070u, 3, st, m, m);
        c->fpr[12].u = f12;                        /* (the original's f12 at its return) */
        c->r[29].d[0] = (uint64_t)(int64_t)(int32_t)sp0;
        for (int k = 0; k < 16; k++) h->mat[k] = gw(m + 4u * (u32)k);
        uvw = 2;
    }
    const u32 cp = gw(pr + 8);
    const u64 sf = gd(st + 0x58);
    u32 col, cstep;
    if (cp && !(sf & (1ull << 50))) { col = cp; cstep = 4; h->prim = 0x15cu; u8_st[6]++; }
    else { col = st + 144u; cstep = 0; h->prim = 0x154u; }
    for (int k = 0; k < 16; k++) s->rgba[k] = gb(col + (u32)(k & 3) + cstep * (u32)(k >> 2));
    tex_regs(st, tex, &s->tex0, &s->q1d, &s->q1r);
    s->flags = uvw; s->uvf = uvw;
    if (uvw & 2u) u8_st[7]++;
    /* CLAMP_1: u0 << 4 | (u + w - 1) << 14 | 10 | (v + h - 1) << 34 | v0 << 24, 64-bit shifts of sign-extended words */
    s->clamp = ((u64)(int64_t)u0 << 4) | ((u64)(int64_t)(int32_t)((u32)u1 - 1u) << 14) | 10u |
               ((u64)(int64_t)(int32_t)((u32)v1 - 1u) << 34) | ((u64)(int64_t)v0 << 24);
    s->z = gw(st + 0x70);
    h->n = 1;
    h->tex1 = gd(st + 0x88);
    const int32_t a = shv(st + 0x5a);
    h->csc[0] = h->csc[1] = h->csc[2] = a;
    h->csc[3] = shv(st + 0x58);
    h->test = gd(st + 0x80);
    h->alpha = gd(st + 0x78);
    return 1;
}
void GUEST_FN(ff12_uin_k800)(R5900Ctx *c);
HLE_FN(ff12_uin_k800)
{
    U5T(U5T_KIND);
    if (!(ff12_uinat() & 512) || chk_pred) { GUEST_FN(ff12_uin_k800)(c); return; }
    if (un_check) {                                /* (host: the record ahead of the original's chunk, compared at its kick) */
#ifndef HLE_VITA
        const uint64_t sv[4] = {c->fpr[0].u, c->fpr[1].u, c->fpr[2].u, c->fpr[3].u};
        const u32 f12 = c->fpr[12].u, fcr = c->fcr31;
        R5900VU0 vs = c->vu0;
        R5900Reg128 rs[32]; memcpy(rs, c->r, sizeof rs);   /* (hle_call's arguments: the original's are a0..a2) */
        UHead h; USpr s;
        if (u800_build(c, &h, &s)) {
            uint8_t *d = rec_item(UI_S800C, (u32)(sizeof h + sizeof s));
            memcpy(d, &h, sizeof h); memcpy(d + sizeof h, &s, sizeof s);
        }
        c->fpr[0].u = (u32)sv[0]; c->fpr[1].u = (u32)sv[1]; c->fpr[2].u = (u32)sv[2]; c->fpr[3].u = (u32)sv[3];
        c->fpr[12].u = f12; c->fcr31 = fcr; c->vu0 = vs;
        memcpy(c->r, rs, sizeof rs);
#endif
        GUEST_FN(ff12_uin_k800)(c);
        return;
    }
    if (B.open || DL.open) u8_st[8]++;             /* (census: its record goes ahead of the open batch's, as its kick did) */
    UHead h; USpr s;
    if (!u800_build(c, &h, &s)) { u8_st[1]++; c->r[2].d[0] = 0; return; }
    u8_st[0]++;
    uint8_t *d = rec_item(UI_S800, (u32)(sizeof h + sizeof s));
    memcpy(d, &h, sizeof h); memcpy(d + sizeof h, &s, sizeof s);
    { const u32 S = 0x004a7ba0u; c->r[2].d[0] = (uint64_t)(int64_t)(int32_t)(S + ((1u - gw(S + 32)) << 4)); }   /* (the kick's return shape) */
}

/* fn_00328b10(ctx, eop): the quadwords the caller wrote after the chunk's reserved tag, [start + 16, cur), plus an EOP
   tag when a1 != 0; the original's DMA tag holds FLUSH (2D module active) or NOP, then DIRECT */
HLE_FN(ff12_uin_direct)
{
    U5T(U5T_DIRECT);
    if (!(ff12_uinat() & 2) || un_check) { GUEST_FN(ff12_uin_direct)(c); return; }
    const u32 ctx = (u32)c->r[4].d[0], eop = (u32)c->r[5].d[0];
    const u32 start = gw(ctx + 4), cur = gw(ctx + 8);
    u32 nq = (cur - start - 16u) >> 4;
    if (cur < start + 16u || nq > 64 || ((start | cur) & 15u)) { GUEST_FN(ff12_uin_direct)(c); return; }
    uint8_t *d = rec_item(UI_DIRECT, 16u * (nq + (eop ? 1u : 0u)));
    for (u32 k = 0; k < nq; k++) { u64 lo = gd(start + 16 + 16 * k), hi = gd(start + 24 + 16 * k); memcpy(d + 16 * k, &lo, 8); memcpy(d + 16 * k + 8, &hi, 8); }
    if (eop) { u64 lo = 0x8000ull, hi = 14; memcpy(d + 16 * nq, &lo, 8); memcpy(d + 16 * nq + 8, &hi, 8); }
    un_st[2]++;
}

/* bit 6: a UI stage chunk [start, + qwc) kicked by fn_0025d518 - CNT tags only, their VIF codes and inline data (no
   REF, no IMAGE by reference) - as one record item of VIF words (the tags' two VIF codes, then their data, in order).
   1 = taken (the caller does fn_0025d518's half swap without the kick) */
static uint64_t un_vc[3];                          /* chunks taken, their quadwords, refused */
FF12_FB(uin_vcref, "uinat: 2d chunk left to the kick", un_vc[2])
int ff12_uin_vifchunk(uint32_t start, uint32_t qwc)
{
    if (qwc > 2048 || (start & 15)) { un_vc[2]++; return 0; }
    u32 q = 0, nw = 0;
    for (; q < qwc;) {                             /* (the walk first: refuse before writing anything) */
        const u32 w0 = gw(start + 16 * q), id = (w0 >> 28) & 7, n = w0 & 0xFFFFu;
        if (id != 1 || q + 1 + n > qwc) { un_vc[2]++; return 0; }
        nw += 2 + 4 * n;
        q += 1 + n;
    }
    uint8_t *d = rec_item(UI_VIF, 4 * nw);
    for (q = 0; q < qwc;) {
        const u32 n = gw(start + 16 * q) & 0xFFFFu;
        const u32 v[2] = {gw(start + 16 * q + 8), gw(start + 16 * q + 12)};
        memcpy(d, v, 8); d += 8;
        for (u32 k = 0; k < 4 * n; k++) { const u32 w = gw(start + 16 * (q + 1) + 4 * k); memcpy(d, &w, 4); d += 4; }
        q += 1 + n;
    }
    un_vc[0]++; un_vc[1] += qwc;
    return 1;
}

/* --uiup N (uiup 2026-11-16; host FF12_UIUP; default 0): bit 0 - a UI stage chunk with REF tags (the UI textures' /
   icons' / text sheet's / CLUTs' GS IMAGE uploads: fn_00329910, fn_00243100, fn_0043e278 ... ~20 chunks, ~275 tags and
   ~410 KB of REF'd data a present in golden 13) goes to the VIF1 side as record items, not kicked: CNT runs as a UI_VIF
   item (their VIF codes and inline data), each REF as a UI_REF item - its tag's VIF codes and its data, by reference
   (EE memory read by the VIF1 thread later, under --dmaimg's rules: a serial marks the range, the VIF1 side publishes
   it done; only DIRECT / DIRECTHL data of --dmaimgmin bytes or more while the VIF1 thread keeps up) or else copied
   into the item. fn_00266b78's close (a CNT 0 tag after a last quadword whose word 0 has REF's id) is a NOP NOP. No DMA
   model, MFIFO ring copy, MMIO or per-tag ring puts on the game thread; the VIF1 side runs the same VIF words on the
   same bytes in the same order (so --intake / --texmgr / --upskip see the same uploads). Not done (as --uinat bit 6):
   the MFIFO ring's memory, the DMA registers and counters. The caller does fn_00266b78's half swap. */
#ifndef FF12_DEF_UIUP
#define FF12_DEF_UIUP 0
#endif
int ff12_uiup_opt = -1;                            /* --uiup N (pack_main.c) */
static int uu_mode = -1;
static uint64_t uu_st[8];                          /* chunks taken, quadwords, refused, REFs by reference, their bytes, REFs
                                                      copied, their bytes, closes */
FF12_FB(uiup_ref, "uiup: ref chunk left to the kick", uu_st[2])
static uint64_t up_st[6];                          /* (bit 1) passes made, entries, fallbacks (helper case), check: kicks compared, bad, TEX0 bad */
int ff12_uiup(void)
{
    if (uu_mode >= 0) return uu_mode;
    const char *e = getenv("FF12_UIUP");
    uu_mode = ff12_uiup_opt >= 0 ? ff12_uiup_opt : e ? atoi(e) : FF12_DEF_UIUP;
    if (uu_mode) LOG("UIUP: --uiup %d: the UI stage's chunks with REF tags (image uploads) as records to the VIF1 side, not kicked\n", uu_mode);
    return uu_mode;
}
#include "ff12_dmaimg.h"
#include "ff12_texgen.h"
int ff12_gfxq_di_room(void) __attribute__((weak));   /* vita/ff12_gfxq.c: ring 1 within --dmaimgq */
static int uu_okref(void)                          /* by reference now (--dmaimg's rules) */
{
    const int thr = ff12_gfxq_on && ff12_gfxq_uin; /* (the Vita's threads: the record read later) */
    return ff12_dmaimg_on() == 1 && (!thr || (!ff12_di_behind() && (!ff12_gfxq_di_room || ff12_gfxq_di_room())));
}
static int uin_refchunk(uint32_t start, uint32_t qwc, int okref);
int ff12_gfxq_res_now(uint32_t k) __attribute__((weak));   /* (uinat5 S4b: vita/ff12_gfxq.c) */
uint32_t ff12_gfxq_res_add(uint32_t pa, uint32_t nb, uint32_t *h) __attribute__((weak));
static inline void ff12_uin_yield(void)
{
#ifdef HLE_VITA
    __asm__ volatile("yield");
#endif
}
int ff12_icostamp = 1;                             /* --icostamp N (ICONS 2026-12-20, default 1; 0: as before - the stale
                                                      item pictures; see __wrap_fn_00358cd0) */
static uint64_t ico_st[2];                         /* (ICONS) stamping calls, texture-pass images stamped */
static uint64_t u2_rs[3];                          /* (bit 8) REFs on the rescue list, their bytes, outside ring 1 (unlisted) */
int ff12_uinat2(void);
int ff12_uin_refchunk(uint32_t start, uint32_t qwc) { return uin_refchunk(start, qwc, -1); }
#ifndef HLE_VITA
static uint64_t rfz_n[8], rfz_q[8], rfz_b, rfz_cv[128];                /* (uinat5 host FF12_RFZ: --uiup bit 0's refusals by reason: 0 size, 1 IRQ, 2 CNT over, 3 REF address, 4 REF too large to copy (not by reference now), 5 the same with by-reference allowed, 6 other tag) */
static void rfz_(int k, u32 qwc)
{
    static int on = -1; if (on < 0) on = getenv("FF12_RFZ") != NULL;
    if (!on) return;
    rfz_n[k]++; rfz_q[k] += qwc;
    static uint64_t said;
    if (hle_frame / 600 != said) { said = hle_frame / 600;
        LOG("RFZ f%llu: big REF bytes %llu (cv 50 %llu, 51 %llu, other %llu)\n", (unsigned long long)hle_frame, (unsigned long long)rfz_b, (unsigned long long)rfz_cv[0x50], (unsigned long long)rfz_cv[0x51], (unsigned long long)(rfz_n[4] + rfz_n[5] - rfz_cv[0x50] - rfz_cv[0x51]));
        LOG("RFZ f%llu: uiup refusals (n / qw): size %llu/%llu irq %llu cnt %llu refaddr %llu big %llu/%llu bigref %llu/%llu tag %llu/%llu\n", (unsigned long long)hle_frame,
            (unsigned long long)rfz_n[0], (unsigned long long)rfz_q[0], (unsigned long long)rfz_n[1], (unsigned long long)rfz_n[2], (unsigned long long)rfz_n[3],
            (unsigned long long)rfz_n[4], (unsigned long long)rfz_q[4], (unsigned long long)rfz_n[5], (unsigned long long)rfz_q[5], (unsigned long long)rfz_n[6], (unsigned long long)rfz_q[6]); }
}
#define RFZ(k) rfz_(k, qwc)
#else
#define RFZ(k) ((void)0)
#endif
static int uin_refchunk(uint32_t start, uint32_t qwc, int okref)
{
    if (qwc >= 512 || !qwc || (start & 15)) { uu_st[2]++; RFZ(0); return 0; }
    const int thr = ff12_gfxq_on && ff12_gfxq_uin;
    if (okref < 0) okref = uu_okref();
    /* (uinat5 S4b, --uinat2 bit 8: when the plain rule says no, DIRECT data by reference on --dmaimgres's rescue list -
       as the kick's own path would take it after the DMA model - instead of refusing a large REF / copying a small one) */
    const int rsv = !okref && thr && (ff12_uinat2() & 256) && ff12_dmaimg_on() == 1 && ff12_gfxq_res_now && ff12_gfxq_res_now(qwc);
    /* (lane PREF --pref bit 2: by-reference ranges on the rescue list too when the plain rule says yes - a vblank deadline
       then copies them instead of waiting for the VIF1 thread to reach an unlisted serial) */
    extern int ff12_pref;
    const int lst = (ff12_pref & 4) && okref && thr && ff12_dmaimg_on() == 1 && ff12_gfxq_res_now && ff12_gfxq_res_now(qwc);
    int refs = 0;
    for (u32 q = 0; q < qwc;) {                    /* (the walk first: refuse before writing anything) */
        const u32 w0 = gw(start + 16 * q), w1 = gw(start + 16 * q + 4), id = (w0 >> 28) & 7, n = w0 & 0xFFFFu;
        if (w0 >> 31) { uu_st[2]++; RFZ(1); return 0; }    /* (IRQ) */
        if (id == 1) { if (q + 1 + n > qwc) { uu_st[2]++; RFZ(2); return 0; } q += 1 + n; }
        else if (id == 3) {
            if ((w1 & 0x80000000u) || (w1 & 0x70000000u) == 0x70000000u || (w1 & 15u) || (w1 & 0x0FFFFFFFu) + 16u * n > hle_ram_end) { uu_st[2]++; RFZ(3); return 0; }
            const u32 w2 = gw(start + 16 * q + 8), w3 = gw(start + 16 * q + 12);
            const u32 cv = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu;
            if (16u * n > 8192u && !((okref || rsv) && (cv == 0x50 || cv == 0x51))) { uu_st[2]++;
#ifndef HLE_VITA
                rfz_b += 16u * n; rfz_cv[cv & 0x7f]++;
#endif
                RFZ(4 + okref); return 0; }   /* (too large to copy into the item) */
            refs++; q += 1;
        } else { uu_st[2]++; RFZ(6); return 0; }
    }
    if (!refs) return 0;                           /* (CNT only: --uinat bit 6's) */
    static int tg = -1; if (tg < 0) tg = ff12_texgen_on() > 0;
    u32 q = 0;
    while (q < qwc) {
        const u32 w0 = gw(start + 16 * q), id = (w0 >> 28) & 7;
        if (id == 1) {                             /* a run of CNT tags: one UI_VIF item */
            u32 q1 = q, nw = 0;
            while (q1 < qwc && ((gw(start + 16 * q1) >> 28) & 7) == 1) { const u32 n = gw(start + 16 * q1) & 0xFFFFu; nw += 2 + 4 * n; q1 += 1 + n; }
            uint8_t *d = rec_item(UI_VIF, 4 * nw);
            for (; q < q1;) {
                const u32 n = gw(start + 16 * q) & 0xFFFFu;
                const u32 v[2] = {gw(start + 16 * q + 8), gw(start + 16 * q + 12)};
                memcpy(d, v, 8); d += 8;
                memcpy(d, hle_ram + ((start + 16 * (q + 1)) & (HLE_RAM_SIZE - 1)), 16 * n); d += 16 * n;
                q += 1 + n;
            }
            continue;
        }
        /* a REF tag */
        const u32 n = w0 & 0xFFFFu, pa = gw(start + 16 * q + 4) & 0x0FFFFFF0u, nb = 16 * n;
        const u32 w2 = gw(start + 16 * q + 8), w3 = gw(start + 16 * q + 12);
        const u32 cv = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu;
        const int dir = n && (cv == 0x50 || cv == 0x51) && nb >= (u32)ff12_dmaimg_min;
        const int byref = okref && dir && !lst, res = (rsv || lst) && dir;
        uint8_t *d = rec_item(UI_REF, 32 + (byref ? 0 : res ? 16 : nb));
        u32 x[8] = {w2, w3, nb, 0, pa, n && tg ? (u32)hle_frame + 2u : 0u, byref ? 0u : res ? 2u : 1u, 0};
#ifndef HLE_VITA
        if (dir && !thr && ff12_dmaimg_on() == 2) ff12_di_host_put(hle_ram + pa, nb);   /* (ICONS: --dmaimg's host checker for the UI stage's ranges too) */
        {   static int rl = -1; if (rl < 0) rl = getenv("FF12_UIREFLOG") != NULL;
            if (rl && dir) { u32 bb0 = 0, bb1 = 0;
                for (u32 k = 0; k < q; k++) if (gw(start + 16 * k + 8) == 0x50u) { bb0 = gw(start + 16 * k); bb1 = gw(start + 16 * k + 4); }
                LOG("UIREF f%llu: EE %08x %u bytes byref %d BITBLTBUF %08x%08x\n", (unsigned long long)hle_frame, pa, nb, byref, bb1, bb0); } }
#endif
        if (byref) { x[3] = thr ? ff12_di_mark(pa, nb) : 0; uu_st[3]++; uu_st[4] += nb; }
        else if (res) {                            /* (bit 8) listed, its header after x; outside ring 1: by reference, not listed */
            if (rec_ring) { x[3] = ff12_gfxq_res_add(pa, nb, (uint32_t *)(void *)(d + 32)); u2_rs[0]++; u2_rs[1] += nb; }
            else { x[6] = 0; x[3] = ff12_di_mark(pa, nb); memset(d + 32, 0, 16); u2_rs[2]++; }
            uu_st[3]++; uu_st[4] += nb;
        }
        else { memcpy(d + 32, hle_ram + pa, nb); uu_st[5]++; uu_st[6] += nb; }
        memcpy(d, x, 32);
        q += 1;
    }
    if (((gw(start + 16 * (qwc - 1)) >> 28) & 7) == 3) {   /* fn_00266b78's close: a CNT 0 tag, VIF codes NOP NOP */
        uint8_t *d = rec_item(UI_VIF, 8);
        memset(d, 0, 8);
        uu_st[7]++;
    }
    uu_st[0]++; uu_st[1] += qwc;
    ff12_uin_flush();                              /* (now: a writer waiting on a serial finds it in ring 1) */
    return 1;
}
void ff12_uiup_report(void)
{
    if (uu_mode <= 0) return;
    static uint64_t said;
    if (hle_frame / 600 == said) return;
    said = hle_frame / 600;
    { void ff12_gfxq_uin_stats(void) __attribute__((weak)); if (ff12_uinring > 0 && ff12_gfxq_uin_stats) ff12_gfxq_uin_stats(); }   /* (H4) */
    LOG("UIUP f%llu: chunks taken %llu (%llu qw), left to the kick %llu; REFs by reference %llu (%llu KB), copied %llu (%llu KB); closes %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)uu_st[0], (unsigned long long)uu_st[1], (unsigned long long)uu_st[2],
        (unsigned long long)uu_st[3], (unsigned long long)(uu_st[4] >> 10), (unsigned long long)uu_st[5], (unsigned long long)(uu_st[6] >> 10),
        (unsigned long long)uu_st[7]);
    LOG("ICONS f%llu: --icostamp %d: item picture calls stamped %llu, texture-pass images stamped %llu\n", (unsigned long long)hle_frame,
        ff12_icostamp, (unsigned long long)ico_st[0], (unsigned long long)ico_st[1]);
    LOG("UIUP f%llu: texture passes made %llu (entries %llu), left to the original %llu; check: kicks %llu, MISMATCHES %llu, TEX0 bad %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)up_st[0], (unsigned long long)up_st[1], (unsigned long long)up_st[2],
        (unsigned long long)up_st[3], (unsigned long long)up_st[4], (unsigned long long)up_st[5]);
}

/* --upall N (D9, batch 1 2026-11-17; host FF12_UPALL; default 0): --uiup bit 0's records for the chunks of every other
   producer (ff12_prod.h), one bit per producer so each can be bisected: 1 effects (fx), 2 characters (char, cpass),
   4 env (env0, env1, envcull), 8 other (no hooked builder), 16 shadows (lmask, caster, proj). A chunk kicked by
   fn_0025d518 with REF tags (CNT / REF only, no IRQ, < 512 qw) goes to the VIF1 side as record items, not kicked: no
   DMA model, MFIFO ring copy, MMIO or per-tag ring puts on the game thread. Unlike --uiup's items the VIF1 side runs
   each tag as the DMA path's ff12_gfx_do calls (the tag, then its data), so its hooks (--cchar's REF notes, the
   --cenv check) see the same calls in the same order: UI_CNTX = a CNT tag and its inline data, UI_REFX = a REF tag
   and its data by reference (--dmaimg's rules and serials, as --uiup) or copied into the item. Bit 32: REF data of
   any VIF code (UNPACK meshes too, not only DIRECT / DIRECTHL) by reference - NOT covered by --dmaimg's lifetime
   study; only with a clean checker run. Bit 64: the selected producers' CNT-only chunks too (as --uinat bit 6 does for
   the UI's, but with the DMA path's per-tag calls): NOT exact on the host - golden 9 differs from f8600 (2026-11-17: the
   ~30 more guest kicks skipped a present shift the game's virtual time / idle polling enough to change its route; the
   syscall counts drift from f7750); bit 32 is not validated either. Bits 1 + 2 + 4 + 8 + 16 (31): host frames identical
   on goldens 13 / 9 / 12 (750 frames, menus and zone changes), --upallchk 0 MISMATCHES, --dmaimg host check the same
   ranges and hazards as off (none before vblank +3). Census (host, g13 / g9): fx 14-60 REF chunks a present (DIRECT
   only), cpass ~2, other ~2 (+ ~30 CNT-only); env, shadows and char: none with REF tags reach the kick. The caller (pack_main.c) refuses while a game-thread interceptor of
   hle_pack_gfx could act (--cenv not quiet, --cchar3 / --cchar3b / --uicache scopes, --pinkfb).
   --upallchk 1 (host FF12_UPALL_CHK): every by-reference range hashed when handed on and again when the VIF1 side
   reads it: a difference is logged LOUD (UPALL MISMATCH) and counted. On the host the read is at once, so the host's
   lifetime check is --dmaimg's simulated lag (each range also goes to ff12_di_host_put: DMAIMG HAZARD lines). */
#ifndef FF12_DEF_UPALL
#define FF12_DEF_UPALL 0
#endif
enum { UI_CNTX = 5, UI_REFX = 6 };
int ff12_upall_opt = -1, ff12_upallchk_opt = -1;   /* --upall N / --upallchk N (pack_main.c) */
static int ua_mode = -1, ua_chk;
static uint64_t ua_st[PR_N][4];                    /* by producer: chunks taken, quadwords, REFs by reference, their bytes */
static uint64_t ua_g[8];                           /* refused, REFs copied, their bytes, closes, check: compared, MISMATCHES,
                                                      their bytes */
FF12_FB(upall_ref, "upall: ref chunk left to the kick", ua_g[0])
FF12_FB(upall_bad, "upall: by-reference range changed before read", ua_g[5])
static const uint8_t ua_bits[PR_N] = {8, 4, 4, 2, 16, 16, 16, 0, 1, 2, 4};
int ff12_upall(void)
{
    if (ua_mode >= 0) return ua_mode;
    const char *e = getenv("FF12_UPALL");
    ua_mode = ff12_upall_opt >= 0 ? ff12_upall_opt : e ? atoi(e) : FF12_DEF_UPALL;
    e = getenv("FF12_UPALL_CHK");
    ua_chk = ff12_upallchk_opt >= 0 ? ff12_upallchk_opt : e ? atoi(e) : 0;
    if (ua_mode) LOG("UPALL: --upall %d (fx 1, char 2, env 4, other 8, shadow 16, any-VIF-code refs 32, CNT-only chunks 64): chunks with REF tags as records to the VIF1 side, not kicked; --upallchk %d\n", ua_mode, ua_chk);
    return ua_mode;
}
/* --upallnd 1 (batch 3 H5, default 0; NOT validated - needs the host lifetime check FF12_DMAIMG_WATCH=1 --dmaimg 2 with
   0 HAZARDS): REF data of any VIF code (UNPACK meshes, OFFSET ...) by reference, both in --upall's records (as its bit
   32) and on the DMA path (pack_main.c pack_gfx: --dmaimg's rule without the DIRECT / DIRECTHL test) */
int ff12_upallnd;
int ff12_upall_wants(unsigned prod) { return prod < PR_N && (ff12_upall() & ua_bits[prod]); }
static uint64_t ua_hash(const uint8_t *p, u32 n)
{
    uint64_t h = 1469598103934665603ull;
    for (u32 i = 0; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 1099511628211ull; }
    return h;
}
int ff12_upall_chunk(uint32_t start, uint32_t qwc)
{
    if (qwc >= 512 || !qwc || (start & 15)) { ua_g[0]++; return 0; }
    const int thr = ff12_gfxq_on && ff12_gfxq_uin;
    const int okref = uu_okref(), anyc = (ua_mode & 32) != 0 || ff12_upallnd > 0;   /* (H5: --upallnd as bit 32) */
    extern int ff12_pref;                          /* (lane PREF --pref bit 2: on the rescue list, as uin_refchunk) */
    const int lst = (ff12_pref & 4) && okref && thr && ff12_dmaimg_on() == 1 && ff12_gfxq_res_now && ff12_gfxq_res_now(qwc);
    int refs = 0;
    for (u32 q = 0; q < qwc;) {                    /* (the walk first: refuse before writing anything) */
        const u32 w0 = gw(start + 16 * q), w1 = gw(start + 16 * q + 4), id = (w0 >> 28) & 7, n = w0 & 0xFFFFu;
        if (w0 >> 31) { ua_g[0]++; return 0; }     /* (IRQ) */
        if (id == 1) { if (q + 1 + n > qwc) { ua_g[0]++; return 0; } q += 1 + n; }
        else if (id == 3) {
            if ((w1 & 0x80000000u) || (w1 & 0x70000000u) == 0x70000000u || (w1 & 15u) || (w1 & 0x0FFFFFFFu) + 16u * n > hle_ram_end) { ua_g[0]++; return 0; }
            const u32 w2 = gw(start + 16 * q + 8), w3 = gw(start + 16 * q + 12);
            const u32 cv = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu;
            if (16u * n > 8192u && !(okref && (anyc || cv == 0x50 || cv == 0x51))) { ua_g[0]++; return 0; }   /* (too large to copy) */
            refs++; q += 1;
        } else { ua_g[0]++; return 0; }
    }
    if (!refs && !(ua_mode & 64)) return 0;        /* (CNT only: the kick's, unless bit 64) */
    static int tg = -1; if (tg < 0) tg = ff12_texgen_on() > 0;
    const unsigned pr = ff12_prod_g < PR_N ? ff12_prod_g : 0;
    for (u32 q = 0; q < qwc;) {
        const u32 ta = (start + 16 * q) & (HLE_RAM_SIZE - 1), w0 = gw(ta), id = (w0 >> 28) & 7, n = w0 & 0xFFFFu;
        if (id == 1) {                             /* a CNT tag and its data: the DMA path's two calls */
            uint8_t *d = rec_item(UI_CNTX, 16 + 16 * n);
            memcpy(d, hle_ram + ta, 16 + 16 * (size_t)n);
            q += 1 + n;
            continue;
        }
        const u32 pa = gw(ta + 4) & 0x0FFFFFF0u, nb = 16 * n, w2 = gw(ta + 8), w3 = gw(ta + 12);
        const u32 cv = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu;
        const int byref = okref && n && (anyc || cv == 0x50 || cv == 0x51) && nb >= (u32)ff12_dmaimg_min;
        uint8_t *d = rec_item(UI_REFX, 48 + (byref ? (lst ? 16 : 0) : nb));
        u32 x[8] = {nb, 0, n && tg ? (u32)hle_frame + 2u : 0u, byref ? 0u : 1u, 0, 0, 0, pa};
        memcpy(d, hle_ram + ta, 16);
        if (byref) {
            if (ua_chk) { const uint64_t h = ua_hash(hle_ram + pa, nb); x[4] = (u32)h; x[5] = (u32)(h >> 32); x[6] = 1; }
            if (thr && lst && rec_ring) { x[1] = ff12_gfxq_res_add(pa, nb, (uint32_t *)(void *)(d + 48)); x[3] = 2u; }
            else if (thr) { x[1] = ff12_di_mark(pa, nb); if (lst) memset(d + 48, 0, 16); }
#ifndef HLE_VITA
            else ff12_di_host_put(hle_ram + pa, nb);   /* (--dmaimg's host checker: the simulated VIF1 lag) */
#endif
            ua_st[pr][2]++; ua_st[pr][3] += nb;
        } else { memcpy(d + 48, hle_ram + pa, nb); ua_g[1]++; ua_g[2] += nb; }
        memcpy(d + 16, x, 32);
        q += 1;
    }
    if (((gw(start + 16 * (qwc - 1)) >> 28) & 7) == 3) {   /* fn_00266b78's close: a CNT 0 tag, VIF codes NOP NOP */
        uint8_t *d = rec_item(UI_CNTX, 16);
        const u32 t[4] = {0x10000000u, 0, 0, 0};
        memcpy(d, t, 16);
        ua_g[3]++;
    }
    ua_st[pr][0]++; ua_st[pr][1] += qwc;
    ff12_uin_flush();                              /* (now: a writer waiting on a serial finds it in ring 1) */
    return 1;
}
void ff12_gfx_do(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n, uint64_t frame);
static void ua_do_ref(const uint8_t *d, uint64_t frame)   /* (the VIF1 side: a UI_REFX item) */
{
    u32 x[8];
    memcpy(x, d + 16, 32);
    extern ptrdiff_t ff12_gfx_src_delta;
    ff12_gfx_src_delta = 0;
    ff12_gfx_do(1, d, NULL, 0, frame);
    if (x[0]) {
        const uint8_t *ee = hle_ram + x[7], *src = x[3] == 1u ? d + 48 : ee;
        if (x[3] == 2u) {                          /* (--pref bit 2: on the rescue list - taken 0 -> 1, or the game thread's copy 3) */
            uint32_t *st = (uint32_t *)(void *)(d + 48) + 2, v = 0;
            if (!__atomic_compare_exchange_n(st, &v, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                while (v != 3u) { ff12_uin_yield(); v = __atomic_load_n(st, __ATOMIC_ACQUIRE); }
                src = (const uint8_t *)(uintptr_t)st[1];
            }
        }
        if (x[6]) {                                /* (--upallchk: the range as it was handed on) */
            const uint64_t h = ua_hash(ee, x[0]);
            ua_g[4]++;
            if (h != ((uint64_t)x[5] << 32 | x[4])) {
                ua_g[5]++; ua_g[6] += x[0];
                static unsigned nlog;
                if (nlog++ < 40) LOG("UPALL MISMATCH: EE %08x (%u bytes) handed on at f%llu changed before the VIF1 side read it at ~f%llu\n",
                                     (unsigned)x[7], (unsigned)x[0], (unsigned long long)frame, (unsigned long long)hle_frame);
            }
        }
        ff12_gfx_src_delta = (ptrdiff_t)((intptr_t)ee - (intptr_t)src);
        ff12_tg_rseq = x[2];
        ff12_gfx_do(1, NULL, src, x[0] >> 4, frame);
        ff12_tg_rseq = 0;
        ff12_gfx_src_delta = 0;
    }
    if (x[1]) { __sync_synchronize(); ff12_di_done = x[1]; }   /* (--dmaimg: the reads before the serial) */
}
static void ua_report(void)
{
    if (ua_mode <= 0) return;
    static uint64_t said;
    if (hle_frame / 600 == said) return;
    said = hle_frame / 600;
    static const char *nm[] = FF12_PROD_NAMES;
    char s[700]; int m = 0;
    for (int p = 0; p < PR_N && m < (int)sizeof s - 80; p++)
        if (ua_st[p][0]) m += snprintf(s + m, sizeof s - (size_t)m, " %s %llu (%llu qw, refs %llu / %llu KB)", nm[p], (unsigned long long)ua_st[p][0],
                                       (unsigned long long)ua_st[p][1], (unsigned long long)ua_st[p][2], (unsigned long long)(ua_st[p][3] >> 10));
    LOG("UPALL f%llu: chunks taken by producer (by-reference REFs):%s; left to the kick %llu; REFs copied %llu (%llu KB); closes %llu; check: compared %llu, MISMATCHES %llu (%llu KB)\n",
        (unsigned long long)hle_frame, m ? s : " none", (unsigned long long)ua_g[0], (unsigned long long)ua_g[1], (unsigned long long)(ua_g[2] >> 10),
        (unsigned long long)ua_g[3], (unsigned long long)ua_g[4], (unsigned long long)ua_g[5], (unsigned long long)(ua_g[6] >> 10));
}
#ifndef HLE_VITA
/* host census FF12_UPALL_STAT=<vblanks>: every chunk that reaches the kick, by producer, per present: chunks, those
   --upall would take (CNT / REF only, REF in it, < 512 qw), their quadwords, REFs, REF'd KB DIRECT / other VIF code,
   CNT-only chunks, other shapes */
void ff12_upall_stat(uint32_t start, uint32_t qwc, unsigned prod)
{
    static long long on = -2; static uint64_t f0, a[PR_N][8];
    if (on == -2) { const char *e = getenv("FF12_UPALL_STAT"); on = e ? atoll(e) : 0; f0 = hle_frame; }
    if (on <= 0) return;
    if (prod >= PR_N) prod = 0;
    uint64_t *s = a[prod];
    s[0]++;
    int ok = qwc && qwc < 512 && !(start & 15), refs = 0; uint64_t bd = 0, bo = 0;
    for (u32 q = 0; ok && q < qwc;) {
        const u32 w0 = gw(start + 16 * q), id = (w0 >> 28) & 7, n = w0 & 0xFFFFu;
        if (w0 >> 31) { ok = 0; break; }
        if (id == 1) { if (q + 1 + n > qwc) ok = 0; q += 1 + n; }
        else if (id == 3) {
            const u32 w2 = gw(start + 16 * q + 8), w3 = gw(start + 16 * q + 12);
            const u32 cv = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu;
            if (cv == 0x50 || cv == 0x51) bd += 16u * n; else bo += 16u * n;
            refs++; q += 1;
        } else ok = 0;
    }
    if (ok && refs) { s[1]++; s[2] += qwc; s[3] += (uint64_t)refs; s[4] += bd; s[5] += bo; }
    else if (ok) s[6]++;
    else s[7]++;
    if (hle_frame - f0 >= (uint64_t)on) {
        static const char *nm[] = FF12_PROD_NAMES;
        const double p = (double)(hle_frame - f0) / 2.0;
        char b[1400]; int m = 0;
        for (int k = 0; k < PR_N && m < (int)sizeof b - 120; k++) {
            const uint64_t *t = a[k];
            if (t[0]) m += snprintf(b + m, sizeof b - (size_t)m, " | %s: chunks %.1f, REF chunks %.1f (qw %.0f, REFs %.1f, KB direct %.1f other %.1f), CNT-only %.1f, other %.1f",
                                    nm[k], t[0] / p, t[1] / p, t[2] / p, t[3] / p, t[4] / 1024.0 / p, t[5] / 1024.0 / p, t[6] / p, t[7] / p);
        }
        LOG("UPALLSTAT f%llu per present%s\n", (unsigned long long)hle_frame, b);
        memset(a, 0, sizeof a); f0 = hle_frame;
    }
}
#endif

/* --uiup bit 1 (2): fn_00329910 (the UI texture pass: up to 47 entries of 48 bytes at 0x5794d8; an entry whose flags
   word [+40] holds (1 << a0) | 0xe0 gets its texture and CLUTs uploaded: TBP from 0x3520 up, CBP from 0x4000 down,
   TEX0 stored at [+32], one kick each) made here: the same packet bytes written into the scratchpad half at its put
   pointer (fn_0025f458 / fn_0025f490 / fn_0026b0b8's quadwords, the size helpers fn_0026e320 / fn_0026e390 by their
   jump tables), the same TEX0, then the kick as the original makes it (hle_fn_ff12_c_kick with ra 0x00329f48 and the
   pass's frame: --uiup bit 0 takes it as records). Not done: the D8_CHCR poll before each entry (an MMIO read). A size
   helper case not known here: the original runs (counted). Host FF12_UIUP_CHECK=1: the pass is predicted here first
   (the kick replaced by a capture), memory put back, then the original runs and its kicks / TEX0 words are compared */
#define UP_E0 0x005794d8u
#define UP_S  0x004a7ba0u
FF12_FB(uiup_pass_fb, "uiup: texture pass left to the original", up_st[2])
FF12_FB(uiup_chk_bad, "uiup: texture pass check mismatch", up_st[4])
static int up_e320(u32 w, u32 h, u32 psm, int32_t *out)
{
    const int32_t a = (int32_t)(w * h);
    if (psm >= 59) { *out = a; return 1; }
    switch (gw(0x004d08a0u + 4 * psm)) {
    case 0x0026e344u: case 0x0026e348u: { const int32_t x = (int32_t)((u32)a * 3u); *out = (int32_t)((u32)x + ((u32)x >> 31)) >> 1; return 1; }
    case 0x0026e360u: *out = (a < 0 ? a + 3 : a) >> 2; return 1;
    case 0x0026e378u: *out = (a < 0 ? a + 7 : a) >> 3; return 1;
    case 0x0026e388u: *out = a; return 1;
    }
    return 0;
}
static int up_e390(u32 w, u32 psm, int32_t *out)
{
    const u32 k = psm - 19u;
    int32_t x;
    if (k >= 26u) x = (int32_t)w + 63;
    else switch (gw(0x004d0990u + 4 * k)) {
        case 0x0026e3b8u: x = (int32_t)w + 63; break;
        case 0x0026e3c0u: x = ((int32_t)w + 127) & -128; break;
        case 0x0026e3ccu: x = (int32_t)w; break;
        default: return 0;
    }
    *out = (x < 0 ? x + 63 : x) >> 6;
    return 1;
}
static inline void up_q(u32 *put, u64 lo, u64 hi) { sd_(*put, lo); sd_(*put + 8, hi); *put += 16; }
static u32 up_ad(u32 *put, const u64 *d, const u32 *r, int n, int eop)   /* CNT tag + A+D GIF tag (fn_0025f458 / 490) + n
                                                      A+D quadwords; the tag's VIF codes FLUSH, DIRECTHL qwc */
{
    const u32 tag = *put; *put += 16;
    const u32 gif = *put;
    up_q(put, 0x1000000000000000ull | (eop ? 0x8000u : 0u) | (u32)n, 14);
    for (int k = 0; k < n; k++) up_q(put, d[k], r[k]);
    const u64 qwc = (u64)(((*put - tag) >> 4) - 1u);
    sd_(tag, 0x10000000ull | qwc);
    sd_(tag + 8, qwc ? (qwc << 32) | 0x5100000011000000ull : 0);
    (void)gif;
    return tag;
}
static void up_img(u32 *put, int32_t qwc, u32 src)   /* fn_0026b0b8: per 16384 quadwords a CNT 1 (NOP, DIRECTHL 1) with
                                                      an IMAGE GIF tag (EOP), then a REF of the data (NOP, DIRECTHL n) */
{
    for (int32_t done = 0; done < qwc;) {
        int32_t n = qwc - done; if (n > 16384) n = 16384;
        up_q(put, 0x10000001ull, 0x5100000100000000ull);
        up_q(put, 0x0800000000008000ull | (u32)n, 0);
        up_q(put, (u64)(0x30000000u | (u32)n) | (u64)(src + 16u * (u32)done) << 32, (u64)(0x51000000u | (u32)n) << 32);
        done += n;
    }
}
static int up_cap_on;                              /* (check) the kick replaced by a capture */
static uint8_t up_cap[2][32768]; static u32 up_capn[2], up_capk[2];   /* (check) [0] predicted, [1] the original's kicks */
void ff12_uiup_capkick(R5900Ctx *c, uint32_t st, uint32_t qwc)   /* (host: pack_main's kick, ra 0x00329f48, while armed) */
{
    (void)c;
    if (up_cap_on != 2 || up_capn[1] + 16 * qwc > sizeof up_cap[1]) return;
    memcpy(up_cap[1] + up_capn[1], hle_ram + (st & (HLE_RAM_SIZE - 1)), 16 * qwc);
    up_capn[1] += 16 * qwc; up_capk[1]++;
}
static u64 up_tex0[47];
void GUEST_FN(ff12_uiup_pass)(R5900Ctx *c);
void hle_fn_ff12_c_kick(R5900Ctx *c);
static int up_run(R5900Ctx *c, int dry)
{
    const u32 a0 = (u32)c->r[4].d[0];
    const u64 mask = (u64)(int64_t)(int32_t)((1u << (a0 & 31)) | 0xe0u);
    int32_t clutw, bw16;
    if (!up_e320(16, 16, 0, &clutw) || !up_e390(16, 0, &bw16)) return 0;
    const int32_t clutblk = (clutw + 63) >> 6, clutq = clutw / 4;
    /* (the helper cases first: nothing written before a refusal) */
    for (u32 i = 0; i < 47; i++) {
        const u32 E = UP_E0 + 48 * i; const u64 fl = gd(E + 40);
        if ((fl & mask) != mask) continue;
        const u32 hdr = gw(E + 24), w = gh(hdr + 20), h = gh(hdr + 22), psm = (u32)(fl >> 8) & 0x3f;
        int32_t bw, sz;
        if (!w || !h || !up_e390(w, psm, &bw) || !up_e320(w, h, psm, &sz) || sz < 0) return 0;
    }
    const u64 ra0 = c->r[31].d[0], sp0 = c->r[29].d[0];
    int32_t tbp = 0x3520, cbp = 0x4000;
    u64 v0 = c->r[2].d[0];
    int any = 0;
    for (u32 i = 0; i < 47; i++) {
        const u32 E = UP_E0 + 48 * i; const u64 fl = gd(E + 40);
        if ((fl & mask) != mask) { v0 = fl & mask; any = 0; continue; }
        const u32 hdr = gw(E + 24), w = gh(hdr + 20), h = gh(hdr + 22), psm = (u32)(fl >> 8) & 0x3f;
        int32_t bw, sz;
        up_e390(w, psm, &bw); up_e320(w, h, psm, &sz);
        const u32 half = UP_S + 16 * gw(UP_S + 32);
        u32 put = gw(half + 4);
        const u32 put0 = put;
        {   const u64 d[4] = {(u64)(uint32_t)tbp << 32 | (u64)(int64_t)bw << 48 | (u64)psm << 56, 0, (u64)w | (u64)h << 32, 0};
            const u32 r[4] = {0x50, 0x51, 0x52, 0x53};
            up_ad(&put, d, r, 4, 0); }
        up_img(&put, sz / 4, hdr + gh(hdr + 12));
        {   const u64 d[1] = {0}; const u32 r[1] = {0x3f}; up_ad(&put, d, r, 1, 1); }
        const int32_t tbp0 = tbp;
        tbp += (sz + 63) >> 6;
        for (int32_t k = ((int32_t)gh(hdr + 14) + 255) >> 8; k != 0;) {
            k--;
            cbp -= clutblk;
            const u64 d[4] = {(u64)(uint32_t)cbp << 32 | (u64)(int64_t)bw16 << 48, 0, 0x0000001000000010ull, 0};
            const u32 r[4] = {0x50, 0x51, 0x52, 0x53};
            up_ad(&put, d, r, 4, 0);
            up_img(&put, clutq, gw(E + 16) + ((u32)k << 10));
            const u64 d1[1] = {0}; const u32 r1[1] = {0x3f}; up_ad(&put, d1, r1, 1, 1);
        }
        const u32 tw = 31u - (u32)__builtin_clz(2u * w - 1u), th = 31u - (u32)__builtin_clz(2u * h - 1u);
        const u64 tex0 = (u64)(int64_t)tbp0 | (u64)(int64_t)bw << 14 | (u64)psm << 20 | (u64)tw << 26 | (u64)th << 30 |
                         1ull << 34 | (u64)(int64_t)cbp << 37 | 1ull << 61;
        up_st[1]++;
        if (dry) {                                 /* (check: the capture, then fn_0025d518's half swap) */
            const u32 st = gw(half);
            const u32 nq = (put - st) >> 4;
            if (up_capn[0] + 16 * nq <= sizeof up_cap[0]) { memcpy(up_cap[0] + up_capn[0], hle_ram + (st & (HLE_RAM_SIZE - 1)), 16 * nq); up_capn[0] += 16 * nq; }
            up_capk[0]++;
            up_tex0[i] = tex0;
            const u32 idx = gw(UP_S + 32), o = UP_S + 16 * (1u - idx);
            sw_(half + 4, put); sw_(UP_S + 32, 1u - idx); sw_(o + 4, gw(o));
            continue;
        }
        (void)put0;
        sw_(half + 4, put);
        sd_(E + 32, tex0);
        c->r[31].d[0] = 0x00329f48ull;
        c->r[29].d[0] = sp0 - 224;
        hle_fn_ff12_c_kick(c);                     /* (fn_0025d518 as the original calls it) */
        v0 = c->r[2].d[0]; any = 1;
    }
    (void)any;
    c->r[31].d[0] = ra0; c->r[29].d[0] = sp0;
    if (!dry) c->r[2].d[0] = v0;
    return 1;
}
HLE_FN(ff12_uiup_pass)
{
    U5T(U5T_UIUP);
    if (!(ff12_uiup() & 2) || hle_in_intr) { GUEST_FN(ff12_uiup_pass)(c); return; }
#ifndef HLE_VITA
    static int chk = -1; if (chk < 0) { const char *e = getenv("FF12_UIUP_CHECK"); chk = e && atoi(e); }
    if (chk) {                                     /* predict (memory put back), then the original, then compare */
        static uint8_t spr[16384], hv[2][8192], ent[47 * 48]; uint8_t st[48];
        const u32 h0 = gw(UP_S) & (HLE_RAM_SIZE - 1), h1 = gw(UP_S + 16) & (HLE_RAM_SIZE - 1);
        memcpy(spr, hle_ram, 16384); memcpy(ent, hle_ram + UP_E0, sizeof ent); memcpy(st, hle_ram + UP_S, 48);
        memcpy(hv[0], hle_ram + h0, 8192); memcpy(hv[1], hle_ram + h1, 8192);
        { static int said; if (!said++) LOG("UIUP check: packet halves at %08x / %08x\n", gw(UP_S), gw(UP_S + 16)); }
        up_capn[0] = up_capn[1] = up_capk[0] = up_capk[1] = 0;
        memset(up_tex0, 0, sizeof up_tex0);
        R5900Ctx c2 = *c;
        int ok = up_run(&c2, 1);
        memcpy(hle_ram, spr, 16384); memcpy(hle_ram + UP_E0, ent, sizeof ent); memcpy(hle_ram + UP_S, st, 48);
        memcpy(hle_ram + h0, hv[0], 8192); memcpy(hle_ram + h1, hv[1], 8192);
        up_cap_on = 2;
        GUEST_FN(ff12_uiup_pass)(c);
        up_cap_on = 0;
        if (!ok) { up_st[2]++; return; }
        up_st[3] += up_capk[1];
        int bad = up_capk[0] != up_capk[1] || up_capn[0] != up_capn[1] || memcmp(up_cap[0], up_cap[1], up_capn[0]);
        if (bad) { up_st[4]++; LOG("UIUP check f%llu: MISMATCH kicks %u / %u, bytes %u / %u\n", (unsigned long long)hle_frame, up_capk[0], up_capk[1], up_capn[0], up_capn[1]); }
        for (u32 i = 0; i < 47; i++) if (up_tex0[i] && up_tex0[i] != gd(UP_E0 + 48 * i + 32)) { up_st[5]++; LOG("UIUP check f%llu: TEX0 %u %016llx / %016llx\n", (unsigned long long)hle_frame, i, (unsigned long long)up_tex0[i], (unsigned long long)gd(UP_E0 + 48 * i + 32)); }
        up_st[0]++;
        return;
    }
#endif
    if (!up_run(c, 0)) { up_st[2]++; GUEST_FN(ff12_uiup_pass)(c); return; }
    up_st[0]++;
}

/* ------------------------------------------------------------------ VIF1 side */
/* the VU1 program at a10 (micro words 0x142 .. 0x203) on a batch: the GIF packet it XGKICKs, quadword by quadword, as
   its translation computes it (the same float operations in the same order under the same FPU mode; CLF = the operand
   clamp). Words the GS does not read are written as the program would compute them from never-written inputs: 0. */
#define MG_INLINE static inline __attribute__((always_inline))
MG_INLINE float U_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
MG_INLINE u32 B_(float f) { u32 u; memcpy(&u, &f, 4); return u; }
MG_INLINE float CLF(float x) { return U_(vu0_clamp(B_(x))); }
MG_INLINE float fdivq(float s, float t)
{
    if ((B_(t) & 0x7FFFFFFFu) == 0) return U_(((B_(s) ^ B_(t)) & 0x80000000u) | 0x7F7FFFFFu);
    return s / t;
}
MG_INLINE u32 ftoi(u32 x, int shift)
{
    if ((x & 0x7F800000u) == 0x7F800000u) x = (x & 0x80000000u) | 0x7F7FFFFFu;
    float f = U_(x) * (shift == 0 ? 1.0f : 16.0f);
    const u32 b = B_(f);
    if ((b & 0x7FFFFFFFu) >= 0x4F000000u) return (b >> 31) ? 0x80000000u : 0x7FFFFFFFu;
    return (u32)(int32_t)f;
}
static inline void q4(uint8_t *o, u32 a, u32 b, u32 c, u32 d) { u32 w[4] = {a, b, c, d}; memcpy(o, w, 16); }
static inline void q2(uint8_t *o, u64 lo, u64 hi) { memcpy(o, &lo, 8); memcpy(o + 8, &hi, 8); }
static u32 expand(const UHead *h, const USpr *s, uint8_t *out)
{
    u32 q = 0;
    q2(out + 16 * q++, 0x1000000000000002ull, 14);  /* the TEST / ALPHA tag the close unpacked at 0xf0 */
    q2(out + 16 * q++, h->test, 0x47);
    q2(out + 16 * q++, h->alpha, 0x42);
    float m[16];
    for (int k = 0; k < 16; k++) m[k] = CLF(U_(h->mat[k]));   /* vf1..vf4 (operands: clamped) */
    const float sc[4] = {(float)h->csc[0], (float)h->csc[1], (float)h->csc[2], (float)h->csc[3]};   /* vf17 itof0 */
    const float r128 = CLF(U_(0x3c000000u)), half = CLF(U_(0x3f000000u));
    /* vf15: (0 + clamp(-0x8000 as bits), 0, 0, 0xffff8000), rotated (MR32) after each vertex: XYZF2 word 3 */
    u32 f15[4] = {B_(0.0f + CLF(U_(0xFFFF8000u))), 0, 0, 0xFFFF8000u};
    for (u32 i = 0; i < h->n; i++) {
        const USpr *p = &s[i];
        q2(out + 16 * q++, 0x3000000000000001ull, 0xeee);   /* header qw6 */
        { u32 w[4]; memcpy(w, &p->tex0, 8); w[2] = 6; w[3] = p->flags; memcpy(out + 16 * q++, w, 16); }
        q2(out + 16 * q++, p->q1d, p->q1r);
        q2(out + 16 * q++, (p->flags & 2u) ? h->tex1 : 0, 0x14);   /* the header's TEX1 when scaled */
        q2(out + 16 * q++, (0xD000400000000001ull | ((u64)h->prim << 47)) | ((p->flags & 1u) ? 0x8000ull : 0), 0x000431431431431eull);
        q2(out + 16 * q++, p->clamp, 8);
        for (int v = 0; v < 4; v++) {
            const int32_t xi = (v & 1) ? p->x1 : p->x0, yi = (v & 2) ? p->y1 : p->y0;
            const int32_t ui = (v & 1) ? p->u1 : p->u0, vi = (v & 2) ? p->v1 : p->v0;
            /* RGBA: itof0 * vf17 * (1/128), ftoi0 */
            u32 cw[4];
            for (int l = 0; l < 4; l++) {
                float f = (float)(int32_t)p->rgba[4 * v + l];
                f = f * sc[l];
                f = f * r128;
                cw[l] = ftoi(B_(f), 0);
            }
            q4(out + 16 * q++, cw[0], cw[1], cw[2], cw[3]);
            /* UV: itof0 + 0.5, ftoi4 (words 2 / 3: flags or never written) */
            const float fu = (float)ui + half, fv = (float)vi + half;
            const u32 w2 = v == 0 ? p->uvf : 0;
            q4(out + 16 * q++, ftoi(B_(fu), 4), ftoi(B_(fv), 4), ftoi(B_((float)(int32_t)w2 + half), 4), ftoi(B_(0.0f + half), 4));
            /* XYZ: M (x, y, z bits, 1), / w, ftoi4; Z the raw bits; word 3 vf15.w */
            const float fx = (float)xi, fy = (float)yi, fz = CLF(U_(p->z));
            float a0 = m[0] * fx, a1 = m[1] * fx, a2 = m[2] * fx, a3 = m[3] * fx;
            a0 = a0 + (m[4] * fy); a1 = a1 + (m[5] * fy); a2 = a2 + (m[6] * fy); a3 = a3 + (m[7] * fy);
            a0 = a0 + (m[8] * fz); a1 = a1 + (m[9] * fz); a2 = a2 + (m[10] * fz); a3 = a3 + (m[11] * fz);
            const float o0 = a0 + (m[12] * 1.0f), o1 = a1 + (m[13] * 1.0f), o3 = a3 + (m[15] * 1.0f);
            (void)a2;
            const float qn = fdivq(1.0f, o3);
            const float x11 = o0 * qn, y11 = o1 * qn;
            q4(out + 16 * q++, ftoi(B_(x11), 4), ftoi(B_(y11), 4), p->z, f15[3]);
            const u32 t = f15[0]; f15[0] = f15[1]; f15[1] = f15[2]; f15[2] = f15[3]; f15[3] = t;
        }
    }
    return q;
}

/* --uinat2 bit 0 (uinat3 S1a): the batch as the GS-visible values of expand()'s packet (ff12_gs.h GsUisHdr + n
   GsUisSpr) - the same float operations in the same order, only the bits the GS (ui_kick) reads kept: TEST, ALPHA,
   per sprite TEX0, TEX2 / NOP, TEX1, CLAMP, and per vertex RGBA bytes, UV 14 bits, X Y 16 bits, Z 24 bits, F, ADC */
#include "ff12_gs.h"
static u32 uis_build(const UHead *h, const USpr *s, uint8_t *out)
{
    GsUisHdr hd = {h->n, h->prim, {0, 0}, h->test, h->alpha};
    memcpy(out, &hd, sizeof hd);
    GsUisSpr *o = (GsUisSpr *)(void *)(out + sizeof hd);
    float m[16];
    for (int k = 0; k < 16; k++) m[k] = CLF(U_(h->mat[k]));
    const float sc[4] = {(float)h->csc[0], (float)h->csc[1], (float)h->csc[2], (float)h->csc[3]};
    const float r128 = CLF(U_(0x3c000000u)), half = CLF(U_(0x3f000000u));
    u32 f15[4] = {B_(0.0f + CLF(U_(0xFFFF8000u))), 0, 0, 0xFFFF8000u};
    for (u32 i = 0; i < h->n; i++, o++) {
        const USpr *p = &s[i];
        o->tex0 = p->tex0; o->q1d = p->q1d; o->q1r = p->q1r;
        o->tex1 = (p->flags & 2u) ? h->tex1 : 0;
        o->clamp = p->clamp;
        o->adc = 0;
        for (int v = 0; v < 4; v++) {
            const int32_t xi = (v & 1) ? p->x1 : p->x0, yi = (v & 2) ? p->y1 : p->y0;
            const int32_t ui = (v & 1) ? p->u1 : p->u0, vi = (v & 2) ? p->v1 : p->v0;
            u32 rgba = 0;
            for (int l = 0; l < 4; l++) {
                float f = (float)(int32_t)p->rgba[4 * v + l];
                f = f * sc[l];
                f = f * r128;
                rgba |= (ftoi(B_(f), 0) & 255u) << (8 * l);
            }
            const float fu = (float)ui + half, fv = (float)vi + half;
            const u32 uu = ftoi(B_(fu), 4) & 0x3FFFu, vv = ftoi(B_(fv), 4) & 0x3FFFu;
            const float fx = (float)xi, fy = (float)yi, fz = CLF(U_(p->z));
            float a0 = m[0] * fx, a1 = m[1] * fx, a2 = m[2] * fx, a3 = m[3] * fx;
            a0 = a0 + (m[4] * fy); a1 = a1 + (m[5] * fy); a2 = a2 + (m[6] * fy); a3 = a3 + (m[7] * fy);
            a0 = a0 + (m[8] * fz); a1 = a1 + (m[9] * fz); a2 = a2 + (m[10] * fz); a3 = a3 + (m[11] * fz);
            const float o0 = a0 + (m[12] * 1.0f), o1 = a1 + (m[13] * 1.0f), o3 = a3 + (m[15] * 1.0f);
            (void)a2;
            const float qn = fdivq(1.0f, o3);
            const float x11 = o0 * qn, y11 = o1 * qn;
            const u32 w3 = f15[3];
            o->v[v].rgba = rgba;
            o->v[v].uv = uu | vv << 16;
            o->v[v].xy = (ftoi(B_(x11), 4) & 0xFFFFu) | (ftoi(B_(y11), 4) & 0xFFFFu) << 16;
            o->v[v].zf = ((p->z >> 4) & 0xFFFFFFu) | ((w3 >> 4) & 0xFFu) << 24;
            o->adc |= ((w3 >> 15) & 1u) << v;
            const u32 t = f15[0]; f15[0] = f15[1]; f15[1] = f15[2]; f15[2] = f15[3]; f15[3] = t;
        }
    }
    return (u32)sizeof hd + h->n * (u32)sizeof(GsUisSpr);
}
#ifndef HLE_VITA
/* host check FF12_UINAT2_CHECK=1: the record's values against expand()'s packet as ui_kick decodes it */
static uint64_t uis_chk[2];                        /* batches compared, MISMATCHES */
static void uis_check(const UHead *h, const USpr *s, const uint8_t *rec, const uint8_t *pk)
{
    uis_chk[0]++;
    GsUisHdr hd; memcpy(&hd, rec, sizeof hd);
    const GsUisSpr *o = (const GsUisSpr *)(const void *)(rec + sizeof hd);
    int bad = 0;
    u64 lo, hi;
    #define QW(q) (memcpy(&lo, pk + 16 * (q), 8), memcpy(&hi, pk + 16 * (q) + 8, 8))
    QW(1); bad |= lo != hd.test || (hi & 255) != 0x47;
    QW(2); bad |= lo != hd.alpha || (hi & 255) != 0x42;
    for (u32 i = 0; i < h->n && !bad; i++) {
        const u32 b = 3 + 18 * i;
        QW(b + 1); bad |= lo != o[i].tex0 || (hi & 255) != 6;
        QW(b + 2); bad |= lo != o[i].q1d || (hi & 255) != o[i].q1r;
        QW(b + 3); bad |= lo != o[i].tex1 || (hi & 255) != 0x14;
        QW(b + 4); bad |= ((lo >> 47) & 0x7FF) != hd.prim || !((lo >> 46) & 1);
        QW(b + 5); bad |= lo != o[i].clamp || (hi & 255) != 8;
        for (int v = 0; v < 4; v++) {
            u32 w[12];
            memcpy(w, pk + 16 * (b + 6 + 3 * v), 48);
            const GsUisV *x = &o[i].v[v];
            bad |= (w[0] & 255) != (x->rgba & 255) || (w[1] & 255) != ((x->rgba >> 8) & 255) || (w[2] & 255) != ((x->rgba >> 16) & 255) ||
                   (w[3] & 255) != (x->rgba >> 24);
            bad |= (w[4] & 0x3FFF) != (x->uv & 0x3FFF) || (w[5] & 0x3FFF) != (x->uv >> 16);
            bad |= (w[8] & 0xFFFF) != (x->xy & 0xFFFF) || (w[9] & 0xFFFF) != (x->xy >> 16) || ((w[10] >> 4) & 0xFFFFFF) != (x->zf & 0xFFFFFF) ||
                   ((w[11] >> 4) & 255) != (x->zf >> 24) || ((w[11] >> 15) & 1) != ((o[i].adc >> v) & 1);
        }
    }
    #undef QW
    if (bad) { if (uis_chk[1]++ < 10) LOG("UINAT2 CHECK MISMATCH f%llu: batch of %u sprites\n", (unsigned long long)hle_frame, h->n); }
}
#endif
#ifndef FF12_DEF_UINAT2
#define FF12_DEF_UINAT2 0                          /* (a default: ff12_defaults.h) */
#endif
int ff12_uinat2_opt = -1;                          /* --uinat2 N (pack_main.c; host FF12_UINAT2); default FF12_DEF_UINAT2 */
static int u2_mode = -1;
int ff12_uinat2(void)
{
    if (u2_mode >= 0) return u2_mode;
    const char *e = getenv("FF12_UINAT2");
    u2_mode = ff12_uinat2_opt >= 0 ? ff12_uinat2_opt : e ? atoi(e) : FF12_DEF_UINAT2;
    if (u2_mode) LOG("UINAT2: --uinat2 %d: bit 0 the native sprite batches to the GS as records (gs_uis_rec), not GIF packets; bit 1 their runs' key "
                     "without clamp_inside; bit 2 the other UI-family packets pre-walked (gs_uip_rec); bit 8 --uiup REFs on the rescue list when not by reference\n", u2_mode);
    return u2_mode;
}
static uint64_t u2_st[4];                          /* records sent, their sprites, batches left to the packet (not ui_on) */
int ff12_vif1_uis_ok(void);                        /* ff12_vif1.c: the batch's kick would be a UI-family one (ui_kick) */
void ff12_vif1_uis_kick(const uint8_t *rec, uint32_t nb);   /* ff12_vif1.c: the record handed on as the kick would be */
void ff12_vif1_uin_mscal(void);                    /* ff12_vif1.c: an MSCAL's TOP / ITOP / double-buffer effects */
void ff12_vif1_uin_kick(const uint8_t *pk, uint32_t qw);   /* ff12_vif1.c: a GIF packet as the XGKICK hands it on */
int ff12_vif1_a10_ok(void);                        /* ff12_vif1.c: micro memory holds the a10 program */
void ff12_vif1_data(const uint8_t *p, uint32_t nwords);
void ff12_to_gif(int path, const uint8_t *d, uint32_t nq);
extern ptrdiff_t ff12_gfx_src_delta;
extern const uint8_t *ff12_direct_buf, *ff12_direct_src;

/* the batch as the original chunk's VIF codes (the interpreter, the translated VU1 program) */
static void run_vifcodes(const UHead *h, const USpr *s)
{
    static uint32_t w[4 * (8 + 16 * UB_MAX + 16)] __attribute__((aligned(16)));
    u32 n = 0, nh = 8 + 16 * h->n;
    w[n++] = 0; w[n++] = 0; w[n++] = 0x11000000u; w[n++] = 0x6c008000u | (nh << 16);
    memcpy(w + n, h->mat, 64); n += 16;
    q2((uint8_t *)(w + n), h->tex1, 0x14); n += 4;
    memcpy(w + n, h->csc, 16); n += 4;
    q2((uint8_t *)(w + n), 0x3000000000000001ull, 0xeee); n += 4;
    q2((uint8_t *)(w + n), 0xD000400000000001ull | ((u64)h->prim << 47), 0x000431431431431eull); n += 4;
    for (u32 i = 0; i < h->n; i++) {
        const USpr *p = &s[i];
        memcpy(w + n, &p->tex0, 8); w[n + 2] = 6; w[n + 3] = p->flags; n += 4;
        q2((uint8_t *)(w + n), p->q1d, p->q1r); n += 4;
        q2((uint8_t *)(w + n), 0, 0x14); n += 4;
        q2((uint8_t *)(w + n), p->clamp, 8); n += 4;
        for (int v = 0; v < 4; v++) {
            for (int l = 0; l < 4; l++) w[n + l] = p->rgba[4 * v + l];
            n += 4;
            w[n] = (u32)((v & 1) ? p->u1 : p->u0); w[n + 1] = (u32)((v & 2) ? p->v1 : p->v0); w[n + 2] = v == 0 ? p->uvf : 0; w[n + 3] = 0; n += 4;
            w[n] = (u32)((v & 1) ? p->x1 : p->x0); w[n + 1] = (u32)((v & 2) ? p->y1 : p->y0); w[n + 2] = p->z; w[n + 3] = 0; n += 4;
        }
    }
    w[n++] = 0; w[n++] = 0; w[n++] = 0x10000000u; w[n++] = 0x6c0380f0u;
    q2((uint8_t *)(w + n), 0x1000000000000002ull, 14); n += 4;
    q2((uint8_t *)(w + n), h->test, 0x47); n += 4;
    q2((uint8_t *)(w + n), h->alpha, 0x42); n += 4;
    w[n++] = 0; w[n++] = 0; w[n++] = 0x10000000u; w[n++] = 0x14000000u | (0xa10u >> 3);
    ff12_gfx_src_delta = 0;
    ff12_vif1_data((const uint8_t *)w, n);
}

/* --uinat bit 9: the @800 program (micro 0x100 .. 0x117, its vertex subroutine 0x1e2 .. 0x203) on one UI_S800 record:
   the GIF packet it XGKICKs from TOP + 0x100 - the A+D tag of 6 (TEX0, TEX2 / NOP, TEX1: the header's when UV word 2
   has bit 1, else 0; CLAMP, TEST, ALPHA), the PRIM tag (4 loops of RGBAQ UV XYZF2, EOP), 4 vertices: RGBA itof0 x the
   colour scale x I (1/128) ftoi0; UV itof0 + 0.5 ftoi4 (words 2 / 3: the program's from inputs the GS does not read);
   XYZ the matrix x (x, y, z bits, 1), / w, ftoi4, Z the raw bits, word 3 vf15.w = 0 (vf15 = vf00 - vf00, rotated). The
   same float operations in the same order as its translation (ff12_vu1_e7e539383e275ec3.c entry e100). */
static void v800(const UHead *h, const USpr *p, int v, u32 *cw, u32 *uv, u32 *xy)
{
    const float sc[4] = {(float)h->csc[0], (float)h->csc[1], (float)h->csc[2], (float)h->csc[3]};   /* vf17 itof0 */
    const float r128 = CLF(U_(0x3c000000u)), half = CLF(U_(0x3f000000u));
    const int32_t xi = (v & 1) ? p->x1 : p->x0, yi = (v & 2) ? p->y1 : p->y0;
    const int32_t ui = (v & 1) ? p->u1 : p->u0, vi = (v & 2) ? p->v1 : p->v0;
    for (int l = 0; l < 4; l++) {
        float f = (float)(int32_t)p->rgba[4 * v + l];
        f = f * sc[l];
        f = f * r128;
        cw[l] = ftoi(B_(f), 0);
    }
    const u32 w2 = v == 0 ? p->uvf : 0;
    uv[0] = ftoi(B_((float)ui + half), 4); uv[1] = ftoi(B_((float)vi + half), 4);
    uv[2] = ftoi(B_((float)(int32_t)w2 + half), 4); uv[3] = ftoi(B_(0.0f + half), 4);
    float m[16];
    for (int k = 0; k < 16; k++) m[k] = CLF(U_(h->mat[k]));
    const float fx = (float)xi, fy = (float)yi, fz = CLF(U_(p->z));
    float a0 = m[0] * fx, a1 = m[1] * fx, a2 = m[2] * fx, a3 = m[3] * fx;
    a0 = a0 + (m[4] * fy); a1 = a1 + (m[5] * fy); a2 = a2 + (m[6] * fy); a3 = a3 + (m[7] * fy);
    a0 = a0 + (m[8] * fz); a1 = a1 + (m[9] * fz); a2 = a2 + (m[10] * fz); a3 = a3 + (m[11] * fz);
    const float o0 = a0 + (m[12] * 1.0f), o1 = a1 + (m[13] * 1.0f), o3 = a3 + (m[15] * 1.0f);
    (void)a2;
    const float qn = fdivq(1.0f, o3);
    xy[0] = ftoi(B_(o0 * qn), 4); xy[1] = ftoi(B_(o1 * qn), 4); xy[2] = p->z; xy[3] = 0;
}
static u32 expand800(const UHead *h, const USpr *p, uint8_t *out)
{
    u32 q = 0;
    q2(out + 16 * q++, 0x1000000000000006ull, 14);
    q2(out + 16 * q++, p->tex0, 6);
    q2(out + 16 * q++, p->q1d, p->q1r);
    q2(out + 16 * q++, (p->flags & 2u) ? h->tex1 : 0, 0x14);
    q2(out + 16 * q++, p->clamp, 8);
    q2(out + 16 * q++, h->test, 0x47);
    q2(out + 16 * q++, h->alpha, 0x42);
    q2(out + 16 * q++, 0x3000400000008004ull | ((u64)h->prim << 47), 0x431);
    for (int v = 0; v < 4; v++) {
        u32 cw[4], uv[4], xy[4];
        v800(h, p, v, cw, uv, xy);
        q4(out + 16 * q++, cw[0], cw[1], cw[2], cw[3]);
        q4(out + 16 * q++, uv[0], uv[1], uv[2], uv[3]);
        q4(out + 16 * q++, xy[0], xy[1], xy[2], xy[3]);
    }
    return q;
}
static u32 uis_build800(const UHead *h, const USpr *p, uint8_t *out)   /* (as uis_build: the GS-visible values) */
{
    GsUisHdr hd = {1, h->prim, {0, 0}, h->test, h->alpha};
    memcpy(out, &hd, sizeof hd);
    GsUisSpr *o = (GsUisSpr *)(void *)(out + sizeof hd);
    o->tex0 = p->tex0; o->q1d = p->q1d; o->q1r = p->q1r;
    o->tex1 = (p->flags & 2u) ? h->tex1 : 0;
    o->clamp = p->clamp;
    o->adc = 0;
    for (int v = 0; v < 4; v++) {
        u32 cw[4], uv[4], xy[4];
        v800(h, p, v, cw, uv, xy);
        o->v[v].rgba = (cw[0] & 255u) | (cw[1] & 255u) << 8 | (cw[2] & 255u) << 16 | (cw[3] & 255u) << 24;
        o->v[v].uv = (uv[0] & 0x3FFFu) | (uv[1] & 0x3FFFu) << 16;
        o->v[v].xy = (xy[0] & 0xFFFFu) | (xy[1] & 0xFFFFu) << 16;
        o->v[v].zf = (p->z >> 4) & 0xFFFFFFu;
    }
    return (u32)sizeof hd + (u32)sizeof(GsUisSpr);
}
/* the original chunk's VIF codes (the interpreter, the translated @800 program) */
static void run_vifcodes800(const UHead *h, const USpr *p)
{
    static uint32_t w[4 * 32] __attribute__((aligned(16)));
    u32 n = 0;
    w[n++] = 0; w[n++] = 0; w[n++] = 0x10000000u; w[n++] = 0x6c128000u;
    memcpy(w + n, h->mat, 64); n += 16;
    for (int v = 0; v < 4; v++) {
        for (int l = 0; l < 4; l++) w[n + l] = p->rgba[4 * v + l];
        n += 4;
        w[n] = (u32)((v & 1) ? p->u1 : p->u0); w[n + 1] = (u32)((v & 2) ? p->v1 : p->v0); w[n + 2] = v == 0 ? p->uvf : 0; w[n + 3] = 0; n += 4;
        w[n] = (u32)((v & 1) ? p->x1 : p->x0); w[n + 1] = (u32)((v & 2) ? p->y1 : p->y0); w[n + 2] = p->z; w[n + 3] = 0; n += 4;
    }
    q2((uint8_t *)(w + n), h->tex1, 0x14); n += 4;
    memcpy(w + n, h->csc, 16); n += 4;
    w[n++] = 0; w[n++] = 0; w[n++] = 0x10000000u; w[n++] = 0x6c088100u;
    q2((uint8_t *)(w + n), 0x1000000000000006ull, 14); n += 4;
    q2((uint8_t *)(w + n), p->tex0, 6); n += 4;
    q2((uint8_t *)(w + n), p->q1d, p->q1r); n += 4;
    q2((uint8_t *)(w + n), 0, 0x14); n += 4;
    q2((uint8_t *)(w + n), p->clamp, 8); n += 4;
    q2((uint8_t *)(w + n), h->test, 0x47); n += 4;
    q2((uint8_t *)(w + n), h->alpha, 0x42); n += 4;
    q2((uint8_t *)(w + n), 0x3000400000008004ull | ((u64)h->prim << 47), 0x431); n += 4;
    w[n++] = 0; w[n++] = 0; w[n++] = 0x10000000u; w[n++] = 0x14000000u | (0x800u >> 3);
    ff12_gfx_src_delta = 0;
    ff12_vif1_data((const uint8_t *)w, n);
}
int ff12_vif1_800_ok(void);
void ff12_vif1_uin_mscal_at(uint32_t addr);
#ifndef HLE_VITA
void ff12_vif1_u800_poison(void);
static uint8_t chk8_pk[16 * 24] __attribute__((aligned(16)));
static u32 chk8_qw;
static int chk8_armed;
#endif
static void u800_do(const uint8_t *d, int check, uint8_t *pk)
{
    const UHead *h = (const UHead *)(const void *)d;
    const USpr *p = (const USpr *)(const void *)(d + sizeof(UHead));
#ifndef HLE_VITA
    if (check) { if (chk8_armed) u8_st[11]++; chk8_qw = expand800(h, p, chk8_pk); chk8_armed = 1; return; }
#else
    (void)check;
#endif
    if ((un_mode & 4) && ff12_vif1_800_ok()) {
        u8_st[9]++;
        if ((ff12_uinat2() & 1) && !(un_mode & 8) && gs_ui_on() && ff12_vif1_uis_ok()) {
            static uint8_t ub[sizeof(GsUisHdr) + sizeof(GsUisSpr)] __attribute__((aligned(16)));
            const u32 n = uis_build800(h, p, ub);
            ff12_vif1_uin_mscal_at(0x800);
#ifndef HLE_VITA
            ff12_vif1_u800_poison();
#endif
            ff12_vif1_uis_kick(ub, n);
            return;
        }
        expand800(h, p, pk);
        ff12_vif1_uin_mscal_at(0x800);
#ifndef HLE_VITA
        ff12_vif1_u800_poison();
#endif
        if (!(un_mode & 8)) ff12_vif1_uin_kick(pk, 0);
        return;
    }
    u8_st[10]++;
    run_vifcodes800(h, p);
}

void ff12_vif_frame_chk(uint64_t frame);
void ff12_uin_do(const void *rec, uint32_t nb, uint64_t frame)
{
    ff12_vif_frame_chk(frame);
    static uint8_t pk[16384] __attribute__((aligned(64)));
    const uint8_t *p = (const uint8_t *)rec, *e = p + nb;
    while (p + 16 <= e) {
        u32 hd[4];
        memcpy(hd, p, 16);
        const uint8_t *d = p + 16;
        p = d + ((hd[1] + 15) & ~15u);
        if (hd[0] == UI_SPR) {
            const UHead *h = (const UHead *)d;
            const USpr *s = (const USpr *)(d + sizeof(UHead));
#ifndef HLE_VITA
            {   /* (host census FF12_UISAME=1: records byte-identical to the record at the same index of the last frame) */
                static int on = -1; if (on < 0) { const char *c = getenv("FF12_UISAME"); on = c && atoi(c); }
                if (on) {
                    static uint64_t hp[2][512], fr, cur; static u32 ix, np; static uint64_t st[4];
                    if (frame != fr) {
                        if (fr && (frame / 600 != fr / 600))
                            LOG("UISAME f%llu: records %llu, same as the last frame's at that index %llu (sprites %llu / %llu)\n",
                                (unsigned long long)frame, (unsigned long long)st[0], (unsigned long long)st[1], (unsigned long long)st[2], (unsigned long long)st[3]);
                        fr = frame; cur ^= 1; np = ix; ix = 0;
                    }
                    uint64_t hh = 1469598103934665603ull;
                    for (u32 k = 0; k + 8 <= hd[1]; k += 8) { uint64_t w; memcpy(&w, d + k, 8); hh = (hh ^ w) * 1099511628211ull; }
                    st[0]++; st[3] += h->n;
                    if (ix < 512) { if (ix < np && hp[cur ^ 1][ix] == hh) { st[1]++; st[2] += h->n; } hp[cur][ix] = hh; }
                    ix++;
                }
            }
#endif
            if ((un_mode & 4) && ff12_vif1_a10_ok()) {
                if ((ff12_uinat2() & 1) && !(un_mode & 8) && gs_ui_on() && ff12_vif1_uis_ok()) {
                    static uint8_t ub[sizeof(GsUisHdr) + UB_MAX * sizeof(GsUisSpr)] __attribute__((aligned(16)));
                    const u32 n = uis_build(h, s, ub);
#ifndef HLE_VITA
                    { static int ck = -1; if (ck < 0) { const char *c = getenv("FF12_UINAT2_CHECK"); ck = c && atoi(c); }
                      if (ck) { expand(h, s, pk); uis_check(h, s, ub, pk); } }
#endif
                    ff12_vif1_uin_mscal();
                    ff12_vif1_uis_kick(ub, n);
                    u2_st[0]++; u2_st[1] += h->n;
                    un_st[8]++;
                    continue;
                }
                if (ff12_uinat2() & 1) u2_st[2]++;
                u32 nq = expand(h, s, pk);
                ff12_vif1_uin_mscal();
                if (!(un_mode & 8)) ff12_vif1_uin_kick(pk, 0);   /* (bit 3: DEBUG bound - the batches not drawn) */
                (void)nq;
                un_st[8]++;
            } else {
                if (un_mode & 4) un_st[10]++;
                run_vifcodes(h, s);
                un_st[9]++;
            }
        } else if (hd[0] == UI_S800 || hd[0] == UI_S800C) {   /* (--uinat bit 9: one @800 sprite) */
            u800_do(d, hd[0] == UI_S800C, pk);
        } else if (hd[0] == UI_VIF) {              /* (the chunk's VIF words through the interpreter, as its DMA would) */
            ff12_gfx_src_delta = 0;
            ff12_vif1_data(d, hd[1] >> 2);
        } else if (hd[0] == UI_REF) {              /* (--uiup: a REF tag's VIF codes, then its data as the DMA would) */
            u32 x[8];
            memcpy(x, d, 32);
            extern uint32_t ff12_tg_rseq;
            ff12_gfx_src_delta = 0;
            ff12_vif1_data(d, 2);
            if (x[2]) {
                const uint8_t *ee = hle_ram + x[4], *src = x[6] == 1u ? d + 32 : ee;
                if (x[6] == 2u) {                  /* (--uinat2 bit 8: on the rescue list - taken 0 -> 1, or the game thread's copy 3) */
                    uint32_t *st = (uint32_t *)(void *)(d + 32) + 2, v = 0;
                    if (!__atomic_compare_exchange_n(st, &v, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        while (v != 3u) { ff12_uin_yield(); v = __atomic_load_n(st, __ATOMIC_ACQUIRE); }
                        src = (const uint8_t *)(uintptr_t)st[1];
                    }
                }
                ff12_gfx_src_delta = (ptrdiff_t)((intptr_t)ee - (intptr_t)src);
                ff12_tg_rseq = x[5];
                ff12_vif1_data(src, x[2] >> 2);
                ff12_tg_rseq = 0;
                ff12_gfx_src_delta = 0;
            }
            if (x[3]) { __sync_synchronize(); ff12_di_done = x[3]; }   /* (--dmaimg: the reads before the serial) */
        } else if (hd[0] == UI_CNTX) {             /* (--upall: a CNT tag, then its data, as the DMA path hands them on) */
            ff12_gfx_src_delta = 0;
            ff12_gfx_do(1, d, NULL, 0, frame);
            if (hd[1] > 16) ff12_gfx_do(1, NULL, d + 16, (hd[1] - 16) >> 4, frame);
        } else if (hd[0] == UI_REFX) {             /* (--upall: a REF tag, then its data) */
            ua_do_ref(d, frame);
        } else if (hd[0] == UI_DIRECT) {
            ff12_direct_buf = d; ff12_direct_src = NULL;
            ff12_to_gif(2, d, hd[1] >> 4);
            ff12_direct_buf = ff12_direct_src = NULL;
        }
    }
}

#ifndef HLE_VITA
/* host check: the a10 program's XGKICK (ff12_vif1.c) against the expansion; 1 = compared */
static int gs_bits_eq(const uint8_t *a, const uint8_t *b, int kind)   /* kind: 0 tag / A+D, 1 RGBAQ, 3 UV, 4 XYZF2 */
{
    u32 x[4], y[4];
    memcpy(x, a, 16); memcpy(y, b, 16);
    switch (kind) {
    case 1: for (int l = 0; l < 4; l++) if ((x[l] & 255) != (y[l] & 255)) return 0; return 1;
    case 3: return (x[0] & 0x3FFF) == (y[0] & 0x3FFF) && (x[1] & 0x3FFF) == (y[1] & 0x3FFF);
    case 4: return (x[0] & 0xFFFF) == (y[0] & 0xFFFF) && (x[1] & 0xFFFF) == (y[1] & 0xFFFF) && ((x[2] >> 4) & 0xFFFFFF) == ((y[2] >> 4) & 0xFFFFFF) &&
                   ((x[3] >> 4) & 0xFF) == ((y[3] >> 4) & 0xFF) && ((x[3] >> 15) & 1) == ((y[3] >> 15) & 1);
    case 14: return x[0] == y[0] && x[1] == y[1] && (x[2] & 0xFF) == (y[2] & 0xFF);
    default: return x[0] == y[0] && x[1] == y[1] && x[2] == y[2] && x[3] == y[3];
    }
}
int ff12_uin_check_kick(const uint8_t *vu, uint32_t qw, uint32_t entry)
{
    if (entry == 0x800 && chk8_armed) {            /* (--uinat bit 9 check: the @800 kick against expand800) */
        chk8_armed = 0;
        u8_ck[0]++;
        u32 bad = 0, badq = 0;
        static const int kind[20] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 4, 1, 3, 4, 1, 3, 4, 1, 3, 4};
        for (u32 q = 0; q < chk8_qw && q < 20; q++)
            if (!gs_bits_eq(chk8_pk + 16 * q, vu + 16 * ((qw + q) & 0x3FF), kind[q])) { if (!bad) badq = q; bad++; }
        if (bad) {
            u8_ck[1]++;
            static int said;
            if (said++ < 12) {
                LOG("UINAT CHECK800 f%llu: %u quadwords differ, the first at %u:\n", (unsigned long long)hle_frame, bad, badq);
                for (u32 k = 0; k < 20; k++) {
                    u32 x[4], y[4];
                    memcpy(x, chk8_pk + 16 * k, 16); memcpy(y, vu + 16 * ((qw + k) & 0x3FF), 16);
                    LOG("UINAT CHECK800   q%u want %08x %08x %08x %08x got %08x %08x %08x %08x\n", k, x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]);
                }
            }
        }
        return 1;
    }
    if (!chk_armed || entry != 0xa10) return 0;
    chk_armed = 0;
    un_st[11]++;
    /* walk the expected packet's tags; compare each quadword by what it is */
    u32 q = 0, bad = 0, badq = 0;
    while (q < chk_qw) {
        u64 lo, hi;
        memcpy(&lo, chk_pk + 16 * q, 8); memcpy(&hi, chk_pk + 16 * q + 8, 8);
        if (!gs_bits_eq(chk_pk + 16 * q, vu + 16 * ((qw + q) & 0x3FF), 0)) { if (!bad) badq = q; bad++; }
        q++;
        u32 nloop = (u32)(lo & 0x7FFF), nreg = (u32)(lo >> 60) & 15;
        if (!nreg) nreg = 16;
        for (u32 l = 0; l < nloop; l++)
            for (u32 r = 0; r < nreg; r++, q++) {
                int kind = (int)((hi >> (4 * r)) & 15);
                if (!gs_bits_eq(chk_pk + 16 * q, vu + 16 * ((qw + q) & 0x3FF), kind)) { if (!bad) badq = q; bad++; }
            }
    }
    if (bad) {
        un_st[12]++;
        static int said;
        if (said++ < 12) {
            LOG("UINAT CHECK f%llu: %u quadwords differ, the first at %u of %u:\n", (unsigned long long)hle_frame, bad, badq, chk_qw);
            for (u32 k = badq > 2 ? badq - 2 : 0; k < badq + 3 && k < chk_qw; k++) {
                u32 x[4], y[4];
                memcpy(x, chk_pk + 16 * k, 16); memcpy(y, vu + 16 * ((qw + k) & 0x3FF), 16);
                LOG("UINAT CHECK   q%u want %08x %08x %08x %08x got %08x %08x %08x %08x\n", k, x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]);
            }
        }
    }
    return 1;
}
#endif

void ff12_uinat_report(void)
{
    ff12_uiup_report();
    ua_report();
    if (!un_mode) return;
    static uint64_t said;
    if (hle_frame / 600 == said) return;
    said = hle_frame / 600;
    LOG("UINAT f%llu: batches %llu (sprites %llu, empty %llu), DIRECT chunks %llu, records %llu; left to the original: "
        "module inactive %llu, other context %llu, too long %llu; VIF1: expanded %llu, VIF codes %llu (program not at "
        "a10 %llu); check: kicks %llu, bad %llu, missing %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)un_st[0], (unsigned long long)un_st[1], (unsigned long long)un_st[7], (unsigned long long)un_st[2],
        (unsigned long long)un_st[3], (unsigned long long)un_st[4], (unsigned long long)un_st[5], (unsigned long long)un_st[6],
        (unsigned long long)un_st[8], (unsigned long long)un_st[9], (unsigned long long)un_st[10], (unsigned long long)un_st[11],
        (unsigned long long)un_st[12], (unsigned long long)un_st[13]);
    if (un_mode & 256)
        LOG("UINAT f%llu: bit 8 direct leaves: batches %llu (sprites %llu); left to the original: module inactive %llu, nested / other context %llu; check: kicks %llu, bad %llu, missing %llu; one-colour sprites %llu, packet written behind %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)dl_st[0], (unsigned long long)dl_st[1], (unsigned long long)dl_st[2],
            (unsigned long long)dl_st[3], (unsigned long long)dl_st[4], (unsigned long long)dl_st[5], (unsigned long long)dl_st[6],
            (unsigned long long)dl_st[7], (unsigned long long)dl_st[8]);
    if (un_mode & 512)
        LOG("UINAT f%llu: bit 9 @800 sprites native %llu (module inactive %llu); rotated %llu (pivot %llu), flip U %llu V %llu, four colours %llu, "
            "TEX1 %llu, inside an open batch %llu; VIF1: expanded %llu, VIF codes %llu; check: kicks %llu, BAD %llu, missing %llu\n",
            (unsigned long long)hle_frame, (unsigned long long)u8_st[0], (unsigned long long)u8_st[1], (unsigned long long)u8_st[2],
            (unsigned long long)u8_st[3], (unsigned long long)u8_st[4], (unsigned long long)u8_st[5], (unsigned long long)u8_st[6],
            (unsigned long long)u8_st[7], (unsigned long long)u8_st[8], (unsigned long long)u8_st[9], (unsigned long long)u8_st[10],
            (unsigned long long)u8_ck[0], (unsigned long long)u8_ck[1], (unsigned long long)u8_st[11]);
#ifndef HLE_VITA
    LOG("UINAT f%llu: host CPU ms: node walk %.1f (sprite lists inside it %.1f)\n", (unsigned long long)hle_frame, un_t[0] / 1e6, un_t[1] / 1e6);
    memset(un_t, 0, sizeof un_t);
#endif
    if (u2_mode > 0) {
#ifndef HLE_VITA
        LOG("UINAT2 f%llu: records %llu (sprites %llu), left to the packet %llu; check: compared %llu, MISMATCHES %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)u2_st[0], (unsigned long long)u2_st[1], (unsigned long long)u2_st[2], (unsigned long long)uis_chk[0], (unsigned long long)uis_chk[1]);
        { uint64_t *gs_ros_stats(void); const uint64_t *r = gs_ros_stats();
          extern uint64_t gs_ui_st[16];
          LOG("UINAT2 f%llu: bit 3 GIF transfers that kept the owed loads %llu, settled them %llu; CLUT loads owed %llu, done (settled) %llu\n",
              (unsigned long long)hle_frame, (unsigned long long)r[0], (unsigned long long)r[1], (unsigned long long)gs_ui_st[3], (unsigned long long)gs_ui_st[4]); }
        { extern uint64_t ff12_uip_st[4];
          if (u2_mode & 4) LOG("UINAT2 f%llu: bit 2 packets as records %llu (%llu KB), left as packets %llu\n", (unsigned long long)hle_frame,
                               (unsigned long long)ff12_uip_st[0], (unsigned long long)(ff12_uip_st[1] >> 10), (unsigned long long)ff12_uip_st[2]); }
        { uint64_t *ff12_gpu_uism_st(void); const uint64_t *m = ff12_gpu_uism_st();
          if (u2_mode & 16) LOG("UINAT2 f%llu: bit 4 runs by the key memo %llu, memos made %llu; check: compared %llu, MISMATCHES %llu\n", (unsigned long long)hle_frame,
                                (unsigned long long)m[0], (unsigned long long)m[1], (unsigned long long)m[2], (unsigned long long)m[3]); }
        { uint64_t *ff12_gpu_crun_st(void); const uint64_t *cr = ff12_gpu_crun_st();
          if (u2_mode & 64) LOG("UINAT2 f%llu: bit 6 composite batches: cuts %llu, batches drawn as runs %llu (%llu runs), cuts refused (key) / run-box overlaps %llu\n",
                                (unsigned long long)hle_frame, (unsigned long long)cr[0], (unsigned long long)cr[1], (unsigned long long)cr[2], (unsigned long long)cr[3]); }
        { uint64_t *ff12_gpu_uisf_st(void); const uint64_t *f = ff12_gpu_uisf_st();
          if (u2_mode & 32) LOG("UINAT2 f%llu: bit 5 memo runs appended directly %llu, left to tris_bulk %llu\n", (unsigned long long)hle_frame,
                                (unsigned long long)f[0], (unsigned long long)f[1]); }
        { uint64_t *ff12_gpu_uis_st(void); const uint64_t *g = ff12_gpu_uis_st();
          if (u2_mode & 2) LOG("UINAT2 f%llu: bit 1 UI-family runs without clamp_inside %llu, with it %llu; key check: compared %llu, MISMATCHES %llu\n", (unsigned long long)hle_frame,
                               (unsigned long long)g[0], (unsigned long long)g[1], (unsigned long long)g[2], (unsigned long long)g[3]); }
#else
        LOG("UINAT2 f%llu: records %llu (sprites %llu), left to the packet %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)u2_st[0], (unsigned long long)u2_st[1], (unsigned long long)u2_st[2]);
#endif
        if (u2_mode & 256) LOG("UINAT2 f%llu: bit 8 --uiup REFs on the rescue list %llu (%llu KB), by reference outside ring 1 %llu\n", (unsigned long long)hle_frame,
                               (unsigned long long)u2_rs[0], (unsigned long long)(u2_rs[1] >> 10), (unsigned long long)u2_rs[2]);
    }
    LOG("UINAT f%llu: 2D nodes drawn %llu; bit 6: chunks taken %llu (%llu qw), left to the kick %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)un_nodes, (unsigned long long)un_vc[0], (unsigned long long)un_vc[1], (unsigned long long)un_vc[2]);
    LOG("UINAT f%llu: sprite-list items by type: 2 %llu, 4 %llu, 5 %llu, 7 %llu, 9 %llu, other %llu\n", (unsigned long long)hle_frame,
        (unsigned long long)un_ty[2], (unsigned long long)un_ty[4], (unsigned long long)un_ty[5], (unsigned long long)un_ty[7],
        (unsigned long long)un_ty[9], (unsigned long long)(un_ty[0] + un_ty[1] + un_ty[3] + un_ty[6] + un_ty[8] + un_ty[10] + un_ty[11] + un_ty[12] + un_ty[13] + un_ty[14] + un_ty[15]));
}

/* pass-through hooks (observation points for the next steps) */
#define PASS(n) void GUEST_FN(n)(R5900Ctx *c); HLE_FN(n) { U5T(U5T_KIND); GUEST_FN(n)(c); }
void GUEST_FN(ff12_uin_node)(R5900Ctx *c);
HLE_FN(ff12_uin_node)
{
    U5T(U5T_NODE);
    un_nodes++;
#ifndef HLE_VITA
    uint64_t t0 = un_depth++ ? 0 : un_tns();
    GUEST_FN(ff12_uin_node)(c);
    if (!--un_depth) un_t[0] += un_tns() - t0;
#else
    GUEST_FN(ff12_uin_node)(c);
#endif
}
PASS(ff12_uin_k8c8)
PASS(ff12_uin_kdb38)
PASS(ff12_uin_kc38)
PASS(ff12_uin_kb9b0)
PASS(ff12_uin_k5c28)
PASS(ff12_uin_kdf78)

/* batch 3 lane HI's switches (pack_main.c's argument chain: 1 when it took the switch, v = its value); each default 0 */
int ff12_b3hi_arg(const char *a, const char *v)
{
    extern int ff12_hudfam3;
    if (!strcmp(a, "--hudfam3")) { ff12_hudfam3 = atoi(v); LOG("UI: --hudfam3 %d (H1): the UI stage's HUD expander kicks known by program unit\n", ff12_hudfam3); }
    else if (!strcmp(a, "--uinring")) { ff12_uinring = atoi(v); LOG("UI: --uinring %d (H4): UI records written in place in ring 1\n", ff12_uinring); }
    else if (!strcmp(a, "--upallnd")) { ff12_upallnd = atoi(v); LOG("UI: --upallnd %d (H5): REF data of any VIF code by reference (not validated)\n", ff12_upallnd); }
    else if (!strcmp(a, "--kickrec")) { extern int ff12_kickrec; ff12_kickrec = atoi(v); LOG("UI: --kickrec %d (H3): the record paths' kicks made natively (safe points, registers, MFIFO ring kept)\n", ff12_kickrec); }
    else return 0;
    return 1;
}

/* ------------------------------------------------------------------ ICONS (2026-12-20): the menu item picture
   fn_00358cd0 (a menu widget's message handler, called only through the dispatch table: pack.toml --wrap) builds the
   equipment / item picture with game stores: 48 rows of 32 bytes (clear / copy / clear loops 0x00358fac, 0x00359138,
   0x00359270) into a UI texture-pass entry's T8 image (the entry's +24 header, data at header + [header + 12], row
   pitch [header + 20]). --texgen never saw those stores, so the pass's upload of the image (fn_00329910) was taken as
   unchanged and the GS kept the old texels: the item pictures were stale or junk. (host debug census below) */
void __real_fn_00358cd0(R5900Ctx *c);
#ifndef HLE_VITA
static uint64_t ic_h(u32 a, u32 n) { uint64_t h = 1469598103934665603ull; for (u32 i = 0; i < n; i++) h = (h ^ hle_ram[(a + i) & (HLE_RAM_SIZE - 1)]) * 1099511628211ull; return h; }
#endif
void __wrap_fn_00358cd0(R5900Ctx *c)
{
#ifndef HLE_VITA
    static int cen = -1; if (cen < 0) cen = getenv("FF12_ICONCEN") != NULL;
    uint64_t hb[47]; const u32 msg = gw((u32)c->r[5].d[0]);
    if (cen) for (u32 i = 0; i < 47; i++) { const u32 E = UP_E0 + 48 * i, hdr = gw(E + 24); hb[i] = hdr && hdr < hle_ram_end ? ic_h(hdr + gh(hdr + 12), (u32)gh(hdr + 20) * gh(hdr + 22)) : 0; }
#endif
    const u32 m = gw((u32)c->r[5].d[0]);
    __real_fn_00358cd0(c);
    if ((m == 2 || m == 12) && ff12_texgen_on() > 0 && ff12_icostamp > 0 && ++ico_st[0])   /* (the two messages whose paths reach the loops) */
        for (u32 i = 0; i < 47; i++) {             /* every texture-pass entry's image stamped written: a superset of the
                                                      one the call drew into (its entry is the handler's own s2) */
            const u32 hdr = gw(UP_E0 + 48 * i + 24);
            if (!hdr || hdr >= hle_ram_end) continue;
            const u32 d = hdr + gh(hdr + 12), n = (u32)gh(hdr + 20) * gh(hdr + 22);
            if (n && d < hle_ram_end && n <= hle_ram_end - d) { ff12_tg_wrote(d, n); ico_st[1]++; }
        }
#ifndef HLE_VITA
    if (cen) {
        static uint64_t calls, said;
        calls++;
        for (u32 i = 0; i < 47; i++) { const u32 E = UP_E0 + 48 * i, hdr = gw(E + 24);
            if (hb[i] && hdr < hle_ram_end && hb[i] != ic_h(hdr + gh(hdr + 12), (u32)gh(hdr + 20) * gh(hdr + 22)))
                LOG("ICONCEN f%llu: msg %u changed UI pass entry %u (header %08x, data %08x, %ux%u)\n", (unsigned long long)hle_frame, msg, i, hdr, hdr + gh(hdr + 12), gh(hdr + 20), gh(hdr + 22)); }
        if (hle_frame / 600 != said) { said = hle_frame / 600; LOG("ICONCEN f%llu: %llu calls\n", (unsigned long long)hle_frame, (unsigned long long)calls); }
    }
#endif
}
