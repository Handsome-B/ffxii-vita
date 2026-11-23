/* ff12_credit.c - --credit N: a credit line ("Port by Handsome B") during the opening movie, in the game's own font.
 *
 * Display only. The game's text routines are never called and nothing of the guest changes: the font is READ from
 * guest RAM, where the game keeps it from boot (its UI font file: two TIM2 atlas pages with the glyph table, and the
 * font CLUT; resident before the movie starts at ~f324, the same bytes in every run checked), and the credit is
 * composed here once, on the CPU, into a texture of our own. ff12_gpu.c draws that texture as one sprite over a copy
 * of the shown picture (ff12_gpu_display_tex / _rgb), so the game's targets, GS memory, RAM, replays (read counts)
 * and memory cards are untouched.
 *
 * Font (SLUS-20963 v1.00; found 2026-11-22, work/credit):
 *   - 0x00574460: pointer to the font's TIM2 page a (the small menu font: "Select a MEMORY CARD slot." etc.);
 *     page + 0x40: { ?, picture header (page + 0x10), the extra strip's picture header, glyph table, 0, .., TBP }.
 *   - page a's 4-bit image: 640 x 226 (atlas rows 0..225, the TIM2 picture's data at header + its header size); the
 *     extra strip: 424 x 28 (atlas rows 226..253, data at its header + 0x30). T4 rows packed, low nibble first. The
 *     game uploads these (with page b) every UI frame to TBP 2a00, TBW 10 (fn_00242e30).
 *   - glyph table: 8 bytes an entry, { u32 a: x (10 bits), y (10), ink width (5), height (5), 2; u32 b: advance (5
 *     bits), code - 0x21 (11 bits), .. }: the glyph is the atlas region (x, y) + width x height, drawn with its cell's
 *     top left at the pen; the pen then moves by the advance. Codes are ASCII for the Latin letters.
 *   - 0x00574488: pointer to the font CLUT (CT32 32 x 16; T4 CSM1, CSA 0: entries 0-7 row 0, 8-15 row 1): 1-7 a
 *     black outline ramp, 8-15 grey to e3 (the fill).
 * Style: the title menu's "New Game" / "Load Game" labels (T8 bitmaps, 128 x 27 sprites, MODULATE 0x80, ALPHA 0x44):
 *   glyphs at 1:1 (the same cap height, 15 px), a cream fill (240 237 200), a soft gold glow (255 237 48). The glyph's
 *   own fill coverage (luminance x alpha) gives the cream layer, its whole alpha the glow's source.
 * Timing (game frames; the movie's first picture is ~f324, the title menu comes only after a button press, ~f1095 in
 *   golden 12): shown from A to B (--creditf A:B, default FF12_CREDIT_F0:F1 = 950:1050, the user's pick), fading in
 *   over the first and out over the last --creditfade N frames (12); only while the movie is playing (a picture asked
 *   in the last 10 frames: a skipped movie ends it). The window never meets the title menu (its button is enabled
 *   at ~f1150).
 * Placement: centred horizontally, the cell tops at --credity (298: the bottom third of the picture, under the logo the
 *   movie shows at ~15 % of the height in this window). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_defaults.h"

#ifndef FF12_CREDIT_TEXT
#define FF12_CREDIT_TEXT "Port by Handsome B"
#endif
#define CR_PAD 6                                   /* glow margin of the image (pixels) */
#define CR_SPACE 5                                 /* the space's advance (the font has no glyph for it) */

int ff12_credit = FF12_DEF_CREDIT;                 /* --credit N: 1 on (Vita default 1, host 0: ff12_defaults.h) */
#ifndef FF12_CREDIT_F0
#define FF12_CREDIT_F0 950                         /* the window (game frames; user's pick, 2026-11-22) */
#define FF12_CREDIT_F1 1050
#define FF12_CREDIT_FADE 12
#endif
int ff12_credit_f0 = FF12_CREDIT_F0, ff12_credit_f1 = FF12_CREDIT_F1;   /* --creditf A:B: shown from A, gone at B */
int ff12_credit_fade = FF12_CREDIT_FADE;          /* --creditfade N: frames of the fade in and of the fade out */
int ff12_credit_y = 298;                           /* --credity: the glyph cells' top (GS rows; 298: the cells' centre
                                                      at ~69 % of the 448 rows, under the movie's logo) */
uint64_t ff12_mov_pic_frame;                       /* the frame of the movie's last picture asked (pack_main.c) */

int ff12_credit_arg(int argc, char **argv, int *i)
{
    if (*i + 1 >= argc) return 0;
    if (!strcmp(argv[*i], "--credit")) { ff12_credit = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--creditf")) {
        const char *v = argv[++*i], *c = strchr(v, ':');
        ff12_credit_f0 = atoi(v);
        if (c) ff12_credit_f1 = atoi(c + 1);
        return 1;
    }
    if (!strcmp(argv[*i], "--creditfade")) { ff12_credit_fade = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--credity")) { ff12_credit_y = atoi(argv[++*i]); return 1; }
    return 0;
}

/* the credit's alpha (0..128, GS domain) for the picture of game frame f; 0: not shown */
int ff12_credit_alpha(uint64_t f)
{
    if (ff12_credit <= 0) return 0;
    const int64_t f0 = ff12_credit_f0, f1 = ff12_credit_f1, fd = ff12_credit_fade > 0 ? ff12_credit_fade : 1, fi = (int64_t)f;
    if (fi < f0 || fi >= f1) return 0;
    if (!ff12_mov_pic_frame || f > ff12_mov_pic_frame + 10) return 0;
    int64_t a = 128;
    if (fi < f0 + fd) a = (fi - f0 + 1) * 128 / fd;
    if (fi >= f1 - fd) { int64_t b = (f1 - fi) * 128 / fd; if (b < a) a = b; }
    return a < 0 ? 0 : (int)a;
}

static uint32_t rw(uint32_t a) { uint32_t v; memcpy(&v, hle_ram + (a & (HLE_RAM_SIZE - 1)), 4); return v; }
static uint16_t rh(uint32_t a) { uint16_t v; memcpy(&v, hle_ram + (a & (HLE_RAM_SIZE - 1)), 2); return v; }
static int in_ram(uint32_t a, uint32_t n) { return a >= 0x100000u && a < hle_ram_end && n <= hle_ram_end - a; }

typedef struct { uint32_t img, w, h; uint32_t simg, sw, sh; } Atlas;
static int tex_at(const Atlas *at, int x, int y)    /* the atlas texel (CLUT index) at (x, y) */
{
    uint32_t a, rowb;
    if (x < 0 || y < 0) return 0;
    if ((uint32_t)y < at->h && (uint32_t)x < at->w) { rowb = at->w / 2; a = at->img + (uint32_t)y * rowb + (uint32_t)x / 2; }
    else if ((uint32_t)y >= at->h && (uint32_t)y < at->h + at->sh && (uint32_t)x < at->sw) {
        rowb = at->sw / 2; a = at->simg + (uint32_t)(y - (int)at->h) * rowb + (uint32_t)x / 2;
    } else return 0;
    uint8_t b = hle_ram[a & (HLE_RAM_SIZE - 1)];
    return (x & 1) ? b >> 4 : b & 15;
}

/* the credit as an RGBA8 image (straight colour; alpha in the GS domain, 0..128), composed once from the font in
   guest RAM. 0: the font is not where it should be (logged; the credit stays off) */
int ff12_credit_image(uint32_t **out, int *ow, int *oh)
{
    *out = NULL;
    uint32_t page = rw(0x00574460u), clutf = rw(0x00574480u), clut = rw(0x00574488u);
    if (!in_ram(page, 0x80) || rw(page) != 0x324d4954u || !in_ram(clutf, 0x40) || rw(clutf) != 0x324d4954u ||
        clut != clutf + 0x40 || !in_ram(clut, 256)) {
        LOG("credit: the font is not in RAM (page %08x, CLUT %08x / %08x): no credit\n", page, clutf, clut);
        return 0;
    }
    uint32_t ph = page + 0x10, sh = rw(page + 0x48), tab = rw(page + 0x4c);
    Atlas at = {ph + rh(ph + 12), rh(ph + 0x14), rh(ph + 0x16), 0, 0, 0};
    if (in_ram(sh, 0x30) && rh(sh + 12) == 0x30) { at.simg = sh + 0x30; at.sw = rh(sh + 0x14); at.sh = rh(sh + 0x16); }
    if (at.w != 640 || !at.h || !in_ram(at.img, at.w / 2 * at.h) || (at.sh && !in_ram(at.simg, at.sw / 2 * at.sh)) ||
        !in_ram(tab, 8 * 1024)) {
        LOG("credit: the font page %08x is not as expected (image %08x %ux%u, table %08x): no credit\n", page, at.img,
            at.w, at.h, tab);
        return 0;
    }
    uint32_t pal[16];
    for (int i = 0; i < 16; i++) pal[i] = rw(clut + (i < 8 ? 4u * (uint32_t)i : 128u + 4u * (uint32_t)(i - 8)));
    const char *text = FF12_CREDIT_TEXT;
    struct { int u, v, w, h, adv; } g[64];
    int n = 0, tw = 0, ext = 0;
    for (const char *s = text; *s && n < 64; s++, n++) {
        g[n].w = 0; g[n].adv = CR_SPACE;
        if (*s == ' ') { tw += CR_SPACE; continue; }
        for (uint32_t k = 0; k < 1024; k++) {       /* (the first entry of the code: the table's Latin block) */
            uint32_t a = rw(tab + 8 * k), b = rw(tab + 8 * k + 4);
            if (!a && !b) break;
            if ((b >> 5) + 0x21 != (uint32_t)(unsigned char)*s) continue;
            g[n].u = (int)(a & 0x3ff); g[n].v = (int)((a >> 10) & 0x3ff); g[n].w = (int)((a >> 20) & 31);
            g[n].h = (int)((a >> 25) & 31); g[n].adv = (int)(b & 31);
            break;
        }
        if (!g[n].w) LOG("credit: no glyph for '%c'\n", *s);
        if (tw + g[n].w > ext) ext = tw + g[n].w;
        tw += g[n].adv;
    }
    if (tw > ext) ext = tw;
    const int W = ext + 2 * CR_PAD, H = 25 + 2 * CR_PAD;
    float *fill = calloc((size_t)W * H, sizeof *fill), *mask = calloc((size_t)W * H * 2, sizeof *mask);
    uint32_t *px = malloc((size_t)W * H * 4);
    if (!fill || !mask || !px) { free(fill); free(mask); free(px); return 0; }
    float *tmp = mask + W * H;                     /* (the blur's pass) */
    static const float core[3] = {240.0f, 237.0f, 200.0f}, gcol[3] = {255.0f, 237.0f, 48.0f};
    const float gain = 0.8f, sig = 1.8f, gmax = 0.5f, outw = 0.6f;
    int pen = CR_PAD;
    for (int k = 0; k < n; k++) {
        for (int y = 0; y < g[k].h; y++)
            for (int x = 0; x < g[k].w; x++) {
                int i = tex_at(&at, g[k].u + x, g[k].v + y);
                if (!i) continue;
                int X = pen + x, Y = CR_PAD + y;
                if (X < 0 || X >= W || Y >= H) continue;
                float A = (float)((pal[i] >> 24) > 128 ? 128 : (pal[i] >> 24)) / 128.0f;
                float fa = A * (float)(pal[i] & 255) / 227.0f;   /* the fill's coverage */
                if (fa > 1.0f) fa = 1.0f;
                fill[Y * W + X] = fa + fill[Y * W + X] * (1.0f - fa);   /* (the cream layer's coverage; flat colour) */
                float m = A * (i >= 8 ? 1.0f : outw);
                if (m > mask[Y * W + X]) mask[Y * W + X] = m;
            }
        pen += g[k].adv;
    }
    float kw[16];
    int R = (int)ceilf(sig * 3.0f);
    if (R > 7) R = 7;
    float ks = 0.0f;
    for (int d = -R; d <= R; d++) ks += kw[d + R] = expf(-(float)(d * d) / (2.0f * sig * sig));
    for (int d = -R; d <= R; d++) kw[d + R] /= ks;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float s = 0.0f;
            for (int d = -R; d <= R; d++) { int xx = x + d; xx = xx < 0 ? 0 : xx >= W ? W - 1 : xx; s += kw[d + R] * mask[y * W + xx]; }
            tmp[y * W + x] = s;
        }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float s = 0.0f;
            for (int d = -R; d <= R; d++) { int yy = y + d; yy = yy < 0 ? 0 : yy >= H ? H - 1 : yy; s += kw[d + R] * tmp[yy * W + x]; }
            float gl = gain * s;
            if (gl > gmax) gl = gmax;
            float fa = fill[y * W + x];
            float a = fa + gl * (1.0f - fa);       /* the cream layer over the glow */
            uint32_t c = 0;
            if (a > 0.0f) {
                uint32_t ch[3];
                for (int q = 0; q < 3; q++) {
                    float v = (core[q] * fa + gcol[q] * gl * (1.0f - fa)) / a;
                    ch[q] = v >= 255.0f ? 255u : (uint32_t)(v + 0.5f);
                }
                uint32_t aa = (uint32_t)(a * 128.0f + 0.5f);
                c = ch[0] | ch[1] << 8 | ch[2] << 16 | (aa > 128 ? 128u : aa) << 24;
            }
            px[y * W + x] = c;
        }
    free(fill); free(mask);
    LOG("credit: \"%s\" composed from the game's font (page %08x, table %08x, CLUT %08x): %dx%d\n", text, page, tab,
        clut, W, H);
    *out = px; *ow = W; *oh = H;
    return 1;
}
