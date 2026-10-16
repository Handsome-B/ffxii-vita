/* pack_main.c - the game pack's side of the HLE interface (hle/core/hle.h, "the game pack's interface").
 *
 * Every function here is optional: the core has empty defaults. Add only what the game needs, and list this
 * directory in pack.toml [build] sources = ["src"]. Hooks of the game's own functions are defined by name:
 *     HLE_FN(MyFunction) { ... GUEST_FN(MyFunction)(c); ... }      (MyFunction bound in hooks.def)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"

/* boot, after the IOP: the pack's modules (renderer boundary, tunables), its code-overlay table:
 *     rc_overlay_lookup[id] = ov<id>_rc_lookup; rc_overlay_lo / rc_overlay_hi = the overlay window */
void hle_pack_boot_init(void)
{
}

/* end of run: the pack's report lines */
void ff12_vif1_report(void);
void hle_pack_report(void)
{
    ff12_vif1_report();
}

/* the game's IOP-side services (SIF RPC servers): hle_rpc_register(server_id, handler) */
void hle_pack_iop_init(void)
{
}

void hle_pack_iop_report(void)
{
}

/* 004504e0: store a1 to the hardware register a0 with interrupts off; the original returns through ERET with
   ErrorEPC = ra (an "interrupts off, store, restore" idiom). Entries 00450550/60/70 set a0 to the T2 registers
   (COUNT / MODE / COMP) and jump here. */
HLE_FN(hw_store_di)
{
    hle_mem_write(c, ARG(0), 4, ARG(1));
}

/* VU0 micro programs: translated on the user's PC by ps2rc.vu.micro_gen from the image the game uploads
   (work/patch/ff12_vu0.c, [build] patch_dir); an image that is not the translated one is captured to
   vu0_micro_<k>.bin in the run directory and its call skipped (logged) */
int ff12_vu0(R5900Ctx *c, uint32_t addr);
int ff12_vu0_is_code(const void *code, uint32_t nbytes);
void hle_pack_vcallms(R5900Ctx *c, uint32_t pc, uint32_t addr)
{
    const uint8_t *micro = rt_vu0_mem - 0x4000;          /* VU0 micro memory (the core's VU memory at 0x11000000) */
    if (ff12_vu0_is_code(micro, 4096)) {
        if (ff12_vu0(c, addr) == 0) {
            hle_stat_vcallms_hle++;
            return;
        }
        static uint32_t seen[8];                         /* the image is translated, this entry is not: add it */
        static int nseen;
        int k = 0;
        while (k < nseen && seen[k] != addr) k++;
        if (k == nseen && nseen < 8) {
            seen[nseen++] = addr;
            LOG("VCALLMS at %08x: VU0 entry %04x not translated (add it to --entries)\n", pc, addr);
        }
        return;
    }
    static uint64_t img_hash[16];
    static int nimg;
    uint64_t h = 0xCBF29CE484222325ull;
    for (int i = 0; i < 4096; i++) h = (h ^ micro[i]) * 0x100000001B3ull;
    int k = 0;
    while (k < nimg && img_hash[k] != h) k++;
    if (k == nimg && nimg < 16) {
        img_hash[nimg++] = h;
        char name[32];
        snprintf(name, sizeof name, "vu0_micro_%d.bin", k);
        LOG("VU0 micro image %d (fnv %016llx) not translated -> %s: %s\n", k, (unsigned long long)h, name,
            hle_plat_write_file(name, micro, 4096) == 0 ? "saved" : "NOT saved");
    }
    LOG("VCALLMS at %08x: VU0 %04x in untranslated image %d skipped\n", pc, addr, k);
}


/* 00454f10 sceMpegGetPicture(mp, rgb32, mbcount): the IPU is not modelled. Report the picture as decoded (0) so the
   game's player keeps its 29.97 fps timeline (an error costs it ~6 vblanks per picture); the picture itself comes
   from the port-time conversion (mov_<trailer>.mp4) on the Vita, and stays black on the host. */
HLE_FN(ff12_mpeg_getpicture)
{
    static int n;
    static uint64_t calls, last_report;
    if (n++ < 3) LOG("ff12 movie: sceMpegGetPicture(%08x, %08x, %u) -> 0 (no IPU: picture not decoded)\n", ARG(0),
                     ARG(1), ARG(2));
    calls++;
    if (hle_frame >= last_report + 600) {                    /* debug: the player's pace, every 10 s */
        LOG("ff12 movie: %llu GetPicture calls by frame %llu\n", (unsigned long long)calls,
            (unsigned long long)hle_frame);
        last_report = hle_frame;
    }
    RET(0);
}

/* 003b2480 movie start (a1 = movie id): movie N is files 2N (data) and 2N+1 (.mhe trailer) of disc archive 28; the
   game's fn_003be0c0(archive, file) gives a file's LSN. The trailer LSN names the port-time conversion
   (mov_<trailer>.mp4, tools/ff12_movies.py). */
void fn_003b2480__guest(R5900Ctx *c);
HLE_FN(ff12_movie_start)
{
    uint32_t id = ARG(1);
    uint64_t save[8];
    for (int k = 0; k < 8; k++) save[k] = c->r[4 + k].d[0];
    uint32_t data = hle_call(c, 0x003be0c0u, 2, 28u, 2u * id);
    uint32_t trailer = hle_call(c, 0x003be0c0u, 2, 28u, 2u * id + 1u);
    for (int k = 0; k < 8; k++) c->r[4 + k].d[0] = save[k];
    LOG("ff12 movie: start id %u: data lsn %u, trailer lsn %u -> mov_%u.mp4\n", id, data, trailer, trailer);
    GUEST_FN(ff12_movie_start)(c);
}

/* graphics DMA capture (port-time survey of the renderer boundary): FF12_GFX_DUMP=<dir>:<first frame>:<frames>
   writes <dir>/gfx_<frame>.bin, records {u8 ch, u8 kind (0 data, 1 TTE tag), u16 0, u32 qwords} + data */
static FILE *gfx_f;
static uint64_t gfx_frame = ~0ull, gfx_first, gfx_count;
static char gfx_dir[256];
#include "ff12_gs.h"
void ff12_vif1_data(const uint8_t *p, uint32_t nwords);
void ff12_vif1_report(void);
uint64_t ff12_dispfb, ff12_display;

/* host debug view: FF12_GS_PPM=<dir>:<first frame>:<frames> writes the display buffer of each frame as
   <dir>/frame_<n>.ppm (taken when the next frame's graphics begin) */
static void gs_frame_dump(uint64_t frame)
{
    static int st;
    static char dir[256];
    static unsigned long long first, count, stride;
    if (!st) {
        const char *e = getenv("FF12_GS_PPM");
        int n = e ? sscanf(e, "%255[^:]:%llu:%llu:%llu", dir, &first, &count, &stride) : 0;
        st = n >= 3 ? 1 : 2;
        if (n < 4 || stride < 64) stride = 0;
        LOG("GS frame dump: %s (FF12_GS_PPM=%s)\n", st == 1 ? "on" : "off", e ? e : "-");
    }
    /* one window of `count` frames, or (stride) a 2-frame window every `stride` frames, `count` times; drawing starts
       60 frames before a window */
    int in_win;
    if (stride) {
        unsigned long long ph = (frame + 60 - first) % stride;
        int live = st == 1 && frame + 60 >= first && frame < first + count * stride;
        gs_raster = live && ph < 62;
        in_win = live && frame >= first && ph >= 60 && ph < 62;
    } else {
        gs_raster = st == 1 && frame + 60 >= first && frame < first + count;
        in_win = st == 1 && frame >= first && frame < first + count;
    }
    if (!in_win) {
        extern uint64_t gs_fbp_pixels[512];
        memset(gs_fbp_pixels, 0, sizeof gs_fbp_pixels);         /* per frame */
        return;
    }
    uint64_t pmode = hle_mem_read(NULL, 0x12000000u, 8);
    uint32_t c2 = (pmode & 2) ? 1 : 0;
    ff12_dispfb = hle_mem_read(NULL, c2 ? 0x12000090u : 0x12000070u, 8);
    ff12_display = hle_mem_read(NULL, c2 ? 0x120000A0u : 0x12000080u, 8);
    static int logged;
    if (!logged++) LOG("GS display: PMODE %llx DISPFB %llx DISPLAY %llx FRAME_1 %llx\n", (unsigned long long)pmode,
                       (unsigned long long)ff12_dispfb, (unsigned long long)ff12_display,
                       (unsigned long long)gs_regs.frame[0]);
    static uint8_t rgb[1024 * 1024 * 3];
    int w, h;
    int have = gs_display_rgb(rgb, 1024, 1024, &w, &h);
    char path[320];
    snprintf(path, sizeof path, "%s/frame_%06llu.ppm", dir, (unsigned long long)frame);
    FILE *f = have ? fopen(path, "wb") : NULL;
    if (f) {
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    fwrite(rgb, 3, (size_t)w * h, f);
    fclose(f);
    }
    {                                                /* debug: where the pixels went, the GS memory */
        extern uint64_t gs_fbp_pixels[512], gs_reject[8];
        char line[512];
        int o = snprintf(line, sizeof line, "GS frame %llu: pixels by FRAME page:", (unsigned long long)frame);
        for (int k = 0; k < 512 && o < 400; k++)
            if (gs_fbp_pixels[k]) o += snprintf(line + o, sizeof line - o, " %03x:%llu", k, (unsigned long long)gs_fbp_pixels[k]);
        LOG("%s; rejected scissor %llu atest %llu ztest-never %llu z %llu\n", line, (unsigned long long)gs_reject[0],
            (unsigned long long)gs_reject[1], (unsigned long long)gs_reject[2], (unsigned long long)gs_reject[3]);
        memset(gs_fbp_pixels, 0, sizeof gs_fbp_pixels);
        memset(gs_reject, 0, sizeof gs_reject);
        char mp[320];
        snprintf(mp, sizeof mp, "%s/gsmem_%06llu.bin", dir, (unsigned long long)frame);
        FILE *mf = fopen(mp, "wb");
        if (mf) { fwrite(gs_mem, 4, GS_MEM_WORDS, mf); fclose(mf); }
    }
}

void hle_pack_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    static uint64_t last_frame;
    if (!gs_mem) gs_init();
    if (hle_frame != last_frame) {
        gs_frame_dump(last_frame);
        last_frame = hle_frame;
    }
    if (ch == 1) {                                   /* VIF1: the TTE tag's upper half is two VIF codes */
        if (tag) ff12_vif1_data(tag + 8, 2);
        else ff12_vif1_data(data, 4 * n);
    } else if (ch == 2 && !tag) {
        gs_gif(3, data, n);
    }
    static int st;
    if (!st) {
        const char *e = getenv("FF12_GFX_DUMP");
        unsigned long long a = 0, b = 0;
        st = (e && sscanf(e, "%255[^:]:%llu:%llu", gfx_dir, &a, &b) == 3) ? 1 : 2;
        gfx_first = a, gfx_count = b;
    }
    if (st != 1 || hle_frame < gfx_first || hle_frame >= gfx_first + gfx_count) {
        if (gfx_f && hle_frame >= gfx_first + gfx_count) { fclose(gfx_f); gfx_f = NULL; }
        return;
    }
    if (hle_frame != gfx_frame) {
        if (gfx_f) fclose(gfx_f);
        char path[300];
        snprintf(path, sizeof path, "%s/gfx_%06llu.bin", gfx_dir, (unsigned long long)hle_frame);
        gfx_f = fopen(path, "wb");
        gfx_frame = hle_frame;
    }
    if (!gfx_f) return;
    uint8_t h[8] = {(uint8_t)ch, (uint8_t)(tag != NULL), 0, 0};
    uint32_t q = tag ? 1 : n;
    memcpy(h + 4, &q, 4);
    fwrite(h, 1, 8, gfx_f);
    fwrite(tag ? tag : data, 16, q, gfx_f);
}
