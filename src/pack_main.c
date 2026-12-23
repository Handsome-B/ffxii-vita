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
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "ff12_eep.h"
#include "ff12_dmaimg.h"
#include "ff12_b2.h"
#include "ff12_icount.h"
#include "ff12_v1f.h"
#include "ff12_cobs.h"
#include "ff12_texgen.h"
#include "ff12_prod.h"
#include "ff12_u5t.h"
extern int ff12_bcext;                            /* --bcext (ff12_vu0cull.c) */
extern int ff12_ncsp;                             /* --ncsp (ff12_ncull.c) */
#include "ff12_cenv.h"
#include "ff12_nenv.h"
#include "ff12_cchar.h"
#include "ff12_cchar3.h"
#include "ff12_loudfb.h"
extern int ff12_nat_on;                           /* --natx (ff12_natx.c) */
#include <time.h>
#ifndef HLE_VITA
#include <execinfo.h>
#endif
extern int ff12_speedb_live;                       /* --gamespeed / --catchup (below) */
void ff12_speedb_update(int where);
void ff12_speedb_report(void);

/* boot, after the IOP: the pack's modules (renderer boundary, tunables), its code-overlay table:
 *     rc_overlay_lookup[id] = ov<id>_rc_lookup; rc_overlay_lo / rc_overlay_hi = the overlay window */
static void ff12_config(void);
void hle_pack_boot_init(void)
{
    ff12_config();                                 /* the CONFIG line: the tuned switches' effective values */
    ff12_b2_init();                                /* --b2 N (host FF12_B2=N) */
}

/* end of run: the pack's report lines */
void ff12_vif1_report(void);
void hle_pack_report(void)
{
    ff12_speedb_report();
    { void ff12_m30_report(void); ff12_m30_report(); }
    ff12_vif1_report();
    ff12_b2_report();
    { void ff12_p2_report(void); ff12_p2_report(); }                              /* (batch 4 P2: --p2cnt 1) */
    { void ff12_nat_report(void); ff12_nat_report(); }
    { void ff12_vu0cull_report(void); ff12_vu0cull_report(); }
    { void ff12_ncull_report(void); ff12_ncull_report(); }
    { extern void ff12_iopc1auto_report(void) __attribute__((weak)); if (ff12_iopc1auto_report) ff12_iopc1auto_report(); }   /* (GTHREAD: S10 mode by load) */
    ff12_cchar3_report();
    { void ff12_uinat_report(void); ff12_uinat_report(); }
    ff12_fb_report();                              /* --loudfb: the fallback counters that moved */
    { void ff12_ap_report(void); ff12_ap_report(); }   /* (--autopilot) */
#ifdef HLE_VITA
    { void ff12_fmv_report(void); ff12_fmv_report(); }
#else
    { void ff12_gpu_mov_report(void); ff12_gpu_mov_report(); }   /* (FF12_FMVTEST) */
#endif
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
/* further images (the VU0 overlays FF12 uploads by VIF0), each translated with its own --sym: optional */
int ff12_vu0b(R5900Ctx *c, uint32_t addr) __attribute__((weak));
int ff12_vu0b_is_code(const void *code, uint32_t nbytes) __attribute__((weak));
int ff12_vu0c(R5900Ctx *c, uint32_t addr) __attribute__((weak));
int ff12_vu0c_is_code(const void *code, uint32_t nbytes) __attribute__((weak));
int ff12_vu0d(R5900Ctx *c, uint32_t addr) __attribute__((weak));
int ff12_vu0d_is_code(const void *code, uint32_t nbytes) __attribute__((weak));
static uint64_t n_run, n_entry_nt, n_skip;          /* VU0: runaways, entries not translated, untranslated images skipped */
FF12_FB(vu0run, "vu0: runaway program stopped", n_run)
FF12_FB(vu0ent, "vu0: entry not translated", n_entry_nt)
FF12_FB(vu0img, "vu0: untranslated image skipped", n_skip)
/* the loaded VU0 micro image's translation (NULL: none of the four); hle_pack_vcallms's and (--animvu, batch 3 J1:
   ff12_ncull_vu.c) the ncull native's one check per change of the micro memory */
int (*ff12_vu0_image(void))(R5900Ctx *, uint32_t)
{
    const uint8_t *micro = rt_vu0_mem - 0x4000;          /* VU0 micro memory (the core's VU memory at 0x11000000) */
    int (*run)(R5900Ctx *, uint32_t) = NULL;
    EEP_SUB(EEP_S_VU0ID);
    /* the images seen, by content (memcmp instead of hashing 4 KB per call: the images alternate within a frame) */
    static struct { uint8_t code[4096]; int (*run)(R5900Ctx *, uint32_t); } known[4];
    static int nknown, last;
    /* no MPG and no EE / DMA access to the micro memory since known[last] matched: still loaded */
    extern uint32_t ff12_vu0_mpg_gen;
    static uint32_t ok_gen = ~0u;
    uint32_t gen = ff12_vu0_mpg_gen + hle_vu0_micro_touch;
    if (nknown && gen == ok_gen) run = known[last].run;
    else if (nknown && !memcmp(micro, known[last].code, 4096)) run = known[last].run;
    else {
        for (int k = 0; k < nknown && !run; k++)
            if (k != last && !memcmp(micro, known[k].code, 4096)) { run = known[k].run; last = k; }
        if (!run) {
            if (ff12_vu0_is_code(micro, 4096)) run = ff12_vu0;
            else if (ff12_vu0b_is_code && ff12_vu0b_is_code(micro, 4096)) run = ff12_vu0b;
            else if (ff12_vu0c_is_code && ff12_vu0c_is_code(micro, 4096)) run = ff12_vu0c;
            else if (ff12_vu0d_is_code && ff12_vu0d_is_code(micro, 4096)) run = ff12_vu0d;
            if (run) {
                int k = nknown < 4 ? nknown++ : (last + 1) & 3;
                memcpy(known[k].code, micro, 4096);
                known[k].run = run;
                last = k;
            }
        }
    }
    ok_gen = run ? gen : ~0u;
    EEP_SUB_END();
    return run;
}
void hle_pack_vcallms(R5900Ctx *c, uint32_t pc, uint32_t addr)
{
    const uint8_t *micro = rt_vu0_mem - 0x4000;
    int (*run)(R5900Ctx *, uint32_t) = ff12_vu0_image();
    if (run) {
        extern int ff12_vu0cull_on;
        int ff12_vu0cull(R5900Ctx *c, int *r);
        int r;
        { void ff12_vu0_note(int img, uint32_t addr, int vif); extern int ff12_b3j8;   /* (--b3j8 2, batch 3 J8: the per-call stats scan off) */
          if (!(ff12_b3j8 & 2)) ff12_vu0_note(run == ff12_vu0 ? 0 : run == ff12_vu0b ? 1 : run == ff12_vu0c ? 2 : 3, addr, pc == 0); }
        if (!(ff12_vu0cull_on && run == ff12_vu0b && addr == 0 && ff12_vu0cull(c, &r))) r = run(c, addr);
        if (r == 2) {                                    /* ended by the translator's runaway guard: logged, goes on */
            n_run++;
            if (n_run <= 20 || !(n_run & (n_run - 1)))
                LOG("VU0 runaway: VCALLMS at %08x entry 0x%x after %u back-edges (TPC 0x%x, runaway #%llu)\n", pc, addr,
                    c->vu_backedges, c->vu0.vi[26], (unsigned long long)n_run);
        }
        if (r == 0 || r == 2) {
            hle_stat_vcallms_hle++;
            return;
        }
        static uint32_t seen[8];                         /* the image is translated, this entry is not: add it */
        static int nseen;
        n_entry_nt++;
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
    if (n_skip++ < 40) LOG("VCALLMS at %08x: VU0 %04x in untranslated image %d skipped\n", pc, addr, k);
}


/* 00454f10 sceMpegGetPicture(mp, rgb32, mbcount): the IPU is not modelled; the picture itself comes from the port-time
   conversion (mov_<trailer>.mp4) on the Vita and stays black on the host. The video data is still consumed as the
   real decoder would: libmpeg asks the player for bitstream through its "no data" callback (sceMpegCbNodata, the
   player's fn_003b1a80: refill the video ring from the disc stream, send up to 4 KB to the IPU by DMA ch 4, and at the
   end of the ring run the end-of-movie path and return 0). The callback is called until the data holds the start of
   the next picture (MPEG-2 picture start code 00 00 01 00), so the stream, its audio and the end of the movie advance
   with the pictures. Returns 0 (decoded) while there is data, -1 at the end. */
#define FF12_MOV_RING 0x00582668u                    /* the player's video ring: +8 read pointer, +28 bytes sent */
static uint32_t mov_roll;
static uint64_t mov_pics_seen, mov_pics_done;
static int mov_eos;
uint64_t ff12_mov_black;                           /* movies started with no picture source (black): the host's all, the
                                                      Vita's when the mp4 is missing or the player did not start, or
                                                      --fmv 0 (vita/ff12_fmv.c) */
FF12_FB(movie, "movie: no player (black)", ff12_mov_black)
#ifdef HLE_VITA
extern int ff12_fmv_opt;                           /* --fmv N (vita/ff12_fmv.c) */
void ff12_fmv_start(uint32_t trailer);
void ff12_fmv_picture(int eos);
#endif
static void mov_reset(void) { mov_roll = 0xFFFFFFFFu; mov_pics_seen = mov_pics_done = 0; mov_eos = 0; }
HLE_FN(ff12_mpeg_getpicture)
{
    static int n;
    static uint64_t calls, last_report, bytes;
    uint32_t mp = ARG(0);
    uint32_t sys = hle_mem_read(c, mp + 64, 4);
    uint32_t cb = hle_mem_read(c, sys + 12 + 12, 4), cbdata = hle_mem_read(c, sys + 16 + 12, 4);
    uint64_t save[8];
    for (int k = 0; k < 8; k++) save[k] = c->r[4 + k].d[0];
    mov_pics_done++;
    { extern uint64_t ff12_mov_pic_frame; ff12_mov_pic_frame = hle_frame; }   /* (--credit: the movie is playing) */
    int fed = 0;
    while (!mov_eos && mov_pics_seen <= mov_pics_done && fed < 256) {
        /* this picture has started and the ring is empty: the decoder would not ask yet (the real IPU needs only the
           picture's own bits; the next start code may not be demuxed yet) */
        if (mov_pics_seen >= mov_pics_done && (int)hle_mem_read(c, FF12_MOV_RING + 20, 4) < 16) break;
        uint32_t rp = hle_mem_read(c, FF12_MOV_RING + 8, 4);
        uint32_t r = hle_call(c, cb, 3, mp, 0u, cbdata);
        uint32_t len = hle_mem_read(c, FF12_MOV_RING + 28, 4);
        static int dbg;
        if (dbg++ < 60)
            LOG("ff12 movie: nodata cb %08x(%08x, 0, %08x) -> %u: rp %08x len %u avail %d ring %08x+%x (pics %llu/%llu)\n",
                cb, mp, cbdata, r, rp, len, (int)hle_mem_read(c, FF12_MOV_RING + 20, 4),
                (unsigned)hle_mem_read(c, FF12_MOV_RING + 0, 4), (unsigned)hle_mem_read(c, FF12_MOV_RING + 16, 4),
                (unsigned long long)mov_pics_seen, (unsigned long long)mov_pics_done);
        if (r == 0) { mov_eos = 1; break; }
        for (uint32_t k = 0; k < len; k++) {
            mov_roll = (mov_roll << 8) | hle_mem_read(c, rp + k, 1);
            if (mov_roll == 0x00000100u) mov_pics_seen++;
        }
        bytes += len;
        fed++;
    }
    for (int k = 0; k < 8; k++) c->r[4 + k].d[0] = save[k];
#ifdef HLE_VITA
    if (ff12_fmv_opt > 0) ff12_fmv_picture(mov_eos);   /* (--fmv: the player follows the game's movie) */
#endif
    {   /* host: the decoded picture (RGBA32, 16x16 per macroblock) is opaque black, not the buffer's old contents */
        uint32_t out = ARG(1), bytes_out = ARG(2) * 16u * 16u * 4u;
        if (out && bytes_out && out + bytes_out <= hle_ram_end && ff12_dmaimg_on()) ff12_di_writing(out, bytes_out);   /* (--dmaimg) */
        if (out && bytes_out && out + bytes_out <= hle_ram_end)
            for (uint32_t k = 0; k < bytes_out; k += 4) hle_ram[out + k + 3] = 0x80, hle_ram[out + k] = hle_ram[out + k + 1] = hle_ram[out + k + 2] = 0;
        if (out && bytes_out && out + bytes_out <= hle_ram_end && ff12_texgen_on()) ff12_tg_wrote(out, bytes_out);
    }
    int ret = fed || !mov_eos ? 0 : -1;
    if (n++ < 3 || (mov_eos && fed))
        LOG("ff12 movie: sceMpegGetPicture(%08x, %08x, %u) -> %d (picture %llu, %d chunks fed%s)\n", mp, ARG(1),
            ARG(2), ret, (unsigned long long)mov_pics_done, fed, mov_eos ? ", end of stream" : "");
    calls++;
    if (hle_frame >= last_report + 600) {                    /* debug: the player's pace, every 10 s */
        LOG("ff12 movie: %llu GetPicture calls, %llu pictures started, %llu bytes fed by frame %llu\n",
            (unsigned long long)calls, (unsigned long long)mov_pics_seen, (unsigned long long)bytes,
            (unsigned long long)hle_frame);
        last_report = hle_frame;
    }
    RET((uint32_t)ret);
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
#ifdef HLE_VITA
    if (ff12_fmv_opt > 0) ff12_fmv_start(trailer); /* (--fmv: the GS thread plays mov_<trailer>.mp4; a missing one counts) */
    else
#endif
    ff12_mov_black++;                              /* (no player: the movie stays black) */
    mov_reset();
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
        extern int ff12_live_display;
        gs_raster = (st == 1 && frame + 60 >= first && frame < first + count) || ff12_live_display;
        in_win = st == 1 && frame >= first && frame < first + count;
    }
    /* FF12_GS_PPM_AT=<f1>,<f2>,...: those frames (with FF12_GS_PPM=<dir>:0:0); FF12_GS_PPM_LITE=1: the frame alone (no
       page, owner or GS memory dumps) */
    static long long at[32];
    static int nat = -1, lite;
    if (nat < 0) {
        nat = 0;
        const char *a = getenv("FF12_GS_PPM_AT");
        while (a && *a && nat < 32) { at[nat++] = atoll(a); a = strchr(a, ','); if (a) a++; }
        lite = getenv("FF12_GS_PPM_LITE") != NULL;
    }
    if (nat && st == 1) {
        int live = 0, hit = 0;
        for (int k = 0; k < nat; k++) {
            if ((long long)frame + 60 >= at[k] && (long long)frame <= at[k]) live = 1;
            if ((long long)frame == at[k]) hit = 1;
        }
        gs_raster = live;
        in_win = hit;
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
    static uint8_t *rgb;                           /* (heap 2026-11-01: allocated by the first dump, was 3 MB static) */
    if (!rgb && !(rgb = malloc(1024 * 1024 * 3))) return;
    int w, h;
    int have = gs_display_rgb(rgb, 1024, 1024, &w, &h);
    char path[320];
    snprintf(path, sizeof path, "%s/frame_%06llu.ppm", dir, (unsigned long long)frame);
    {   /* a toast on the screen now (core hle_toast.h; weak: none with a core without it) - as the Vita shows it */
        extern void hle_toast_compose_rgb(uint8_t *rgb, int w, int h) __attribute__((weak));
        if (have && hle_toast_compose_rgb) hle_toast_compose_rgb(rgb, w, h);
    }
    FILE *f = have ? fopen(path, "wb") : NULL;
    if (f) {
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    fwrite(rgb, 3, (size_t)w * h, f);
    fclose(f);
    }
    if (lite) return;
    {                                                /* debug: the two draw buffers as they are */
        extern void gs_page_rgb(uint8_t *rgb, uint32_t page, uint32_t fbw, int h);
        static const uint32_t pages[2] = {0x000, 0x070};
        for (int k = 0; k < 2; k++) {
            gs_page_rgb(rgb, pages[k], 8, 448);
            char pp[340];
            snprintf(pp, sizeof pp, "%s/frame_%06llu_p%03x.ppm", dir, (unsigned long long)frame, pages[k]);
            FILE *pf = fopen(pp, "wb");
            if (pf) { fprintf(pf, "P6\n512 448\n255\n"); fwrite(rgb, 3, 512 * 448, pf); fclose(pf); }
            extern void gs_owner_rgb(uint8_t *rgb, int buf);   /* which program wrote each pixel */
            gs_owner_rgb(rgb, k);
            snprintf(pp, sizeof pp, "%s/frame_%06llu_o%03x.ppm", dir, (unsigned long long)frame, pages[k]);
            pf = fopen(pp, "wb");
            if (pf) { fprintf(pf, "P6\n512 448\n255\n"); fwrite(rgb, 3, 512 * 448, pf); fclose(pf); }
        }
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
        extern void ff12_prog_stats_dump(void);
        ff12_prog_stats_dump();
        char mp[320];
        snprintf(mp, sizeof mp, "%s/gsmem_%06llu.bin", dir, (unsigned long long)frame);
        FILE *mf = fopen(mp, "wb");
        gs_mem_need_all();                           /* pending transfers into memory first */
        /* FF12_GSMEM_EFF=1: the memory the targets' pages stand for (their pixels in, as a read-back would put them) */
#ifndef HLE_VITA
        extern void *ff12_gpu_mem_eff_begin(void);
        extern void ff12_gpu_mem_eff_end(void *save);
        void *eff = getenv("FF12_GSMEM_EFF") ? ff12_gpu_mem_eff_begin() : NULL;
#endif
        if (mf) { fwrite(gs_mem, 4, GS_MEM_WORDS, mf); fclose(mf); }
#ifndef HLE_VITA
        ff12_gpu_mem_eff_end(eff);
#endif
    }
}

/* the picture the GS shows now as a texture of the GPU back-end (be_rt_handle, rectangle u0 v0 u1 v1); 0 = not on the GPU
   (then hle_pack_display gives it as RGB) */
#include "ff12_gpu.h"
#include "hle_prof.h"
#include "ff12_gz.h"
#include "ff12_intake.h"
#include "ff12_v1p.h"
#include "ff12_gsp.h"
#include "ff12_eep.h"
#include <stddef.h>
uint64_t ff12_disp_snap[5];                        /* PMODE, DISPFB1, DISPLAY1, DISPFB2, DISPLAY2 as the present was */
int ff12_disp_snap_on;                             /* queued (the graphics thread, --gsthread 1) */
static uint64_t disp_reg(uint32_t a)
{
    if (ff12_disp_snap_on)
        return ff12_disp_snap[a == 0x12000000u ? 0 : a == 0x12000070u ? 1 : a == 0x12000080u ? 2 : a == 0x12000090u ? 3 : 4];
    return hle_mem_read(NULL, a, 8);
}
static int display_tex(uintptr_t *tex, float uv[4]);
int hle_pack_display_tex(uintptr_t *tex, float uv[4])
{
    extern int b6w_prlog;                          /* (--prlog W0: the parts' times; ff12_gpu.c) */
    extern uint64_t ff12_pr_us[8];
    uint64_t ff12_bt_now(void);
    const int prl = b6w_prlog > 0;
    uint64_t pt0 = prl ? ff12_bt_now() : 0;
    if (ff12_b2_live && !ff12_gs_fwd) { GZ_SCOPE(pr_b2s); ff12_b2_sync(); }   /* --b2: the queued batch before the picture is shown */
    uint64_t pt1 = prl ? ff12_bt_now() : 0;
    int r;
    ICW(ff12_ic_disp, ff12_ic_n_disp, r = display_tex(tex, uv));
    if (prl) { uint64_t pt2 = ff12_bt_now(); ff12_pr_us[0] += pt1 - pt0; ff12_pr_us[4] += pt2 - pt0; }
    return r;
}
#ifdef HLE_VITA
/* --shot f1,f2,... (Vita): the picture of those frames written as ux0:data/ps2rc/<pack>/shot_<frame>.ppm (the display
   target read back: one GPU wait each), for picture checks of switches on the device (e.g. --rclip) */
static long long shot_at[64];
static int shot_n;
/* --flickmon F0:F1 (Vita, debug): every present of game frames F0..F1 read back (one GPU wait each) and logged as
   "FLK f<frame> fb<DISPFB> lum<mean> lo<bright px in the lower third> h<hash of the lower third>"; when the lower
   third's bright pixels fall below half of the present before (text gone), that present, the one before and the one
   after are written as shot_fm_<frame>_<k>.ppm (24 files at most) */
static long long fm_f0 = -1, fm_f1 = -1;
long long ff12_dl_f0 = -1, ff12_dl_f1 = -1;       /* --drawlog (vita/ff12_gpu_gxm.c) */
static uint8_t *fm_prev;
static long long fm_prev_fr;
static int fm_prev_lo = -1, fm_saves, fm_next, fm_k;
static void fm_write(const uint8_t *rgb, int W, int H, long long fr, const char *why)
{
    if (fm_saves >= 24) return;
    char p[160];
    snprintf(p, sizeof p, "ux0:data/ps2rc/" HLE_PACK_NAME "/shot_fm_%06lld_%d.ppm", fr, fm_k++);
    FILE *f = fopen(p, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    fwrite(rgb, 3, (size_t)W * H, f);
    fclose(f);
    fm_saves++;
    LOG("FLK shot %s f%lld: %s\n", why, fr, p);
}
int ff12_gpu_display_rgb(uint64_t dispfb, uint8_t *rgb, int w, int h);
static void fm_take(uint64_t dispfb, int W, int H)
{
    extern uint64_t ff12_present_frame;
    long long fr = ff12_present_frame ? (long long)ff12_present_frame : (long long)hle_frame;
    if (fr < fm_f0 || fr > fm_f1 || W <= 0 || H <= 0 || W > 1024 || H > 1024) return;
    uint8_t *rgb = malloc((size_t)W * H * 3);
    if (!rgb) return;
    if (!ff12_gpu_display_rgb(dispfb, rgb, W, H)) { free(rgb); return; }
    uint64_t lum = 0;
    for (size_t i = 0; i < (size_t)W * H * 3; i += 3) lum += rgb[i] + rgb[i + 1] + rgb[i + 2];
    int lo = 0;
    uint32_t hh = 2166136261u;
    for (int y = H * 2 / 3; y < H; y++)
        for (int x = 0; x < W; x++) {
            const uint8_t *c = rgb + 3 * ((size_t)y * W + x);
            if (c[0] > 180 && c[1] > 180 && c[2] > 180) lo++;
            hh = (hh ^ (c[0] | c[1] << 8 | c[2] << 16)) * 16777619u;
        }
    LOG("FLK f%lld fb%llx lum%llu lo%d h%08x\n", fr, (unsigned long long)dispfb, (unsigned long long)(lum / ((uint64_t)W * H * 3)),
        lo, hh);
    if (fm_next) { fm_write(rgb, W, H, fr, "after"); fm_next = 0; }
    else if (fm_prev_lo > 300 && lo < fm_prev_lo / 2) {
        if (fm_prev) fm_write(fm_prev, W, H, fm_prev_fr, "before");
        fm_write(rgb, W, H, fr, "drop");
        fm_next = 1;
    }
    fm_prev_lo = lo;
    fm_prev_fr = fr;
    free(fm_prev);
    fm_prev = rgb;
}
static char shot_tag[32];                         /* --shottag T: shot_<T>_<frame>.ppm (runs of one queue keep apart) */
/* MARK shots (core --mark, lane SNAP): the user's n-th mark = a shot of the next present, shot_mark<n>_<frame>.ppm */
static volatile unsigned mark_shot_n, mark_shot_done;
static volatile long long mark_shot_frame;
void hle_pack_mark(unsigned n)                    /* (the game thread, hle_vita_pad.c) */
{
    mark_shot_frame = (long long)hle_frame;
    __sync_synchronize();
    mark_shot_n = n;
}
void ff12_fmv_present(void);                      /* (vita/ff12_fmv.c) */
int ff12_gpu_display_rgb(uint64_t dispfb, uint8_t *rgb, int w, int h);
static void shot_take(uint64_t dispfb, int W, int H)
{
    extern uint64_t ff12_present_frame;            /* (the GS thread's present: its game frame; else the game's) */
    long long fr = ff12_present_frame ? (long long)ff12_present_frame : (long long)hle_frame;
    for (int k = 0; k <= shot_n; k++) {
        int mk = k == shot_n;                      /* (the last pass: a pending MARK shot) */
        if (mk ? mark_shot_n == mark_shot_done || W <= 0 || H <= 0
               : shot_at[k] < 0 || fr < shot_at[k] || W <= 0 || H <= 0) continue;   /* (the first present at or after) */
        long long asked = mk ? mark_shot_frame : shot_at[k];
        char tagb[32];
        snprintf(tagb, sizeof tagb, "%s", shot_tag);
        if (mk) { snprintf(shot_tag, sizeof shot_tag, "mark%u", mark_shot_n); mark_shot_done = mark_shot_n; }
        else shot_at[k] = -1;
        char hdr[32];
        int hl = snprintf(hdr, sizeof hdr, "P6\n%d %d\n255\n", W, H);
        uint8_t *buf = malloc((size_t)hl + (size_t)W * H * 3), *rgb = buf + hl;
        if (!buf) { snprintf(shot_tag, sizeof shot_tag, "%s", tagb); return; }
        if (ff12_gpu_display_rgb(dispfb, rgb, W, H)) {   /* (through hle_plat_write_file: --netlog sends it to the PC) */
            char p[96];
            snprintf(p, sizeof p, "shot_%s%s%06lld", shot_tag, shot_tag[0] ? "_" : "", asked);
            memcpy(buf, hdr, (size_t)hl);
            char pf[104];
            snprintf(pf, sizeof pf, "%s.ppm", p);
            if (hle_plat_write_file(pf, buf, (size_t)hl + (size_t)W * H * 3) == 0)
                LOG("SHOT f%lld (asked f%lld): %s (%dx%d)\n", fr, asked, pf, W, H);
            /* (core: the whole screen of this present, toast and status text included: <p>_scr.ppm) */
            extern void hle_gxm_screen_shot(const char *name) __attribute__((weak));
            if (hle_gxm_screen_shot) {
                snprintf(pf, sizeof pf, "%s_scr", p);
                hle_gxm_screen_shot(pf);
            }
            extern int hle_vita_osd_save(const char *name) __attribute__((weak));   /* (the status text with it: the
                                                      --loudfb banner as the screen shows it) */
            if (hle_vita_osd_save && !hle_gxm_screen_shot) {   /* (the whole-screen shot has the text in it) */
                snprintf(pf, sizeof pf, "%s_osd", p);
                hle_vita_osd_save(pf);
            }
        }
        free(buf);
        snprintf(shot_tag, sizeof shot_tag, "%s", tagb);
        return;
    }
}
#endif
static int display_tex(uintptr_t *tex, float uv[4])
{
    ff12_gs_ev++;                                  /* (B2: GS-side work) */
    if (!ff12_gpu_on) return 0;
    PZ_SCOPE(dispgpu);
    uint64_t pmode = disp_reg(0x12000000u);
    uint32_t c2 = (pmode & 2) ? 1 : 0;
    uint64_t dispfb = disp_reg(c2 ? 0x12000090u : 0x12000070u);
    uint64_t display = disp_reg(c2 ? 0x120000A0u : 0x12000080u);
    int W = (int)((dispfb >> 9) & 63) * 64, H = 448;
    if (display) {
        int dw = (int)((display >> 32) & 4095) + 1, magh = (int)((display >> 23) & 15) + 1;
        int dh = (int)((display >> 44) & 2047) + 1;
        W = dw / magh;
        H = dh > 600 ? dh / 2 : dh;
    }
    int r = W > 0 && ff12_gpu_display_tex(dispfb, W, H, tex, uv);
#ifdef HLE_VITA
    GZ_SCOPE(pr_post);                             /* (W0: the movie, shots, autopilot, flickmon) */
    if (ff12_fmv_opt > 0) ff12_fmv_present();      /* --fmv: the player; the game's movie draws take its newest frame */
    if (shot_n || mark_shot_n != mark_shot_done) shot_take(dispfb, W, H);   /* (--shot; MARK shots) */
    {   /* (--autopilot: a look at the minimap of this present) */
        extern int ff12_ap_mode;
        extern uint64_t ff12_present_frame;
        void ff12_ap_present(uint64_t dispfb, int W, int H, uint64_t frame);
        if (ff12_ap_mode) ff12_ap_present(dispfb, W, H, ff12_present_frame ? ff12_present_frame : hle_frame);
    }
    if (fm_f0 >= 0) fm_take(dispfb, W, H);         /* (--flickmon) */
#endif
    return r;
}

/* the picture the GS shows now, RGB (the Vita platform puts it on the screen); 0 = none yet. The first call turns
   rasterising on for good (without it the software GS draws only in FF12_GS_PPM windows) */
int ff12_live_display;
int hle_pack_display(const uint8_t **rgb, int *w, int *h)
{
    if (ff12_b2_live && !ff12_gs_fwd) ff12_b2_sync();
    ff12_gs_ev++;
    PZ_SCOPE(disp);
    static uint8_t *buf;                           /* (heap 2026-11-01: allocated by the first call, was 960 KB static: the
                                                      Vita calls it only when the GPU has no target for DISPFB) */
    if (!buf && !(buf = malloc(640 * 512 * 3))) return 0;
    extern uint64_t gs_fbp_pixels[512];
    extern int gs_raster;
    ff12_live_display = 1;
    gs_raster = 1;
    if (!gs_mem) return 0;
    uint64_t pmode = hle_mem_read(NULL, 0x12000000u, 8);     /* the display registers, as the frame dump reads them */
    uint32_t c2 = (pmode & 2) ? 1 : 0;
    ff12_dispfb = hle_mem_read(NULL, c2 ? 0x12000090u : 0x12000070u, 8);
    ff12_display = hle_mem_read(NULL, c2 ? 0x120000A0u : 0x12000080u, 8);
    int ok = gs_display_rgb(buf, 640, 512, w, h);
    memset(gs_fbp_pixels, 0, sizeof gs_fbp_pixels);          /* the next picture: the page drawn most from now on */
    *rgb = buf;
    return ok;
}

/* GS work from the VIF1 / VU1 side: done here, or (--gsthread 2, ff12_gs_fwd) queued for the GS thread */
int ff12_gs_fwd;
void ff12_gsq_gif(int path, const uint8_t *d, uint32_t nq) __attribute__((weak));
void ff12_gsq_path1(const uint8_t *vu1mem, uint32_t qw) __attribute__((weak));
void ff12_gsq_native_vs(uint64_t prim, const void *u, const void *v, int nv) __attribute__((weak));
void ff12_gsq_native_vs2(uint64_t prim, const void *u, const void *v, int nv, const uint16_t *idx, int ni) __attribute__((weak));
void ff12_gsq_frame(uint64_t prev, uint64_t frame) __attribute__((weak));
const uint8_t *ff12_gif3_src;                      /* where the PATH3 data in progress came from (a key, --intake 2) */
ptrdiff_t ff12_gfx_src_delta;                      /* (--gsthread) the DMA data's EE address minus its ring copy's */
extern int ff12_split_on;                          /* FF12_VIF1SPLIT: the GS work done here is timed (and left out) */
extern uint64_t ff12_split_gs_ns;
uint64_t ff12_split_now(void);
#ifndef HLE_VITA                                   /* host debug: path B's records and checker (FF12_B1CHECK / FF12_B1REC) */
#include "ff12_b1.h"
extern const uint8_t *ff12_direct_src;
#define B1(x) do { if (ff12_b1_on) x; } while (0)
#else
#define B1(x) do { } while (0)
#endif
#define GSW_(x) do { if (ff12_split_on == 1) { uint64_t t_ = ff12_split_now(); x; ff12_split_gs_ns += ff12_split_now() - t_; } \
                    else ICW(ff12_ic_gs, ff12_ic_n_gs, x); } while (0)
/* (--gsprog on the host: the GS work done inline is its source's; the rest is not GS work) */
#define GSW(x) do { if (ff12_gsp_on) { ff12_gsp_switch(ff12_gsp_src); GSW_(x); ff12_gsp_switch(GSP_OUT); } else GSW_(x); } \
               while (0)
void ff12_gsq_gifref(int path, TmBuf *b, uint32_t off, uint32_t nq) __attribute__((weak));
/* --sweepq 1 (shadow2; host FF12_SWEEPQ; default 1, exact; ff12_gs.c gs_gif_sweep): a DIRECT run of light-mask sweep
   copies (7-quadword A+D packets ending in TRXDIR, equal but for BITBLTBUF and TRXPOS) goes to the GS side compact - the
   first packet and 16 bytes a copy (the Vita: one R_SWEEP record, ff12_gfxq.c); the rest of the DIRECT as before */
int ff12_sweepq = -1;
uint64_t ff12_sweepq_st[2];                        /* runs sent compact, copies in them */
void ff12_gsq_sweep(const uint8_t *d, uint32_t n) __attribute__((weak));
static uint32_t sweep_run(const uint8_t *d, uint32_t m)   /* how many packets from d on are sweep copies like d's */
{
    uint64_t lo0, hi0, hi5;
    memcpy(&lo0, d, 8); memcpy(&hi0, d + 8, 8); memcpy(&hi5, d + 88, 8);
    if (lo0 != 0x1000000000008006ull || hi0 != 0xE || (hi5 & 0xFF) != 0x53) return 0;   /* (A+D x 6, EOP; TRXDIR) */
    uint32_t k = 1;
    for (const uint8_t *p = d + 112; k < m; k++, p += 112)
        if (memcmp(p, d, 32) || memcmp(p + 40, d + 40, 8) || memcmp(p + 56, d + 56, 56)) break;
    return k;
}
FF12_HOT static void to_gif_copy(int path, const uint8_t *d, uint32_t nq)
{
    if (!nq) return;
    if (path == 2 && nq >= 14 && nq % 7 == 0) {
        if (ff12_sweepq < 0) { const char *e = getenv("FF12_SWEEPQ"); ff12_sweepq = e ? atoi(e) : FF12_DEF_SWEEPQ; }
        uint32_t k = ff12_sweepq > 0 && (!ff12_gs_fwd || ff12_gsq_sweep) ? sweep_run(d, nq / 7) : 0;
        if (k >= 2) {
            ff12_sweepq_st[0]++; ff12_sweepq_st[1] += k;
            if (ff12_gs_fwd) ff12_gsq_sweep(d, k);
            else {
                static uint64_t pr[2 * 4096];
                for (uint32_t i = 0; i < k;) {
                    uint32_t c = k - i < 4096 ? k - i : 4096;
                    for (uint32_t j = 0; j < c; j++) {
                        memcpy(&pr[2 * j], d + 112 * (size_t)(i + j) + 32, 8);
                        memcpy(&pr[2 * j + 1], d + 112 * (size_t)(i + j) + 48, 8);
                    }
                    GSW(gs_gif_sweep(d, pr, c));
                    i += c;
                }
            }
            to_gif_copy(path, d + 112 * (size_t)k, nq - 7 * k);
            return;
        }
    }
    if (ff12_gs_fwd) ff12_gsq_gif(path, d, nq);
    else GSW(gs_gif(path, d, nq));
}
/* --npart (lane NPART, ff12_vflush.c): set while native particle batches are pending on the VIF1 side - every hand-off
   to the GS side calls it first, so the batches go before whatever comes next (the order kept) */
void (*ff12_np_hook)(void);
#define NP_PEND() do { if (__builtin_expect(ff12_np_hook != NULL, 0)) ff12_np_hook(); } while (0)
static void to_gif_(int path, const uint8_t *d, uint32_t nq);
/* --gfuse 1 (ff12_gfuse.c): a held pass-1 kick goes before any other hand-off to the GS side */
extern int ff12_gfu_held;
void ff12_gfu_end(void);
#define GFU_REL() do { if (__builtin_expect(ff12_gfu_held, 0)) ff12_gfu_end(); } while (0)
/* --nrot 32 (ff12_nrot.c): a DIRECT / PATH3 packet that only repeats the register writes made before the pending run
   passes without ending it */
int (*ff12_np_gifok)(int path, const uint8_t *d, uint32_t nq);
FF12_HOT void ff12_to_gif(int path, const uint8_t *d, uint32_t nq)
{
    GFU_REL();
    if (__builtin_expect(ff12_np_hook != NULL, 0) && !(ff12_np_gifok && ff12_np_gifok(path, d, nq))) ff12_np_hook();
    V1P_SCOPE_N(gif, path == 2 ? V1P_DIRECT : path == 3 ? V1P_GIF3 : V1P_PATH1);   /* (--vif1prof) */
    uint16_t gsp_was = ff12_gsp_src;               /* (--gsprog: DIRECT / PATH3 named after the last program) */
    if (path >= 2 && ff12_gsp_on) ff12_gsp_src = ff12_gsp_gif_tag(path, d, nq);
    to_gif_(path, d, nq);
    ff12_gsp_src = gsp_was;
}
FF12_HOT static void to_gif_(int path, const uint8_t *d, uint32_t nq)
{
    B1(ff12_b1_gif(path, d, nq, path == 2 ? ff12_direct_src : path == 3 ? ff12_gif3_src : NULL));
    if (ff12_b2_live) ff12_b2_gif(path, d, nq);    /* --b2: the shadow; its queued batch first at a barrier */
    int nseg = 0;
    const TmSeg *sg = NULL;
    if (path >= 2 && ff12_intake_on()) {           /* --intake: the uploads' hashes made here (the VIF1 side) */
        extern const uint8_t *ff12_direct_src;
#ifndef HLE_VITA                                   /* (the zone stack is the GS thread's: not on the VIF1 thread) */
        GZ_SCOPE(inscan);
#endif
        V1P_SCOPE(V1P_INTAKE);
        ff12_intake_scan(path, d, nq, path == 2 ? ff12_direct_src : ff12_gif3_src);
        static int tm2 = -1;
        if (tm2 < 0) tm2 = ff12_texmgr_on() >= 2;
        if (tm2) nseg = ff12_intake_segs(&sg);
    }
    if (!nseg) { to_gif_copy(path, d, nq); return; }
    /* --texmgr 2: the IMAGE runs equal to a cached copy go on as references to it, the rest as before (the GS side's
       GIF stream is the same bytes in the same order, in more pieces) */
    static int chk = -1;                           /* debug: FF12_TEXMGR_CHECK=1: each reference compared with the data */
    if (chk < 0) chk = getenv("FF12_TEXMGR_CHECK") != NULL;
    uint32_t i = 0;
    for (int k = 0; k < nseg; k++) {
        to_gif_copy(path, d + 16 * (size_t)i, sg[k].q0 - i);
        if (chk && memcmp(sg[k].buf->data + sg[k].off, d + 16 * (size_t)sg[k].q0, 16 * (size_t)sg[k].nq) &&
            ff12_tm_st[4]++ < 20)
            LOG("TEXMGR reference differs from the data: path %d, %u quadwords\n", path, sg[k].nq);
        if (ff12_gs_fwd && ff12_gsq_gifref) ff12_gsq_gifref(path, sg[k].buf, sg[k].off, sg[k].nq);
        else if (ff12_gs_fwd) { ff12_gsq_gif(path, d + 16 * (size_t)sg[k].q0, sg[k].nq); ff12_tm_unref(sg[k].buf); }
        else GSW(gs_gif_ref(path, sg[k].buf, sg[k].off, sg[k].nq));
        i = sg[k].q0 + sg[k].nq;
    }
    to_gif_copy(path, d + 16 * (size_t)i, nq - i);
}
/* ff12_mono_us (vu1split 2026-11-05): a monotonic clock for intervals (Vita: the process time; host: hle_host_seconds).
   NOT hle_plat_pace_now_us: the pacing clock is moved back by the lag forgiveness (hle_plat_pace_adjust, any thread),
   so an interval across an adjustment is wrong (it can wrap negative) */
uint64_t ff12_mono_us(void) { return (uint64_t)(hle_host_seconds() * 1e6); }
extern int ff12_uiskip;
void ff12_gsq_uip(const uint8_t *rec, uint32_t nb, int hud) __attribute__((weak));   /* vita/ff12_gfxq.c: ring 2 (--uinat2 bit 2) */
uint64_t ff12_uip_st[4];                           /* (--uinat2 bit 2) records, their bytes, packets left as packets */
FF12_HOT void ff12_to_path1(const uint8_t *vu1mem, uint32_t qw)
{
    NP_PEND();
    if (ff12_gsp_on) ff12_gsp_kicklog(vu1mem, qw);   /* (debug, host FF12_GSPKICK) */
    if (ff12_uiskip == 6 && FF12_PROD_V == PR_UI && hle_frame > 2000) return;   /* (--uiskip 6: the UI's XGKICKs not handed to the GS) */
    B1(ff12_b1_path1(vu1mem, qw));
    if (ff12_b2_live) ff12_b2_path1(vu1mem, qw);
    {   /* --uinat2 bit 2 (uinat3 S2a): a UI-family packet (ui_kick on the GS side) pre-walked into a record */
        extern int ff12_vif1_ui_kick, ff12_vif1_hud;
        static int u2 = -1; if (u2 < 0) { int ff12_uinat2(void); u2 = (ff12_uinat2() & 4) != 0; }
        if (u2 && ff12_vif1_ui_kick && gs_ui_on()) {   /* (2: --hudfam3's - ui_kick's walk with gs_ui_kick 0 for the GPU layer) */
            static uint8_t rb[64 * 1024] __attribute__((aligned(64)));
            uint32_t nb = gs_uip_build(vu1mem, qw, rb, sizeof rb);
            if (nb) {
                ff12_uip_st[0]++; ff12_uip_st[1] += nb;
                const int uik = ff12_vif1_ui_kick == 1;
                if (ff12_gs_fwd) ff12_gsq_uip(rb, nb, ff12_vif1_hud << 1 | uik);
                else { extern int gs_hud; GSW({ gs_hud = ff12_vif1_hud; gs_uip_rec(rb, uik); gs_hud = 0; }); }
                return;
            }
            ff12_uip_st[2]++;
        }
    }
    if (ff12_gs_fwd) ff12_gsq_path1(vu1mem, qw);
    else {
        extern int gs_ui_kick, ff12_vif1_ui_kick, gs_hud, ff12_vif1_hud;
        uint32_t n;                                /* (--ring2 on the host: the packet compact, as ring 2 carries it) */
        if (!ff12_vif1_ui_kick && ff12_ring2_on() && gs_p1c_scan(vu1mem, qw, &n)) {
            static uint8_t pk[16 * 1024] __attribute__((aligned(64)));
            uint32_t nb = gs_p1c_pack(vu1mem, qw, n, pk);
            GSW({ gs_hud = ff12_vif1_hud; gs_path1_kick_c(pk, nb); gs_hud = 0; });
        } else GSW({ gs_ui_kick = ff12_vif1_ui_kick; gs_hud = ff12_vif1_hud; gs_path1_kick(vu1mem, qw); gs_ui_kick = 0; gs_hud = 0; });
    }
}
/* --uinat2 bit 0 (uinat3 S1a): a native sprite batch's record (ff12_gs.h) to the GS side, as ff12_to_path1 hands on
   the a10 expander's packet for it as a UI-family kick (hud: gs_hud's value) */
void ff12_gsq_uis(const uint8_t *rec, uint32_t nb, int hud) __attribute__((weak));   /* vita/ff12_gfxq.c: ring 2 */
void ff12_b2_uis(const uint8_t *rec);              /* ff12_b2.c: the packet's register writes and kicks in the shadow */
FF12_HOT void ff12_to_uis(const uint8_t *rec, uint32_t nb, int hud)
{
    GFU_REL();
    NP_PEND();
    if (ff12_uiskip == 6 && FF12_PROD_V == PR_UI && hle_frame > 2000) return;   /* (--uiskip 6) */
    if (ff12_b2_live) ff12_b2_uis(rec);
    if (ff12_gs_fwd) ff12_gsq_uis(rec, nb, hud);
    else { extern int gs_hud; GSW({ gs_hud = hud; gs_uis_rec(rec); gs_hud = 0; }); }
}
FF12_HOT void ff12_to_native_vs(uint64_t prim, const void *u, const void *v, int nv)
{
    GFU_REL();
    NP_PEND();
    V1P_SCOPE(V1P_NATSUB);
    const uint64_t prim_l = prim & 0xFFFFFFFFull;  /* (--npart 1024: its tag rides in the high word, to gs_native_vs) */
    COBS(ff12_cobs_draw(1, prim_l, nv, 0));       /* (host FF12_COBS: the native draw, with its builder) */
    if (ff12_b2_live) ff12_b2_native_other(prim_l);
    B1(ff12_b1_native(0, prim_l, u, v, nv, NULL, 0));
    if (ff12_gs_fwd) ff12_gsq_native_vs(prim, u, v, nv);
    else GSW(gs_native_vs(prim, u, v, nv));
    B1(ff12_b1_native_done());
}
FF12_HOT void ff12_to_native_vs2(uint64_t prim, const void *u, const void *v, int nv, const uint16_t *idx, int ni)
{
    GFU_REL();
    NP_PEND();
#ifndef HLE_VITA
    {   /* debug FF12_B2CDBG=from:to: each render mode 2 GPU-form call (chars) */
        static long long f0 = -2, f1;
        if (f0 == -2) { const char *e = getenv("FF12_B2CDBG"); f0 = -1; if (e) { f0 = atoll(e); const char *q = strchr(e, ':'); f1 = q ? atoll(q + 1) : f0 + 2; } }
        if (f0 >= 0 && (long long)hle_frame >= f0 && (long long)hle_frame < f1) {
            uint64_t hu = 0xCBF29CE484222325ull, ht = hu;
            for (size_t i = 0; i < sizeof(BeNative2) / 4; i++) { uint32_t w; memcpy(&w, (const uint32_t *)u + i, 4); hu = (hu ^ w) * 0x100000001B3ull; }
            const VtxN2 *vv = (const VtxN2 *)v;
            for (int i = 0; i < ni; i++) { const VtxN2 *x = &vv[idx[i]]; int32_t q[3] = {(int32_t)(x->x * 16), (int32_t)(x->y * 16), (int32_t)(x->z * 16)};
                for (int l = 0; l < 3; l++) ht = (ht ^ (uint32_t)q[l]) * 0x100000001B3ull; }
            LOG("B2VDBG f%llu prod %u prim %llx nv %d ni %d u %016llx tris %016llx\n", (unsigned long long)hle_frame, (unsigned)ff12_prod_g, (unsigned long long)prim, nv, ni,
                (unsigned long long)hu, (unsigned long long)ht);
        }
    }
#endif
    V1P_SCOPE(V1P_NATSUB);
    COBS(ff12_cobs_draw(2, prim, nv, ni));
    if (ff12_b2_live) {                            /* --b2 2: render mode 2's passes batched on this side */
        int took;
        { V1P_SCOPE(V1P_B2); took = ff12_b2_m2(prim, (const BeNative2 *)u, (const VtxN2 *)v, nv, idx, ni); }
        if (took) return;
        ff12_b2_native_other(prim);
    }
    B1(ff12_b1_native(1, prim, u, v, nv, idx, ni));
    if (ff12_gs_fwd) ff12_gsq_native_vs2(prim, u, v, nv, idx, ni);
    else GSW(gs_native_vs2(prim, u, v, nv, idx, ni));
    B1(ff12_b1_native_done());
}
/* --e4rec (ff12_e4rec.h): an E4 record to the GS side, in order with everything handed on */
void ff12_gsq_e4(const void *rec, uint32_t nb) __attribute__((weak));
void gs_e4_rec(const void *rec);
FF12_HOT void ff12_to_e4(const void *rec, uint32_t nb)
{
    GFU_REL();
    NP_PEND();
    V1P_SCOPE(V1P_PATH1);
    if (ff12_gs_fwd && ff12_gsq_e4) ff12_gsq_e4(rec, nb);
    else GSW(gs_e4_rec(rec));
}
void ff12_to_frame(uint64_t prev, uint64_t frame) { NP_PEND(); ff12_gsq_frame(prev, frame); }
/* --sv7 (ff12_nfx.c p742_rec): room for an E4 record written in place (the Vita: in the GS ring; else a buffer of its
   own), handed on by ff12_to_e4_end in order with everything handed on */
void *ff12_gsq_e4_begin(uint32_t nb) __attribute__((weak));
void ff12_gsq_e4_end(void) __attribute__((weak));
static uint8_t e4b_buf[24u << 10] __attribute__((aligned(16)));
static int e4b_q;
void *ff12_to_e4_begin(uint32_t nb)
{
    GFU_REL();
    NP_PEND();
    e4b_q = ff12_gs_fwd && ff12_gsq_e4_begin && nb > 0;
    if (e4b_q) return ff12_gsq_e4_begin(nb);
    return e4b_buf;
}
void ff12_to_e4_end(void)
{
    if (e4b_q) { V1P_SCOPE(V1P_PATH1); ff12_gsq_e4_end(); e4b_q = 0; return; }
    uint32_t nb; memcpy(&nb, e4b_buf, 4);          /* (E4RHdr.nb) */
    ff12_to_e4(e4b_buf, nb);
}
/* render mode 1's strips (ff12_native.c): --b2 batches them on this side (B2), else as any native call */
void ff12_to_native_m1(uint64_t prim, const void *u, const void *v, int nv)
{
    GFU_REL();
    NP_PEND();
    if (ff12_cenv_chk_n) ff12_cenv_chk_m1(prim, (const BeNative *)u, (const VtxN *)v, nv);   /* (--cenv 2) */
    if (ff12_b2_live) {
        int took;
        { V1P_SCOPE(V1P_B2); took = ff12_b2_m1(prim, (const BeNative *)u, (const VtxN *)v, nv); }
        if (took) { COBS(ff12_cobs_draw(3, prim, nv, 0)); return; }
    }
    ff12_to_native_vs(prim, u, v, nv);
}

/* --gsthread 1 (Vita): VIF1 / GIF transfers go to the graphics thread (vita/ff12_gfxq.c), which calls ff12_gfx_do */
volatile uint8_t ff12_prod_g, ff12_prod_v;           /* (census2: ff12_prod.h) */
const char *ff12_prod_name(unsigned p) { static const char *const n[PR_N] = FF12_PROD_NAMES; return p < PR_N ? n[p] : "?"; }
int ff12_gfxq_on = FF12_DEF_GSTHREAD;              /* --gsthread */
#ifdef HLE_VITA
int ff12_storelag = 3;                             /* licboard 2026-11-01: Vita default */
#else
int ff12_storelag = 0;
#endif                                             /* --storelag N (licboard; vita/ff12_gfxq.c) */
int ff12_gfxq_spin = 2000;                         /* --gfxspin N (vita/ff12_gfxq.c): the VIF1 thread's spins before it sleeps */
int ff12_gfxq_kb = 8192;                            /* --gfxqkb N (vita/ff12_gfxq.c): the game -> VIF1 ring */
int ff12_gfxq_batch = FF12_DEF_GFXBATCH;                            /* --gfxbatch (vita/ff12_gfxq.c) */
int ff12_pstl_f0 = -1, ff12_pstl_n = 256, ff12_psrh_n;   /* --pstl / --psrh (lane PS, debug; vita/ff12_gfxq.c) */
long long ff12_psrh_at[8];
int ff12_pskip = 1;                                               /* --pskip N (CATCHUP2, vita/ff12_gfxq.c: no repeated present: 1 with --rtclock, 2 always, 0 off) */
uint32_t ff12_pskip_n;                                            /* (presents skipped) */
int ff12_gq_ahead = 1;                                             /* --gqahead N (2026-12-11: 2 -> 1, lane BOARDLAT: board present age p90 117 -> 75 ms bd, 222 -> 138 ms g14; g14 board +1.6/+2.3, bd light board -4.2 plain, play args 100 % game both sides, rest +/-0.5; work/batch25/BOARDLAT.md. crowd2; vita/ff12_gfxq.c GQ_AHEAD: presents the game may queue) */
int ff12_gfxq_put(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n) __attribute__((weak));
void ff12_gfx_do(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n, uint64_t frame);
void ff12_nrec_point(int where);                   /* (lane NREC, ff12_nchar.c: the deferred records' join points) */
/* --cenv (ff12_cenv.h): a record of the game's thread to the VIF1 side, in DMA order (the Vita's ring 1, else here) */
void ff12_cenv_emit(const void *rec, uint32_t nb)
{
    ff12_nrec_point(3);
#ifndef HLE_VITA
    {   /* host FF12_CEHASH=1 (lane NENVLOOP): a running hash of every record to the VIF1 side (byte-identical streams
           across builds: CEHASH lines every 300 frames and per record kind) */
        static int on = -1; static uint64_t h = 0xCBF29CE484222325ull, nr, nbt, last, hk[16], nk[16];
        if (on < 0) { const char *e = getenv("FF12_CEHASH"); on = e ? atoi(e) : 0; }
        if (on) {
            const uint8_t *p = (const uint8_t *)rec; uint64_t hr = 0xCBF29CE484222325ull ^ nb;
            for (uint32_t k = 0; k < nb; k++) hr = (hr ^ p[k]) * 0x100000001B3ull;
            uint32_t kind = 0; if (nb >= 4) memcpy(&kind, p, 4);
            h = (h ^ hr) * 0x100000001B3ull; nr++; nbt += nb; hk[kind & 15] = (hk[kind & 15] ^ hr) * 0x100000001B3ull; nk[kind & 15]++;
            if (hle_frame >= last + 300) {
                last = hle_frame;
                char b[1024]; int m = 0;
                for (int k = 0; k < 16; k++) if (nk[k]) m += snprintf(b + m, sizeof b - (size_t)m, " k%d:%llu:%016llx", k, (unsigned long long)nk[k], (unsigned long long)hk[k]);
                LOG("CEHASH f%llu: records %llu bytes %llu hash %016llx;%s\n", (unsigned long long)hle_frame, (unsigned long long)nr,
                    (unsigned long long)nbt, (unsigned long long)h, b);
            }
        }
    }
#endif
    { int ff12_uin_pending(void); void ff12_uin_flush(void); if (ff12_uin_pending()) ff12_uin_flush(); }   /* (--uinat) */
    if (ff12_gfxq_on && ff12_gfxq_cenv && ff12_gfxq_cenv(rec, nb)) return;
    ICW(ff12_ic_cenvdo, ff12_ic_n_cenvdo, ff12_cenv_do(rec, nb, hle_frame));   /* (host FF12_ICOUNT: VIF1-side work) */
}
static int cenv_live = -1;
static void pack_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n);
/* --uiskip N (hudc 2026-11-14; debug bound, default 0; the 2D layer is missing): 1 the UI stage fn_00325040 not run,
   2 it runs but its VIF1 DMA pieces are dropped here (no ring copy / put, VIF1 or GS work), 3 they go through the ring
   and the VIF1 side drops them (ff12_gfx_do: no VIF1 / VU1 / GS work), 4 the UI's GS image upload chunks are not sent
   after frame 2000 (ff12_c_kick; the textures stay as last uploaded), 6 (uinat3 S0) the UI's XGKICK packets (every VU1
   expander kind and the --uinat records) not handed to the GS after frame 2000 (ff12_to_path1, the VIF1 side): guest,
   kicks, VIF1 / VU1 work and the uploads as usual, no GS-model work for the UI's draws */
int ff12_uiskip;
int ff12_uin_pending(void);
void ff12_uin_flush(void);
void ff12_m30_check(void);
void hle_pack_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    ff12_nrec_point(3);
    ff12_m30_check();                              /* (--menu30: a new frame call? before anything of it goes out) */
    if (ff12_uin_pending()) ff12_uin_flush();      /* (--uinat: its queued items go first, in DMA order) */
    if (ff12_speedb_live) ff12_speedb_update(1);   /* (--gamespeed / --catchup: the game thread, every DMA start) */
    ICW(ff12_ic_pg, ff12_ic_n_pg, pack_gfx(ch, tag, data, n));   /* (host FF12_ICOUNT: the DMA model's calls here) */
}
static int di = -1;                                /* --dmaimg's mode (pack_gfx) */
static int prec_raw;                               /* (--prec: a piece ff12_prec hands on: not back to it) */
void ff12_pack_gfx_raw(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    prec_raw = 1;
    pack_gfx(ch, tag, data, n);
    prec_raw = 0;
}
static uint64_t di_next_log;
static void pack_gfx(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n)
{
#ifndef HLE_VITA
    {   /* host FF12_G9CEN=f0:f1 (lane G9 census): hle_pack_gfx calls by producer between frames f0 and f1 - tags (by
           DMA id), data pieces (inline / REF), bytes, by the tag's VIF code (DIRECT / UNPACK / other); G9CEN lines */
        static long long f0 = -2, f1; static uint64_t nt[16][8], nd[16][2], bd[16][2][3], nk[16]; static uint32_t cmd;
        if (f0 == -2) { const char *e = getenv("FF12_G9CEN"); f0 = e ? atoll(e) : -1; f1 = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 0; }
        if (f0 >= 0 && ch == 1 && (long long)hle_frame >= f0 && (long long)hle_frame < f1) {
            const unsigned p = ff12_prod_g & 15;
            if (tag) {
                uint32_t w2, w3; memcpy(&w2, tag + 8, 4); memcpy(&w3, tag + 12, 4);
                cmd = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu;
                nt[p][(tag[3] >> 4) & 7u]++;
            } else {
                const int r = hle_pack_gfx_ref != 0, k = cmd == 0x50 || cmd == 0x51 ? 0 : cmd >= 0x60 ? 1 : 2;
                nd[p][r]++; bd[p][r][k] += 16ull * n;
            }
        }
        if (f0 >= 0 && (long long)hle_frame >= f1 && !nk[15]) {
            nk[15] = 1;
            static const char *nm[] = FF12_PROD_NAMES;
            const double vb = (double)(f1 - f0);
            for (int p = 0; p < 11; p++) {
                uint64_t t = 0; for (int i = 0; i < 8; i++) t += nt[p][i];
                if (!t && !nd[p][0] && !nd[p][1]) continue;
                LOG("G9CEN %s per vb: tags %.1f (refe %.1f cnt %.1f next %.1f ref %.1f refs %.1f call %.1f ret %.1f end %.1f), "
                    "data inline %.1f (%.1f KB: direct %.1f unpack %.1f other %.1f), ref %.1f (%.1f KB: direct %.1f unpack %.1f other %.1f)\n",
                    nm[p], t / vb, nt[p][0] / vb, nt[p][1] / vb, nt[p][2] / vb, nt[p][3] / vb, nt[p][4] / vb, nt[p][5] / vb, nt[p][6] / vb, nt[p][7] / vb,
                    nd[p][0] / vb, (bd[p][0][0] + bd[p][0][1] + bd[p][0][2]) / 1024.0 / vb, bd[p][0][0] / 1024.0 / vb, bd[p][0][1] / 1024.0 / vb, bd[p][0][2] / 1024.0 / vb,
                    nd[p][1] / vb, (bd[p][1][0] + bd[p][1][1] + bd[p][1][2]) / 1024.0 / vb, bd[p][1][0] / 1024.0 / vb, bd[p][1][1] / 1024.0 / vb, bd[p][1][2] / 1024.0 / vb);
            }
        }
    }
#endif
    { extern int ff12_prec_in, ff12_pftime; extern uint64_t ff12_pf_pieces[3]; if (__builtin_expect(ff12_pftime && ff12_prec_in && ch == 1, 0)) { if (tag) ff12_pf_pieces[0]++; else { ff12_pf_pieces[1]++; ff12_pf_pieces[2] += 16ull * n; } } }
    { extern int ff12_prec_in, ff12_btldrop; if (__builtin_expect(ff12_btldrop >= 2, 0) && ff12_prec_in && ch == 1) return; }   /* (--btldrop 2, b19 8678f37: the whole flush incl. the sprites dropped before the --prec take) */
    { extern int ff12_prec_in; if (__builtin_expect(ff12_prec_in, 0) && ch == 1 && !prec_raw) { int ff12_prec_gfx(const uint8_t *, const uint8_t *, uint32_t);
      if (ff12_prec_gfx(tag, data, n)) return; } }   /* (--prec, ff12_prec.c: the particle flush's sprite packets) */
    { extern int ff12_prec_in, ff12_btldrop; if (__builtin_expect(ff12_btldrop, 0) && ff12_prec_in && ch == 1) return; }   /* (--btldrop 1, lane B16V DEBUG bound) */
    if (ff12_uiskip == 2 && ch == 1 && ff12_prod_g == PR_UI) return;   /* (--uiskip 2) */
#ifndef HLE_VITA
    { extern int ff12_prec_in; void ff12_pref_handon(const uint8_t *, uint32_t);
      if (ff12_prec_in && ch == 1 && !tag && hle_pack_gfx_ref) ff12_pref_handon(data, 16u * n); }   /* (host FF12_PREFCEN, ff12_pref.c) */
#endif
    if (ff12_pinkfb) ff12_pink_pend = 0;           /* (--pinkfb: a mark is for this transfer alone) */
    if (di < 0) di = ff12_dmaimg_on();
    if (di && ch == 1 && tag) {                    /* (--dmaimg: the tag's VIF code, the last one if not a NOP) */
        uint32_t w2, w3, cv;
        memcpy(&w2, tag + 8, 4); memcpy(&w3, tag + 12, 4);
        cv = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu;
        ff12_di_tagdirect = cv == 0x50 || cv == 0x51;
    }
    if (ff12_cchar3b_pend) {                       /* (--cchar3b: a compacted chunk's marker; its record's put) */
        int took;
        EEP_SUB(EEP_S_GFXQ);
        took = ff12_cchar3b_gfx(ch, tag, data, n);
        EEP_SUB_END();
        if (took) return;
    }
    if (ch == 1 && cenv_live > 0) {                /* (--cenv: a plain env mesh's REF) */
        int took;
        EEP_SUB(EEP_S_CENV);
        ICW(ff12_ic_cenv, ff12_ic_n_cenv, took = ff12_cenv_gfx(ch, tag, data, n));   /* (host FF12_ICOUNT) */
        EEP_SUB_END();
        if (took) return;
    }
    if (ch == 1 && ff12_cchar3_depth > 0) {        /* (--cchar3: the character builder's static REF data) */
        int took;
        EEP_SUB(EEP_S_CACHE);
        took = ff12_cchar3_gfx(tag, data, n);
        EEP_SUB_END();
        if (took) return;
    }
    if (ch == 1 && ff12_uicache_depth > 0) {       /* (--uicache: the UI stage's / effects' / env draw's IMAGE data) */
        int took;
        EEP_SUB(EEP_S_CACHE);
        took = ff12_uicache_gfx(tag, data, n);
        EEP_SUB_END();
        if (took) return;
    }
#ifndef HLE_VITA
    if (ch == 1) { void ff12_texsrc_gfx(const uint8_t *, const uint8_t *, uint32_t); ff12_texsrc_gfx(tag, data, n); }   /* (host FF12_TEXSRC) */
#endif
#ifndef HLE_VITA
    {   /* host FF12_C4_GFXSTAT=<frames> (crowd4): the data the Vita copies into the VIF1 ring, by producer and the tag's VIF code */
        static int on = -1; static uint64_t f0, by[16][3], tags; static uint32_t cmd;
        if (on < 0) { const char *e = getenv("FF12_C4_GFXSTAT"); on = e ? atoi(e) : 0; f0 = hle_frame; }
        if (on && ch == 1) {
            if (tag) { uint32_t w2, w3; memcpy(&w2, tag + 8, 4); memcpy(&w3, tag + 12, 4); cmd = ((w3 >> 24) & 0x7Fu) ? (w3 >> 24) & 0x7Fu : (w2 >> 24) & 0x7Fu; tags++; }
            else by[ff12_prod_g & 15][cmd == 0x50 || cmd == 0x51 ? 0 : cmd >= 0x60 ? 1 : 2] += 16ull * n;
            if (hle_frame - f0 >= (uint64_t)on) {
                static const char *nm[] = FF12_PROD_NAMES;
                char s[800]; int m = 0;
                for (int k = 0; k < 11; k++) if (by[k][0] + by[k][1] + by[k][2]) m += snprintf(s + m, sizeof s - m, " %s %.0f/%.0f/%.0f", nm[k], by[k][0] / 1024.0 / (hle_frame - f0) * 2, by[k][1] / 1024.0 / (hle_frame - f0) * 2, by[k][2] / 1024.0 / (hle_frame - f0) * 2);
                LOG("C4GFX f%llu: KB a present (2 vblanks) by producer, DIRECT/UNPACK/other:%s; tags %.0f\n", (unsigned long long)hle_frame, s, tags * 2.0 / (hle_frame - f0));
                memset(by, 0, sizeof by); tags = 0; f0 = hle_frame;
            }
        }
    }
#endif
#ifndef HLE_VITA
    if (ch == 1 && ff12_prod_g == PR_UI) { void ff12_hudc_stat_gfx(const uint8_t *, const uint8_t *, uint32_t, int); ff12_hudc_stat_gfx(tag, data, n, hle_pack_gfx_ref); }
#endif
    if (ff12_pinkfb) ff12_pink_this = (uint8_t)ff12_pink_xfer(ch, tag);   /* (--pinkfb: this transfer is in a marked chain) */
    extern int ff12_upallnd;                       /* (--upallnd, batch 3 H5: REF data of any VIF code by reference) */
    extern int ff12_pref, ff12_prec_in;
    extern int ff12_g9;                            /* (lane G9 --g9 bit 0, G9a: the "other" producer's REF data of any VIF code, 64
                                                      bytes or more, by reference too - g9's particle / effect vertex REFs, ~140 KB a
                                                      vblank copied otherwise; the --dmaimg rules keep the reads before any write) */
    int di_ok = di && ch == 1 && !tag && hle_pack_gfx_ref &&
                (((ff12_di_tagdirect || ff12_upallnd > 0) && 16u * n >= (uint32_t)ff12_dmaimg_min) ||
                 ((ff12_g9 & 1) && ff12_prod_g == PR_NONE && n >= 4u) ||
                 ((ff12_pref & 1) && ff12_prec_in && !((ff12_pref & 2) && ff12_di_tagdirect))) &&   /* (--pref, ff12_pref.c) */
                data >= hle_ram && (size_t)(data - hle_ram) + 16u * (size_t)n <= hle_ram_end;   /* (--dmaimg) */
    if (di && hle_frame >= di_next_log) { di_next_log = hle_frame + 600; ff12_di_log(); }
    if (ch != 0 && ff12_gfxq_on && ff12_gfxq_put) {
        int put;
        EEP_SUB(EEP_S_GFXQ);
        ff12_di_cur = di_ok;
        put = ff12_gfxq_put(ch, tag, data, n);
        ff12_di_cur = 0;
        EEP_SUB_END();
        if (put) return;
    }
#ifndef HLE_VITA
    if (di_ok) ff12_di_host_put(data, 16u * n);    /* (--dmaimg: the host checker) */
#endif
    EEP_SUB(EEP_S_NOTE);
    uint32_t ser = 0;                              /* --vif1fast: the chunk's content */
    if (ch != 0 && !tag) ICW(ff12_ic_note, ff12_ic_n_note, ser = ff12_chunk_note(data, data, 16 * n));
    if (ser) ff12_chunk_cur(ser, data, 16 * n);
    ff12_eep_sub = EEP_S_GFXDO;
    if (ch != 0 && !tag && hle_pack_gfx_ref && ff12_texgen_on()) ff12_tg_rseq = ff12_tg_now();   /* (--texgen: REF'd, read now) */
    if (ff12_pinkfb && ch == 1) ff12_pink_set_v(ff12_pink_this);
    if (ch != 0) ICW(ff12_ic_all, ff12_ic_n_all, ff12_gfx_do(ch, tag, data, n, hle_frame));   /* (host FF12_ICOUNT) */
    else ICW(ff12_ic_vif0, ff12_ic_n_vif0, ff12_gfx_do(ch, tag, data, n, hle_frame));   /* (VIF0: the game's thread) */
    ff12_tg_rseq = 0;
    if (ser) ff12_chunk_cur(0, NULL, 0);
    if (ff12_pinkfb && ch == 1) ff12_pink_set_v(0);
    EEP_SUB_END();
}

/* once per vblank with graphics, before its first transfer (prev: the vblank before): stats and debug views. On the
   GS side of the graphics threads (--gsthread 2), else where the transfers are done */
#ifndef HLE_VITA
/* (ovh, host) FF12_GCOV_AT=f0:f1,f2:f3,...: gcov line counts of the --coverage units per window [f0, f1): counters reset
   at f0, written at f1 (old .gcda removed first: gcov merges) and copied to $FF12_GCOV_DIR/f<f0>/ */
void __gcov_dump(void) __attribute__((weak));
void __gcov_reset(void) __attribute__((weak));
static void ovh_gcov(uint64_t frame)
{
    static int n = -1;
    static long long w[32];
    static uint8_t done[32];
    if (n < 0) {
        n = 0;
        const char *e = getenv("FF12_GCOV_AT");
        while (e && *e && n < 32) { w[n++] = strtoll(e, (char **)&e, 10); if (*e == ':' || *e == ',') e++; }
        if (n) LOG("OVH gcov: %d window bounds%s\n", n, __gcov_dump ? "" : " (no gcov in this build)");
    }
    if (!__gcov_dump) return;
    for (int i = 0; i + 1 < n; i += 2) {
        if (!done[i] && (long long)frame >= w[i]) { done[i] = 1; __gcov_reset(); LOG("OVH gcov: reset at f%lld\n", w[i]); }
        if (!done[i + 1] && (long long)frame >= w[i + 1]) {
            done[i + 1] = 1;
            const char *d = getenv("FF12_GCOV_DIR"), *o = getenv("FF12_GCOV_OBJ");
            char cmd[1024];
            snprintf(cmd, sizeof cmd, "rm -f %s/*.gcda", o ? o : "obj/gen");
            if (system(cmd)) {}
            __gcov_dump();
            snprintf(cmd, sizeof cmd, "mkdir -p %s/f%lld && cp %s/*.gcda %s/f%lld/", d ? d : ".", w[i], o ? o : "obj/gen",
                     d ? d : ".", w[i]);
            if (system(cmd)) {}
            __gcov_reset();
            LOG("OVH gcov: window f%lld-%lld written\n", w[i], w[i + 1]);
        }
    }
}
#endif
void ff12_frame_block(uint64_t prev, uint64_t frame)
{
#ifndef HLE_VITA
    ovh_gcov(frame);
    {   /* host: FF12_SIM_GS_MS=N - every vblank with graphics costs N ms more on the GS side (a slow device's
           GS-bound frames; with --paced: the pacing simulation of --rtclock / --catchup) */
        static int ms = -1;
        if (ms < 0) { const char *e = getenv("FF12_SIM_GS_MS"); ms = e ? atoi(e) : 0; if (ms) LOG("SIM: FF12_SIM_GS_MS=%d\n", ms); }
        if (ms > 0) { struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L}; nanosleep(&ts, NULL); }
    }
#endif
    GS_UI_SETTLE();                                /* (--uinative: owed CLUT loads done before the vblank's work) */
#ifndef HLE_VITA
    {   /* host check FF12_M30GSH=f0:f1 (--m30gs): the GS state at each vblank in that window, after its settle */
        static long long h0 = -2, h1;
        if (h0 == -2) { const char *e = getenv("FF12_M30GSH"); h0 = e ? atoll(e) : -1; h1 = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 0; }
        if (h0 >= 0 && (long long)frame >= h0 && (long long)frame < h1) {
            extern uint64_t gs_m30_statehash(void); extern volatile int ff12_m30_gs;
            LOG("M30GSH f%llu gsdrop %d gs %016llx\n", (unsigned long long)frame, ff12_m30_gs, (unsigned long long)gs_m30_statehash());
        }
    }
#endif
    ff12_gs_ev++;                                  /* (B2: GS-side work) */
    { void ff12_gpu_mov_vblank(void); ff12_gpu_mov_vblank(); }   /* (--fmv: the movie picture's uploads) */
    { void ff12_shufhle_tick(void); ff12_shufhle_tick(); }   /* (--shufhle: its counters, host RAM hashes) */
    if (ff12_gsp_on) ff12_gsp_tick(frame);         /* (--gsprog: windows of the GS side's vblanks) */
    if (hle_frame % 50 == 0) ff12_intake_log();
    { void ff12_uinat_report(void); ff12_uinat_report(); }
#ifndef HLE_VITA
    {   /* host: FF12_GSPROF_AT=<f1>,<f2>,...: the GS-side zones' self times (the whole program) reported at those vblanks */
        static int n = -1, k;
        static long long at[16];
        if (n < 0) {
            n = 0;
            const char *e = getenv("FF12_GSPROF_AT");
            while (e && *e && n < 16) { at[n++] = atoll(e); e = strchr(e, ','); if (e) e++; }
            if (n) { ff12_gz_on = 1; ff12_gz_ic_init(); }
        }
        while (k < n && (long long)hle_frame >= at[k]) {
            LOG("GSPROF at f%llu (since the last)\n", (unsigned long long)hle_frame);
            ff12_gz_report();
            k++;
        }
    }
#endif
    if (ff12_gpu_on) ff12_gpu_stats();
    if (ff12_gpu_on) {   /* the frames whose displayed buffer is no render target (shown from memory, on the CPU) */
        extern int ff12_gpu_display_has_rt(uint64_t);
        static uint64_t nort, from = ~0ull;
        uint64_t pm = hle_mem_read(NULL, 0x12000000u, 8);
        uint64_t df = hle_mem_read(NULL, (pm & 2) ? 0x12000090u : 0x12000070u, 8);
        if (!ff12_gpu_display_has_rt(df)) { if (!nort++) from = hle_frame; }
        if (hle_frame % 600 == 0 && nort) {
            LOG("GPU display: %llu frames shown from memory since frame %llu (DISPFB %llx now)\n",
                (unsigned long long)nort, (unsigned long long)from, (unsigned long long)df);
            nort = 0;
        }
    }
    gs_frame_dump(prev);
#ifndef HLE_VITA
    {   /* (--autopilot, host: a look at the minimap of the picture shown now; the Vita looks at its present) */
        extern int ff12_ap_mode;
        void ff12_ap_present(uint64_t dispfb, int W, int H, uint64_t frame);
        if (ff12_ap_mode && ff12_gpu_on) {
            uint64_t pm = hle_mem_read(NULL, 0x12000000u, 8);
            uint32_t c2 = (pm & 2) ? 1 : 0;
            uint64_t df = hle_mem_read(NULL, c2 ? 0x12000090u : 0x12000070u, 8);
            uint64_t dp = hle_mem_read(NULL, c2 ? 0x120000A0u : 0x12000080u, 8);
            int W = (int)((df >> 9) & 63) * 64, H = 448;
            if (dp) {
                int dw = (int)((dp >> 32) & 4095) + 1, magh = (int)((dp >> 23) & 15) + 1, dh = (int)((dp >> 44) & 2047) + 1;
                W = dw / magh;
                H = dh > 600 ? dh / 2 : dh;
            }
            ff12_ap_present(df, W, H, hle_frame);
        }
    }
#endif
    {   /* debug: FF12_DISP_TRACE=<first>: per frame, the displayed buffer and its copyright row on the GPU */
        static long long dt = -2;
        if (dt == -2) { const char *e = getenv("FF12_DISP_TRACE"); dt = e ? atoll(e) : -1; }
        static uint8_t *rgb;                       /* (heap 2026-11-01: allocated here, was 672 KB static) */
        if (dt >= 0 && (long long)hle_frame >= dt && (long long)hle_frame < dt + 24 && ff12_gpu_on &&
            (rgb || (rgb = malloc(512 * 448 * 3)))) {
            uint64_t pm = hle_mem_read(NULL, 0x12000000u, 8);
            uint64_t d1 = hle_mem_read(NULL, 0x12000070u, 8), d2 = hle_mem_read(NULL, 0x12000090u, 8);
            long s1 = -1, s2 = -1;
            if (ff12_gpu_display_rgb(d1, rgb, 512, 448)) { s1 = 0; for (int y = 418; y < 428; y++) for (int x = 100; x < 400; x++) s1 += rgb[3 * (y * 512 + x)]; }
            if (ff12_gpu_display_rgb(d2, rgb, 512, 448)) { s2 = 0; for (int y = 418; y < 428; y++) for (int x = 100; x < 400; x++) s2 += rgb[3 * (y * 512 + x)]; }
            LOG("DISP frame %llu PMODE %llx DISPFB1 %llx (copyright %ld) DISPFB2 %llx (copyright %ld)\n",
                (unsigned long long)hle_frame, (unsigned long long)pm, (unsigned long long)d1, s1, (unsigned long long)d2, s2);
        }
    }
#ifndef HLE_VITA
    {   /* debug (host, flick): FF12_PRESENT_PPM=<dir>:<first>:<last> - the Vita's present path (ff12_gpu_display_rgb,
           display_rt) at each vblank with graphics, for the DISPFB of the vblank before (what the Vita's present at the
           odd vblank between showed: no transfers there) -> <dir>/present_<frame-1>.ppm */
        static int on = -1;
        static char pd[256];
        static long long p0, p1;
        static uint64_t prev_df;
        if (on < 0) { const char *e = getenv("FF12_PRESENT_PPM"); on = e && sscanf(e, "%255[^:]:%lld:%lld", pd, &p0, &p1) == 3; }
        uint64_t pm = hle_mem_read(NULL, 0x12000000u, 8);
        uint64_t df = hle_mem_read(NULL, (pm & 2) ? 0x12000090u : 0x12000070u, 8);
        if (on && ff12_gpu_on && prev_df && (long long)hle_frame >= p0 && (long long)hle_frame <= p1) {
            static uint8_t rgb[512 * 448 * 3];
            if (ff12_gpu_display_rgb(prev_df, rgb, 512, 448)) {
                char p[300];
                snprintf(p, sizeof p, "%s/present_%06llu.ppm", pd, (unsigned long long)hle_frame - 1);
                FILE *f = fopen(p, "wb");
                if (f) { fprintf(f, "P6\n512 448\n255\n"); fwrite(rgb, 3, sizeof rgb / 3, f); fclose(f); }
            }
        }
        prev_df = df;
    }
#endif
    static int lt = -1;                          /* test of the Vita's display path: FF12_LIVE_TEST=<dir> */
    static char ld[256];
    if (lt < 0) { const char *e = getenv("FF12_LIVE_TEST"); lt = e != NULL; if (e) snprintf(ld, sizeof ld, "%s", e); }
    if (lt && !(hle_frame & 1)) {
        const uint8_t *rgb;
        int w, h;
        int ok = hle_pack_display(&rgb, &w, &h);
        if (ok && hle_frame % 200 == 0) {
            char p[300];
            snprintf(p, sizeof p, "%s/live_%06llu.ppm", ld, (unsigned long long)hle_frame);
            FILE *f = fopen(p, "wb");
            if (f) { fprintf(f, "P6\n%d %d\n255\n", w, h); fwrite(rgb, 3, (size_t)w * h, f); fclose(f); }
        }
    }
}

/* debug (host): FF12_VIF1SPLIT=<first frame>:<frames>: the VIF1 work's time (the GS work it does here left out) by what
   started it - a DMA tag's two VIF codes (the Vita's "DMA tags") or a transfer's data ("VIF1 data") - and its MSCALs,
   logged at the window's end */
#include <time.h>
int ff12_split_on = -1;                            /* -1 not read, 0 off, 1 in the window, 2 done */
static long long split_from, split_n;
uint64_t ff12_split_gs_ns, ff12_split_mscal[2], ff12_split_unpack_qw[2];
static uint64_t split_ns[2], split_calls[2];
int ff12_split_src;                                /* 0 tag, 1 data: the call in progress */
uint64_t ff12_split_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static int split_check(void)
{
    if (ff12_split_on < 0) {
        const char *e = getenv("FF12_VIF1SPLIT");
        ff12_split_on = 0;
        if (e) { split_from = atoll(e); const char *c = strchr(e, ':'); split_n = c ? atoll(c + 1) : 500; ff12_split_on = 3; }
    }
    if (ff12_split_on == 0 || ff12_split_on == 2) return 0;
    if ((long long)hle_frame < split_from) { ff12_split_on = 3; return 0; }
    if ((long long)hle_frame >= split_from + split_n) {
        ff12_split_on = 2;
        double all = (double)(split_ns[0] + split_ns[1]);
        LOG("VIF1SPLIT frames %lld-%lld: DMA tags %.1f ms (%.1f%%, %llu calls, %llu MSCAL, %llu UNPACK qw), VIF1 data %.1f ms "
            "(%.1f%%, %llu calls, %llu MSCAL, %llu UNPACK qw); GS work left out %.1f ms\n", split_from, split_from + split_n,
            split_ns[0] / 1e6, all ? 100.0 * split_ns[0] / all : 0.0, (unsigned long long)split_calls[0],
            (unsigned long long)ff12_split_mscal[0], (unsigned long long)ff12_split_unpack_qw[0], split_ns[1] / 1e6,
            all ? 100.0 * split_ns[1] / all : 0.0, (unsigned long long)split_calls[1], (unsigned long long)ff12_split_mscal[1],
            (unsigned long long)ff12_split_unpack_qw[1], ff12_split_gs_ns / 1e6);
        return 0;
    }
    ff12_split_on = 1;
    return 1;
}
#define SPLIT_T0(k) int sp_on = ff12_split_on != 0 && ff12_split_on != 2 && split_check(); uint64_t sp_t = 0, sp_gs = 0; \
    if (sp_on) { ff12_split_src = (k); sp_t = ff12_split_now(); sp_gs = ff12_split_gs_ns; }
#define SPLIT_T1(k) if (sp_on) { split_ns[k] += ff12_split_now() - sp_t - (ff12_split_gs_ns - sp_gs); \
    split_calls[k]++; }

/* the VIF1 side's vblank: the first transfer (or --cenv record) of a vblank first runs its block */
static uint64_t last_frame;
static void vif_vblank(uint64_t frame)
{
    V1P_SCOPE(V1P_FRAME);
    uint64_t prev = last_frame;
    last_frame = frame;
    if (ff12_b2_live) ff12_b2_sync();              /* --b2: the queued batch before the vblank block */
    if (ff12_cenv_mode()) ff12_cenv_stats();
    if (ff12_cchar_mode()) ff12_cchar_stats();
    ff12_ncobj_stats();
    { void ff12_nchar_stats(void); ff12_nchar_stats(); }
    { void ff12_nanim_stats(void); ff12_nanim_stats(); }
    { void ff12_nhalf_stats(void); ff12_nhalf_stats(); }
    { void ff12_nfam_stats(void); ff12_nfam_stats(); }
    { void ff12_nfast_stats(void); ff12_nfast_stats(); }
    { void ff12_c2_stats(void); ff12_c2_stats(); }
    ff12_cchar3_stats();
#ifndef HLE_VITA
    {   /* --loudfb on the host: the fallback counters every 60 vblanks (the Vita: the core's status block, each second) */
        static uint64_t next_fb;
        if (frame >= next_fb && ff12_loudfb) { next_fb = frame + 60; ff12_fb_tick(); }
    }
#endif
    if (ff12_gs_fwd) ff12_to_frame(prev, frame);
    else if (ff12_gsp_on) {                        /* (--gsprog on the host: the vblank block's own row) */
        ff12_gsp_switch(GSP_FRAME);
        ICW(ff12_ic_gs, ff12_ic_n_gs, ff12_frame_block(prev, frame));
        ff12_gsp_switch(GSP_OUT);
    } else ICW(ff12_ic_gs, ff12_ic_n_gs, ff12_frame_block(prev, frame));
}
/* --cchar3b's record (ff12_cchar3b.c): what ff12_gfx_do does first for VIF1 data of this vblank */
FF12_HOT void ff12_gfx_vblank(uint64_t frame)
{
    if (ff12_v1p_nwin) {
        ff12_v1p_frame = frame;
        if (!ff12_v1p_depth()) ff12_v1p_tick(frame);
    }
    if (!gs_mem) gs_init();
    if (frame != last_frame) vif_vblank(frame);
}
int ff12_nrec_vif(const void *rec, uint32_t nb, uint64_t frame);   /* (lane NREC, ff12_nchar.c) */
FF12_HOT void ff12_cenv_do(const void *rec, uint32_t nb, uint64_t frame)
{
    if (nb == 16 && *(const uint32_t *)rec == 75u && ff12_nrec_vif(rec, nb, frame)) return;   /* (--nrec: a deferred record's place) */
    if (ff12_cchar3_rec(rec, nb, frame)) return;   /* (--cchar3: the builder's stored REF data) */
    if (!gs_mem) gs_init();
    if (frame != last_frame) vif_vblank(frame);
    if (ff12_ncobj_rec(rec, nb, frame)) return;   /* (--nchar 3: a character object's draw record) */
    ff12_vif1_cenv((const CenvRec *)rec);
}

void ff12_vif_frame_chk(uint64_t frame) { if (!gs_mem) gs_init(); if (frame != last_frame) vif_vblank(frame); }   /* (--uinat's records) */
/* one transfer's data (frame: the vblank it was sent in) */
FF12_HOT void ff12_gfx_do(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n, uint64_t frame)
{
    int vif0_aside = ch == 0 && ff12_gfxq_on;      /* VIF0 on the game's thread: none of the graphics thread's state */
    if (ff12_v1p_nwin && ch != 0) {                /* --vif1prof: the frame seen (Vita: vif_main ticks between records) */
        ff12_v1p_frame = frame;
        if (!ff12_v1p_depth()) ff12_v1p_tick(frame);
    }
    int v1p_rec __attribute__((cleanup(ff12_v1p_end))) = ff12_v1p_act && ch != 0 && !ff12_v1p_depth() ? ff12_v1p_enter(V1P_REC) : -1;   /* (host; Vita: vif_main has it open) */
    int v1p_gd __attribute__((cleanup(ff12_v1p_end))) = ff12_v1p_act && ch != 0 ? ff12_v1p_enter(V1P_GFXDO) : -1;   /* (its own part) */
    if (!gs_mem && !vif0_aside) gs_init();
    if (frame != last_frame && !vif0_aside) vif_vblank(frame);
    if (ff12_uiskip == 3 && ch == 1 && FF12_PROD_V == PR_UI) return;   /* (--uiskip 3: the VIF1 side drops the UI's pieces) */
    if (ch == 1) {                                   /* VIF1: the TTE tag's upper half is two VIF codes */
        if (tag) {
            SPLIT_T0(0); ff12_vif1_data(tag + 8, 2); SPLIT_T1(0);
            if (!ff12_vc_hooks || ff12_cenv_chkw) ff12_cenv_chk_gfx(tag, 0);   /* (--vif1cut 32: only when it acts) */
            ff12_cchar_tag(tag);
        }
        else {
            static int seq_env = -1;                 /* (--vif1cut 32: no call while FF12_SEQTRACE is not set) */
            if (seq_env < 0) seq_env = getenv("FF12_SEQTRACE") != NULL;
            if ((!ff12_vc_hooks || seq_env) && ff12_seq())   /* debug: where the camera-matrix UNPACK (V4-32 x4 -> 0x3c) comes from */
                for (uint32_t k = 0; k + 1 < 4 * n; k++)
                    if (((const uint32_t *)data)[k] == 0x6c04003cu) {
                        const uint8_t *p = data + 4 * k;
                        int in_ram = p >= hle_ram && p < hle_ram + HLE_RAM_SIZE;
                        int in_spr = p >= hle_spr && p < hle_spr + 0x4000;
                        LOG("SEQ   cam-matrix UNPACK in a VIF1 DMA chunk at %s %08x, data %08x %08x\n",
                            in_ram ? "RAM" : in_spr ? "SPR" : "host", in_ram ? (unsigned)(p - hle_ram) : in_spr ?
                            (unsigned)(p - hle_spr) : 0u, ((const uint32_t *)data)[k + 1], ((const uint32_t *)data)[k + 2]);
                        for (uint32_t o = 0; o + 8 <= 0x4000; o += 4)     /* the packet may still be in the scratchpad */
                            if (!memcmp(hle_spr + o, p, 8))
                                LOG("SEQ   ... same words in the scratchpad at %04x\n", o);
                        extern uint8_t *rt_vu0_mem;
                        const uint32_t *v = (const uint32_t *)rt_vu0_mem;
                        LOG("SEQ   VU0 mem q0-1: %08x %08x %08x %08x | %08x %08x %08x %08x; q2 %08x, q3 %08x\n", v[0], v[1], v[2],
                            v[3], v[4], v[5], v[6], v[7], v[8], v[12]);
                        static int scanned;
                        if (!scanned++)
                            for (uint32_t a = 0; a + 64 <= HLE_RAM_SIZE; a += 16)
                                if (!memcmp(hle_ram + a, rt_vu0_mem, 64)) LOG("SEQ   sine table copy in EE RAM at %08x\n", a);
                    }
            SPLIT_T0(1);
            ff12_cchar_data_pre_g(ff12_vc_hooks, data, n);   /* (--cchar: a chunk's REF noted) */
            ff12_vif1_data(data, 4 * n);
            ff12_cchar_data_post_g(ff12_vc_hooks);
            SPLIT_T1(1);
            if (!ff12_vc_hooks || ff12_cenv_chkw) ff12_cenv_chk_gfx(NULL, n);   /* (--cenv 2: the checked mesh's end) */
        }
    } else if (ch == 0) {                            /* VIF0: VU0 micro-program overlays and data (FF12_VIF0=0: dropped) */
        static int on = -1;
        if (on < 0) { const char *e = getenv("FF12_VIF0"); on = !(e && !strcmp(e, "0")); }
        extern void ff12_vif0_data(const uint8_t *p, uint32_t nwords);
        if (on) {
            if (tag) ff12_vif0_data(tag + 8, 2);
            else ff12_vif0_data(data, 4 * n);
        }
    } else if (ch == 2 && !tag) {
        if (ff12_seq()) LOG("SEQ GIF DMA %u qw\n", n);
        ff12_gif3_src = data + ff12_gfx_src_delta;
        ff12_to_gif(3, data, n);
        ff12_gif3_src = NULL;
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

/* --shadows 0 (default 1; host also FF12_SHADOWS=0): the character shadows off, for an A/B of what they cost.
   00380710 renders the light masks of the frame (up to 32 lights, 100-byte entries at 005808a0: per light the 64 x 64
   mask - the casters' silhouettes, 1fe, the channel shuffle's 64 local copies); with 0 it returns at once (it returns
   nothing its callers read), so none of that work is built, sent or drawn. The projection that reads the masks
   (f66ab@0x6e8, ff12_native6e8.c) is skipped on the VIF1 side as well, so no stale mask is drawn. A line every 600
   skipped frames (and the first) counts both. */
int ff12_shadows = 1;
uint64_t ff12_shadow_skip_proj;                    /* projection calls skipped (ff12_native6e8.c) */
static int shadows_on(void)
{
    static int env = -2;
    if (env == -2) { const char *e = getenv("FF12_SHADOWS"); env = e ? atoi(e) : -1; }
    return env >= 0 ? env != 0 : ff12_shadows != 0;
}
int ff12_shadows_off(void) { return !shadows_on(); }
void fn_00380710__guest(R5900Ctx *c);
static void c3gt_begin(void);                      /* (--c3gt, below) */
HLE_FN(ff12_shadow_masks)
{
    PROD_SCOPE(PR_LMASK);                          /* (census2: the producer for the profilers, ff12_prod.h) */
    if (shadows_on()) c3gt_begin();
#ifndef HLE_VITA
    if (shadows_on() && !getenv("FF12_COBS")) {    /* (host FF12_ICOUNT: the call's instructions, ff12_shufhle.c) */
        void ff12_shufhle_masks(R5900Ctx *c, void (*guest)(R5900Ctx *));
        ff12_shufhle_masks(c, GUEST_FN(ff12_shadow_masks));
        return;
    }
#endif
    if (shadows_on()) { FF12_COBS_GUEST(ff12_shadow_masks, COBS_SHADOW); return; }   /* (host FF12_COBS: observed) */
    static uint64_t n;
    if (n++ % 600 == 0)
        LOG("SHADOWS off (--shadows 0): light-mask passes skipped %llu, projection calls skipped %llu (frame %llu)\n",
            (unsigned long long)n, (unsigned long long)ff12_shadow_skip_proj, (unsigned long long)hle_frame);
}

/* option C, stage C0 (ENGINE_MAP §9, RENDERER_C.md): the render builders option C will take over, hooked as pure
   pass-throughs (HLE_FN -> GUEST_FN: no back-edge, no state, no virtual time added). On the host FF12_COBS
   (ff12_cobs.h, src/host/ff12_cobs.c) observes them: builder frames with serials, their inputs, the VIF1 side's
   UNPACK / MSCAL / PATH1 / native draw events attributed to them; on the Vita they only call the original. A
   replacement (C2 on) will test its switch here and fall back to the original for whatever it does not take. */
/* 002694f8 map object +0xf8: env draw (obj, pass); --cenv (ff12_cenv.h): its plain meshes' REFs taken while it runs */
void GUEST_FN(ff12_c_envdraw)(R5900Ctx *c);
HLE_FN(ff12_c_envdraw)
{
    PROD_SCOPE(ARG(1) ? PR_ENV1 : PR_ENV0);        /* (census2: ff12_prod.h) */
    static int nenv_live = -1;                     /* --nenv (ff12_nenv.h): the pass drawn natively from the map object */
    if (nenv_live < 0) nenv_live = ff12_nenv_mode();
    int nr = nenv_live == 1 ? ff12_nenv_draw(c, ARG(0), ARG(1)) : 0;
    if (nr == 1) return;
    if (nr == 3) {                                 /* (--hybord: the native parts and the original's runs in list order) */
        const uint32_t a0 = ARG(0), a1 = ARG(1);
        for (int k = 0, ns = ff12_nenv_nseg(); k < ns; k++) {
            if (!ff12_nenv_seg(k)) continue;
            c->r[4].d[0] = a0; c->r[5].d[0] = a1;  /* (the arguments again for each run) */
            if (cenv_live < 0) cenv_live = ff12_cenv_mode() > 0;
            if (cenv_live) ff12_cenv_enter(a0, a1);
            ff12_uicache_enter();
            FF12_COBS_GUEST(ff12_c_envdraw, COBS_ENVDRAW);
            ff12_uicache_leave();
            if (cenv_live) ff12_cenv_leave();
            ff12_nenv_restore();
        }
        return;
    }
    if (nenv_live == 2) ff12_nenv_draw(c, ARG(0), ARG(1));   /* (check: its record ahead of the original's draws) */
    extern uint64_t hle_stat_backedges;
    extern uint32_t hle_backedge_count;
    uint64_t vt0 = hle_vtime, be0 = hle_stat_backedges + hle_backedge_count;
    if (nenv_live == 2) ff12_nenv_before_guest();
    if (cenv_live < 0) cenv_live = ff12_cenv_mode() > 0;
    if (cenv_live) ff12_cenv_enter(ARG(0), ARG(1));
    ff12_uicache_enter();                          /* (--uicache: its uploads --cenvn leaves) */
    FF12_COBS_GUEST(ff12_c_envdraw, COBS_ENVDRAW);
    ff12_uicache_leave();
    if (cenv_live) ff12_cenv_leave();
    if (nenv_live == 2) ff12_nenv_after_guest(c, vt0, be0);
    if (nr == 2) ff12_nenv_restore();
}
/* 00325040 the UI stage (from fn_001808f0) and 002c9a80 an effect's draw: --uicache (ff12_cchar3.h) takes their REF'd IMAGE
   data while they run; pure pass-throughs otherwise */
void GUEST_FN(ff12_ui_stage)(R5900Ctx *c);
#ifndef HLE_VITA
void ff12_hudc_stat_stage(int end);
#else
#define ff12_hudc_stat_stage(e) ((void)0)
#endif
/* --uiskipm M (uinat 2026-11-15; debug census, default 0; parts of the 2D layer are missing): fn_00325040 run here as C
   (the UI frame counter, then its six calls) with the parts in M left out: 1 the font atlas fn_00241188, 2 the icons
   fn_0043bb48, 4 the UI textures fn_00329910(1), 8 the HUD / minimap fn_003dc8f0([0x004b7160]), 16 the 2D / menu module
   fn_00333310([0x004b72cc]), 32 the text queue fn_00241b08 (work/uinat/UINAT.md) */
int ff12_uiskipm;
int ff12_ui_part;                                  /* (host FF12_UINK) the part of the UI stage running: 1..6, 0 none */
#ifndef HLE_VITA
static uint64_t uink_k[8], uink_q[8], uink_up[8], uink_n;
static void uink_report(void)
{
    static const char *nm[8] = {"-", "font", "icons", "textures", "hud", "2d", "text", "?"};
    if (++uink_n % 100) return;
    char l[600]; int o = 0;
    for (int k = 1; k < 7; k++) o += snprintf(l + o, sizeof l - o, " %s %.1f kicks (%.1f uploads) %.0f qw;", nm[k],
                                              uink_k[k] / 100.0, uink_up[k] / 100.0, uink_q[k] / 100.0);
    LOG("UINK f%llu per UI stage:%s\n", (unsigned long long)hle_frame, l);
    memset(uink_k, 0, sizeof uink_k); memset(uink_q, 0, sizeof uink_q); memset(uink_up, 0, sizeof uink_up);
}
void ff12_uink_kick(int up, uint32_t qwc) { uink_k[ff12_ui_part & 7]++; uink_up[ff12_ui_part & 7] += (uint64_t)up; uink_q[ff12_ui_part & 7] += qwc; }
#endif
static void ui_stage_parts(R5900Ctx *c, int m)
{
    uint32_t n = (uint32_t)hle_mem_read(c, 0x004b7254u, 4);
    hle_mem_write(c, 0x004b7254u, 4, n + 2);
    ff12_ui_part = 1; { U5T(1); if (!(m & 1)) hle_call(c, 0x00241188u, 0); }
    ff12_ui_part = 2; { U5T(2); if (!(m & 2)) hle_call(c, 0x0043bb48u, 0); }
    ff12_ui_part = 3; { U5T(3); if (!(m & 4)) hle_call(c, 0x00329910u, 1, 1u); }
    ff12_ui_part = 4; { U5T(4); if (!(m & 8)) hle_call(c, 0x003dc8f0u, 1, (uint32_t)hle_mem_read(c, 0x004b7160u, 2)); }
    ff12_ui_part = 5; { U5T(5); if (!(m & 16)) hle_call(c, 0x00333310u, 1, (uint32_t)hle_mem_read(c, 0x004b72ccu, 4)); }
    ff12_ui_part = 6; { U5T(6); if (!(m & 32)) hle_call(c, 0x00241b08u, 0); }
    ff12_ui_part = 0;
#ifndef HLE_VITA
    uink_report();
#endif
}
void ff12_uin_flush(void);
HLE_FN(ff12_ui_stage) { if (ff12_uiskip == 1) return;
    U5T(U5T_STAGE);
#ifndef HLE_VITA
    { void ff12_hprof_start(void); ff12_hprof_start(); }   /* (host FF12_HPROF: started here too) */
#endif
    PROD_SCOPE(PR_UI); ff12_hudc_stat_stage(0); ff12_uicache_enter();
    if (ff12_uiskipm) ui_stage_parts(c, ff12_uiskipm); else GUEST_FN(ff12_ui_stage)(c);
    ff12_uin_flush();                              /* (--uinat: the stage's last items) */
    ff12_uicache_leave(); ff12_hudc_stat_stage(1); }
void GUEST_FN(ff12_fx_draw)(R5900Ctx *c);
HLE_FN(ff12_fx_draw) { PROD_SCOPE(PR_FX); ff12_uicache_enter(); GUEST_FN(ff12_fx_draw)(c); ff12_uicache_leave(); }
/* 0026a920: the map object's one-time set-up after a map load (fn_00266818 calls it when G+0x420 is set, then clears
   it); --cenv: every cached mesh is dropped (a new area's meshes can sit at the old ones' addresses and lengths) */
void GUEST_FN(ff12_c_mapsetup)(R5900Ctx *c);
extern void hle_vita_mem_log(const char *why) __attribute__((weak));   /* (the Vita core's; absent on the host) */
HLE_FN(ff12_c_mapsetup)
{
    uint32_t obj = ARG(0);
    GUEST_FN(ff12_c_mapsetup)(c);
    if (ff12_texgen_on()) ff12_tg_wrote_all();     /* (--texgen: a map load's own writers - the decompressor - are not
                                                      stamped: every key is compared once more after it) */
    if (hle_vita_mem_log) {                        /* Vita: the system's free memory at every map load (VITA mem:) */
        char why[64];
        snprintf(why, sizeof why, "map load f%llu (object %08x)", (unsigned long long)hle_frame, (unsigned)obj);
        hle_vita_mem_log(why);
    }
    if (cenv_live < 0) cenv_live = ff12_cenv_mode() > 0;
    if (cenv_live) ff12_cenv_mapload(obj);
    ff12_cchar3_mapload();
    { void ff12_ncobj_mapload(void); ff12_ncobj_mapload(); }
    { void ff12_pstate_mapload(void); ff12_pstate_mapload(); }   /* (lane PSTATE) */
}
/* 00267ad8 map object +0xfc: env cull (obj); --ncull (ff12_ncull.c): native, or checked against the original */
void GUEST_FN(ff12_c_envcull)(R5900Ctx *c);
HLE_FN(ff12_c_envcull)
{
    PROD_SCOPE(PR_ENVCULL);                        /* (census2: ff12_prod.h) */
    { void ff12_pstate_tick(R5900Ctx *); ff12_pstate_tick(c); }   /* (lane PSTATE: pseudo save states, ff12_pstate.c) */
    extern int ff12_ncull_on;
    int ff12_ncull(R5900Ctx *c, void (*guest)(R5900Ctx *));
    if (ff12_ncull_on && ff12_ncull(c, GUEST_FN(ff12_c_envcull))) return;
    FF12_COBS_GUEST(ff12_c_envcull, COBS_ENVCULL);
}
void GUEST_FN(ff12_c_charpass)(R5900Ctx *c);       /* 001a3d50 character pass (ctx) */
HLE_FN(ff12_c_charpass) { PROD_SCOPE(PR_CPASS); FF12_COBS_GUEST(ff12_c_charpass, COBS_CHARPASS); ff12_nrec_point(2); }
/* 001a01d0 one render object (obj, a1, pass); --cchar3b: its kicks (the builder's and the one after it) compacted */
void GUEST_FN(ff12_c_charobj)(R5900Ctx *c);
int ff12_ncharx(void);
extern int ff12_nchar_depth, ff12_ncharx_opt;
HLE_FN(ff12_c_charobj)
{
    PROD_SCOPE(ff12_prod_g == PR_CASTER || ff12_prod_g == PR_LMASK ? PR_CASTER : PR_CHAR);   /* (census2) */
    if (ff12_ncharx() & 2) return;                 /* (--ncharx: measurement) */
    ff12_nchar_depth++;
    ff12_cchar3b_depth++;
    FF12_COBS_GUEST(ff12_c_charobj, COBS_CHAROBJ);
    ff12_cchar3b_depth--;
    ff12_nchar_depth--;
    ff12_nrec_point(1);
}
/* 0019e198 the character builder (obj, obj2, root, rec, bones, t1, pass); --cchar3 (ff12_cchar3.h): its static REF data
   (mesh chunks, texture images inside the objects' model containers) kept by the VIF1 side while it runs */
void GUEST_FN(ff12_c_charbuild)(R5900Ctx *c);
HLE_FN(ff12_c_charbuild)
{
    PROD_SCOPE(ff12_prod_g == PR_CASTER || ff12_prod_g == PR_LMASK ? PR_CASTER : PR_CHAR);   /* (census2) */
    { int x = ff12_ncharx(); if (x && (x & (ff12_nchar_depth > 0 ? 1 : 4))) return; }   /* (--ncharx: measurement) */
    { int ff12_nchar_build(R5900Ctx *, void (*)(R5900Ctx *)); extern int ff12_nchar_opt;
      static int nn = -1; if (nn < 0) { int ff12_nchar_mode(void); nn = ff12_nchar_mode(); }
      if (nn && ff12_nchar_build(c, GUEST_FN(ff12_c_charbuild))) return; }   /* (--nchar: the builder natively) */
    int on = ff12_cchar3_mode() > 0;
    if (on) ff12_cchar3_enter(ARG(0), ARG(1));
    ff12_cchar3b_depth++;                          /* (--cchar3b: also the shadow casters' calls, fn_0037f5f8) */
    FF12_COBS_GUEST(ff12_c_charbuild, COBS_CHARBUILD);
    ff12_cchar3b_depth--;
    if (on) ff12_cchar3_leave();
}
/* 0026c7b0 env texture bind (desc, variant, ctx, out, cache); --cenvn 1: inside the env draw, a (descriptor, variant)
   drawn natively has the packets the original appended to ctx's chain (its IMAGE uploads) noted from [ctx + 4]: they
   are dropped on their way to the VIF1 side (ff12_cenv_gfx), the chain itself unchanged */
void GUEST_FN(ff12_c_texbind)(R5900Ctx *c);
HLE_FN(ff12_c_texbind)
{
    uint32_t ctx = ARG(2), wp = 0;
    int cut = cenv_live > 0 && ff12_cenv_bind_begin(ARG(0), ARG(1), ctx, &wp);
#ifndef HLE_VITA
    uint32_t ts_w0 = ctx ? gw(ctx + 4) : 0, ts_ra = (uint32_t)c->r[31].d[0], ts_desc = ARG(0);
#endif
    FF12_COBS_GUEST(ff12_c_texbind, COBS_TEXBIND);
#ifndef HLE_VITA
    if (ctx) { void ff12_texsrc_bind(uint32_t, uint32_t, uint32_t, uint32_t); ff12_texsrc_bind(ts_w0, gw(ctx + 4), ts_ra, ts_desc); }   /* (host FF12_TEXSRC) */
#endif
    if (cut) ff12_cenv_bind_end(ctx, wp);
}
/* 0025d518 packet kick (every builder's chunk); --shufhle (ff12_shufhle.c): a light mask's shuffle-sweep kick made
   natively */
int ff12_shufhle_on(void);
int ff12_shufhle_kick(R5900Ctx *c, void (*guest)(R5900Ctx *));
void ff12_shufhle_orig(R5900Ctx *c, void (*guest)(R5900Ctx *));
void GUEST_FN(ff12_c_kick)(R5900Ctx *c);
/* (hudc) the chunk the kick would send: only GS image uploads (DMA cnt / ref tags whose VIF codes are NOP / FLUSH /
   DIRECT / DIRECTHL, one ref at least) */
static int kick_chunk(R5900Ctx *c, uint32_t *start, uint32_t *qwc)
{
    const uint32_t S = 0x004a7ba0u;                /* fn_0025d518's double-buffer state: halves (start, end) at 0 / 16, index at 32 */
    uint32_t idx = (uint32_t)hle_mem_read(c, S + 32, 4);
    uint32_t b = S + (idx << 4);
    *start = (uint32_t)hle_mem_read(c, b, 4);
    *qwc = ((uint32_t)hle_mem_read(c, b + 4, 4) - *start) >> 4;
    return (int)idx;
}
static int kick_is_upload(R5900Ctx *c, uint32_t start, uint32_t qwc)
{
    int refs = 0;
    for (uint32_t q = 0; q < qwc;) {
        uint32_t w0 = (uint32_t)hle_mem_read(c, start + 16 * q, 4), w2 = (uint32_t)hle_mem_read(c, start + 16 * q + 8, 4),
                 w3 = (uint32_t)hle_mem_read(c, start + 16 * q + 12, 4);
        uint32_t id = (w0 >> 28) & 7, n = w0 & 0xFFFFu;
        for (int k = 0; k < 2; k++) {
            uint32_t v = ((k ? w3 : w2) >> 24) & 0x7Fu;
            if (v != 0x00 && v != 0x11 && v != 0x50 && v != 0x51) return 0;
        }
        if (id == 1) q += 1 + n;
        else if (id == 3) { if (((w3 >> 24) & 0x7Fu) != 0x51) return 0; refs++; q += 1; }
        else return 0;
    }
    return refs > 0;
}
extern int ff12_ui_part;
/* (--kickrec, H3) the UI stage's record makers in today's order: --uinat bit 6's CNT-only chunk, else --uiup bit 0's */
static int kickrec_ui(uint32_t st, uint32_t qwc)
{
    int ff12_uinat(void), ff12_uiup(void), ff12_uin_vifchunk(uint32_t, uint32_t), ff12_uin_refchunk(uint32_t, uint32_t);
    if ((ff12_uinat() & 64) && ff12_uin_vifchunk(st, qwc)) return 1;
    return (ff12_uiup() & 1) && ff12_uin_refchunk(st, qwc);
}
HLE_FN(ff12_c_kick)
{
    U5T(U5T_KICK);
    EEP_SUBC(EEP_S_KICK);                          /* (lane NC: --eeprof stages of the kick) */
#ifndef HLE_VITA
    static int hk_on = -1; if (hk_on < 0) hk_on = getenv("FF12_HUDC_STAT") != NULL;
    if (ff12_prod_g == PR_UI && ff12_ui_part) { void ff12_uink_kick(int up, uint32_t qwc); uint32_t st, q; kick_chunk(c, &st, &q); ff12_uink_kick(q && kick_is_upload(c, st, q), q);
        static long long uf = -2, un; if (uf == -2) { const char *e = getenv("FF12_UIT"); uf = e ? atoll(e) : -1; un = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 1; }
        if (uf >= 0 && (long long)hle_frame >= uf && (long long)hle_frame < uf + un) {
            uint32_t sp = (uint32_t)c->r[29].d[0];
            { static int bt = -1; if (bt < 0) { const char *e = getenv("FF12_UITBT"); bt = e ? atoi(e) : 0; }
              if (bt > 0 && ff12_ui_part == 5) { bt--; void *fr[24]; int nf = backtrace(fr, 24); char **sy = backtrace_symbols(fr, nf);
                  char l[1500]; int o = 0; for (int k = 1; k < nf && o < 1400; k++) { const char *p0 = strchr(sy[k], '('), *p1 = p0 ? strchr(p0, '+') : NULL;
                      if (p0 && p1 && p1 > p0 + 1) o += snprintf(l + o, sizeof l - o, " %.*s", (int)(p1 - p0 - 1), p0 + 1); }
                  LOG("UIT BT qwc %u:%s\n", q, l); free(sy); } }
            LOG("UIT KICK p%d qwc %u ra %08x stack %08x %08x %08x %08x %08x %08x\n", ff12_ui_part, q, (uint32_t)c->r[31].d[0],
                (uint32_t)hle_mem_read(c, sp, 4), (uint32_t)hle_mem_read(c, sp + 16, 4), (uint32_t)hle_mem_read(c, sp + 32, 4),
                (uint32_t)hle_mem_read(c, sp + 48, 4), (uint32_t)hle_mem_read(c, sp + 64, 4), (uint32_t)hle_mem_read(c, sp + 120, 4));
        } }
    if (hk_on && ff12_prod_g == PR_UI) { void ff12_hudc_stat_kick2(uint64_t h, int up, uint32_t qwc); uint32_t st, q; kick_chunk(c, &st, &q); uint64_t h = 1469598103934665603ull; for (uint32_t k = 0; k < 4 * q; k++) h = (h ^ (uint32_t)hle_mem_read(c, st + 4 * k, 4)) * 1099511628211ull; ff12_hudc_stat_kick2(h, q && kick_is_upload(c, st, q), q); }
    if ((uint32_t)c->r[31].d[0] == 0x00329f48u) { void ff12_uiup_capkick(R5900Ctx *c, uint32_t st, uint32_t q); uint32_t st, q; kick_chunk(c, &st, &q); ff12_uiup_capkick(c, st, q); }   /* (host FF12_UIUP_CHECK) */
    if (ff12_prod_g == PR_UI) { void ff12_uiup_stat(R5900Ctx *c, uint32_t st, uint32_t q); uint32_t st, q; kick_chunk(c, &st, &q); if (q && kick_is_upload(c, st, q)) ff12_uiup_stat(c, st, q); }   /* (host FF12_UIUP_STAT) */
#endif
    if (ff12_prod_g == PR_UI) ff12_eep_sub = EEP_S_KICK_UI;
    if ((ff12_uiskip == 4 || ff12_uiskip == 5) && ff12_prod_g == PR_UI && hle_frame > 2000) {   /* (--uiskip 4: the UI's upload
        chunks not sent; 5 (uinat): none of its chunks - no DMA model, ring or VIF1 work, only the guest's own code) */
        uint32_t st, qwc; int idx = kick_chunk(c, &st, &qwc);
        if (qwc && (ff12_uiskip == 5 || kick_is_upload(c, st, qwc))) {   /* fn_0025d518 without its fn_00266b78: the halves swapped, the other reset */
            const uint32_t S = 0x004a7ba0u, o = S + ((1u - (uint32_t)idx) << 4);
            hle_mem_write(c, S + 32, 4, 1u - (uint32_t)idx);
            hle_mem_write(c, o + 4, 4, (uint32_t)hle_mem_read(c, o, 4));
            c->r[2].d[0] = (uint64_t)(int64_t)(int32_t)o;
            return;
        }
    }
    { int ff12_nchar_defer(R5900Ctx *c); if (ff12_nchar_depth > 0) { ff12_eep_sub = EEP_S_KICK_DEFER; if (ff12_nchar_defer(c)) return; } }   /* (--nchar 1) */
    ff12_eep_sub = ff12_prod_g == PR_UI ? EEP_S_KICK_UI : EEP_S_KICK;
    extern int ff12_kickrec;                       /* --kickrec 1 (batch 3 H3, ff12_shufhle.c): the record paths below with the
                                                      kick made natively (its safe points, registers and ring copy kept) */
    int ff12_kickrec_do(R5900Ctx *c, int (*rec)(uint32_t, uint32_t));
    if (ff12_prod_g == PR_UI && ff12_kickrec > 0) {
        static int m = -1, uu = -1; if (m < 0) { int ff12_uinat(void), ff12_uiup(void); m = ff12_uinat(); uu = ff12_uiup(); }
        if (((m & 64) || (uu & 1)) && ff12_kickrec_do(c, kickrec_ui)) return;
    } else if (ff12_prod_g == PR_UI) {             /* --uinat bit 6: a UI stage chunk of CNT tags (VIF codes inline) as a
                                                      record for the VIF1 side - fn_0025d518 without its kick */
        int ff12_uinat(void), ff12_uin_vifchunk(uint32_t start, uint32_t qwc);
        static int m = -1; if (m < 0) m = ff12_uinat();
        if (m & 64) {
            U5T(U5T_KVIF);
            uint32_t st, qwc; int idx = kick_chunk(c, &st, &qwc);
            if (qwc && ff12_uin_vifchunk(st, qwc)) {
                const uint32_t S = 0x004a7ba0u, o = S + ((1u - (uint32_t)idx) << 4);
                hle_mem_write(c, S + 32, 4, 1u - (uint32_t)idx);
                hle_mem_write(c, o + 4, 4, (uint32_t)hle_mem_read(c, o, 4));
                c->r[2].d[0] = (uint64_t)(int64_t)(int32_t)o;
                return;
            }
        }
        int ff12_uiup(void), ff12_uin_refchunk(uint32_t start, uint32_t qwc);   /* --uiup bit 0: a chunk with REF tags (the
                                                      image uploads) as records, not kicked (ff12_uinat.c) */
        static int uu = -1; if (uu < 0) uu = ff12_uiup();
        if (uu & 1) {
            U5T(U5T_KREF);
            uint32_t st, qwc; int idx = kick_chunk(c, &st, &qwc);
            if (qwc && ff12_uin_refchunk(st, qwc)) {
                const uint32_t S = 0x004a7ba0u, o = S + ((1u - (uint32_t)idx) << 4);
                hle_mem_write(c, S + 32, 4, 1u - (uint32_t)idx);
                hle_mem_write(c, o + 4, 4, (uint32_t)hle_mem_read(c, o, 4));
                c->r[2].d[0] = (uint64_t)(int64_t)(int32_t)o;
                return;
            }
        }
    }
    { int ff12_uikick_on(void), ff12_uikick_do(R5900Ctx *c); static int uk = -1; if (uk < 0) uk = ff12_uikick_on();
      if (uk && ff12_prod_g == PR_UI && ff12_uiskip != 4 && ff12_uikick_do(c)) return; }   /* (--uikick, ff12_shufhle.c) */
    static int on = -1, obs;                       /* (host FF12_COBS observes the kicks: the original then) */
    if (on < 0) {
#ifndef HLE_VITA
        obs = getenv("FF12_COBS") != NULL;
#endif
        on = ff12_shufhle_on() && !obs;
    }
    ff12_eep_sub = EEP_S_KICK_SHUF;
    if (on && ff12_shufhle_kick(c, GUEST_FN(ff12_c_kick))) return;
    ff12_eep_sub = EEP_S_KICK_UPALL;
    {   /* --upall (D9, ff12_uinat.c): another producer's chunk with REF tags as records to the VIF1 side, not kicked; refused
           while an hle_pack_gfx interceptor on the game thread could act on it */
        int ff12_upall(void), ff12_upall_wants(unsigned), ff12_upall_chunk(uint32_t, uint32_t), ff12_cenv_quiet(void);
        extern int ff12_nchar_capture;               /* (--nchar: the kickroom hook copies the chunk) */
        static int ua = -1; if (ua < 0) ua = ff12_upall();
#ifndef HLE_VITA
        { void ff12_upall_stat(uint32_t, uint32_t, unsigned); uint32_t st, q; kick_chunk(c, &st, &q); ff12_upall_stat(st, q, ff12_prod_g); }   /* (host FF12_UPALL_STAT) */
#endif
        if (ua && !obs && ff12_prod_g != PR_UI && ff12_upall_wants(ff12_prod_g) && !ff12_pinkfb && ff12_cchar3b_depth <= 0 && !ff12_cchar3b_pend &&
            ff12_cchar3_depth <= 0 && ff12_uicache_depth <= 0 && !ff12_nchar_capture && ff12_cenv_quiet()) {
            if (ff12_kickrec > 0) { if (ff12_kickrec_do(c, ff12_upall_chunk)) return; goto kick_orig; }   /* (--kickrec) */
            uint32_t st, qwc; int idx = kick_chunk(c, &st, &qwc);
            if (qwc && ff12_upall_chunk(st, qwc)) {   /* fn_0025d518 without its fn_00266b78: the halves swapped, the other reset */
                const uint32_t S = 0x004a7ba0u, o = S + ((1u - (uint32_t)idx) << 4);
                hle_mem_write(c, S + 32, 4, 1u - (uint32_t)idx);
                hle_mem_write(c, o + 4, 4, (uint32_t)hle_mem_read(c, o, 4));
                c->r[2].d[0] = (uint64_t)(int64_t)(int32_t)o;
                return;
            }
        }
    }
kick_orig:
    ff12_eep_sub = EEP_S_KICK_ORIG;
#ifndef HLE_VITA
    if (!on && !obs) { ff12_shufhle_orig(c, GUEST_FN(ff12_c_kick)); return; }   /* (FF12_ICOUNT) */
#endif
    FF12_COBS_GUEST(ff12_c_kick, COBS_KICK);
}
/* 00266c98 fn_00266b78's MFIFO room check (D8_QWC, D8_MADR, D1_TADR read; 0 = room): with room, the next guest access
   is the D8_CHCR store that kicks the chunk [D8_SADR, + D8_QWC); --cchar3b (ff12_cchar3.h) compacts a character chunk
   here; a pure pass-through otherwise */
void GUEST_FN(ff12_c_kickroom)(R5900Ctx *c);
HLE_FN(ff12_c_kickroom)
{
    extern int ff12_b1d, ff12_kickroom_native(R5900Ctx *c);        /* --b1d bit 0 (ff12_ngrid.c): the check as C */
    if (!((ff12_b1d & 1) && ff12_kickroom_native(c))) GUEST_FN(ff12_c_kickroom)(c);
    if ((ff12_cchar3b_depth > 0 || ff12_cchar3b_pend) && c->r[2].d[0] == 0) ff12_cchar3b_kick();
    { extern int ff12_nchar_capture; void ff12_nchar_kick(void); if (ff12_nchar_capture && c->r[2].d[0] == 0) ff12_nchar_kick(); }
}
/* --c3gt N (lane LMASK3 2026-12-11; host FF12_C3GT; default FF12_DEF_C3GT; shadow, NOT exact - the game-thread twin of
   --c3half): with --c3 2 (the GS side's mask atlas) only every Nth shadow call (fn_00380710, once a drawn frame) builds
   its light masks; in the others each light's caster silhouette (fn_0037f5f8, called at 0x380d58) and its blur + channel
   shuffle sweep (fn_0037fa98, 0x380d90) are not run - their game-thread, VIF1, GS and GPU work gone - while everything
   else of the call runs as before: the light's matrices and GS allocation (fn_00380710 itself), its counter, and its
   projection onto the receivers (fn_0025f318 > fn_0026c510) with this frame's light. Neither function's return value is
   read (r2 / r3 are overwritten by the D1_CHCR spin / the counter load after them); what fn_0037fa98 leaves in 0x52a030
   (its sprite parameters) stays the last built chain's. In stream order the GS side gets a marker per call (C3GT_BEGIN)
   and per kept chain (C3GT_KEEP | size): the chain takes the atlas slot the previous call's k-th chain of that size had
   (mask and all, as --c3half's kept frames), so the shadow's place is this frame's and its shape one call late. A
   chain is drawn as before when its size differs from the previous call's chain at that index, the atlas does not
   take its size (--c3l), or it is past the atlas ring (8 chains, the 256 one aside). The GS side drops a kept chain's projections when it has no such slot
   (counted). N = 1000: a DEBUG bound (masks built about never: "no casters"). --c3gt replaces --c3half's own choice. */
int ff12_c3gt = -1;
static uint64_t gt_calls, gt_st[4];                /* shadow calls; chains kept, drawn; blur calls skipped */
static int gt_keep, gt_skipblur, gt_j, gt_k, gt_nprev;
static uint16_t gt_prev[32], gt_cur[32];
int ff12_gfxq_c3gt(uint32_t a) __attribute__((weak));
static void c3gt_mark(uint32_t a)
{
    if (!(ff12_gfxq_c3gt && ff12_gfxq_c3gt(a))) ff12_gpu_c3gt(a);
}
static int c3gt_on(void)
{
    static int chk;
    if (__builtin_expect(!chk, 0)) {
        chk = 1;
        if (ff12_c3gt < 0) { const char *e = getenv("FF12_C3GT"); ff12_c3gt = e ? atoi(e) : FF12_DEF_C3GT; }
        extern int ff12_c3;
        if (ff12_c3gt > 1 && !(ff12_gpu_on && ff12_gpu_c3_on() && ff12_c3 == 2)) {
            LOG("C3GT: --c3gt %d needs --c3 2 with the GPU back-end: off\n", ff12_c3gt);
            ff12_c3gt = 0;
        }
    }
    return ff12_c3gt > 1;
}
static void c3gt_begin(void)
{
    if (!c3gt_on()) return;
    memcpy(gt_prev, gt_cur, sizeof gt_prev); gt_nprev = gt_j;
    gt_j = gt_k = 0; gt_skipblur = 0;
    gt_keep = (gt_calls++ % (uint64_t)ff12_c3gt) != 0;
    c3gt_mark(C3GT_BEGIN | (uint32_t)gt_keep);
    if (gt_calls % 600 == 1)
        LOG("C3GT f%llu: --c3gt %d: shadow calls %llu, chains kept %llu, drawn %llu, blur / sweep calls skipped %llu\n",
            (unsigned long long)hle_frame, ff12_c3gt, (unsigned long long)gt_calls, (unsigned long long)gt_st[0],
            (unsigned long long)gt_st[1], (unsigned long long)gt_st[2]);
}
void GUEST_FN(ff12_c_caster)(R5900Ctx *c);         /* 0037f5f8 one shadow caster's silhouette */
HLE_FN(ff12_c_caster)
{
    if (ff12_c3gt > 1 && shadows_on()) {           /* (--c3gt: a kept chain's caster not run; c3gt_begin read the switch) */
        uint32_t sz = ARG(2);                      /* (a2 = the mask's size: fn_00380710's r30) */
        int j = gt_j++, ring = sz == 256 || gt_k < 8;
        if (sz != 256) gt_k++;
        if (j < 32) gt_cur[j] = (uint16_t)sz;
        gt_skipblur = 0;
        if (gt_keep && j < 32 && j < gt_nprev && gt_prev[j] == sz && ring && ff12_gpu_c3gt_size_ok((int)sz)) {
            gt_st[0]++;
            gt_skipblur = 1;
            c3gt_mark(C3GT_KEEP | sz);
            return;
        }
        gt_st[1]++;
    }
    PROD_SCOPE(PR_CASTER); FF12_COBS_GUEST(ff12_c_caster, COBS_CASTER);
    ff12_nrec_point(2);
}
void GUEST_FN(ff12_c_blur)(R5900Ctx *c);           /* 0037fa98 a light mask's blur + channel-shuffle sweep */
HLE_FN(ff12_c_blur)
{
    if (gt_skipblur) { gt_skipblur = 0; gt_st[2]++; return; }   /* (--c3gt: the kept chain's) */
    GUEST_FN(ff12_c_blur)(c);
}
void GUEST_FN(ff12_c_proj)(R5900Ctx *c);           /* 0026c510 shadow projection onto the receivers */
HLE_FN(ff12_c_proj) { PROD_SCOPE(PR_PROJ); FF12_COBS_GUEST(ff12_c_proj, COBS_PROJ); }

/* 00443328 the sound driver's command RPC (a0 = command, a1 = argument, *a2 = data length, a3 = data; the reply's length
   goes back to *a2 and its data to a3): debug log of each (command, argument) whenever its reply changes */
void fn_00443328__guest(R5900Ctx *c);
HLE_FN(ff12_snd_cmd)
{
    uint32_t cmd = ARG(0), arg = ARG(1), plen = ARG(2), out = ARG(3);
    GUEST_FN(ff12_snd_cmd)(c);
    uint32_t ret = (uint32_t)c->r[2].d[0], len = hle_mem_read(c, plen, 4), w[8] = {0};
    for (uint32_t k = 0; k < 8 && 4 * k < len && 4 * k < 128; k++) w[k] = hle_mem_read(c, out + 4 * k, 4);
    uint64_t h = 0xCBF29CE484222325ull ^ ret ^ ((uint64_t)len << 32);
    for (uint32_t k = 0; k < len && k < 128; k++) h = (h ^ hle_mem_read(c, out + k, 1)) * 0x100000001B3ull;
    static struct { uint32_t cmd, arg; uint64_t h, n; } seen[64];
    static int nseen;
    int k = 0;
    while (k < nseen && !(seen[k].cmd == cmd && seen[k].arg == arg)) k++;
    if (k == nseen && nseen < 64) { seen[nseen].cmd = cmd; seen[nseen].arg = arg; seen[nseen].h = ~h; nseen++; }
    if (k < 64) {
        seen[k].n++;
        if (seen[k].h != h)
            LOG("ff12 snd: cmd %x arg %08x -> %x len %u: %08x %08x %08x %08x %08x %08x %08x %08x (call %llu, vtime %.2f s)\n",
                cmd, arg, ret, len, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], (unsigned long long)seen[k].n,
                (double)hle_vtime / EE_HZ);
        seen[k].h = h;
    }
}

/* ------------------------------------------------------------------ the logic speed: --gamespeed N[@F], --catchup K
   (work/frameskip/FRAMESKIP.md). The main-loop body (0x00180be8) adds speed A (float 0x547EC8) * speed B (0x547ECC)
   to its step accumulator (0x547EC4) every rendered frame, before its pacer (fn_00219000), and runs one logic step per
   whole 1.0 at the start of the next frame; extra steps run only in game state 2 (byte 0x547ED6: the field, its engine
   cutscenes and battles; other states run one step and drop the rest). B is read nowhere else (A is: left alone).
   The game writes B itself (1.0 at resets, scripted slow motion from an event value, fn_001d4568): that value is kept
   as the BASE - any value found in B that is not the last one written here is the game's new base. Here B = base x k
   in state 2, B = base otherwise (put back when the state leaves 2). Updated on the game thread only: at the core's
   idle points (hle_pack_pace: every guest thread waits) and at every graphics DMA start (hle_pack_gfx) - both between
   guest operations; the accumulator reads B fresh each frame.
   --gamespeed N[@F] (host FF12_GAMESPEED=N[@F]; default 0): k = N from vblank F on (a measurement switch: N logic
     steps per render; replays desync once it acts).
   --catchup K (host FF12_CATCHUP=K; default 0): frameskip. k = the VBlanks the game's pacer measured for the last
     frame (0x56BF40) / the VBlanks it asked for (0x56BF44), clamped to 1..K: a frame that took 3 VBlanks of a 2-VBlank
     frame gives the next frame 1.5 steps, so the logic keeps VBlank speed while fewer frames are rendered. Meant with
     the core's --rtclock 1 (VBlanks by the real clock); without it the game never sees a slow frame (virtual time)
     and k stays 1. K bounds the work per render (slower than 1/K of full speed stays slow motion).
     --catchup wins over --gamespeed. 0 / 0 = untouched: nothing is read or written.
   --ffwd N (the core's option, hle_bootpace.h; default 0): hold-to-fast-forward. While the core's fast-forward key is
     held (Vita --ffwdkey, default the front-touch right bar's upper half) or in a --ffwd-at VBlank range,
     k = max(k, N): N logic steps per rendered frame in state 2, so the in-between frames' rendering (VIF1 / VU1 / GS /
     GPU) is never made - the game's own multi-step loop. Released: k as without it (B back to the game's value at the
     next sample). Virtual time, the VBlanks and the sound model keep their pace (the music is not sped up). Weak
     link: a core without hle_ffwd_now leaves it off. work/ffwd/FFWD.md. */
int ff12_gamespeed = -1;                           /* -1: FF12_GAMESPEED / the default */
long long ff12_gamespeed_from;                     /* @F: the first vblank it acts on */
int ff12_catchup = -1;                             /* -1: FF12_CATCHUP / the default */
int ff12_speedb_live = 1;                          /* 0 once all three switches are known to be off */
int hle_ffwd_now(void) __attribute__((weak));      /* --ffwd (the core, hle_bootpace.h) */
int hle_ffwd_opt(void) __attribute__((weak));
static int ffwd_n;                                 /* --ffwd N (0 = off) */
volatile uint32_t ff12_ffwd_frames;                /* rendered frames with fast-forward on (the netlog heartbeat) */
/* frameskip meter for the --netlog heartbeat (vita/ff12_netlog_hb.c, another thread: 32-bit counters, wrap-safe):
   rendered frames, logic steps (A x B, x100) and the VBlanks of game logic the frames covered (k x the interval asked,
   x100; the game's own slow motion in B left out), so game speed = logic VBlanks / real VBlanks */
volatile uint32_t ff12_fsk_frames, ff12_fsk_steps100, ff12_fsk_lvbl100;
volatile uint32_t ff12_fsk_iv100, ff12_fsk_k100;   /* the VBlanks asked per frame (x100) and k (x100), summed: drawn fps vs the
                                                      target (59.94 x frames / asked VBlanks) and the mean skip factor */
/* the core's on-screen line (hle_vita.c): counters since boot; 1 while frameskip (--catchup) is on */
int hle_pack_fsk_counters(uint32_t *frames, uint32_t *iv100, uint32_t *k100)
{
    if (!ff12_speedb_live || ff12_catchup <= 0) return 0;
    *frames = ff12_fsk_frames, *iv100 = ff12_fsk_iv100, *k100 = ff12_fsk_k100;
    return 1;
}
static void gamespeed_parse(const char *s)
{
    ff12_gamespeed = atoi(s);
    const char *at = strchr(s, '@');
    ff12_gamespeed_from = at ? atoll(at + 1) : 0;
}
#define SB_ADDR 0x547ECCu
static struct {
    int init, have;
    float base, written;
    uint32_t tot_prev, cnt_prev;                   /* the game's VBlank counters at the last sample (frame detection) */
    uint64_t frames, n_k[8];                       /* rendered frames seen; frames by 2k */
    double steps, t_win, steps_win, frames_win;    /* sum of A x B per rendered frame = logic steps */
    unsigned n_log;
} sb;
double hle_host_seconds(void);
static void speedb_init(void)
{
    sb.init = 1;
    if (ff12_gamespeed < 0) {
        const char *e = getenv("FF12_GAMESPEED");
        if (e) gamespeed_parse(e); else ff12_gamespeed = FF12_DEF_GAMESPEED;
    }
    if (ff12_catchup < 0) { const char *e = getenv("FF12_CATCHUP"); ff12_catchup = e ? atoi(e) : FF12_DEF_CATCHUP; }
    if (ff12_catchup > 0)
        LOG("CATCHUP: --catchup %d: up to %d logic steps per rendered frame in the field (state 2), by the VBlanks "
            "elapsed / asked (speed B 0x547ECC = the game's value x k)%s\n", ff12_catchup, ff12_catchup,
            ff12_gamespeed > 0 ? "; --gamespeed ignored" : "");
    else if (ff12_gamespeed > 0)
        LOG("GAMESPEED: --gamespeed %d@%lld: %d logic steps per rendered frame in the field (state 2) from vblank %lld "
            "(speed B 0x547ECC = the game's value x %d)\n", ff12_gamespeed, ff12_gamespeed_from, ff12_gamespeed,
            ff12_gamespeed_from, ff12_gamespeed);
    ffwd_n = hle_ffwd_opt && hle_ffwd_now ? hle_ffwd_opt() : 0;
    if (ffwd_n > 1) LOG("FFWD: --ffwd %d: %d logic steps per rendered frame in the field (state 2) while the "
                        "fast-forward key is held / in --ffwd-at\n", ffwd_n, ffwd_n);
    else ffwd_n = 0;
    ff12_speedb_live = ff12_catchup > 0 || ff12_gamespeed > 0 || ffwd_n > 0;
}
void ff12_speedb_update(int where)
{
    (void)where;
    if (!sb.init) speedb_init();
    if (!ff12_speedb_live) return;
    int ff = ffwd_n ? hle_ffwd_now() : 0;
    if (ff12_catchup <= 0 && !ffwd_n && (long long)hle_frame < ff12_gamespeed_from) return;
    float b, a;
    memcpy(&b, hle_ram + SB_ADDR, 4);
    memcpy(&a, hle_ram + 0x547EC8u, 4);
    if (!sb.have || b != sb.written) sb.base = b, sb.have = 1;   /* the game's own value */
    int st = (int8_t)hle_ram[0x547ED6u];
    /* a rendered frame ended since the last sample: the pacer cleared its counter (0x56BF10), so the total VBlanks
       (0x56BF00) advanced by more than the counter did */
    uint32_t tot, cnt;
    memcpy(&tot, hle_ram + 0x56BF00u, 4);
    memcpy(&cnt, hle_ram + 0x56BF10u, 4);
    int newf = sb.tot_prev != 0 && (tot - sb.tot_prev) != (cnt - sb.cnt_prev);
    sb.tot_prev = tot, sb.cnt_prev = cnt;
    float k = 1.0f;
    uint32_t el, iv;
    memcpy(&el, hle_ram + 0x56BF40u, 4);
    memcpy(&iv, hle_ram + 0x56BF44u, 4);
    if (st == 2) {
        if (ff12_catchup > 0) {
            if (iv >= 1 && iv <= 4 && el > iv) {
                k = (float)el / (float)iv;
                if (k > (float)ff12_catchup) k = (float)ff12_catchup;
            }
        } else if (ff12_gamespeed > 0 && (long long)hle_frame >= ff12_gamespeed_from) k = (float)ff12_gamespeed;
        if (ff > 1 && (float)ff > k) k = (float)ff;   /* --ffwd held */
    }
    float want = sb.base * k;
    if (newf) {                                    /* (stats: this frame's A x B as the step loop will see it) */
        sb.frames++;
        sb.steps += (double)a * (double)want;
        ff12_fsk_frames++;
        ff12_fsk_steps100 += (uint32_t)((double)a * (double)want * 100.0 + 0.5);
        ff12_fsk_lvbl100 += (uint32_t)((double)k * (double)(iv >= 1 && iv <= 4 ? iv : 2) * 100.0 + 0.5);
        ff12_fsk_iv100 += (iv >= 1 && iv <= 4 ? iv : 2) * 100u;
        ff12_fsk_k100 += (uint32_t)((double)k * 100.0 + 0.5);
        if (ff > 1 && st == 2) ff12_ffwd_frames++;
        int kk = (int)(k * 2.0f + 0.5f);
        sb.n_k[kk < 8 ? kk : 7]++;
#ifndef HLE_VITA
        static int sim = -1;                       /* host: FF12_SIM_EE_MS=N - every rendered frame costs N ms more on
                                                      the game thread (a slow device's game-thread-bound frames) */
        if (sim < 0) { const char *e = getenv("FF12_SIM_EE_MS"); sim = e ? atoi(e) : 0; if (sim) LOG("SIM: FF12_SIM_EE_MS=%d\n", sim); }
        if (sim > 0) { struct timespec ts = {sim / 1000, (long)(sim % 1000) * 1000000L}; nanosleep(&ts, NULL); }
#endif
        double now = hle_host_seconds();
        if (sb.t_win == 0) sb.t_win = now, sb.steps_win = sb.steps, sb.frames_win = (double)sb.frames;
        else if (now - sb.t_win >= 10.0) {
            double dt = now - sb.t_win;
            LOG("SPEED: real %.1f s, vblank %llu (virtual %.2f s): last %.1f s %.1f rendered fps, %.1f logic steps/s "
                "(%.0f %% of 30), k now %.2f, state %d\n", now, (unsigned long long)hle_frame, (double)hle_vtime / EE_HZ,
                dt, ((double)sb.frames - sb.frames_win) / dt, (sb.steps - sb.steps_win) / dt,
                100.0 * (sb.steps - sb.steps_win) / dt / 30.0, k, st);
            sb.t_win = now, sb.steps_win = sb.steps, sb.frames_win = (double)sb.frames;
        }
    }
    if (b != want) {
        if (ff12_dmaimg_on()) ff12_di_writing(SB_ADDR, 4);
        memcpy(hle_ram + SB_ADDR, &want, 4);
        if (ff12_texgen_on()) ff12_tg_wrote(SB_ADDR, 4);
        if (ff12_catchup <= 0 && !ffwd_n && sb.n_log++ < 8)
            LOG("GAMESPEED: speed B %g -> %g at vblank %llu (state %d)\n", b, want, (unsigned long long)hle_frame, st);
    }
    sb.written = want;
}
void ff12_speedb_report(void)
{
    { extern uint32_t ff12_pskip_n; if (ff12_pskip_n) LOG("PSKIP: %u repeated presents skipped (--pskip)\n", ff12_pskip_n); }
    if (!sb.init || !ff12_speedb_live) return;
    LOG("SPEED: %llu rendered frames, %.0f logic steps (A x B summed); frames by k: 1.0 %llu, 1.5 %llu, 2.0 %llu, "
        "2.5 %llu, 3.0+ %llu\n", (unsigned long long)sb.frames, sb.steps, (unsigned long long)sb.n_k[2],
        (unsigned long long)sb.n_k[3], (unsigned long long)sb.n_k[4], (unsigned long long)sb.n_k[5],
        (unsigned long long)(sb.n_k[6] + sb.n_k[7]));
}
/* ------------------------------------------------------------------ --menu30 N (lane MENU30, work/menu30/MENU30.md)
   The menu modes (game state 0x547ED6 = 3: fn_00181320, the in-game menus and the license board; 5: fn_00181150) have
   no logic-step loop: one fixed update per call, then the pacer at interval 1 (fn_00219148), the flip in its vblank
   callback (fn_001806b0 > fn_0025d070). So they draw every vblank, but the platform presents only every second vblank
   (hle_vita.c hle_plat_frame): half the menu frames were drawn and never shown, and a slow menu frame made the logic
   slow too (40 frames a second = 66 % game speed). Here, in those states, every other call is UNDRAWN: its game code
   runs unchanged (input, logic, packet build, DMA, uploads), but the GS side drops its draws (ff12_gsp_skipped; GS
   state and uploads kept) and the pack presents only the drawn calls' frames, each right after its flip (the next
   call's first DMA: display registers = the drawn buffer; ring order puts the present before any later drawing).
   The guest never sees the difference (the GS work is not in virtual time); an undrawn call costs only game-thread
   time, so two calls fit in two vblanks where one drawn call fits: each call sees 1 elapsed VBlank as on a PS2 at
   60 fps (pad history, timers, input edges per vblank) and the menus keep 100 % game speed at 30 drawn frames a second.
   Call boundaries: the pacer generation (0x56BF00 total VBlanks - 0x56BF10 since the pacer's return) changes,
   checked at every graphics DMA start (the game thread). The first 2 calls of a menu run are drawn (entry captures).
   N: 0 off (default), 1 only under --rtclock (the play setting), 2 always (host checks, benchmarks); + 4 (debug bound,
   NOT exact, Vita): an undrawn call's draw records dropped whole on the GS thread (their GS state too); + 8: two
   undrawn calls per drawn one (20 drawn frames a second)
   Risk logged at the end: GS -> EE stores in undrawn calls (the stored pixels are the older frame's). */
int ff12_menu30 = -1;
volatile int ff12_m30_gs;                          /* the GS side: the draws dropped (an undrawn menu call's records) */
int ff12_m30_active;                               /* the platform's present skipped (the drawn menu frames presented here) */
uint32_t ff12_m30_st[8];                           /* 0 menu calls, 1 undrawn, 2 presents made here, 3 stores while
                                                      undrawn (GS side), 4 calls in all, 5 menu runs, 6 back-end draws while undrawn (host),
                                                      7 menu runs drawn on from a store (3: Vita GS side) */
int ff12_gfxq_m30_ok(void) __attribute__((weak));
int ff12_gfxq_m30(int drop) __attribute__((weak));
int ff12_gfxq_m30_present(void) __attribute__((weak));
static struct { int init, have, cur_drawn, cur_menu, run, q, prev_menu, store_run, und; uint32_t last_x; } m30;
/* a GS -> EE store (sceGsExecStoreImage, the game thread) in a menu run: the rest of the run is drawn (a store reads
   pixels an undrawn call would not have made; none seen in the bd / g14 menus) */
void ff12_m30_store(void)
{
    if (!m30.cur_menu) return;
    if (!m30.store_run) { m30.store_run = 1; ff12_m30_st[7]++; LOG("MENU30: GS store in a menu run at f%llu (%s call): the run is drawn from here\n", (unsigned long long)hle_frame, m30.cur_drawn ? "a drawn" : "AN UNDRAWN"); }
}
void ff12_m30_check(void)
{
    if (__builtin_expect(!m30.init, 0)) {
        m30.init = 1;
        if (ff12_menu30 < 0) { const char *e = getenv("FF12_MENU30"); ff12_menu30 = e ? atoi(e) : FF12_DEF_MENU30; }
        if (ff12_menu30 > 0)
            LOG("MENU30: --menu30 %d: in the menu states (3, 5) every other frame call undrawn (logic as at 60 fps, "
                "drawn frames presented after their flip)%s\n", ff12_menu30, (ff12_menu30 & 3) == 1 ? "; only with --rtclock" : "");
        m30.cur_drawn = 1;
    }
#ifndef HLE_VITA
    static int hash_only = -1;
    if (hash_only < 0) hash_only = getenv("FF12_M30HASH") != NULL;
    if (ff12_menu30 <= 0 && !hash_only) return;
#else
    if (ff12_menu30 <= 0) return;
#endif
    if ((ff12_menu30 & 3) == 1 && hle_rtpace_mode != 2) return;
    uint32_t tot, cnt;
    memcpy(&tot, hle_ram + 0x56BF00u, 4);
    memcpy(&cnt, hle_ram + 0x56BF10u, 4);
    const uint32_t x = tot - cnt;
    if (m30.have && x == m30.last_x) return;       /* (the same call) */
    m30.have = 1, m30.last_x = x;
    ff12_m30_st[4]++;
    const int st = (int8_t)hle_ram[0x547ED6u];
#ifndef HLE_VITA
    {   /* host FF12_M30HASH=f0:f1 (check): at each frame call's start in that vblank window, the guest RAM's hash, the
           state, the VBlanks the pacer measured and the GS drop state (compare runs with --menu30 0 / 2) */
        static long long h0 = -2, h1;
        if (h0 == -2) { const char *e = getenv("FF12_M30HASH"); h0 = e ? atoll(e) : -1; h1 = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 0; }
        if (h0 >= 0 && (long long)hle_frame >= h0 && (long long)hle_frame < h1) {
            uint64_t h = 1469598103934665603ull;
            for (uint32_t i = 0; i < hle_ram_end; i += 8) { uint64_t w; memcpy(&w, hle_ram + i, 8); h = (h ^ w) * 1099511628211ull; }
            uint32_t el; memcpy(&el, hle_ram + 0x56BF40u, 4);
            LOG("M30HASH call %u f%llu st %d el %u gsdrop %d ram %016llx\n", ff12_m30_st[4], (unsigned long long)hle_frame, st, el,
                ff12_m30_gs, (unsigned long long)h);
        }
    }
    {   /* host FF12_M30SIM=N (check): every DRAWN menu-state call costs N ms more real time (a slow device's GS-walled menu
           frame; undrawn calls do not pay it), for --rtclock runs with and without --menu30 */
        static int sim = -1;
        if (sim < 0) { const char *e = getenv("FF12_M30SIM"); sim = e ? atoi(e) : 0; if (sim) LOG("SIM: FF12_M30SIM=%d\n", sim); }
        if (sim > 0 && m30.prev_menu && m30.cur_drawn) { struct timespec ts = {sim / 1000, (long)(sim % 1000) * 1000000L}; nanosleep(&ts, NULL); }
        m30.prev_menu = st == 3 || st == 5;
        static uint64_t elh[2][5]; static double t0; uint32_t el; memcpy(&el, hle_ram + 0x56BF40u, 4);
        if (m30.prev_menu) elh[m30.cur_drawn][el < 4 ? el : 4]++;
        double now = hle_host_seconds();
        if (!t0) t0 = now;
        if (sim > 0 && now - t0 >= 10.0) {
            t0 = now;
            LOG("M30SIM f%llu vt %.2f: menu calls by elapsed VBlanks (after a drawn call) 1:%llu 2:%llu 3:%llu 4+:%llu (after an undrawn) 1:%llu 2:%llu 3+:%llu\n",
                (unsigned long long)hle_frame, (double)hle_vtime / EE_HZ, (unsigned long long)elh[1][1], (unsigned long long)elh[1][2],
                (unsigned long long)elh[1][3], (unsigned long long)elh[1][4], (unsigned long long)elh[0][1], (unsigned long long)elh[0][2],
                (unsigned long long)(elh[0][3] + elh[0][4]));
        }
    }
#endif
    const int menu = st == 3 || st == 5;
#ifdef HLE_VITA
    const int own = ff12_gfxq_m30_ok && ff12_gfxq_m30_ok();   /* (the threads run and the platform presented once) */
#else
    const int own = 1;                             /* (host: no platform present; the frame dumps follow the display) */
#endif
    /* the call that just ended: a drawn menu frame, flipped by now - its present */
    if (m30.cur_menu && m30.cur_drawn && ff12_m30_active) {
#ifdef HLE_VITA
        if (ff12_gfxq_m30_present && ff12_gfxq_m30_present()) ff12_m30_st[2]++;
#endif
    }
    int drawn = 1;
    if (menu && own && ff12_menu30 > 0) {
        ff12_m30_st[0]++;
        if (!m30.cur_menu) m30.run = 0, m30.store_run = 0, ff12_m30_st[5]++; else m30.run++;
        if (m30.run >= 2 && !m30.store_run && m30.und < ((ff12_menu30 & 8) ? 2 : 1)) drawn = 0;
    }
    if (!drawn) ff12_m30_st[1]++;
    const int q = !drawn;
    if (q != m30.q) {                              /* the GS side's state, in ring order */
        m30.q = q;
#ifdef HLE_VITA
        if (!(ff12_gfxq_m30 && ff12_gfxq_m30(q))) ff12_m30_gs = q;
#else
        ff12_m30_gs = q;
#endif
    }
    m30.und = drawn ? 0 : m30.und + 1;
    m30.cur_drawn = drawn, m30.cur_menu = menu && own && ff12_menu30 > 0;
    ff12_m30_active = m30.cur_menu;
}
void ff12_m30_report(void)
{
    if (ff12_menu30 <= 0) return;
    LOG("MENU30: %u frame calls, %u in menu states (%u runs), %u undrawn, %u presents made here, %u GS stores while undrawn, %u back-end draws while undrawn (host), %u menu runs drawn from a store on\n",
        ff12_m30_st[4], ff12_m30_st[0], ff12_m30_st[5], ff12_m30_st[1], ff12_m30_st[2], ff12_m30_st[3], ff12_m30_st[6], ff12_m30_st[7]);
    extern int ff12_m30gs; extern uint64_t ff12_m30gs_st[8];
    LOG("M30GS: --m30gs %d: undrawn native UI sprites taken as state only %llu, other runs (UIP_RUN, ui_verts) %llu (%llu vertices); records UIS %llu "
        "(undrawn %llu), UIP %llu (undrawn %llu), UIP runs %llu\n", ff12_m30gs,
        (unsigned long long)ff12_m30gs_st[0], (unsigned long long)ff12_m30gs_st[1], (unsigned long long)ff12_m30gs_st[2],
        (unsigned long long)ff12_m30gs_st[3], (unsigned long long)ff12_m30gs_st[6], (unsigned long long)ff12_m30gs_st[4],
        (unsigned long long)ff12_m30gs_st[7], (unsigned long long)ff12_m30gs_st[5]);
}
void hle_pack_pace(uint64_t vtime)                 /* (core idle points: every guest thread waits) */
{
    (void)vtime;
    if (ff12_speedb_live) ff12_speedb_update(0);
}


/* Defaults reset 2026-10-23: the tuned switches' defaults are in ff12_defaults.h (a "default" below is the value
   before the reset where the switch is listed there); the effective values are logged at boot (CONFIG, ff12_config).
   the pack's options (host command line, Vita args.txt): --rtsync N (see ff12_gpu.h), --gpu 0, --rtmem 1,
   --gpunull 1, --fsvar 0, --vu1prof 1 (VU1 time by program every 600 frames, as FF12_VU1PROF), --nativevs 1 (render
   mode 1 on the GPU's vertex shader, as FF12_NATIVE_VS=1), --native2 N (render mode 2 without its microcode: 1 the
   same GS packets, 2 straight to the GS's primitive intake, 3 transformed by the GPU (render mode 1's vertex
   shader), 4 lit and transformed by its own vertex shader; as FF12_NATIVE2=N, FF12_NATIVE2=check compares every call
   with the microcode), --gpubusy 1 (Vita: the GPU's busy time in the stats),
   --fbprobe 1 (Vita: which fragment-shader spelling reads the target's colour, logged at the first draw; 3: whether
   --twopass 1's reading second pass draws the same pixels as the second pass with a discard, logged as TPPROBE),
   --gsthread 1 (Vita: VIF1 / VU1 / GS / GPU work and the present on a thread of their own, core 1; 2: VIF1 / VU1 on
   core 1, GS / GPU and the present on core 2), --gsprof 1 (with --gsthread 2: the GS thread's time by zone, every 600
   presents), --lazyrd 0 (small transfers swizzled at once; CLUTs and textures not read from pending transfers; default 2),
   --lazywt 1 (GS memory's pixels written into a render target only when the GPU next uses it: fewer scenes),
   --onepass 1 (two-pass alpha tests drawn as one pass where they can be: no batch split where their primitives
   overlap; sceGxm reads the target's pixel for ZB_ONLY and RGB_ONLY),
   --twopass N (two-pass alpha tests' second passes; exact: 1 sceGxm draws FB_ONLY / RGB_ONLY second passes with a
   fragment program reading the target instead of a discard, 2 a second pass that provably writes nothing is not
   drawn, 3 both; diagnostics, NOT exact: 7 the first pass without its test, 8 the second pass with the depth test
   NEVER, 9 no second pass; default 0),
   --texpool N (GPU textures pooled by content: 1 on with 24 MB, N > 1: N MB; default 0, host FF12_TEXPOOL=N),
   --gsmem 1 (GS memory written block by block when read: pending uploads swizzled only where read; default 0, host
   FF12_GSMEM=1), --gpureint 1 (CLUTs that lie in GPU-drawn blocks of a render target looked up on the GPU instead of
   read back; default 0, host FF12_GPUREINT=1), --keynorm 1 (the GPU batch key without GS state the draw does not use, REGION_CLAMP kept inside its
   region as CLAMP: fewer flushes; default 0, host FF12_KEYNORM=1), --clutrun 1 (a queued native two-pass batch kept over a CLUT load that changes nothing, as a
   new run: fewer flushes; default 0, host FF12_CLUTRUN=1), --gxmcache 1 (Vita: GXM state set only where it changed,
   uniforms written directly, no per-draw timing; default 0), --flushwhy 1 (key changes by field in the stats;
   host FF12_FLUSHWHY=1), --intake N (uploads' content hashes made on the VIF1 side, not the GS thread: 1; 2 also reused for
   unchanged re-sends; 3 as 2 with uploads that are not reused left to the GS thread; default 0, host FF12_INTAKE=N),
   --intakemb N (--intake 2/3's cache of the uploads' last data: N MB, default 16, host FF12_INTAKE_MB=N), --intakemin N
   (uploads under N bytes left to the GS thread; default 0, host FF12_INTAKE_MIN=N), --intakepaths M (bit 2 PATH2, bit 3
   PATH3; default 12, host FF12_INTAKE_PATHS=M), --intakecmp 0 (the producer's compare as before: scalar, no prefetch;
   default 1, host FF12_INTAKE_CMP=0), --texmgr N (uploads keyed by their EE source: 1 the Vita threads' DIRECT data
   keyed by the EE address (so --intake 2 can hit); 2 also unchanged uploads sent on by reference to the --intake 2
   cache's copy, not copied (needs --intake 2); default 0, host FF12_TEXMGR=N),
   --vif1fifo 1 (the VIF1 data of a command begun in a DMA tag copied into the VIF1 FIFO whole, as before; default 0:
   run from where the data is), --vif1unpk 0 (the old UNPACK; default 1: every format but the filling writes and the
   4-bit forms by one decode switch, the plain ones as copies; host FF12_UNPACKCHK=1 runs both and compares),
   --gfxbatch 1 (with --gsthread: small DMA tags / transfers and the VIF1 thread's GS records sent packed in batch
   records - fewer ring records, wake-up checks and clock reads), --native6e8 N (the shadow projection, VU1 MSCAL 0x6e8, without its microcode: 1 the same packets,
   memory and registers, 2 transformed by the GPU (render mode 1's vertex shader; calls that need the clipper as 1),
   3 as 2 with those calls clipped by the GPU too; default 0, host FF12_NATIVE6E8=N,
   FF12_NATIVE6E8=check compares every call with the microcode), --shuffle N (the light mask's channel-shuffle sweep -
   64 CT16 8 x 8 self-copies - as one draw: 1 from a snapshot of the target, 2 in place where the back-end has a
   fragment program reading the target (sceGxm), else as 1; default 0: a draw per block; host FF12_SHUFFLE=N),
   --zalways 1 (draws with ZTST ALWAYS and no Z writes take no depth buffer: no scene break for the light masks' shared
   depth buffer; default 0, host FF12_ZALWAYS=1), --fontcache 1 (a texture page whose version moved is decoded again
   only if GS memory's page differs byte for byte from its last decode: FF12's font atlas, rewritten with the same
   glyphs every frame; 2: also, with --gsmem 1, such a page whose pending transfers alone make all of it, the same
   ones with the same bytes as when its snapshot was taken, is not put into memory, compared or decoded; default 0,
   host FF12_FONTCACHE=N), --glyphbatch 1 (with --keynorm 1: a REGION_CLAMP draw's clamp
   rectangle per vertex and clamped in the fragment shader, so a string's glyphs are one batch, not a flush each;
   default 0, host FF12_GLYPHBATCH=1), --clutatlas 1 (with --keynorm 1: a GS draw's T8 / T4 palette taken when it is
   drawn, into a row of a palette atlas found by its contents, the row per vertex: a CLUT change does not end the
   batch - menu tiles and particles with a CLUT each; default 0, host FF12_CLUTATLAS=1), --uppart 1 (a CT32 transfer that writes blocks of a CT32 render target's page in
   part - FF12's 8 x 2 CLUTs into its effect targets - written through to the target on the GPU, those pixels kept as
   memory's, the page left the target's: no read-back (a GPU wait) for it; default 0, host FF12_UPPART=1), --shadows 0 (the character shadows off: the light masks
   (00380710) and their projection (f66ab@0x6e8) skipped, for an A/B of their cost; default 1, host FF12_SHADOWS=0),
   --b2 N (path B, B2: render mode 1's calls (1), and render mode 2's passes (2), batched on the VIF1 side into
   self-contained records the GS side draws without its per-call intake (ff12_b2.h); needs --nativevs 1 (and --native2
   4 for 2); default 0, host FF12_B2=N), --b2tex N (1: host -> local transfers kept as they came until the GS model
   reads or writes their pages; T8 / T4 textures whose texels are all theirs drawn from GPU textures named by their
   identity, decoded once from their data; CLUT loads from their data; exact; default 0, host FF12_B2TEX=N; host debug
   FF12_B2TEX_CHECK=1 compares each such texture with GS memory's), --b2texmb N (those textures' budget, MB, default 12,
   host FF12_B2TEXMB=N), --storeimg 0 (sceGsExecStoreImage leaves its destination as it is, the old
   stub; default 1: the GS memory read back into it, ff12_gs_storeimage), --csm2ovl 1 (a CSM2 CLUT load draws the queued
   batch first only when it may draw on the pages the load reads, as a CSM1 load; the light masks' casters load one
   with each TEX0; default 0: always, host FF12_CSM2OVL=1), --lmask N (the light masks' passes cheaper, exact: 1 a CSM2 CLUT load with no colour CPSM
   - the passes' TEX0, CBP 0 / CPSM 15 - reads no GS memory, so no read-back of the frame buffer's page (a GPU wait);
   2 also a target's pending writes - the game's uploads into the mask / caster targets, ~250 8 x 8 blocks a frame -
   drawn in as few rectangles, ff12_gpu.c lz_merge; default 0, host FF12_LMASK=N), --shufsweep 1 (the ground shadow's block shuffle, ~1024 8 x 8 copies a frame into a 256 x 512 target, collected and drawn as row runs in one draw as the light masks' already are, instead of a draw a block; the copy packet taken without the GIF walk; exact; default 0, host FF12_SHUFSWEEP=1), --vif1fast 1 (the VIF1 thread's data paths cheaper, exact:
   its input prefetched, the B2 shadow walked by GIF tags, B2 records written in the GS ring, a render mode 1 call's
   key reused from the call before when no register it reads changed, the game's thread naming each DMA chunk's
   content so that an upload re-sent unchanged is not compared on the VIF1 thread (--vif1chunkmb N: its copies, MB,
   default 8); default 0, host FF12_VIF1FAST=1; --vif1fastmask M picks parts, ff12_v1f.h; --vif1pf N: how
   far ahead the input is read, bytes, default 512),
   --c3 1 (option C, C3: the light masks' ground projection approximate and cheaper - each caster's mask kept in a
   snapshot, its receiver triangles outside the mask's footprint dropped, all casters' projections drawn together before
   the next draw into the frame instead of one return to the frame per caster; 2 as 1, and the 64 x 64 masks drawn in
   one atlas - every caster's silhouette into its slot, the blur / shuffle / tint of all waiting slots replayed as a few
   draws before the projections; default 0, host FF12_C3=N; ff12_gpu.c),
   --cenv N (option C, C2-lite: 1 the environment's plain meshes drawn from geometry decoded once per area - kept in a
   GPU arena, named by B2 records of kind 3 - instead of their VIF streams through VU1 (needs --nativevs 1; best with
   --b2); 2 (check) predicted and compared with the VU1 path's draws, nothing changes; default 0, host FF12_CENV=N;
   ff12_cenv.h), --cenvmb N (its arena, MB, default 4),
   --cchar N (option C, C4 M1: 1 the characters' mesh chunks (render mode 2, --native2 4) decoded once into a GPU arena
   and skinned on the GPU by a per-draw bone palette, drawn by B2 records of kind 4 (needs --b2 2); 2 (check) predicted
   and compared with native2's CPU path, nothing changes; default 0, host FF12_CCHAR=N; ff12_cchar.h), --ccharmb N (its
   arena, MB, default 2),
   --cchar3 N (option C, C4 M3a: 1 the character builder's static REF data - mesh chunks and texture images inside the
   model containers - kept by the VIF1 side and named by a record instead of copied every frame; 2 (check) each hit's
   stored copy compared with the guest's bytes, nothing changes; default 0, host FF12_CCHAR3=N; ff12_cchar3.h),
   --cchar3mb N (its store, MB, default 2),
   --cchar3b N (option C, C4 M3b: 1 the character builder's DMA chunks compacted at the kick - the run of tags up to the
   chunk's last one walked by the DMA model as one CNT, its items made at DMA time and sent as one record, run by the
   VIF1 side as one VIF stream; 2 also checks the ring's copy; default 0, host FF12_CCHAR3B=N; ff12_cchar3.h),
   --uicache N (default 0, host FF12_UICACHE: 1 the same for the REF'd IMAGE data of the UI stage fn_00325040, the effects'
   fn_002c9a80 and the env draw; 2 check; ff12_cchar3.h), --uicachemb N (its store, MB, default 6),
   --cenvn N (option C: 1 the environment's textures native - decoded once per area from their EE descriptors, named
   by --cenv's records, their IMAGE uploads cut from the env draw's chain; 2 (check) defined and compared with the GS
   model's decode, nothing changes; needs --cenv 1; default 0, host FF12_CENVN=N; ff12_cenv.h),
   --n2neon N (render mode 2's skinning and strip loop with
   --native2 4, 4 lanes: 1 exact, 2 NEON arithmetic; default 0; host FF12_N2NEON; ff12_native2.c), --n2neonchk 1 (debug:
   compared with the scalar loops, host FF12_N2NEONCHK=1),
   debug profiles (off by default): --vif1prof <from>:<frames>[,<from>:<frames>...] (up to 16 windows of vblanks: the
   VIF1 thread's wall time over each by zone - idle, VIF code parsing, UNPACK, MPG, MSCAL setup, the hand-offs to the GS
   side (DIRECT, PATH3, PATH1, native batches, B2 records), waits for room in the GS ring, render mode 2's phases - and by
   VU1 program (image@entry: calls, native calls, time with and without what it calls), logged as VIF1PROF at each
   window's end; ff12_v1p.h), --kickprof <from>:<frames> (as FF12_KICKPROF: per program kicks, quadwords, vertices),
   --n2prof <from>:<frames> (as FF12_N2PROF: render mode 2 per image), --gsprog <from>:<frames>[,...] (host FF12_GSPROG:
   the GS side's work over each window - its time, primitives, pixels, flushes, uploads, read-backs, GPU waits, scenes -
   by the VU1 program whose output it is, logged as GSPROG at each window's end; ff12_gsp.h), --gspskip
   <img>@<entry>[,...] (host FF12_GSPSKIP: those programs' draws dropped, a visual check), --gpuprof N (Vita, with
   --gsprog: every Nth frame's scenes split by source, for the GPU time by source; each window's frame-time split),
   --eeprof N (Vita, with --gsprog: the game thread sampled N times a second by guest function, ff12_eep.h);
   --ngrid N (default 0): native bodies of VU0 loops, bit 0 fn_003a8fb0 (g9 grid normals), bit 1 fn_00260a70
   (per-triangle set-up), bits 2-7 (batch 1 lane D) fn_00288b28, fn_002c7fa8, fn_0039c2e0, fn_00260ed0, fn_00260f48,
   fn_0025f5c0; exact (ff12_ngrid.c); --b1d N (default 0, batch 1 lane D, ff12_ngrid.c): bit 0 the MFIFO room check
   fn_00266c98 as C with batched safe points, bit 1 the character palette conversion cache, bit 2 size-specialised
   memcpy / memset;
   --eespin US / --gsspin US (Vita, measurements): the game thread busy US more each vblank / the GS thread US more each
   present (a thread's criticality: the speed lost per ms added);
   --eeproflite 1 (Vita, with --eeprof: the --gsprog windows open only the sampler, not the GS side's stats, which slow
   the GS thread; ff12_eep.h);
   --bcext N (field; default FF12_DEF_BCEXT): --ncull 5's box codes decided from the extents of the corners' clip
   forms l - s w, l + s w (93-96 % of boxes; exact by margin, the rest by the corners as before), one box at a time
   (box_code_neon4); 2: check, every box decided so also run through the exact scalar box_code, mismatches counted (BCEXT report
   line); 3: as 1; 4 / 5, 6 / 7: as 1 / 2 with the four-box kernels bx4p, bx4a (device: slower, 2.1 us/box against
   1.5; ff12_vu0cull.c)
   --bcbench F (debug): device timings of the box code kernels on one group at frame F (BCBENCH lines)
   --ncsp N (field; default FF12_DEF_NCSP): 1: --ncull 5's group send makes its 10 MMIO safe points as one exact span (core
   hle_safe_points; ff12_ncull.c)
   --vu0cull N (default 0; 1: the environment cull's VU0 box tests in C but the last box of a call, exact; 2: check,
   the C codes against the translated program, ff12_vu0cull.c)
   --ncull N (default 0; 1: the environment cull fn_00267ad8 in native C, exact - the same guest writes, calls and
   back-edges; host: 2 check, each call run native and original from one state and compared; 4: as 2, every 4th call
   also on perturbed inputs; 3: the original, its instructions counted over FF12_ICOUNT's window as 1's are; 5: as 1,
   and the box tests' VU0 runs and VIF0 parsing skipped for all but the call's last group (VI01 computed in C, the
   DMA kicks still made); 6 / 7: 2 / 4 for 5; ff12_ncull.c)
   --dmaoff N (default 0; 1: the game thread's DMA-kick work cheaper - --cenv's per-REF sample hash, ff12_cenv.c) */
int ff12_vu1prof_opt, ff12_gsprof_opt, ff12_gsnull_opt;   /* (--gsnull: vita/ff12_gfxq.c) */
/* --vif1fast N / --vif1fastmask M (ff12_v1f.h) */
int ff12_vif1fast = -1, ff12_vif1fast_mask = -1, ff12_v1f_m = -1;
int ff12_v1f_init(void)
{
    if (ff12_v1f_m >= 0) return ff12_v1f_m;
    if (ff12_vif1fast < 0) { const char *e = getenv("FF12_VIF1FAST"); ff12_vif1fast = e ? atoi(e) : FF12_DEF_VIF1FAST; }
    if (ff12_vif1fast_mask < 0) { const char *e = getenv("FF12_VIF1FAST_MASK"); ff12_vif1fast_mask = e ? (int)strtol(e, NULL, 0) : FF12_DEF_VIF1FASTMASK; }
    ff12_v1f_m = ff12_vif1fast > 0 ? ff12_vif1fast_mask & V1F_ALL : 0;
    if (ff12_v1f_m)
        LOG("VIF1: --vif1fast %d (parts %d:%s%s%s%s%s%s)\n", ff12_vif1fast, ff12_v1f_m,
            ff12_v1f_m & V1F_PF ? " prefetch" : "", ff12_v1f_m & V1F_B2W ? " b2-walk-by-tags" : "",
            ff12_v1f_m & V1F_B2R ? " b2-records-in-ring" : "", ff12_v1f_m & V1F_B2K ? " b2-key-reuse" : "",
            ff12_v1f_m & V1F_CHK ? " chunk-serials" : "", ff12_v1f_m & V1F_UNPK ? " unpack-masks" : "");
    return ff12_v1f_m;
}
/* the CONFIG line (boot): the effective value of each switch of ff12_defaults.h, resolved as its own code resolves it
   (no side effects: nothing is set here). Forms: an option first, else FF12_X, else the default (cfg_o; FF12_X 1/0 as
   '1' or not: cfg_b); FF12_X first, else the option (cfg_e: options initialised to their default) */
static int cfg_o(int v, const char *n, int def) { const char *e = getenv(n); return v >= 0 ? v : e ? atoi(e) : def; }
static int cfg_b(int v, const char *n, int def) { const char *e = getenv(n); return v >= 0 ? v : e ? *e == '1' : def; }
static int cfg_e(int v, const char *n) { const char *e = getenv(n); return e ? atoi(e) : v > 0 ? v : 0; }
static void ff12_config(void)
{
    extern int ff12_clutbox, ff12_uinative, ff12_shufhle, ff12_texsnap;
    int ff12_shufhle_on(void);
    int gs_eff = ff12_gamespeed;                     /* --gamespeed N[@F]: as hle_pack_pace resolves it */
    long long gs_from = ff12_gamespeed_from;
    int cu_eff = cfg_o(ff12_catchup, "FF12_CATCHUP", FF12_DEF_CATCHUP);   /* --catchup K */
    if (gs_eff < 0) {
        const char *g = getenv("FF12_GAMESPEED");
        gs_eff = g ? atoi(g) : FF12_DEF_GAMESPEED;
        gs_from = g && strchr(g, '@') ? atoll(strchr(g, '@') + 1) : 0;
    }
    extern int ff12_gpu_rtsync, ff12_native_vs_opt, ff12_native2_opt, ff12_gpu_busy_opt, ff12_gpu_lazywt, ff12_texpool,
        ff12_gsmem, ff12_gpu_clutrun, ff12_gpu_keynorm, ff12_gpu_reint, ff12_intake, ff12_intake_mb,
        ff12_gpu_shuffle_opt, ff12_gpu_zalways_opt, ff12_native6e8_opt, ff12_gpu_onepass, ff12_texmgr, ff12_gpu_twopass,
        ff12_b2_opt, ff12_gpu_fontcache, ff12_gpu_glyphbatch, ff12_gpu_uppart, ff12_gpu_selfcopy, ff12_csm2ovl,
        ff12_n2neon_opt, ff12_lmask, ff12_gpu_shufsweep, ff12_cenv_opt,
        ff12_cenvn_opt, ff12_gpu_clutatlas, ff12_clutfast;
    const char *e = getenv("FF12_NATIVE_VS");
    int nvs = ff12_native_vs_opt >= 0 ? ff12_native_vs_opt != 0 : e ? strcmp(e, "1") == 0 : FF12_DEF_NATIVEVS;
    e = getenv("FF12_INTAKE_MB");
    int imb = ff12_intake_mb > 0 ? ff12_intake_mb : e ? atoi(e) : FF12_DEF_INTAKEMB;
    if (imb <= 0) imb = FF12_DEF_INTAKEMB;
    e = getenv("FF12_VIF1FAST_MASK");
    int vfm = ff12_vif1fast_mask >= 0 ? ff12_vif1fast_mask : e ? (int)strtol(e, NULL, 0) : FF12_DEF_VIF1FASTMASK;
#ifdef HLE_VITA
    extern int ff12_gpu_gxmcache, ff12_hwpal_opt, ff12_envdiag, ff12_envmip, ff12_rclip, ff12_envate, ff12_envsc, ff12_hrep, ff12_mipfix;
    char gxm[176];
    extern int ff12_cutz, ff12_miplod;
    snprintf(gxm, sizeof gxm, " gxmcache=%d hwpal=%d envdiag=%d%s envmip=%d rclip=%d envate=%d envsc=%d hrep=%d cutz=%d mipfix=%d miplod=%d",
             ff12_gpu_gxmcache, ff12_hwpal_opt, ff12_envdiag, ff12_envdiag ? "(DIAGNOSTIC)" : "", ff12_envmip, ff12_rclip,
             ff12_envate, ff12_envsc, ff12_hrep, ff12_cutz, ff12_mipfix, ff12_miplod);
#else
    const char *gxm = "";
#endif
#ifdef HLE_TRANSLATION
    /* --natx natives are made from the v0 translation's text (tools/ff12_natgen.py): in a program translated by an ABI
       back-end (v4: registers in locals, only the ABI registers in the context at calls) they break the game (host
       golden 4: stuck before the first scene; work/abi/ABI.md). v4 keeps every function's registers in locals anyway. */
    if (ff12_nat_on && strncmp(HLE_TRANSLATION, "v0", 2) != 0) {
        LOG("NATX: --natx %d ignored: the translation is %s, not v0 (the natives are v0 code)\n", ff12_nat_on, HLE_TRANSLATION);
        ff12_nat_on = 0;
    }
#endif
    int ff12_nfx_mode(void), ff12_e4rec_on(void), ff12_tf4_on(void);
    LOG("CONFIG: rtsync=%d nativevs=%d native2=%d gpubusy=%d gsthread=%d lazywt=%d texpool=%d gsmem=%d clutrun=%d "
        "keynorm=%d%s gpureint=%d intake=%d intakemb=%d shuffle=%d zalways=%d native6e8=%d gfxbatch=%d onepass=%d "
        "texmgr=%d twopass=%d b2=%d fontcache=%d glyphbatch=%d uppart=%d selfcopy=%d csm2ovl=%d vif1fast=%d "
        "vif1fastmask=%d n2neon=%d lmask=%d shufsweep=%d cenv=%d cenvn=%d c3=%d postn=%d clutatlas=%d dmaoff=%d cchar=%d cchar3=%d cchar3b=%d vif1cut=%d clutfast=%d fxmemo=%d rbdefer=%d dofrt=%d c3l=%d dstencil=%d clutbox=%d lazyup=%d silh=%d n2rn=%d uinative=%d twopass2=%d shufhle=%d texsnap=%d texgen=%d bcext=%d ncsp=%d natx=%d gamespeed=%d@%lld catchup=%d texfilt=%d nfx=%d e4rec=%d tf4=%d\n",
        ff12_gpu_rtsync, nvs, cfg_e(ff12_native2_opt, "FF12_NATIVE2"), ff12_gpu_busy_opt, ff12_gfxq_on,
        cfg_b(ff12_gpu_lazywt, "FF12_LAZYWT", FF12_DEF_LAZYWT), cfg_o(ff12_texpool, "FF12_TEXPOOL", FF12_DEF_TEXPOOL),
        cfg_o(ff12_gsmem, "FF12_GSMEM", FF12_DEF_GSMEM), cfg_b(ff12_gpu_clutrun, "FF12_CLUTRUN", FF12_DEF_CLUTRUN),
        cfg_b(ff12_gpu_keynorm, "FF12_KEYNORM", FF12_DEF_KEYNORM), gxm,
        cfg_o(ff12_gpu_reint, "FF12_GPUREINT", FF12_DEF_GPUREINT), cfg_o(ff12_intake, "FF12_INTAKE", FF12_DEF_INTAKE),
        imb, cfg_e(ff12_gpu_shuffle_opt, "FF12_SHUFFLE"), cfg_e(ff12_gpu_zalways_opt, "FF12_ZALWAYS"),
        cfg_e(ff12_native6e8_opt, "FF12_NATIVE6E8"), ff12_gfxq_batch, ff12_gpu_onepass,
        cfg_o(ff12_texmgr, "FF12_TEXMGR", FF12_DEF_TEXMGR), ff12_gpu_twopass, cfg_o(ff12_b2_opt, "FF12_B2", FF12_DEF_B2),
        cfg_o(ff12_gpu_fontcache, "FF12_FONTCACHE", FF12_DEF_FONTCACHE),
        cfg_o(ff12_gpu_glyphbatch, "FF12_GLYPHBATCH", FF12_DEF_GLYPHBATCH),
        cfg_b(ff12_gpu_uppart, "FF12_UPPART", FF12_DEF_UPPART), ff12_gpu_selfcopy,
        cfg_o(ff12_csm2ovl, "FF12_CSM2OVL", FF12_DEF_CSM2OVL), cfg_o(ff12_vif1fast, "FF12_VIF1FAST", FF12_DEF_VIF1FAST),
        vfm, cfg_e(ff12_n2neon_opt, "FF12_N2NEON"), cfg_o(ff12_lmask, "FF12_LMASK", FF12_DEF_LMASK),
        cfg_o(ff12_gpu_shufsweep, "FF12_SHUFSWEEP", FF12_DEF_SHUFSWEEP), cfg_o(ff12_cenv_opt, "FF12_CENV", FF12_DEF_CENV),
        cfg_o(ff12_cenvn_opt, "FF12_CENVN", FF12_DEF_CENVN),
        (ff12_gpu_c3_on(), ff12_c3), ff12_gpu_postn_on(), cfg_o(ff12_gpu_clutatlas, "FF12_CLUTATLAS", FF12_DEF_CLUTATLAS), ff12_dmaoff,
        cfg_o(ff12_cchar_opt, "FF12_CCHAR", FF12_DEF_CCHAR), cfg_o(ff12_cchar3_opt, "FF12_CCHAR3", FF12_DEF_CCHAR3),
        ff12_cchar3b_mode(), ff12_vif1cut(),
        cfg_o(ff12_clutfast, "FF12_CLUTFAST", FF12_DEF_CLUTFAST), ff12_gpu_fxmemo_on(), ff12_gpu_rbdefer_on(), (ff12_gpu_dofrt_on(), ff12_dofrt),
        (ff12_gpu_c3l_on(), ff12_c3l), (ff12_gpu_dstencil_on(), ff12_dstencil),
        cfg_o(ff12_clutbox, "FF12_CLUTBOX", FF12_DEF_CLUTBOX),
        (ff12_gpu_lazyup_on(), ff12_lazyup), cfg_o(ff12_silh_opt, "FF12_SILH", FF12_DEF_SILH), cfg_o(ff12_n2rn_opt, "FF12_N2RN", FF12_DEF_N2RN),
        cfg_o(ff12_uinative, "FF12_UINATIVE", FF12_DEF_UINATIVE), (ff12_gpu_twopass2_on(), ff12_twopass2), (ff12_shufhle_on(), ff12_shufhle),
        cfg_o(ff12_texsnap, "FF12_TEXSNAP", FF12_DEF_TEXSNAP), ff12_texgen_on(), ff12_bcext, ff12_ncsp, ff12_nat_on, gs_eff, gs_from, cu_eff,
        (ff12_gpu_texfilt_on(), ff12_texfilt), ff12_nfx_mode(), ff12_e4rec_on(), ff12_tf4_on());
    { extern int ff12_fog; LOG("CONFIG: fog=%d\n", ff12_fog); }
    { extern int ff12_pref, ff12_prefcen; if (ff12_pref || ff12_prefcen) LOG("CONFIG: pref=%d prefcen=%d\n", ff12_pref, ff12_prefcen); }   /* (lane PREF) */
    { extern int ff12_dfast; if (ff12_dfast < 0) { const char *e = getenv("FF12_DFAST"); ff12_dfast = e ? atoi(e) : FF12_DEF_DFAST; } LOG("CONFIG: dfast=%d (a DIRECT PACKED vertex tag in one go, as PATH1's gif_fast_any)\n", ff12_dfast); }
    { extern int ff12_gspath; extern int ff12_gspath_on(void); ff12_gspath_on(); LOG("CONFIG: gspath=%d (PACKED vertex triples straight into the GPU batch)\n", ff12_gspath); }
    { ff12_ring2_on(); LOG("CONFIG: ring2=%d (PATH1 vertex triples compact VIF1 -> GS)\n", ff12_ring2); }
    { extern int ff12_ncunk_on(void); LOG("CONFIG: ncunk=%d (NCUNK root-flag strip loop native)\n", ff12_ncunk_on()); }
}
#ifdef HLE_VITA
/* the core's Vita options this game defaults (defaults reset 2026-10-23; args.txt overrides them: --paced 0,
   --aspect 4:3, --snd 0); the core logs them as CONFIG core; --snd 1 (audio2 2026-11-03): game sound, core hle_snd.c; the core defaults --sndmask 0x70000 since core e424032 (the mixer may run on cores 0-2; device g5 n=3: dissolve f2000-2400 71.2 -> 81.2 %, Remora 70.8 -> 72.5 %) */
const char *hle_pack_default_args(void) { return "--paced 1 --aspect 16:9 --snd 1 --sndboost 0x10000104"; }   /* (raba: the boosted mixer between the game thread and the VIF1 / GS threads, --gfxprio) */
#endif
const char *ff12_kickprof_arg, *ff12_n2prof_arg;   /* --kickprof / --n2prof: FF12_KICKPROF / FF12_N2PROF's values */
int hle_pack_host_arg(int argc, char **argv, int *i)
{
    { extern int ff12_ap_arg(int, char **, int *); if (ff12_ap_arg(argc, argv, i)) return 1; }
    { extern int ff12_pstate_arg(int, char **, int *); if (ff12_pstate_arg(argc, argv, i)) return 1; }   /* (--pstate*, ff12_pstate.c) */   /* (--autopilot, ff12_autopilot.c) */
    { extern int ff12_credit_arg(int, char **, int *); if (ff12_credit_arg(argc, argv, i)) return 1; }   /* (--credit, ff12_credit.c) */
    if (!strcmp(argv[*i], "--vu1prof") && *i + 1 < argc) { ff12_vu1prof_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--b16v") && *i + 1 < argc) { extern int ff12_b16v; ff12_b16v = atoi(argv[++*i]); return 1; }   /* (lane B16V levers, ff12_nfx.c) */
    if (!strcmp(argv[*i], "--sv7") && *i + 1 < argc) { extern int ff12_sv7; ff12_sv7 = atoi(argv[++*i]); return 1; }   /* (lane SV7: unit 7429 as records, ff12_nfx.c) */
    if (!strcmp(argv[*i], "--e4n") && *i + 1 < argc) { extern int ff12_e4n; ff12_e4n = atoi(argv[++*i]); return 1; }   /* (lane RIBE4: E4 rings kept, ff12_nfx.c) */
    if (!strcmp(argv[*i], "--rib") && *i + 1 < argc) { extern int ff12_rib; ff12_rib = atoi(argv[++*i]); return 1; }   /* (lane RIBE4: fire ribbons as records, ff12_nrib.c) */
    if (!strcmp(argv[*i], "--x6lean") && *i + 1 < argc) { extern int ff12_x6lean; ff12_x6lean = atoi(argv[++*i]); return 1; }   /* (lane WROTH: the shadow projection's lean vertices, ff12_native6e8.c) */
    if (!strcmp(argv[*i], "--nrot") && *i + 1 < argc) { extern int ff12_nrot; ff12_nrot = atoi(argv[++*i]); return 1; }   /* (lane NROT: unit e114's rotated sprites as batched native triangles, ff12_nrot.c) */
    if (!strcmp(argv[*i], "--gfuse") && *i + 1 < argc) { extern int ff12_gfuse; ff12_gfuse = atoi(argv[++*i]); return 1; }   /* (lane GFUSE: generic two-pass fusion, ff12_gpu.c) */
    if (!strcmp(argv[*i], "--vflush") && *i + 1 < argc) { extern int ff12_vflush; ff12_vflush = atoi(argv[++*i]); return 1; }   /* (lane VFLUSH: units 9db7 / 7bae natively, ff12_vflush.c) */
    if (!strcmp(argv[*i], "--npart") && *i + 1 < argc) { extern int ff12_npart; ff12_npart = atoi(argv[++*i]); return 1; }   /* (lane NPART DEBUG: 7bae modes C / E as batched native triangles, ff12_vflush.c) */
    if (!strcmp(argv[*i], "--vfcap") && *i + 1 < argc) { void ff12_vfcap_parse(const char *); ff12_vfcap_parse(argv[++*i]); return 1; }   /* (lane VFLUSH DEBUG: capture for the host replay) */
    if (!strcmp(argv[*i], "--mflush") && *i + 1 < argc) { extern int ff12_mflush; ff12_mflush = atoi(argv[++*i]); return 1; }   /* (lane MFLUSH: unit b78e natively / as records, ff12_nfx.c) */
    if (!strcmp(argv[*i], "--sv8") && *i + 1 < argc) { extern int ff12_sv8; ff12_sv8 = atoi(argv[++*i]); return 1; }   /* (lane SV8: unit f42f as records, ff12_nfx.c) */
    if (!strcmp(argv[*i], "--xfdefer") && *i + 1 < argc) { extern int ff12_xfdefer; ff12_xfdefer = atoi(argv[++*i]); return 1; }   /* (lane FGAME, ff12_ncull.c) */
    if (!strcmp(argv[*i], "--btldrop") && *i + 1 < argc) { extern int ff12_btldrop; ff12_btldrop = atoi(argv[++*i]); return 1; }   /* (lane B16V DEBUG bound) */
    if (!strcmp(argv[*i], "--v1uskip") && *i + 1 < argc) { void ff12_v1uskip_parse(const char *); ff12_v1uskip_parse(argv[++*i]); return 1; }   /* (lane B16V DEBUG bound) */
    if (!strcmp(argv[*i], "--rtsync") && *i + 1 < argc) { ff12_gpu_rtsync = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gpu") && *i + 1 < argc) { ff12_gpu_disable = !atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--rtmem") && *i + 1 < argc) { ff12_gpu_rtmem = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gpunull") && *i + 1 < argc) { ff12_gpu_null = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--clutnat") && *i + 1 < argc) { extern int ff12_gpu_clutnat; ff12_gpu_clutnat = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fbprobe") && *i + 1 < argc) { extern int ff12_gpu_fbprobe; ff12_gpu_fbprobe = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gpubusy") && *i + 1 < argc) { extern int ff12_gpu_busy_opt; ff12_gpu_busy_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nativevs") && *i + 1 < argc) { extern int ff12_native_vs_opt; ff12_native_vs_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--native2") && *i + 1 < argc) { extern int ff12_native2_opt; ff12_native2_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--csm2ovl") && *i + 1 < argc) { extern int ff12_csm2ovl; ff12_csm2ovl = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--postn") && *i + 1 < argc) { extern int ff12_postn; ff12_postn = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fxmemo") && *i + 1 < argc) { extern int ff12_fxmemo; ff12_fxmemo = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--n2rn") && *i + 1 < argc) { ff12_n2rn_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--shufrec") && *i + 1 < argc) { extern int ff12_shufrec; ff12_shufrec = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--shuffast") && *i + 1 < argc) { extern int ff12_shuffast; ff12_shuffast = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--b2cpy") && *i + 1 < argc) { extern int ff12_b2cpy; ff12_b2cpy = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--b2swap") && *i + 1 < argc) { extern int ff12_b2swap; ff12_b2swap = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--e4rings") && *i + 1 < argc) { extern int ff12_e4rings; ff12_e4rings = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--e3skip") && *i + 1 < argc) { extern int ff12_e3skip; ff12_e3skip = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--n2b4") && *i + 1 < argc) { extern int ff12_n2b4_opt; ff12_n2b4_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--prec") && *i + 1 < argc) { extern int ff12_prec_opt; ff12_prec_opt = atoi(argv[++*i]); return 1; }   /* (lane PREC, ff12_prec.c) */
    if (!strcmp(argv[*i], "--e4rec") && *i + 1 < argc) { extern int ff12_e4rec; ff12_e4rec = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--texloop") && *i + 1 < argc) { extern int ff12_texloop; ff12_texloop = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dfast") && *i + 1 < argc) { extern int ff12_dfast; ff12_dfast = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gspath") && *i + 1 < argc) { extern int ff12_gspath; ff12_gspath = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ring2") && *i + 1 < argc) { ff12_ring2 = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ncunk") && *i + 1 < argc) { extern int ff12_ncunk_opt; ff12_ncunk_opt = atoi(argv[++*i]); return 1; }
    /* --ncunkt N (DEBUG, default 0): known character images forced onto the unknown-image path (ff12_cchar.c) */
    if (!strcmp(argv[*i], "--ncunkt") && *i + 1 < argc) { extern int ff12_ncunkt_opt; ff12_ncunkt_opt = (int)strtoul(argv[++*i], NULL, 0); return 1; }
    if (!strcmp(argv[*i], "--nfx") && *i + 1 < argc) { extern int ff12_nfx_opt; ff12_nfx_opt = atoi(argv[++*i]); return 1; }
    /* --v1bench N / --v1benchmask M / --v1benchfrom F (debug, vu1split): VU1 program forms timed in game (ff12_v1bench.c) */
    if (!strcmp(argv[*i], "--v1bench") && *i + 1 < argc) { extern int ff12_v1bench_opt; ff12_v1bench_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--v1benchmask") && *i + 1 < argc) { extern int ff12_v1benchmask_opt; ff12_v1benchmask_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--v1benchfrom") && *i + 1 < argc) { extern int ff12_v1benchfrom_opt; ff12_v1benchfrom_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--silh") && *i + 1 < argc) { ff12_silh_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--clutbox") && *i + 1 < argc) { extern int ff12_clutbox; ff12_clutbox = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gamespeed") && *i + 1 < argc) { gamespeed_parse(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--catchup") && *i + 1 < argc) { ff12_catchup = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--hudcut") && *i + 1 < argc) { extern int ff12_hudcut; ff12_hudcut = atoi(argv[++*i]); return 1; }   /* (ff12_ui.c) */
    if (!strcmp(argv[*i], "--uikick") && *i + 1 < argc) { extern int ff12_uikick; ff12_uikick = atoi(argv[++*i]); return 1; }   /* (ff12_shufhle.c) */
    if (!strcmp(argv[*i], "--uiskip") && *i + 1 < argc) { ff12_uiskip = atoi(argv[++*i]); return 1; }   /* (hudc debug bound) */
    if (!strcmp(argv[*i], "--uinat") && *i + 1 < argc) { extern int ff12_uinat_opt; ff12_uinat_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--uinat2") && *i + 1 < argc) { extern int ff12_uinat2_opt; ff12_uinat2_opt = atoi(argv[++*i]); return 1; }   /* (uinat3) */
    if (!strcmp(argv[*i], "--icostamp") && *i + 1 < argc) { extern int ff12_icostamp; ff12_icostamp = atoi(argv[++*i]); return 1; }   /* (ICONS) */
    if (!strcmp(argv[*i], "--uiup") && *i + 1 < argc) { extern int ff12_uiup_opt; ff12_uiup_opt = atoi(argv[++*i]); return 1; }   /* (uiup) */
    if (!strcmp(argv[*i], "--upall") && *i + 1 < argc) { extern int ff12_upall_opt; ff12_upall_opt = atoi(argv[++*i]); return 1; }   /* (D9, ff12_uinat.c) */
    if (!strcmp(argv[*i], "--upallchk") && *i + 1 < argc) { extern int ff12_upallchk_opt; ff12_upallchk_opt = atoi(argv[++*i]); return 1; }   /* (D9) */
    if (!strcmp(argv[*i], "--u5t") && *i + 1 < argc) { extern int ff12_u5t; ff12_u5t = atoi(argv[++*i]); return 1; }   /* (uinat5 debug time split, ff12_u5t.h) */
    if (!strcmp(argv[*i], "--pref") && *i + 1 < argc) { extern int ff12_pref; ff12_pref = atoi(argv[++*i]); return 1; }   /* (lane PREF, ff12_pref.c) */
    if (!strcmp(argv[*i], "--prefcen") && *i + 1 < argc) { extern int ff12_prefcen; ff12_prefcen = atoi(argv[++*i]); return 1; }   /* (lane PREF census, ff12_pref.c) */
    if (!strcmp(argv[*i], "--pftime") && *i + 1 < argc) { extern int ff12_pftime; ff12_pftime = atoi(argv[++*i]); return 1; }   /* (lane PFLUSH DEBUG timer, ff12_prec.c) */
    if (!strcmp(argv[*i], "--uix2") && *i + 1 < argc) { extern int ff12_uix2; ff12_uix2 = atoi(argv[++*i]); return 1; }   /* (uinat5 debug cost bound, ff12_uin5.c) */
    if (!strcmp(argv[*i], "--uiskipm") && *i + 1 < argc) { extern int ff12_uiskipm; ff12_uiskipm = atoi(argv[++*i]); return 1; }   /* (uinat census) */
    if (!strcmp(argv[*i], "--btlist") && *i + 1 < argc) { extern int ff12_btlist; ff12_btlist = atoi(argv[++*i]); return 1; }   /* (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--fcname") && *i + 1 < argc) { extern int ff12_fcname; ff12_fcname = atoi(argv[++*i]); return 1; }   /* (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--tgskip") && *i + 1 < argc) { extern uint64_t ff12_tgskip; ff12_tgskip = strtoull(argv[++*i], NULL, 16); return 1; }   /* (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--hudrv") && *i + 1 < argc) { extern int ff12_hudrv; ff12_hudrv = atoi(argv[++*i]); return 1; }   /* (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--chdbg") && *i + 1 < argc) { extern int ff12_chdbg; ff12_chdbg = atoi(argv[++*i]); return 1; }   /* (lane CH bounds) */
    if (!strcmp(argv[*i], "--chdirect") && *i + 1 < argc) { extern int ff12_chdirect; ff12_chdirect = atoi(argv[++*i]); return 1; }   /* (lane CH, ff12_gpu.c) */
    if (!strcmp(argv[*i], "--bui") && *i + 1 < argc) { extern int ff12_bui; ff12_bui = atoi(argv[++*i]); return 1; }   /* (lane BUI, ff12_gpu.c; exact) */
    if (!strcmp(argv[*i], "--bt") && *i + 1 < argc) { extern int ff12_bt; ff12_bt = atoi(argv[++*i]); return 1; }   /* (ff12_bt.h) */
    if (!strcmp(argv[*i], "--hudfam") && *i + 1 < argc) { extern int ff12_hudfam; ff12_hudfam = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--uinative") && *i + 1 < argc) { extern int ff12_uinative; ff12_uinative = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--twopass2") && *i + 1 < argc) { extern int ff12_twopass2; ff12_twopass2 = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--shufhle") && *i + 1 < argc) { extern int ff12_shufhle; ff12_shufhle = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--c3l") && *i + 1 < argc) { ff12_c3l = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dstencil") && *i + 1 < argc) { ff12_dstencil = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dofrt") && *i + 1 < argc) { extern int ff12_dofrt; ff12_dofrt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--texfilt") && *i + 1 < argc) { extern int ff12_texfilt; ff12_texfilt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--loudfb") && *i + 1 < argc) { ff12_loudfb = atoi(argv[++*i]); return 1; }   /* (ff12_loudfb.c) */
#ifdef HLE_VITA
    if (!strcmp(argv[*i], "--fmv") && *i + 1 < argc) { ff12_fmv_opt = atoi(argv[++*i]); return 1; }   /* (vita/ff12_fmv.c) */
    if (!strcmp(argv[*i], "--fmvfmt") && *i + 1 < argc) { extern int ff12_fmv_fmt; ff12_fmv_fmt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvrd") && *i + 1 < argc) { extern int ff12_fmv_rd; ff12_fmv_rd = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvwd") && *i + 1 < argc) { extern int ff12_fmv_wd; ff12_fmv_wd = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvprio") && *i + 1 < argc) { extern int ff12_fmv_prio; ff12_fmv_prio = (int)strtol(argv[++*i], NULL, 0); return 1; }
    if (!strcmp(argv[*i], "--fmvkill") && *i + 1 < argc) { extern int ff12_fmv_kill; ff12_fmv_kill = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvalloc") && *i + 1 < argc) { extern int ff12_fmv_alloc; ff12_fmv_alloc = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvaudwait") && *i + 1 < argc) { extern int ff12_fmv_audwait; ff12_fmv_audwait = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvaudq") && *i + 1 < argc) { extern int ff12_fmv_audq; ff12_fmv_audq = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvtest") && *i + 1 < argc) { extern int ff12_fmv_test[4]; sscanf(argv[++*i], "%d,%d,%d,%d", &ff12_fmv_test[0], &ff12_fmv_test[1], &ff12_fmv_test[2], &ff12_fmv_test[3]); return 1; }
    if (!strcmp(argv[*i], "--fmvhold") && *i + 1 < argc) { extern int ff12_fmv_hold; ff12_fmv_hold = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvaud") && *i + 1 < argc) { extern int ff12_fmv_aud; ff12_fmv_aud = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvas") && *i + 1 < argc) { extern int ff12_fmv_as; ff12_fmv_as = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvgo") && *i + 1 < argc) { extern int ff12_fmv_go; ff12_fmv_go = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvpre") && *i + 1 < argc) { extern int ff12_fmv_pre; ff12_fmv_pre = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvthr") && *i + 1 < argc) { extern int ff12_fmv_thr; ff12_fmv_thr = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fmvskipup") && *i + 1 < argc) { extern int ff12_fmv_skipup; ff12_fmv_skipup = atoi(argv[++*i]); return 1; }
#endif
    if (!strcmp(argv[*i], "--pinkfb") && *i + 1 < argc) { ff12_pinkfb = atoi(argv[++*i]); return 1; }   /* (ff12_loudfb.h: 1 GPU layer, 2 original ran) */
    if (!strcmp(argv[*i], "--uifam2") && *i + 1 < argc) { extern int ff12_uifam2; ff12_uifam2 = atoi(argv[++*i]); return 1; }   /* (ff12_ui.c) */
    if (!strcmp(argv[*i], "--uifam3") && *i + 1 < argc) { extern int ff12_uifam3; ff12_uifam3 = atoi(argv[++*i]); LOG("UI: --uifam3 %d: the menu expander's kicks known by program unit\n", ff12_uifam3); return 1; }   /* (lboard2: ff12_ui.c) */
    if (!strcmp(argv[*i], "--uicull") && *i + 1 < argc) { extern int ff12_uicull; ff12_uicull = atoi(argv[++*i]); return 1; }   /* (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--bbdbg") && *i + 1 < argc) { extern int ff12_bbdbg; ff12_bbdbg = atoi(argv[++*i]); return 1; }   /* (lane BB, ff12_gpu.c; DEBUG bounds) */
    if (!strcmp(argv[*i], "--puff") && *i + 1 < argc) { extern int ff12_puff; ff12_puff = atoi(argv[++*i]); return 1; }   /* (lane PUFF, ff12_gpu.c) */
    if (!strcmp(argv[*i], "--bbdbgf") && *i + 1 < argc) { extern int ff12_bbdbgf; ff12_bbdbgf = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gscull") && *i + 1 < argc) { extern int ff12_gscull; ff12_gscull = atoi(argv[++*i]); return 1; }   /* (lane INTRO, ff12_gpu.c; exact) */
    if (!strcmp(argv[*i], "--direct0") && *i + 1 < argc) { extern int ff12_direct0; ff12_direct0 = atoi(argv[++*i]); return 1; }   /* (ff12_vif1.c) */
    if (!strcmp(argv[*i], "--ui6") && *i + 1 < argc) { extern int ff12_ui6; ff12_ui6 = atoi(argv[++*i]); return 1; }   /* (lane UI6, ff12_gpu.c) */
    if (!strcmp(argv[*i], "--tf4") && *i + 1 < argc) { extern int ff12_tf4; ff12_tf4 = atoi(argv[++*i]); return 1; }   /* (ff12_gpu.c, ff12_tf4.h) */
    if (!strcmp(argv[*i], "--tfrows") && *i + 1 < argc) { extern int ff12_tfrows; ff12_tfrows = atoi(argv[++*i]); return 1; }   /* (ff12_gpu.c) */
#ifdef HLE_VITA
    if (!strcmp(argv[*i], "--tfbench") && *i + 1 < argc) { extern int ff12_tfbench; ff12_tfbench = atoi(argv[++*i]); return 1; }
#endif
    if (!strcmp(argv[*i], "--lazyup") && *i + 1 < argc) { extern int ff12_lazyup; ff12_lazyup = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--rbdefer") && *i + 1 < argc) { extern int ff12_gpu_rbdefer; ff12_gpu_rbdefer = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--lmask") && *i + 1 < argc) { extern int ff12_lmask; ff12_lmask = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--c3") && *i + 1 < argc) { ff12_c3 = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--n2neon") && *i + 1 < argc) { extern int ff12_n2neon_opt; ff12_n2neon_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--n2neonchk") && *i + 1 < argc) { extern int ff12_n2neonchk_opt; ff12_n2neonchk_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--native6e8") && *i + 1 < argc) { extern int ff12_native6e8_opt; ff12_native6e8_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--shufsweep") && *i + 1 < argc) { extern int ff12_gpu_shufsweep; ff12_gpu_shufsweep = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--shuffle") && *i + 1 < argc) { extern int ff12_gpu_shuffle_opt; ff12_gpu_shuffle_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--c3pg") && *i + 1 < argc) { extern int ff12_c3pg; ff12_c3pg = atoi(argv[++*i]); return 1; }   /* (lane LMASK2: the 128 mask's pages, ff12_gpu.c) */
    if (!strcmp(argv[*i], "--shadows") && *i + 1 < argc) { extern int ff12_shadows; ff12_shadows = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--zalways") && *i + 1 < argc) { extern int ff12_gpu_zalways_opt; ff12_gpu_zalways_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--lazyrd") && *i + 1 < argc) { extern int gs_lazyrd; gs_lazyrd = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--lazywt") && *i + 1 < argc) { extern int ff12_gpu_lazywt; ff12_gpu_lazywt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--texpool") && *i + 1 < argc) { extern int ff12_texpool; ff12_texpool = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fontcache") && *i + 1 < argc) { extern int ff12_gpu_fontcache; ff12_gpu_fontcache = atoi(argv[++*i]); return 1; }
    /* --texsnap N (host FF12_TEXSNAP; default 0; exact): font-cache pages kept by their whole pending sequence (ff12_gpu.c); 2: check only */
    if (!strcmp(argv[*i], "--texsnap") && *i + 1 < argc) { extern int ff12_texsnap; ff12_texsnap = atoi(argv[++*i]); return 1; }
    /* --texgen N (host FF12_TEXGEN=N, =check: 2; default 0; exact): --intake's compare skipped for uploads of EE data no
       stamped write touched since the copy's (ff12_texgen.h); 2: host check (compared anyway, mismatches reported);
       --texgenmin N: uploads of N bytes or less always compared (1024); --texgenverify N: every Nth skip compared (64) */
    if (!strcmp(argv[*i], "--texgen") && *i + 1 < argc) { ff12_texgen = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--natx") && *i + 1 < argc) { extern int ff12_nat_on; ff12_nat_on = atoi(argv[++*i]); return 1; }   /* (ff12_natx.c) */
    if (!strcmp(argv[*i], "--texgenmin") && *i + 1 < argc) { ff12_texgen_min = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--texgenverify") && *i + 1 < argc) { ff12_texgen_verify = atoi(argv[++*i]); return 1; }
    /* --dmaimg N (host FF12_DMAIMG; default FF12_DEF_DMAIMG): REF'd DIRECT data handed to the VIF1 thread by reference
       (ff12_dmaimg.h); 2: check (copied and compared; host: the simulated-lag checker); --dmaimgmin N bytes (1040);
       --dmaimgverify N (64); --dmaimgage N (2); --dmaimgq N: by reference only while ring 1 holds at most N KB not yet
       taken (256; 0: no limit) */
    if (!strcmp(argv[*i], "--dmaimg") && *i + 1 < argc) { ff12_dmaimg = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dmaimgmin") && *i + 1 < argc) { ff12_dmaimg_min = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dmaimgverify") && *i + 1 < argc) { ff12_dmaimg_verify = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dmaimgage") && *i + 1 < argc) { ff12_dmaimg_age = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dmaimgq") && *i + 1 < argc) { ff12_dmaimg_q = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dmaimgresvif") && *i + 1 < argc) { extern int ff12_dmaimg_resvif; ff12_dmaimg_resvif = atoi(argv[++*i]); return 1; }   /* (batch 8 GT2) */
    if (!strcmp(argv[*i], "--dmaimgres") && *i + 1 < argc) { ff12_dmaimg_res = atoi(argv[++*i]); return 1; }   /* (batch 8 G2, ff12_dmaimg.h) */
    if (!strcmp(argv[*i], "--dmaimgslack") && *i + 1 < argc) { extern int ff12_dmaimg_slack; ff12_dmaimg_slack = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--dmaimgbehind") && *i + 1 < argc) { int v = atoi(argv[++*i]); ff12_dmaimg_behind = v < 0 ? 0 : v > 14 ? 14 : v; return 1; }   /* (batch 3 I1) */
    if (!strcmp(argv[*i], "--dmaimgcool") && *i + 1 < argc) { const char *v = argv[++*i], *k = strchr(v, ','); ff12_dmaimg_cool = atoi(v); if (k) ff12_dmaimg_coolus = atoi(k + 1); return 1; }
    if (!strcmp(argv[*i], "--glyphbatch") && *i + 1 < argc) { extern int ff12_gpu_glyphbatch; ff12_gpu_glyphbatch = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--clutatlas") && *i + 1 < argc) { extern int ff12_gpu_clutatlas; ff12_gpu_clutatlas = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--upskip") && *i + 1 < argc) { extern int ff12_upskip; ff12_upskip = atoi(argv[++*i]); return 1; }
    /* --clutfast N (ff12_gs.c clut_load; default 0, host FF12_CLUTFAST=N): 1 CLUT loads that change nothing and CLUT
       loads from a place nothing wrote since taken without the compare / the read; 2 checks them (CLUTFAST lines) */
    if (!strcmp(argv[*i], "--clutfast") && *i + 1 < argc) { extern int ff12_clutfast; ff12_clutfast = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--rtcover") && *i + 1 < argc) { extern int ff12_gpu_rtcover; ff12_gpu_rtcover = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--uppart") && *i + 1 < argc) { extern int ff12_gpu_uppart; ff12_gpu_uppart = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--selfcopy") && *i + 1 < argc) { extern int ff12_gpu_selfcopy; ff12_gpu_selfcopy = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--scshare") && *i + 1 < argc) { extern int ff12_gpu_scshare; ff12_gpu_scshare = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fog") && *i + 1 < argc) { extern int ff12_fog; ff12_fog = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--k4clut") && *i + 1 < argc) { extern int ff12_k4clut; ff12_k4clut = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--c3clip") && *i + 1 < argc) { extern int ff12_c3clip; ff12_c3clip = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--x6kick") && *i + 1 < argc) { extern int ff12_x6kick_opt; ff12_x6kick_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--x6cull") && *i + 1 < argc) { extern int ff12_x6cull_opt; ff12_x6cull_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--shufrun") && *i + 1 < argc) { extern int ff12_shufrun; ff12_shufrun = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--c3gt") && *i + 1 < argc) { extern int ff12_c3gt; ff12_c3gt = atoi(argv[++*i]); return 1; }   /* (lane LMASK3) */
    if (!strcmp(argv[*i], "--c3half") && *i + 1 < argc) { extern int ff12_c3half; ff12_c3half = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--intake") && *i + 1 < argc) { ff12_intake = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--intakemb") && *i + 1 < argc) { ff12_intake_mb = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--intakemin") && *i + 1 < argc) { ff12_intake_min = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--intakepaths") && *i + 1 < argc) { ff12_intake_paths = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--texmgr") && *i + 1 < argc) { ff12_texmgr = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--intakecmp") && *i + 1 < argc) { extern int ff12_intake_cmp; ff12_intake_cmp = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gsmem") && *i + 1 < argc) { extern int ff12_gsmem; ff12_gsmem = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gpureint") && *i + 1 < argc) { extern int ff12_gpu_reint; ff12_gpu_reint = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--vif1prof") && *i + 1 < argc) {
        if (!ff12_v1p_parse(argv[++*i])) LOG("--vif1prof %s: not understood (<from>:<frames>[,<from>:<frames>...])\n", argv[*i]);
        return 1;
    }
    if (!strcmp(argv[*i], "--kickprof") && *i + 1 < argc) { ff12_kickprof_arg = argv[++*i]; return 1; }
    if (!strcmp(argv[*i], "--gsprog") && *i + 1 < argc) {
        if (!ff12_gsp_parse(argv[++*i])) LOG("--gsprog %s: not understood (<from>:<frames>[,<from>:<frames>...])\n", argv[*i]);
        return 1;
    }
    if (!strcmp(argv[*i], "--gpuprof") && *i + 1 < argc) { ff12_gsp_gpuprof = atoi(argv[++*i]); return 1; }
#ifdef HLE_VITA                                    /* (--fxfb: the GXM back-end only; the host GL one has none) */
    if (!strcmp(argv[*i], "--fxfb") && *i + 1 < argc) { extern int ff12_gpu_fxfb; ff12_gpu_fxfb = atoi(argv[++*i]); return 1; }
    /* --tsself N (lane INTRO, default 0; NOT exact, effects only): texture-space self-sampling draws share a copy (vita/ff12_gpu_gxm.c) */
    /* --bbvbox 1 (lane BB, default 0; exact): a GS draw's vertex boxes made once per back-end draw (vita/ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--bbvbox") && *i + 1 < argc) { extern int ff12_bbvbox; ff12_bbvbox = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--tsself") && *i + 1 < argc) { extern int ff12_tsself; ff12_tsself = atoi(argv[++*i]); return 1; }
    /* --du2test N (debug, default 0; ff12_gpu_gxm.c): bit 1 every character batch takes a self copy first (the path of
       the tester's crash 1116), bit 2 that copy with the old save (du2 only: the guard's DU2 line, no crash) */
    if (!strcmp(argv[*i], "--du2test") && *i + 1 < argc) { extern int ff12_du2test; ff12_du2test = atoi(argv[++*i]); return 1; }
    /* --msaa N (default 0; 2, 4): multisampled 3D scenes, resolved to 1x targets (ff12_gpu_gxm.c). A multisampled scene
       cannot read the target, so the soft shadows' DATE darkens move to the stencil: --dstencil 2 unless given */
    if (!strcmp(argv[*i], "--msaa") && *i + 1 < argc) {
        extern int ff12_gpu_msaa, ff12_dstencil;
        ff12_gpu_msaa = atoi(argv[++*i]);
        if (ff12_gpu_msaa >= 2 && ff12_dstencil < 0) ff12_dstencil = 2;
        return 1;
    }
#endif
    if (!strcmp(argv[*i], "--gspcls") && *i + 1 < argc) { ff12_gsp_cls = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--eeprof") && *i + 1 < argc) { ff12_eep_hz = atoi(argv[++*i]); return 1; }   /* (Vita, ff12_eep.h) */
    if (!strcmp(argv[*i], "--b1d") && *i + 1 < argc) { extern int ff12_b1d; ff12_b1d = atoi(argv[++*i]); return 1; }   /* (batch 1 lane D, ff12_ngrid.c) */
    if (!strcmp(argv[*i], "--ngrid") && *i + 1 < argc) { extern int ff12_ngrid; ff12_ngrid = atoi(argv[++*i]); return 1; }   /* (gthread: ff12_ngrid.c) */
    { extern int ff12_b5j_arg(int, char **, int *); if (ff12_b5j_arg(argc, argv, i)) return 1; }   /* (batch 5 lane J: --gridfast / --colfast / --ptfast, ff12_ngrid.c) */
    if ((!strcmp(argv[*i], "--iopc1auto") || !strcmp(argv[*i], "--iopc1hi") || !strcmp(argv[*i], "--iopc1lo")) && *i + 1 < argc) {   /* (GTHREAD, Vita: vita/ff12_netlog_hb.c - S10's mode by load) */
        extern int ff12_iopc1auto __attribute__((weak)), ff12_iopc1hi __attribute__((weak)), ff12_iopc1lo __attribute__((weak));
        const char *a = argv[*i]; int *p = a[7] == 'a' ? &ff12_iopc1auto : a[7] == 'h' ? &ff12_iopc1hi : &ff12_iopc1lo;
        int v = atoi(argv[++*i]); if (p) *p = v; return 1;
    }
    if (!strcmp(argv[*i], "--eespin") && *i + 1 < argc) { extern int ff12_eespin_us; ff12_eespin_us = atoi(argv[++*i]); return 1; }   /* (gthread, Vita: ff12_dmaimg.c) */
    if (!strcmp(argv[*i], "--gsspin") && *i + 1 < argc) { extern int ff12_gsspin_us; ff12_gsspin_us = atoi(argv[++*i]); return 1; }   /* (gthread, Vita: vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--eeproflite") && *i + 1 < argc) { ff12_eep_lite = atoi(argv[++*i]); return 1; }   /* (Vita, ff12_eep.h) */
    if (!strcmp(argv[*i], "--eeproftop") && *i + 1 < argc) { ff12_eep_top = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--eepprod") && *i + 1 < argc) { extern int ff12_eep_prod __attribute__((weak)); if (&ff12_eep_prod) ff12_eep_prod = atoi(argv[++*i]); else ++*i; return 1; }
    if (!strcmp(argv[*i], "--statthread") && *i + 1 < argc) { extern int hle_x_set(const char *, int); hle_x_set("statthread", atoi(argv[++*i])); return 1; }   /* (core x_statthread: the Vita status update off the emulator thread) */
    if (!strcmp(argv[*i], "--heapchk") && *i + 1 < argc) { extern int hle_x_set(const char *, int); hle_x_set("heapchk", atoi(argv[++*i])); return 1; }   /* (core x_heapchk: the Vita low-heap guard every Nth vblank) */
    if (!strcmp(argv[*i], "--eeprofguest") && *i + 1 < argc) { ff12_eep_guest = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--eeprofguestloops") && *i + 1 < argc) { ff12_eep_guest_loops = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--eeprofloops") && *i + 1 < argc) { ff12_eep_loops = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--spufast") && *i + 1 < argc) { extern int hle_x_set(const char *, int); hle_x_set("spufast", atoi(argv[++*i])); return 1; }   /* (core hle_spu2.c: x_spufast) */
    if (!strcmp(argv[*i], "--qkgs") && *i + 1 < argc) { extern int ff12_qkgs; ff12_qkgs = atoi(argv[++*i]); LOG("GS: --qkgs %d\n", ff12_qkgs); return 1; }   /* (lane QKGS) */
    if (!strcmp(argv[*i], "--storelag") && *i + 1 < argc) { ff12_storelag = atoi(argv[++*i]); LOG("GS: --storelag %d\n", ff12_storelag); return 1; }   /* (vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--ncpf") && *i + 1 < argc) { extern int ff12_ncpf; ff12_ncpf = atoi(argv[++*i]); return 1; }   /* (raba: ff12_nchar.c) */
#ifdef HLE_VITA
    if (!strcmp(argv[*i], "--gfxprio") && *i + 1 < argc) { extern int ff12_gfxprio; ff12_gfxprio = (int)strtol(argv[++*i], NULL, 0); return 1; }   /* (raba: vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--ringcpy") && *i + 1 < argc) { extern int ff12_ringcpy; ff12_ringcpy = atoi(argv[++*i]); return 1; }   /* (raba: vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--membench") && *i + 1 < argc) { extern int ff12_membench; ff12_membench = atoi(argv[++*i]); return 1; }   /* (raba: vita/ff12_gfxq.c, debug) */
#endif
    if (!strcmp(argv[*i], "--gfxspin") && *i + 1 < argc) { ff12_gfxq_spin = atoi(argv[++*i]); return 1; }   /* (vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--gfxqkb") && *i + 1 < argc) { ff12_gfxq_kb = atoi(argv[++*i]); return 1; }   /* (vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--ncsp") && *i + 1 < argc) { extern int ff12_ncsp; ff12_ncsp = atoi(argv[++*i]); return 1; }   /* (ff12_ncull.c) */
    if (!strcmp(argv[*i], "--bcbench") && *i + 1 < argc) { extern int ff12_bcbench; ff12_bcbench = atoi(argv[++*i]); return 1; }   /* (debug: ff12_vu0cull.c) */
    if (!strcmp(argv[*i], "--bcext") && *i + 1 < argc) { ff12_bcext = atoi(argv[++*i]); return 1; }   /* (ff12_vu0cull.c) */
    if (!strcmp(argv[*i], "--vu0cull") && *i + 1 < argc) { extern int ff12_vu0cull_on; ff12_vu0cull_on = atoi(argv[++*i]); return 1; }   /* (ff12_vu0cull.c) */
    if (!strcmp(argv[*i], "--ncull") && *i + 1 < argc) { extern int ff12_ncull_on; ff12_ncull_on = atoi(argv[++*i]); return 1; }   /* (ff12_ncull.c) */
    if (!strcmp(argv[*i], "--dmaoff") && *i + 1 < argc) { ff12_dmaoff = atoi(argv[++*i]); return 1; }   /* (ff12_cenv.h) */
    if (!strcmp(argv[*i], "--cpycen") && *i + 1 < argc) { extern int ff12_cpycen; ff12_cpycen = atoi(argv[++*i]); return 1; }   /* (lane MENU census) */
    if (!strcmp(argv[*i], "--gspskip") && *i + 1 < argc) {
        if (!ff12_gsp_parse_skip(argv[++*i])) LOG("--gspskip %s: not understood (<img hex>@<entry hex>[,...])\n", argv[*i]);
        return 1;
    }
    if (!strcmp(argv[*i], "--n2prof") && *i + 1 < argc) { ff12_n2prof_arg = argv[++*i]; return 1; }
    if (!strcmp(argv[*i], "--gsprof") && *i + 1 < argc) { ff12_gsprof_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gsnull") && *i + 1 < argc) { ff12_gsnull_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gsthread") && *i + 1 < argc) { ff12_gfxq_on = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--onepass") && *i + 1 < argc) { extern int ff12_gpu_onepass; ff12_gpu_onepass = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--twopass") && *i + 1 < argc) { extern int ff12_gpu_twopass; ff12_gpu_twopass = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gfxbatch") && *i + 1 < argc) { ff12_gfxq_batch = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--c3lazy") && *i + 1 < argc) { extern int ff12_c3lazy_opt; ff12_c3lazy_opt = atoi(argv[++*i]); return 1; }
    /* --pstl F0[:N] / --psrh F[,F...] (lane PS, debug: the present timeline / the device in-step RAM hash; vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--pstl") && *i + 1 < argc) { const char *v = argv[++*i]; ff12_pstl_f0 = atoi(v); const char *c = strchr(v, ':'); if (c) ff12_pstl_n = atoi(c + 1); LOG("PSTL: --pstl from f%d, %d presents\n", ff12_pstl_f0, ff12_pstl_n); return 1; }
    if (!strcmp(argv[*i], "--psrh") && *i + 1 < argc) { const char *v = argv[++*i]; ff12_psrh_n = 0; while (v && *v && ff12_psrh_n < 8) { ff12_psrh_at[ff12_psrh_n++] = atoll(v); v = strchr(v, ','); if (v) v++; } return 1; }
    if (!strcmp(argv[*i], "--menu30") && *i + 1 < argc) { extern int ff12_menu30; ff12_menu30 = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--m30gs") && *i + 1 < argc) { extern int ff12_m30gs; ff12_m30gs = atoi(argv[++*i]); return 1; }   /* (ff12_gs.c) */
    if (!strcmp(argv[*i], "--pskip") && *i + 1 < argc) { ff12_pskip = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gqahead") && *i + 1 < argc) { ff12_gq_ahead = atoi(argv[++*i]); if (ff12_gq_ahead < 1) ff12_gq_ahead = 1; if (ff12_gq_ahead > 4) ff12_gq_ahead = 4; LOG("GQ: --gqahead %d: presents the game may queue before it waits\n", ff12_gq_ahead); return 1; }
    if (!strcmp(argv[*i], "--vif1fast") && *i + 1 < argc) { ff12_vif1fast = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--vif1chunkmb") && *i + 1 < argc) { ff12_v1f_chunk_mb = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--vif1pf") && *i + 1 < argc) { extern int ff12_v1f_pfdist; ff12_v1f_pfdist = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--v1mem") && *i + 1 < argc) { ff12_v1mem = atoi(argv[++*i]); return 1; }   /* (debug, ff12_v1p.h) */
    if (!strcmp(argv[*i], "--rtprof") && *i + 1 < argc) {   /* (rthreads, debug: the render threads sampled, ff12_v1p.c) */
        extern int ff12_rtprof, ff12_bt_samp;
        ff12_rtprof = atoi(argv[++*i]);
        ff12_bt_samp = ff12_rtprof > 0;
        return 1;
    }
    if (!strcmp(argv[*i], "--vif1fastmask") && *i + 1 < argc) { ff12_vif1fast_mask = (int)strtol(argv[++*i], NULL, 0); return 1; }
    if (!strcmp(argv[*i], "--vif1unpk") && *i + 1 < argc) { extern int ff12_vif1_unpk_slow; ff12_vif1_unpk_slow = !atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--vif1fifo") && *i + 1 < argc) { extern int ff12_vif1_fifo_copy; ff12_vif1_fifo_copy = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--fsvar") && *i + 1 < argc) { extern int ff12_gpu_fsvar; ff12_gpu_fsvar = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--keynorm") && *i + 1 < argc) { extern int ff12_gpu_keynorm; ff12_gpu_keynorm = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--clutrun") && *i + 1 < argc) { extern int ff12_gpu_clutrun; ff12_gpu_clutrun = atoi(argv[++*i]); return 1; }
    /* --dronce N (lane MENU3; default 0): a target's draws equal to another's replaced by one copy of it (ff12_gpu_gxm.c,
       ff12_dronce.h; the host GL back-end: a census only) */
    if (!strcmp(argv[*i], "--dronce") && *i + 1 < argc) { extern int ff12_dronce; ff12_dronce = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--droncelog") && *i + 1 < argc) { extern int ff12_dronce_lf; ff12_dronce_lf = atoi(argv[++*i]); return 1; }
#ifdef HLE_VITA
    { extern int ff12_b2b_arg(const char *, const char *); if (*i + 1 < argc && ff12_b2b_arg(argv[*i], argv[*i + 1])) { ++*i; return 1; } }   /* (batch 2 lane B switches, vita/ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--gxmcache") && *i + 1 < argc) { extern int ff12_gpu_gxmcache; ff12_gpu_gxmcache = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--hwpal") && *i + 1 < argc) { extern int ff12_hwpal_opt; ff12_hwpal_opt = atoi(argv[++*i]); return 1; }
    /* --twsame 1 (MN1, lane MENU; default 0): a busy texture part write equal to the texture's copy is not made (ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--twsame") && *i + 1 < argc) { extern int ff12_twsame; ff12_twsame = atoi(argv[++*i]); return 1; }
    /* --gspbe 1 (debug, with --gsprog): the back-end's time by part per source (sceGxm waits; ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--gspbe") && *i + 1 < argc) { extern int ff12_gspbe; ff12_gspbe = atoi(argv[++*i]); return 1; }
    /* --rclip N (default 0): scissors aligned to N pixels by the region clip, not the shader's discard (ff12_gpu_gxm.c) */
    /* --shot f1,f2,... (Vita): those frames' pictures as shot_<frame>.ppm in the data folder */
    if (!strcmp(argv[*i], "--shot") && *i + 1 < argc) {
        const char *a = argv[++*i];
        while (a && *a && shot_n < 64) { shot_at[shot_n++] = atoll(a); a = strchr(a, ','); if (a) a++; }
        return 1;
    }
    if (!strcmp(argv[*i], "--fmvphy") && *i + 1 < argc) { extern int ff12_fmv_phy; ff12_fmv_phy = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gfxstack") && *i + 1 < argc) { extern int ff12_gfxstack_kb; int v = atoi(argv[++*i]); if (v >= 256 && v <= 4096) ff12_gfxstack_kb = v; return 1; }
    if (!strcmp(argv[*i], "--shheapmb") && *i + 1 < argc) { extern int ff12_shheapmb; int v = atoi(argv[++*i]); if (v == 8 || v == 16 || v == 24) ff12_shheapmb = v; return 1; }
    /* --texheapmb N (TEST, default 0 = 40): the textures heap's size in MB (4-40); a small one fills on a short golden
       the way a long stay in one area fills the full one (heads 2026-11-30: the overflow paths tested on replays) */
    if (!strcmp(argv[*i], "--texheapmb") && *i + 1 < argc) { extern int ff12_texheapmb; int v = atoi(argv[++*i]); if (v >= 4 && v <= 40) ff12_texheapmb = v; return 1; }
    if (!strcmp(argv[*i], "--texheap2") && *i + 1 < argc) { extern int ff12_texheap2; ff12_texheap2 = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--drawlog") && *i + 1 < argc) { extern long long ff12_dl_f0, ff12_dl_f1; sscanf(argv[++*i], "%lld:%lld", &ff12_dl_f0, &ff12_dl_f1); return 1; }
    if (!strcmp(argv[*i], "--flickmon") && *i + 1 < argc) { sscanf(argv[++*i], "%lld:%lld", &fm_f0, &fm_f1); return 1; }
    if (!strcmp(argv[*i], "--shottag") && *i + 1 < argc) { snprintf(shot_tag, sizeof shot_tag, "%s", argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--rclip") && *i + 1 < argc) { extern int ff12_rclip; ff12_rclip = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--bshade") && *i + 1 < argc) { extern int ff12_bshade; ff12_bshade = atoi(argv[++*i]); return 1; }   /* (batch 19 BSHADE, ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--ustq") && *i + 1 < argc) { extern int ff12_ustq; ff12_ustq = atoi(argv[++*i]); return 1; }   /* (batch 20 USTQ, ff12_gpu.c / ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--fsdiag") && *i + 1 < argc) { extern int ff12_fsdiag; ff12_fsdiag = atoi(argv[++*i]); return 1; }   /* (batch 11 FS, ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--fscen") && *i + 1 < argc) { extern long long ff12_fscen_f0, ff12_fscen_f1; sscanf(argv[++*i], "%lld:%lld", &ff12_fscen_f0, &ff12_fscen_f1); return 1; }
    /* --msaavp N (default 4): a multisampled scene: 4 the viewport moved and the GS-vertex draws' attributes taken back (UI as 1x), 1 the viewport moved, 3 edge triangles carried (ff12_gpu_gxm.c; 0: none) */
    if (!strcmp(argv[*i], "--msaavp4") && *i + 1 < argc) { extern int ff12_msaavp4; ff12_msaavp4 = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--msaavp") && *i + 1 < argc) { extern int ff12_msaavp; ff12_msaavp = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gscol") && *i + 1 < argc) { extern int ff12_gscol; ff12_gscol = atoi(argv[++*i]); return 1; }   /* (batch 19 GSCOL, ff12_gpu_gxm.c) */
    /* --seamcen N (default 1): MSAA edge pixels' texture coordinates at the centroid (bit 2: colour too; ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--seamcen") && *i + 1 < argc) { extern int ff12_seamcen; ff12_seamcen = atoi(argv[++*i]); return 1; }
#endif
    /* --cbdiag 1 (diagnostic): why character records do not join a batch, sub-draws with the same uniforms (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--cbdiag") && *i + 1 < argc) { extern int ff12_cbdiag; ff12_cbdiag = atoi(argv[++*i]); return 1; }
    /* --charbatch N: 1 the characters' chunk indices from the character memory and (sceGxm) their sub-draws from uniform blocks of our own, merged where their uniforms are the
       same, and the chunks' indices from the character memory; 0 as before (the A/B switch; ff12_gpu.c) */
    if (!strcmp(argv[*i], "--charbatch") && *i + 1 < argc) { extern int ff12_charbatch; ff12_charbatch = atoi(argv[++*i]); return 1; }
    /* --charrec N: 1 character (kind 4) batches drawn with the last full flushes' kept states (B2's fast flush with
       several states, a target sampled too); 0 as before (ff12_gpu.c, charrec) */
    { extern int ff12_b4b_arg(const char *, const char *); if (*i + 1 < argc && ff12_b4b_arg(argv[*i], argv[*i + 1])) { ++*i; return 1; } }   /* (batch 4 lane B switches, ff12_b2.c) */
    { extern int ff12_b3hi_arg(const char *, const char *); if (*i + 1 < argc && ff12_b3hi_arg(argv[*i], argv[*i + 1])) { ++*i; return 1; } }   /* (batch 3 lane HI switches, ff12_uinat.c) */
    { extern int ff12_gpu_b1a_arg(const char *a, const char *v); if (*i + 1 < argc && ff12_gpu_b1a_arg(argv[*i], argv[*i + 1])) { ++*i; return 1; } }   /* (batch 1 lane A, ff12_gpu.c) */
    if (!strcmp(argv[*i], "--mkdefer") && *i + 1 < argc) { extern int ff12_mkdefer; ff12_mkdefer = atoi(argv[++*i]); return 1; }   /* (rthreads, ff12_gpu.c) */
    if (!strcmp(argv[*i], "--charrec") && *i + 1 < argc) { extern int ff12_charrec; ff12_charrec = atoi(argv[++*i]); return 1; }
    /* --envbatch N: 1 the environment items' sub-draws from uniform blocks of our own (sceGxm), the fragment block written once a pass; 0 as before (the A/B switch; ff12_gpu.c) */
    if (!strcmp(argv[*i], "--envbatch") && *i + 1 < argc) { extern int ff12_envbatch; ff12_envbatch = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--b2") && *i + 1 < argc) { ff12_b2_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--cenv") && *i + 1 < argc) { ff12_cenv_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--cenvmb") && *i + 1 < argc) { ff12_cenv_mb = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--cenvn") && *i + 1 < argc) { ff12_cenvn_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nenv") && *i + 1 < argc) { ff12_nenv_opt = atoi(argv[++*i]); return 1; }   /* (ff12_nenv.h) */
    if (!strcmp(argv[*i], "--nvis") && *i + 1 < argc) { extern int ff12_nvis; ff12_nvis = atoi(argv[++*i]); return 1; }   /* (ff12_ncull.c) */
    { extern int ff12_ncull_b3k_arg(const char *a, const char *v); if (*i + 1 < argc && ff12_ncull_b3k_arg(argv[*i], argv[*i + 1])) { ++*i; return 1; } }   /* (batch 3 lane K, ff12_ncull.c) */
    if (!strcmp(argv[*i], "--nvisbench") && *i + 1 < argc) { extern long long ff12_nvisbench; ff12_nvisbench = atoll(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nvisalt") && *i + 1 < argc) { void ff12_nvisalt_set(const char *); ff12_nvisalt_set(argv[++*i]); return 1; }   /* (ff12_ncull.c, crowd4 debug: every second cull with --nvis B) */
    if (!strcmp(argv[*i], "--fvs") && *i + 1 < argc) { extern int ff12_fvs; ff12_fvs = atoi(argv[++*i]); return 1; }   /* (ff12_ncull.c, crowd4: the flat test's form, 0 NEON / 1 scalar) */
    if (!strcmp(argv[*i], "--ncprof") && *i + 1 < argc) { void ff12_ncprof_set(const char *); ff12_ncprof_set(argv[++*i]); return 1; }   /* (ff12_ncull.c, crowd4 debug: F0,F1,..: the cull's parts timed, 150 calls from each) */
    if (!strcmp(argv[*i], "--nvisprof") && *i + 1 < argc) { extern long long ff12_nvisprof; ff12_nvisprof = atoll(argv[++*i]); return 1; }   /* (ff12_nenv.c, debug) */
    /* --envdiag N (DIAGNOSTIC, default 0, changes the picture): one GPU cost removed from the env draws (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--envdiag") && *i + 1 < argc) { extern int ff12_envdiag; ff12_envdiag = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--sweepfast") && *i + 1 < argc) { extern int ff12_sweepfast; ff12_sweepfast = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--sweepdbg") && *i + 1 < argc) { extern int ff12_sweepdbg; ff12_sweepdbg = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--gspf") && *i + 1 < argc) { extern int ff12_gspf __attribute__((weak)); if (&ff12_gspf) ff12_gspf = atoi(argv[++*i]); else ++*i; return 1; }
    if (!strcmp(argv[*i], "--p2cnt") && *i + 1 < argc) { extern int ff12_p2cnt; ff12_p2cnt = atoi(argv[++*i]); return 1; }   /* (batch 4 P2 counters, ff12_gz.c) */
    if (!strcmp(argv[*i], "--gspf4") && *i + 1 < argc) { extern int ff12_gspf4 __attribute__((weak)); if (&ff12_gspf4) ff12_gspf4 = atoi(argv[++*i]); else ++*i; return 1; }   /* (batch 4 R4, vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--rtkind") && *i + 1 < argc) { extern int ff12_rtkind __attribute__((weak)); if (&ff12_rtkind) ff12_rtkind = atoi(argv[++*i]); else ++*i; return 1; }   /* (batch 4 R2, vita/ff12_gfxq.c) */
    if (!strcmp(argv[*i], "--sweepq") && *i + 1 < argc) { ff12_sweepq = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--c3diag") && *i + 1 < argc) { extern int ff12_c3diag; ff12_c3diag = atoi(argv[++*i]); return 1; }
    /* --envmip N (default 0): the env's native textures with mip chains (1 point levels, 2 RGBA8 averaged; ff12_gpu.c) */
    if (!strcmp(argv[*i], "--envtri") && *i + 1 < argc) { extern int ff12_envtri; ff12_envtri = atoi(argv[++*i]); return 1; }
    /* --mipfix N (Vita default 3; lane SEAM): 1 character batches without --envmip chains (the face seam), 2 a chain's
       CLAMP axes sampled with CLAMP (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--mipfix") && *i + 1 < argc) { extern int ff12_mipfix; ff12_mipfix = atoi(argv[++*i]); return 1; }
#ifdef HLE_VITA
    /* --miplod N (lane TEXGLITCH, Vita default -8, 0 = as before; sceGxm back-end): the --envmip chains' LOD bias in 1/8 levels, negative = sharper
       (grazing-angle smear of the walls; ff12_gpu_gxm.c) */
    if (!strcmp(argv[*i], "--miplod") && *i + 1 < argc) { extern int ff12_miplod; ff12_miplod = atoi(argv[++*i]); return 1; }
#endif
    if (!strcmp(argv[*i], "--envmip") && *i + 1 < argc) { extern int ff12_envmip; ff12_envmip = atoi(argv[++*i]); return 1; }
    /* --envate 1 / --envsc 1 / --hrep N (default 0, exact): env alpha tests that cannot fail and scissor tests of env
       batches inside the scissor left out; REPEAT by the sampler (ff12_gpu.c) */
    if (!strcmp(argv[*i], "--envate") && *i + 1 < argc) { extern int ff12_envate; ff12_envate = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--cutz") && *i + 1 < argc) { extern int ff12_cutz; ff12_cutz = atoi(argv[++*i]); return 1; }   /* (lane CUTZ: cz_* in the back-ends) */
    if (!strcmp(argv[*i], "--envsc") && *i + 1 < argc) { extern int ff12_envsc; ff12_envsc = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--m1list") && *i + 1 < argc) { extern int ff12_m1list_opt; ff12_m1list_opt = atoi(argv[++*i]); return 1; }   /* (water, ff12_nenv.c) */
    if (!strcmp(argv[*i], "--wg2") && *i + 1 < argc) { extern int ff12_wg2_opt; ff12_wg2_opt = atoi(argv[++*i]); return 1; }   /* (lane W2: the water's GS-side cost, ff12_nwater.c) */
    if (!strcmp(argv[*i], "--wgpu") && *i + 1 < argc) { extern int ff12_wgpu_opt; ff12_wgpu_opt = atoi(argv[++*i]); return 1; }   /* (wgpu: the water's waves on the GPU, ff12_nwater.c) */
    if (!strcmp(argv[*i], "--wflat") && *i + 1 < argc) { extern int ff12_wflat_opt; ff12_wflat_opt = atoi(argv[++*i]); return 1; }   /* (wflat: the water surface flat, ff12_nwater.c) */
    if (!strcmp(argv[*i], "--wdirect") && *i + 1 < argc) { extern int ff12_wdirect_opt; ff12_wdirect_opt = atoi(argv[++*i]); return 1; }   /* (water, ff12_nwater.c) */
    if (!strcmp(argv[*i], "--v1rec") && *i + 1 < argc) { extern int ff12_v1rec_opt; ff12_v1rec_opt = atoi(argv[++*i]); return 1; }   /* (water, ff12_nfx.c) */
    if (!strcmp(argv[*i], "--envgpu") && *i + 1 < argc) { extern int ff12_envgpu_opt; ff12_envgpu_opt = atoi(argv[++*i]); return 1; }   /* (envgpu2, ff12_nenv.c) */
    if (!strcmp(argv[*i], "--envgpumb") && *i + 1 < argc) { extern int ff12_envgpu_mb; ff12_envgpu_mb = atoi(argv[++*i]); if (ff12_envgpu_mb < 1) ff12_envgpu_mb = 1; return 1; }
    if (!strcmp(argv[*i], "--litfast") && *i + 1 < argc) { extern int ff12_litfast_opt; ff12_litfast_opt = atoi(argv[++*i]); return 1; }   /* (envrec, ff12_nenv.c) */
    if (!strcmp(argv[*i], "--nenvt") && *i + 1 < argc) { extern long long ff12_nenvt; ff12_nenvt = atoll(argv[++*i]); return 1; }   /* (envrec, debug: ff12_nenv.c) */
    if (!strcmp(argv[*i], "--nenvtex1") && *i + 1 < argc) { extern int ff12_nenvtex1_opt; ff12_nenvtex1_opt = atoi(argv[++*i]); return 1; }   /* (water, ff12_nenv.c) */
    if (!strcmp(argv[*i], "--hybord") && *i + 1 < argc) { ff12_hybord_opt = atoi(argv[++*i]); return 1; }   /* (lane HYBORD, ff12_nenv.c) */
    if (!strcmp(argv[*i], "--ngloss") && *i + 1 < argc) { extern int ff12_ngloss_opt; ff12_ngloss_opt = atoi(argv[++*i]); return 1; }   /* (lane NGLOSS, ff12_nenv.c) */
    if (!strcmp(argv[*i], "--nglow") && *i + 1 < argc) { extern int ff12_nglow_opt; ff12_nglow_opt = atoi(argv[++*i]); return 1; }   /* (glow1, ff12_nenv.c) */
    if (!strcmp(argv[*i], "--envsub") && *i + 1 < argc) { extern int ff12_envsub; ff12_envsub = atoi(argv[++*i]); return 1; }   /* (crowd3, ff12_gpu.c) */
    if (!strcmp(argv[*i], "--hrep") && *i + 1 < argc) { extern int ff12_hrep; ff12_hrep = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nchar") && *i + 1 < argc) { extern int ff12_nchar_opt; ff12_nchar_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ncharvt") && *i + 1 < argc) { extern int ff12_ncharvt[2]; const char *s = argv[++*i], *k = strchr(s, ',');
        ff12_ncharvt[0] = atoi(s) + 1; ff12_ncharvt[1] = k ? atoi(k + 1) : 0; return 1; }
    if (!strcmp(argv[*i], "--ncut") && *i + 1 < argc) { extern int ff12_ncut_o; ff12_ncut_o = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nchartex") && *i + 1 < argc) { extern int ff12_nchartex_opt; ff12_nchartex_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ncharjoin") && *i + 1 < argc) { extern int ff12_ncharjoin_opt; ff12_ncharjoin_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ncharring") && *i + 1 < argc) { extern int ff12_ncharring_opt; ff12_ncharring_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ncharwords") && *i + 1 < argc) { extern int ff12_ncharwords_opt; ff12_ncharwords_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ncharpal") && *i + 1 < argc) { extern int ff12_ncharpal_opt; ff12_ncharpal_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nfast") && *i + 1 < argc) { extern int ff12_nfast_opt; ff12_nfast_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nfam") && *i + 1 < argc) { extern int ff12_nfam_opt; ff12_nfam_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nanim") && *i + 1 < argc) { extern int ff12_nanim_opt; ff12_nanim_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nhalf") && *i + 1 < argc) { extern int ff12_nhalf_opt; ff12_nhalf_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nhalfd") && *i + 1 < argc) { extern float ff12_nhalf_d; ff12_nhalf_d = (float)atof(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--nanimpf") && *i + 1 < argc) { extern int ff12_nanim_pf; ff12_nanim_pf = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ncharx") && *i + 1 < argc) { ff12_ncharx_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ccull") && *i + 1 < argc) { extern int ff12_ccull_opt; ff12_ccull_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ncdrop") && *i + 1 < argc) { extern int ff12_ncdrop_opt; ff12_ncdrop_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--cchar") && *i + 1 < argc) { ff12_cchar_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--ccharmb") && *i + 1 < argc) { ff12_cchar_mb = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--cchar3") && *i + 1 < argc) { ff12_cchar3_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--cchar3mb") && *i + 1 < argc) { ff12_cchar3_mb = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--cchar3b") && *i + 1 < argc) { ff12_cchar3b_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--vif1cut") && *i + 1 < argc) { ff12_vif1cut_opt = atoi(argv[++*i]); return 1; }   /* (ff12_cchar3.h) */
    if (!strcmp(argv[*i], "--uicache") && *i + 1 < argc) { ff12_uicache_opt = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--uicachemb") && *i + 1 < argc) { ff12_uicache_mb = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--b2tex") && *i + 1 < argc) { extern int ff12_b2tex; ff12_b2tex = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--b2texmb") && *i + 1 < argc) { extern int ff12_b2tex_mb; ff12_b2tex_mb = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--flushwhy") && *i + 1 < argc) { extern int ff12_gpu_flushwhy; ff12_gpu_flushwhy = atoi(argv[++*i]); return 1; }
    if (!strcmp(argv[*i], "--storeimg") && *i + 1 < argc) { extern int ff12_storeimg_opt; ff12_storeimg_opt = atoi(argv[++*i]); return 1; }
    { extern int ff12_b1c_arg(const char *, const char *); if (*i + 1 < argc && ff12_b1c_arg(argv[*i], argv[*i + 1])) { ++*i; return 1; } }   /* (batch 1 lane C switches, ff12_gs.c) */
    { extern int ff12_b3j_arg(const char *, const char *); if (*i + 1 < argc && ff12_b3j_arg(argv[*i], argv[*i + 1])) { ++*i; return 1; } }   /* (batch 3 lane J switches, ff12_ncull_vu.c) */
    { extern int ff12_g9_arg(const char *, const char *); if (*i + 1 < argc && ff12_g9_arg(argv[*i], argv[*i + 1])) { ++*i; return 1; } }   /* (lane G9 switches, ff12_g9.c) */
    return 0;
}

/* 00445230 sceGsExecStoreImage(sceGsStoreImage *img, u_long128 *dst): GS local memory -> EE memory (TRXDIR 1). The
   game captures the picture with it for its scene transitions (a fade / wipe draws the captured copy as a texture), so
   the destination must get what the GS holds there. img is a GIF packet: a GIFtag (A+D, packed) and its register
   writes - BITBLTBUF (SBP / SBW / SPSM), TRXPOS (SSAX / SSAY), TRXREG (RRW / RRH), FINISH, TRXDIR (1); the rectangle
   goes to dst as a host transfer of that format carries it (gs_store_image). With the graphics threads (--gsthread)
   the read is queued behind the GS work sent before the call and the game waits for it (ff12_gfxq_store); without
   them that work is done already (the DMA completes at once), so it is read here. No virtual time is charged (as the
   old stub: the guest timeline stays the same). --storeimg 0: the old stub (destination left unchanged). */
int ff12_storeimg_opt = 1;
/* --qkgs N (lane QKGS 2026-12-23, default 0; NOT exact - an effect a drawn frame late): bit 0 a capture repeated within
   N >> 8 vblanks (0: 16) - the third of a series on - gets the previous one's pixels at once (vita/ff12_gfxq.c: as
   --storelag, whose 3-vblank window the quickening's once-a-drawn-frame capture never met); bit 1 the new one copied
   on the GPU, read at the next (ff12_gpu.c ff12_gpu_store_snap / _fetch); bit 2 (host) the read-back made as well and
   compared with the GPU copy (QKGS CHECK line). The host has no graphics threads: qk_host does the same in line */
#ifdef HLE_VITA
int ff12_qkgs = 3;                                 /* (lane QKGS 2026-12-23: Vita default, user QA of the quickening look OK) */
#else
int ff12_qkgs = 0;
#endif
#ifndef HLE_VITA
uint32_t ff12_gpu_store_snap(uint64_t bb, uint64_t pos, uint64_t rg, struct BeRt **snap);
int ff12_gpu_store_fetch(struct BeRt *snap, uint32_t ep, uint64_t bb, uint64_t rg, uint8_t *dst, size_t cap, int wait_us);
static long qk_host(uint64_t bb, uint64_t pos, uint64_t rg, uint8_t *dst, size_t n)
{
    static struct { uint64_t bb, pos, rg, frame; size_t n, cap; uint8_t *buf, *chk, *dst; struct BeRt *snap; uint32_t ep; int nser, have; } q;
    static uint64_t st[6];                         /* lagged, synchronous, from the GPU copy, from the read-back, checks, BAD bytes */
    const uint64_t win = (uint64_t)((ff12_qkgs >> 8) ? (ff12_qkgs >> 8) : 16);
    const int same = q.frame && q.dst == dst && q.bb == bb && q.pos == pos && q.rg == rg && q.n == n && hle_frame - q.frame <= win;
    q.nser = same ? q.nser + 1 : 0;
    if (!same) {                                   /* (not a same-buffer series: the old path; the key kept) */
        q.bb = bb; q.pos = pos; q.rg = rg; q.n = n; q.dst = dst; q.frame = hle_frame; q.have = 0; q.ep = 0;
        return -1;
    }
    const int lag = q.have && q.nser >= 3;
    if (!q.buf || q.cap < n) { free(q.buf); free(q.chk); q.buf = malloc(n); q.chk = malloc(n); q.cap = n; q.have = 0; q.ep = 0; }
    if (!q.buf || !q.chk) return -1;
    if (lag) {                                     /* the previous capture */
        int got = q.ep && ff12_gpu_store_fetch(q.snap, q.ep, bb, rg, dst, n, 0);
        if (!got) memcpy(dst, q.buf, n);
        if (got && (ff12_qkgs & 4)) {
            uint64_t bad = 0;
            for (size_t k = 0; k < n; k++) bad += dst[k] != q.buf[k];
            st[4]++; st[5] += bad;
            if (bad && st[5] == bad) LOG("QKGS CHECK f%llu: the GPU copy differs from the read-back in %llu of %zu bytes\n",
                                         (unsigned long long)hle_frame, (unsigned long long)bad, n);
        }
        st[0]++; st[got ? 2 : 3]++;
    } else st[1]++;
    q.ep = (ff12_qkgs & 2) ? ff12_gpu_store_snap(bb, pos, rg, &q.snap) : 0;   /* this capture */
    if (!q.ep || (ff12_qkgs & 4)) {
        if (ff12_b2_live) ff12_b2_sync();
        gs_store_image(bb, pos, rg, q.buf, n);
    }
    if (!lag) {                                    /* (the first of a series: now) */
        int got = q.ep && !(ff12_qkgs & 4) && ff12_gpu_store_fetch(q.snap, q.ep, bb, rg, dst, n, 0);
        if (!got) memcpy(dst, q.buf, n);
    }
    q.bb = bb; q.pos = pos; q.rg = rg; q.n = n; q.dst = dst; q.frame = hle_frame; q.have = 1;
    if ((st[0] + st[1]) % 64 == 1)
        LOG("QKGS f%llu: captures lagged %llu, synchronous %llu; from the GPU copy %llu, the read-back %llu; checks %llu, "
            "BAD bytes %llu\n", (unsigned long long)hle_frame, (unsigned long long)st[0], (unsigned long long)st[1],
            (unsigned long long)st[2], (unsigned long long)st[3], (unsigned long long)st[4], (unsigned long long)st[5]);
    return (long)n;
}
#endif
HLE_FN(ff12_gs_storeimage)
{
    uint32_t sp = ARG(0), dp = ARG(1);
    static unsigned nlog;
    { void ff12_m30_store(void); ff12_m30_store(); }   /* (--menu30) */
    if (!ff12_storeimg_opt) {
        if (nlog++ < 8) LOG("sceGsExecStoreImage(%08x -> %08x): --storeimg 0, destination left unchanged\n", sp, dp);
        RET(0);
        return;
    }
    uint64_t bb = 0, pos = 0, rg = 0, dir = ~0ull;
    int seen = 0;
    for (uint32_t t = sp; t < sp + 48 && !seen; t += 16) {      /* the GIFtag (after a DMA tag, if the packet has one) */
        uint64_t tag = hle_mem_read(c, t, 8), regs = hle_mem_read(c, t + 8, 8);
        unsigned nloop = (unsigned)(tag & 0x7FFF), flg = (unsigned)((tag >> 58) & 3), nreg = (unsigned)((tag >> 60) & 15);
        if (flg != 0 || nreg != 1 || (regs & 15) != 0xE || !nloop) continue;   /* A+D: an address in each high half */
        for (unsigned k = 0; k < nloop && k < 16; k++) {
            uint64_t d = hle_mem_read(c, t + 16 + 16 * k, 8);
            switch ((unsigned)(hle_mem_read(c, t + 24 + 16 * k, 8) & 0xFF)) {
            case 0x50: bb = d; seen |= 1; break;
            case 0x51: pos = d; seen |= 2; break;
            case 0x52: rg = d; seen |= 4; break;
            case 0x53: dir = d; seen |= 8; break;
            }
        }
    }
    if ((seen & 7) != 7) {                         /* not understood: the packet's first qwords to the log */
        static int nd;
        if (nd++ < 4)
            for (uint32_t t = sp; t < sp + 128; t += 16)
                LOG("STOREIMG packet %08x: %016llx %016llx\n", t, (unsigned long long)hle_mem_read(c, t, 8),
                    (unsigned long long)hle_mem_read(c, t + 8, 8));
    }
    int spsm = (int)((bb >> 24) & 63);
    int w = (int)(rg & 4095), h = (int)((rg >> 32) & 4095);
    int bits = spsm == 0 || spsm == 48 ? 32 : spsm == 1 || spsm == 49 ? 24 : spsm == 2 || spsm == 10 || spsm == 50 ||
               spsm == 58 ? 16 : spsm == 19 || spsm == 27 ? 8 : 4;
    size_t n = ((size_t)w * (size_t)h * (size_t)bits + 7) / 8;
    uint32_t seg = dp >> 28, phys = dp & 0x0FFFFFFFu;            /* (KSEG0 / KSEG1 / the uncached mirrors: RAM) */
    int ram = (seg == 0 || seg == 2 || seg == 3 || seg == 8 || seg == 9 || seg == 0xA || seg == 0xB) &&
              phys < hle_ram_end && n <= hle_ram_end - phys;
    long got = -1;
    uint64_t t0 = ff12_split_now();
#ifndef HLE_VITA
    { void ff12_trxcen_add(unsigned, unsigned, uint64_t, uint64_t); ff12_trxcen_add(3, 0, bb, rg); }   /* (debug FF12_TRXCEN) */
    {   /* debug (lane QKGS): FF12_STOREIMG_RA=n: the first n calls' return address and the screen layer (s1) bytes 16-31 */
        static int lim = -1, nra;
        if (lim < 0) { const char *e = getenv("FF12_STOREIMG_RA"); lim = e ? atoi(e) : 0; }
        if (nra < lim) {
            nra++;
            uint32_t ly = (uint32_t)c->r[17].d[0];
            LOG("STOREIMG RA f%llu: ra %08x s1 %08x: %016llx %016llx\n", (unsigned long long)hle_frame,
                (uint32_t)c->r[31].d[0], ly, (unsigned long long)hle_mem_read(c, ly + 16, 8),
                (unsigned long long)hle_mem_read(c, ly + 24, 8));
        }
    }
#endif
#ifndef HLE_VITA
    if ((ff12_qkgs & 1) && (seen & 7) == 7 && ram && n >= 16384 && n <= (256u << 10)) got = qk_host(bb, pos, rg, hle_ram + phys, n);
#endif
    if ((seen & 7) == 7 && ram && n && got < 0) {
        if (ff12_gfxq_store) got = ff12_gfxq_store(bb, pos, rg, hle_ram + phys, n);   /* -1: the threads are off */
        if (got < 0) {
            gs_store_split.t_enq = gs_store_split.t_vif = t0;
            if (ff12_b2_live) ff12_b2_sync();      /* --b2: the queued batch before the read */
            gs_store_split.t_beg = ff12_split_now();
            got = (long)gs_store_image(bb, pos, rg, hle_ram + phys, n);
            gs_store_split.t_end = ff12_split_now();
        }
    }
    if (got > 0 && ff12_texgen_on()) ff12_tg_wrote(phys, (uint32_t)n);   /* (--texgen: done; the game waited for it) */
    uint64_t t_ret = ff12_split_now(), us = (t_ret - t0) / 1000;
#ifndef HLE_VITA
    {   /* debug (host): FF12_STOREIMG_DUMP=<dir>: each 24 / 32-bit capture as <dir>/store_<frame>_<dst>.ppm */
        const char *e = getenv("FF12_STOREIMG_DUMP");
        if (e && got > 0 && (bits == 24 || bits == 32)) {
            char p[320];
            snprintf(p, sizeof p, "%s/store_%06llu_%08x.ppm", e, (unsigned long long)hle_frame, dp);
            FILE *f = fopen(p, "wb");
            if (f) {
                fprintf(f, "P6\n%d %d\n255\n", w, h);
                for (long k = 0; k < (long)w * h; k++) fwrite(hle_ram + phys + (size_t)k * (size_t)(bits / 8), 1, 3, f);
                fclose(f);
            }
        }
    }
#endif
    static uint64_t calls, bytes, tot_us, max_us;
    calls++;
    bytes += got > 0 ? (uint64_t)got : 0;
    tot_us += us;
    if (us > max_us) max_us = us;
    static unsigned nram;                          /* (captures into RAM are rare: the first 200 always) */
    if (nlog++ < 200 || got <= 0 || (ram && nram++ < 200)) {
        uint32_t sum = 2166136261u;                /* (FNV-1a of what was written: a capture that changes shows) */
        for (long k = 0; k < got; k += 61) sum = (sum ^ hle_ram[phys + (size_t)k]) * 16777619u;
        LOG("STOREIMG f%llu: %08x -> %08x: sbp %04x sbw %u spsm %d at %d,%d %dx%d (TRXDIR %lld%s): %ld bytes, %llu us, "
            "sum %08x; %llu calls, %llu KB, %llu ms, max %llu us\n", (unsigned long long)hle_frame, sp, dp,
            (unsigned)(bb & 0x3FFF), (unsigned)((bb >> 16) & 63), spsm, (int)(pos & 2047), (int)((pos >> 16) & 2047), w, h,
            (seen & 8) ? (long long)(dir & 3) : -1ll, (seen & 7) != 7 ? ", PACKET NOT UNDERSTOOD" : !ram ?
            ", DESTINATION NOT RAM" : "", got, (unsigned long long)us, sum, (unsigned long long)calls,
            (unsigned long long)(bytes >> 10), (unsigned long long)(tot_us / 1000), (unsigned long long)max_us);
        if (got > 0) {                             /* where the time went (us): ff12_gs.h GsStoreSplit */
            const GsStoreSplit *q = &gs_store_split;
#define SU(a) (unsigned long long)((a) / 1000)
            LOG("STOREIMG f%llu split (us): wait %llu (VIF1 thread %llu, GS thread %llu), GS side %llu (pending uploads "
                "%llu, GPU %llu: flush %llu, target sync %llu, first read %llu, reads %llu, into GS memory %llu, %u pages "
                "in %u read-backs; packing %llu), wake-up %llu\n", (unsigned long long)hle_frame,
                SU(q->t_beg - q->t_enq), SU(q->t_vif - q->t_enq), SU(q->t_beg - q->t_vif), SU(q->t_end - q->t_beg),
                SU(q->need), SU(q->gpu), SU(q->rb_flush), SU(q->rb_up), SU(q->rb_read1), SU(q->rb_read), SU(q->rb_swz),
                q->rb_pages, q->rb_calls, SU(q->pack), SU(t_ret - q->t_end));
#undef SU
        }
    }
    RET(0);
}

/* the renderer in use, for the Vita's status line */
const char *hle_pack_renderer(void)
{
    extern volatile int ff12_gpu_state;
    if (ff12_gpu_on) return "GPU (SCEGXM)";
    if (ff12_gpu_state >= 0) return "GPU STARTING (COMPILING SHADERS)";
    return "SOFTWARE DRAWING - GPU FAILED (SEE RUN.LOG)";
}

/* the profilers' windows, for the Vita's status line: "PROF GS 4/15 15100+150" while one is open (*active), the next
   one while waiting, DONE after the last; NULL with no windowed profiler */
const char *hle_pack_status(int *active)
{
    static char buf[96];
    struct { const char *name; int on; int (*where)(int *, long long *, long long *); } p[2] = {
        {"GS", ff12_gsp_act, ff12_gsp_where}, {"VIF1", ff12_v1p_act, ff12_v1p_where}};
    int len = 0;
    *active = 0;
    for (int k = 0; k < 2 && len < (int)sizeof buf - 1; k++) {
        int idx = 0;
        long long from = 0, n = 0;
        int nw = p[k].where(&idx, &from, &n);
        if (!nw) continue;
        if (p[k].on) *active = 1;
        const char *sep = len ? "  " : "";
        if (idx >= nw) len += snprintf(buf + len, sizeof buf - len, "%sPROF %s DONE (%d)", sep, p[k].name, nw);
        else if (p[k].on) len += snprintf(buf + len, sizeof buf - len, "%sPROF %s %d/%d %lld+%lld", sep, p[k].name, idx + 1, nw,
                                          from, n);
        else len += snprintf(buf + len, sizeof buf - len, "%sPROF %s %d/%d NEXT %lld", sep, p[k].name, idx + 1, nw, from);
    }
    return len ? buf : NULL;
}
