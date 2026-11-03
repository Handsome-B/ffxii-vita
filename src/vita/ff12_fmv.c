/* ff12_fmv.c (the Vita) - --fmv N: the game's movies (FMVs) shown from their port-time conversion, decoded by the
 * Vita's video decoder (sceAvPlayer). See work/fmv/FMV.md.
 *
 * The conversion: tools/ff12_movies.py convert -> mov_<trailer LSN>.mp4 (H.264 Main + AAC-LC 48 kHz stereo), made on
 * the PC from the user's own disc and deployed beside the game's data in ux0:data/ps2rc/<pack>/movie/ (FMV_DIR).
 * Game-derived: never published.
 *
 * The game's side is unchanged (pack_main.c): the movie start hook (003b2480) names the movie (its trailer's LSN),
 * sceMpegGetPicture's HLE keeps consuming the game's own stream and so paces the movie in game time, the end of that
 * stream ends it, and the game goes on exactly as before - nothing here touches guest state or virtual time, so
 * replays stay in step. Those hooks (the game's thread) only post what happened: ff12_fmv_start (a movie began),
 * ff12_fmv_picture (a picture was asked for, or the stream ended).
 * The GS thread (display_tex, once per present) owns the player: it opens the posted movie's mp4, takes the decoder's
 * newest frame (sceAvPlayerGetVideoData: YUV 4:2:0, two planes, in GPU-mapped memory given by fm_tex_alloc) and draws
 * it with the sceGxm back-end into a 512 x 448 render target of its own (the GS display's size: 448-line movies fill
 * it, 352-line ones sit centred 1:1 with black above and below), which the core's present then shows in place of the
 * game's picture (black: the IPU is not modelled). The player stops when the game's movie ends: the end of its
 * stream, or no picture asked for FMV_IDLE game frames (skipped with START), or another movie starting.
 * Audio: sceAvPlayer's decoded audio on a BGM port of sceAudioOut, written by a thread of its own (fmv_aud).
 * Timing: the player runs on its own clock (real time), the game's movie in game time. At full speed they match; when
 * the game runs slower, the mp4 ends first and its last frame stays up until the game's movie ends.
 * Fallbacks (loud): no mp4, or the player did not start: the counter "movie: no player (black)" (pack_main.c) moves,
 * the log says why, and the game's own (black) picture is shown.
 * Memory: the player's general allocations - the newlib heap below 64 KB, memory blocks of their own (USER_RW, outside
 * the newlib heap) from 64 KB; its frames - GPU-mapped blocks aligned as asked (1 MB): CDRAM, else phycont, else
 * main memory; 2 output buffers. Each frame block and the peaks logged as
 * "FMV mem" when a movie stops and at the end.
 */
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <malloc.h>
#include <psp2/avplayer.h>
#include <psp2/audioout.h>
#include <psp2/sysmodule.h>
#include <psp2/io/stat.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/kernel/processmgr.h>
#include "hle.h"
#include "ff12_defaults.h"
#include "hle_vita_gxm.h"
#include "ff12_gpu_be.h"

int ff12_fmv_opt = FF12_DEF_FMV;                  /* --fmv N: 1 play the converted movies, 0 the game's black picture */
int ff12_fmv_fmt;                                  /* --fmvfmt K (debug): the frame's GXM format, be_tex_yuv's sel */
extern uint64_t ff12_mov_black;                    /* "movie: no player (black)" (pack_main.c) */
extern uint64_t ff12_present_frame;                /* the game frame of the present being drawn (vita/ff12_gfxq.c) */
BeTex *be_tex_yuv(BeTex *t, void *mem, int w, int h, int sel);
void be_tex_idle(const BeTex *t);

#define FMV_DIR "ux0:data/ps2rc/" HLE_PACK_NAME "/movie/"
#define FMV_IDLE 8                                 /* game frames with no picture asked: the movie was stopped */
#define FMV_FIRST 120                              /* game frames from the start to the first picture asked, at most */
#define RT_W 512
#define RT_H 448
#define BIG (64u << 10)                            /* general allocations from here: a memory block of their own */

/* ---------------------------------------------------------------- posted by the game's thread */
static volatile uint32_t req_gen, req_trailer, eos_gen;
static volatile uint64_t req_frame, pic_frame;

void ff12_fmv_start(uint32_t trailer)              /* the movie start hook */
{
    req_trailer = trailer;
    req_frame = pic_frame = hle_frame;
    __sync_synchronize();
    req_gen++;
}
void ff12_fmv_picture(int eos)                     /* sceMpegGetPicture: a picture asked for (eos: the stream ended) */
{
    pic_frame = hle_frame;
    if (eos) eos_gen = req_gen;
}

/* ---------------------------------------------------------------- the player's memory */
typedef struct { void *p; SceUID uid; uint32_t sz; uint8_t kind; } Blk;   /* kind 1 general block, 2 frame */
#define NBLK 128
static Blk blk[NBLK];
static size_t m_heap, m_blk, m_frame, pk_heap, pk_blk, pk_frame;
static unsigned n_gen, n_frame, n_fail;
#define PEAK(a, p) do { if ((a) > (p)) (p) = (a); } while (0)
static Blk *blk_slot(void)
{
    for (int i = 0; i < NBLK; i++) if (!blk[i].p) return &blk[i];
    return NULL;
}
static void *fm_alloc(void *arg, uint32_t al, uint32_t sz)
{
    (void)arg;
    if (al < 16) al = 16;
    n_gen++;
    Blk *b = sz >= BIG ? blk_slot() : NULL;
    if (b) {
        uint32_t bsz = (sz + (al > 4096 ? al : 0) + 4095) & ~4095u;
        SceUID u = sceKernelAllocMemBlock("ff12_fmv", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, bsz, NULL);
        void *base = NULL;
        if (u >= 0 && sceKernelGetMemBlockBase(u, &base) >= 0 && base) {
            b->p = (void *)(((uintptr_t)base + al - 1) & ~(uintptr_t)(al - 1));
            b->uid = u; b->sz = bsz; b->kind = 1;
            m_blk += bsz;
            PEAK(m_blk, pk_blk);
            return b->p;
        }
        if (u >= 0) sceKernelFreeMemBlock(u);
        LOG("FMV mem: no block of %u KB (%08x): from the newlib heap\n", (unsigned)(bsz >> 10), (unsigned)u);
    }
    void *p = memalign(al, sz);
    if (!p) { n_fail++; LOG("FMV mem: ALLOCATION FAILED: %u bytes (align %u)\n", (unsigned)sz, (unsigned)al); return NULL; }
    m_heap += malloc_usable_size(p);
    PEAK(m_heap, pk_heap);
    return p;
}
static void fm_free(void *arg, void *p)
{
    (void)arg;
    if (!p) return;
    for (int i = 0; i < NBLK; i++)
        if (blk[i].p == p && blk[i].kind == 1) {
            sceKernelFreeMemBlock(blk[i].uid);
            m_blk -= blk[i].sz;
            blk[i].p = NULL;
            return;
        }
    m_heap -= malloc_usable_size(p);
    free(p);
}
/* a frame block: aligned as the decoder asks (it asks 1 MB; device 1102-2212 got 256 KB-aligned CDRAM blocks and its
   second movie decoded nothing), GPU-mapped. CDRAM, else phycont, else main memory (uncached) */
static void *frame_block(unsigned type, uint32_t sz, uint32_t al, SceUID *uid)
{
    SceKernelAllocMemBlockOpt o;
    memset(&o, 0, sizeof o);
    o.size = sizeof o;
    o.attr = SCE_KERNEL_ALLOC_MEMBLOCK_ATTR_HAS_ALIGNMENT;
    o.alignment = al;
    *uid = sceKernelAllocMemBlock("ff12_fmv_frame", type, sz, &o);
    void *p = NULL;
    if (*uid < 0) return NULL;
    if (sceKernelGetMemBlockBase(*uid, &p) < 0 || !p || sceGxmMapMemory(p, sz, SCE_GXM_MEMORY_ATTRIB_RW) < 0) {
        sceKernelFreeMemBlock(*uid);
        *uid = -1;
        return NULL;
    }
    return p;
}
static void *fm_tex_alloc(void *arg, uint32_t al, uint32_t sz)
{
    (void)arg;
    n_frame++;
    Blk *b = blk_slot();
    if (!b) { n_fail++; LOG("FMV mem: frame table full\n"); return NULL; }
    static const struct { unsigned type; uint32_t gran; const char *name; } where[3] = {
        {SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, 256u << 10, "CDRAM"},
        {SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW, 1u << 20, "phycont"},
        {SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, 4096, "main"}};
    for (int k = 0; k < 3; k++) {
        uint32_t a = al > where[k].gran ? al : where[k].gran;
        uint32_t bsz = (sz + where[k].gran - 1) & ~(where[k].gran - 1);
        SceUID u;
        void *p = frame_block(where[k].type, bsz, a, &u);
        if (!p) continue;
        b->p = p; b->uid = u; b->sz = bsz; b->kind = 2;
        m_frame += bsz;
        PEAK(m_frame, pk_frame);
        if (n_frame <= 24 || ((uintptr_t)p & (al - 1)))
            LOG("FMV mem: frame block %u KB (asked %u, align %u KB) in %s at %p%s; frames now %u KB\n",
                (unsigned)(bsz >> 10), (unsigned)sz, (unsigned)(al >> 10), where[k].name, p,
                ((uintptr_t)p & (al - 1)) ? " NOT ALIGNED" : "", (unsigned)(m_frame >> 10));
        return p;
    }
    n_fail++;
    LOG("FMV mem: ALLOCATION FAILED: frame block of %u bytes (align %u)\n", (unsigned)sz, (unsigned)al);
    hle_vita_mem_log("FMV frame block failed");
    return NULL;
}
static void fm_tex_free(void *arg, void *p)
{
    (void)arg;
    for (int i = 0; i < NBLK; i++)
        if (blk[i].p == p && blk[i].kind == 2) {
            hle_gxm_mem_free(blk[i].uid);
            m_frame -= blk[i].sz;
            blk[i].p = NULL;
            return;
        }
}

/* ---------------------------------------------------------------- audio (thread fmv_aud) */
#define AUD_MAX (16u << 10)
static SceUID aud_mtx = -1;
static volatile SceAvPlayerHandle aud_pl;          /* the player the audio thread reads (under aud_mtx; 0 none) */
static int aud_port = -1, aud_grain, aud_rate, aud_ch;
static uint8_t aud_buf[AUD_MAX] __attribute__((aligned(64)));
static uint64_t aud_frames, aud_bad;
static int aud_main(SceSize n, void *p)
{
    (void)n; (void)p;
    for (;;) {
        SceAvPlayerFrameInfo fi;
        uint32_t sz = 0;
        int ch = 2, rate = 48000;
        sceKernelLockMutex(aud_mtx, 1, NULL);
        int live = aud_pl != 0;
        if (live && sceAvPlayerGetAudioData(aud_pl, &fi) && fi.pData && fi.details.audio.size) {
            sz = fi.details.audio.size < AUD_MAX ? fi.details.audio.size : AUD_MAX;
            ch = fi.details.audio.channelCount ? fi.details.audio.channelCount : 2;
            rate = fi.details.audio.sampleRate ? (int)fi.details.audio.sampleRate : 48000;
            memcpy(aud_buf, fi.pData, sz);
        }
        sceKernelUnlockMutex(aud_mtx, 1);
        if (!sz) {
            if (!live && aud_port >= 0) { sceAudioOutReleasePort(aud_port); aud_port = -1; }
            sceKernelDelayThread(live ? 2000 : 8000);
            continue;
        }
        int grain = (int)(sz / (2u * (unsigned)ch));
        if (aud_port >= 0 && (grain != aud_grain || rate != aud_rate || ch != aud_ch)) {
            sceAudioOutReleasePort(aud_port);
            aud_port = -1;
        }
        if (aud_port < 0) {
            if (ch > 2 || grain < 64 || grain > 65472 || grain % 64) { if (aud_bad++ < 4) LOG("FMV audio: frame of %d samples x %d channels not playable\n", grain, ch); continue; }
            aud_port = sceAudioOutOpenPort(SCE_AUDIO_OUT_PORT_TYPE_BGM, grain, rate,
                                           ch == 1 ? SCE_AUDIO_OUT_MODE_MONO : SCE_AUDIO_OUT_MODE_STEREO);
            if (aud_port < 0) { if (aud_bad++ < 4) LOG("FMV audio: sceAudioOutOpenPort(%d, %d Hz, %d ch): %08x\n", grain, rate, ch, (unsigned)aud_port); aud_port = -1; continue; }
            aud_grain = grain, aud_rate = rate, aud_ch = ch;
            static int said;
            if (said++ < 2) LOG("FMV audio: BGM port %d, %d samples x %d channels at %d Hz\n", aud_port, grain, ch, rate);
        }
        sceAudioOutOutput(aud_port, aud_buf);        /* (blocks until the port takes it: the thread's pace) */
        aud_frames++;
    }
    return 0;
}
static int aud_init(void)
{
    static int st;                                 /* 1 up, -1 failed */
    if (st) return st > 0;
    st = -1;
    aud_mtx = sceKernelCreateMutex("ff12_fmv_aud", 0, 0, NULL);
    if (aud_mtx < 0) { LOG("FMV audio: no mutex (%08x): no movie audio\n", (unsigned)aud_mtx); return 0; }
    SceUID th = sceKernelCreateThread("ff12_fmv_aud", aud_main, 0x40, 0x4000, 0, SCE_KERNEL_CPU_MASK_USER_1, NULL);
    if (th < 0 || sceKernelStartThread(th, 0, NULL) < 0) { LOG("FMV audio: no thread (%08x): no movie audio\n", (unsigned)th); return 0; }
    st = 1;
    return 1;
}
static void aud_set(SceAvPlayerHandle h)
{
    if (aud_mtx < 0) return;
    sceKernelLockMutex(aud_mtx, 1, NULL);
    aud_pl = h;
    sceKernelUnlockMutex(aud_mtx, 1);
}

/* ---------------------------------------------------------------- the player (GS thread) */
/* sceAvPlayerInit's handle is a pointer to the player (a user address 0x81000000 and up, negative as an int): an error
   is 0 or an SCE error code (0x80000000..0x80FFFFFF). (Device 1102-2145: two good handles were taken for errors.) */
static int pl_ok(SceAvPlayerHandle h)
{
    uint32_t u = (uint32_t)h;
    return u != 0 && (u & 0xFF000000u) != 0x80000000u;
}
static SceAvPlayerHandle pl;                      /* 0: none (a handle is a user address, 0x8xxxxxxx: test != 0) */
static uint32_t cur_gen, cur_trailer;
static int cur_on;                                 /* a game movie is being followed (cur_gen's) */
static BeTex *ytex;                                /* the decoder's newest frame, as a texture */
static BeRt *rt;                                   /* the picture shown (RT_W x RT_H) */
static int rt_ok;                                  /* rt holds a frame of the movie being played */
static int rt_clear;                               /* the next frame first blacks rt (a movie of another height) */
static int rt_free_in;                             /* presents until rt is freed (after a movie) */
static uint64_t fr_shown, fr_movie, n_played, n_missing, us_open;
static int diag_said;                              /* (the no-frame diagnostic, once a movie) */

static void draw_quad(float x0, float y0, float x1, float y1, BeTex *t, float s1, float t1)
{
    static const int cx[6] = {0, 1, 0, 1, 1, 0}, cy[6] = {0, 0, 1, 0, 1, 1};
    Vtx q[6];
    for (int k = 0; k < 6; k++) {
        memset(&q[k], 0, sizeof q[k]);
        q[k].x = cx[k] ? x1 : x0; q[k].y = cy[k] ? y1 : y0;
        q[k].c[0] = q[k].c[1] = q[k].c[2] = t ? 128 : 0; q[k].c[3] = 128;
        q[k].s = cx[k] ? s1 : 0.0f; q[k].t = cy[k] ? t1 : 0.0f; q[k].q = 1.0f; q[k].w = 1.0f;
    }
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = rt; d.cmask = 15; d.sw = RT_W; d.sh = RT_H; d.depth = DT_OFF; d.afix = -1.0f;
    if (t) {                                       /* (as the back-end's --tfbench draws: DECAL, texel coordinates,
                                                      CLAMP) */
        d.tex = t;
        d.tsize[0] = d.tsize[2] = s1; d.tsize[1] = d.tsize[3] = t1;   /* (s1 t1: the frame's size, 1:1) */
        d.toff[2] = 255.0f; d.toff[3] = 1.0f;
        d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;
    }
    be_draw(&d, q, 6);
}

static void fmv_close(const char *why)
{
    if (pl) {
        aud_set(0);                               /* (the audio thread no longer reads the player) */
        if (ytex) be_tex_idle(ytex);               /* (the GPU done with the decoder's frames before they go) */
        sceAvPlayerClose(pl);
        pl = 0;
        if (!fr_movie) {                           /* (opened, but not one frame decoded: it was black - loud) */
            ff12_mov_black++;
            LOG("FMV: mov_%u: NO FRAME decoded - the movie was black\n", (unsigned)cur_trailer);
        }
        LOG("FMV f%llu: mov_%u stopped (%s) after %llu game frames: %llu frames shown, audio frames %llu; FMV mem: "
            "general heap %u KB (peak %u), blocks %u KB (peak %u), frames %u KB (peak %u); allocations %u + %u frames, "
            "failed %u\n", (unsigned long long)ff12_present_frame, (unsigned)cur_trailer, why,
            (unsigned long long)(ff12_present_frame - req_frame), (unsigned long long)fr_movie,
            (unsigned long long)aud_frames, (unsigned)(m_heap >> 10), (unsigned)(pk_heap >> 10),
            (unsigned)(m_blk >> 10), (unsigned)(pk_blk >> 10), (unsigned)(m_frame >> 10), (unsigned)(pk_frame >> 10),
            n_gen, n_frame, n_fail);
        hle_vita_mem_log("FMV player closed");
    }
    cur_on = 0;
    rt_ok = 0;
    if (rt) rt_free_in = 8;                        /* (the screen may still show it: freed a few presents later) */
}

static int fmv_open(uint32_t trailer)
{
    char path[128];
    snprintf(path, sizeof path, FMV_DIR "mov_%u.mp4", (unsigned)trailer);
    SceIoStat s;
    if (sceIoGetstat(path, &s) < 0) {
        n_missing++;
        ff12_mov_black++;
        LOG("FMV f%llu: %s not there: the movie stays black (tools/ff12_movies.py convert; work/fmv/FMV.md)\n",
            (unsigned long long)ff12_present_frame, path);
        return 0;
    }
    static int sysmod;                             /* 1 loaded, -1 failed */
    if (!sysmod) {
        int e = sceSysmoduleLoadModule(SCE_SYSMODULE_AVPLAYER);
        sysmod = e >= 0 ? 1 : -1;
        if (e < 0) LOG("FMV: sceSysmoduleLoadModule(AVPLAYER): %08x - no movies\n", (unsigned)e);
    }
    if (sysmod < 0) { ff12_mov_black++; return 0; }
    aud_init();
    SceAvPlayerInitData d;
    memset(&d, 0, sizeof d);
    d.memoryReplacement.allocate = fm_alloc;
    d.memoryReplacement.deallocate = fm_free;
    d.memoryReplacement.allocateTexture = fm_tex_alloc;
    d.memoryReplacement.deallocateTexture = fm_tex_free;
    d.basePriority = 0xA0;
    d.numOutputVideoFrameBuffers = 2;             /* (a frame is drawn into rt at once: 2 are enough; CDRAM) */
    d.autoStart = 1;
    uint64_t t0 = sceKernelGetProcessTimeWide();
    SceAvPlayerHandle h = sceAvPlayerInit(&d);
    if (!pl_ok(h)) { ff12_mov_black++; LOG("FMV: sceAvPlayerInit: %08x - black\n", (unsigned)h); return 0; }
    int e = sceAvPlayerAddSource(h, path);
    if (e < 0) {
        sceAvPlayerClose(h);
        ff12_mov_black++;
        LOG("FMV: sceAvPlayerAddSource(%s): %08x - black\n", path, (unsigned)e);
        return 0;
    }
    pl = h;
    aud_set(h);
    us_open += sceKernelGetProcessTimeWide() - t0;
    n_played++;
    fr_movie = 0;
    diag_said = 0;
    if (m_frame) LOG("FMV: %u KB of frame blocks still held from the last player\n", (unsigned)(m_frame >> 10));
    LOG("FMV f%llu: playing %s (%lld KB; opened in %llu us)\n", (unsigned long long)ff12_present_frame, path,
        (long long)(s.st_size >> 10), (unsigned long long)(sceKernelGetProcessTimeWide() - t0));
    return 1;
}

/* GS thread, every present (display_tex): 1 = the movie's picture is *tex (a BeRt's texture: the whole of it) */
int ff12_fmv_display(uintptr_t *tex)
{
    if (ff12_fmv_opt <= 0) return 0;
    uint32_t g = req_gen;
    if (g != cur_gen) {                            /* a movie started (another one may still be playing) */
        if (cur_on) fmv_close("another movie");
        cur_gen = g;
        cur_trailer = req_trailer;
        cur_on = 1;
        rt_clear = 1;
        fmv_open(cur_trailer);
    }
    if (cur_on) {
        uint64_t now = ff12_present_frame, last = pic_frame, first = req_frame + FMV_FIRST;
        if (eos_gen == cur_gen) fmv_close("end of the stream");
        else if (now > (last > first ? last : first) + FMV_IDLE) fmv_close(last > req_frame ? "no picture asked: skipped" : "never started");
    }
    if (!cur_on) {
        if (rt && rt_free_in && !--rt_free_in) { be_rt_free(rt); rt = NULL; }
        return 0;
    }
    if (!pl) return 0;                          /* (missing: the game's black picture) */
    if (!fr_movie && ff12_present_frame >= req_frame + 90 && !diag_said) {   /* (no frame yet: why) */
        diag_said = 1;
        SceAvPlayerStreamInfo si[2];
        int e0 = sceAvPlayerGetStreamInfo(pl, 0, &si[0]), e1 = sceAvPlayerGetStreamInfo(pl, 1, &si[1]);
        LOG("FMV f%llu: mov_%u no frame yet: active %d, time %llu ms; stream 0: %08x type %u %ux%u dur %llu; stream 1: "
            "%08x type %u; frames %u KB in %u blocks so far\n", (unsigned long long)ff12_present_frame,
            (unsigned)cur_trailer, (int)sceAvPlayerIsActive(pl), (unsigned long long)sceAvPlayerCurrentTime(pl),
            (unsigned)e0, si[0].type, si[0].details.video.width, si[0].details.video.height,
            (unsigned long long)si[0].duration, (unsigned)e1, si[1].type, (unsigned)(m_frame >> 10), n_frame);
    }
    SceAvPlayerFrameInfo fi;
    if (sceAvPlayerGetVideoData(pl, &fi) && fi.pData) {
        int w = (int)fi.details.video.width, h = (int)fi.details.video.height;
        if (w > 0 && h > 0 && w <= 1024 && h <= 1024) {
            if (!rt) { rt = be_rt_new(RT_W, RT_H); rt_clear = 0; }   /* (a new target is black) */
            rt_free_in = 0;
            BeTex *t = rt ? be_tex_yuv(ytex, fi.pData, w, h, ff12_fmv_fmt) : NULL;
            if (t) {
                ytex = t;
                float sc = (float)RT_W / (float)w, dh = (float)h * sc, y0 = ((float)RT_H - dh) * 0.5f;
                if (y0 < 0) y0 = 0, dh = RT_H;
                if (rt_clear) { draw_quad(0, 0, RT_W, RT_H, NULL, 0, 0); rt_clear = 0; }
                draw_quad(0, y0, RT_W, y0 + dh, ytex, (float)w, (float)h);
                if (!fr_movie) LOG("FMV f%llu: first frame %dx%d (aspect %.3f) at +%llu frames\n",
                                   (unsigned long long)ff12_present_frame, w, h, fi.details.video.aspectRatio,
                                   (unsigned long long)(ff12_present_frame - req_frame));
                rt_ok = 1;
                fr_movie++;
                fr_shown++;
            }
        }
    }
    if (!rt_ok) return 0;
    *tex = be_rt_handle(rt);
    return 1;
}

/* --shot while a movie is shown: its picture as RGB (W x H, nearest), 0 = not now */
int ff12_fmv_rgb(uint8_t *rgb, int W, int H)
{
    if (!cur_on || !rt_ok || !rt || W <= 0 || H <= 0) return 0;
    uint32_t *px = malloc((size_t)RT_W * RT_H * 4);
    if (!px) return 0;
    be_rt_read(rt, 0, 0, RT_W, RT_H, px);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            uint32_t c = px[(y * RT_H / H) * RT_W + x * RT_W / W];
            uint8_t *o = rgb + 3 * ((size_t)y * W + x);
            o[0] = (uint8_t)c; o[1] = (uint8_t)(c >> 8); o[2] = (uint8_t)(c >> 16);
        }
    free(px);
    return 1;
}

void ff12_fmv_report(void)
{
    LOG("FMV: --fmv %d (fmt %d): %llu movies played, %llu missing, %llu frames shown, open %llu us in all; FMV mem peak: "
        "general heap %u KB, blocks %u KB, frames %u KB; audio frames %llu\n", ff12_fmv_opt, ff12_fmv_fmt,
        (unsigned long long)n_played, (unsigned long long)n_missing, (unsigned long long)fr_shown,
        (unsigned long long)us_open, (unsigned)(pk_heap >> 10), (unsigned)(pk_blk >> 10), (unsigned)(pk_frame >> 10),
        (unsigned long long)aud_frames);
}
