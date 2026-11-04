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
 * The GS thread (display_tex, once per present) owns the player: it opens the posted movie's mp4 and takes the
 * decoder's newest frame (sceAvPlayerGetVideoData: YUV 4:2:0, two planes, in GPU-mapped memory given by fm_tex_alloc)
 * as a texture (be_tex_yuv). The game's own movie draw samples it (ff12_gpu.c, mov_tex_for: the draw whose CT32
 * texture holds the rectangle the picture's macroblocks were uploaded to), so the game's layering (the title menu over
 * its movie, fades), position and scaling stay (fmvui, 2026-11-03; before: a target of its own replaced the whole
 * display, and the UI over the movie was lost). The player stops when the game's movie ends: the end of its
 * stream, or no picture asked for FMV_IDLE game frames (skipped with START), or another movie starting.
 * Audio: sceAvPlayer's decoded audio on a BGM port of sceAudioOut, written by a thread of its own (fmv_aud).
 * Timing: the player runs on its own clock (real time), the game's movie in game time. At full speed they match; when
 * the game runs slower, the mp4 ends first and its last frame stays up until the game's movie ends.
 * Fallbacks (loud): no mp4, the player did not start, no frame decoded, or no draw took the picture: the counter "movie: no player (black)" (pack_main.c) moves,
 * the log says why, and the game's own (black) picture is shown.
 * Memory: the player's general allocations - the newlib heap below 64 KB, memory blocks of their own (USER_RW, outside
 * the newlib heap) from 64 KB; its frames - GPU-mapped blocks aligned as asked (1 MB): CDRAM, else phycont, else
 * main memory; 3 output buffers. Each frame block and the peaks logged as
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
#include <psp2/io/fcntl.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/kernel/processmgr.h>
#include "hle.h"
#include "ff12_defaults.h"
#include "hle_vita_gxm.h"
#include "ff12_gpu_be.h"

int ff12_fmv_opt = FF12_DEF_FMV;                  /* --fmv N: 1 play the converted movies, 0 the game's black picture */
int ff12_fmv_fmt;                                  /* --fmvfmt K (debug): the frame's GXM format, be_tex_yuv's sel */
int ff12_fmv_rd;                                   /* --fmvrd N: 1 the player reads the mp4 through fr_read (ours, with
                                                      read counts in the status line), 0 through its own reader */
int ff12_fmv_wd = 1;                               /* --fmvwd N: 1 a stalled or dead player is reopened at its last
                                                      frame's time, 0 it is only logged */
int ff12_fmv_alloc = 1;                            /* --fmvalloc N: 1 every general allocation of the player gets a
                                                      memory block of its own (no cache line shared with the game's
                                                      heap data), 0 those under 64 KB from the newlib heap (before) */
int ff12_fmv_kill;                                 /* --fmvkill N (test): at the N-th video frame of a movie the
                                                      watchdog takes the player for dead once (the reopen path) */
int ff12_fmv_prio = 0xA0;                          /* --fmvprio P: the player's base priority (its threads ran at 185) */
extern uint64_t ff12_mov_black;                    /* "movie: no player (black)" (pack_main.c) */
extern uint64_t ff12_present_frame;                /* the game frame of the present being drawn (vita/ff12_gfxq.c) */
BeTex *be_tex_yuv(BeTex *t, void *mem, int w, int h, int sel);
extern int ff12_mov_live;                          /* (ff12_gpu.c: the game's movie draws take ff12_mov_src's picture) */
extern uint64_t ff12_mov_draws;
extern BeTex *(*ff12_mov_src)(int *w, int *h);
void be_tex_idle(const BeTex *t);

#define FMV_DIR "ux0:data/ps2rc/" HLE_PACK_NAME "/movie/"
#define FMV_IDLE 8                                 /* game frames with no picture asked: the movie was stopped */
#define FMV_FIRST 120                              /* game frames from the start to the first picture asked, at most */
#define BIG (64u << 10)                            /* general allocations from here: a memory block of their own */
#define FMV_STALL 90                               /* game frames with no new video frame while playing: a stall */
#define FMV_DEAD 6                                 /* game frames with no new video frame and the player not active,
                                                      before the end: it died (the intro, ~1 run in 8-10 at 6.4 s: it
                                                      went inactive with no event, its reads healthy - fmvfreeze 1103) */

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
static unsigned n_gen, n_frame, n_fail, pl_gen;   /* pl_gen: this player's general allocations (the first are logged) */
#define PEAK(a, p) do { if ((a) > (p)) (p) = (a); } while (0)
static Blk *blk_slot(void)                         /* (claimed atomically: the player may allocate from its threads) */
{
    for (int i = 0; i < NBLK; i++)
        if (!blk[i].p && __sync_bool_compare_and_swap(&blk[i].p, (void *)0, (void *)1)) return &blk[i];
    return NULL;
}
static void *fm_alloc(void *arg, uint32_t al, uint32_t sz)
{
    (void)arg;
    if (al < 16) al = 16;
    n_gen++;
    Blk *b = sz >= BIG || ff12_fmv_alloc > 0 ? blk_slot() : NULL;
    if (b) {
        uint32_t bsz = (sz + (al > 4096 ? al : 0) + 4095) & ~4095u;
        SceUID u = sceKernelAllocMemBlock("ff12_fmv", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, bsz, NULL);
        void *base = NULL;
        if (u >= 0 && sceKernelGetMemBlockBase(u, &base) >= 0 && base) {
            b->p = (void *)(((uintptr_t)base + al - 1) & ~(uintptr_t)(al - 1));
            b->uid = u; b->sz = bsz; b->kind = 1;
            m_blk += bsz;
            PEAK(m_blk, pk_blk);
            if (pl_gen++ < 24) LOG("FMV alloc %u: %u bytes (align %u) -> %p (own block)\n", pl_gen, (unsigned)sz, (unsigned)al, b->p);
            return b->p;
        }
        if (u >= 0) sceKernelFreeMemBlock(u);
        b->p = NULL;
        LOG("FMV mem: no block of %u KB (%08x): from the newlib heap\n", (unsigned)(bsz >> 10), (unsigned)u);
    }
    void *p = memalign(al, sz);
    if (!p) { n_fail++; LOG("FMV mem: ALLOCATION FAILED: %u bytes (align %u)\n", (unsigned)sz, (unsigned)al); return NULL; }
    m_heap += malloc_usable_size(p);
    PEAK(m_heap, pk_heap);
    if (pl_gen++ < 24) LOG("FMV alloc %u: %u bytes (align %u) -> %p (newlib heap)\n", pl_gen, (unsigned)sz, (unsigned)al, p);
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
    b->p = NULL;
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

/* ---------------------------------------------------------------- the mp4 reader (the player's threads; --fmvrd 1)
   Ours reads what is asked with sceIoPread, whole, and keeps counts for the status line. (It was written for the
   intro freeze, taken then for a reader stall at the file's 512 KB mark; device 1103-1959: the freeze came with our
   reader too, its reads healthy and ~6.5 s of the movie ahead - not the cause. Off by default.) */
static SceUID rd_fd = -1;
static uint64_t rd_size;
static volatile uint32_t rd_n, rd_err, rd_short, rd_busy;
static volatile uint64_t rd_bytes, rd_end, rd_us_max, rd_t0;   /* rd_end: where the last read ended; rd_t0: the start
                                                                  of the one in progress */
static int fr_open(void *o, const char *fn)
{
    (void)o;
    rd_fd = sceIoOpen(fn, SCE_O_RDONLY, 0);
    if (rd_fd < 0) { LOG("FMV read: sceIoOpen(%s): %08x\n", fn, (unsigned)rd_fd); rd_fd = -1; return -1; }
    SceOff sz = sceIoLseek(rd_fd, 0, SCE_SEEK_END);
    rd_size = sz > 0 ? (uint64_t)sz : 0;
    rd_n = rd_err = rd_short = rd_busy = 0;
    rd_bytes = rd_end = rd_us_max = 0;
    return 0;
}
static int fr_close(void *o)
{
    (void)o;
    if (rd_fd >= 0) sceIoClose(rd_fd);
    rd_fd = -1;
    return 0;
}
static int fr_read(void *o, uint8_t *buf, uint64_t pos, uint32_t len)
{
    (void)o;
    if (rd_fd < 0) return -1;
    if (pos >= rd_size) return 0;
    if (len > rd_size - pos) len = (uint32_t)(rd_size - pos);
    uint64_t t0 = sceKernelGetProcessTimeWide();
    rd_t0 = t0;
    rd_busy = 1;
    uint32_t got = 0;
    while (got < len) {
        int r = sceIoPread(rd_fd, buf + got, len - got, (SceOff)(pos + got));
        if (r <= 0) {
            if (rd_err++ < 8) LOG("FMV read: %u bytes at %llu: %08x\n", len - got, (unsigned long long)(pos + got), (unsigned)r);
            break;
        }
        if ((uint32_t)r < len - got) rd_short++;
        got += (uint32_t)r;
    }
    uint64_t us = sceKernelGetProcessTimeWide() - t0;
    rd_busy = 0;
    if (us > rd_us_max) rd_us_max = us;
    rd_bytes += got;
    rd_end = pos + got;
    if (rd_n++ == 0) LOG("FMV read: first read %u bytes at %llu in %llu us (thread priority %d, cores %x)\n", len,
                         (unsigned long long)pos, (unsigned long long)us, sceKernelGetThreadCurrentPriority(),
                         (unsigned)sceKernelGetThreadCpuAffinityMask(0));
    return got ? (int)got : -1;
}
static uint64_t fr_size(void *o)
{
    (void)o;
    return rd_size;
}

/* the player's events (its threads): logged, the first few of each player */
static volatile uint32_t ev_n;
static volatile int32_t ev_last;
static void fmv_event(void *o, int32_t id, int32_t src, void *data)
{
    (void)o;
    ev_last = id;
    if (ev_n++ >= 16) return;
    const char *nm = id == 1 ? "stop" : id == 2 ? "ready" : id == 3 ? "play" : id == 4 ? "pause" : id == 5 ? "buffering"
                   : id == 0x10 ? "timed text" : id == 0x20 ? "WARNING" : id == 0x30 ? "encryption" : id == 0x40 ? "DRM ERROR"
                   : "?";
    LOG("FMV event f%llu: %d (%s), source %d, data %08x%s\n", (unsigned long long)ff12_present_frame, (int)id, nm,
        (int)src, id == 0x20 && data ? (unsigned)*(volatile int32_t *)data : 0u, id == 0x20 && data ? " (warning id)" : "");
}

/* ---------------------------------------------------------------- audio (thread fmv_aud) */
#define AUD_MAX (16u << 10)
static SceUID aud_mtx = -1;
static volatile SceAvPlayerHandle aud_pl;          /* the player the audio thread reads (under aud_mtx; 0 none) */
static int aud_port = -1, aud_grain, aud_rate, aud_ch;
static uint8_t aud_buf[AUD_MAX] __attribute__((aligned(64)));
static uint64_t aud_frames, aud_bad;
static volatile uint64_t aud_t_last;               /* when the player last gave an audio frame (status line) */
static volatile uint32_t aud_calls, aud_empty, aud_out_max;   /* (status line, per second: GetAudioData calls, empty
                                                                  ones, the longest sceAudioOutOutput in us) */
static int aud_main(SceSize n, void *p)
{
    (void)n; (void)p;
    for (;;) {
        SceAvPlayerFrameInfo fi;
        uint32_t sz = 0;
        int ch = 2, rate = 48000;
        sceKernelLockMutex(aud_mtx, 1, NULL);
        int live = aud_pl != 0;
        if (live) aud_calls++;
        if (live && sceAvPlayerGetAudioData(aud_pl, &fi) && fi.pData && fi.details.audio.size) {
            sz = fi.details.audio.size < AUD_MAX ? fi.details.audio.size : AUD_MAX;
            ch = fi.details.audio.channelCount ? fi.details.audio.channelCount : 2;
            rate = fi.details.audio.sampleRate ? (int)fi.details.audio.sampleRate : 48000;
            memcpy(aud_buf, fi.pData, sz);
            aud_t_last = sceKernelGetProcessTimeWide();
        }
        sceKernelUnlockMutex(aud_mtx, 1);
        if (!sz) {
            if (live) aud_empty++;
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
        uint64_t t0 = sceKernelGetProcessTimeWide();
        sceAudioOutOutput(aud_port, aud_buf);        /* (blocks until the port takes it: the thread's pace) */
        uint32_t us = (uint32_t)(sceKernelGetProcessTimeWide() - t0);
        if (us > aud_out_max) aud_out_max = us;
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
static BeTex *ytex;                                /* the decoder's newest frame, as a texture (NULL: none yet) */
static int yw, yh;                                 /* its size */
static uint64_t fr_shown, fr_movie, n_played, n_missing, us_open, draws0;
static int diag_said;                              /* (the no-frame diagnostic, once a movie) */
static char cur_path[128];
static uint64_t last_ts, dur_ms;                   /* the newest frame's time; the video stream's length (ms; 0 unknown) */
static uint64_t st_frame, wd_vf, wd_since;         /* the status line's last frame; the watchdog's frame count and since */
static uint64_t jump_ms;                           /* a reopened player is sent here (jump_try > 0: not yet taken) */
static int jump_try;
static unsigned n_stall, n_reopen, mv_stall, n_dead;
static int reopen_said;                            /* (the reopened player's first frame: logged once) */

/* ff12_gpu.c's source of the decoded picture (ff12_mov_src): the newest frame */
static BeTex *fmv_src(int *w, int *h)
{
    if (!pl || !ytex) return NULL;
    *w = yw; *h = yh;
    return ytex;
}

static void fmv_close(const char *why)
{
    ff12_mov_live = 0;                             /* (the game's draws sample its own upload again) */
    if (pl) {
        aud_set(0);                               /* (the audio thread no longer reads the player) */
        if (ytex) be_tex_idle(ytex);               /* (the GPU done with the decoder's frames before they go) */
        sceAvPlayerClose(pl);
        pl = 0;
        uint64_t dr = ff12_mov_draws - draws0;
        if (!fr_movie) {                           /* (opened, but not one frame decoded: it was black - loud) */
            ff12_mov_black++;
            LOG("FMV: mov_%u: NO FRAME decoded - the movie was black\n", (unsigned)cur_trailer);
        } else if (!dr) {                          /* (decoded, but no draw of the game's took it: black - loud) */
            ff12_mov_black++;
            LOG("FMV: mov_%u: %llu frames decoded but NO DRAW of the game's took them (picture uploads not found)\n",
                (unsigned)cur_trailer, (unsigned long long)fr_movie);
        }
        LOG("FMV f%llu: mov_%u stopped (%s) after %llu game frames: %llu frames decoded, %llu draws, audio frames %llu, "
            "stalls %u; "
            "FMV mem: general heap %u KB (peak %u), blocks %u KB (peak %u), frames %u KB (peak %u); allocations %u + %u "
            "frames, failed %u\n", (unsigned long long)ff12_present_frame, (unsigned)cur_trailer, why,
            (unsigned long long)(ff12_present_frame - req_frame), (unsigned long long)fr_movie, (unsigned long long)dr,
            (unsigned long long)aud_frames, mv_stall, (unsigned)(m_heap >> 10), (unsigned)(pk_heap >> 10),
            (unsigned)(m_blk >> 10), (unsigned)(pk_blk >> 10), (unsigned)(m_frame >> 10), (unsigned)(pk_frame >> 10),
            n_gen, n_frame, n_fail);
        hle_vita_mem_log("FMV player closed");
    }
    ytex = NULL;                                   /* (the BeTex itself is kept: be_tex_yuv points it anew) */
    cur_on = 0;
}

static SceAvPlayerHandle pl_new(const char *path);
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
    snprintf(cur_path, sizeof cur_path, "%s", path);
    uint64_t t0 = sceKernelGetProcessTimeWide();
    SceAvPlayerHandle h = pl_new(path);
    if (!h) { ff12_mov_black++; return 0; }
    pl = h;
    aud_set(h);
    us_open += sceKernelGetProcessTimeWide() - t0;
    n_played++;
    fr_movie = 0;
    draws0 = ff12_mov_draws;
    diag_said = 0;
    last_ts = dur_ms = 0;
    st_frame = wd_since = ff12_present_frame;
    wd_vf = 0;
    jump_try = 0;
    mv_stall = 0;
    reopen_said = 0;
    if (m_frame) LOG("FMV: %u KB of frame blocks still held from the last player\n", (unsigned)(m_frame >> 10));
    LOG("FMV f%llu: playing %s (%lld KB; opened in %llu us; reader: %s)\n", (unsigned long long)ff12_present_frame, path,
        (long long)(s.st_size >> 10), (unsigned long long)(sceKernelGetProcessTimeWide() - t0),
        ff12_fmv_rd > 0 ? "ours" : "the player's");
    return 1;
}

/* a player on path (0: none, logged) */
static SceAvPlayerHandle pl_new(const char *path)
{
    SceAvPlayerInitData d;
    memset(&d, 0, sizeof d);
    d.memoryReplacement.allocate = fm_alloc;
    d.memoryReplacement.deallocate = fm_free;
    d.memoryReplacement.allocateTexture = fm_tex_alloc;
    d.memoryReplacement.deallocateTexture = fm_tex_free;
    if (ff12_fmv_rd > 0) {
        d.fileReplacement.open = fr_open;
        d.fileReplacement.close = fr_close;
        d.fileReplacement.readOffset = fr_read;
        d.fileReplacement.size = fr_size;
    }
    d.eventReplacement.eventCallback = fmv_event;
    ev_n = 0;
    pl_gen = 0;
    d.basePriority = (uint32_t)ff12_fmv_prio;
    d.numOutputVideoFrameBuffers = 3;             /* (the newest is sampled by the game's draws of the next frame: one
                                                      more than the decoder writes into; 344 KB each at 512 x 448) */
    d.autoStart = 1;
    SceAvPlayerHandle h = sceAvPlayerInit(&d);
    if (!pl_ok(h)) { LOG("FMV: sceAvPlayerInit: %08x - black\n", (unsigned)h); return 0; }
    int e = sceAvPlayerAddSource(h, path);
    if (e < 0) {
        sceAvPlayerClose(h);
        LOG("FMV: sceAvPlayerAddSource(%s): %08x - black\n", path, (unsigned)e);
        return 0;
    }
    return h;
}

/* the status line (once a second of game frames while a player plays, and at a stall) */
static void fmv_status(const char *what)
{
    uint64_t now = sceKernelGetProcessTimeWide();
    LOG("FMV %s f%llu: mov_%u t %llu ms (frame %llu of %llu), active %d; video %llu, audio %llu (last %llu ms ago; pulls %u, "
        "empty %u, output max %u us); "
        "reads %u, %llu KB, up to %llu KB of %llu, max %llu us, read in progress %llu us, errors %u, short %u; events %u (last %d)\n", what,
        (unsigned long long)ff12_present_frame, (unsigned)cur_trailer, (unsigned long long)sceAvPlayerCurrentTime(pl),
        (unsigned long long)last_ts, (unsigned long long)dur_ms, (int)sceAvPlayerIsActive(pl),
        (unsigned long long)fr_movie, (unsigned long long)aud_frames,
        (unsigned long long)(aud_t_last ? (now - aud_t_last) / 1000u : 0), aud_calls, aud_empty, aud_out_max, rd_n, (unsigned long long)(rd_bytes >> 10),
        (unsigned long long)(rd_end >> 10), (unsigned long long)(rd_size >> 10), (unsigned long long)rd_us_max,
        (unsigned long long)(rd_busy ? now - rd_t0 : 0), rd_err, rd_short,
        ev_n, (int)ev_last);
    aud_calls = aud_empty = aud_out_max = 0;
}

/* the watchdog's way out of a stall: a new player on the same mp4, sent to the last frame's time */
static void fmv_reopen(void)
{
    aud_set(0);
    if (ytex) be_tex_idle(ytex);
    sceAvPlayerClose(pl);
    pl = 0;
    ytex = NULL;                                   /* (the game's own picture until the new player's first frame) */
    SceAvPlayerHandle h = pl_new(cur_path);
    n_reopen++;
    if (!h) { LOG("FMV: mov_%u: no new player - black until it ends\n", (unsigned)cur_trailer); return; }
    pl = h;
    aud_set(h);
    jump_ms = last_ts;
    jump_try = 1;
    reopen_said = 0;
}
/* GS thread, every present (display_tex): the player follows the game's movie; the decoder's newest frame becomes the
   picture the game's next draws of its movie sample (ff12_gpu.c, mov_tex_for) */
void ff12_fmv_present(void)
{
    static BeTex *yt;                              /* (the one BeTex pointed at each new frame) */
    if (ff12_fmv_opt <= 0) return;
    uint32_t g = req_gen;
    if (g != cur_gen) {                            /* a movie started (another one may still be playing) */
        if (cur_on) fmv_close("another movie");
        cur_gen = g;
        cur_trailer = req_trailer;
        cur_on = 1;
        if (fmv_open(cur_trailer)) { ff12_mov_src = fmv_src; ff12_mov_live = 1; }
    }
    if (cur_on) {
        uint64_t now = ff12_present_frame, last = pic_frame, first = req_frame + FMV_FIRST;
        if (eos_gen == cur_gen) fmv_close("end of the stream");
        else if (now > (last > first ? last : first) + FMV_IDLE) fmv_close(last > req_frame ? "no picture asked: skipped" : "never started");
    }
    if (!cur_on || !pl) return;                    /* (missing: the game's black picture) */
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
    if (jump_try) {                                /* (a reopened player: to the stalled one's time first) */
        int e = sceAvPlayerJumpToTime(pl, jump_ms);
        if (e >= 0 || jump_try++ >= 60) {
            LOG("FMV f%llu: mov_%u reopened player to %llu ms: %08x after %d tries\n", (unsigned long long)ff12_present_frame,
                (unsigned)cur_trailer, (unsigned long long)jump_ms, (unsigned)e, jump_try);
            jump_try = 0;
        }
        return;
    }
    if (ff12_present_frame >= st_frame + 60) { st_frame = ff12_present_frame; fmv_status("st"); }
    /* the watchdog: no new video frame and the player not active though the movie is not near its end (it died), or
       no new frame for FMV_STALL game frames while active (stalled) */
    int act = sceAvPlayerIsActive(pl), early = !dur_ms || last_ts + 1000 < dur_ms;
    int kill = ff12_fmv_kill > 0 && fr_movie >= (uint64_t)ff12_fmv_kill && !mv_stall;
    if (kill) act = 0, wd_since = ff12_present_frame - FMV_DEAD;
    else if (fr_movie != wd_vf) { wd_vf = fr_movie; wd_since = ff12_present_frame; }
    if (fr_movie && (kill || fr_movie == wd_vf) && early
        && ff12_present_frame >= wd_since + (act || (mv_stall && !reopen_said) ? FMV_STALL : FMV_DEAD)) {
        /* (a reopened player gets FMV_STALL to show its first frame: not active while it starts) */
        n_stall++, mv_stall++;
        if (!act) n_dead++;
        fmv_status("STALL");
        LOG("FMV STALL f%llu: mov_%u: %s, no new video frame for %llu game frames at %llu ms of %llu: %s\n",
            (unsigned long long)ff12_present_frame, (unsigned)cur_trailer,
            kill ? "--fmvkill (test)" : act ? "player active" : "PLAYER NOT ACTIVE before the end",
            (unsigned long long)(ff12_present_frame - wd_since), (unsigned long long)last_ts,
            (unsigned long long)dur_ms, ff12_fmv_wd > 0 ? "a new player, sent there" : "left (--fmvwd 0)");
        wd_since = ff12_present_frame;
        if (ff12_fmv_wd > 0) { fmv_reopen(); return; }
    }
    SceAvPlayerFrameInfo fi;
    if (sceAvPlayerGetVideoData(pl, &fi) && fi.pData) {
        int w = (int)fi.details.video.width, h = (int)fi.details.video.height;
        BeTex *t = w > 0 && h > 0 && w <= 1024 && h <= 1024 ? be_tex_yuv(yt, fi.pData, w, h, ff12_fmv_fmt) : NULL;
        if (t) {
            yt = ytex = t; yw = w; yh = h;
            if (!fr_movie) LOG("FMV f%llu: first frame %dx%d (aspect %.3f) at +%llu frames\n",
                               (unsigned long long)ff12_present_frame, w, h, fi.details.video.aspectRatio,
                               (unsigned long long)(ff12_present_frame - req_frame));
            fr_movie++;
            fr_shown++;
            if (n_reopen && !reopen_said) {
                reopen_said = 1;
                LOG("FMV f%llu: mov_%u reopened player's first frame: %llu ms (stalled at %llu)\n",
                    (unsigned long long)ff12_present_frame, (unsigned)cur_trailer, (unsigned long long)fi.timeStamp,
                    (unsigned long long)last_ts);
            }
            last_ts = fi.timeStamp;
            if (!dur_ms)
                for (uint32_t k = 0; k < 2; k++) {
                    SceAvPlayerStreamInfo si;
                    if (sceAvPlayerGetStreamInfo(pl, k, &si) >= 0 && si.type == SCE_AVPLAYER_VIDEO) dur_ms = si.duration;
                }
        }
    }
}

void ff12_fmv_report(void)
{
    void ff12_gpu_mov_report(void);
    ff12_gpu_mov_report();
    LOG("FMV: --fmv %d (fmt %d, --fmvrd %d, --fmvwd %d, --fmvprio %d, --fmvalloc %d): %llu movies played, %llu missing, %llu frames decoded, stalls %u "
        "(not active %u; players reopened %u), open %llu us in all; FMV mem peak: general heap %u KB, blocks %u KB, frames %u KB; audio "
        "frames %llu\n", ff12_fmv_opt, ff12_fmv_fmt, ff12_fmv_rd, ff12_fmv_wd, ff12_fmv_prio, ff12_fmv_alloc,
        (unsigned long long)n_played, (unsigned long long)n_missing, (unsigned long long)fr_shown, n_stall, n_dead, n_reopen,
        (unsigned long long)us_open, (unsigned)(pk_heap >> 10), (unsigned)(pk_blk >> 10), (unsigned)(pk_frame >> 10),
        (unsigned long long)aud_frames);
}
