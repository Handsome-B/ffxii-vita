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
 * Fallbacks (loud): the player did not start, no frame decoded, or no draw took the picture: the counter "movie: no player (black)" (pack_main.c) moves, (no mp4 = a quiet skip)
 * the log says why, and the game's own (black) picture is shown.
 * Memory: the player's general allocations - the newlib heap below 64 KB, memory blocks of their own (USER_RW, outside
 * the newlib heap) from 64 KB; its frames - GPU-mapped blocks aligned as asked (1 MB): CDRAM, else phycont, else
 * main memory; 3 output buffers. Each frame block and the peaks logged as
 * "FMV mem" when a movie stops and at the end.
 */
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <malloc.h>
#include <psp2/avplayer.h>
#include <psp2/gxm.h>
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
int ff12_fmv_wd = 1;                               /* --fmvwd N: 1 a stalled or dead player is reopened at the movie's
                                                      next keyframe, when the movie's clock gets there (its last picture
                                                      stays meanwhile); 2 at once, sent to the last frame's time (the
                                                      player lands on the nearest keyframe: device 1104 mov_1151512, 3.3 s
                                                      late); 0 it is only logged */
int ff12_fmv_alloc = 2;                            /* --fmvalloc N: 2 as 1, and those of 64-512 KB (its stream buffers)
                                                      physically contiguous (phycont, else CDRAM): device 1105, golden 7's
                                                      movie 2: 0 of 6 players went inactive, 3 of 6 with 1 (same eboot);
                                                      1 every general allocation of the player gets a memory block of
                                                      its own (USER_RW: not physically contiguous), 0 those under 64 KB
                                                      from the newlib heap */
int ff12_fmv_kill;                                 /* --fmvkill N (test): at the N-th video frame of a movie the
                                                      watchdog takes the player for dead once (the reopen path) */
int ff12_fmv_phy;                                  /* --fmvphy N (lane MEM): 1 a frame block's phycont attempt without the
                                                      alignment option (phycont refuses it: the frames went to main
                                                      memory, 7-12 MB a movie); taken when it comes aligned */
int ff12_fmv_prio = 0xA0;                          /* --fmvprio P: the player's base priority (its threads ran at 185) */
/* --fmvhold N (default 1; bug 1118-4, 2026-11-18): each decoded frame is copied (sceGxmTransferCopy, finished at once)
   into one of FMV_COPIES buffers of ours, and the game's draws sample the copy, never the decoder's memory. The
   player hands the frame before back to its decoder at sceAvPlayerGetVideoData, and with its output queue full it
   decodes into it at once: draws still queued on the GPU then sampled a frame being overwritten - blocks of a later
   picture in the part of the screen the GPU draws last (the bottom right quarter, its last macrotile; the tester's
   intro movie, device shots 1118 fix1118b_fmv_vp0 f640; more often with --msaa 4, whose scenes finish later). A copy
   is written again only when the GPU is done with it (else waited for: counted). 0: the decoder's frame (as before) */
int ff12_fmv_hold = 1;
#define FMV_COPIES 3
static struct { BeTex *t; void *mem; SceUID uid; uint32_t sz; } ycp[FMV_COPIES];
static int ycp_k;
static unsigned n_copy, n_copy_wait, n_copy_fail, n_copy_reuse, n_copy_dec;   /* (reuse: a slot written again because the
                                                      next had no memory; dec: the decoder's own frame drawn, no copy) */
static unsigned n_race;                            /* frames handed back to the decoder while a GPU scene not finished
                                                      could still sample them (--fmvhold 0: the bug's condition; 1: the
                                                      draws sample our copies, so never) */
static void *frame_block(unsigned type, uint32_t sz, uint32_t al, SceUID *uid);
BeTex *be_tex_yuv(BeTex *t, void *mem, int w, int h, int sel);
void be_tex_idle(const BeTex *t);
int be_tex_busy(const BeTex *t);
static void TLOG(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void ycp_free(void)                         /* (the GPU done with every copy first) */
{
    for (int k = 0; k < FMV_COPIES; k++) {
        if (ycp[k].t) be_tex_idle(ycp[k].t);
        if (ycp[k].mem) { sceGxmUnmapMemory(ycp[k].mem); sceKernelFreeMemBlock(ycp[k].uid); }
        ycp[k].mem = NULL; ycp[k].sz = 0;
    }
}
/* the decoder's frame (YUV 4:2:0, two planes: w x h luma, w x h / 2 chroma, stride w) as a copy of ours; NULL: none */
static BeTex *ycp_take(const void *src, int w, int h, int sel)
{
    uint32_t sz = (uint32_t)w * (uint32_t)h * 3u / 2u, bsz = (sz + (256u << 10) - 1) & ~((256u << 10) - 1);
    if (w & 3) return NULL;
    int k = (ycp_k + 1) % FMV_COPIES;
    if (ycp[k].mem && ycp[k].sz < bsz) {
        if (ycp[k].t) be_tex_idle(ycp[k].t);
        sceGxmUnmapMemory(ycp[k].mem); sceKernelFreeMemBlock(ycp[k].uid); ycp[k].mem = NULL; ycp[k].sz = 0;
    }
    if (!ycp[k].mem) {
        /* CDRAM, else phycont, else main memory (uncached, GPU-mapped, as the decoder's own frame blocks there). Bug
           FMVSTART 12-08: with CDRAM and phycont both full (the texture copies' block, an in-engine cutscene's textures)
           the 2nd copy found no room, and the ring retried that same empty slot for every later frame: each decoded frame
           was taken from the player and dropped, the watchdog saw no frame and reopened players for the rest of the movie
           (black, its sound gone) */
        static const unsigned types[3] = {SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW,
                                          SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW};
        for (int j = 0; j < 3 && !ycp[k].mem; j++) {
            uint32_t b = j == 1 ? (sz + (1u << 20) - 1) & ~((1u << 20) - 1) : bsz;
            ycp[k].mem = frame_block(types[j], b, j == 1 ? 1u << 20 : 256u << 10, &ycp[k].uid);
            if (ycp[k].mem) ycp[k].sz = b;
        }
        if (!ycp[k].mem) {                         /* no room anywhere: the slot before is written again (its draws
                                                      waited for), so the ring never sticks on an empty slot */
            if (n_copy_fail++ < 4) TLOG("FMV: no memory for a frame copy (%u KB): the copy before is reused\n", (unsigned)(bsz >> 10));
            if (!ycp[ycp_k].mem || ycp[ycp_k].sz < sz) return NULL;
            k = ycp_k;
            n_copy_reuse++;
        }
    }
    if (ycp[k].t && be_tex_busy(ycp[k].t)) { n_copy_wait++; be_tex_idle(ycp[k].t); }   /* (the GPU may still read it) */
    int e = sceGxmTransferCopy((uint32_t)w / 4u, (uint32_t)h * 3u / 2u, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
                               SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, src, 0, 0, w,
                               SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, ycp[k].mem, 0, 0, w,
                               NULL, 0, NULL);
    if (e < 0) { if (n_copy_fail++ < 4) TLOG("FMV: sceGxmTransferCopy %08x: copied by the CPU\n", (unsigned)e); memcpy(ycp[k].mem, src, sz); }
    else sceGxmTransferFinish();
    BeTex *t = be_tex_yuv(ycp[k].t, ycp[k].mem, w, h, sel);
    if (!t) return NULL;
    ycp[k].t = t;
    ycp_k = k;
    n_copy++;
    return t;
}
int ff12_fmv_aud = 1;                              /* --fmvaud N (test): 0 the audio thread never takes the player's audio */
int ff12_fmv_as;                                   /* --fmvas T (test): every movie plays mov_T.mp4 instead of its own */
int ff12_fmv_go = 2;                               /* --fmvgo N: 1 the player opens at the game's first picture of the
                                                      movie (its clock then matches the game's movie: mov_1401049's first
                                                      picture came 190 frames after its start); 0 at the movie's start
                                                      (before); 2 at the movie's start (its first frame is ready early),
                                                      sent back to the beginning at the game's first picture if that came
                                                      late (> FMV_LATE ms into the mp4). (Opened with autoStart 0,
                                                      sceAvPlayerStart after its "ready" only gave "stop" events: device
                                                      1105) */
#define FMV_LATE 500
/* --fmvpre N (default 60; bug FMVSTART 12-08): --fmvgo 2's player is closed again ("parked") when the game has asked no
   picture N game frames after the movie's start, and opens at the game's first picture (as --fmvgo 1). The game starts
   some movies well before their first picture: mov_1340357 (the Strahl) ~1070 frames (~18 s) early, during an
   in-engine cutscene. Its player then ran on its own clock over that cutscene - the movie's soundtrack heard over it,
   its frame memory held through it, the mp4 ~18 s ahead when the movie began. 0: as before */
int ff12_fmv_pre = 60;
#define FMV_FIRST_PEND 7200                        /* game frames from the start to the first picture, at most, while no
                                                      player is open (parked, --fmvgo 1): nothing is held meanwhile */
int ff12_fmv_test[4];                              /* --fmvtest T,F,R (test): from game frame F, mov_T.mp4 played R times
                                                      on its own, each to its end (no game movie: decode and player
                                                      health only - nothing draws it) */
int ff12_fmv_audwait = 1;                          /* --fmvaudwait N: 1 the audio thread takes the player's audio only
                                                      from its first video frame on; 0 from its open (before). (Device
                                                      1105: a player that went inactive had given ~293 audio frames,
                                                      stamps to ~6.25 s, however fast they were taken; one whose audio
                                                      was never taken stalled at the same point: its audio was never
                                                      freed. Suspect: audio taken while the player still starts.) */
int ff12_fmv_thr = 1;                              /* --fmvthr N: 1 the player's threads found and logged (state, priority,
                                                      core, run time) with each status line */
extern uint64_t ff12_mov_black;                    /* "movie: no player (black)" (pack_main.c) */
extern uint64_t ff12_present_frame;                /* the game frame of the present being drawn (vita/ff12_gfxq.c) */
BeTex *be_tex_yuv(BeTex *t, void *mem, int w, int h, int sel);
extern int ff12_mov_live;                          /* (ff12_gpu.c: the game's movie draws take ff12_mov_src's picture) */
extern uint64_t ff12_mov_draws;
extern BeTex *(*ff12_mov_src)(int *w, int *h);
void be_tex_idle(const BeTex *t);

#define FMV_DIR "ux0:data/ps2rc/" HLE_PACK_NAME "/movie/"
#define FMV_IDLE 8                                 /* game frames with no picture asked: the movie was stopped */
#define FMV_FIRST 1800                             /* game frames from the start to the first picture asked, at most
                                                      (mov_1401049: its first picture came 190 frames after the start;
                                                      with 120 the player was closed before it, and the movie was black) */
#define PHY_MAX (512u << 10)                      /* --fmvalloc 2: general allocations [BIG, PHY_MAX] physically
                                                      contiguous (its two 128 KB stream buffers: device 1105, a player
                                                      that died had taken ~128 KB of AAC, ~6.2 s, its first time round) */
#define BIG (64u << 10)                            /* general allocations from here: a memory block of their own */
#define FMV_LEAD 750                               /* ms from a reopen to the new player's first frame (device 1105: the
                                                      jump is taken after ~15 tries, the frame ~720 ms after the reopen) */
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

/* ---------------------------------------------------------------- log lines from the player's and the audio thread
   The core's log lock is a spinlock (hle_vita.c log_lock: spin + yield, no sleep). A low-priority thread holding it, on
   a core where a higher-priority thread then spins for it, never runs again: the whole app stops logging and every
   thread that logs hangs (device 1105 water_s5_A1: the app stopped at the intro's start, after the player's frame
   allocations, with no log for 90 s). sceAvPlayer's threads run below every emulator thread (185), and they call our
   allocation / event / read callbacks: those lines, and the 0x40 audio thread's, go through this queue instead, and
   the GS thread writes them at each present. */
#define TLQ 64
static char tl_q[TLQ][200];
static volatile uint32_t tl_seq[TLQ], tl_w, tl_r, tl_lost;
static volatile int tl_memlog;
static void TLOG(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void TLOG(const char *fmt, ...)
{
    uint32_t i;
    do {                                           /* (a slot the GS thread has written out, else the line is lost) */
        i = tl_w;
        if (i - tl_r >= TLQ) { __sync_fetch_and_add(&tl_lost, 1); return; }
    } while (!__sync_bool_compare_and_swap(&tl_w, i, i + 1));
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tl_q[i % TLQ], sizeof tl_q[0], fmt, ap);
    va_end(ap);
    __sync_synchronize();
    tl_seq[i % TLQ] = i + 1;
}
static void tl_drain(void)                         /* (GS thread) */
{
    while (tl_r != tl_w && tl_seq[tl_r % TLQ] == tl_r + 1) {
        __sync_synchronize();
        LOG("%s", tl_q[tl_r % TLQ]);
        tl_r++;
    }
    static uint32_t lost_said;
    if (tl_lost != lost_said) { LOG("FMV: %u log lines of the player's threads lost (queue full)\n", (unsigned)(tl_lost - lost_said)); lost_said = tl_lost; }
    if (tl_memlog) { tl_memlog = 0; hle_vita_mem_log("FMV frame block failed"); }
}

/* ---------------------------------------------------------------- the player's threads (--fmvthr)
   sceAvPlayer makes its threads itself. Their ids: the threads that call our callbacks (allocations, events, reads),
   and a scan of thread ids near those and near ours; the ones that were not there before the first player are the
   player's. Each status line then gives their state, priority, core and run time (device evidence for a player that
   goes inactive: which of its threads stopped, starved or waited). */
static volatile SceUID th_seed[8];
static volatile int th_nseed;
static void th_note(void)                          /* (a callback, on one of the player's threads) */
{
    if (ff12_fmv_thr <= 0) return;
    SceUID u = sceKernelGetThreadId();
    int n = th_nseed < 8 ? th_nseed : 8;
    for (int i = 0; i < n; i++) if (th_seed[i] == u) return;
    int k = __sync_fetch_and_add(&th_nseed, 1);
    if (k < 8) th_seed[k] = u;
}
#define NTH 48
static struct { SceUID uid; uint8_t pl; uint64_t clk, pre; char name[24]; } th[NTH];
static int th_n;
static int th_find(SceUID u)
{
    for (int i = 0; i < th_n; i++) if (th[i].uid == u) return i;
    return -1;
}
static int th_scan_at(SceUID c, int pl)            /* thread ids [c - 0x400, c + 0x400): new ones added (pl: the player's) */
{
    int found = 0;
    for (SceUID u = c - 0x400; u < c + 0x400 && th_n < NTH; u++) {
        if (th_find(u) >= 0) continue;
        SceKernelThreadInfo ti;
        memset(&ti, 0, sizeof ti);
        ti.size = sizeof ti;
        if (sceKernelGetThreadInfo(u, &ti) < 0) continue;
        th[th_n].uid = u; th[th_n].pl = (uint8_t)pl; th[th_n].clk = th[th_n].pre = ti.runClocks;
        snprintf(th[th_n].name, sizeof th[th_n].name, "%s", ti.name);
        if (pl) LOG("FMV thr: %s uid %08x: priority %d (init %d), cores %x (init %x), cpu %d, stack %d KB, status %x\n",
                    ti.name, (unsigned)u, (int)ti.currentPriority, (int)ti.initPriority, (unsigned)ti.currentCpuAffinityMask,
                    (unsigned)ti.initCpuAffinityMask, (int)ti.lastExecutedCpuId, (int)(ti.stackSize >> 10), (unsigned)ti.status);
        th_n++;
        found++;
    }
    return found;
}
static void th_scan(int pl)
{
    if (ff12_fmv_thr <= 0) return;
    uint64_t t0 = sceKernelGetProcessTimeWide();
    int f = th_scan_at(sceKernelGetThreadId(), pl);
    int n = th_nseed < 8 ? th_nseed : 8;
    for (int i = 0; i < n; i++) f += th_scan_at(th_seed[i], pl);
    if (pl) LOG("FMV thr: %d new threads (%d known, %d callers), scan %llu us; this thread: priority %d, cores %x\n", f,
                th_n, n, (unsigned long long)(sceKernelGetProcessTimeWide() - t0), sceKernelGetThreadCurrentPriority(),
                (unsigned)sceKernelGetThreadCpuAffinityMask(0));
}
static void th_drop(void)                          /* (the player closed: its threads are gone; ids may be reused) */
{
    int k = 0;
    for (int i = 0; i < th_n; i++) if (!th[i].pl) th[k++] = th[i];
    th_n = k;
    th_nseed = 0;
}
static void th_status(const char *what)            /* the player's threads: state, priority, core, run ms since the last */
{
    if (ff12_fmv_thr <= 0) return;
    char b[640];
    int o = 0;
    for (int i = 0; i < th_n && o < (int)sizeof b - 80; i++) {
        if (!th[i].pl) continue;
        SceKernelThreadInfo ti;
        memset(&ti, 0, sizeof ti);
        ti.size = sizeof ti;
        if (sceKernelGetThreadInfo(th[i].uid, &ti) < 0) { o += snprintf(b + o, sizeof b - o, " %.10s:gone", th[i].name); continue; }
        uint64_t d = ti.runClocks - th[i].pre;
        th[i].pre = ti.runClocks;
        o += snprintf(b + o, sizeof b - o, " %.12s:%x/p%d/c%d/%llums/w%x", th[i].name, (unsigned)ti.status,
                      (int)ti.currentPriority, (int)ti.lastExecutedCpuId, (unsigned long long)(d / 1000), (unsigned)ti.waitType);
    }
    if (o) LOG("FMV thr %s f%llu:%s\n", what, (unsigned long long)ff12_present_frame, b);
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
    th_note();
    if (al < 16) al = 16;
    n_gen++;
    Blk *b = sz >= BIG || ff12_fmv_alloc > 0 ? blk_slot() : NULL;
    if (b) {
        uint32_t bsz = (sz + (al > 4096 ? al : 0) + 4095) & ~4095u;
        SceUID u = -1;
        const char *where = "own block";
        if (ff12_fmv_alloc >= 2 && sz >= BIG && sz <= PHY_MAX) {   /* --fmvalloc 2: physically contiguous */
            u = sceKernelAllocMemBlock("ff12_fmv_pc", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW, (bsz + 0xFFFFF) & ~0xFFFFFu, NULL);
            if (u >= 0) bsz = (bsz + 0xFFFFF) & ~0xFFFFFu, where = "own block, phycont";
            else {
                u = sceKernelAllocMemBlock("ff12_fmv_cd", SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, (bsz + 0x3FFFF) & ~0x3FFFFu, NULL);
                if (u >= 0) bsz = (bsz + 0x3FFFF) & ~0x3FFFFu, where = "own block, CDRAM";
            }
        }
        if (u < 0) u = sceKernelAllocMemBlock("ff12_fmv", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, bsz, NULL);
        void *base = NULL;
        if (u >= 0 && sceKernelGetMemBlockBase(u, &base) >= 0 && base) {
            b->p = (void *)(((uintptr_t)base + al - 1) & ~(uintptr_t)(al - 1));
            b->uid = u; b->sz = bsz; b->kind = 1;
            m_blk += bsz;
            PEAK(m_blk, pk_blk);
            if (pl_gen++ < 24) TLOG("FMV alloc %u: %u bytes (align %u) -> %p (%s)\n", pl_gen, (unsigned)sz, (unsigned)al, b->p, where);
            return b->p;
        }
        if (u >= 0) sceKernelFreeMemBlock(u);
        b->p = NULL;
        TLOG("FMV mem: no block of %u KB (%08x): from the newlib heap\n", (unsigned)(bsz >> 10), (unsigned)u);
    }
    void *p = memalign(al, sz);
    if (!p) { n_fail++; TLOG("FMV mem: ALLOCATION FAILED: %u bytes (align %u)\n", (unsigned)sz, (unsigned)al); return NULL; }
    m_heap += malloc_usable_size(p);
    PEAK(m_heap, pk_heap);
    if (pl_gen++ < 24) TLOG("FMV alloc %u: %u bytes (align %u) -> %p (newlib heap)\n", pl_gen, (unsigned)sz, (unsigned)al, p);
    return p;
}
static void fm_free(void *arg, void *p)
{
    (void)arg;
    th_note();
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
/* (--fmvphy) phycont for a frame block only while the texture copies' block (ff12_gpu_gxm.c, made at the first busy
   texture write) still finds its room after it: without phycont it would take main memory instead (16-24 MB) */
static int fmv_phy_room(uint32_t sz)
{
    extern size_t ff12_sh_pending(void);
    SceKernelFreeMemorySizeInfo fm;
    memset(&fm, 0, sizeof fm);
    fm.size = sizeof fm;
    if (sceKernelGetFreeMemorySize(&fm) < 0 || fm.size_phycont < 0) return 0;
    return (size_t)fm.size_phycont >= (size_t)sz + ff12_sh_pending();
}
static void *frame_block(unsigned type, uint32_t sz, uint32_t al, SceUID *uid)
{
    SceKernelAllocMemBlockOpt o;
    memset(&o, 0, sizeof o);
    o.size = sizeof o;
    o.attr = SCE_KERNEL_ALLOC_MEMBLOCK_ATTR_HAS_ALIGNMENT;
    o.alignment = al;
    *uid = sceKernelAllocMemBlock("ff12_fmv_frame", type, sz, &o);
    void *p = NULL;
    if (*uid < 0 && ff12_fmv_phy && type == SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW && al <= (1u << 20)
        && fmv_phy_room(sz)) {
        /* --fmvphy 1: phycont refuses the alignment option (80020005, every movie); its blocks come 1 MB-aligned */
        SceUID u = sceKernelAllocMemBlock("ff12_fmv_frame", type, sz, NULL);
        if (u >= 0 && (sceKernelGetMemBlockBase(u, &p) < 0 || ((uintptr_t)p & (al - 1)))) { sceKernelFreeMemBlock(u); u = -1; }
        p = NULL;
        if (u >= 0) *uid = u;
    }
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
    th_note();
    n_frame++;
    Blk *b = blk_slot();
    if (!b) { n_fail++; TLOG("FMV mem: frame table full\n"); return NULL; }
    static const struct { unsigned type; uint32_t gran; const char *name; } where[3] = {
        {SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, 256u << 10, "CDRAM"},
        {SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW, 1u << 20, "phycont"},
        {SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_NC_RW, 4096, "main"}};
    for (int k = 0; k < 3; k++) {
        uint32_t a = al > where[k].gran ? al : where[k].gran;
        uint32_t bsz = (sz + where[k].gran - 1) & ~(where[k].gran - 1);
        SceUID u;
        void *p = frame_block(where[k].type, bsz, a, &u);
        if (!p) {
            if (n_frame <= 24) TLOG("FMV mem: frame block %u KB (align %u KB) not in %s (%08x)\n", (unsigned)(bsz >> 10),
                                    (unsigned)(a >> 10), where[k].name, (unsigned)u);
            continue;
        }
        b->p = p; b->uid = u; b->sz = bsz; b->kind = 2;
        m_frame += bsz;
        PEAK(m_frame, pk_frame);
        if (n_frame <= 24 || ((uintptr_t)p & (al - 1)))
            TLOG("FMV mem: frame block %u KB (asked %u, align %u KB) in %s at %p%s; frames now %u KB\n",
                (unsigned)(bsz >> 10), (unsigned)sz, (unsigned)(al >> 10), where[k].name, p,
                ((uintptr_t)p & (al - 1)) ? " NOT ALIGNED" : "", (unsigned)(m_frame >> 10));
        return p;
    }
    b->p = NULL;
    n_fail++;
    TLOG("FMV mem: ALLOCATION FAILED: frame block of %u bytes (align %u)\n", (unsigned)sz, (unsigned)al);
    tl_memlog = 1;                                 /* (hle_vita_mem_log at the next drain: GS thread) */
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
    if (rd_fd < 0) { TLOG("FMV read: sceIoOpen(%s): %08x\n", fn, (unsigned)rd_fd); rd_fd = -1; return -1; }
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
    th_note();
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
            if (rd_err++ < 8) TLOG("FMV read: %u bytes at %llu: %08x\n", len - got, (unsigned long long)(pos + got), (unsigned)r);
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
    if (rd_n++ == 0) TLOG("FMV read: first read %u bytes at %llu in %llu us (thread priority %d, cores %x)\n", len,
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
    th_note();
    ev_last = id;
    if (ev_n++ >= 16) return;
    const char *nm = id == 1 ? "stop" : id == 2 ? "ready" : id == 3 ? "play" : id == 4 ? "pause" : id == 5 ? "buffering"
                   : id == 0x10 ? "timed text" : id == 0x20 ? "WARNING" : id == 0x30 ? "encryption" : id == 0x40 ? "DRM ERROR"
                   : "?";
    TLOG("FMV event f%llu: %d (%s), source %d, data %08x%s\n", (unsigned long long)ff12_present_frame, (int)id, nm,
        (int)src, id == 0x20 && data ? (unsigned)*(volatile int32_t *)data : 0u, id == 0x20 && data ? " (warning id)" : "");
}

/* ---------------------------------------------------------------- audio (thread fmv_aud) */
#define AUD_MAX (16u << 10)
static SceUID aud_mtx = -1;
static volatile SceAvPlayerHandle aud_pl;          /* the player the audio thread reads (under aud_mtx; 0 none) */
static int aud_port = -1, aud_grain, aud_rate, aud_ch;
static uint64_t aud_frames, aud_bad;
static volatile uint64_t aud_t_last;               /* when the player last gave an audio frame (status line) */
static volatile uint32_t aud_calls, aud_empty, aud_out_max;   /* (status line, per second: GetAudioData calls, empty
                                                                  ones, the longest sceAudioOutOutput in us) */
#define AQ 32                                      /* --fmvaudq N (test): frames taken ahead into our own queue */
#define AQ_SZ 8192
int ff12_fmv_audq = 1;
static uint8_t aq_buf[AQ][AQ_SZ] __attribute__((aligned(64)));
static uint32_t aq_sz[AQ];
static uint16_t aq_ch[AQ];
static uint32_t aq_rate[AQ];
static int aq_h, aq_n;
static volatile uint32_t aud_gen;                  /* (aud_set: a new player; the queue is dropped) */
static volatile uint64_t aud_ts_last;              /* the newest audio frame's time stamp (ms) */
static volatile int life_paused;                   /* the core's lifecycle pause (hle_pack_life): no audio taken */
static volatile uint32_t aud_ts_back, aud_ts_gap;  /* frames whose stamp did not move on; the largest step (ms) */
static int aud_main(SceSize n, void *p)
{
    (void)n; (void)p;
    uint32_t gen = 0;
    for (;;) {
        sceKernelLockMutex(aud_mtx, 1, NULL);
        int live = aud_pl != 0 && !life_paused;
        if (gen != aud_gen) { gen = aud_gen; aq_n = 0; aud_ts_last = 0; aud_ts_back = aud_ts_gap = 0; }
        int qmax = ff12_fmv_audq < 1 ? 1 : ff12_fmv_audq > AQ - 2 ? AQ - 2 : ff12_fmv_audq;
        while (live && ff12_fmv_aud > 0 && aq_n < qmax) {
            SceAvPlayerFrameInfo fi;
            aud_calls++;
            if (!sceAvPlayerGetAudioData(aud_pl, &fi) || !fi.pData || !fi.details.audio.size) { aud_empty++; break; }
            int k = (aq_h + aq_n) % AQ;
            aq_sz[k] = fi.details.audio.size < AQ_SZ ? fi.details.audio.size : AQ_SZ;
            aq_ch[k] = fi.details.audio.channelCount ? fi.details.audio.channelCount : 2;
            aq_rate[k] = fi.details.audio.sampleRate ? fi.details.audio.sampleRate : 48000;
            memcpy(aq_buf[k], fi.pData, aq_sz[k]);
            if (aud_ts_last && fi.timeStamp <= aud_ts_last) aud_ts_back++;
            else if (aud_ts_last && fi.timeStamp - aud_ts_last > aud_ts_gap) aud_ts_gap = (uint32_t)(fi.timeStamp - aud_ts_last);
            aud_ts_last = fi.timeStamp;
            aud_t_last = sceKernelGetProcessTimeWide();
            aq_n++;
        }
        int k = aq_h;
        uint32_t sz = aq_n ? aq_sz[k] : 0;
        int ch = aq_n ? aq_ch[k] : 2, rate = aq_n ? (int)aq_rate[k] : 48000;
        if (aq_n) { aq_h = (aq_h + 1) % AQ; aq_n--; }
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
            if (ch > 2 || grain < 64 || grain > 65472 || grain % 64) { if (aud_bad++ < 4) TLOG("FMV audio: frame of %d samples x %d channels not playable\n", grain, ch); continue; }
            aud_port = sceAudioOutOpenPort(SCE_AUDIO_OUT_PORT_TYPE_BGM, grain, rate,
                                           ch == 1 ? SCE_AUDIO_OUT_MODE_MONO : SCE_AUDIO_OUT_MODE_STEREO);
            if (aud_port < 0) { if (aud_bad++ < 4) TLOG("FMV audio: sceAudioOutOpenPort(%d, %d Hz, %d ch): %08x\n", grain, rate, ch, (unsigned)aud_port); aud_port = -1; continue; }
            aud_grain = grain, aud_rate = rate, aud_ch = ch;
            static int said;
            if (said++ < 2) TLOG("FMV audio: BGM port %d, %d samples x %d channels at %d Hz\n", aud_port, grain, ch, rate);
        }
        uint64_t t0 = sceKernelGetProcessTimeWide();
        sceAudioOutOutput(aud_port, aq_buf[k]);      /* (blocks until the port takes it: the thread's pace; the slot is
                                                        not refilled before: the queue takes at most AQ - 1 more) */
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
    aud_gen++;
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
int ff12_fmv_playing(void);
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
static uint64_t last_wall;                         /* when the newest frame was taken (us): the movie's clock runs on */
static uint64_t wait_k;                            /* --fmvwd 1: the reopen waits for the clock to reach this keyframe */
static int wait_on;
static uint64_t jump_ms;                           /* a reopened player is sent here (jump_try > 0: not yet taken) */
static int jump_try;
static unsigned n_stall, n_reopen, mv_stall, n_dead, n_park;
static int reopen_said;                            /* (the reopened player's first frame: logged once) */
static int open_pend, late_chk, grace, end_hold, th_said;                    /* --fmvgo 1: the player opens at the first picture; its threads
                                                      were scanned */
static uint64_t go_frame;                          /* the present it started at */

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
        ycp_free();                                /* (--fmvhold's copies too) */
        th_status("close");
        sceAvPlayerClose(pl);
        pl = 0;
        th_drop();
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
            "stalls %u, --fmvhold %d: frames copied %u (waited for the GPU %u, failed %u), decoder frames given back while the GPU "
            "could still sample them %u; "
            "FMV mem: general heap %u KB (peak %u), blocks %u KB (peak %u), frames %u KB (peak %u); allocations %u + %u "
            "frames, failed %u\n", (unsigned long long)ff12_present_frame, (unsigned)cur_trailer, why,
            (unsigned long long)(ff12_present_frame - req_frame), (unsigned long long)fr_movie, (unsigned long long)dr,
            (unsigned long long)aud_frames, mv_stall, ff12_fmv_hold, n_copy, n_copy_wait, n_copy_fail, n_race, (unsigned)(m_heap >> 10), (unsigned)(pk_heap >> 10),
            (unsigned)(m_blk >> 10), (unsigned)(pk_blk >> 10), (unsigned)(m_frame >> 10), (unsigned)(pk_frame >> 10),
            n_gen, n_frame, n_fail);
        hle_vita_mem_log("FMV player closed");
    }
    ytex = NULL;                                   /* (the BeTex itself is kept: be_tex_yuv points it anew) */
    cur_on = 0;
    open_pend = late_chk = grace = end_hold = 0;
}

/* --fmvpre: the game asked no picture yet - the player closes (its memory freed, its sound stopped) and opens again at
   the game's first picture (open_pend, as --fmvgo 1) */
static void fmv_park(void)
{
    uint64_t t = sceAvPlayerCurrentTime(pl);
    ff12_mov_live = 0;
    aud_set(0);
    if (ytex) be_tex_idle(ytex);
    ycp_free();
    sceAvPlayerClose(pl);
    pl = 0;
    th_drop();
    ytex = NULL;
    open_pend = 1;
    late_chk = grace = end_hold = 0;
    n_park++;
    LOG("FMV f%llu: mov_%u: no picture asked +%llu frames from its start (the mp4 %llu ms in): the player is closed and opens "
        "at the game's first picture (--fmvpre %d)\n", (unsigned long long)ff12_present_frame, (unsigned)cur_trailer,
        (unsigned long long)(ff12_present_frame - req_frame), (unsigned long long)t, ff12_fmv_pre);
    hle_vita_mem_log("FMV parked");
}

static SceAvPlayerHandle pl_new(const char *path, int autostart);
static int fmv_open(uint32_t trailer)
{
    char path[128];
    snprintf(path, sizeof path, FMV_DIR "mov_%u.mp4", (unsigned)trailer);
    SceIoStat s;
    if (sceIoGetstat(path, &s) < 0) {
        n_missing++;                               /* (an absent movie file is a normal, optional skip: not a
                                                      fallback - no --loudfb alert; the game's movie runs in game
                                                      time with its own black picture, as with --fmv 0; START skips) */
        LOG("FMV f%llu: %s not there: movie skipped (black; tools/ff12_movies.py convert makes the files)\n",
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
    th_drop();
    th_scan(0);                                    /* (the threads there before the player: not its) */
    uint64_t t0 = sceKernelGetProcessTimeWide();
    SceAvPlayerHandle h = pl_new(path, 1);
    if (!h) { ff12_mov_black++; return 0; }
    pl = h;
    if (ff12_fmv_audwait <= 0) aud_set(h);   /* (--fmvaudwait 1: at its first video frame) */
    us_open += sceKernelGetProcessTimeWide() - t0;
    n_played++;
    fr_movie = 0;
    draws0 = ff12_mov_draws;
    diag_said = 0;
    last_ts = dur_ms = 0;
    st_frame = wd_since = ff12_present_frame;
    wd_vf = 0;
    jump_try = 0;
    wait_on = 0;
    mv_stall = 0;
    reopen_said = 0;
    go_frame = ff12_present_frame;
    th_said = 0;
    if (m_frame) LOG("FMV: %u KB of frame blocks still held from the last player\n", (unsigned)(m_frame >> 10));
    LOG("FMV f%llu: playing %s (%lld KB; opened in %llu us; reader: %s; %s)\n", (unsigned long long)ff12_present_frame, path,
        (long long)(s.st_size >> 10), (unsigned long long)(sceKernelGetProcessTimeWide() - t0),
        ff12_fmv_rd > 0 ? "ours" : "the player's", ff12_fmv_go > 0 ? "opened at the game's first picture" : "opened at the movie's start");
    return 1;
}

/* a player on path (0: none, logged) */
static SceAvPlayerHandle pl_new(const char *path, int autostart)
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
    d.autoStart = autostart ? 1 : 0;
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
    LOG("FMV %s f%llu: mov_%u t %llu ms (frame %llu of %llu), active %d; draws %llu; video %llu, audio %llu (last %llu ms ago; pulls %u, "
        "empty %u, output max %u us; stamp %llu ms, back %u, step max %u ms, queued %d); "
        "reads %u, %llu KB, up to %llu KB of %llu, max %llu us, read in progress %llu us, errors %u, short %u; events %u (last %d); --fmvhold %d: copied %u, "
        "waits %u, given back while the GPU could sample them %u, no room for a copy %u (slot reused %u, decoder's frame drawn %u)\n", what,
        (unsigned long long)ff12_present_frame, (unsigned)cur_trailer, (unsigned long long)sceAvPlayerCurrentTime(pl),
        (unsigned long long)last_ts, (unsigned long long)dur_ms, (int)sceAvPlayerIsActive(pl),
        (unsigned long long)(ff12_mov_draws - draws0), (unsigned long long)fr_movie, (unsigned long long)aud_frames,
        (unsigned long long)(aud_t_last ? (now - aud_t_last) / 1000u : 0), aud_calls, aud_empty, aud_out_max,
        (unsigned long long)aud_ts_last, aud_ts_back, aud_ts_gap, aq_n, rd_n, (unsigned long long)(rd_bytes >> 10),
        (unsigned long long)(rd_end >> 10), (unsigned long long)(rd_size >> 10), (unsigned long long)rd_us_max,
        (unsigned long long)(rd_busy ? now - rd_t0 : 0), rd_err, rd_short,
        ev_n, (int)ev_last, ff12_fmv_hold, n_copy, n_copy_wait, n_race, n_copy_fail, n_copy_reuse, n_copy_dec);
    aud_calls = aud_empty = aud_out_max = 0;
    th_status(what);
}

/* the mp4's keyframe times (ms, as the player stamps its frames: decode time + composition offset), read from its moov
   when a reopen needs them. sceAvPlayerJumpToTime lands on the nearest keyframe, so a reopen goes to the next keyframe
   after the movie's clock, when the clock gets there */
static uint32_t *kf_ms;
static int kf_n;
static char kf_path[128];
static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static const uint8_t *box_in(const uint8_t *p, const uint8_t *e, const char *t, uint32_t *len)   /* a child box's body */
{
    while (p + 8 <= e) {
        uint32_t n = be32(p);
        if (n < 8 || p + n > e) return NULL;
        if (!memcmp(p + 4, t, 4)) { *len = n - 8; return p + 8; }
        p += n;
    }
    return NULL;
}
static void kf_load(const char *path)
{
    if (!strcmp(kf_path, path) && kf_ms) return;
    free(kf_ms); kf_ms = NULL; kf_n = 0;
    snprintf(kf_path, sizeof kf_path, "%s", path);
    SceUID fd = sceIoOpen(path, SCE_O_RDONLY, 0);
    if (fd < 0) return;
    uint8_t h[16];
    uint64_t pos = 0;
    uint8_t *mv = NULL;
    uint32_t mlen = 0;
    for (int k = 0; k < 16; k++) {                 /* (the top-level boxes: moov) */
        if (sceIoPread(fd, h, 8, (SceOff)pos) != 8) break;
        uint64_t n = be32(h);
        if (n == 1) { if (sceIoPread(fd, h + 8, 8, (SceOff)pos + 8) != 8) break; n = (uint64_t)be32(h + 8) << 32 | be32(h + 12); }
        if (n < 8) break;
        if (!memcmp(h + 4, "moov", 4) && n <= (8u << 20)) {
            mv = malloc((size_t)n);
            if (mv && sceIoPread(fd, mv, (SceSize)n, (SceOff)pos) == (int)n) mlen = (uint32_t)n; else { free(mv); mv = NULL; }
            break;
        }
        pos += n;
    }
    sceIoClose(fd);
    if (!mv) { LOG("FMV: %s: no moov read: reopens go to the last frame's time\n", path); return; }
    const uint8_t *e = mv + mlen, *t = mv + 8;
    uint32_t L;
    while (t + 8 <= e) {                           /* each trak: the video one */
        uint32_t n = be32(t);
        if (n < 8 || t + n > e) break;
        if (!memcmp(t + 4, "trak", 4)) {
            const uint8_t *te = t + n, *md = box_in(t + 8, te, "mdia", &L), *mde = md ? md + L : NULL;
            const uint8_t *hd = md ? box_in(md, mde, "hdlr", &L) : NULL, *mh = md ? box_in(md, mde, "mdhd", &L) : NULL;
            if (hd && mh && !memcmp(hd + 8, "vide", 4)) {
                uint32_t ts = mh[0] == 1 ? be32(mh + 20) : be32(mh + 12);
                const uint8_t *mi = box_in(md, mde, "minf", &L), *mie = mi ? mi + L : NULL;
                const uint8_t *st = mi ? box_in(mi, mie, "stbl", &L) : NULL, *ste = st ? st + L : NULL;
                uint32_t l1 = 0, l2 = 0, l3 = 0;
                const uint8_t *stts = st ? box_in(st, ste, "stts", &l1) : NULL, *stss = st ? box_in(st, ste, "stss", &l2) : NULL;
                const uint8_t *ctts = st ? box_in(st, ste, "ctts", &l3) : NULL;
                if (ts && stts && stss) {
                    uint32_t nk = be32(stss + 4), ne = be32(stts + 4), nc = ctts ? be32(ctts + 4) : 0;
                    if (8 + 4 * nk <= l2 && 8 + 8 * ne <= l1 && (!ctts || 8 + 8 * nc <= l3)) {
                        kf_ms = malloc(4 * (size_t)(nk ? nk : 1));
                        uint64_t dts = 0;
                        uint32_t smp = 1, ei = 0, ec = 0, ci = 0, cc = 0;   /* (sample number; stts run, used; ctts run, used) */
                        for (uint32_t k = 0; kf_ms && k < nk; k++) {
                            uint32_t want = be32(stss + 8 + 4 * k);
                            int32_t co = 0;
                            while (smp < want && ei < ne) {   /* (walk to the keyframe: its decode time, its ctts run) */
                                dts += be32(stts + 8 + 8 * ei + 4);
                                if (++ec >= be32(stts + 8 + 8 * ei)) ei++, ec = 0;
                                if (ctts && ci < nc && ++cc >= be32(ctts + 8 + 8 * ci)) ci++, cc = 0;
                                smp++;
                            }
                            if (ctts && ci < nc) co = (int32_t)be32(ctts + 8 + 8 * ci + 4);
                            int64_t pt = (int64_t)dts + co;
                            kf_ms[kf_n++] = (uint32_t)(pt > 0 ? pt * 1000 / ts : 0);
                        }
                    }
                }
                break;
            }
        }
        t += n;
    }
    free(mv);
    if (kf_n) LOG("FMV: %s: %d keyframes (%u, %u, ... %u ms)\n", path, kf_n, kf_ms[0], kf_n > 1 ? kf_ms[1] : 0, kf_ms[kf_n - 1]);
    else LOG("FMV: %s: no keyframe table: reopens go to the last frame's time\n", path);
}
static uint64_t mv_clock(void)                     /* (ms) */
{
    return last_ts + (sceKernelGetProcessTimeWide() - last_wall) / 1000u;
}

/* the watchdog's way out of a stall: a new player on the same mp4, sent to the last frame's time */
static void fmv_reopen(void)
{
    aud_set(0);
    if (ytex) be_tex_idle(ytex);
    sceAvPlayerClose(pl);
    pl = 0;
    th_drop();
    th_scan(0);
    ytex = NULL;                                   /* (the game's own picture until the new player's first frame) */
    SceAvPlayerHandle h = pl_new(cur_path, 1);
    n_reopen++;
    if (!h) { LOG("FMV: mov_%u: no new player - black until it ends\n", (unsigned)cur_trailer); return; }
    pl = h;
    if (ff12_fmv_audwait <= 0) aud_set(h);   /* (--fmvaudwait 1: at its first video frame) */
    jump_ms = wait_on ? wait_k : last_ts;
    wait_on = 0;
    jump_try = 1;
    reopen_said = 0;
    th_said = 0;
}
/* GS thread, every present (display_tex): the player follows the game's movie; the decoder's newest frame becomes the
   picture the game's next draws of its movie sample (ff12_gpu.c, mov_tex_for) */
void ff12_fmv_present(void)
{
    static BeTex *yt;                              /* (the one BeTex pointed at each new frame) */
    static int test_on, test_n;
    static uint64_t test_f0;
    if (ff12_fmv_opt <= 0) return;
    tl_drain();
    if (ff12_fmv_test[0] > 0 && test_n < ff12_fmv_test[2] && hle_frame >= (uint64_t)ff12_fmv_test[1]) {
        if (test_on && !cur_on) test_on = 0, test_n++;   /* (the play before ended) */
        if (test_on && pl && fr_movie && dur_ms && last_ts + 1000 >= dur_ms && !sceAvPlayerIsActive(pl)) {
            fmv_close("--fmvtest: the mp4 ended");
            test_on = 0, test_n++;
        }
        if (!test_on && test_n < ff12_fmv_test[2]) {
            LOG("FMV test %d of %d: mov_%d at f%llu\n", test_n + 1, ff12_fmv_test[2], ff12_fmv_test[0], (unsigned long long)hle_frame);
            ff12_fmv_start((uint32_t)ff12_fmv_test[0]);
            test_on = 1;
            test_f0 = hle_frame;
        }
        if (test_on && hle_frame >= test_f0 + (uint64_t)ff12_fmv_test[3]) ff12_fmv_picture(0);   /* (a picture asked:
                                                      the test movie stays on; the first after D frames, --fmvtest
                                                      T,F,R,D: a game whose first picture comes late) */
    }
    uint32_t g = req_gen;
    if (g != cur_gen) {                            /* a movie started (another one may still be playing) */
        if (cur_on) fmv_close("another movie");
        cur_gen = g;
        cur_trailer = ff12_fmv_as > 0 ? (uint32_t)ff12_fmv_as : req_trailer;   /* (--fmvas: another movie, a test) */
        cur_on = 1;
        open_pend = ff12_fmv_go == 1;
        late_chk = ff12_fmv_go == 2;
        if (!open_pend && fmv_open(cur_trailer)) { ff12_mov_src = fmv_src; ff12_mov_live = 1; }
    }
    if (cur_on) {
        uint64_t now = ff12_present_frame, last = pic_frame, first = req_frame + (open_pend ? FMV_FIRST_PEND : FMV_FIRST);
        if (eos_gen == cur_gen) fmv_close("end of the stream");
        else if (now > (last > req_frame ? last : first) + FMV_IDLE)   /* (FMV_FIRST only until the first picture) */
        {
            if (open_pend) LOG("FMV f%llu: mov_%u never started (no picture asked): no player opened\n",
                               (unsigned long long)ff12_present_frame, (unsigned)cur_trailer);
            open_pend = 0;
            fmv_close(last > req_frame ? "no picture asked: skipped" : "never started");
        }
    }
    if (cur_on && late_chk && pic_frame > req_frame && pl) {   /* --fmvgo 2: the game's first picture */
        late_chk = 0;
        uint64_t t = sceAvPlayerCurrentTime(pl);
        if (t > FMV_LATE && !mv_stall) {
            int e = sceAvPlayerJumpToTime(pl, 0);
            grace = 1;                             /* (the watchdog's FMV_STALL until its next frame) */
            wd_since = ff12_present_frame;
            LOG("FMV f%llu: mov_%u: the game's first picture came +%llu frames from its start, the mp4 %llu ms in: sent "
                "back to its start (%08x)\n", (unsigned long long)ff12_present_frame, (unsigned)cur_trailer,
                (unsigned long long)(ff12_present_frame - req_frame), (unsigned long long)t, (unsigned)e);
        }
    }
    if (cur_on && pl && ff12_fmv_go == 2 && ff12_fmv_pre > 0 && pic_frame <= req_frame
        && ff12_present_frame >= go_frame + (uint64_t)ff12_fmv_pre)   /* --fmvpre: no picture asked yet: parked */
        fmv_park();
    if (cur_on && open_pend && pic_frame > req_frame) {   /* --fmvgo 1: the game's first picture: the player opens */
        open_pend = 0;
        LOG("FMV f%llu: mov_%u: the game's first picture, +%llu frames from its start\n", (unsigned long long)ff12_present_frame,
            (unsigned)cur_trailer, (unsigned long long)(ff12_present_frame - req_frame));
        if (fmv_open(cur_trailer)) { ff12_mov_src = fmv_src; ff12_mov_live = 1; }
    }
    if (!cur_on || !pl) return;                    /* (missing: the game's black picture) */
    if (!th_said && ff12_present_frame >= go_frame + 30) { th_said = 1; th_scan(1); }   /* (its threads, once running) */
    if (!fr_movie && ff12_present_frame >= go_frame + 90 && !diag_said) {   /* (no frame yet: why) */
        diag_said = 1;
        SceAvPlayerStreamInfo si[2];
        int e0 = sceAvPlayerGetStreamInfo(pl, 0, &si[0]), e1 = sceAvPlayerGetStreamInfo(pl, 1, &si[1]);
        LOG("FMV f%llu: mov_%u no frame yet: active %d, time %llu ms; stream 0: %08x type %u %ux%u dur %llu; stream 1: "
            "%08x type %u; frames %u KB in %u blocks so far\n", (unsigned long long)ff12_present_frame,
            (unsigned)cur_trailer, (int)sceAvPlayerIsActive(pl), (unsigned long long)sceAvPlayerCurrentTime(pl),
            (unsigned)e0, si[0].type, si[0].details.video.width, si[0].details.video.height,
            (unsigned long long)si[0].duration, (unsigned)e1, si[1].type, (unsigned)(m_frame >> 10), n_frame);
    }
    if (wait_on) {                                 /* --fmvwd 1: the dead player's last picture stays until the clock
                                                      nears the keyframe the new one starts at (it shows ~300 ms after) */
        if (mv_clock() + FMV_LEAD >= wait_k) fmv_reopen();
        return;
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
    if (fr_movie && !end_hold && (kill || fr_movie == wd_vf) && early
        && ff12_present_frame >= wd_since + (act || grace || (mv_stall && !reopen_said) ? FMV_STALL : FMV_DEAD)) {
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
        if (ff12_fmv_wd == 1) {                    /* the next keyframe after the movie's clock (+ the start's latency) */
            kf_load(cur_path);
            uint64_t c = mv_clock() + FMV_LEAD;
            int k = 0;
            while (k < kf_n && kf_ms[k] < c) k++;
            if (kf_n && k == kf_n) {
                LOG("FMV f%llu: mov_%u: no keyframe after %llu ms: its last picture stays\n",
                    (unsigned long long)ff12_present_frame, (unsigned)cur_trailer, (unsigned long long)c);
                end_hold = 1;
                return;
            }
            wait_k = kf_n ? kf_ms[k] : c;
            wait_on = 1;
            LOG("FMV f%llu: mov_%u: the new player starts at keyframe %llu ms (clock %llu ms; last picture %llu ms)\n",
                (unsigned long long)ff12_present_frame, (unsigned)cur_trailer, (unsigned long long)wait_k,
                (unsigned long long)mv_clock(), (unsigned long long)last_ts);
            return;
        }
        if (ff12_fmv_wd > 1) { fmv_reopen(); return; }
    }
    if (ff12_fmv_hold <= 0 && ytex && be_tex_busy(ytex)) n_race++;   /* (the frame below replaces it: counted) */
    SceAvPlayerFrameInfo fi;
    if (sceAvPlayerGetVideoData(pl, &fi) && fi.pData) {
        int w = (int)fi.details.video.width, h = (int)fi.details.video.height;
        BeTex *t = NULL;
        if (w > 0 && h > 0 && w <= 1024 && h <= 1024) {
            if (ff12_fmv_hold > 0) t = ycp_take(fi.pData, w, h, ff12_fmv_fmt);   /* (--fmvhold: our copy) */
            if (ff12_fmv_hold > 0 && !t && (t = be_tex_yuv(yt, fi.pData, w, h, ff12_fmv_fmt))) yt = t, n_copy_dec++;
                                                   /* (no copy: the decoder's frame, as --fmvhold 0, never dropped) */
            else if (ff12_fmv_hold <= 0 && (t = be_tex_yuv(yt, fi.pData, w, h, ff12_fmv_fmt))) yt = t;
        }
        if (t) {
            ytex = t; yw = w; yh = h;
            if (aud_pl != pl && (ff12_fmv_go != 2 || ff12_fmv_pre <= 0 || pic_frame > req_frame))
                aud_set(pl);                       /* (--fmvaudwait 1: its audio from now on; --fmvgo 2 + --fmvpre: not
                                                      before the game's first picture - no soundtrack over a pre-roll) */
            grace = 0;
            if (!fr_movie) LOG("FMV f%llu: first frame %dx%d (aspect %.3f) at +%llu frames\n",
                               (unsigned long long)ff12_present_frame, w, h, fi.details.video.aspectRatio,
                               (unsigned long long)(ff12_present_frame - req_frame));
            if (!fr_movie) hle_vita_mem_log("FMV first frame");   /* (the movie's memory peak: its frame blocks made) */
            fr_movie++;
            fr_shown++;
            if (mv_stall && !reopen_said) {
                reopen_said = 1;
                LOG("FMV f%llu: mov_%u reopened player's first frame: %llu ms (stalled at %llu, sent to %llu; the movie's "
                    "clock %llu ms)\n", (unsigned long long)ff12_present_frame, (unsigned)cur_trailer,
                    (unsigned long long)fi.timeStamp, (unsigned long long)last_ts, (unsigned long long)jump_ms,
                    (unsigned long long)mv_clock());
            }
            last_ts = fi.timeStamp;
            last_wall = sceKernelGetProcessTimeWide();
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
    tl_drain();
    void ff12_gpu_mov_report(void);
    ff12_gpu_mov_report();
    LOG("FMV: --fmv %d (fmt %d, --fmvrd %d, --fmvwd %d, --fmvprio %d, --fmvalloc %d, --fmvgo %d, --fmvpre %d, --fmvaud %d, --fmvas %d): %llu movies played, %llu missing, %llu frames decoded, stalls %u "
        "(not active %u; players reopened %u; parked %u; no room for a frame copy %u, slot reused %u, decoder's frame drawn %u), open %llu us in all; FMV mem peak: general heap %u KB, blocks %u KB, frames %u KB; audio "
        "frames %llu\n", ff12_fmv_opt, ff12_fmv_fmt, ff12_fmv_rd, ff12_fmv_wd, ff12_fmv_prio, ff12_fmv_alloc, ff12_fmv_go, ff12_fmv_pre,
        ff12_fmv_aud, ff12_fmv_as,
        (unsigned long long)n_played, (unsigned long long)n_missing, (unsigned long long)fr_shown, n_stall, n_dead, n_reopen,
        n_park, n_copy_fail, n_copy_reuse, n_copy_dec,
        (unsigned long long)us_open, (unsigned)(pk_heap >> 10), (unsigned)(pk_blk >> 10), (unsigned)(pk_frame >> 10),
        (unsigned long long)aud_frames);
}

int ff12_fmv_playing(void) { return pl != 0; }   /* (the freeze detector: a movie is open) */

/* the core's lifecycle (hle_vita_life.c, --life): ev 0 = the game pauses (PS button): the player with sound (aud_pl,
   alive while it is set: every close clears it first, under aud_mtx) paused and its BGM port let go; 1 = the pause is
   over after us; 2 = a system sleep is over (us: the process time it took, 0 if that clock stopped). The movie's clock
   (mv_clock: the watchdog's keyframe choice) moves on by no time in either. A player still before its first frame
   (no sound yet) runs on through a pause: at most its pre-roll */
void hle_pack_life(int ev, uint64_t us)
{
    if (ff12_fmv_opt <= 0 || aud_mtx < 0) return;
    sceKernelLockMutex(aud_mtx, 1, NULL);
    SceAvPlayerHandle h = aud_pl;
    int e = 0;
    if (ev == 0) { life_paused = 1; if (h) e = sceAvPlayerPause(h); }
    else if (ev == 1) { if (h) e = sceAvPlayerResume(h); life_paused = 0; }
    sceKernelUnlockMutex(aud_mtx, 1);
    if (ev && us && last_wall) last_wall += us;
    if (h || ev == 2) LOG("FMV: lifecycle %s: player %s (%08x), the movie's clock held %llu ms\n",
                          ev == 0 ? "pause" : ev == 1 ? "pause over" : "system resume", h ? "with sound" : "none",
                          (unsigned)e, (unsigned long long)(ev ? us / 1000u : 0u));
}
/* the core's --powertick 1: no dimming / auto-standby while a movie plays (no input expected then) */
int hle_pack_keep_awake(void) { return pl != 0; }
