/* ff12_nhalf.c - agent nhalf (2026-10-30): distant NPCs' animation sampling and bone loop every other frame. NOT exact
 * (a visual change the user agreed to in principle: idle NPCs at half the animation rate); the game state is unchanged
 * in the host checks (work/nhalf/NHALF.md: golden 4 / golden 2 / zone 2053 digests of the actor table and the
 * instance records, timed replays to the same frame and read).
 *
 * Per character instance (the 0xb0 record of pool2 0x475be0; fn_001af1a8's a0) and game frame, the game runs:
 * the animation sampling fn_001a4be8 (pose values into the 0x290-byte bone records), then in the bone pass
 * fn_001b0f48 -> fn_001af1a8(rec): the pre-bone family fn_00373dc8, the bone loop fn_001ae768 (world and skinning
 * matrices), the post-bone family fn_00374310. Measured (host golden 4 digests): skipping either family changes game
 * state (they share state across characters: the player's actor +0x5c4 differed at f3858, positions by f6000), so
 * both always run; skipping the sampling and the bone loop does not.
 *
 * --nhalf N (default 0; host FF12_NHALF):
 *   bit 0 (1): on. A record is "distant" when its world position (rec+0x70, the world matrix's row 3) is farther than
 *     --nhalfd D (default 15.0; the camera sits ~6 behind the player) from the camera (0x004a7a80: row 3 of the view ->
 *     world matrix 0x004a7a50), its root render object's tag starts with 'n' (an NPC model: not party 'c', monsters
 *     'm', props 'g', weapons 'w'), it is not an attachment (rec+12 = 0) and no attachment names it (this frame or the
 *     last). Distant records are split by parity (record index + game frame), so half of them skip in each frame, and
 *     a record never skips two frames in a row. A skipped record:
 *       - animation (native path B of --nanim bit 12 only): the per-bone sampling loop is skipped; the prologue and
 *         the tail (time advance, the animation's end and its events) run, so the animation clock and its events are
 *         unchanged; the next sampled frame catches the key streams up (fn_001a6c30 steps every key the time passed);
 *       - bone loop fn_001ae768, when called by the bone pass (fn_001af1a8 returning to 0x001b10e0; on-demand calls
 *         from game logic, fn_00187640 / fn_00196920, always run): skipped. rec+160 bits 56-59 flip every frame and
 *         pick the skinning matrix buffer (+0 / +64) the loop writes and the renderer reads, so last frame's skinning
 *         matrices are copied into this frame's buffer and [+644] pointed at it; the flag write (rec+160 bits 60-63 =
 *         1) is made. The world matrices (+128) stay as last frame's fix-ups left them. The renderer draws last
 *         frame's pose (and place); the post-bone fix-ups run on it again (host frames: <= 17 px from bit 32's exact
 *         restore).
 *   bit 5 (32): instead, keep the loop's outputs of each full frame before the fix-ups (world + skinning, a copy per
 *     distant record) and restore them on the skipped frame (costs ~0.7 ms per crowd frame on the device in copies).
 *   bit 1 (2): the tag test off (any model kind may be distant; attachments / carriers still excluded).
 *   bit 2 (4): also records behind the camera (view-space z > 2; in front is z < 0) at any distance.
 *   bit 3 (8): bone loop only (the sampling always runs). bit 4 (16): sampling only (the bone loop always runs).
 * --nhalfd D: the distance (world units). Host debug: FF12_NHALF_DUMP="f1,f2,..." logs every record at the bone pass
 * of those frames; FF12_NHALF_TRACE=f one frame's call order; FF12_NHALF_HASH=N the state digest every N vblanks
 * (FF12_NHALF_ADUMP=<dir>: the bytes too). */
#include "ff12_defaults.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"

typedef uint32_t u32;
typedef uint64_t u64;

int ff12_nhalf_opt = -1;
float ff12_nhalf_d = -1.0f;
static int h_state = -1;
static float h_d2;
int ff12_nhalf_mode(void)
{
    if (h_state >= 0) return h_state;
    const char *e = getenv("FF12_NHALF");
    int m = ff12_nhalf_opt >= 0 ? ff12_nhalf_opt : e ? atoi(e) : FF12_DEF_NHALF;
    h_state = m < 0 ? 0 : m;
    const char *d = getenv("FF12_NHALFD");
    float D = ff12_nhalf_d > 0 ? ff12_nhalf_d : d ? (float)atof(d) : 15.0f;
    h_d2 = D * D;
    if (h_state) LOG("NHALF: --nhalf %d --nhalfd %.1f: distant NPCs' %s every other frame (NOT exact: visual)\n", h_state,
                     (double)D, (h_state & 8) ? "bone loop" : (h_state & 16) ? "animation sampling" : "animation sampling and bone loop");
    return h_state;
}

static inline float F_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u64 gd_(u32 a) { u64 v; memcpy(&v, hle_ram + (a & (HLE_RAM_SIZE - 1)), 8); return v; }
static inline void sd_(u32 a, u64 v) { memcpy(hle_ram + (a & (HLE_RAM_SIZE - 1)), &v, 8); }

/* the game frame G: the first animation call after a bone pass call starts a new one (the animation pass, then the
   bone pass: NPAR.md section 2; host trace f2401: 20 animation calls, then 29 bone pass calls) */
static u32 G;
static int last_kind;                                  /* 1 animation, 2 bone pass */
static u64 h_cnt[8];   /* bone pass calls, loops skipped; native animation calls, sampling skipped; distant decisions
                          that skip, distant decisions; on-demand bone loops */

#define NREC 1024
typedef struct {
    u32 rec, g, bone_g, carrier_g, snap_g, snap_n, snap_cap;
    uint8_t valid, skip, skipped_prev, carrier, elig;
    uint8_t *snap;                                     /* the bone loop's outputs of the last full frame, before the
                                                          post-bone family: per bone of the order list the world
                                                          matrix +128..+191 and the skinning matrix at [+644] */
} RecSt;
static RecSt rs[NREC];
static RecSt *rec_st(u32 rec)
{
    u32 h = (rec >> 4) * 2654435761u >> 22;           /* 10 bits */
    for (int k = 0; k < NREC; k++) {
        RecSt *s = &rs[(h + (u32)k) & (NREC - 1)];
        if (s->valid && s->rec == rec) return s;
        if (!s->valid) { memset(s, 0, sizeof *s); s->valid = 1; s->rec = rec; s->g = ~0u; s->bone_g = ~0u; s->snap_g = ~0u - 4; return s; }
    }
    static RecSt dummy;                                /* (full: never skip) */
    memset(&dummy, 0, sizeof dummy); dummy.g = ~0u; dummy.bone_g = ~0u; dummy.carrier = 1; dummy.carrier_g = ~0u - 4;
    return &dummy;
}

/* a pool element (pool header: +0x08 block table of 32-byte entries, +0x10 base; +0x30 size, +0x34 shift, +0x38 mask) */
static u32 pool_elem(u32 hdr, u32 i)
{
    u32 blk = gw(hdr + 8), sz = gw(hdr + 0x30), sh = gw(hdr + 0x34), mk = gw(hdr + 0x38);
    if (!blk || sh > 31) return 0;
    u32 base = gw(blk + 32u * (i >> sh) + 0x10);
    return base ? base + sz * (i & mk) : 0;
}
/* the record's root render object's tag (+0xc, 4 chars) or 0: actor = [0x475b84] + 0x680 * h[rec+0xa8], root = render
   pool 0x475c50 [h[actor+0x5c]] (ENGINE_MAP 4.1) */
static u32 rec_tag(u32 rec)
{
    u32 acts = gw(0x00475b84u);
    int ai = (int16_t)gh(rec + 0xa8);
    if (!acts || ai < 0 || ai > 255) return 0;
    u32 act = acts + 0x680u * (u32)ai;
    int ri = (int16_t)gh(act + 0x5c);
    if (ri < 0) return 0;
    u32 ro = pool_elem(0x00475c50u, (u32)ri);
    return ro ? gw(ro + 0xc) : 0;
}

static int distant(u32 rec, float *dout, float *zout)
{
    const float px = F_(gw(rec + 0x70)), py = F_(gw(rec + 0x74)), pz = F_(gw(rec + 0x78));
    const float cx = F_(gw(0x004a7a80u)), cy = F_(gw(0x004a7a84u)), cz = F_(gw(0x004a7a88u));
    const float dx = px - cx, dy = py - cy, dz = pz - cz, d2 = dx * dx + dy * dy + dz * dz;
    /* view-space z: world -> view 0x004a7a10 (row vectors: z = p . column 2 + row 3's z) */
    const float z = px * F_(gw(0x004a7a18u)) + py * F_(gw(0x004a7a28u)) + pz * F_(gw(0x004a7a38u)) + F_(gw(0x004a7a48u));
    if (dout) *dout = d2;
    if (zout) *zout = z;
    if (d2 > h_d2) return 1;
    if ((h_state & 4) && z > 2.0f) return 1;
    return 0;
}

static int eligible(u32 rec, RecSt *s)
{
    if (gw(rec + 12)) return 0;                        /* an attachment */
    if (s->carrier && s->carrier_g + 1 >= G) return 0; /* something hangs on it (this frame or the last) */
    if (!(h_state & 2)) { u32 t = rec_tag(rec); if ((t & 0xff) != 'n') return 0; }
    return distant(rec, NULL, NULL);
}
/* this frame's decision for rec (made once per game frame) */
static int decide(u32 rec, RecSt *s)
{
    if (s->g != G) {
        s->g = G;
        s->skip = 0;
        s->elig = 0;
        if (eligible(rec, s)) {
            s->elig = 1;
            h_cnt[5]++;
            s->skip = !s->skipped_prev && (((rec / 0xb0u) + G) & 1);
            h_cnt[4] += s->skip;
        }
    }
    return s->skip;
}

#ifndef HLE_VITA
static int dbg_on(void) { static int d = -1; if (d < 0) d = getenv("FF12_NHALF_DBG") != NULL; return d; }   /* (FF12_NHALF_DBG: root bone per distant call) */
static long trace_f = -2;
static int dump_frame(void)
{
    static const char *e = (const char *)1;
    if (e == (const char *)1) e = getenv("FF12_NHALF_DUMP");
    if (!e) return 0;
    char buf[24];
    snprintf(buf, sizeof buf, "%llu", (unsigned long long)hle_frame);
    size_t n = strlen(buf);
    for (const char *p = e; (p = strstr(p, buf)); p += n)
        if ((p == e || p[-1] == ',') && (p[n] == 0 || p[n] == ',')) return 1;
    return 0;
}
#endif

static inline void anim_seen(void)
{
    if (last_kind == 2) G++;
    last_kind = 1;
}
/* from the native animation (ff12_nanim.c, path B), after the prologue found the instance ob: 1 = skip the per-bone
   sampling loop (the tail still runs) */
int ff12_nhalf_anim(u32 ob)
{
    if (h_state < 0) ff12_nhalf_mode();
    anim_seen();
#ifndef HLE_VITA
    if (trace_f == -2) { const char *e = getenv("FF12_NHALF_TRACE"); trace_f = e ? atol(e) : -1; }
    if ((long)hle_frame == trace_f) LOG("NHALF trace f%llu G%u: anim ob %08x\n", (unsigned long long)hle_frame, G, ob);
#endif
    if (!h_state || (h_state & 8) || !ob) return 0;
    h_cnt[2]++;
    int k = decide(ob, rec_st(ob));
    h_cnt[3] += k;
    return k;
}
void ff12_nhalf_anim_seen(void) { anim_seen(); }    /* (an animation call that is not the native path B) */

/* from the bone loop hook (ff12_nanim.c, fn_001ae768) before anything else: 1 = skip this call (its flag write done) */
int ff12_nhalf_bones(R5900Ctx *c)
{
    if (h_state < 0) ff12_nhalf_mode();
    const u32 rec = (u32)c->r[4].d[0];
    /* the bone pass's call: fn_001af1a8 called by fn_001b0f48 (crowd3: from the wrappers of ff12_c2.c - under the v4 / v5
       translations c->r[31] and the saved return addresses are stale) */
    extern int ff12_c2_recpass;
    const int pass = ff12_c2_recpass;
    if (!pass) { h_cnt[6]++; return 0; }
    last_kind = 2;
    const u32 car = gw(rec + 12);
    if (car) { RecSt *cs = rec_st(car); cs->carrier = 1; cs->carrier_g = G; }
#ifndef HLE_VITA
    if ((long)hle_frame == trace_f) LOG("NHALF trace f%llu G%u: bones rec %08x carrier %08x\n", (unsigned long long)hle_frame, G, rec, car);
    if (dump_frame()) {
        float d2, z;
        distant(rec, &d2, &z);
        u32 t = rec_tag(rec);
        char tg[5] = {0};
        for (int i = 0; i < 4; i++) { char ch = (char)(t >> (8 * i)); tg[i] = ch >= 32 && ch < 127 ? ch : '.'; }
        LOG("NHALF dump f%llu G%u: rec %08x idx %u actor %d tag %s carrier %08x flags %08x bones %08x n %d pos %.1f %.1f %.1f "
            "dist %.1f z %.1f cam %.1f %.1f %.1f +144 %d +148 %08x\n",
            (unsigned long long)hle_frame, G, rec, (rec - 0x00a54d80u) / 0xb0u, (int16_t)gh(rec + 0xa8), tg, car, gw(rec),
            gw(rec + 132), (int16_t)gh(rec + 138), (double)F_(gw(rec + 0x70)), (double)F_(gw(rec + 0x74)),
            (double)F_(gw(rec + 0x78)), (double)__builtin_sqrtf(d2), (double)z, (double)F_(gw(0x004a7a80u)),
            (double)F_(gw(0x004a7a84u)), (double)F_(gw(0x004a7a88u)), (int)gw(rec + 144), gw(rec + 148));
    }
#endif
    if (!h_state || (h_state & 16)) return 0;
    h_cnt[0]++;
    RecSt *s = rec_st(rec);
    const int32_t n = (int16_t)gh(rec + 138), i0 = (int16_t)gh(rec + 136);
    const u32 bones = gw(rec + 132);
    const int cheap = !(h_state & 32);                /* default: no snapshot (the other buffer's skinning matrix) */
    int k = decide(rec, s) && s->bone_g != G && n > 0 && (cheap || (s->snap && s->snap_g + 1 == G && s->snap_n == (u32)n));
    s->bone_g = G;
    s->skipped_prev = (uint8_t)k;
    if (!k) return 0;
    h_cnt[1]++;
    /* last frame's loop outputs back (the post-bone family rewrote some of them: it must find what the loop leaves,
       or its fix-ups compound) */
    /* the skinning matrix goes to this frame's buffer: rec+160 bits 56-59 flip every frame and pick +0 or +64 (the
       loop's rule; the renderer reads the buffer of the frame's parity, not last frame's [+644]) */
    const u64 fl = gd_(rec + 160);
    const u32 off = ((fl & (0xF000ull << 44)) != (0x8000ull << 41)) ? 64u : 0u;
    if (cheap) {
        for (int32_t j = 0; j < n; j++) {
            const u32 b = bones + 656u * (u32)(int16_t)gh(bones + 656u * (u32)i0 + 2u * (u32)j);
            const u32 cur = gw(b + 644);
            if (cur != b + off) memcpy(hle_ram + ((b + off) & (HLE_RAM_SIZE - 1)), hle_ram + (cur & (HLE_RAM_SIZE - 1)), 64);
            sw_(b + 644, b + off);
        }
        sd_(rec + 160, (fl & (~0ull >> 4)) | (1ull << 60));
        return 1;
    }
    const uint8_t *q = s->snap;
    for (int32_t j = 0; j < n; j++, q += 128) {
        const u32 b = bones + 656u * (u32)(int16_t)gh(bones + 656u * (u32)i0 + 2u * (u32)j);
        memcpy(hle_ram + ((b + 128) & (HLE_RAM_SIZE - 1)), q, 64);
        memcpy(hle_ram + ((b + off) & (HLE_RAM_SIZE - 1)), q + 64, 64);
        sw_(b + 644, b + off);
    }
    sd_(rec + 160, (fl & (~0ull >> 4)) | (1ull << 60));   /* fn_001ae768's flag write */
#ifndef HLE_VITA
    if (dbg_on()) { const u32 b0 = bones + 656u * (u32)(int16_t)gh(bones + 656u * (u32)i0);
        LOG("NHALF dbg f%llu G%u: rec %08x SKIP  b0 %08x +644 %08x W3 %.3f %.3f %.3f O3 %.3f %.3f %.3f rec160 %016llx\n", (unsigned long long)hle_frame, G, rec, b0,
            gw(b0 + 644), (double)F_(gw(b0 + 176)), (double)F_(gw(b0 + 180)), (double)F_(gw(b0 + 184)),
            (double)F_(gw(gw(b0 + 644) + 48)), (double)F_(gw(gw(b0 + 644) + 52)), (double)F_(gw(gw(b0 + 644) + 56)), (unsigned long long)gd_(rec + 160)); }
#endif
    return 1;
}
/* after a bone pass loop ran (ff12_nanim.c): a distant record's outputs kept for the next frame's skip */
void ff12_nhalf_bones_done(R5900Ctx *c, u32 rec)
{
    (void)c;
    if (h_state <= 0 || (h_state & 16) || !(h_state & 32) || last_kind != 2) return;
    RecSt *s = rec_st(rec);
    if (s->g != G || !s->elig || s->bone_g != G || s->skipped_prev) return;
    const int32_t n = (int16_t)gh(rec + 138), i0 = (int16_t)gh(rec + 136);
    if (n <= 0 || n > 256) return;
    const u32 bones = gw(rec + 132), need = 128u * (u32)n;
    if (s->snap_cap < need) { free(s->snap); s->snap = malloc(need); s->snap_cap = s->snap ? need : 0; if (!s->snap) return; }
    uint8_t *q = s->snap;
    for (int32_t j = 0; j < n; j++, q += 128) {
        const u32 b = bones + 656u * (u32)(int16_t)gh(bones + 656u * (u32)i0 + 2u * (u32)j);
        memcpy(q, hle_ram + ((b + 128) & (HLE_RAM_SIZE - 1)), 64);
        memcpy(q + 64, hle_ram + (gw(b + 644) & (HLE_RAM_SIZE - 1)), 64);
    }
    s->snap_g = G;
    s->snap_n = (u32)n;
#ifndef HLE_VITA
    if (dbg_on()) { const u32 b0 = bones + 656u * (u32)(int16_t)gh(bones + 656u * (u32)i0);
        LOG("NHALF dbg f%llu G%u: rec %08x FULL  b0 %08x +644 %08x W3 %.3f %.3f %.3f O3 %.3f %.3f %.3f rec160 %016llx\n", (unsigned long long)hle_frame, G, rec, b0,
            gw(b0 + 644), (double)F_(gw(b0 + 176)), (double)F_(gw(b0 + 180)), (double)F_(gw(b0 + 184)),
            (double)F_(gw(gw(b0 + 644) + 48)), (double)F_(gw(gw(b0 + 644) + 52)), (double)F_(gw(gw(b0 + 644) + 56)), (unsigned long long)gd_(rec + 160)); }
#endif
    h_cnt[7]++;
}

#ifndef HLE_VITA
/* (host check, FF12_NHALF_HASH=N: every N vblanks a digest of the game state the option must not change - the actor
   table [0x475b84] (64 x 0x680) and the instance records 0xa54d80 (64 x 0xb0: world matrices, flags, links) - and
   FF12_NHALF_ADUMP=<dir>: those bytes into <dir>/state_<frame>.bin; work/nhalf/sdiff.py compares two) */
static u64 fnv(const uint8_t *p, size_t n, u64 h) { for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ull; } return h; }
static void state_hash(void)
{
    static int every = -1;
    static const char *dir;
    if (every < 0) { const char *e = getenv("FF12_NHALF_HASH"); every = e ? atoi(e) : 0; dir = getenv("FF12_NHALF_ADUMP"); }
    if (every <= 0 || hle_frame % (u64)every) return;
    const u32 acts = gw(0x00475b84u);
    if (!acts) return;
    const uint8_t *a = hle_ram + (acts & (HLE_RAM_SIZE - 1)), *r = hle_ram + 0x00a54d80u;
    u64 ha = fnv(a, 64 * 0x680, 0xcbf29ce484222325ull), hr = fnv(r, 64 * 0xb0, 0xcbf29ce484222325ull);
    /* the same without the per-frame clip-space vector actor +0x1e0..+0x1ef (derived from a bone each frame: a skipped
       NPC's lags a frame) */
    u64 hb = 0xcbf29ce484222325ull;
    for (int i = 0; i < 64; i++) {
        hb = fnv(a + 0x680 * i, 0x1e0, hb);
        hb = fnv(a + 0x680 * i + 0x1f0, 0x680 - 0x1f0, hb);
    }
    LOG("NHALF hash f%llu: actors %016llx records %016llx actors-without-1e0 %016llx (table %08x)\n", (unsigned long long)hle_frame,
        (unsigned long long)ha, (unsigned long long)hr, (unsigned long long)hb, acts);
    if (dir) {
        char fn[512];
        snprintf(fn, sizeof fn, "%s/state_%06llu.bin", dir, (unsigned long long)hle_frame);
        FILE *f = fopen(fn, "wb");
        if (f) { fwrite(a, 1, 64 * 0x680, f); fwrite(r, 1, 64 * 0xb0, f); fclose(f); }
    }
}
#endif
void ff12_nhalf_stats(void)
{
    static u64 last;
#ifndef HLE_VITA
    state_hash();
#endif
    if (h_state <= 0 || hle_frame < last + 600) return;
    last = hle_frame;
    LOG("NHALF f%llu: game frames %u; bone pass loops %llu, skipped %llu; native animation calls %llu, sampling skipped "
        "%llu; distant decisions %llu (skip %llu); on-demand bone loops %llu (run); snapshots %llu\n", (unsigned long long)hle_frame, G,
        (unsigned long long)h_cnt[0], (unsigned long long)h_cnt[1], (unsigned long long)h_cnt[2],
        (unsigned long long)h_cnt[3], (unsigned long long)h_cnt[5], (unsigned long long)h_cnt[4],
        (unsigned long long)h_cnt[6], (unsigned long long)h_cnt[7]);
}
