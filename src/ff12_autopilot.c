/* ff12_autopilot.c - --autopilot N (default 0, host and Vita): an in-run bot that plays the game unattended for long
 * soak tests. It looks at the minimap (the top-right corner of the displayed picture, read back as pixels every
 * --apevery frames) and drives the pad through the core's pad filter (hle_pack_pad_filter: every pad path).
 *
 *   minimap: the walkable area is a dark blue fill with a cyan outline, exits are thick cyan bars on the outline,
 *   the leader is an orange ring (with an orange facing cone), enemies are red dots. North is up; the left stick is
 *   camera-relative, so the bot learns the camera's turn from how the ring moves for the stick it gives (closed loop).
 *
 * States (AUTOPILOT lines, run log / netlog):
 *   nohud   no minimap (title, loading, cutscene, dialogue, game over): Cross every 0.8 s (text, Load Game, the save
 *           list's default file), Circle sometimes after 60 s, Start + Cross after 120 s. Never Triangle (main menu).
 *   fight   red dots: walk to the nearest, stand next to it while the gambits fight (the leader's too), give up on a
 *           dot after 45 s.
 *   explore no red dots: walk to the nearest walkable cell not yet visited (a coarse visited map per zone); after
 *           --apzone seconds in a zone (or nothing left) to an exit not used yet (zone changes: the cache paths).
 *   stuck   the ring has not moved for 2.5 s with the stick held: sideways, then back, then a new target (the cell
 *           marked blocked).
 * The bot's own pad stream goes to --apout FILE (default ap_input.txt; host: the run dir, Vita: the data folder) in
 * the --record-input format, and as APIN lines in the log: a crash or a good route becomes a --replay-timed replay
 * (work/autopilot/ap_log2replay.py). --apstart S: the bot takes over at S seconds of game time (a --replay-timed boot
 * script runs before). AUTOPILOT MEM lines (Vita): main / CDRAM free, texture / render-target heaps, the shader
 * patcher, with peaks. --apdump N (host debug, FF12_AP_DUMP=<dir>): the minimap crop every N looks as PPM.
 * Off (0): nothing runs, the pad is the platform's (exact). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#ifdef HLE_VITA
#include <psp2/kernel/sysmem.h>
#endif

int ff12_ap_mode;                                  /* --autopilot N: 0 off, 1 explore + fight */
static int ap_every = 6;                           /* --apevery: frames (vblanks) between looks */
static double ap_start_s;                          /* --apstart: game seconds before the bot takes over */
static int ap_zone_s = 240;                        /* --apzone: seconds in a zone before it heads for an exit */
static int ap_dump;                                /* --apdump N: (host) the crop every N looks */
static unsigned ap_seed = 12345;                   /* --apseed */
static char ap_out[160] = "ap_input.txt";          /* --apout */
/* v2 */
static char ap_map[160];                           /* --apmap FILE: the zone maps + graph, loaded at start, saved every
                                                      2 min and at the end (host: the run dir or a path; Vita: the data
                                                      folder unless it starts with ux0:) */
static char ap_tgt_file[160];                      /* --aptarget FILE: "name zone x y [radius]" lines (--autopilot 2) */
static char ap_trace_file[160];                    /* --aptrace FILE: "t zone x y" lines of a route's recording run */
static int ap_areamap;                             /* --apareamap 1: on each zone entry, Select (the area map), its
                                                      title read as the zone's name, Circle */
static int ap_fight = 1;                           /* --apfight 0: walk on past red dots (the gambits still fight) */
static int ap_loop;                                /* --aploop 1: the target list again from the start */
static double ap_stop_s = -1;                      /* --apstop S: the run ends S game seconds after the last target */
static volatile int ap_force;                      /* the bot takes over now (a route replay left its recording) */

static void ap_tgt_inline(const char *v);
int ff12_ap_arg(int argc, char **argv, int *i)
{
    const char *a = argv[*i];
    if (*i + 1 >= argc) return 0;
    const char *v = argv[*i + 1];
    if (!strcmp(a, "--autopilot")) ff12_ap_mode = atoi(v);
    else if (!strcmp(a, "--apevery")) { ap_every = atoi(v); if (ap_every < 1) ap_every = 1; }
    else if (!strcmp(a, "--apstart")) ap_start_s = atof(v);
    else if (!strcmp(a, "--apzone")) ap_zone_s = atoi(v);
    else if (!strcmp(a, "--apdump")) ap_dump = atoi(v);
    else if (!strcmp(a, "--apseed")) ap_seed = (unsigned)strtoul(v, NULL, 0);
    else if (!strcmp(a, "--apmap")) snprintf(ap_map, sizeof ap_map, "%s", v);
    else if (!strcmp(a, "--aptarget")) snprintf(ap_tgt_file, sizeof ap_tgt_file, "%s", v);
    else if (!strcmp(a, "--aptgt")) ap_tgt_inline(v);   /* name,zone,x,y[,r]: a target without a file (repeatable) */
    else if (!strcmp(a, "--aptrace")) snprintf(ap_trace_file, sizeof ap_trace_file, "%s", v);
    else if (!strcmp(a, "--apfight")) ap_fight = atoi(v);
    else if (!strcmp(a, "--apareamap")) ap_areamap = atoi(v);
    else if (!strcmp(a, "--aploop")) ap_loop = atoi(v);
    else if (!strcmp(a, "--apstop")) ap_stop_s = atof(v);
    else if (!strcmp(a, "--apout")) {
        if (!strcmp(v, "input.txt")) { LOG("AUTOPILOT: --apout input.txt refused (the play recording's name)\n"); }
        else snprintf(ap_out, sizeof ap_out, "%s", v);
    } else return 0;
    (*i)++;
    return 1;
}

static unsigned rnd(void) { ap_seed = ap_seed * 1103515245u + 12345u; return (ap_seed >> 16) & 0x7fff; }

/* ------------------------------------------------------------------ the command (present thread -> game thread) */
/* the bot decides on the thread that presents (Vita: the GS thread; host: the game thread at the frame block) and
   the game's pad read takes the newest command: a stick (angle, 0..1) and button pulses (a mask pressed for 0.12 s) */
static volatile int cmd_lx = 0x80, cmd_ly = 0x80;
static volatile uint16_t cmd_pulse;
static volatile uint32_t cmd_pulse_seq;
static volatile int ap_active;                     /* the bot has taken over */

/* ------------------------------------------------------------------ the pad filter (core hook, game thread) */
static FILE *out_f;
static uint32_t pad_reads;
static uint64_t out_lines;
static void out_line(uint16_t m, const uint8_t st[4])
{
    static uint16_t lm;
    static uint8_t ls[4];
    static int any, failed;
    if (any && m == lm && !memcmp(st, ls, 4)) return;
    any = 1; lm = m; memcpy(ls, st, 4);
    out_lines++;
    LOG("APIN %u %llu %04x %02x %02x %02x %02x\n", pad_reads, (unsigned long long)hle_vtime, m, st[0], st[1], st[2], st[3]);
    if (failed) return;
    if (!out_f) {
        char path[300];
#ifdef HLE_VITA
        snprintf(path, sizeof path, "ux0:data/ps2rc/" HLE_PACK_NAME "/%s", ap_out);
#else
        snprintf(path, sizeof path, "%s", ap_out);
#endif
        if (!(out_f = fopen(path, "w"))) { failed = 1; LOG("AUTOPILOT: cannot create %s\n", path); return; }
        LOG("AUTOPILOT: the pad stream goes to %s (and APIN lines)\n", path);
        fprintf(out_f, "# ps2rc input recording: read vtime buttons rx ry lx ly (hex), a line per change (--autopilot)\n");
    }
    fprintf(out_f, "%u %llu %04x %02x %02x %02x %02x\n", pad_reads, (unsigned long long)hle_vtime, m, st[0], st[1], st[2],
            st[3]);
    static uint64_t last_flush;
    if (hle_vtime - last_flush > EE_HZ * 5) { fflush(out_f); last_flush = hle_vtime; }
}

void hle_pack_pad_filter(uint16_t *buttons, uint8_t sticks[4])
{
    { void ff12_pstate_pad(uint16_t *); ff12_pstate_pad(buttons); }   /* (lane PSTATE: the save-state chord) */
    if (!ff12_ap_mode) return;
    pad_reads++;
    if (!ap_active && ((double)hle_vtime / EE_HZ >= ap_start_s || ap_force)) {
        ap_active = 1;
        LOG("AUTOPILOT: takes over at vtime %.3f s (frame %llu, pad read %u)\n", (double)hle_vtime / EE_HZ,
            (unsigned long long)hle_frame, pad_reads);
    }
    if (ap_active) {
        static uint32_t seen_seq;
        static uint64_t pulse_until, pulse_gap_until;
        static uint16_t pulse_m;
        uint16_t m = 0;
        if (cmd_pulse_seq != seen_seq && hle_vtime >= pulse_gap_until) {
            seen_seq = cmd_pulse_seq;
            pulse_m = cmd_pulse;
            pulse_until = hle_vtime + EE_HZ * 12 / 100;
            pulse_gap_until = pulse_until + EE_HZ * 12 / 100;
        }
        if (hle_vtime < pulse_until) m = pulse_m;
        *buttons = m;
        sticks[0] = 0x80; sticks[1] = 0x80;
        sticks[2] = (uint8_t)cmd_lx; sticks[3] = (uint8_t)cmd_ly;
    }
    out_line(*buttons, sticks);
}

/* ------------------------------------------------------------------ vision */
#define RX 400                                     /* the minimap's box in display pixels (512 x 448) */
#define RY 0
#define RW 112
#define RH 130
#define RING_X 53                                  /* where the leader's ring sits in the box */
#define RING_Y 60
enum { C_NONE, C_FILL, C_LINE, C_ORANGE, C_RED, C_BLUE };
typedef struct {
    int hud, nfill, nline, norange, crystal, nglyph;      /* crystal: a save crystal's icon next to the ring */
    float px, py;                                  /* the leader (ring centre), box pixels */
    int ne;
    float ex[16], ey[16];                          /* red dots */
    int nx;
    float xx[8], xy[8];                            /* exits (thick cyan) */
    uint8_t cls[RH][RW];
} Look;
static Look lk;
static uint8_t rgb[RW * RH * 3];

static int classify(int r, int g, int b)
{
    int mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    if (r >= 170 && g >= 72 && r - g >= 40 && g - b >= 25) return C_ORANGE;   /* the leader's ring (f07f1d .. fcc779) */
    if (r >= 150 && g < 72 && b < 80 && r - g >= 100) return C_RED;
    if (g > 135 && b > 110 && r < 140 && g > r + 35) return C_LINE;
    if (b >= 200 && r < 110 && g < 110) return C_BLUE;   /* the save crystal's icon (deep blue / violet: 2c56fd, 3e18ea) */
    if (mx < 110 && b >= r + 6 && b + 10 >= g && g + 4 >= r) return C_FILL;
    return C_NONE;
}

/* blobs of one class (pixels up to 2 apart joined: the ring is thin and broken), centroids; returns the count */
static int blobs(int cl, int minpx, float *bx, float *by, int *bn, int max)
{
    static uint8_t seen[RH][RW];
    static int16_t qx[RW * RH], qy[RW * RH];
    memset(seen, 0, sizeof seen);
    int n = 0;
    for (int y = 0; y < RH; y++)
        for (int x = 0; x < RW; x++) {
            if (lk.cls[y][x] != cl || seen[y][x]) continue;
            int h = 0, t = 0;
            long sx = 0, sy = 0;
            qx[t] = (int16_t)x; qy[t] = (int16_t)y; t++; seen[y][x] = 1;
            while (h < t) {
                int cx = qx[h], cy = qy[h]; h++;
                sx += cx; sy += cy;
                for (int k = 0; k < 25; k++) {
                    int nx = cx + k % 5 - 2, ny = cy + k / 5 - 2;
                    if (nx < 0 || ny < 0 || nx >= RW || ny >= RH || seen[ny][nx] || lk.cls[ny][nx] != cl) continue;
                    seen[ny][nx] = 1;
                    qx[t] = (int16_t)nx; qy[t] = (int16_t)ny; t++;
                }
            }
            if (t < minpx || n >= max) continue;
            bx[n] = (float)sx / t; by[n] = (float)sy / t; bn[n] = t; n++;
        }
    return n;
}

static int exitc(int x, int y)
{
    const uint8_t *p = rgb + 3 * (y * RW + x);
    return p[1] >= 170 && p[0] <= 110 && p[2] >= 120;
}
static void look_analyse(void)
{
    lk.nfill = lk.nline = lk.norange = 0;
    for (int y = 0; y < RH; y++)
        for (int x = 0; x < RW; x++) {
            const uint8_t *p = rgb + 3 * (y * RW + x);
            int c = classify(p[0], p[1], p[2]);
            lk.cls[y][x] = (uint8_t)c;
            lk.nfill += c == C_FILL; lk.nline += c == C_LINE;
        }
    /* the leader: the minimap is centred on it, so the ring is always near (53, 60): the orange pixels within 9 of
       there (a bigger search merged gold scenery behind the minimap into the ring) */
    float bx[24], by[24];
    int bn[24], n;
    {
        int c = 0;
        float sx = 0, sy = 0;
        for (int y = RING_Y - 12; y <= RING_Y + 12; y++)
            for (int x = RING_X - 12; x <= RING_X + 12; x++)
                if ((x - RING_X) * (x - RING_X) + (y - RING_Y) * (y - RING_Y) <= 144 && lk.cls[y][x] == C_ORANGE) { c++; sx += x; sy += y; }
        lk.px = c ? sx / c : RING_X; lk.py = c ? sy / c : RING_Y;
        /* the minimap's "N" (grey, ~40 pixels; 0 without the minimap) */
        int ng = 0;
        for (int y = 3; y < 20; y++)
            for (int x = 44; x < 66; x++) {
                const uint8_t *p = rgb + 3 * (y * RW + x);
                int mn = p[0] < p[1] ? (p[0] < p[2] ? p[0] : p[2]) : (p[1] < p[2] ? p[1] : p[2]);
                int mx = p[0] > p[1] ? (p[0] > p[2] ? p[0] : p[2]) : (p[1] > p[2] ? p[1] : p[2]);
                ng += mn > 110 && mx - mn < 60;
            }
        lk.nglyph = ng;
        /* (a small area's map stops scrolling at its edges: the ring then sits off centre, up to ~6 px seen; red dots
           over a missing ring - a fallen leader - make a scattered, off-centre "ring") */
        lk.hud = c >= 8 && c <= 140 && (lk.nline >= 25 || lk.nfill >= 150 || ng >= 20) && fabsf(lk.px - RING_X) < 7 &&
                 fabsf(lk.py - RING_Y) < 7;
        if (lk.hud) {                              /* the ring itself: the orange pixels within 6 of the centroid */
            int c2 = 0;
            float x2 = 0, y2 = 0;
            for (int y = (int)lk.py - 6; y <= (int)lk.py + 6; y++)
                for (int x = (int)lk.px - 6; x <= (int)lk.px + 6; x++)
                    if (x >= 0 && y >= 0 && x < RW && y < RH && lk.cls[y][x] == C_ORANGE) { c2++; x2 += x; y2 += y; }
            if (c2 < 8 || c2 * 10 < c * 7) lk.hud = 0;   /* (scattered: dots, not a ring) */
            else { lk.px = x2 / c2; lk.py = y2 / c2; }
        }
        lk.norange = c;
    }
    int best = lk.hud ? 0 : -1;
    /* red dots away from the leader's ring and cone */
    n = blobs(C_RED, 2, bx, by, bn, 24);
    lk.ne = 0;
    for (int k = 0; k < n && lk.ne < 16; k++) {
        if (best >= 0 && (bx[k] - lk.px) * (bx[k] - lk.px) + (by[k] - lk.py) * (by[k] - lk.py) < 7 * 7) continue;
        if (bn[k] > 60) continue;
        lk.ex[lk.ne] = bx[k]; lk.ey[lk.ne] = by[k]; lk.ne++;
    }
    /* a save crystal (a blue diamond of 12+ pixels) within 16 pixels of the ring */
    n = blobs(C_BLUE, 22, bx, by, bn, 24);   /* (the crystal ~30 pixels; target circles 10-19) */
    lk.crystal = 0;
    for (int k = 0; k < n; k++)
        if (best >= 0 && (bx[k] - lk.px) * (bx[k] - lk.px) + (by[k] - lk.py) * (by[k] - lk.py) < 16 * 16) lk.crystal = 1;
    /* exits: bright cyan (49c5a2) with the same all around: the bars are 3-4 pixels thick, the outline 1-2 (and
       paler, 6eb3a2), a doubled outline under the camera's cone gives a few */
    static uint8_t thick[RH][RW];
    memset(thick, 0, sizeof thick);
    for (int y = 1; y < RH - 1; y++)
        for (int x = 1; x < RW - 1; x++)
            if (exitc(x, y) && exitc(x, y - 1) && exitc(x, y + 1) && exitc(x - 1, y) && exitc(x + 1, y)) thick[y][x] = 1;
    lk.nx = 0;
    {   /* blobs of 8+ thick pixels: the bars (a doubled outline gives a few scattered ones) */
        static uint8_t save[RH][RW];
        memcpy(save, lk.cls, sizeof save);
        for (int y = 0; y < RH; y++)
            for (int x = 0; x < RW; x++) lk.cls[y][x] = thick[y][x] ? C_LINE : C_NONE;
        n = blobs(C_LINE, 10, bx, by, bn, 24);
        memcpy(lk.cls, save, sizeof save);
        for (int k = 0; k < n && lk.nx < 8; k++)
            if ((best < 0 || !((bx[k] - lk.px) * (bx[k] - lk.px) + (by[k] - lk.py) * (by[k] - lk.py) < 13 * 13))) {
                lk.xx[lk.nx] = bx[k]; lk.xy[lk.nx] = by[k]; lk.nx++;
            }
    }
}

/* ------------------------------------------------------------------ zones: a map per zone in world pixels
   The minimap is centred on the leader: the ring stays put and the map scrolls under it. Each look's outline (cyan) is
   registered against the last look's (a shift of up to 6 pixels) and the offset world = box + (ox, oy) follows the
   shift. Per zone a canvas (2-pixel cells, CWxCW) counts outline and fill hits; a zone is recognised again by
   registering a look's outline against every canvas. Visit cells are 4 pixels (2 x 2 canvas cells). */
#define CW 224                                     /* canvas cells (448 world pixels: Golmore's big zones ran off 320) */
#define VW (CW / 2)                                /* visit cells */
#define WMID 224.f                                 /* a new zone's first ring position (world pixels) */
#define MAXZ 20
typedef struct {
    uint8_t line[CW][CW], fill[CW][CW], seen[CW][CW];
    uint8_t visit[VW][VW];                         /* 1 visited, 2 blocked (stuck there / gave up) */
    float exx[12], exy[12];                        /* exits (world pixels), how often taken */
    uint8_t exused[12];
    int nex;
    double secs, last;
    int visits, fights, id, giveups;
    uint32_t title;                                /* the area map's title text (hash): the zone's name */
    int title_tries;                               /* (this run: area-map reads tried while untitled) */
} Zone;
static Zone *zones[MAXZ];
static int nzones, zcur = -1, zchanges, zids, map_start = -1;   /* map_start: the map's first zone (its save point) */
static float ox, oy;                               /* world = box + (ox, oy) */
static uint8_t prev_line[RH][RW];
static int have_prev, lost_n;

static int ring_near(int x, int y) { float dx = x - lk.px, dy = y - lk.py; return dx * dx + dy * dy < 13 * 13; }
static int line_px(int x, int y) { return lk.cls[y][x] == C_LINE && y >= 20 && !ring_near(x, y); }

/* the shift (screen pixels) of this look's outline against the key look's (prev_line: the look the offset was last
   re-keyed at, so sub-pixel steps add up instead of rounding away look by look): score = outline pixels that land on
   the key's outline (3 x 3 tolerance) */
static int reg_prev(int *bdx, int *bdy, int *n_out)
{
    static uint8_t dil[RH][RW];
    memset(dil, 0, sizeof dil);
    for (int y = 1; y < RH - 1; y++)
        for (int x = 1; x < RW - 1; x++)
            if (prev_line[y][x])
                for (int k = 0; k < 9; k++) dil[y + k / 3 - 1][x + k % 3 - 1] = 1;
    static int16_t px_[RW * RH], py_[RW * RH];
    int n = 0;
    for (int y = 0; y < RH; y++)
        for (int x = 0; x < RW; x++) if (line_px(x, y)) { px_[n] = (int16_t)x; py_[n] = (int16_t)y; n++; }
    *n_out = n;
    int best = -1;
    *bdx = *bdy = 0;
    for (int r = 0; r <= 12; r++)                  /* rings of growing shift: ties keep the smaller one */
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++) {
                if (abs(dx) != r && abs(dy) != r) continue;
                int sc = 0;
                for (int i = 0; i < n; i++) {
                    int x = px_[i] - dx, y = py_[i] - dy;
                    if (x >= 0 && y >= 0 && x < RW && y < RH) sc += dil[y][x];
                }
                if (sc > best) { best = sc; *bdx = dx; *bdy = dy; }
            }
    return best;
}

/* this look against the zone's canvas near (*cx, *cy) (+-4 px): outline pixels on canvas cells that have mostly been
   outline (a 4-neighbour tolerance); ties keep the nearer offset. Returns the share matched (0: too little known) */
static double canvas_track(Zone *z, float *cx0, float *cy0)
{
    static int16_t px_[200], py_[200];
    int n = 0, tot = 0;
    for (int y = 0; y < RH; y++)
        for (int x = 0; x < RW; x++) tot += line_px(x, y);
    if (tot < 30) return 0;
    int step = tot / 150 + 1, k = 0;
    for (int y = 0; y < RH; y++)
        for (int x = 0; x < RW; x++)
            if (line_px(x, y) && (k++ % step) == 0 && n < 200) { px_[n] = (int16_t)x; py_[n] = (int16_t)y; n++; }
    int lx = (int)lroundf(*cx0), ly = (int)lroundf(*cy0), best = -1, bx = lx, by = ly, known = 0;
    for (int i = 0; i < n; i++) {
        int cx = (px_[i] + lx) >> 1, cy = (py_[i] + ly) >> 1;
        known += cx >= 0 && cy >= 0 && cx < CW && cy < CW && z->seen[cy][cx] >= 3;
    }
    if (known * 2 < n) return 0;                   /* (mostly new ground: nothing to hold on to) */
#define LN(cx, cy) (z->line[cy][cx] >= 1 && z->line[cy][cx] * 3 >= z->seen[cy][cx])
    for (int dy = -4; dy <= 4; dy++)
        for (int dx = -4; dx <= 4; dx++) {
            int sc = 0;
            for (int i = 0; i < n; i++) {
                int cx = (px_[i] + lx + dx) >> 1, cy = (py_[i] + ly + dy) >> 1;
                if (cx < 1 || cy < 1 || cx >= CW - 1 || cy >= CW - 1) continue;
                sc += LN(cx, cy) || LN(cx - 1, cy) || LN(cx + 1, cy) || LN(cx, cy - 1) || LN(cx, cy + 1);
            }
            if (sc > best || (sc == best && abs(dx) + abs(dy) < abs(bx - lx) + abs(by - ly))) { best = sc; bx = lx + dx; by = ly + dy; }
        }
#undef LN
    *cx0 = (float)bx; *cy0 = (float)by;
    return (double)best / n;
}

static void canvas_add(Zone *z)
{
    for (int y = 20; y < RH; y++)
        for (int x = 0; x < RW; x++) {
            if (ring_near(x, y)) continue;
            int cx = (int)((x + ox) / 2), cy = (int)((y + oy) / 2);
            if (cx < 0 || cy < 0 || cx >= CW || cy >= CW) continue;
            if (z->seen[cy][cx] < 250) z->seen[cy][cx]++;
            if (lk.cls[y][x] == C_LINE && z->line[cy][cx] < 250) z->line[cy][cx]++;
            if (lk.cls[y][x] == C_FILL && z->fill[cy][cx] < 250) z->fill[cy][cx]++;
        }
}

/* this look against a zone's canvas: the best offset and the share of outline pixels on its outline */
static double rz_f, rz_b, rz_fa;                 /* the last reg_zone's parts: forward, backward, fill */
static double reg_zone_w(Zone *z, float *box, float *boy, int local);
static double reg_zone(Zone *z, float *box, float *boy) { return reg_zone_w(z, box, boy, 0); }
/* local: only offsets within 10 px of (*box, *boy) (the drift check against the zone's canvas) */
static double reg_zone_w(Zone *z, float *box, float *boy, int local)
{
    static int16_t px_[200], py_[200];
    int n = 0, tot = 0;
    for (int y = 0; y < RH; y++)
        for (int x = 0; x < RW; x++) if (line_px(x, y)) tot++;
    if (tot < 30) return 0;
    int step = tot / 150 + 1, k = 0;
    for (int y = 0; y < RH; y++)
        for (int x = 0; x < RW; x++)
            if (line_px(x, y) && (k++ % step) == 0 && n < 200) { px_[n] = (int16_t)x; py_[n] = (int16_t)y; n++; }
    int best = -1, bx = 0, by = 0, lx = (int)lroundf(*box), ly = (int)lroundf(*boy);
    for (int pass = local ? 1 : 0; pass < 2; pass++) {
        if (local && best < 0) { bx = lx; by = ly; }
        int rr = local ? 10 : 3;
        int x0 = pass ? bx - rr : 8 - (int)lk.px, x1 = pass ? bx + rr : 2 * CW - 8 - (int)lk.px;
        int y0 = pass ? by - rr : 8 - (int)lk.py, y1 = pass ? by + rr : 2 * CW - 8 - (int)lk.py;
        int st = pass ? 1 : 4;
        for (int oy_ = y0; oy_ <= y1; oy_ += st)
            for (int ox_ = x0; ox_ <= x1; ox_ += st) {
                int sc = 0;
                for (int i = 0; i < n; i++) {
                    int cx = (px_[i] + ox_) >> 1, cy = (py_[i] + oy_) >> 1;
                    if (cx < 1 || cy < 1 || cx >= CW - 1 || cy >= CW - 1) continue;
                    sc += z->line[cy][cx] >= 2 || z->line[cy][cx - 1] >= 2 || z->line[cy][cx + 1] >= 2 ||
                          z->line[cy - 1][cx] >= 2 || z->line[cy + 1][cx] >= 2;
                }
                if (sc > best || (local && sc == best && abs(ox_ - lx) + abs(oy_ - ly) < abs(bx - lx) + abs(by - ly))) {
                    best = sc; bx = ox_; by = oy_;
                }
            }
    }
    *box = (float)bx; *boy = (float)by;
    if (!n) return 0;
    /* the other way: the canvas's outline (seen often) inside this look's box must be on this look's outline */
    int m = 0, hit = 0;
    for (int y = 20; y < RH; y += 2)
        for (int x = 0; x < RW; x += 2) {
            if (ring_near(x, y)) continue;
            int cx = (x + bx) >> 1, cy = (y + by) >> 1;
            if (cx < 0 || cy < 0 || cx >= CW || cy >= CW || z->seen[cy][cx] < 4 || z->line[cy][cx] * 2 < z->seen[cy][cx]) continue;
            m++;
            int ok = 0;
            for (int k = 0; k < 25 && !ok; k++) {   /* (5 x 5: the canvas's outline is the glow of many looks) */
                int xx = x + k % 5 - 2, yy = y + k / 5 - 2;
                ok = xx >= 0 && yy >= 0 && xx < RW && yy < RH && lk.cls[yy][xx] == C_LINE;
            }
            hit += ok;
        }
    double f = (double)best / n, b2 = m >= 10 ? (double)hit / m : 0;
    /* and the fill: this look's fill pixels on the canvas's walkable area (fill or outline) where it was seen */
    int fm = 0, fh = 0;
    for (int y = 20; y < RH; y += 2)
        for (int x = 0; x < RW; x += 2) {
            if (lk.cls[y][x] != C_FILL || ring_near(x, y)) continue;
            int cx = (x + bx) >> 1, cy = (y + by) >> 1;
            if (cx < 0 || cy < 0 || cx >= CW || cy >= CW || z->seen[cy][cx] < 3) continue;
            fm++;
            fh += z->fill[cy][cx] * 2 >= z->seen[cy][cx] || z->line[cy][cx] >= 2;
        }
    double fa = fm >= 20 ? (double)fh / fm : 1;
    rz_f = f; rz_b = b2; rz_fa = fa;
    double r = f < b2 ? f : b2;
    return r < fa ? r : fa;
}

/* ------------------------------------------------------------------ the bot */
enum { S_WAIT, S_NOHUD, S_EXPLORE, S_FIGHT, S_EXIT, S_STUCK, S_GOTO, S_N };
static const char *const st_name[S_N] = {"wait", "nohud", "explore", "fight", "exit", "stuck", "goto"};
static int st = S_WAIT;
static uint64_t look_n;
static double now_s;                               /* game seconds of this look */
#define HIST 64
static float hx[HIST], hy[HIST];                   /* the leader in world pixels */
static double ht[HIST];
static int hn;
static float wx, wy;                               /* the leader now (world) */
static float cam_c = 1, cam_s = 0;                 /* the camera's turn: world direction = stick direction rotated */
static int cam_n;
static float tgt_x, tgt_y;                         /* world */
static int tgt_kind;                               /* 0 none, 1 cell, 2 enemy, 3 exit */
static double tgt_since;
static float stick_a = -1;                         /* the stick's angle (rad, screen convention), <0: centred */
static double stick_since, still_since, nohud_since = -1, last_press, exit_push_until;
static int stuck_step, seen_hud, crystal_near, exit_k = -1, resume_exit;   /* resume_exit: a fight broke off a walk to an exit */
static double fight_since, fight_cool_until;
static uint64_t n_stuck, n_fights, n_presses, n_nohud, n_lost, n_watchdog, n_drift, n_targets, n_titles, n_merges;
static double t_fight, t_explore, t_nohud, t_stuck;
static int nohud_presses, hud_looks, maponly_looks;            /* hud_looks: looks with the minimap since it came back */

static void set_state(int s, const char *why)
{
    if (s == st) return;
    LOG("AUTOPILOT f%llu t%.1f %s -> %s (%s) zone %d at %.0f,%.0f\n", (unsigned long long)hle_frame, now_s, st_name[st],
        st_name[s], why, zcur >= 0 ? zones[zcur]->id : -1, wx, wy);
    st = s;
}
static void stick(float a, float mag)
{
    if (a < 0 || mag <= 0) { cmd_lx = 0x80; cmd_ly = 0x80; stick_a = -1; return; }
    float q = roundf(a / (float)(M_PI / 8)) * (float)(M_PI / 8);   /* 16 directions (fewer pad changes), full tilt */
    if (q >= 2 * (float)M_PI - 0.01f) q = 0;
    if (stick_a < 0 || fabsf(q - stick_a) > 0.01f) { stick_since = now_s; stick_a = q; }
    int lx = 0x80 + (int)lroundf(cosf(q) * 127 * mag), ly = 0x80 + (int)lroundf(sinf(q) * 127 * mag);
    cmd_lx = lx < 0 ? 0 : lx > 255 ? 255 : lx;
    cmd_ly = ly < 0 ? 0 : ly > 255 ? 255 : ly;
}
static float wrap(float a) { while (a < 0) a += 2 * (float)M_PI; while (a >= 2 * (float)M_PI) a -= 2 * (float)M_PI; return a; }
/* walk toward a world direction: the stick turned back by the camera's learnt turn (a change of under 30 degrees is
   kept off the stick unless it has been held 0.5 s: fewer pad changes) */
static void walk_dir(float dx, float dy)
{
    float a = wrap(atan2f(dy, dx) - atan2f(cam_s, cam_c));
    if (stick_a >= 0) {
        float d = fabsf(a - stick_a);
        if (d > (float)M_PI) d = 2 * (float)M_PI - d;
        if (d < (float)M_PI / 6 && now_s - stick_since < 0.5) return;
    }
    stick(a, 1);
}
static void press(uint16_t m)
{
    cmd_pulse = m;
    cmd_pulse_seq++;
    n_presses++;
    last_press = now_s;
}

/* the camera: the leader's world motion over the last ~0.5 s against the stick held over it */
static void cam_learn(void)
{
    if (hn < 2 || stick_a < 0 || now_s - stick_since < 0.6) return;
    int j = (hn - 1) % HIST, k = -1;
    for (int b = 1; b < hn && b < HIST; b++) {
        int i = (hn - 1 - b) % HIST;
        if (ht[j] - ht[i] >= 0.45) { k = i; break; }
    }
    if (k < 0 || ht[k] < stick_since) return;
    float dx = hx[j] - hx[k], dy = hy[j] - hy[k], d = sqrtf(dx * dx + dy * dy);
    if (d < 1.5f || d > 25) return;
    float ca = atan2f(dy, dx) - stick_a;
    float w = cam_n < 3 ? 0.7f : 0.35f;
    cam_c = (1 - w) * cam_c + w * cosf(ca);
    cam_s = (1 - w) * cam_s + w * sinf(ca);
    float l = sqrtf(cam_c * cam_c + cam_s * cam_s);
    if (l > 1e-3f) { cam_c /= l; cam_s /= l; }
    if (cam_n++ < 3 || (cam_n & 255) == 0)
        LOG("AUTOPILOT f%llu cam %.0f deg (moved %.1f px at stick %.0f deg)\n", (unsigned long long)hle_frame,
            atan2f(cam_s, cam_c) * 180 / (float)M_PI, d, stick_a * 180 / (float)M_PI);
}

static int moved_recently(double secs, float px)
{
    if (hn < 2) return 1;
    int j = (hn - 1) % HIST;
    for (int b = 1; b < hn && b < HIST; b++) {
        int i = (hn - 1 - b) % HIST;
        float dx = hx[j] - hx[i], dy = hy[j] - hy[i];
        if (dx * dx + dy * dy > px * px) return 1;
        if (ht[j] - ht[i] >= secs) return 0;
    }
    return 1;
}

/* an edge: leaving zone `from` at world (fx, fy) (an exit) arrived in zone `to` at (ex, ey) */
typedef struct { int from, to, n; float fx, fy, ex, ey, hx, hy; } Edge;   /* (hx, hy: the way it was walking) */
#define MAXE 160
static Edge edges[MAXE];
static int nedges, last_edge = -1, ent_from = -1;   /* ent_*: where this entry came from (title_apply checks edges) */
static float ent_fx, ent_fy;                /* last_edge: the edge noted at this zone entry */
static void edge_note(int from, float fx, float fy, int to, float ex, float ey);
static Zone *zone_by_id(int id);
static int exit_near_r(Zone *z, float x, float y, float r);
#define exit_near(z, x, y) exit_near_r(z, x, y, 16.f)
static int leave_zone_g = -1, leave_exit_g = -1;   /* (set when the minimap goes; the edge is noted at the next zone) */
static float leave_x_g, leave_y_g, leave_ex_g, leave_ey_g, leave_hx_g, leave_hy_g;
static double entry_until;                        /* a new zone: camera-forward until then */
static float route_hx, route_hy;                 /* the heading to push through the route's exit (0, 0: none) */
static void zone_enter(const char *why)
{
    int best = -1;
    double bs = 0;
    float bx = 0, by = 0;
    for (int z = 0; z < nzones; z++) {
        float x, y;
        double s = reg_zone(zones[z], &x, &y);
        if (s > bs) { bs = s; best = z; bx = x; by = y; }
    }
    /* priors: the zone a known edge from where it left leads to, or (first look) the map's start zone: 0.45 is
       enough for it unless another zone matches 0.15 better */
    int exp_id = -1;
    if (leave_zone_g >= 0) {
        for (int e = 0; e < nedges; e++)
            if (edges[e].from == leave_zone_g && fabsf(edges[e].fx - (leave_exit_g >= 0 ? leave_ex_g : leave_x_g)) < 24 &&
                fabsf(edges[e].fy - (leave_exit_g >= 0 ? leave_ey_g : leave_y_g)) < 24) { exp_id = edges[e].to; break; }
        for (int e = 0; exp_id < 0 && e < nedges; e++)   /* (an edge walked back: left near its arrival point) */
            if (edges[e].to == leave_zone_g && fabsf(edges[e].ex - leave_x_g) < 24 && fabsf(edges[e].ey - leave_y_g) < 24) exp_id = edges[e].from;
    } else if (zcur < 0) exp_id = map_start;
    for (int k = 0; exp_id >= 0 && k < nzones; k++)
        if (zones[k]->id == exp_id) {
            float x, y;
            double s2 = reg_zone(zones[k], &x, &y);
            /* (the minimap shows only what the save had revealed: the canvas may hold more outline than this look -
               with a prior the backward share is not required: the look's outline and fill on the canvas suffice) */
            int ok = (s2 >= 0.45 || (rz_f >= 0.85 && rz_fa >= 0.7)) && (s2 + 0.15 >= bs || rz_f >= 0.95);
            if (ok) { best = k; bs = s2 > 0.7 ? s2 : 0.7; bx = x; by = y; }
            LOG("AUTOPILOT f%llu expected zone %d (%s): match %.2f (outline %.2f, back %.2f, fill %.2f)%s\n",
                (unsigned long long)hle_frame, exp_id, leave_zone_g >= 0 ? "edge" : "map start", s2, rz_f, rz_b, rz_fa,
                ok ? "" : " - not taken");
        }
    int prev = zcur, isnew = 0;
    if (best >= 0 && bs >= 0.7) { zcur = best; ox = bx; oy = by; }
    else {
        if (nzones < MAXZ) zones[zcur = nzones++] = calloc(1, sizeof(Zone));
        else {                                     /* full: the zone not seen for longest is forgotten */
            int o = 0;
            for (int z = 1; z < nzones; z++) if (zones[z]->last < zones[o]->last) o = z;
            memset(zones[o], 0, sizeof(Zone));
            zcur = o;
        }
        if (!zones[zcur]) { LOG("AUTOPILOT: out of memory for a zone map\n"); ff12_ap_mode = 0; return; }
        zones[zcur]->id = zids++;
        ox = WMID - lk.px; oy = WMID - lk.py;
        isnew = 1;
    }
    Zone *z = zones[zcur];
    if (map_start < 0) map_start = z->id;
    zchanges += zcur != prev || isnew;
    z->visits++;
    LOG("AUTOPILOT f%llu t%.1f ZONE %d (%s; %s, match %.2f, visit %d) from %d; zones %d, entries %d\n",
        (unsigned long long)hle_frame, now_s, z->id, why, isnew ? "new" : "known", bs, z->visits,
        prev >= 0 ? zones[prev]->id : -1, zids, zchanges);
    last_edge = -1;
    ent_from = -1;
    /* the graph: left the last zone through an exit and arrived somewhere else */
    {   /* (no exit bar near where it left, but a black screen under 8 s: a zone load - the leave point is the exit;
           longer: a game over / dialogue, no edge) */
        double gone = nohud_since >= 0 ? now_s - nohud_since : 99;
        if (leave_zone_g >= 0 && leave_zone_g != z->id && (leave_exit_g >= 0 || gone < 8)) {
            if (leave_exit_g < 0) {
                Zone *lz = zone_by_id(leave_zone_g);
                if (lz) { int k = exit_near(lz, leave_x_g, leave_y_g); if (k >= 0) { leave_ex_g = lz->exx[k]; leave_ey_g = lz->exy[k]; } }
                else { leave_ex_g = leave_x_g; leave_ey_g = leave_y_g; }
            }
            edge_note(leave_zone_g, leave_ex_g, leave_ey_g, z->id, lk.px + ox, lk.py + oy);
            ent_from = leave_zone_g; ent_fx = leave_ex_g; ent_fy = leave_ey_g;
        }
    }
    leave_zone_g = -1;
    hn = 0;
    tgt_kind = 0;
    exit_k = -1;
    resume_exit = 0;
    route_hx = route_hy = 0;
    entry_until = now_s + 1.0;                     /* (the camera turned with the zone: forward 1 s, learn it anew) */
    exit_push_until = 0;                           /* (a push through the last zone's exit ends with it) */
    cam_n = 0;
    have_prev = 0;
    lost_n = 0;
}

/* walkable visit cell: the canvas mostly fill where it has been seen (or an exit) */
static int walkable(Zone *z, int vx, int vy)
{
    int f = 0, s = 0, l = 0;
    for (int k = 0; k < 4; k++) {
        int cx = vx * 2 + (k & 1), cy = vy * 2 + (k >> 1);
        f += z->fill[cy][cx]; s += z->seen[cy][cx]; l += z->line[cy][cx];
    }
    return s >= 3 && f * 2 >= s && l * 4 < s;
}
/* breadth-first search over walkable visit cells from the leader: the nearest cell that `want` accepts; the target is
   the path's cell 3 steps on (a waypoint: walls are walked around) */
static int16_t bfs_par[VW * VW];
static int bfs(Zone *z, int (*want)(Zone *, int, int), float *tx, float *ty, int *dist)
{
    static int16_t q[VW * VW];
    int sx = (int)(wx / 4), sy = (int)(wy / 4);
    if (sx < 0 || sy < 0 || sx >= VW || sy >= VW) return 0;
    memset(bfs_par, 0xff, sizeof bfs_par);
    int h = 0, t = 0, found = -1;
    q[t++] = (int16_t)(sy * VW + sx);
    bfs_par[sy * VW + sx] = (int16_t)(sy * VW + sx);
    while (h < t) {
        int c = q[h++], cx = c % VW, cy = c / VW;
        if (c != sy * VW + sx && want(z, cx, cy)) { found = c; break; }
        for (int k = 0; k < 8; k++) {
            static const int d[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
            int nx = cx + d[k][0], ny = cy + d[k][1];
            if (nx < 0 || ny < 0 || nx >= VW || ny >= VW || bfs_par[ny * VW + nx] >= 0) continue;
            if (z->visit[ny][nx] == 2 || !(walkable(z, nx, ny) || want(z, nx, ny))) continue;
            bfs_par[ny * VW + nx] = (int16_t)c;
            q[t++] = (int16_t)(ny * VW + nx);
        }
    }
    if (found < 0) return 0;
    static int path[VW * VW];
    int n = 0;
    for (int c = found; n < VW * VW; c = bfs_par[c]) { path[n++] = c; if (c == bfs_par[c]) break; }
    *dist = n;
    int w = path[n - 1 - (n - 1 < 3 ? n - 1 : 3)];   /* (path[n-1] is the start) */
    *tx = (w % VW) * 4 + 2.f; *ty = (w / VW) * 4 + 2.f;
    return 1;
}
static int want_unvisited(Zone *z, int x, int y) { return z->visit[y][x] == 0 && walkable(z, x, y); }
static int want_exit(Zone *z, int x, int y)
{
    if (exit_k < 0) return 0;
    float dx = x * 4 + 2 - z->exx[exit_k], dy = y * 4 + 2 - z->exy[exit_k];
    return dx * dx + dy * dy < 6 * 6;
}

static void exits_note(Zone *z)
{
    for (int k = 0; k < lk.nx; k++) {
        float x = lk.xx[k] + ox, y = lk.xy[k] + oy;
        int j;
        for (j = 0; j < z->nex; j++)
            if (fabsf(z->exx[j] - x) < 10 && fabsf(z->exy[j] - y) < 10) break;
        if (j == z->nex && z->nex < 12) {
            z->exx[j] = x; z->exy[j] = y; z->exused[j] = 0; z->nex++;
            LOG("AUTOPILOT f%llu zone %d exit %d at %.0f,%.0f\n", (unsigned long long)hle_frame, z->id, j, x, y);
        }
    }
}
static int pick_exit(Zone *z)
{
    int best = -1;
    float bd = 1e9f;
    for (int k = 0; k < z->nex; k++) {
        float dx = z->exx[k] - wx, dy = z->exy[k] - wy, d = sqrtf(dx * dx + dy * dy) + z->exused[k] * 400 + (float)(rnd() % 40);
        if (d < bd) { bd = d; best = k; }
    }
    if (best < 0) return 0;
    exit_k = best;
    tgt_kind = 3;
    tgt_since = now_s;
    return 1;
}

/* ------------------------------------------------------------------ v2: the zone graph, the map file, targets, traces */
/* an edge: leaving zone `from` at world (fx, fy) (an exit bar) arrived in zone `to` at (ex, ey) */

static Zone *zone_by_id(int id)
{
    for (int z = 0; z < nzones; z++) if (zones[z]->id == id) return zones[z];
    return NULL;
}
static void edge_note(int from, float fx, float fy, int to, float ex, float ey)
{
    for (int e = 0; e < nedges; e++)
        if (edges[e].from == from && edges[e].to == to && fabsf(edges[e].fx - fx) < 16 && fabsf(edges[e].fy - fy) < 16) {
            edges[e].n++;
            last_edge = e;
            return;
        }
    for (int e = 0; e < nedges && !(ap_areamap && ap_active); e++)   /* the same exit said to lead elsewhere: walking it
                                                      is the proof, the old edge (e.g. one noted before the area-map
                                                      titles) is re-pointed - with titles on, once the title has spoken */
        if (edges[e].from == from && edges[e].to != to && fabsf(edges[e].fx - fx) < 12 && fabsf(edges[e].fy - fy) < 12) {
            LOG("AUTOPILOT EDGE %d corrected: zone %d at %.0f,%.0f -> zone %d (was zone %d)\n", e, from, fx, fy, to, edges[e].to);
            edges[e].to = to; edges[e].ex = ex; edges[e].ey = ey; edges[e].n = 1;
            edges[e].hx = leave_hx_g; edges[e].hy = leave_hy_g;
            last_edge = e;
            return;
        }
    if (nedges >= MAXE) return;
    last_edge = nedges;
    edges[nedges++] = (Edge){from, to, 1, fx, fy, ex, ey, leave_hx_g, leave_hy_g};
    LOG("AUTOPILOT EDGE %d: zone %d at %.0f,%.0f heading %.2f,%.2f -> zone %d at %.0f,%.0f\n", nedges - 1, from, fx, fy,
        leave_hx_g, leave_hy_g, to, ex, ey);
}

/* the map file: "APMAP2" (CW = 224), counts, then per zone its numbers, exits and the canvas as run-length bytes (one byte a
   2-px cell: bit 0 seen 3+, bit 1 mostly fill, bit 2 mostly outline, bits 3-4 the visit state of its visit cell),
   then the edges */
static void map_path(char *p, size_t n)
{
#ifdef HLE_VITA
    if (!strncmp(ap_map, "ux0:", 4)) snprintf(p, n, "%s", ap_map);
    else snprintf(p, n, "ux0:data/ps2rc/" HLE_PACK_NAME "/%s", ap_map);
#else
    snprintf(p, n, "%s", ap_map);
#endif
}
static void rle_put(FILE *f, const uint8_t *b, int n)
{
    for (int i = 0; i < n;) {
        int j = i;
        while (j < n && j - i < 255 && b[j] == b[i]) j++;
        fputc(j - i, f); fputc(b[i], f);
        i = j;
    }
}
static int rle_get(FILE *f, uint8_t *b, int n)
{
    for (int i = 0; i < n;) {
        int c = fgetc(f), v = fgetc(f);
        if (c <= 0 || v < 0 || i + c > n) return 0;
        memset(b + i, v, (size_t)c);
        i += c;
    }
    return 1;
}
static void map_save(const char *why)
{
    if (!ap_map[0] || !nzones) return;
    char p[300], t[310];
    map_path(p, sizeof p);
    snprintf(t, sizeof t, "%s.tmp", p);
    FILE *f = fopen(t, "wb");
    if (!f) { LOG("AUTOPILOT: cannot write the map %s\n", t); return; }
    int32_t h[4] = {nzones, nedges, zids, map_start};
    fwrite("APMAP3\n", 1, 7, f);
    fwrite(h, sizeof h, 1, f);
    static uint8_t cell[CW * CW];
    for (int k = 0; k < nzones; k++) {
        Zone *z = zones[k];
        int32_t zi[5] = {z->id, z->visits, z->fights, z->nex, (int32_t)z->title};
        float zf[1 + 24] = {(float)z->secs};
        for (int e = 0; e < 12; e++) { zf[1 + e] = z->exx[e]; zf[13 + e] = z->exy[e]; }
        fwrite(zi, sizeof zi, 1, f);
        fwrite(zf, sizeof zf, 1, f);
        fwrite(z->exused, 12, 1, f);
        for (int y = 0; y < CW; y++)
            for (int x = 0; x < CW; x++) {
                int sn = z->seen[y][x];
                cell[y * CW + x] = (uint8_t)((sn >= 3) | (sn && z->fill[y][x] * 2 >= sn) << 1 |
                                             (z->line[y][x] >= 2 && z->line[y][x] * 4 >= sn) << 2 | (z->visit[y / 2][x / 2] & 3) << 3);
            }
        rle_put(f, cell, CW * CW);
    }
    fwrite(edges, sizeof(Edge), (size_t)nedges, f);
    int ok = fclose(f) == 0;
    remove(p);
    if (ok && rename(t, p) == 0) LOG("AUTOPILOT MAP saved %s (%s): %d zones, %d edges\n", p, why, nzones, nedges);
    else LOG("AUTOPILOT: map save to %s failed\n", p);
}
static void map_load(void)
{
    if (!ap_map[0]) return;
    char p[300], m[8] = {0};
    map_path(p, sizeof p);
    FILE *f = fopen(p, "rb");
    if (!f) { LOG("AUTOPILOT MAP %s: none yet (a new one)\n", p); return; }
    int32_t h[4];
    if (fread(m, 1, 7, f) != 7 || memcmp(m, "APMAP3\n", 7) || fread(h, sizeof h, 1, f) != 1 || h[0] < 0 || h[0] > MAXZ ||
        h[1] < 0 || h[1] > MAXE) { LOG("AUTOPILOT MAP %s: not a map file (ignored)\n", p); fclose(f); return; }
    static uint8_t cell[CW * CW];
    for (int k = 0; k < h[0]; k++) {
        Zone *z = calloc(1, sizeof(Zone));
        int32_t zi[5];
        float zf[25];
        if (!z || fread(zi, sizeof zi, 1, f) != 1 || fread(zf, sizeof zf, 1, f) != 1 || fread(z->exused, 12, 1, f) != 1 ||
            !rle_get(f, cell, CW * CW)) { free(z); LOG("AUTOPILOT MAP %s: truncated at zone %d\n", p, k); break; }
        z->id = zi[0]; z->visits = zi[1]; z->fights = zi[2]; z->nex = zi[3] < 0 || zi[3] > 12 ? 0 : zi[3];
        z->title = (uint32_t)zi[4];
        z->secs = zf[0];
        for (int e = 0; e < 12; e++) { z->exx[e] = zf[1 + e]; z->exy[e] = zf[13 + e]; }
        for (int y = 0; y < CW; y++)
            for (int x = 0; x < CW; x++) {
                uint8_t c = cell[y * CW + x];
                z->seen[y][x] = (c & 1) ? 4 : 0;
                z->fill[y][x] = (c & 2) ? 4 : 0;
                z->line[y][x] = (c & 4) ? 4 : 0;
                if (c >> 3) z->visit[y / 2][x / 2] = (uint8_t)((c >> 3) & 3);
            }
        zones[nzones++] = z;
    }
    if ((int)fread(edges, sizeof(Edge), (size_t)h[1], f) == h[1]) nedges = h[1];
    fclose(f);
    zids = h[2];
    map_start = h[3];
    for (int z = 0; z < nzones; z++) if (zones[z]->id >= zids) zids = zones[z]->id + 1;
    LOG("AUTOPILOT MAP loaded %s: %d zones, %d edges (next id %d)\n", p, nzones, nedges, zids);
}

/* targets: "name zone x y [radius]" (--autopilot 2: in order) */
typedef struct { char name[32]; int zone; float x, y, r; } Target;
#define MAXT 32
static Target tgts[MAXT];
static int ntgts, tgt_cur;
static void ap_tgt_inline(const char *v)
{
    Target t = {{0}, 0, 0, 0, 8};
    if (ntgts < MAXT && sscanf(v, "%31[^,],%d,%f,%f,%f", t.name, &t.zone, &t.x, &t.y, &t.r) >= 4) tgts[ntgts++] = t;
    else LOG("AUTOPILOT: --aptgt %s: not name,zone,x,y[,r]\n", v);
}
static int open_data(const char *name, char *p, size_t n)
{
#ifdef HLE_VITA
    if (!strncmp(name, "ux0:", 4)) snprintf(p, n, "%s", name);
    else snprintf(p, n, "ux0:data/ps2rc/" HLE_PACK_NAME "/%s", name);
#else
    snprintf(p, n, "%s", name);
#endif
    return 1;
}
static void targets_load(void)
{
    if (!ap_tgt_file[0]) return;
    char p[300], line[200];
    open_data(ap_tgt_file, p, sizeof p);
    FILE *f = fopen(p, "r");
    if (!f) { LOG("AUTOPILOT: cannot open the targets %s\n", p); return; }
    while (fgets(line, sizeof line, f) && ntgts < MAXT) {
        Target t = {{0}, 0, 0, 0, 8};
        if (line[0] == '#' || sscanf(line, "%31s %d %f %f %f", t.name, &t.zone, &t.x, &t.y, &t.r) < 4) continue;
        tgts[ntgts++] = t;
    }
    fclose(f);
    LOG("AUTOPILOT: %d targets from %s\n", ntgts, p);
}

/* a route's recording: "t zone x y" every 2 s (ap_route.py from its POS lines); while the replay runs (before the
   takeover) this run's position is compared with it: 3 checks in a row off (another zone, or 16+ px away) = the
   replay has left the recording, the bot takes over there */
typedef struct { float t, x, y; int zone; uint32_t h; } TrPt;
static TrPt *trace;
static int ntrace, trace_bad, trace_done, trace_same, trace_checked;
static uint32_t cur_hash, pos_hash;               /* this look's minimap hash; the POS line's */
static double hash_since;
static int frozen_k;
static uint64_t n_frozen;
static void trace_load(void)
{
    if (!ap_trace_file[0]) return;
    char p[300], line[160];
    open_data(ap_trace_file, p, sizeof p);
    FILE *f = fopen(p, "r");
    if (!f) { LOG("AUTOPILOT: cannot open the trace %s\n", p); return; }
    int cap = 0;
    while (fgets(line, sizeof line, f)) {
        TrPt q;
        q.h = 0;
        if (sscanf(line, "%f %d %f %f %x", &q.t, &q.zone, &q.x, &q.y, &q.h) < 4) continue;
        if (ntrace == cap) { TrPt *n = realloc(trace, (size_t)(cap = cap ? cap * 2 : 1024) * sizeof *n); if (!n) break; trace = n; }
        trace[ntrace++] = q;
    }
    fclose(f);
    LOG("AUTOPILOT: route trace %s: %d points to t %.0f\n", p, ntrace, ntrace ? trace[ntrace - 1].t : 0.0);
}
static void trace_check(void)
{
    if (!ntrace || trace_done || ap_active || zcur < 0) return;
    int i = 0;
    uint64_t ns = (uint64_t)(now_s * 59.94 + 0.5) / 120;   /* (the trace point of this 120-frame slot, before or after now) */
    while (i + 1 < ntrace && (uint64_t)(trace[i + 1].t * 59.94f + 0.5f) / 120 <= ns) i++;
    if (now_s > trace[ntrace - 1].t + 2) {
        trace_done = 1;
        LOG("AUTOPILOT ROUTE %s to the trace's end (t %.0f): %d of %d points checked, %d with the same minimap pixels\n",
            trace_checked ? "in step" : "NOT CHECKED", trace[ntrace - 1].t, trace_checked, ntrace, trace_same);
        return;
    }
    if ((uint64_t)(trace[i].t * 59.94f + 0.5f) / 120 != (uint64_t)(now_s * 59.94 + 0.5) / 120) return;   /* (the same slot) */
    {   /* the trace point of this slot (the loop above stops at the last one at or before now) */ }
    if ((uint64_t)(trace[i].t * 59.94f + 0.5f) != (uint64_t)(now_s * 59.94 + 0.5)) {   /* another frame of the slot:
                                                      positions only (pixels differ frame to frame) */
        float dx = trace[i].x - wx, dy = trace[i].y - wy;
        int off = trace[i].zone != zones[zcur]->id || dx * dx + dy * dy > 16 * 16;
        trace_checked++;
        trace_bad = off ? trace_bad + 1 : 0;
        if (trace_bad >= 3) { trace_done = 1; ap_force = 1; LOG("AUTOPILOT ROUTE DIVERGED at t%.0f: the bot takes over\n", now_s); }
        return;
    }
    trace_checked++;
    if (trace[i].h && trace[i].h == pos_hash) { trace_same++; trace_bad = 0; return; }   /* the same pixels: in step */
    float dx = trace[i].x - wx, dy = trace[i].y - wy;
    int off = trace[i].zone != zones[zcur]->id || dx * dx + dy * dy > 16 * 16;
    trace_bad = off ? trace_bad + 1 : 0;
    if (off) LOG("AUTOPILOT ROUTE check t%.0f: recorded zone %d at %.0f,%.0f, now zone %d at %.0f,%.0f\n", now_s,
                 trace[i].zone, trace[i].x, trace[i].y, zones[zcur]->id, wx, wy);
    if (trace_bad >= 3) {
        trace_done = 1;
        ap_force = 1;
        LOG("AUTOPILOT ROUTE DIVERGED at t%.0f: the bot takes over\n", now_s);
    }
}

/* the zone graph: the first edge of a shortest path (in zone changes) from `from` to `to`, -1 if none known */
static int route_edge(int from, int to)
{
    int dist[256], first[256], q[256], h = 0, t = 0;
    if (from < 0 || to < 0 || from >= 256 || to >= 256) return -1;
    for (int i = 0; i < 256; i++) { dist[i] = -1; first[i] = -1; }
    dist[from] = 0;
    q[t++] = from;
    while (h < t) {
        int c = q[h++];
        if (c == to) return first[c];
        for (int r = 0; r < 2; r++)                /* (r 1: an edge walked back - its arrival point is the exit) */
            for (int e = 0; e < nedges; e++) {
                int a0 = r ? edges[e].to : edges[e].from, d = r ? edges[e].from : edges[e].to;
                if (a0 != c || d < 0 || d >= 256 || dist[d] >= 0) continue;
                dist[d] = dist[c] + 1;
                first[d] = c == from ? (r ? -2 - e : e) : first[c];
                q[t++] = d;
            }
    }
    return -1;   /* (>= 0: an edge; <= -2: edge -2-r walked back) */
}
/* the zone's exit nearest a world point (added if none within 16 px) */
static int exit_near_r(Zone *z, float x, float y, float r)
{
    int b = -1;
    float bd = r * r;
    for (int k = 0; k < z->nex; k++) {
        float dx = z->exx[k] - x, dy = z->exy[k] - y, d = dx * dx + dy * dy;
        if (d < bd) { bd = d; b = k; }
    }
    if (b < 0 && z->nex < 12) { b = z->nex++; z->exx[b] = x; z->exy[b] = y; z->exused[b] = 0; }
    return b;
}
static float tg_x, tg_y;                           /* (want_target) */
static int want_target(Zone *z, int x, int y) { (void)z; float dx = x * 4 + 2 - tg_x, dy = y * 4 + 2 - tg_y; return dx * dx + dy * dy < 5 * 5; }

static void stats_line(const char *what)
{
    LOG("AUTOPILOT %s f%llu t%.0f: state %s, zone %d, zones %d (entries %d), fights %llu (%.0f s), stuck %llu (%.0f s), "
        "explore %.0f s, nohud %llu (%.0f s), map lost %llu, drift fixes %llu, watchdog %llu, edges %d, targets %llu, presses %llu, "
        "pad changes %llu, cam %.0f deg, titles read %llu, title merges %llu\n", what,
        (unsigned long long)hle_frame, now_s, st_name[st], zcur >= 0 ? zones[zcur]->id : -1, zids, zchanges,
        (unsigned long long)n_fights, t_fight, (unsigned long long)n_stuck, t_stuck, t_explore,
        (unsigned long long)n_nohud, t_nohud, (unsigned long long)n_lost, (unsigned long long)n_drift, (unsigned long long)n_watchdog,
        nedges, (unsigned long long)n_targets, (unsigned long long)n_presses,
        (unsigned long long)out_lines, atan2f(cam_s, cam_c) * 180 / (float)M_PI, (unsigned long long)n_titles,
        (unsigned long long)n_merges);
}

/* memory: AUTOPILOT MEM lines with peaks (Vita: the GPU heaps and the shader patcher, vita/ff12_gpu_gxm.c) */
int ff12_gxm_ap_mem(char *buf, int n) __attribute__((weak));
static void mem_line(void)
{
    char b[400];
    int o = 0;
#ifdef HLE_VITA
    SceKernelFreeMemorySizeInfo fm;
    memset(&fm, 0, sizeof fm);
    fm.size = sizeof fm;
    sceKernelGetFreeMemorySize(&fm);
    static int lo_main = 1 << 30, lo_cdram = 1 << 30;
    int mk = fm.size_user >> 10, ck = fm.size_cdram >> 10;
    if (mk < lo_main) lo_main = mk;
    if (ck < lo_cdram) lo_cdram = ck;
    o = snprintf(b, sizeof b, "free main %d KB (low %d), cdram %d KB (low %d), phycont %d KB", mk, lo_main, ck, lo_cdram,
                 fm.size_phycont >> 10);
#endif
    if (ff12_gxm_ap_mem && o < (int)sizeof b - 8) {
        if (o) o += snprintf(b + o, sizeof b - o, "; ");
        o += ff12_gxm_ap_mem(b + o, (int)sizeof b - o);
    }
    if (o) LOG("AUTOPILOT MEM f%llu t%.0f: %s\n", (unsigned long long)hle_frame, now_s, b);
}

static void dump_crop(void)
{
#ifndef HLE_VITA
    const char *d = getenv("FF12_AP_DUMP");
    if (!d || !ap_dump || look_n % (uint64_t)ap_dump) return;
    char p[400];
    snprintf(p, sizeof p, "%s/mm_%07llu.ppm", d, (unsigned long long)hle_frame);
    FILE *f = fopen(p, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", RW, RH);
    fwrite(rgb, 3, sizeof rgb / 3, f);
    fclose(f);
    LOG("AUTOPILOT DUMP f%llu hud %d ring %.2f %.2f world %.1f %.1f fill %d line %d red %d exits %d crystal %d\n",
        (unsigned long long)hle_frame, lk.hud, lk.px, lk.py, wx, wy, lk.nfill, lk.nline, lk.ne, lk.nx, lk.crystal);
    if (getenv("FF12_AP_RAMDUMP")) {               /* (RE: guest RAM with each crop, to find the leader's position) */
        snprintf(p, sizeof p, "%s/ram_%07llu.bin", d, (unsigned long long)hle_frame);
        if ((f = fopen(p, "wb"))) { fwrite(hle_ram, 1, hle_ram_end < (32u << 20) ? hle_ram_end : (32u << 20), f); fclose(f); }
    }
#endif
}

/* --apareamap: FF12's area map (Select; Circle closes it - Select does not) shows the area with its zones and the
   title "Area/Zone". The title's white text pixels, hashed, name the zone exactly: duplicates made by the minimap
   matching are merged into the named zone, a wrong match is corrected, and the edge just noted is re-pointed */
static uint64_t ap_dispfb;
static int ap_disph, am_step, am_presses, am_hud;
static double am_t, am_retry_at;
static int am_retried;
int ff12_gpu_display_rect(uint64_t dispfb, int dh, int x, int y, int w, int h, uint8_t *rgb);
static uint32_t title_hash(int *bits)
{
    static uint8_t t[256 * 22 * 3];
    *bits = 0;
    if (!ff12_gpu_display_rect(ap_dispfb, ap_disph, 20, 8, 256, 22, t)) {
        /* (the area map is shown from GS memory, not a render target: the picture from memory, as the Vita's
           display does when DISPFB has no target) */
        extern uint64_t ff12_dispfb, ff12_display;
        int gs_display_rgb(uint8_t *rgb, int maxw, int maxh, int *w, int *h);
        static uint8_t *full;
        if (!full && !(full = malloc(512 * 448 * 3))) return 0;
        uint64_t pm = hle_mem_read(NULL, 0x12000000u, 8);
        uint64_t sd = ff12_dispfb, sp = ff12_display;
        ff12_dispfb = hle_mem_read(NULL, (pm & 2) ? 0x12000090u : 0x12000070u, 8);
        ff12_display = hle_mem_read(NULL, (pm & 2) ? 0x120000A0u : 0x12000080u, 8);
        int w = 0, hh = 0, ok = gs_display_rgb(full, 512, 448, &w, &hh);
        ff12_dispfb = sd; ff12_display = sp;
        if (!ok || w < 276 || hh < 30) return 0;
        for (int y = 0; y < 22; y++) memcpy(t + 3 * (y * 256), full + 3 * ((y + 8) * w + 20), 256 * 3);
        static int said;
        if (!said++) LOG("AUTOPILOT: the area map read from GS memory (%dx%d)\n", w, hh);
    }
    uint32_t h = 2166136261u;
    for (int i = 0; i < 256 * 22; i++) {
        const uint8_t *p = t + 3 * i;
        int on = p[0] > 150 && p[1] > 150 && p[2] > 150;
        *bits += on;
        h = (h ^ (uint32_t)(on ? i : 0)) * 16777619u;
    }
    {   /* the rest of a long title (x 276..475) */
        static uint8_t t2[200 * 22 * 3];
        if (ff12_gpu_display_rect(ap_dispfb, ap_disph, 276, 8, 200, 22, t2))
            for (int i = 0; i < 200 * 22; i++) {
                const uint8_t *p = t2 + 3 * i;
                int on = p[0] > 150 && p[1] > 150 && p[2] > 150;
                h = (h ^ (uint32_t)(on ? 100000 + i : 0)) * 16777619u;
            }
    }
#ifndef HLE_VITA
    const char *d = getenv("FF12_AP_DUMP");
    if (d && *bits >= 30) {                        /* (host debug: the title as read) */
        char p[400];
        snprintf(p, sizeof p, "%s/title_%07llu_%08x.ppm", d, (unsigned long long)hle_frame, h);
        FILE *f = fopen(p, "wb");
        if (f) { fprintf(f, "P6\n256 22\n255\n"); fwrite(t, 3, 256 * 22, f); fclose(f); }
    }
#endif
    return *bits >= 30 ? h : 0;
}
static int zone_alloc(void)
{
    int k;
    if (nzones < MAXZ) { zones[k = nzones++] = calloc(1, sizeof(Zone)); if (!zones[k]) { nzones--; return -1; } }
    else {
        k = 0;
        for (int z = 1; z < nzones; z++) if (zones[z]->last < zones[k]->last) k = z;
        memset(zones[k], 0, sizeof(Zone));
    }
    zones[k]->id = zids++;
    return k;
}
/* the title has named the zone this entry arrived in: an old edge from the same exit to another zone is re-pointed */
static void edges_check(int to)
{
    if (ent_from < 0) return;
    for (int e = 0; e < nedges; e++)
        if (edges[e].from == ent_from && edges[e].to != to && fabsf(edges[e].fx - ent_fx) < 12 && fabsf(edges[e].fy - ent_fy) < 12) {
            LOG("AUTOPILOT EDGE %d corrected by the title: zone %d at %.0f,%.0f -> zone %d (was zone %d)\n", e, ent_from,
                ent_fx, ent_fy, to, edges[e].to);
            edges[e].to = to; edges[e].ex = lk.px + ox; edges[e].ey = lk.py + oy;
        }
}
static void title_apply(uint32_t h)
{
    Zone *z = zones[zcur];
    int k = -1;
    for (int j = 0; j < nzones; j++) if (zones[j]->title == h) { k = j; break; }
    if (k == zcur) {
        LOG("AUTOPILOT f%llu t%.1f TITLE %08x: zone %d confirmed\n", (unsigned long long)hle_frame, now_s, h, z->id);
        edges_check(z->id);
        return;
    }
    int oldid = z->id, fresh = z->visits <= 1 && z->secs < 10;
    if (k < 0 && !z->title) { z->title = h; LOG("AUTOPILOT f%llu t%.1f TITLE %08x: zone %d named\n", (unsigned long long)hle_frame, now_s, h, oldid); return; }
    if (k < 0) {                                   /* the minimap match was wrong and the named zone is new */
        k = zone_alloc();
        if (k < 0) return;
        zones[k]->title = h;
        zones[k]->visits = 1;
        ox = WMID - lk.px; oy = WMID - lk.py;
    } else {                                       /* the named zone is known: there, at its canvas's offset */
        float x = ox, y = oy;
        double m = reg_zone(zones[k], &x, &y);
        if (m >= 0.3 || rz_f >= 0.8) { ox = x; oy = y; }
        else { x = ox; y = oy; }
        zones[k]->visits++;
    }
    int nid = zones[k]->id;
    if (last_edge >= 0 && edges[last_edge].to == oldid) { edges[last_edge].to = nid; edges[last_edge].ex = lk.px + ox; edges[last_edge].ey = lk.py + oy; }
    if (map_start == oldid) map_start = nid;
    n_merges++;
    LOG("AUTOPILOT f%llu t%.1f TITLE %08x: zone %d is zone %d%s\n", (unsigned long long)hle_frame, now_s, h, oldid, nid,
        fresh ? " (the minimap's new zone dropped)" : " (a wrong minimap match)");
    if (fresh) {                                   /* a zone made at this entry: dropped, its edges re-pointed */
        for (int e = 0; e < nedges; e++) { if (edges[e].from == oldid) edges[e].from = nid; if (edges[e].to == oldid) edges[e].to = nid; }
        Zone *zk = zones[k];
        free(zones[zcur]);
        zones[zcur] = zones[--nzones];
        for (int j = 0; j < nzones; j++) if (zones[j] == zk) k = j;
    }
    zcur = k;
    have_prev = 0;
    hn = 0;
    edges_check(nid);
    /* (after the re-point: the same edge twice - keep one) */
    for (int e = 0; e < nedges; e++)
        for (int f = e + 1; f < nedges; f++)
            if (edges[f].from == edges[e].from && edges[f].to == edges[e].to && fabsf(edges[f].fx - edges[e].fx) < 12 &&
                fabsf(edges[f].fy - edges[e].fy) < 12) {
                if (last_edge == f) last_edge = e;
                edges[f] = edges[--nedges];
                if (last_edge == nedges) last_edge = f;
                f--;
            }
    /* (a black screen inside one zone - a fight, a menu - is no zone change: its edge, now zone -> same zone, goes) */
    for (int e = 0; e < nedges;)
        if (edges[e].from == edges[e].to) { edges[e] = edges[--nedges]; if (last_edge == nedges) last_edge = e; else if (last_edge == e) last_edge = -1; }
        else e++;
}
/* the area-map steps (a zone entry, the bot acting): 1 Select; 2 the map up (the minimap gone 1 s): the title read,
   Circle; 3 the minimap back (3 looks) - else Circle again (3 tries), then the no-minimap handling takes over */
static int areamap_step(void)
{
    switch (am_step) {
    case 1:                                        /* (stand still 0.5 s first: Select while running was not heard) */
        stick(-1, 0);
        am_step = 4; am_t = now_s;
        return 1;
    case 4:
        stick(-1, 0);
        if (now_s - am_t < 0.5) return 1;
        press(0x0001);
        am_step = 2; am_t = now_s; am_presses = 0;
        return 1;
    case 2: {                                      /* (the map fades in over ~1.5 s: the title read each look until the
                                                      same text twice in a row) */
        static uint32_t prev_h;
        stick(-1, 0);
        int bits = 0;
        uint32_t h = (!lk.hud && now_s - am_t >= 0.5) ? title_hash(&bits) : 0;
        if (h && h == prev_h) {
            press(0x2000);
            am_step = 3; am_t = now_s; am_hud = 0; prev_h = 0;
            n_titles++;
            title_apply(h);
        } else if (now_s - am_t > 5) {
            LOG("AUTOPILOT f%llu t%.1f area map: no title (%s; %d text pixels)\n", (unsigned long long)hle_frame, now_s,
                lk.hud ? "the minimap still up" : "no stable text", bits);
            if (!lk.hud) { press(0x2000); am_step = 3; am_t = now_s; am_hud = 0; }
            else { am_step = 0; if (!am_retried) { am_retried = 1; am_retry_at = now_s + 4; } }   /* (Select unheard:
                                                      right after a load - once more 4 s later) */
            prev_h = 0;
        } else prev_h = h;
        return 1;
    }
    case 3:
        stick(-1, 0);
        if (lk.hud) { if (++am_hud >= 3) { am_step = 0; nohud_since = -1; entry_until = now_s + 1.0; cam_n = 0; } return 1; }   /* (the
                                                      camera-forward second after the map, not while it was up) */
        am_hud = 0;
        if (now_s - am_t > 3) {
            if (am_presses++ < 3) { press(0x2000); am_t = now_s; }
            else { LOG("AUTOPILOT f%llu t%.1f area map: the minimap did not come back\n", (unsigned long long)hle_frame, now_s); am_step = 0; }
        }
        return 1;
    }
    am_step = 0;
    return 0;
}

static void decide(void)
{
    float tx_, ty_;
    int dist_;
    static double last_t;
    double step = last_t ? now_s - last_t : 0;
    last_t = now_s;
    if (st == S_FIGHT) t_fight += step; else if (st == S_EXPLORE || st == S_EXIT || st == S_GOTO) t_explore += step;
    else if (st == S_NOHUD) t_nohud += step; else if (st == S_STUCK) t_stuck += step;
    int act = ap_active;                           /* (0: observing - a boot or route replay drives the pad) */
    if (am_retry_at > 0 && now_s >= am_retry_at && lk.hud && act) { am_retry_at = 0; am_step = 1; }
    if (am_step && act && areamap_step()) return;
    static int was_act;
    if (act && !was_act && nohud_since >= 0) { nohud_since = now_s; nohud_presses = 0; }   /* (the black screen counts
                                                     from the takeover: the observed boot is not "60 s without it") */
    was_act = act;
    if (st == S_WAIT && act) {
        if (lk.hud && zcur >= 0) set_state(S_EXPLORE, "takeover");   /* (after a route replay: where it is) */
        else set_state(S_NOHUD, "start");
    }

    /* no minimap: dialogue, cutscene, loading, title, game over */
    /* (the map without the ring for 1.5 s: a fallen leader's Select Leader panel - not the minimap fading in) */
    maponly_looks = (!lk.hud && lk.nline >= 60 && lk.nfill >= 300) ? maponly_looks + 1 : 0;
    if (!lk.hud) {
        hud_looks = 0;
        if (nohud_since < 0) { nohud_since = now_s; nohud_presses = 0; }
        if (now_s - nohud_since > 1.0 && st != S_NOHUD) {
            if ((st == S_EXIT || resume_exit) && exit_k >= 0 && zcur >= 0 && zones[zcur]->exused[exit_k] < 250) zones[zcur]->exused[exit_k]++;
            if (zcur >= 0) {                       /* (for the graph: through which exit, if any, the zone was left) */
                Zone *lz = zones[zcur];
                int k = -1;
                if ((st == S_EXIT || resume_exit) && exit_k >= 0) k = exit_k;
                else {
                    float bd = 20.f * 20.f;
                    for (int j = 0; j < lz->nex; j++) {
                        float dx = lz->exx[j] - wx, dy = lz->exy[j] - wy, d = dx * dx + dy * dy;
                        if (d < bd) { bd = d; k = j; }
                    }
                }
                leave_zone_g = lz->id; leave_exit_g = k; leave_x_g = wx; leave_y_g = wy;
                leave_hx_g = leave_hy_g = 0;       /* the heading over the last ~1 s with the minimap */
                if (hn >= 2) {
                    int j = (hn - 1) % HIST;
                    for (int b = 1; b < hn && b < HIST; b++) {
                        int i = (hn - 1 - b) % HIST;
                        if (ht[j] - ht[i] < 0.8) continue;
                        float dx = hx[j] - hx[i], dy = hy[j] - hy[i], l = sqrtf(dx * dx + dy * dy);
                        if (l > 1.5f) { leave_hx_g = dx / l; leave_hy_g = dy / l; }
                        break;
                    }
                }
                if (k >= 0) { leave_ex_g = lz->exx[k]; leave_ey_g = lz->exy[k]; }
            }
            set_state(S_NOHUD, "minimap gone");
            n_nohud++;
        }
        if (st == S_NOHUD && act) {
            stick(-1, 0);
            double gone = now_s - nohud_since;
            /* (the first takeover: a load's fade-in may stand the leader at a save crystal - wait for the minimap first;
               gone next to a crystal: its menu - Circle first, never Cross into "Save") */
            int wait = !seen_hud && gone < 20;
            if (!wait && gone > 1.0 && now_s - last_press >= 0.8) {
                uint16_t m = 0x4000;                                      /* Cross: text, Load Game, the save list */
                if (maponly_looks >= 15) {                  /* the map without the ring: the leader is down
                                                                             (stone, KO) and "Select Leader" waits: Down
                                                                             (the next member), Cross */
                    m = (nohud_presses & 1) ? 0x4000 : 0x0040;
                    if (!(nohud_presses & 1) && nohud_presses % 8 == 0)
                        LOG("AUTOPILOT f%llu t%.1f map without the leader: Select Leader (Down, Cross)\n",
                            (unsigned long long)hle_frame, now_s);
                } else if (crystal_near && nohud_presses < 6) m = 0x2000; /* Circle */
                else if (gone > 20) {
                    /* a menu the game opened: the party menu after the active members all fell ("Assign members to
                       the party": Cross enters the list at its first row; Cross toggles a row in / out). Down + Cross
                       on rows 2-7 turns the fallen party out and the reserves in; Circle, Circle closes the menu.
                       Then Cross x5 (text), Circle x2 (other menus), and again */
                    static const uint16_t seq[22] = {0x4000, 0x0040, 0x4000, 0x0040, 0x4000, 0x0040, 0x4000, 0x0040,
                                                     0x4000, 0x0040, 0x4000, 0x0040, 0x4000, 0x2000, 0x2000, 0x4000,
                                                     0x4000, 0x4000, 0x4000, 0x4000, 0x2000, 0x2000};
                    static int k;
                    if (gone < 21) k = 0;
                    if (k % 22 == 0) LOG("AUTOPILOT f%llu t%.1f no minimap for %.0f s: party-menu sequence\n",
                                         (unsigned long long)hle_frame, now_s, gone);
                    m = seq[k++ % 22];
                }
                else if (gone > 120 && nohud_presses % 23 == 22) m = 0x0008;   /* Start (a narration: Start, Cross) */
                press(m);
                nohud_presses++;
            }
            static double next_log;
            if (gone < 1.5) next_log = 60;
            if (gone >= next_log) {
                next_log += 60;
                LOG("AUTOPILOT f%llu t%.1f no minimap for %.0f s (presses %d)\n", (unsigned long long)hle_frame, now_s, gone,
                    nohud_presses);
            }
        }
        return;
    }
    crystal_near = lk.crystal;
    /* (the minimap fades in after a black screen: the zone is entered on the 4th look with it, 0.3 s on) */
    if (st == S_NOHUD || zcur < 0) {
        if (++hud_looks < 4) { stick(-1, 0); return; }
    }
    hud_looks = 0;
    if (st == S_NOHUD || zcur < 0) {
        zone_enter(!seen_hud ? "first look" : "after no minimap");
        if (!ff12_ap_mode) return;
        if (seen_hud && act) press(0x2000);        /* Circle: a battle menu a Cross opened is closed */
        seen_hud = 1;
        if (act) set_state(S_EXPLORE, "minimap back");
        else st = S_WAIT;
        if (act && ap_areamap) { am_step = 1; am_retried = 0; am_retry_at = 0; return; }
    }
    nohud_since = -1;
    Zone *z = zones[zcur];
    z->secs += step;
    z->last = now_s;
    /* where the map went: register against the key look (offset key_ox/oy) */
    static float key_ox, key_oy;
    int dx = 0, dy = 0, n = 0, sc = have_prev ? reg_prev(&dx, &dy, &n) : 0, rekey = !have_prev;
    if (have_prev && n >= 40 && sc * 4 < n * 3) {  /* (under 75 %: keep the offset; 4 in a row: the map is lost) */
        if (++lost_n >= 4) {
            n_lost++; lost_n = 0; rekey = 1;
            float x = ox, y = oy;                  /* (back onto the zone's canvas if it matches near here) */
            if (reg_zone_w(z, &x, &y, 1) >= 0.5) { ox = x; oy = y; }
        }   /* (re-keyed where it was: icons and effects over the
                                                     map in a fight; a zone change has a black screen: nohud) */
    } else if (have_prev && n >= 15) {
        lost_n = 0;
        ox = key_ox - (float)dx; oy = key_oy - (float)dy;
        if (abs(dx) > 6 || abs(dy) > 6 || sc * 10 < n * 9) rekey = 1;
    }
#ifndef HLE_VITA
    { static int dbg = -1; if (dbg < 0) dbg = getenv("FF12_AP_DBG") != NULL;
      if (dbg) LOG("AUTOPILOT REG f%llu shift %d,%d score %d of %d offset %.0f,%.0f%s\n", (unsigned long long)hle_frame, dx, dy, sc, n, ox, oy, rekey ? " key" : ""); }
#endif
    if (have_prev && lost_n == 0) {                /* drift: every look onto the zone's own canvas (+-4 px) */
        float x = ox, y = oy;
        double m = canvas_track(z, &x, &y);
        if (m >= 0.5 && (x != ox || y != oy)) {
            if (fabsf(x - ox) + fabsf(y - oy) >= 2) n_drift++;
            ox = x; oy = y;
            rekey = 1;                             /* (else the next look's key shift undoes it) */
        }
    }
    if (rekey) {
        key_ox = ox; key_oy = oy;
        for (int y = 0; y < RH; y++)
            for (int x = 0; x < RW; x++) prev_line[y][x] = (uint8_t)line_px(x, y);
    }
    have_prev = 1;
    canvas_add(z);
    exits_note(z);
    wx = lk.px + ox; wy = lk.py + oy;
    int i = hn % HIST;
    hx[i] = wx; hy[i] = wy; ht[i] = now_s; hn++;
    for (int k = 0; k < 9; k++) {                  /* visited: the leader's cell and around it */
        int vx = (int)(wx / 4) + k % 3 - 1, vy = (int)(wy / 4) + k / 3 - 1;
        if (vx >= 0 && vy >= 0 && vx < VW && vy < VW && z->visit[vy][vx] == 0) z->visit[vy][vx] = 1;
    }
    if (act) cam_learn();
    static uint64_t pos_slot = ~0ull;              /* (a fixed grid: the first look of each 120-frame slot - the same
                                                      frames in a recording and its replay, whatever the bot did) */
    uint64_t slot = (uint64_t)(now_s * 59.94 + 0.5) / 120;
    if (slot != pos_slot) {
        pos_slot = slot;
        uint32_t hh = 2166136261u;                 /* the minimap's pixels: equal in a replay that is in step */
        for (size_t i = 0; i < sizeof rgb; i++) hh = (hh ^ rgb[i]) * 16777619u;
        LOG("AUTOPILOT POS f%llu t%.0f zone %d at %.0f,%.0f %s h%08x\n", (unsigned long long)hle_frame, now_s, z->id, wx,
            wy, st_name[st], hh);
        pos_hash = hh;
        trace_check();
    }
    /* watchdog: 40 s without moving 3 px (fights and stuck turns included) - a menu the minimap shows through (a
       "Select Leader" panel: its cursor starts on a member who can lead, so Cross first; Circles close a battle menu a
       Cross opened); each firing without progress in between tries the next way out; one press each 0.8 s */
    static float wd_x, wd_y;
    static double wd_t, wd_until;
    static int wd_k, wd_seq, wd_same;
    if (fabsf(wx - wd_x) + fabsf(wy - wd_y) > 3 || hn < 2) { wd_x = wx; wd_y = wy; wd_t = now_s; wd_same = 0; }
    if (now_s - wd_t > 40 && wd_until < now_s) {
        n_watchdog++;
        /* (a different way out each time it fires without progress in between: Select Leader, a target list, a
           battle menu, a pause) */
        static const char *const wn[5] = {"Cross, Circle x3", "Down, Cross, Circle, Circle", "Circle x4", "Start, Start",
                                          "Up, Cross, Circle, Circle"};
        wd_seq = wd_same ? (wd_seq + 1) % 5 : 0;
        LOG("AUTOPILOT f%llu t%.1f WATCHDOG: no progress for 40 s (state %s, zone %d at %.0f,%.0f): %s\n",
            (unsigned long long)hle_frame, now_s, st_name[st], z->id, wx, wy, wn[wd_seq]);
        wd_until = now_s + 4;
        wd_k = 0;
        wd_t = now_s;
        wd_same = 1;
    }
    if (now_s < wd_until) {
        static const uint16_t sq[5][4] = {{0x4000, 0x2000, 0x2000, 0x2000}, {0x0040, 0x4000, 0x2000, 0x2000},
                                          {0x2000, 0x2000, 0x2000, 0x2000}, {0x0008, 0x0008, 0, 0},
                                          {0x0010, 0x4000, 0x2000, 0x2000}};
        stick(-1, 0);
        if (now_s - last_press >= 0.8 && wd_k < 4) { if (sq[wd_seq][wd_k]) press(sq[wd_seq][wd_k]); else last_press = now_s; wd_k++; }
        return;
    }
    {   /* the minimap's pixels this look (POS lines, route checks, the frozen-screen rule) */
        uint32_t hh = 2166136261u;
        for (size_t i = 0; i < sizeof rgb; i++) hh = (hh ^ rgb[i]) * 16777619u;
        if (hh != cur_hash) { cur_hash = hh; hash_since = now_s; frozen_k = 0; }
    }
    if (!act) return;
    if (ap_areamap && !z->title && z->title_tries < 2 && !am_step && st != S_FIGHT && now_s - am_t > 15) {
        z->title_tries++;                          /* (a zone entered before the takeover, or a read that failed) */
        am_step = 1; am_retried = 1;
        return;
    }
    /* frozen: the same minimap pixels for 6 s - a dialogue or a menu over the field (the minimap shows, nothing moves):
       Cross x4, Circle x2, one a second */
    if (now_s - hash_since > 6 && st != S_FIGHT) {
        if (now_s - last_press >= 1.0) {
            static const uint16_t fq[6] = {0x4000, 0x4000, 0x4000, 0x4000, 0x2000, 0x2000};
            if (frozen_k == 0) { n_frozen++; LOG("AUTOPILOT f%llu t%.1f frozen minimap for 6 s (zone %d): Cross x4, Circle x2\n",
                                                 (unsigned long long)hle_frame, now_s, z->id); }
            press(fq[frozen_k++ % 6]);
        }
        stick(-1, 0);
        return;
    }
    if (now_s < exit_push_until) return;           /* through an exit: keep going */
    if (now_s < entry_until) { stick(3 * (float)M_PI / 2, 1); return; }   /* (on into the zone: the camera
                                                     looks the way the leader came in) */

    /* stuck: the stick held, the leader still */
    if (st != S_STUCK && stick_a >= 0 && now_s - stick_since > 2.5 && !moved_recently(2.5, 1.5f)) {
        n_stuck++;
        stuck_step = 0;
        if (tgt_kind == 1) {
            int tx = (int)(tgt_x / 4), ty = (int)(tgt_y / 4);
            if (tx >= 0 && ty >= 0 && tx < VW && ty < VW) z->visit[ty][tx] = 2;
        }
        set_state(S_STUCK, "leader still");
        still_since = now_s;
    }
    if (st == S_STUCK) {
        double in = now_s - still_since;
        float a = stick_a < 0 ? 0 : stick_a;
        if (stuck_step == 0) { stick(wrap(a + (float)M_PI / 2 * ((rnd() & 1) ? 1 : -1)), 1); stuck_step = 1; }
        else if (stuck_step == 1 && in > 1.2) { stick(wrap(a + (float)M_PI), 1); stuck_step = 2; }
        else if (stuck_step == 2 && in > 2.4) {
            if (exit_k >= 0 && tgt_kind == 3) set_state(S_EXIT, "stuck: on to the exit");
            else { tgt_kind = 0; set_state(S_EXPLORE, "stuck: new target"); }
        }
        return;
    }

    /* enemies: fight the nearest */
    int ne = -1;
    float ed = 1e9f;
    for (int k = 0; k < lk.ne; k++) {
        float ddx = lk.ex[k] - lk.px, ddy = lk.ey[k] - lk.py, d = ddx * ddx + ddy * ddy;
        if (d < ed) { ed = d; ne = k; }
    }
    static int seen_n, gone_n;                     /* (3 looks with / without red dots: no flicker) */
    seen_n = ne >= 0 ? seen_n + 1 : 0;
    gone_n = ne < 0 ? gone_n + 1 : 0;
    /* (walking to an exit in a zone whose fights were given up on twice: only a dot within 12 px stops it) */
    int engage = seen_n >= 3 && st != S_FIGHT && now_s >= fight_cool_until;
    if (engage && st == S_EXIT && z->giveups >= 2 && ed > 12.f * 12.f) engage = 0;
    if (engage && !ap_fight && ed > 6.f * 6.f) engage = 0;   /* (--apfight 0: only a dot in the way) */
    if (engage) {
        n_fights++;
        z->fights++;
        fight_since = now_s;
        resume_exit = st == S_EXIT || (st == S_STUCK && exit_k >= 0);
        set_state(S_FIGHT, "red dot");
    }
    if (st == S_FIGHT) {
        if (ne < 0 && gone_n < 30) { stick(-1, 0); return; }   /* (3 s: a dot next to the ring is hidden by it) */
        if (ne < 0) {
            LOG("AUTOPILOT f%llu t%.1f fight over after %.1f s (zone %d)\n", (unsigned long long)hle_frame, now_s,
                now_s - fight_since, z->id);
            tgt_kind = 0;
            if (resume_exit && exit_k >= 0) { tgt_kind = 3; tgt_since = now_s; set_state(S_EXIT, "no red dots: on to the exit"); }
            else set_state(S_EXPLORE, "no red dots");
            resume_exit = 0;
        } else if (now_s - fight_since > 45) {
            fight_cool_until = now_s + 30;
            z->giveups++;
            tgt_kind = 0;
            set_state(S_EXPLORE, "fight: gave up after 45 s");
        } else {
            float ddx = lk.ex[ne] - lk.px, ddy = lk.ey[ne] - lk.py;
            if (ddx * ddx + ddy * ddy > 5.f * 5.f) walk_dir(ddx, ddy);
            else stick(-1, 0);                     /* next to it: the gambits fight */
            return;
        }
    }

    /* --autopilot 2: the next target - walk to it in its zone, else to the exit of the first edge of a known path */
    if (ff12_ap_mode == 2 && tgt_cur < ntgts) {
        Target *T = &tgts[tgt_cur];
        if (z->id == T->zone) {
            float ddx = T->x - wx, ddy = T->y - wy;
            if (ddx * ddx + ddy * ddy < T->r * T->r) {
                LOG("AUTOPILOT TARGET %s reached f%llu t%.1f (zone %d at %.0f,%.0f)\n", T->name, (unsigned long long)hle_frame,
                    now_s, z->id, wx, wy);
                LOG("AUTOPILOT ROUTE %s end read %u vtime %llu frame %llu\n", T->name, pad_reads,
                    (unsigned long long)hle_vtime, (unsigned long long)hle_frame);
                n_targets++;
                stick(-1, 0);
                if (++tgt_cur >= ntgts) {
                    if (ap_loop) tgt_cur = 0;
                    else if (ap_stop_s >= 0) {
                        hle_max_frames = hle_frame + (uint64_t)(ap_stop_s * 59.94);
                        LOG("AUTOPILOT: last target: the run ends in %.0f s (frame %llu)\n", ap_stop_s,
                            (unsigned long long)hle_max_frames);
                    }
                }
                tgt_kind = 0;
                set_state(S_EXPLORE, "target reached");
                return;
            }
            if (st != S_GOTO) set_state(S_GOTO, T->name);
            tg_x = T->x; tg_y = T->y;
            if (bfs(z, want_target, &tx_, &ty_, &dist_)) walk_dir(tx_ - wx, ty_ - wy);
            else walk_dir(ddx, ddy);
            return;
        }
        int e = route_edge(z->id, T->zone), rev = e <= -2;
        if (rev) e = -2 - e;
        if (e >= 0) {
            int k = rev ? exit_near_r(z, edges[e].ex, edges[e].ey, 4.f) : exit_near(z, edges[e].fx, edges[e].fy);
            route_hx = rev ? -edges[e].hx : edges[e].hx; route_hy = rev ? -edges[e].hy : edges[e].hy;
            if (k >= 0 && (st != S_EXIT || exit_k != k)) {
                exit_k = k; tgt_kind = 3; tgt_since = now_s;
                LOG("AUTOPILOT f%llu t%.1f route to %s: zone %d -> %d through exit %d at %.0f,%.0f%s\n",
                    (unsigned long long)hle_frame, now_s, T->name, z->id, rev ? edges[e].from : edges[e].to, k, z->exx[k],
                    z->exy[k], rev ? " (an edge walked back)" : "");
                set_state(S_EXIT, "route");
            }
        }
    }

    /* explore, or an exit */
    if (st == S_EXPLORE && z->secs > ap_zone_s && z->nex && pick_exit(z)) set_state(S_EXIT, "zone time up");
    if (tgt_kind && now_s - tgt_since > (tgt_kind == 3 ? 40 : 12)) {
        if (tgt_kind == 3) {                       /* (counted as taken: the next pick tries another) */
            if (exit_k >= 0 && z->exused[exit_k] < 250) z->exused[exit_k]++;
            tgt_kind = 0; exit_k = -1; set_state(S_EXPLORE, "exit not reached");
        }
        tgt_kind = 0;
    }
    int dist = 0;
    float tx, ty;
    if (st == S_EXIT && exit_k >= 0) {
        float ddx = z->exx[exit_k] - wx, ddy = z->exy[exit_k] - wy;
        /* a bar on the minimap now: aim at it in box coordinates (no drift), the one nearest the remembered exit */
        int vb = -1;
        float vd = 1e9f;
        for (int k = 0; k < lk.nx; k++) {
            float ex = lk.xx[k] + ox - z->exx[exit_k], ey = lk.xy[k] + oy - z->exy[exit_k], d = ex * ex + ey * ey;
            if (d < vd) { vd = d; vb = k; }
        }
        if (vb >= 0 && vd < (ff12_ap_mode == 2 ? 10.f * 10.f : 40.f * 40.f)) { ddx = lk.xx[vb] - lk.px; ddy = lk.xy[vb] - lk.py; }
        if (ddx * ddx + ddy * ddy < 5 * 5) {       /* at the bar: on through it for 3 s (a route: the way it went before) */
            if (ff12_ap_mode == 2 && (route_hx != 0 || route_hy != 0)) { stick_a = -1; walk_dir(route_hx, route_hy); }
            else walk_dir(ddx + (ddx >= 0 ? 0.1f : -0.1f), ddy);
            exit_push_until = now_s + 3;
            return;
        }
        if (!(vb >= 0 && vd < (ff12_ap_mode == 2 ? 10.f * 10.f : 40.f * 40.f)) && bfs(z, want_exit, &tx, &ty, &dist)) { walk_dir(tx - wx, ty - wy); return; }
        walk_dir(ddx, ddy);
        return;
    }
    if (bfs(z, want_unvisited, &tx, &ty, &dist)) {
        if (!tgt_kind || fabsf(tx - tgt_x) + fabsf(ty - tgt_y) > 6) { tgt_kind = 1; tgt_since = now_s; }
        tgt_x = tx; tgt_y = ty;
        walk_dir(tx - wx, ty - wy);
        return;
    }
    if (z->secs > 20 && z->nex && pick_exit(z)) { set_state(S_EXIT, "zone explored"); return; }
    if (stick_a < 0 || now_s - stick_since > 3) stick((float)(rnd() % 16) * (float)M_PI / 8, 1);   /* nothing known: wander */
}

/* a look: the minimap box of the picture about to be shown (Vita: the present, GS thread; host: the frame block) */
int ff12_gpu_display_rect(uint64_t dispfb, int dh, int x, int y, int w, int h, uint8_t *rgb);
void ff12_ap_present(uint64_t dispfb, int W, int H, uint64_t frame)
{
    static uint64_t next, next_stats, next_mem, next_save;
    if (!ff12_ap_mode || frame < next) return;
    static int loaded;
    if (!loaded) { loaded = 1; map_load(); targets_load(); trace_load(); }
    next = frame + (uint64_t)ap_every;
    if (W < RX + RW || H < RY + RH) return;
    now_s = (double)frame / 59.94;                /* (the present's frame: Vita's GS thread reads no 64-bit vtime) */
    ap_dispfb = dispfb; ap_disph = H;
    if (!ff12_gpu_display_rect(dispfb, H, RX, RY, RW, RH, rgb)) lk.hud = 0;
    else look_analyse();
    dump_crop();
    decide();
    look_n++;
    if (now_s >= next_stats) { if (next_stats) stats_line("STAT"); next_stats = now_s + 60; }
    if (now_s >= next_mem) { mem_line(); next_mem = now_s + 60; }
    if (now_s >= next_save) { if (next_save) map_save("periodic"); next_save = now_s + 120; }
    static int logged;
    if (!logged++)
        LOG("AUTOPILOT: on (--autopilot %d): a look every %d frames, takes over at %.1f s, exits after %d s in a zone\n",
            ff12_ap_mode, ap_every, ap_start_s, ap_zone_s);
}

void ff12_ap_report(void)
{
    if (!ff12_ap_mode) return;
    stats_line("END");
    for (int z = 0; z < nzones; z++) {
        int v = 0;
        for (int y = 0; y < VW; y++) for (int x = 0; x < VW; x++) v += zones[z]->visit[y][x] == 1;
        LOG("AUTOPILOT zone %d: visits %d, %.0f s, fights %d, exits seen %d, cells visited %d\n", zones[z]->id,
            zones[z]->visits, zones[z]->secs, zones[z]->fights, zones[z]->nex, v);
    }
    for (int e = 0; e < nedges; e++)
        LOG("AUTOPILOT edge %d: zone %d at %.0f,%.0f -> zone %d at %.0f,%.0f (%d times)\n", e, edges[e].from, edges[e].fx,
            edges[e].fy, edges[e].to, edges[e].ex, edges[e].ey, edges[e].n);
    map_save("end");
    if (out_f) fflush(out_f);
}
