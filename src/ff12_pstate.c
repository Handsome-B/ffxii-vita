/* ff12_pstate.c - lane PSTATE (2026-12-21): pseudo save states. "This place, this party": the game's whole save
 * block plus the party's world positions and facing, kept in a file of its own (never the memory card), and put back
 * from any field moment by the game's own map change, then the actors moved to the stored spot.
 *
 * Capture (any field frame: the env cull runs, the leader's field unit exists, no map change pending):
 *   - the save block EE 0x547F00..0x556108 (0xE208 bytes: the byte image a save crystal writes - party records,
 *     party lists, inventory, licences, gambits, gil, script globals incl. story progress at +0x200, quests, current
 *     map +0x1244 and the entrance used +0x1248). It is live: accessors read and write it in place.
 *   - per field slot 0..3 (fn_003056e8(slot) -> field unit; unit+0x670 = its character record, unit+0xc = its actor):
 *     actor +0xe0 position (x, y, z, 1; y = height), +0xf0 the previous position, and the facing (yaw, radians) at
 *     actor +0x138 / +0x148 / +0x158 / +0x184 / +0x188 / +0x234 (all copies; found by RAM diffs of a walk).
 * Restore (at a field frame): the block is copied back, then fn_001e8868(map, entrance, 0) - the doors' map jump
 *   (fade out, map load, the new map's scripts with the restored globals, party actors made from the restored party
 *   lists). When the new map's first frames run, each field slot's actor gets the stored position / facing of the
 *   member with the same record (a member not in the state: the leader's spot) for --pstate-hold drawn frames
 *   (the entrance's own walk-in is overridden). The renderer's map caches see a normal map load (ff12_c_mapsetup).
 *
 * File: <dir>/<slot>.pst, header PstHdr (magic "PS2RCPST", version, the disc's serial; nothing build-dependent: only
 * the disc's own EE addresses, the same for every build of this disc), members, then the block (CRC-32 checked).
 *   Vita: ux0:data/ps2rc/<pack>/states/<slot>.pst      host: --pstate-dir DIR (default: the run directory)
 * Triggers (PS_SLOTS slots, files state1..state5): hold L1 + R1, then D-pad DOWN = save, D-pad UP = load, D-pad
 *   LEFT / RIGHT = previous / next slot (wraps; the toast says whether the slot holds a state; the slot is remembered
 *   across launches in states/slot.txt). While L1 and R1 are both held, L1 / R1 / the D-pad do not reach the game. host also: --pstate-save NAME@FRAME, --pstate-load NAME@FRAME (at
 *   the first field frame from FRAME on). --pstate 0 switches everything off. --pstate-hold N (default 15).
 * Gate ("the player has control", ps_gate): the field is live (the env cull runs: not a menu, a map load or a movie -
 *   a request that sees no field frame within 30 VBlanks is refused), the field HUD is on ([0x49FAB9] == 2: the HUD
 *   switch fn_00324a20 clears it for cutscenes, events and menus), no map jump pending, the leader's unit exists, and
 *   Each refusal logs why. Saving in battle is allowed since 12-23 (user: saving next to enemies is the player's own
 *   risk); the restore is a map load, so a fight saved mid-way comes back as a fresh map with the saved party state.
 *   The battle state [0x4A679A] (u16, nonzero in battle) is only logged at a save.
 * Toasts (core hle_toast, weak: no toast with a core without it): "State saved", "State loaded", "Can't save here",
 *   "Can't load here", "No saved state". 
 * LOCAL ONLY: a .pst file is the user's game state (game-derived). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "hle.h"
#ifdef HLE_VITA
#include <psp2/io/stat.h>
#endif

typedef uint32_t u32;
typedef uint64_t u64;

#define SAVE_BASE 0x00547F00u
#define SAVE_LEN 0xE208u
#define SAVE_MAP (SAVE_BASE + 0x1244u)
#define SAVE_ENT (SAVE_BASE + 0x1248u)
#define REC_BASE (SAVE_BASE + 0x2208u)
#define REC_SIZE 0x1C4u
#define MAP_PENDING 0x0049E310u                    /* fn_001e86b8 stores the new map here; -1 = no map change pending */
#define A_POS 0xe0u
#define A_PREV 0xf0u
static const u32 yaw_off[6] = {0x138, 0x148, 0x158, 0x184, 0x188, 0x234};
/* the actor's collision body = [[actor+0x8c]+0xfc] (an array at 0x5621e0.., stride 0x110): +0x20 position (x, y, z, 1),
   +0x30 facing vector (cos yaw, 0, sin yaw, 1), +0x70 the floor cell (hi 16 bits), +0x9c height again, +0xd8 yaw,
   +0x108 / +0x10c the cell's height band. The mover (fn_001c3ba0 > fn_001c3650, from the actor's
   behaviour step fn_001f9ff0) rewrites the actor's position from it when the party first moves after a map load. */
/* the field unit (fn_003056e8): +0xb0 / +0xc0 / +0x100 / +0x110 its position (x, y, z, 0), the one the actor is moved
   back to; +0x138 / +0x13c its facing; +0xd0..+0xf0 are not the unit's own spot (a follower's target, the leader's
   spawn point) and are left alone */
static const u32 unit_pos_off[4] = {0xb0, 0xc0, 0x100, 0x110};
#define NSLOT 4

void fn_003056e8(R5900Ctx *c);                     /* (slot 0..3) -> field unit or 0 */
void fn_001e8868(R5900Ctx *c);                     /* (map, entrance, flags): the doors' map jump (fade, load) */

typedef struct {
    u32 rec;                                       /* the member's character record (EE address) */
    float pos[4], prev[4];
    float yaw[6];
    u32 cell;                                      /* collision body +0x70: the floor cell (hi 16 bits) the mover's
                                                      solver starts from; a stale one blocks every step */
    float floor[2];                                /* body +0x108 / +0x10c (the floor height band of that cell) */
    u32 has_body;
} PstMember;
typedef struct {
    char magic[8];                                 /* "PS2RCPST" */
    u32 version, hdr_size;
    char serial[16];                               /* "SLUS-20963" */
    u32 map;
    int32_t entrance;
    u32 nmem, blob_len, blob_crc;
    u32 cap_frame_lo, cap_frame_hi;
    u32 story;                                     /* save +0x200 (u16), for the log */
    PstMember mem[NSLOT];
} PstHdr;

static int ps_on = 1;                              /* --pstate 0: off */
static int ps_hold = 15;                           /* --pstate-hold: at least this many drawn frames the stored spot is
                                                      held (and until the entrance stops forcing its spawn point) */
static char ps_dir[200];                           /* --pstate-dir */
static char ps_save_name[64], ps_load_name[64];    /* --pstate-save / --pstate-load NAME@FRAME */
static u64 ps_save_at = ~0ull, ps_load_at = ~0ull;
static volatile int ps_req;                        /* 1 save, 2 load (the chord, or the frame options) */
static char ps_req_name[64];
static volatile uint64_t ps_req_frame;             /* the VBlank of a chord request (refused when no field frame comes) */
void hle_toast(const char *msg) __attribute__((weak));   /* (core hle_toast.h) */
static void toast(const char *m) { if (hle_toast) hle_toast(m); }
#define PS_SLOTS 5
static int ps_slot = 1;                            /* the chord's slot, 1..PS_SLOTS (states/slot.txt) */
static int ps_toast_slot;                          /* the slot of the request in flight (0: a host --pstate-* name) */
static void toast_slot(const char *what)           /* "Saved to slot 2" etc.; the old texts for host names */
{
    char m[48];
    if (ps_toast_slot) { snprintf(m, sizeof m, "%s slot %d", what, ps_toast_slot); toast(m); }
    else toast(!strcmp(what, "Saved to") ? "State saved" : "State loaded");
}
#define HUD_SWITCH 0x0049FAB9u                     /* 2: the field HUD is on (fn_00324a20); 0: cutscene, event, menu */
#define BATTLE_BGM 0x004A679Au                     /* u16: 0 outside battle (the battle-music state's counter) */
/* restore in flight */
static int ps_phase;                               /* 0 idle, 1 map change issued, 2 map loaded (waiting for the
                                                      game's own spawn), 3 placing */
static int ps_mapload_seen, ps_place_left, ps_wait, ps_post, ps_quiet, ps_total;
static float ps_spawn[3];                          /* where the game's entrance put the leader */
static PstHdr ps_cur;
static uint8_t ps_blob[SAVE_LEN];

int ff12_pstate_arg(int argc, char **argv, int *i)
{
    const char *a = argv[*i];
    if (*i + 1 >= argc) return 0;
    const char *v = argv[*i + 1];
    if (!strcmp(a, "--pstate")) ps_on = atoi(v);
    else if (!strcmp(a, "--pstate-hold")) ps_hold = atoi(v);
    else if (!strcmp(a, "--pstate-dir")) snprintf(ps_dir, sizeof ps_dir, "%s", v);
    else if (!strcmp(a, "--pstate-save") || !strcmp(a, "--pstate-load")) {
        const char *at = strchr(v, '@');
        char *dst = a[9] == 's' ? ps_save_name : ps_load_name;
        size_t n = at ? (size_t)(at - v) : strlen(v);
        if (n >= sizeof ps_save_name) n = sizeof ps_save_name - 1;
        memcpy(dst, v, n); dst[n] = 0;
        *(a[9] == 's' ? &ps_save_at : &ps_load_at) = at ? strtoull(at + 1, 0, 10) : 0;
    } else return 0;
    (*i)++;
    return 1;
}

static u32 crc32_buf(const uint8_t *p, u32 n)
{
    u32 c = 0xFFFFFFFFu;
    while (n--) { c ^= *p++; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & -(c & 1)); }
    return ~c;
}

static void ps_path(char *p, size_t n, const char *name)
{
#ifdef HLE_VITA
    sceIoMkdir("ux0:data/ps2rc/" HLE_PACK_NAME "/states", 0777);
    snprintf(p, n, "ux0:data/ps2rc/" HLE_PACK_NAME "/states/%s.pst", name);
#else
    if (ps_dir[0]) { mkdir(ps_dir, 0777); snprintf(p, n, "%s/%s.pst", ps_dir, name); }
    else snprintf(p, n, "%s.pst", name);
#endif
}

static float gf(u32 a) { u32 w = gw(a); float f; memcpy(&f, &w, 4); return f; }
static void sf(u32 a, float f) { u32 w; memcpy(&w, &f, 4); sw_(a, w); }

/* a guest call from inside a hook: every GPR kept */
static u32 gcall(R5900Ctx *c, void (*fn)(R5900Ctx *), u32 a0, u32 a1, u32 a2)
{
    __typeof__(c->r) save;
    memcpy(save, c->r, sizeof save);
    c->r[4].d[0] = (u64)(int64_t)(int32_t)a0;
    c->r[5].d[0] = (u64)(int64_t)(int32_t)a1;
    c->r[6].d[0] = (u64)(int64_t)(int32_t)a2;
    fn(c);
    u32 v = c->r[2].w[0];
    memcpy(c->r, save, sizeof save);
    return v;
}

static u32 slot_actor_u(R5900Ctx *c, int s, u32 *rec, u32 *unit_out)
{
    u32 unit = gcall(c, fn_003056e8, (u32)s, 0, 0);
    if (!unit) return 0;
    u32 a = gw(unit + 0xc);
    if (rec) *rec = gw(unit + 0x670);
    if (unit_out) *unit_out = unit;
    return a && a < 0x02000000u ? a : 0;
}
static u32 slot_actor(R5900Ctx *c, int s, u32 *rec) { return slot_actor_u(c, s, rec, 0); }
static u32 actor_body(u32 a)
{
    u32 mv = gw(a + 0x8c), b = mv && mv < 0x02000000u ? gw(mv + 0xfc) : 0;
    return b && b < 0x02000000u ? b : 0;
}

static void ps_capture(R5900Ctx *c, const char *name)
{
    PstHdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, "PS2RCPST", 8);
    h.version = 1; h.hdr_size = sizeof h;
    snprintf(h.serial, sizeof h.serial, "SLUS-20963");
    h.map = gw(SAVE_MAP); h.entrance = (int32_t)gw(SAVE_ENT);
    h.story = gh(SAVE_BASE + 0x200);
    h.cap_frame_lo = (u32)hle_frame; h.cap_frame_hi = (u32)(hle_frame >> 32);
    for (int s = 0; s < NSLOT; s++) {
        u32 rec = 0, a = slot_actor(c, s, &rec);
        if (!a) continue;
        PstMember *m = &h.mem[h.nmem++];
        m->rec = rec;
        for (int k = 0; k < 4; k++) { m->pos[k] = gf(a + A_POS + 4 * k); m->prev[k] = gf(a + A_PREV + 4 * k); }
        for (int k = 0; k < 6; k++) m->yaw[k] = gf(a + yaw_off[k]);
        u32 b = actor_body(a);
        if (b) { m->has_body = 1; m->cell = gw(b + 0x70); m->floor[0] = gf(b + 0x108); m->floor[1] = gf(b + 0x10c); }
    }
    if (!h.nmem) { LOG("PSTATE: save '%s' refused at frame %llu: no party on the field\n", name, (unsigned long long)hle_frame); toast("Can't save here"); return; }
    memcpy(ps_blob, hle_ram + SAVE_BASE, SAVE_LEN);
    h.blob_len = SAVE_LEN; h.blob_crc = crc32_buf(ps_blob, SAVE_LEN);
    char path[256];
    ps_path(path, sizeof path, name);
    FILE *f = fopen(path, "wb");
    if (!f) { LOG("PSTATE: cannot write %s\n", path); toast("State not saved (file error)"); return; }
    int ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(ps_blob, SAVE_LEN, 1, f) == 1;
    ok &= fclose(f) == 0;
    LOG("PSTATE: battle state at save: %u\n", (unsigned)gh(BATTLE_BGM));
    LOG("PSTATE: saved '%s' (%s) at frame %llu: map %u entrance %d story %u, %u members%s\n", name, path,
        (unsigned long long)hle_frame, h.map, h.entrance, h.story, h.nmem, ok ? "" : " WRITE FAILED");
    if (ok) toast_slot("Saved to"); else toast("State not saved (file error)");
    for (u32 i = 0; i < h.nmem; i++)
        LOG("PSTATE:   slot %u record %u pos %.3f %.3f %.3f yaw %.3f\n", i, (h.mem[i].rec - REC_BASE) / REC_SIZE,
            h.mem[i].pos[0], h.mem[i].pos[1], h.mem[i].pos[2], h.mem[i].yaw[0]);
}

static int ps_read(const char *name)
{
    char path[256];
    ps_path(path, sizeof path, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        LOG("PSTATE: no state %s\n", path);
        if (ps_toast_slot) { char m[40]; snprintf(m, sizeof m, "Slot %d is empty", ps_toast_slot); toast(m); }
        else toast("No saved state");
        return 0;
    }
    PstHdr h;
    int ok = fread(&h, sizeof h, 1, f) == 1 && fread(ps_blob, SAVE_LEN, 1, f) == 1;
    fclose(f);
    if (!ok || memcmp(h.magic, "PS2RCPST", 8) || h.version != 1 || h.hdr_size != sizeof h || h.blob_len != SAVE_LEN) {
        LOG("PSTATE: %s: not a version-1 state\n", path); toast("Saved state unreadable"); return 0;
    }
    if (strcmp(h.serial, "SLUS-20963")) { LOG("PSTATE: %s is for %s, not this disc\n", path, h.serial); toast("State is for another disc"); return 0; }
    if (crc32_buf(ps_blob, SAVE_LEN) != h.blob_crc) { LOG("PSTATE: %s: CRC mismatch (damaged)\n", path); toast("Saved state damaged"); return 0; }
    if (h.nmem > NSLOT) h.nmem = NSLOT;
    ps_cur = h;
    return 1;
}

static void ps_restore_begin(R5900Ctx *c, const char *name)
{
    if (!ps_read(name)) return;
    if ((int32_t)gw(MAP_PENDING) >= 0) { LOG("PSTATE: load '%s' refused: a map change is pending\n", name); toast("Can't load here"); return; }
    memcpy(hle_ram + SAVE_BASE, ps_blob, SAVE_LEN);
    gcall(c, fn_001e8868, ps_cur.map, (u32)ps_cur.entrance, 0);
    ps_phase = 1; ps_mapload_seen = 0; ps_place_left = ps_hold; ps_wait = 0;
    LOG("PSTATE: load '%s' at frame %llu: block restored, map jump to %u entrance %d (story %u, %u members)\n", name,
        (unsigned long long)hle_frame, ps_cur.map, ps_cur.entrance, ps_cur.story, ps_cur.nmem);
}

static void ps_place(R5900Ctx *c)
{
    const PstMember *lead = &ps_cur.mem[0];
    int n = 0, forced = 0;
    {   /* the entrance keeps putting the party at its spawn point until the map's start-up ends (fade-in): hold the
           stored spot until the game has stopped doing that for 10 frames */
        u32 a0 = slot_actor(c, 0, 0);
        if (a0) {
            float x = gf(a0 + A_POS), z = gf(a0 + A_POS + 8);
            const float *st = ps_cur.mem[0].pos;   /* (a stored spot at the spawn point itself: nothing to tell apart) */
            int apart = (st[0] - ps_spawn[0]) * (st[0] - ps_spawn[0]) + (st[2] - ps_spawn[2]) * (st[2] - ps_spawn[2]) > 1e-2f;
            forced = apart && (x - ps_spawn[0]) * (x - ps_spawn[0]) + (z - ps_spawn[2]) * (z - ps_spawn[2]) < 1e-4f;
        }
        ps_quiet = forced ? 0 : ps_quiet + 1;
        ps_total++;
    }
    for (int s = 0; s < NSLOT; s++) {
        u32 rec = 0, unit = 0, a = slot_actor_u(c, s, &rec, &unit);
        if (!a) continue;
        const PstMember *m = lead;
        for (u32 i = 0; i < ps_cur.nmem; i++) if (ps_cur.mem[i].rec == rec) { m = &ps_cur.mem[i]; break; }
        if (ps_total == 1)
            LOG("PSTATE:   slot %d record %u: %.3f %.3f %.3f -> %.3f %.3f %.3f\n", s, (rec - REC_BASE) / REC_SIZE,
                gf(a + A_POS), gf(a + A_POS + 4), gf(a + A_POS + 8), m->pos[0], m->pos[1], m->pos[2]);
        for (int k = 0; k < 4; k++) { sf(a + A_POS + 4 * k, m->pos[k]); sf(a + A_PREV + 4 * k, m->pos[k]); }
        for (int k = 0; k < 6; k++) sf(a + yaw_off[k], m->yaw[k]);
        for (int k = 0; k < 4; k++)                /* the field unit's own position (the actor follows it) */
            for (int j = 0; j < 3; j++) sf(unit + unit_pos_off[k] + 4 * j, m->pos[j]);
        sf(unit + 0x138, m->yaw[0]); sf(unit + 0x13c, m->yaw[0]);
        u32 body = actor_body(a);
        if (body) {                                /* the collision body: the mover integrates from it */
            for (int j = 0; j < 3; j++) sf(body + 0x20 + 4 * j, m->pos[j]);
            sf(body + 0x9c, m->pos[1]);
            sf(body + 0x30, cosf(m->yaw[0])); sf(body + 0x38, sinf(m->yaw[0]));
            sf(body + 0xd8, m->yaw[0]);
            if (m->has_body) { sw_(body + 0x70, m->cell); sf(body + 0x108, m->floor[0]); sf(body + 0x10c, m->floor[1]); }
        }
        n++;
    }
    if (forced && ps_quiet == 0 && getenv("FF12_PSTATE_TRACE"))
        LOG("PSTATE: trace f%llu the game put the leader back at its spawn point\n", (unsigned long long)hle_frame);
    if (n && ((--ps_place_left <= 0 && ps_quiet >= 10) || ps_total >= 900)) {
        ps_phase = 0; ps_post = 300;
        LOG("PSTATE: placed at frame %llu (map %u; %d frames held)\n", (unsigned long long)hle_frame, gw(SAVE_MAP), ps_total);
        toast_slot("Loaded");
    }
}

/* "the player has control" (see the top): NULL = yes, else why not */
static const char *ps_gate(R5900Ctx *c, int save)
{
    if ((int32_t)gw(MAP_PENDING) >= 0) return "a map change is pending";
    if (gb(HUD_SWITCH) != 2) return "the field HUD is off (cutscene, event or menu)";
    if (!slot_actor(c, 0, 0)) return "no party leader on the field";
    return 0;
}

void ff12_pstate_mapload(void) { if (ps_phase == 1) ps_mapload_seen = 1; }

/* the env cull hook (pack_main.c), once per drawn field frame, before the original */
void ff12_pstate_tick(R5900Ctx *c)
{
    if (!ps_on) return;
    if (ps_phase == 1) {
        if (ps_mapload_seen && gw(SAVE_MAP) == ps_cur.map && (int32_t)gw(MAP_PENDING) < 0) {
            ps_phase = 2; ps_wait = 0;             /* the jump wrote the map left as "previous": the stored ones back */
            memcpy(hle_ram + SAVE_BASE + 0x124c, ps_blob + 0x124c, 8);
        } else if (++ps_wait > 3600) {             /* no map load within ~1-2 min: give up (the block stays restored) */
            LOG("PSTATE: the map jump to %u did not happen; placement dropped\n", ps_cur.map);
            ps_phase = 0; return;
        } else return;
    }
    if (ps_phase == 2) {                           /* the actors exist; the game puts them at the entrance first */
        u32 a = slot_actor(c, 0, 0);
        int spawned = a && (gw(a + A_POS) | gw(a + A_POS + 4) | gw(a + A_POS + 8)) != 0;
        if (!spawned && ++ps_wait < 1800) return;
        LOG("PSTATE: party spawned by the game at frame %llu (%.3f %.3f %.3f): holding the stored spot >= %d frames\n",
            (unsigned long long)hle_frame, a ? gf(a + A_POS) : 0.f, a ? gf(a + A_POS + 4) : 0.f, a ? gf(a + A_POS + 8) : 0.f, ps_hold);
        ps_phase = 3; ps_quiet = 0; ps_total = 0;
        if (a) for (int k = 0; k < 3; k++) ps_spawn[k] = gf(a + A_POS + 4 * k);
    }
    if (ps_phase == 3) { ps_place(c); return; }
    static int trace = -1;
    if (trace < 0) trace = getenv("FF12_PSTATE_TRACE") != 0;
    if (ps_post && trace) {
        u32 un = 0, a = slot_actor_u(c, 0, 0, &un);
        if (a) LOG("PSTATE: trace f%llu actor %.3f %.3f unit %.3f %.3f\n", (unsigned long long)hle_frame, gf(a + A_POS),
                   gf(a + A_POS + 8), gf(un + 0xb0), gf(un + 0xb8));
    }
    if (ps_post && !(--ps_post % 100)) {           /* after the hold: where the leader is (the log's check) */
        u32 a = slot_actor(c, 0, 0);
        if (a) LOG("PSTATE: after the hold, frame %llu: leader at %.3f %.3f %.3f yaw %.3f (stored %.3f %.3f %.3f)\n",
                   (unsigned long long)hle_frame, gf(a + A_POS), gf(a + A_POS + 4), gf(a + A_POS + 8), gf(a + yaw_off[0]),
                   ps_cur.mem[0].pos[0], ps_cur.mem[0].pos[1], ps_cur.mem[0].pos[2]);
    }
    if (ps_save_name[0] && hle_frame >= ps_save_at) { ps_req = 1; ps_toast_slot = 0; ps_req_frame = hle_frame; snprintf(ps_req_name, sizeof ps_req_name, "%s", ps_save_name); ps_save_name[0] = 0; }
    if (ps_load_name[0] && hle_frame >= ps_load_at) { ps_req = 2; ps_toast_slot = 0; ps_req_frame = hle_frame; snprintf(ps_req_name, sizeof ps_req_name, "%s", ps_load_name); ps_load_name[0] = 0; }
    if (!ps_req) return;
    int r = ps_req; ps_req = 0;
    const char *why = ps_gate(c, r == 1);
    if (why) {
        LOG("PSTATE: %s '%s' refused at frame %llu: %s\n", r == 1 ? "save" : "load", ps_req_name, (unsigned long long)hle_frame, why);
        toast(r == 1 ? "Can't save here" : "Can't load here");
        return;
    }
    if (r == 1) ps_capture(c, ps_req_name); else ps_restore_begin(c, ps_req_name);
}

/* the pad filter (ff12_autopilot.c), every pad read: L1 + R1 held, then D-pad DOWN = save, UP = load. While both are
   held, L1 / R1 / UP / DOWN are the bridge's, not the game's. A request no field frame takes within 30 VBlanks (a menu,
   a map load, a movie) is refused here. */
static void ps_slot_file(char *p, size_t n)
{
    ps_path(p, n, "slot");                         /* states/slot.pst -> states/slot.txt */
    size_t l = strlen(p);
    if (l > 4) snprintf(p + l - 4, n - (l - 4), ".txt");
}
static void ps_slot_load(void)
{
    char p[256]; ps_slot_file(p, sizeof p);
    FILE *f = fopen(p, "r");
    if (!f) return;
    int v = 0;
    if (fscanf(f, "%d", &v) == 1 && v >= 1 && v <= PS_SLOTS) ps_slot = v;
    fclose(f);
}
static void ps_slot_set(int v)
{
    ps_slot = v;
    char p[256]; ps_slot_file(p, sizeof p);
    FILE *f = fopen(p, "w");
    if (f) { fprintf(f, "%d\n", v); fclose(f); }
    char name[16]; snprintf(name, sizeof name, "state%d", v);
    ps_path(p, sizeof p, name);
    f = fopen(p, "rb");
    char m[40]; snprintf(m, sizeof m, "Slot %d%s", v, f ? "" : " (empty)");
    if (f) fclose(f);
    LOG("PSTATE: slot %d selected at frame %llu (%s)\n", v, (unsigned long long)hle_frame, p);
    toast(m);
}

void ff12_pstate_pad(uint16_t *buttons)
{
    enum { UP = 0x0010, RIGHT = 0x0020, DOWN = 0x0040, LEFT = 0x0080, L1 = 0x0400, R1 = 0x0800 };
    static uint16_t prev;
    static int slot_read;
    if (!ps_on) return;
    if (!slot_read) { slot_read = 1; ps_slot_load(); }
    if (ps_req && hle_frame > ps_req_frame + 30) {
        int r = ps_req; ps_req = 0;
        LOG("PSTATE: %s refused at frame %llu: not in the field (no field frame since the request)\n",
            r == 1 ? "save" : "load", (unsigned long long)hle_frame);
        toast(r == 1 ? "Can't save here" : "Can't load here");
    }
    uint16_t b = *buttons;
    if ((b & (L1 | R1)) != (L1 | R1)) { prev = b; return; }
    uint16_t edge = b & ~prev;
    prev = b;
    if (edge & (UP | DOWN)) {
        if (ps_req || ps_phase) LOG("PSTATE: chord ignored at frame %llu: a state is being saved / loaded\n", (unsigned long long)hle_frame);
        else {
            snprintf(ps_req_name, sizeof ps_req_name, "state%d", ps_slot);
            ps_toast_slot = ps_slot;
            ps_req_frame = hle_frame;
            ps_req = (edge & DOWN) ? 1 : 2;
            LOG("PSTATE: chord at frame %llu: %s\n", (unsigned long long)hle_frame, ps_req == 1 ? "save" : "load");
        }
    }
    if ((edge & (LEFT | RIGHT)) && !ps_req && !ps_phase)
        ps_slot_set((edge & RIGHT) ? ps_slot % PS_SLOTS + 1 : (ps_slot + PS_SLOTS - 2) % PS_SLOTS + 1);
    *buttons = b & ~(L1 | R1 | UP | DOWN | LEFT | RIGHT);
}
