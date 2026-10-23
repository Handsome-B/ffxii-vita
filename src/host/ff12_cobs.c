/* ff12_cobs.c - option C, stage C0 (host only, debug): observe mode of FF12's render builders (ff12_cobs.h).
 *
 * Builder frames: every hooked call pushes {builder id, serial, parent, guest thread} on a stack (also outside the
 * windows, so the nesting is right when a window opens) and pops it on return. The VIF1 side's events take the
 * serial of the innermost frame that is not a kick (bser), of the innermost kick (kser) and of the outermost frame
 * (oser). On the host the kick's DMA runs synchronously (fromSPR is the stall source: the VIF1 chain is walked up to
 * the new stall address inside the kick), so an UNPACK / MSCAL / PATH1 kick / native draw always happens inside the
 * call of the builder whose chunk holds it. Events with no frame open are counted (the report line) and written with
 * bser 0.
 *
 * The stream: a 16-byte header "FF12CO\0\0" + version (u32 1) + flags (u32), then events of <type u8, pad 3, size u32
 * (whole event)> as written by co_put below (layouts: tools/cobs.py). Guest RAM is read through the masked accessors
 * only (never the register model: no side effect), so observing changes nothing the game sees. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "ff12_intake.h"
#include "ff12_cobs.h"

int ff12_cobs_on = -1;
int ff12_cobs_natk;

extern uint64_t hle_stat_backedges, hle_stat_intr;
extern uint32_t hle_backedge_count;

static const char *const bid_name[COBS_NBID] = {"?", "envdraw", "envcull", "charpass", "charobj", "charbuild", "texbind",
                                                "kick", "shadow", "caster", "proj"};

/* ------------------------------------------------------------------ options */
static FILE *co_f;
static long long co_first[8], co_n;
static int co_nwin, co_census, co_bytes;
static uint64_t co_events, co_bytes_out;
static int co_win(void)
{
    for (int k = 0; k < co_nwin; k++)
        if ((long long)hle_frame >= co_first[k] && (long long)hle_frame < co_first[k] + co_n) return 1;
    return 0;
}
static void co_report(void);
static uint8_t *snap;                              /* flag w: guest RAM at the outermost builder's entry */
static int co_init(void)
{
    ff12_cobs_on = 0;
    const char *e = getenv("FF12_COBS");
    if (!e) return 0;
    char buf[600], fl[16] = "";
    snprintf(buf, sizeof buf, "%s", e);
    char *f = strtok(buf, ":"), *a = strtok(NULL, ":"), *b = strtok(NULL, ":"), *x = strtok(NULL, ":");
    if (!f || !a || !b) { LOG("COBS: FF12_COBS=%s not understood (<file>:<first>[,<first>...]:<frames>[:w][b])\n", e); return 0; }
    for (char *p = strtok(a, ","); p && co_nwin < 8; p = strtok(NULL, ",")) co_first[co_nwin++] = atoll(p);
    co_n = atoll(b);
    if (x) snprintf(fl, sizeof fl, "%s", x);
    co_census = strchr(fl, 'w') != NULL;
    co_bytes = strchr(fl, 'b') != NULL;
    if (co_census && !(snap = malloc(HLE_RAM_SIZE))) { LOG("COBS: no memory for the write-set census\n"); co_census = 0; }
    co_f = fopen(f, "wb");
    if (!co_f) { LOG("COBS: cannot write %s\n", f); return 0; }
    static const char hdr[8] = {'F', 'F', '1', '2', 'C', 'O', 0, 0};
    uint32_t v[2] = {1, (uint32_t)(co_census | co_bytes << 1)};
    fwrite(hdr, 1, 8, co_f);
    fwrite(v, 4, 2, co_f);
    ff12_cobs_on = 1;
    atexit(co_report);
    LOG("COBS: observe stream %s, %d window(s) of %lld vblanks from %lld%s%s\n", f, co_nwin, co_n, co_first[0],
        co_census ? ", write sets" : "", co_bytes ? ", blob bytes" : "");
    return 1;
}

/* ------------------------------------------------------------------ the stream */
static void co_put(char type, const void *a, size_t na, const void *b, size_t nb)
{
    uint8_t h[8] = {(uint8_t)type, 0, 0, 0};
    uint32_t sz = (uint32_t)(8 + na + nb);
    memcpy(h + 4, &sz, 4);
    fwrite(h, 1, 8, co_f);
    if (na) fwrite(a, 1, na, co_f);
    if (nb) fwrite(b, 1, nb, co_f);
    co_events++;
    co_bytes_out += sz;
}
static uint64_t co_last_frame = ~0ull;
static void co_frame(void)
{
    if (hle_frame == co_last_frame) return;
    co_last_frame = hle_frame;
    uint64_t f = hle_frame;
    co_put('F', &f, 8, NULL, 0);
}

/* guest RAM (scratchpad addresses 0x70000000+ alias RAM 0x0000-0x3FFF: hle.h) */
static int in_ram(uint32_t a, uint32_t len)
{
    a &= HLE_RAM_SIZE - 1;
    return len <= HLE_RAM_SIZE && a + len <= HLE_RAM_SIZE;
}
static uint64_t ram_hash(uint32_t a, uint32_t len)
{
    if (!in_ram(a, len)) return 0;
    return ff12_img_hash(hle_ram + (a & (HLE_RAM_SIZE - 1)), len);
}
static uint32_t ee_of(const uint8_t *p)            /* an EE address of host data (0x70000000+: the scratchpad) */
{
    if (!p || p < hle_ram || p >= hle_ram + HLE_RAM_SIZE) return 0xFFFFFFFFu;
    uint32_t a = (uint32_t)(p - hle_ram);
    return a < HLE_SPR_SIZE ? 0x70000000u | a : a;
}

/* ------------------------------------------------------------------ builder frames */
#define DEPTH 32
#define NCNT 6                                     /* events attributed: kicks, UNPACKs, MSCALs, PATH1 kicks, draws, calls */
typedef struct {
    uint32_t ser, parent;
    int bid, thread, win, census;
    uint32_t a[8], sp;
    uint64_t be0, vt0, intr0;
    uint32_t n[NCNT];
} Fr;
static Fr st[DEPTH];
static int dep;
static uint32_t ser_next = 1;
static int ib = -1, ik = -1;                       /* the innermost frame that is not a kick / the innermost kick */
static uint64_t n_calls[COBS_NBID], n_orphan[NCNT], n_deep, n_interleave, n_census;
static uint32_t v_since_m;                         /* UNPACKs since the last MSCAL */
static uint64_t cur_img;                           /* the program the last MSCAL started */
static uint32_t cur_entry;
static void co_cur(void)
{
    ib = ik = -1;
    for (int i = dep - 1; i >= 0 && (ib < 0 || ik < 0); i--) {
        if (st[i].bid == COBS_KICK) { if (ik < 0) ik = i; }
        else if (ib < 0) ib = i;
    }
}
uint32_t ff12_cobs_bser(void) { return ff12_cobs_on > 0 && ib >= 0 ? st[ib].ser : 0; }
uint32_t ff12_cobs_oser(void) { return ff12_cobs_on > 0 && dep ? st[0].ser : 0; }
static uint32_t kser(void) { return ik >= 0 ? st[ik].ser : 0; }
static void count(int k)                           /* an event for the innermost builder (else an orphan) */
{
    if (ib >= 0) st[ib].n[k]++;
    else n_orphan[k]++;
}
static uint64_t backedges(void) { return hle_stat_backedges + hle_backedge_count; }   /* (approximate within a period) */

/* ------------------------------------------------------------------ input / output blobs */
typedef struct { char tag[8]; uint32_t ee, len; uint64_t hash; uint32_t nbytes, pad; } Blob;
static uint8_t bl_buf[1 << 20];
static size_t bl_n;
static uint32_t bl_cnt;
static void set_tag(Blob *b, const char *tag)
{
    size_t l = strlen(tag);
    memcpy(b->tag, tag, l < 8 ? l : 8);
}
static void blob(const char *tag, uint32_t ee, uint32_t len)
{
    Blob b;
    memset(&b, 0, sizeof b);
    set_tag(&b, tag);
    b.ee = ee;
    b.len = len;
    b.hash = ram_hash(ee, len);
    if (!in_ram(ee, len)) b.len |= 0x80000000u;    /* (outside RAM: not hashed) */
    uint32_t nb = co_bytes && in_ram(ee, len) && len <= 4096 ? len : 0;
    if (bl_n + sizeof b + nb > sizeof bl_buf) return;
    b.nbytes = nb;
    memcpy(bl_buf + bl_n, &b, sizeof b);
    bl_n += sizeof b;
    if (nb) { memcpy(bl_buf + bl_n, hle_ram + (ee & (HLE_RAM_SIZE - 1)), nb); bl_n += (nb + 7) & ~7u; }
    bl_cnt++;
}
/* a blob of several pieces (e.g. the world matrices of the drawn items): one hash over all, ee = the first */
static uint64_t mh;
static uint32_t mh_ee, mh_len, mh_n;
static void multi_begin(void) { mh = FF12_IMG_H0; mh_ee = 0xFFFFFFFFu; mh_len = mh_n = 0; }
static void multi_add(uint32_t a, uint32_t len)
{
    if (!in_ram(a, len)) return;
    if (!mh_n++) mh_ee = a;
    mh = ff12_img_hash_words(mh ^ a, hle_ram + (a & (HLE_RAM_SIZE - 1)), len / 8);
    mh_len += len;
}
static void multi_end(const char *tag)
{
    Blob b;
    memset(&b, 0, sizeof b);
    set_tag(&b, tag);
    b.ee = mh_ee; b.len = mh_len; b.hash = mh; b.pad = mh_n;   /* (pad: the pieces) */
    if (bl_n + sizeof b > sizeof bl_buf) return;
    memcpy(bl_buf + bl_n, &b, sizeof b);
    bl_n += sizeof b;
    bl_cnt++;
}

/* the fixed part of each builder's inputs (ENGINE_MAP §3-7): ABS = the address itself, ARG = argument + off, PTR =
   the word at argument + off; length = len, or (stride) the word at argument + cnt times stride */
enum { ABS, ARG, PTR };
typedef struct { int bid; const char *tag; int kind, arg; uint32_t off, len; int32_t cnt; uint32_t stride; } In;
static const In ins[] = {
    /* environment draw (obj, pass): G, camera, fog, constant matrices, the map object, its items and instances */
    {COBS_ENVDRAW, "G", ABS, 0, 0x004a7e00, 0x440, -1, 0},
    {COBS_ENVDRAW, "fog", ABS, 0, 0x004a7dd0, 0x20, -1, 0},       /* FOGCOL 0x004a7dd4, its switch 0x004a7dec */
    {COBS_ENVDRAW, "w2v", ABS, 0, 0x004a7a10, 0x40, -1, 0},
    {COBS_ENVDRAW, "v2w", ABS, 0, 0x004a7a50, 0x40, -1, 0},
    {COBS_ENVDRAW, "screen", ABS, 0, 0x004a7170, 0x60, -1, 0},
    {COBS_ENVDRAW, "grpfade", ABS, 0, 0x004a82d8, 0x400, -1, 0},  /* per-group alpha (element size U) */
    {COBS_ENVDRAW, "mat0", ABS, 0, 0x004d06c0, 0x80, -1, 0},      /* VU 0 matrix + the bias 0x004d0700 */
    {COBS_ENVDRAW, "lights", ABS, 0, 0x00581d80, 0x20, -1, 0},    /* the light manager root (type-5 entry) */
    {COBS_ENVDRAW, "mapobj", ARG, 0, 0, 0x1a0, -1, 0},
    {COBS_ENVDRAW, "items", PTR, 0, 0x12c, 0, 0x128, 48},
    {COBS_ENVDRAW, "inst", PTR, 0, 0x150, 0, 0x128, 96},
    /* environment cull (obj): G, both camera blocks, the map object, items, instances (the pass lists: X / L) */
    {COBS_ENVCULL, "G", ABS, 0, 0x004a7e00, 0x440, -1, 0},
    {COBS_ENVCULL, "screen", ABS, 0, 0x004a7170, 0x60, -1, 0},
    {COBS_ENVCULL, "cam2", ABS, 0, 0x004a71d0, 0xc0, -1, 0},
    {COBS_ENVCULL, "mapobj", ARG, 0, 0, 0x1a0, -1, 0},
    {COBS_ENVCULL, "items", PTR, 0, 0x12c, 0, 0x128, 48},
    {COBS_ENVCULL, "inst", PTR, 0, 0x150, 0, 0x128, 96},
    /* character pass (ctx): the context, the GS context block, camera, templates */
    {COBS_CHARPASS, "ctx", ARG, 0, 0, 0x940, -1, 0},
    {COBS_CHARPASS, "gsctx", ABS, 0, 0x004a7b00, 0x130, -1, 0},   /* 19 A+D */
    {COBS_CHARPASS, "cam", ABS, 0, 0x004a7910, 0x140, -1, 0},     /* 0x4a7110 + 0x800 / + 0x900 */
    {COBS_CHARPASS, "tmpl", ABS, 0, 0x004efc90, 0x60, -1, 0},     /* 0x4efc90 / 0x4efcb0 (lengths U) */
    /* one render object (obj, a1, pass): the object, per-object constants (the light block is an output: X) */
    {COBS_CHAROBJ, "robj", ARG, 0, 0, 0x220, -1, 0},
    {COBS_CHAROBJ, "consts", ABS, 0, 0x004759b0, 0x80, -1, 0},    /* 0x4759b0, 0x4759f0 */
    {COBS_CHAROBJ, "c4a88b0", ABS, 0, 0x004a88b0, 0x10, -1, 0},
    /* the character builder (obj, obj, root, rec, bones, t1, pass) */
    {COBS_CHARBUILD, "robj", ARG, 0, 0, 0x220, -1, 0},
    {COBS_CHARBUILD, "rec", ARG, 3, 0, 0xb0, -1, 0},
    {COBS_CHARBUILD, "light", ABS, 0, 0x00474d80, 0xd0, -1, 0},
    /* texture bind (desc, variant, ctx, out, cache) */
    {COBS_TEXBIND, "desc", ARG, 0, 0, 0x60, -1, 0},
    /* shadows: the caster table, its layer mask and light point, the actor array pointer */
    {COBS_SHADOW, "casters", ABS, 0, 0x005808a0, 32 * 0x64, -1, 0},
    {COBS_SHADOW, "light", ABS, 0, 0x00580880, 0x20, -1, 0},     /* mask 0x580884, light point 0x580890 */
    {COBS_SHADOW, "actors", ABS, 0, 0x00475b84, 4, -1, 0},
    /* projection: G2 (receiver list +0x80 / +0x84), the clip matrix */
    {COBS_PROJ, "G2", ABS, 0, 0x004a83f0, 0x90, -1, 0},
    {COBS_PROJ, "clip", ABS, 0, 0x004a7990, 0x40, -1, 0},
};

/* pool element idx of a pool header (objs.py pool_elem); 0: free / none */
static uint32_t pool_elem(uint32_t pool, uint32_t idx)
{
    uint32_t ent = gw(pool + 0x24) + 16 * idx;
    if (gw(ent) == 0xFFFFFFFFu) return 0;
    uint32_t blk = gw(pool + 0x08) + 32 * (idx >> (gw(pool + 0x34) & 31));
    return gw(blk + 0x10) + gw(pool + 0x30) * (idx & gw(pool + 0x38));
}

/* the env pass list of `pass`: n items, visibility code histogram (codes 0 / 1 are drawn) */
static void env_list(uint32_t obj, int pass, uint32_t *lst, uint32_t *vis, uint32_t *n, uint32_t hist[4])
{
    uint32_t pd = obj + 0x160 + 16 * (uint32_t)pass;
    *lst = gw(pd); *vis = gw(pd + 4); *n = gw(pd + 8);
    hist[0] = hist[1] = hist[2] = hist[3] = 0;
    if (*n > 65536 || !in_ram(*lst, 2 * *n) || !in_ram(*vis, 2 * ((*n + 7) / 8))) { *n = 0; return; }
    for (uint32_t i = 0; i < *n; i++) hist[(gh(*vis + 2 * (i >> 3)) >> ((i & 7) * 2)) & 3]++;
}
typedef struct { uint32_t bser, what, v[12]; } Lev;
static void lev(uint32_t what, const uint32_t *v, int n)
{
    Lev l;
    memset(&l, 0, sizeof l);
    l.bser = ib >= 0 ? st[ib].ser : 0;
    l.what = what;
    memcpy(l.v, v, 4 * (size_t)(n < 12 ? n : 12));
    co_put('L', &l, sizeof l, NULL, 0);
}
/* L 1: env pass list {obj, pass, n, code 0, 1, 2, 3, when (0 draw entry, 1 cull exit)} */
static void l_env(uint32_t obj, int pass, int when)
{
    uint32_t lst, vis, n, h[4];
    env_list(obj, pass, &lst, &vis, &n, h);
    const uint32_t v[8] = {obj, (uint32_t)pass, n, h[0], h[1], h[2], h[3], (uint32_t)when};
    lev(1, v, 8);
}
/* L 2: render pool {pool, elements, sorted list length, visible (flags & 1) in it, mode, head} */
static void l_pool(void)
{
    uint32_t rp = gw(0x00475b90 + 0x938), len = 0, vis = 0;
    if (rp && in_ram(rp, 0x48)) {
        int i = (int16_t)gh(rp + 0x44);
        while (i >= 0 && len < 512) {
            uint32_t o = pool_elem(rp, (uint32_t)i);
            if (!o || !in_ram(o, 0x220)) break;
            len++;
            vis += gw(o + 8) & 1;
            i = (int16_t)gh(o + 2);
        }
    }
    const uint32_t v[6] = {rp, rp ? gw(rp + 0x40) : 0, len, vis, rp ? gb(rp + 0x46) : 0, rp ? gh(rp + 0x44) : 0};
    lev(2, v, 6);
}
/* L 3: caster table {used slots, enabled (layer & mask), mask, bitmap of the enabled slots, light point x y z} */
static void l_casters(void)
{
    uint32_t mask = gb(0x00580884), used = 0, en = 0, bits = 0;
    for (uint32_t k = 0; k < 32; k++) {
        uint32_t e = 0x005808a0 + 0x64 * k;
        if (!gw(e + 4)) continue;
        used++;
        if (gb(e + 0x20) & mask) { en++; bits |= 1u << k; }
    }
    const uint32_t v[7] = {used, en, gw(0x00580884), bits, gw(0x00580890), gw(0x00580894), gw(0x00580898)};
    lev(3, v, 7);
}

/* the derived inputs of a builder (lists, per-item pieces) */
static void ins_derived(const Fr *f)
{
    if (f->bid == COBS_ENVDRAW) {
        uint32_t obj = f->a[0], pass = f->a[1] & 1, lst, vis, n, h[4];
        env_list(obj, (int)pass, &lst, &vis, &n, h);
        blob("plist", lst, 2 * n);
        blob("pvis", vis, 2 * ((n + 7) / 8));
        uint32_t items = gw(obj + 0x12c), inst = gw(obj + 0x150), mtab = gw(obj + 0x130), nitems = gw(obj + 0x128);
        uint32_t maxmesh = 0, maxnode = 0, maxmat = 0;
        multi_begin();                             /* the drawn items' world matrices ([instance +0x58], 4 qw) */
        for (uint32_t i = 0; i < n; i++) {
            if (((gh(vis + 2 * (i >> 3)) >> ((i & 7) * 2)) & 3) >= 2) continue;
            uint32_t idx = gh(lst + 2 * i);
            if (idx >= nitems) continue;
            uint32_t r = items + 48 * idx;
            uint32_t me = gh(r), no = gh(r + 2), ma = gh(r + 0x14);
            if (me > maxmesh) maxmesh = me;
            if (no > maxnode) maxnode = no;
            if (ma > maxmat) maxmat = ma;
            multi_add(gw(inst + 96 * idx + 0x58), 64);
        }
        multi_end("wmats");
        multi_begin();                             /* the drawn items' mesh record headers (box, +0x30, VIF header) */
        for (uint32_t i = 0; i < n; i++) {
            if (((gh(vis + 2 * (i >> 3)) >> ((i & 7) * 2)) & 3) >= 2) continue;
            uint32_t idx = gh(lst + 2 * i);
            if (idx >= nitems) continue;
            multi_add(mtab + 16 * (gw(mtab + 4 * (uint32_t)(int16_t)gh(items + 48 * idx)) & 0xFFFFFF), 0x50);
        }
        multi_end("meshhdr");
        blob("meshtab", mtab, 4 * (maxmesh + 1));  /* (up to the highest mesh drawn) */
        blob("mtl", gw(obj + 0x158), 208 * (maxmat + 1));
        blob("nodes", gw(obj + 0x148), 16 * (maxnode + 1));
        blob("nodemat", gw(obj + 0x134), 64 * (maxnode + 1));
        uint32_t tt = gw(obj + 0x110);             /* texture table {count, ptr}: 96-byte descriptors */
        blob("textab", tt, 8);
        uint32_t nt = gw(tt);
        if (nt < 65536) blob("texdesc", gw(tt + 4), 96 * nt);
    } else if (f->bid == COBS_CHAROBJ) {
        uint32_t obj = f->a[0], mi = gw(obj + 0x34), rec = mi < 0x10000 ? pool_elem(0x00475be0, mi) : 0;
        if (rec) {
            blob("rec", rec, 0xb0);
            uint32_t actors = gw(0x00475b84);
            blob("actor", actors + 0x680 * gh(rec + 0xa8), 0x680);
            uint32_t nb = gw(rec + 0x88) & 0xFFFF;
            if (nb < 1024) blob("bones", gw(rec + 0x84), 0x290 * nb);
        }
    } else if (f->bid == COBS_CHARBUILD) {
        uint32_t obj = f->a[0], rec = f->a[3], base = gw(obj + 0x1d0);
        static const struct { const char *tag; uint32_t off; } ch[5] = {
            {"FOR", 0x1d8}, {"FDM", 0x1dc}, {"FTR", 0x1e0}, {"FTE", 0x1e8}, {"FCT", 0x1ec}};
        for (int k = 0; k < 5; k++) {              /* the model container's chunks (size: header +8, U) */
            uint32_t o = gw(obj + ch[k].off);
            if (o == 0xFFFFFFFFu) continue;
            uint32_t sz = gw(base + o + 8);
            blob(ch[k].tag, base + o, sz < (1u << 22) ? sz : 0x30);
        }
        uint32_t nb = gw(rec + 0x88) & 0xFFFF;
        if (nb < 1024) blob("bones", f->a[4], 0x290 * nb);
    }
}
static void ins_fixed(const Fr *f)
{
    for (size_t k = 0; k < sizeof ins / sizeof ins[0]; k++) {
        const In *p = &ins[k];
        if (p->bid != f->bid) continue;
        uint32_t a = p->kind == ABS ? p->off : p->kind == ARG ? f->a[p->arg] + p->off : gw(f->a[p->arg] + p->off);
        uint32_t len = p->len;
        if (p->stride) {
            uint32_t n = gw(f->a[p->arg] + (uint32_t)p->cnt);
            len = n < (1u << 22) / p->stride ? n * p->stride : 0;
        }
        blob(p->tag, a, len);
    }
}

/* ------------------------------------------------------------------ the write-set census (flag w) */
typedef struct { uint32_t lo, hi; } Rng;
static Rng rng[1024];
static void census_exit(const Fr *f, R5900Ctx *c)
{
    HleThread *t = hle_thread_of(c);
    uint32_t slo = t ? t->stack : 0, shi = t ? t->stack + t->stack_size : 0;
    uint32_t words = 0, excl = 0, nr = 0, over = 0, end = hle_ram_end <= HLE_RAM_SIZE ? hle_ram_end : HLE_RAM_SIZE;
    for (uint32_t pg = 0; pg < end; pg += 4096) {
        if (!memcmp(snap + pg, hle_ram + pg, 4096)) continue;
        for (uint32_t a = pg; a < pg + 4096; a += 4) {
            if (!memcmp(snap + a, hle_ram + a, 4)) continue;
            /* the scratchpad, the packet ring, the thread's stack, the interrupt stack: expected, counted apart */
            if (a < HLE_SPR_SIZE || (a >= 0x00100000u && a < 0x00180000u) || (a >= slo && a < shi) ||
                (a >= HLE_INTR_STACK_TOP - 0x10000u && a < HLE_INTR_STACK_TOP)) { excl++; continue; }
            words++;
            if (nr && a <= rng[nr - 1].hi + 64) rng[nr - 1].hi = a + 4;
            else if (nr < 1024) { rng[nr].lo = a; rng[nr++].hi = a + 4; }
            else over++;
        }
    }
    struct { uint32_t ser, bid, words, nranges, excluded, overflow; uint64_t intr; } w = {
        f->ser, (uint32_t)f->bid, words, nr, excl, over, hle_stat_intr - f->intr0};
    co_put('W', &w, sizeof w, rng, sizeof(Rng) * nr);
    n_census++;
}

/* ------------------------------------------------------------------ the builder's events */
typedef struct {
    uint32_t ser, parent, bid, depth, thread, sp, ra, nblob;
    uint64_t frame, vtime;
    uint32_t a[8];
} Oev;
static void ev_enter(R5900Ctx *c, const Fr *f)
{
    Oev o = {f->ser, f->parent, (uint32_t)f->bid, (uint32_t)dep - 1, (uint32_t)f->thread, f->sp,
             (uint32_t)c->r[31].d[0], 0, hle_frame, hle_vtime, {0}};
    memcpy(o.a, f->a, sizeof o.a);
    bl_n = 0; bl_cnt = 0;
    ins_fixed(f);
    ins_derived(f);
    o.nblob = bl_cnt;
    co_put('O', &o, sizeof o, bl_buf, bl_n);
    if (f->bid == COBS_ENVDRAW) l_env(f->a[0], (int)(f->a[1] & 1), 0);
    else if (f->bid == COBS_SHADOW) l_casters();
}
typedef struct {
    uint32_t ser, bid, nblob, pad;
    uint64_t v0, backedges, vtime, intr;
    uint32_t n[NCNT];
} Xev;
static void ev_exit(R5900Ctx *c, const Fr *f)
{
    Xev x = {f->ser, (uint32_t)f->bid, 0, 0, c->r[2].d[0], backedges() - f->be0, hle_vtime - f->vt0, hle_stat_intr - f->intr0,
             {0}};
    memcpy(x.n, f->n, sizeof x.n);
    bl_n = 0; bl_cnt = 0;
    if (f->bid == COBS_TEXBIND) blob("out", f->a[3], 0x28);
    else if (f->bid == COBS_CHAROBJ) blob("light", 0x00474d80, 0xd0);
    else if (f->bid == COBS_ENVCULL) {
        uint32_t lst, vis, n, h[4];
        for (int p = 0; p < 2; p++) {
            env_list(f->a[0], p, &lst, &vis, &n, h);
            blob(p ? "plist1" : "plist0", lst, 2 * n);
            blob(p ? "pvis1" : "pvis0", vis, 2 * ((n + 7) / 8));
        }
    }
    x.nblob = bl_cnt;
    co_put('X', &x, sizeof x, bl_buf, bl_n);
    if (f->bid == COBS_ENVCULL) { l_env(f->a[0], 0, 1); l_env(f->a[0], 1, 1); }
    else if (f->bid == COBS_CHARPASS) l_pool();
}
static void ev_kick(const Fr *f)                   /* fn_0025d518: the half of P1 it is about to send */
{
    uint32_t idx = gw(0x004a7bc0) & 1, half = 0x004a7ba0 + 16 * idx, start = gw(half), cur = gw(half + 4);
    uint32_t qwc = cur > start && cur - start < 0x10000 ? (cur - start) >> 4 : 0;
    struct { uint32_t bser, oser, ser, start, qwc, pad; uint64_t hash; } k = {
        ib >= 0 ? st[ib].ser : 0, dep ? st[0].ser : 0, f->ser, start, qwc, 0, ram_hash(start, 16 * qwc)};
    co_put('K', &k, sizeof k, NULL, 0);
}

void ff12_cobs_call(R5900Ctx *c, int bid, void (*guest)(R5900Ctx *))
{
    if (ff12_cobs_on < 0 && !co_init()) { guest(c); return; }
    if (!ff12_cobs_on) { guest(c); return; }
    if (dep >= DEPTH) { n_deep++; guest(c); return; }
    n_calls[bid]++;
    if (ib >= 0) st[ib].n[5]++;                    /* (a child call) */
    else n_orphan[5]++;
    if (bid == COBS_KICK) count(0);
    int i = dep++;
    Fr *f = &st[i];
    memset(f, 0, sizeof *f);
    HleThread *t = hle_thread_of(c);
    f->ser = ser_next++;
    f->parent = i ? st[i - 1].ser : 0;
    f->bid = bid;
    f->thread = t ? t->id : -1;
    if (i && st[i - 1].thread != f->thread) n_interleave++;
    for (int k = 0; k < 8; k++) f->a[k] = (uint32_t)c->r[4 + k].d[0];
    f->sp = (uint32_t)c->r[29].d[0];
    f->be0 = backedges(); f->vt0 = hle_vtime; f->intr0 = hle_stat_intr;
    f->win = co_win();
    co_cur();                                      /* (a kick leaves ib alone: K's bser is the builder it closes) */
    if (f->win) {
        co_frame();
        if (bid == COBS_KICK) ev_kick(f);
        else ev_enter(c, f);
    }
    f->census = f->win && co_census && i == 0;
    if (f->census) memcpy(snap, hle_ram, hle_ram_end <= HLE_RAM_SIZE ? hle_ram_end : HLE_RAM_SIZE);
    guest(c);
    f = &st[i];
    if (f->win && bid != COBS_KICK) { co_frame(); ev_exit(c, f); }
    if (f->census) census_exit(f, c);
    dep = i;
    co_cur();
}

/* ------------------------------------------------------------------ the VIF1 side */
void ff12_cobs_unpack(uint32_t cmd, uint32_t num, uint32_t vuaddr, const uint32_t *d, uint32_t nbytes,
                      const uint8_t *src)
{
    count(1);
    v_since_m++;
    if (!co_win()) return;
    co_frame();
    struct { uint32_t bser, kser; uint16_t cmd, num, vuaddr, pad; uint32_t ee, len; uint64_t hash; } v = {
        ff12_cobs_bser(), kser(), (uint16_t)cmd, (uint16_t)num, (uint16_t)vuaddr, 0, ee_of(src), nbytes,
        ff12_img_hash((const uint8_t *)d, nbytes)};
    co_put('V', &v, sizeof v, NULL, 0);
}
void ff12_cobs_mscal(uint64_t img, uint32_t entry)
{
    count(2);
    cur_img = img;
    cur_entry = entry;
    uint32_t nv = v_since_m;
    v_since_m = 0;
    if (!co_win()) return;
    co_frame();
    struct { uint32_t bser, kser; uint64_t img; uint32_t entry, nv; } m = {ff12_cobs_bser(), kser(), img, entry, nv};
    co_put('M', &m, sizeof m, NULL, 0);
}
/* a PATH1 kick: the GIF packet from VU1 qword qw to its EOP tag (the address wraps at 1024 qw) */
void ff12_cobs_xgkick(const uint8_t *vu1mem, uint32_t qw)
{
    count(3);
    if (!co_win()) return;
    co_frame();
    uint64_t h = FF12_IMG_H0;
    uint32_t q = qw & 0x3FF, n = 0, ntag = 0, verts = 0;
    for (;;) {
        const uint8_t *t = vu1mem + 16 * (q & 0x3FF);
        uint64_t lo;
        memcpy(&lo, t, 8);
        uint32_t nloop = (uint32_t)(lo & 0x7FFF), eop = (uint32_t)((lo >> 15) & 1), pre = (uint32_t)((lo >> 46) & 1);
        uint32_t flg = (uint32_t)((lo >> 58) & 3), nreg = (uint32_t)((lo >> 60) & 15);
        if (!nreg) nreg = 16;
        uint32_t dq = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
        if (flg == 0 && pre) verts += nloop;
        for (uint32_t k = 0; k <= dq && n < 1024; k++, n++) h = ff12_img_hash_words(h, vu1mem + 16 * ((q + k) & 0x3FF), 2);
        q += 1 + dq;
        ntag++;
        if (eop || n >= 1024) break;
    }
    struct { uint32_t bser, kser; uint64_t img; uint32_t entry, qw, nqw, verts; uint64_t hash; uint32_t native, ntags; } p = {
        ff12_cobs_bser(), kser(), cur_img, cur_entry, qw & 0x3FF, n, verts, h, (uint32_t)ff12_cobs_natk, ntag};
    co_put('P', &p, sizeof p, NULL, 0);
}
void ff12_cobs_draw(int kind, uint64_t prim, int nv, int ni)
{
    count(4);
    if (!co_win()) return;
    co_frame();
    struct { uint32_t bser, kser, kind, nv, ni, pad; uint64_t prim; } d = {
        ff12_cobs_bser(), kser(), (uint32_t)kind, (uint32_t)nv, (uint32_t)ni, 0, prim};
    co_put('D', &d, sizeof d, NULL, 0);
}

/* ------------------------------------------------------------------ the end of the run */
static void co_report(void)
{
    if (!co_f) return;
    fflush(co_f);
    LOG("COBS: %llu events (%llu bytes); calls:", (unsigned long long)co_events, (unsigned long long)co_bytes_out);
    for (int b = 1; b < COBS_NBID; b++) LOG(" %s %llu", bid_name[b], (unsigned long long)n_calls[b]);
    LOG("; outside any builder: kicks %llu, UNPACKs %llu, MSCALs %llu, PATH1 kicks %llu, native draws %llu, calls %llu; "
        "deeper than %d %llu, thread changes %llu, write sets %llu\n", (unsigned long long)n_orphan[0],
        (unsigned long long)n_orphan[1], (unsigned long long)n_orphan[2], (unsigned long long)n_orphan[3],
        (unsigned long long)n_orphan[4], (unsigned long long)n_orphan[5], DEPTH, (unsigned long long)n_deep,
        (unsigned long long)n_interleave, (unsigned long long)n_census);
}
