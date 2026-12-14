/* ff12_eep.c - debug (Vita): --eeprof N, the game thread's time by guest function (ff12_eep.h) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "hle_prof.h"
#include "ff12_eep.h"
#include "ff12_prod.h"
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/processmgr.h>

/* the engine's roots (work/c_research/ENGINE_MAP.md): a sample's innermost one is its root */
static const uint32_t ROOTS[] = {
    0x002694f8u,                                   /* environment draw (map object +0xf8) */
    0x00267ad8u,                                   /* environment cull (+0xfc) */
    0x0019e198u, 0x001a01d0u, 0x001a3d50u,         /* characters: builder and its callers */
    0x0025d518u,                                   /* packet kick (fromSPR ring) */
    0x00380710u,                                   /* shadow / light-mask system */
};
#define NROOT (int)(sizeof ROOTS / sizeof ROOTS[0])

#define EEP_CH 12                                  /* [0] the loop now (0: none), [1] r31 (0: not a return address),
                                                      [2..] the guest stack's return addresses */
/* (gthread) core prepare_gen --fntag (FNTAG=1 builds): the shadow stack of the translated functions running now
   (hle_fnmap.c); entries are function starts, 0x8xxxxxxx = a hooked function's C code (the call of a hook) */
extern volatile uint32_t hle_ft_sp __attribute__((weak));
extern volatile uint32_t hle_ft_stk[1024] __attribute__((weak));
#define FT_N 10
typedef struct { uint32_t a[EEP_CH]; uint8_t zone, wait, tid, intr, sub, prod; int16_t sysno; uint16_t zraw; uint32_t key;
                 uint32_t ft[FT_N]; uint8_t nft; } Smp;
#define EEP_MAX 32768
#define POLL_US 10u                                /* a back-edge within this: a loop runs now */
#define STACK_SCAN 1024u                           /* words */

static Smp *smp;
static int nsmp, ndrop;
static volatile int st;                            /* 0 idle, 1 window open (sampling), 2 closed (to report) */
static long long w_from;
static uint64_t w_presents;
static SceUID th = -1;
/* the window's sampler numbers */
static uint64_t w_t0, w_t1, w_busy_us, w_ticks;
/* (bazaar) the run clock of the thread that opens / closes the window (the GS thread: ff12_gsp_tick) and each core's
   idle clock over the window; the listed threads' (core hle_vita_thr_note: "emu" is the game thread) */
static uint64_t w_run[2], w_idle[2][4], w_wall[2], w_trun[2][16];
extern SceUID hle_vita_thr_id[16] __attribute__((weak));
extern int hle_vita_thr_n __attribute__((weak));
extern const char *hle_vita_thr_name[16] __attribute__((weak));
static void cpu_mark(int k)
{
    SceKernelThreadInfo ti;
    memset(&ti, 0, sizeof ti);
    ti.size = sizeof ti;
    w_run[k] = sceKernelGetThreadInfo(sceKernelGetThreadId(), &ti) >= 0 ? (uint64_t)ti.runClocks : 0;
    SceKernelSystemInfo si;
    memset(&si, 0, sizeof si);
    si.size = sizeof si;
    if (sceKernelGetSystemInfo(&si) >= 0) for (int c = 0; c < 4; c++) w_idle[k][c] = si.cpuInfo[c].idleClock;
    w_wall[k] = sceKernelGetProcessTimeWide();
    for (int i = 0; &hle_vita_thr_n && i < hle_vita_thr_n && i < 16; i++) {
        memset(&ti, 0, sizeof ti);
        ti.size = sizeof ti;
        w_trun[k][i] = sceKernelGetThreadInfo(hle_vita_thr_id[i], &ti) >= 0 ? (uint64_t)ti.runClocks : 0;
    }
}
static uint32_t w_maxgap, w_last;

/* ------------------------------------------------------------------ one sample (the sampler thread) */
/* a return address: the word 8 before it a jal / jalr - or, in the main program's code region, which the Vita does
   not load (hle_vita.c psp_layout: filled with 0xA5), any word there (checked at the report: inside a function, not
   a function's start) */
static int is_ra(uint32_t v)
{
    if ((v & 3u) || v < 0x00100008u || v >= hle_ram_end) return 0;
    uint32_t w = gw(v - 8);
    if (w == 0xA5A5A5A5u) return v - 8u >= HLE_CODE_LO && v - 8u < HLE_CODE_HI;
    return (w >> 26) == 3u || ((w >> 26) == 0u && (w & 0x3Fu) == 9u);   /* jal / jalr */
}

static int zone_ix(unsigned z)
{
    if (z == PZ_iopvb || z == PZ_iopspu || z == PZ_frameev || z == PZ_platfr) return 1;   /* (the vblank event's work: counted as the syscall
                                                                     it ran in; split in the "vblank work" line) */
    return z == PZ_syscall ? 1 : z == PZ_intr ? 2 : z == PZ_pace ? 3 : z == PZ_rpc ? 4 : z == PZ_disc ? 5 : z == PZ_dma ? 6 : 0;
}

static void take(void)
{
    if (nsmp >= EEP_MAX) { ndrop++; return; }
    Smp *s = &smp[nsmp];
    memset(s, 0, sizeof *s);
    s->wait = ff12_eep_wait;
    s->zraw = hle_pz_game;
    s->zone = (uint8_t)zone_ix(s->zraw);
    s->sub = ff12_eep_sub < EEP_NSUB ? ff12_eep_sub : 0;
    s->prod = ff12_prod_g;                         /* (census2: the hooked builder running, ff12_prod.h) */
    if (&hle_ft_sp) {                              /* (gthread) --fntag build: the shadow stack, innermost first */
        uint32_t sp = hle_ft_sp, n = 0;
        while (n < FT_N && n < sp && n < 1024u) { s->ft[n] = hle_ft_stk[(sp - 1u - n) & 1023u]; n++; }
        s->nft = (uint8_t)n;
        HleThread *t = hle_cur;
        int in_intr = hle_in_intr;
        R5900Ctx *c = in_intr ? hle_intr_ctx : t ? &t->c : NULL;
        s->intr = (uint8_t)(in_intr != 0);
        s->tid = t ? (uint8_t)(t->id < 255 ? t->id : 255) : 255;
        s->sysno = c && s->zone == 1 ? (int16_t)c->r[3].d[0] : -1;
        nsmp++;
        return;
    }
    volatile uint32_t *bc = (volatile uint32_t *)&hle_backedge_count;
    volatile uint64_t *bs = (volatile uint64_t *)&hle_stat_backedges;
    uint32_t c0 = *bc, s0 = (uint32_t)*bs;
    SceUInt32 t0 = sceKernelGetProcessTimeLow();
    for (;;) {                                     /* a loop now: a back-edge within POLL_US */
        if (*bc != c0 || (uint32_t)*bs != s0) { s->a[0] = hle_where; break; }
        if (sceKernelGetProcessTimeLow() - t0 >= POLL_US) break;
    }
    HleThread *t = hle_cur;
    int in_intr = hle_in_intr;
    R5900Ctx *c = in_intr ? hle_intr_ctx : t ? &t->c : NULL;
    s->intr = (uint8_t)(in_intr != 0);
    s->tid = t ? (uint8_t)(t->id < 255 ? t->id : 255) : 255;
    if (!c) { nsmp++; return; }
    s->sysno = s->zone == 1 ? (int16_t)c->r[3].d[0] : -1;   /* (in a syscall: its number, v1) */
    uint32_t ra = (uint32_t)c->r[31].d[0], sp = (uint32_t)c->r[29].d[0];
    if (is_ra(ra)) s->a[1] = ra;
    int n = 2;
    for (uint32_t k = 0; k < STACK_SCAN && n < EEP_CH; k++) {
        uint32_t a = sp + 4u * k;
        if (a < 0x00100000u || a + 4u > hle_ram_end) break;
        uint32_t v = gw(a);
        if (is_ra(v)) s->a[n++] = v;
    }
    nsmp++;
}

/* ------------------------------------------------------------------ addresses -> function starts (at the window's end) */
#define HC 16384u
static uint32_t *hc_key, *hc_val;                  /* HC: address + 1 -> function start (0: unknown); (heap 2026-11-01:
                                                      these and agg allocated with the samples at the first window) */
static rc_fn lookup(uint32_t a)
{
    if (a - rc_overlay_lo < rc_overlay_hi - rc_overlay_lo) {
        rc_lookup_fn l = rc_overlay_lookup[rc_overlay_current & (RC_MAX_OVERLAYS - 1)];
        return l ? l(a) : 0;
    }
    return rc_main_lookup(a);
}
static uint32_t fn_of(uint32_t a)
{
    uint32_t h = (a * 2654435761u) >> 18, k = a + 1u;
    for (uint32_t i = 0; i < HC; i++, h = (h + 1) & (HC - 1)) {
        if (hc_key[h] == k) return hc_val[h];
        if (!hc_key[h]) break;
    }
    uint32_t f = 0;
    for (uint32_t b = a & ~3u, n = 0; n < 0x4000u && b >= 0x00100000u; b -= 4, n++)   /* back to its start (64 KB) */
        if (lookup(b)) { f = b; break; }
    if (hc_key[h] && hc_key[h] != k) memset(hc_key, 0, HC * sizeof *hc_key);   /* (full: start again) */
    hc_key[h] = k;
    hc_val[h] = f;
    return f;
}

/* ------------------------------------------------------------------ the report */
/* keys: a function start, or a name below 16 */
enum { K_UNKNOWN = 1, K_W_PRESENT, K_W_RING1, K_W_STORE, K_SYSCALL, K_PACE, K_RPC, K_DISC, K_DMA, K_NAMES };
static const char *const kname[K_NAMES] = {"", "(no guest address)", "(wait: a present slot)", "(wait: ring 1 room)",
    "(wait: a store)", "(hle: syscall)", "(hle: idle pace)", "(hle: SIF RPC)", "(hle: disc)", "(hle: DMA model)"};
/* inside: what the game thread was in at the sample, apart from its guest position - 0 nothing, 1..6 an HLE zone
   (zone_ix: syscall, interrupt handler, idle pace, SIF RPC, disc, DMA model), 7..9 a pack wait (present slot, ring 1
   room, store) */
#define NIN 10
static const char *const in_name[NIN] = {"none", "syscall", "interrupt handler", "idle pace", "SIF RPC", "disc",
                                         "DMA model", "wait: a present slot", "wait: ring 1 room", "wait: a store"};
static int inside_of(const Smp *s) { return s->wait ? 6 + (s->wait & 3) : s->zone; }
typedef struct { uint32_t key, n, nra, incl, cal[4], caln[4]; uint16_t in[NIN]; } Agg;
#define AC 8192u
static Agg *agg;
static Agg *agg_of(uint32_t key)
{
    uint32_t h = (key * 2654435761u) >> 19;
    for (uint32_t i = 0; i < AC; i++, h = (h + 1) & (AC - 1)) {
        if (agg[h].key == key) return &agg[h];
        if (!agg[h].key) { agg[h].key = key; return &agg[h]; }
    }
    return NULL;
}
static void name_of(uint32_t key, char *b, size_t n)
{
    if (key < K_NAMES) snprintf(b, n, "%s", kname[key]);
    else snprintf(b, n, "fn_%08x", (unsigned)key);
}


/* ------------------------------------------------------------------ (gthread) the --fntag report */
enum { B_WPRES, B_WRING1, B_WSTORE, B_VIOP, B_VSPU, B_VFRAME, B_VPLAT, B_SYS, B_INTR, B_PACE, B_RPC, B_DISC, B_DMA, B_SUB,
       B_HOOK, B_GUEST, B_GUESTH, B_NONE, NB };
static const char *const bname[NB] = {"wait: a present slot", "wait: ring 1 room", "wait: a store", "vblank: IOP runtime",
    "vblank: SPU2 output", "vblank: frame event", "vblank: platform frame", "hle: syscall", "hle: interrupt handler",
    "hle: idle pace", "hle: SIF RPC", "hle: disc", "DMA model", "hooked C code in a stage (eep_sub)", "hooked C code (no stage)",
    "translated", "translated under a hook (a native's guest calls)", "no function"};
typedef struct { uint32_t key, n, incl, sys, par[3], parn[3]; } Fa;
#define FA 8192u
static Fa *fa;
static Fa *fa_of(uint32_t key)
{
    uint32_t h = (key * 2654435761u) >> 19;
    for (uint32_t i = 0; i < FA; i++, h = (h + 1) & (FA - 1)) {
        if (fa[h].key == key) return &fa[h];
        if (!fa[h].key) { fa[h].key = key; return &fa[h]; }
    }
    return NULL;
}
static int bucket_of(const Smp *s)
{
    if (s->wait) return s->wait == EEP_W_PRESENT ? B_WPRES : s->wait == EEP_W_RING1 ? B_WRING1 : B_WSTORE;
    if (s->zraw == PZ_iopvb) return B_VIOP;
    if (s->zraw == PZ_iopspu) return B_VSPU;
    if (s->zraw == PZ_frameev) return B_VFRAME;
    if (s->zraw == PZ_platfr) return B_VPLAT;
    switch (s->zone) {
    case 1: return B_SYS;
    case 2: return B_INTR;
    case 3: return B_PACE;
    case 4: return B_RPC;
    case 5: return B_DISC;
    case 6: return B_DMA;
    }
    if (!s->nft) return s->sub ? B_SUB : B_NONE;
    if (s->ft[0] & 0x80000000u) return s->sub ? B_SUB : B_HOOK;   /* (a hook's own C code: by its stage if it set one) */
    for (int k = 1; k < s->nft; k++) if (s->ft[k] & 0x80000000u) return B_GUESTH;
    return B_GUEST;
}
static void ft_report(double per)
{
    if (!fa) fa = calloc(FA, sizeof *fa);
    if (!fa) return;
    memset(fa, 0, FA * sizeof *fa);
    int nb[NB] = {0}, nsub[EEP_NSUB] = {0}, nsubg[EEP_NSUB] = {0}, depth = 0, full = 0;
    for (int i = 0; i < nsmp; i++) {
        Smp *s = &smp[i];
        int b = bucket_of(s);
        nb[b]++;
        if (b == B_SUB) nsub[s->sub]++;
        if ((b == B_GUEST || b == B_GUESTH) && s->sub) nsubg[s->sub]++;
        depth += s->nft;
        full += s->nft == FT_N;
        if (!s->nft) continue;
        Fa *g = fa_of(s->ft[0]);
        if (!g) continue;
        if (b == B_GUEST || b == B_GUESTH || b == B_HOOK || b == B_SUB) {   /* own time: the innermost function (translated or hook) */
            g->n++;
            uint32_t p = s->nft > 1 ? s->ft[1] : 0;
            if (p) {
                int j = 0;
                while (j < 3 && g->par[j] && g->par[j] != p) j++;
                if (j < 3) { g->par[j] = p; g->parn[j]++; }
            }
        } else g->sys++;                           /* (an HLE zone / wait / stage made from inside it) */
        for (int k = 0; k < s->nft; k++) {         /* inclusive: each distinct function of the chain once */
            int dup = 0;
            for (int j = 0; j < k; j++) dup |= s->ft[j] == s->ft[k];
            if (dup) continue;
            Fa *h = fa_of(s->ft[k]);
            if (h) h->incl++;
        }
    }
    char b[1600];
    int m = 0;
    for (int k = 0; k < NB; k++)
        m += snprintf(b + m, sizeof b - m, "%s%s %d (%.2f)", k ? ", " : "", bname[k], nb[k], nb[k] * per);
    LOG("GSPROG f%lld EEPROF ft buckets (samples, ms/frame): %s; depth %.1f, chains cut at %d: %d\n", w_from, b,
        nsmp ? (double)depth / nsmp : 0.0, FT_N, full);
    static const char *sn[EEP_NSUB] = {"-", "VIF0", "VU0 micro", "VU0 image check", "ring put", "cenv", "chunk note",
        "transfer here", "REF cache", "ring copy", "ring wait / wake", "ncull set-up", "ncull items", "ncull transforms",
        "ncull LOD", "ncull billboards", "ncull animated", "ncull packets", "ncull box codes", "ncull sends", "ncull last group",
        "nenv begin", "nenv textures", "nenv meshes", "nenv items", "nenv record", "nenv side effects", "nchar build",
        "nchar helpers", "nchar record", "nchar put", "nanim head", "nanim load", "nanim math", "nanim anim", "nanim guest",
        "nanim euler", "nvis", "nanim original", "c2 objupd", "c2 bonepass", "c2 bonerec", "c2 npcai", "c2 3da670",
        "c2 animpass", "nchar textures", "nchar batches", "nchar rec palette", "nchar rec words", "nchar chunk check",
        "nchar send", "ncull i.head", "ncull i.node", "ncull i.inst", "ncull i.depth", "ncull i.list", "ncull i.backedge", "ncull i.last", "ncull i.snapchk", "ncull i.instchk", "kick", "kick ui", "kick defer", "kick shufhle", "kick upall", "kick orig", "nchar skin group", "nchar material", "nchar matrix tags", "nenv head", "nenv tdesc", "nenv morph", "nenv mhash", "nenv lit", "nenv mat", "nenv colour", "nenv lemit"};
    m = 0;
    for (int k = 1; k < EEP_NSUB; k++)
        if (nsub[k]) m += snprintf(b + m, sizeof b - m, "%s%s %d (%.2f)", m ? ", " : "", sn[k], nsub[k], nsub[k] * per);
    LOG("GSPROG f%lld EEPROF ft stages (samples, ms/frame): %s\n", w_from, m ? b : "none");
    m = 0;
    for (int k = 1; k < EEP_NSUB; k++)
        if (nsubg[k]) m += snprintf(b + m, sizeof b - m, "%s%s %d (%.2f)", m ? ", " : "", sn[k], nsubg[k], nsubg[k] * per);
    LOG("GSPROG f%lld EEPROF ft translated in stages (samples, ms/frame): %s\n", w_from, m ? b : "none");
    static uint8_t dn[FA];
    for (int pass = 0; pass < 2; pass++) {
        memset(dn, 0, sizeof dn);
        int top = pass ? 80 : (ff12_eep_top > 40 ? ff12_eep_top : 120);
        for (int k = 0; k < top; k++) {
            int bi = -1;
            for (uint32_t i = 0; i < FA; i++) {
                uint32_t v = pass ? fa[i].incl : fa[i].n;
                if (fa[i].key && !dn[i] && v && (bi < 0 || v > (pass ? fa[bi].incl : fa[bi].n))) bi = (int)i;
            }
            if (bi < 0) break;
            dn[bi] = 1;
            Fa *g = &fa[bi];
            if (pass) {
                LOG("GSPROG f%lld EEPROF ft incl %s%08x: %u %.2f\n", w_from, g->key & 0x80000000u ? "hook_" : "fn_",
                    (unsigned)(g->key & 0x7fffffffu), (unsigned)g->incl, g->incl * per);
                continue;
            }
            char pb[160];
            int q = 0;
            pb[0] = 0;
            for (int j = 0; j < 3; j++)
                if (g->par[j]) q += snprintf(pb + q, sizeof pb - q, " %s%08x:%u", g->par[j] & 0x80000000u ? "hook_" : "fn_",
                                            (unsigned)(g->par[j] & 0x7fffffffu), (unsigned)g->parn[j]);
            LOG("GSPROG f%lld EEPROF ft excl %s%08x: %u %.2f (in HLE / waits / stages below it %u %.2f); parents%s\n", w_from,
                g->key & 0x80000000u ? "hook_" : "fn_", (unsigned)(g->key & 0x7fffffffu), (unsigned)g->n, g->n * per,
                (unsigned)g->sys, g->sys * per, q ? pb : " -");
        }
    }
}

int ff12_eep_prod = -1;                             /* --eepprod N (hudc): the excl / incl lists for producer N only */
static void report(void)
{
    memset(agg, 0, AC * sizeof *agg);
    int nz[8] = {0}, nw[4] = {0}, nintr = 0, nloop = 0, nbyra = 0, nunk = 0, ndepth = 0, nin[NIN] = {0}, nin_g[NIN] = {0};
    int rootn[NROOT], rooti[NROOT], tidn[17] = {0};
    memset(rootn, 0, sizeof rootn); memset(rooti, 0, sizeof rooti);
    for (int i = 0; i < nsmp; i++) {
        Smp *s = &smp[i];
        uint32_t ch[EEP_CH];
        int nc = 0;
        for (int k = 1; k < EEP_CH; k++) {         /* the callers' functions, innermost first, distinct */
            if (!s->a[k]) continue;
            uint32_t f = fn_of(s->a[k] - 8u);
            if (!f || lookup(s->a[k])) continue;       /* (a function's start: a code pointer, not a return address) */
            int dup = 0;
            for (int j = 0; j < nc; j++) dup |= ch[j] == f;
            if (!dup) ch[nc++] = f;
        }
        ndepth += nc;
        uint32_t key, own = 0;
        nz[s->zone]++;
        if (s->wait) nw[s->wait & 3]++;
        nintr += s->intr;
        tidn[s->tid < 16 ? s->tid : 16]++;
        if (s->a[0]) own = fn_of(s->a[0]);
        /* the guest position first (a game thread switch inside an HLE zone runs game code "inside" it): the loop now,
           else r31's / the stack's innermost function; a wait / zone by its name only with no guest position at all */
        int in = inside_of(s);
        nin[in]++;
        if (own) { key = own; nloop++; }
        else if (nc) { key = ch[0]; nbyra++; }
        else if (s->wait) key = s->wait == EEP_W_PRESENT ? K_W_PRESENT : s->wait == EEP_W_RING1 ? K_W_RING1 : K_W_STORE;
        else if (s->zone && s->zone != 2)
            key = s->zone == 1 ? K_SYSCALL : s->zone == 3 ? K_PACE : s->zone == 4 ? K_RPC : s->zone == 5 ? K_DISC : K_DMA;
        else { key = K_UNKNOWN; nunk++; }
        if (key >= K_NAMES) nin_g[in]++;
        s->key = key;
        if (ff12_eep_prod >= 0 && s->prod != ff12_eep_prod) continue;   /* (--eepprod N: one producer's samples) */
        Agg *g = agg_of(key);
        if (!g) continue;
        g->n++;
        g->in[in]++;
        if (key >= K_NAMES && !own) g->nra++;
        uint32_t c1 = 0;                           /* its caller: the chain's first other function */
        for (int j = 0; j < nc && !c1; j++) if (ch[j] != key) c1 = ch[j];
        if (c1) {
            int j = 0;
            while (j < 4 && g->cal[j] && g->cal[j] != c1) j++;
            if (j < 4) { g->cal[j] = c1; g->caln[j]++; }
        }
        /* inclusive: the sample's function and its chain (guest functions only: a wait / HLE sample's chain is its
           guest callers, counted too) */
        g->incl++;
        int rdone = key < K_NAMES;                 /* (innermost roots: samples with a guest position) */
        for (int r = 0; r < NROOT; r++) if (key == ROOTS[r]) { rootn[r]++; rooti[r]++; rdone = 1; }
        for (int j = 0; j < nc; j++) {
            if (ch[j] == key) continue;
            Agg *h = agg_of(ch[j]);
            if (h) h->incl++;
            for (int r = 0; r < NROOT; r++)
                if (ch[j] == ROOTS[r]) { rooti[r]++; if (!rdone) { rootn[r]++; rdone = 1; } }
        }
    }
    double wall = (w_t1 - w_t0) / 1000.0, pres = w_presents ? (double)w_presents : 1.0;
    double per = nsmp ? wall / pres / nsmp : 0.0;  /* ms per presented frame per sample */
    int nwait = nw[1] + nw[2] + nw[3];
    LOG("GSPROG f%lld EEPROF: %d samples at %d Hz over %.1f ms, presents %llu; waits %d (a present slot %d, ring 1 room %d, "
        "a store %d), hle %d (syscall %d, idle pace %d, SIF RPC %d, disc %d, DMA model %d), interrupt handlers %d; guest "
        "code by the loop now %d, by r31 (no back-edge within %u us) %d, no address %d; chain depth %.1f; sampler %.1f us per "
        "tick (%.2f ms, %.2f%% of CPU 1), ticks %llu, gap max %u us, dropped %d\n", w_from, nsmp, ff12_eep_hz, wall,
        (unsigned long long)w_presents, nwait, nw[1], nw[2], nw[3], nz[1] + nz[3] + nz[4] + nz[5] + nz[6], nz[1], nz[3],
        nz[4], nz[5], nz[6], nintr, nloop, POLL_US, nbyra, nunk, nsmp ? (double)ndepth / nsmp : 0.0,
        w_ticks ? (double)w_busy_us / w_ticks : 0.0, w_busy_us / 1000.0, wall > 0 ? w_busy_us / 10.0 / wall : 0.0,
        (unsigned long long)w_ticks, (unsigned)w_maxgap, ndrop);
    {   /* the "inside" column: all samples, and those with a guest position (counted to a guest function above) */
        char ib[640];
        int m = 0;
        for (int k = 0; k < NIN && m < (int)sizeof ib - 64; k++)
            m += snprintf(ib + m, sizeof ib - m, "%s%s %d (%.2f ms/frame, by guest function %d)", k ? ", " : "", in_name[k],
                          nin[k], nin[k] * per, nin_g[k]);
        LOG("GSPROG f%lld EEPROF inside: %s\n", w_from, ib);
    }
    {   /* the vblank event's work (the core's zones around it) */
        int ni = 0, ns = 0, nf = 0, np = 0;
        for (int i = 0; i < nsmp; i++) {
            ni += smp[i].zraw == PZ_iopvb; ns += smp[i].zraw == PZ_iopspu; nf += smp[i].zraw == PZ_frameev; np += smp[i].zraw == PZ_platfr;
        }
        LOG("GSPROG f%lld EEPROF vblank work: IOP runtime %d (%.2f ms/frame), its SPU2 output %d (%.2f ms/frame), frame event %d (%.2f ms/frame), "
            "platform frame %d (%.2f ms/frame)\n", w_from, ni, ni * per, ns, ns * per, nf, nf * per, np, np * per);
    }
    {   /* the syscall zone's samples by syscall number (v1 at the sample; the top 6) */
        int num[6] = {0}, cnt[6] = {0};
        for (int i = 0; i < nsmp; i++) {
            if (smp[i].zone != 1) continue;
            int v = smp[i].sysno, k = 0;
            while (k < 6 && cnt[k] && num[k] != v) k++;
            if (k < 6) { num[k] = v; cnt[k]++; }
        }
        char yb[300];
        int m = 0;
        for (int k = 0; k < 6 && cnt[k]; k++)
            m += snprintf(yb + m, sizeof yb - m, "%s%d: %d (%.2f ms/frame)", k ? ", " : "", num[k], cnt[k], cnt[k] * per);
        if (m) LOG("GSPROG f%lld EEPROF syscalls: %s\n", w_from, yb);
    }
    {   /* the DMA model's samples by the pack's stage (ff12_eep_sub) */
        static const char *sn[EEP_NSUB] = {"core", "VIF0", "VU0 micro", "VU0 image check", "ring put", "cenv",
                                            "chunk note", "transfer here", "REF cache", "ring copy", "ring wait / wake",
                                            "set-up", "items", "transforms", "LOD", "billboards", "animated", "packets",
                                            "box codes", "sends", "last group", "begin", "textures", "meshes", "items", "record", "side effects",
                                            "nchar build", "nchar helpers", "nchar record", "nchar put",
                                            "nanim head", "nanim load", "nanim math", "nanim anim",
                                            "nanim guest", "nanim euler", "nvis", "nanim original", "c2 objupd 259998", "c2 bonepass 1b0f48", "c2 bonerec 1af1a8", "c2 npcai 1f9ff0", "c2 3da670", "c2 animpass 2633d0", "nchar textures", "nchar batches", "nchar rec palette", "nchar rec words", "nchar chunk check", "nchar send", "ncull i.head", "ncull i.node", "ncull i.inst", "ncull i.depth", "ncull i.list", "ncull i.backedge", "ncull i.last", "ncull i.snapchk", "ncull i.instchk", "kick", "kick ui", "kick defer", "kick shufhle", "kick upall", "kick orig", "nchar skin group", "nchar material", "nchar matrix tags", "nenv head", "nenv tdesc", "nenv morph", "nenv mhash", "nenv lit", "nenv mat", "nenv colour", "nenv lemit"};
        int ns[EEP_NSUB] = {0}, nn[EEP_NSUB] = {0}, no[EEP_NSUB] = {0};
        for (int i = 0; i < nsmp; i++) {
            if (smp[i].zone == 6 && smp[i].sub < EEP_S_NC_SETUP) ns[smp[i].sub]++;
            else if (smp[i].sub && smp[i].sub < EEP_S_NC_SETUP) no[smp[i].sub]++;   /* (crowd2: the DMA-model parts used outside it, e.g. --nchar's record takes the REF cache) */
            if (smp[i].sub >= EEP_S_NC_SETUP) nn[smp[i].sub]++;   /* (--ncull's parts: in any zone) */
        }
        char sb[3600];
        int m = 0;
        for (int k = 0; k < EEP_S_NC_SETUP; k++)
            m += snprintf(sb + m, sizeof sb - m, "%s%s %d (%.2f ms/frame)", k ? ", " : "", sn[k], ns[k], ns[k] * per);
        LOG("GSPROG f%lld EEPROF dma: %s\n", w_from, sb);
        m = 0;
        for (int k = 1; k < EEP_S_NC_SETUP; k++)
            m += snprintf(sb + m, sizeof sb - m, "%s%s %d (%.2f ms/frame)", k > 1 ? ", " : "", sn[k], no[k], no[k] * per);
        LOG("GSPROG f%lld EEPROF dma parts outside the DMA model: %s\n", w_from, sb);
        m = 0;
        for (int k = EEP_S_NC_SETUP; k < EEP_S_NE_BEGIN; k++)
            m += snprintf(sb + m, sizeof sb - m, "%s%s %d (%.2f ms/frame)", k > EEP_S_NC_SETUP ? ", " : "", sn[k], nn[k],
                          nn[k] * per);
        LOG("GSPROG f%lld EEPROF ncull: %s\n", w_from, sb);
        m = 0;
        for (int k = EEP_S_NE_BEGIN; k < EEP_NSUB; k++)
            m += snprintf(sb + m, sizeof sb - m, "%s%s %d (%.2f ms/frame)", k > EEP_S_NE_BEGIN ? ", " : "", sn[k], nn[k],
                          nn[k] * per);
        LOG("GSPROG f%lld EEPROF nenv: %s\n", w_from, sb);
        {   /* (lane NENVLOOP) the env item loop's stages on their own line (the line above passes LOG's 2 KB) */
            static const int ks[] = {EEP_S_NE_BEGIN, EEP_S_NE_HEAD, EEP_S_NE_TDESC, EEP_S_NE_TEX, EEP_S_NE_MESH, EEP_S_NE_MHASH,
                                     EEP_S_NE_MORPH, EEP_S_NE_LIT, EEP_S_NE_MAT, EEP_S_NE_ITEM, EEP_S_NE_COL, EEP_S_NE_LEMIT,
                                     EEP_S_NE_EMIT, EEP_S_NE_SIDE};
            m = 0;
            for (unsigned k = 0; k < sizeof ks / sizeof ks[0]; k++)
                m += snprintf(sb + m, sizeof sb - m, "%s%s %d (%.3f)", k ? ", " : "", sn[ks[k]], nn[ks[k]], nn[ks[k]] * per);
            LOG("GSPROG f%lld EEPROF nenvloop (samples, ms/frame): %s\n", w_from, sb);
        }
        {   /* (census2) the samples by producer (inclusive: the hooked builder's whole call, waits included) and of
               those, the ones waiting (a present slot / ring 1 room / a store) */
            int np[PR_N] = {0}, nw[PR_N] = {0};
            for (int i = 0; i < nsmp; i++) if (smp[i].prod < PR_N) { np[smp[i].prod]++; nw[smp[i].prod] += smp[i].wait != 0; }
            m = 0;
            for (unsigned k = 0; k < PR_N; k++)
                m += snprintf(sb + m, sizeof sb - m, "%s%s %d (%.2f ms/frame, waits %.2f)", k ? ", " : "", ff12_prod_name(k),
                              np[k], np[k] * per, nw[k] * per);
            LOG("GSPROG f%lld EEPROF producers: %s\n", w_from, sb);
            /* (raba) each producer's samples by the pack's stage (sub zone; sub 0 by zone: guest code / hle / DMA
               core): the top 8 a producer */
            static int px[PR_N][EEP_NSUB + 8];
            memset(px, 0, sizeof px);
            for (int i = 0; i < nsmp; i++) {
                if (smp[i].prod >= PR_N) continue;
                int k = smp[i].sub ? smp[i].sub : EEP_NSUB + (smp[i].zone < 7 ? smp[i].zone : 7);
                px[smp[i].prod][k]++;
            }
            static const char *zn[8] = {"guest", "syscall", "intr", "pace", "rpc", "disc", "dma core", "?"};
            for (unsigned p = 0; p < PR_N; p++) {
                if (np[p] * per < 0.3) continue;
                m = 0;
                static uint8_t dn[EEP_NSUB + 8];
                memset(dn, 0, sizeof dn);
                for (int t = 0; t < 14; t++) {
                    int b = -1;
                    for (int k = 0; k < EEP_NSUB + 8; k++) if (!dn[k] && px[p][k] && (b < 0 || px[p][k] > px[p][b])) b = k;
                    if (b < 0) break;
                    dn[b] = 1;
                    m += snprintf(sb + m, sizeof sb - m, "%s%s %.2f", t ? ", " : "", b >= EEP_NSUB ? zn[b - EEP_NSUB] : sn[b],
                                  px[p][b] * per);
                }
                LOG("GSPROG f%lld EEPROF producer %s by stage (ms/frame): %s\n", w_from, ff12_prod_name(p), sb);
            }
        }
    }
    if (&hle_ft_sp) { ft_report(per); goto threads; }   /* (gthread: the --fntag report replaces the lists below) */
    static uint8_t done[AC];
    for (int pass = 0; pass < 2; pass++) {         /* 0: own samples, 1: inclusive */
        memset(done, 0, sizeof done);
        uint32_t shown = 0;
        for (int k = 0; k < (pass ? 40 : ff12_eep_top); k++) {
            int b = -1;
            for (uint32_t i = 0; i < AC; i++) {
                uint32_t v = pass ? agg[i].incl : agg[i].n;
                if (agg[i].key && !done[i] && v && (b < 0 || v > (pass ? agg[b].incl : agg[b].n))) b = (int)i;
            }
            if (b < 0) break;
            done[b] = 1;
            Agg *g = &agg[b];
            char nm[40], cl[256];
            name_of(g->key, nm, sizeof nm);
            if (pass) {
                LOG("GSPROG f%lld EEPROF incl %s: %u (%.1f%%) %.2f ms/frame\n", w_from, nm, (unsigned)g->incl,
                    100.0 * g->incl / (nsmp ? nsmp : 1), g->incl * per);
                continue;
            }
            shown += g->n;
            int m = 0;
            cl[0] = 0;
            for (int j = 0; j < 2; j++) {          /* the top 2 callers */
                int bj = -1;
                for (int q = 0; q < 4; q++) if (g->cal[q] && (bj < 0 || g->caln[q] > g->caln[bj])) bj = q;
                if (bj < 0) break;
                m += snprintf(cl + m, sizeof cl - m, "%sfn_%08x %u%%", j ? ", " : "; callers ", (unsigned)g->cal[bj],
                              100u * g->caln[bj] / g->n);
                g->caln[bj] = 0;
                g->cal[bj] = 0;
                if (m >= (int)sizeof cl) break;
            }
            for (int j = 0; j < 3 && m < (int)sizeof cl - 48; j++) {   /* the top 3 "inside" (not none) */
                int bj = 0;
                for (int q = 1; q < NIN; q++) if (g->in[q] && g->in[q] > (bj ? g->in[bj] : 0u)) bj = q;
                if (!bj) break;
                m += snprintf(cl + m, sizeof cl - m, "%s%s %u%%", j ? ", " : "; inside ", in_name[bj],
                              100u * g->in[bj] / g->n);
                g->in[bj] = 0;
            }
            LOG("GSPROG f%lld EEPROF excl %s: %u (%.1f%%) %.2f ms/frame, by r31 %u%%%s\n", w_from, nm, (unsigned)g->n,
                100.0 * g->n / (nsmp ? nsmp : 1), g->n * per, g->n ? 100u * g->nra / g->n : 0u, cl);
        }
        if (!pass && (int)shown < nsmp)
            LOG("GSPROG f%lld EEPROF excl (rest): %u (%.1f%%) %.2f ms/frame\n", w_from, (unsigned)(nsmp - shown),
                100.0 * (nsmp - shown) / nsmp, (nsmp - shown) * per);
    }
    if (ff12_eep_guest > 0) {                      /* (bazaar) --eeprofguest N: plain guest code (no HLE zone, no wait)
                                                      by the pack's stage: sub 0 (producer "other" apart), the c2
                                                      wrappers; the top N functions of each (own samples) */
        static const struct { int sub, prod; const char *nm; } G[] = {
            {0, PR_NONE, "guest (other)"}, {0, -1, "guest (a producer)"}, {EEP_S_C2_REC, -1, "c2 bonerec"},
            {EEP_S_C2_AI, -1, "c2 npcai"}, {EEP_S_C2_OBJ, -1, "c2 objupd"}, {EEP_S_C2_APASS, -1, "c2 animpass"},
            {EEP_S_NA_GUEST, -1, "nanim guest"}, {EEP_S_NCH_HELP, -1, "nchar helpers"}};
        static uint32_t gk[2048], gn[2048];
        for (unsigned g = 0; g < sizeof G / sizeof G[0]; g++) {
            memset(gk, 0, sizeof gk); memset(gn, 0, sizeof gn);
            int tot = 0, noloop = 0;
            for (int i = 0; i < nsmp; i++) {
                Smp *s = &smp[i];
                if (s->zone || s->wait || s->sub != G[g].sub) continue;
                if (G[g].sub == 0 && ((G[g].prod == PR_NONE) != (s->prod == PR_NONE))) continue;
                tot++;
                if (!s->a[0]) { noloop++; continue; }     /* (v4: r31 is a C local, so only the loop now is reliable) */
                uint32_t key = ff12_eep_guest_loops ? s->a[0] : s->key;
                uint32_t h = (key * 2654435761u) >> 21;
                for (int q = 0; q < 2048; q++, h = (h + 1) & 2047u)
                    if (gk[h] == key || !gk[h]) { gk[h] = key; gn[h]++; break; }
            }
            LOG("GSPROG f%lld EEPROF guest %s: %d (%.2f ms/frame), no loop now %d (%.2f ms/frame)\n", w_from, G[g].nm, tot,
                tot * per, noloop, noloop * per);
            for (int k = 0; k < ff12_eep_guest; k++) {
                int b = -1;
                for (int q = 0; q < 2048; q++) if (gn[q] && (b < 0 || gn[q] > gn[b])) b = q;
                if (b < 0 || gn[b] * per < 0.02) break;
                char nm[40];
                if (ff12_eep_guest_loops) snprintf(nm, sizeof nm, "loop %08x fn_%08x", (unsigned)gk[b], (unsigned)fn_of(gk[b]));
                else name_of(gk[b], nm, sizeof nm);
                LOG("GSPROG f%lld EEPROF guest %s %s: %u (%.2f ms/frame)\n", w_from, G[g].nm, nm, (unsigned)gn[b], gn[b] * per);
                gn[b] = 0;
            }
        }
    }
    if (ff12_eep_loops > 0) {                      /* --eeprofloops N: the loop now (a back-edge's position), top N */
        static uint32_t lk[4096], ln[4096];
        memset(lk, 0, sizeof lk); memset(ln, 0, sizeof ln);
        for (int i = 0; i < nsmp; i++) {
            uint32_t a = smp[i].a[0];
            if (!a) continue;
            uint32_t h = (a * 2654435761u) >> 20;
            for (int q = 0; q < 4096; q++, h = (h + 1) & 4095u)
                if (lk[h] == a || !lk[h]) { lk[h] = a; ln[h]++; break; }
        }
        for (int k = 0; k < ff12_eep_loops; k++) {
            int b = -1;
            for (int q = 0; q < 4096; q++) if (ln[q] && (b < 0 || ln[q] > ln[b])) b = q;
            if (b < 0) break;
            LOG("GSPROG f%lld EEPROF loop %08x (fn_%08x): %u (%.2f ms/frame)\n", w_from, (unsigned)lk[b],
                (unsigned)fn_of(lk[b]), (unsigned)ln[b], ln[b] * per);
            ln[b] = 0;
        }
    }
    for (int r = 0; r < NROOT; r++)
        LOG("GSPROG f%lld EEPROF root fn_%08x: innermost %d (%.2f ms/frame), inclusive %d (%.2f ms/frame)\n", w_from,
            (unsigned)ROOTS[r], rootn[r], rootn[r] * per, rooti[r], rooti[r] * per);
threads:;
    char tb[256];
    int m = 0;
    for (int k = 0; k < 17 && m < (int)sizeof tb - 24; k++)
        if (tidn[k]) m += snprintf(tb + m, sizeof tb - m, " %s%d %d", k < 16 ? "t" : "t>=", k < 16 ? k : 16, tidn[k]);
    LOG("GSPROG f%lld EEPROF threads:%s\n", w_from, m ? tb : " none");
    {
        double ww = (double)(w_wall[1] - w_wall[0]);
        if (ww > 0)
            LOG("GSPROG f%lld EEPROF cpu: the window's thread (the GS thread: it opens / closes the window) ran %.1f %% of it (%.2f ms a present not running); core idle "
                "0/1/2/3 %.1f / %.1f / %.1f / %.1f %%\n", w_from, 100.0 * (w_run[1] - w_run[0]) / ww,
                (ww - (double)(w_run[1] - w_run[0])) / 1000.0 / pres, 100.0 * (w_idle[1][0] - w_idle[0][0]) / ww,
                100.0 * (w_idle[1][1] - w_idle[0][1]) / ww, 100.0 * (w_idle[1][2] - w_idle[0][2]) / ww,
                100.0 * (w_idle[1][3] - w_idle[0][3]) / ww);
        char tb2[400];
        int m2 = 0;
        double sum = 0;
        for (int i = 0; &hle_vita_thr_n && i < hle_vita_thr_n && i < 16 && m2 < (int)sizeof tb2 - 40; i++) {
            double pc = 100.0 * (double)(w_trun[1][i] - w_trun[0][i]) / ww;
            sum += pc;
            m2 += snprintf(tb2 + m2, sizeof tb2 - (size_t)m2, " %s %.1f", hle_vita_thr_name[i], pc);
        }
        double busy = 0;
        for (int c4 = 0; c4 < 3; c4++) busy += 100.0 - 100.0 * (double)(w_idle[1][c4] - w_idle[0][c4]) / ww;
        LOG("GSPROG f%lld EEPROF cpu threads (%% of one core):%s; sum %.1f, cores 0-2 busy %.1f (the rest: other threads, the kernel)\n",
            w_from, m2 ? tb2 : " none", sum, busy);
    }
}

/* ------------------------------------------------------------------ the thread */
static int eep_main(SceSize args, void *argp)
{
    (void)args; (void)argp;
    uint32_t period = (uint32_t)(1000000 / (ff12_eep_hz > 0 ? ff12_eep_hz : 1000));
    if (period < 200) period = 200;
    for (;;) {
        int s = st;
        if (s == 0) { sceKernelDelayThread(2000); continue; }
        if (s == 2) {
            w_t1 = sceKernelGetProcessTimeWide();
            report();
            __sync_synchronize();
            st = 0;
            continue;
        }
        SceUInt64 a = sceKernelGetProcessTimeWide();
        if (!w_t0) w_t0 = a;
        else if ((uint32_t)(a - w_last) > w_maxgap) w_maxgap = (uint32_t)(a - w_last);
        w_last = (uint32_t)a;
        take();
        SceUInt64 b = sceKernelGetProcessTimeWide();
        w_busy_us += b - a;
        w_ticks++;
        uint32_t used = (uint32_t)(b - a);
        sceKernelDelayThread(used < period - 50 ? period - used : 50);
    }
    return 0;
}

void ff12_eep_open(long long from)
{
    if (ff12_eep_hz <= 0) return;
    if (!smp) {
        smp = (Smp *)malloc(sizeof(Smp) * EEP_MAX);
        hc_key = calloc(HC, 4), hc_val = calloc(HC, 4), agg = calloc(AC, sizeof *agg);
        if (!smp || !hc_key || !hc_val || !agg) { LOG("--eeprof: no memory for %u samples\n", (unsigned)EEP_MAX); ff12_eep_hz = 0; return; }
        th = sceKernelCreateThread("ff12_eeprof", eep_main, 0x40, 0x10000, 0, SCE_KERNEL_CPU_MASK_USER_1, NULL);
        { extern void hle_vita_thr_note(const char *, SceUID) __attribute__((weak)); if (hle_vita_thr_note) hle_vita_thr_note("eeprof", th); }
        if (th < 0 || sceKernelStartThread(th, 0, NULL) < 0) {
            LOG("--eeprof: no sampler thread (%08x)\n", (unsigned)th);
            ff12_eep_hz = 0;
            return;
        }
        LOG("--eeprof %d: sampler thread on CPU 1, %u samples per window at most\n", ff12_eep_hz, (unsigned)EEP_MAX);
    }
    if (st != 0) { LOG("GSPROG f%lld EEPROF: the last window's report not done: not sampled\n", from); return; }
    w_from = from;
    cpu_mark(0);
    nsmp = ndrop = 0;
    w_t0 = w_t1 = w_busy_us = w_ticks = 0;
    w_maxgap = w_last = 0;
    __sync_synchronize();
    st = 1;
}

void ff12_eep_close(uint64_t presents)
{
    if (ff12_eep_hz <= 0 || st != 1) return;
    w_presents = presents;
    cpu_mark(1);
    __sync_synchronize();
    st = 2;
}
