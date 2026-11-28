/* ff12_gsp.c - debug: --gsprog / --gspskip (ff12_gsp.h): the GS side's work over frame windows by its source */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "ff12_gsp.h"
#include "ff12_prod.h"
#include "ff12_eep.h"
#ifdef HLE_VITA
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#endif

int ff12_gspbe;                                    /* --gspbe (ff12_gsp.h) */
int ff12_gsp_on, ff12_gsp_act, ff12_gsp_skipany, ff12_gsp_gpuprof, ff12_gsp_split;
uint16_t ff12_gsp_src, ff12_gsp_last, ff12_gsp_tag = GSP_OUT, ff12_gsp_dtag = 0xFFFFu;
uint64_t ff12_gsp_nsplit;
int ff12_gsp_cls;                                  /* --gspcls (ff12_gsp.h) */
static uint16_t cls_cur = GSP_CLASS + 7;          /* (the last draw's class; 7: none yet) */
int ff12_eep_hz;                                   /* --eeprof N (ff12_eep.h) */
int ff12_eep_loops = 0;                         /* --eeprofloops N (ff12_eep.h) */
int ff12_eep_guest = 0;                        /* --eeprofguest N (ff12_eep.h) */
int ff12_eep_guest_loops = 0;                  /* --eeprofguestloops 1 (ff12_eep.h) */
int ff12_eep_top = 40;                           /* --eeproftop N (ff12_eep.h) */
int ff12_eep_lite;                                 /* --eeproflite 1 (ff12_eep.h) */
volatile uint8_t ff12_eep_wait;
volatile uint8_t ff12_eep_sub;
#ifdef HLE_VITA
int ff12_gfxq_split(uint64_t v[8]);                /* ff12_gfxq.c: the threads' cumulative times (us) */
void be_gpu_split(uint64_t v[2]);                  /* ff12_gpu_gxm.c: GPU busy, the GS thread's GPU waits (us) */
#endif

static inline uint64_t now_ns(void)
{
#ifdef HLE_VITA
    return (uint64_t)sceKernelGetProcessTimeWide() * 1000u;
#else
    extern int ff12_gz_ic;                         /* host FF12_GZ_IC=1: the GS thread's instructions, not time */
    if (ff12_gz_ic) { uint64_t ff12_gz_ic_now(void); return ff12_gz_ic_now(); }
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
#endif
}

/* ------------------------------------------------------------------ options */
#define WMAX 16
static struct { long long from, n; } win[WMAX];
static int nwin, wcur;
#define SKMAX 16
static struct { uint64_t img; uint32_t addr; } sk[SKMAX];
static int nsk, sk_direct, sk_path3, sk_ntbp;
int ff12_gsp_skimg;                                /* --gspskip I[:<KB>] (MN0 bound; debug): host -> local transfers
                                                      (PATH2 / PATH3) of >= that many KB (default 64) go nowhere */
static uint32_t sk_tbp[SKMAX][2];
static uint8_t skip_slot[GSP_SLOTS];

int ff12_gsp_parse(const char *s)
{
    nwin = 0;
    while (s && *s && nwin < WMAX) {
        char *e;
        long long a = strtoll(s, &e, 10), b = 600;
        if (e == s) return 0;
        if (*e == ':') { s = e + 1; b = strtoll(s, &e, 10); if (e == s) return 0; }
        win[nwin].from = a;
        win[nwin++].n = b > 0 ? b : 1;
        if (*e && *e != ',') return 0;
        s = *e == ',' ? e + 1 : e;
    }
    for (int i = 0; i < nwin; i++)                 /* in order */
        for (int j = i + 1; j < nwin; j++)
            if (win[j].from < win[i].from) { long long f = win[i].from, n = win[i].n; win[i] = win[j]; win[j].from = f; win[j].n = n; }
    if (nwin) ff12_gsp_on = 1;
    return nwin > 0;
}

int ff12_gsp_parse_skip(const char *s)
{
    nsk = sk_direct = sk_path3 = sk_ntbp = 0;
    while (s && *s) {
        unsigned long long h;
        unsigned a, b;
        if (s[0] == 'D' && (s[1] == ',' || !s[1])) sk_direct = 1;
        else if (s[0] == 'I' && (s[1] == ',' || s[1] == ':' || !s[1])) ff12_gsp_skimg = s[1] == ':' ? atoi(s + 2) : 64;
        else if (s[0] == 'P' && s[1] == '3' && (s[2] == ',' || !s[2])) sk_path3 = 1;
        else if (!strncmp(s, "tbp:", 4) && sscanf(s + 4, "%x-%x", &a, &b) == 2 && sk_ntbp < SKMAX) {
            sk_tbp[sk_ntbp][0] = a; sk_tbp[sk_ntbp++][1] = b;
        } else if (sscanf(s, "%llx@%x", &h, &a) == 2 && nsk < SKMAX) { sk[nsk].img = h; sk[nsk++].addr = a; }
        else return 0;
        s = strchr(s, ',');
        if (s) s++;
    }
    if (nsk || sk_direct || sk_path3 || sk_ntbp || ff12_gsp_skimg) ff12_gsp_on = 1;
    ff12_gsp_skipany = sk_direct || sk_path3 || sk_ntbp;   /* (programs: once their slot is made) */
    return ff12_gsp_on;
}

void ff12_gsp_init(void)
{
    static int done;
    if (done) return;
    { const char *e = getenv("FF12_GSPBE"); if (e) ff12_gspbe = atoi(e); }   /* (host; Vita: --gspbe) */
    done = 1;
    const char *e = getenv("FF12_GSPROG");
    if (e && !nwin && !ff12_gsp_parse(e)) LOG("FF12_GSPROG %s: not understood (<from>:<frames>[,...])\n", e);
    e = getenv("FF12_GSPSKIP");
    if (e && !nsk && !ff12_gsp_parse_skip(e)) LOG("FF12_GSPSKIP %s: not understood\n", e);
    if (ff12_gsp_on)
        LOG("GSPROG: %d windows; draws skipped: %d programs%s%s, %d texture ranges; IMAGE transfers >= %d KB dropped "
            "(0: none) (--gsprog / --gspskip; debug)\n", nwin,
            nsk, sk_direct ? ", DIRECT draws" : "", sk_path3 ? ", PATH3 draws" : "", sk_ntbp, ff12_gsp_skimg);
}

/* ------------------------------------------------------------------ programs (the VIF1 side) */
static struct { uint64_t img; uint32_t addr; uint8_t nat, prod; } prog[GSP_SLOTS];   /* (census2: by producer too) */
static int nprog = 1;                              /* (slot 0: none) */
static uint16_t ptab[8192];                        /* (img, addr) -> slot */

uint16_t ff12_gsp_prog(uint64_t img, uint32_t addr)
{
    const unsigned pr = FF12_PROD_V;
    unsigned h = (unsigned)((img ^ (img >> 29) ^ (addr + 0x10000u * pr) * 0x9E3779B1u) & 8191);
    for (int j = 0; j < 8192; j++, h = (h + 1) & 8191) {
        uint16_t s = ptab[h];
        if (!s) {
            if (nprog >= (int)GSP_SLOTS - 1) return GSP_SLOTS - 1;   /* (table full: the last slot for the rest) */
            s = (uint16_t)nprog++;
            prog[s].img = img; prog[s].addr = addr; prog[s].prod = (uint8_t)pr;
            for (int k = 0; k < nsk; k++)
                if (sk[k].img == img && sk[k].addr == addr) {
                    skip_slot[s] = 1;
                    ff12_gsp_skipany = 1;
                    LOG("GSPROG: draws of %016llx@%x skipped (slot %u)\n", (unsigned long long)img, addr, s);
                }
            ptab[h] = s;
            return s;
        }
        if (prog[s].img == img && prog[s].addr == addr && prog[s].prod == pr) return s;
    }
    return GSP_SLOTS - 1;
}
void ff12_gsp_prog_native(uint16_t slot) { if (slot < GSP_SLOTS) prog[slot].nat = 1; }
uint32_t ff12_gsp_slot_addr(uint16_t slot) { return slot && slot < nprog ? prog[slot].addr : 0; }

/* a DIRECT / PATH3 transfer draws when one of its GIF tags is PACKED with PRE or packs a vertex / PRIM register, or an
   A+D one (its first loop) writes PRIM or a vertex register (its tags read from the transfer's start) */
static int gif_draws(const uint8_t *d, uint32_t nq)
{
    for (uint32_t n = 0, guard = 0; n < nq && guard < 64; guard++) {
        uint64_t g, regs;
        memcpy(&g, d + 16 * (size_t)n, 8);
        memcpy(&regs, d + 16 * (size_t)n + 8, 8);
        uint32_t nloop = (uint32_t)(g & 0x7FFF), pre = (uint32_t)(g >> 46) & 1, flg = (uint32_t)(g >> 58) & 3;
        uint32_t nreg = (uint32_t)(g >> 60) & 15, nr = nreg ? nreg : 16;
        if (flg == 0 && nloop) {
            if (pre) return 1;
            for (uint32_t r = 0; r < nr; r++) {
                uint32_t id = (uint32_t)(regs >> (4 * r)) & 15;
                if (id == 0 || id == 4 || id == 5) return 1;   /* PRIM, XYZF2, XYZ2 */
                if (id == 14 && n + 1 + r < nq) {  /* A+D: its address */
                    uint32_t a = d[16 * (size_t)(n + 1 + r) + 8];
                    if (a == 0x00 || a == 0x04 || a == 0x05) return 1;
                }
            }
        }
        n += 1 + (flg == 0 ? nloop * nr : flg == 1 ? (nloop * nr + 1) / 2 : nloop);
    }
    return 0;
}

/* the class of a transfer that does not draw: the GIF stream walked with each path's tag state kept across transfers
   (a transfer may begin inside the previous one's data), as the B2 shadow reads it (ff12_b2.c reg / qword) */
static struct { uint32_t rem, flg, nr, ri; uint64_t regs; } gwt[4];
enum { GC_REGS, GC_IMAGE, GC_OTHER, GC_DRAWS, GC_N };
static const uint16_t gc_bits[GC_N] = {0, GSP_IMAGE, GSP_OTHER, GSP_DRAWS};
enum { GF_UP = 1, GF_CLUT = 2, GF_REGL = 4, GF_COPY = 8, GF_VTX = 16, GF_ODD = 30 };   /* (other: the causes) */
/* the VIF1 side's counts while a window is open (reset when one opens: a debug count, not synchronised) */
static uint64_t gc_pk[GC_N], gc_qw[GC_N], gc_up, gc_cont, gc_why[4], gc_moved, gc_moved_qw;   /* gc_why: other packets by cause (CLUT, REGLIST, copy, vertex) */
static unsigned gw_reg(uint32_t a, uint64_t v)    /* a register write: the B2 shadow's barriers */
{
    switch (a) {
    case 0x00: case 0x04: case 0x05: case 0x0c: case 0x0d: return GF_VTX;    /* PRIM / vertex past a first loop */
    case 0x53: return (v & 3) == 0 ? GF_UP : GF_COPY;   /* TRXDIR: host->local, or a GS copy / read-back */
    case 0x54: return GF_UP;                       /* HWREG */
    case 0x06: case 0x07: case 0x16: case 0x17: return (v >> 61) & 7 ? GF_CLUT : 0;   /* TEX0 / TEX2 loading a CLUT */
    default: return 0;
    }
}
static unsigned gif_walk(int path, const uint8_t *d, uint32_t nq, uint32_t *nup)
{
    unsigned f = 0;
    for (uint32_t i = 0; i < nq;) {
        uint32_t *rem = &gwt[path].rem;
        if (!*rem) {                               /* a GIF tag */
            uint64_t g;
            memcpy(&g, d + 16 * (size_t)i, 8);
            memcpy(&gwt[path].regs, d + 16 * (size_t)i + 8, 8);
            uint32_t nloop = (uint32_t)(g & 0x7FFF), flg = (uint32_t)(g >> 58) & 3, nreg = (uint32_t)(g >> 60) & 15;
            uint32_t nr = nreg ? nreg : 16;
            gwt[path].flg = flg; gwt[path].nr = nr; gwt[path].ri = 0;
            *rem = flg == 0 ? nloop * nr : flg == 1 ? (nloop * nr + 1) / 2 : nloop;
            if (nloop && flg >= 2) { f |= GF_UP; ++*nup; }
            if (nloop && flg == 1) f |= GF_REGL;   /* REGLIST */
            i++;
            continue;
        }
        if (gwt[path].flg) {                        /* IMAGE / REGLIST data */
            uint32_t m = nq - i < *rem ? nq - i : *rem;
            f |= gwt[path].flg >= 2 ? GF_UP : GF_REGL;
            *rem -= m;
            i += m;
            continue;
        }
        uint32_t id = (uint32_t)(gwt[path].regs >> (4 * gwt[path].ri)) & 15;   /* PACKED: one register */
        const uint8_t *q = d + 16 * (size_t)i;
        uint64_t lo;
        memcpy(&lo, q, 8);
        if (id == 14) f |= gw_reg(q[8], lo);
        else if (id == 12 || id == 13) f |= GF_VTX;
        else if (id == 6 || id == 7) f |= gw_reg(id, lo);
        if (++gwt[path].ri == gwt[path].nr) gwt[path].ri = 0;
        --*rem;
        i++;
    }
    return f;
}

/* the VIF1 side: a DIRECT / PATH3 transfer's tag (the last program's slot, its path, its class) */
uint16_t ff12_gsp_gif_tag(int path, const uint8_t *d, uint32_t nq)
{
    if (ff12_gsp_last && prog[ff12_gsp_last].prod != FF12_PROD_V)   /* (census2: named after the last program of the
                                                      transfer's own producer: "after <program> [producer]") */
        ff12_gsp_last = ff12_gsp_prog(prog[ff12_gsp_last].img, prog[ff12_gsp_last].addr);
    else if (!ff12_gsp_last && FF12_PROD_V) ff12_gsp_last = ff12_gsp_prog(0, 0);
    uint16_t t = (uint16_t)((path == 2 ? GSP_DIRECT : GSP_PATH3) | ff12_gsp_last);
    uint32_t nup = 0;
    uint32_t skip = gwt[path & 3].rem < nq ? gwt[path & 3].rem : nq;   /* (begun inside a tag's data: its tags after it) */
    unsigned f = gif_walk(path & 3, d, nq, &nup);
    int dr = gif_draws(d + 16 * (size_t)skip, nq - skip);
    int c = dr ? GC_DRAWS : f & GF_UP ? GC_IMAGE : f & GF_ODD ? GC_OTHER : GC_REGS;
    if (ff12_gsp_act) { gc_pk[c]++; gc_qw[c] += nq; gc_up += nup; gc_cont += skip != 0;
                        if (skip && dr != gif_draws(d, nq)) { gc_moved++; gc_moved_qw += nq; }   /* (the old rule) */
                        if (c == GC_OTHER) for (int k = 0; k < 4; k++) gc_why[k] += (f >> (k + 1)) & 1; }
    return (uint16_t)(t | gc_bits[c]);
}

int ff12_gsp_skip_draw(uint32_t prim, uint64_t tex0)
{
    uint16_t tag = ff12_gsp_tag;
    if (tag < GSP_SLOTS && skip_slot[tag]) return 1;
    if (GSP_CLS(tag) == GSP_DRAWS && (((tag & 0x3000u) == GSP_DIRECT && sk_direct) || ((tag & 0x3000u) == GSP_PATH3 && sk_path3)))
        return 1;
    if (sk_ntbp && (prim & 16)) {
        uint32_t tbp = (uint32_t)(tex0 & 0x3FFF);
        for (int k = 0; k < sk_ntbp; k++) if (tbp >= sk_tbp[k][0] && tbp < sk_tbp[k][1]) return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------ rows (the GS side) */
#define RMAX 400
/* (lane MEM, 2026-11-27: the tables below, 1.1 MB, come from the heap when the first window opens - they were static
   main memory in every run; every use is behind ff12_gsp_act or after a window) */
static GspRow *rows;                               /* [RMAX + 1]; [RMAX]: the rest */
static uint16_t *rtag;                             /* [RMAX + 1] */
static uint16_t *rmap;                             /* [GSP_NTAG]: tag -> row + 1 */
static int nrow;
static uint64_t *gpu_us;                           /* [GSP_NTAG] (Vita: written by the GPU monitor's thread) */
static uint64_t *gpu_us_s;                         /* [GSP_NTAG] (--gpuprof) the split frames' scenes only */
static int gsp_tables(void)                        /* 1: the tables are there */
{
    if (rows) return 1;
    GspRow *r = calloc(RMAX + 1, sizeof *r);
    uint16_t *t = calloc(RMAX + 1, sizeof *t), *m = calloc(GSP_NTAG, sizeof *m);
    uint64_t *g = calloc(GSP_NTAG, sizeof *g), *gs = calloc(GSP_NTAG, sizeof *gs);
    if (!r || !t || !m || !g || !gs) {
        free(r); free(t); free(m); free(g); free(gs);
        LOG("GSPROG: no memory for the tables (%u KB): no window\n",
            (unsigned)(((RMAX + 1) * (sizeof *r + 2) + GSP_NTAG * 18u) >> 10));
        return 0;
    }
    rtag = t, rmap = m, gpu_us = g, gpu_us_s = gs;
    __sync_synchronize();
    rows = r;
    return 1;
}
static uint64_t gpu_cls[3], gpu_alone, gpu_shared; /* (--gpuprof) GPU us by frame class; split scenes timed alone / shared */
static uint64_t fr_cnt[3];                         /* (--gpuprof) frames presented in the window by class */
static uint64_t fs_open[10];                       /* (Vita) the threads' times at the window's open (FRAMESPLIT) */
static uint64_t t_last, t_open, reads;
/* the window's states over all sources (target, texture, ALPHA, TEST, PRIM bits) */
#define SMAX 512
typedef struct { uint64_t frame, tex0, alpha, test; uint32_t prim; uint16_t tag0; uint16_t ntags; uint64_t prims, px; } GState;
static GState gst[SMAX + 1];
static int ngst;

GspRow *ff12_gsp_row_(uint16_t tag)
{
    tag &= GSP_NTAG - 1;
    uint16_t r = rmap[tag];
    if (r) return &rows[r - 1];
    if (nrow >= RMAX) return &rows[RMAX];
    GspRow *g = &rows[nrow];
    memset(g, 0, sizeof *g);
    g->bx0 = g->by0 = 1 << 30;
    g->bx1 = g->by1 = -(1 << 30);
    rtag[nrow] = tag;
    rmap[tag] = (uint16_t)(++nrow);
    return g;
}

void ff12_gsp_zone_add(int slot, uint64_t us)
{
    if (slot >= 0 && slot < 64) ff12_gsp_row()->zus[slot] += (uint32_t)us;
}
/* (--gspbe 4, Vita) the GS thread's run time and preemption counts so far */
static uint64_t run_last[3];
static void run_now(uint64_t v[3])
{
#ifdef HLE_VITA
    SceKernelThreadInfo ti;
    memset(&ti, 0, sizeof ti);
    ti.size = sizeof ti;
    if (sceKernelGetThreadInfo(sceKernelGetThreadId(), &ti) >= 0) {
        v[0] = ti.runClocks; v[1] = ti.threadPreemptCount; v[2] = ti.intrPreemptCount;
        return;
    }
#endif
    v[0] = v[1] = v[2] = 0;
}
static void run_add(GspRow *g)
{
    uint64_t v[3];
    run_now(v);
    g->run_us += v[0] - run_last[0]; g->pre_thr += v[1] - run_last[1]; g->pre_intr += v[2] - run_last[2];
    memcpy(run_last, v, sizeof v);
}
void ff12_gsp_setcls(int c)
{
    cls_cur = (uint16_t)(GSP_CLASS + (unsigned)c);
    if (cls_cur != ff12_gsp_tag) ff12_gsp_switch_(cls_cur);
}
void ff12_gsp_switch_(uint16_t tag)
{
    if (ff12_gsp_cls && (tag & 0x3000u) != 0x3000u) {   /* --gspcls: a record's source tag -> the class */
        tag = GSP_CLS(tag) == GSP_IMAGE && (tag & 0x3000u) ? (uint16_t)(GSP_CLASS + 6) : cls_cur;
        if (tag == ff12_gsp_tag) return;
    }
    if (ff12_gsp_act) {
        uint64_t t = now_ns();
        reads++;
        if (ff12_gspbe & 4) run_add(ff12_gsp_row());
        if (ff12_gspbe & 2) { extern void ff12_gz_flush(void); ff12_gz_flush(); }
        ff12_gsp_row()->ns += t - t_last;
        t_last = t;
        ff12_gsp_row_(tag)->items++;
    }
    ff12_gsp_tag = tag;
}

static void key_add(GspRow *g, uint32_t pk, uint64_t frame, uint64_t tex0, uint64_t alpha, uint64_t test, uint64_t nprim,
                    uint64_t p);
void ff12_gsp_draw(uint32_t prim, uint64_t nprim, uint64_t nv, double px, uint64_t frame, uint64_t tex0, uint64_t alpha,
                   uint64_t test, const float box[4])
{
    GspRow *g = ff12_gsp_row();
    uint64_t p = (uint64_t)(px + 0.5);
    g->prims += nprim;
    g->pt[prim & 7] += nprim;
    g->verts += nv;
    g->px += p;
    if (prim & 64) g->px_blend += p;
    if (test & 1) g->px_atst += p;
    if (prim & 16) {
        g->px_tex += p;
        int psm = (int)((tex0 >> 20) & 63);
        if (psm == 0x13 || psm == 0x14 || psm == 0x1B || psm == 0x24 || psm == 0x2C) g->px_clut += p;
    } else tex0 = 0;
    if ((test >> 16) & 1) g->px_ztest += p;
    if (box[2] >= box[0]) {
        if ((int)box[0] < g->bx0) g->bx0 = (int)box[0];
        if ((int)box[1] < g->by0) g->by0 = (int)box[1];
        if ((int)box[2] > g->bx1) g->bx1 = (int)box[2];
        if ((int)box[3] > g->by1) g->by1 = (int)box[3];
    }
    key_add(g, prim & (7 | 16 | 64), frame, tex0, alpha, test, nprim, p);
}

/* a native (vertex shader) call: its triangles under its state (pixels unknown; the state marked NAT) */
void ff12_gsp_nat(uint32_t prim, uint64_t ntri, uint64_t frame, uint64_t tex0, uint64_t alpha, uint64_t test)
{
    GspRow *g = ff12_gsp_row();
    g->nat_calls++;
    g->nat_tris += ntri;
    if (!(prim & 16)) tex0 = 0;
    key_add(g, (prim & (7 | 16 | 64)) | 128, frame, tex0, alpha, test, ntri, 0);
}

static void key_add(GspRow *g, uint32_t pk, uint64_t frame, uint64_t tex0, uint64_t alpha, uint64_t test, uint64_t nprim,
                    uint64_t p)
{
    if (!(pk & 64)) alpha = 0;
    frame &= 0xFFFFFFFFull;                        /* FBP FBW PSM */
    tex0 &= 0x3FFFFFFFFull;                        /* TBP TBW PSM TW TH */
    test &= 0x7FFFFull;
    int k = 0;
    for (; k < GSP_NKEY; k++) {
        if (!g->key[k].prims) break;
        if (g->key[k].frame == frame && g->key[k].tex0 == tex0 && g->key[k].alpha == alpha && g->key[k].test == test &&
            g->key[k].prim == pk) break;
    }
    if (k < GSP_NKEY && !g->key[k].prims) {
        g->key[k].frame = frame; g->key[k].tex0 = tex0; g->key[k].alpha = alpha; g->key[k].test = test; g->key[k].prim = pk;
    }
    g->key[k].prims += nprim;
    g->key[k].px += p;
    int s = 0;                                     /* the window's state table (a linear scan from the last hit) */
    static int last;
    if (last < ngst && gst[last].frame == frame && gst[last].tex0 == tex0 && gst[last].alpha == alpha &&
        gst[last].test == test && gst[last].prim == pk) s = last;
    else {
        for (s = 0; s < ngst; s++)
            if (gst[s].frame == frame && gst[s].tex0 == tex0 && gst[s].alpha == alpha && gst[s].test == test && gst[s].prim == pk)
                break;
        if (s == ngst) {
            if (ngst < SMAX) {
                memset(&gst[s], 0, sizeof gst[s]);
                gst[s].frame = frame; gst[s].tex0 = tex0; gst[s].alpha = alpha; gst[s].test = test; gst[s].prim = pk;
                gst[s].tag0 = ff12_gsp_tag;
                gst[s].ntags = 1;
                ngst++;
            } else s = SMAX;
        }
        last = s;
    }
    if (gst[s].tag0 != ff12_gsp_tag && gst[s].ntags < 2) gst[s].ntags = 2;   /* (more than one source) */
    gst[s].prims += nprim;
    gst[s].px += p;
}

void ff12_gsp_gpu_us(uint16_t tag, uint64_t us, int cls, int shared)
{
    if (!ff12_gsp_act) return;
    gpu_us[tag & (GSP_NTAG - 1)] += us;
    gpu_cls[cls < 0 || cls > 2 ? 0 : cls] += us;
    if (cls == 2) {
        gpu_us_s[tag & (GSP_NTAG - 1)] += us;
        if (shared) gpu_shared++; else gpu_alone++;
    }
}

/* after a present (the GS side): the frame that ended counted by its class; the next one split every --gpuprof'th */
static int lite_open;                              /* (--eeproflite: a window open, the GS side's stats off) */
static uint64_t lite_pres;
void ff12_gsp_present(void)
{
    if (lite_open) lite_pres++;
    if (!ff12_gsp_act) { ff12_gsp_split = 0; return; }
    fr_cnt[ff12_gsp_split]++;
    uint64_t n = fr_cnt[1] + fr_cnt[2];
    ff12_gsp_split = ff12_gsp_gpuprof > 0 && n % (uint64_t)ff12_gsp_gpuprof == 0 ? 2 : 1;
}

/* the threads' cumulative times (us): [0] VIF1 busy, [1] VIF1 idle, [2] VIF1 waits for ring 2 room, [3] GS busy, [4] GS
   idle, [5] the game's waits for a present slot, [6] for ring 1 room, [7] for a store; [8] GPU busy, [9] GS GPU waits */
static int fs_read(uint64_t v[10])
{
    memset(v, 0, 10 * sizeof *v);
#ifdef HLE_VITA
    int on = ff12_gfxq_split(v);
    be_gpu_split(v + 8);
    return on ? 1 : 2;
#else
    return 0;
#endif
}

/* ------------------------------------------------------------------ the report */
static const char *const fr_short[18] = {"other", "key", "full", "GS->nat", "nat->GS", "nat kind", "nat unif", "sb split",
    "CLUT load", "CLUT chg", "mem written", "read-back", "copy mat", "GPU copy", "shuffle", "display", "B2 rec", "B2 first"};
static const char *tag_name(uint16_t tag, char *b, size_t n)
{
    unsigned s = tag & (GSP_SLOTS - 1), kind = tag & 0x3000u;
    if (tag == GSP_OUT) return "(not GS work: idle / the rest)";
    if (tag == GSP_PRESENT) return "(present)";
    if (tag == GSP_FRAME) return "(vblank block / store)";
    if (tag >= GSP_CLASS && tag < GSP_CLASS + 8) {
        static const char *const cn[8] = {"class other", "class feedback (samples a frame-sized target)",
            "class particle (textured)", "class particle (untextured)", "class full-screen layer", "class UI-like (no z test)",
            "class upload (IMAGE)", "class none yet"};
        return cn[tag - GSP_CLASS];
    }
    unsigned c = GSP_CLS(tag);
    const char *cl = c == GSP_DRAWS ? " draws" : c == GSP_IMAGE ? " IMAGE" : c == GSP_OTHER ? " other" : " regs";
    const char *pre = kind == GSP_DIRECT ? "DIRECT" : kind == GSP_PATH3 ? "PATH3" : "";
    if (!kind) cl = "";
    if (!s) snprintf(b, n, "%s%s%s(no program yet)", pre, cl, kind ? " after " : "");
    else snprintf(b, n, "%s%s%s%016llx@%x%s [%s]", pre, cl, kind ? " after " : "", (unsigned long long)prog[s].img, prog[s].addr,
                  !kind ? (prog[s].nat ? " N" : " T") : "", ff12_prod_name(prog[s].prod));
    return b;
}
const char *ff12_gsp_tag_name(uint16_t tag, char *b, size_t n) { return tag_name(tag, b, n); }   /* (debug logs) */
static const char *const pt_name[8] = {"pt", "ln", "ls", "tri", "strip", "fan", "spr", "?"};
static void state_line(long long from, const char *what, uint32_t pk, uint64_t frame, uint64_t t0, uint64_t alpha,
                       uint64_t test, uint64_t prims, uint64_t px, const char *tail)
{
    LOG("GSPROG f%lld %s %s%s%s%s FBP %03x FBW %u FPSM %02x | tex %s TBP %04x TBW %u PSM %02x %dx%d | ALPHA %llx TEST %llx: "
        "prims %llu px %lluK%s\n", from, what, pt_name[pk & 7], pk & 128 ? " NAT" : "", pk & 16 ? " TME" : "",
        pk & 64 ? " ABE" : "",
        (unsigned)(frame & 511), (unsigned)((frame >> 16) & 63), (unsigned)((frame >> 24) & 63), pk & 16 ? "on" : "off",
        (unsigned)(t0 & 0x3FFF), (unsigned)((t0 >> 14) & 63), (unsigned)((t0 >> 20) & 63), 1 << ((t0 >> 26) & 15),
        1 << ((t0 >> 30) & 15), (unsigned long long)alpha, (unsigned long long)test, (unsigned long long)prims,
        (unsigned long long)(px / 1000), tail);
}

static void report(long long from, long long n, uint64_t frame)
{
    uint64_t wall = t_last - t_open, out = 0, sum = 0;
    for (int i = 0; i < nrow; i++) { sum += rows[i].ns; if (rtag[i] == GSP_OUT) out = rows[i].ns; }
    double w = wall ? (double)wall : 1.0;
    LOG("GSPROG f%lld-%lld (closed at %llu): wall %.1f ms (%.2f ms per vblank), GS work %.1f ms (%.1f%%), parts sum %.1f ms, "
        "%llu clock reads, %d sources%s\n", from, from + n, (unsigned long long)frame, wall / 1e6, wall / 1e6 / (double)n,
        (wall - out) / 1e6, 100.0 * (double)(wall - out) / w, sum / 1e6, (unsigned long long)reads, nrow,
        nrow >= RMAX ? " (table full: the rest in one row)" : "");
    static uint8_t done[RMAX + 1];
    memset(done, 0, sizeof done);
    for (int k = 0; k <= nrow; k++) {
        int b = -1;
        for (int i = 0; i <= RMAX; i++) {
            if (i == nrow && i < RMAX) i = RMAX;   /* (the rows made, then the rest's row) */
            if (done[i] || (i == RMAX && !rows[RMAX].items && !rows[RMAX].ns)) continue;
            uint64_t gi = i < RMAX ? gpu_us[rtag[i]] * 1000u : 0, gb = b >= 0 && b < RMAX ? gpu_us[rtag[b]] * 1000u : 0;
            if (b < 0 || rows[i].ns + gi > rows[b].ns + gb) b = i;
        }
        if (b < 0) break;
        done[b] = 1;
        const GspRow *g = &rows[b];
        uint16_t tag = b == RMAX ? 0xFFFF : rtag[b];
        if (k >= 60 && g->ns < wall / 2000 && g->px < 1000u * (uint64_t)n) continue;   /* (the tail left out after 60) */
        char nm[96];
        const char *name = tag == 0xFFFF ? "(other sources: table full)" : tag_name(tag, nm, sizeof nm);
        double pxk = (double)g->px / 1000.0, pp = g->px ? 100.0 / (double)g->px : 0;
        LOG("GSPROG f%lld %s: GS %.2f ms (%.1f%%) items %llu | prims %llu (pt %llu ln %llu tri %llu strip %llu fan %llu spr %llu) "
            "verts %llu px %.0fK (blend %.0f%% atst %.0f%% tex %.0f%% clut %.0f%% ztest %.0f%%) px/prim %.0f | native calls %llu "
            "tris %llu | GPU %.2f ms\n", from, name, g->ns / 1e6, 100.0 * g->ns / w, (unsigned long long)g->items,
            (unsigned long long)g->prims, (unsigned long long)g->pt[0], (unsigned long long)(g->pt[1] + g->pt[2]),
            (unsigned long long)g->pt[3], (unsigned long long)g->pt[4], (unsigned long long)g->pt[5],
            (unsigned long long)g->pt[6], (unsigned long long)g->verts, pxk, g->px_blend * pp, g->px_atst * pp,
            g->px_tex * pp, g->px_clut * pp, g->px_ztest * pp, g->prims ? (double)g->px / (double)g->prims : 0.0,
            (unsigned long long)g->nat_calls, (unsigned long long)g->nat_tris,
            tag == 0xFFFF ? 0.0 : gpu_us[tag] / 1e3);
        if (g->fl_all || g->batches || g->texdec || g->direct || g->img_bytes || g->rb || g->rtup || g->clut_loads || g->waits ||
            g->scenes) {
            char fl[400];
            int o = 0;
            fl[0] = 0;
            for (int i = 0; i < 18 && o < (int)sizeof fl - 40; i++)
                if (g->fl[i]) o += snprintf(fl + o, sizeof fl - (size_t)o, "%s%s %llu", o ? ", " : "", fr_short[i],
                                            (unsigned long long)g->fl[i]);
            LOG("GSPROG f%lld   flushes caused %llu (%s), back-end draws there %llu; batches begun %llu (%llu verts); "
                "tex decodes %llu (%lluK px), direct updates %llu (%lluK px), IMAGE %llu KB; read-backs %llu (%lluK px, CLUT %llu), "
                "RT uploads %llu (%lluK px); CLUT loads %llu; GPU waits %llu (%.1f ms); scene switches %llu, depth %llu; "
                "box %d,%d-%d,%d\n", from, (unsigned long long)g->fl_all, fl, (unsigned long long)g->bdraws,
                (unsigned long long)g->batches, (unsigned long long)g->bverts, (unsigned long long)g->texdec,
                (unsigned long long)(g->texdec_px / 1000), (unsigned long long)g->direct,
                (unsigned long long)(g->direct_px / 1000), (unsigned long long)(g->img_bytes >> 10),
                (unsigned long long)g->rb, (unsigned long long)(g->rb_px / 1000), (unsigned long long)g->rb_clut,
                (unsigned long long)g->rtup, (unsigned long long)(g->rtup_px / 1000), (unsigned long long)g->clut_loads,
                (unsigned long long)g->waits, g->wait_us / 1e3, (unsigned long long)g->scenes,
                (unsigned long long)g->scene_depth, g->bx0, g->by0, g->bx1, g->by1);
        }
        if (g->run_us) {                           /* (Vita --gspbe 4) */
            LOG("GSPROG f%lld   thread: run %.2f ms (off-CPU %.2f ms), preempted by threads %llu, by interrupts %llu\n", from,
                g->run_us / 1e3, g->ns > g->run_us * 1000u ? (g->ns - g->run_us * 1000u) / 1e6 : 0.0,
                (unsigned long long)g->pre_thr, (unsigned long long)g->pre_intr);
        }
        {                                          /* (--gspbe 2) the zones' self time in this source's work */
            extern const char *ff12_gz_name(int slot);
            char zl[700];
            int o = 0;
            uint32_t z[64];
            memcpy(z, g->zus, sizeof z);
            for (int r = 0; r < 10 && o < (int)sizeof zl - 60; r++) {
                int b = -1;
                for (int i = 0; i < 64; i++) if (z[i] && (b < 0 || z[i] > z[b])) b = i;
                if (b < 0) break;
                o += snprintf(zl + o, sizeof zl - (size_t)o, "%s%s %.2f ms", o ? "; " : "", ff12_gz_name(b), z[b] / 1e3);
                z[b] = 0;
            }
            if (o) LOG("GSPROG f%lld   zones: %s; pending transfers applied %llu (%llu KB); texture pages decoded %llu (%lluK px)\n",
                       from, zl, (unsigned long long)g->pend_n, (unsigned long long)(g->pend_bytes >> 10),
                       (unsigned long long)g->pgdec_n, (unsigned long long)(g->pgdec_px / 1000));
        }
        if (g->bx_n[0] || g->bx_n[3] || g->bx_n[4]) {   /* (Vita --gspbe 1) */
            static const char *const bxn[5] = {"draws", "sceGxmDraw", "uniform reserves", "scene ends", "scene begins"};
            char bl[600];
            int o = 0;
            for (int i = 0; i < 5; i++)
                o += snprintf(bl + o, sizeof bl - (size_t)o, "%s%s %llu %.2f ms (>= 200 us: %llu, %.2f ms)", i ? "; " : "", bxn[i],
                              (unsigned long long)g->bx_n[i], g->bx_us[i] / 1e3, (unsigned long long)g->bx_st[i],
                              g->bx_st_us[i] / 1e3);
            LOG("GSPROG f%lld   back-end: %s\n", from, bl);
        }
        for (int q = 0; q <= GSP_NKEY && g->prims; q++) {
            if (!g->key[q].prims) continue;
            if (q == GSP_NKEY) {
                LOG("GSPROG f%lld   state (other): prims %llu px %lluK\n", from, (unsigned long long)g->key[q].prims,
                    (unsigned long long)(g->key[q].px / 1000));
                continue;
            }
            state_line(from, "  state", g->key[q].prim, g->key[q].frame, g->key[q].tex0, g->key[q].alpha, g->key[q].test,
                       g->key[q].prims, g->key[q].px, "");
        }
    }
    /* the DIRECT / PATH3 packets by class: GS-side time (their rows summed), the VIF1 side's packets and quadwords, IMAGE
       tags begun, IMAGE bytes at the GS (the first three: the old "DIRECT / PATH3 after" rows, uploads / regs) */
    uint64_t cns[GC_N] = {0}, cimg[GC_N] = {0};
    for (int i = 0; i < nrow; i++) {
        unsigned kind = rtag[i] & 0x3000u, c = GSP_CLS(rtag[i]);
        if (kind != GSP_DIRECT && kind != GSP_PATH3) continue;
        int k = c == GSP_DRAWS ? GC_DRAWS : c == GSP_IMAGE ? GC_IMAGE : c == GSP_OTHER ? GC_OTHER : GC_REGS;
        cns[k] += rows[i].ns;
        cimg[k] += rows[i].img_bytes;
    }
    LOG("GSPROG f%lld split DIRECT+PATH3: uploads/regs %.2f ms = register-only %.2f ms, %llu packets (%llu qw), IMAGE %llu KB "
        "| IMAGE %.2f ms, %llu packets (%llu qw), %llu uploads, IMAGE %llu KB | other %.2f ms, %llu packets (%llu qw), "
        "IMAGE %llu KB; draws %.2f ms, %llu packets (%llu qw); packets begun inside a GIF tag's data %llu (draws by the "
        "old rule changed %llu, %llu qw); other by cause: CLUT load %llu, REGLIST %llu, GS copy / read-back %llu, vertex %llu%s\n",
        from,
        (cns[GC_REGS] + cns[GC_IMAGE] + cns[GC_OTHER]) / 1e6, cns[GC_REGS] / 1e6, (unsigned long long)gc_pk[GC_REGS],
        (unsigned long long)gc_qw[GC_REGS], (unsigned long long)(cimg[GC_REGS] >> 10), cns[GC_IMAGE] / 1e6,
        (unsigned long long)gc_pk[GC_IMAGE], (unsigned long long)gc_qw[GC_IMAGE], (unsigned long long)gc_up,
        (unsigned long long)(cimg[GC_IMAGE] >> 10), cns[GC_OTHER] / 1e6, (unsigned long long)gc_pk[GC_OTHER],
        (unsigned long long)gc_qw[GC_OTHER], (unsigned long long)(cimg[GC_OTHER] >> 10), cns[GC_DRAWS] / 1e6,
        (unsigned long long)gc_pk[GC_DRAWS], (unsigned long long)gc_qw[GC_DRAWS], (unsigned long long)gc_cont,
        (unsigned long long)gc_moved, (unsigned long long)gc_moved_qw, (unsigned long long)gc_why[0],
        (unsigned long long)gc_why[1], (unsigned long long)gc_why[2], (unsigned long long)gc_why[3],
        nrow >= RMAX ? " (table full: rows left out)" : "");
    /* (Vita) the frame-time split: each thread's busy time and the waits between them over the window */
    uint64_t fs[10];
    int fsk = fs_read(fs);
    if (fsk) {
        for (int k = 0; k < 10; k++) fs[k] -= fs_open[k];
        uint64_t gw = fs[5] + fs[6] + fs[7], wus = wall / 1000u, pres = 0;
        uint16_t pr = rmap[GSP_PRESENT];
        if (pr) pres = rows[pr - 1].ns / 1000u;
        LOG("GSPROG f%lld FRAMESPLIT: wall %.1f ms, presents %llu (%llu counted); game thread: busy %.1f ms, waits %.1f ms "
            "(for a present slot %.1f, ring 1 room %.1f, a store %.1f); VIF1 thread: busy %.1f ms (of which waiting for ring 2 "
            "room %.1f), idle %.1f ms; GS thread: busy %.1f ms (of which GPU waits %.1f, present %.1f), idle %.1f ms; GPU busy "
            "%.1f ms%s\n", from, wall / 1e6, (unsigned long long)(fr_cnt[0] + fr_cnt[1] + fr_cnt[2]),
            (unsigned long long)(fr_cnt[1] + fr_cnt[2]), (wus > gw ? wus - gw : 0) / 1e3, gw / 1e3, fs[5] / 1e3, fs[6] / 1e3,
            fs[7] / 1e3, fs[0] / 1e3, fs[2] / 1e3, fs[1] / 1e3, fs[3] / 1e3, fs[9] / 1e3, pres / 1e3, fs[4] / 1e3, fs[8] / 1e3,
            fsk == 2 ? " (no GS threads: all on the game thread)" : "");
    }
    /* (--gpuprof) the split frames' GPU time by source, the most first */
    if (ff12_gsp_gpuprof) {
        LOG("GSPROG f%lld GPUPROF: frames split %llu (GPU %.2f ms, scenes split off %llu), unsplit %llu (GPU %.2f ms); GPU "
            "outside counted frames %.2f ms; split frames' scenes timed alone %llu, shared %llu\n", from,
            (unsigned long long)fr_cnt[2], gpu_cls[2] / 1e3, (unsigned long long)ff12_gsp_nsplit,
            (unsigned long long)fr_cnt[1], gpu_cls[1] / 1e3, gpu_cls[0] / 1e3, (unsigned long long)gpu_alone,
            (unsigned long long)gpu_shared);
        static uint8_t gd[RMAX];
        memset(gd, 0, sizeof gd);
        for (int k = 0; k < nrow; k++) {
            int b = -1;
            for (int i = 0; i < nrow; i++)
                if (!gd[i] && gpu_us_s[rtag[i]] && (b < 0 || gpu_us_s[rtag[i]] > gpu_us_s[rtag[b]])) b = i;
            if (b < 0) break;
            gd[b] = 1;
            char nm[96];
            LOG("GSPROG f%lld GPUPROF %s: %.3f ms\n", from, tag_name(rtag[b], nm, sizeof nm), gpu_us_s[rtag[b]] / 1e3);
        }
        uint64_t rest = 0;                         /* (tags with no row: scenes opened by a source with no GS work) */
        for (unsigned t = 0; t < GSP_NTAG; t++) if (gpu_us_s[t] && !rmap[t]) rest += gpu_us_s[t];
        if (rest) LOG("GSPROG f%lld GPUPROF (sources with no row): %.3f ms\n", from, rest / 1e3);
    }
    /* the states over all sources, the most pixels first (40) */
    static uint8_t sd[SMAX + 1];
    memset(sd, 0, sizeof sd);
    for (int k = 0; k < 40; k++) {
        int b = -1;
        for (int i = 0; i <= ngst && i <= SMAX; i++)
            if (!sd[i] && gst[i].prims && (b < 0 || gst[i].px > gst[b].px)) b = i;
        if (b < 0) break;
        sd[b] = 1;
        char nm[96], tail[160];
        snprintf(tail, sizeof tail, "; from %s%s", b == SMAX ? "(table full)" : tag_name(gst[b].tag0, nm, sizeof nm),
                 gst[b].ntags > 1 ? " and others" : "");
        state_line(from, "STATE", gst[b].prim, gst[b].frame, gst[b].tex0, gst[b].alpha, gst[b].test, gst[b].prims, gst[b].px,
                   tail);
    }
}

void ff12_gsp_tick(uint64_t frame)
{
    if (wcur >= nwin) return;
    long long f = (long long)frame, from = win[wcur].from, end = from + win[wcur].n;
#ifdef HLE_VITA
    if (ff12_eep_lite) {                           /* --eeproflite 1: only the --eeprof windows (no GS-side stats) */
        if (lite_open) {
            if (f < end) return;
            ff12_eep_close(lite_pres);
            LOG("GSPROG f%lld: window closed at frame %llu (--eeproflite: presents %llu)\n", from,
                (unsigned long long)frame, (unsigned long long)lite_pres);
            lite_open = 0;
            wcur++;
            while (wcur < nwin && win[wcur].from + win[wcur].n <= f) wcur++;
            if (wcur >= nwin) return;
            from = win[wcur].from;
            end = from + win[wcur].n;
        }
        if (f < from || f >= end) return;
        lite_pres = 0;
        lite_open = 1;
        LOG("GSPROG f%lld: window open (to f%lld) at frame %llu (--eeproflite)\n", from, end, (unsigned long long)frame);
        ff12_eep_open(from);
        return;
    }
#endif
    if (ff12_gsp_act) {
        if (f < end) return;
        ff12_gsp_switch_(ff12_gsp_tag);            /* (the open interval closed) */
        report(from, win[wcur].n, frame);
#ifdef HLE_VITA
        ff12_eep_close(fr_cnt[0] + fr_cnt[1] + fr_cnt[2]);   /* (--eeprof: the sampler thread logs it) */
#endif
        ff12_gsp_act = 0;
        ff12_gsp_split = 0;
        wcur++;
        while (wcur < nwin && win[wcur].from + win[wcur].n <= f) wcur++;   /* (windows passed: skipped) */
        if (wcur >= nwin) return;
        from = win[wcur].from;
        end = from + win[wcur].n;
    }
    if (f < from || f >= end) return;
    if (!gsp_tables()) { wcur = nwin; return; }
    for (int i = 0; i < nrow; i++) rmap[rtag[i]] = 0;   /* a window opens */
    nrow = 0;
    memset(&rows[RMAX], 0, sizeof rows[RMAX]);
    ngst = 0;
    memset(&gst[SMAX], 0, sizeof gst[SMAX]);
    memset(gpu_us, 0, GSP_NTAG * sizeof *gpu_us);
    memset(gpu_us_s, 0, GSP_NTAG * sizeof *gpu_us_s);
    memset(gpu_cls, 0, sizeof gpu_cls);
    memset(fr_cnt, 0, sizeof fr_cnt);
    gpu_alone = gpu_shared = ff12_gsp_nsplit = 0;
    ff12_gsp_split = 0;                            /* (the first, partial frame: not counted) */
    fs_read(fs_open);
    reads = 0;
    memset(gc_pk, 0, sizeof gc_pk); memset(gc_qw, 0, sizeof gc_qw); gc_up = gc_cont = gc_moved = gc_moved_qw = 0; memset(gc_why, 0, sizeof gc_why);
    t_open = t_last = now_ns();
    if (ff12_gspbe & 4) run_now(run_last);
    ff12_gsp_act = 1;
    ff12_gsp_row()->items++;
    LOG("GSPROG f%lld: window open (to f%lld) at frame %llu\n", from, end, (unsigned long long)frame);
#ifdef HLE_VITA
    ff12_eep_open(from);                           /* (--eeprof) */
#endif
}

/* the window now or next, for the Vita's status line: the windows given (0: none), *idx the current one (== the
   count: all done), *from / *n its frames */
int ff12_gsp_where(int *idx, long long *from, long long *n)
{
    *idx = wcur;
    if (wcur < nwin) *from = win[wcur].from, *n = win[wcur].n;
    return nwin;
}

/* ------------------------------------------------------------------ debug: FF12_GSPKICK=<from frame> (host) */
/* the GIF tags of each program's first two PATH1 packets from that frame on (what a call hands the GS: PRIM, the
   loops, registers per loop) - the VIF1 side, before the packet goes on */
void ff12_gsp_kicklog(const uint8_t *vu1mem, uint32_t qw)
{
    static long long from = -2;
    static uint8_t seen[GSP_SLOTS];
    static int lines;
    if (from == -2) { const char *e = getenv("FF12_GSPKICK"); from = e ? atoll(e) : -1; }
    if (from < 0 || (long long)hle_frame < from || lines > 3000) return;
    unsigned s = ff12_gsp_src;
    if (s >= GSP_SLOTS || seen[s] >= 2) return;
    seen[s]++;
    LOG("GSPKICK f%llu %016llx@%x kick at qw %03x:\n", (unsigned long long)hle_frame, (unsigned long long)prog[s].img,
        prog[s].addr, qw);
    uint32_t n = 0;
    for (int guard = 0; guard < 64 && n < 1024; guard++) {
        uint64_t t, regs;
        memcpy(&t, vu1mem + 16 * ((qw + n) & 0x3FF), 8);
        memcpy(&regs, vu1mem + 16 * ((qw + n) & 0x3FF) + 8, 8);
        uint32_t nloop = (uint32_t)(t & 0x7FFF), eop = (uint32_t)(t >> 15) & 1, pre = (uint32_t)(t >> 46) & 1;
        uint32_t prim = (uint32_t)(t >> 47) & 0x7FF, flg = (uint32_t)(t >> 58) & 3, nreg = (uint32_t)(t >> 60) & 15;
        uint32_t nr = nreg ? nreg : 16;
        uint32_t data = flg == 0 ? nloop * nr : flg == 1 ? (nloop * nr + 1) / 2 : nloop;
        LOG("GSPKICK   tag +%u: NLOOP %u EOP %u PRE %u PRIM %03x FLG %u NREG %u REGS %016llx\n", n, nloop, eop, pre, prim,
            flg, nr, (unsigned long long)regs);
        lines++;
        if (flg == 0 && nloop && nr <= 16) {       /* the first loop's registers (A+D: address and value) */
            for (uint32_t r = 0; r < nr && r < 8; r++) {
                uint32_t id = (uint32_t)(regs >> (4 * r)) & 15;
                const uint32_t *w = (const uint32_t *)(vu1mem + 16 * ((qw + n + 1 + r) & 0x3FF));
                if (id == 14) {
                    uint64_t v;
                    memcpy(&v, w, 8);
                    LOG("GSPKICK     A+D reg %02x = %016llx\n", w[2] & 0xFF, (unsigned long long)v);
                } else LOG("GSPKICK     reg %x: %08x %08x %08x %08x\n", id, w[0], w[1], w[2], w[3]);
                lines++;
            }
        }
        n += 1 + data;
        if (eop) break;
    }
}
