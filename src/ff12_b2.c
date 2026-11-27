/* ff12_b2.c - path B, step B2: render mode 1's draw calls batched on the VIF1 side into self-contained records (see
 * ff12_b2.h). This file is the VIF1 side: the register shadow (B1's B side without its GS memory), the batch being
 * built, the barriers, and the hand-over (a direct call on the host and with --gsthread 0/1, a ring record with
 * --gsthread 2).
 *
 * Exactness: a record holds the key, uniforms, vertices, indices, extents and soft boundaries ff12_gpu_native_tris
 * would have made from the same calls, and the GS side draws it before anything that came after its last call
 * can draw, read a texture or CLUT it uses, or change the GS model's PRIM / vertex queue (the barriers). Where B2 ends
 * a batch the GS model would have continued (a barrier, the vblank), the triangles are drawn in the same order with
 * the same state; only a two-pass alpha-test batch whose triangles overlap across that point could differ (the
 * second pass of the earlier ones then comes before the later ones' first: the hardware's per-primitive order).
 *
 * Host debug: FF12_B2CHECK=1 compares each call's key from the shadow with the GS model's (host without the GS thread:
 * the GS model has taken everything before the call); FF12_B2STAT=1 logs the counters every 600 vblanks. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include "hle.h"
#include "ff12_hot.h"
#include "ff12_defaults.h"
#include "ff12_gs.h"
#include "ff12_gpu.h"
#include "ff12_b2.h"
#include "ff12_gz.h"
#include "ff12_icount.h"
#include "ff12_v1p.h"
#include "ff12_gsp.h"
#include "ff12_v1f.h"
#include "ff12_cenv.h"
#include "ff12_cchar.h"
#include "ff12_loudfb.h"

int ff12_b2_opt = -1;
int ff12_fog = FF12_DEF_FOG;                       /* --fog (ff12_defaults.h; the GS side: ff12_gpu.c) */
int ff12_b2_live;
uint32_t ff12_b2_m1_ntex;                          /* --nenv: the native texture (id + 1) of the next kind-1 calls; 0 none */
static int b2_state = -1;                          /* -1 not read, else the mode (0 off, 1 render mode 1) */
static int b2_check, b2_stat;
/* host debug FF12_B4STAT=1 (batch 4 step 0): records and bytes by kind, records whose keys (raw, first, texture) and
   uniforms equal the previous record's of their kind, kind-4 sub-draws whose palette equals the one before (logged with
   the report) */
static int b4_stat;
/* batch 4 lane B switches (ff12_b2.h) */
int ff12_partbox = FF12_DEF_PARTBOX, ff12_ringpldw, ff12_r1pldw, ff12_b2hdr = FF12_DEF_B2HDR, ff12_b2pal = FF12_DEF_B2PAL;   /* (Vita defaults since batch 4; --ringpldw stays 0: g5 -3.3 pt) */
static int b4b_env(const char *n, int *v) { const char *e = getenv(n); if (e) *v = atoi(e); return 0; }
int ff12_b4b_arg(const char *a, const char *v)
{
    if (!strcmp(a, "--partbox")) ff12_partbox = atoi(v);
    else if (!strcmp(a, "--ringpldw")) ff12_ringpldw = atoi(v);
    else if (!strcmp(a, "--r1pldw")) ff12_r1pldw = atoi(v);
    else if (!strcmp(a, "--b2hdr")) ff12_b2hdr = atoi(v);
    else if (!strcmp(a, "--b2pal")) ff12_b2pal = atoi(v);
    else return 0;
    return 1;
}
static void b4b_init(void)
{
    b4b_env("FF12_PARTBOX", &ff12_partbox);
    b4b_env("FF12_RINGPLDW", &ff12_ringpldw);
    b4b_env("FF12_R1PLDW", &ff12_r1pldw);
    b4b_env("FF12_B2HDR", &ff12_b2hdr);
    b4b_env("FF12_B2PAL", &ff12_b2pal);
    if (ff12_ringpldw > 4096) ff12_ringpldw = 4096;
    if (ff12_r1pldw > 4096) ff12_r1pldw = 4096;
    ff12_ringpldw &= ~31; ff12_r1pldw &= ~31;
    LOG("B4B: --partbox %d --ringpldw %d --r1pldw %d --b2hdr %d --b2pal %d\n", ff12_partbox, ff12_ringpldw, ff12_r1pldw,
        ff12_b2hdr, ff12_b2pal);
}
/* --ringpldw: n bytes from s to d (a record in the ring, d + n <= end), 256 at a time, the lines ff12_ringpldw bytes
   ahead (below end) prepared for writing first */
static void cpy_pf(uint8_t *d, const void *s, size_t n, const uint8_t *end)
{
    const uint8_t *sp = (const uint8_t *)s;
    for (size_t o = 0; o < n; o += 256) {
        const uint8_t *a = (const uint8_t *)((uintptr_t)(d + o + (size_t)ff12_ringpldw) & ~(uintptr_t)31);
        for (int k = 0; k < 8 && a + 32 * k < end; k++) ff12_pldw(a + 32 * k);
        memcpy(d + o, sp + o, n - o < 256 ? n - o : 256);
    }
}
static uint64_t b4c_rec[6], b4c_bytes[6], b4c_samek[6], b4c_sameku[6], b4c_consk, b4c_pal_sub, b4c_pal_eq, b4c_pal_eqb;

enum { CT32 = 0, CT24 = 1, CT16 = 2, CT16S = 10, T8 = 19, T4 = 20, T8H = 27, T4HL = 36, T4HH = 44,
       Z32 = 48, Z24 = 49, Z16 = 50, Z16S = 58 };
#define BATCH_V 6144                               /* as ff12_gpu.c's */
#define MAX_SOFT 2048

int ff12_gpu_keynorm_on(void);                     /* ff12_gpu.c */

/* counters (the VIF1 side; read by the log line) */
enum { BR_PRIM, BR_KICK, BR_TRX, BR_CLUT, BR_NATIVE, BR_SYNC, BR_N };
static const char *const br_name[BR_N] = {"PRIM write", "vertex kick", "transfer", "CLUT load", "other native call",
                                          "vblank / present"};
static uint64_t c_calls, c_tris, c_batches, c_verts, c_fallback, c_soft, c_bar[BR_N], c_end_key, c_end_uni,
                c_end_room, c_end_kind, c_clut_pass, c_calls2, c_tris2, c_fallback2, c_chk, c_chk_bad, c_pk[2][2], c_pk_qw[2][2];
FF12_FB(m1, "b2: render mode 1 not taken", c_fallback)
FF12_FB(m2, "b2: render mode 2 not taken", c_fallback2)

/* ------------------------------------------------------------------ the register shadow (B1's, without memory) */
typedef struct {
    uint64_t prim, prmodecont, prmode, tex0[2], clamp[2], xyoffset[2], texa, scissor[2], alpha[2], colclamp, test[2],
             pabe, fba[2], frame[2], zbuf[2], tex1[2], fog, fogcol;
} B2Regs;
static B2Regs br;
int ff12_b2_cullregs(uint64_t prim, uint64_t *xyoff, uint64_t *scissor)   /* (lane W2, --wg2 4: ff12_nwater.c's cull) */
{ if (!ff12_b2_live) return 0; const int c = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1); *xyoff = br.xyoffset[c]; *scissor = br.scissor[c]; return 1; }
typedef struct { int active; uint32_t nloop, nreg, flg, regi, eop; uint64_t regs; uint32_t skp, kck; } BGif;   /* skp, kck:
                                                   --vif1fast's walk by tags (tag_skip) */
static BGif bg[4];
static unsigned bar;                               /* barrier events in the packet being read (1 << BR_*) */
static uint32_t br_ver;                            /* bumped by every write of a register a call's key or uniforms read
                                                      (all of br but PRIM): --vif1fast key reuse (m1_same) */

/* --k4clut 1 (shadow, default 1): an untextured kind-4 batch (the light masks' caster silhouettes: the character path
   in caster mode loads each material's CLUT though the silhouette samples nothing) is not ended by a CLUT load unless
   the CLUT comes from the batch's target pages: the GS side then makes the load before the batch's earlier draws -
   the same pixels (they read no texture or CLUT; the load reads no page they write). The packet's CLUT loads' pages
   (CBP) are noted here (k4c_lo / k4c_hi: the lowest and the highest + 1; a CLUT is at most 1 KB, within its page). */
int ff12_k4clut = FF12_DEF_K4CLUT;
static uint32_t k4c_lo = 0xFFFFFFFFu, k4c_hi;
static uint64_t k4c_n[2];                          /* CLUT loads a batch went on over, ended by one (its target) */
static inline void clut_note(uint64_t tex0)
{
    uint32_t pg = (uint32_t)((tex0 >> 37) & 0x3FFF) >> 5;
    if (pg < k4c_lo) k4c_lo = pg;
    if (pg + 1 > k4c_hi) k4c_hi = pg + 1;
}
static int nreg_pkt, prim_tag0;                    /* the packet's register writes; a PRIM written by an empty tag's PRE */
static void reg(int r, uint64_t v)
{
    nreg_pkt++;
    switch (r) {
    case 0x00: br.prim = v; bar |= 1u << BR_PRIM; return;
    case 0x04: case 0x05: case 0x0c: case 0x0d: bar |= 1u << BR_KICK; return;
    case 0x53: case 0x54: bar |= 1u << BR_TRX; return;   /* TRXDIR, HWREG */
    default: break;
    }
    br_ver++;
    switch (r) {
    case 0x06: case 0x07: br.tex0[r - 6] = v; if ((v >> 61) & 7) { bar |= 1u << BR_CLUT; clut_note(v); } break;
    case 0x08: case 0x09: br.clamp[r - 8] = v; break;
    case 0x14: case 0x15:                          /* TEX1: in the key with --texfilt only */
        br.tex1[r - 0x14] = v;
#ifndef HLE_VITA
        { extern uint64_t ff12_cur_prog; static int on = -1; static uint64_t seen[64]; static int ns; if (on < 0) on = getenv("FF12_TEX1LOG") != NULL;   /* (water debug) */
          if (on) { int k; for (k = 0; k < ns && seen[k] != v; k++) {} if (k == ns && ns < 64) { seen[ns++] = v; LOG("TEX1LOG f%llu new TEX1 %016llx (prog %016llx)\n", (unsigned long long)hle_frame, (unsigned long long)v, (unsigned long long)ff12_cur_prog); } } }
#endif
        if (ff12_texfilt <= 0) br_ver--;
        break;
    case 0x16: case 0x17: {                        /* TEX2: TEX0's PSM, CBP, CPSM, CSM, CSA, CLD */
        uint64_t m = (63ull << 20) | (0x3FFFull << 37) | (15ull << 51) | (1ull << 55) | (31ull << 56) | (7ull << 61);
        br.tex0[r - 0x16] = (br.tex0[r - 0x16] & ~m) | (v & m);
        if ((v >> 61) & 7) { bar |= 1u << BR_CLUT; clut_note(v); }
        break;
    }
    case 0x18: case 0x19: br.xyoffset[r - 0x18] = v; break;
    case 0x1a: br.prmodecont = v; break;
    case 0x1b: br.prmode = v; break;
    case 0x3b: br.texa = v; break;
    case 0x40: case 0x41: br.scissor[r - 0x40] = v; break;
    case 0x42: case 0x43: br.alpha[r - 0x42] = v; break;
    case 0x46: br.colclamp = v; break;
    case 0x47: case 0x48: br.test[r - 0x47] = v; break;
    case 0x49: br.pabe = v; break;
    case 0x4a: case 0x4b: br.fba[r - 0x4a] = v; break;
    case 0x4c: case 0x4d: br.frame[r - 0x4c] = v; break;
    case 0x4e: case 0x4f: br.zbuf[r - 0x4e] = v; break;
    case 0x0a: br.fog = (v >> 56) & 0xFF; if (ff12_fog <= 0) br_ver--; break;   /* (--fog: FOG, FOGCOL in the key */
    case 0x3d: br.fogcol = v & 0xFFFFFF; if (ff12_fog <= 0) br_ver--; break;     /* of an FGE call) */
    default: br_ver--; break;                      /* (the GS model's other registers: plain stores, or none) */
    }
}

/* --nenv (ff12_nenv.h): the shadow written as by an A+D write (the native env pass's per-item state), and read */
void ff12_b2_reg(int r, uint64_t v) { reg(r, v); }
void ff12_b2_shadow(uint64_t out[8])
{
    out[0] = br.prmode; out[1] = br.prmodecont; out[2] = br.test[0]; out[3] = br.alpha[0]; out[4] = br.clamp[0];
    out[5] = br.tex0[0]; out[6] = br.zbuf[0]; out[7] = br.colclamp;
}

static void qword(int path, const uint8_t *q)
{
    BGif *g = &bg[path];
    uint64_t lo, hi;
    memcpy(&lo, q, 8);
    memcpy(&hi, q + 8, 8);
    if (!g->active) {                              /* a GIFtag */
        g->nloop = (uint32_t)(lo & 0x7FFF);
        g->eop = (uint32_t)(lo >> 15) & 1;
        g->flg = (uint32_t)(lo >> 58) & 3;
        g->nreg = (uint32_t)(lo >> 60) & 15;
        if (!g->nreg) g->nreg = 16;
        g->regs = hi;
        g->regi = 0;
        if ((lo >> 46) & 1) { reg(0x00, (lo >> 47) & 0x7FF); if (!(lo & 0x7FFF)) prim_tag0++; }
        g->active = g->nloop != 0;
        return;
    }
    if (g->flg == 0) {                             /* PACKED */
        int r = (int)((g->regs >> (4 * g->regi)) & 15);
        switch (r) {
        case 0x0: reg(0x00, lo & 0x7FF); break;
        case 0xa: br.fog = (hi >> 36) & 0xFF; if (ff12_fog > 0) br_ver++; break;   /* (PACKED FOG: --fog) */
        case 0x1: case 0x2: case 0x3: case 0xf: break;
        case 0x4: reg((hi >> 47) & 1 ? 0x0c : 0x04, 0); break;
        case 0x5: reg((hi >> 47) & 1 ? 0x0d : 0x05, 0); break;
        case 0xe: reg((int)(hi & 0xFF), lo); break;
        default: reg(r, lo); break;
        }
        if (++g->regi == g->nreg) { g->regi = 0; if (--g->nloop == 0) g->active = 0; }
    } else if (g->flg == 1) {                      /* REGLIST */
        for (int k = 0; k < 2 && g->active; k++) {
            int r = (int)((g->regs >> (4 * g->regi)) & 15);
            if (r != 0xe && r != 0xf) reg(r, k ? hi : lo);
            if (++g->regi == g->nreg) { g->regi = 0; if (--g->nloop == 0) g->active = 0; }
        }
    } else {                                       /* IMAGE */
        bar |= 1u << BR_TRX;
        if (--g->nloop == 0) g->active = 0;
    }
}

/* --vif1fast (V1F_B2W): a loop qword() would read one quadword at a time, passed over whole when none of its registers
   is one the shadow keeps or a barrier but a vertex kick. PACKED: RGBAQ, ST, UV, FOG, NOP and register 0xb store
   nothing; XYZF2 / XYZ2 / XYZF3 / XYZ3 (4, 5, 0xc, 0xd) are kicks (with or without ADC); REGLIST: the same, and A+D /
   NOP are skipped by qword() itself. A loop whose registers are all of these leaves the shadow as it was and sets the
   kick event when it holds a kick register - per whole loop iteration, so the walk passes over whole iterations only. */
#define SKIP_PACKED ((1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (ff12_fog > 0 ? 0u : 1u << 0xa) | (1u << 0xb) | \
                     (1u << 0xc) | (1u << 0xd) | (1u << 0xf))   /* (--fog: PACKED FOG kept in the shadow) */
#define SKIP_REGLIST (SKIP_PACKED | (1u << 0xe))
#define KICK_REGS ((1u << 4) | (1u << 5) | (1u << 0xc) | (1u << 0xd))
static void tag_skip(BGif *g)                      /* after a tag was read: may its loop be passed over? */
{
    g->skp = 0;
    g->kck = 0;
    if (!g->active || g->flg >= 2) return;
    uint32_t ok = g->flg == 0 ? SKIP_PACKED : SKIP_REGLIST, any = 0;
    for (uint32_t k = 0; k < g->nreg; k++) {
        uint32_t r = 1u << ((g->regs >> (4 * k)) & 15);
        if (!(r & ok)) return;
        any |= r;
    }
    g->skp = 1;
    g->kck = any & KICK_REGS ? 1u << BR_KICK : 0;
}
/* whole loop iterations of g passed over within `room` quadwords (IMAGE: its quadwords); the quadwords passed, 0: none
   (the caller reads the next quadword itself) */
static inline uint32_t loop_pass(BGif *g, uint32_t room)
{
    if (!g->active) return 0;
    if (g->flg >= 2) {                             /* IMAGE: a transfer */
        uint32_t m = room < g->nloop ? room : g->nloop;
        bar |= 1u << BR_TRX;
        g->nloop -= m;
        if (!g->nloop) g->active = 0;
        return m;
    }
    if (!g->skp || g->regi) return 0;
    if (g->flg == 0) {
        uint32_t k = room / g->nreg;
        if (k > g->nloop) k = g->nloop;
        if (!k) return 0;
        bar |= g->kck;
        g->nloop -= k;
        if (!g->nloop) g->active = 0;
        return k * g->nreg;
    }
    uint32_t q = (g->nloop * g->nreg + 1) / 2;     /* REGLIST: the rest of the loop, when all of it is here */
    if (q > room) return 0;
    bar |= g->kck;
    g->nloop = 0;
    g->active = 0;
    return q;
}

/* ------------------------------------------------------------------ the batch key (ff12_gpu.c's key_of / key_norm) */
typedef struct { uint64_t frame, zbuf, test, alpha, scissor, fba, pabe, colclamp, tex0, clamp, texa; uint32_t bits, pad, fogc, fogf; } BKey;
static void key_of(BKey *k, uint32_t attr, int c)
{
    memset(k, 0, sizeof *k);
    k->frame = br.frame[c]; k->zbuf = br.zbuf[c]; k->test = br.test[c]; k->alpha = br.alpha[c];
    k->scissor = br.scissor[c]; k->fba = br.fba[c]; k->pabe = br.pabe; k->colclamp = br.colclamp;
    k->bits = attr & (16 | 64 | 256);
    if ((attr & 32) && ff12_fog > 0) {             /* --fog: FGE, FOGCOL and the FOG register (render mode 2's F) */
        k->bits |= 32;
        k->fogc = (uint32_t)br.fogcol;
        k->fogf = (uint32_t)br.fog;
    }
    if (attr & 16) { k->tex0 = br.tex0[c]; k->clamp = br.clamp[c]; k->texa = br.texa; }
    if ((attr & 16) && ff12_texfilt > 0) k->pad = ff12_tf_class(br.tex1[c]);   /* (--texfilt: as ff12_gpu.c's Key.kpad) */
}
static void key_norm(BKey *k)
{
    k->fba &= 1;
    k->pabe = k->colclamp = 0;
    if (!(k->test & (1ull << 14))) k->test &= ~(1ull << 15);
    if (!(k->test & 1)) k->test &= ~0x3FFEull;
    if (!(k->bits & 64)) k->alpha = 0;
    else if (((k->alpha >> 4) & 3) != 2) k->alpha &= 0xFFull;
    if (!(k->bits & 16)) { k->bits &= ~256u; return; }
    int psm = (int)((k->tex0 >> 20) & 63);
    int pal = psm == T8 || psm == T8H || psm == T4 || psm == T4HL || psm == T4HH, p4 = pal && psm != T8 && psm != T8H;
    k->tex0 &= 0x1FFFFFFFFFull | (p4 ? 31ull << 56 : 0);
    if (psm == CT32) k->texa = 0;
    if ((k->clamp & 3) < 2) k->clamp &= ~(0xFFFFFull << 4);
    if (((k->clamp >> 2) & 3) < 2) k->clamp &= ~(0xFFFFFull << 24);
}
/* ------------------------------------------------------------------ the batch being built */
static struct {
    int n;                                         /* calls in it (0: none) */
    BKey kn, kr, kr0;                              /* its key (normalised as the GS side does), the last / first call's raw key */
    int kind;                                      /* 1 render mode 1, 2 render mode 2 */
    BeNative u;
    BeNative2 u2;
    uint64_t last_prim;
    uint32_t nv, ni, ntri, nsoft;
    float ext[4];                                  /* the current segment's extents */
    int keynorm;
    uint32_t kver;                                 /* br_ver when the last render mode 1 call made kr / kn */
    uint32_t ntex;                                 /* kind 3: --cenvn's texture (id + 1; 0 the GS model's) */
} pb;
static uint16_t pb_gsp;                            /* (--gsprog: its source tag) */
static uint8_t pv[BATCH_V * sizeof(VtxN2)];         /* VtxN or VtxN2 */
static uint16_t pidx[3 * BATCH_V];
static B2Soft psoft[MAX_SOFT];
static uint8_t *rec_buf;
static uint32_t rec_cap;
/* --cenv (kind 3, ff12_cenv.h): the batch names cached meshes' batches instead of carrying vertices */
#define MAX_REF 1024
static CenvRef pref[MAX_REF];
static uint32_t pnref;
static uint64_t c_calls3, c_tris3, c_rec3, c_run3;
static CenvRun prun[CENV_MAX_RUN];                 /* --envsub 2: the record's uniform runs */
static uint32_t pnrun;
static BeNative pu0;                               /* (kind 3: the record's first uniforms; pb.u the current run's) */
/* --envgpu (kind 5, ff12_cenv.h): a lit env item's batches named as kind 3's, each item a run with its uniforms and light */
static CenvRunL prunl[CENV_MAX_RUN];
static BeLit pl_last;                              /* (the current run's light) */
static uint64_t c_calls5, c_tris5, c_rec5, c_run5;
/* --cchar (kind 4, ff12_cchar.h): the batch's sub-draws (a chunk's pass each) and their palettes */
#define MAX_CSUB 64
#define MAX_CPAL (MAX_CSUB * BE_CHAR_PALAVG * 16)   /* (room checked per call) */
static CcSub psub[MAX_CSUB];
static float ppal[MAX_CPAL];
static uint32_t pnsub, pnpal;
static uint64_t c_calls4, c_tris4, c_rec4, c_pal_dd;   /* (c_pal_dd: --b2pal's palettes named, not copied) */

static void ext_reset(float *e) { e[0] = e[2] = 1e30f; e[1] = e[3] = -1e30f; }

/* P2: record h against the last record of its kind (key fields as the GS compares them, then the uniforms) */
static void p2_b2same(const B2Hdr *h)
{
    static B2Hdr prev[6];
    static uint8_t have[6];
    uint32_t k = h->kind > 5 ? 0 : h->kind;
    ff12_p2[P2_B2_ALL + k]++;
    if (have[k]) {
        const B2Hdr *q = &prev[k];
        int key = !memcmp(&h->frame, &q->frame, 11 * 8) && !memcmp(h->r0, q->r0, sizeof h->r0) && h->prim_bits == q->prim_bits &&
                  h->tf == q->tf && h->tf0 == q->tf0 && h->tpad[0] == q->tpad[0] && h->tpad[1] == q->tpad[1];
        if (key) {
            ff12_p2[P2_B2_KEY + k]++;
            if (h->kind != 3 && h->kind != 5 && !memcmp(h->kind == 2 || h->kind == 4 ? (const void *)&h->u2 : (const void *)&h->u,
                        h->kind == 2 || h->kind == 4 ? (const void *)&q->u2 : (const void *)&q->u,
                        h->kind == 2 || h->kind == 4 ? sizeof h->u2 : sizeof h->u)) ff12_p2[P2_B2_UNI + k]++;
        }
    }
    prev[k] = *h;
    have[k] = 1;
}

static void send(void)
{
    if (!pb.n) return;
    V1P_SCOPE(V1P_B2REC);                          /* (--vif1prof: the record made here, its hand-over NATSUB) */
    uint16_t gsp_was = ff12_gsp_src;               /* (--gsprog: the record is its batch's source's) */
    ff12_gsp_src = pb_gsp;
    const uint32_t hb = b2_hdr_bytes((uint32_t)pb.kind);   /* (--b2hdr: the fixed part and the kind's uniforms) */
    uint32_t nb = pb.kind == 3 ? (uint32_t)((hb + pnref * sizeof(CenvRef) + pnrun * sizeof(CenvRun) + 15u) & ~15u)
                : pb.kind == 5 ? (uint32_t)((hb + pnref * sizeof(CenvRef) + pnrun * sizeof(CenvRunL) + 15u) & ~15u)
                : pb.kind == 4 ? (uint32_t)((hb + pnsub * sizeof(CcSub) + pnpal * 4u + 15u) & ~15u)
                               : b2_rec_bytes((uint32_t)pb.kind, pb.nsoft, pb.nv, pb.ni);
    uint8_t *rb = NULL;                            /* --vif1fast (V1F_B2R): the record made in the GS ring itself */
    if (ff12_gs_fwd && ff12_gsq_b2_begin && ff12_v1f(V1F_B2R)) rb = ff12_gsq_b2_begin(nb);
    if (!rb && nb > rec_cap) {
        free(rec_buf);
        rec_cap = nb + 4096;
        rec_buf = malloc(rec_cap);
        if (!rec_buf) { LOG("B2: no memory for a record (%u bytes)\n", nb); abort(); }
    }
    if (!rb) rb = rec_buf;
    if (__builtin_expect(b4_stat, 0) && pb.kind >= 1 && pb.kind <= 5) {   /* (FF12_B4STAT) */
        static BKey lkr[6], lkr0[6];
        static uint32_t lnt[6];
        static BeNative lu[6];
        static BeNative2 lu2[6];
        static int lkind;
        int kd = pb.kind, k2u = kd == 2 || kd == 4;
        b4c_rec[kd]++; b4c_bytes[kd] += nb;
        int sk = !memcmp(&lkr[kd], &pb.kr, sizeof pb.kr) && !memcmp(&lkr0[kd], &pb.kr0, sizeof pb.kr0) && lnt[kd] == pb.ntex;
        int su = k2u ? !memcmp(&lu2[kd], &pb.u2, sizeof pb.u2) : !memcmp(&lu[kd], kd == 3 || kd == 5 ? &pu0 : &pb.u, sizeof pb.u);
        b4c_samek[kd] += (uint64_t)sk; b4c_sameku[kd] += (uint64_t)(sk && su); b4c_consk += (uint64_t)(sk && lkind == kd);
        lkr[kd] = pb.kr; lkr0[kd] = pb.kr0; lnt[kd] = pb.ntex; lkind = kd;
        if (k2u) lu2[kd] = pb.u2; else lu[kd] = kd == 3 || kd == 5 ? pu0 : pb.u;
    }
    B2Hdr *h = (B2Hdr *)rb;
    if (!ff12_b2hdr) memset(h, 0, sizeof *h);
    else { h->pad[0] = h->pad[1] = h->pad[2] = 0; }   /* (--b2hdr: every other field of the fixed part is set below) */
    h->frame = pb.kr.frame; h->zbuf = pb.kr.zbuf; h->test = pb.kr.test; h->alpha = pb.kr.alpha;
    h->scissor = pb.kr.scissor; h->fba = pb.kr.fba; h->pabe = pb.kr.pabe; h->colclamp = pb.kr.colclamp;
    h->tex0 = pb.kr.tex0; h->clamp = pb.kr.clamp; h->texa = pb.kr.texa;
    h->tf = pb.kr.pad; h->tf0 = pb.kr0.pad;        /* (--texfilt) */
    {
        const BKey *a = &pb.kr0;
        uint64_t r0[11] = {a->frame, a->zbuf, a->test, a->alpha, a->scissor, a->fba, a->pabe, a->colclamp, a->tex0, a->clamp, a->texa};
        memcpy(h->r0, r0, sizeof r0);
    }
    h->last_prim = pb.last_prim;
    h->prim_bits = pb.kr.bits;
    h->tpad[0] = pb.kr.fogc; h->tpad[1] = pb.kr.fogf;   /* (--fog: FOGCOL, the FOG register; prim_bits 32 = FGE) */
    h->nv = pb.nv; h->ni = pb.ni; h->ntri = pb.ntri; h->nsoft = pb.nsoft; h->ncalls = (uint32_t)pb.n;
    memcpy(h->ext, pb.ext, sizeof h->ext);
    h->kind = (uint32_t)pb.kind;
    if (pb.kind == 1) h->pad[1] = pb.ntex;      /* (--nenv: kind 1 with a native texture) */
    if (pb.kind == 2 || pb.kind == 4) {            /* (--nchartex: kinds 2 / 4) */
        if (ff12_b2hdr) memcpy(rb + B2H_FIX, &pb.u2, sizeof pb.u2);   /* (--b2hdr: in u's place) */
        else h->u2 = pb.u2;
        h->pad[2] = pb.ntex;
    }
    else h->u = pb.u;
    if (__builtin_expect(ff12_p2cnt, 0) && !ff12_b2hdr) p2_b2same(h);   /* (P2 reads a whole 704-byte header: not with --b2hdr) */
    uint8_t *p = rb + hb;
    const int pf = ff12_ringpldw > 0 && rb != rec_buf;   /* (--ringpldw: the payload copied with PLDW ahead) */
    if (pb.kind == 5) {                            /* (--envgpu, kind 5: the refs, the runs; nsoft 0) */
        h->pad[0] = pnref;
        h->pad[1] = pb.ntex;
        h->pad[2] = pnrun;
        h->u = pu0;
        memcpy(p, pref, pnref * sizeof(CenvRef)); p += pnref * sizeof(CenvRef);
        memcpy(p, prunl, pnrun * sizeof(CenvRunL)); p += pnrun * sizeof(CenvRunL);
        memset(p, 0, (size_t)(rb + nb - p));
        pnref = 0;
        pnrun = 0;
        c_rec5++;
    } else if (pb.kind == 3) {                     /* (kind 3: the refs; nsoft 0) */
        h->pad[0] = pnref;
        h->pad[1] = pb.ntex;
        h->pad[2] = pnrun;                         /* (--envsub 2: the uniform runs after the refs) */
        if (pnrun) h->u = pu0;
        memcpy(p, pref, pnref * sizeof(CenvRef)); p += pnref * sizeof(CenvRef);
        if (pnrun) memcpy(p, prun, pnrun * sizeof(CenvRun));
        pnref = 0;
        pnrun = 0;
        c_rec3++;
    } else if (pb.kind == 4) {                     /* (kind 4: the sub-draws, their palettes; nsoft 0) */
        h->pad[0] = pnsub;
        h->pad[1] = pnpal;
        memcpy(p, psub, pnsub * sizeof(CcSub)); p += pnsub * sizeof(CcSub);
        if (pf) cpy_pf(p, ppal, pnpal * 4u, rb + nb); else memcpy(p, ppal, pnpal * 4u);
        p += pnpal * 4u;
        memset(p, 0, (size_t)(rb + nb - p));
        pnsub = pnpal = 0;
        c_rec4++;
    } else {
        memcpy(p, psoft, pb.nsoft * sizeof(B2Soft)); p += pb.nsoft * sizeof(B2Soft);
        if (pf) {
            cpy_pf(p, pv, pb.nv * b2_vtx_bytes((uint32_t)pb.kind), rb + nb); p += pb.nv * b2_vtx_bytes((uint32_t)pb.kind);
            cpy_pf(p, pidx, pb.ni * 2u, rb + nb);
        } else {
            memcpy(p, pv, pb.nv * b2_vtx_bytes((uint32_t)pb.kind)); p += pb.nv * b2_vtx_bytes((uint32_t)pb.kind);
            memcpy(p, pidx, pb.ni * 2u);
        }
        c_batches++;
        c_verts += pb.nv;
    }
    pb.n = 0;
    V1P_SCOPE(V1P_NATSUB);
    if (rb != rec_buf) ff12_gsq_b2_end();         /* (made in the ring: published) */
    else if (ff12_gs_fwd && ff12_gsq_b2) ff12_gsq_b2(rec_buf, nb);
    else if (ff12_gsp_on) {                        /* (--gsprog on the host: GS work inline) */
        ff12_gsp_switch(pb_gsp);
        ICW(ff12_ic_gs, ff12_ic_n_gs, gs_b2_native(rec_buf));
        ff12_gsp_switch(GSP_OUT);
    } else ICW(ff12_ic_gs, ff12_ic_n_gs, gs_b2_native(rec_buf));
    ff12_gsp_src = gsp_was;
}

static uint64_t c4b[8];                            /* barriers ending a kind-4 batch, by event */
/* a barrier: the queued batch goes to the GS side first (bits: the events) */
static void barrier(unsigned bits)
{
    if (!pb.n) return;
    extern int ff12_nchar_k4join;
    if (ff12_nchar_k4join && bits == (1u << BR_PRIM) && pb.kind == 4 && nreg_pkt == 1 && prim_tag0 == 1) {
        pb.last_prim = br.prim;                    /* (--nchar: a pass's empty PRIM tag; the GS side ends the record
                                                      with this PRIM as it would have after the tag) */
        c4b[7]++;
        return;
    }
    if (bits == (1u << BR_CLUT) && ff12_k4clut > 0 && pb.kind == 4 && !(pb.kr.bits & 16) && k4c_lo <= k4c_hi) {
        uint32_t fbp = (uint32_t)(pb.kr.frame & 511), fbw = (uint32_t)((pb.kr.frame >> 16) & 63);
        uint32_t f0 = fbp, f1 = fbp + (fbw ? fbw : 1) * 8u;   /* (the target's pages, 256 rows of 32-bit pixels) */
        if (k4c_hi <= f0 || k4c_lo >= f1) {        /* (--k4clut: the batch goes on) */
            k4c_n[0]++;
            k4c_lo = 0xFFFFFFFFu; k4c_hi = 0;
            return;
        }
        k4c_n[1]++;
    }
    /* (a CLUT load is otherwise always one: the GS model decides at the load whether the queued batch is drawn first -
       it may draw where the CLUT is read - and it must have the batch queued then) */
    for (int k = 0; k < BR_N; k++) if (bits & (1u << k)) { c_bar[k]++; if (pb.kind == 4) c4b[k]++; break; }
    send();
}

static void stat_log(void)
{
    static uint64_t last;
    if (!b2_stat || hle_frame < last + 600) return;
    last = hle_frame;
    ff12_b2_report();
}

/* ------------------------------------------------------------------ the hooks */
int ff12_b2_init(void)
{
    if (b2_state >= 0) return b2_state;
    const char *e = getenv("FF12_B2");
    int m = ff12_b2_opt >= 0 ? ff12_b2_opt : e ? atoi(e) : FF12_DEF_B2;
    b2_state = m <= 0 ? 0 : m >= 2 ? 2 : 1;
    b2_check = getenv("FF12_B2CHECK") != NULL;
    b2_stat = getenv("FF12_B2STAT") != NULL;
    b4_stat = getenv("FF12_B4STAT") != NULL;
    b4b_init();
    if (b2_state) {
        LOG("B2: --b2 %d: render mode 1%s drawn from the VIF1 side's batch records\n", m,
            b2_state >= 2 ? " and render mode 2" : "");
        ff12_b2_live = 1;
        ext_reset(pb.ext);
    }
    return b2_state;
}

FF12_HOT void ff12_b2_gif(int path, const uint8_t *d, uint32_t nq)
{
    path &= 3;
    BGif *g = &bg[path];
    bar = 0;
    nreg_pkt = prim_tag0 = 0;
    k4c_lo = 0xFFFFFFFFu; k4c_hi = 0;
    if (ff12_v1f(V1F_B2W)) {                       /* --vif1fast: by tags */
        for (uint32_t i = 0; i < nq;) {
            uint32_t m = loop_pass(g, nq - i);
            if (m) { i += m; continue; }
            int tag = !g->active;
            qword(path, d + 16 * (size_t)i);
            i++;
            if (tag) tag_skip(g);
        }
        goto done;
    }
    for (uint32_t i = 0; i < nq;) {
        if (g->active && g->flg >= 2) {            /* IMAGE data: skipped (a transfer: a barrier) */
            uint32_t m = nq - i < g->nloop ? nq - i : g->nloop;
            bar |= 1u << BR_TRX;
            g->nloop -= m;
            if (!g->nloop) g->active = 0;
            i += m;
            continue;
        }
        qword(path, d + 16 * (size_t)i);
        i++;
    }
done:
    c_pk[0][bar == 0]++; c_pk_qw[0][bar == 0] += nq;   /* (GIF packets: register-only or not, with a batch queued) */
    if (bar) barrier(bar);
}

FF12_HOT void ff12_b2_path1(const uint8_t *vu1mem, uint32_t qw)
{
    BGif *g = &bg[1];
    g->active = 0;
    bar = 0;
    nreg_pkt = prim_tag0 = 0;
    k4c_lo = 0xFFFFFFFFu; k4c_hi = 0;
    if (ff12_v1f(V1F_B2W)) {                       /* --vif1fast: by tags (the same 1024-quadword guard) */
        for (uint32_t n = 0; n < 1024;) {
            uint32_t m = loop_pass(g, 1024 - n);
            if (m) {
                n += m;
                qw += m;
                if (!g->active && g->eop) break;
                continue;
            }
            int tag = !g->active;
            qword(1, vu1mem + 16 * (qw & 0x3FF));
            qw++;
            n++;
            if (tag) tag_skip(g);
            if (!g->active && g->eop) break;
        }
        c_pk[1][bar == 0]++;
        if (bar) barrier(bar);
        return;
    }
    for (int guard = 0; guard < 1024; guard++) {
        const uint8_t *q = vu1mem + 16 * (qw & 0x3FF);
        int was_tag = !g->active;
        qword(1, q);
        qw++;
        if (!g->active && g->eop) break;
        (void)was_tag;
    }
    c_pk[1][bar == 0]++;
    if (bar) barrier(bar);
}

/* --uinat2 bit 0 (uinat3 S1a): a native sprite batch's record (ff12_gs.h) in the shadow as ff12_b2_path1 takes the
   a10 expander's packet for it: the A+D registers, PRE's PRIM, the XYZF2 kicks (ADC: 0x0c), the tags' state */
FF12_HOT void ff12_b2_uis(const uint8_t *rec)
{
    BGif *g = &bg[1];
    g->active = 0;
    bar = 0;
    nreg_pkt = prim_tag0 = 0;
    k4c_lo = 0xFFFFFFFFu; k4c_hi = 0;
    GsUisHdr h;
    memcpy(&h, rec, sizeof h);
    const GsUisSpr *sp = (const GsUisSpr *)(const void *)(rec + sizeof h);
    reg(0x47, h.test);
    reg(0x42, h.alpha);
    for (uint32_t i = 0; i < h.n; i++) {
        const GsUisSpr *x = &sp[i];
        reg(0x06, x->tex0);
        reg((int)x->q1r, x->q1d);
        reg(0x14, x->tex1);
        reg(0x00, h.prim);
        reg(0x08, x->clamp);
        for (int v = 0; v < 4; v++) reg((x->adc >> v) & 1u ? 0x0c : 0x04, 0);
    }
    g->nloop = 0; g->eop = 1; g->flg = 0; g->nreg = 13; g->regs = 0x000431431431431eull; g->regi = 0; g->active = 0;
    g->skp = 0; g->kck = 0;                        /* (--vif1fast: tag_skip of the last tag - A+D in it: not passed over) */
    c_pk[1][bar == 0]++;
    if (bar) barrier(bar);
}

void ff12_b2_native_other(uint64_t prim)
{
    br.prim = prim;
    barrier(1u << BR_NATIVE);
}

void ff12_b2_sync(void)
{
    stat_log();
    barrier(1u << BR_SYNC);
}

/* host FF12_B2CHECK (no GS thread): the GS model has taken everything before this call: the same key? */
static void check_key(const BKey *kr, uint32_t attr, int c)
{
    BKey kg;
    memset(&kg, 0, sizeof kg);
    kg.frame = gs_regs.frame[c]; kg.zbuf = gs_regs.zbuf[c]; kg.test = gs_regs.test[c]; kg.alpha = gs_regs.alpha[c];
    kg.scissor = gs_regs.scissor[c]; kg.fba = gs_regs.fba[c]; kg.pabe = gs_regs.pabe; kg.colclamp = gs_regs.colclamp;
    kg.bits = attr & (16 | 64 | 256);
    if (attr & 16) { kg.tex0 = gs_regs.tex0[c]; kg.clamp = gs_regs.clamp[c]; kg.texa = gs_regs.texa; }
    if ((attr & 16) && ff12_texfilt > 0) kg.pad = ff12_tf_class(gs_regs.tex1[c]);
    c_chk++;
    if (memcmp(&kg, kr, sizeof kg) || gs_regs.xyoffset[c] != br.xyoffset[c]) {
        if (c_chk_bad++ < 20)
            LOG("B2CHECK f%llu: the shadow's key differs from the GS model's: FRAME %llx/%llx TEX0 %llx/%llx TEST %llx/%llx "
                "ALPHA %llx/%llx XYOFFSET %llx/%llx\n", (unsigned long long)hle_frame, (unsigned long long)kr->frame,
                (unsigned long long)kg.frame, (unsigned long long)kr->tex0, (unsigned long long)kg.tex0,
                (unsigned long long)kr->test, (unsigned long long)kg.test, (unsigned long long)kr->alpha,
                (unsigned long long)kg.alpha, (unsigned long long)br.xyoffset[c], (unsigned long long)gs_regs.xyoffset[c]);
    }
}

/* the soft boundary of a raw key change under an equal normalised key (ff12_gpu.c key_soft); 0: no room (send) */
static int soft_point(void)
{
    if (pb.nsoft >= MAX_SOFT) return 0;
    B2Soft *sp = &psoft[pb.nsoft++];
    sp->v = pb.nv; sp->i = pb.ni;
    memcpy(sp->ext, pb.ext, sizeof sp->ext);
    ext_reset(pb.ext);
    c_soft++;
    return 1;
}

extern int ff12_nchar_nt_on;                       /* ff12_nchar.c: a native character texture table is open */
int ff12_b2_m2(uint64_t prim, const BeNative2 *u0, const VtxN2 *v, int nv, const uint16_t *idx, int ni)
{
    if (b2_state < 2) return 0;
    br.prim = prim;                                /* (gs_native_vs2 writes PRIM first) */
    if (!ff12_gpu_on || !ff12_gpu_native2_ok() || nv <= 0 || ni < 3 || nv > BATCH_V || ni > 3 * BATCH_V) {
        barrier(1u << BR_NATIVE);
        c_fallback2++;
        FF12_PINK_NOW();
        return 0;
    }
    int type = (int)(prim & 7);
    int ctxt = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1);
    uint32_t attr = (br.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)br.prmode & ~7u) | (uint32_t)type);
    BKey kr, kn;
    key_of(&kr, attr, ctxt);
    kn = kr;
    int norm = ff12_gpu_keynorm_on();
    if (norm) key_norm(&kn);
    if (b2_check && !ff12_gs_fwd) check_key(&kr, attr, ctxt);
    BeNative2 u = *u0;
    int zpsm = (int)((kn.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(br.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((br.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    uint32_t ntex = 0;                             /* (--nchartex: the object's native texture for this TEX0) */
    if ((attr & 16) && ff12_nchar_nt_on) { uint32_t ff12_nchar_ntex(uint64_t); ntex = ff12_nchar_ntex(br.tex0[ctxt]); }
    int go_on = pb.n > 0;                          /* (as ff12_gpu_native2_tris) */
    if (go_on && pb.kind != 2) { go_on = 0; c_end_kind++; }
    else if (go_on && pb.ntex != ntex) { go_on = 0; c_end_key++; }
    else if (go_on && memcmp(&kn, &pb.kn, sizeof kn)) { go_on = 0; c_end_key++; }
    else if (go_on && (pb.nv + (uint32_t)nv > BATCH_V || pb.ni + (uint32_t)ni > 3u * BATCH_V)) { go_on = 0; c_end_room++; }
    else if (go_on && memcmp(&u, &pb.u2, sizeof u)) { go_on = 0; c_end_uni++; }
    if (go_on && norm && memcmp(&kr, &pb.kr, sizeof kr) && !soft_point()) { send(); go_on = 0; }
    if (!go_on) {
        send();
        pb.kind = 2;
        pb.ntex = ntex;
        pb.kn = kn;
        pb.kr0 = kr;
        pb.u2 = u;
        pb.nv = pb.ni = pb.ntri = pb.nsoft = 0;
        pb.keynorm = norm;
        ext_reset(pb.ext);
    }
    pb.kr = kr;
    pb.last_prim = prim;
    uint16_t base = (uint16_t)pb.nv;
    memcpy((VtxN2 *)pv + pb.nv, v, (size_t)nv * sizeof *v);
    pb.nv += (uint32_t)nv;
    for (int i = 0; i < ni; i++) pidx[pb.ni + (uint32_t)i] = (uint16_t)(base + idx[i]);
    pb.ni += (uint32_t)ni;
    for (int i = 0; i < nv; i++) {                 /* the texels sampled (Q = 1) */
        if (v[i].s < pb.ext[0]) pb.ext[0] = v[i].s;
        if (v[i].s > pb.ext[1]) pb.ext[1] = v[i].s;
        if (v[i].t < pb.ext[2]) pb.ext[2] = v[i].t;
        if (v[i].t > pb.ext[3]) pb.ext[3] = v[i].t;
    }
    pb.ntri += (uint32_t)(ni / 3);
    if (!pb.n) pb_gsp = ff12_gsp_src;              /* (--gsprog: the batch is its first call's program's) */
    pb.n++;
    c_calls2++;
    c_tris2 += (uint64_t)(ni / 3);
    return 1;
}

/* --cenv (ff12_cenv.h): a plain env mesh's batches drawn from the cache, as one call of kind 3 - the key and XYOFFSET /
   Z scale as ff12_b2_m1 makes them for its first strip (prim: its PRIM; the strips' CTXT / TME / ABE / FST are the same
   when the shadow's PRMODECONT is 1, the caller's test), joined to the queued kind-3 batch when the raw key, the
   uniforms and room allow (no soft boundary inside one: a raw key change starts a record, the GS side makes the
   boundary between records as it does at a soft one); the S/T extents ext (raw, Q = 1) plus the ST offset. 0 = not
   taken (the caller hands the strips on one by one) */
int ff12_b2_prmodecont(void) { return (int)(br.prmodecont & 1); }
int ff12_b2_cenv(const BeNative *u0, const CenvRef *ref, int nref, uint32_t nv, uint32_t ni, uint64_t prim,
                 uint64_t last_prim, const float ext[4], uint32_t ntex)
{
    if (b2_state < 1 || !ff12_gpu_on || !ff12_gpu_native_ok() || nv > BATCH_V || ni > 3u * BATCH_V || nref > MAX_REF ||
        nref <= 0)
        return 0;
    br.prim = prim;
    int type = (int)(prim & 7);
    int ctxt = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1);
    uint32_t attr = (br.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)br.prmode & ~7u) | (uint32_t)type);
    if (!(attr & 16)) ntex = 0;                    /* (--cenvn: untextured, no texture to name) */
    BKey kr, kn;
    key_of(&kr, attr, ctxt);
    kn = kr;
    int norm = ff12_gpu_keynorm_on();
    if (norm) key_norm(&kn);
    if (b2_check && !ff12_gs_fwd) check_key(&kr, attr, ctxt);
    BeNative u = *u0;
    int zpsm = (int)((kn.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(br.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((br.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    int go_on = pb.n > 0;
    if (go_on && pb.kind != 3) { go_on = 0; c_end_kind++; }
    else if (go_on && pb.ntex != ntex) { go_on = 0; c_end_key++; }
    else if (go_on && memcmp(&kn, &pb.kn, sizeof kn)) { go_on = 0; c_end_key++; }
    else if (go_on && (pb.nv + nv > BATCH_V || pb.ni + ni > 3u * BATCH_V || pnref + (uint32_t)nref > MAX_REF)) { go_on = 0; c_end_room++; }
    int newrun = 0;                                /* --envsub 2: the uniforms alone differ - a run in this record */
    if (go_on && memcmp(&u, &pb.u, sizeof u)) {
        if (pnrun < CENV_MAX_RUN && ff12_gpu_envsub() >= 2 && !memcmp(&kr, &pb.kr, sizeof kr)) newrun = 1;
        else { go_on = 0; c_end_uni++; }
    }
    else if (go_on && memcmp(&kr, &pb.kr, sizeof kr)) go_on = 0;
    if (!go_on) {
        send();
        pb.kind = 3;
        pb.ntex = ntex;
        pb.kn = kn;
        pb.kr0 = kr;
        pb.u = u;
        pu0 = u;
        pb.nv = pb.ni = pb.ntri = pb.nsoft = 0;
        pnref = 0;
        pnrun = 0;
        pb.keynorm = norm;
        ext_reset(pb.ext);
    }
    if (newrun) {
        prun[pnrun].ref0 = pnref;
        prun[pnrun].u = u;
        pnrun++;
        pb.u = u;
        c_run3++;
    }
    pb.kr = kr;
    pb.last_prim = last_prim;
    pb.kver = br_ver;
    br.prim = last_prim;
    memcpy(pref + pnref, ref, (size_t)nref * sizeof *ref);
    pnref += (uint32_t)nref;
    pb.nv += nv;
    pb.ni += ni;
    pb.ntri += ni / 3;
    if (attr & 16) {                               /* (S + offset) / Q with Q = 1, as m1_add */
        float s0 = ext[0] + u.par[1], s1 = ext[1] + u.par[1], t0 = ext[2] + u.par[2], t1 = ext[3] + u.par[2];
        if (s0 < pb.ext[0]) pb.ext[0] = s0;
        if (s1 > pb.ext[1]) pb.ext[1] = s1;
        if (t0 < pb.ext[2]) pb.ext[2] = t0;
        if (t1 > pb.ext[3]) pb.ext[3] = t1;
    }
    if (!pb.n) pb_gsp = ff12_gsp_src;
    pb.n++;
    c_calls3++;
    c_tris3 += ni / 3;
    return 1;
}

/* --envgpu (ff12_cenv.h, envgpu2 2026-11-12): a lit env item's drawn batches from the lit arena, as one call of kind 5 -
   the key and XYOFFSET / Z scale as ff12_b2_cenv makes them for its first strip (prim; the caller checked that its strips'
   attributes are the same), joined to the queued kind-5 record when the raw key and room allow, the item a run with its
   uniforms and light (l); ext: the drawn strips' texels (S/Q, T/Q with the UV scroll, as m1_add makes them). 0 = not
   taken (the caller lights and hands on the strips as before) */
int ff12_b2_lit(const BeNative *u0, const BeLit *l, const CenvRef *ref, int nref, uint32_t nv, uint32_t ni, uint64_t prim,
                uint64_t last_prim, const float ext[4], uint32_t ntex)
{
    if (b2_state < 1 || !ff12_gpu_on || !ff12_gpu_native_ok() || nv > BATCH_V || ni > 3u * BATCH_V || nref > MAX_REF ||
        nref <= 0)
        return 0;
    br.prim = prim;
    int type = (int)(prim & 7);
    int ctxt = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1);
    uint32_t attr = (br.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)br.prmode & ~7u) | (uint32_t)type);
    if (!(attr & 16)) ntex = 0;
    BKey kr, kn;
    key_of(&kr, attr, ctxt);
    kn = kr;
    int norm = ff12_gpu_keynorm_on();
    if (norm) key_norm(&kn);
    if (b2_check && !ff12_gs_fwd) check_key(&kr, attr, ctxt);
    BeNative u = *u0;
    int zpsm = (int)((kn.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(br.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((br.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    int go_on = pb.n > 0;
    if (go_on && pb.kind != 5) { go_on = 0; c_end_kind++; }
    else if (go_on && pb.ntex != ntex) { go_on = 0; c_end_key++; }
    else if (go_on && memcmp(&kn, &pb.kn, sizeof kn)) { go_on = 0; c_end_key++; }
    else if (go_on && (pb.nv + nv > BATCH_V || pb.ni + ni > 3u * BATCH_V || pnref + (uint32_t)nref > MAX_REF ||
                       pnrun >= CENV_MAX_RUN)) { go_on = 0; c_end_room++; }
    else if (go_on && memcmp(&kr, &pb.kr, sizeof kr)) go_on = 0;   /* (a raw key change: a record of its own, as kind 3) */
    if (!go_on) {
        send();
        pb.kind = 5;
        pb.ntex = ntex;
        pb.kn = kn;
        pb.kr0 = kr;
        pb.u = u;
        pu0 = u;
        pb.nv = pb.ni = pb.ntri = pb.nsoft = 0;
        pnref = 0;
        pnrun = 0;
        pb.keynorm = norm;
        ext_reset(pb.ext);
    }
    if (!pnrun || memcmp(&u, &pb.u, sizeof u) || memcmp(l, &pl_last, sizeof *l)) {   /* the item's run */
        CenvRunL *r = &prunl[pnrun++];
        memset(r, 0, sizeof *r);
        r->ref0 = pnref;
        r->u = u;
        r->l = *l;
        pb.u = u;
        pl_last = *l;
        c_run5++;
    }
    pb.kr = kr;
    pb.last_prim = last_prim;
    pb.kver = br_ver;
    br.prim = last_prim;
    memcpy(pref + pnref, ref, (size_t)nref * sizeof *ref);
    pnref += (uint32_t)nref;
    pb.nv += nv;
    pb.ni += ni;
    pb.ntri += ni / 3;
    if (attr & 16) {
        if (ext[0] < pb.ext[0]) pb.ext[0] = ext[0];
        if (ext[1] > pb.ext[1]) pb.ext[1] = ext[1];
        if (ext[2] < pb.ext[2]) pb.ext[2] = ext[2];
        if (ext[3] > pb.ext[3]) pb.ext[3] = ext[3];
    }
    if (!pb.n) pb_gsp = ff12_gsp_src;
    pb.n++;
    c_calls5++;
    c_tris5 += ni / 3;
    return 1;
}

/* --cchar (ff12_cchar.h): a chunk's pass drawn from the character arena, as one call of kind 4 - the key and XYOFFSET /
   Z scale as ff12_b2_m2 makes them; joined to the queued kind-4 batch when the raw key (no soft boundary inside one),
   the uniforms and room allow; the sub-draw carries the chunk id, its palette and skin parameters; ext: the chunk's S/T
   extents (Q = 1, as ff12_b2_m2 takes its vertices') */
int ff12_b2_char_ok(void) { return b2_state >= 2 && ff12_gpu_on && ff12_gpu_char_ok(); }
/* --ncdrop 2 (a check of the GPU drop rule, BeCharSub.clip; default 0): every character sub-draw with the drop rule and
   the box's right edge at the screen's middle (XYOFFSET x + 256) - each triangle with a corner in the right half is not
   drawn, so the characters there vanish (host: the discard, Vita: the user clip plane CLP0) */
int ff12_ncdrop_opt;
/* --silh (ff12_native2.c): the call's target from the register shadow is a light mask's silhouette scratch - FRAME
   1fc / 1f0 / 1c0 (the 64 / 128 / 256 masks), the destination alpha test on with DATM 0, FBA 1, untextured: a draw
   whose colour the mask's DATE sprite overwrites (only the coverage, the alpha MSB, is kept) */
/* --x6cull (ff12_native6e8.c): the attributes (PRIM or PRMODE) and TEX0 a native call with this PRIM draws with, from
   the register shadow; 0: no shadow (B2 off) */
int ff12_b2_attr_tex0(uint64_t prim, uint64_t *attr, uint64_t *tex0)
{
    if (b2_state < 2) return 0;
    int ctxt = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1);
    *attr = (br.prmodecont & 1) ? prim : br.prmode;
    *tex0 = br.tex0[ctxt];
    return 1;
}
int ff12_b2_silh_target(uint64_t prim)
{
    if (b2_state < 2) return 0;
    int ctxt = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1);
    uint64_t attr = (br.prmodecont & 1) ? prim : br.prmode;
    if (attr & 16) return 0;
    uint32_t fbp = (uint32_t)(br.frame[ctxt] & 0x1FF);
    if (fbp != 0x1fc && fbp != 0x1f0 && fbp != 0x1c0) return 0;
    if (((br.test[ctxt] >> 14) & 3) != 1) return 0;
    return (int)(br.fba[ctxt] & 1);
}
static uint64_t c4e[8];                            /* kind 4 joins: none queued, kind, texture, key, raw key, room, uniforms, joined */
void ff12_b2_c4e_log(void) { if (ff12_k4clut > 0) LOG("B2 f%llu: --k4clut: untextured kind-4 batches went on over %llu CLUT loads (ended by %llu: the CLUT in their target)\n", (unsigned long long)hle_frame, (unsigned long long)k4c_n[0], (unsigned long long)k4c_n[1]); LOG("B2 f%llu: kind-4 batches ended by barriers: PRIM %llu, kick %llu, transfer %llu, CLUT %llu, native %llu, sync %llu; PRIM-only tags passed %llu\n", (unsigned long long)hle_frame, (unsigned long long)c4b[0], (unsigned long long)c4b[1], (unsigned long long)c4b[2], (unsigned long long)c4b[3], (unsigned long long)c4b[4], (unsigned long long)c4b[5], (unsigned long long)c4b[7]); LOG("B2 f%llu: kind 4 calls: nothing queued %llu; ended by kind %llu, texture %llu, key %llu, raw key %llu, room %llu, uniforms %llu; joined %llu\n", (unsigned long long)hle_frame, (unsigned long long)c4e[0], (unsigned long long)c4e[1], (unsigned long long)c4e[2], (unsigned long long)c4e[3], (unsigned long long)c4e[4], (unsigned long long)c4e[5], (unsigned long long)c4e[6], (unsigned long long)c4e[7]); }
void ff12_b2_char(uint64_t prim, const BeNative2 *u0, uint32_t id, const float *pal, int nmat, const float skin[4],
                  uint32_t nv, uint32_t ni, const float ext[4], uint32_t ntex, const float clip[4])
{
    br.prim = prim;                                /* (as ff12_b2_m2: the call writes PRIM first) */
    int type = (int)(prim & 7);
    int ctxt = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1);
    uint32_t attr = (br.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)br.prmode & ~7u) | (uint32_t)type);
    BKey kr, kn;
    key_of(&kr, attr, ctxt);
#ifndef HLE_VITA
    {   /* debug FF12_B2CDBG=from:to: each kind-4 call (chars: compare --nchar 1 / 3) */
        static long long f0 = -2, f1;
        if (f0 == -2) { const char *e = getenv("FF12_B2CDBG"); f0 = -1; if (e) { f0 = atoll(e); const char *q = strchr(e, ':'); f1 = q ? atoll(q + 1) : f0 + 2; } }
        if (f0 >= 0 && (long long)hle_frame >= f0 && (long long)hle_frame < f1) {
            uint64_t hp = 0xCBF29CE484222325ull, hu = hp, hk = hp;
            for (int i = 0; i < 16 * (nmat & 0xFF); i++) { uint32_t w; memcpy(&w, pal + i, 4); hp = (hp ^ w) * 0x100000001B3ull; }
            for (size_t i = 0; i < sizeof *u0 / 4; i++) { uint32_t w; memcpy(&w, (const uint32_t *)u0 + i, 4); hu = (hu ^ w) * 0x100000001B3ull; }
            for (size_t i = 0; i < sizeof kr / 4; i++) { uint32_t w; memcpy(&w, (const uint32_t *)&kr + i, 4); hk = (hk ^ w) * 0x100000001B3ull; }
            LOG("B2CDBG f%llu prim %llx nv %u ni %u nmat %d skin %g %g %g %g ntex %u pal %016llx u %016llx key %016llx frame %llx\n",
                (unsigned long long)hle_frame, (unsigned long long)prim, nv, ni, nmat, (double)skin[0], (double)skin[1], (double)skin[2],
                (double)skin[3], ntex, (unsigned long long)hp, (unsigned long long)hu, (unsigned long long)hk, (unsigned long long)br.frame[ctxt]);
        }
    }
#endif
    kn = kr;
    int norm = ff12_gpu_keynorm_on();
    if (norm) key_norm(&kn);
    if (b2_check && !ff12_gs_fwd) check_key(&kr, attr, ctxt);
    BeNative2 u = *u0;
    int cull = (nmat >> 8) & 3;                    /* (--nchar 3: the sub-draw's GPU back-face cull, ff12_gpu_be.h BeCharSub) */
    nmat &= 0xFF;
    int zpsm = (int)((kn.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(br.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((br.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    if (nmat < 1) nmat = 1;
    if (nmat > BE_CHAR_MAXMAT) nmat = BE_CHAR_MAXMAT;
    int go_on = pb.n > 0;
    if (!(attr & 16)) ntex = 0;
    if (!pb.n) c4e[0]++;
    if (go_on && pb.kind != 4) { go_on = 0; c_end_kind++; c4e[1]++; }
    else if (go_on && pb.ntex != ntex) { go_on = 0; c_end_key++; c4e[2]++; }
    else if (go_on && memcmp(&kn, &pb.kn, sizeof kn)) { go_on = 0; c_end_key++; c4e[3]++; }
    else if (go_on && memcmp(&kr, &pb.kr, sizeof kr)) { go_on = 0; c_end_key++; c4e[4]++; }
    else if (go_on && (pnsub >= MAX_CSUB || pnpal + 16u * (uint32_t)nmat > MAX_CPAL || pb.ni + ni > 3u * BATCH_V)) { go_on = 0; c_end_room++; c4e[5]++; }
    else if (go_on && memcmp(&u, &pb.u2, sizeof u)) { go_on = 0; c_end_uni++; c4e[6]++; }
    else if (go_on) c4e[7]++;
    if (!go_on) {
        send();
        pb.kind = 4;
        pb.ntex = ntex;
        pb.kn = kn;
        pb.kr0 = kr;
        pb.u2 = u;
        pb.nv = pb.ni = pb.ntri = pb.nsoft = 0;
        pnsub = pnpal = 0;
        pb.keynorm = norm;
        ext_reset(pb.ext);
    }
    pb.kr = kr;
    pb.last_prim = prim;
    if (__builtin_expect(b4_stat, 0)) {           /* (FF12_B4STAT: the palette the sub-draw before had) */
        b4c_pal_sub++;
        if (pnsub && (psub[pnsub - 1].nmat & 0xFF) == (uint32_t)nmat && !memcmp(ppal + psub[pnsub - 1].pal, pal, 64u * (uint32_t)nmat)) {
            b4c_pal_eq++; b4c_pal_eqb += 64u * (uint32_t)nmat;
        }
    }
    CcSub *sb = &psub[pnsub++];
    sb->id = id; sb->nmat = (uint32_t)nmat | (uint32_t)cull << 8; sb->pal = pnpal; sb->ni = ni;
    memcpy(sb->skin, skin, sizeof sb->skin);
    if (clip) memcpy(sb->clip, clip, sizeof sb->clip);
    else memset(sb->clip, 0, sizeof sb->clip);
    if (ff12_ncdrop_opt == 2 && clip) { sb->clip[0] = u.xf[0] + 256.0f; sb->clip[3] = 1.0f; }   /* (--ncdrop 2: the test) */
    if (__builtin_expect(ff12_p2cnt, 0) && pnsub > 1) {   /* (P2: equal neighbour palettes) */
        const CcSub *pv = &psub[pnsub - 2];
        ff12_p2[P2_B3_ALL]++;
        ff12_p2[P2_B3_EQ] += (pv->nmat & 255u) == (uint32_t)nmat && !memcmp(ppal + pv->pal, pal, 64u * (uint32_t)nmat);
    }
    if (ff12_b2pal > 0 && pnsub > 1 && (psub[pnsub - 2].nmat & 0xFF) == (uint32_t)nmat &&
        !memcmp(ppal + psub[pnsub - 2].pal, pal, 64u * (uint32_t)nmat)) {
        sb->pal = psub[pnsub - 2].pal;             /* (--b2pal: the one before's palette, the same floats) */
        c_pal_dd++;
    } else {
        memcpy(ppal + pnpal, pal, 64u * (uint32_t)nmat);
        pnpal += 16u * (uint32_t)nmat;
    }
    pb.nv += nv;
    pb.ni += ni;
    pb.ntri += ni / 3;
    if (ext[0] < pb.ext[0]) pb.ext[0] = ext[0];
    if (ext[1] > pb.ext[1]) pb.ext[1] = ext[1];
    if (ext[2] < pb.ext[2]) pb.ext[2] = ext[2];
    if (ext[3] > pb.ext[3]) pb.ext[3] = ext[3];
    if (!pb.n) pb_gsp = ff12_gsp_on ? ff12_gsp_prog(0x434841525334ull, 4) : ff12_gsp_src;   /* (--gsprog: kind-4 records
                                                      named CHARS4@4 with their producer - [char], [caster] - not after
                                                      the last VU1 program) */
    pb.n++;
    c_calls4++;
    c_tris4 += ni / 3;
}

static void m1_add(const VtxN *v, int nv, int type, int ntri, uint32_t attr, const BeNative *up);
static int m1_same(uint64_t prim, const BeNative *u0, const VtxN *v, int nv, int type, int ntri, uint32_t attr, int ctxt);
/* --litfast 2 (envrec, ff12_nenv.c draw_lit): a run of strips as one call - its vertices once, its triangles' indices
   (relative to v) and the texels' extents given, so m1_add copies them instead of making them; else as ff12_b2_m1 */
static const uint16_t *m1_ix;
static int m1_ixn;
static const float *m1_ext;
int ff12_b2_m1_ix(uint64_t prim, const BeNative *u0, const VtxN *v, int nv, const uint16_t *ix, int ni, const float ext[4])
{
    m1_ix = ix; m1_ixn = ni; m1_ext = ext;
    int r = ff12_b2_m1(prim, u0, v, nv);
    m1_ix = NULL;
    return r;
}
int ff12_b2_m1(uint64_t prim, const BeNative *u0, const VtxN *v, int nv)
{
    br.prim = prim;                                /* (gs_native_vs writes PRIM first) */
    int type = (int)(prim & 7), ntri = m1_ix ? m1_ixn / 3 : type == 3 ? nv / 3 : nv - 2;
    if (!ff12_gpu_on || !ff12_gpu_native_ok() || nv < 3 || ntri <= 0 || nv > BATCH_V) {
        barrier(1u << BR_NATIVE);                  /* as before (the GS model sets PRIM, draws nothing or all) */
        c_fallback++;
        FF12_PINK_NOW();
        return 0;
    }
    int ctxt = (br.prmodecont & 1) ? (int)((prim >> 9) & 1) : (int)((br.prmode >> 9) & 1);
    uint32_t attr = (br.prmodecont & 1) ? (uint32_t)prim : (((uint32_t)br.prmode & ~7u) | (uint32_t)type);
    /* --vif1fast (V1F_B2K): the last call of this batch had the same PRIM and no register its key or uniforms read
       was written since: its raw / normalised keys and XYOFFSET / Z scale are this call's (key_of / key_norm / the
       compares skipped), and only the program's own uniforms are compared */
    uint32_t ntx = (attr & 16) ? ff12_b2_m1_ntex : 0;   /* (--nenv: a native texture for these vertices) */
    if (pb.n > 0 && pb.kind == 1 && pb.kver == br_ver && pb.last_prim == prim && pb.ntex == ntx && ff12_v1f(V1F_B2K))
        return m1_same(prim, u0, v, nv, type, ntri, attr, ctxt);
    BKey kr, kn;
    key_of(&kr, attr, ctxt);
    kn = kr;
    int norm = ff12_gpu_keynorm_on();
    if (norm) key_norm(&kn);
    if (b2_check && !ff12_gs_fwd) check_key(&kr, attr, ctxt);
    BeNative u = *u0;
    int zpsm = (int)((kn.zbuf >> 24) & 15) | 0x30;
    u.xf[0] = (float)(br.xyoffset[ctxt] & 0xFFFF) / 16.0f;
    u.xf[1] = (float)((br.xyoffset[ctxt] >> 32) & 0xFFFF) / 16.0f;
    u.xf[2] = 0.5f - 1.0f / 64.0f;                 /* as put() */
    u.xf[3] = zpsm == Z24 ? 1.0f / 16777216.0f : (zpsm == Z16 || zpsm == Z16S) ? 1.0f / 65536.0f : 1.0f / 4294967296.0f;
    int go_on = pb.n > 0;
    if (go_on && pb.kind != 1) { go_on = 0; c_end_kind++; }
    else if (go_on && pb.ntex != ntx) { go_on = 0; c_end_key++; }
    else if (go_on && memcmp(&kn, &pb.kn, sizeof kn)) { go_on = 0; c_end_key++; }
    else if (go_on && (pb.nv + (uint32_t)nv > BATCH_V || pb.ni + 3u * (uint32_t)ntri > 3u * BATCH_V)) { go_on = 0; c_end_room++; }
    else if (go_on && memcmp(&u, &pb.u, sizeof u)) { go_on = 0; c_end_uni++; }
    if (go_on && norm && memcmp(&kr, &pb.kr, sizeof kr)) {   /* a raw key change: a soft boundary (ff12_gpu.c key_soft) */
        if (pb.nsoft < MAX_SOFT) {
            B2Soft *s = &psoft[pb.nsoft++];
            s->v = pb.nv; s->i = pb.ni;
            memcpy(s->ext, pb.ext, sizeof s->ext);
            ext_reset(pb.ext);
            c_soft++;
        } else { send(); go_on = 0; }
    }
    if (!go_on) {
        send();
        pb.kind = 1;
        pb.ntex = ntx;
        pb.kn = kn;
        pb.kr0 = kr;
        pb.u = u;
        pb.nv = pb.ni = pb.ntri = pb.nsoft = 0;
        pb.keynorm = norm;
        ext_reset(pb.ext);
    }
    pb.kr = kr;
    pb.last_prim = prim;
    pb.kver = br_ver;
    m1_add(v, nv, type, ntri, attr, &u);
    return 1;
}

/* a render mode 1 call's vertices, indices and extents into the batch */
static void m1_add(const VtxN *v, int nv, int type, int ntri, uint32_t attr, const BeNative *up)
{
    const float par1 = up->par[1], par2 = up->par[2];
    uint16_t base = (uint16_t)pb.nv;
    memcpy((VtxN *)pv + pb.nv, v, (size_t)nv * sizeof *v);
    pb.nv += (uint32_t)nv;
    uint16_t *o = pidx + pb.ni;
    if (m1_ix) {                                   /* (--litfast 2: the indices and extents given) */
        for (int i = 0; i < 3 * ntri; i++) o[i] = (uint16_t)(base + m1_ix[i]);
        pb.ni += 3u * (uint32_t)ntri;
        if (attr & 16) {
            if (m1_ext[0] < pb.ext[0]) pb.ext[0] = m1_ext[0];
            if (m1_ext[1] > pb.ext[1]) pb.ext[1] = m1_ext[1];
            if (m1_ext[2] < pb.ext[2]) pb.ext[2] = m1_ext[2];
            if (m1_ext[3] > pb.ext[3]) pb.ext[3] = m1_ext[3];
        }
        pb.ntri += (uint32_t)ntri;
        if (!pb.n) pb_gsp = ff12_gsp_src;
        pb.n++;
        c_calls++;
        c_tris += (uint64_t)ntri;
        return;
    }
    for (int t = 0; t < ntri; t++, o += 3) {
        if (type == 3) { o[0] = (uint16_t)(base + 3 * t); o[1] = (uint16_t)(base + 3 * t + 1); o[2] = (uint16_t)(base + 3 * t + 2); }
        else if (type == 5) { o[0] = base; o[1] = (uint16_t)(base + t + 1); o[2] = (uint16_t)(base + t + 2); }
        else { o[0] = (uint16_t)(base + t); o[1] = (uint16_t)(base + t + 1); o[2] = (uint16_t)(base + t + 2); }
    }
    pb.ni += 3u * (uint32_t)ntri;
    if (attr & 16)                                 /* the texels sampled (S/Q, T/Q), as ff12_gpu_native_tris */
        for (int i = 0; i < nv; i++) {
            float q = v[i].q != 0.0f ? v[i].q : 1.0f, s = (v[i].s + par1) / q, t = (v[i].t + par2) / q;
            if (s < pb.ext[0]) pb.ext[0] = s;
            if (s > pb.ext[1]) pb.ext[1] = s;
            if (t < pb.ext[2]) pb.ext[2] = t;
            if (t > pb.ext[3]) pb.ext[3] = t;
        }
    pb.ntri += (uint32_t)ntri;
    if (!pb.n) pb_gsp = ff12_gsp_src;
    pb.n++;
    c_calls++;
    c_tris += (uint64_t)ntri;
}

/* ff12_b2_m1 when the last call's keys hold (see there): the same decisions, counters and batch */
static int m1_same(uint64_t prim, const BeNative *u0, const VtxN *v, int nv, int type, int ntri, uint32_t attr, int ctxt)
{
    if (b2_check && !ff12_gs_fwd) check_key(&pb.kr, attr, ctxt);
    int go_on = 1;
    if (pb.nv + (uint32_t)nv > BATCH_V || pb.ni + 3u * (uint32_t)ntri > 3u * BATCH_V) { go_on = 0; c_end_room++; }
    else if (memcmp(u0, &pb.u, offsetof(BeNative, xf))) { go_on = 0; c_end_uni++; }   /* (xf: pb.u's, the same registers) */
    if (!go_on) {
        BeNative u = *u0;
        memcpy(u.xf, pb.u.xf, sizeof u.xf);
        send();
        pb.kind = 1;                               /* (kn: as it is) */
        pb.kr0 = pb.kr;
        pb.u = u;
        pb.nv = pb.ni = pb.ntri = pb.nsoft = 0;
        ext_reset(pb.ext);
    }
    (void)prim;
    m1_add(v, nv, type, ntri, attr, &pb.u);
    return 1;
}

void ff12_b2_report(void)
{
    if (!b2_state) return;
    LOG("B2 f%llu: render mode 1: %llu calls, %llu triangles in %llu batch records (%.1f calls each, %llu vertices); "
        "not taken %llu; batches ended by key %llu, uniforms %llu, room %llu; soft boundaries %llu; barriers: %s %llu, "
        "%s %llu, %s %llu, %s %llu, %s %llu, %s %llu (CLUT loads passed %llu)%s\n",
        (unsigned long long)hle_frame, (unsigned long long)c_calls, (unsigned long long)c_tris,
        (unsigned long long)c_batches, c_batches ? (double)c_calls / (double)c_batches : 0.0, (unsigned long long)c_verts,
        (unsigned long long)c_fallback, (unsigned long long)c_end_key, (unsigned long long)c_end_uni,
        (unsigned long long)c_end_room, (unsigned long long)c_soft, br_name[0], (unsigned long long)c_bar[0], br_name[1],
        (unsigned long long)c_bar[1], br_name[2], (unsigned long long)c_bar[2], br_name[3], (unsigned long long)c_bar[3],
        br_name[4], (unsigned long long)c_bar[4], br_name[5], (unsigned long long)c_bar[5],
        (unsigned long long)c_clut_pass, b2_check ? "" : "");
    LOG("B2 f%llu: render mode 2: %llu passes, %llu triangles, not taken %llu; batches ended by kind %llu\n",
        (unsigned long long)hle_frame, (unsigned long long)c_calls2, (unsigned long long)c_tris2,
        (unsigned long long)c_fallback2, (unsigned long long)c_end_kind);
    if (c_calls3)
        LOG("B2 f%llu: --cenv (kind 3): %llu items, %llu triangles in %llu records (uniform runs inside them %llu)\n", (unsigned long long)hle_frame,
            (unsigned long long)c_calls3, (unsigned long long)c_tris3, (unsigned long long)c_rec3, (unsigned long long)c_run3);
    if (c_calls5)
        LOG("B2 f%llu: --envgpu (kind 5): %llu lit items, %llu triangles in %llu records (%llu runs)\n", (unsigned long long)hle_frame,
            (unsigned long long)c_calls5, (unsigned long long)c_tris5, (unsigned long long)c_rec5, (unsigned long long)c_run5);
    if (c_calls4)
        LOG("B2 f%llu: --cchar (kind 4): %llu chunk passes, %llu triangles in %llu records; --b2pal %d: palettes named %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)c_calls4, (unsigned long long)c_tris4, (unsigned long long)c_rec4, ff12_b2pal, (unsigned long long)c_pal_dd);
    LOG("B2 f%llu: GIF packets register-only %llu (%llu qw), others %llu (%llu qw); PATH1 kicks register-only %llu, "
        "others %llu\n", (unsigned long long)hle_frame, (unsigned long long)c_pk[0][1], (unsigned long long)c_pk_qw[0][1],
        (unsigned long long)c_pk[0][0], (unsigned long long)c_pk_qw[0][0], (unsigned long long)c_pk[1][1],
        (unsigned long long)c_pk[1][0]);
    if (b4_stat) {
        char l[640];
        int o = snprintf(l, sizeof l, "B4STAT f%llu: header %u bytes; records / KB / same keys / same keys+uniforms by kind:",
                         (unsigned long long)hle_frame, (unsigned)sizeof(B2Hdr));
        for (int k = 1; k <= 5 && o < (int)sizeof l - 80; k++)
            o += snprintf(l + o, sizeof l - o, " k%d %llu / %llu / %llu / %llu;", k, (unsigned long long)b4c_rec[k],
                          (unsigned long long)(b4c_bytes[k] >> 10), (unsigned long long)b4c_samek[k], (unsigned long long)b4c_sameku[k]);
        LOG("%s same key as the record just before %llu; kind-4 sub-draws %llu, palette = the one before %llu (%llu KB)\n", l,
            (unsigned long long)b4c_consk, (unsigned long long)b4c_pal_sub, (unsigned long long)b4c_pal_eq, (unsigned long long)(b4c_pal_eqb >> 10));
    }
    if (b2_check)
        LOG("B2CHECK f%llu: %llu calls checked, %llu with a key differing from the GS model's\n",
            (unsigned long long)hle_frame, (unsigned long long)c_chk, (unsigned long long)c_chk_bad);
}
