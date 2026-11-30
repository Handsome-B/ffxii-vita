/* ff12_dronce.h - --dronce N (lane MENU3 2026-11-29, default 0; exact): a target's draws replaced by one copy of another
 * target that the same draws made. Included by ff12_gpu_gxm.c (after its drawing helpers, before draw_any): it uses
 * the back-end's own state (draw_any_, dr_save, the batch-state globals, mz_on) and hooks draw_any, the target reads /
 * writes / frees / displays and the texture writes / frees.
 *
 * The in-game menu and the license board draw the SAME stream (same draws, vertices, state, textures) into both frame
 * buffers every present (lane MENU --fbcen: GS FBP 000 and 070; --gspskip fb:070 bound tester +6.6 pt, board +47 before
 * MN3). Here, while the back-end's scenes are 1x (--msaamenu's menu frames, or no MSAA):
 *  - A RECORD of a target begins at a draw that writes every channel of every pixel of an axis-aligned rectangle (two
 *    triangles on its corners, no blend / alpha test / DATE / pass 2, no depth use, sampling no target): the pixels it
 *    surely writes (centres strictly inside it, within the scissor) are G, and the ones it may write must be G too (no
 *    centre on its edges). Each later GS draw into the target is appended: its BeDraw (rt cleared, zb cleared when its
 *    depth is unused), a copy of its vertices and indices, the write generation of each texture it samples (tex, pal,
 *    pidx: BeTex.wgen, given at creation and bumped by every write; BeTex.pgen, bumped by every be_tex_pal) and the
 *    pixels it may write (vertex box within the scissor). Anything else that changes the target - a draw that cannot be
 *    recorded (native / character / env / water batches, a draw sampling a target, depth tests or writes, internal draws),
 *    a be_rt_write, its free - ends the record's use (ok 0) until its next rectangle draw.
 *  - B: a rectangle draw into another target equal to a record's first entry, the record's target A of the same size and
 *    still holding exactly what its entries drew, begins a HOLD: B's draws are not drawn while each equals A's entry at
 *    the same position (state, vertex / index bytes, texture generations). The hold ends at the first thing that needs B
 *    (a draw into B that differs, a draw into A, a read / write / free of A or B, a texture write or free a held draw
 *    samples, a draw sampling B, the display of any target): if every entry of A's record was matched and every entry's
 *    pixels lie inside G, B's pixels in G are made by ONE copy of A's (bit 0: a copy draw - B's scene with one textured
 *    rectangle, point-sampled texel for pixel, the target's own alpha kept, as self_copy's GPU copy; bit 1: a GXM transfer
 *    after the GPU is done, sceGxmTransferCopy then sceGxmTransferFinish); B's pixels outside G were not drawn by them,
 *    A's record is cloned as B's. Otherwise the held draws are drawn now, in their order (from the record's copies), and
 *    B is recorded on from there.
 *  - A draw into a third target that samples B during a hold (the menu's 512x16 strip copies into 333c) samples A instead
 *    when what it may read (its texel box + 2) lies inside G and no entry of A's record after the hold's position may
 *    write there: those pixels of A hold what B's would at that point. Else the hold ends first.
 * Exact: B ends with the bytes its own draws would make (the same operations on the same inputs from the same first
 * rectangle); the draws held are drawn later than their arrival only against other targets' draws, which neither sample
 * B nor are sampled by them (a held draw samples no target; a draw sampling B ends the hold or is served by A). bit 2
 * (DEBUG check, slow): a hold that would copy draws B normally instead and, for the first 48, reads A, B and a copy
 * draw's result back and counts differing pixels in G ("DRONCE check" lines: A==B and copy==B must be 0). bit 3: census
 * lines (DRONCE ... first events) and the hook's own time in the stats line. Counted in the "GPU --dronce" stats line. */
#ifdef HLE_VITA
int ff12_dronce = 17;
#else
int ff12_dronce;
#endif
/* the back-end's part (ff12_gpu_gxm.c defines DO_GXM; the host GL back-end includes this file as a census only: DO_SIM,
   nothing held, copied or replayed - each hold's would-be end and the copies it would make are counted) */
#ifdef DO_GXM
#define DO_SIM 0
#define DO_NOW() ((uint64_t)sceKernelGetProcessTimeWide())
#define DO_PLAIN() (!du2 && !dr_char && !dr_i32 && !dr_lit && !dr_w && !dr_ws && !dr_s7 && !dr_vp1 && !gq_int && !ff12_fb_cur)
#define DO_FLUSHQ() do { if (fd_n) fd_flush(1); if (gq_n) gq_flush(6); sq_flush(); } while (0)
#define DO_WANT() (ff12_gpu_msaa < 2 || !mz_on)
#define DO_TPAL(t) ((t)->pal)
#else
#define DO_SIM 1
#endif
int ff12_dronce_lf = -1;                           /* --droncelog F (census): every event logged in frames F..F+5 */
#define DO_LOGW (__builtin_expect(ff12_dronce_lf >= 0, 0) && (long long)hle_frame >= ff12_dronce_lf && (long long)hle_frame < ff12_dronce_lf + 6)                                   /* (declared with DOW_* and the hooks' prototypes near the top) */
#define DO_SLOTS 2
#define DO_MINPX (256 * 224)                       /* records only of targets this big (the frames, not strips) */
#define DO_MAXD 2048                               /* entries a record */
#define DO_VB (1024u * 1024u)                      /* vertex + index bytes a record */
typedef struct {
    BeDraw d;                                      /* rt NULL; zb NULL (its depth unused) */
    uint32_t vo, vb, io;                           /* vertices / indices in the record's data (io: n * 2 bytes) */
    int n, hasi;
    uint32_t gen[3], pg;                           /* tex / pal / pidx write generations; tex's palette generation */
    uint64_t ch[3], ph;                            /* their content hashes (BeTex.chash, 0 unknown); tex's palette's */
    uint32_t tdim[3];                              /* their sizes and formats */
    uint8_t hp;                                    /* tex has a hardware palette */
    uint32_t xwg;                                  /* the target it samples (tex_rt, never its own): BeRt.do_wg then */
    int16_t p[4];                                  /* the pixels it may write: x0 y0 x1 y1 (ends exclusive) */
} DoEnt;
typedef struct {
    BeRt *rt;                                      /* NULL: free */
    int n, ok, ing;                                /* entries; the target holds what they drew; every entry inside g (and
                                                      its depth use inside gz) */
    int zst;                                       /* the depth buffer: 0 no entry used one yet, 1 zb's pixels gz written
                                                      by an entry (ALWAYS, a rectangle) before any other entry used it */
    BeZb *zb;
    int16_t gz[4];
    int nm;                                        /* strip copies made from the target while recorded (DoMemo) */
    struct DoMemo *m;
    uint32_t top, use;                             /* data bytes used; last use (LRU) */
    int16_t g[4];                                  /* the first entry's sure pixels */
    DoEnt *e;
    uint8_t *v;
} DoRec;
/* a draw that copied part of the recorded target into another target D, overwriting all of D, when the record had k
   entries: a draw into a target of D's size equal to it but sampling the hold's B at the same position is made as a
   copy of D (while D is unchanged: BeRt.do_wg) - D holds what that draw would write (the menus' 512x16 strips) */
#define DO_MAXM 4
#define DO_MVB 1024
struct DoMemo { int k, n, hasi; BeDraw d; BeRt *dst; uint32_t wg, vb; uint8_t v[DO_MVB]; };
static struct DoMemo do_mm[DO_SLOTS][DO_MAXM];
static DoRec dor[DO_SLOTS];
static int do_mem, do_busy;                        /* memory: 0 not yet, 1 there, -1 none; our own draws (do_act: on now, 1x scenes) */
static BeRt *do_b;                                 /* the hold's target (NULL: none) */
static int do_ref, do_k;                           /* the record it follows; draws held */
static BeZb *do_hzb[DO_MAXD];                      /* (the held draws' own depth buffers, unused but kept on a replay) */
static BeTex *do_htx[DO_MAXD][3];                  /* (the held draws' own textures: equal to the record's by content) */
static DoEnt do_hid[DO_MAXD];
static BeRt *do_hrt[4];                            /* (targets the held draws sample: a change to one ends the hold) */
static int do_nhrt;
static int do_hrt_has(const BeRt *r) { for (int i = 0; i < do_nhrt; i++) if (do_hrt[i] == r) return 1; return 0; }                      /* (their identity when held: generations, hashes - do_tset) */
static uint32_t do_use;
static BeDraw do_rd;                               /* (a redirected draw sampling A) */
static uint64_t cnt_do[24], cnt_dow[DOW_N], cnt_do_us[4];   /* see do_stats */

static void do_drop_all(void) { for (int s = 0; s < DO_SLOTS; s++) dor[s].rt = NULL; }
static int do_alloc(void)
{
    if (do_mem) return do_mem > 0;
    for (int s = 0; s < DO_SLOTS; s++) {
        dor[s].e = malloc(sizeof(DoEnt) * DO_MAXD);
        dor[s].v = malloc(DO_VB);
        if (!dor[s].e || !dor[s].v) {
            LOG("GPU --dronce: no memory for its records (%u KB) - off\n",
                (unsigned)((sizeof(DoEnt) * DO_MAXD + DO_VB) * DO_SLOTS >> 10));
            do_mem = -1;
            return 0;
        }
    }
    for (int s = 0; s < DO_SLOTS; s++) dor[s].m = do_mm[s];
    LOG("GPU --dronce %d: records %d x (%d draws, %u KB of vertices), %u KB (BeDraw %u bytes)\n", ff12_dronce, DO_SLOTS,
        DO_MAXD, DO_VB >> 10, (unsigned)((sizeof(DoEnt) * DO_MAXD + DO_VB) * DO_SLOTS >> 10), (unsigned)sizeof(BeDraw));
    do_mem = 1;
    return 1;
}
static DoRec *do_rec_of(const BeRt *r)
{
    for (int s = 0; s < DO_SLOTS; s++) if (dor[s].rt == r) return &dor[s];
    return NULL;
}
static int do_slot_for(const BeRt *r, int not)    /* (a slot for r's record: r's own, a free one, the oldest) */
{
    int best = -1;
    for (int s = 0; s < DO_SLOTS; s++) if (s != not && dor[s].rt == r) return s;
    for (int s = 0; s < DO_SLOTS; s++) if (s != not && !dor[s].rt) return s;
    for (int s = 0; s < DO_SLOTS; s++) if (s != not && (best < 0 || dor[s].use - dor[best].use > 0x80000000u)) best = s;
    return best;
}

/* the pixel spans: sure = centres strictly inside (a, b); may = centres in [a, b] */
static inline int do_sfirst(float a) { int i = (int)floorf(a - 0.5f); while ((float)i + 0.5f <= a) i++; return i; }
static inline int do_send(float b) { int i = (int)ceilf(b - 0.5f); while ((float)i + 0.5f >= b) i--; return i + 1; }
static inline int do_mfirst(float a) { return (int)ceilf(a - 0.5f); }
static inline int do_mend(float b) { return (int)floorf(b - 0.5f) + 1; }
static inline int do_fin(float x) { return x > -8192.0f && x < 8192.0f; }   /* (NaN too) */
static void do_clip(const BeDraw *d, const BeRt *r, int *p)   /* p within the scissor and the target */
{
    int x0 = 0, y0 = 0, x1 = r->w, y1 = r->h;
    if (d->sw > 0 && d->sh > 0) {
        if (d->sx > x0) x0 = d->sx;
        if (d->sy > y0) y0 = d->sy;
        if (d->sx + d->sw < x1) x1 = d->sx + d->sw;
        if (d->sy + d->sh < y1) y1 = d->sy + d->sh;
    }
    if (p[0] < x0) p[0] = x0;
    if (p[1] < y0) p[1] = y0;
    if (p[2] > x1) p[2] = x1;
    if (p[3] > y1) p[3] = y1;
    if (p[2] < p[0]) p[2] = p[0];
    if (p[3] < p[1]) p[3] = p[1];
}
/* the pixels a GS draw may write (its vertices' box: all nv of them) */
static void do_box(const BeDraw *d, const BeRt *r, const Vtx *q, int nv, int *p)
{
    const int w1 = d->rv || d->atl || d->fog == 3;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    int all = 0;
    for (int i = 0; i < nv && !all; i++) {
        float w = w1 ? 1.0f : q[i].w;
        if (!(w > 0.0f)) { all = 1; break; }
        float x = q[i].x / w, y = q[i].y / w;
        if (!do_fin(x) || !do_fin(y)) { all = 1; break; }
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    if (all || nv <= 0) { p[0] = 0; p[1] = 0; p[2] = r->w; p[3] = r->h; }
    else { p[0] = do_mfirst(x0); p[1] = do_mfirst(y0); p[2] = do_mend(x1); p[3] = do_mend(y1); }
    do_clip(d, r, p);
}
/* the draw (already found recordable) writes every pixel of an axis-aligned rectangle; g: its sure pixels (= the ones
   it may write) */
static int do_rect(const BeDraw *d, const BeRt *r, const Vtx *q, int nv, const uint16_t *idx, int n, int16_t *g);
static int do_over(const BeDraw *d, const BeRt *r, const Vtx *q, int nv, const uint16_t *idx, int n, int16_t *g)
{
    if (d->blend || (d->cmask & 15) != 15 || d->atest[0] > 0.5f || d->pass2 || d->date || d->onepass) return 0;
    return do_rect(d, r, q, nv, idx, n, g);
}
/* two triangles (vertices k[0..5]) cover an axis-aligned rectangle whose sure pixels are the ones they may cover (g) */
static int do_quad1(const BeDraw *d, const BeRt *r, const Vtx *q, int nv, const int *k, int16_t *g)
{
    const int w1 = d->rv || d->atl || d->fog == 3;
    for (int i = 0; i < 6; i++) if (k[i] < 0 || k[i] >= nv || (!w1 && q[k[i]].w != 1.0f)) return 0;
    float x0 = q[k[0]].x, x1 = x0, y0 = q[k[0]].y, y1 = y0;
    for (int i = 1; i < 6; i++) {
        const Vtx *p = &q[k[i]];
        if (p->x < x0) x0 = p->x;
        if (p->x > x1) x1 = p->x;
        if (p->y < y0) y0 = p->y;
        if (p->y > y1) y1 = p->y;
    }
    if (!(x1 > x0 && y1 > y0) || !do_fin(x0) || !do_fin(x1) || !do_fin(y0) || !do_fin(y1)) return 0;
    int miss[2];
    for (int t = 0; t < 2; t++) {                  /* (cpd_over's test: corners only, the two lack opposite corners) */
        int seen = 0;
        for (int i = 0; i < 3; i++) {
            const Vtx *p = &q[k[3 * t + i]];
            int cx = p->x == x0 ? 0 : p->x == x1 ? 1 : -1, cy = p->y == y0 ? 0 : p->y == y1 ? 1 : -1;
            if (cx < 0 || cy < 0) return 0;
            seen |= 1 << (cy * 2 + cx);
        }
        if (seen == 7) miss[t] = 3; else if (seen == 11) miss[t] = 2; else if (seen == 13) miss[t] = 1;
        else if (seen == 14) miss[t] = 0; else return 0;
    }
    if ((miss[0] ^ miss[1]) != 3) return 0;
    int s[4] = {do_sfirst(x0), do_sfirst(y0), do_send(x1), do_send(y1)};
    int m[4] = {do_mfirst(x0), do_mfirst(y0), do_mend(x1), do_mend(y1)};
    do_clip(d, r, s);
    do_clip(d, r, m);
    if (memcmp(s, m, sizeof s) || s[2] <= s[0] || s[3] <= s[1]) return 0;
    for (int i = 0; i < 4; i++) g[i] = (int16_t)s[i];
    return 1;
}
/* the draw's triangles - pairs forming quads (a sprite list, up to 64) - cover an axis-aligned rectangle exactly: each
   quad's sure pixels are the ones it may cover, the quads do not overlap and their areas sum to their box's (g) */
#define DO_MAXQ 64
static int do_rect(const BeDraw *d, const BeRt *r, const Vtx *q, int nv, const uint16_t *idx, int n, int16_t *g)
{
    if (n < 6 || n % 6 || n / 6 > DO_MAXQ) return 0;
    const int nq = n / 6;
    int16_t b[DO_MAXQ][4];
    long area = 0;
    for (int t = 0; t < nq; t++) {
        int k[6];
        for (int i = 0; i < 6; i++) k[i] = idx ? idx[6 * t + i] : 6 * t + i;
        if (!do_quad1(d, r, q, nv, k, b[t])) return 0;
        area += (long)(b[t][2] - b[t][0]) * (b[t][3] - b[t][1]);
        for (int u = 0; u < t; u++)
            if (b[u][0] < b[t][2] && b[t][0] < b[u][2] && b[u][1] < b[t][3] && b[t][1] < b[u][3]) return 0;
        if (!t) memcpy(g, b[0], sizeof b[0]);
        else {
            if (b[t][0] < g[0]) g[0] = b[t][0];
            if (b[t][1] < g[1]) g[1] = b[t][1];
            if (b[t][2] > g[2]) g[2] = b[t][2];
            if (b[t][3] > g[3]) g[3] = b[t][3];
        }
    }
    return area == (long)(g[2] - g[0]) * (g[3] - g[1]);
}
static inline int do_in(const int16_t *p, const int16_t *g)   /* p inside g (an empty p is) */
{
    return p[2] <= p[0] || p[3] <= p[1] || (p[0] >= g[0] && p[1] >= g[1] && p[2] <= g[2] && p[3] <= g[3]);
}
static inline uint32_t do_tgen(const BeTex *t) { return t ? t->wgen : 0; }
static inline uint32_t do_tdim(const BeTex *t) { return t ? (uint32_t)t->w | (uint32_t)t->h << 14 | (uint32_t)t->fmt << 28 : 0; }
/* the entry's textures := tex, pal, pidx (identity, generations, content hashes) */
static void do_tset(DoEnt *e, BeTex *tx, BeTex *pl, BeTex *pi)
{
    BeTex *t[3] = {tx, pl, pi};
    e->d.tex = tx; e->d.pal = pl; e->d.pidx = pi;
    for (int i = 0; i < 3; i++) { e->gen[i] = do_tgen(t[i]); e->ch[i] = t[i] ? t[i]->chash : 0; e->tdim[i] = do_tdim(t[i]); }
    e->pg = tx ? tx->pgen : 0;
    e->hp = tx && DO_TPAL(tx);
    e->ph = e->hp ? tx->phash : 0;
}
/* the entry's texture i and t hold the same texels (and palette): the same object unchanged, or equal content hashes */
static int do_teq(const DoEnt *e, int i, const BeTex *t)
{
    const BeTex *et = i == 0 ? e->d.tex : i == 1 ? e->d.pal : e->d.pidx;
    if (!t || !et) return t == et;
    if (et == t && e->gen[i] == t->wgen && (i || e->pg == t->pgen)) return 1;
    if (!e->ch[i] || e->ch[i] != t->chash || e->tdim[i] != do_tdim(t)) return 0;
    if (i) return 1;
    if (e->hp != (DO_TPAL(t) != NULL)) return 0;
    return !e->hp || (e->ph && e->ph == t->phash);
}
/* recordable: a GS draw whose result depends only on its state, vertices, textures and the target's own pixels */
static int do_norm(const BeDraw *d, BeDraw *o)
{
    if (d->tex_rt == d->rt || d->pal_rt || d->nrun > 1 || d->run || d->runu || d->runl || d->dof || d->dofu || d->shuf)
        return 0;                                  /* (another target sampled: recordable while it is unchanged) */
    if (d->zb && (d->sten || d->sten2)) return 0;
    const int zu = d->zb && (d->zwrite || !(d->depth == DT_OFF || d->depth == DT_ALWAYS || d->depth == DT_NEVER));
    *o = *d;
    o->rt = NULL;
    o->zb = zu ? d->zb : NULL;                     /* (kept where its depth is used: compared as the same buffer) */
    return 1;
}
/* entry j's part of R's copy conditions: inside g; its depth use inside the pixels an earlier entry wrote first */
static void do_scan(DoRec *R, const BeRt *r, int j)
{
    const DoEnt *e = &R->e[j];
    if (j && !do_in(e->p, R->g)) R->ing = 0;
    if (!e->d.zb) return;
    if (!R->zst) {
        int16_t gz[4];
        if (e->d.depth == DT_ALWAYS && e->d.zwrite &&
            do_rect(&e->d, r, (const Vtx *)(const void *)(R->v + e->vo), (int)(e->vb / sizeof(Vtx)),
                    e->hasi ? (const uint16_t *)(const void *)(R->v + e->io) : NULL, e->n, gz)) {
            R->zst = 1; R->zb = e->d.zb;
            memcpy(R->gz, gz, sizeof gz);
        } else R->ing = 0;
    } else if (e->d.zb != R->zb || !do_in(e->p, R->gz)) R->ing = 0;
}
static int do_eq(const DoRec *R, const DoEnt *e, const BeDraw *nd, const void *v, size_t vb, const uint16_t *idx, int n)
{
    if (e->vb != vb || e->n != n || e->hasi != (idx != NULL)) return 0;
    if (!do_teq(e, 0, nd->tex) || !do_teq(e, 1, nd->pal) || !do_teq(e, 2, nd->pidx)) return 0;
    if (nd->tex_rt && nd->tex_rt->do_wg != e->xwg) return 0;
    BeDraw x = e->d, y = *nd;
    x.tex = x.pal = x.pidx = y.tex = y.pal = y.pidx = NULL;
    if (memcmp(&x, &y, sizeof y)) return 0;
    cnt_do[9] += vb + (idx ? (size_t)n * 2 : 0);
    if (memcmp(R->v + e->vo, v, vb)) return 0;
    if (idx && memcmp(R->v + e->io, idx, (size_t)n * 2)) return 0;
    return 1;
}
/* append the draw to R (0: no room) */
static int do_put(DoRec *R, const BeDraw *nd, const BeRt *r, const void *v, size_t vb, const uint16_t *idx, int n)
{
    size_t ib = idx ? (size_t)n * 2 : 0;
    size_t need = ALIGN(vb, 16) + ALIGN(ib, 16);
    if (R->n >= DO_MAXD || R->top + need > DO_VB) return 0;
    DoEnt *e = &R->e[R->n];
    e->d = *nd;
    e->vo = R->top; e->vb = (uint32_t)vb;
    memcpy(R->v + R->top, v, vb);
    R->top += (uint32_t)ALIGN(vb, 16);
    e->io = R->top;
    if (idx) { memcpy(R->v + R->top, idx, ib); R->top += (uint32_t)ALIGN(ib, 16); }
    e->n = n; e->hasi = idx != NULL;
    do_tset(e, nd->tex, nd->pal, nd->pidx);
    e->xwg = nd->tex_rt ? nd->tex_rt->do_wg : 0;
    int p[4];
    do_box(nd, r, (const Vtx *)R->v + e->vo / sizeof(Vtx), (int)(vb / sizeof(Vtx)), p);
    for (int i = 0; i < 4; i++) e->p[i] = (int16_t)p[i];
    do_scan(R, r, R->n);
    R->n++;
    cnt_do[1]++; cnt_do[10] += need;
    return 1;
}
/* T := R's first k entries, as the record of r */
static void do_clone(int t, int s, int k, BeRt *r)
{
    DoRec *T = &dor[t], *R = &dor[s];
    uint32_t top = 0;
    if (k > 0) {
        const DoEnt *l = &R->e[k - 1];
        top = l->hasi ? l->io + (uint32_t)ALIGN((size_t)l->n * 2, 16) : l->vo + (uint32_t)ALIGN(l->vb, 16);
    }
    memcpy(T->e, R->e, sizeof(DoEnt) * (size_t)k);
    memcpy(T->v, R->v, top);
    T->rt = r; T->n = k; T->ok = 1; T->top = top; T->use = ++do_use;
    memcpy(T->g, R->g, sizeof T->g);
    T->ing = 1; T->zst = 0; T->zb = NULL;
    for (int j = 0; j < k; j++) do_scan(T, r, j);
    T->nm = 0;
    for (int i = 0; i < R->nm; i++) if (R->m[i].k <= k) T->m[T->nm++] = R->m[i];
    cnt_do[11] += top + sizeof(DoEnt) * (size_t)k;
}
static void do_draw_ent(const DoRec *R, const DoEnt *e, BeRt *r, BeZb *zb, BeTex *const *tx)
{
    BeDraw dd = e->d;
    dd.rt = r; dd.zb = zb;
    dd.tex = tx[0]; dd.pal = tx[1]; dd.pidx = tx[2];
#ifdef DO_GXM
    draw_any_(&dd, R->v + e->vo, e->vb, e->hasi ? (const uint16_t *)(const void *)(R->v + e->io) : NULL, e->n, NULL, 0);
#else
    (void)R; (void)dd;
#endif
}
static void do_clone_held(int t, int s, int k, BeRt *b)   /* (the clone with the held draws' own textures) */
{
    do_clone(t, s, k, b);
    for (int j = 0; j < k; j++) {
        DoEnt *e = &dor[t].e[j];
        const DoEnt *h = &do_hid[j];
        e->d.tex = do_htx[j][0]; e->d.pal = do_htx[j][1]; e->d.pidx = do_htx[j][2];
        memcpy(e->gen, h->gen, sizeof e->gen); memcpy(e->ch, h->ch, sizeof e->ch); memcpy(e->tdim, h->tdim, sizeof e->tdim);
        e->pg = h->pg; e->ph = h->ph; e->hp = h->hp;
    }
}
static void do_replay_(void)                       /* the held draws drawn (B recorded from them on) */
{
    BeRt *b = do_b;
    const int s = do_ref, k = do_k;
    do_b = NULL;
    int t = do_slot_for(b, s);
    if (t >= 0) do_clone_held(t, s, k, b);
#ifdef DO_GXM
    DrSave ds;
    dr_save(&ds);
    const int fbc = ff12_fb_cur;
    ff12_fb_cur = 0;
    do_busy = 1;
    for (int j = 0; j < k; j++) do_draw_ent(&dor[s], &dor[s].e[j], b, do_hzb[j], do_htx[j]);
    do_busy = 0;
    ff12_fb_cur = fbc;
    dr_restore(&ds);
#endif
    cnt_do[4] += (uint64_t)k;
}
static void do_quad(Vtx *q, const int16_t *g)
{
    const float X0 = g[0], Y0 = g[1], X1 = g[2], Y1 = g[3];
    const float c[6][2] = {{X0, Y0}, {X1, Y0}, {X0, Y1}, {X1, Y0}, {X1, Y1}, {X0, Y1}};
    for (int i = 0; i < 6; i++) {
        memset(&q[i], 0, sizeof q[i]);
        q[i].x = c[i][0]; q[i].y = c[i][1];
        q[i].c[0] = q[i].c[1] = q[i].c[2] = 255; q[i].c[3] = 128;
        q[i].s = c[i][0]; q[i].t = c[i][1]; q[i].q = 1.0f; q[i].w = 1.0f;
    }
}
static void do_copy_draw(BeRt *dst, BeRt *src, const int16_t *g)   /* (self_copy's GPU copy: texel for pixel, alpha kept) */
{
    BeDraw d;
    memset(&d, 0, sizeof d);
    d.rt = dst; d.tex_rt = src; d.cmask = 15;
    d.sx = g[0]; d.sy = g[1]; d.sw = g[2] - g[0]; d.sh = g[3] - g[1];
    d.tsize[0] = d.tsize[2] = (float)src->w; d.tsize[1] = d.tsize[3] = (float)src->h;
    d.toff[2] = 128.0f; d.toff[3] = 1.0f;
    d.mode[0] = 1.0f; d.mode[1] = 1.0f; d.mode[2] = 1.0f; d.mode[3] = 5.0f;   /* DECAL + alpha, texel coords, clamp */
    d.afix = -1.0f;
    Vtx q[6];
    do_quad(q, g);
#ifdef DO_GXM
    DrSave ds;
    dr_save(&ds);
    const int fbc = ff12_fb_cur;
    ff12_fb_cur = 0;
    do_busy = 1;                                   /* (not gq_int: --gp4's queue must see it sample src) */
    draw_any_(&d, q, sizeof q, NULL, 6, NULL, 0);
    do_busy = 0;
    ff12_fb_cur = fbc;
    dr_restore(&ds);
#endif
}
static int do_ncheck;
static void do_check(BeRt *a, BeRt *b, const int16_t *g)   /* (bit 2, DEBUG: A == B, copy == B in g) */
{
    if (DO_SIM) return;
    static BeRt *scr;
    if (scr && (scr->w != b->w || scr->h != b->h)) { be_rt_free(scr); scr = NULL; }
    do_busy = 1;
    if (!scr) scr = be_rt_new(b->w, b->h);
    const int w = g[2] - g[0], h = g[3] - g[1];
    uint32_t *pa = malloc((size_t)w * h * 4), *pb = malloc((size_t)w * h * 4), *pc = malloc((size_t)w * h * 4);
    if (scr && pa && pb && pc) {
        do_busy = 0;
        do_copy_draw(scr, a, g);
        do_busy = 1;
        be_rt_read(a, g[0], g[1], w, h, pa);
        be_rt_read(b, g[0], g[1], w, h, pb);
        be_rt_read(scr, g[0], g[1], w, h, pc);
        uint64_t dab = 0, dcb = 0, dabrgb = 0;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            dab += pa[i] != pb[i]; dcb += pc[i] != pb[i];
            dabrgb += (pa[i] & 0xFFFFFFu) != (pb[i] & 0xFFFFFFu);
        }
        cnt_do[12]++; cnt_do[13] += dab != 0; cnt_do[14] += dcb != 0;
        LOG("DRONCE check f%llu: %dx%d g %d %d %d %d (%d draws): A==B %llu px differ (rgb %llu), copy==B %llu px differ\n",
            (unsigned long long)hle_frame, b->w, b->h, g[0], g[1], g[2], g[3], do_k, (unsigned long long)dab,
            (unsigned long long)dabrgb, (unsigned long long)dcb);
    }
    free(pa); free(pb); free(pc);
    do_busy = 0;
}
static int do_nfree;
static void do_free_deferred(void);
#define DO_FAILS 16                                /* holds in a row drawn after all: then off for DO_COOL displays (x2 up
                                                      to x16 for each back-off with no copy since) */
#define DO_COOL 60
static int do_fail, do_nback;
/* a hold that ends at draw k after k equal draws: when A's draws from k on (none using depth) write only inside U (their
   pixels' box) and U is small, B's pixels outside U are A's (copies of the rest of G), and inside U the held draws that
   reach U are drawn clipped to it - B then holds what its first k draws made, and goes on drawing (1: done) */
static uint64_t cnt_dop[4];                        /* partial ends, held draws drawn clipped, copy rectangles, refused */
static int do_partial(void)
{
    DoRec *R = &dor[do_ref];
    BeRt *b = do_b, *a = R->rt;
    const int k = do_k;
    if (!(ff12_dronce & 1) || (ff12_dronce & 4) || !R->ok || !R->ing || !a || k < 2 || k >= R->n) return 0;
    int16_t u[4] = {R->g[2], R->g[3], R->g[0], R->g[1]};
    for (int j = k; j < R->n; j++) {
        const DoEnt *e = &R->e[j];
        if (e->d.zb) { cnt_dop[3]++; return 0; }
        if (e->p[2] <= e->p[0] || e->p[3] <= e->p[1]) continue;
        if (e->p[0] < u[0]) u[0] = e->p[0];
        if (e->p[1] < u[1]) u[1] = e->p[1];
        if (e->p[2] > u[2]) u[2] = e->p[2];
        if (e->p[3] > u[3]) u[3] = e->p[3];
    }
    const int16_t *g = R->g;
    if (u[2] <= u[0] || u[3] <= u[1]) { u[0] = u[2] = g[0]; u[1] = u[3] = g[1]; }   /* (nothing after k drew: all A's) */
    const long ga = (long)(g[2] - g[0]) * (g[3] - g[1]), ua = (long)(u[2] - u[0]) * (u[3] - u[1]);
    if (ua * 4 > ga) { cnt_dop[3]++; return 0; }
    cnt_dop[0]++;
    do_b = NULL;
    const int s = do_ref;
    int t = do_slot_for(b, s);
    if (t >= 0) do_clone_held(t, s, k, b);
    const int16_t rc[4][4] = {{g[0], g[1], g[2], u[1]}, {g[0], u[3], g[2], g[3]}, {g[0], u[1], u[0], u[3]}, {u[2], u[1], g[2], u[3]}};
    for (int i = 0; i < 4; i++)
        if (rc[i][2] > rc[i][0] && rc[i][3] > rc[i][1]) { if (!DO_SIM) do_copy_draw(b, a, rc[i]); cnt_dop[2]++; }
    if (ua > 0) {
#ifdef DO_GXM
        DrSave ds;
        dr_save(&ds);
        const int fbc = ff12_fb_cur;
        ff12_fb_cur = 0;
        do_busy = 1;
#endif
        for (int j = 0; j < k; j++) {
            const DoEnt *e = &dor[s].e[j];
            if (e->p[0] >= u[2] || e->p[2] <= u[0] || e->p[1] >= u[3] || e->p[3] <= u[1]) continue;
            cnt_dop[1]++;
#ifdef DO_GXM
            BeDraw dd = e->d;
            int x0 = u[0], y0 = u[1], x1 = u[2], y1 = u[3];
            if (dd.sw > 0 && dd.sh > 0) {
                if (dd.sx > x0) x0 = dd.sx;
                if (dd.sy > y0) y0 = dd.sy;
                if (dd.sx + dd.sw < x1) x1 = dd.sx + dd.sw;
                if (dd.sy + dd.sh < y1) y1 = dd.sy + dd.sh;
            }
            if (x1 <= x0 || y1 <= y0) continue;
            dd.sx = x0; dd.sy = y0; dd.sw = x1 - x0; dd.sh = y1 - y0;
            dd.rt = b; dd.zb = do_hzb[j];
            dd.tex = do_htx[j][0]; dd.pal = do_htx[j][1]; dd.pidx = do_htx[j][2];
            draw_any_(&dd, dor[s].v + e->vo, e->vb, e->hasi ? (const uint16_t *)(const void *)(dor[s].v + e->io) : NULL,
                      e->n, NULL, 0);
#endif
        }
#ifdef DO_GXM
        do_busy = 0;
        ff12_fb_cur = fbc;
        dr_restore(&ds);
#endif
    }
    cnt_do[6] += (uint64_t)k;
    return 1;
}
static void do_resolve(int why)                    /* the hold ends: one copy when complete, else the draws */
{
    if (!do_b) return;
    uint64_t t0 = (ff12_dronce & 8) ? DO_NOW() : 0;
    do_nhrt = 0;
    DoRec *R = &dor[do_ref];
    BeRt *b = do_b, *a = R->rt;
    const int full = R->ok && a && do_k == R->n && R->ing;
    static int nlog;
    if (DO_LOGW || ((ff12_dronce & 8) && nlog++ < 60))
        LOG("DRONCE f%llu: hold on %p (%dx%d) ends (why %d): %d of %d draws matched, record ok %d inside %d: %s\n",
            (unsigned long long)hle_frame, (void *)b, b->w, b->h, why, do_k, R->n, R->ok, R->ing, full ? "copy" : "drawn");
    cnt_dow[why < DOW_N ? why : DOW_N - 1]++;
    if (!full && do_partial()) do_fail = do_nback = 0;
    else if (!full) {
        do_replay_(); cnt_do[3]++;
        if (++do_fail >= DO_FAILS) {               /* (copies do not happen here: off for a while - the board's fades;
                                                      longer each time no copy came between) */
            do_cool = DO_COOL << (do_nback < 4 ? do_nback : 4); do_nback++; do_fail = 0; cnt_do[22]++;
            do_drop_all();
        }
    }
    else if ((do_fail = do_nback = 0), ff12_dronce & 4) {     /* (DEBUG check: drawn, then compared) */
        const int k = do_k;
        int16_t g[4];
        memcpy(g, R->g, sizeof g);
        do_replay_();
        do_k = k;
        if (do_ncheck++ < 48) do_check(a, b, g);
        cnt_do[5]++;
    } else {
        const int s = do_ref, k = do_k;
        do_b = NULL;
#ifdef DO_GXM
        if (ff12_dronce & 2) {                     /* bit 1: a GXM transfer once the GPU is done */
            DO_FLUSHQ();                           /* (draws held by the other queues drawn first) */
            if (srt == a || srt == b) hle_gxm_close_scene();
            finish(FW_SELF);
            const int16_t *g = R->g;
            int e = sceGxmTransferCopy((uint32_t)(g[2] - g[0]), (uint32_t)(g[3] - g[1]), 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
                                       SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, a->mem, g[0], g[1],
                                       a->w * 4, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, b->mem, g[0],
                                       g[1], b->w * 4, NULL, 0, NULL);
            if (e < 0) {
                for (int y = g[1]; y < g[3]; y++)
                    memcpy((uint32_t *)b->mem + (size_t)y * b->w + g[0], (const uint32_t *)a->mem + (size_t)y * a->w + g[0],
                           (size_t)(g[2] - g[0]) * 4);
                cnt_do[15]++;
            } else sceGxmTransferFinish();
        } else
#endif
        if (!DO_SIM) do_copy_draw(b, a, R->g);
        int t = do_slot_for(b, s);
        if (t >= 0) do_clone_held(t, s, k, b);
        cnt_do[2]++; cnt_do[6] += (uint64_t)k;
    }
    if (t0) cnt_do_us[1] += DO_NOW() - t0;
    if (do_nfree && !do_b) do_free_deferred();     /* (textures the held draws sampled) */
}
/* the reads a draw sampling B may make (its texel box + 2, as --scshare's): 0 none known */
static int do_smp(const BeDraw *d, const Vtx *q, int nv, int16_t *p)
{
    const int fst = d->mode[2] > 0.5f;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int i = 0; i < nv; i++) {
        float w = d->fog != 3 && !d->rv && !d->atl && q[i].w > 0.0f ? q[i].w : 1.0f, x, y;
        if (fst) { x = q[i].s / w + d->toff[0]; y = q[i].t / w + d->toff[1]; }
        else {
            if (!(q[i].q > 0.0f)) return 0;
            x = q[i].s / q[i].q * d->tsize[0] + d->toff[0]; y = q[i].t / q[i].q * d->tsize[1] + d->toff[1];
        }
        if (!do_fin(x) || !do_fin(y)) return 0;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    if (nv <= 0) return 0;
    p[0] = (int16_t)floorf(x0 - 2.0f); p[1] = (int16_t)floorf(y0 - 2.0f);
    p[2] = (int16_t)ceilf(x1 + 2.0f); p[3] = (int16_t)ceilf(y1 + 2.0f);
    return 1;
}
static inline int do_meet(const int16_t *a, const int16_t *b)
{
    return a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
}
/* bit 3 census: every 32nd display's draw stream as runs per target - t<k>:<draws> and the run's first draw's class
   (O a rectangle overwrite, R samples a target, N native / batch state, Z depth test, W depth write, B blend, A alpha
   test, T textured, - other) - and the classes of the unrecordable draws ("DRSEQ" lines, the first 80) */
static char do_sq[3072];
static int do_sql, do_sqon, do_sqn, do_sqk, do_sqc[8];
static const BeRt *do_sqrt[8];
static int do_sqi(const BeRt *r)
{
    for (int i = 0; i < 8; i++) if (do_sqrt[i] == r) return i;
    for (int i = 0; i < 8; i++) if (!do_sqrt[i]) { do_sqrt[i] = r; return i; }
    return 7;
}
static void do_seq(const BeDraw *d, int gs, int ok, int over, const void *v, size_t vbytes, const uint16_t *idx, int n)
{
    static const BeRt *last;
    if (!do_sqon) return;
    char c = over ? 'O' : (d->tex_rt || d->pal_rt) ? 'R' : !gs ? 'N' : (d->zb && d->zwrite) ? 'W' :
             (d->zb && d->depth != DT_OFF && d->depth != DT_ALWAYS) ? 'Z' : d->blend ? 'B' : d->atest[0] > 0.5f ? 'A' :
             d->tex ? 'T' : '-';
    if (!ok) do_sqc[c == 'R' ? 0 : c == 'N' ? 1 : 2]++;
    if (d->rt != last || !do_sql) {
        if (last && do_sql < (int)sizeof do_sq - 16) do_sql += snprintf(do_sq + do_sql, sizeof do_sq - do_sql, "%d ", do_sqk);
        last = d->rt; do_sqk = 0;
        if (do_sql < (int)sizeof do_sq - 16)
            do_sql += snprintf(do_sq + do_sql, sizeof do_sq - do_sql, "t%d(%dx%d)%c:", do_sqi(d->rt), d->rt->w, d->rt->h, c);
        if (do_sql < (int)sizeof do_sq - 200 && gs && v) {   /* (the run's first draw: its shape) */
            int p[4], sm[4] = {0, 0, 0, 0};
            int16_t s16[4];
            const int nv = (int)(vbytes / sizeof(Vtx));
            do_box(d, d->rt, (const Vtx *)v, nv, p);
            if (d->tex_rt && do_smp(d, (const Vtx *)v, nv, s16)) for (int i = 0; i < 4; i++) sm[i] = s16[i];
            const Vtx *q = (const Vtx *)v;
            do_sql += snprintf(do_sq + do_sql, sizeof do_sq - do_sql,
                               "{n%d v%d i%d b%d m%x a%d z%d/%d w%.2f px%d,%d,%d,%d%s%d smp%d,%d,%d,%d} ", n, nv, idx != NULL,
                               d->blend, d->cmask, d->atest[0] > 0.5f, d->zb ? d->depth : -1, d->zwrite,
                               nv ? (double)q[0].w : 0.0, p[0], p[1], p[2], p[3], d->tex_rt ? " src t" : " ",
                               d->tex_rt ? do_sqi(d->tex_rt) : -1, sm[0], sm[1], sm[2], sm[3]);
        }
    }
    do_sqk++;
}
static void do_seq_present(void)
{
    if (do_sqon && do_sqn < 80) {
        do_sqn++;
        for (int o = 0; o < do_sql; o += 700)
            LOG("DRSEQ f%llu +%d: %.700s\n", (unsigned long long)hle_frame, o, do_sq + o);
        LOG("DRSEQ f%llu: end %d | not recordable: samples a target %d, native %d, other %d\n", (unsigned long long)hle_frame,
            do_sqk, do_sqc[0], do_sqc[1], do_sqc[2]);
    }
    static unsigned np;
    do_sqon = (ff12_dronce & 8) && (++np & 31) == 0;
    do_sql = 0; do_sq[0] = 0; do_sqk = 0;
    memset(do_sqc, 0, sizeof do_sqc);
}
static int do_mnorm(const BeDraw *d, BeDraw *o)
{
    if (d->pal_rt || d->nrun > 1 || d->run || d->runu || d->runl || d->dof || d->dofu || d->shuf || d->zb) return 0;
    *o = *d;
    o->rt = NULL; o->tex_rt = NULL;
    return 1;
}
/* the draw (into r, sampling R's target) as a memo of R at its position k (1: stored) */
static int do_mput(DoRec *R, const BeDraw *d, BeRt *r, const void *v, size_t vb, const uint16_t *idx, int n, int k)
{
    BeDraw o;
    int16_t g[4];
    const size_t ib = idx ? (size_t)n * 2 : 0;
    if (vb + ib > DO_MVB || !do_mnorm(d, &o) ||
        !do_over(d, r, (const Vtx *)v, (int)(vb / sizeof(Vtx)), idx, n, g) || g[0] || g[1] || g[2] != r->w || g[3] != r->h)
        return 0;
    int w = 0;                                     /* (stale memos - their target changed since - and this one's older
                                                      self go; then the oldest when full) */
    for (int i = 0; i < R->nm; i++) {
        const struct DoMemo *e = &R->m[i];
        if (!e->dst || e->dst->do_wg != e->wg || e->dst == r ||
            (e->k == k && e->n == n && e->vb == vb && !memcmp(&e->d, &o, sizeof o) && !memcmp(e->v, v, vb))) continue;
        if (w != i) R->m[w] = R->m[i];
        w++;
    }
    R->nm = w;
    if (R->nm == DO_MAXM) { memmove(&R->m[0], &R->m[1], sizeof R->m[0] * (DO_MAXM - 1)); R->nm--; }
    struct DoMemo *m = &R->m[R->nm++];
    m->k = k; m->n = n; m->hasi = idx != NULL; m->d = o; m->dst = r; m->wg = r->do_wg; m->vb = (uint32_t)vb;
    memcpy(m->v, v, vb);
    if (idx) memcpy(m->v + vb, idx, ib);
    return 1;
}
/* a memo of R at the hold's position equal to the draw (into r, sampling B): its target, else NULL */
static BeRt *do_mfind(const DoRec *R, const BeDraw *d, const BeRt *r, const void *v, size_t vb, const uint16_t *idx, int n)
{
    BeDraw o;
    if (!do_mnorm(d, &o)) return NULL;
    for (int i = 0; i < R->nm; i++) {
        const struct DoMemo *m = &R->m[i];
        if (m->k != do_k || m->n != n || m->hasi != (idx != NULL) || m->vb != vb || !m->dst ||
            m->dst->do_wg != m->wg || m->dst->w != r->w || m->dst->h != r->h || memcmp(&m->d, &o, sizeof o) ||
            memcmp(m->v, v, vb) || (idx && memcmp(m->v + vb, idx, (size_t)n * 2))) continue;
        return m->dst;
    }
    return NULL;
}
/* draw_any's hook: 1 = the draw is held (not drawn now); *dp may be replaced (a draw sampling B served by A) */
static int do_hook(const BeDraw **dp, const void *v, size_t vbytes, const uint16_t *idx, int n, const BeNative *u,
                   int placed)
{
    const BeDraw *d = *dp;
    BeRt *r = d->rt;
    if (do_busy || !r || n <= 0 || do_cool) return 0;
    uint64_t t0 = (ff12_dronce & 8) ? DO_NOW() : 0;
    int ret = 0;
    BeDraw nd;
    const int gs = !u && DO_PLAIN() && (placed == 0 || placed == 1) && v && vbytes % sizeof(Vtx) == 0 &&
                   vbytes >= sizeof(Vtx);
    const int ok = gs && do_norm(d, &nd);
    cnt_do[0]++;
    r->do_wg++;
    if (__builtin_expect(do_sqon, 0)) {
        int16_t g_[4];
        do_seq(d, gs, ok, ok && do_over(&nd, r, (const Vtx *)v, (int)(vbytes / sizeof(Vtx)), idx, n, g_), v, vbytes, idx, n);
    }
    if (do_b) {
        DoRec *R = &dor[do_ref];
        if (r != do_b && do_hrt_has(r)) do_resolve(DOW_SMP);   /* (a target a held draw samples changes) */
        const int other = do_b && r != do_b && r != R->rt && !(d->zb && R->zst && d->zb == R->zb);
        if (!do_b) ;
        else if (r == do_b) {
            if (ok && do_k < R->n && do_eq(R, &R->e[do_k], &nd, v, vbytes, idx, n) &&
                (!d->tex_rt || do_hrt_has(d->tex_rt) || do_nhrt < 4)) {
                if (d->tex_rt && !do_hrt_has(d->tex_rt)) do_hrt[do_nhrt++] = d->tex_rt;
                do_htx[do_k][0] = d->tex; do_htx[do_k][1] = d->pal; do_htx[do_k][2] = d->pidx;
                do_tset(&do_hid[do_k], d->tex, d->pal, d->pidx);
                do_hzb[do_k++] = d->zb;
                ret = !DO_SIM;
                goto out;
            }
            if (DO_LOGW && ok && do_k < R->n) {    /* (census: what differs) */
                const DoEnt *e = &R->e[do_k];
                const uint8_t *x = (const uint8_t *)&e->d, *y = (const uint8_t *)&nd;
                int so = -1, vo = -1;
                for (int i = 0; i < (int)sizeof nd && so < 0; i++) if (x[i] != y[i]) so = i;
                if (e->vb == vbytes) for (int i = 0; i < (int)vbytes && vo < 0; i++) if (R->v[e->vo + i] != ((const uint8_t *)v)[i]) vo = i;
                LOG("DRONCE f%llu: draw %d differs: vb %u/%u n %d/%d i %d/%d gens %u/%u %u/%u %u/%u pg %u/%u state byte %d "
                    "(%02x/%02x; zb %d) vertex byte %d (Vtx %d field %d)\n", (unsigned long long)hle_frame, do_k, e->vb,
                    (unsigned)vbytes, e->n, n, e->hasi, idx != NULL, e->gen[0], do_tgen(nd.tex), e->gen[1], do_tgen(nd.pal),
                    e->gen[2], do_tgen(nd.pidx), e->pg, nd.tex ? nd.tex->pgen : 0, so, so >= 0 ? x[so] : 0, so >= 0 ? y[so] : 0,
                    (int)offsetof(BeDraw, zb), vo, vo >= 0 ? vo / 32 : -1, vo >= 0 ? vo % 32 : -1);
            }
            do_resolve(ok ? DOW_DIFF : DOW_NOGS);
        } else if (r == R->rt) do_resolve(DOW_A);
        else if (d->zb && R->zst && d->zb == R->zb) do_resolve(DOW_Z);   /* (its depth buffer: the held draws' first) */
        else if (DO_LOGW && other && d->tex_rt == do_b && !do_mfind(R, d, r, v, vbytes, idx, n)) {
            BeDraw o;
            int mn = do_mnorm(d, &o);
            for (int i = 0; i < R->nm; i++) {
                const struct DoMemo *m = &R->m[i];
                LOG("DRONCE f%llu: strip into %p (%dx%d) at %d: memo %d k %d n %d/%d vb %u/%u dst %p wg %u/%u state %d verts %d\n",
                    (unsigned long long)hle_frame, (void *)r, r->w, r->h, do_k, i, m->k, m->n, n, m->vb, (unsigned)vbytes,
                    (void *)m->dst, m->dst ? m->dst->do_wg : 0, m->wg, mn ? !memcmp(&m->d, &o, sizeof o) : -1,
                    m->vb == vbytes ? !memcmp(m->v, v, vbytes) : -1);
            }
            if (!R->nm) LOG("DRONCE f%llu: strip into %p at %d: the record has no memos (gs %d)\n", (unsigned long long)hle_frame,
                            (void *)r, do_k, gs);
        }
        if (other && d->tex_rt == do_b && gs && do_mfind(R, d, r, v, vbytes, idx, n)) {   /* (a strip: A's copy of it) */
            BeRt *src = do_mfind(R, d, r, v, vbytes, idx, n);
            const int16_t gall[4] = {0, 0, (int16_t)r->w, (int16_t)r->h};
            if (src != r) {                        /* (r now holds that strip too: the memo names r) */
                if (!DO_SIM) do_copy_draw(r, src, gall);
                cnt_do[7]++;
                (void)do_mput(R, d, r, v, vbytes, idx, n, do_k);
            }
            else { r->do_wg--; cnt_do[19]++; }   /* (it holds that already: nothing to draw, still unchanged) */
            DoRec *X = do_rec_of(r);
            if (X) X->ok = 0;
            ret = !DO_SIM;
            goto out;
        } else if (other && (d->tex_rt == do_b || d->pal_rt == do_b)) {
            int16_t p[4];
            int cov = d->tex_rt == do_b && d->pal_rt != do_b && gs && R->ok && R->rt && R->rt->w == do_b->w &&
                      R->rt->h == do_b->h && do_smp(d, (const Vtx *)v, (int)(vbytes / sizeof(Vtx)), p) &&
                      p[0] >= R->g[0] && p[1] >= R->g[1] && p[2] <= R->g[2] && p[3] <= R->g[3];
            for (int j = do_k; j < R->n && cov; j++) if (do_meet(R->e[j].p, p)) cov = 0;
            if (cov) {                             /* (A's pixels there are B's now) */
                do_rd = *d;
                do_rd.tex_rt = R->rt;
                if (!DO_SIM) *dp = &do_rd;
                cnt_do[7]++;
            } else do_resolve(DOW_SMP);
        }
    }
    if (gs && d->tex_rt && d->tex_rt != r && !do_b) {   /* (a copy out of a recorded target: a memo) */
        DoRec *S = do_rec_of(d->tex_rt);
        if (S && S->ok && do_mput(S, d, r, v, vbytes, idx, n, S->n)) cnt_do[18]++;
    }
    {   /* the record of r */
        DoRec *X = do_rec_of(r);
        int16_t g[4];
        const int nv = (int)(vbytes / sizeof(Vtx));
        if (ok && r->w * r->h >= DO_MINPX && do_over(&nd, r, (const Vtx *)v, nv, idx, n, g)) {   /* (frame-sized targets) */
            int s = -1;
            if (ff12_dronce & 7)
                for (int i = 0; i < DO_SLOTS; i++) {
                    const DoRec *S = &dor[i];
                    if (S->rt && S->rt != r && S->ok && S->n > 0 && S->rt->w == r->w && S->rt->h == r->h &&
                        !memcmp(S->g, g, sizeof g) && do_eq(S, &S->e[0], &nd, v, vbytes, idx, n) &&
                        (s < 0 || S->use - dor[s].use < 0x80000000u)) s = i;
                }
            if (X) X->rt = NULL;                   /* (its pixels are about to be replaced) */
            if (s >= 0) {
                DO_FLUSHQ();                       /* (draws the other queues hold are drawn before anything held here) */
                do_b = r; do_ref = s; do_k = 1; do_hzb[0] = d->zb;
                do_htx[0][0] = d->tex; do_htx[0][1] = d->pal; do_htx[0][2] = d->pidx;
                do_tset(&do_hid[0], d->tex, d->pal, d->pidx);
                dor[s].use = ++do_use;
                cnt_do[8]++;
                static int nlog;
                if (DO_LOGW || ((ff12_dronce & 8) && nlog++ < 40))
                    LOG("DRONCE f%llu: hold on %p (%dx%d) after the record of %p (%d draws), g %d %d %d %d\n",
                        (unsigned long long)hle_frame, (void *)r, r->w, r->h, (void *)dor[s].rt, dor[s].n, g[0], g[1], g[2], g[3]);
                ret = !DO_SIM;
                goto out;
            }
            int t = do_slot_for(r, -1);
            DoRec *T = &dor[t];
            T->rt = r; T->n = 0; T->ok = 1; T->ing = 1; T->top = 0; T->use = ++do_use; T->zst = 0; T->zb = NULL; T->nm = 0;
            memcpy(T->g, g, sizeof g);
            if (!do_put(T, &nd, r, v, vbytes, idx, n)) T->rt = NULL;
            static int nlog;
            if (DO_LOGW || ((ff12_dronce & 8) && nlog++ < 40))
                LOG("DRONCE f%llu: record of %p (%dx%d) begins, g %d %d %d %d\n", (unsigned long long)hle_frame, (void *)r, r->w,
                    r->h, g[0], g[1], g[2], g[3]);
        } else if (X && X->ok) {
            if (!ok || !do_put(X, &nd, r, v, vbytes, idx, n)) {
                X->ok = 0;
                cnt_do[ok ? 16 : 17]++;
                static int nlog;
                if (DO_LOGW || ((ff12_dronce & 8) && nlog++ < 40))
                    LOG("DRONCE f%llu: record of %p ends after %d draws: %s (tex_rt %d pal_rt %d zb %d depth %d zwrite %d "
                        "native %d placed %d nrun %d dof %d shuf %d fb %d int %d)\n", (unsigned long long)hle_frame, (void *)r,
                        X->n, ok ? "full" : "a draw it cannot record", d->tex_rt != NULL, d->pal_rt != NULL, d->zb != NULL,
                        d->depth, d->zwrite, u != NULL || !DO_PLAIN(), placed, d->nrun, d->dof, d->shuf, 0, 0);
            }
        }
    }
out:
    if (t0) cnt_do_us[0] += DO_NOW() - t0;
    return ret;
}
/* a target read (r) / written / freed / displayed */
static void do_rt_ev(BeRt *r, int why)
{
    if (do_busy || do_mem <= 0) return;
    if (do_b) {
        const BeRt *a = dor[do_ref].rt;
        if (why == DOW_DISP || r == do_b || (r == a && why != DOW_RD) || (why != DOW_RD && do_hrt_has(r))) do_resolve(why);
    }
    if (why == DOW_WR) r->do_wg++;
    if (why == DOW_FREE)
        for (int s = 0; s < DO_SLOTS; s++) for (int i = 0; i < dor[s].nm; i++) if (dor[s].m[i].dst == r) dor[s].m[i].dst = NULL;
    if (why == DOW_WR || why == DOW_FREE) {
        DoRec *X = do_rec_of(r);
        if (X) { if (why == DOW_FREE) X->rt = NULL; else X->ok = 0; }
    }
}
/* a texture written / its palette set / freed: a held draw sampling it is drawn first */
/* a texture freed while a held draw samples it: freed once the hold ends (1: deferred) */
#define DO_MAXF 64
static BeTex *do_dfree[DO_MAXF];
static int do_tex_free(BeTex *t)
{
    if (do_busy || !do_b) return 0;
    int held = 0;
    for (int j = 0; j < do_k && !held; j++) held = do_htx[j][0] == t || do_htx[j][1] == t || do_htx[j][2] == t;
    if (!held) return 0;
    if (DO_SIM) { cnt_do[20]++; return 0; }
    if (do_nfree == DO_MAXF) { do_resolve(DOW_TEX); return 0; }
    do_dfree[do_nfree++] = t;
    cnt_do[20]++;
    return 1;
}
static void do_free_deferred(void)
{
    while (do_nfree > 0) be_tex_free(do_dfree[--do_nfree]);
}
/* a small texture held draws sample is about to be written: they get a copy of its texels as they are (a new texture,
   freed when the hold ends) - 1: done (the menu's 16x16 glyph texture, rewritten right after its draw) */
#define DO_FORKB 65536
static int do_fork(const BeTex *t)
{
    const size_t bpp = t->fmt == BE_RGBA8 ? 4 : 1;
    if ((size_t)t->w * t->h * bpp > DO_FORKB || do_nfree == DO_MAXF) return 0;
    cnt_do[21]++;
    if (DO_SIM) return 1;
#ifdef DO_GXM
    if (!t->mem || t->mips > 1) return 0;
    static uint8_t buf[DO_FORKB];
    const uint8_t *src = t->sh ? t->sh : (const uint8_t *)t->mem;
    for (int y = 0; y < t->h; y++) memcpy(buf + (size_t)y * t->w * bpp, src + (size_t)y * t->stride * bpp, (size_t)t->w * bpp);
    do_busy = 1;
    BeTex *c = be_tex_new(t->w, t->h, t->fmt, buf);
    if (c && t->fmt == BE_P8 && t->pal) {
        uint32_t pal[256];
        memcpy(pal, t->pal, sizeof pal);
        be_tex_pal(c, pal);
    }
    do_busy = 0;
    if (!c || !c->mem) { if (c) be_tex_free(c); return 0; }
    c->chash = t->chash; c->phash = t->phash;
    for (int j = 0; j < do_k; j++) for (int i = 0; i < 3; i++) if (do_htx[j][i] == t) do_htx[j][i] = c;
    do_dfree[do_nfree++] = c;
    return 1;
#else
    return 0;
#endif
}
static void do_tex_ev(const BeTex *t)
{
    if (do_busy || !do_b) return;
    for (int j = 0; j < do_k; j++)
        if (do_htx[j][0] == t || do_htx[j][1] == t || do_htx[j][2] == t) {
            if (DO_LOGW) LOG("DRONCE f%llu: texture %p (%dx%d fmt %d) of held draw %d (slot %d) written at %d of %d\n",
                             (unsigned long long)hle_frame, (const void *)t, t->w, t->h, t->fmt, j,
                             do_htx[j][0] == t ? 0 : do_htx[j][1] == t ? 1 : 2, do_k, dor[do_ref].n);
            if (do_fork(t)) return;                /* (the held draws sample a copy of its old texels) */
            do_resolve(DOW_TEX);
            return;
        }
}
/* after each display: on while the scenes are 1x */
static void do_frame(void)
{
    if (!(ff12_dronce & 7) || do_mem < 0) return;
    if (do_act) do_seq_present();
    if (do_cool && !--do_cool) cnt_do[23]++;     /* (re-armed) */
    const int want = DO_WANT();
    if (want && !do_mem && !do_alloc()) return;
    if (want != do_act) {
        if (do_b) do_resolve(DOW_OFF);
        do_drop_all();
        do_act = want;
    }
}
static void do_stats(void)
{
    if (!ff12_dronce) return;
    LOG("GPU --dronce %d: hook draws %llu, recorded %llu (%llu KB), holds %llu; copies %llu (%llu draws not drawn), drawn "
        "%llu (%llu draws held then drawn), checked %llu; ends by: differ %llu, not GS %llu, A drawn %llu, read %llu, "
        "write %llu, free %llu, display %llu, texture %llu, sampled %llu, depth buffer %llu, off %llu; served by A %llu, strips memoised %llu (already there %llu); texture frees deferred %llu, small textures forked %llu; compared %llu KB, "
        "cloned %llu KB; records ended full %llu / by a draw not recorded %llu; checks %llu (A!=B %llu, copy!=B %llu), CPU "
        "copies %llu; hook %llu ms, ends %llu ms; partial: %llu (held draws drawn clipped %llu, copy rectangles %llu), refused %llu; backed off %llu (re-armed %llu)\n",
        ff12_dronce,
        (unsigned long long)cnt_do[0], (unsigned long long)cnt_do[1], (unsigned long long)(cnt_do[10] >> 10),
        (unsigned long long)cnt_do[8], (unsigned long long)cnt_do[2], (unsigned long long)cnt_do[6],
        (unsigned long long)cnt_do[3], (unsigned long long)cnt_do[4], (unsigned long long)cnt_do[5],
        (unsigned long long)cnt_dow[DOW_DIFF], (unsigned long long)cnt_dow[DOW_NOGS], (unsigned long long)cnt_dow[DOW_A],
        (unsigned long long)cnt_dow[DOW_RD], (unsigned long long)cnt_dow[DOW_WR], (unsigned long long)cnt_dow[DOW_FREE],
        (unsigned long long)cnt_dow[DOW_DISP], (unsigned long long)cnt_dow[DOW_TEX], (unsigned long long)cnt_dow[DOW_SMP], (unsigned long long)cnt_dow[DOW_Z],
        (unsigned long long)cnt_dow[DOW_OFF], (unsigned long long)cnt_do[7], (unsigned long long)cnt_do[18], (unsigned long long)cnt_do[19], (unsigned long long)cnt_do[20], (unsigned long long)cnt_do[21], (unsigned long long)(cnt_do[9] >> 10),
        (unsigned long long)(cnt_do[11] >> 10), (unsigned long long)cnt_do[16], (unsigned long long)cnt_do[17],
        (unsigned long long)cnt_do[12], (unsigned long long)cnt_do[13],
        (unsigned long long)cnt_do[14], (unsigned long long)cnt_do[15], (unsigned long long)(cnt_do_us[0] / 1000),
        (unsigned long long)(cnt_do_us[1] / 1000), (unsigned long long)cnt_dop[0], (unsigned long long)cnt_dop[1],
        (unsigned long long)cnt_dop[2], (unsigned long long)cnt_dop[3], (unsigned long long)cnt_do[22],
        (unsigned long long)cnt_do[23]);
}
