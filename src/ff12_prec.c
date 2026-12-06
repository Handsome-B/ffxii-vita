/* ff12_prec.c - lane PREC (2026-11-27): the effects' particle packet flush fn_0028a7c8 (EFFECTS_CENSUS E7, work/btl/BTL.md
 * lever 1) - its call sites (textpatch.tsv: fn_002dcb80 / fn_002dcc18 / fn_002e1190) reach ff12_prec_flush.
 *
 * The flush (guest): its state block at 0x004ae800 (+6 u16 the entry count, +0x30 the entry array: 16 bytes an entry =
 * {u32 data, u32 sort key, u32 quadwords, u32 callback}); the entries are sorted by key (fn_00289818), then each entry
 * either calls its callback (a0 = data) or has its quadwords (DMA tags for VIF1's MFIFO chain: CNT with inline VIF
 * data, REF to vertex data) copied into the scratchpad and sent by D8 (fromSPR) into the MFIFO ring VIF1 reads.
 *
 * Stage 0 (census, host debug): FF12_PRECCEN=<from>:<to> - the entries of every flush in [from, to): tags by DMA id,
 * the VIF stream of each entry decoded (commands, UNPACK formats / targets, MSCAL entries, DIRECT GIF tags and A+D
 * registers), grouped by the entry's command signature; PRECCEN lines at <to>. While the census runs the flush's work
 * is the producer PR_PFLUSH (--gsprog rows "[pflush]"). Nothing here changes guest state. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_prod.h"

void fn_0028a7c8(R5900Ctx *c);

typedef uint32_t u32;
typedef uint64_t u64;

#ifndef HLE_VITA
static long long cen_f0 = -2, cen_f1;
static int cen_done;

/* ---- a VIF1 stream decoder (one entry's stream: the tags' VIF words, then their data) */
typedef struct {
    u32 pend;                                      /* words of the current command's data still to come */
    u32 cmd;                                       /* the command they belong to */
    u32 cl, wl;
    u32 dq[4], dn;                                 /* (DIRECT: the GIF tag words being read) */
    u32 gq_left, gnreg, gregs_lo, gregs_hi, gflg, gnloop, gsub;   /* GIF walk inside DIRECT data */
    u64 sig;                                       /* the signature hash */
    char txt[4096]; int nt;
    u32 ad_regs;                                   /* (bitmask of A+D registers seen, by reg & 31 | hi) */
    u64 ad_mask;
    u32 n_unpack_w, n_direct_w, n_mscal, prims[8];
    int ad_next_reg;                               /* within A+D loops: the next word pair */
    u32 ad_w;
} Vs;

static void vs_txt(Vs *s, const char *fmt, u32 a, u32 b)
{
    if (s->nt < (int)sizeof s->txt - 40) s->nt += snprintf(s->txt + s->nt, sizeof s->txt - s->nt, fmt, a, b);
}
static inline void vs_mix(Vs *s, u64 v) { s->sig = (s->sig ^ v) * 0x100000001b3ull; }

static u32 unpack_words(u32 code, u32 cl, u32 wl)
{
    const u32 cmd = (code >> 24) & 0x6F, vn = (cmd >> 2) & 3, vl = cmd & 3;
    u32 num = (code >> 16) & 0xFF; if (!num) num = 256;
    u32 el = num;
    if (wl > cl && wl) el = cl * (num / wl) + (num % wl < cl ? num % wl : cl);
    const u32 bits = (32u >> vl) * (vn + 1);
    return (el * bits + 31) / 32;
}

/* GIF data inside a DIRECT: count GIF tags, their PRIM, A+D registers */
static void gif_word(Vs *s, u32 w)
{
    s->dq[s->dn++] = w;
    if (s->dn < 4) return;
    s->dn = 0;
    if (!s->gq_left) {                             /* a GIF tag */
        const u64 lo = (u64)s->dq[0] | (u64)s->dq[1] << 32, hi = (u64)s->dq[2] | (u64)s->dq[3] << 32;
        const u32 nloop = (u32)(lo & 0x7FFF), pre = (u32)(lo >> 46) & 1, prim = (u32)(lo >> 47) & 0x7FF;
        const u32 flg = (u32)(lo >> 58) & 3; u32 nreg = (u32)(lo >> 60) & 15; if (!nreg) nreg = 16;
        s->gflg = flg; s->gnreg = nreg; s->gregs_lo = (u32)hi; s->gregs_hi = (u32)(hi >> 32); s->gnloop = nloop; s->gsub = 0;
        if (pre) { s->prims[prim & 7]++; vs_txt(s, " P%x", prim & 0x7FF, 0); vs_mix(s, 0x5000 | (prim & 7)); }
        if (flg == 0) s->gq_left = nloop * nreg;
        else if (flg == 1) s->gq_left = (nloop * nreg + 1) / 2;
        else s->gq_left = nloop;
        if (flg == 0 && nreg == 1 && (hi & 15) == 0xE) vs_txt(s, " AD%u", nloop, 0);
        else vs_txt(s, " G%u:%x", nloop, (u32)hi & 0xFFFF);
        if (flg == 0 && !(nreg == 1 && (hi & 15) == 0xE)) vs_mix(s, 0x6000 | ((u32)hi & 0xFFFF) << 4 | nreg);
        return;
    }
    if (s->gflg == 0) {                            /* PACKED: an A+D quadword's register */
        const u32 r = s->gsub < 8 ? (s->gregs_lo >> (4 * s->gsub)) & 15 : (s->gregs_hi >> (4 * (s->gsub - 8))) & 15;
        if (r == 0xE) { const u32 reg = s->dq[2] & 0xFF; if (reg < 64) s->ad_mask |= 1ull << reg; vs_mix(s, 0x7000 | reg);
                        if (reg == 0x00) { s->prims[s->dq[0] & 7]++; vs_mix(s, 0x5000 | (s->dq[0] & 7)); } }
        if (++s->gsub >= s->gnreg) s->gsub = 0;
    }
    s->gq_left--;
}

static void vs_word(Vs *s, u32 w)
{
    if (s->pend) {
        s->pend--;
        if (s->cmd == 0x50 || s->cmd == 0x51) gif_word(s, w);
        return;
    }
    const u32 cmd = (w >> 24) & 0x7F, imm = w & 0xFFFF;
    switch (cmd) {
    case 0x00: return;                             /* NOP */
    case 0x01: s->cl = imm & 0xFF; s->wl = (imm >> 8) & 0xFF; vs_txt(s, " S%u,%u", s->cl, s->wl); vs_mix(s, 0x100 | imm); return;
    case 0x02: vs_txt(s, " OF%x", imm & 0x3FF, 0); return;
    case 0x03: vs_txt(s, " BA%x", imm & 0x3FF, 0); return;
    case 0x04: vs_txt(s, " IT%x", imm & 0x3FF, 0); return;
    case 0x05: vs_txt(s, " MO%u", imm & 3, 0); vs_mix(s, 0x500 | (imm & 3)); return;
    case 0x06: vs_txt(s, " MK%u", imm & 1, 0); return;
    case 0x07: return;
    case 0x10: case 0x11: case 0x13: vs_txt(s, " F%x", cmd, 0); vs_mix(s, cmd); return;
    case 0x14: case 0x15: case 0x17:
        s->n_mscal++;
        if (cmd == 0x17) { vs_txt(s, " MSCNT", 0, 0); vs_mix(s, 0x1700); }
        else { vs_txt(s, " MS%x", imm * 8, 0); vs_mix(s, 0x140000 | imm); }
        return;
    case 0x20: s->cmd = cmd; s->pend = 1; vs_txt(s, " SM", 0, 0); return;
    case 0x30: case 0x31: s->cmd = cmd; s->pend = 4; vs_txt(s, cmd == 0x30 ? " SR" : " SC", 0, 0); return;
    case 0x4A: { u32 n = (w >> 16) & 0xFF; if (!n) n = 256; s->cmd = cmd; s->pend = 2 * n; vs_txt(s, " MPG%u", n, 0); vs_mix(s, 0x4A00); return; }
    case 0x50: case 0x51: { u32 n = imm ? imm : 65536; s->cmd = cmd; s->pend = 4 * n; s->dn = 0; s->gq_left = 0;
                            s->n_direct_w += 4 * n; vs_txt(s, " D%u[", n, 0); vs_mix(s, 0x5000000); return; }
    default:
        if (cmd >= 0x60) {
            const u32 nw = unpack_words(w, s->cl, s->wl);
            s->cmd = cmd; s->pend = nw; s->n_unpack_w += nw;
            vs_txt(s, " U%x@%x", cmd & 0x1F, imm & 0x3FF);
            vs_txt(s, "x%u", (w >> 16) & 0xFF ? (w >> 16) & 0xFF : 256, 0);
            if (imm & 0x8000) vs_txt(s, "+", 0, 0);
            vs_mix(s, 0x6000000 | (cmd & 0x1F) << 12 | (imm & 0xC000));
            return;
        }
        vs_txt(s, " ?%x", cmd, 0);
        return;
    }
}
static void vs_data(Vs *s, const uint8_t *p, u32 nq)
{
    for (u32 i = 0; i < 4 * nq; i++) { u32 w; memcpy(&w, p + 4 * i, 4); vs_word(s, w); }
}

/* ---- signatures */
#define NSIG 512
typedef struct { u64 sig; u64 n, qw, refb, cntb, unpw, dirw, mscal, prims[8], admask; char txt[512]; u32 cb; } Sig;
static Sig sigs[NSIG];
static int nsig;
static u64 st_spr, st_sprrun, st_runclamp, st_cbpchg, st_other_in;
static u64 st_flush, st_ent, st_cb, st_qw, st_tags[8], st_refb, st_cntb, st_badtag, st_spill;
#define NCB 64
static u32 cb_addr[NCB]; static u64 cb_n[NCB]; static int ncb;
static u64 key_hist[16];

static Sig *sig_get(u64 h)
{
    for (int i = 0; i < nsig; i++) if (sigs[i].sig == h) return &sigs[i];
    if (nsig < NSIG) { sigs[nsig].sig = h; return &sigs[nsig++]; }
    st_spill++;
    return &sigs[NSIG - 1];
}

static void cen_entry(u32 data, u32 key, u32 qwc)
{
    Vs s; memset(&s, 0, sizeof s); s.sig = 0xcbf29ce484222325ull; s.cl = 1; s.wl = 1;
    u64 refb = 0, cntb = 0;
    u32 q = 0;
    (void)key;
    while (q < qwc) {
        const u32 a = (data + 16 * q) & 0x01FFFFF0u;
        if (a + 16 > hle_ram_end) { st_badtag++; break; }
        const uint8_t *t = hle_ram + a;
        u32 w0, w1, w2, w3; memcpy(&w0, t, 4); memcpy(&w1, t + 4, 4); memcpy(&w2, t + 8, 4); memcpy(&w3, t + 12, 4);
        const u32 id = (w0 >> 28) & 7, n = w0 & 0xFFFF, addr = w1 & 0x7FFFFFF0u;
        st_tags[id]++;
        vs_txt(&s, " |%c%u", (u32)"ecnrsCRE"[id], n);
        vs_mix(&s, 0x9000 | id);
        vs_word(&s, w2); vs_word(&s, w3);
        q++;
        if (id == 1) {                             /* CNT: the data follows in the entry */
            const u32 m = q + n <= qwc ? n : qwc - q;
            vs_data(&s, hle_ram + ((data + 16 * q) & 0x01FFFFF0u), m);
            cntb += 16ull * m; q += m;
        } else if (id == 3 || id == 0 || id == 4) { /* REF / REFE / REFS: the data elsewhere */
            if (!(w1 & 0x80000000u) && (addr & 0x01FFFFFFu) + 16ull * n <= hle_ram_end) vs_data(&s, hle_ram + (addr & 0x01FFFFFFu), n);
            else st_badtag++;
            refb += 16ull * n;
            if (id == 0) break;
        } else { st_badtag++; break; }
    }
    Sig *g = sig_get(s.sig);
    if (!g->n) memcpy(g->txt, s.txt, sizeof g->txt);
    g->n++; g->qw += qwc; g->refb += refb; g->cntb += cntb; g->unpw += s.n_unpack_w; g->dirw += s.n_direct_w; g->mscal += s.n_mscal;
    for (int i = 0; i < 8; i++) g->prims[i] += s.prims[i];
    g->admask |= s.ad_mask;
    st_refb += refb; st_cntb += cntb;
}

static void cen_report(void)
{
    const double nv = (double)(cen_f1 - cen_f0);
    LOG("PRECCEN f%lld-%lld per vb: flushes %.2f entries %.2f (callbacks %.2f) entry qw %.1f; tags refe %.1f cnt %.1f ref %.1f "
        "other %.1f bad %llu; REF KB %.1f CNT KB %.1f; signatures %d (spill %llu)\n", cen_f0, cen_f1, st_flush / nv, st_ent / nv,
        st_cb / nv, st_qw / nv, st_tags[0] / nv, st_tags[1] / nv, st_tags[3] / nv,
        (st_tags[2] + st_tags[4] + st_tags[5] + st_tags[6] + st_tags[7]) / nv, (unsigned long long)st_badtag,
        st_refb / 1024.0 / nv, st_cntb / 1024.0 / nv, nsig, (unsigned long long)st_spill);
    LOG("PRECCEN sprites (DIRECT 9-qw) %.2f/vb in %.2f state runs/vb (of them new by CLAMP only %.2f), CBP changes %.2f/vb, other entries %.2f/vb\n",
        st_spr / nv, st_sprrun / nv, st_runclamp / nv, st_cbpchg / nv, st_other_in / nv);
    for (int i = 0; i < ncb; i++) LOG("PRECCEN callback %08x %.2f per vb\n", cb_addr[i], cb_n[i] / nv);
    for (int k = 0; k < 16; k++) if (key_hist[k]) LOG("PRECCEN key>>28 %x: %.2f per vb\n", k, key_hist[k] / nv);
    /* signatures by REF bytes */
    int ord[NSIG]; for (int i = 0; i < nsig; i++) ord[i] = i;
    for (int i = 0; i < nsig; i++) for (int j = i + 1; j < nsig; j++)
        if (sigs[ord[j]].refb + sigs[ord[j]].cntb > sigs[ord[i]].refb + sigs[ord[i]].cntb) { int t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
    for (int r = 0; r < nsig && r < 80; r++) {
        const Sig *g = &sigs[ord[r]];
        LOG("PRECCEN sig %016llx: %.2f entries/vb, %.1f qw/entry, REF %.2f KB/vb, CNT %.2f KB/vb, unpack %.0f w/e, direct %.0f w/e, "
            "mscal %.2f/e, prims pt%.1f ln%.1f ls%.1f tr%.1f ts%.1f tf%.1f sp%.1f /e, AD %016llx:%s\n",
            (unsigned long long)g->sig, g->n / nv, (double)g->qw / g->n, g->refb / 1024.0 / nv, g->cntb / 1024.0 / nv,
            (double)g->unpw / g->n, (double)g->dirw / g->n, (double)g->mscal / g->n, (double)g->prims[0] / g->n,
            (double)g->prims[1] / g->n, (double)g->prims[2] / g->n, (double)g->prims[3] / g->n, (double)g->prims[4] / g->n,
            (double)g->prims[5] / g->n, (double)g->prims[6] / g->n, (unsigned long long)g->admask, "");
        for (int o = 0; o < (int)sizeof g->txt && g->txt[o]; o += 400) LOG("PRECCEN sig %016llx txt %.400s\n", (unsigned long long)g->sig, g->txt + o);
    }
}

static void dump_qw(const char *w, u32 a, u32 n)
{
    for (u32 q = 0; q < n; q++) {
        const u32 *p = (const u32 *)(hle_ram + ((a + 16 * q) & 0x01FFFFF0u));
        float f[4]; memcpy(f, p, 16);
        LOG("PRECDUMP   %s %08x: %08x %08x %08x %08x | %g %g %g %g\n", w, a + 16 * q, p[0], p[1], p[2], p[3], f[0], f[1], f[2], f[3]);
    }
}
static void cen_flush(void)
{
    const u32 n = *(const uint16_t *)(hle_ram + 0x004ae806);
    const u32 arr = *(const u32 *)(hle_ram + 0x004ae830) & 0x01FFFFF0u;
    {   /* FF12_PRECDUMP=<frame>[:<entries>]: one flush's entries raw (tags; REF data up to 24 qw a tag) */
        static long long df = -2; static int dn;
        if (df == -2) { const char *e = getenv("FF12_PRECDUMP"); df = e ? atoll(e) : -1; dn = e && strchr(e, ':') ? atoi(strchr(e, ':') + 1) : 16; }
        if (df >= 0 && (long long)hle_frame >= df && n > 20) {
            df = -1;
            LOG("PRECDUMP f%llu: %u entries at %08x\n", (unsigned long long)hle_frame, n, arr);
            for (u32 i = 0; i < n && (int)i < dn; i++) {
                const u32 *e = (const u32 *)(hle_ram + arr + 16 * i);
                LOG("PRECDUMP entry %u: data %08x key %08x qw %u cb %08x\n", i, e[0], e[1], e[2], e[3]);
                for (u32 q = 0; q < e[2] && q < 64; q++) {
                    const u32 *t = (const u32 *)(hle_ram + ((e[0] + 16 * q) & 0x01FFFFF0u));
                    dump_qw("tag", e[0] + 16 * q, 1);
                    const u32 id = (t[0] >> 28) & 7, nq = t[0] & 0xFFFF;
                    if (id == 3 || id == 0) dump_qw(" ref", t[1] & 0x01FFFFF0u, nq < 24 ? nq : 24);
                    else if (id == 1) { dump_qw(" cnt", e[0] + 16 * (q + 1), nq < 24 ? nq : 24); q += nq; }
                }
            }
        }
    }
    st_flush++;
    {   /* sprite runs (sorted order as fn_00289818: stable by the key at +4): DIRECT sprite entries (one REF of a 9-qw
           DIRECT: A+D ALPHA, REGLIST TEX0 CLAMP RGBAQ 4 x ST XYZF2) of the same TEX0 (without CLD) / CLAMP / ALPHA in a
           row; any other entry breaks a run */
        static u32 idx[4096];
        u32 m = n < 4096 ? n : 4096;
        for (u32 i = 0; i < m; i++) idx[i] = i;
        for (u32 i = 1; i < m; i++) {               /* insertion sort, stable */
            u32 v = idx[i], kv = ((const u32 *)(hle_ram + arr + 16 * v))[1], j = i;
            while (j > 0 && ((const u32 *)(hle_ram + arr + 16 * idx[j - 1]))[1] > kv) { idx[j] = idx[j - 1]; j--; }
            idx[j] = v;
        }
        u64 pt = 0, pc = 0, pa = 0; int have = 0; u32 lastcbp = ~0u;
        for (u32 i = 0; i < m; i++) {
            const u32 *e = (const u32 *)(hle_ram + arr + 16 * idx[i]);
            const u32 *t = (const u32 *)(hle_ram + (e[0] & 0x01FFFFF0u));
            if (!e[3] && e[2] == 1 && ((t[0] >> 28) & 7) == 3 && (t[0] & 0xFFFF) == 9 && (t[3] & 0x7F00FFFFu) == 0x50000009u) {
                const u32 *d = (const u32 *)(hle_ram + (t[1] & 0x01FFFFF0u));
                const u64 alpha = (u64)d[4] | (u64)d[5] << 32;
                const u64 tex0 = ((u64)d[12] | (u64)d[13] << 32) & ~(7ull << 61);
                const u64 clamp = (u64)d[14] | (u64)d[15] << 32;
                const u32 cbp = (u32)(tex0 >> 37) & 0x3FFF;
                st_spr++;
                if (cbp != lastcbp) st_cbpchg++;
                lastcbp = cbp;
                if (!have || tex0 != pt || clamp != pc || alpha != pa) { st_sprrun++; if (have && tex0 == pt && alpha == pa) st_runclamp++; }
                pt = tex0; pc = clamp; pa = alpha; have = 1;
            } else {
                have = 0; st_other_in++;
                if (e[2] == 1) { static int nl; if (nl < 12 && getenv("FF12_PRECWHY")) { nl++; LOG("PRECWHY 1-qw entry: tag %08x %08x %08x %08x cb %08x\n", t[0], t[1], t[2], t[3], e[3]); } }
            }
        }
    }
    for (u32 i = 0; i < n; i++) {
        const u32 *e = (const u32 *)(hle_ram + arr + 16 * i);
        st_ent++;
        key_hist[e[1] >> 28]++;
        if (e[3]) {
            st_cb++;
            int k; for (k = 0; k < ncb && cb_addr[k] != e[3]; k++) {}
            if (k == ncb && ncb < NCB) cb_addr[ncb++] = e[3];
            if (k < NCB) cb_n[k]++;
            continue;
        }
        st_qw += e[2];
        cen_entry(e[0], e[1], e[2]);
    }
}
#endif

/* ==================================================================================================== --prec N
 * (stage 1; default 0, host FF12_PREC). Bits: 1 (P1, exact) the flush's DIRECT sprite packets as E4 records.
 *
 * P1: while the flush runs (ff12_prec_in), pack_gfx hands each channel-1 tag and data piece to ff12_prec_gfx first. A REF
 * tag whose VIF codes are NOP + DIRECT n (n = its quadwords, 2..16) is held; its data piece is parsed: GIF tags of A+D
 * state writes (no kick, transfer, CLUT-buffer or other special register; PRIM allowed) and REGLIST loops of TEX0 /
 * CLAMP / RGBAQ / ST / XYZF2 / XYZ2 / NOP (state before the first vertex of a tag; the vertices of one tag a strip, its
 * PRIM written in the packet: PRE or an A+D PRIM; types 3-5). A packet of that shape becomes items of the open E4
 * record (ff12_e4rec.h: E4R_AD with the state writes in order, E4R_STRIPT with the vertices, RGBAQ / Q / ST as the
 * vertex's); any other tag or piece closes the record first (DMA order), a piece that does not parse goes on as before
 * with its tag. The record goes to the VIF1 side (Vita: ring 1, R_PREC), which gives B2's shadow the same writes and
 * barriers the packets gave it and hands it to the GS side as an E4 record (gs_e4_rec; E4RHdr.pad = 1 there: a TEX0
 * equal to the register whose CLUT load would read the same palette and a CLAMP equal to the register end no strip
 * group and are left out - the same rule as --texloop's). */
#include "ff12_e4rec.h"
#include "ff12_defaults.h"
int ff12_prec_opt = -1;                            /* --prec (pack_main.c) */
static int prec_mode = -1;
int ff12_prec_in;                                  /* the flush is running with P1 on */
static int prec_mode_get(void)
{
    if (prec_mode < 0) {
        const char *e = getenv("FF12_PREC");
        #ifdef HLE_VITA
        prec_mode = ff12_prec_opt >= 0 ? ff12_prec_opt : e ? atoi(e) : 1;   /* Vita default 2026-11-27 (lane PREC P1b: exact, g9 +0.24) */
#else
        prec_mode = ff12_prec_opt >= 0 ? ff12_prec_opt : e ? atoi(e) : 0;
#endif
        if (prec_mode) LOG("PREC: --prec %d: the particle flush's DIRECT sprite packets as E4 records (bit 1)\n", prec_mode);
    }
    return prec_mode;
}
#define PR_CAP (32u << 10)
static uint8_t *pr_buf;                            /* the open record (heap, made when first wanted) */
static uint32_t pr_n = sizeof(E4RHdr), pr_items;
static const uint8_t *pr_tag;                      /* a held tag (its data piece next) */
static uint32_t pr_tagn;
static uint64_t pr_st[8], gs_taken;                          /* packets taken, records, pieces not taken (shape), (piece size),
                                                      bytes, AD writes, strips, vertices */
void ff12_pack_gfx_raw(int ch, const uint8_t *tag, const uint8_t *data, uint32_t n);   /* pack_main.c: pack_gfx, not here */
void ff12_prec_do(const void *rec, uint32_t nb, uint64_t frame);

static void pr_send(void *rec, uint32_t nb);
static void pr_close(void)                         /* the VIF1 side: the open E4 record to the GS side */
{
    if (!pr_items) return;
    E4RHdr *h = (E4RHdr *)pr_buf;
    h->nb = pr_n; h->nitem = pr_items; h->gsp = 0; h->pad = 1;
    pr_st[1]++; pr_st[4] += pr_n;
    pr_send(pr_buf, pr_n);
    pr_n = sizeof(E4RHdr); pr_items = 0;
}
static int pr_reg_ok(uint32_t r)                   /* an A+D register an item may write: plain GS state */
{
    switch (r) {
    case 0x04: case 0x05: case 0x0c: case 0x0d:    /* vertex kicks */
    case 0x01: case 0x02: case 0x03: case 0x0a:    /* RGBAQ / ST / UV / FOG: vertex values (the strip carries them) */
    case 0x16: case 0x17: case 0x1c: case 0x1d: case 0x3f:   /* TEX2 / TEXCLUT / SCANMSK? / TEXFLUSH */
    case 0x50: case 0x51: case 0x52: case 0x53: case 0x54:   /* transfers */
    case 0x60: case 0x61: case 0x62: return 0;     /* SIGNAL / FINISH / LABEL */
    default: return r < 0x63;
    }
}
static int regs_has(uint64_t regs, uint32_t nreg, uint32_t r)
{
    for (uint32_t j = 0; j < nreg; j++) if (((regs >> (4 * j)) & 15) == r) return 1;
    return 0;
}
/* one DIRECT piece (nq quadwords at d) parsed into items appended to the open record; 0: not this shape (nothing kept) */
static int pr_parse(const uint8_t *d, uint32_t nq)
{
    if (sizeof(E4RHdr) + 64u * nq + 256u > PR_CAP) return 0;
    if (pr_n + 64u * nq + 256u > PR_CAP) pr_close();
    const uint32_t n0 = pr_n, i0 = pr_items;
    uint32_t q = 0, prim = 0, havep = 0, rgba = 0, eop = 0;
    float s = 0.0f, t = 0.0f, qq = 1.0f;
    E4RItem *ad = NULL;                            /* the open AD item */
    while (q < nq && !eop) {
        const uint32_t *w = (const uint32_t *)(d + 16 * q);
        const uint32_t nloop = w[0] & 0x7FFF, pre = (w[1] >> 14) & 1, flg = (w[1] >> 26) & 3;
        uint32_t nreg = w[1] >> 28; if (!nreg) nreg = 16;
        const uint64_t regs = (uint64_t)w[2] | (uint64_t)w[3] << 32;
        eop = (w[0] >> 15) & 1;
        q++;
        if (pre) { prim = (w[1] >> 15) & 0x7FF; havep = 1; }
        if (flg == 0 && nreg == 1 && (regs & 15) == 0xE) {   /* A+D */
            if (q + nloop > nq) goto no;
            for (uint32_t i = 0; i < nloop; i++, q++) {
                const uint32_t *a = (const uint32_t *)(d + 16 * q);
                const uint32_t r = a[2] & 0xFF;
                const uint64_t v = (uint64_t)a[0] | (uint64_t)a[1] << 32;
                if (r == 0x00) { prim = (uint32_t)v & 0x7FF; havep = 1; ad = NULL; continue; }   /* (PRIM: the strip's) */
                if (!pr_reg_ok(r)) goto no;
                if (!ad) { ad = (E4RItem *)(pr_buf + pr_n); memset(ad, 0, sizeof *ad); ad->type = E4R_AD; pr_n += sizeof *ad; pr_items++; }
                uint64_t *o = (uint64_t *)(pr_buf + pr_n);
                o[0] = r; o[1] = v; pr_n += 16; ad->n++;
            }
            continue;
        }
        if (flg != 1) goto no;                     /* (PACKED vertices / IMAGE: not this shape) */
        {   /* REGLIST: 64-bit values, two a quadword (an odd total padded) */
            const uint32_t tot = nloop * nreg, nqw = (tot + 1) / 2;
            if (q + nqw > nq || tot > 256) goto no;
            const uint64_t *v = (const uint64_t *)(d + 16 * q);
            E4RItem *st = NULL;
            E4RVtxT *vx = NULL;
            for (uint32_t k = 0; k < tot; k++) {
                const uint32_t r = (uint32_t)(regs >> (4 * (k % nreg))) & 15;
                const uint64_t x = v[k];
                switch (r) {
                case 0x0: goto no;                 /* (PRIM in REGLIST) */
                case 0x1: rgba = (uint32_t)x; memcpy(&qq, (const uint32_t *)&x + 1, 4); break;
                case 0x2: memcpy(&s, &x, 4); memcpy(&t, (const uint32_t *)&x + 1, 4); break;
                case 0x6: case 0x7: case 0x8: case 0x9:
                    if (st) goto no;               /* (state after a vertex of this tag: the queue goes on across it) */
                    if (!ad) { ad = (E4RItem *)(pr_buf + pr_n); memset(ad, 0, sizeof *ad); ad->type = E4R_AD; pr_n += sizeof *ad; pr_items++; }
                    { uint64_t *o = (uint64_t *)(pr_buf + pr_n); o[0] = r; o[1] = x; pr_n += 16; ad->n++; }
                    break;
                case 0x4: case 0x5:
                    if (!havep || ((prim & 7) < 3 || (prim & 7) > 5)) goto no;
                    if (!st) {
                        st = (E4RItem *)(pr_buf + pr_n); memset(st, 0, sizeof *st); st->type = E4R_STRIPT; st->prim = prim;
                        pr_n += sizeof *st; pr_items++; ad = NULL;
                        vx = (E4RVtxT *)(pr_buf + pr_n);
                    }
                    {
                        E4RVtxT *o = &vx[st->n++];
                        o->xy = ((uint32_t)x & 0xFFFF) | (((uint32_t)(x >> 16) & 0xFFFF) << 16);
                        if (r == 4) { o->z = (uint32_t)(x >> 32) & 0xFFFFFF; o->fl = 2u | (uint32_t)((x >> 56) & 0xFF) << 8; }
                        else { o->z = (uint32_t)(x >> 32); o->fl = 0; }
                        o->rgba = rgba; o->s = s; o->t = t; o->q = qq; o->pad = 0;
                        pr_n += sizeof *o;
                        st->pad = rgba;
                    }
                    break;
                case 0xF: break;
                default: goto no;                  /* (UV, FOG, XYZ3 / XYZF3, A+D in REGLIST ...) */
                }
            }
            if (st) {
                havep = 0;                         /* (the next strip needs its own PRIM write: the queue goes on) */
                for (uint32_t k = tot; k-- > 0;) { /* RGBAQ / ST after the last vertex: the item would not leave them */
                    const uint32_t r = (uint32_t)(regs >> (4 * (k % nreg))) & 15;
                    if (r == 4 || r == 5) break;
                    if (r == 1 || r == 2) goto no;
                }
                pr_st[6]++; pr_st[7] += st->n;
            } else if (regs_has(regs, nreg, 1) || regs_has(regs, nreg, 2)) goto no;   /* (RGBAQ / ST without a vertex) */
            q += nqw;
        }
    }
    if (q != nq) goto no;
    pr_st[0]++;
    return 1;
no:
    pr_n = n0; pr_items = i0;
    return 0;
}
/* ---- the game's side: each taken packet copied once, raw ({u32 quadwords, 0, 0, 0} then its quadwords), into an
   R_PREC item of ring 1 written in place (Vita) or a buffer handed on at its close (host); no parse here (the game
   thread is the fight's wall) */
#define GR_CAP (16u << 10)
uint8_t *ff12_gfxq_prec_alloc(uint32_t need) __attribute__((weak));   /* vita/ff12_gfxq.c */
void ff12_gfxq_prec_end(void) __attribute__((weak));
static uint8_t *gr_buf;
static uint32_t gr_used;
static int gr_ring;                                /* an item of ring 1 is open */
static void gr_close(void)
{
    if (gr_ring) { gr_ring = 0; ff12_gfxq_prec_end(); return; }
    if (gr_used) { ff12_prec_do(gr_buf, gr_used, hle_frame); gr_used = 0; }
}
static uint8_t *gr_alloc(uint32_t need)
{
    extern int ff12_gfxq_on;
    if (ff12_gfxq_on && ff12_gfxq_prec_alloc) {
        uint8_t *p = ff12_gfxq_prec_alloc(need);
        gr_ring = p != NULL;
        return p;                                  /* (NULL: the caller hands the piece on as before - never the GS
                                                      side from this thread) */
    }
    if (!gr_buf) { gr_buf = (uint8_t *)aligned_alloc(16, GR_CAP); if (!gr_buf) return NULL; }
    if (gr_used + need > GR_CAP) gr_close();
    uint8_t *p = gr_buf + gr_used;
    gr_used += need;
    return p;
}
/* pack_gfx (pack_main.c) while the flush runs, channel 1: 1 = taken (or handed on here) */
int ff12_prec_gfx(const uint8_t *tag, const uint8_t *data, uint32_t n)
{
    if (tag) {
        if (pr_tag) { const uint8_t *t = pr_tag; pr_tag = NULL; gr_close(); ff12_pack_gfx_raw(1, t, NULL, 0); }   /* (no data came) */
        uint32_t w0, w2, w3;
        memcpy(&w0, tag, 4); memcpy(&w2, tag + 8, 4); memcpy(&w3, tag + 12, 4);
        const uint32_t id = (w0 >> 28) & 7, qwc = w0 & 0xFFFF;
        if (id == 3 && qwc >= 2 && qwc <= 16 && !((w2 >> 24) & 0x7F) && ((w3 >> 24) & 0x7F) == 0x50 && (w3 & 0xFFFF) == qwc) {
            pr_tag = tag; pr_tagn = qwc;
            return 1;
        }
        gr_close();
        return 0;
    }
    if (!pr_tag) { gr_close(); return 0; }
    const uint8_t *t = pr_tag;
    pr_tag = NULL;
    if (n == pr_tagn) {
        uint8_t *o = gr_alloc(16u + 16u * n);
        if (o) {
            const uint32_t h[4] = {n, 0, 0, 0};
            memcpy(o, h, 16);
            memcpy(o + 16, data, 16u * n);
            gs_taken++;
            return 1;
        }
    }
    gr_close();
    ff12_pack_gfx_raw(1, t, NULL, 0);
    ff12_pack_gfx_raw(1, NULL, data, n);
    return 1;
}
static void pr_end(void)                           /* the flush returned */
{
    if (pr_tag) { const uint8_t *t = pr_tag; pr_tag = NULL; gr_close(); ff12_pack_gfx_raw(1, t, NULL, 0); }
    gr_close();
    if (hle_frame % 600 == 0) {
        static uint64_t lf;
        if (lf != hle_frame) {
            lf = hle_frame;
            LOG("PREC f%llu: sprite packets taken %llu; on the VIF1 side as records %llu in %llu records (%llu KB), not this shape "
                "%llu (sent as DIRECT); strips %llu, vertices %llu\n", (unsigned long long)hle_frame, (unsigned long long)gs_taken,
                (unsigned long long)pr_st[0], (unsigned long long)pr_st[1], (unsigned long long)(pr_st[4] >> 10),
                (unsigned long long)pr_st[2], (unsigned long long)pr_st[6], (unsigned long long)pr_st[7]);
        }
    }
}
/* ---- the VIF1 side (Vita: ring 1's R_PREC; host: at the item's close): the raw packets parsed into E4 records; B2's
   shadow gets what the packets would have given it; a packet not of the shape goes on as the DIRECT it was */
void ff12_b2_reg(int r, uint64_t v);
void ff12_b2_native_other(uint64_t prim);
void ff12_to_e4(const void *rec, uint32_t nb);
void ff12_to_gif(int path, const uint8_t *d, uint32_t nq);
extern int ff12_b2_live;
extern uint16_t ff12_gsp_src;
static void pr_send(void *rec, uint32_t nb)
{
    E4RHdr *h = (E4RHdr *)rec;
    if (ff12_b2_live) {
        const uint8_t *p = (const uint8_t *)rec + sizeof *h, *end = (const uint8_t *)rec + nb;
        for (uint32_t i = 0; i < h->nitem && p < end; i++) {
            const E4RItem *x = (const E4RItem *)p;
            p += sizeof *x;
            if (x->type == E4R_AD) {
                const uint64_t *o = (const uint64_t *)p;
                for (int j = 0; j < x->n; j++) ff12_b2_reg((int)o[2 * j], o[2 * j + 1]);
                p += 16u * x->n;
            } else {
                ff12_b2_native_other(x->prim);
                p += sizeof(E4RVtxT) * (size_t)x->n;
            }
        }
    }
    h->gsp = ff12_gsp_src;
    ff12_to_e4(rec, nb);
}
void ff12_prec_do(const void *rec, uint32_t nb, uint64_t frame)
{
    (void)frame;
    if (!pr_buf) pr_buf = (uint8_t *)aligned_alloc(16, PR_CAP);
    const uint8_t *p = (const uint8_t *)rec, *end = p + nb;
    while (p + 16 <= end) {
        uint32_t nq; memcpy(&nq, p, 4);
        const uint8_t *d = p + 16;
        p = d + 16u * nq;
        if (p > end) break;
        if (pr_buf && pr_parse(d, nq)) continue;
        pr_st[2]++;
        pr_close();
        ff12_to_gif(2, d, nq);
    }
    pr_close();
}

/* --pftime 1 (lane PFLUSH, DEBUG): the flush's game-thread wall time (fn_0028a7c8 + the DMA model + pack_gfx + pr_end),
   its calls and channel-1 pieces, as us / vblank every 600 vblanks ("PFTIME" line; 2 clock reads a flush call) */
int ff12_pftime;
uint64_t ff12_pf_pieces[3];                        /* (pack_main.c pack_gfx: tags, data pieces, data bytes while ff12_prec_in) */
#ifdef HLE_VITA
#include <psp2/kernel/processmgr.h>
static inline u64 pf_us(void) { return sceKernelGetProcessTimeWide(); }
#else
#include <time.h>
static inline u64 pf_us(void) { struct timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts); return (u64)ts.tv_sec * 1000000ull + (u64)ts.tv_nsec / 1000; }
#endif
static u64 pf_t, pf_n, pf_f0, pf_last, pf_p0[3];
static void pf_report(void)
{
    if (hle_frame / 600 == pf_last) return;
    pf_last = hle_frame / 600;
    const double vb = (double)(hle_frame - pf_f0);
    if (vb > 0) LOG("PFTIME f%llu: flush calls %.2f/vb, game-thread %.1f us/vb; channel-1 pieces: tags %.1f, data %.1f (%.1f KB)/vb\n",
                    (unsigned long long)hle_frame, pf_n / vb, pf_t / vb, (ff12_pf_pieces[0] - pf_p0[0]) / vb,
                    (ff12_pf_pieces[1] - pf_p0[1]) / vb, (ff12_pf_pieces[2] - pf_p0[2]) / 1024.0 / vb);
    pf_t = pf_n = 0; pf_f0 = hle_frame; memcpy(pf_p0, ff12_pf_pieces, sizeof pf_p0);
}
void ff12_prec_flush(R5900Ctx *c)
{
    if (prec_mode_get() & 1) {
        const u64 t0 = ff12_pftime ? pf_us() : 0;
        ff12_prec_in = 1;
        fn_0028a7c8(c);
        ff12_prec_in = 0;
        pr_end();
        if (ff12_pftime) { pf_t += pf_us() - t0; pf_n++; pf_report(); }
        return;
    }
#ifndef HLE_VITA
    if (cen_f0 == -2) {
        const char *e = getenv("FF12_PRECCEN");
        cen_f0 = e ? atoll(e) : -1; cen_f1 = e && strchr(e, ':') ? atoll(strchr(e, ':') + 1) : 0;
    }
    if (cen_f0 >= 0 && !cen_done) {
        if ((long long)hle_frame >= cen_f1) { cen_done = 1; cen_report(); }
        else if ((long long)hle_frame >= cen_f0) {
            cen_flush();
            PROD_SCOPE(PR_PFLUSH);
            fn_0028a7c8(c);
            return;
        }
    }
#endif
    fn_0028a7c8(c);
}
