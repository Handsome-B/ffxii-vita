/* ff12_vflush.c - lane VFLUSH (batch 22): Vayne Novus' particle-flush VU1 program (images 4295a242, a26476b6 ...: the
 * translated units 9db7cf7b (entry 0x78, the set-up) and 7bae602e (entry 0xaa8, the triangles and the edge quads)).
 *
 * The program (micro 0x00f-0x152 and 0x155-0x3fc): the set-up transforms each vertex (VU 100.., count 40.x) twice -
 * the front (z = +16.w) and the back (z = -16.w) of an extruded shell - to the screen (400.. / 500.., the box flags in
 * .w), keeps their ST / Q (600.. / 700.., 650.. / 750..) and normals (450.. / 550..); then for each face (150.., count
 * 40.y) it lists the front-facing triangles of the front and of the back (200.. with their normals 250..) and the
 * silhouette edges (300.., normals 350.. / 375..). The kick entry (one of five colour / texture modes by 51.x bits)
 * kicks one packet per triangle and one 4-vertex strip per edge (a tag at 0x320 / 0x384 by the subroutine 0x3ef).
 *
 * --vfcap F0[:N[:EVERY]] (debug): the calls of these units from frame F0 on, every EVERY-th (default 37), the first N
 *   (default 300), logged whole at their entry (VFCAP / VFCAPR registers / VFCAPM data memory, zero lines left out) -
 *   for the host replay below (the Vayne fight does not happen on the host replay of the repro).
 * Host FF12_VFREPLAY=<log>: at the first VU1 program call, each captured call run by the translation and by the native
 *   (--vflush's), compared (packets, data memory, registers: the FF12_NFX=check rules); a VFREPLAY summary line.
 * VFCEN line every 600 frames: the units' calls by entry and kick mode, vertices, faces, triangles, edges. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle.h"
#include "r5900_rt.h"
#include "ff12_nfx_vu.h"

#define VF_U78 0x9db7cf7b0b4f819dull               /* entry 0x78 (and 0x68): the set-up */
#define VF_UAA 0x7bae602e14424516ull               /* entry 0xaa8 (and 0xaa0, 0xef8, 0xf00): the kicks */

static long long vfcap_f0 = -1;
static int vfcap_n = 300, vfcap_every = 37;
void ff12_vfcap_parse(const char *s)
{
    vfcap_f0 = atoll(s);
    const char *p = strchr(s, ':');
    if (p) { vfcap_n = atoi(p + 1); p = strchr(p + 1, ':'); if (p) vfcap_every = atoi(p + 1); }
    if (vfcap_every < 1) vfcap_every = 1;
    LOG("--vfcap: units 9db7 / 7bae captured from f%lld, %d calls, every %d-th (DEBUG)\n", vfcap_f0, vfcap_n, vfcap_every);
}

static uint64_t vfc[16];                           /* census: 78 calls, vertices, faces, aa8 calls by mode (5), tris, quads,
                                                      other entries, tris+quads by mode? */
static uint64_t vfc_mode_prims[5];
static void vf_census(const R5900VU0 *r, uint64_t unit, uint32_t addr, const uint8_t *d)
{
    if (unit == VF_U78) {
        vfc[0]++;
        vfc[1] += *(const uint32_t *)(d + 16 * 40) & 0xFFFFu;
        vfc[2] += *(const uint32_t *)(d + 16 * 40 + 4) & 0xFFFFu;
    } else if (addr == 0xaa8) {
        const uint32_t m = *(const uint32_t *)(d + 16 * 51) & 0xFFFFu;
        const int k = (m & 1) ? 0 : (m & 2) ? 1 : (m & 4) ? 2 : (m & 8) ? 3 : 4;
        vfc[3 + k]++;
        const uint32_t nt = r->vi[12] & 0xFFFFu, nq = r->vi[13] & 0xFFFFu;
        vfc[8] += nt; vfc[9] += nq;
        vfc_mode_prims[k] += nt + nq;
    } else vfc[10]++;
    static uint64_t lf;
    if (hle_frame >= lf + 600) {
        lf = hle_frame;
        LOG("VFCEN f%llu: set-up calls %llu (vertices %llu, faces %llu); kick calls by mode %llu %llu %llu %llu %llu (packets "
            "%llu %llu %llu %llu %llu), triangles %llu, edge strips %llu; other entries %llu\n", (unsigned long long)hle_frame,
            (unsigned long long)vfc[0], (unsigned long long)vfc[1], (unsigned long long)vfc[2], (unsigned long long)vfc[3],
            (unsigned long long)vfc[4], (unsigned long long)vfc[5], (unsigned long long)vfc[6], (unsigned long long)vfc[7],
            (unsigned long long)vfc_mode_prims[0], (unsigned long long)vfc_mode_prims[1], (unsigned long long)vfc_mode_prims[2],
            (unsigned long long)vfc_mode_prims[3], (unsigned long long)vfc_mode_prims[4], (unsigned long long)vfc[8],
            (unsigned long long)vfc[9], (unsigned long long)vfc[10]);
    }
}

static void vf_capture(const R5900VU0 *r, uint64_t unit, uint32_t addr, const uint8_t *d)
{
    static uint64_t seen;
    static int done;
    if (done >= vfcap_n || (long long)hle_frame < vfcap_f0) return;
    if (seen++ % (uint64_t)vfcap_every) return;
    static const char hx[] = "0123456789abcdef";
    char line[1600];
    LOG("VFCAP %d f%llu u %016llx a %x top %x\n", done, (unsigned long long)hle_frame, (unsigned long long)unit, addr,
        rt_vu1_top & 0x3FFu);
    {
        const uint32_t *w = (const uint32_t *)(const void *)r;
        int n = (int)(sizeof *r / 4), o = 0;
        for (int i = 0; i < n; i++) for (int s = 28; s >= 0; s -= 4) line[o++] = hx[(w[i] >> s) & 15];
        line[o] = 0;
        LOG("VFCAPR %s\n", line);
    }
    for (int q = 0; q < 1024; q += 16) {
        const uint32_t *w = (const uint32_t *)(const void *)(d + 16 * q);
        int nz = 0;
        for (int i = 0; i < 64; i++) nz |= w[i] != 0;
        if (!nz) continue;
        int o = 0;
        for (int i = 0; i < 64; i++) for (int s = 28; s >= 0; s -= 4) line[o++] = hx[(w[i] >> s) & 15];
        line[o] = 0;
        LOG("VFCAPM %03x %s\n", q, line);
    }
    LOG("VFCAPE %d\n", done);
    done++;
}

/* called by ff12_nfx_run for every translated VU1 call: 1 = this unit (the caller then asks ff12_vflush_run) */
int ff12_vf_unit(uint64_t unit) { return unit == VF_U78 || unit == VF_UAA; }
void ff12_vf_pre(const R5900VU0 *r, uint64_t unit, uint32_t addr, const uint8_t *d)
{
    vf_census(r, unit, addr, d);
    if (vfcap_f0 >= 0) vf_capture(r, unit, addr, d);
}

/* ================================================================== the native program (--vflush 1)
 * A literal transcription of the microcode on the nv_* register model (ff12_nfx_vu.h: operands clamped as the
 * translation clamps what it loads, MAC = the newest FMAC's flags, Q / I as the program leaves them), so VU memory,
 * the packets (kicked in the same order from the same places) and every register end as the translation leaves them.
 * The translation is already float-local here (no cycle model left in it), so the saving is the call's register
 * traffic and the per-instruction bookkeeping; the kicks are the same. */
#ifdef HLE_VITA
int ff12_vflush = 0;
#else
int ff12_vflush;                                   /* --vflush (pack_main.c) */
#endif
typedef void (*VfKick)(uint32_t qw);
#define FM(op, d, s, t, bc, m) nv_fmac(v, op, d, s, t, bc, m)
#define MUL NV_MUL
#define ADD NV_ADD
#define SUB NV_SUB
#define MADD NV_MADD
#define LQ(ft, m, a) nv_lq(v, ft, m, d, (a) & 0xFFFFu)
#define SQ(fs, m, a) nv_sq(v, fs, m, d, (a) & 0xFFFFu)
#define ILW(a, l) nv_ilw(d, (a) & 0xFFFFu, l)
#define ISW(a, l, x) nv_isw(d, (a) & 0xFFFFu, l, x)
#define VI(x) ((x) & 0xFFFFu)
static inline __attribute__((always_inline)) void vf_xf4(NfxVu *v, int dst, int a, int b, int c, int e, int s)
{                                                  /* MULAx MADDAy MADDAz MADDw: dst = a s.x + b s.y + c s.z + e s.w */
    FM(MUL, NV_ACC, a, s, 0, NXYZW);
    FM(MADD, NV_ACC, b, s, 1, NXYZW);
    FM(MADD, NV_ACC, c, s, 2, NXYZW);
    FM(MADD, dst, e, s, 3, NXYZW);
}
static inline __attribute__((always_inline)) void vf_xf3(NfxVu *v, int dst, int s)
{                                                  /* MULAx MADDAy MADDz by VF17-19 */
    FM(MUL, NV_ACC, 17, s, 0, NXYZW);
    FM(MADD, NV_ACC, 18, s, 1, NXYZW);
    FM(MADD, dst, 19, s, 2, NXYZW);
}
static inline __attribute__((always_inline)) void vf_len(NfxVu *v, int r, int s)
{                                                  /* MUL.xyz r, s, s; MULAx.w MADDAy.w MADDz.w r (the squared length) */
    FM(MUL, r, s, s, -1, NXYZ);
    FM(MUL, NV_ACC, 0, r, 0, NW);
    FM(MADD, NV_ACC, 0, r, 1, NW);
    FM(MADD, r, 0, r, 2, NW);
}
/* --vflush 3 (bit 2): the call's packets (the state packet, a packet a triangle / edge strip, the closing packet)
   handed to the GS side as ONE packet - the same tags and data in the same order, EOP on the last only - instead of
   ~6 XGKICKs a call (VU memory and registers as before; the GS sees the same register writes). */
void ff12_to_path1(const uint8_t *vu1mem, uint32_t qw);   /* pack_main.c */
void (*ff12_vf_flushfn)(const uint8_t *buf, uint32_t qw) = ff12_to_path1;   /* (host replay: its capture) */
static uint8_t vf_cb[16384] __attribute__((aligned(64)));
static uint32_t vf_cn, vf_clast = ~0u;              /* quadwords taken; the last tag's quadword */
uint64_t ff12_vf_cst[3];                           /* packets taken, packets handed on, quadwords */
static void vf_cflush(void)
{
    if (!vf_cn) return;
    uint32_t *t = (uint32_t *)(void *)(vf_cb + 16 * vf_clast);
    t[0] |= 0x8000u;
    ff12_vf_cst[1]++;
    ff12_vf_flushfn(vf_cb, 0);
    vf_cn = 0; vf_clast = ~0u;
}
static const uint8_t *vf_cd;                        /* (VU data memory of the call) */
static void vf_ckick(uint32_t qw)
{
    const uint8_t *d = vf_cd;
    uint32_t n = 0, tags[64], nt = 0;
    for (int g = 0; g < 64 && n < 1024; g++) {
        uint64_t t;
        memcpy(&t, d + 16 * ((qw + n) & 0x3FF), 8);
        uint32_t nl = (uint32_t)(t & 0x7FFF), eop = (uint32_t)(t >> 15) & 1, fl = (uint32_t)(t >> 58) & 3, nr = (uint32_t)(t >> 60) & 15;
        if (!nr) nr = 16;
        tags[nt++] = n;
        n += 1 + (fl == 0 ? nl * nr : fl == 1 ? (nl * nr + 1) / 2 : nl);
        if (eop) break;
    }
    if (n > 1000) n = 1000;
    if (vf_cn + n > 1000) vf_cflush();
    for (uint32_t i = 0; i < n; i++) memcpy(vf_cb + 16 * (vf_cn + i), d + 16 * ((qw + i) & 0x3FF), 16);
    for (uint32_t k = 0; k < nt; k++) if (tags[k] < n) ((uint32_t *)(void *)(vf_cb + 16 * (vf_cn + tags[k])))[0] &= ~0x8000u;
    vf_clast = vf_cn + tags[nt - 1];
    vf_cn += n;
    ff12_vf_cst[0]++; ff12_vf_cst[2] += n;
}
/* the subroutine 0x3ef: the tag (NLOOP vi03 | EOP, the rest from VU vi09) at vi01, the kick, the other buffer */
static inline __attribute__((always_inline)) void vf_sub(NfxVu *v, uint8_t *d, VfKick kick, u32 ret)
{
    u32 *vi = v->vi;
    vi[15] = ret;
    LQ(20, NXYZW, vi[9]);
    vi[2] = VI(vi[1] - 0x320u);
    vi[3] = VI(vi[3] + 0x4000u);
    vi[3] = VI(vi[3] + 0x4000u);
    ISW(vi[1], 0, vi[3]);
    vi[3] = 0;
    SQ(20, NY | NZ | NW, vi[1]);
    const int br = vi[2] == 0;
    vi[2] = 0x384;
    if (!br) vi[2] = 0x320;
    kick(vi[1] & 0x3FFu);
    vi[1] = vi[2];
    vi[2] = VI(vi[1] + 1u);
}
/* entry 0x00f (0x78): the set-up */
static int vf_setup(NfxVu *restrict v, uint8_t *restrict d)
{
    u32 *vi = v->vi;
    LQ(10, NXYZW, 41); LQ(4, NXYZW, 7); LQ(5, NXYZW, 8); LQ(6, NXYZW, 9); LQ(7, NXYZW, 10);
    LQ(11, NXYZW, 42); LQ(12, NXYZW, 43); LQ(13, NXYZW, 44);   /* (014-016's loads: VF11-13 not read before 018) */
    vf_xf4(v, 10, 4, 5, 6, 7, 10);
    vi[10] = ILW(40, 0);
    vf_xf4(v, 11, 4, 5, 6, 7, 11);
    LQ(21, NXYZW, 11); LQ(22, NXYZW, 12); LQ(23, NXYZW, 13); LQ(24, NXYZW, 14);   /* (01c-01f) */
    vf_xf4(v, 12, 4, 5, 6, 7, 12);
    LQ(17, NXYZW, 41); LQ(18, NXYZW, 42); LQ(19, NXYZW, 43); LQ(20, NXYZW, 44);   /* (020-023) */
    vf_xf4(v, 13, 4, 5, 6, 7, 13);
    vf_xf4(v, 17, 21, 22, 23, 24, 17);
    vf_xf4(v, 18, 21, 22, 23, 24, 18);
    FM(MUL, NV_ACC, 21, 19, 0, NXYZW);             /* 02c-02f (the loads of 02e / 02f between) */
    FM(MADD, NV_ACC, 22, 19, 1, NXYZW);
    vi[11] = 0;
    FM(MADD, NV_ACC, 23, 19, 2, NXYZW);
    LQ(25, NXYZW, 100u + vi[11]);
    FM(MADD, 19, 24, 19, 3, NXYZW);
    LQ(26, NXYZW, 100u + vi[11]);
    vf_xf4(v, 20, 4, 5, 6, 7, 20);
    int br;
    do {                                           /* 034: a vertex, front (VF25) and back (VF26) */
        const u32 i = vi[11];
        FM(ADD, 27, 0, 25, 2, NX);
        vi[10] = VI(vi[10] - 1u);
        FM(ADD, 27, 0, 25, 3, NY);
        FM(ADD, 28, 0, 26, 2, NX);
        FM(ADD, 28, 0, 26, 3, NY);
        FM(ADD, 27, 0, 0, 3, NZ);
        FM(ADD, 28, 0, 0, 3, NZ);
        FM(ADD, 25, 0, 16, 3, NZ);
        FM(MUL, 25, 0, 0, 3, NW);
        FM(SUB, 26, 0, 16, 3, NZ);
        FM(MUL, 26, 0, 0, 3, NW);
        FM(MUL, 25, 25, 16, 1, NXY);
        FM(MUL, 26, 26, 16, 2, NXY);
        SQ(27, NXYZW, 650u + i);
        SQ(28, NXYZW, 750u + i);
        FM(MUL, 2, 25, 25, -1, NXYZ);
        FM(MUL, NV_ACC, 0, 2, 0, NW);
        SQ(25, NXYZW, 600u + i);
        FM(MADD, NV_ACC, 0, 2, 1, NW);
        SQ(26, NXYZW, 700u + i);
        FM(MADD, 2, 0, 2, 2, NW);
        nv_rsqrt(v, 0x3F800000u, v->vf[2][3]);
        vf_len(v, 3, 26);
        FM(MUL, 2, 25, NV_Q, -1, NXYZ);
        nv_rsqrt(v, 0x3F800000u, v->vf[3][3]);
        vf_xf3(v, 2, 2);
        FM(MUL, 3, 26, NV_Q, -1, NXYZ);
        vf_xf4(v, 25, 10, 11, 12, 13, 25);
        nv_div(v, 0x3F800000u, v->vf[25][3]);
        vf_xf3(v, 3, 3);
        vf_xf4(v, 26, 10, 11, 12, 13, 26);
        FM(MUL, 25, 25, NV_Q, -1, NXYZW);
        FM(MUL, 27, 0, NV_Q, -1, NW);
        nv_div(v, 0x3F800000u, v->vf[26][3]);
        SQ(2, NXYZ, 450u + i);
        SQ(3, NXYZ, 550u + i);
        FM(MUL, 26, 26, NV_Q, -1, NXYZW);
        FM(MUL, 28, 0, NV_Q, -1, NW);
        SQ(25, NXYZ, 400u + i);
        SQ(26, NXYZ, 500u + i);
        SQ(27, NW, 600u + i);
        SQ(28, NW, 700u + i);
        FM(SUB, 0, 1, 25, -1, NXYZ); const u32 m68 = nv_mac(v);   /* 068-06f: the box flags */
        FM(SUB, 0, 1, 26, -1, NXYZ); const u32 m69 = nv_mac(v);
        FM(SUB, 0, 25, 0, -1, NXYZ); const u32 m6a = nv_mac(v);
        vi[15] = 0xe0;
        FM(SUB, 0, 26, 0, -1, NXYZ); const u32 m6b = nv_mac(v);
        vi[12] = vi[15] & m68;
        vi[13] = vi[15] & m69;
        vi[14] = vi[15] & m6a;
        vi[15] = vi[15] & m6b;
        vi[12] = vi[12] | vi[14];
        vi[13] = vi[13] | vi[15];
        ISW(400u + i, 3, vi[12]);
        ISW(500u + i, 3, vi[13]);
        LQ(25, NXYZW, 101u + i);
        LQ(26, NXYZW, 101u + i);
        br = (int16_t)vi[10] > 0;
        vi[11] = VI(vi[11] + 1u);
    } while (br);
    vi[11] = 0; vi[12] = 0; vi[13] = 0;            /* 078-07b */
    vi[10] = ILW(40, 1);
    do {                                           /* 07c: a face */
        FM(MUL, 2, 0, 0, 0, NXY);
        vi[10] = VI(vi[10] - 1u);
        FM(ADD, 2, 0, 0, 3, NZ);
        const u32 f = 150u + vi[11];
        FM(MUL, NV_ACC, 17, 2, 0, NXYZW); vi[4] = ILW(f, 0);
        FM(MADD, NV_ACC, 18, 2, 1, NXYZW); vi[5] = ILW(f, 1);
        FM(MADD, 2, 19, 2, 2, NXYZW); vi[6] = ILW(f, 2);
        LQ(24, NXYZW, 400u + vi[4]); LQ(25, NXYZW, 400u + vi[5]); LQ(26, NXYZW, 400u + vi[6]);
        v->ireg = 0xBF800000u;
        FM(MUL, 3, 2, NV_I, -1, NXYZW);
        FM(SUB, 29, 25, 24, -1, NXYZ);
        FM(SUB, 30, 24, 26, -1, NXYZ);
        nv_opm(v, 0, 0, 29, 30);
        nv_opm(v, 1, 0, 30, 29);
        vi[7] = 0x20;
        vi[8] = ILW(400u + vi[5], 3);
        vi[9] = ILW(400u + vi[6], 3);
        vi[7] &= nv_mac(v);
        SQ(2, NXYZW, 250u + vi[12]);
        ISW(200u + vi[12], 0, vi[4]);              /* (090: the delay slot) */
        if (!vi[7]) {
            vi[7] = ILW(400u + vi[4], 3);
            vi[7] |= vi[8];
            vi[7] |= vi[9];
            ISW(200u + vi[12], 1, vi[5]);
            ISW(200u + vi[12], 2, vi[6]);          /* (096) */
            if (!vi[7]) vi[12] = VI(vi[12] + 1u);
        }
        vi[4] = ILW(f, 0);                         /* 098: the back face, the other way round */
        LQ(24, NXYZW, 500u + vi[6]);
        vi[5] = ILW(f, 1);
        LQ(25, NXYZW, 500u + vi[5]);
        vi[6] = ILW(f, 2);
        LQ(26, NXYZW, 500u + vi[4]);
        FM(SUB, 29, 25, 24, -1, NXYZ);
        FM(SUB, 30, 24, 26, -1, NXYZ);
        SQ(3, NXYZW, 250u + vi[12]);
        nv_opm(v, 0, 0, 29, 30);
        nv_opm(v, 1, 0, 30, 29);
        vi[7] = 0x20;
        vi[8] = ILW(500u + vi[5], 3);
        vi[9] = ILW(500u + vi[6], 3);
        vi[7] &= nv_mac(v);
        vi[6] = VI(vi[6] + 0x64u);
        vi[5] = VI(vi[5] + 0x64u);                 /* (0a9: the delay slot) */
        if (!vi[7]) {
            vi[7] = ILW(500u + vi[4], 3);
            vi[7] |= vi[8];
            vi[7] |= vi[9];
            vi[4] = VI(vi[4] + 0x64u);
            ISW(200u + vi[12], 0, vi[4]);          /* (0af) */
            if (!vi[7]) {
                ISW(200u + vi[12], 1, vi[5]);
                ISW(200u + vi[12], 2, vi[6]);
                vi[12] = VI(vi[12] + 1u);
            }
        }
        vi[4] = ILW(f, 3);                         /* 0b3: the edges this face owns (bits 1, 2, 4) */
        static const uint8_t ea[3] = {0, 1, 2}, eb[3] = {1, 2, 0};
        for (int e = 0; e < 3; e++) {
            vi[5] = 1u << e;
            vi[5] = vi[4] & vi[5];
            const int skip = vi[5] == 0;
            vi[6] = ILW(f, eb[e]);                 /* (the delay slot) */
            if (skip) continue;
            vi[5] = ILW(f, ea[e]);
            LQ(24, NXYZW, 400u + vi[5]); LQ(25, NXYZW, 400u + vi[6]); LQ(26, NXYZW, 500u + vi[5]);
            FM(SUB, 29, 25, 24, -1, NXYZ);
            FM(SUB, 30, 24, 26, -1, NXYZ);
            nv_opm(v, 0, 0, 29, 30);
            nv_opm(v, 1, 2, 30, 29);
            vi[7] = 0x20;
            LQ(24, NXYZW, 600u + vi[5]); LQ(25, NXYZW, 600u + vi[6]);
            vi[7] &= nv_mac(v);
            LQ(26, NXYZW, 700u + vi[5]);
            if (!vi[7]) continue;
            FM(SUB, 29, 25, 24, -1, NXYZ); vi[7] = ILW(400u + vi[5], 3);
            FM(SUB, 30, 24, 26, -1, NXYZ); vi[8] = ILW(400u + vi[6], 3);
            vi[9] = vi[8] | vi[7];
            vi[7] = ILW(500u + vi[5], 3);
            vi[8] = ILW(500u + vi[6], 3);
            nv_opm(v, 0, 0, 29, 30); vi[9] |= vi[7];
            nv_opm(v, 1, 2, 30, 29); vi[9] |= vi[8];
            if (vi[9]) continue;
            vf_len(v, 3, 2);
            nv_rsqrt(v, 0x3F800000u, v->vf[3][3]);
            FM(MUL, 3, 2, NV_Q, -1, NXYZ);
            FM(MUL, 2, 2, NV_Q, -1, NXYZ);
            FM(MUL, 3, 3, 0, 3, NZ);
            vf_len(v, 8, 3);
            nv_rsqrt(v, 0x3F800000u, v->vf[8][3]);
            vf_xf3(v, 2, 2);
            FM(MUL, 3, 3, NV_Q, -1, NXYZ);
            ISW(300u + vi[13], 0, vi[5]);
            ISW(300u + vi[13], 1, vi[6]);
            SQ(2, NXYZW, 350u + vi[13]);
            SQ(3, NXYZW, 375u + vi[13]);
            vi[13] = VI(vi[13] + 1u);
        }
        br = (int16_t)vi[10] > 0;
        vi[11] = VI(vi[11] + 1u);
    } while (br);
    return 0x154;
}

/* the colour set-up of a kick mode: VF07 = clamp(VF10 x VF15), VF10 = clamp(VF10 x VF14) to 0..255, FTOI0 (VF10 =
   ITOF0 of VU 53 already) */
static inline __attribute__((always_inline)) void vf_cols(NfxVu *v)
{
    FM(MUL, 7, 10, 15, -1, NXYZW);
    FM(MUL, 10, 10, 14, -1, NXYZW);
    nv_minmax(v, 1, 7, 7, 0, 0, NXYZW);
    v->ireg = 0x437F0000u;
    nv_minmax(v, 1, 10, 10, 0, 0, NXYZW);
    nv_minmax(v, 0, 7, 7, NV_I, -1, NXYZW);
    nv_minmax(v, 0, 10, 10, NV_I, -1, NXYZW);
    nv_ftoi(v, 7, 7, 0, NXYZW);
}
/* the screen ST tail of modes A / B / C / D: r.x = r.x * 31.z + 31.x, r.y = r.y * 31.w + 31.y */
static inline __attribute__((always_inline)) void vf_st31a(NfxVu *v, int r)
{
    FM(MUL, r, r, 31, 2, NX);
    FM(MUL, r, r, 31, 3, NY);
}
static int vf_kicks_cde(NfxVu *restrict v, uint8_t *restrict d, VfKick kick);
/* entry 0x155 (0xaa8): the kicks */
static int vf_kicks(NfxVu *restrict v, uint8_t *restrict d, VfKick kick)
{
    u32 *vi = v->vi;
    vi[1] = ILW(54, 2);
    vi[15] = VI(vi[1] + 0x12u);
    kick(vi[15] & 0x3FFu);
    vi[7] = ILW(51, 0);
    vi[14] = ILW(51, 1);
    LQ(31, NXYZW, 50); LQ(8, NXYZW, 52); LQ(9, NXYZW, 54);
    vi[1] = 0x320; vi[2] = 0x321; vi[3] = 0;
    vi[8] = 1; vi[8] = vi[7] & vi[8];
    LQ(10, NXYZW, 53);
    nv_itof(v, 10, 10, 0, NXYZW);
    if (vi[8]) {                                   /* ---- mode A (51.x bit 0): ST from 650 / 750, VF19 offsets */
        vf_cols(v);
        vi[9] = 2;
        vi[10] = vi[12];
        vi[11] = 0;
        const int none = vi[12] == 0;
        nv_ftoi(v, 10, 10, 0, NXYZW);
        if (!none) {
            int br;
            do {                                   /* 16e: a triangle */
                vi[10] = VI(vi[10] - 1u);
                const u32 t = 200u + vi[11];
                vi[4] = ILW(t, 0); vi[5] = ILW(t, 1); vi[6] = ILW(t, 2);
                LQ(24, NXYZW, 400u + vi[4]); LQ(25, NXYZW, 400u + vi[5]); LQ(26, NXYZW, 400u + vi[6]);
                LQ(27, NXYZW, 650u + vi[4]); LQ(28, NXYZW, 650u + vi[5]); LQ(29, NXYZW, 650u + vi[6]);
                const int y = vi[14] != 0;
                LQ(19, NXYZW, 250u + vi[11]);
                if (y) { FM(MUL, 27, 27, 9, 1, NY); FM(MUL, 28, 28, 9, 1, NY); FM(MUL, 29, 29, 9, 1, NY); }
                FM(MUL, 19, 19, 8, 3, NXY);
                FM(ADD, 27, 27, 19, -1, NXY); FM(ADD, 28, 28, 19, -1, NXY); FM(ADD, 29, 29, 19, -1, NXY);
                FM(MUL, 27, 27, 31, 2, NX); LQ(2, NXYZW, 600u + vi[4]);
                FM(MUL, 27, 27, 31, 3, NY); LQ(3, NXYZW, 600u + vi[5]);
                FM(MUL, 28, 28, 31, 2, NX); LQ(4, NXYZW, 600u + vi[6]);
                FM(MUL, 28, 28, 31, 3, NY);
                vf_st31a(v, 29);
                FM(ADD, 27, 27, 31, -1, NXY); FM(ADD, 28, 28, 31, -1, NXY); FM(ADD, 29, 29, 31, -1, NXY);
                nv_ftoi(v, 24, 24, 4, NXYZ); SQ(10, NXYZW, vi[2] + 1u);
                nv_ftoi(v, 25, 25, 4, NXYZ); SQ(10, NXYZW, vi[2] + 4u);
                nv_ftoi(v, 26, 26, 4, NXYZ); SQ(10, NXYZW, vi[2] + 7u);
                FM(MUL, 27, 27, 2, 3, NXYZ); SQ(24, NXYZW, vi[2] + 2u);
                FM(MUL, 28, 28, 3, 3, NXYZ); SQ(25, NXYZW, vi[2] + 5u);
                FM(MUL, 29, 29, 4, 3, NXYZ); SQ(26, NXYZW, vi[2] + 8u);
                vi[3] = VI(vi[3] + 1u);
                SQ(27, NXYZW, vi[2]); SQ(28, NXYZW, vi[2] + 3u); SQ(29, NXYZW, vi[2] + 6u);
                vi[2] = VI(vi[2] + 9u);
                vf_sub(v, d, kick, 0x196);
                br = (int16_t)vi[10] > 0;
                vi[11] = VI(vi[11] + 1u);
            } while (br);
        }
        if (vi[13]) {
            vi[9] = 3; vi[10] = vi[13]; vi[11] = 0;
            int br;
            do {                                   /* 19d: an edge strip */
                vi[10] = VI(vi[10] - 1u);
                const u32 e = vi[11];
                vi[4] = ILW(300u + e, 0); vi[5] = ILW(300u + e, 1);
                LQ(2, NXYZW, 350u + e);
                LQ(23, NXYZW, 400u + vi[4]); LQ(24, NXYZW, 400u + vi[5]); LQ(25, NXYZW, 500u + vi[4]); LQ(26, NXYZW, 500u + vi[5]);
                LQ(27, NXYZW, 650u + vi[4]); LQ(28, NXYZW, 650u + vi[5]); LQ(29, NXYZW, 750u + vi[4]); LQ(30, NXYZW, 750u + vi[5]);
                LQ(3, NXYZW, 375u + e);
                const int y = vi[14] != 0;
                LQ(4, NXYZW, 375u + e);
                if (y) { FM(MUL, 27, 27, 9, 1, NY); FM(MUL, 28, 28, 9, 1, NY); FM(MUL, 29, 29, 9, 1, NY); FM(MUL, 30, 30, 9, 1, NY); }
                FM(MUL, 3, 3, 9, 0, NXY);
                v->ireg = 0xBD4CCCCDu;
                FM(MUL, 4, 4, NV_I, -1, NXY);
                FM(ADD, 3, 3, 4, -1, NXY);
                FM(ADD, 27, 27, 4, -1, NXY);
                FM(ADD, 29, 29, 3, -1, NXY);
                FM(ADD, 28, 28, 4, -1, NXY);
                FM(ADD, 30, 30, 3, -1, NXY);
                LQ(19, NXYZW, 350u + e);
                FM(MUL, 19, 19, 8, 3, NXY);
                FM(ADD, 27, 27, 19, -1, NXY); FM(ADD, 28, 28, 19, -1, NXY); FM(ADD, 29, 29, 19, -1, NXY); FM(ADD, 30, 30, 19, -1, NXY);
                vf_st31a(v, 27); vf_st31a(v, 28); vf_st31a(v, 29); vf_st31a(v, 30);
                FM(ADD, 27, 27, 31, -1, NXY); SQ(7, NXYZW, vi[2] + 1u);
                FM(ADD, 28, 28, 31, -1, NXY); SQ(7, NXYZW, vi[2] + 4u);
                FM(ADD, 29, 29, 31, -1, NXY); SQ(7, NXYZW, vi[2] + 7u);
                FM(ADD, 30, 30, 31, -1, NXY); SQ(7, NXYZW, vi[2] + 10u);
                nv_ftoi(v, 23, 23, 4, NXYZ); LQ(2, NXYZW, 600u + vi[4]);
                nv_ftoi(v, 24, 24, 4, NXYZ); LQ(3, NXYZW, 600u + vi[5]);
                nv_ftoi(v, 25, 25, 4, NXYZ); LQ(4, NXYZW, 700u + vi[4]);
                nv_ftoi(v, 26, 26, 4, NXYZ); LQ(5, NXYZW, 700u + vi[5]);
                FM(MUL, 27, 27, 3, 3, NXYZ); SQ(23, NXYZW, vi[2] + 2u);
                FM(MUL, 28, 28, 2, 3, NXYZ); SQ(24, NXYZW, vi[2] + 5u);
                FM(MUL, 29, 29, 5, 3, NXYZ); SQ(25, NXYZW, vi[2] + 8u);
                FM(MUL, 30, 30, 4, 3, NXYZ); SQ(26, NXYZW, vi[2] + 11u);
                SQ(28, NXYZW, vi[2]); SQ(27, NXYZW, vi[2] + 3u); SQ(30, NXYZW, vi[2] + 6u); SQ(29, NXYZW, vi[2] + 9u);
                vi[2] = VI(vi[2] + 12u);
                vi[3] = VI(vi[3] + 1u);
                vf_sub(v, d, kick, 0x1d8);
                br = (int16_t)vi[10] > 0;
                vi[11] = VI(vi[11] + 1u);
            } while (br);
        }
        vi[15] = 0x10;
        kick(0x10);
        return 0x1df;
    }
    vi[8] = 2; vi[8] = vi[7] & vi[8];              /* 1e0 */
    LQ(10, NXYZW, 53);
    nv_itof(v, 10, 10, 0, NXYZW);
    if (vi[8]) {                                   /* ---- mode B (bit 1): ST from the normals 450 / 550 */
        vf_cols(v);
        const int none = vi[12] == 0;
        nv_ftoi(v, 10, 10, 0, NXYZW);
        if (!none) {
            vi[9] = 2; vi[10] = vi[12]; vi[11] = 0;
            int br;
            do {                                   /* 1f1 */
                const u32 t = 200u + vi[11];
                vi[4] = ILW(t, 0); vi[5] = ILW(t, 1); vi[6] = ILW(t, 2);
                LQ(27, NXYZW, 450u + vi[4]); LQ(28, NXYZW, 450u + vi[5]); LQ(29, NXYZW, 450u + vi[6]);
                v->ireg = 0x3F000000u;
                FM(MUL, 27, 27, NV_I, -1, NX); LQ(24, NXYZW, 400u + vi[4]);
                FM(MUL, 28, 28, NV_I, -1, NX); LQ(25, NXYZW, 400u + vi[5]);
                FM(MUL, 29, 29, NV_I, -1, NX); LQ(26, NXYZW, 400u + vi[6]);
                v->ireg = 0xBF000000u;
                FM(MUL, 27, 27, NV_I, -1, NY); vi[10] = VI(vi[10] - 1u);
                FM(MUL, 28, 28, NV_I, -1, NY);
                FM(MUL, 29, 29, NV_I, -1, NY);
                FM(ADD, 27, 27, NV_I, -1, NXY); FM(ADD, 28, 28, NV_I, -1, NXY); FM(ADD, 29, 29, NV_I, -1, NXY);
                const int y = vi[14] != 0;
                LQ(20, NXYZW, 250u + vi[11]);
                if (y) { FM(MUL, 27, 27, 9, 1, NY); FM(MUL, 28, 28, 9, 1, NY); FM(MUL, 29, 29, 9, 1, NY); }
                FM(MUL, 20, 20, 8, 3, NXY);
                nv_ftoi(v, 24, 24, 4, NXYZ); SQ(10, NXYZW, vi[2] + 1u);
                nv_ftoi(v, 25, 25, 4, NXYZ); SQ(10, NXYZW, vi[2] + 4u);
                nv_ftoi(v, 26, 26, 4, NXYZ); SQ(10, NXYZW, vi[2] + 7u);
                FM(ADD, 27, 27, 20, -1, NXY); FM(ADD, 28, 28, 20, -1, NXY); FM(ADD, 29, 29, 20, -1, NXY);
                FM(ADD, 27, 0, 0, 3, NZ); FM(ADD, 28, 0, 0, 3, NZ); FM(ADD, 29, 0, 0, 3, NZ);
                vf_st31a(v, 27); vf_st31a(v, 28); vf_st31a(v, 29);
                FM(ADD, 27, 27, 31, -1, NXY); SQ(24, NXYZW, vi[2] + 2u);
                FM(ADD, 28, 28, 31, -1, NXY); SQ(25, NXYZW, vi[2] + 5u);
                FM(ADD, 29, 29, 31, -1, NXY); SQ(26, NXYZW, vi[2] + 8u);
                SQ(27, NXYZW, vi[2]); SQ(28, NXYZW, vi[2] + 3u); SQ(29, NXYZW, vi[2] + 6u);
                vi[2] = VI(vi[2] + 9u);
                vi[3] = VI(vi[3] + 1u);
                vf_sub(v, d, kick, 0x220);
                br = (int16_t)vi[10] > 0;
                vi[11] = VI(vi[11] + 1u);
            } while (br);
        }
        if (vi[13]) {
            vi[9] = 3; vi[10] = vi[13]; vi[11] = 0;
            int br;
            do {                                   /* 227 */
                const u32 e = vi[11];
                vi[4] = ILW(300u + e, 0); vi[5] = ILW(300u + e, 1);
                LQ(27, NXYZW, 450u + vi[4]); LQ(28, NXYZW, 450u + vi[5]); LQ(29, NXYZW, 550u + vi[4]); LQ(30, NXYZW, 550u + vi[5]);
                v->ireg = 0x3F000000u;
                FM(MUL, 27, 27, NV_I, -1, NX); LQ(23, NXYZW, 400u + vi[4]);
                FM(MUL, 28, 28, NV_I, -1, NX); LQ(24, NXYZW, 400u + vi[5]);
                FM(MUL, 29, 29, NV_I, -1, NX); LQ(25, NXYZW, 500u + vi[4]);
                FM(MUL, 30, 30, NV_I, -1, NX); LQ(26, NXYZW, 500u + vi[5]);
                v->ireg = 0xBF000000u;
                FM(MUL, 27, 27, NV_I, -1, NY); LQ(2, NXYZW, 350u + e);
                FM(MUL, 28, 28, NV_I, -1, NY); vi[10] = VI(vi[10] - 1u);
                FM(MUL, 29, 29, NV_I, -1, NY);
                FM(MUL, 30, 30, NV_I, -1, NY);
                FM(ADD, 27, 27, NV_I, -1, NXY); FM(ADD, 28, 28, NV_I, -1, NXY); FM(ADD, 29, 29, NV_I, -1, NXY); FM(ADD, 30, 30, NV_I, -1, NXY);
                const int y = vi[14] != 0;
                LQ(19, NXYZW, 350u + e);
                if (y) { FM(MUL, 27, 27, 9, 1, NY); FM(MUL, 28, 28, 9, 1, NY); FM(MUL, 29, 29, 9, 1, NY); FM(MUL, 30, 30, 9, 1, NY); }
                FM(MUL, 19, 19, 8, 3, NXY);
                nv_ftoi(v, 23, 23, 4, NXYZ); SQ(7, NXYZW, vi[2] + 1u);
                nv_ftoi(v, 24, 24, 4, NXYZ); SQ(7, NXYZW, vi[2] + 4u);
                nv_ftoi(v, 25, 25, 4, NXYZ); SQ(7, NXYZW, vi[2] + 7u);
                nv_ftoi(v, 26, 26, 4, NXYZ); SQ(7, NXYZW, vi[2] + 10u);
                FM(ADD, 27, 27, 19, -1, NXY); FM(ADD, 28, 28, 19, -1, NXY); FM(ADD, 29, 29, 19, -1, NXY); FM(ADD, 30, 30, 19, -1, NXY);
                FM(ADD, 27, 0, 0, 3, NZ); FM(ADD, 28, 0, 0, 3, NZ); FM(ADD, 29, 0, 0, 3, NZ); FM(ADD, 30, 0, 0, 3, NZ);
                vf_st31a(v, 27); vf_st31a(v, 28); vf_st31a(v, 29); vf_st31a(v, 30);
                FM(ADD, 27, 27, 31, -1, NXY); SQ(23, NXYZW, vi[2] + 2u);
                FM(ADD, 28, 28, 31, -1, NXY); SQ(24, NXYZW, vi[2] + 5u);
                FM(ADD, 29, 29, 31, -1, NXY); SQ(25, NXYZW, vi[2] + 8u);
                FM(ADD, 30, 30, 31, -1, NXY); SQ(26, NXYZW, vi[2] + 11u);
                SQ(27, NXYZW, vi[2]); SQ(28, NXYZW, vi[2] + 3u); SQ(29, NXYZW, vi[2] + 6u); SQ(30, NXYZW, vi[2] + 9u);
                vi[2] = VI(vi[2] + 12u);
                vi[3] = VI(vi[3] + 1u);
                vf_sub(v, d, kick, 0x261);
                br = (int16_t)vi[10] > 0;
                vi[11] = VI(vi[11] + 1u);
            } while (br);
        }
        vi[15] = 0x10;
        kick(0x10);
        return 0x268;
    }
    return vf_kicks_cde(v, d, kick);
}

/* modes C / D (51.x bits 2 / 3): ST from the screen position (x - 1792) / 512, (y - 1824) / 448 (or / 512 with 51.y),
   D adding the normals; mode E (none): flat colour by the light (VF11) through the face normals, no texture */
static int vf_kicks_cde(NfxVu *restrict v, uint8_t *restrict d, VfKick kick)
{
    u32 *vi = v->vi;
    for (int md = 0; md < 2; md++) {               /* C (md 0), D (md 1) */
        vi[8] = md ? 8 : 4; vi[8] = vi[7] & vi[8];
        LQ(10, NXYZW, 53);
        nv_itof(v, 10, 10, 0, NXYZW);
        if (!vi[8]) continue;
        vf_cols(v);
        const int none = vi[12] == 0;
        nv_ftoi(v, 10, 10, 0, NXYZW);
        if (!none) {
            vi[9] = 2; vi[10] = vi[12]; vi[11] = 0;
            int br;
            do {                                   /* 27a / 30b: a triangle */
                vi[10] = VI(vi[10] - 1u);
                const u32 t = 200u + vi[11];
                vi[4] = ILW(t, 0); vi[5] = ILW(t, 1); vi[6] = ILW(t, 2);
                LQ(24, NXYZW, 400u + vi[4]); LQ(25, NXYZW, 400u + vi[5]); LQ(26, NXYZW, 400u + vi[6]);
                LQ(27, NXYZW, 600u + vi[4]); LQ(28, NXYZW, 600u + vi[5]); LQ(29, NXYZW, 600u + vi[6]);
                FM(ADD, 27, 0, 0, 3, NZ); v->ireg = 0x44E00000u;
                FM(SUB, 27, 24, NV_I, -1, NX); FM(SUB, 28, 25, NV_I, -1, NX); FM(SUB, 29, 26, NV_I, -1, NX);
                FM(ADD, 28, 0, 0, 3, NZ); v->ireg = 0x44E40000u;
                FM(SUB, 27, 24, NV_I, -1, NY); FM(SUB, 28, 25, NV_I, -1, NY); FM(SUB, 29, 26, NV_I, -1, NY);
                FM(ADD, 29, 0, 0, 3, NZ); v->ireg = 0x3B000000u;
                FM(MUL, 27, 27, NV_I, -1, NX); FM(MUL, 28, 28, NV_I, -1, NX); FM(MUL, 29, 29, NV_I, -1, NX);
                v->ireg = vi[14] ? 0x3B000000u : 0x3B124921u;
                if (!md) {
                    FM(MUL, 27, 27, NV_I, -1, NY); LQ(20, NXYZW, 250u + vi[11]);
                    FM(MUL, 28, 28, NV_I, -1, NY);
                    FM(MUL, 29, 29, NV_I, -1, NY);
                    FM(MUL, 20, 20, 8, 3, NXY);
                    nv_ftoi(v, 24, 24, 4, NXYZ); SQ(10, NXYZW, vi[2] + 1u);
                    nv_ftoi(v, 25, 25, 4, NXYZ); SQ(10, NXYZW, vi[2] + 4u);
                    nv_ftoi(v, 26, 26, 4, NXYZ); SQ(10, NXYZW, vi[2] + 7u);
                    FM(ADD, 27, 27, 20, -1, NXY); FM(ADD, 28, 28, 20, -1, NXY); FM(ADD, 29, 29, 20, -1, NXY);
                } else {
                    FM(MUL, 27, 27, NV_I, -1, NY); LQ(20, NXYZW, 450u + vi[4]);
                    FM(MUL, 28, 28, NV_I, -1, NY); LQ(21, NXYZW, 450u + vi[5]);
                    FM(MUL, 29, 29, NV_I, -1, NY); LQ(22, NXYZW, 450u + vi[6]);
                    nv_ftoi(v, 24, 24, 4, NXYZ); SQ(10, NXYZW, vi[2] + 1u);
                    FM(MUL, 20, 20, 8, 3, NXY); FM(MUL, 21, 21, 8, 3, NXY); FM(MUL, 22, 22, 8, 3, NXY);
                    nv_ftoi(v, 25, 25, 4, NXYZ); SQ(10, NXYZW, vi[2] + 4u);
                    FM(ADD, 27, 27, 20, -1, NXY); FM(ADD, 28, 28, 21, -1, NXY); FM(ADD, 29, 29, 22, -1, NXY);
                    nv_ftoi(v, 26, 26, 4, NXYZ); SQ(10, NXYZW, vi[2] + 7u);
                }
                vf_st31a(v, 27); vf_st31a(v, 28); vf_st31a(v, 29);
                FM(ADD, 27, 27, 31, -1, NXY); SQ(24, NXYZW, vi[2] + 2u);
                FM(ADD, 28, 28, 31, -1, NXY); SQ(25, NXYZW, vi[2] + 5u);
                FM(ADD, 29, 29, 31, -1, NXY); SQ(26, NXYZW, vi[2] + 8u);
                vi[3] = VI(vi[3] + 1u);
                SQ(27, NXYZW, vi[2]); SQ(28, NXYZW, vi[2] + 3u); SQ(29, NXYZW, vi[2] + 6u);
                vi[2] = VI(vi[2] + 9u);
                vf_sub(v, d, kick, md ? 0x33f : 0x2ac);
                br = (int16_t)vi[10] > 0;
                vi[11] = VI(vi[11] + 1u);
            } while (br);
        }
        if (vi[13]) {
            vi[9] = 3; vi[10] = vi[13]; vi[11] = 0;
            int br;
            do {                                   /* 2b3 / 346: an edge strip */
                vi[10] = VI(vi[10] - 1u);
                const u32 e = vi[11];
                vi[4] = ILW(300u + e, 0); vi[5] = ILW(300u + e, 1);
                LQ(2, NXYZW, 350u + e);
                LQ(23, NXYZW, 400u + vi[4]); LQ(24, NXYZW, 400u + vi[5]); LQ(25, NXYZW, 500u + vi[4]); LQ(26, NXYZW, 500u + vi[5]);
                LQ(27, NXYZW, 600u + vi[4]); LQ(28, NXYZW, 600u + vi[5]); LQ(29, NXYZW, 700u + vi[4]); LQ(30, NXYZW, 700u + vi[5]);
                FM(ADD, 27, 0, 0, 3, NZ); v->ireg = 0x44E00000u;
                FM(SUB, 27, 23, NV_I, -1, NX); FM(SUB, 28, 24, NV_I, -1, NX); FM(SUB, 29, 25, NV_I, -1, NX); FM(SUB, 30, 26, NV_I, -1, NX);
                FM(ADD, 28, 0, 0, 3, NZ); v->ireg = 0x44E40000u;
                FM(SUB, 27, 23, NV_I, -1, NY); FM(SUB, 28, 24, NV_I, -1, NY); FM(SUB, 29, 25, NV_I, -1, NY); FM(SUB, 30, 26, NV_I, -1, NY);
                FM(ADD, 29, 0, 0, 3, NZ); v->ireg = 0x3B000000u;
                FM(MUL, 27, 27, NV_I, -1, NX); FM(MUL, 28, 28, NV_I, -1, NX); FM(MUL, 29, 29, NV_I, -1, NX); FM(MUL, 30, 30, NV_I, -1, NX);
                if (md) { FM(ADD, 30, 0, 0, 3, NZ); v->ireg = 0x3B124921u; }   /* (361) */
                FM(ADD, 30, 0, 0, 3, NZ);          /* (2cf / 363: the delay slot) */
                v->ireg = vi[14] ? 0x3B000000u : 0x3B124921u;
                if (!md) {
                    FM(MUL, 27, 27, NV_I, -1, NY); FM(MUL, 28, 28, NV_I, -1, NY); FM(MUL, 29, 29, NV_I, -1, NY); FM(MUL, 30, 30, NV_I, -1, NY);
                    LQ(19, NXYZW, 350u + e);
                    nv_ftoi(v, 23, 23, 4, NXYZ); SQ(7, NXYZW, vi[2] + 1u);
                    nv_ftoi(v, 24, 24, 4, NXYZ); SQ(7, NXYZW, vi[2] + 4u);
                    nv_ftoi(v, 25, 25, 4, NXYZ); SQ(7, NXYZW, vi[2] + 7u);
                    nv_ftoi(v, 26, 26, 4, NXYZ); SQ(7, NXYZW, vi[2] + 10u);
                    FM(MUL, 19, 19, 8, 3, NXY);
                    FM(ADD, 27, 27, 19, -1, NXY); FM(ADD, 28, 28, 19, -1, NXY); FM(ADD, 29, 29, 19, -1, NXY); FM(ADD, 30, 30, 19, -1, NXY);
                } else {
                    FM(MUL, 27, 27, NV_I, -1, NY); LQ(19, NXYZW, 450u + vi[4]);
                    FM(MUL, 28, 28, NV_I, -1, NY); LQ(20, NXYZW, 450u + vi[5]);
                    FM(MUL, 29, 29, NV_I, -1, NY); LQ(21, NXYZW, 550u + vi[4]);
                    FM(MUL, 30, 30, NV_I, -1, NY); LQ(22, NXYZW, 550u + vi[5]);
                    nv_ftoi(v, 23, 23, 4, NXYZ); SQ(7, NXYZW, vi[2] + 1u);
                    nv_ftoi(v, 24, 24, 4, NXYZ); SQ(7, NXYZW, vi[2] + 4u);
                    nv_ftoi(v, 25, 25, 4, NXYZ); SQ(7, NXYZW, vi[2] + 7u);
                    nv_ftoi(v, 26, 26, 4, NXYZ); SQ(7, NXYZW, vi[2] + 10u);
                    FM(MUL, 19, 19, 8, 3, NXY); FM(MUL, 20, 20, 8, 3, NXY); FM(MUL, 21, 21, 8, 3, NXY); FM(MUL, 22, 22, 8, 3, NXY);
                    FM(ADD, 27, 27, 19, -1, NXY); FM(ADD, 28, 28, 20, -1, NXY); FM(ADD, 29, 29, 21, -1, NXY); FM(ADD, 30, 30, 22, -1, NXY);
                }
                vf_st31a(v, 27); vf_st31a(v, 28); vf_st31a(v, 29); vf_st31a(v, 30);
                FM(ADD, 27, 27, 31, -1, NXY); SQ(23, NXYZW, vi[2] + 2u);
                FM(ADD, 28, 28, 31, -1, NXY); SQ(24, NXYZW, vi[2] + 5u);
                FM(ADD, 29, 29, 31, -1, NXY); SQ(25, NXYZW, vi[2] + 8u);
                FM(ADD, 30, 30, 31, -1, NXY); SQ(26, NXYZW, vi[2] + 11u);
                SQ(27, NXYZW, vi[2]); SQ(28, NXYZW, vi[2] + 3u); SQ(29, NXYZW, vi[2] + 6u); SQ(30, NXYZW, vi[2] + 9u);
                vi[2] = VI(vi[2] + 12u);
                vi[3] = VI(vi[3] + 1u);
                vf_sub(v, d, kick, md ? 0x388 : 0x2f2);
                br = (int16_t)vi[10] > 0;
                vi[11] = VI(vi[11] + 1u);
            } while (br);
        }
        vi[15] = 0x10;
        kick(0x10);
        return md ? 0x38f : 0x2f9;
    }
    /* ---- mode E (390) */
    LQ(10, NXYZW, 53);
    vi[8] = ILW(51, 2);
    nv_itof(v, 10, 10, 0, NXYZW);
    FM(MUL, 10, 10, 16, 0, NW);
    if (!vi[8]) {
        LQ(11, NXYZW, 52); LQ(4, NXYZW, 11); LQ(5, NXYZW, 12); LQ(6, NXYZW, 13);
        FM(MUL, NV_ACC, 4, 11, 0, NXYZW);
        FM(MADD, NV_ACC, 5, 11, 1, NXYZW);
        FM(MADD, 11, 6, 11, 2, NXYZW);
    } else {
        FM(ADD, 11, 0, 0, -1, NXY);
        FM(ADD, 11, 0, 0, 3, NZ);
    }
    if (vi[12]) {
        vi[9] = 0; vi[10] = vi[12]; vi[11] = 0;
        int br;
        do {                                       /* 3a5: a flat triangle */
            LQ(2, NXYZW, 250u + vi[11]);
            const u32 t = 200u + vi[11];
            vi[4] = ILW(t, 0); vi[5] = ILW(t, 1); vi[6] = ILW(t, 2);
            FM(MUL, 3, 11, 2, -1, NXYZ); LQ(24, NXYZW, 400u + vi[4]);
            FM(MUL, NV_ACC, 0, 3, 0, NW); LQ(25, NXYZW, 400u + vi[5]);
            FM(MADD, NV_ACC, 0, 3, 1, NW); LQ(26, NXYZW, 400u + vi[6]);
            FM(MADD, 3, 0, 3, 2, NW);
            nv_minmax(v, 1, 3, 3, 0, 0, NW); nv_move(v, 28, 10, NXYZW);
            FM(MUL, 3, 3, 3, 3, NW); vi[10] = VI(vi[10] - 1u);
            FM(MUL, 3, 3, 3, 3, NW);
            FM(MUL, 3, 3, 3, 3, NW);
            nv_ftoi(v, 24, 24, 4, NXYZ); nv_ftoi(v, 25, 25, 4, NXYZ); nv_ftoi(v, 26, 26, 4, NXYZ);
            FM(MUL, 28, 28, 3, 3, NW);
            nv_ftoi(v, 28, 28, 0, NXYZW);
            vi[3] = VI(vi[3] + 1u);
            nv_minmax(v, 1, 28, 28, 0, 0, NXYZW);
            v->ireg = 0x437F0000u;
            nv_minmax(v, 0, 28, 28, NV_I, -1, NXYZW);
            SQ(24, NXYZW, vi[2] + 1u); SQ(25, NXYZW, vi[2] + 2u); SQ(26, NXYZW, vi[2] + 3u); SQ(28, NXYZW, vi[2]);
            vi[2] = VI(vi[2] + 7u);
            vf_sub(v, d, kick, 0x3c0);
            br = (int16_t)vi[10] > 0;
            vi[11] = VI(vi[11] + 1u);
        } while (br);
    }
    if (vi[13]) {
        vi[9] = 1; vi[10] = vi[13]; vi[11] = 0;
        int br;
        do {                                       /* 3c7: a flat edge strip */
            const u32 e = vi[11];
            vi[4] = ILW(300u + e, 0); vi[5] = ILW(300u + e, 1);
            LQ(2, NXYZW, 350u + e);
            LQ(23, NXYZW, 400u + vi[4]); LQ(24, NXYZW, 400u + vi[5]); LQ(25, NXYZW, 500u + vi[4]);
            FM(MUL, 3, 11, 2, -1, NXYZ); vi[10] = VI(vi[10] - 1u);
            FM(MUL, NV_ACC, 0, 3, 0, NW);
            FM(MADD, NV_ACC, 0, 3, 1, NW);
            FM(MADD, 3, 0, 3, 2, NW);
            nv_minmax(v, 1, 3, 3, 0, 0, NW); nv_move(v, 28, 10, NXYZW);
            LQ(26, NXYZW, 500u + vi[5]);
            FM(MUL, 3, 3, 3, 3, NW);
            FM(MUL, 3, 3, 3, 3, NW);
            FM(MUL, 3, 3, 3, 3, NW);
            nv_ftoi(v, 23, 23, 4, NXYZ); nv_ftoi(v, 24, 24, 4, NXYZ); nv_ftoi(v, 25, 25, 4, NXYZ); nv_ftoi(v, 26, 26, 4, NXYZ);
            FM(MUL, 28, 28, 3, 3, NW);
            nv_ftoi(v, 28, 28, 0, NXYZW);
            nv_minmax(v, 1, 28, 28, 0, 0, NXYZW);
            v->ireg = 0x437F0000u;
            SQ(23, NXYZW, vi[2] + 1u);
            nv_minmax(v, 0, 28, 28, NV_I, -1, NXYZW);
            SQ(24, NXYZW, vi[2] + 2u); SQ(25, NXYZW, vi[2] + 3u); SQ(26, NXYZW, vi[2] + 4u); SQ(28, NXYZW, vi[2]);
            vi[2] = VI(vi[2] + 5u);
            vi[3] = VI(vi[3] + 1u);
            vf_sub(v, d, kick, 0x3e7);
            br = (int16_t)vi[10] > 0;
            vi[11] = VI(vi[11] + 1u);
        } while (br);
    }
    vi[15] = 0x10;
    kick(0x10);
    return 0x3ee;
}

/* --vflush 2: the kick entry run by its translation with the XGKICKs joined as --vflush 3 joins the native's (the
   translated code kept: it is already float-local; the saving is the per-kick hand-on) */
int ff12_vu1_7bae602e14424516(R5900Ctx *c, uint32_t addr);
extern void (*ff12_vu1_kick_hook)(uint32_t qw);
int ff12_vflush_tr(R5900Ctx *c, uint64_t unit, uint32_t addr, uint8_t *data)
{
    if (unit != VF_UAA || addr != 0xaa8 || ff12_vu1_kick_hook) return 0;
    vf_cd = data;
    ff12_vu1_kick_hook = vf_ckick;
    c->vu_backedges = 0;
    int r = ff12_vu1_7bae602e14424516(c, addr);
    ff12_vu1_kick_hook = NULL;
    vf_cflush();
    (void)r;
    return 1;
}

/* the run (ff12_nfx.c calls it for the two units when --vflush & 1): the TPC it leaves, -1 = not an entry it takes */
int ff12_vflush_run(NfxVu *v, uint8_t *d, uint32_t pc, void (*kick)(uint32_t qw), uint64_t unit)
{
    if (unit == VF_U78 && (pc == 0xf || pc == 0xd)) return vf_setup(v, d);
    if (unit == VF_UAA && pc == 0x155) {
        if (!(ff12_vflush & 2)) return vf_kicks(v, d, kick);
        vf_cd = d;
        int tpc = vf_kicks(v, d, vf_ckick);
        vf_cflush();
        return tpc;
    }
    return -1;
}

#ifndef HLE_VITA
/* ================================================================== host FF12_VFREPLAY=<device log with VFCAP records> */
int ff12_vu1_9db7cf7b0b4f819d(R5900Ctx *c, uint32_t addr);
int ff12_vu1_7bae602e14424516(R5900Ctx *c, uint32_t addr);
extern void (*ff12_vu1_kick_hook)(uint32_t qw);
#define RK_MAX 256
typedef struct { uint32_t at, n; uint8_t q[1024 * 16]; } RpKick;
static RpKick *rk_t, *rk_n;
static int rk_nt, rk_nn;
static const uint8_t *rk_mem;
static uint32_t rp_len(const uint8_t *d, uint32_t qw)
{
    uint32_t n = 0;
    for (int g = 0; g < 1024 && n < 1024; g++) {
        uint64_t t;
        memcpy(&t, d + 16 * ((qw + n) & 0x3FF), 8);
        uint32_t nl = (uint32_t)(t & 0x7FFF), eop = (uint32_t)(t >> 15) & 1, fl = (uint32_t)(t >> 58) & 3, nr = (uint32_t)(t >> 60) & 15;
        if (!nr) nr = 16;
        n += 1 + (fl == 0 ? nl * nr : fl == 1 ? (nl * nr + 1) / 2 : nl);
        if (eop) break;
    }
    return n > 1024 ? 1024 : n;
}
static void rp_rec(RpKick *k, int *nk, const uint8_t *d, uint32_t qw)
{
    if (*nk >= RK_MAX) { (*nk)++; return; }
    RpKick *p = &k[(*nk)++];
    p->at = qw & 0x3FF;
    p->n = rp_len(d, qw);
    for (uint32_t i = 0; i < p->n; i++) memcpy(p->q + 16 * i, d + 16 * ((qw + i) & 0x3FF), 16);
}
static void rp_hook_t(uint32_t qw) { rp_rec(rk_t, &rk_nt, rt_vu1_mem, qw); }
static void rp_kick_n(uint32_t qw) { rp_rec(rk_n, &rk_nn, rk_mem, qw); }
static void rp_flush_n(const uint8_t *buf, uint32_t qw) { rp_rec(rk_n, &rk_nn, buf, qw); }
extern void (*ff12_vf_flushfn)(const uint8_t *buf, uint32_t qw);
static int hexw(const char *s, uint32_t *w, int n)
{
    for (int i = 0; i < n; i++) {
        uint32_t x = 0;
        for (int k = 0; k < 8; k++) {
            char ch = s[8 * i + k];
            int v = ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : -1;
            if (v < 0) return 0;
            x = x << 4 | (uint32_t)v;
        }
        w[i] = x;
    }
    return 1;
}
/* one call both ways from (in, rin): 1 = they differ (logged while *nlog > 0) */
static uint8_t rp_tout[16384], rp_nmem[16384];
static R5900VU0 rp_rt;
static int rp_one(R5900Ctx *c, uint64_t unit, uint32_t addr, uint32_t top, const uint8_t *in, const R5900VU0 *rin, int *nlog,
                  const char *tag, int *untaken)
{
    memcpy(rt_vu1_mem, in, 16384);
    c->vu0 = *rin;
    rt_vu1_top = top;
    c->vu_backedges = 0;
    rk_nt = 0;
    ff12_vu1_kick_hook = rp_hook_t;
    (void)(unit == VF_U78 ? ff12_vu1_9db7cf7b0b4f819d(c, addr) : ff12_vu1_7bae602e14424516(c, addr));
    ff12_vu1_kick_hook = NULL;
    memcpy(rp_tout, rt_vu1_mem, 16384);
    rp_rt = c->vu0;
    const R5900VU0 rt = rp_rt;
    memcpy(rp_nmem, in, 16384);
    uint8_t *nmem = rp_nmem, *tout = rp_tout;
    rk_mem = nmem;
    rk_nn = 0;
    NfxVu v;
    nv_load(&v, rin);
    void (*fl0)(const uint8_t *, uint32_t) = ff12_vf_flushfn;
    ff12_vf_flushfn = rp_flush_n;
    int tpc = ff12_vflush_run(&v, nmem, addr >> 3, rp_kick_n, unit);
    ff12_vf_flushfn = fl0;
    if (tpc < 0) { (*untaken)++; return 0; }
    R5900VU0 rn = *rin;
    nv_store(&v, &rn, (uint32_t)tpc);
    if ((ff12_vflush & 2) && unit == VF_UAA && rk_nt <= RK_MAX) {   /* (--vflush 3: the translation's packets joined, EOP on the last) */
        uint32_t n = 0, last = 0;
        static uint8_t cat[1024 * 16 * 4];
        for (int i = 0; i < rk_nt; i++) {
            for (uint32_t o = 0; o < rk_t[i].n;) {   /* (each tag's EOP cleared) */
                uint64_t t;
                memcpy(&t, rk_t[i].q + 16 * o, 8);
                uint32_t nl = (uint32_t)(t & 0x7FFF), fl = (uint32_t)(t >> 58) & 3, nr = (uint32_t)(t >> 60) & 15;
                if (!nr) nr = 16;
                uint32_t dn = 1 + (fl == 0 ? nl * nr : fl == 1 ? (nl * nr + 1) / 2 : nl);
                if (n + dn > sizeof cat / 16) break;
                memcpy(cat + 16 * n, rk_t[i].q + 16 * o, 16 * dn);
                ((uint32_t *)(void *)(cat + 16 * n))[0] &= ~0x8000u;
                last = n;
                n += dn; o += dn;
            }
        }
        ((uint32_t *)(void *)(cat + 16 * last))[0] |= 0x8000u;
        rk_t[0].at = 0; rk_t[0].n = n < 1024 ? n : 1024; memcpy(rk_t[0].q, cat, 16 * rk_t[0].n); rk_nt = 1;
    }
    int kb = rk_nn != rk_nt, mb = 0, rb = 0, kfirst = -1;
    for (int i = 0; i < rk_nn && i < rk_nt && i < RK_MAX && !kb; i++)
        if (rk_n[i].at != rk_t[i].at || rk_n[i].n != rk_t[i].n || memcmp(rk_n[i].q, rk_t[i].q, 16 * rk_n[i].n)) { kb = 1; kfirst = i; }
    int mfirst = -1;
    for (int q = 0; q < 1024; q++) if (memcmp(nmem + 16 * q, tout + 16 * q, 16)) { mb = 1; mfirst = q; break; }
    char what[600]; int wn = 0; what[0] = 0;
    for (int i = 1; i < 32; i++)
        if (memcmp(&rn.vf[i], &rt.vf[i], 16)) {
            rb = 1;
            if (wn < 480) wn += snprintf(what + wn, sizeof what - wn, " vf%d(t %08x %08x %08x %08x n %08x %08x %08x %08x)", i,
                                          rt.vf[i].w[0], rt.vf[i].w[1], rt.vf[i].w[2], rt.vf[i].w[3], rn.vf[i].w[0], rn.vf[i].w[1], rn.vf[i].w[2], rn.vf[i].w[3]);
        }
    if (memcmp(&rn.acc, &rt.acc, 16)) {
        rb = 1;
        if (wn < 480) wn += snprintf(what + wn, sizeof what - wn, " acc(t %08x %08x %08x %08x n %08x %08x %08x %08x)", rt.acc.w[0], rt.acc.w[1],
                                      rt.acc.w[2], rt.acc.w[3], rn.acc.w[0], rn.acc.w[1], rn.acc.w[2], rn.acc.w[3]);
    }
    static const int vis[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 21, 22, 26};
    for (unsigned j = 0; j < sizeof vis / sizeof vis[0]; j++)
        if (rn.vi[vis[j]] != rt.vi[vis[j]]) {
            rb = 1;
            if (wn < 480) wn += snprintf(what + wn, sizeof what - wn, " vi%d(t %x n %x)", vis[j], rt.vi[vis[j]], rn.vi[vis[j]]);
        }
    if (!(kb || mb || rb)) return 0;
    if ((*nlog)-- > 0) {
        LOG("VFREPLAY %s unit %016llx @%x: kicks %d/%d%s", tag, (unsigned long long)unit, addr, rk_nn, rk_nt, kb ? " PACKETS DIFFER" : "");
        if (kfirst >= 0) {
            int shown = 0;
            for (uint32_t i = 0; i < rk_n[kfirst].n && shown < 3; i++)
                if (memcmp(rk_n[kfirst].q + 16 * i, rk_t[kfirst].q + 16 * i, 16)) {
                    const uint32_t *a = (const uint32_t *)(void *)(rk_t[kfirst].q + 16 * i), *b = (const uint32_t *)(void *)(rk_n[kfirst].q + 16 * i);
                    LOG(" [k%d at %03x +%u t %08x %08x %08x %08x n %08x %08x %08x %08x]", kfirst, rk_t[kfirst].at, i, a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
                    shown++;
                }
        }
        if (mb) {
            const uint32_t *a = (const uint32_t *)(void *)(tout + 16 * mfirst), *b = (const uint32_t *)(void *)(nmem + 16 * mfirst);
            LOG("; memory differs at %03x (t %08x %08x %08x %08x n %08x %08x %08x %08x)", mfirst, a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
        }
        if (rb) LOG("; registers:%s", what);
        LOG("\n");
    }
    return 1 | kb << 1 | mb << 2 | rb << 3;
}
static uint32_t rs_x = 12345u;
static uint32_t rs_u(void) { rs_x = rs_x * 1103515245u + 12345u; return rs_x >> 8; }
static float rs_f(float a, float b) { return a + (b - a) * (float)(rs_u() & 0xFFFF) / 65535.0f; }
static void rs_q(uint8_t *m, int q, float a, float b, float c, float d)
{
    float f[4] = {a, b, c, d};
    memcpy(m + 16 * q, f, 16);
}
/* host FF12_VFSELFTEST=N: N random set-ups (and each kick mode after them) both ways */
static void vf_selftest(R5900Ctx *c, int n)
{
    static uint8_t m[16384], m1[16384];
    int nlog = 12, bad = 0, calls = 0, untaken = 0, by[6] = {0};
    uint64_t st_tri = 0, st_edge = 0, st_kicks = 0;
    for (int k = 0; k < n; k++) {
        memset(m, 0, sizeof m);
        R5900VU0 r;
        memset(&r, 0, sizeof r);
        for (int i = 1; i < 32; i++) for (int l = 0; l < 4; l++) { float f = rs_f(-2, 2); memcpy(&r.vf[i].w[l], &f, 4); }
        for (int i = 1; i < 16; i++) r.vi[i] = rs_u() & 0xFFFF;
        { float b[4] = {4000, 4000, 1e6f, 1}; memcpy(r.vf[1].w, b, 16); }
        { float s[4] = {rs_f(0.5f, 2), rs_f(0.8f, 1.2f), rs_f(1.2f, 2.5f), rs_f(0.05f, 0.5f)}; memcpy(r.vf[16].w, s, 16); }
        const int nv = 3 + (int)(rs_u() % 30), nf = 1 + (int)(rs_u() % 16);
        uint32_t cnt[4] = {(uint32_t)nv, (uint32_t)nf, 0, 0};
        memcpy(m + 16 * 40, cnt, 16);
        for (int j = 0; j < 4; j++)                /* 7-10: near identity (columns) */
            rs_q(m, 7 + j, j == 0 ? 1 : rs_f(-0.02f, 0.02f), j == 1 ? 1 : rs_f(-0.02f, 0.02f), j == 2 ? 1 : rs_f(-0.02f, 0.02f), j == 3 ? 1 : 0);
        for (int j = 0; j < 4; j++) rs_q(m, 11 + j, rs_f(-1, 1), rs_f(-1, 1), rs_f(-1, 1), rs_f(-1, 1));
        rs_q(m, 41, rs_f(60, 140), rs_f(-10, 10), 0, 0);   /* 41-44: the projection's columns */
        rs_q(m, 42, rs_f(-10, 10), rs_f(60, 140), 0, 0);
        rs_q(m, 43, rs_f(-5, 5), rs_f(-5, 5), rs_f(500, 1500), rs_f(-0.2f, 0.2f));
        if (k & 1) rs_q(m, 44, rs_f(1900, 2100), rs_f(1900, 2100), rs_f(4000, 6000), rs_f(0.9f, 1.1f));
        else rs_q(m, 44, rs_f(-200, 4200), rs_f(-200, 4200), rs_f(-500, 1.2e6f), rs_f(0.9f, 1.1f));   /* (some vertices off the box) */
        for (int i = 0; i < nv; i++) rs_q(m, 100 + i, rs_f(-3, 3), rs_f(-3, 3), rs_f(0, 1), rs_f(0, 1));
        for (int i = 0; i < nf; i++) {
            uint32_t f[4] = {rs_u() % (uint32_t)nv, rs_u() % (uint32_t)nv, rs_u() % (uint32_t)nv, rs_u() & 7};
            memcpy(m + 16 * (150 + i), f, 16);
        }
        for (int q = 0; q < 4; q++) { uint32_t t[4] = {0, 0x30004000u | (q & 1 ? 0xC0000000u : 0x90000000u), 0x512u | (uint32_t)q << 20, 0x4u}; memcpy(m + 16 * q, t, 16); }
        rs_q(m, 50, rs_f(1700, 2200), rs_f(1700, 2200), rs_f(10, 300), rs_f(10, 300));
        rs_q(m, 52, rs_f(-1, 1), rs_f(-1, 1), rs_f(-1, 1), rs_f(0, 2));
        { uint32_t col[4] = {rs_u() & 255, rs_u() & 255, rs_u() & 255, rs_u() & 255}; memcpy(m + 16 * 53, col, 16); }
        { float f[4] = {rs_f(0, 2), rs_f(0, 2), 0, 0}; uint32_t z = 0xFFFEu; memcpy(m + 16 * 54, f, 16); memcpy(m + 16 * 54 + 8, &z, 4); }
        { uint32_t t[4] = {0x8000u, 0x10000000u, 0xEu, 0}; memcpy(m + 16 * 0x10, t, 16); }
        calls++;
        int d = rp_one(c, VF_U78, 0x78, 0, m, &r, &nlog, "selftest set-up", &untaken);
        if (d) { bad++; by[5]++; continue; }
        memcpy(m1, rp_tout, sizeof m1);
        const R5900VU0 r1 = rp_rt;
        st_tri += r1.vi[12] & 0xFFFF; st_edge += r1.vi[13] & 0xFFFF;
        for (int md = 0; md < 5; md++)
            for (int y = 0; y < 2; y++) {
                uint8_t *mm = m;
                memcpy(mm, m1, sizeof m);
                uint32_t w51[4] = {md < 4 ? 1u << md : 0x10u, (uint32_t)y, (uint32_t)(rs_u() & 1), 0};
                memcpy(mm + 16 * 51, w51, 16);
                calls++;
                if (rp_one(c, VF_UAA, 0xaa8, 0, mm, &r1, &nlog, md == 0 ? "selftest mode A" : md == 1 ? "selftest mode B" : md == 2 ?
                           "selftest mode C" : md == 3 ? "selftest mode D" : "selftest mode E", &untaken)) { bad++; by[md]++; }
                st_kicks += (uint64_t)rk_nt;
            }
    }
    LOG("VFSELFTEST: %d cases, %d calls (triangles listed %llu, edges %llu, translated kicks %llu), native not taken %d; DIFFER %d (modes A-E %d %d %d %d %d, set-up %d)\n",
        n, calls, (unsigned long long)st_tri, (unsigned long long)st_edge, (unsigned long long)st_kicks, untaken,
        bad, by[0], by[1], by[2], by[3], by[4], by[5]);
}
void ff12_vf_replay(R5900Ctx *c)
{
    const char *st = getenv("FF12_VFSELFTEST");
    const char *fn = getenv("FF12_VFREPLAY");
    if (!fn && !st) return;
    rk_t = malloc(sizeof(RpKick) * RK_MAX); rk_n = malloc(sizeof(RpKick) * RK_MAX);
    if (st) {
        static uint8_t live0[16384];
        R5900VU0 r0 = c->vu0;
        const uint32_t t0 = rt_vu1_top;
        memcpy(live0, rt_vu1_mem, 16384);
        vf_selftest(c, atoi(st));
        memcpy(rt_vu1_mem, live0, 16384);
        c->vu0 = r0;
        rt_vu1_top = t0;
        if (!fn) { free(rk_t); free(rk_n); return; }
    }
    FILE *f = fopen(fn, "r");
    if (!f) { LOG("VFREPLAY: cannot open %s\n", fn); return; }
    static uint8_t in[16384], live[16384];
    R5900VU0 rin, rlive = c->vu0;
    int nlog = 12;
    memcpy(live, rt_vu1_mem, 16384);
    const uint32_t top_live = rt_vu1_top;
    static char line[4096];
    int have = 0, recs = 0, bad = 0, badk = 0, badm = 0, badr = 0, untaken = 0, tfail = 0;
    uint64_t by[2][6] = {{0}};
    uint32_t addr = 0, top = 0;
    uint64_t unit = 0;
    while (fgets(line, sizeof line, f)) {
        char *p;
        if ((p = strstr(line, "VFCAPR "))) { have |= hexw(p + 7, (uint32_t *)(void *)&rin, (int)(sizeof rin / 4)) ? 2 : 0; continue; }
        if ((p = strstr(line, "VFCAPM "))) {
            unsigned q = (unsigned)strtoul(p + 7, NULL, 16);
            if (q < 1024 && strlen(p) >= 11 + 512) hexw(p + 11, (uint32_t *)(void *)(in + 16 * q), 64);
            continue;
        }
        if ((p = strstr(line, "VFCAPE "))) {
            if (have != 3) { have = 0; continue; }
            have = 0;
            recs++;
            const int mode = unit == VF_U78 ? 5 : ({ uint32_t m = *(const uint32_t *)(in + 16 * 51) & 0xFFFFu;
                                                      (m & 1) ? 0 : (m & 2) ? 1 : (m & 4) ? 2 : (m & 8) ? 3 : 4; });
            char tg[32];
            snprintf(tg, sizeof tg, "rec %d mode %d", recs - 1, mode);
            int dd = rp_one(c, unit, addr, top, in, &rin, &nlog, tg, &untaken);
            if (getenv("FF12_VFBENCH")) {           /* (host: time a call both ways, kicks to nowhere) */
                static double tt[2][6]; static uint64_t tn[6];
                const int reps = atoi(getenv("FF12_VFBENCH"));
                struct timespec a, b;
                clock_gettime(CLOCK_MONOTONIC, &a);
                for (int k = 0; k < reps; k++) {
                    memcpy(rt_vu1_mem, in, 16384); c->vu0 = rin; c->vu_backedges = 0; rk_nt = RK_MAX + 1; ff12_vu1_kick_hook = rp_hook_t;
                    (void)(unit == VF_U78 ? ff12_vu1_9db7cf7b0b4f819d(c, addr) : ff12_vu1_7bae602e14424516(c, addr));
                }
                ff12_vu1_kick_hook = NULL;
                clock_gettime(CLOCK_MONOTONIC, &b);
                tt[0][mode] += (b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec);
                clock_gettime(CLOCK_MONOTONIC, &a);
                for (int k = 0; k < reps; k++) {
                    memcpy(rp_nmem, in, 16384); NfxVu v; nv_load(&v, &rin); rk_mem = rp_nmem; rk_nn = RK_MAX + 1;
                    (void)ff12_vflush_run(&v, rp_nmem, addr >> 3, rp_kick_n, unit);
                }
                clock_gettime(CLOCK_MONOTONIC, &b);
                tt[1][mode] += (b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec);
                tn[mode] += (uint64_t)reps;
                if (mode == 4 || mode == 5) LOG("VFBENCH mode %d: translation %.2f us, native %.2f us a call (incl. a 16 KB copy)\n", mode,
                                                tt[0][mode] / 1e3 / (double)tn[mode], tt[1][mode] / 1e3 / (double)tn[mode]);
            }
            by[0][mode]++;
            if (dd) { bad++; by[1][mode]++; badk += (dd >> 1) & 1; badm += (dd >> 2) & 1; badr += (dd >> 3) & 1; }
            continue;
        }
        if ((p = strstr(line, "VFCAP "))) {
            unsigned long long u;
            unsigned a, t;
            char *q = strstr(p, " u ");
            if (q && sscanf(q, " u %llx a %x top %x", &u, &a, &t) == 3) { unit = u; addr = a; top = t; have = 1; memset(in, 0, sizeof in); }
            else have = 0;
        }
    }
    fclose(f);
    memcpy(rt_vu1_mem, live, 16384);
    c->vu0 = rlive;
    rt_vu1_top = top_live;
    (void)tfail;
    LOG("VFREPLAY %s: %d records (set-up %llu, kick modes A-E %llu %llu %llu %llu %llu), native not taken %d; DIFFER %d (packets %d, "
        "memory %d, registers %d; by mode A-E %llu %llu %llu %llu %llu, set-up %llu)\n", fn, recs, (unsigned long long)by[0][5],
        (unsigned long long)by[0][0], (unsigned long long)by[0][1], (unsigned long long)by[0][2], (unsigned long long)by[0][3],
        (unsigned long long)by[0][4], untaken, bad, badk, badm, badr, (unsigned long long)by[1][0], (unsigned long long)by[1][1],
        (unsigned long long)by[1][2], (unsigned long long)by[1][3], (unsigned long long)by[1][4], (unsigned long long)by[1][5]);
    free(rk_t); free(rk_n);
}
#endif

/* ================================================================== --npart (lane NPART, 2026-12-05; DEBUG step 1)
 * The kick entry 0xaa8 of unit 7bae in its two live modes, C (screen ST, textured: S = (x - 1792) / 512 + n.x 52.w,
 * T = (y - 1824) / 448 (or / 512 with 51.y) + n.y 52.w, both through VU 50's scale / offset, Q 1) and E (flat colour
 * by the light through the face / edge normal, untextured), as plain float code reading what the set-up (9db7, its
 * translation) left in VU memory: no packets, no XGKICK. Each call's triangles (and its edge strips as two triangles
 * each) are appended to a pending batch per (mode, PRIM attributes, state packet) - up to NP_NB batches - and handed to
 * the GS side as native triangles (ff12_to_native_vs: identity transform, the vertices in GS window units, w 1 as the
 * GS's screen-linear interpolation) when anything else is about to go to the GS side (ff12_np_hook: every VIF1-side
 * hand-off and ring-2 writer, the VIF1 thread's idle point, presents / stores), when a batch is full or a fifth key
 * appears. A flush hands on, per batch in the order the batches opened: its state packet (when not the one handed on
 * last), its triangles; then the closing packet once. So the order against every other draw is kept; inside one run
 * of the unit's calls the batches are drawn mode by mode (C of all calls, then E of all calls, or as they opened) -
 * the effects rule's divergence. Not exact: VU memory / registers are not written (only TPC), floats in C order.
 * Other modes (A, B, D) and other shapes: the pending batches flushed, then the translation. */
#include "ff12_gpu_be.h"
#ifdef HLE_VITA
int ff12_npart = 1025;   /* 2026-12-06 Vita default (lane NPART2: Vayne f15600-17000 58.9 -> 77.0, +18.1, 3/3; flash kept; qc 26/26) */
#else
int ff12_npart;
#endif
//                                    /* --npart N (pack_main.c): bit 1 the batched native kicks (DEBUG) */
extern void (*ff12_np_hook)(void);                 /* pack_main.c: set while batches are pending */
void ff12_to_native_vs(uint64_t prim, const void *u, const void *v, int nv);   /* pack_main.c */
#define NP_NB 4
#define NP_CAP 3072                                /* vertices a batch (a multiple of 3) */
#define NP_ITEM 1536                               /* vertices a ring item */
typedef struct { uint32_t prim, sn, mode; uint32_t st[4 * 8]; int n; VtxN *v; uint8_t fxp; uint16_t gsp; uint32_t calls; } NpBat;   /* (fxp / gsp: the
                                                      unit's --fxp class and --gsprog source when the batch opened) */
extern volatile uint8_t ff12_fxp_v;
extern uint16_t ff12_gsp_src;
static NpBat npb[NP_NB];
static int npn;                                    /* batches open */
static uint32_t np_close[8], np_last_st[4 * 8], np_last_sn;   /* (the closing packet; the state packet handed on last) */
static int np_close_ok;
static VtxN *np_pool;
static uint64_t np_st[24];                         /* ([20..22]: --npart 1024 off-target / prev-frame / other frame samplers) */
#define NP_ST_N 24                         /* calls C E, fallbacks (mode, shape), tris, strips, vertices, flushes by
                                                      reason (hook, full, keys, fallback), items, state packets, batches,
                                                      mode switches C->E E->C, calls in flushes; [7] strict calls, [15] strict flushes */
static uint64_t np_run_calls;                      /* (calls since the last flush) */
static BeNative np_u;
static void np_hook(void);
static void np_flush(int why)
{
    ff12_np_hook = NULL;
    if (!npn) return;
    np_st[why == 4 ? 15 : 8 + why]++;
    np_st[16] += np_run_calls; np_run_calls = 0;
    const uint8_t fxp0 = ff12_fxp_v;               /* (the flush may come from another unit's hand-off: the batches go with
                                                      7bae's own shader class / source tag, as its kicks would) */
    const uint16_t gsp0 = ff12_gsp_src;
    for (int b = 0; b < npn; b++) {
        NpBat *p = &npb[b];
        if (!p->n) continue;
        ff12_fxp_v = p->fxp; ff12_gsp_src = p->gsp;
        if (p->sn != np_last_sn || memcmp(p->st, np_last_st, 16 * p->sn)) {
            memcpy(vf_cb, p->st, 16 * p->sn);
            ff12_to_path1(vf_cb, 0);
            memcpy(np_last_st, p->st, 16 * p->sn); np_last_sn = p->sn;
            np_st[13]++;
        }
        const uint32_t cls = p->mode >> 4;         /* (--npart 1024: the frame-sampling class, ff12_gs.c ff12_np_tag) */
        uint32_t cdone = 0;
        for (int o = 0; o < p->n; o += NP_ITEM) {
            const int k = p->n - o < NP_ITEM ? p->n - o : NP_ITEM;
            uint64_t tag = 0;
            if (cls) {                             /* (the item's share of the batch's calls: the GS side's per-call counts) */
                const uint32_t cto = (uint32_t)(((uint64_t)p->calls * (uint64_t)(o + k) + (uint64_t)p->n / 2) / (uint64_t)p->n);
                uint32_t c = cto > cdone ? cto - cdone : 0;
                if (!c) c = 1;
                cdone += c;
                tag = (uint64_t)(0x80000000u | (c > 0xFFFFu ? 0xFFFFu : c) << 8 | cls) << 32;
            }
            ff12_to_native_vs(p->prim | 3u | tag, &np_u, p->v + o, k);
            np_st[12]++;
        }
        np_st[14]++;
        p->n = 0;
    }
    if (np_close_ok) { memcpy(vf_cb, np_close, 32); ff12_to_path1(vf_cb, 0); }
    ff12_fxp_v = fxp0; ff12_gsp_src = gsp0;
    np_last_sn = 0;                                /* (anything may change the registers after this) */
    npn = 0;
}
static void np_hook(void) { np_flush(0); }
static void np_nokick(uint32_t qw) { (void)qw; }
static inline float np_f(const uint8_t *d, uint32_t qw, int l) { float f; memcpy(&f, d + 16 * (qw & 0x3FF) + 4 * l, 4); return f; }
static inline uint32_t np_w(const uint8_t *d, uint32_t qw, int l) { uint32_t w; memcpy(&w, d + 16 * (qw & 0x3FF) + 4 * l, 4); return w; }
static inline int32_t np_ftoi(float x, float sc)  /* VU FTOI (truncation, saturated) */
{
    float y = x * sc;
    if (!(y > -2147483520.0f)) return y != y ? 0 : INT32_MIN;
    if (y >= 2147483520.0f) return INT32_MAX;
    return (int32_t)y;
}
static inline void np_pos(VtxN *o, const uint8_t *d, uint32_t qw)   /* the GS window position as PACKED XYZF2 takes FTOI4 */
{
    const float x = np_f(d, qw, 0), y = np_f(d, qw, 1), z = np_f(d, qw, 2);
    o->x = (float)((uint32_t)np_ftoi(x, 16.0f) & 0xFFFFu) * (1.0f / 16.0f);
    o->y = (float)((uint32_t)np_ftoi(y, 16.0f) & 0xFFFFu) * (1.0f / 16.0f);
    o->z = (float)(((uint32_t)np_ftoi(z, 16.0f) >> 4) & 0xFFFFFFu);
    o->w = 1.0f;
}
static inline float np_rf(const R5900VU0 *r, int i, int l) { float f; memcpy(&f, &r->vf[i].w[l], 4); return f; }
static inline uint8_t np_col(float v)              /* FTOI0 of a colour clamped to 0..255 */
{
    if (!(v > 0.0f)) return 0;
    if (v >= 255.0f) return 255;
    return (uint8_t)(int)v;
}
static NpBat *np_bat(uint32_t mode, uint32_t prim, const uint32_t *st, uint32_t sn, int need)
{
    for (int b = 0; b < npn; b++) {
        NpBat *p = &npb[b];
        if (p->mode == mode && p->prim == prim && p->sn == sn && !memcmp(p->st, st, 16 * sn)) {
            if (p->n + need <= NP_CAP) return p;
            np_flush(1);
            break;
        }
    }
    if (npn == NP_NB) np_flush(2);
    if (npn == 0) for (int b = 0; b < NP_NB; b++) npb[b].v = np_pool + NP_CAP * b;
    NpBat *p = &npb[npn++];
    p->mode = mode; p->prim = prim; p->sn = sn; memcpy(p->st, st, 16 * sn); p->n = 0;
    p->fxp = ff12_fxp_v; p->gsp = ff12_gsp_src; p->calls = 0;
    return p;
}
/* --npart 1024: the class a frame-sampling C call takes on the GS side when drawn by the GS path - one GS draw a call
   there (the E calls between break every batch) - by the same box rules (vita/ff12_gpu_gxm.c fxfb_src / tss_src, --fxfb 1,
   --tsself 6; the 3D frame target 512 x 448, the window at the program's own centre 1792 / 1824): its drawn box (pixels)
   and its sampled box (texels: S T x the texture size). 3: drawn wholly outside the target (--tsself bit 4: nothing drawn);
   1: --fxfb's local warp (drawn <= 1/4 of the target, sampled within 48 px of the drawn box) or --tsself's texture-space
   class (clipped drawn box <= 1/4, sampled elsewhere) - both sample the previous present's frame there; 2: the rest
   (full-screen passes: a copy, or under --dread's 1x presents the target's own pixel). The state half of those tests
   (blend, no depth write, the frame target, a previous one of its size) is the GS side's (ff12_gpu_gxm.c np_src) */
static uint32_t np_cls(const R5900VU0 *r, const uint8_t *d, int nt, int ne, float tw, float th)
{
    (void)r;
    const float k8 = np_f(d, 52, 3), sx = np_f(d, 50, 2), sy = np_f(d, 50, 3), ox = np_f(d, 50, 0), oy = np_f(d, 50, 1);
    const float iy = (np_w(d, 51, 1) & 0xFFFFu) ? (1.0f / 512.0f) : nv_uf(0x3B124921u);
    float db[4] = {1e9f, 1e9f, -1e9f, -1e9f}, sb[4] = {1e9f, 1e9f, -1e9f, -1e9f};
    for (int t = 0; t < nt + ne; t++) {
        uint32_t src[4]; int nv;
        float nx, ny;
        if (t < nt) {
            src[0] = 400u + (np_w(d, 200u + (uint32_t)t, 0) & 0xFFFFu); src[1] = 400u + (np_w(d, 200u + (uint32_t)t, 1) & 0xFFFFu);
            src[2] = 400u + (np_w(d, 200u + (uint32_t)t, 2) & 0xFFFFu); nv = 3;
            nx = np_f(d, 250u + (uint32_t)t, 0) * k8; ny = np_f(d, 250u + (uint32_t)t, 1) * k8;
        } else {
            const uint32_t e = (uint32_t)(t - nt);
            const uint32_t a = np_w(d, 300u + e, 0) & 0xFFFFu, b = np_w(d, 300u + e, 1) & 0xFFFFu;
            src[0] = 400u + a; src[1] = 400u + b; src[2] = 500u + a; src[3] = 500u + b; nv = 4;
            nx = np_f(d, 350u + e, 0) * k8; ny = np_f(d, 350u + e, 1) * k8;
        }
        for (int k = 0; k < nv; k++) {
            VtxN o;
            np_pos(&o, d, src[k]);
            const float px = np_f(d, src[k], 0), py = np_f(d, src[k], 1);
            const float x = o.x - 1792.0f, y = o.y - 1824.0f;
            const float s = (((px - 1792.0f) * (1.0f / 512.0f) + nx) * sx + ox) * tw, tt = (((py - 1824.0f) * iy + ny) * sy + oy) * th;
            if (x < db[0]) db[0] = x;
            if (y < db[1]) db[1] = y;
            if (x > db[2]) db[2] = x;
            if (y > db[3]) db[3] = y;
            if (s < sb[0]) sb[0] = s;
            if (tt < sb[1]) sb[1] = tt;
            if (s > sb[2]) sb[2] = s;
            if (tt > sb[3]) sb[3] = tt;
        }
    }
    const float W = 512.0f, H = 448.0f;
    if (db[0] >= W || db[1] >= H || db[2] <= 0.0f || db[3] <= 0.0f) return 3;
    const int local = !(sb[0] < db[0] - 48.0f || sb[1] < db[1] - 48.0f || sb[2] > db[2] + 48.0f || sb[3] > db[3] + 48.0f);
    if (local) return (db[2] - db[0]) * (db[3] - db[1]) > 0.25f * W * H ? 2u : 1u;
    const float x0 = db[0] < 0.0f ? 0.0f : db[0], y0 = db[1] < 0.0f ? 0.0f : db[1];
    const float x1 = db[2] > W ? W : db[2], y1 = db[3] > H ? H : db[3];
    return (x1 - x0) * (y1 - y0) > 0.25f * W * H ? 2u : 1u;
}
/* 1 = the call taken (natively, batched); 0 = run the translation (the pending batches flushed first) */
int ff12_npart_call(R5900Ctx *c, uint32_t addr, uint8_t *d)
{
    if (addr != 0xaa8) { np_flush(3); return 0; }
    if (!np_pool) {
        np_pool = malloc(sizeof(VtxN) * NP_CAP * NP_NB);
        if (!np_pool) { ff12_npart = 0; return 0; }
        memset(&np_u, 0, sizeof np_u);
        np_u.m[0] = np_u.m[5] = np_u.m[10] = np_u.m[15] = 1.0f;
        np_u.cs[0] = np_u.cs[1] = np_u.cs[2] = np_u.cs[3] = 1.0f;
        np_u.par[0] = 255.0f;
        LOG("NPART: --npart %d: unit 7bae's kick modes C / E as batched native triangles (DEBUG)\n", ff12_npart);
    }
    const R5900VU0 *r = &c->vu0;
    const uint32_t m51 = np_w(d, 51, 0) & 0xFFFFu;
    const int mode = (m51 & 15) == 0 ? 1 : (m51 & 7) == 4 ? 0 : -1;   /* 0 C, 1 E */
    /* the state packet (A+D, at 54.z + 0x12) and the closing one (0x10): copied when of the usual shape */
    const uint32_t sa = (np_w(d, 54, 2) & 0xFFFFu) + 0x12u;
    const uint32_t t0 = np_w(d, sa, 0), t1 = np_w(d, sa, 1), t2 = np_w(d, sa, 2);
    const uint32_t snl = t0 & 0x7FFFu;
    const uint32_t ct0 = np_w(d, 0x10, 0), ct2 = np_w(d, 0x10, 2);
    const uint32_t ptag = mode ? 0u : 2u;          /* (the triangle tag; its strip tag is the next) */
    const uint32_t pt = (np_w(d, ptag, 1) >> 15) & 0x7FFu, ps = (np_w(d, ptag + 1, 1) >> 15) & 0x7FFu;
    if (mode < 0 || !(t0 & 0x8000u) || snl < 1 || snl > 7 || (t1 >> 26) != 0x4u /* FLG 0, NREG 1 */ || (t1 & 0x4000u) /* PRE */ || (t2 & 0xFu) != 0xEu ||
        (ct0 & 0x7FFFu) != 1u || !(ct0 & 0x8000u) || (ct2 & 0xFu) != 0xEu || (pt & ~7u) != (ps & ~7u) || (pt & 7u) != 3u || (ps & 7u) != 4u || !(np_w(d, ptag, 1) & 0x4000u) || !(np_w(d, ptag + 1, 1) & 0x4000u)) {
        np_st[mode < 0 ? 2 : 3]++;
        np_flush(3);
        return 0;
    }
    if (((ff12_npart & 64) && mode == 0) || ((ff12_npart & 128) && mode == 1)) { np_flush(3); return 0; }   /* (DEBUG bits 64 / 128:
                                                      only E / only C natively, the other mode by the translation) */
    const int nt = (int)(r->vi[12] & 0xFFFFu), ne = (int)(r->vi[13] & 0xFFFFu);
    uint32_t st[4 * 8];
    for (uint32_t q = 0; q <= snl; q++) for (int l = 0; l < 4; l++) st[4 * q + l] = np_w(d, sa + q, l);
    for (int q = 0; q < 2; q++) for (int l = 0; l < 4; l++) np_close[4 * q + l] = np_w(d, 0x10u + (uint32_t)q, l);
    np_close_ok = 1;
    if (3 * nt + 6 * ne > NP_CAP) { np_st[3]++; np_flush(3); return 0; }
    int strict = 0;                                /* --npart bit 2: a C call sampling a CT32 / 24 / 16 texture (the frame buffers 0 /
                                                      0xe00: each call reads what the calls before it drew) drawn in order,
                                                      alone: the pending batches first, its own batch right after it */
    if (mode == 0 && (ff12_npart & 2))
        for (uint32_t q = 1; q <= snl; q++)
            if ((st[4 * q + 2] & 0xFFu) == 0x06u && ((st[4 * q] >> 20) & 63u) <= 2u) strict = 1;   /* (CT32 / CT24 / CT16) */
    if (mode == 0 && (ff12_npart & 256)) {         /* DEBUG bit 256: C calls with a palette texture (PSMT8 / 4) by the translation */
        int pal = 0;
        for (uint32_t q = 1; q <= snl; q++)
            if ((st[4 * q + 2] & 0xFFu) == 0x06u && ((st[4 * q] >> 20) & 63u) >= 0x13u) pal = 1;
        if (pal) { np_flush(3); return 0; }
    }
    if ((ff12_npart & 4) || ((ff12_npart & 8) && mode == 0)) strict = 1;   /* (DEBUG bits 4 / 8: every call / every C call in order,
                                                      alone - the native maths without the batching) */
    if (strict) { np_flush(4); np_st[7]++; }
    uint32_t cls = 0;                              /* --npart 1024: a frame-sampling C call's class (np_cls) */
    if (mode == 0 && (ff12_npart & 1024) && !strict) {
        uint32_t t0lo = 0, t0hi = 0; int fs = 0;
        for (uint32_t q = 1; q <= snl; q++)
            if ((st[4 * q + 2] & 0xFFu) == 0x06u) { t0lo = st[4 * q]; t0hi = st[4 * q + 1]; fs = ((t0lo >> 20) & 63u) <= 2u; }
        if (fs) {
            cls = np_cls(r, d, nt, ne, (float)(1u << ((t0lo >> 26) & 15u)), (float)(1u << (((t0lo >> 30) & 3u) | ((t0hi & 3u) << 2))));
            if (cls == 3) { np_st[20]++; c->vu0.vi[26] = 0x2f9u; return 1; }   /* (drawn wholly outside the target: nothing) */
            np_st[20 + cls]++;
        }
    }
    NpBat *p = np_bat((uint32_t)mode | cls << 4, pt & ~7u, st, snl + 1, 3 * nt + 6 * ne);
    p->calls++;
    static int last_mode = -1;
    if (last_mode >= 0 && last_mode != mode) np_st[18 + mode]++;   /* (C->E counted at 19, E->C at 18) */
    last_mode = mode;
    np_st[mode]++; np_st[4] += (uint64_t)nt; np_st[5] += (uint64_t)ne; np_st[6] += (uint64_t)(3 * nt + 6 * ne);
    np_run_calls++;
    VtxN *o = p->v + p->n;
    const float c53[4] = {(float)(int32_t)np_w(d, 53, 0), (float)(int32_t)np_w(d, 53, 1), (float)(int32_t)np_w(d, 53, 2),
                          (float)(int32_t)np_w(d, 53, 3)};
    if (mode == 0) {                               /* ---- C */
        uint8_t ct[4], cs[4];                      /* (triangles VF10 = 53 x VF14, strips VF07 = 53 x VF15, clamped) */
        for (int l = 0; l < 4; l++) { ct[l] = np_col(c53[l] * np_rf(r, 14, l)); cs[l] = np_col(c53[l] * np_rf(r, 15, l)); }
        const float k8 = np_f(d, 52, 3), sx = np_f(d, 50, 2), sy = np_f(d, 50, 3), ox = np_f(d, 50, 0), oy = np_f(d, 50, 1);
        const float iy = (np_w(d, 51, 1) & 0xFFFFu) ? (1.0f / 512.0f) : nv_uf(0x3B124921u);
        for (int t = 0; t < nt; t++) {
            const uint32_t iw0 = np_w(d, 200u + (uint32_t)t, 0), iw1 = np_w(d, 200u + (uint32_t)t, 1), iw2 = np_w(d, 200u + (uint32_t)t, 2);
            const uint32_t ix[3] = {iw0 & 0xFFFFu, iw1 & 0xFFFFu, iw2 & 0xFFFFu};
            const float nx = np_f(d, 250u + (uint32_t)t, 0) * k8, ny = np_f(d, 250u + (uint32_t)t, 1) * k8;
            for (int k = 0; k < 3; k++, o++) {
                const uint32_t a = 400u + ix[k];
                np_pos(o, d, a);
                const float px = np_f(d, a, 0), py = np_f(d, a, 1);
                o->s = ((px - 1792.0f) * (1.0f / 512.0f) + nx) * sx + ox;
                o->t = ((py - 1824.0f) * iy + ny) * sy + oy;
                o->q = 1.0f;
                memcpy(o->c, ct, 4);
            }
        }
        for (int e = 0; e < ne; e++) {
            const uint32_t a = np_w(d, 300u + (uint32_t)e, 0) & 0xFFFFu, b = np_w(d, 300u + (uint32_t)e, 1) & 0xFFFFu;
            const float nx = np_f(d, 350u + (uint32_t)e, 0) * k8, ny = np_f(d, 350u + (uint32_t)e, 1) * k8;
            VtxN q4[4];
            const uint32_t src[4] = {400u + a, 400u + b, 500u + a, 500u + b};
            for (int k = 0; k < 4; k++) {
                np_pos(&q4[k], d, src[k]);
                const float px = np_f(d, src[k], 0), py = np_f(d, src[k], 1);
                q4[k].s = ((px - 1792.0f) * (1.0f / 512.0f) + nx) * sx + ox;
                q4[k].t = ((py - 1824.0f) * iy + ny) * sy + oy;
                q4[k].q = 1.0f;
                memcpy(q4[k].c, cs, 4);
            }
            o[0] = q4[0]; o[1] = q4[1]; o[2] = q4[2]; o[3] = q4[1]; o[4] = q4[2]; o[5] = q4[3];
            o += 6;
        }
    } else {                                       /* ---- E */
        float lx, ly, lz;                          /* VF11: the light (52 through 11-13, or (0, 0, 1) with 51.z) */
        if (!(np_w(d, 51, 2) & 0xFFFFu)) {
            const float a = np_f(d, 52, 0), b = np_f(d, 52, 1), cc = np_f(d, 52, 2);
            lx = np_f(d, 11, 0) * a + np_f(d, 12, 0) * b + np_f(d, 13, 0) * cc;
            ly = np_f(d, 11, 1) * a + np_f(d, 12, 1) * b + np_f(d, 13, 1) * cc;
            lz = np_f(d, 11, 2) * a + np_f(d, 12, 2) * b + np_f(d, 13, 2) * cc;
        } else { lx = 0.0f; ly = 0.0f; lz = 1.0f; }
        const float aw = c53[3] * np_rf(r, 16, 0);
        uint8_t rgb[3];
        for (int l = 0; l < 3; l++) { int32_t v = np_ftoi(c53[l], 1.0f); rgb[l] = v < 0 ? 0 : (uint8_t)v; }
        for (int t = 0; t < nt + ne; t++) {
            const int edge = t >= nt;
            const uint32_t nq = edge ? 350u + (uint32_t)(t - nt) : 250u + (uint32_t)t;
            float f = lx * np_f(d, nq, 0) + ly * np_f(d, nq, 1) + lz * np_f(d, nq, 2);
            if (!(f > 0.0f)) f = 0.0f;
            f *= f; f *= f; f *= f;
            const int32_t av = np_ftoi(aw * f, 1.0f);
            const uint8_t col[4] = {rgb[0], rgb[1], rgb[2], av < 0 ? 0 : (uint8_t)av};
            if (!edge) {
                const uint32_t iw0 = np_w(d, 200u + (uint32_t)t, 0), iw1 = np_w(d, 200u + (uint32_t)t, 1), iw2 = np_w(d, 200u + (uint32_t)t, 2);
                const uint32_t ix[3] = {iw0 & 0xFFFFu, iw1 & 0xFFFFu, iw2 & 0xFFFFu};
                for (int k = 0; k < 3; k++, o++) {
                    np_pos(o, d, 400u + ix[k]);
                    memcpy(o->c, col, 4); o->s = 0.0f; o->t = 0.0f; o->q = 1.0f;
                }
            } else {
                const uint32_t e = (uint32_t)(t - nt);
                const uint32_t a = np_w(d, 300u + e, 0) & 0xFFFFu, b = np_w(d, 300u + e, 1) & 0xFFFFu;
                VtxN q4[4];
                const uint32_t src[4] = {400u + a, 400u + b, 500u + a, 500u + b};
                for (int k = 0; k < 4; k++) { np_pos(&q4[k], d, src[k]); memcpy(q4[k].c, col, 4); q4[k].s = 0.0f; q4[k].t = 0.0f; q4[k].q = 1.0f; }
                o[0] = q4[0]; o[1] = q4[1]; o[2] = q4[2]; o[3] = q4[1]; o[4] = q4[2]; o[5] = q4[3];
                o += 6;
            }
        }
    }
    if (strict && (ff12_npart & 512) && mode == 0) {   /* DEBUG bit 512: a frame-sampling call whose S / T leave the texture
                                                      (its big near shards: vertices far off the screen) by the translation */
        for (VtxN *x = p->v + p->n; x < o; x++)
            if (x->s < -0.01f || x->s > 1.01f || x->t < -0.01f || x->t > 1.01f) {
                np_st[17]++;
                npn = 0; ff12_np_hook = NULL;
                return 0;
            }
    }
    p->n = (int)(o - p->v);
    c->vu0.vi[26] = mode ? 0x3eeu : 0x2f9u;        /* (TPC as the program leaves it) */
    if (ff12_npart & 16) {                         /* DEBUG bit 16: the translation run too, its kicks dropped - VU memory and
                                                      registers as the program leaves them (is the picture's difference a
                                                      later reader of that state?) */
        void (*was)(uint32_t) = ff12_vu1_kick_hook;
        ff12_vu1_kick_hook = np_nokick;
        c->vu_backedges = 0;
        (void)ff12_vu1_7bae602e14424516(c, addr);
        ff12_vu1_kick_hook = was;
    }
    if (ff12_npart & 32) {                         /* DEBUG bit 32: the native's output dropped, the translation as usual (side
                                                      effects of the native path alone) */
        p->n -= 3 * nt + 6 * ne;
        if (!p->n) npn--;
        if (npn) ff12_np_hook = np_hook;
        return 0;
    }
    ff12_np_hook = np_hook;
    if (strict) np_flush(4);
    {
        static uint64_t lf;
        if (hle_frame >= lf + 120) {
            lf = hle_frame;
            LOG("NPCEN f%llu: calls C %llu E %llu, fallbacks mode %llu shape %llu; triangles %llu, edge strips %llu, vertices %llu; "
                "flushes by hand-off %llu, full %llu, keys %llu, fallback %llu (calls in them %llu); items %llu, state packets %llu, "
                "batches %llu; mode switches E->C %llu C->E %llu; strict calls %llu (flushes %llu), off-texture frame samplers %llu; frame-sampler classes off-target %llu prev-frame %llu other %llu\n", (unsigned long long)hle_frame,
                (unsigned long long)np_st[0], (unsigned long long)np_st[1], (unsigned long long)np_st[2], (unsigned long long)np_st[3],
                (unsigned long long)np_st[4], (unsigned long long)np_st[5], (unsigned long long)np_st[6], (unsigned long long)np_st[8],
                (unsigned long long)np_st[9], (unsigned long long)np_st[10], (unsigned long long)np_st[11], (unsigned long long)np_st[16],
                (unsigned long long)np_st[12], (unsigned long long)np_st[13], (unsigned long long)np_st[14],
                (unsigned long long)np_st[18], (unsigned long long)np_st[19],
                (unsigned long long)np_st[7], (unsigned long long)np_st[15], (unsigned long long)np_st[17],
                (unsigned long long)np_st[20], (unsigned long long)np_st[21], (unsigned long long)np_st[22]);
        }
    }
    return 1;
}
/* (the VIF1 side: a set-up call of 9db7 or another entry of 7bae - no GS output; nothing to flush) */
