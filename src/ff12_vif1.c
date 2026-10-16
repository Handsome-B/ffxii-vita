/* ff12_vif1.c - VIF1 and VU1 of the pack's renderer boundary: the VIF1 command stream (from hle_pack_gfx) unpacks
 * into VU1 data memory, uploads micro programs and starts them; a started program runs as its port-time
 * translation (work/patch/ff12_vu1.c: micro_gen --vu 1 of each micro-memory image the game uses, found by the
 * image's FNV-1a 64) or, for an image not translated yet, is captured to vu1/vu1img_<hash>.bin (+ its entries in
 * vu1/entries.txt) in the run directory for the next port step, and skipped. DIRECT data goes to the GS model
 * (PATH2), XGKICK to PATH1. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "hle_prof.h"
#include "ff12_gs.h"

typedef struct { uint64_t hash; int (*run)(R5900Ctx *c, uint32_t addr); } Ff12Vu1Prog;
extern const Ff12Vu1Prog ff12_vu1_progs[] __attribute__((weak));     /* generated: ends with { 0, 0 } */

static R5900Ctx vu1;                               /* VU1 registers (its .vu0 member) */
static uint8_t *micro, *data;                      /* VU1 micro (16 KB) and data (16 KB) memory */
static uint64_t img_hash;
static int img_dirty = 1;
uint64_t ff12_vu1_stats[8];                        /* MSCAL, translated runs, skipped, XGKICK, UNPACK qw, MPG */

/* VIF1 registers */
static uint32_t cl = 1, wl = 1, mode, mask, row[4], col[4], base, ofst, tops, top, itops, itop, dbf;

static uint32_t *fifo;
static size_t fifo_n, fifo_cap;

void rt_vu1_xgkick(R5900Ctx *c, uint32_t qw)
{
    (void)c;
    ff12_vu1_stats[3]++;
    gs_path1_kick(data, qw);
}

static void vu1_init(void)
{
    uint8_t *vumem = rt_vu0_mem - 0x4000;          /* the core's VU memory, 0x11000000 */
    micro = vumem + 0x8000;
    data = vumem + 0xC000;
    rt_vu1_mem = data;
    gs_init();
}

static uint64_t fnv(const uint8_t *p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t k = 0; k < n; k++) h = (h ^ p[k]) * 0x100000001B3ull;
    return h;
}

static void mscal(uint32_t addr)
{
    PZ_SCOPE(vu1);
    top = tops;
    itop = itops;
    dbf ^= 1;
    tops = base + (dbf ? ofst : 0);
    rt_vu1_top = top;
    rt_vu1_itop = itop;
    ff12_vu1_stats[0]++;
    if (img_dirty) {
        img_hash = fnv(micro, 16384);
        img_dirty = 0;
    }
    extern uint64_t ff12_cur_prog;                   /* debug: the GS counts pixels by program */
    ff12_cur_prog = img_hash;
    if (&ff12_vu1_progs[0] != NULL)
        for (const Ff12Vu1Prog *p = ff12_vu1_progs; p->run; p++)
            if (p->hash == img_hash && p->run(&vu1, addr) == 0) {
                ff12_vu1_stats[1]++;
                return;
            }
    ff12_vu1_stats[2]++;
    static uint64_t seen[256][2];
    static int nseen;
    for (int k = 0; k < nseen; k++)
        if (seen[k][0] == img_hash && seen[k][1] == addr) return;
    if (nseen < 256) {
        seen[nseen][0] = img_hash;
        seen[nseen++][1] = addr;
        char name[64];
        snprintf(name, sizeof name, "vu1img_%016llx.bin", (unsigned long long)img_hash);
        int saved = hle_plat_write_file(name, micro, 16384) == 0;
        static FILE *ents;
        if (!ents) ents = fopen("vu1_entries.txt", "a");
        if (ents) { fprintf(ents, "%016llx 0x%x\n", (unsigned long long)img_hash, addr); fflush(ents); }
        LOG("VU1 image %016llx entry 0x%x not translated -> %s: %s\n", (unsigned long long)img_hash, addr, name,
            saved ? "saved" : "NOT saved");
    }
}

/* UNPACK: the number of 32-bit words of data for `num` vectors of this format (with the write cycle) */
static uint32_t unpack_words(uint32_t cmd, uint32_t num)
{
    uint32_t vn = (cmd >> 2) & 3, vl = cmd & 3, n = num ? num : 256;
    uint32_t bits = (vn == 3 && vl == 3) ? 16 : (32 >> vl) * (vn + 1);
    uint32_t nvec = wl <= cl ? n : cl * (n / wl) + (n % wl < cl ? n % wl : cl);
    return (nvec * bits + 31) / 32;
}

static void unpack(uint32_t cmd, uint32_t num, uint32_t imm, const uint32_t *w)
{
    uint32_t vn = (cmd >> 2) & 3, vl = cmd & 3, n = num ? num : 256, m = (cmd >> 4) & 1;
    uint32_t usn = (imm >> 14) & 1, addr = (imm & 0x3FF) + ((imm >> 15) & 1 ? tops : 0);
    const uint8_t *src = (const uint8_t *)w;
    uint32_t bitpos = 0;
    uint32_t c_cl = cl ? cl : 1, c_wl = wl ? wl : 1;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t cyc = i % c_wl, blk = i / c_wl;
        uint32_t qa = (addr + blk * (c_cl >= c_wl ? c_cl : c_wl) + cyc) & 0x3FF;
        int fill = c_wl > c_cl && cyc >= c_cl;                   /* filling write: no data consumed */
        uint32_t comp[4] = {0, 0, 0, 0};
        if (!fill) {
            if (vn == 3 && vl == 3) {                            /* V4-5: RGBA 5551 */
                uint16_t p;
                memcpy(&p, src + bitpos / 8, 2);
                bitpos += 16;
                comp[0] = (p & 31) << 3; comp[1] = ((p >> 5) & 31) << 3; comp[2] = ((p >> 10) & 31) << 3;
                comp[3] = (p >> 15) << 7;
            } else {
                uint32_t eb = 32 >> vl;
                for (uint32_t k = 0; k <= vn; k++) {
                    uint32_t v = 0;
                    if (eb == 32) memcpy(&v, src + bitpos / 8, 4);
                    else if (eb == 16) { uint16_t h; memcpy(&h, src + bitpos / 8, 2); v = usn ? h : (uint32_t)(int32_t)(int16_t)h; }
                    else { uint8_t b = src[bitpos / 8]; v = usn ? b : (uint32_t)(int32_t)(int8_t)b; }
                    bitpos += eb;
                    comp[k] = v;
                }
                if (vn == 0) comp[1] = comp[2] = comp[3] = comp[0];   /* V1: every field */
                else if (vn == 1) { comp[2] = comp[0]; comp[3] = comp[1]; }
            }
        }
        uint8_t *q = data + 16 * qa;
        uint32_t ri = cyc < 3 ? cyc : 3;
        for (int k = 0; k < 4; k++) {
            uint32_t sel = m ? (mask >> (2 * (4 * ri + k))) & 3 : 0;
            if (fill && !m) sel = 1;                             /* filling write without a mask: ROW (approx.) */
            uint32_t v;
            if (sel == 3) continue;                              /* write protect */
            if (sel == 1) v = row[k];
            else if (sel == 2) v = col[ri];
            else {
                v = comp[k];
                if (vn != 3 || k < vn + 1 || 1) {
                    if (mode == 1) v += row[k];
                    else if (mode == 2) { v += row[k]; row[k] = v; }
                }
            }
            memcpy(q + 4 * k, &v, 4);
        }
    }
    ff12_vu1_stats[4] += n;
}

/* the VIF1 commands in the FIFO; returns when the next command's data has not arrived */
static void vif1_run(void)
{
    size_t i = 0;
    while (i < fifo_n) {
        uint32_t w = fifo[i], cmd = (w >> 24) & 0x7F, num = (w >> 16) & 0xFF, imm = w & 0xFFFF;
        size_t need = 1;
        if (cmd == 0x20) need = 2;
        else if (cmd == 0x30 || cmd == 0x31) need = 5;
        else if (cmd == 0x4A) need = 1 + 2 * (size_t)(num ? num : 256);
        else if (cmd == 0x50 || cmd == 0x51) need = 1 + 4 * (size_t)(imm ? imm : 65536);
        else if (cmd >= 0x60) need = 1 + unpack_words(cmd, num);
        if (i + need > fifo_n) break;
        const uint32_t *d = fifo + i + 1;
        switch (cmd) {
        case 0x00: break;                                        /* NOP */
        case 0x01: cl = imm & 0xFF; wl = (imm >> 8) & 0xFF; break;
        case 0x02: ofst = imm & 0x3FF; dbf = 0; tops = base; break;
        case 0x03: base = imm & 0x3FF; break;
        case 0x04: itops = imm & 0x3FF; break;
        case 0x05: mode = imm & 3; break;
        case 0x06: case 0x07: break;                             /* MSKPATH3, MARK */
        case 0x10: case 0x11: case 0x13: break;                  /* FLUSHE / FLUSH / FLUSHA: synchronous here */
        case 0x14: case 0x15: mscal(imm * 8u); break;            /* MSCAL / MSCALF */
        case 0x17: mscal(vu1.vu0.vi[26] * 8u); break;            /* MSCNT: from TPC */
        case 0x20: mask = d[0]; break;
        case 0x30: memcpy(row, d, 16); break;
        case 0x31: memcpy(col, d, 16); break;
        case 0x4A: {
            uint32_t a = (imm * 8u) & 0x3FFF, nb = 8u * (num ? num : 256);
            for (uint32_t k = 0; k < nb; k++) micro[(a + k) & 0x3FFF] = ((const uint8_t *)d)[k];
            img_dirty = 1;
            ff12_vu1_stats[5]++;
            break;
        }
        case 0x50: case 0x51: gs_gif(2, (const uint8_t *)d, imm ? imm : 65536); break;
        default:
            if (cmd >= 0x60) unpack(cmd, num, imm, d);
            break;
        }
        i += need;
    }
    memmove(fifo, fifo + i, (fifo_n - i) * 4);
    fifo_n -= i;
}

void ff12_vif1_data(const uint8_t *p, uint32_t nwords)
{
    PZ_SCOPE(vif1);
    if (!micro) vu1_init();
    if (fifo_n + nwords > fifo_cap) {
        fifo_cap = (fifo_n + nwords) * 2 + 4096;
        fifo = realloc(fifo, fifo_cap * 4);
    }
    memcpy(fifo + fifo_n, p, (size_t)nwords * 4);
    fifo_n += nwords;
    vif1_run();
}

void ff12_vif1_report(void)
{
    LOG("VU1: MSCAL %llu (translated %llu, skipped %llu), XGKICK %llu, UNPACK %llu vectors, MPG %llu; GS: %llu "
        "primitives, %llu GIF tags, %llu image bytes, %llu pixels\n",
        (unsigned long long)ff12_vu1_stats[0], (unsigned long long)ff12_vu1_stats[1],
        (unsigned long long)ff12_vu1_stats[2], (unsigned long long)ff12_vu1_stats[3],
        (unsigned long long)ff12_vu1_stats[4], (unsigned long long)ff12_vu1_stats[5],
        (unsigned long long)gs_stats[0], (unsigned long long)gs_stats[1], (unsigned long long)gs_stats[2],
        (unsigned long long)gs_stats[4]);
}
