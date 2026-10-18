/* ff12_vif0.c - VIF0: the command stream of DMA channel 0 into VU0 memory. FF12 uploads VU0 micro-program overlays
   this way (MPG; e.g. the camera code's matrix routines, fn_00267ad8), so the VU0 micro memory the VCALLMS HLE runs
   from (hle_pack_vcallms) must see them. MPG -> VU0 micro memory (4 KB), UNPACK -> VU0 data memory (4 KB); the
   state codes are kept; MSCAL / MSCNT run the VU0 micro program through the VCALLMS HLE (XITOP = rt_vu0_itop). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hle.h"
#include "r5900_rt.h"

extern uint8_t *rt_vu0_mem;                        /* VU0 data memory; the micro memory is the 4 KB below it */
uint64_t ff12_vif0_stats[4];                       /* MPG, UNPACK vectors, MSCAL, other commands */

static uint32_t cl = 1, wl = 1, mode, mask, row[4], col[4], itops;
static uint32_t *fifo;
static size_t fifo_n, fifo_cap;

static uint32_t unpack_words(uint32_t cmd, uint32_t num)
{
    uint32_t vn = (cmd >> 2) & 3, vl = cmd & 3, n = num ? num : 256;
    uint32_t bits = (vn == 3 && vl == 3) ? 16 : (32 >> vl) * (vn + 1);
    uint32_t nvec = wl <= cl ? n : cl * (n / wl) + (n % wl < cl ? n % wl : cl);
    return (nvec * bits + 31) / 32;
}

static void unpack(uint32_t cmd, uint32_t num, uint32_t imm, const uint32_t *w)
{
    uint8_t *data = rt_vu0_mem;
    uint32_t vn = (cmd >> 2) & 3, vl = cmd & 3, n = num ? num : 256, m = (cmd >> 4) & 1;
    uint32_t usn = (imm >> 14) & 1, addr = imm & 0x3FF;
    const uint8_t *src = (const uint8_t *)w;
    uint32_t bitpos = 0, c_cl = cl ? cl : 1, c_wl = wl ? wl : 1;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t cyc = i % c_wl, blk = i / c_wl;
        uint32_t qa = (addr + blk * (c_cl >= c_wl ? c_cl : c_wl) + cyc) & 0xFF;
        int fill = c_wl > c_cl && cyc >= c_cl;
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
                if (vn == 0) comp[1] = comp[2] = comp[3] = comp[0];
                else if (vn == 1) { comp[2] = comp[0]; comp[3] = comp[1]; }
            }
        }
        uint8_t *q = data + 16 * qa;
        uint32_t ri = cyc < 3 ? cyc : 3;
        for (int k = 0; k < 4; k++) {
            uint32_t sel = m ? (mask >> (2 * (4 * ri + k))) & 3 : 0, v;
            if (fill && !m) sel = 1;
            if (sel == 3) continue;
            if (sel == 1) v = row[k];
            else if (sel == 2) v = col[ri];
            else {
                v = comp[k];
                if (mode == 1) v += row[k];
                else if (mode == 2) { v += row[k]; row[k] = v; }
            }
            memcpy(q + 4 * k, &v, 4);
        }
    }
    ff12_vif0_stats[1] += n;
}

/* the VIF0 commands in buf[0..n); the words used up (a command whose data has not all arrived stops it) */
static size_t vif0_exec(const uint32_t *buf, size_t n)
{
    size_t i = 0;
    while (i < n) {
        uint32_t w = buf[i], cmd = (w >> 24) & 0x7F, num = (w >> 16) & 0xFF, imm = w & 0xFFFF;
        size_t need = 1;
        if (cmd == 0x20) need = 2;
        else if (cmd == 0x30 || cmd == 0x31) need = 5;
        else if (cmd == 0x4A) need = 1 + 2 * (size_t)(num ? num : 256);
        else if (cmd >= 0x60) need = 1 + unpack_words(cmd, num);
        if (i + need > n) break;
        const uint32_t *d = buf + i + 1;
        switch (cmd) {
        case 0x00: case 0x07: case 0x10: case 0x11: case 0x13: break;   /* NOP, MARK, FLUSHE/FLUSH/FLUSHA */
        case 0x01: cl = imm & 0xFF; wl = (imm >> 8) & 0xFF; break;
        case 0x04: itops = imm & 0x3FF; break;                          /* ITOP */
        case 0x14: case 0x15: case 0x17: {                              /* MSCAL / MSCALF / MSCNT: run, synchronous */
            R5900Ctx *c = &hle_cur->c;                                  /* the thread that started the DMA */
            uint32_t a = cmd == 0x17 ? c->vu0.vi[26] * 8u : imm * 8u;
            rt_vu0_itop = itops;
            hle_pack_vcallms(c, 0, a);
            ff12_vif0_stats[2]++;
            break;
        }
        case 0x20: mask = d[0]; break;
        case 0x30: memcpy(row, d, 16); break;
        case 0x31: memcpy(col, d, 16); break;
        case 0x4A: {
            uint8_t *micro = rt_vu0_mem - 0x4000;
            uint32_t a = imm * 8u, nb = 8u * (num ? num : 256);
            a &= 0xFFF;
            if (a + nb <= 0x1000) memcpy(micro + a, d, nb);
            else for (uint32_t k = 0; k < nb; k++) micro[(a + k) & 0xFFF] = ((const uint8_t *)d)[k];
            ff12_vif0_stats[0]++;
            break;
        }
        default:
            if (cmd >= 0x60) unpack(cmd, num, imm, d);
            else {
                static int n_log;
                if (n_log++ < 8) LOG("VIF0 command %02x (%08x) ignored\n", cmd, w);
                ff12_vif0_stats[3]++;
            }
            break;
        }
        i += need;
    }
    return i;
}

void ff12_vif0_data(const uint8_t *p, uint32_t nwords)
{
    if (!rt_vu0_mem) return;
    if (!fifo_n && !((uintptr_t)p & 3)) {
        size_t used = vif0_exec((const uint32_t *)p, nwords);
        p += 4 * used;
        nwords -= (uint32_t)used;
        if (!nwords) return;
    }
    if (fifo_n + nwords > fifo_cap) {
        fifo_cap = (fifo_n + nwords) * 2 + 1024;
        fifo = realloc(fifo, fifo_cap * 4);
    }
    memcpy(fifo + fifo_n, p, (size_t)nwords * 4);
    fifo_n += nwords;
    size_t i = vif0_exec(fifo, fifo_n);
    memmove(fifo, fifo + i, (fifo_n - i) * 4);
    fifo_n -= i;
}
