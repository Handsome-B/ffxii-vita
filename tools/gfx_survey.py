"""Survey of one captured frame of graphics DMA (FF12_GFX_DUMP, see src/pack_main.c): the VIF1 command stream and
the GIF packets it and PATH3 carry. Prints what the renderer boundary has to handle.

  python gfx_survey.py gfx_<frame>.bin [--dump-mpg DIR]
"""
import collections
import hashlib
import os
import struct
import sys

GS_REG = {0x00: "PRIM", 0x01: "RGBAQ", 0x02: "ST", 0x03: "UV", 0x04: "XYZF2", 0x05: "XYZ2", 0x06: "TEX0_1",
          0x07: "TEX0_2", 0x08: "CLAMP_1", 0x09: "CLAMP_2", 0x0a: "FOG", 0x0c: "XYZF3", 0x0d: "XYZ3", 0x0e: "A+D",
          0x0f: "NOP", 0x14: "TEX1_1", 0x15: "TEX1_2", 0x16: "TEX2_1", 0x17: "TEX2_2", 0x18: "XYOFFSET_1",
          0x19: "XYOFFSET_2", 0x1a: "PRMODECONT", 0x1b: "PRMODE", 0x1c: "TEXCLUT", 0x22: "SCANMSK", 0x34: "MIPTBP1_1",
          0x35: "MIPTBP1_2", 0x36: "MIPTBP2_1", 0x37: "MIPTBP2_2", 0x3b: "TEXA", 0x3d: "FOGCOL", 0x3f: "TEXFLUSH",
          0x40: "SCISSOR_1", 0x41: "SCISSOR_2", 0x42: "ALPHA_1", 0x43: "ALPHA_2", 0x44: "DIMX", 0x45: "DTHE",
          0x46: "COLCLAMP", 0x47: "TEST_1", 0x48: "TEST_2", 0x49: "PABE", 0x4a: "FBA_1", 0x4b: "FBA_2",
          0x4c: "FRAME_1", 0x4d: "FRAME_2", 0x4e: "ZBUF_1", 0x4f: "ZBUF_2", 0x50: "BITBLTBUF", 0x51: "TRXPOS",
          0x52: "TRXREG", 0x53: "TRXDIR", 0x54: "HWREG", 0x60: "SIGNAL", 0x61: "FINISH", 0x62: "LABEL"}
PRIMS = ["point", "line", "linestrip", "tri", "tristrip", "trifan", "sprite", "prim7"]


def records(path):
    b = open(path, "rb").read()
    o = 0
    while o + 8 <= len(b):
        ch, kind, _, n = struct.unpack_from("<BBHI", b, o)
        o += 8
        yield ch, kind, b[o:o + 16 * n]
        o += 16 * n


class Gif:
    def __init__(self, st):
        self.st = st
        self.p2 = []                                   # DIRECT payloads (a GIF packet may span several)

    def packets(self, data, path):
        """GIF packets in data (bytes, multiple of 16); counts into self.st; returns quadwords consumed"""
        st = self.st
        o = 0
        while o + 16 <= len(data):
            if o + 16 > len(data):
                break
            lo, hi = struct.unpack_from("<QQ", data, o)
            nloop, eop, pre, prim, flg, nreg = lo & 0x7FFF, (lo >> 15) & 1, (lo >> 46) & 1, (lo >> 47) & 0x7FF, \
                (lo >> 58) & 3, (lo >> 60) & 15
            nreg = nreg or 16
            regs = [(hi >> (4 * k)) & 15 for k in range(nreg)]
            o += 16
            st["gif_tags_" + path] += 1
            st["gif_flg_%s_%d" % (path, flg)] += 1
            if pre:
                st["prim:" + PRIMS[prim & 7] + (" tex" if prim & 16 else "") + (" abe" if prim & 64 else "")] += 1
            if flg == 0:                                   # PACKED
                for _ in range(nloop):
                    for r in regs:
                        if o + 16 > len(data):
                            st["truncated_" + path] += 1
                            return o
                        if r == 0x0e:                     # A+D
                            v, a = struct.unpack_from("<QQ", data, o)
                            reg = a & 0xFF
                            st["A+D " + GS_REG.get(reg, "%02x" % reg)] += 1
                            if reg == 0x00:
                                st["prim:" + PRIMS[v & 7] + (" tex" if v & 16 else "") + (" abe" if v & 64 else "")] += 1
                        elif r in (0x04, 0x05, 0x0c, 0x0d):
                            st["vertices"] += 1
                        o += 16
            elif flg == 1:                                 # REGLIST
                words = nloop * nreg
                o += ((words + 1) // 2) * 16
                st["reglist_regs"] += words
            else:                                          # IMAGE
                st["image_qw_" + path] += nloop
                o += 16 * nloop
            if eop and path != "p3":
                pass
        return o


VU1_MICRO = bytearray(16384)                         # VU1 micro memory as the MPG uploads leave it
CALLS = {}                                           # image hash -> (image, set of entries)


def vif_stream(recs, st, gif, mpgs, dump):
    """VIF1 codes: the tag halves (TTE) and the data quadwords form one word stream"""
    words = []
    for ch, kind, data in recs:
        if ch != 1:
            continue
        if kind == 1:
            words += struct.unpack("<2I", data[8:16])
        else:
            words += struct.unpack("<%dI" % (len(data) // 4), data)
    i = 0
    cl, wl = 1, 1
    while i < len(words):
        w = words[i]
        cmd, num, imm = (w >> 24) & 0x7F, (w >> 16) & 0xFF, w & 0xFFFF
        i += 1
        if cmd == 0x01:
            cl, wl = imm & 0xFF, (imm >> 8) & 0xFF
            st["vif STCYCL"] += 1
        elif cmd in (0x00, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x10, 0x11, 0x13):
            st["vif %s" % {0: "NOP", 2: "OFFSET", 3: "BASE", 4: "ITOP", 5: "STMOD", 6: "MSKPATH3", 7: "MARK",
                           0x10: "FLUSHE", 0x11: "FLUSH", 0x13: "FLUSHA"}[cmd]] += 1
        elif cmd in (0x14, 0x15, 0x17):
            st["vif MSCAL/MSCNT"] += 1
            st["mscal %04x" % (imm * 8) if cmd != 0x17 else "mscnt"] += 1
            if cmd != 0x17:
                img = bytes(VU1_MICRO)
                hk = hashlib.sha1(img).hexdigest()[:12]
                CALLS.setdefault(hk, (img, set()))[1].add(imm * 8)
        elif cmd == 0x20:
            i += 1
            st["vif STMASK"] += 1
        elif cmd in (0x30, 0x31):
            i += 4
            st["vif STROW/STCOL"] += 1
        elif cmd == 0x4A:
            n = num or 256
            code = struct.pack("<%dI" % (2 * n), *words[i:i + 2 * n])
            h = hashlib.sha1(code).hexdigest()[:12]
            mpgs[(imm * 8, h)] = code
            a = (imm * 8) & 0x3FFF
            VU1_MICRO[a:a + len(code)] = code[:16384 - a]
            st["vif MPG"] += 1
            i += 2 * n
        elif cmd in (0x50, 0x51):
            n = imm or 65536
            data = struct.pack("<%dI" % (4 * n), *words[i:i + 4 * n])
            st["vif DIRECT qw"] += n
            gif.p2.append(data)
            i += 4 * n
        elif cmd >= 0x60:
            vn, vl = (cmd >> 2) & 3, cmd & 3
            n = num or 256
            bits = (32 >> vl) * (vn + 1) if not (vn == 3 and vl == 3) else 16
            if wl <= cl:
                nvec = n
            else:
                nvec = cl * (n // wl) + min(n % wl, cl)
            nw = (nvec * bits + 31) // 32
            st["unpack V%d-%d%s" % (vn + 1, 32 >> vl if not (vn == 3 and vl == 3) else 5,
                                     " masked" if cmd & 0x10 else "")] += 1
            st["unpack bytes"] += 4 * nw
            i += nw
        else:
            st["vif unknown %02x" % cmd] += 1
            break


if __name__ == "__main__":
    path = sys.argv[1]
    recs = list(records(path))
    st = collections.Counter()
    gif = Gif(st)
    mpgs = {}
    p3 = b""
    for ch, kind, data in recs:
        st["dma ch%d qw" % ch] += len(data) // 16
        if ch == 2:
            p3 += data
    gif.packets(p3, "p3")
    vif_stream(recs, st, gif, mpgs, None)
    gif.packets(b"".join(gif.p2), "p2")
    for k in sorted(st):
        print("%-28s %d" % (k, st[k]))
    print("VU1 programs uploaded (MPG):")
    for (addr, h), code in sorted(mpgs.items()):
        print("  at %04x: %5d bytes, sha1 %s" % (addr, len(code), h))
    print("VU1 images at MSCAL:")
    for hk, (img, ents) in sorted(CALLS.items()):
        print("  image %s: entries %s" % (hk, ", ".join("0x%04x" % e for e in sorted(ents))))
    if "--dump-images" in sys.argv:
        d = sys.argv[sys.argv.index("--dump-images") + 1]
        os.makedirs(d, exist_ok=True)
        for hk, (img, ents) in CALLS.items():
            open(os.path.join(d, "vu1img_%s.bin" % hk), "wb").write(img)
            open(os.path.join(d, "vu1img_%s.entries" % hk), "w").write(",".join("0x%x" % e for e in sorted(ents)))
    if "--dump-mpg" in sys.argv:
        d = sys.argv[sys.argv.index("--dump-mpg") + 1]
        os.makedirs(d, exist_ok=True)
        for (addr, h), code in mpgs.items():
            open(os.path.join(d, "vu1_%04x_%s.bin" % (addr, h)), "wb").write(code)
