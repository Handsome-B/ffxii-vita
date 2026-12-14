"""The VU0 micro programs (--vu0 units ff12_vu0.c, ff12_vu0b.c, ff12_vu0c.c), made from the user's own boot program
without a host run (run in WSL / Linux with PS2RC on PYTHONPATH).

The game uploads its VU0 code through VIF0 at run time, from MPG packets that are all in the boot program, at
addresses it chooses then (the packets' own MPG address is 0 for most of them) and in an order that leaves earlier
code behind: the runtime (src/pack_main.c ff12_vu0_image) picks a unit by the FNV-1a 64 of the whole 4 KB micro
memory, leftovers included. lists/vu0_images.txt states, per unit, only facts about the boot program: the uploads in
order as <micro-memory address>:<bytes written>:<hash64w of the packet's payload> (a write longer than the payload
is the payload and zeros: the qword padding of the transfer), the VCALLMS entries, and the FNV-1a 64 the image must
have. This tool finds each payload among the boot program's VIF MPG packets by its checksum, rebuilds the image,
checks its FNV-1a 64 and translates it (micro_gen, no runaway guard: as the maintainers' units).

  python3 ff12_vu0_images.py OUT_DIR [LIST]      (default LIST: the pack's lists/vu0_images.txt; FF12_VU0_ELF: the
                                                  boot program, default: the pack's disc)
Writes OUT_DIR/<sym>.c. Made from the user's disc: stays in the work directory.
"""
import os
import struct
import sys

from ps2rc.vu import micro_gen as G

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M64 = (1 << 64) - 1


def fnv(b):
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & M64
    return h


def hash64w(b):
    """src/ff12_vif1.c hash64w (as tools/ff12_vu1_build.py)"""
    h = 0xCBF29CE484222325
    n = len(b) & ~7
    for (v,) in struct.iter_unpack("<Q", b[:n]):
        h = ((h ^ v) * 0x100000001B3) & M64
        h ^= h >> 29
    for x in b[n:]:
        h = ((h ^ x) * 0x100000001B3) & M64
    return h


def mpg_payloads(d):
    """{hash64w: payload} of every VIF MPG code in the file (4-aligned word, 8-aligned payload)"""
    out = {}
    for i in range(0, len(d) - 4, 4):
        w, = struct.unpack_from("<I", d, i)
        if (w >> 24) & 0x7F != 0x4A or (i + 4) % 8:
            continue
        n = ((w >> 16) & 0xFF or 256) * 8
        if i + 4 + n <= len(d):
            p = d[i + 4:i + 4 + n]
            out.setdefault("%016x" % hash64w(p), p)
    return out


def main(out, lst):
    elf = os.environ.get("FF12_VU0_ELF")
    if not elf:
        from ps2rc import pack as P
        pk = P.load(HERE)
        elf = os.path.join(pk.disc(), pk.get("id.boot_elf"))
    pay = mpg_payloads(open(elf, "rb").read())
    os.makedirs(out, exist_ok=True)
    bad = 0
    for line in open(lst):
        f = line.split("#", 1)[0].split()
        if not f:
            continue
        sym, entries, want, ups = f[0], f[1], f[2], f[3:]
        img = bytearray(4096)
        for u in ups:
            a, n, h = u.split(":")
            a, n = int(a, 16), int(n, 16)
            p = pay.get(h)
            if p is None or n < len(p) or a + n > 4096:
                print("%s: upload %s not found in the boot program" % (sym, u))
                bad += 1
                break
            img[a:a + n] = p + bytes(n - len(p))
        else:
            got = "%016x" % fnv(img)
            if got != want:
                print("%s: image FNV-1a 64 %s, expected %s" % (sym, got, want))
                bad += 1
                continue
            src, _ = G.translate(bytes(img), [int(e, 16) // 8 for e in entries.split(",")], sym, "memory", vu=0,
                                 backedge_limit=0)
            open(os.path.join(out, sym + ".c"), "w", newline="\n").write(src)
            print("%s: image %s (%d uploads), entries %s -> %s.c" % (sym, want, len(ups), entries, sym))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "lists", "vu0_images.txt")))
