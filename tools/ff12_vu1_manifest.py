"""The VU1 programs of the maintainers' build, rebuilt from the user's own boot program (run in WSL / Linux with PS2RC
on PYTHONPATH). Fast and exact: no host run, no enumeration.

lists/vu1_units.txt holds, per translated VU1 unit, only facts about the boot program: the micro-memory addresses
the unit's code is uploaded to, the sizes, a checksum of each piece (hash64w, src/ff12_vif1.c) and the entry
addresses the game starts it at. No code. This tool finds each piece among the boot program's VIF MPG packets
(ff12_vu1_build.elf_packets: the same bytes at the same address, checked by the checksum), places the pieces of
each unit in a micro-memory image (zeros elsewhere) and writes them in the capture format; ff12_vu1_build.py then
translates them as it translates any statically enumerated program:

  python3 ff12_vu1_manifest.py images OUT_DIR [MANIFEST]     (default MANIFEST: the pack's lists/vu1_units.txt)
  FF12_VU1_STATIC=OUT_DIR python3 ff12_vu1_build.py WORK

Maintainers: `python3 ff12_vu1_manifest.py make WORK/vu1/units.json > lists/vu1_units.txt` after a
ff12_vu1_build.py run (the units of that build, with the capture-only entries ff12_vu1_static.py /
ff12_vu1_uploads.py do not propose). The images written are made from the user's disc: they stay in the work
directory.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ff12_vu1_build as B                        # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make(units_json):
    print("# lists/vu1_units.txt - the VU1 units of the maintainers' build (tools/ff12_vu1_manifest.py): per unit, the entry")
    print("# addresses, then each piece as <micro-memory address>:<size>:<hash64w of its bytes> (hex). Facts about the")
    print("# boot program only (addresses, sizes, checksums); the code itself comes from the user's own disc.")
    for u in sorted(json.load(open(units_json)), key=lambda u: u["sym"]):
        if u.get("why"):
            sys.exit("%s is keyed by leftovers / the whole image: not reproducible from the boot program" % u["sym"])
        print("%s %s" % (",".join("%x" % e for e in u["entries"]),
                         " ".join("%x:%x:%s" % (a, n, h) for a, n, h in u["pieces"])))


def images(out, manifest):
    elf = os.environ.get("FF12_VU1_ELF")
    if not elf:
        from ps2rc import pack as P
        pk = P.load(HERE)
        elf = os.path.join(pk.disc(), pk.get("id.boot_elf"))
    packets = B.elf_packets(elf)
    os.makedirs(out, exist_ok=True)
    lines, missing, n = [], [], 0
    for line in open(manifest):
        line = line.split("#", 1)[0].split()
        if not line:
            continue
        entries = [int(e, 16) for e in line[0].split(",")]
        img = bytearray(16384)
        for p in line[1:]:
            a, size, h = p.split(":")
            a, size = int(a, 16), int(size, 16)
            # a whole packet at its address, else a run inside a packet loaded at a lower address
            got = next((b[a - pa:a - pa + size] for pa, b in packets
                        if pa <= a and a + size <= pa + len(b) and "%016x" % B.hash64w(b[a - pa:a - pa + size]) == h),
                       None)
            if got is None:
                missing.append(p)
                continue
            img[a:a + size] = got
        hx = "%016x" % B.fnv(img)
        open(os.path.join(out, "vu1img_%s.bin" % hx), "wb").write(img)
        lines += ["%s 0x%x" % (hx, e) for e in entries]
        n += 1
    with open(os.path.join(out, "vu1_entries.txt"), "w") as f:
        f.write("\n".join(sorted(set(lines))) + "\n")
    print("%s: %d units, %d entries, %d MPG packets in the boot program; %d piece(s) not found" % (
        os.path.basename(manifest), n, len(lines), len(packets), len(missing)))
    for p in missing:
        print("  not found: %s" % p)
    return 1 if missing else 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "make":
        make(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "images":
        sys.exit(images(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "lists", "vu1_units.txt")))
    else:
        sys.exit(__doc__)
