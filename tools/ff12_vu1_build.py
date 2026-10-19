"""Port-time translation of FF12's VU1 micro programs (run in WSL / Linux with PS2RC on PYTHONPATH).

The host run captures every VU1 micro-memory image the game starts a program in that has no translation yet
(src/ff12_vif1.c: vu1img_<fnv>.bin + vu1_entries.txt "<fnv> <entry>" in the run directory). This tool merges those
captures into the store <work>/vu1/ (images + entries.txt), translates each image with every entry seen
(ps2rc.vu.micro_gen --vu 1) into <work>/patch/ff12_vu1_<fnv>.c and writes the lookup table
<work>/patch/ff12_vu1.c (ff12_vu1_progs[] = { FNV-1a 64 of the image, its dispatcher }). The outputs are made from
the user's disc: they stay in the work directory.

A large image is written as several units (make compiles them in parallel; one 18 MB unit took ~25 min on one core):
ff12_vu1_<fnv>.c keeps the prelude, the entry functions' declarations, the dispatcher and the image test;
ff12_vu1_<fnv>_p<k>.c each hold some of the entry functions (about PART_BYTES of source each, the prelude repeated:
static inline helpers only). FF12_VU1_PART_BYTES=0: one unit per image.

  python3 ff12_vu1_build.py WORK [CAPTURE_DIR ...]
"""
import glob
import io
import os
import re
import shutil
import sys

from ps2rc.vu import micro_gen as G

MODE = os.environ.get("FF12_VU1_MODE", "memory")   # "locals": the VU registers in C locals (fewer memory operations)
PART_BYTES = int(os.environ.get("FF12_VU1_PART_BYTES", str(2 << 20)))
# the translator's runaway guard: backward jumps per program call (PS2RC default when unset; 0 = no guard)
LIMIT = os.environ.get("FF12_VU1_BACKEDGE_LIMIT")
GUARD = {"backedge_limit": int(LIMIT)} if LIMIT else {}


class Changed(io.StringIO):
    """with Changed(path) as f: f.write(...) - the file is written only if its text changed, so make does not
    recompile every translated program (hours over several build directories) when one image or entry is added"""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def __exit__(self, *exc):
        text = self.getvalue()
        if not exc[0]:
            try:
                same = open(self.path, newline="\n").read() == text
            except OSError:
                same = False
            if not same:
                with open(self.path, "w", newline="\n") as f:
                    f.write(text)
        return super().__exit__(*exc)


def write_units(patch, sym, src):
    """src as ff12_vu1_<fnv>.c (+ _p<k>.c parts when it is large); the parts it no longer has are removed"""
    out = os.path.join(patch, sym + ".c")
    starts = [m.start() for m in re.finditer(r"^static int %s_e[0-9a-f]+\(R5900Ctx \*c\)\n" % sym, src, re.M)]
    disp = src.find("\nint %s(R5900Ctx *c, uint32_t addr)\n" % sym)
    n_parts = (len(src) + PART_BYTES - 1) // PART_BYTES if PART_BYTES > 0 else 1
    single = n_parts < 2 or len(starts) < 2 or disp < 0 or "\n#define " in src[starts[0]:disp]
    keep = 0 if single else min(n_parts, len(starts))
    for old in glob.glob(os.path.join(patch, sym + "_p*.c")):
        m = re.search(r"_p(\d+)\.c$", old)
        if not m or int(m.group(1)) >= keep:
            os.remove(old)
    if single:
        with Changed(out) as f:
            f.write(src)
        return 1
    head = src[:starts[0]]                          # comment, includes, prelude
    fns = [src[a:b] for a, b in zip(starts, starts[1:] + [disp + 1])]
    n_parts = min(n_parts, len(fns))
    bins = [[] for _ in range(n_parts)]
    size = [0] * n_parts
    for fn in sorted(fns, key=len, reverse=True):   # largest first into the emptiest part
        k = size.index(min(size))
        bins[k].append(fn)
        size[k] += len(fn)
    decls = []
    for k, part in enumerate(bins):
        with Changed(os.path.join(patch, "%s_p%d.c" % (sym, k))) as f:
            f.write(head)
            for fn in part:
                fn = fn.replace("static int ", "int ", 1)
                decls.append(fn[:fn.index(")") + 1] + ";\n")
                f.write(fn)
    with Changed(out) as f:
        f.write(head)
        f.write("".join(sorted(decls)))
        f.write(src[disp:])
    return n_parts + 1


def fnv(b):
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def main(work, captures):
    store = os.path.join(work, "vu1")
    patch = os.path.join(work, "patch")
    os.makedirs(store, exist_ok=True)
    os.makedirs(patch, exist_ok=True)
    entries = {}
    ef = os.path.join(store, "entries.txt")
    sources = [ef] + [os.path.join(c, "vu1_entries.txt") for c in captures]
    for path in sources:
        if os.path.exists(path):
            for line in open(path):
                p = line.split()
                if len(p) == 2:
                    entries.setdefault(p[0], set()).add(int(p[1], 0))
    for c in captures:
        for img in glob.glob(os.path.join(c, "vu1img_*.bin")):
            dst = os.path.join(store, os.path.basename(img))
            if not os.path.exists(dst):
                shutil.copy(img, dst)
    with open(ef, "w") as f:
        for h in sorted(entries):
            for e in sorted(entries[h]):
                f.write("%s 0x%x\n" % (h, e))
    table, failed = [], []
    for h in sorted(entries):
        img = os.path.join(store, "vu1img_%s.bin" % h)
        if not os.path.exists(img):
            failed.append((h, "image missing"))
            continue
        code = open(img, "rb").read()
        if "%016x" % fnv(code) != h:
            failed.append((h, "image hash differs"))
            continue
        sym = "ff12_vu1_%s" % h
        out = os.path.join(patch, sym + ".c")
        good = []
        for e in sorted(entries[h]):                 # an entry the translator refuses stays captured / skipped
            try:
                G.translate(code, [e // 8], sym, MODE, vu=1, timing="auto", **GUARD)
                good.append(e)
            except G.Unsupported as ex:
                failed.append((h, "entry 0x%x: %s" % (e, ex)))
        if not good:
            continue
        try:
            src, stats = G.translate(code, [e // 8 for e in good], sym, MODE, vu=1, timing="auto", **GUARD)
        except G.Unsupported as ex:
            failed.append((h, str(ex)))
            continue
        entries_done = good
        units = write_units(patch, sym, src)
        table.append((h, sym, stats))
        print("%s: entries %s -> %s, %d unit(s) (%s instances)" % (h, ", ".join("0x%x" % e for e in entries_done),
                                                    os.path.basename(out), units, "+".join(str(n) for _, n in stats)))
    with Changed(os.path.join(patch, "ff12_vu1.c")) as f:
        f.write("/* ff12_vu1.c - GENERATED by tools/ff12_vu1_build.py: the translated VU1 micro programs by image.\n"
                " * Made from the user's disc: do not distribute. */\n#include \"r5900_rt.h\"\n\n")
        for h, sym, _ in table:
            f.write("int %s(R5900Ctx *c, uint32_t addr);\n" % sym)
        f.write("\ntypedef struct { uint64_t hash; int (*run)(R5900Ctx *c, uint32_t addr); } Ff12Vu1Prog;\n")
        f.write("const Ff12Vu1Prog ff12_vu1_progs[] = {\n")
        for h, sym, _ in table:
            f.write("    {0x%sull, %s},\n" % (h, sym))
        f.write("    {0, 0}\n};\n")
    print("%d images translated, %d refused" % (len(table), len(failed)))
    for h, why in failed:
        print("  %s: %s" % (h, why))
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
