"""Port-time translation of FF12's VU1 micro programs (run in WSL / Linux with PS2RC on PYTHONPATH).

The host run captures every VU1 micro-memory image the game starts a program in that has no translation yet
(src/ff12_vif1.c: vu1img_<fnv>.bin, vu1_entries.txt "<fnv> <entry>" and vu1_uploads.txt "<fnv> <addr>:<size> ..."
- the MPG uploads live in that image - in the run directory). This tool merges those captures into the store
<work>/vu1/ (images, entries.txt, uploads.txt) and translates them KEYED BY THE UPLOADS THEY NEED, not by the image:

  1. The pieces of an image: the live uploads of its capture (uploads.txt), else (older captures) every MPG packet of
     the boot ELF found whole at its MPG address in the image (FF12's VU1 code all comes from the ELF's DVP overlays).
  2. Per (image, entry): the smallest set of pieces the entry's translation reads. micro_gen translates an image
     holding only those pieces (a trap pair - upper D bit, which micro_gen refuses at its pc - everywhere else);
     a refusal at X adds the piece covering X, until it translates. What micro_gen reads of the image (the code it
     reaches and the JR / JALR targets it derives from constants and links of the whole image) then lies in those
     pieces, so the translation is the program of any micro memory that holds those bytes at those addresses, whatever
     the rest holds (leftovers of earlier uploads). Code reached in a leftover (no whole piece covers X): the run of
     an ELF packet still intact around X; failing that the whole 16 KB (the old key, for that entry only).
  3. Entries with the same piece set are one unit: <out>/ff12_vu1_<id>.c (micro_gen --vu 1 of that image with those
     entries; a large unit as several files, see write_units). Captures of the same program over different leftovers
     land in the same unit.
  4. <out>/ff12_vu1.c: the units, each with its requirements (address, size, hash64w of the bytes - the runtime's
     8-bytes-a-step FNV variant), and an index entry -> units (most specific first). src/ff12_vif1.c picks, at an MSCAL,
     the first unit of that entry whose requirements micro memory holds, memoised by the image hash it already keeps.

The outputs are made from the user's disc: they stay in the work directory.

  python3 ff12_vu1_build.py WORK [CAPTURE_DIR ...]
Environment: FF12_VU1_OUT (default WORK/patch) the output dir, FF12_VU1_JOBS (8) worker processes, FF12_VU1_ELF the
boot ELF (default: the pack's disc), FF12_VU1_STATIC (default WORK/vu1/static, when it exists) the statically
enumerated programs of tools/ff12_vu1_static.py (capture format; translated like captures, not merged into the store,
reported apart), FF12_VU1_CHECK=1 compares each entry's translation with the whole captured image's,
FF12_VU1_MODE / _PART_BYTES / _BACKEDGE_LIMIT as before.
"""
import collections
import glob
import io
import json
import multiprocessing as mp
import os
import re
import shutil
import struct
import sys

from ps2rc.vu import micro_gen as G

MODE = os.environ.get("FF12_VU1_MODE", "locals")   # "locals" (default): the VU registers in C locals; "memory": in memory
PART_BYTES = int(os.environ.get("FF12_VU1_PART_BYTES", str(2 << 20)))
# the translator's runaway guard: backward jumps per program call (PS2RC default when unset; 0 = no guard)
LIMIT = os.environ.get("FF12_VU1_BACKEDGE_LIMIT")
GUARD = {"backedge_limit": int(LIMIT)} if LIMIT else {}
JOBS = int(os.environ.get("FF12_VU1_JOBS", "8"))
TRAP = struct.pack("<II", 0x8000033C, 0x100002FF)  # NOP / NOP with the D bit: micro_gen refuses it at its pc
M64 = (1 << 64) - 1
MAX_ROUNDS = 32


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
    """src as ff12_vu1_<id>.c (+ _p<k>.c parts when it is large); the parts it no longer has are removed"""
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
        return [out]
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
    files = [out]
    for k, part in enumerate(bins):
        files.append(os.path.join(patch, "%s_p%d.c" % (sym, k)))
        with Changed(files[-1]) as f:
            f.write(head)
            for fn in part:
                fn = fn.replace("static int ", "int ", 1)
                decls.append(fn[:fn.index(")") + 1] + ";\n")
                f.write(fn)
    with Changed(out) as f:
        f.write(head)
        f.write("".join(sorted(decls)))
        f.write(src[disp:])
    return files


def fnv(b):
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & M64
    return h


def hash64w(b):
    """src/ff12_vif1.c hash64w: FNV-1a over little-endian 64-bit words with a fold (then any tail bytes)"""
    h = 0xCBF29CE484222325
    n = len(b) & ~7
    for (v,) in struct.iter_unpack("<Q", b[:n]):
        h = ((h ^ v) * 0x100000001B3) & M64
        h ^= h >> 29
    for x in b[n:]:
        h = ((h ^ x) * 0x100000001B3) & M64
    return h


# ------------------------------------------------------------------------------------------------ the ELF's MPG packets
def elf_packets(path, names=None):
    """[(addr, bytes)] of every VIF MPG packet (cmd 0x4A / 0xCA in a word, 8-aligned data, NUM pairs at ADDR) in the
    ELF's sections that looks like VU code or is listed in .DVP.ovlytab (as work/vu1static/scan_mpg.py); names (a
    dict) gets each listed packet's overlay name"""
    d = open(path, "rb").read()
    shoff, = struct.unpack_from("<I", d, 0x20)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x2E)
    hdr = [struct.unpack_from("<10I", d, shoff + i * shentsize) for i in range(shnum)]
    so = hdr[shstrndx][4]
    secs = []
    for h in hdr:
        secs.append(dict(name=d[so + h[0]:d.index(b"\0", so + h[0])].decode(), type=h[1], addr=h[3], off=h[4],
                         size=h[5]))
    listed = {}
    tab = next((s for s in secs if s["name"] == ".DVP.ovlytab"), None)
    strt = next((s for s in secs if s["name"] == ".DVP.ovlystrtab"), None)
    if tab:
        for k in range(0, tab["size"], 12):
            n, lma = struct.unpack_from("<2I", d, tab["off"] + k)
            o = strt["off"] + n if strt else -1
            listed[lma] = d[o:d.index(b"\0", o)].decode() if strt else ""

    def looks_like_vu(b):
        n = len(b) // 8
        ws = struct.unpack("<%dI" % (2 * n), b)
        nop = sum(1 for k in range(n) if ws[2 * k + 1] == 0x2FF) + sum(1 for k in range(n) if ws[2 * k] == 0x8000033C)
        ebit = sum(1 for k in range(n) if ws[2 * k + 1] & 0x40000000)
        resv = sum(1 for k in range(n) if (ws[2 * k + 1] >> 25) & 3)
        zero = sum(1 for k in range(n) if ws[2 * k] == 0 and ws[2 * k + 1] == 0)
        if zero > n // 2 or resv > n // 8:
            return False
        return nop >= max(1, n // 16) or ebit > 0

    out = {}
    for s in secs:
        if s["type"] == 8 or s["size"] == 0 or not s["name"] or s["name"].startswith((".DVP.", ".mdebug")):
            continue
        sd = d[s["off"]:s["off"] + s["size"]]
        for i in range(0, len(sd) - 3, 4):
            w, = struct.unpack_from("<I", sd, i)
            if (w >> 24) & 0x7F != 0x4A or (s["addr"] + i + 4) % 8:
                continue
            num = (w >> 16) & 0xFF or 256
            addr = w & 0xFFFF
            b = sd[i + 4:i + 4 + num * 8]
            if addr + num > 2048 or len(b) < num * 8:
                continue
            if s["addr"] + i + 4 not in listed and not looks_like_vu(b):
                continue
            out[(addr * 8, b)] = 1
            if names is not None and s["addr"] + i + 4 in listed:
                names.setdefault((addr * 8, b), listed[s["addr"] + i + 4])
    return list(out)


# ------------------------------------------------------------------------------------------------ minimal piece sets
def piece_key(p):
    return "%04x:%04x:%016x" % (p[0], len(p[1]), hash64w(p[1]))


def image_of(pieces):
    m = bytearray(TRAP * 2048)
    for a, b in pieces:
        m[a:a + len(b)] = b
    return bytes(m)


def trial(args):
    """translate one entry on an image of these pieces: ("ok",) / ("at", byte address of a trap reached) /
    ("err", why)"""
    entry, pieces = args
    try:
        G.translate(image_of(pieces), [entry // 8], "P", MODE, vu=1, timing="auto", **GUARD)
        return ("ok",)
    except G.Unsupported as ex:
        m = re.match(r"(0x[0-9a-f]+): D/T bit", str(ex))
        if m:
            x = int(m.group(1), 0) * 8
            if not any(a <= x < a + len(b) for a, b in pieces):
                return ("at", x)
        m = re.match(r"0x[0-9a-f]+: (?:JR|JALR) through vi(\d+) with no known value", str(ex))
        if m:                                       # its targets come from links / constants in other pieces
            return ("jr", int(m.group(1)))
        return ("err", str(ex))


def sets_vi(piece, vi):
    """does this piece hold a BAL / JALR linking into vi, or an IADDIU / IADDI vi, vi00 (micro_gen's JR targets)"""
    a, b = piece
    for k in range(len(b) // 8):
        lo, up = struct.unpack_from("<II", b, k * 8)
        if up & 0x80000000:                         # I bit: the lower word is a float
            continue
        op = lo >> 25
        it, is_ = (lo >> 16) & 0x1F, (lo >> 11) & 0x1F
        if op in (0x21,) and it == vi:              # BAL
            return True
        if op == 0x25 and it == vi:                 # JALR
            return True
        if op == 0x08 and it == vi and is_ == 0:    # IADDIU
            return True
        if op == 0x40 and (lo & 0x3F) == 0x32 and it == vi and is_ == 0:   # IADDI
            return True
    return False


def full_trial(args):
    entry, img = args
    try:
        G.translate(img, [entry // 8], "P", MODE, vu=1, timing="auto", **GUARD)
        return ("ok",)
    except G.Unsupported as ex:
        return ("err", str(ex))


def leftover_run(img, x, need, packets):
    """the longest run around x of an ELF packet's 8-byte slots still intact in img at its MPG address (outside
    the pieces already needed)"""
    used = bytearray(2048)
    for a, b in need:
        used[a // 8:(a + len(b)) // 8] = b"\1" * (len(b) // 8)
    best = None
    for a, b in packets:
        if not (a <= x < a + len(b)) or img[x:x + 8] != b[x - a:x - a + 8]:
            continue
        lo = x
        while lo > a and not used[lo // 8 - 1] and img[lo - 8:lo] == b[lo - 8 - a:lo - a]:
            lo -= 8
        hi = x + 8
        while hi < a + len(b) and not used[hi // 8] and img[hi:hi + 8] == b[hi - a:hi - a + 8]:
            hi += 8
        if best is None or hi - lo > best[1] - best[0]:
            best = (lo, hi)
    return (best[0], img[best[0]:best[1]]) if best and not used[x // 8] else None


def minimal_sets(tasks, packets, pool, log):
    """tasks: [(image hash, entry, image bytes, pieces)] -> {(hash, entry): ("ok", [pieces]) / ("full",) /
    ("refused", why)}"""
    memo = {}
    state = {}
    for h, e, img, pcs in tasks:
        hold = [p for p in pcs if p[0] <= e < p[0] + len(p[1])]
        state[(h, e)] = hold[:1]                  # pcs: in order of preference
    by = {(h, e): (img, pcs) for h, e, img, pcs in tasks}
    res = {}
    for rnd in range(MAX_ROUNDS):
        live = [t for t in state if t not in res]
        if not live:
            break
        todo = {}
        for t in live:
            k = (t[1], tuple(sorted(piece_key(p) for p in state[t])))
            if k not in memo and k not in todo:
                todo[k] = (t[1], state[t])
        keys = list(todo)
        for k, r in zip(keys, pool.map(trial, [todo[k] for k in keys], chunksize=1)):
            memo[k] = r
        log("  round %d: %d open, %d new trials" % (rnd, len(live), len(keys)))
        for t in live:
            need = state[t]
            r = memo[(t[1], tuple(sorted(piece_key(p) for p in need)))]
            if r[0] == "ok":
                res[t] = ("ok", need)
            elif r[0] == "err":
                res[t] = ("full", r[1])
            elif r[0] == "jr":
                img, pcs = by[t]
                add = 0
                for p in pcs:
                    if p not in need and sets_vi(p, r[1]) and \
                            not any(q[0] < p[0] + len(p[1]) and p[0] < q[0] + len(q[1]) for q in need):
                        need.append(p)
                        add += 1
                if add:
                    pass
                else:
                    res[t] = ("full", "JR through vi%02d: no piece sets it" % r[1])
            else:
                img, pcs = by[t]
                x = r[1]
                hold = [p for p in pcs if p[0] <= x < p[0] + len(p[1]) and p not in need
                        and not any(q[0] < p[0] + len(p[1]) and p[0] < q[0] + len(q[1]) for q in need)]
                if hold:
                    need.append(hold[0])
                    continue
                run = leftover_run(img, x, need, packets)
                if run:
                    need.append(run)
                else:
                    res[t] = ("full", "reaches 0x%x outside every piece" % x)
    for t in state:
        res.setdefault(t, ("full", "no convergence"))
    full = [t for t in res if res[t][0] == "full"]
    for t, r in zip(full, pool.map(full_trial, [(t[1], by[t][0]) for t in full], chunksize=1)):
        res[t] = ("ok", [(0, by[t][0])], res[t][1]) if r[0] == "ok" else ("refused", r[1])
    return res


def unit_trans(args):
    sym, pieces, entries = args
    try:
        src, stats = G.translate(image_of(pieces), [e // 8 for e in entries], sym, MODE, vu=1, timing="auto", **GUARD)
        return sym, src, stats, None
    except G.Unsupported as ex:
        return sym, None, None, str(ex)


def check_pair(args):
    """FF12_VU1_CHECK: an entry's translation from its pieces against the one from the whole captured image: the same
    functions (entry + JR targets) with the same bodies"""
    h, entry, pieces, img = args
    try:
        a = fns_by_name(G.translate(img, [entry // 8], "P", MODE, vu=1, timing="auto", **GUARD)[0], "P")
        b = fns_by_name(G.translate(image_of(pieces), [entry // 8], "P", MODE, vu=1, timing="auto", **GUARD)[0], "P")
    except G.Unsupported as ex:
        return h, entry, "refused: %s" % ex
    lost = sorted(k for k in a if k not in b)
    extra = sorted(k for k in b if k not in a)
    diff = sorted(k for k in a if k in b and a[k] != b[k])
    if not lost and not extra and not diff:
        return h, entry, "same"
    # micro_gen takes the JR / JALR registers and their possible targets from the whole image: with those of the
    # pieces only, is the whole image's translation the pieces' one (the difference is then only JR targets and
    # constant tracking contributed by leftovers no reached code jumps through)?
    init = G.Expander.__init__
    mprog = G.decode_program(image_of(pieces))

    def patched(self, prog, vu=0, dyn=False):
        init(self, mprog, vu, dyn)
        self.p = prog
    G.Expander.__init__ = patched
    try:
        c = fns_by_name(G.translate(img, [entry // 8], "P", MODE, vu=1, timing="auto", **GUARD)[0], "P")
    finally:
        G.Expander.__init__ = init
    jr = "same but for leftovers' JR analysis" if c == b else "DIFFERENT"
    return h, entry, "%s: lost %s extra %s diff %s" % (jr, lost[:6], extra[:6], diff[:6])


def fns_by_name(src, sym):
    st = [(m.start(), m.group(1)) for m in re.finditer(r"^static int %s_e([0-9a-f]+)\(R5900Ctx \*c\)\n" % sym, src, re.M)]
    end = src.find("\nint %s(R5900Ctx *c, uint32_t addr)\n" % sym)
    out = {}
    for (a, k), (b, _) in zip(st, st[1:] + [(end, None)]):
        ids = {}
        out[k] = re.sub(r"N(\d+)", lambda m: "N%d" % ids.setdefault(m.group(1), len(ids)), src[a:b])
    return out


def fn_bodies(src, sym):
    """entry / JR-target functions of a unit, labels renumbered (for the duplicate statistics)"""
    st = [m.start() for m in re.finditer(r"^static int %s_e[0-9a-f]+\(R5900Ctx \*c\)\n" % sym, src, re.M)]
    end = src.find("\nint %s(R5900Ctx *c, uint32_t addr)\n" % sym)
    out = []
    for a, b in zip(st, st[1:] + [end]):
        ids = {}
        t = re.sub(r"N(\d+)", lambda m: "N%d" % ids.setdefault(m.group(1), len(ids)), src[a:b])
        out.append(t.replace(sym, "SYM"))
    return out


# ------------------------------------------------------------------------------------------------ main
def read_store(store, captures, static):
    entries = collections.defaultdict(set)
    uploads = {}
    ef = os.path.join(store, "entries.txt")
    uf = os.path.join(store, "uploads.txt")
    for path in [ef] + [os.path.join(c, "vu1_entries.txt") for c in captures]:
        if os.path.exists(path):
            for line in open(path):
                p = line.split()
                if len(p) == 2:
                    entries[p[0]].add(int(p[1], 0))
    for path in [uf] + [os.path.join(c, "vu1_uploads.txt") for c in captures]:
        if os.path.exists(path):
            for line in open(path):
                p = line.split()
                if p:
                    uploads[p[0]] = sorted((int(a, 16), int(n, 16)) for a, n in (x.split(":") for x in p[1:]))
    for c in captures:
        for img in glob.glob(os.path.join(c, "vu1img_*.bin")):
            dst = os.path.join(store, os.path.basename(img))
            if not os.path.exists(dst):
                shutil.copy(img, dst)
    with open(ef, "w") as f:
        for h in sorted(entries):
            for e in sorted(entries[h]):
                f.write("%s 0x%x\n" % (h, e))
    with open(uf, "w") as f:
        for h in sorted(uploads):
            f.write("%s %s\n" % (h, " ".join("%x:%x" % u for u in uploads[h])))
    st = collections.defaultdict(set)              # statically enumerated images (not merged into the store)
    if static:
        for line in open(os.path.join(static, "vu1_entries.txt")):
            p = line.split()
            if len(p) == 2:
                st[p[0]].add(int(p[1], 0))
    return entries, uploads, st


def main(work, captures):
    log = lambda s: print(s, flush=True)
    store = os.path.join(work, "vu1")
    out = os.environ.get("FF12_VU1_OUT") or os.path.join(work, "patch")
    static = os.environ.get("FF12_VU1_STATIC", os.path.join(store, "static"))
    if not os.path.exists(os.path.join(static, "vu1_entries.txt")):
        static = None
    os.makedirs(store, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    entries, uploads, st_entries = read_store(store, captures, static)
    elf = os.environ.get("FF12_VU1_ELF")
    if not elf:
        from ps2rc import pack as P
        pk = P.load(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        elf = os.path.join(pk.disc(), pk.get("id.boot_elf"))
    packets = elf_packets(elf)
    log("%s: %d MPG packets" % (elf, len(packets)))
    tasks, failed = [], []
    origin, cap_imgs = {}, {}
    for src_name, ents, folder in (("capture", entries, store), ("static", st_entries, static)):
        for h in sorted(ents):
            path = os.path.join(folder, "vu1img_%s.bin" % h)
            if not os.path.exists(path):
                failed.append((h, "image missing"))
                continue
            img = open(path, "rb").read()
            if "%016x" % fnv(img) != h or len(img) != 16384:
                failed.append((h, "image hash differs"))
                continue
            # the pieces, in order of preference: the capture's live uploads, then the ELF packets whole at their
            # address (all an older capture has), the larger first
            pcs = sorted(((a, img[a:a + n]) for a, n in uploads.get(h, ()) if n and a + n <= 16384),
                         key=lambda p: (-len(p[1]), p[0]))
            pcs += sorted((p for p in packets if img[p[0]:p[0] + len(p[1])] == p[1] and p not in pcs),
                          key=lambda p: (-len(p[1]), piece_key(p)))
            for e in sorted(ents[h]):
                if (h, e) not in origin:
                    tasks.append((h, e, img, pcs))
                    origin[(h, e)] = src_name
                    if src_name == "capture":
                        cap_imgs[h] = img
    log("%d images, %d (image, entry) pairs" % (len({t[0] for t in tasks}), len(tasks)))
    with mp.Pool(JOBS) as pool:
        res = minimal_sets(tasks, packets, pool, log)
        if os.environ.get("FF12_VU1_CHECK"):
            imgs = {t[0]: t[2] for t in tasks}
            chk = [(h, e, r[1], imgs[h]) for (h, e), r in sorted(res.items()) if r[0] == "ok" and len(r) == 2]
            cnt = collections.Counter()
            for h, e, st in pool.imap_unordered(check_pair, chk, chunksize=1):
                cnt[st.split(":")[0]] += 1
                if st != "same":
                    log("  CHECK %s 0x%x: %s" % (h, e, st))
            log("check: %s" % dict(cnt))
        units = {}                                  # piece-set key -> {pieces, entries, sources}
        nfull = 0
        for (h, e), r in sorted(res.items()):
            if r[0] == "refused":
                failed.append((h, "entry 0x%x: %s" % (e, r[1])))
                continue
            pieces = sorted(r[1])
            nfull += len(r) > 2
            key = tuple(piece_key(p) for p in pieces)
            u = units.setdefault(key, dict(pieces=pieces, entries=set(), images=set(), static=True, why=None))
            u["entries"].add(e)
            u["images"].add(h)
            u["static"] &= origin[(h, e)] == "static"
            if len(r) > 2:
                u["why"] = r[2]
        for key, u in units.items():
            u["sym"] = "ff12_vu1_%016x" % fnv("|".join(key).encode())
        jobs = [(u["sym"], u["pieces"], sorted(u["entries"])) for u in units.values()]
        jobs.sort(key=lambda j: -sum(len(b) for _, b in j[1]) * len(j[2]))
        done = {}
        for sym, src, stats, err in pool.imap_unordered(unit_trans, jobs, chunksize=1):
            done[sym] = (src, stats, err)
    table, written, bodies, total = [], set(), collections.Counter(), 0
    for key, u in sorted(units.items(), key=lambda kv: kv[1]["sym"]):
        src, stats, err = done[u["sym"]]
        if err:
            failed.append((u["sym"], "unit refused: %s" % err))
            continue
        files = write_units(out, u["sym"], src)
        written.update(os.path.basename(f) for f in files)
        total += len(src)
        for b in fn_bodies(src, u["sym"]):
            bodies[b] += 1
        # every case of the unit's dispatcher is an address it runs: the entries and the JR targets micro_gen
        # translated as functions of their own (an MSCAL / MSCNT may start there, as with the per-image dispatcher)
        u["cases"] = sorted(int(c, 16) * 8 for c in re.findall(r"^        case 0x([0-9a-f]+): r = %s_e" % u["sym"], src, re.M))
        table.append((key, u))
        log("%s: entries %s, %d piece(s) %s, %d image(s)%s%s, %d bytes of C" % (
            u["sym"], ",".join("0x%x" % e for e in sorted(u["entries"])), len(u["pieces"]),
            " ".join("%x+%x" % (a, len(b)) for a, b in u["pieces"]), len(u["images"]),
            " STATIC" if u["static"] else "", " [leftover/full: %s]" % u["why"] if u["why"] else "", len(src)))
    for old in glob.glob(os.path.join(out, "ff12_vu1_*.c")):
        if re.match(r"ff12_vu1_[0-9a-f]{16}(_p\d+)?\.c$", os.path.basename(old)) and os.path.basename(old) not in written:
            os.remove(old)
    reqs = {}
    for key, u in table:
        for k in key:
            reqs.setdefault(k, len(reqs))
    with Changed(os.path.join(out, "ff12_vu1.c")) as f:
        f.write("/* ff12_vu1.c - GENERATED by tools/ff12_vu1_build.py: the translated VU1 micro programs, keyed by the\n"
                " * uploads they need. Made from the user's disc: do not distribute. */\n#include \"r5900_rt.h\"\n\n")
        for _, u in table:
            f.write("int %s(R5900Ctx *c, uint32_t addr);\n" % u["sym"])
        f.write("\ntypedef struct { uint16_t addr, size; uint64_t hash; } Ff12Vu1Req;\n")
        f.write("const Ff12Vu1Req ff12_vu1_reqs[] = {\n")
        for k in sorted(reqs, key=reqs.get):
            a, n, h = k.split(":")
            f.write("    {0x%s, 0x%s, 0x%sull},\n" % (a, n, h))
        f.write("    {0, 0, 0}\n};\nconst uint16_t ff12_vu1_unit_reqs[] = {\n")
        first = []
        flat = []
        for key, _ in table:
            first.append(len(flat))
            flat += [reqs[k] for k in key]
        for i in range(0, len(flat), 16):
            f.write("    %s,\n" % ", ".join(str(x) for x in flat[i:i + 16]))
        f.write("    0\n};\n")
        f.write("typedef struct { int (*run)(R5900Ctx *c, uint32_t addr); uint64_t id; uint16_t req0, nreq; } Ff12Vu1Unit;\n")
        f.write("const Ff12Vu1Unit ff12_vu1_units[] = {\n")
        for (key, u), r0 in zip(table, first):
            f.write("    {%s, 0x%sull, %d, %d},\n" % (u["sym"], u["sym"][9:], r0, len(key)))
        f.write("    {0, 0, 0, 0}\n};\n")
        idx = []
        for i, (key, u) in enumerate(table):
            spec = sum(len(b) for _, b in u["pieces"])
            for e in u["cases"]:
                idx.append((e, e not in u["entries"], -spec, i))   # a true entry first, then the most specific
        idx.sort()
        f.write("typedef struct { uint16_t entry, unit; } Ff12Vu1Ent;\n")
        f.write("const Ff12Vu1Ent ff12_vu1_ents[] = {\n")
        for e, _, _, i in idx:
            f.write("    {0x%x, %d},\n" % (e, i))
        f.write("    {0xFFFF, 0xFFFF}\n};\nconst unsigned ff12_vu1_nents = %d, ff12_vu1_nreqs = %d;\n" % (len(idx), len(reqs)))
        # the per-image table of the runtime before this keying (src/ff12_vif1.c up to 3cc6404: ff12_vu1_progs, by the
        # FNV-1a 64 of all of micro memory), so a branch made before it and built against this work/patch still runs
        # the captured images translated instead of skipping them: per captured image, each indexed address goes to
        # the first unit (index order) whose pieces that image holds
        compat = []
        for h, img in sorted(cap_imgs.items()):
            cases, ok = {}, {}
            for e, _, _, i in idx:
                if e in cases:
                    continue
                if i not in ok:
                    ok[i] = all(img[a:a + len(b)] == b for a, b in table[i][1]["pieces"])
                if ok[i]:
                    cases[e] = table[i][1]["sym"]
            if cases:
                compat.append(h)
                f.write("\nstatic int ff12_vu1_img_%s(R5900Ctx *c, uint32_t addr)\n{\n    switch (addr) {\n" % h)
                for e in sorted(cases):
                    f.write("    case 0x%x: return %s(c, addr);\n" % (e, cases[e]))
                f.write("    default: return 1;\n    }\n}\n")
        f.write("\ntypedef struct { uint64_t hash; int (*run)(R5900Ctx *c, uint32_t addr); } Ff12Vu1Prog;\n"
                "const Ff12Vu1Prog ff12_vu1_progs[] = {\n")
        for h in compat:
            f.write("    {0x%sull, ff12_vu1_img_%s},\n" % (h, h))
        f.write("    {0, 0}\n};\n")
    json.dump([dict(sym=u["sym"], entries=sorted(u["entries"]), pieces=[[a, len(b), "%016x" % hash64w(b)]
                                                                         for a, b in u["pieces"]],
                    images=sorted(u["images"]), static=u["static"], why=u["why"]) for _, u in table],
              open(os.path.join(store, "units.json"), "w"), indent=0)
    nimg = len({h for _, u in table for h in u["images"]})
    log("%d units (%d of them static only) from %d images, %d entries; %d bytes of C (%d distinct function bodies of "
        "%d, %d bytes duplicated); %d requirement(s); %d unit(s) keyed by leftovers / the whole image; %d refused" % (
            len(table), sum(1 for _, u in table if u["static"]), nimg, len(idx), total, len(bodies),
            sum(bodies.values()), sum(len(b) * (n - 1) for b, n in bodies.items()), len(reqs),
            sum(1 for _, u in table if u["why"]), len(failed)))
    for h, why in failed:
        print("  %s: %s" % (h, why))
    return 1 if [f for f in failed if not f[1].startswith("entry")] else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
