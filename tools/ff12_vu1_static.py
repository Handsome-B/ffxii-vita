"""Static VU1 candidates for tools/ff12_vu1_build.py (run in WSL / Linux with PS2RC on PYTHONPATH): FF12's VU1 code all
comes from the boot ELF's DVP overlays (MPG packets), so the programs a run has not captured yet can be translated
ahead, keyed the same way (entry + the uploads it needs).

  python3 ff12_vu1_static.py WORK/vu1/static
  then ff12_vu1_build.py WORK [CAPTURE_DIR ...] translates them with the captures (WORK/vu1/static is its default
  FF12_VU1_STATIC; delete the folder to build without them)

Per ELF packet and per entry candidate in it (its first instruction, unless the previous chunk of its DVP program runs
into it; after each E-bit and its delay slot, the next instruction and the first one that is not NOP / NOP -
programs are padded), each entry on its own: micro_gen
translates an image holding the packets placed so far (a trap pair everywhere else); a trap reached at X places a
packet covering X - a packet of a DVP program already placed if one covers X (the program's next chunk), else one
starting at X, else every packet covering X (a branch each: e.g. the shading modules at 0x800); a JR / JALR through a
VI with no known value places the packets of the programs already placed that load or link that VI (the entries of a
multi-entry program that return into each other). Leaves (the entry translates) are written in the capture format:
OUT_DIR/vu1img_<fnv>.bin (the placed packets, zeros elsewhere) + vu1_entries.txt, and OUT_DIR/static.json (the
expansion's statistics). Made from the user's disc: stays in the work directory.
Environment: FF12_VU1_JOBS (8), FF12_VU1_STATIC_LEAVES (64) leaves at most per entry, FF12_VU1_STATIC_VARIANTS
(1) an entry with more leaves is left out - the size cut-off: 1 keeps the entries whose uploads are unambiguous (with
the captures of 2026-10: +55 units, +54 MB of C, Vita text +8.4 MB, VPK 14.7 -> 18.1 MB); 8 adds 10 entries for +47 MB of C; no
cut-off is thousands of leaves (the expansion branches over every packet covering a trap, 64 per entry at most here),
gigabytes of C - FF12_VU1_STATIC_ENTRIES "all" (default) or "start" (each packet's first instruction only).
"""
import collections
import json
import multiprocessing as mp
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ff12_vu1_build as B                        # noqa: E402

NOP = (0x8000033C, 0x000002FF)
MAX_LEAVES = int(os.environ.get("FF12_VU1_STATIC_LEAVES", "64"))
MAX_VARIANTS = int(os.environ.get("FF12_VU1_STATIC_VARIANTS", "1"))   # an entry with more leaves is left out
ENTRIES = os.environ.get("FF12_VU1_STATIC_ENTRIES", "all")
PK, NAMES = [], {}


def group(p):
    """the DVP program of a packet (overlay name .DVP.overlay..<vma>.<program>.<n>.<chunk>)"""
    n = NAMES.get(p, "")
    parts = n.split(".")
    return parts[-3] if len(parts) > 3 else None


def candidates(addr, raw, first=True):
    """entry candidates of a packet: its first instruction (a program's first chunk only: the later chunks of a DVP
    program continue it), after each E-bit and its delay slot the next instruction and the first one that is not
    NOP / NOP"""
    n = len(raw) // 8
    c = {addr} if first else set()
    if ENTRIES == "start":
        return c
    for k in range(n):
        lo, up = struct.unpack_from("<II", raw, k * 8)
        if up & 0x40000000 and k + 2 < n:
            c.add(addr + (k + 2) * 8)
            j = k + 2
            while j < n and struct.unpack_from("<II", raw, j * 8) == NOP:
                j += 1
            if j < n:
                c.add(addr + j * 8)
    return c


def continuation(p):
    """a DVP program's later chunk that its previous chunk runs into (contiguous, no E-bit at its end)"""
    n = NAMES.get(p, "").split(".")
    if len(n) < 4 or not n[-1].isdigit() or int(n[-1]) == 0:
        return False
    for q in PK:
        m = NAMES.get(q, "").split(".")
        if len(m) >= 4 and m[-3] == n[-3] and m[-1] == str(int(n[-1]) - 1) and q[0] + len(q[1]) == p[0]:
            tail = [struct.unpack_from("<I", q[1], len(q[1]) - 8 * k + 4)[0] for k in (1, 2) if len(q[1]) >= 8 * k]
            return not any(up & 0x40000000 for up in tail)
    return False


def overlaps(p, placed):
    return any(q[0] < p[0] + len(p[1]) and p[0] < q[0] + len(q[1]) for q in placed)


def expand(args):
    """(packet index, entry) -> (entry, [placed packet index sets], [refusals], truncated)"""
    pi, e = args
    todo = [[pi]]
    leaves, refused, seen = [], [], set()
    while todo and len(leaves) < MAX_LEAVES:
        placed = todo.pop()
        key = tuple(sorted(placed))
        if key in seen:
            continue
        seen.add(key)
        r = B.trial((e, [PK[k] for k in placed]))
        if r[0] == "ok":
            leaves.append(key)
            continue
        if r[0] == "err":
            refused.append(r[1])
            continue
        pl = [PK[k] for k in placed]
        groups = {group(PK[k]) for k in placed} - {None}
        if r[0] == "jr":
            add = []
            for k, p in enumerate(PK):
                if k not in placed and group(p) in groups and B.sets_vi(p, r[1]) and not overlaps(p, pl + [PK[j] for j in add]):
                    add.append(k)
            if add:
                todo.append(placed + add)
            else:
                refused.append("JR through vi%02d: no packet of the program sets it" % r[1])
            continue
        x = r[1]
        alts = [k for k, p in enumerate(PK) if p[0] <= x < p[0] + len(p[1]) and k not in placed and not overlaps(p, pl)]
        own = [k for k in alts if group(PK[k]) in groups]
        start = [k for k in alts if PK[k][0] == x]
        choice = own or start or alts
        if not choice:
            refused.append("nothing covers 0x%x" % x)
        for k in reversed(choice):
            todo.append(placed + [k])
    return pi, e, leaves, refused, len(todo)


def init(elf):
    global PK, NAMES
    NAMES = {}
    PK = B.elf_packets(elf, NAMES)


def main(out):
    elf = os.environ.get("FF12_VU1_ELF")
    if not elf:
        from ps2rc import pack as P
        pk = P.load(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        elf = os.path.join(pk.disc(), pk.get("id.boot_elf"))
    init(elf)
    tasks = sorted({(k, e) for k, p in enumerate(PK) for e in candidates(p[0], p[1], not continuation(p))})
    print("%d packets, %d (packet, entry) candidates" % (len(PK), len(tasks)), flush=True)
    os.makedirs(out, exist_ok=True)
    images = collections.defaultdict(set)
    stats = collections.Counter()
    refusals = collections.Counter()
    with mp.Pool(int(os.environ.get("FF12_VU1_JOBS", "8")), initializer=init, initargs=(elf,)) as pool:
        per = []
        for pi, e, leaves, refused, left in pool.imap_unordered(expand, tasks, chunksize=1):
            per.append(dict(packet=NAMES.get(PK[pi], "%x+%x" % (PK[pi][0], len(PK[pi][1]))), entry=e, leaves=len(leaves),
                            truncated=bool(left) or len(leaves) >= MAX_LEAVES))
            if len(leaves) > MAX_VARIANTS:
                stats["entries over FF12_VU1_STATIC_VARIANTS"] += 1
                continue
            stats["entries"] += 1
            stats["entries with a leaf"] += bool(leaves)
            stats["leaves"] += len(leaves)
            stats["truncated"] += bool(left) or len(leaves) >= MAX_LEAVES
            for w in refused:
                refusals[w.split(": ", 1)[-1][:48] if "nothing covers" not in w else "nothing covers"] += 1
            for lf in leaves:
                images[lf].add(e)
    with open(os.path.join(out, "vu1_entries.txt"), "w") as f:
        for placed in sorted(images):
            img = bytearray(16384)
            for k in placed:
                a, b = PK[k]
                img[a:a + len(b)] = b
            h = "%016x" % B.fnv(img)
            open(os.path.join(out, "vu1img_%s.bin" % h), "wb").write(img)
            for e in sorted(images[placed]):
                f.write("%s 0x%x\n" % (h, e))
    stats["images"] = len(images)
    json.dump(dict(stats=stats, refusals=refusals.most_common(30), entries=sorted(per, key=lambda r: (r["packet"], r["entry"]))), open(os.path.join(out, "static.json"), "w"),
              indent=1)
    print(dict(stats))
    print("refusals:", refusals.most_common(10))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
