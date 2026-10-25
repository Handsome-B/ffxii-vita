"""Static VU1 programs keyed by the game's UPLOAD UNITS (run in WSL / Linux with PS2RC on PYTHONPATH): a sharper
tools/ff12_vu1_static.py. All of FF12's VU1 code is in the boot ELF (a raw scan of the whole disc finds VU code and
VIF MPG packets only in the ELF's sectors, and every captured image is made of ELF packets at their MPG address).
What a run captures and the static enumeration misses are COMBINATIONS: a base program at 0x0, one of several
modules at 0x800 (each uploaded alone) and one of several programs at 0x1400 (uploaded as a set), resident at once.

Upload units: the MPG packets one DMA REF tag of .vutext transfers (its VIF stream decoded: base + its later chunks,
which may carry another DVP program's name - why ff12_vu1_static.py's per-program grouping mixes up chunks);
the packets no tag transfers: one unit per DVP program when its chunks tile, else one per packet.
Per (unit, entry candidate - ff12_vu1_static.candidates): micro_gen translates an image of the units placed so far
(trap pairs elsewhere); a trap at X branches over every unit covering X that overlaps nothing placed, a JR through
a VI with no known value over the units that set it. Whole units only, so no half uploads.
Kept: entries with exactly one leaf, and entries at a unit's first instruction at load address 0 (a program start:
the base programs whose modules vary) with at most FF12_VU1_UPLOAD_VARIANTS (64) leaves; module / family entries
with many leaves are internal (called from the base) and dropped. Written in the capture format:

  python3 ff12_vu1_uploads.py OUT_DIR      (FF12_VU1_UPLOAD_LEAVES: leaves per entry at most, default 128)
  then ff12_vu1_build.py with FF12_VU1_STATIC pointing at a folder holding these and WORK/vu1/static's images and
  vu1_entries.txt (or merge them into WORK/vu1/static).
Made from the user's disc: stays in the work directory.
"""
import collections
import json
import multiprocessing as mp
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ff12_vu1_build as B                        # noqa: E402
import ff12_vu1_static as S                       # noqa: E402

MAXL = int(os.environ.get("FF12_VU1_UPLOAD_LEAVES", "128"))   # leaves per entry at most
VARIANTS = int(os.environ.get("FF12_VU1_UPLOAD_VARIANTS", "64"))
PK, UNITS = [], []


def sections(d):
    shoff, = struct.unpack_from("<I", d, 0x20)
    _, shnum, shs = struct.unpack_from("<HHH", d, 0x2E)
    hdr = [struct.unpack_from("<10I", d, shoff + i * 40) for i in range(shnum)]
    so = hdr[shs][4]
    return [(d[so + h[0]:d.index(b"\0", so + h[0])].decode(), h[3], h[4], h[5], h[1]) for h in hdr]


def vif_mpgs(b):
    """the MPG packets [(addr, bytes)] of a VIF1 stream (stops at a code it does not know)"""
    i, out = 0, []
    while i + 4 <= len(b):
        w, = struct.unpack_from("<I", b, i)
        cmd, num, imm = (w >> 24) & 0x7F, (w >> 16) & 0xFF, w & 0xFFFF
        i += 4
        if cmd in (0, 1, 2, 3, 4, 5, 6, 7, 0x10, 0x11, 0x13, 0x14, 0x15, 0x17):
            continue
        if cmd == 0x20:
            i += 4
        elif cmd in (0x30, 0x31):
            i += 16
        elif cmd == 0x4A:
            n = (num or 256) * 8
            out.append(((imm & 0x7FF) * 8, b[i:i + n]))
            i += n
        elif cmd in (0x50, 0x51):
            i += (imm or 65536) * 16
        elif cmd & 0x60 == 0x60:
            vn, vl = (cmd >> 2) & 3, cmd & 3
            i += ((32 >> vl) * (vn + 1) * (num or 256) + 31) // 32 * 4
        else:
            break
    return out


def upload_units(elf):
    d = open(elf, "rb").read()
    idx = {p: k for k, p in enumerate(PK)}
    vt = next(s for s in sections(d) if s[0] == ".vutext")
    units = set()
    for k in range(0, vt[3] - 15, 16):
        w0, w1 = struct.unpack_from("<II", d, vt[2] + k)
        qwc = w0 & 0xFFFF
        if (w0 >> 28) & 7 not in (0, 3, 4) or not qwc or w1 & 15 or not (vt[1] <= w1 and w1 + qwc * 16 <= vt[1] + vt[3]):
            continue
        o = vt[2] + w1 - vt[1]
        m = [idx.get(p) for p in vif_mpgs(d[o:o + qwc * 16])]
        if m and None not in m:
            units.add(tuple(m))
    used = {x for u in units for x in u}
    prog = collections.defaultdict(list)
    for k in range(len(PK)):
        if k not in used:
            prog[S.group(PK[k]) or k].append(k)
    for ks in prog.values():
        ks.sort(key=lambda k: PK[k][0])
        if all(PK[a][0] + len(PK[a][1]) <= PK[b][0] for a, b in zip(ks, ks[1:])):
            units.add(tuple(ks))
        else:
            units.update((k,) for k in ks)
    return sorted(units)


def init(elf):
    global PK, UNITS
    S.init(elf)
    PK = S.PK
    UNITS = upload_units(elf)


def span(u):
    return [(PK[k][0], PK[k][0] + len(PK[k][1])) for k in u]


def overlaps(u, placed):
    return any(a < d and c < b for a, b in span(u) for q in placed for c, d in span(UNITS[q]))


def expand(args):
    """(unit index, entry) -> (unit, entry, [placed unit index sets], [refusals], branches left)"""
    ui, e = args
    todo, leaves, seen, refused = [[ui]], [], set(), []
    while todo and len(leaves) < MAXL:
        placed = todo.pop()
        key = tuple(sorted(placed))
        if key in seen:
            continue
        seen.add(key)
        r = B.trial((e, [PK[k] for q in placed for k in UNITS[q]]))
        if r[0] == "ok":
            leaves.append(key)
            continue
        if r[0] == "err":
            refused.append(r[1][:60])
            continue
        if r[0] == "jr":
            alts = [q for q, u in enumerate(UNITS) if q not in placed and not overlaps(u, placed)
                    and any(B.sets_vi(PK[k], r[1]) for k in u)]
        else:
            alts = [q for q, u in enumerate(UNITS) if q not in placed and not overlaps(u, placed)
                    and any(a <= r[1] < b for a, b in span(u))]
        if not alts:
            refused.append("JR through vi%02d: no unit sets it" % r[1] if r[0] == "jr" else "nothing covers 0x%x" % r[1])
        todo.extend(placed + [q] for q in reversed(alts))
    return ui, e, leaves, refused, len(todo)


def main(out):
    elf = os.environ.get("FF12_VU1_ELF")
    if not elf:
        from ps2rc import pack as P
        pk = P.load(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        elf = os.path.join(pk.disc(), pk.get("id.boot_elf"))
    init(elf)
    tasks = set()
    for ui, u in enumerate(UNITS):
        for j, k in enumerate(u):
            first = j == 0 or PK[u[j - 1]][0] + len(PK[u[j - 1]][1]) != PK[k][0]
            for e in S.candidates(PK[k][0], PK[k][1], first and not (len(u) == 1 and S.continuation(PK[k]))):
                tasks.add((ui, e))
    tasks = sorted(tasks)
    print("%d packets, %d upload units, %d (unit, entry) candidates" % (len(PK), len(UNITS), len(tasks)), flush=True)
    os.makedirs(out, exist_ok=True)
    images, per, stats, refusals = collections.defaultdict(set), [], collections.Counter(), collections.Counter()
    with mp.Pool(int(os.environ.get("FF12_VU1_JOBS", "8")), initializer=init, initargs=(elf,)) as pool:
        for ui, e, leaves, refused, left in pool.imap_unordered(expand, tasks, chunksize=1):
            u = UNITS[ui]
            start = PK[u[0]][0] == 0 and e == 0
            keep = len(leaves) == 1 or (start and 1 < len(leaves) <= VARIANTS and not left)
            per.append(dict(unit=[NAME(k) for k in u], entry=e, leaves=len(leaves), truncated=left > 0, kept=keep))
            stats["kept" if keep else "no leaf" if not leaves else "dropped (many leaves)"] += 1
            for w in refused:
                refusals["nothing covers" if "nothing covers" in w else w.split(": ", 1)[-1][:48]] += 1
            if keep:
                for lf in leaves:
                    images[lf].add(e)
    with open(os.path.join(out, "vu1_entries.txt"), "w") as f:
        for placed in sorted(images):
            img = bytearray(16384)
            for q in placed:
                for k in UNITS[q]:
                    a, b = PK[k]
                    img[a:a + len(b)] = b
            h = "%016x" % B.fnv(img)
            open(os.path.join(out, "vu1img_%s.bin" % h), "wb").write(img)
            for e in sorted(images[placed]):
                f.write("%s 0x%x\n" % (h, e))
    stats["images"] = len(images)
    json.dump(dict(stats=stats, refusals=refusals.most_common(30), units=[[NAME(k) for k in u] for u in UNITS],
                   entries=sorted(per, key=lambda r: (r["unit"], r["entry"]))),
              open(os.path.join(out, "uploads.json"), "w"), indent=1)
    print(dict(stats))
    print("refusals:", refusals.most_common(10))


def NAME(k):
    return S.NAMES.get(PK[k], "%x+%x" % (PK[k][0], len(PK[k][1])))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
