#!/usr/bin/env python3
"""ff12_shader_keys.py: the first-start shader warm-up's key list (lists/shader_keys.txt; src/vita/ff12_gpu_gxm.c
shc_firststart) - made from run logs, and run logs checked against it.

  python3 ff12_shader_keys.py add LIST LOG...     the GS variant keys LOGs name ("GPU: shader variant <hex> ...",
                                                  Vita or gxmhost logs; debug-only bits 39 / 48 / 52 dropped) added
                                                  to LIST (kept sorted; its comment lines, "pt" and "ptn" kept)
  python3 ff12_shader_keys.py check LOG [--list LIST]
        a Vita run.log after the warm-up: its SHCWARM lines, and every program compiled at run time (in place or in
        the background, "GXM shc <hash> compiled" outside the warm-up) with the variant key it was for; exit 1 when a
        LISTED key compiled at run time (the warm-up missed it), 0 otherwise (keys not listed are reported: add them)

A key is a 64-bit set of GS state bits (texture format / wrap / palette, TFX / TCC, alpha test, blend, fog, ...) that
the back-end turns into shader source; it holds no program and nothing of the game's data.
"""
import os
import re
import sys

DBG = (1 << 39) | (1 << 48) | (1 << 52)
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "lists", "shader_keys.txt")


def read_list(path):
    head, other, keys = [], [], set()
    for line in open(path):
        t = line.strip()
        if t.startswith("v "):
            keys.add(int(t[2:], 16))
        elif t.startswith("#") or not t:
            head.append(line.rstrip("\n"))
        else:
            other.append(t)
    return head, other, keys


def log_keys(path):
    out = set()
    for m in re.finditer(rb"shader variant ([0-9a-f]{1,16}) (?:compiled|failed|ready|compiling)", open(path, "rb").read()):
        k = int(m.group(1), 16)
        if not k & DBG:
            out.add(k)
    return out


def add(lst, logs):
    head, other, keys = read_list(lst) if os.path.exists(lst) else ([], ["pt", "ptn"], set())
    n0 = len(keys)
    for f in logs:
        keys |= log_keys(f)
    with open(lst, "w") as o:
        for h in head:
            o.write(h + "\n")
        for t in other:
            o.write(t + "\n")
        for k in sorted(keys):
            o.write("v %x\n" % k)
    print("%s: %d keys (+%d)" % (lst, len(keys), len(keys) - n0))


def check(log, lst):
    _, _, keys = read_list(lst)
    lines = open(log, "rb").read().decode("latin-1").splitlines()
    warm_end = None
    for i, l in enumerate(lines):
        if "SHCWARM:" in l:
            print(l[l.index("SHCWARM:"):])
            if "SHCWARM: done" in l or "listed programs are cached" in l or "shaders.pak shipped" in l:
                warm_end = i
    if warm_end is None:
        print("no first-start warm-up line in %s (a build without it, or --shcwarm 0)" % log)
        warm_end = -1
    listed = unlisted = fixed = 0
    pend = {}                                           # background: key asked -> its compile reported later
    last_shc = None
    for l in lines[warm_end + 1:]:
        m = re.search(r"shader variant ([0-9a-f]+) compiling in the background", l)
        if m:
            pend[int(m.group(1), 16)] = 1
        m = re.search(r"GXM shc ([0-9a-f]{16}) compiled(.*)", l)
        if m and "(warm)" not in m.group(2):
            last_shc = m.group(1)
            if "background" in m.group(2):
                last_shc = None                         # (its key was named when it was sent: counted there)
            continue
        m = re.search(r"shader variant ([0-9a-f]+) (compiled|ready)", l)
        if m:
            k = int(m.group(1), 16)
            if last_shc is not None or (m.group(2) == "ready" and k in pend):
                if k in keys:
                    listed += 1
                    print("LISTED key compiled at run time: %x (%s)" % (k, l.strip()[:120]))
                else:
                    unlisted += 1
                    print("key not in the list compiled at run time: %x" % k)
            last_shc = None
            continue
        if last_shc is not None:
            fixed += 1
            print("program %s compiled at run time (not a variant: a fixed / lazy program)" % last_shc)
            last_shc = None
    print("run-time compiles after the warm-up: %d listed keys (should be 0), %d keys not listed, %d other programs"
          % (listed, unlisted, fixed))
    return 1 if listed else 0


def main():
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "add":
        add(a[1], a[2:])
        return 0
    if len(a) >= 2 and a[0] == "check":
        lst = DEFAULT
        if "--list" in a:
            k = a.index("--list")
            lst = a[k + 1]
            del a[k:k + 2]
        return check(a[1], lst)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
