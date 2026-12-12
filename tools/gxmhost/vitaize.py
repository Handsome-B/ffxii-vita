#!/usr/bin/env python3
"""vitaize.py HLEDIR: (gxmhost build only) the pack's copies in a host build dir made to take the Vita's side where the
GPU state depends on it: every HLE_VITA guard of the sceGxm back-end, ff12_gpu.c and ff12_defaults.h becomes
FF12_GXMHOST; in the other pack files only the switch defaults ("#ifdef HLE_VITA" + "int ff12_x = ..." + "#else")."""
import os, re, sys
d = sys.argv[1]
WHOLE = {"ff12_gpu_gxm.c", "ff12_gpu.c", "ff12_defaults.h"}
n = 0
FIXED = [("ff12_tf_p8ok = n == 2 && ok == 2;", "ff12_tf_p8ok = 1;   /* (gxmhost: the Vita's result, 'filtered after the palette') */")]
for f in sorted(os.listdir(d)):
    if not (f.startswith("ff12_") or f == "pack_main.c") or not f.endswith((".c", ".h")): continue
    p = os.path.join(d, f)
    s = open(p, errors="surrogateescape").read()
    if f in WHOLE:
        t = re.sub(r"\bHLE_VITA\b", "FF12_GXMHOST", s)
    else:
        t = re.sub(r"#ifdef HLE_VITA\n((?:static )?(?:int|unsigned|uint32_t) ff12_\w+ = [^\n]*\n)#else",
                   r"#ifdef FF12_GXMHOST\n\1#else", s)
    if f == "ff12_gpu_gxm.c":   # (self-tests that read pixels back: the null GPU has none; the device's results)
        for a, b in FIXED:
            if a not in t: print("vitaize: WARNING, not found:", a)
            t = t.replace(a, b)
    if t != s:
        open(p, "w", errors="surrogateescape").write(t); n += 1
print("vitaize: %d files" % n)
