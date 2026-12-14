#!/usr/bin/env python3
"""mk_non_abi.py --core CORE --pack PACK --work WORK: the functions the ABI-mode translation keeps exact.

1. The core's non-ABI detector (ps2rc.analysis.abi) over the boot program and its two ELF overlays
   -> WORK/abi/non_abi.json ({"exact": {"<unit>:<addr>": reasons}, "noted", "mod", "inputs"}).
2. Plus this pack's lists/v4_exact.txt (hooks that read ra / callee-saved registers as data: a call of an exempt
   function is a full boundary, so the pack's hooks see the whole register file)
   -> WORK/non_abi_v4.json (pack.toml [translate] non_abi).

The pack and the disc come from PS2RC's usual configuration (local.toml / PS2RC_LOCAL / PS2RC_WORK / PS2RC_DISC).
Both outputs hold addresses of the user's own program: game-derived, keep them in WORK, never publish them.
Needs pyelftools or this pack's tools/elfshim on PYTHONPATH (the recipe uses the shim)."""
import argparse
import json
import os
import re
import sys
import time


def detect(core, pack_dir):
    sys.path.insert(0, core)
    from ps2rc import pack as _pack
    from ps2rc.image import load_elf
    from ps2rc.analysis.functions import discover_functions
    from ps2rc.analysis.abi import Unit, analyse, reg_names
    from ps2rc.pipeline.translate import elf_overlays, elf_overlay_unit
    t0 = time.time()
    p = _pack.load(pack_dir)
    elf = os.path.join(p.disc(), p.get("id.boot_elf"))
    img = load_elf(elf).stripped()
    code = [tuple(p.get("memory.code"))]
    funcs = discover_functions(img, code, extra_seeds=[img.entry]).functions
    units = [Unit("main", img, funcs)]
    for eov in elf_overlays(p, elf):
        _o, oimg, ofs, _c = elf_overlay_unit(img, eov, code)
        units.append(Unit(eov.name, oimg, ofs.functions))
    print("units: %s (%.0f s)" % (", ".join("%s %d" % (u.name, len(u.functions)) for u in units), time.time() - t0),
          flush=True)
    res = analyse(units, window=tuple(p.get("overlays.window")))
    out = {"exact": {}, "noted": {}, "mod": {}, "inputs": {}}
    for k, v in sorted(res.items()):
        name = "%s:%08x" % k
        if v.exact:
            out["exact"][name] = v.reasons
        if v.info:
            out["noted"][name] = v.info
        if k[0] == "main":
            out["mod"]["%08x" % k[1]] = reg_names(v.mod)
            out["inputs"]["%08x" % k[1]] = reg_names(v.inputs)
    print("functions %d, exact %d (%.0f s)" % (len(res), len(out["exact"]), time.time() - t0))
    return out


def merge(det_exact, pack_dir):
    ex = {}
    for k in det_exact:
        u, a = k.rsplit(":", 1)
        ex.setdefault(u, set()).add(a)
    hooks = set(re.findall(r"^([0-9a-f]{8})\b", open(os.path.join(pack_dir, "lists", "v4_exact.txt")).read(), re.M))
    n0 = len(ex.get("main", ()))
    ex.setdefault("main", set()).update(hooks)
    out = {"exact_starts": {u: sorted(v) for u, v in ex.items()},
           "why": {"detector": sorted(det_exact), "hooked": sorted(hooks)}}
    print("main: detector %d + hooked %d -> %d exact starts" % (n0, len(hooks), len(out["exact_starts"]["main"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--core", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.work, "abi"), exist_ok=True)
    det = detect(os.path.abspath(a.core), os.path.abspath(a.pack))
    json.dump(det, open(os.path.join(a.work, "abi", "non_abi.json"), "w"), indent=0, default=str)
    v4 = merge(det["exact"], os.path.abspath(a.pack))
    json.dump(v4, open(os.path.join(a.work, "non_abi_v4.json"), "w"), indent=0)
    print("wrote %s" % os.path.join(a.work, "non_abi_v4.json"))


if __name__ == "__main__":
    main()
