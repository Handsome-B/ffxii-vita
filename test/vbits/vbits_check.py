#!/usr/bin/env python3
"""vbits_check.py [ff12_gpu_gxm.c]: static check of the sceGxm back-end's shader keys (lane CHARGPU 2026-12-14, after
V_LENV and V_DST were both given variant bit 54 by two lanes on the same day: every --ustq lean variant then read the
target instead of its texture).
 1. Fragment variant bits (#define V_*): every flag and field owns its own bits; no two overlap; each field macro has a
    declared width (FIELDS below - a new field must be added there); every "(v >> N) & M" extraction in the file reads
    exactly one field's bits.
 2. The fragment program key (fprog): the native kinds' bits (nk) are distinct per kind and do not overlap the blend
    (bits 0-7), colour mask (8-11), fragment program pointer (16-47), --msaa bit 48 or the one-pass bit 62.
Exit 0 when clean; 1 with the problems listed."""
import re, sys, os
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../src/vita/ff12_gpu_gxm.c')
FIELDS = {'V_WS': 2, 'V_WT': 2, 'V_TFX': 2, 'V_ATST': 3, 'V_AFIX': 2, 'V_OP': 2, 'V_BS': 3, 'V_BD': 3, 'V_CM': 4,
          'V_DATE': 2, 'V_DOF': 2, 'V_P8M': 2, 'V_FUP': 2}
text = open(SRC).read()
bad = []
owner = {}                                         # bit -> macro
defs = {}
for m in re.finditer(r'^#define (V_[A-Z0-9]+)(\(x\))?\s+(.*?)(?:/\*|$)', text, re.M):
    name, field, body = m.group(1), m.group(2), m.group(3).strip()
    if field:
        s = re.fullmatch(r'\(\(?(?:uint64_t\))?\(?x\)? << (\d+)\)', body)
        if not s: bad.append('%s: field body not understood: %s' % (name, body)); continue
        if name not in FIELDS: bad.append('%s: field macro without a declared width (add it to FIELDS)' % name); continue
        lo, w = int(s.group(1)), FIELDS[name]
        bits = range(lo, lo + w)
    else:
        s = re.fullmatch(r'\(1u?l?l? << (\d+)\)', body) or re.fullmatch(r'(\d+)u', body)
        if not s:
            bad.append('%s: flag body not understood: %s' % (name, body)); continue
        if body.endswith('u') and not body.startswith('('):
            n = int(s.group(1))
            if n & (n - 1): bad.append('%s: %d is not one bit' % (name, n)); continue
            bits = [n.bit_length() - 1]
        else: bits = [int(s.group(1))]
    if name in defs: bad.append('%s defined twice' % name)
    defs[name] = list(bits)
    for b in bits:
        if b > 63: bad.append('%s: bit %d past 63' % (name, b))
        if b in owner: bad.append('variant bit %d: %s and %s' % (b, owner[b], name))
        else: owner[b] = name
fields = {lo: (n, len(bs)) for n, bs in defs.items() if n in FIELDS for lo in [bs[0]]}
for m in re.finditer(r'\(v >> (\d+)\) & (\d+)', text):
    lo, mask = int(m.group(1)), int(m.group(2))
    w = mask.bit_length()
    if mask != (1 << w) - 1: bad.append('extraction (v >> %d) & %d: mask not contiguous' % (lo, mask)); continue
    if lo in fields and fields[lo][1] >= w: continue
    if w == 1 and lo in owner: continue
    bad.append('extraction (v >> %d) & %d reads bits %d-%d: no field of that place and width (owners: %s)' %
               (lo, mask, lo, lo + w - 1, sorted({owner.get(b, '-') for b in range(lo, lo + w)})))
# 2. the program key
m = re.search(r'uint64_t nk = (native == .*?);\n', text)
if not m: bad.append('fprog: the nk expression not found')
else:
    expr = m.group(1)
    km = re.search(r'int native = (dr_char \?.*?);\n', text)
    kinds = sorted({int(x) for x in re.findall(r'\?\s*(\d+)', km.group(1))} | {0}) if km else list(range(0, 18))
    if km:
        for x in re.findall(r'(\d+)\)\s*:', km.group(1)): kinds.append(int(x))
    kinds = sorted(set(kinds))
    seen = {}
    for nat in kinds:
        # evaluate the C conditional chain by hand: "native == K ? A : ... : TAIL"
        e = expr.replace('(uint64_t)', '').replace('1ull', '1')
        val = None
        for cm in re.finditer(r'native == (\d+) \? 1 << (\d+) :', e):
            if int(cm.group(1)) == nat: val = 1 << int(cm.group(2)); break
        if val is None:
            tail = e.split(':')[-1].strip()
            val = eval(tail.replace('native', str(nat)), {})
        val &= (1 << 64) - 1
        if val in seen.values():
            bad.append('fprog key: native kinds %d and %s share nk %x' % (nat, [k for k, v in seen.items() if v == val], val))
        seen[nat] = val
        for b in range(64):
            if (val >> b) & 1 and (b < 12 or 16 <= b <= 48 or b == 62):
                bad.append('fprog key: native kind %d sets bit %d (blend / cmask / program / msaa / one-pass bits)' % (nat, b))
    print('vbits: %d native kinds checked in the fprog key: %s' % (len(seen), ' '.join('%d:%x' % kv for kv in seen.items())))
print('vbits: %d variant macros, %d bits used, free: %s' % (len(defs), len(owner), [b for b in range(64) if b not in owner]))
for b in bad: print('VBITS FAIL: ' + b)
print('vbits: %s' % ('FAIL (%d)' % len(bad) if bad else 'PASS'))
sys.exit(1 if bad else 0)
