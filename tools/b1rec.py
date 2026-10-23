#!/usr/bin/env python3
"""b1rec.py <file> [--list N]: summary of a path-B record stream (FF12_B1REC, src/host/ff12_b1.c).

The stream: a 16-byte header "FF12B1\\0\\0" + version (u32), then events of <type u8, pad 3, size u32 (whole event)>:
  F  u64 frame (the frame of the events after it)
  U  an upload: u32 seq, ee (EE source address, ffffffff unknown), len, path; u64 BITBLTBUF, TRXPOS, TRXREG, hash
     (the texture pool's upload name: FNV-1a 64 by words of the len bytes)
  K  a local -> local copy: the same layout (path 0, ee/len/hash 0)
  D  a draw record (one native draw call): the struct below, then (FF12_B1REC ...:v) the uniforms (BeNative 112 bytes /
     BeNative2 304 bytes), the vertices (VtxN 32 bytes / VtxN2 48 bytes), the indices (u16, render mode 2's vertex
     shader only)
U / K events are written once, before the first D record that names them.
Version 2: the D record's two words after clut_up (spare in version 1) are the serials of the innermost and the
outermost render builder open when the record was made (host FF12_COBS, tools/cobs.py; 0 without it).
"""
import struct
import sys
from collections import Counter, defaultdict

D_FMT = '<QQQQ' + 'IIIIII' + '4I' + 'I' + '5I' + 'I' + '8I' + 'I' + '2I' + '2I' + '16Q' + 'QQQ' + 'II' + 'Q'
D_SIZE = struct.calcsize(D_FMT)
U_FMT = '<IIII4Q'
KIND = {1: 'mode1', 2: 'mode2 vs2', 3: 'shadow proj', 4: 'mode2 vs1'}
REGS = ['FRAME', 'ZBUF', 'TEST', 'ALPHA', 'SCISSOR', 'FBA', 'PABE', 'COLCLAMP', 'TEX0', 'CLAMP', 'TEXA', 'TEXCLUT',
        'XYOFFSET', 'PRMODECONT', 'PRMODE', '-']


def main():
    path = sys.argv[1]
    nlist = int(sys.argv[sys.argv.index('--list') + 1]) if '--list' in sys.argv else 0
    data = open(path, 'rb').read()
    assert data[:6] == b'FF12B1', 'not a B1 record stream'
    version = struct.unpack_from('<I', data, 8)[0]
    o, frame = 16, 0
    ups, n = {}, Counter()
    by_kind = Counter()
    tris = Counter()
    states = Counter()
    tex_by_src = defaultdict(set)
    with_bser = 0
    frames = set()
    listed = 0
    while o + 8 <= len(data):
        t = chr(data[o])
        size = struct.unpack_from('<I', data, o + 4)[0]
        body = data[o + 8:o + size]
        o += size
        n[t] += 1
        if t == 'F':
            frame = struct.unpack_from('<Q', body)[0]
            frames.add(frame)
        elif t in 'UK':
            seq, ee, ln, p, bb, pos, rg, h = struct.unpack_from(U_FMT, body)
            ups[seq] = (t, ee, ln, p, bb, pos, rg, h)
        elif t == 'D':
            f = struct.unpack_from(D_FMT, body)
            seq, fr, img, prim = f[0:4]
            entry, kind, ctxt, nv, ni, ntri = f[4:10]
            ntex = f[20]
            bser, oser = (f[32], f[33]) if version >= 2 else (0, 0)
            with_bser += bser != 0
            tex_up = f[21:21 + ntex]
            regs = f[34:50]
            by_kind[kind] += 1
            tris[kind] += ntri
            states[(kind, regs[0], regs[1], regs[2], regs[3] if prim & 64 else 0)] += 1
            if prim & 16:
                srcs = tuple(sorted((ups[u][1], ups[u][2], ups[u][7]) for u in tex_up if u in ups))
                tex_by_src[kind].add((regs[8] & 0x3FFFFFFFFF, srcs))
            if listed < nlist:
                listed += 1
                print(f'f{fr} #{seq} {KIND.get(kind, kind)} {img:016x}@{entry:x} prim {prim:x} nv {nv} ni {ni} tris {ntri} '
                      f'TEX0 {regs[8]:x} FRAME {regs[0]:x} builder {bser}/{oser} uploads ' +
                      ', '.join(f'{ups[u][1]:08x}+{ups[u][2]}#{ups[u][7]:016x}' for u in tex_up if u in ups))
    print(f'version {version}, {len(frames)} frames, events: ' + ', '.join(f'{k} {v}' for k, v in sorted(n.items())))
    if version >= 2:
        print(f'  D records with a builder serial (FF12_COBS): {with_bser} of {n["D"]}')
    for k in sorted(by_kind):
        print(f'  {KIND.get(k, k)}: {by_kind[k]} records, {tris[k]} triangles, '
              f'{len({s[1:] for s in states if s[0] == k})} distinct target/depth/test/alpha states, '
              f'{len(tex_by_src[k])} distinct (TEX0, upload sources) textures')


if __name__ == '__main__':
    main()
