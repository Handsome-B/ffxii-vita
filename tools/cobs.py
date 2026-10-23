#!/usr/bin/env python3
"""cobs.py <file> [--list N] [--frames N] [--b1 <B1 stream>]: summary of an option C observe stream (FF12_COBS,
src/host/ff12_cobs.c; ff12_cobs.h).

The stream: a 16-byte header "FF12CO\\0\\0" + version (u32 1) + flags (u32: 1 write sets, 2 blob bytes), then events
of <type u8, pad 3, size u32 (whole event)>:
  F  u64 frame (the vblank of the events after it)
  O  a builder's entry: O_FMT (serial, parent serial, builder id, depth, guest thread, sp, ra, blobs, frame, vtime,
     a0-a3 / t0-t3), then the input blobs: BLOB_FMT (tag, EE address, length - bit 31: outside RAM, not hashed -,
     hash, bytes that follow (flag b, padded to 8), pieces of a multi-piece blob) [+ bytes]
  X  its exit: X_FMT (serial, builder id, blobs, -, v0, back-edges, vtime, interrupt handler calls, then the events
     attributed to it: kicks, UNPACKs, MSCALs, PATH1 kicks, native draws, builder calls), then output blobs
  K  a packet kick (fn_0025d518): builder serial, outermost serial, the kick's serial, scratchpad address, quadwords,
     -, hash of the chunk
  V  an UNPACK: builder serial, kick serial, VIF code, NUM, VU address (qw), -, EE source (ffffffff unknown;
     0x70000000+ the scratchpad, 0x0010xxxx-0x0017xxxx the packet ring, else REF'd resident data), bytes, hash
  M  an MSCAL: builder, kick, program (image hash), entry (bytes), UNPACKs since the last MSCAL
  P  a PATH1 kick: builder, kick, program, entry, VU qw, quadwords, PRE vertices, hash, native mode, GIF tags
  D  a native draw: builder, kick, kind (1 vs1, 2 vs2, 3 mode 1 batched by B2), vertices, indices, -, PRIM
  L  the game's own lists (L3 counts): builder serial, what, 12 words -
       1 env pass list {obj, pass, items, code 0, 1, 2, 3, when (0 at the draw's entry, 1 at the cull's exit)}
       2 render pool {pool, elements, sorted list length, visible in it, mode, head}
       3 caster table {used slots, enabled, layer mask word, enabled slots bitmap, light point x y z (float bits)}
  W  (flag w) an outermost builder's write set: serial, builder id, words, ranges, words excluded (scratchpad, packet
     ring, the thread's and the interrupt stack), ranges dropped, interrupt handler calls; then {lo, hi} per range
Everything it reads is game-derived (local only).
"""
import struct
import sys
from collections import Counter, defaultdict

BID = {1: 'envdraw', 2: 'envcull', 3: 'charpass', 4: 'charobj', 5: 'charbuild', 6: 'texbind', 7: 'kick',
       8: 'shadow', 9: 'caster', 10: 'proj'}
O_FMT, X_FMT, BLOB_FMT = '<8I2Q8I', '<4I4Q6I', '<8sIIQII'
K_FMT, V_FMT, M_FMT, P_FMT, D_FMT, L_FMT, W_FMT = '<6IQ', '<2I4H2IQ', '<2IQ2I', '<2IQ4IQ2I', '<6IQ', '<14I', '<6IQ'
CNT = ['kicks', 'UNPACKs', 'MSCALs', 'PATH1', 'draws', 'calls']
D_FMT_B1 = '<QQQQ' + 'IIIIII' + '4I' + 'I' + '5I' + 'I' + '8I' + 'I' + '2I' + '2I' + '16Q' + 'QQQ' + 'II' + 'Q'


def bname(b):
    return BID.get(b, 'none' if b == 0 else str(b))


def s64(x):                                        # back-edges are approximate within a period: a delta may be < 0
    return x - (1 << 64) if x >= 1 << 63 else x


def f32(w):
    return struct.unpack('<f', struct.pack('<I', w))[0]


def blobs(body, off, n):
    out = []
    for _ in range(n):
        tag, ee, ln, h, nb, pieces = struct.unpack_from(BLOB_FMT, body, off)
        off += struct.calcsize(BLOB_FMT) + ((nb + 7) & ~7)
        out.append((tag.rstrip(b'\0').decode('latin-1'), ee, ln, h, pieces))
    return out


def src_kind(ee):
    if ee == 0xFFFFFFFF:
        return 'unknown'
    if ee >= 0x70000000:
        return 'scratchpad'
    if 0x00100000 <= ee < 0x00180000:
        return 'ring'
    return 'resident'


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return
    path = a[0]
    nlist = int(a[a.index('--list') + 1]) if '--list' in a else 0
    nframes = int(a[a.index('--frames') + 1]) if '--frames' in a else 30
    b1 = a[a.index('--b1') + 1] if '--b1' in a else None
    data = open(path, 'rb').read()
    assert data[:6] == b'FF12CO', 'not an FF12_COBS stream'
    version, flags = struct.unpack_from('<II', data, 8)
    o, frame = 16, 0
    n = Counter()
    fr = {}                                        # serial -> [bid, parent, frame, outermost bid]
    calls = Counter()
    be, vt = defaultdict(list), defaultdict(list)
    attr = defaultdict(Counter)                    # bid -> attributed events (from X)
    inputs = defaultdict(set)                      # (bid, tag) -> hashes seen
    in_len = {}
    progs = defaultdict(Counter)                   # bid -> (program, entry) MSCALs
    draws = defaultdict(Counter)                   # bid -> native draw kind
    srcs = defaultdict(Counter)                    # bid -> UNPACK source kind
    mesh_src = defaultdict(set)                    # (frame, bid) -> resident UNPACK sources
    per_frame = defaultdict(Counter)               # frame -> counters
    lists = defaultdict(dict)                      # frame -> L3 values
    census = defaultdict(Counter)                  # bid -> (lo, hi) ranges written
    census_calls = Counter()
    census_excl = Counter()
    orphan = Counter()
    listed = 0

    def bid_of(ser):
        return fr[ser][0] if ser in fr else 0

    while o + 8 <= len(data):
        t = chr(data[o])
        size = struct.unpack_from('<I', data, o + 4)[0]
        if size < 8:
            print(f'bad event size {size} at {o}: stream cut?')
            break
        body = data[o + 8:o + size]
        o += size
        n[t] += 1
        if t == 'F':
            frame = struct.unpack_from('<Q', body)[0]
        elif t == 'O':
            f = struct.unpack_from(O_FMT, body)
            ser, parent, bid, depth, thread, sp, ra, nb, fframe, vtime = f[:10]
            args = f[10:18]
            outer = fr[parent][3] if parent in fr else bid
            fr[ser] = [bid, parent, fframe, outer]
            calls[bid] += 1
            per_frame[fframe][f'{bname(bid)}<{bname(outer)}'] += 1
            for tag, ee, ln, h, pieces in blobs(body, struct.calcsize(O_FMT), nb):
                inputs[(bid, tag)].add(h)
                in_len[(bid, tag)] = (ee, ln & 0x7FFFFFFF, pieces)
            if listed < nlist:
                listed += 1
                print(f'f{fframe} O #{ser} {bname(bid)} parent #{parent} depth {depth} thread {thread} '
                      f'ra {ra:08x} args ' + ' '.join(f'{x:08x}' for x in args))
        elif t == 'X':
            f = struct.unpack_from(X_FMT, body)
            ser, bid, nb, _, v0, bedges, dvt, intr = f[:8]
            cnt = f[8:14]
            be[bid].append(s64(bedges))
            vt[bid].append(dvt)
            for k, c in enumerate(cnt):
                attr[bid][CNT[k]] += c
            for tag, ee, ln, h, pieces in blobs(body, struct.calcsize(X_FMT), nb):
                inputs[(bid, 'out:' + tag)].add(h)
                in_len[(bid, 'out:' + tag)] = (ee, ln & 0x7FFFFFFF, pieces)
            if intr:
                attr[bid]['interrupts during'] += intr
        elif t == 'K':
            bser, oser, ser, start, qwc, _, h = struct.unpack_from(K_FMT, body)
            fr[ser] = [7, bser, frame, fr[oser][3] if oser in fr else 7]
            per_frame[frame]['kicks'] += 1
            if not bser:
                orphan['kicks'] += 1
        elif t == 'V':
            bser, kser, cmd, num, vua, _, ee, ln, h = struct.unpack_from(V_FMT, body)
            b = bid_of(bser)
            sk = src_kind(ee)
            srcs[b][sk] += 1
            if sk == 'resident':
                mesh_src[(frame, b)].add(ee)
            if not bser:
                orphan['UNPACKs'] += 1
        elif t == 'M':
            bser, kser, img, entry, nv = struct.unpack_from(M_FMT, body)
            b = bid_of(bser)
            progs[b][(img, entry)] += 1
            per_frame[frame][f'MSCAL {bname(b)}'] += 1
            if not bser:
                orphan['MSCALs'] += 1
        elif t == 'P':
            bser, kser, img, entry, qw, nqw, verts, h, native, ntags = struct.unpack_from(P_FMT, body)
            b = bid_of(bser)
            per_frame[frame][f'PATH1 {bname(b)}'] += 1
            if not bser:
                orphan['PATH1'] += 1
        elif t == 'D':
            bser, kser, kind, nv, ni, _, prim = struct.unpack_from(D_FMT, body)
            b = bid_of(bser)
            draws[b][kind] += 1
            per_frame[frame][f'draws {bname(b)}'] += 1
            if not bser:
                orphan['draws'] += 1
        elif t == 'L':
            v = struct.unpack_from(L_FMT, body)
            what, w = v[1], v[2:]
            L = lists[frame]
            if what == 1:
                key = f'env{w[1]}' + ('' if w[7] == 0 else ' after cull')
                L[key] = (w[2], w[3] + w[4])
            elif what == 2:
                L['pool'] = (w[2], w[3], w[4])
            elif what == 3:
                L['casters'] = (w[0], w[1], w[3], (f32(w[4]), f32(w[5]), f32(w[6])))
        elif t == 'W':
            ser, bid, words, nr, excl, over, intr = struct.unpack_from(W_FMT, body)
            census_calls[bid] += 1
            census_excl[bid] += excl
            for k in range(nr):
                lo, hi = struct.unpack_from('<2I', body, struct.calcsize(W_FMT) + 8 * k)
                census[bid][(lo, hi)] += 1

    frames = sorted(lists.keys() | per_frame.keys())
    print(f'{path}: version {version}, flags {flags}, {len(frames)} frames '
          f'({frames[0] if frames else "-"}..{frames[-1] if frames else "-"}), events: '
          + ', '.join(f'{k} {v}' for k, v in sorted(n.items())))
    print('builders (calls; per call: back-edges mean / max (approximate: +-1 period), vtime cycles mean / max; '
          'attributed events):')
    for b in sorted(calls.keys() | attr.keys()):
        bb, vv = be.get(b, [0]), vt.get(b, [0])
        print(f'  {bname(b):10s} {calls[b]:7d}  be {sum(bb) / max(1, len(bb)):9.0f} / {max(bb):8d}  '
              f'vt {sum(vv) / max(1, len(vv)):10.0f} / {max(vv):9d}  '
              + ', '.join(f'{k} {c}' for k, c in attr[b].items() if c))
    if orphan:
        print('outside any builder: ' + ', '.join(f'{k} {c}' for k, c in orphan.items()))
    print('VU1 programs by builder (MSCALs, top 6):')
    for b in sorted(progs):
        print(f'  {bname(b):10s} ' + ', '.join(f'{i:016x}@{e:x} {c}' for (i, e), c in progs[b].most_common(6))
              + (f' (+{len(progs[b]) - 6} more)' if len(progs[b]) > 6 else ''))
    print('UNPACK sources and native draws by builder:')
    for b in sorted(srcs.keys() | draws.keys()):
        print(f'  {bname(b):10s} sources ' + ', '.join(f'{k} {c}' for k, c in srcs[b].items())
              + '; draws ' + ', '.join(f'{["?", "vs1", "vs2", "m1/B2"][k] if k < 4 else k} {c}' for k, c in draws[b].items()))
    print('inputs (distinct hashes over the window: 1 = unchanged; ee, length, pieces at the last call):')
    for (b, tag) in sorted(inputs):
        ee, ln, pieces = in_len[(b, tag)]
        print(f'  {bname(b):10s} {tag:14s} {len(inputs[(b, tag)]):6d}  {ee:08x} +{ln:x}'
              + (f' ({pieces} pieces)' if pieces else ''))
    print(f'L3 per frame (first {nframes}): env pass n/drawn at the draw (after the cull), pool list/visible/mode, '
          'casters used/enabled; calls by builder<outermost>, MSCALs, draws, distinct resident sources per builder')
    for fi in frames[:nframes]:
        L, c = lists.get(fi, {}), per_frame.get(fi, {})
        env = ' '.join(f'{k} {L[k][0]}/{L[k][1]}' for k in sorted(L) if k.startswith('env'))
        pool = f'pool {L["pool"][0]}/{L["pool"][1]}/m{L["pool"][2]}' if 'pool' in L else ''
        cas = f'casters {L["casters"][0]}/{L["casters"][1]}' if 'casters' in L else ''
        ms = ' '.join(f'{k} {v}' for k, v in sorted(c.items()))
        res = ' '.join(f'src:{bname(b)} {len(s)}' for (f2, b), s in sorted(mesh_src.items()) if f2 == fi)
        print(f'  f{fi}: {env} {pool} {cas} | {ms} | {res}')
    checks = []
    for fi in frames:
        L, c = lists.get(fi, {}), per_frame.get(fi, {})
        if 'casters' in L:
            nc = sum(v for k, v in c.items() if k.startswith('caster<'))
            if nc != L['casters'][1]:
                checks.append(f'f{fi}: caster calls {nc} != enabled casters {L["casters"][1]}')
    print('checks: ' + ('none failed' if not checks else f'{len(checks)} frames differ, first: ' + '; '.join(checks[:5])))
    if census_calls:
        print('write sets (flag w; ranges outside scratchpad / ring / stacks, merged; top 15 by calls):')
        for b in sorted(census_calls):
            r = census[b]
            print(f'  {bname(b)}: {census_calls[b]} calls, {len(r)} distinct ranges, '
                  f'{census_excl[b] / census_calls[b]:.0f} excluded words per call')
            for (lo, hi), k in sorted(r.items(), key=lambda x: (-x[1], x[0]))[:15]:
                print(f'    {lo:08x}-{hi:08x} ({hi - lo} bytes) in {k} calls')
    if b1:
        d = open(b1, 'rb').read()
        assert d[:6] == b'FF12B1', 'not a B1 record stream'
        ver = struct.unpack_from('<I', d, 8)[0]
        by = Counter()
        p = 16
        while p + 8 <= len(d):
            sz = struct.unpack_from('<I', d, p + 4)[0]
            if chr(d[p]) == 'D':
                f = struct.unpack_from(D_FMT_B1, d, p + 8)
                by[bname(bid_of(f[32])) if ver >= 2 else 'v1: no serials'] += 1
            p += sz
        print('B1 D records by builder: ' + ', '.join(f'{k} {v}' for k, v in by.most_common()))


if __name__ == '__main__':
    main()
