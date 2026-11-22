"""ff12_slim.py: build DISC.SLIM, the slim disc image the Vita reads with --discslim 1, from the user's own ISO.

Made locally from the user's disc for the user's own devices; never commit, push or upload the output.

What it keeps: every byte of the game's data, losslessly (block-compressed where that pays), except the payload of
the 40 movies. Those are replaced by the port-time conversion (movie/mov_<trailer>.mp4), but the game still streams
its own movie data for pacing (pack_main.c ff12_mpeg_getpicture counts MPEG-2 picture start codes, the end of the
stream ends the movie), so a movie is not dropped but reduced to a SKELETON with the same length and structure:
  - the movie is decrypted (ff12_movies.py: XOR, 0x50000-byte chunks), its packets walked;
  - packet headers, padding, 8-byte markers and every MPEG-2 header (sequence, extension, GOP, picture, user data:
    a start code up to the next start code) are kept byte for byte, as is the 4-byte start code of every slice;
  - slice data and audio payloads (the PCM / ATRAC3 the game would send to the IOP's AutoDMA input, which the port
    does not play: the mp4 carries the sound) become zeros;
  - the result is encrypted again with the same key stream. The key stream repeats every 836 bytes, so the
    skeleton compresses ~100x.
  The game's demuxer, ring pointers, picture count and end of stream see exactly what they saw; only bytes nobody
  decodes (the IPU is not modelled) differ. A movie whose packets cannot be followed is kept whole (logged).
Padding at the end of the image (all-zero blocks) is stored as ZERO blocks (no bytes).

Format: see PS2RC hle/core/hle_disc.c (slim disc image). Blocks of 64 KB; kinds RAW / LZ4 / ZERO / ABSENT.
LZ4 (block format) via the system liblz4 (ctypes); without it every block is RAW (--codec none).

  python ff12_slim.py build ISO [--out FILE] [--codec lz4hc|lz4|none] [--mingain 0.10] [--nomovies] [--crc]
        default out: ~/ps2rc-deploy/slim/DISC.SLIM
  python ff12_slim.py verify ISO SLIM      every block of SLIM against ISO (movies: against the skeleton)
  python ff12_slim.py stats SLIM
"""
import ctypes
import ctypes.util
import os
import struct
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ff12_movies as fm  # noqa: E402

BS = 0x10000
K_ABSENT, K_RAW, K_LZ4, K_ZERO = 0, 1, 2, 3
CHUNK = fm.CHUNK


def lz4lib():
    for name in (ctypes.util.find_library("lz4"), "liblz4.so.1", "liblz4.so", "liblz4.dylib"):
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            lib.LZ4_compress_HC.restype = ctypes.c_int
            lib.LZ4_compress_default.restype = ctypes.c_int
            lib.LZ4_decompress_safe.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def keybytes(seed):
    ks = fm.keystream(seed)
    return struct.pack("<%dI" % len(ks), *ks)


def xor_chunked(buf, kb):
    """the game's XOR: per 0x50000-byte chunk, whole 32-bit words only (a tail of 1-3 bytes stays)"""
    out = bytearray(len(buf))
    for o in range(0, len(buf), CHUNK):
        c = buf[o:o + CHUNK]
        n = len(c) & ~3
        x = int.from_bytes(c[:n], "little") ^ int.from_bytes(kb[:n], "little")
        out[o:o + n] = x.to_bytes(n, "little")
        out[o + n:o + len(c)] = c[n:]
    return bytes(out)


def packet_spans(d, lost=None):
    """(type, payload start, payload end) for every packet, the same walk as ff12_movies.packets. Where the stream
    cannot be followed: ValueError, or with a list `lost` the walk stops and lost gets the offset."""
    def ok(o):
        if o + 8 > len(d):
            return False
        t, ln = d[o], int.from_bytes(d[o + 1:o + 4], "big")
        if t == 1:
            return d[o + 4:o + 7] == b"\0\0\1" and o + 4 + ln <= len(d)
        if t in (3, 4):
            return d[o + 1] == 0 and 0 < ln <= 0x2000 and ln % 2 == 0 and o + 4 + ln <= len(d)
        if t == 7:
            return ln == 0
        return False
    o = 0
    while o < len(d):
        z = o
        while z < len(d) and z - o < 64 and d[z] == 0:
            z += 1
        if z < len(d) and ok(z):
            o = z
        k = 0
        while k < 16 and not ok(o + k):
            k += 4
        if k == 16:
            if not d[o:].strip(b"\0"):
                return
            if lost is not None:
                lost.append(o)
                return
            raise ValueError("stream lost at 0x%x" % o)
        o += k
        t, ln = d[o], int.from_bytes(d[o + 1:o + 4], "big")
        if t == 7:
            yield 7, o + 4, o + 8
            o += 8
            continue
        if t in (3, 4):
            a = (o + 4 + 15) & ~15
            yield t, a, a + ln
            o = a + ln
            continue
        yield t, o + 4, o + 4 + ln
        o += 4 + ln


def skeleton(m, plain):
    """the movie's plaintext with slice data and audio payloads zeroed (see the module doc); (bytes, stats). Bytes
    after a point where the stream cannot be followed stay as they are (only accepted once every picture was seen)."""
    d = bytearray(plain)
    zv = za = pics = 0
    lost = []
    for t, a, e in packet_spans(plain, lost):
        if t in (3, 4):
            d[a:e] = bytes(e - a)
            za += e - a
        elif t == 1:
            p = a
            codes = []
            while True:
                i = plain.find(b"\0\0\1", p, e)
                if i < 0 or i + 3 >= e:
                    break
                codes.append(i)
                p = i + 3
            for j, i in enumerate(codes):
                end = codes[j + 1] if j + 1 < len(codes) else e
                code = plain[i + 3]
                if code == 0:
                    pics += 1
                if 0x01 <= code <= 0xAF:                # slice: keep its start code only
                    d[i + 4:end] = bytes(end - (i + 4))
                    zv += end - (i + 4)
    if lost and pics < m.frames:
        raise ValueError("stream lost at 0x%x after %d of %d pictures" % (lost[0], pics, m.frames))
    return bytes(d), {"pictures": pics, "video_zeroed": zv, "audio_zeroed": za,
                      "tail_kept": len(plain) - lost[0] if lost else 0}


def count_pictures(es_bytes_iter):
    roll, n = 0xFFFFFFFF, 0
    for b in es_bytes_iter:
        roll = ((roll << 8) | b) & 0xFFFFFFFF
        if roll == 0x100:
            n += 1
    return n


def es_pictures(plain):
    """picture start codes (00 00 01 00, overlaps counted) in the video elementary stream (type 1 payloads joined):
    what pack_main.c ff12_mpeg_getpicture counts"""
    es = b"".join(plain[a:e] for t, a, e in packet_spans(plain, []) if t == 1)
    n, p = 0, es.find(b"\0\0\1\0")
    while p >= 0:
        n += 1
        p = es.find(b"\0\0\1\0", p + 1)
    return n, len(es)


def movie_skeleton(iso, m, kcache, log):
    """the encrypted skeleton of movie m: its sectors from m.start to the trailer (original bytes past the data), or
    None when it must stay whole"""
    t0 = time.time()
    iso.seek(m.start * 2048)
    nsec = m.trailer - m.start
    raw = iso.read(nsec * 2048)
    if m.seed not in kcache:
        kcache[m.seed] = keybytes(m.seed)
    kb = kcache[m.seed]
    plain = xor_chunked(raw[:m.size], kb)
    try:
        sk, st = skeleton(m, plain)
        n0, l0 = es_pictures(plain)
        n1, l1 = es_pictures(sk)
    except ValueError as e:
        log("movie %d: KEPT WHOLE (%s)" % (m.trailer, e))
        return None
    if (n0, l0) != (n1, l1) or len(sk) != len(plain):
        log("movie %d: KEPT WHOLE (skeleton changed the stream: pictures %d -> %d, ES %d -> %d)" % (m.trailer, n0, n1, l0, l1))
        return None
    enc = xor_chunked(sk, kb)
    log("movie %d: %d sectors, %d pictures (header %d), %.1f MB video + %.1f MB audio zeroed%s (%.1f s)" % (
        m.trailer, nsec, n0, m.frames, st["video_zeroed"] / 1e6, st["audio_zeroed"] / 1e6,
        ", unparsed tail of %d bytes kept" % st["tail_kept"] if st["tail_kept"] else "", time.time() - t0))
    return enc + raw[m.size:]


def build(iso_path, out_path, codec="lz4hc", mingain=0.10, movies=True, crc=True, log=print):
    lib = lz4lib() if codec != "none" else None
    if codec != "none" and not lib:
        log("no liblz4 found: every block RAW (--codec none)")
        codec = "none"
    isize = os.path.getsize(iso_path)
    nblk = (isize + BS - 1) // BS
    with open(iso_path, "rb") as iso:
        mlist = sorted(fm.find_movies(iso), key=lambda m: m.start) if movies else []
    log("movies: %d found (.mhe trailers)" % len(mlist))
    kcache, cur = {}, [None, None]                # (movie, skeleton bytes) of the movie the blocks are in
    miso = open(iso_path, "rb")

    def sk_sector(lsn):
        while mlist and lsn >= mlist[0].trailer:
            mlist.pop(0)
        if not mlist or lsn < mlist[0].start:
            return None
        m = mlist[0]
        if cur[0] is not m:
            cur[0], cur[1] = m, movie_skeleton(miso, m, kcache, log)
        if cur[1] is None:
            return None
        o = (lsn - m.start) * 2048
        return cur[1][o:o + 2048]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".part"
    idx, crcs = [], []
    hdr_size, index_off = 64, 64
    data_off = index_off + nblk * 8 + (nblk * 4 if crc else 0)
    data_off = (data_off + 2047) & ~2047
    cbuf = ctypes.create_string_buffer(BS + BS // 255 + 64) if lib else None
    stats = {K_RAW: 0, K_LZ4: 0, K_ZERO: 0}
    stored = 0
    t0 = time.time()
    with open(iso_path, "rb") as iso, open(tmp, "wb") as f:
        f.write(bytes(data_off))
        pos = data_off
        for b in range(nblk):
            blk = bytearray(iso.read(BS))
            spb = BS // 2048
            for s in range(spb):
                q = sk_sector(b * spb + s)
                if q is not None:
                    blk[s * 2048:(s + 1) * 2048] = q
            blk = bytes(blk)
            crcs.append(zlib.crc32(blk) & 0xFFFFFFFF)
            if not blk.strip(b"\0"):
                idx.append(K_ZERO << 60)
                stats[K_ZERO] += 1
                continue
            kind, payload = K_RAW, blk
            if lib:
                n = (lib.LZ4_compress_HC(blk, cbuf, len(blk), len(cbuf), 9) if codec == "lz4hc"
                     else lib.LZ4_compress_default(blk, cbuf, len(blk), len(cbuf)))
                if 0 < n <= len(blk) * (1 - mingain):
                    kind, payload = K_LZ4, cbuf.raw[:n]
            if kind == K_RAW and len(blk) < BS:
                payload = blk                            # (the image's last, short block)
            f.write(payload)
            idx.append(pos | len(payload) << 40 | kind << 60)
            pos += len(payload)
            stored += len(payload)
            stats[kind] += 1
            if b % 4096 == 0:
                log("  block %d/%d, %.1f MB stored, %.0f s" % (b, nblk, stored / 1e6, time.time() - t0))
        f.seek(0)
        f.write(b"PS2SLIM1" + struct.pack("<IIQIIQQ", hdr_size, BS, isize, nblk, 0, index_off,
                                         (index_off + nblk * 8) if crc else 0))
        f.seek(index_off)
        f.write(struct.pack("<%dQ" % nblk, *idx))
        if crc:
            f.write(struct.pack("<%dI" % nblk, *crcs))
    os.replace(tmp, out_path)
    log("%s: %.1f MB (ISO %.1f MB): %d raw, %d lz4, %d zero blocks, %.0f s" % (
        out_path, os.path.getsize(out_path) / 1e6, isize / 1e6, stats[K_RAW], stats[K_LZ4], stats[K_ZERO],
        time.time() - t0))


def read_slim(path):
    f = open(path, "rb")
    h = f.read(64)
    assert h[:8] == b"PS2SLIM1", "not a slim image"
    hs, bs, isize, nblk, flags, io, co = struct.unpack_from("<IIQIIQQ", h, 8)
    f.seek(io)
    idx = struct.unpack("<%dQ" % nblk, f.read(nblk * 8))
    crcs = struct.unpack("<%dI" % nblk, f.read(nblk * 4)) if co else None
    return f, bs, isize, idx, crcs


def block_of(f, bs, isize, e, b, lib):
    kind, off, n = e >> 60, e & 0xFFFFFFFFFF, e >> 40 & 0xFFFFF
    want = min(bs, isize - b * bs)
    if kind == K_ZERO:
        return bytes(want)
    if kind == K_ABSENT:
        return None
    f.seek(off)
    p = f.read(n)
    if kind == K_RAW:
        return p
    out = ctypes.create_string_buffer(want)
    r = lib.LZ4_decompress_safe(p, out, n, want)
    assert r == want, "block %d: lz4 %d != %d" % (b, r, want)
    return out.raw


def verify(iso_path, slim_path, log=print):
    """every block decodes to its CRC, and equals the ISO outside the movie skeletons"""
    lib = lz4lib()
    f, bs, isize, idx, crcs = read_slim(slim_path)
    mov = []
    with open(iso_path, "rb") as iso:
        mov = [(m.start, m.trailer) for m in fm.find_movies(iso)]
    inmov = lambda s: any(a <= s < t for a, t in mov)
    bad = same = skel = 0
    with open(iso_path, "rb") as iso:
        for b, e in enumerate(idx):
            d = block_of(f, bs, isize, e, b, lib)
            iso.seek(b * bs)
            o = iso.read(bs)
            if d is None:
                log("block %d ABSENT" % b)
                bad += 1
                continue
            if crcs and zlib.crc32(d) & 0xFFFFFFFF != crcs[b]:
                log("block %d: CRC mismatch" % b)
                bad += 1
            if d == o:
                same += 1
                continue
            spb = bs // 2048
            for s in range(spb):
                if d[s * 2048:(s + 1) * 2048] != o[s * 2048:(s + 1) * 2048] and not inmov(b * spb + s):
                    log("block %d sector %d differs outside the movies" % (b, b * spb + s))
                    bad += 1
                    break
            else:
                skel += 1
    log("verify: %d blocks identical to the ISO, %d differ only in movie skeleton sectors, %d BAD" % (same, skel, bad))
    return bad == 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)

    def opt(name, default=None, flag=False):
        if name in a:
            k = a.index(name)
            if flag:
                del a[k]
                return True
            v = a[k + 1]
            del a[k:k + 2]
            return v
        return default
    if a[0] == "build":
        out = opt("--out", os.path.expanduser("~/ps2rc-deploy/slim/DISC.SLIM"))
        codec = opt("--codec", "lz4hc")
        mg = float(opt("--mingain", "0.10"))
        nomov = opt("--nomovies", flag=True)
        nocrc = opt("--nocrc", flag=True)
        build(a[1], out, codec, mg, not nomov, not nocrc)
    elif a[0] == "verify":
        sys.exit(0 if verify(a[1], a[2]) else 1)
    elif a[0] == "stats":
        f, bs, isize, idx, crcs = read_slim(a[1])
        k = [0] * 4
        st = [0] * 4
        for e in idx:
            k[e >> 60 & 3] += 1
            st[e >> 60 & 3] += e >> 40 & 0xFFFFF
        print("%s: image %d bytes, %d blocks of %d: absent %d, raw %d (%.1f MB), lz4 %d (%.1f MB), zero %d" % (
            a[1], isize, len(idx), bs, k[0], k[1], st[1] / 1e6, k[2], st[2] / 1e6, k[3]))
    else:
        sys.exit(__doc__)
