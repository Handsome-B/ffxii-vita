"""FF12 (SLUS-20963) movies: find, decrypt and demux the FMVs on the user's own disc image.

On the disc each movie is a run of sectors followed by a 1-sector trailer that starts with ".mhe":
  +6  u8   key seed            +8  u16 width, u16 height     +12 u32 data size (bytes)    +16 u32 frames
  +36 (u32 offset, u32 frame, u32 2) ... a keyframe index (every 15 frames)
The data ends right before the trailer. It is XORed, 0x50000 bytes at a time (the game's read unit), with a 15-bit
LCG key stream restarted at every chunk: x = ((x * 0x41c64e6d + 12345) >> 16) & 0x7fff from x = seed, each 32-bit
little-endian word ^= the next x (game function 003b1be0).
Decrypted, the stream is packets: u8 type, u24 big-endian length, payload; zero padding may sit between packets.
  1 = one MPEG-2 video picture (elementary stream, sequence / GOP headers included)
  3 = ATRAC3 audio: one or two 384-byte frames (1024 samples, stereo not joint, 48 kHz)
  4 = PCM audio: 16-bit little-endian, 48 kHz stereo in 512-byte left / right blocks
  audio payloads (3, 4) start at the next 16-byte boundary after their header; the stream may end in padding
  7 = 8-byte marker (no length)
Everything this writes is made from the user's disc: keep it in the work directory, never publish it.

  python ff12_movies.py list ISO
  python ff12_movies.py extract ISO OUTDIR [TRAILER_LSN ...]     (all movies when none given)
  python ff12_movies.py convert ISO OUTDIR [--ffmpeg PATH] [TRAILER_LSN ...]
        -> OUTDIR/mov_<trailer>.mp4 (Vita: H.264 Main + AAC) and OUTDIR/movies.json (manifest)
  python ff12_movies.py check ISO OUTDIR [--list FILE]
        the disc's movies against the pack's lists/movies.txt (trailer, size, frames) and the files in OUTDIR against
        the sizes / MD5s there (the maintainers' conversion); exit 1 if a disc value differs or a file is missing
"""
import os
import struct
import sys

CHUNK = 0x50000


def keystream(seed):
    out = []
    x = seed
    for _ in range(CHUNK // 4):
        x = ((((x * 0x41C64E6D) + 12345) & 0xFFFFFFFF) >> 16) & 0x7FFF
        out.append(x)
    return out


def decrypt(buf, ks):
    n = len(buf) // 4
    w = struct.unpack("<%dI" % n, buf[:4 * n])
    return struct.pack("<%dI" % n, *[a ^ k for a, k in zip(w, ks)]) + buf[4 * n:]


class Movie:
    def __init__(self, trailer_lsn, hdr):
        self.trailer = trailer_lsn
        self.seed = hdr[6]
        self.width, self.height = struct.unpack_from("<HH", hdr, 8)
        self.size, self.frames = struct.unpack_from("<II", hdr, 12)
        self.start = trailer_lsn - (self.size + 2047) // 2048

    def __str__(self):
        return "movie %8d: %dx%d, %5d frames (%.1f s), %.1f MB, data lsn %d" % (
            self.trailer, self.width, self.height, self.frames, self.frames / 29.97, self.size / 1e6, self.start)


def find_movies(iso):
    iso.seek(0, 2)
    total = iso.tell() // 2048
    iso.seek(0)
    out, lsn = [], 0
    while lsn < total:
        b = iso.read(2048 * 8192)
        for i in range(len(b) // 2048):
            if b[i * 2048:i * 2048 + 4] == b".mhe":
                out.append(Movie(lsn + i, b[i * 2048:(i + 1) * 2048]))
        lsn += len(b) // 2048
    return out


def read_movie(iso, m):
    ks = keystream(m.seed)
    iso.seek(m.start * 2048)
    parts, left = [], m.size
    while left > 0:
        c = iso.read(min(CHUNK, left))
        parts.append(decrypt(c, ks))
        left -= len(c)
    return b"".join(parts)


def packets(d):
    """(type, payload) in stream order; raises ValueError where the stream cannot be followed"""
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
        z = o                                        # zero padding between packets (no packet type is 0)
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
            raise ValueError("stream lost at 0x%x" % o)
        o += k
        t, ln = d[o], int.from_bytes(d[o + 1:o + 4], "big")
        if t == 7:
            yield 7, d[o + 4:o + 8]
            o += 8
            continue
        if t in (3, 4):                              # audio data starts 16-byte aligned (zeros before it)
            a = (o + 4 + 15) & ~15
            yield t, d[a:a + ln]
            o = a + ln
            continue
        yield t, d[o + 4:o + 4 + ln]
        o += 4 + ln


def wav_header(nbytes, rate=48000, ch=2):
    return (b"RIFF" + struct.pack("<I", 36 + nbytes) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, ch, rate, rate * ch * 2, ch * 2, 16) + b"data" + struct.pack("<I", nbytes))


def at3_header(nbytes, rate=48000, joint=0):
    """RIFF / WAVE header for raw ATRAC3 (format 0x0270): stereo (not joint: checked), 384-byte frames, 1024 samples"""
    ext = struct.pack("<HIHHHH", 1, 0x1000, joint, joint, 1, 0)     # .., coding mode x2, frame factor 1, 0
    fmt = struct.pack("<HHIIHHH", 0x0270, 2, rate, rate * 384 // 1024, 384, 0, len(ext)) + ext
    return (b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + nbytes) + b"WAVE" + b"fmt " +
            struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", nbytes))


def deinterleave(pcm, blk=512):
    """512-byte left / right blocks (continuous across packets) -> interleaved 16-bit stereo"""
    n = len(pcm) // (2 * blk)
    out = bytearray()
    for i in range(n):
        lf = struct.unpack_from("<%dh" % (blk // 2), pcm, 2 * blk * i)
        rt = struct.unpack_from("<%dh" % (blk // 2), pcm, 2 * blk * i + blk)
        out += struct.pack("<%dh" % blk, *[x for pair in zip(lf, rt) for x in pair])
    return bytes(out)


def extract(iso, m, outdir):
    """<outdir>/mov_<trailer>.m2v (MPEG-2 video ES) and the audio: .wav (packets 4: 48 kHz 16-bit stereo PCM) or .at3
    (packets 3: ATRAC3, 384-byte frames); neither when the movie has no audio"""
    d = read_movie(iso, m)
    base = os.path.join(outdir, "mov_%d" % m.trailer)
    nv = na = 0
    pcm, at3 = [], []
    with open(base + ".m2v", "wb") as v:
        try:
            for t, p in packets(d):
                if t == 1:
                    v.write(p)
                    nv += 1
                elif t == 4:
                    pcm.append(p)
                    na += 1
                elif t == 3:
                    at3.append(p)
                    na += 1
        except ValueError:
            if nv < m.frames:                        # padding after the last packet is fine, a lost picture is not
                raise
    if pcm:
        s = deinterleave(b"".join(pcm))
        with open(base + ".wav", "wb") as a:
            a.write(wav_header(len(s)) + s)
    if at3:
        s = b"".join(at3)
        with open(base + ".at3", "wb") as a:
            a.write(at3_header(len(s)) + s)
    return base, nv, na


ASPECT = {1: "1:1", 2: "4:3", 3: "16:9", 4: "2.21:1"}


def seq_info(m2v_path):
    """(display aspect, frame-rate code) of the first MPEG-2 sequence header"""
    with open(m2v_path, "rb") as f:
        b = f.read(1 << 16)
    i = b.find(b"\0\0\1\xb3")
    if i < 0:
        return "4:3", 4
    return ASPECT.get(b[i + 7] >> 4, "4:3"), b[i + 7] & 15


def convert(iso, m, outdir, ffmpeg="ffmpeg", crf=20):
    """mov_<trailer>.mp4 for the Vita (sceAvPlayer): H.264 Main profile at the source size, AAC-LC 48 kHz stereo,
    display aspect from the MPEG-2 sequence header, moov atom first. Returns a manifest entry."""
    import subprocess
    tmp = os.path.join(outdir, "tmp")
    os.makedirs(tmp, exist_ok=True)
    base, nv, na = extract(iso, m, tmp)
    aspect, rate = seq_info(base + ".m2v")
    fps = {4: "30000/1001", 5: "30", 3: "25", 1: "24000/1001", 2: "24"}.get(rate, "30000/1001")
    out = os.path.join(outdir, "mov_%d.mp4" % m.trailer)
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y", "-r", fps, "-f", "mpegvideo", "-i", base + ".m2v"]
    audio = next((base + e for e in (".wav", ".at3") if os.path.exists(base + e)), None)
    if audio:
        cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
    # -threads: pinned to what libx264's automatic choice was on the maintainers' 24-thread PC (half the picture's
    # macroblock rows: 11 for 352 lines, 14 for 448). x264's output depends on its thread count, so a pinned count gives
    # the same file on any machine (with the same FFmpeg / x264 build: lists/movies.txt), only slower on fewer cores
    cmd += ["-threads", str(max(1, m.height // 32)),
            "-c:v", "libx264", "-profile:v", "main", "-level", "3.1", "-preset", "slow", "-crf", str(crf),
            "-g", "30",  # (a keyframe each second at most: sceAvPlayerJumpToTime lands on the nearest one - the
            # FMV watchdog's reopen of a dead player came back 3.3 s late on mov_1151512, keyframes 8.3 s apart)
            "-pix_fmt", "yuv420p", "-aspect", aspect, "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    for ext in (".m2v", ".wav", ".at3"):
        if os.path.exists(base + ext):
            os.remove(base + ext)
    return {"trailer": m.trailer, "data_lsn": m.start, "size": m.size, "width": m.width, "height": m.height,
            "frames": m.frames, "pictures": nv, "audio_packets": na, "aspect": aspect, "fps": fps,
            "file": os.path.basename(out), "bytes": os.path.getsize(out)}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "convert":
        import json
        args = sys.argv[2:]
        ffmpeg = "ffmpeg"
        if "--ffmpeg" in args:
            k = args.index("--ffmpeg")
            ffmpeg = args[k + 1]
            del args[k:k + 2]
        outdir = args[1]
        os.makedirs(outdir, exist_ok=True)
        want = {int(x) for x in args[2:]}
        man_path = os.path.join(outdir, "movies.json")
        man = json.load(open(man_path)) if os.path.exists(man_path) else {}
        with open(args[0], "rb") as iso:
            for m in find_movies(iso):
                if want and m.trailer not in want:
                    continue
                e = convert(iso, m, outdir, ffmpeg)
                man[str(m.trailer)] = e
                json.dump(man, open(man_path, "w"), indent=1, sort_keys=True)
                print("%s -> %s (%.1f MB, %s, %s)" % (m, e["file"], e["bytes"] / 1e6, e["aspect"],
                                                      "audio" if e["audio_packets"] else "no audio"))
        sys.exit(0)
    if cmd == "check":
        import hashlib
        args = sys.argv[2:]
        lst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lists", "movies.txt")
        if "--list" in args:
            k = args.index("--list")
            lst = args[k + 1]
            del args[k:k + 2]
        want = {}
        for line in open(lst):
            f = line.split()
            if f and not f[0].startswith("#"):
                want[int(f[0])] = f
        bad = same = other = 0
        with open(args[0], "rb") as iso:
            found = find_movies(iso)
        for m in found:
            w = want.get(m.trailer)
            if not w or (int(w[1]), int(w[2]), int(w[3]), int(w[4]), int(w[5])) != (m.start, m.size, m.width, m.height, m.frames):
                print("DISC  movie %d: not as lists/movies.txt says (%s)" % (m.trailer, "absent" if not w else " ".join(w[1:6])))
                bad += 1
                continue
            p = os.path.join(args[1], "mov_%d.mp4" % m.trailer)
            if not os.path.isfile(p):
                print("MISSING  mov_%d.mp4" % m.trailer)
                bad += 1
                continue
            h = hashlib.md5()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            if (os.path.getsize(p), h.hexdigest()) == (int(w[9]), w[10]):
                same += 1
            else:
                other += 1
                print("OTHER  mov_%d.mp4: %d bytes, md5 %s (list: %s bytes, %s)" % (m.trailer, os.path.getsize(p), h.hexdigest(), w[9], w[10]))
        print("%d movies on the disc (list: %d): %d files identical to the list, %d other (a different FFmpeg / "
              "x264 build: plays the same, not byte-identical), %d problems" % (len(found), len(want), same, other, bad))
        sys.exit(1 if bad or len(found) != len(want) else 0)
    if cmd == "list":
        with open(sys.argv[2], "rb") as iso:
            for m in find_movies(iso):
                print(m)
    elif cmd == "extract":
        os.makedirs(sys.argv[3], exist_ok=True)
        want = {int(x) for x in sys.argv[4:]}
        with open(sys.argv[2], "rb") as iso:
            for m in find_movies(iso):
                if want and m.trailer not in want:
                    continue
                base, nv, na = extract(iso, m, sys.argv[3])
                print("%s -> %s.m2v (%d pictures%s), .wav (%d audio packets)" % (
                    m, base, nv, "" if nv == m.frames else ", HEADER SAYS %d" % m.frames, na))
    else:
        sys.exit(__doc__)
