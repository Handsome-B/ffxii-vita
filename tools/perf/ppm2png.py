import struct
import sys
import zlib


def load(p):
    b = open(p, 'rb').read()
    parts = b.split(b'\n', 3)
    w, h = map(int, parts[1].split())
    return w, h, parts[3]


def png(path, w, h, rgb):
    raw = b''.join(b'\x00' + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(t, d):
        c = struct.pack('>I', len(d)) + t + d
        return c + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)
    open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
                           chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


# ppm2png.py out.png a.ppm [b.ppm]: side by side
imgs = [load(p) for p in sys.argv[2:]]
w = sum(i[0] for i in imgs)
h = max(i[1] for i in imgs)
rows = []
for y in range(h):
    r = b''
    for iw, ih, d in imgs:
        r += d[y * iw * 3:(y + 1) * iw * 3] if y < ih else b'\x00' * iw * 3
    rows.append(r)
png(sys.argv[1], w, h, b''.join(rows))
