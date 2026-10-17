import sys


def load(p):
    b = open(p, 'rb').read()
    parts = b.split(b'\n', 3)
    w, h = map(int, parts[1].split())
    return w, h, parts[3]


for name in sys.argv[3:]:
    w, h, a = load(sys.argv[1] + '/' + name)
    _, _, b = load(sys.argv[2] + '/' + name)
    n = 0
    mx = 0
    rows = set()
    box = [w, h, -1, -1]
    for i in range(0, min(len(a), len(b)), 3):
        d = max(abs(a[i] - b[i]), abs(a[i + 1] - b[i + 1]), abs(a[i + 2] - b[i + 2]))
        if d:
            n += 1
            mx = max(mx, d)
            x, y = (i // 3) % w, (i // 3) // w
            box = [min(box[0], x), min(box[1], y), max(box[2], x), max(box[3], y)]
    print('%s: %d px differ (max %d) in box %s' % (name, n, mx, box))
