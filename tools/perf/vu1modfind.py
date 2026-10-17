"""Which VU1 images hold a module: vu1modfind.py <store dir> <image hash> <first index hex> <last index hex>.
Prints each image that contains the module's code bytes (at which instruction index)."""
import glob
import os
import sys

d, h, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3], 16), int(sys.argv[4], 16)
ref = open(os.path.join(d, "vu1img_%s.bin" % h), "rb").read()[a * 8:(b + 1) * 8]
hits = 0
for p in sorted(glob.glob(os.path.join(d, "vu1img_*.bin"))):
    img = open(p, "rb").read()
    k = img.find(ref)
    found = []
    while k >= 0:
        if k % 8 == 0:
            found.append("0x%03x" % (k // 8))
        k = img.find(ref, k + 1)
    if found:
        hits += 1
        print(os.path.basename(p)[7:-4], " ".join(found))
print("%d images of %d hold module %s[0x%x..0x%x]" % (hits, len(glob.glob(os.path.join(d, "vu1img_*.bin"))), h, a, b))
