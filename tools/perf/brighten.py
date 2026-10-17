import sys
# brighten.py in.ppm out.ppm factor
b = open(sys.argv[1], 'rb').read()
parts = b.split(b'\n', 3)
k = float(sys.argv[3])
px = bytes(min(255, int(v * k)) for v in parts[3])
open(sys.argv[2], 'wb').write(parts[0] + b'\n' + parts[1] + b'\n' + parts[2] + b'\n' + px)
