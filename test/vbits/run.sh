#!/bin/bash
# run.sh: static check of the sceGxm back-end's shader variant bits and program key packing (no build needed)
T=$(cd "$(dirname "$0")" && pwd)
exec python3 "$T/vbits_check.py" "${1:-$T/../../src/vita/ff12_gpu_gxm.c}"
