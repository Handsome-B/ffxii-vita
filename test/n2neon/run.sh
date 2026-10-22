#!/bin/bash
# run.sh [cases] [host build dir]: build and run the --n2neon host test (synthetic data) in WSL
T=$(cd "$(dirname "$0")" && pwd)
B=${2:-$HOME/ps2rc-build/qc_SLUS-20963_v1.00-n2neon}
gcc -O1 -std=gnu11 -frounding-math -ffp-contract=off -fno-fast-math -fno-strict-aliasing -w -I"$T" -I"$B/hle" -I"$B/hle/rt" \
    -I"$B/gen" -o /tmp/n2neon_test_$$ "$T/n2neon_test.c" -lm && /tmp/n2neon_test_$$ "${1:-2000}"; rc=$?
rm -f /tmp/n2neon_test_$$
exit $rc
