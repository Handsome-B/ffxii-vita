#!/usr/bin/env bash
# gxmhost_build.sh HOSTDIR OUTDIR PACKDIR CORE: (lane SHADERS) a host harness with the sceGxm back-end over a null sceGxm
# (ff12_gxmnull.c) instead of OpenGL ES, from a finished host build dir (its generated objects are hard-linked, not
# rebuilt). A run logs every shader program the Vita build would request ("SHK v|f <hash> <what>"; sources in
# $FF12_SHK_DIR). Needs the VitaSDK headers ($VITASDK, default ~/vitasdk) for the types only.
set -eu
H=$1 O=$2 P=$3 CORE=$4
VITASDK=${VITASDK:-$HOME/vitasdk}
T=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$O"
rsync -a --delete --exclude 'run_*' --exclude 'qc_lane_*' --link-dest="$H" "$H/gen" "$H/gen_prep" "$O/" 2>/dev/null || true
mkdir -p "$O/obj"; rsync -a --delete --link-dest="$H/obj" "$H/obj/gen" "$O/obj/"
rsync -a --delete "$H/hle" "$O/"
rm -f "$O/hle/ff12_gpu_gl.c" "$O/hle/ff12_gpu_egl.c"
cp "$P/src/vita/ff12_gpu_gxm.c" "$T/ff12_gxmnull.c" "$O/hle/"
cp "$CORE/hle/vita/hle_vita_gxm.h" "$O/hle/"
mkdir -p "$O/vinc"
for d in psp2 psp2common vitasdk vitashark.h; do ln -sfn "$VITASDK/arm-vita-eabi/include/$d" "$O/vinc/$d"; done
python3 "$T/vitaize.py" "$O/hle"
[ -n "${WARM_C:-}" ] && cp "$WARM_C" "$O/hle/" || rm -f "$O/hle/ff12_shcwarm_data.c" "$O/obj/hle/ff12_shcwarm_data.o"
# (recipe) the first-start warm-up's key list, linked in as the core's mk/build.sh does it (pack.toml [build] embed)
[ -f "$P/lists/shader_keys.txt" ] && python3 "$CORE/mk/embed_c.py" "$P/lists/shader_keys.txt" ff12_shader_keys "$O/hle/embed_ff12_shader_keys.c"
cd "$O"
make -f "$CORE/mk/Makefile.host" -j12 ps2rc_host GEN_OPT=-O1 \
  CFLAGS_HLE_EXTRA="-DHLE_YNATIVE -DHLE_HAVE_VU0_MICRO -DHLE_HAVE_IOP_RT -DFF12_GXMHOST -idirafter vinc ${GXMHOST_DEFS:-}" \
  PACK_LDFLAGS="-Wl,--wrap=y_nat_00370bc8"
