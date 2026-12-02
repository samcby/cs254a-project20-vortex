#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
src="$work/kmu-placement-rtl/vortex"
build="$src/build32-rtl-placement-system"
apps="$build/tests/regression"
prepared="$src/tests/regression/spatial_gemm"
host="$apps/spatial_gemm_factor_eight"
out=$(realpath -m "${1:-$here/results}")
mkdir -p "$out" "$host/source"
cd "$apps"
sha256sum --check "$here/../factorial_queue/results/images.sha256"
cp "$apps/spatial_gemm/Makefile" "$host/"
cp "$prepared/"{main.cpp,common.h,probe.h} "$host/source/"
patch --batch --fuzz=0 "$host/source/main.cpp" "$here/eight_tiles.patch"
export CONFIGS="$(cat "$here/../../../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
unset MAKEFLAGS MFLAGS DEBUG PERF
runtime="$build/sw/runtime/libvortex.so"
test -s "$runtime"
make -s -C "$host" --old-file="$runtime" "SRC_DIR=$host/source" spatial_gemm
cmp "$apps/spatial_gemm/config.stamp" "$host/config.stamp"
sha256sum spatial_gemm_factor_eight/spatial_gemm spatial_gemm_factor_{ss,sp,ps,pp}/kernel.vxbin > "$out/images.sha256"
python3 "$here/../factorial_queue/verify_slots.py" --dump "$apps/spatial_gemm_factor_ss/kernel.dump" "$out"
cmp "$out/core_instructions.csv" "$here/../factorial_queue/results/core_instructions.csv"
python3 "$here/verify_simx.py" "$apps" "$out"
