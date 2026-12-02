#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
build="$work/kmu-placement-rtl/vortex/build32-rtl-placement-system"
apps="$build/tests/regression"
base="$apps/spatial_gemm_eight_heavy56_w4"
app="$apps/spatial_gemm_long_heavy56"
out=$(realpath -m "${1:-$here/results}")
mkdir -p "$app/source" "$out"
cd "$apps"
sha256sum --check "$here/../eight_heavy56_w4/results/images.sha256"
cp "$base/Makefile" "$app/"
cp "$base"/source/{main.cpp,common.h,heavy_config.h,probe.h} "$app/source/"
patch --batch --fuzz=0 -d "$app/source" -p1 < "$here/tiles.patch"
export CONFIGS="$(cat "$here/../../../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
unset MAKEFLAGS MFLAGS DEBUG PERF
make -s -C "$app" --old-file="$build/sw/runtime/libvortex.so" "SRC_DIR=$app/source" spatial_gemm
cmp "$base/config.stamp" "$app/config.stamp"
cp "$base/kernel.vxbin" "$app/kernel.vxbin"
sha256sum spatial_gemm_long_heavy56/{spatial_gemm,kernel.vxbin} > "$out/images.sha256"
