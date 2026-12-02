#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
src="$work/kmu-placement-rtl/vortex"
build="$src/build32-rtl-placement-system"
apps="$build/tests/regression"
app="$apps/spatial_gemm_eight_heavy56"
out=$(realpath -m "${1:-$here/results}")
mkdir -p "$app/source" "$out"
cd "$apps"
sha256sum --check "$here/../factorial_queue_eight/results/images.sha256"
cp spatial_gemm/Makefile "$app/"
cp spatial_gemm_factor_eight/source/{main.cpp,common.h,probe.h} "$app/source/"
cp spatial_gemm_factor_pp/source/kernel.cpp "$app/source/"
cp "$here/heavy_config.h" "$here/../../../unified_evaluation/stage_balance/post.h" "$app/source/"
patch --batch --fuzz=0 -d "$app/source" -p1 < "$here/heavy.patch"
export CONFIGS="$(cat "$here/../../../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
unset MAKEFLAGS MFLAGS DEBUG PERF
runtime="$build/sw/runtime"
make -s -C "$app" --old-file="$runtime/libvortex.so" "SRC_DIR=$app/source" spatial_gemm kernel.vxbin kernel.dump
cmp spatial_gemm/config.stamp "$app/config.stamp"
sha256sum spatial_gemm_eight_heavy56/{spatial_gemm,kernel.vxbin,kernel.elf,kernel.dump} > "$out/images.sha256"
gzip -cn "$app/kernel.dump" > "$out/kernel.dump.gz"
python3 "$here/../factorial_queue/verify_slots.py" --dump "$app/kernel.dump" "$out"
python3 "$here/simx.py" "$out"
