#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
src="$work/kmu-placement-rtl/vortex"
apps="$src/build32-rtl-placement-system/tests/regression"
baseline="$apps/spatial_gemm"
prepared="$src/tests/regression/spatial_gemm"
out=$(realpath -m "${1:-$here/results}")
mkdir -p "$out"
(cd "$baseline" && sha256sum --check "$here/../system-results/kernel.sha256")
export CONFIGS="$(cat "$here/../../../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
unset MAKEFLAGS MFLAGS DEBUG PERF
cd "$apps"
for policy in ss sp ps pp; do
  app="$apps/spatial_gemm_factor_$policy"
  publish=0
  ack=0
  if [[ ${policy:0:1} == p ]]; then publish=1; fi
  if [[ ${policy:1:1} == p ]]; then ack=1; fi
  mkdir -p "$app/source"
  cp "$baseline/Makefile" "$app/"
  cp "$prepared/"{kernel.cpp,common.h,main.cpp,probe.h} "$app/source/"
  patch --batch --fuzz=0 "$app/source/kernel.cpp" "$here/policies.patch"
  sed -i "s/PUBLISH_IMMEDIATE/$publish/;s/ACK_IMMEDIATE/$ack/" "$app/source/kernel.cpp"
  make -s -C "$app" "SRC_DIR=$app/source" kernel.vxbin kernel.dump
  cmp "$baseline/config.stamp" "$app/config.stamp"
  cp "$baseline/spatial_gemm" "$app/spatial_gemm"
done
sha256sum spatial_gemm_factor_{ss,sp,ps,pp}/{spatial_gemm,kernel.vxbin} > "$out/images.sha256"
python3 "$here/verify_images.py" "$apps" "$out"
python3 "$here/verify_slots.py" --dump "$apps/spatial_gemm_factor_ss/kernel.dump" "$out"
