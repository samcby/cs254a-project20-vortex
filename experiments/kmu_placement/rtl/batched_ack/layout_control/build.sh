#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
apps="$work/kmu-placement-rtl/vortex/build32-rtl-placement-system/tests/regression"
baseline="$apps/spatial_gemm_publish_pair"
out=$(realpath -m "${1:-$here/results}")
mkdir -p "$out"
cd "$apps"
awk '$2 ~ /^spatial_gemm_publish_pair\// { print }' \
  "$here/../../batched_publish/results/images.sha256" | sha256sum -c -
export CONFIGS="$(cat "$here/../../../../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
unset MAKEFLAGS MFLAGS DEBUG PERF
for name in single pair; do
  app="$apps/spatial_gemm_ack_layout_$name"
  immediate=0
  if [[ $name == pair ]]; then immediate=1; fi
  mkdir -p "$app/source"
  cp "$baseline/Makefile" "$app/"
  cp "$baseline/source/"{kernel.cpp,common.h,main.cpp,probe.h} "$app/source/"
  patch --batch --fuzz=0 "$app/source/kernel.cpp" "$here/consumer.patch"
  sed -i "s/ACK_POLICY_IMMEDIATE/$immediate/" "$app/source/kernel.cpp"
  make -s -C "$app" "SRC_DIR=$app/source" kernel.vxbin kernel.dump
  cmp "$baseline/config.stamp" "$app/config.stamp"
  cp "$baseline/spatial_gemm" "$app/spatial_gemm"
done
sha256sum spatial_gemm_ack_layout_{single,pair}/{spatial_gemm,kernel.vxbin} > "$out/images.sha256"
python3 "$here/verify_layout.py" "$apps" "$out"
