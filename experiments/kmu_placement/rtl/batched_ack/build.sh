#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
apps="$work/kmu-placement-rtl/vortex/build32-rtl-placement-system/tests/regression"
baseline="$apps/spatial_gemm_publish_pair"
pair="$apps/spatial_gemm_ack_pair"
out=$(realpath -m "${1:-$here/results}")

# The baseline is the verified pair-publication image from the preceding run.
cd "$apps"
awk '$2 ~ /^spatial_gemm_publish_pair\// { print }' \
    "$here/../batched_publish/results/images.sha256" | sha256sum -c -
mkdir -p "$pair/source" "$out"
cp "$baseline/Makefile" "$pair/"
cp "$baseline/source/"{kernel.cpp,common.h,main.cpp,probe.h} "$pair/source/"
patch --batch --fuzz=0 "$pair/source/kernel.cpp" "$here/pair_ack.patch"
export CONFIGS="$(cat "$here/../../../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
unset MAKEFLAGS MFLAGS DEBUG PERF
make -s -C "$pair" "SRC_DIR=$pair/source" kernel.vxbin kernel.dump
cmp "$baseline/config.stamp" "$pair/config.stamp"
cp "$baseline/spatial_gemm" "$pair/spatial_gemm"
sha256sum spatial_gemm_publish_pair/{spatial_gemm,kernel.vxbin} \
    spatial_gemm_ack_pair/{spatial_gemm,kernel.vxbin} > "$out/images.sha256"
cat "$out/images.sha256"
