#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
tools=${PROJECT20_TOOLCHAIN_DIR:-$work/tools-v3.0.1}
out=${1:?supply an output directory}
mkdir -p "$out"
out=$(realpath "$out")
python3 "$here/prepare.py"
src="$work/kmu-placement-v3/vortex"
build="$src/build32-spatial-gemm"
mkdir -p "$build"
cd "$build"
export CONFIGS="$(cat "$here/../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
export MAKEFLAGS=-j4
unset SIMX_FUNCTIONAL DEBUG PERF VORTEX_PROFILING
../configure --xlen=32 --tooldir="$tools"
make -s software
make -s -C sw/runtime/simx
make -s -C tests/regression/spatial_gemm
python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective.txt"
export LD_LIBRARY_PATH="$build/sw/runtime:${LD_LIBRARY_PATH:-}"
export VORTEX_DRIVER=simx
cd tests/regression/spatial_gemm
sha256sum kernel.vxbin > "$out/kernel.sha256"
run() {
  local log=$1
  shift
  timeout 300 ./spatial_gemm "$@" > "$out/$log.log" 2>&1 || { cat "$out/$log.log"; return 1; }
  cat "$out/$log.log"
}
for k in 64 256; do
  for seed in 1 2026; do
    run "split_k${k}_s${seed}" split "$k" "$seed" default 0,1 1,0 default 1,0
  done
  run "fused_k$k" fused "$k" 1
done
python3 "$here/verify.py" "$out"
