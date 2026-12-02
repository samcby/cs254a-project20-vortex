#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
tools=${PROJECT20_TOOLCHAIN_DIR:-$work/tools-v3.0.1}
phase=${1:?queue or gemm}
out=${2:?supply output directory}
mkdir -p "$out"
out=$(realpath "$out")
export CONFIGS="$(cat "$here/../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
export MAKEFLAGS=-j4
unset SIMX_FUNCTIONAL DEBUG PERF VORTEX_PROFILING
case "$phase" in
queue) apps=(cross_core_queue warp_tile_queue); app=warp_tile_queue ;;
gemm) apps=(spatial_gemm); app=spatial_gemm ;;
*) exit 2 ;;
esac
python3 "$here/../../scripts/install_apps.py" "${apps[@]}"
build="$work/vortex/build32-spatial-gemm"
mkdir -p "$build"
cd "$build"
../configure --xlen=32 --tooldir="$tools"
make -s software
make -s -C sw/runtime/simx
make -s -C "tests/regression/$app"
python3 "$work/vortex/ci/gen_config.py" --config "$work/vortex/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective-$phase.txt"
export LD_LIBRARY_PATH="$build/sw/runtime:${LD_LIBRARY_PATH:-}"
export VORTEX_DRIVER=simx
cd "tests/regression/$app"
sha256sum kernel.vxbin > "$out/$phase.sha256"
run() {
  local tag=$1
  shift
  timeout 300 "./$app" "$@" > "$out/$tag.log" 2>&1 || { cat "$out/$tag.log"; return 1; }
  tail -3 "$out/$tag.log"
}
if [[ $phase == queue ]]; then
  for seed in 1 2026; do run "queue_s$seed" 2 2048 "$seed" 32; done
else
  for k in 64 256; do
    for seed in 1 2026; do
      for mode in fused split one_cta; do run "${mode}_k${k}_s${seed}" "$mode" "$k" "$seed"; done
    done
    for mode in fused split one_cta; do run "${mode}_k${k}_repeat" "$mode" "$k" 1; done
  done
fi
