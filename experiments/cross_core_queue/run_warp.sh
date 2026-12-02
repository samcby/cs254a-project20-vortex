#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
tools=${PROJECT20_TOOLCHAIN_DIR:-$work/tools-v3.0.1}
out=${1:?supply an output directory}
mkdir -p "$out"
out=$(realpath "$out")
export CONFIGS=$(cat "$here/results/bypass/config.txt")
export MAKEFLAGS=-j4
unset SIMX_FUNCTIONAL DEBUG PERF VORTEX_PROFILING
python3 "$here/../../scripts/install_apps.py" cross_core_queue warp_tile_queue
build="$work/vortex/build32-cross-queue-bypass"
mkdir -p "$build"
cd "$build"
../configure --xlen=32 --tooldir="$tools"
make -s software
make -s -C sw/runtime/simx
make -s -C tests/regression/cross_core_queue
make -s -C tests/regression/warp_tile_queue
sha256sum -c "$here/results/bypass/kernel.sha256"
sha256sum tests/regression/{cross_core_queue,warp_tile_queue}/kernel.vxbin > "$out/kernels.sha256"
python3 "$work/vortex/ci/gen_config.py" --config "$work/vortex/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective_flags.txt"
export LD_LIBRARY_PATH="$build/sw/runtime:${LD_LIBRARY_PATH:-}"
export VORTEX_DRIVER=simx

run_case() {
  local app=$1 depth=$2 words=$3 seed=$4 width=$5 tag=$6
  local log="$out/${app}_d${depth}_w${words}_s${seed}_l${width}_${tag}.log"
  local last=$width
  if [[ $app == cross_core_queue ]]; then last=0; fi
  (cd "$build/tests/regression/$app" && timeout 180 "./$app" "$depth" "$words" "$seed" "$last") > "$log" 2>&1 || { cat "$log"; return 1; }
  grep -E '^(WARP|QUEUE) ' "$log"
}
run_case warp_tile_queue 2 37 1 32 tail
for seed in 1 2026; do
  run_case warp_tile_queue 2 2048 "$seed" 32 main
  run_case cross_core_queue 2 2048 "$seed" 1 original
  run_case warp_tile_queue 2 2048 "$seed" 1 main
done
for width in 8 16; do run_case warp_tile_queue 2 2048 1 "$width" scale; done
for depth in 1 4; do run_case warp_tile_queue "$depth" 2048 1 32 depth; done
for width in 1 32; do run_case warp_tile_queue 2 0 1 "$width" empty; done
run_case warp_tile_queue 2 2048 1 32 repeat
