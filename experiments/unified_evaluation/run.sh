#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
tools=${PROJECT20_TOOLCHAIN_DIR:-$work/tools-v3.0.1}
variant=${1:?choose stock, observed, activity, handoff, output_slots, step_cost, bank_cost, bank_close, stage_balance, tile_stream or mapping_compare}
out=${2:?supply an output directory}
mkdir -p "$out"
out=$(realpath "$out")
src="$work/kmu-placement-v3/vortex"
if [[ ! -d "$src" ]]; then python3 "$here/../kmu_placement/prepare.py"; fi
git -C "$src" apply --reverse --check "$here/../kmu_placement/kmu.patch"
app=unified_eval
PROJECT20_WORK_ROOT="$work/kmu-placement-v3" python3 "$here/../../scripts/install_apps.py" "$app"
case "$variant" in
  stock) build="$src/build32-spatial-gemm" ;;
  observed) build="$src/build32-unified-observed" ;;
  activity) build="$src/build32-unified-activity" ;;
  handoff) build="$src/build32-unified-handoff" ;;
  output_slots) build="$src/build32-unified-output-slots" ;;
  step_cost) build="$src/build32-unified-step-cost" ;;
  bank_cost|bank_close) build="$src/build32-unified-bank-cost" ;;
  stage_balance) build="$src/build32-spatial-gemm" ;;
  tile_stream) build="$src/build32-unified-tile-stream" ;;
  mapping_compare) build="$src/build32-unified-mapping-compare" ;;
  *) exit 2 ;;
esac
mkdir -p "$build"
cd "$build"
export CONFIGS="$(cat "$here/../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
export MAKEFLAGS=-j4
unset SIMX_FUNCTIONAL DEBUG PERF VORTEX_PROFILING
../configure --xlen=32 --tooldir="$tools"
if [[ "$variant" == tile_stream || "$variant" == mapping_compare ]]; then
  overlay="$work/unified-${variant//_/-}/simx"
  python3 "$here/observer.py" "$src" "$overlay" "$build"
  python3 "$here/tile_stream/instrument.py" "$overlay"
  if [[ "$variant" == mapping_compare ]]; then
    python3 "$here/tile_stream/mapping_compare/instrument.py" "$overlay"
  fi
elif [[ "$variant" == observed ]]; then
  python3 "$here/observer.py" "$src" "$work/unified-observer/simx" "$build"
elif [[ "$variant" == activity ]]; then
  overlay="$work/unified-activity/simx"
  python3 "$here/observer.py" "$src" "$overlay" "$build"
  python3 "$here/activity/instrument.py" "$overlay"
elif [[ "$variant" == handoff ]]; then
  overlay="$work/unified-handoff/simx"
  python3 "$here/observer.py" "$src" "$overlay" "$build"
  python3 "$here/handoff/instrument.py" "$overlay"
elif [[ "$variant" == bank_cost || "$variant" == bank_close ]]; then
  overlay="$work/unified-bank-cost/simx"
  python3 "$here/observer.py" "$src" "$overlay" "$build"
  python3 "$here/bank_cost/instrument.py" "$overlay"
  if [[ "$variant" == bank_close ]]; then python3 "$here/bank_cost/reason_hook.py" "$overlay"; fi
elif [[ "$variant" == output_slots || "$variant" == step_cost ]]; then
  overlay="$work/unified-${variant//_/-}/simx"
  python3 "$here/observer.py" "$src" "$overlay" "$build"
  python3 "$here/output_slots/instrument.py" "$overlay"
  if [[ "$variant" == step_cost ]]; then python3 "$here/step_cost/instrument.py" "$overlay"; fi
fi
make -s software
make -s -C sw/runtime/simx
if [[ ${3:-} == prepare ]]; then exit 0; fi
if [[ "$variant" == mapping_compare ]]; then
  export TILE_STREAM_SERIES=mapping_compare TILE_STREAM_ROUNDS=64 PRODUCER_FMAS=4
  exec bash "$here/tile_stream/run_cases.sh" "$here" "$src" "$build" "$out"
fi
if [[ "$variant" == tile_stream ]]; then
  exec bash "$here/tile_stream/run_cases.sh" "$here" "$src" "$build" "$out"
fi
if [[ "$variant" == stage_balance ]]; then
  exec bash "$here/stage_balance/run_cases.sh" "$here" "$src" "$build" "$out"
fi
if [[ "$variant" == bank_cost || "$variant" == bank_close ]]; then
  python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective.txt"
  cmp "$out/effective.txt" "$here/step_cost/results/effective.txt"
  export VORTEX_DRIVER=simx LD_LIBRARY_PATH="$build/sw/runtime:${LD_LIBRARY_PATH:-}"
  if [[ "$variant" == bank_close ]]; then
    exec python3 "$here/bank_cost/closeout.py" "$src/build32-unified-step-cost" "$out"
  fi
  exec python3 "$here/bank_cost/run_cases.py" "$src/build32-unified-step-cost" "$out"
fi
if [[ "$variant" == output_slots || "$variant" == step_cost ]]; then
  exec bash "$here/output_slots/run_cases.sh" "$here" "$build" "$src" "$out" "$variant"
fi
make -s -C "tests/regression/$app"
python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective.txt"
export LD_LIBRARY_PATH="$build/sw/runtime:${LD_LIBRARY_PATH:-}"
export VORTEX_DRIVER=simx
cd "tests/regression/$app"
sha256sum kernel.vxbin > "$out/kernel.sha256"
modes=(separate fused intra split)
if [[ "$variant" == activity || "$variant" == handoff ]]; then modes=(fused intra); fi
if [[ "$variant" == handoff ]]; then cmp "$out/kernel.sha256" "$here/results/observed/kernel.sha256"; fi
for k in 64 256; do
  for seed in 1 2026; do
    for mode in "${modes[@]}"; do
      log="$out/${mode}_k${k}_s${seed}.log"
      if [[ "$variant" == activity || "$variant" == handoff ]]; then
        trace="${log%.log}.events"
        timeout 240 "./$app" "$mode" "$k" "$seed" observed > "$log" 2> "$trace" || { tail "$log" "$trace"; exit 1; }
        gzip -nf "$trace"
      else
        timeout 240 "./$app" "$mode" "$k" "$seed" "$variant" > "$log" 2>&1 || { cat "$log"; exit 1; }
      fi
      tail -1 "$log"
    done
  done
done
