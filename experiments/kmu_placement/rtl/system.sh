#!/usr/bin/env bash
# Build with both drivers against one small GEMM/placement device image.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${2:?usage: system.sh prepare|simx|compact|dpi|fused-control|two-tiles|fenced-control|forward|reverse-default|host|build-rtl|rtl <output-directory>}")
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
tools=${PROJECT20_TOOLCHAIN_DIR:-$work/tools-v3.0.1}
src="$work/kmu-placement-rtl/vortex"
build="$src/build32-rtl-placement-system"
mkdir -p "$build" "$out"
cd "$build"
export CONFIGS="$(cat "$here/../../cross_core_queue/results/bypass/config.txt") -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DWGMMA_NRC=16 -DVX_CFG_NUM_ALU_BLOCKS=1 -DVX_CFG_NUM_LSU_BLOCKS=1 -DVX_CFG_NUM_FPU_BLOCKS=1 -DITYPE=fp16 -DOTYPE=fp32 -DPERF_ENABLE"
unset MAKEFLAGS MFLAGS SIMX_FUNCTIONAL DEBUG PERF VORTEX_PROFILING
export THREADS=${SYSTEM_COMPILE_JOBS:-6}
compile_rtl() {
  local label=$1
  # Split the C++ jobs and elaborate on one thread. Use separate output
  # files and inexpensive C++ optimization for the on-host smoke run.
  sed -i 's|^\(\s*\)$(VERILATOR_PATH)/bin/verilator --build|\1env -u MAKEFLAGS -u MFLAGS $(VERILATOR_PATH)/bin/verilator --build|;
          s|^VL_FLAGS += -j $(THREADS)$|VL_FLAGS += --verilate-jobs 1 --build-jobs $(THREADS) --inline-mult 0 --output-groups 0|;
          s|OPT_FAST=-O2|OPT_FAST=-O0|g; s|OPT_GLOBAL=-O2|OPT_GLOBAL=-O0|g' sim/rtlsim/Makefile
  local make_log="$PWD/$label.compile.log"
  MALLOC_ARENA_MAX=2 make -s -C sw/runtime/rtlsim 2>&1 | tee "$make_log"
  if grep -q 'V e r i l a t i o n' "$make_log"; then
    grep -E 'V e r i l a t i o n|^- Verilator: (Built from|Walltime)' "$make_log" > "$out/${label}_build.log"
  fi
  cp sw/runtime/rtlsim_config.stamp "$out/${label}_verilator.stamp"
  python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32 -DSIMULATION -DSV_DPI" > "$out/${label}_effective.txt"
}
run_cases() {
  local label=${2:-$1} model_dir=${3:-$build}
  export VORTEX_DRIVER=$1 LD_LIBRARY_PATH="$model_dir/sw/runtime:${LD_LIBRARY_PATH:-}"
  cd "$build/tests/regression/spatial_gemm"
  timeout 240 ./spatial_gemm probe > "$out/${label}_probe.log" 2>&1 || { status=$?; cat "$out/${label}_probe.log"; exit "$status"; }
  cat "$out/${label}_probe.log"
  timeout 3600 stdbuf -oL ./spatial_gemm split 16 1 default 0,1 1,0 default > "$out/${label}_gemm.log" 2>&1 || { status=$?; cat "$out/${label}_gemm.log"; exit "$status"; }
  cat "$out/${label}_gemm.log"
}
case "$1" in
  prepare)
    python3 "$here/system_app.py" "$src"
    ../configure --xlen=32 --tooldir="$tools"
    python3 "$src/ci/gen_config.py" --config "$src/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective.txt"
    make -s -j"$THREADS" software
    make -s -j"$THREADS" -C tests/regression/spatial_gemm
    (cd tests/regression/spatial_gemm && sha256sum kernel.vxbin) > "$out/kernel.sha256"
    ;;
  simx)
    make -s -j"$THREADS" -C sw/runtime/simx
    run_cases simx
    ;;
  two-tiles)
    for label in simx rtlsim_dpi; do
      model_dir=$build
      if [[ $label == rtlsim_dpi ]]; then model_dir="$src/build32-rtl-placement-dpi"; fi
      cd "$build/tests/regression/spatial_gemm"
      KMU_TWO_TILES=1 VORTEX_DRIVER="${label%_dpi}" LD_LIBRARY_PATH="$model_dir/sw/runtime:${LD_LIBRARY_PATH:-}" \
        timeout 600 stdbuf -oL ./spatial_gemm split 16 1 0,1 > "$out/${label}_two_tiles.log" 2>&1 || { status=$?; cat "$out/${label}_two_tiles.log"; exit "$status"; }
      cat "$out/${label}_two_tiles.log"
    done
    ;;
  forward|reverse|reverse-default)
    map=(0,1)
    if [[ $1 == reverse ]]; then map=(1,0); fi
    if [[ $1 == reverse-default ]]; then map=(1,0 default); fi
    cd "$build/tests/regression/spatial_gemm"
    env VORTEX_DRIVER=rtlsim LD_LIBRARY_PATH="$src/build32-rtl-placement-dpi/sw/runtime:${LD_LIBRARY_PATH:-}" \
      timeout $((900 * ${#map[@]})) stdbuf -oL ./spatial_gemm split 16 1 "${map[@]}" > "$out/rtlsim_dpi_$1.log" 2>&1
    cat "$out/rtlsim_dpi_$1.log"
    ;;
  progress)
    python3 "$here/model_progress.py" "$src"
    cd "$build/tests/regression/spatial_gemm"
    set +e
    env VORTEX_DRIVER=rtlsim LD_LIBRARY_PATH="$src/build32-rtl-placement-dpi/progress-runtime" \
      timeout 100 stdbuf -oL ./spatial_gemm split 16 1 0,1 > "$out/rtlsim_dpi_amo_scheduler.log" 2>&1
    rc=$?
    set -e
    [[ $rc == 0 || $rc == 124 ]] || exit "$rc"
    grep '^SCHED' "$out/rtlsim_dpi_amo_scheduler.log"
    ;;
  host)
    python3 "$here/system_app.py" "$src"
    make -s -C tests/regression/spatial_gemm spatial_gemm
    ;;
  compact)
    # Reuse the exact probe binary. Its two single-thread CTAs only read a
    # core-ID CSR and store one word each. Neither uses DXA, TCU or warp sync.
    compact_build="$src/build32-rtl-placement-probe"
    mkdir -p "$compact_build"
    cd "$compact_build"
    export CONFIGS="-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_NUM_THREADS=4 -DVX_CFG_DCACHE_DISABLE -DVX_CFG_L2_ENABLE"
    ../configure --xlen=32 --tooldir="$tools"
    make -s -j"$THREADS" -C sw/runtime/stub
    compile_rtl compact
    export VORTEX_DRIVER=rtlsim LD_LIBRARY_PATH="$compact_build/sw/runtime:${LD_LIBRARY_PATH:-}"
    cd "$build/tests/regression/spatial_gemm"
    timeout 240 ./spatial_gemm probe > "$out/compact_rtlsim_probe.log" 2>&1
    cat "$out/compact_rtlsim_probe.log"
    grep -qx 'PASSED!' "$out/compact_rtlsim_probe.log"
    ;;
  build-rtl) compile_rtl full ;;
  dpi)
    # A separate model with the standard DPI dot product, retaining the
    # complete KMU, DXA, WGMMA issue path and memory system.
    dpi_build="$src/build32-rtl-placement-dpi"
    mkdir -p "$dpi_build"
    cd "$dpi_build"
    export CONFIGS="$CONFIGS -DVX_CFG_TCU_TYPE=DPI"
    ../configure --xlen=32 --tooldir="$tools"
    make -s -j"$THREADS" -C sw/runtime/stub
    compile_rtl rtlsim_dpi
    run_cases rtlsim rtlsim_dpi "$dpi_build"
    ;;
  fused-control)
    cd "$build/tests/regression/spatial_gemm"
    for label in simx rtlsim_dpi; do
      model_dir=$build
      if [[ $label == rtlsim_dpi ]]; then model_dir="$src/build32-rtl-placement-dpi"; fi
      VORTEX_DRIVER="${label%_dpi}" LD_LIBRARY_PATH="$model_dir/sw/runtime:${LD_LIBRARY_PATH:-}" \
        timeout 600 stdbuf -oL ./spatial_gemm fused 16 1 default > "$out/${label}_fused.log" 2>&1 || { status=$?; cat "$out/${label}_fused.log"; exit "$status"; }
      cat "$out/${label}_fused.log"
    done
    ;;
  fenced-control)
    python3 "$here/system_app.py" "$src" fenced
    app=tests/regression/spatial_gemm_fenced
    mkdir -p "$app"
    cp "$src/$app/Makefile" "$app/Makefile"
    make -s -j"$THREADS" -C "$app"
    cd "$app"
    sha256sum kernel.vxbin > "$out/fenced_kernel.sha256"
    for label in simx rtlsim_dpi; do
      model_dir=$build
      if [[ $label == rtlsim_dpi ]]; then model_dir="$src/build32-rtl-placement-dpi"; fi
      VORTEX_DRIVER="${label%_dpi}" LD_LIBRARY_PATH="$model_dir/sw/runtime:${LD_LIBRARY_PATH:-}" \
        timeout 900 stdbuf -oL ./spatial_gemm_fenced split 16 1 0,1 > "$out/${label}_fenced.log" 2>&1 || { status=$?; cat "$out/${label}_fenced.log"; exit "$status"; }
      cat "$out/${label}_fenced.log"
    done
    ;;
  rtl) run_cases rtlsim ;;
  *) exit 2 ;;
esac

