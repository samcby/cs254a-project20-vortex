#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
tools=${PROJECT20_TOOLCHAIN_DIR:-$work/tools-v3.0.1}
variant=${1:-l1}
out=${2:?supply a directory for output}
mkdir -p "$out"
out=$(realpath "$out")
export CONFIGS="-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_L2_ENABLE -DVX_CFG_EXT_A_ENABLE"
case "$variant" in
  l1) cache=1 ;;
  bypass) CONFIGS+=" -DVX_CFG_DCACHE_DISABLE"; cache=0 ;;
  *) exit 2 ;;
esac
unset SIMX_FUNCTIONAL DEBUG PERF VORTEX_PROFILING
export MAKEFLAGS="-j4"
python3 "$here/../../scripts/install_apps.py" cross_core_queue
build="$work/vortex/build32-cross-queue-$variant"
mkdir -p "$build"
cd "$build"
../configure --xlen=32 --tooldir="$tools"
make -s software
make -s -C sw/runtime/simx
if [[ "${3:-}" == prepare ]]; then exit 0; fi
make -s -C tests/regression/cross_core_queue
app=tests/regression/cross_core_queue
sha256sum "$app/kernel.vxbin" > "$out/kernel.sha256"
printf '%s\n' "$CONFIGS" > "$out/config.txt"
python3 "$work/vortex/ci/gen_config.py" --config "$work/vortex/VX_config.toml" --cflags "$CONFIGS -DVX_CFG_XLEN=32" > "$out/effective_flags.txt"
cp "$app/kernel.dump" "$out/kernel.dump"
export LD_LIBRARY_PATH="$build/sw/runtime:${LD_LIBRARY_PATH:-}"
export VORTEX_DRIVER=simx
cd "$app"
for words in 0 1 256 2048; do
  for depth in 1 2 4; do
    for seed in 1 2026; do
      log="$out/d${depth}_w${words}_s${seed}.log"
      if timeout 180 ./cross_core_queue "$depth" "$words" "$seed" "$cache" > "$log" 2>&1; then
        grep '^QUEUE ' "$log"
      else
        rc=$?
        cat "$log"
        if [[ "$rc" != 3 || "$cache" != 1 || "$words" == 0 ]]; then exit "$rc"; fi
        echo "Cached payload mismatch recorded for validation by summarize.py"
      fi
    done
  done
done
