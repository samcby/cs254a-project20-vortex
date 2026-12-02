#!/usr/bin/env bash
# Use the existing queue image and the two already built system models.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
src="$work/kmu-placement-rtl/vortex"
app=${PROJECT20_QUEUE_APP:-$work/vortex/build32-cross-queue-bypass/tests/regression/warp_tile_queue}
out=$(realpath -m "${1:-$here/results/queue_control}")
backend=${2:?usage: bash run_queue_control.sh OUTPUT simx|rtlsim 0|37}
words=${3:?payload words}
limit=${PROJECT20_QUEUE_TIMEOUT:-240}
case $backend in
    simx) runtime="$src/build32-rtl-placement-system/sw/runtime" ;;
    rtlsim) runtime="$src/build32-rtl-placement-dpi/sw/runtime" ;;
    *) exit 2 ;;
esac
case $words in 0|37) ;; *) exit 2 ;; esac
mkdir -p "$out"
dir="$work/kmu-placement-rtl/queue-control/${backend}_w$words"
mkdir -p "$dir"
cd "$dir"
cp "$app/warp_tile_queue" "$app/kernel.vxbin" .
EXPECTED=$(awk '/warp_tile_queue\/kernel.vxbin$/ {print $1}' "$here/../../cross_core_queue/warp_results/kernels.sha256")
echo "$EXPECTED  kernel.vxbin" | sha256sum -c - >/dev/null
export VORTEX_DRIVER="$backend" LD_LIBRARY_PATH="$runtime:${LD_LIBRARY_PATH:-}"
unset SIMX_FUNCTIONAL VORTEX_PROFILING
log="$out/${backend}_w${words}.log"
{
    echo "command=timeout $limit ./warp_tile_queue 2 $words 1 32"
    echo "runtime=$runtime"
    git -C "$src" rev-parse HEAD
    sha256sum kernel.vxbin warp_tile_queue "$runtime/libvortex-$backend.so" "$runtime/lib$backend.so"
} > "$log"
rc=0
timeout "$limit" stdbuf -oL -eL ./warp_tile_queue 2 "$words" 1 32 >> "$log" 2>&1 || rc=$?
echo "exit_code=$rc" >> "$log"
cat "$log"
exit "$rc"
