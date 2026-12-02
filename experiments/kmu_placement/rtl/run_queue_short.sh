#!/usr/bin/env bash
# Four rounds force each slot to be reused once. Reuse the full model and unchanged queue protocol.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
src="$work/kmu-placement-rtl/vortex"
build="$src/build32-rtl-placement-system"
scratch="$work/kmu-placement-rtl/queue-four-rounds"
out=$(realpath -m "${1:?usage: run_queue_short.sh OUTPUT build|simx|rtlsim [0|37]}")
mkdir -p "$out" "$scratch/warp_tile_queue" "$scratch/cross_core_queue"
case ${2:-} in
  build)
    cp "$build/tests/regression/common.mk" "$scratch/"
    files="$here/../../cross_core_queue"
    cp "$files"/warp_tile_queue/{Makefile,kernel.cpp,main.cpp,warp_state.h} "$scratch/warp_tile_queue/"
    sed 's/constexpr uint32_t rounds = 32;/constexpr uint32_t rounds = 4;/' "$files/cross_core_queue/common.h" > "$scratch/cross_core_queue/common.h"
    sed -i 's/if (seq == 8) stats.eighth/if (seq == 1) stats.eighth/' "$scratch/warp_tile_queue/kernel.cpp"
    sed -i 's/steady24_cycles/span_1_to_4_cycles/' "$scratch/warp_tile_queue/main.cpp"
    grep -q 'rounds = 4;' "$scratch/cross_core_queue/common.h"
    grep -q 'if (seq == 1) stats.eighth' "$scratch/warp_tile_queue/kernel.cpp"
    export CONFIGS="$(cat "$files/results/bypass/config.txt")"
    make -s -C "$scratch/warp_tile_queue" -o "$build/sw/runtime/libvortex.so" -o "$build/sw/kernel/libvortex2.a" ROOT_DIR="$build" SRC_DIR="$scratch/warp_tile_queue" -j4 > "$out/short_build.log" 2>&1 || { tail -20 "$out/short_build.log"; exit 1; }
    (cd "$scratch/warp_tile_queue" && sha256sum kernel.vxbin warp_tile_queue) > "$out/short_images.sha256"
    ;;
  simx|rtlsim)
    backend=$2
    words=${3:?choose 0 or 37}
    case $words in 0|37) ;; *) exit 2 ;; esac
    runtime="$build/sw/runtime"
    if [[ $backend == rtlsim ]]; then runtime="$src/build32-rtl-placement-dpi/sw/runtime"; fi
    dir="$scratch/${backend}_w$words"
    mkdir -p "$dir"; cd "$dir"
    cp ../warp_tile_queue/{kernel.vxbin,warp_tile_queue} .
    sha256sum -c "$out/short_images.sha256" > /dev/null
    export VORTEX_DRIVER="$backend" LD_LIBRARY_PATH="$runtime:${LD_LIBRARY_PATH:-}"
    unset SIMX_FUNCTIONAL VORTEX_PROFILING
    rc=0
    log="$out/${backend}_four_w${words}.log"
    echo "command=timeout 180 ./warp_tile_queue 2 $words 1 32" > "$log"
    timeout 180 stdbuf -oL -eL ./warp_tile_queue 2 "$words" 1 32 >> "$log" 2>&1 || rc=$?
    echo "exit_code=$rc" >> "$log"
    cat "$log"
    exit "$rc"
    ;;
  *) exit 2 ;;
esac
