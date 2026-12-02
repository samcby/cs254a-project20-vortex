#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
src="$work/kmu-placement-rtl/vortex"
build="$src/build32-rtl-placement-system"
scratch="$work/kmu-placement-rtl/atomic-probe"
out=$(realpath -m "${1:?usage: run_queue_probe.sh OUTPUT build|simx|rtlsim [mode]}")
mkdir -p "$out" "$scratch"
case ${2:-} in
  build)
    cp "$here"/queue_probe/{Makefile,common.h,main.cpp,kernel.cpp} "$scratch"
    export CONFIGS="$(cat "$here/../../cross_core_queue/results/bypass/config.txt")"
    make -s -C "$scratch" -o "$build/sw/runtime/libvortex.so" -o "$build/sw/kernel/libvortex2.a" ROOT_DIR="$build" -j4 > "$out/atomic_build.log" 2>&1 || { tail -20 "$out/atomic_build.log"; exit 1; }
    (cd "$scratch" && sha256sum kernel.vxbin queue_probe) > "$out/atomic_images.sha256"
    ;;
  simx|rtlsim)
    backend=$2
    op=${3:?choose plain, add0, swap, swap_x0 or roundtrip}
    case $op in plain|add0|swap|swap_x0|roundtrip) ;; *) exit 2 ;; esac
    runtime="$build/sw/runtime"
    if [[ $backend == rtlsim ]]; then runtime="$src/build32-rtl-placement-dpi/sw/runtime"; fi
    dir="$scratch/${backend}_$op"
    mkdir -p "$dir"; cd "$dir"
    cp ../kernel.vxbin ../queue_probe .
    sha256sum -c "$out/atomic_images.sha256" >/dev/null
    export VORTEX_DRIVER="$backend" LD_LIBRARY_PATH="$runtime:${LD_LIBRARY_PATH:-}"
    unset SIMX_FUNCTIONAL VORTEX_PROFILING
    rc=0
    log="$out/${backend}_atomic_${op}.log"
    echo "command=timeout 60 ./queue_probe $op" > "$log"
    timeout 60 stdbuf -oL -eL ./queue_probe "$op" >> "$log" 2>&1 || rc=$?
    echo "exit_code=$rc" >> "$log"
    cat "$log"
    exit "$rc"
    ;;
  *) exit 2 ;;
esac
