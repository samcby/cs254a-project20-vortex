#!/usr/bin/env bash
# Reuse the four-round image, host executable, and already elaborated dual-core RTL.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
src="$work/kmu-placement-rtl/vortex"
out=$(realpath -m "${1:-$here/results}")
mkdir -p "$out"
overlay=$(python3 "$here/rtl_l2_trace.py" "$src")
cd "$work/kmu-placement-rtl/queue-four-rounds/warp_tile_queue"
sha256sum -c "$here/../results/queue_control/short_images.sha256"
export VORTEX_DRIVER=rtlsim LD_LIBRARY_PATH="$overlay:${LD_LIBRARY_PATH:-}"
unset SIMX_FUNCTIONAL VORTEX_PROFILING
timeout 360 stdbuf -oL -eL ./warp_tile_queue 2 0 1 32 > "$out/rtl_l2_run.log" 2>&1
grep '^WARP ' "$out/rtl_l2_run.log"
python3 "$here/rtl_l2_decode.py" "$out/rtl_l2_run.log" > "$out/rtl_l2_rounds.csv"
